"""Part 2 tests: token ids, masks, packed R3 vs separate calls, order invariance of R3, data protocol, gradients.

The tests on the real tokenizer / checkpoint (Qwen3-0.6B) are marked `slow`; the gradient test uses a tiny random
Qwen3 so it runs anywhere.
"""

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from dlmdec import p2_data
from dlmdec.p2_train import add_lora, parts, train
from dlmdec.readouts import Tok, build, collate, probs, scores

MODEL = "Qwen/Qwen3-0.6B"
REC = {"id": "x", "source": "banking", "qtype": "choice", "context": "I lost my card yesterday, what now?",
       "question": "Which intent does this banking customer query express?",
       "options": ["lost or stolen card", "card arrival", "exchange rate", "pin blocked"], "gold": 0}
NOUL = {"id": "n", "source": "td", "qtype": "noul", "context": "{\"amount\": 5}", "question": "The invoice is duplicated.",
        "options": ["yes: it is a duplicate", "no: it is not"], "gold": 1,
        "statement": "The invoice is duplicated. (true means: it is a duplicate)"}


@pytest.fixture(scope="module")
def real():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32, attn_implementation="sdpa").eval()
    return model, tok


@pytest.mark.slow
def test_token_ids(real):
    _, tok = real
    ids = Tok.of(tok)
    assert ids.letters[0] == 32 and tok.encode(" A", add_special_tokens=False) == [362]
    p = build("R0", tok, ids, REC).ids
    assert tok.decode(p).endswith("<think>\n\n</think>\n\n")  # thinking turned off: the answer follows directly
    assert len({ids.yes, ids.no, ids.q_yes, ids.q_no}) == 4


@pytest.mark.slow
def test_r3_packed_equals_separate_calls(real):
    """One packed pass gives the same yes/no log-probabilities as K separate calls (fp32, < 1e-3)."""
    model, tok = real
    ids = Tok.of(tok)
    backbone, lm_w = parts(model)
    seq = build("R3", tok, ids, REC)
    b = collate([seq], [0], tok.pad_token_id)
    z_packed, _ = scores("R3", backbone, lm_w, None, b, ids, ["choice"])
    S = len(tok.encode(__import__("dlmdec.readouts", fromlist=["x"]).state_text(REC), add_special_tokens=False))
    for k, o in enumerate(REC["options"]):
        sep = tok.encode(__import__("dlmdec.readouts", fromlist=["x"]).state_text(REC)
                         + f" Is the answer {o}? Answer:", add_special_tokens=False)
        out = model(torch.tensor([sep]))
        lp = torch.log_softmax(out.logits[0, -1].float(), -1)
        h = backbone(input_ids=b.ids, position_ids=b.pos, attention_mask=b.mask).last_hidden_state
        lp_packed = torch.log_softmax((h[0, seq.read[k]] @ lm_w.T).float(), -1)
        assert (lp[[ids.q_yes, ids.q_no]] - lp_packed[[ids.q_yes, ids.q_no]]).abs().max() < 1e-3
        # and the separate prompt is token-identical to the packed question after the state
        assert sep[S:] == [t for t, p in zip(seq.ids, seq.pos)][seq.read[k] - (len(sep) - S) + 1 : seq.read[k] + 1]


@pytest.mark.slow
def test_r3_order_invariant(real):
    model, tok = real
    ids = Tok.of(tok)
    backbone, lm_w = parts(model)
    rev = p2_data.reversed_options(REC)
    b = collate([build("R3", tok, ids, REC), build("R3", tok, ids, rev)], [0, 3], tok.pad_token_id)
    z, _ = scores("R3", backbone, lm_w, None, b, ids, ["choice", "choice"])
    p = probs("R3", z, b.read_valid, ["choice", "choice"])
    assert torch.allclose(p[0, :4], p[1, :4].flip(0), atol=1e-4)


@pytest.mark.slow
def test_r1_block_is_bidirectional_and_state_causal(real):
    """Changing the last option changes h at the first marker (R1 block mask) but not in the state; under R2's
    causal mask the first closing marker does not see later options."""
    model, tok = real
    ids = Tok.of(tok)
    backbone, _ = parts(model)
    other = dict(REC, options=REC["options"][:3] + ["card not working"])
    for ro, changes in (("R1", True), ("R2", False)):
        s1, s2 = build(ro, tok, ids, REC), build(ro, tok, ids, other)
        h1 = backbone(**_kw(collate([s1], [0], tok.pad_token_id))).last_hidden_state
        h2 = backbone(**_kw(collate([s2], [0], tok.pad_token_id))).last_hidden_state
        r = s1.read[0]
        assert ((h1[0, r] - h2[0, r]).abs().max() > 1e-3) == changes
        S = s1.read[0] if ro == "R1" else s1.read[0] - len(tok.encode(" " + REC["options"][0], add_special_tokens=False)) - 1
        # Equal up to fp32 rounding: the two sequences differ in length, so the CPU kernels block the matmuls
        # differently (observed 9e-5 absolute on activations of size ~27 on one machine, 0 on another).
        assert (h1[0, :S] - h2[0, :S]).abs().max() < 1e-5 * h1[0, :S].abs().max()


def _kw(b):
    return dict(input_ids=b.ids, position_ids=b.pos, attention_mask=b.mask)


def test_padding_does_not_change_scores():
    """A short and a long decision in one padded batch give the same scores as alone (tiny model, fp32)."""
    tok = _FakeTok()
    m = _tiny()
    backbone, lm_w = parts(m)
    ids = tok.ids
    seqs = [_fake_seq(5, 3), _fake_seq(11, 4)]
    zb, _ = scores("R3", backbone, lm_w, None, collate(seqs, [0, 0], 0), ids, ["choice", "choice"])
    for i, s in enumerate(seqs):
        z1, _ = scores("R3", backbone, lm_w, None, collate([s], [0], 0), ids, ["choice"])
        k = s.n_options
        assert torch.allclose(zb[i, :k], z1[0, :k], atol=1e-5)


@pytest.mark.slow
def test_no_held_out_intent_in_training_options():
    held = set(p2_data.HELD_OUT)
    assert all(not (held & set(r["options"])) for r in p2_data.load("train"))
    assert all(r["intent_seen"] == (r["options"][r["gold"]] not in held) for r in p2_data.load("test_banking"))


def test_gradients_reach_every_trainable_weight():
    m = add_lora(_tiny(), {"rank": 4, "alpha": 8, "dropout": 0.0, "targets": ["q_proj", "v_proj"]})
    tok = _FakeTok()
    recs = [dict(REC, gold=i % 4) for i in range(8)]
    import dlmdec.p2_train as pt

    orig = pt.make_batch
    pt.make_batch = lambda ro, t, i, chunk, dev, dt: (collate([_fake_seq(6, 4, ro) for _ in chunk],
                                                              [r["gold"] for r in chunk], 0), None)
    try:
        for gc in (False, True):  # with and without gradient checkpointing
            for ro in ("R1", "R2", "R3"):
                _, tr = train(ro, m, tok, recs, {"pointer_dim": 16, "lr": 1e-3, "head_lr": 1e-3, "weight_decay": 0.0,
                                                 "betas": [0.9, 0.999], "batch_size": 4, "warmup_frac": 0.1,
                                                 "grad_clip": 1.0, "log_every": 100, "gradient_checkpointing": gc},
                              seed=0, log=lambda *a: None)
                g = tr["grad_checks"]
                assert g["lora_B_and_heads_nonzero"] and g["lora_A_nonzero_next_step"], (ro, gc, g)
    finally:
        pt.make_batch = orig


# ---- tiny model helpers ----
def _tiny():
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True,
                      max_position_embeddings=256, attn_implementation="sdpa")
    return Qwen3ForCausalLM(cfg).eval()


class _FakeTok:
    pad_token_id = 0
    ids = Tok(box_start=60, box_end=61, decision=62, letters=list(range(40, 48)), yes=50, no=51, q_yes=52, q_no=53)


def _fake_seq(S, K, readout="R3"):
    from dlmdec.readouts import Seq, causal

    g = torch.Generator().manual_seed(S * 10 + K)
    if readout in ("R1", "R2"):
        seq, read = torch.randint(1, 40, (S,), generator=g).tolist(), []
        for _ in range(K):
            read.append(len(seq))
            seq += [60, 7, 8, 61]
            if readout == "R2":
                read[-1] = len(seq) - 1
        q = -1
        if readout == "R2":
            seq.append(62)
            q = len(seq) - 1
        allow = causal(len(seq))
        if readout == "R1":
            allow[S:, S:] = True
        return Seq(seq, list(range(len(seq))), allow, read, q, K)
    seq, pos, read = torch.randint(1, 40, (S,), generator=g).tolist(), list(range(S)), []
    allow = torch.zeros(S + 3 * K, S + 3 * K, dtype=torch.bool)
    allow[:S, :S] = causal(S)
    for k in range(K):
        a = len(seq)
        seq += torch.randint(1, 40, (3,), generator=g).tolist()
        pos += [S, S + 1, S + 2]
        allow[a : a + 3, :S] = True
        allow[a : a + 3, a : a + 3] = causal(3)
        read.append(a + 2)
    return Seq(seq, pos, allow, read, n_options=K)
