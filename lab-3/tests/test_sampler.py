"""CPU tests of the forward pass, the four unmasking rules and batch independence, on a tiny random Qwen2."""

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from dlmdec.fwd import RowCache, forward
from dlmdec.sampler import Rule, _choose, ar_generate, diffusion_generate

V, MASK, STOP = 200, 199, 198


def tiny(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=V, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=1024, tie_word_embeddings=True,
                      attn_implementation="sdpa")
    return Qwen2ForCausalLM(cfg).eval()


def test_forward_matches_hf_causal():
    m = tiny()
    ids = torch.randint(0, 190, (1, 50))
    ref = m(ids).logits
    cache = RowCache.empty(m, 1, 64)
    pos = torch.arange(50)[None]
    causal = torch.tril(torch.ones(50, 50, dtype=torch.bool))[None]
    out = forward(m, ids, pos, cache, causal, torch.tensor([50]))
    assert torch.allclose(out, ref, atol=1e-5)


def test_cache_then_step_matches_full_pass():
    """Prefill 40 tokens into the cache, then 10 more under a causal mask == one causal pass over 50."""
    m = tiny()
    ids = torch.randint(0, 190, (1, 50))
    ref = m(ids).logits[:, 40:]
    cache = RowCache.empty(m, 1, 64)
    c40 = torch.tril(torch.ones(40, 40, dtype=torch.bool))[None]
    forward(m, ids[:, :40], torch.arange(40)[None], cache, c40, torch.tensor([40]))
    c10 = torch.tril(torch.ones(10, 10, dtype=torch.bool))[None]
    out = forward(m, ids[:, 40:], torch.arange(40, 50)[None], cache, c10, torch.tensor([10]))
    assert torch.allclose(out, ref, atol=1e-5)


def test_rows_with_different_cache_lengths_are_independent():
    """Two rows with cache lengths 20 and 33 in one batch == each row alone (padding is masked out)."""
    m = tiny()
    a, b = torch.randint(0, 190, (20,)), torch.randint(0, 190, (33,))
    step = torch.randint(0, 190, (2, 8))
    singles = []
    for r, ctx in enumerate((a, b)):
        c = RowCache.empty(m, 1, 64)
        n = len(ctx)
        forward(m, ctx[None], torch.arange(n)[None], c, torch.tril(torch.ones(n, n, dtype=torch.bool))[None],
                torch.tensor([n]))
        singles.append(forward(m, step[r : r + 1], torch.arange(n, n + 8)[None], c,
                               torch.ones(1, 8, 8, dtype=torch.bool), torch.tensor([0])))
    c = RowCache.empty(m, 2, 64)
    ids = torch.zeros(2, 33, dtype=torch.long)
    ids[0, :20], ids[1] = a, b
    lens = torch.tensor([20, 33])
    valid = torch.arange(33)[None] < lens[:, None]
    bm = (torch.tril(torch.ones(33, 33, dtype=torch.bool))[None] & valid[:, None]) | torch.eye(33, dtype=torch.bool)[None]
    forward(m, ids, torch.arange(33)[None].expand(2, -1), c, bm, lens)
    pos = lens[:, None] + torch.arange(8)[None]
    out = forward(m, step, pos, c, torch.ones(1, 8, 8, dtype=torch.bool), torch.zeros(2, dtype=torch.long))
    assert torch.allclose(out[0], singles[0][0], atol=1e-5)
    assert torch.allclose(out[1], singles[1][0], atol=1e-5)


def _logits(p1_rows):
    """Logits whose softmax has the given top-1 probabilities at token 0 (rest spread uniformly)."""
    rows = []
    for p1 in p1_rows:
        lg = []
        for p in p1:
            x = torch.full((V,), 0.0)
            x[0] = torch.log(torch.tensor(p / (1 - p) * (V - 1)))
            lg.append(x)
        rows.append(torch.stack(lg))
    return torch.stack(rows)


def test_threshold_rule_commits_above_tau_and_always_one():
    lg = _logits([[0.95, 0.5, 0.92, 0.3, 0.1, 0.1, 0.1, 0.1], [0.4, 0.3, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2]])
    masked = torch.ones(2, 8, dtype=torch.bool)
    masked[0, 0] = False  # already decoded: never committed again
    _, c, _ = _choose(Rule("threshold", tau=0.9), lg, masked, None, [0, 1])
    assert c[0].tolist() == [False, False, True, False, False, False, False, False]
    assert c[1].sum() == 1 and c[1, 0]  # nothing above tau: only the most confident


def test_fixed_k_rules():
    lg = _logits([[0.9, 0.2, 0.8, 0.3, 0.7, 0.1, 0.6, 0.15]])
    masked = torch.ones(1, 8, dtype=torch.bool)
    _, c, _ = _choose(Rule("low_confidence", k=2), lg, masked, None, [0])
    assert c[0].nonzero().flatten().tolist() == [0, 2]
    masked2 = masked.clone()
    masked2[0, 2:] = False
    _, c, _ = _choose(Rule("low_confidence", k=4), lg, masked2, None, [0])
    assert c[0].nonzero().flatten().tolist() == [0, 1]  # fewer masked than k: commit all of them
    _, c, _ = _choose(Rule("margin", k=3), lg, masked, None, [0])
    assert c[0].sum() == 3 and c[0, 0] and c[0, 2] and c[0, 4]  # here margin ranks like top-1
    gens = [torch.Generator().manual_seed(5)]
    _, c1, _ = _choose(Rule("random", k=3), lg, masked, gens, [0])
    gens = [torch.Generator().manual_seed(5)]
    _, c2, _ = _choose(Rule("random", k=3), lg, masked, gens, [0])
    assert c1.sum() == 3 and torch.equal(c1, c2)  # seeded


def test_margin_differs_from_low_confidence():
    """Position 1 has a lower top-1 but a larger gap to its top-2: margin prefers it."""
    lg = torch.full((1, 2, V), -20.0)
    lg[0, 0, 0], lg[0, 0, 1] = 2.0, 1.9  # p1 ~ 0.52, p2 ~ 0.48
    lg[0, 1, 0] = 0.0  # p1 ~ 1.0 is too strong; make it lower with spread mass
    lg[0, 1, 2:12] = -1.2
    masked = torch.ones(1, 2, dtype=torch.bool)
    _, lc, p1 = _choose(Rule("low_confidence", k=1), lg, masked, None, [0])
    _, mg, _ = _choose(Rule("margin", k=1), lg, masked, None, [0])
    assert p1[0, 0] > p1[0, 1] and lc[0, 0] and mg[0, 1]


def test_batch_equals_single_rows_tiny():
    # float64: a random tiny model has near-flat distributions, so fp32 GEMMs of different batch shapes can
    # flip near-ties; the real-model batch test (scripts/p1_tests.py) reports those cases
    m = tiny(1).double()
    prompts = [torch.randint(0, 190, (n,)).tolist() for n in (40, 64, 77)]
    for rule in (Rule("threshold", tau=0.3), Rule("low_confidence", k=3), Rule("margin", k=2), Rule("random", k=2)):
        bat, _ = diffusion_generate(m, prompts, rule, MASK, STOP, max_answer_tokens=70, seeds=[1, 2, 3])
        for i, p in enumerate(prompts):
            one, _ = diffusion_generate(m, [p], rule, MASK, STOP, max_answer_tokens=70, seeds=[i + 1])
            assert bat[i].tokens == one[0].tokens and bat[i].passes == one[0].passes
            assert len(bat[i].tokens) == 70 or bat[i].stopped


def test_low_confidence_k1_equals_threshold_1_tiny():
    m = tiny(2)
    prompts = [torch.randint(0, 190, (n,)).tolist() for n in (45, 64)]
    a, _ = diffusion_generate(m, prompts, Rule("threshold", tau=1.0), MASK, STOP, num_blocks=3)
    b, _ = diffusion_generate(m, prompts, Rule("low_confidence", k=1), MASK, STOP, num_blocks=3)
    assert [r.tokens for r in a] == [r.tokens for r in b]
    # one token per pass (+ the token read from each completed block)
    assert all(r.passes >= len(r.tokens) for r in a)


def test_ar_batch_matches_hf_greedy():
    m = tiny(3)
    prompts = [torch.randint(0, 190, (n,)).tolist() for n in (10, 23)]
    res, _ = ar_generate(m, prompts, [STOP], 15)
    for p, r in zip(prompts, res):
        ref = m.generate(torch.tensor([p]), max_new_tokens=15, do_sample=False, eos_token_id=STOP, pad_token_id=STOP,
                         repetition_penalty=1.0)[0, len(p):].tolist()
        ref = ref[: ref.index(STOP)] if STOP in ref else ref
        assert ref == r.tokens
