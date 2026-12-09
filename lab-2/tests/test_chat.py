"""Part 2 checks on CPU: label mask, batching, padding and the LoRA set-up on a tiny Granite-4.0-H model.

The tokenizer tests need the Granite tokenizer from the Hub (skipped offline); the model tests build a random
tiny GraniteMoeHybrid model (2 Mamba-2 layers + 1 attention layer) and run the PyTorch path.
"""

import pytest
import torch

from selssm.chat import (EOT, IGNORE, assistant_loss, collate, encode, generate, segments, split_batch,
                         token_budget_batches)
from selssm.sft import adapter_grad_status, add_lora, lr_at, val_loss

CONV = [
    {"role": "user", "content": "What is 2 + 2?"},
    {"role": "assistant", "content": "2 + 2 = 4."},
    {"role": "user", "content": "And in Ukrainian?"},
    {"role": "assistant", "content": "Чотири."},
]
REGEX_A = r".*\.mamba\.in_proj"
REGEX_B = r".*\.(mamba\.in_proj|shared_mlp\.(input_linear|output_linear)|self_attn\.(q_proj|k_proj|v_proj|o_proj))"


@pytest.fixture(scope="module")
def tok():
    try:
        from selssm.chat import load_tokenizer

        return load_tokenizer("ibm-granite/granite-4.0-h-1b-base")
    except Exception as exc:  # offline
        pytest.skip(f"tokenizer unavailable: {exc}")


def test_segments_match_template(tok):
    text = tok.apply_chat_template(CONV, tokenize=False)
    assert text == "".join(t for t, _ in segments(CONV))
    assert "You are a helpful assistant" in text  # default system turn of the template is kept


def test_label_mask_is_assistant_content_and_eot(tok):
    ids, labels = encode(tok, CONV)
    assert ids == tok(tok.apply_chat_template(CONV, tokenize=False), add_special_tokens=False).input_ids
    labelled = tok.decode([t for t, y in zip(ids, labels) if y != IGNORE])
    assert labelled == f"2 + 2 = 4.{EOT}Чотири.{EOT}"
    # the assistant header and the newline after the end-of-turn token are never labelled
    header = tok("<|start_of_role|>assistant<|end_of_role|>", add_special_tokens=False).input_ids
    for s in range(len(ids) - len(header) + 1):
        if ids[s : s + len(header)] == header:
            assert all(y == IGNORE for y in labels[s : s + len(header)])
    for i, t in enumerate(ids[:-1]):
        if t == tok.eos_token_id and labels[i] != IGNORE:
            assert labels[i + 1] == IGNORE


def test_token_budget_batches_are_deterministic_and_bounded():
    lengths = [int(x) for x in torch.randint(5, 300, (500,), generator=torch.Generator().manual_seed(0))]
    a = token_budget_batches(lengths, 1024, seed=3)
    b = token_budget_batches(lengths, 1024, seed=3)
    assert a == b
    assert sorted(i for x in a for i in x) == list(range(500))
    assert all(len(x) * max(lengths[i] for i in x) <= 1024 for x in a)
    assert a != token_budget_batches(lengths, 1024, seed=4)


def test_split_batch_keeps_the_conversations_under_the_budget():
    lengths = [int(x) for x in torch.randint(5, 2048, (3000,), generator=torch.Generator().manual_seed(1))]
    for batch in token_budget_batches(lengths, 4096, seed=0):
        parts = split_batch(batch, lengths, 2048)
        assert sorted(i for p in parts for i in p) == sorted(batch)
        assert all(len(p) * max(lengths[i] for i in p) <= 2048 for p in parts)


def test_collate_pads_right_with_ignored_labels():
    b = collate([([5, 6, 7], [IGNORE, 6, 7]), ([8], [8])], pad_id=0)
    assert b["input_ids"].tolist() == [[5, 6, 7], [8, 0, 0]]
    assert b["labels"].tolist() == [[IGNORE, 6, 7], [8, IGNORE, IGNORE]]
    assert b["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]


def test_lr_schedule():
    assert lr_at(0, 100, 10, 1.0, 0.1) == pytest.approx(0.1)
    assert lr_at(10, 100, 10, 1.0, 0.1) == pytest.approx(1.0)
    assert lr_at(100, 100, 10, 1.0, 0.1) == pytest.approx(0.1)


# ------------------------------------------------------------------------------- tiny Granite-4.0-H


def tiny_model():
    from transformers import GraniteMoeHybridConfig, GraniteMoeHybridForCausalLM

    cfg = GraniteMoeHybridConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, shared_intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, num_local_experts=0, layer_types=["mamba", "attention", "mamba"],
        mamba_n_heads=4, mamba_d_state=8, mamba_d_head=16, mamba_chunk_size=16, logits_scaling=2.0,
        pad_token_id=1, eos_token_id=2, bos_token_id=2, tie_word_embeddings=True, use_cache=False,
    )
    torch.manual_seed(0)
    return GraniteMoeHybridForCausalLM(cfg)


def toy_batch(n=3, L=20, seed=0):
    g = torch.Generator().manual_seed(seed)
    ex = []
    for r in range(n):
        ln = L - 4 * r
        ids = torch.randint(3, 64, (ln,), generator=g).tolist()
        labels = [IGNORE] * (ln // 2) + ids[ln // 2 :]
        ex.append((ids, labels))
    return ex


@pytest.mark.parametrize("regex,n", [(REGEX_A, 2), (REGEX_B, 2 + 6 + 4)])
def test_lora_targets_and_every_adapter_gets_gradient(regex, n):
    model, names = add_lora(tiny_model(), regex, r=4, alpha=8, dropout=0.0)
    assert len(names) == n and not any("out_proj" in x for x in names)
    assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    batch = collate(toy_batch(), pad_id=1)
    model.train()
    for step in range(2):
        loss, k = assistant_loss(model, batch, "mean")
        loss.backward()
        st = adapter_grad_status(model)
        if step == 0:  # lora_B starts at zero, so only B gets a gradient on the first step
            assert all(v["lora_B"] for v in st.values())
        else:
            assert all(v["lora_A"] and v["lora_B"] for v in st.values())
        opt.step()
        opt.zero_grad()


def test_split_micro_batch_gives_the_same_gradient():
    """Accumulating the parts of a split micro-batch (loss normalised by all labelled tokens) = the whole batch."""
    ex = toy_batch(n=4, L=24)
    lengths = [len(e[0]) for e in ex]
    n_lab = sum(sum(t != IGNORE for t in e[1][1:]) for e in ex)
    grads = []
    for parts in ([[0, 1, 2, 3]], split_batch([0, 1, 2, 3], lengths, 40)):
        model, _ = add_lora(tiny_model(), REGEX_B, r=4, alpha=8, dropout=0.0)
        for p in model.parameters():  # non-zero lora_B so that every adapter matrix has a gradient
            if p.requires_grad:
                torch.nn.init.normal_(p, std=0.1, generator=torch.Generator().manual_seed(p.numel()))
        model.train()
        for part in parts:
            loss, _ = assistant_loss(model, collate([ex[i] for i in part], pad_id=1), "sum")
            (loss / n_lab).backward()
        grads.append(torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad]))
    assert len(split_batch([0, 1, 2, 3], lengths, 40)) > 1
    assert torch.allclose(grads[0], grads[1], atol=1e-5)


def test_assistant_loss_equals_full_logits_loss():
    model = tiny_model().eval()
    batch = collate(toy_batch(), pad_id=1)
    loss, k = assistant_loss(model, batch, "mean")
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[:, :-1]
    ref = torch.nn.functional.cross_entropy(logits.reshape(-1, 64), batch["labels"][:, 1:].reshape(-1),
                                            ignore_index=IGNORE)
    assert k == int((batch["labels"][:, 1:] != IGNORE).sum())
    assert torch.allclose(loss, ref, atol=1e-5)


def test_right_padding_does_not_change_the_loss_of_a_sequence():
    model = tiny_model().eval()
    ex = toy_batch()  # the last conversation is the shortest, so it is right-padded in the batch
    alone, _ = assistant_loss(model, collate(ex[2:], pad_id=1), "sum")
    batch = collate(ex, pad_id=1)
    out = model.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
    labels = batch["labels"][2, 1:]
    sel = labels != IGNORE
    logits = model.lm_head(out[2, :-1][sel]) / model.config.logits_scaling
    padded = torch.nn.functional.cross_entropy(logits, labels[sel], reduction="sum")
    assert torch.allclose(alone, padded, atol=1e-4)


class ToyTok:
    """The minimum of a tokenizer that chat.generate needs, for the tiny model."""

    eos_token_id, pad_token_id = 2, 1

    def apply_chat_template(self, conv, tokenize=False, add_generation_prompt=True):
        return " ".join(m["content"] for m in conv)

    def __call__(self, text, add_special_tokens=False):
        return type("E", (), {"input_ids": [3 + (ord(c) % 60) for c in text]})()

    def decode(self, ids, skip_special_tokens=True):
        return ",".join(map(str, ids))


def test_left_padded_batched_generation_equals_single():
    model = tiny_model().eval()
    model.config.use_cache = True
    tok = ToyTok()
    convs = [[{"role": "user", "content": "hello there, how are you"}], [{"role": "user", "content": "hi"}]]
    batched = generate(model, tok, convs, max_new_tokens=6, batch_size=2, device="cpu")
    single = [generate(model, tok, [c], max_new_tokens=6, batch_size=1, device="cpu")[0] for c in convs]
    assert [r["text"] for r in batched] == [r["text"] for r in single]
