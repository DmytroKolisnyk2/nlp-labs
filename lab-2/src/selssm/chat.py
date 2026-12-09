"""Chat template, assistant-only loss mask, batching and generation for Part 2 (Granite-4.0-H).

Granite-4.0-H-1B-Base ships the role tokens and tokenizer of the instruct model but no chat template, so the
template of the instruct repository (configs/granite_chat_template.jinja, copied from
ibm-granite/granite-4.0-h-1b) is attached to the base tokenizer and used for every Granite model.

Every turn is `<|start_of_role|>ROLE<|end_of_role|>CONTENT<|end_of_text|>\\n`. The template inserts its default
system message when a conversation has no system turn; we keep that behaviour in training and evaluation
(the conversations of smol-smoltalk / everyday-conversations have no system turns), so a trained model always
sees the same system prompt as the official instruct model.

Loss mask: the assistant content and its end-of-turn token `<|end_of_text|>` are labelled; the system/user
turns, the assistant header `<|start_of_role|>assistant<|end_of_role|>` and the newline after the
end-of-turn token are not.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

TEMPLATE = Path(__file__).resolve().parents[2] / "configs" / "granite_chat_template.jinja"
START, END_ROLE, EOT = "<|start_of_role|>", "<|end_of_role|>", "<|end_of_text|>"
DEFAULT_SYSTEM = "You are a helpful assistant. Please ensure responses are professional, accurate, and safe."
IGNORE = -100


def load_tokenizer(name: str, template: Path = TEMPLATE):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.chat_template is None:
        tok.chat_template = Path(template).read_text()
    assert tok.convert_tokens_to_ids(EOT) == tok.eos_token_id
    assert tok.pad_token_id is not None and tok.pad_token_id != tok.eos_token_id
    return tok


def segments(messages: list[dict]) -> list[tuple[str, bool]]:
    """The rendered conversation as (text, labelled) pieces; their concatenation equals the template output."""
    out = []
    msgs = list(messages)
    system = DEFAULT_SYSTEM
    if msgs and msgs[0]["role"] == "system":
        system = msgs.pop(0)["content"]
    out.append((f"{START}system{END_ROLE}{system}{EOT}\n", False))
    for m in msgs:
        role, content = m["role"], m["content"]
        if role == "assistant":
            out.append((f"{START}assistant{END_ROLE}", False))
            out.append((f"{content}{EOT}", True))
            out.append(("\n", False))
        elif role in ("user", "system"):
            out.append((f"{START}{role}{END_ROLE}{content}{EOT}\n", False))
        else:
            raise ValueError(f"unsupported role {role}")
    return out


def encode(tok, messages: list[dict]) -> tuple[list[int], list[int]]:
    """Token ids and labels (IGNORE outside assistant content + end-of-turn) of one conversation."""
    ids, labels = [], []
    for text, labelled in segments(messages):
        piece = tok(text, add_special_tokens=False).input_ids
        ids.extend(piece)
        labels.extend(piece if labelled else [IGNORE] * len(piece))
    return ids, labels


def check_encoding(tok, messages: list[dict]) -> None:
    """Segment-wise tokenisation must equal tokenising the template output in one go."""
    text = tok.apply_chat_template(messages, tokenize=False)
    assert text == "".join(t for t, _ in segments(messages)), "segments differ from the chat template"
    full = tok(text, add_special_tokens=False).input_ids
    ids, _ = encode(tok, messages)
    assert full == ids, "segment-wise tokenisation differs"


# ------------------------------------------------------------------------------------------ batching


def token_budget_batches(lengths: list[int], max_tokens: int, seed: int, bucket: int = 64) -> list[list[int]]:
    """Batches whose padded size (len(batch) * longest) stays under max_tokens, from length-sorted buckets.

    Conversations are sorted by length (ties broken by a seeded permutation), cut into batches greedily, and
    the batch order is shuffled with the same seed, so every configuration sees exactly the same batches.
    """
    rng = np.random.default_rng(seed)
    tie = rng.permutation(len(lengths))
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i] // bucket, tie[i]))
    batches, cur, longest = [], [], 0
    for i in order:
        new_longest = max(longest, lengths[i])
        if cur and new_longest * (len(cur) + 1) > max_tokens:
            batches.append(cur)
            cur, new_longest = [], lengths[i]
        cur.append(i)
        longest = new_longest
    if cur:
        batches.append(cur)
    perm = rng.permutation(len(batches))
    return [batches[j] for j in perm]


def split_batch(batch: list[int], lengths: list[int], max_tokens: int) -> list[list[int]]:
    """Split one micro-batch into consecutive parts whose padded size stays under max_tokens.

    The parts hold exactly the conversations of the batch, so with the loss normalised by the labelled tokens
    of the whole optimizer step the accumulated gradient is the same; only the peak memory goes down.
    """
    rows = sorted(batch, key=lambda i: -lengths[i])
    parts, cur = [], []
    for i in rows:
        if cur and lengths[cur[0]] * (len(cur) + 1) > max_tokens:  # cur[0] is the longest of cur
            parts.append(cur)
            cur = []
        cur.append(i)
    if cur:
        parts.append(cur)
    return parts


def collate(examples: list[tuple[list[int], list[int]]], pad_id: int) -> dict:
    """Right padding for training: padded positions come after the real tokens and carry IGNORE labels.

    On the fused Mamba-2 training path the kernel receives no mask (only the input of in_proj is zeroed),
    so left padding would put a non-zero state (convolution bias) in front of the first real token.
    """
    L = max(len(ids) for ids, _ in examples)
    ids = torch.full((len(examples), L), pad_id, dtype=torch.long)
    labels = torch.full((len(examples), L), IGNORE, dtype=torch.long)
    mask = torch.zeros((len(examples), L), dtype=torch.long)
    for r, (x, y) in enumerate(examples):
        ids[r, : len(x)] = torch.tensor(x)
        labels[r, : len(y)] = torch.tensor(y)
        mask[r, : len(x)] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def assistant_loss(model, batch: dict, reduction: str = "sum") -> tuple[torch.Tensor, int]:
    """Cross-entropy on labelled (assistant) tokens only, computing logits only at those positions.

    Granite divides its logits by config.logits_scaling; the vocabulary has 100k entries, so full
    [b, L, V] logits are never built. Returns (loss sum or mean, number of labelled tokens).
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    out = base.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
    hidden = out.last_hidden_state[:, :-1]
    labels = batch["labels"][:, 1:]
    sel = labels != IGNORE
    h = hidden[sel]
    logits = base.lm_head(h).float() / base.config.logits_scaling
    loss = torch.nn.functional.cross_entropy(logits, labels[sel], reduction=reduction)
    return loss, int(sel.sum())


# ---------------------------------------------------------------------------------------- generation


@torch.no_grad()
def generate(model, tok, conversations: list[list[dict]], max_new_tokens: int, batch_size: int = 16,
             device: str = "cuda") -> list[dict]:
    """Greedy decoding of the next assistant turn of every conversation, in batches with left padding.

    Returns, per conversation, the text cut at the first end-of-turn token, the number of new tokens and
    whether the end-of-turn token was produced before the limit.
    """
    eot = tok.eos_token_id
    prompts = [tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in conversations]
    enc = [tok(p, add_special_tokens=False).input_ids for p in prompts]
    order = sorted(range(len(enc)), key=lambda i: -len(enc[i]))
    results: list[dict | None] = [None] * len(enc)
    model.eval()
    for s in range(0, len(order), batch_size):
        idx = order[s : s + batch_size]
        L = max(len(enc[i]) for i in idx)
        ids = torch.full((len(idx), L), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(idx), L), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, L - len(enc[i]) :] = torch.tensor(enc[i])
            mask[r, L - len(enc[i]) :] = 1
        out = model.generate(
            input_ids=ids.to(device), attention_mask=mask.to(device), max_new_tokens=max_new_tokens,
            do_sample=False, eos_token_id=eot, pad_token_id=tok.pad_token_id,
        )
        new = out[:, L:].cpu()
        for r, i in enumerate(idx):
            row = new[r].tolist()
            finished = eot in row
            cut = row[: row.index(eot)] if finished else [t for t in row if t != tok.pad_token_id]
            results[i] = {
                "text": tok.decode(cut, skip_special_tokens=True),
                "new_tokens": len(cut) + int(finished),
                "finished": finished,
            }
    return results
