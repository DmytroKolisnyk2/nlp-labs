"""Perplexity and bits per byte from totals over a whole document sample (Part 1)."""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F


def lm_nll(model, input_ids: torch.Tensor, chunk: int = 8192) -> torch.Tensor:
    """Per-position next-token NLL (nats, fp32) of a Mamba causal LM: shape (b, L-1).

    The vocabulary projection runs in chunks of `chunk` positions so that [b, L, 50k] fp32 logits are
    never materialised at once.
    """
    hidden = model.backbone(input_ids=input_ids, use_cache=False).last_hidden_state  # (b, L, H)
    hidden = hidden[:, :-1].reshape(-1, hidden.shape[-1])
    labels = input_ids[:, 1:].reshape(-1)
    out = torch.empty(labels.shape[0], device=hidden.device, dtype=torch.float32)
    for s in range(0, labels.shape[0], chunk):
        logits = model.lm_head(hidden[s : s + chunk]).float()
        out[s : s + chunk] = F.cross_entropy(logits, labels[s : s + chunk], reduction="none")
    return out.view(input_ids.shape[0], -1)


@torch.no_grad()
def evaluate_docs(
    model,
    docs: list[np.ndarray],
    byte_len: np.ndarray,
    eos_id: int,
    batch_tokens: int = 65536,
    device: str = "cuda",
) -> dict:
    """Score every token of every document, each document preceded by the end-of-text token.

    Documents are right-padded within a batch (padding comes after the real tokens of a causal model and
    its positions are dropped), sorted by length to reduce padding. Returns totals and the two metrics:
    perplexity = exp(total NLL / predicted tokens), bits per byte = total NLL / ln 2 / UTF-8 bytes.
    """
    was_training = model.training
    model.eval()
    order = np.argsort([-len(d) for d in docs], kind="stable")
    nll_sum, n_tok, n_bytes = 0.0, 0, 0
    t0 = time.time()
    i = 0
    while i < len(order):
        L = len(docs[order[i]]) + 1
        bs = max(1, batch_tokens // L)
        idx = order[i : i + bs]
        i += bs
        ids = torch.zeros(len(idx), L, dtype=torch.long)
        mask = torch.zeros(len(idx), L - 1, dtype=torch.bool)
        ids[:, 0] = eos_id
        for row, j in enumerate(idx):
            d = torch.from_numpy(docs[j].astype(np.int64))
            ids[row, 1 : 1 + len(d)] = d
            mask[row, : len(d)] = True
            n_bytes += int(byte_len[docs[j]].sum())
        ids, mask = ids.to(device), mask.to(device)
        nll = lm_nll(model, ids)
        nll_sum += float(nll[mask].double().sum())
        n_tok += int(mask.sum())
    model.train(was_training)
    return {
        "nll_total": nll_sum,
        "tokens": n_tok,
        "bytes": n_bytes,
        "docs": len(docs),
        "loss": nll_sum / n_tok,
        "perplexity": math.exp(nll_sum / n_tok),
        "bits_per_byte": nll_sum / math.log(2) / n_bytes,
        "seconds": round(time.time() - t0, 1),
    }


@torch.no_grad()
def packed_loss(model, seqs: np.ndarray, batch: int = 16, device: str = "cuda") -> float:
    """Mean next-token loss over packed sequences (the fixed validation sample of the recovery curves)."""
    was_training = model.training
    model.eval()
    tot, n = 0.0, 0
    for s in range(0, len(seqs), batch):
        ids = torch.from_numpy(seqs[s : s + batch].astype(np.int64)).to(device)
        nll = lm_nll(model, ids)
        tot += float(nll.double().sum())
        n += nll.numel()
    model.train(was_training)
    return tot / n
