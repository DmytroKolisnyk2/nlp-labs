from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(name: str, dtype: str = "bfloat16", device: torch.device | None = None, **kwargs):
    device = device or pick_device()
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=getattr(torch, dtype), attn_implementation="sdpa", **kwargs
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(name)
    return model, tokenizer


def efficient_attention():
    if not torch.cuda.is_available():
        return contextlib.nullcontext()
    return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])


def _chunk_nll(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits = F.linear(hidden, weight).float()
    return F.cross_entropy(logits, labels, reduction="none", ignore_index=-100)


def token_nll(
    hidden: torch.Tensor, lm_head_weight: torch.Tensor, labels: torch.Tensor, chunk: int = 2048, grad: bool = False
) -> torch.Tensor:
    out = []
    for start in range(0, hidden.shape[0], chunk):
        h, y = hidden[start : start + chunk], labels[start : start + chunk]
        if grad:
            out.append(checkpoint(_chunk_nll, h, lm_head_weight, y, use_reentrant=False))
        else:
            out.append(_chunk_nll(h, lm_head_weight, y))
    return torch.cat(out)


def lm_nll(model, input_ids: torch.Tensor, chunk: int = 2048, grad: bool = False) -> torch.Tensor:
    hidden = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
    b, t, d = hidden.shape
    nll = token_nll(
        hidden[:, :-1].reshape(-1, d), model.lm_head.weight, input_ids[:, 1:].reshape(-1), chunk=chunk, grad=grad
    )
    return nll.view(b, t - 1)


def bits_per_byte(total_nll_nats: float, total_bytes: int) -> float:
    return total_nll_nats / (math.log(2) * total_bytes)
