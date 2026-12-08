from __future__ import annotations

import math

import numpy as np
import torch


def load_fractions(counts: torch.Tensor) -> torch.Tensor:
    return counts / counts.sum(-1, keepdim=True)


def max_vio(counts: torch.Tensor) -> torch.Tensor:
    mean = counts.mean(-1)
    return (counts.max(-1).values - mean) / mean


def normalized_entropy(counts: torch.Tensor) -> torch.Tensor:
    f = load_fractions(counts.double())
    ent = -(f * torch.where(f > 0, f.log(), torch.zeros_like(f))).sum(-1)
    return (ent / math.log(counts.shape[-1])).float()


def random_router_max_vio(num_tokens: int, num_experts: int, top_k: int, reps: int = 50, seed: int = 0) -> dict:
    gen = torch.Generator().manual_seed(seed)
    values = []
    for _ in range(reps):
        counts = torch.zeros(num_experts)
        for start in range(0, num_tokens, 65_536):
            n = min(65_536, num_tokens - start)
            picks = torch.rand(n, num_experts, generator=gen).topk(top_k, dim=-1).indices
            counts += torch.bincount(picks.reshape(-1), minlength=num_experts).float()
        values.append(max_vio(counts).item())
    values = np.array(values)
    return {"num_tokens": num_tokens, "mean": float(values.mean()), "std": float(values.std()), "p95": float(np.percentile(values, 95))}


def topk_jaccard(a: torch.Tensor, b: torch.Tensor, num_experts: int) -> torch.Tensor:
    one_a = torch.zeros(a.shape[0], num_experts, dtype=torch.bool, device=a.device).scatter_(1, a.long(), True)
    one_b = torch.zeros(b.shape[0], num_experts, dtype=torch.bool, device=b.device).scatter_(1, b.long(), True)
    return (one_a & one_b).sum(1).float() / (one_a | one_b).sum(1).float()


class RoutingAccumulator:
    def __init__(self, num_layers: int, num_experts: int, keep_indices_tokens: int = 0):
        self.counts = torch.zeros(num_layers, num_experts, dtype=torch.float64)
        self.lse_sum = torch.zeros(num_layers, dtype=torch.float64)
        self.tokens = 0
        self.keep = keep_indices_tokens
        self.indices: list[torch.Tensor] = []
        self.kept = 0

    @torch.no_grad()
    def add(self, routers) -> None:
        for r in routers:
            idx = r.last["indices"]
            self.counts[r.layer_idx] += torch.bincount(idx.reshape(-1), minlength=r.num_experts).double().cpu()
            self.lse_sum[r.layer_idx] += torch.logsumexp(r.last["logits"].float(), -1).double().sum().cpu()
        self.tokens += routers[0].last["indices"].shape[0]
        if self.kept < self.keep:
            take = min(self.keep - self.kept, routers[0].last["indices"].shape[0])
            self.indices.append(torch.stack([r.last["indices"][:take].to(torch.uint8).cpu() for r in routers]))
            self.kept += take

    def summary(self) -> dict:
        counts = self.counts
        return {
            "tokens": self.tokens,
            "max_vio": max_vio(counts).tolist(),
            "entropy": normalized_entropy(counts).tolist(),
            "lse_mean": (self.lse_sum / max(self.tokens, 1)).tolist(),
            "load_fractions": load_fractions(counts).tolist(),
        }

    def kept_indices(self) -> torch.Tensor:
        return torch.cat(self.indices, dim=1) if self.indices else torch.empty(0)
