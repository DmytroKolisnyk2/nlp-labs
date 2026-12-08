from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch


class MasterAdamW:
    def __init__(self, groups: list[dict], betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0):
        self.pairs: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
        master_groups = []
        for group in groups:
            masters = []
            for p in group["params"]:
                m = p if p.dtype == torch.float32 else p.detach().float().clone().requires_grad_(True)
                self.pairs.append((p, m))
                masters.append(m)
            master_groups.append({"params": masters, "lr": group["lr"], "base_lr": group["lr"]})
        self.optimizer = torch.optim.AdamW(master_groups, betas=betas, eps=eps, weight_decay=weight_decay)

    def set_lr_scale(self, scale: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = group["base_lr"] * scale

    @torch.no_grad()
    def step(self, grad_clip: float | None) -> float:
        for p, m in self.pairs:
            if m is not p:
                m.grad = None if p.grad is None else p.grad.float()
        masters = [m for _, m in self.pairs if m.grad is not None]
        norm = torch.nn.utils.clip_grad_norm_(masters, grad_clip if grad_clip else float("inf"))
        self.optimizer.step()
        for p, m in self.pairs:
            if m is not p:
                p.copy_(m)
            p.grad = None
            m.grad = None
        return float(norm)

    def num_params(self) -> int:
        return sum(p.numel() for p, _ in self.pairs)


def cosine_lr_scale(step: int, total: int, warmup: int, min_ratio: float) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(total - warmup, 1)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


class JsonlLogger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("a")
        self.start = time.time()

    def log(self, **record) -> None:
        record["elapsed_s"] = round(time.time() - self.start, 2)
        self.file.write(json.dumps(record) + "\n")
        self.file.flush()


def peak_memory_gb() -> float:
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
