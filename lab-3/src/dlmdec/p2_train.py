"""Part 2: the backbone with LoRA, training of R1-R3 and scoring of every readout.

Precision (the T4 recipe, used on every GPU): backbone in fp16, LoRA and head weights in fp32, fp16 autocast and a
GradScaler. Embeddings (tied with the output layer) and all base weights stay frozen.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .readouts import Heads, Tok, build, collate, loss, scores


def load_backbone(name: str, dtype: str = "float16", device: str = "cuda"):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=getattr(torch, dtype), attn_implementation="sdpa")
    return model.to(device).eval(), tok


def add_lora(model, c: dict):
    cfg = LoraConfig(r=c["rank"], lora_alpha=c["alpha"], lora_dropout=c["dropout"], target_modules=c["targets"],
                     bias="none")
    return get_peft_model(model, cfg)  # adapter weights are created in fp32 (autocast_adapter_dtype)


def parts(model):
    """(Qwen3Model with any LoRA layers inside, output-layer weight)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model, base.lm_head.weight


def batches(recs: list[dict], bs: int):
    for i in range(0, len(recs), bs):
        yield recs[i : i + bs]


def make_batch(readout, tok, ids: Tok, recs, device, dtype):
    seqs = [build(readout, tok, ids, r) for r in recs]
    return collate(seqs, [r["gold"] for r in recs], tok.pad_token_id, dtype=dtype, device=device), seqs


def train(readout: str, model, tok, recs: list[dict], c: dict, seed: int, log=print) -> tuple[Heads, dict]:
    """One epoch over `recs` in the given order. Returns the heads and a training record (loss curve, gradient
    checks, time)."""
    dev = next(model.parameters()).device
    torch.manual_seed(seed)
    hidden_size = model.config.hidden_size
    heads = Heads(hidden_size, c["pointer_dim"], seed=seed).to(dev)
    ids = Tok.of(tok)
    backbone, lm_w = parts(model)
    lora = [p for n, p in model.named_parameters() if "lora_" in n]
    for p in lora:
        p.requires_grad_(True)
    hp = list(heads.parameters()) if readout in ("R1", "R2") else []
    if readout == "R1":
        hp = [heads.w]
    elif readout == "R2":
        hp = list(heads.wq.parameters()) + list(heads.wk.parameters())
    params = [{"params": lora, "lr": c["lr"]}] + ([{"params": hp, "lr": c["head_lr"]}] if hp else [])
    opt = torch.optim.AdamW(params, weight_decay=c["weight_decay"], betas=tuple(c["betas"]))
    steps = math.ceil(len(recs) / c["batch_size"])
    warm = max(1, round(c["warmup_frac"] * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    model.train()
    if c.get("gradient_checkpointing"):
        # recompute each layer in the backward pass (no reentrant autograd, so the LoRA gradients reach every layer
        # with frozen embeddings); same gradients, less activation memory
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    curve, checks, first_ok = [], {}, None
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad] + [(f"head.{n}", p) for n, p in
                                                                             heads.named_parameters() if any(p is q for q in hp)]
    t0 = time.perf_counter()
    for step, chunk in enumerate(batches(recs, c["batch_size"])):
        b, _ = make_batch(readout, tok, ids, chunk, dev, torch.float16 if dev.type == "cuda" else torch.float32)
        qt = [r["qtype"] for r in chunk]
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            z, _ = scores(readout, backbone, lm_w, heads, b, ids, qt)
        l = loss(readout, z.float(), b, qt)
        opt.zero_grad(set_to_none=True)
        scaler.scale(l).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for g in params for p in g["params"]], c["grad_clip"])
        scale_before = scaler.get_scale()
        # gradient checks: at the first step the scaler does not skip, every lora_B and head weight has a finite
        # non-zero gradient (lora_A is exactly zero there, because lora_B starts at zero); at the next step that the
        # scaler does not skip either (the first applied update has changed lora_B by then), every lora_A does too
        finite = all(p.grad is None or torch.isfinite(p.grad).all() for _, p in named)
        if finite and first_ok is None:
            first_ok = step
            checks["first_step"] = step
            checks["lora_B_and_heads_nonzero"] = all(
                p.grad is not None and bool(torch.isfinite(p.grad).all()) and float(p.grad.abs().max()) > 0
                for n, p in named if "lora_B" in n or n.startswith("head."))
            checks["lora_A_zero_at_first_step"] = all(
                p.grad is None or float(p.grad.abs().max()) == 0 for n, p in named if "lora_A" in n)
        elif finite and first_ok is not None and "lora_A_nonzero_next_step" not in checks:
            checks["next_step"] = step
            checks["lora_A_nonzero_next_step"] = all(
                p.grad is not None and bool(torch.isfinite(p.grad).all()) and float(p.grad.abs().max()) > 0
                for n, p in named if "lora_A" in n)
        scaler.step(opt)
        scaler.update()
        sched.step()
        curve.append({"step": step, "loss": float(l), "scale": scale_before, "skipped": not finite})
        if step % c["log_every"] == 0 or step == steps - 1:
            log(f"  {readout} step {step}/{steps} loss {float(l):.4f} lr {sched.get_last_lr()[0]:.2e} "
                f"{time.perf_counter() - t0:.0f}s")
    model.eval()
    if c.get("gradient_checkpointing"):
        model.gradient_checkpointing_disable()
    n_lora = sum(p.numel() for p in lora)
    n_head = sum(p.numel() for p in hp)
    return heads, {"steps": steps, "curve": curve, "grad_checks": checks, "seconds": time.perf_counter() - t0,
                   "trainable": {"lora": n_lora, "head": n_head, "total": n_lora + n_head}}


@torch.no_grad()
def evaluate(readout: str, model, tok, heads, recs: list[dict], bs: int) -> dict:
    """Raw scores of every decision (temperature is applied later): z [N, 8] (-inf padded), gold, number of
    options, prefill length, and for R0 the probability mass on the option tokens."""
    dev = next(model.parameters()).device
    ids = Tok.of(tok)
    backbone, lm_w = parts(model)
    Z, mass, lens = [], [], []
    for chunk in batches(recs, bs):
        b, _ = make_batch(readout, tok, ids, chunk, dev, torch.float16 if dev.type == "cuda" else torch.float32)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            z, m = scores(readout, backbone, lm_w, heads, b, ids, [r["qtype"] for r in chunk])
        zz = torch.full((len(chunk), 8), -np.inf)
        zz[:, : z.shape[1]] = z.float().cpu()
        Z.append(zz)
        if m is not None:
            mass.append(m.float().cpu())
        lens += b.lengths
    out = {"z": torch.cat(Z).numpy(), "gold": np.array([r["gold"] for r in recs]),
           "n_opts": np.array([len(r["options"]) for r in recs]), "prefill": np.array(lens),
           "qtype": np.array([r["qtype"] for r in recs]), "id": np.array([r["id"] for r in recs])}
    if mass:
        out["option_mass"] = torch.cat(mass).numpy()
    return out
