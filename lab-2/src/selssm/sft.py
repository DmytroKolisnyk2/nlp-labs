"""Model loading, LoRA set-up and evaluation helpers for the Part 2 chat fine-tuning (Granite-4.0-H, fp16)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import torch

from .chat import assistant_loss, collate, generate, token_budget_batches


def read_jsonl(path, limit: int | None = None) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_model(name: str, adapter: str | None = None, device: str = "cuda"):
    """Load a Granite checkpoint explicitly in fp16 (the checkpoints are stored in bf16, which a T4 lacks)."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to(device)
    assert model.dtype == torch.float16, model.dtype
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        for n, p in model.named_parameters():
            if "lora_" in n:
                assert p.dtype == torch.float32, (n, p.dtype)
    model.eval()
    return model


def lora_modules(model) -> list[tuple[str, torch.nn.Module]]:
    """The PEFT LoRA layers of a model (each wraps one target Linear)."""
    return [(n, m) for n, m in model.named_modules() if hasattr(m, "lora_A") and len(getattr(m, "lora_A", {})) > 0]


def add_lora(model, target_regex: str, r: int, alpha: int, dropout: float):
    """Wrap the frozen fp16 base with fp32 LoRA adapters on the modules whose full name matches the regex."""
    from peft import LoraConfig, get_peft_model

    names = [n for n, _ in model.named_modules() if re.fullmatch(target_regex, n)]
    assert names, f"no module matches {target_regex}"
    assert not any(n.endswith("out_proj") for n in names), "LoRA on out_proj is ignored by the fused Mamba-2 kernel"
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=target_regex, bias="none",
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg, autocast_adapter_dtype=True)
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()  # fp32 adapter weights (GradScaler unscales into fp32 grads)
    assert len(lora_modules(model)) == len(names)
    return model, names


def count_params(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "trainable_pct": round(100 * trainable / total, 4)}


def adapter_grad_status(model) -> dict:
    """Per adapter: is the gradient of lora_A / lora_B finite and non-zero (call after scaler.unscale_)."""
    out = {}
    for name, m in lora_modules(model):
        st = {}
        for part in ("lora_A", "lora_B"):
            g = getattr(m, part)["default"].weight.grad
            st[part] = bool(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0)
        out[name] = st
    return out


def cuda_kernels_launched(fn):
    """Run fn under the PyTorch profiler; return its result and the count of every CUDA kernel it launched."""
    from collections import Counter

    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        result = fn()
        torch.cuda.synchronize()
    names = Counter(e.name for e in prof.events() if e.device_type.name == "CUDA")
    return result, dict(sorted(names.items()))


def fused_mamba2_evidence(launched: dict, n_layers: int) -> dict:
    """Which Mamba-2 path a training micro-batch took, from the kernels it launched.

    The fused training function of mamba-ssm (mamba_split_conv1d_scan_combined) runs the gated RMSNorm as a
    Triton kernel (_layer_norm_fwd_1pass_kernel) and the SSD backward kernels once per Mamba-2 layer; the
    unfused path of transformers runs the gated norm in PyTorch, and the PyTorch fallback launches none of these.
    """
    def count(sub):
        return sum(v for k, v in launched.items() if sub in k)

    ev = {
        "gated_rmsnorm_triton_fwd": count("_layer_norm_fwd_1pass_kernel"),
        "ssd_chunk_scan_fwd": count("_chunk_scan_fwd_kernel"),
        "ssd_chunk_scan_bwd_dx": count("_chunk_scan_chunk_state_bwd_dx_kernel"),
        "causal_conv1d_fwd": count("causal_conv1d") - count("causal_conv1d_channellast_bwd") - count("causal_conv1d_bwd"),
        "causal_conv1d_bwd": count("causal_conv1d_channellast_bwd") + count("causal_conv1d_bwd"),
        "mamba2_layers": n_layers,
    }
    # >= because Triton autotuning launches extra kernels the first time a configuration is seen
    ev["fused_training_path"] = ev["gated_rmsnorm_triton_fwd"] >= n_layers and ev["ssd_chunk_scan_bwd_dx"] >= n_layers
    return ev


def lr_at(step: int, total: int, warmup: int, lr: float, min_ratio: float) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))


@torch.no_grad()
def val_loss(model, rows: list[dict], pad_id: int, max_tokens: int = 16384, device: str = "cuda") -> dict:
    """Mean cross-entropy over the assistant tokens of the validation conversations (same mask as training)."""
    was = model.training
    model.eval()
    batches = token_budget_batches([len(r["input_ids"]) for r in rows], max_tokens, seed=0)
    total, n = 0.0, 0
    for b in batches:
        batch = collate([(rows[i]["input_ids"], rows[i]["labels"]) for i in b], pad_id)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.float16):
            loss, k = assistant_loss(model, batch, "sum")
        total += float(loss)
        n += k
    model.train(was)
    return {"loss": total / n, "tokens": n, "conversations": len(rows)}


def run_conversation(model, tok, user_turns: list[str], max_new_tokens: int) -> list[dict]:
    """Chat with scripted user turns: each answer (cut at its end-of-turn token) goes back into the history."""
    history, out = [], []
    for u in user_turns:
        history.append({"role": "user", "content": u})
        r = generate(model, tok, [history], max_new_tokens, batch_size=1)[0]
        history.append({"role": "assistant", "content": r["text"]})
        out.append({"user": u, "assistant": r["text"], "new_tokens": r["new_tokens"], "finished": r["finished"]})
    return out
