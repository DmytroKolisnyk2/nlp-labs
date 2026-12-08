"""Part 1, item 7: recovery training of one selection variant.

Every variant (and V4, the control) is trained on the same packed train-split sequences in the same order
(a permutation fixed by --seed), with the same token budget and hyperparameters. All parameters are trained
except the frozen zero dt_proj.weight of a static delta (static rows of x_proj were removed by the surgery).
fp32 master weights, fp16 autocast and a GradScaler (the T4 recipe of the assignment). The fused kernel path
is required; kernel call counts and the time per step are logged as evidence.
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from selssm import kernels

kernels.load()
kernels.install_counters()

from transformers import AutoTokenizer, MambaForCausalLM  # noqa: E402

from selssm.common import gpu_info, load_config, seed_all, write_json  # noqa: E402
from selssm.data import load_docs, token_byte_lengths  # noqa: E402
from selssm.metrics import evaluate_docs, packed_loss  # noqa: E402
from selssm.selection import Calibration, apply_variant, count_parameters, mamba_mixers  # noqa: E402

NO_DECAY = ("A_log", "D", "B_static", "C_static")


def param_groups(model, wd):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() < 2 or name.split(".")[-1] in NO_DECAY:
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def lr_at(step, r):
    if step < r["warmup"]:
        return r["lr"] * (step + 1) / r["warmup"]
    t = (step - r["warmup"]) / max(1, r["steps"] - r["warmup"])
    lo = r["lr"] * r["min_lr_ratio"]
    return lo + 0.5 * (r["lr"] - lo) * (1 + math.cos(math.pi * t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["V1", "V2", "V3", "V4"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="results/part1/runs")
    ap.add_argument("--steps", type=int, default=None, help="override (timing checks only)")
    args = ap.parse_args()
    cfg = load_config(args.config)["part1"]
    r = dict(cfg["recovery"])
    if args.steps:
        r["steps"] = args.steps
    out = Path(args.out) / f"{args.variant}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    data = Path(cfg["data"]["processed"])
    seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert kernels.available(), "fused kernels are required for training"

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    byte_len = np.concatenate([token_byte_lengths(tok), np.zeros(65536 - len(tok), np.int32)])
    eos = tok.eos_token_id
    calib = Calibration.from_state_dict(torch.load("results/part1/calibration.pt"))
    model = MambaForCausalLM.from_pretrained(cfg["model"], dtype=torch.float32).cuda()
    model = apply_variant(model, args.variant, calib).train()
    params = count_parameters(model)

    opt = torch.optim.AdamW(param_groups(model, r["weight_decay"]), lr=r["lr"], betas=tuple(r["betas"]), fused=True)
    scaler = torch.amp.GradScaler("cuda")
    pool = np.load(data / "train_pool.npy", mmap_mode="r")
    gbs = r["micro_batch"] * r["grad_accum"]
    order = np.random.default_rng(args.seed).permutation(len(pool))[: r["steps"] * gbs]
    assert len(order) == r["steps"] * gbs, "train pool too small"
    val = np.load(data / "val_curve.npy")
    seq_tokens = pool.shape[1]
    print({"variant": args.variant, "seed": args.seed, "params": params, "tokens": len(order) * seq_tokens,
           "gpu": gpu_info(), "kernels": kernels.status()}, flush=True)

    log = open(out / "train.jsonl", "w")
    curve = [{"step": 0, "tokens": 0, "val_loss": packed_loss(model, val)}]
    print(curve[-1], flush=True)
    t_start = time.time()
    t_last, tok_last = time.time(), 0
    skipped = 0
    first_step_calls = None
    torch.cuda.reset_peak_memory_stats()
    for step in range(r["steps"]):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, r)
        kernels.reset_counters()
        loss_acc = 0.0
        for micro in range(r["grad_accum"]):
            idx = order[(step * r["grad_accum"] + micro) * r["micro_batch"] : (step * r["grad_accum"] + micro + 1) * r["micro_batch"]]
            x = torch.from_numpy(pool[np.sort(idx)].astype(np.int64)).cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=x, use_cache=False).logits
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
            scaler.scale(loss / r["grad_accum"]).backward()
            loss_acc += loss.item() / r["grad_accum"]
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), r["grad_clip"]).item()
        scale_before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() < scale_before:
            skipped += 1
        opt.zero_grad(set_to_none=True)
        if step == 0:
            first_step_calls = kernels.snapshot()
            assert first_step_calls.get("mixer.fused_train", 0) == 24 * r["grad_accum"], first_step_calls
            assert first_step_calls.get("selective_scan_cuda.bwd", 0) == 24 * r["grad_accum"], first_step_calls
        if (step + 1) % r["log_every"] == 0 or step == 0:
            torch.cuda.synchronize()
            now = time.time()
            done = (step + 1) * gbs * seq_tokens
            rec = {"step": step + 1, "tokens": done, "loss": round(loss_acc, 4), "grad_norm": round(gnorm, 3),
                   "lr": opt.param_groups[0]["lr"], "scale": scaler.get_scale(), "skipped": skipped,
                   "tok_per_s": round((done - tok_last) / (now - t_last)), "elapsed": round(now - t_start)}
            t_last, tok_last = now, done
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if (step + 1) % (r["log_every"] * 5) == 0 or step == 0:
                print(rec, flush=True)
        if (step + 1) % r["eval_every"] == 0 or step + 1 == r["steps"]:
            curve.append({"step": step + 1, "tokens": (step + 1) * gbs * seq_tokens, "val_loss": packed_loss(model, val)})
            print(curve[-1], flush=True)
            write_json(out / "curve.json", curve)
    train_time = time.time() - t_start
    peak = torch.cuda.max_memory_allocated() / 2**30

    final = {}
    for lang, f in (("en", "eval_en.npz"), ("uk", "eval_uk.npz")):
        kernels.reset_counters()
        final[lang] = evaluate_docs(model, load_docs(data / f), byte_len, eos, batch_tokens=cfg["eval_batch_tokens"])
        final[lang]["kernel_calls"] = kernels.snapshot()
        print(lang, final[lang], flush=True)
    # static parameters after training: how far they moved from the calibration means
    drift = {}
    for i, m in enumerate(mamba_mixers(model)):
        for q in ("B", "C"):
            if hasattr(m, f"{q}_static"):
                P = getattr(m, f"{q}_static").detach().float().cpu()
                init = getattr(calib, q)[i].expand_as(P)
                drift.setdefault(q, []).append(((P - init).norm() / init.norm()).item())
    write_json(out / "result.json", {
        "variant": args.variant, "seed": args.seed, "params": params, "hparams": r,
        "train_tokens": len(order) * seq_tokens, "train_seconds": round(train_time, 1),
        "sec_per_step": round(train_time / r["steps"], 3), "peak_memory_gb": round(peak, 2),
        "skipped_steps": skipped, "kernel_calls_first_step": first_step_calls, "gpu": gpu_info(),
        "kernels": kernels.status(), "curve": curve, "eval": final, "static_param_rel_change": drift,
    })


if __name__ == "__main__":
    main()
