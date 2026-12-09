"""Part 2: LoRA SFT of Granite-4.0-H-1B-Base on chat data, loss on assistant tokens only.

Frozen fp16 base, fp32 LoRA weights, fp16 autocast with a GradScaler. Both target-module configurations use
the same rank, data, batches (token-budget batches with length bucketing and a fixed seed), number of steps
and seed. The Mamba-2 layers run the fused training kernel (mamba_split_conv1d_scan_combined); the kernel call
counter is checked on the first micro-batch.

  python scripts/part2_sft.py --lora a                 # full run
  python scripts/part2_sft.py --lora a --steps 20 --out results/part2/timing_a    # timing run
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from selssm import kernels
from selssm.chat import IGNORE, assistant_loss, collate, load_tokenizer, split_batch, token_budget_batches
from selssm.common import git_rev, gpu_info, load_config, seed_all, write_json
from selssm.sft import (adapter_grad_status, add_lora, count_params, cuda_kernels_launched,
                        fused_mamba2_evidence, load_model, lr_at, read_jsonl, val_loss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--lora", choices=["a", "b"], required=True)
    ap.add_argument("--steps", type=int, default=None, help="stop after this many optimizer steps (timing run)")
    ap.add_argument("--smol", type=int, default=None, help="override the number of smol-smoltalk conversations")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)["part2"]
    sft = cfg["sft"]
    n_smol = args.smol or sft["smol_conversations"]
    out = Path(args.out or f"results/part2/sft_{args.lora}")
    out.mkdir(parents=True, exist_ok=True)
    seed_all(sft["seed"])
    assert kernels.load(), "mamba-ssm / causal-conv1d kernels are required for training"
    kernels.install_mamba2_counters()
    print(kernels.status(), flush=True)
    # hold the run to a T4's 16 GB on a larger GPU: an allocation past the cap fails with an out-of-memory error
    cap_gb = sft.get("memory_cap_gb")
    if cap_gb:
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap_gb / total))

    # ------------------------------------------------------------------ data
    d = Path(cfg["data"]["processed"])
    smol = read_jsonl(d / "train_smol.jsonl", limit=n_smol)
    assert len(smol) == n_smol, f"pool has only {len(smol)} conversations"
    train = smol + read_jsonl(d / "train_everyday.jsonl")
    val = read_jsonl(d / "val.jsonl")
    assert not {r["id"] for r in train} & {r["id"] for r in val}
    lengths = [len(r["input_ids"]) for r in train]
    batches = token_budget_batches(lengths, sft["max_batch_tokens"], seed=sft["seed"])
    accum = sft["grad_accum"]
    groups = [batches[i : i + accum] for i in range(0, len(batches), accum)]
    total_steps = len(groups)
    run_steps = min(args.steps or total_steps, total_steps)
    warmup = max(1, round(sft["warmup_ratio"] * total_steps))
    eval_every = max(1, total_steps // sft["val_points"])
    data_info = {
        "smol_conversations": len(smol), "everyday_conversations": len(train) - len(smol),
        "tokens": int(sum(lengths)), "assistant_tokens": int(sum(sum(t != IGNORE for t in r["labels"]) for r in train)),
        "micro_batches": len(batches), "optimizer_steps": total_steps, "run_steps": run_steps, "warmup": warmup,
        "padded_tokens": int(sum(len(b) * max(lengths[i] for i in b) for b in batches)),
    }
    print(data_info, flush=True)

    # ------------------------------------------------------------------ model
    tok = load_tokenizer(cfg["base_model"])
    model = load_model(cfg["base_model"])
    model.config.use_cache = False
    conf = sft["configs"][args.lora]
    split = conf.get("split_tokens")  # micro-batches are processed in parts of at most this many padded tokens
    model, targets = add_lora(model, conf["target_modules"], sft["lora_r"], sft["lora_alpha"], sft["lora_dropout"])
    if sft.get("gradient_checkpointing"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = count_params(model)
    print(args.lora, len(targets), "target modules", params, flush=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert all(p.dtype == torch.float32 for p in trainable)
    opt = torch.optim.AdamW(trainable, lr=sft["lr"], betas=tuple(sft["betas"]), weight_decay=sft["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")

    def evaluate(step):
        t = time.time()
        torch.cuda.reset_peak_memory_stats()
        r = val_loss(model, val, tok.pad_token_id, sft["val_batch_tokens"])
        r.update(step=step, seconds=round(time.time() - t, 1),
                 peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        torch.cuda.reset_peak_memory_stats()  # the training peak below excludes validation
        print("val", r, flush=True)
        return r

    curve = [evaluate(0)]
    train_peak = 0
    log = open(out / "train.jsonl", "w")
    grad_check = {"passed_at_step": None}
    step_times, step_tokens, skipped = [], [], 0
    real_tokens = padded_tokens = 0
    t_start = time.time()
    model.train()
    for step in range(run_steps):
        torch.cuda.synchronize()
        t0 = time.time()
        lr = lr_at(step, total_steps, warmup, sft["lr"], sft["min_lr_ratio"])
        for g in opt.param_groups:
            g["lr"] = lr
        group = groups[step]
        n_lab = sum(sum(t != IGNORE for t in train[i]["labels"][1:]) for b in group for i in b)
        loss_sum, tok_step, pad_step = 0.0, 0, 0
        parts = [p for b in group for p in (split_batch(b, lengths, split) if split else [b])]
        for mb, b in enumerate(parts):
            batch = collate([(train[i]["input_ids"], train[i]["labels"]) for i in b], tok.pad_token_id)
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            def fwd_bwd():
                with torch.autocast("cuda", dtype=torch.float16):
                    loss, k = assistant_loss(model, batch, "sum")
                scaler.scale(loss / n_lab).backward()
                return loss

            if step == 0 and mb == min(1, len(parts) - 1):
                # evidence of the kernel path: the CUDA kernels launched by one micro-batch (the second one, so that
                # Triton's autotuning launches of the first micro-batch are not counted)
                loss, launched = cuda_kernels_launched(fwd_bwd)
                evidence = fused_mamba2_evidence(launched, n_layers=36)
                print("kernel evidence, one micro-batch:", evidence, flush=True)
                write_json(out / "kernels_one_microbatch.json",
                           {"step": step, "micro_batch": mb, "padded_tokens": int(batch["input_ids"].numel()),
                            "evidence": evidence, "all_cuda_kernels": launched})
                assert evidence["fused_training_path"], "the fused Mamba-2 training kernel did not run"
            else:
                loss = fwd_bwd()
            loss_sum += float(loss)
            tok_step += int(batch["attention_mask"].sum())
            pad_step += batch["input_ids"].numel()
        scaler.unscale_(opt)
        if grad_check["passed_at_step"] is None:
            st = adapter_grad_status(model)
            ok_a = sum(v["lora_A"] for v in st.values())
            ok_b = sum(v["lora_B"] for v in st.values())
            grad_check.setdefault("history", []).append({"step": step + 1, "lora_A_nonzero": ok_a,
                                                          "lora_B_nonzero": ok_b, "modules": len(st)})
            if ok_a == ok_b == len(st):
                grad_check["passed_at_step"] = step + 1
            elif step + 1 >= 20:
                grad_check["zero_grad_modules"] = [n for n, v in st.items() if not (v["lora_A"] and v["lora_B"])]
                write_json(out / "adapter_grad_check.json", grad_check)
                raise RuntimeError("some adapters receive no gradient")
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, sft["grad_clip"]))
        scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        skip = scaler.get_scale() < scale
        skipped += int(skip)
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.time() - t0
        step_times.append(dt)
        step_tokens.append(tok_step)
        train_peak = max(train_peak, torch.cuda.max_memory_allocated())
        real_tokens += tok_step
        padded_tokens += pad_step
        rec = {"step": step + 1, "loss": loss_sum / n_lab, "assistant_tokens": n_lab, "tokens": tok_step,
               "padded_tokens": pad_step, "lr": lr, "grad_norm": gnorm, "scale": scale, "skipped": bool(skip),
               "sec": round(dt, 3)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step < 5 or (step + 1) % sft["log_every"] == 0:
            print(rec, flush=True)
        if (step + 1) % eval_every == 0 and step + 1 < run_steps:
            curve.append(evaluate(step + 1))
            write_json(out / "curve.json", curve)
    train_seconds = time.time() - t_start
    peak = {"train_max_allocated_gb": round(train_peak / 2**30, 2),
            "max_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
            "cap_gb": cap_gb}
    if args.steps is None or run_steps > 20:
        curve.append(evaluate(run_steps))
    write_json(out / "curve.json", curve)
    write_json(out / "adapter_grad_check.json", grad_check)
    if args.steps is None:
        model.save_pretrained(out / "adapter")

    first = 2 if len(step_times) > 4 else 0  # the first steps include Triton autotuning
    steady = step_times[first:]
    result = {
        "lora": args.lora, "target_modules": conf["target_modules"], "n_target_modules": len(targets),
        "params": params, "data": data_info, "hyperparameters": sft, "steps_done": run_steps,
        "sec_per_step_median": float(np.median(steady)), "sec_per_step_mean": float(np.mean(steady)),
        "first_step_sec": step_times[0], "train_seconds": round(train_seconds, 1),
        "tokens_per_sec": sum(step_tokens[first:]) / sum(steady),
        "tokens_per_sec_all_steps": real_tokens / sum(step_times),
        "padded_tokens_per_sec_all_steps": padded_tokens / sum(step_times),
        "skipped_steps": skipped, "peak_memory": peak, "val_curve": curve, "adapter_grad_check": grad_check,
        "kernels": kernels.status(), "gpu": gpu_info(), "git": git_rev(), "argv": sys.argv,
    }
    write_json(out / "result.json", result)
    print(json.dumps({k: result[k] for k in ("sec_per_step_median", "tokens_per_sec", "skipped_steps", "peak_memory",
                                             "train_seconds")}), flush=True)


if __name__ == "__main__":
    main()
