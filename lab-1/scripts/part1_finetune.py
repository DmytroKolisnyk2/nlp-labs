import argparse
import json
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model

from lcmoe.config import load_config, resolve, seed_everything
from lcmoe.modeling import efficient_attention, lm_nll, load_model
from lcmoe.rope_scaling import apply_rope_scaling
from lcmoe.train_utils import JsonlLogger, MasterAdamW, cosine_lr_scale, peak_memory_gb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    p1, ft = config["part1"], config["part1"]["finetune"]
    seed_everything(config["seed"])
    out_dir = resolve("checkpoints") / f"part1_{ft['method']}_lora"
    log = JsonlLogger(resolve("results/part1") / f"finetune_{ft['method']}.jsonl")

    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, ft["memory_gb"] * 2**30 / total))

    model, tokenizer = load_model(config["model"], config["dtype"])
    print(json.dumps(apply_rope_scaling(model, ft["method"], p1["scale"])), flush=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora = LoraConfig(r=ft["lora_r"], lora_alpha=ft["lora_alpha"], target_modules=ft["lora_targets"],
                      lora_dropout=0.0, bias="none")
    model = get_peft_model(model, lora)
    norm_names = []
    if ft["train_norms"]:
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.requires_grad_(True)
                norm_names.append(name)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = MasterAdamW([{"params": trainable, "lr": ft["lr"]}], weight_decay=0.0)
    print(f"trainable parameters: {optimizer.num_params():,}", flush=True)

    windows = np.load(resolve(config["data"]["processed"]) / "part1_train.npy", mmap_mode="r")
    order = np.random.default_rng(config["seed"]).permutation(len(windows))
    model.train()
    start = time.time()
    for step in range(ft["steps"]):
        window = windows[order[step % len(order)]][: p1["scale"] * p1["train_len"]]
        ids = torch.from_numpy(np.asarray(window, dtype=np.int64))[None].to(model.device)
        optimizer.set_lr_scale(cosine_lr_scale(step, ft["steps"], ft["warmup"], 0.1))
        with efficient_attention():
            loss = lm_nll(model.base_model.model, ids, grad=True).mean()
        loss.backward()
        grad_norm = optimizer.step(1.0)
        tokens = (step + 1) * ids.shape[1]
        log.log(step=step, loss=loss.item(), grad_norm=grad_norm, tokens=tokens,
                tokens_per_s=round(tokens / (time.time() - start), 1), peak_gb=round(peak_memory_gb(), 2))
        if step % 10 == 0:
            print(f"step {step} loss {loss.item():.4f} peak {peak_memory_gb():.1f} GB "
                  f"{tokens / (time.time() - start):.0f} tok/s", flush=True)

    model.save_pretrained(out_dir)
    prefix = "base_model.model."
    norms = {name[len(prefix):]: p.detach().cpu() for name, p in model.named_parameters() if name in norm_names}
    torch.save(norms, out_dir / "norms.pt")
    summary = {"method": ft["method"], "steps": ft["steps"], "tokens": ft["steps"] * p1["scale"] * p1["train_len"],
               "trainable_params": optimizer.num_params(), "train_seconds": round(time.time() - start, 1),
               "peak_memory_gb": round(peak_memory_gb(), 2), "memory_cap_gb": ft["memory_gb"],
               "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
