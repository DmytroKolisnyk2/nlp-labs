import argparse
import json
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lcmoe.config import load_config, resolve, seed_everything
from lcmoe.gec import chat_example, gec_metrics, load_gec, prompt_ids, source_sentence
from lcmoe.mixlora import (
    apply_lora,
    apply_mixlora,
    lora_params_per_rank,
    mixlora_param_counts,
    set_token_mask,
    trainable_state_dict,
)
from lcmoe.modeling import pick_device, token_nll
from lcmoe.moe_metrics import RoutingAccumulator, max_vio, normalized_entropy
from lcmoe.moe_router import expert_counts, switch_aux_loss, update_expert_bias
from lcmoe.train_utils import JsonlLogger, MasterAdamW, cosine_lr_scale, peak_memory_gb


def build_model(config, variant):
    p3, mx = config["part3"], config["part3"]["mixlora"]
    model = AutoModelForCausalLM.from_pretrained(p3["model"], dtype=torch.bfloat16, attn_implementation="sdpa").to(pick_device())
    counts = mixlora_param_counts(model.config, mx["attn_r"], mx["expert_r"], mx["num_experts"], mx["top_k"])
    per_rank = lora_params_per_rank(model.config)
    info = {"mixlora_total": counts["total"], "mixlora_active": counts["active_per_token"], "lora_params_per_rank": per_rank}
    routers = []
    if variant["type"] == "lora":
        rank = variant["rank"]
        if rank == "param_matched":
            rank = round(counts["total"] / per_rank)
        elif rank == "active_matched":
            rank = round(counts["active_per_token"] / per_rank)
        apply_lora(model, rank, p3["lora_alpha_ratio"] * rank)
        info.update(rank=rank, active_params=rank * per_rank)
    elif variant["type"] == "mixlora":
        routers = apply_mixlora(model, mx["attn_r"], mx["expert_r"], mx["num_experts"], mx["top_k"], p3["lora_alpha_ratio"])
        for r in routers:
            r.use_bias = variant.get("bias_rate", 0.0) > 0
        info.update(mx, active_params=counts["active_per_token"])
    else:
        for p in model.parameters():
            p.requires_grad_(False)
    info["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, routers, info


def batches(examples, order, size):
    for start in range(0, len(order), size):
        yield [examples[i] for i in order[start : start + size]]


def collate(batch, pad_id, device):
    width = max(len(ids) for ids, _ in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for row, (x, y) in enumerate(batch):
        ids[row, : len(x)], labels[row, : len(y)], mask[row, : len(x)] = torch.tensor(x), torch.tensor(y), 1
    return ids.to(device), labels.to(device), mask.to(device)


def sft_loss(model, routers, ids, labels, mask, grad):
    set_token_mask(routers, mask)
    hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    target = labels[:, 1:]
    valid = target != -100
    nll = token_nll(hidden[:, :-1][valid], model.lm_head.weight, target[valid], grad=grad)
    return nll


@torch.no_grad()
def eval_loss_and_routing(model, routers, examples, pad_id, batch_size):
    model.eval()
    acc = RoutingAccumulator(len(routers), routers[0].num_experts) if routers else None
    total, count = 0.0, 0
    for batch in batches(examples, np.arange(len(examples)), batch_size):
        ids, labels, mask = collate(batch, pad_id, model.device)
        nll = sft_loss(model, routers, ids, labels, mask, grad=False)
        total += nll.double().sum().item()
        count += nll.numel()
        if acc:
            acc.add(routers)
    model.train()
    return total / count, acc


@torch.no_grad()
def generate(model, routers, tokenizer, sources, batch_size, max_new_tokens):
    model.eval()
    set_token_mask(routers, None)
    prompts = [prompt_ids(tokenizer, s) for s in sources]
    order = np.argsort([len(p) for p in prompts])
    outputs = [None] * len(prompts)
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        width = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), width), tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, i in enumerate(idx):
            ids[row, width - len(prompts[i]) :] = torch.tensor(prompts[i])
            mask[row, width - len(prompts[i]) :] = 1
        out = model.generate(input_ids=ids.to(model.device), attention_mask=mask.to(model.device), max_new_tokens=max_new_tokens,
                             do_sample=False, pad_token_id=tokenizer.pad_token_id)
        for row, i in enumerate(idx):
            outputs[i] = tokenizer.decode(out[row, width:], skip_special_tokens=True).strip()
    model.train()
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--variant", required=True)
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    p3 = config["part3"]
    variant = {"aux_coef": 0.0, "bias_rate": 0.0, **p3["variants"][args.variant]}
    seed_everything(config["seed"])
    out_dir = resolve("results/part3") / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    log = JsonlLogger(out_dir / "train.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(p3["model"])
    data = load_gec(config)
    model, routers, info = build_model(config, variant)
    print(f"[{args.variant}] {json.dumps(info)}", flush=True)
    tok = {split: [chat_example(tokenizer, s, t, p3["max_len"]) for s, t in zip(df.src, df.tgt)]
           for split, df in data.items() if split != "test"}
    pad = tokenizer.pad_token_id

    train_seconds, step_times = 0.0, []
    if variant["type"] != "none":
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = MasterAdamW([{"params": params, "lr": p3["lr"]}], weight_decay=0.0)
        mb, accum = p3["micro_batch"], p3["grad_accum"]
        steps = p3["epochs"] * len(tok["train"]) // (mb * accum)
        order = np.concatenate([np.random.default_rng(config["seed"] + e).permutation(len(tok["train"]))
                                for e in range(p3["epochs"])])
        micro = list(batches(tok["train"], order, mb))
        model.train()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        for step in range(steps):
            t0 = time.time()
            optimizer.set_lr_scale(cosine_lr_scale(step, steps, p3["warmup"], p3["min_lr_ratio"]))
            counts = torch.zeros(len(routers), routers[0].num_experts, device=model.device) if routers else None
            lm_sum = aux_sum = 0.0
            for m in range(accum):
                ids, labels, mask = collate(micro[step * accum + m], pad, model.device)
                lm = sft_loss(model, routers, ids, labels, mask, grad=True).mean()
                loss = lm
                if routers:
                    aux = switch_aux_loss(routers)
                    loss = loss + variant["aux_coef"] * aux
                    counts += expert_counts(routers)
                    aux_sum += aux.item()
                (loss / accum).backward()
                lm_sum += lm.item()
            grad_norm = optimizer.step(p3["grad_clip"])
            if routers and variant["bias_rate"] > 0:
                update_expert_bias(routers, counts, variant["bias_rate"])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            step_times.append(time.time() - t0)
            record = {"step": step, "loss": lm_sum / accum, "grad_norm": grad_norm, "step_seconds": step_times[-1]}
            if routers:
                mv = max_vio(counts)
                record.update(aux=aux_sum / accum, batch_max_vio_mean=mv.mean().item(), batch_max_vio_max=mv.max().item(),
                              batch_entropy_mean=normalized_entropy(counts).mean().item())
            if (step + 1) % p3["eval_every"] == 0 or step == steps - 1:
                record["val_loss"], _ = eval_loss_and_routing(model, routers, tok["val"], pad, 2 * mb)
                print(f"[{args.variant}] step {step + 1}/{steps} loss {record['loss']:.4f} val {record['val_loss']:.4f} "
                      f"{np.mean(step_times[5:]):.3f}s/step peak {peak_memory_gb():.1f} GB", flush=True)
            log.log(**record)
        train_seconds = time.time() - start
        torch.save(trainable_state_dict(model), out_dir / "trainable.pt")

    val_loss, _ = eval_loss_and_routing(model, routers, tok["val"], pad, 2 * p3["micro_batch"])
    test = data["test"]
    test_tok = [chat_example(tokenizer, s, t, p3["max_len"]) for s, t in zip(test.src, test.tgt)]
    test_loss, acc = eval_loss_and_routing(model, routers, test_tok, pad, 2 * p3["micro_batch"])
    t0 = time.time()
    predictions = generate(model, routers, tokenizer, test.src.tolist(), p3["gen_batch"], p3["max_new_tokens"])
    gen_seconds = time.time() - t0
    sources = [source_sentence(s) for s in test.src]
    result = {
        "variant": args.variant, "settings": variant, **info,
        "metrics": gec_metrics(sources, predictions, test.tgt.tolist()),
        "val_loss": val_loss, "test_loss": test_loss,
        "train_seconds": round(train_seconds, 1),
        "seconds_per_step": float(np.mean(step_times[5:])) if step_times else None,
        "peak_memory_gb": round(peak_memory_gb(), 2), "generation_seconds": round(gen_seconds, 1),
        "n_train": len(tok["train"]), "n_test": len(test),
    }
    if args.variant == "base":
        result["copy_source_metrics"] = gec_metrics(sources, sources, test.tgt.tolist())
    if acc:
        summary = acc.summary()
        result.update(routing_test=summary, max_vio_mean=float(np.mean(summary["max_vio"])),
                      max_vio_max=float(np.max(summary["max_vio"])), entropy_mean=float(np.mean(summary["entropy"])))
    (out_dir / "result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    with (out_dir / "predictions.jsonl").open("w") as f:
        for s, p, t in zip(sources, predictions, test.tgt):
            f.write(json.dumps({"source": s, "prediction": p, "reference": t}, ensure_ascii=False) + "\n")
    print(json.dumps({k: result[k] for k in ("variant", "metrics", "val_loss", "trainable_params", "seconds_per_step",
                                             "peak_memory_gb")} | ({"max_vio_mean": result["max_vio_mean"]} if acc else {}),
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
