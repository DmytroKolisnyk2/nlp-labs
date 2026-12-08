import argparse
import json
import time

import numpy as np
import torch

from lcmoe.config import load_config, resolve, seed_everything
from lcmoe.modeling import lm_nll, load_model
from lcmoe.moe_metrics import max_vio, normalized_entropy, topk_jaccard
from lcmoe.moe_router import expert_counts, install_routers, router_z_loss, switch_aux_loss, update_expert_bias
from lcmoe.part2 import evaluate_lm_and_routing, select_trainable
from lcmoe.train_utils import JsonlLogger, MasterAdamW, cosine_lr_scale, peak_memory_gb


def batch_ids(train, order, step, micro, p2, device):
    mb = p2["micro_batch"]
    start = (step * p2["grad_accum"] + micro) * mb
    rows = order[np.arange(start, start + mb) % len(order)]
    return torch.from_numpy(np.asarray(train[np.sort(rows)], dtype=np.int64)).to(device)


def check_aux_loss_is_live(model, routers, ids, coef):
    with torch.no_grad():
        lm = lm_nll(model, ids).mean()
        aux = switch_aux_loss(routers)
    assert aux.item() > 0, "auxiliary loss is zero: router records are missing"
    if coef > 0:
        assert (lm + coef * aux).item() != (lm + 10 * coef * aux).item()
    return {"lm": lm.item(), "aux": aux.item(), "z": router_z_loss(routers).item()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    p2 = config["part2"]
    strat = {"aux_coef": 0.0, "z_coef": 0.0, "bias_rate": 0.0, "freeze_router": False, **p2["strategies"][args.strategy]}
    seed_everything(args.seed)
    run = f"{args.strategy}_seed{args.seed}"
    out_dir = resolve("results/part2/runs") / run
    out_dir.mkdir(parents=True, exist_ok=True)
    log = JsonlLogger(out_dir / "train.jsonl")
    processed = resolve(config["data"]["processed"])
    meta = json.loads((processed / "part2_meta.json").read_text())

    model, _ = load_model(config["model"], config["dtype"])
    routers = install_routers(model)
    for r in routers:
        r.use_bias = strat["bias_rate"] > 0
    groups = select_trainable(model, p2["trainable"], strat["freeze_router"])
    param_groups = [{"params": groups["attention"] + groups["norms"], "lr": p2["lr"]}]
    if groups["router"]:
        param_groups.append({"params": groups["router"], "lr": p2["router_lr"]})
    optimizer = MasterAdamW(param_groups, weight_decay=p2["weight_decay"])
    model.config.use_cache = False
    if p2.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    train = np.load(processed / "part2_train.npy", mmap_mode="r")
    val = np.load(processed / "part2_val.npy")[: p2["eval_sequences"]]
    order = np.random.default_rng(args.seed).permutation(len(train))
    sanity = check_aux_loss_is_live(model, routers, batch_ids(train, order, 0, 0, p2, model.device), strat["aux_coef"] or 1e-2)
    print(f"[{run}] strategy {strat}, trainable {optimizer.num_params():,}, sanity {sanity}", flush=True)

    tokens_per_step = p2["micro_batch"] * p2["grad_accum"] * p2["seq_len"]
    start = time.time()
    for step in range(p2["steps"]):
        optimizer.set_lr_scale(cosine_lr_scale(step, p2["steps"], p2["warmup"], p2["min_lr_ratio"]))
        counts = torch.zeros(len(routers), routers[0].num_experts, device=model.device)
        lm_sum = aux_sum = z_sum = 0.0
        for micro in range(p2["grad_accum"]):
            ids = batch_ids(train, order, step, micro, p2, model.device)
            lm = lm_nll(model, ids, grad=True).mean()
            aux, z = switch_aux_loss(routers), router_z_loss(routers)
            loss = lm + strat["aux_coef"] * aux + strat["z_coef"] * z
            counts += expert_counts(routers)
            (loss / p2["grad_accum"]).backward()
            lm_sum, aux_sum, z_sum = lm_sum + lm.item(), aux_sum + aux.item(), z_sum + z.item()
        grad_norm = optimizer.step(p2["grad_clip"])
        if strat["bias_rate"] > 0:
            update_expert_bias(routers, counts, strat["bias_rate"])
        mv = max_vio(counts)
        record = {
            "step": step, "lm": lm_sum / p2["grad_accum"], "aux": aux_sum / p2["grad_accum"],
            "z": z_sum / p2["grad_accum"], "batch_max_vio_mean": mv.mean().item(), "batch_max_vio_max": mv.max().item(),
            "batch_entropy_mean": normalized_entropy(counts).mean().item(), "grad_norm": grad_norm,
            "bias_abs_mean": torch.stack([r.expert_bias.abs().mean() for r in routers]).mean().item(),
            "tokens": (step + 1) * tokens_per_step,
            "tokens_per_s": round((step + 1) * tokens_per_step / (time.time() - start), 1),
        }
        if step == 0 or (step + 1) % p2["eval_every"] == 0:
            lm_val, acc = evaluate_lm_and_routing(model, routers, val, p2["micro_batch"], meta["val"]["bytes_per_token"])
            summary = acc.summary()
            record.update(val_nll=lm_val["nll"], val_max_vio_mean=float(np.mean(summary["max_vio"])),
                          val_max_vio_max=float(np.max(summary["max_vio"])),
                          val_entropy_mean=float(np.mean(summary["entropy"])))
            print(f"[{run}] step {step} lm {record['lm']:.4f} val {lm_val['nll']:.4f} "
                  f"MaxVio(batch) {record['batch_max_vio_mean']:.3f} {record['tokens_per_s']:.0f} tok/s "
                  f"peak {peak_memory_gb():.1f} GB", flush=True)
        log.log(**record)
    train_seconds = time.time() - start

    test = np.load(processed / "part2_test.npy")
    lm_test, acc = evaluate_lm_and_routing(model, routers, test, p2["micro_batch"], meta["test"]["bytes_per_token"],
                                           keep_indices_tokens=p2["drift_tokens"])
    base_idx = torch.load(resolve("results/part2/base_test_topk.pt"))
    new_idx = acc.kept_indices()
    drift = [topk_jaccard(base_idx[layer], new_idx[layer], routers[0].num_experts).mean().item()
             for layer in range(len(routers))]
    routing = acc.summary()
    result = {
        "strategy": args.strategy, "seed": args.seed, "settings": strat, "sanity_check": sanity,
        "test": lm_test, "routing_test": routing, "jaccard_vs_base_per_layer": drift,
        "jaccard_vs_base_mean": float(np.mean(drift)),
        "max_vio_mean": float(np.mean(routing["max_vio"])), "max_vio_max": float(np.max(routing["max_vio"])),
        "entropy_mean": float(np.mean(routing["entropy"])),
        "train_seconds": round(train_seconds, 1), "tokens": p2["steps"] * tokens_per_step,
        "trainable_params": optimizer.num_params(), "peak_memory_gb": round(peak_memory_gb(), 2),
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=1))
    torch.save({f"layer{r.layer_idx}": {"weight": r.weight.detach().cpu(), "bias": r.expert_bias.cpu()} for r in routers},
               out_dir / "routers.pt")
    print(json.dumps({k: result[k] for k in ("strategy", "seed", "max_vio_mean", "max_vio_max", "entropy_mean",
                                             "jaccard_vs_base_mean", "train_seconds")} | {"test_ppl": lm_test["ppl"]}))


if __name__ == "__main__":
    main()
