"""Part 2, tasks 3 and 5: train a readout (R1-R3; R0 has no training) and score it on every evaluation set.

    python scripts/p2_run.py --readout R0
    python scripts/p2_run.py --readout R2 --seed 0

Output: results/part2/runs/<readout>_s<seed>/{train.json, scores_<set>.npz, meta.json}; the adapter and head
weights in checkpoints/part2/<readout>_s<seed>/.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from dlmdec import p2_data
from dlmdec.common import ROOT, device, git_rev, gpu_info, load_config, seed_all, write_json
from dlmdec.p2_train import add_lora, evaluate, load_backbone, train

EVAL_SETS = ["val_banking", "val_td", "test_banking", "test_banking_rev", "test_td", "test_ua"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readout", required=True, choices=["R0", "R1", "R2", "R3"])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="debug: first N training items")
    ap.add_argument("--eval_limit", type=int, default=None, help="debug: first N items of every evaluation set")
    ap.add_argument("--out", default=None, help="debug: another output directory name")
    ap.add_argument("--batch", type=int, default=None, help="debug: training batch size")
    args = ap.parse_args()
    cfg = load_config()
    c = cfg["part2"]
    seed = c["seed"] if args.seed is None else args.seed
    seed_all(seed)
    name = f"{args.readout}_s{seed}"
    out = ROOT / "results" / "part2" / ("runs" if args.out is None else args.out) / name
    dev = device()
    model, tok = load_backbone(c["model"], c["dtype"] if dev.type == "cuda" else "float32", str(dev))
    meta = {"readout": args.readout, "seed": seed, "model": c["model"], "gpu": gpu_info(), "git": git_rev(),
            "total_params": sum(p.numel() for p in model.parameters())}
    heads = None
    if args.readout != "R0":
        model = add_lora(model, c["lora"])
        recs = p2_data.load("train")
        if seed != c["seed"]:  # the second seed changes the order as well as the initialisation
            import random

            random.Random(seed).shuffle(recs)
        if args.limit:
            recs = recs[: args.limit]
        tc = dict(c["train"], **({"batch_size": args.batch, "log_every": 1} if args.batch else {}))
        heads, tr = train(args.readout, model, tok, recs, tc, seed)
        write_json(out / "train.json", tr)
        meta["trainable"] = tr["trainable"]
        meta["train_seconds"] = tr["seconds"]
        ck = ROOT / "checkpoints" / "part2" / (name if args.out is None else f"{args.out}_{name}")
        model.save_pretrained(ck)
        torch.save(heads.state_dict(), ck / "heads.pt")
        print("gradient checks:", tr["grad_checks"])
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    for s in EVAL_SETS:
        recs = p2_data.load(s.removesuffix("_rev"))[: args.eval_limit]
        if s.endswith("_rev"):
            recs = [p2_data.reversed_options(r) for r in recs]
        res = evaluate(args.readout, model, tok, heads, recs, c["eval_batch_size"])
        np.savez_compressed(out / f"scores_{s}.npz", **res)
        pred = res["z"].argmax(1)
        if args.readout == "R3":  # a Noul has one score z_yes - z_no: yes (0) if positive, else no (1)
            one = np.isfinite(res["z"]).sum(1) == 1
            pred[one] = (res["z"][one, 0] <= 0).astype(int)
        acc = float((pred == res["gold"]).mean())
        print(f"{name} {s}: accuracy {acc:.4f} (n={len(recs)})", flush=True)
    meta["eval_seconds"] = time.perf_counter() - t0
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json(out / "meta.json", meta)


if __name__ == "__main__":
    main()
