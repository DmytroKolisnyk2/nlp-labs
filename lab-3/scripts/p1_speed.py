"""Part 1, task 5: decoding speed with the same sampler code for every configuration, use_block_cache=False.

Batch size 1: the parent, threshold 1.0 / 0.9 / 0.7 and the most accurate fixed-k configuration (--best_k);
batch sizes 4 and 16: the parent and threshold 0.9. All on the first 48 problems of the fixed 300.

    tokens/s = answer tokens / seconds
    speedup over the parent = (calls per answer token, parent / diffusion) x (time per call, parent / diffusion)

Output: results/part1/speed.json
"""

from __future__ import annotations

import argparse
import time

import torch

from dlmdec import gsm8k
from dlmdec.common import ROOT, git_rev, gpu_info, load_config, write_json
from dlmdec.part1 import chat_ids, load, run


def measure(model, prompts, config, c1, bs, warmup):
    seeds = list(range(len(prompts)))
    if warmup:
        run(model, prompts[: bs * warmup], config, c1, bs, seeds, log=lambda *_: None)
    torch.cuda.synchronize()
    rows, batches = run(model, prompts, config, c1, bs, seeds, log=lambda *_: None)
    toks = sum(b["answer_tokens"] for b in batches)
    calls = sum(b["calls"] for b in batches)
    secs = sum(b["seconds"] for b in batches)
    return {"config": config, "batch_size": bs, "n": len(prompts), "answer_tokens": toks, "calls": calls,
            "seconds": secs, "tokens_per_second": toks / secs, "calls_per_answer_token": calls / toks,
            "seconds_per_call": secs / calls,
            "mean_tokens_per_pass": sum(len(r.tokens) / r.passes for r in rows) / len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--best_k", default="auto",
                    help="most accurate fixed-k configuration, e.g. low_confidence_k2; auto = read from the sweep")
    args = ap.parse_args()
    if args.best_k == "auto":
        import glob
        import json

        accs = {}
        for f in glob.glob(str(ROOT / "results/part1/gen/gsm8k/*.json")):
            m = json.load(open(f))
            if m["batch_size"] == 16 and m["n"] == 300 and not m["config"].startswith(("threshold", "parent")):
                accs[m["config"]] = m["accuracy"]
        args.best_k = max(accs, key=accs.get)
        print("most accurate fixed-k configuration:", args.best_k, accs)
    cfg = load_config()
    c1, cs = cfg["part1"], cfg["part1"]["speed"]
    items = gsm8k.make_sample(c1["gsm8k"]["n"], c1["gsm8k"]["seed"])[: cs["n"]]
    out = {"gpu": gpu_info(), "git": git_rev(), "dtype": c1["dtype"], "use_block_cache": False, "runs": []}
    plan = {
        "parent_model": [("parent", 1)] + [("parent", b) for b in cs["batch_sizes"] if b > 1],
        "diffusion_model": [(f"threshold_{float(t)}", 1) for t in cs["thresholds_bs1"]] + [(args.best_k, 1)]
        + [(f"threshold_{float(cs['threshold_large_bs'])}", b) for b in cs["batch_sizes"] if b > 1],
    }
    for which, runs in plan.items():
        model, tok = load(c1[which], c1["dtype"])
        prompts = [chat_ids(tok, c1["system_prompt"], c1["gsm8k"]["prompt"].format(question=x["question"]))
                   for x in items]
        for config, bs in runs:
            t0 = time.perf_counter()
            r = measure(model, prompts, config, c1, bs, cs["warmup_batches"])
            out["runs"].append(r)
            print(f"{config} bs{bs}: {r['tokens_per_second']:.1f} tok/s, {r['calls_per_answer_token']:.3f} calls/tok, "
                  f"{1000 * r['seconds_per_call']:.1f} ms/call ({time.perf_counter() - t0:.0f}s)", flush=True)
            write_json(ROOT / "results" / "part1" / "speed.json", out)
        del model
        torch.cuda.empty_cache()
    par = {r["batch_size"]: r for r in out["runs"] if r["config"] == "parent"}
    for r in out["runs"]:
        p = par[r["batch_size"]]
        r["speedup"] = r["tokens_per_second"] / p["tokens_per_second"]
        r["calls_ratio"] = p["calls_per_answer_token"] / r["calls_per_answer_token"]
        r["time_per_call_ratio"] = p["seconds_per_call"] / r["seconds_per_call"]
    write_json(ROOT / "results" / "part1" / "speed.json", out)


if __name__ == "__main__":
    main()
