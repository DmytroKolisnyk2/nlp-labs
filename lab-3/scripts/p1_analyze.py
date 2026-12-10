"""Part 1 success criteria: the table, the paired tests, the speed table and the two plots. CPU only.

Reads results/part1/gen/*/*.jsonl|json, results/part1/speed.json; writes results/part1/summary.json,
results/part1/table.md and results/figures/p1_*.png.
"""

from __future__ import annotations

import json

import numpy as np

from dlmdec.common import ROOT, load_config, read_json, read_jsonl, write_json
from dlmdec.stats import mcnemar, paired_bootstrap, wilson

GEN = ROOT / "results" / "part1" / "gen"
FIG = ROOT / "results" / "figures"
ORDER = ["parent", "threshold_1.0", "threshold_0.9", "threshold_0.8", "threshold_0.7", "threshold_0.5",
         "low_confidence_k2", "low_confidence_k4", "margin_k2", "margin_k4", "random_k1", "random_k2", "random_k4"]
# Fast-dLLM v2 paper (arXiv 2509.26328 v1), Table 1, authors' protocol: zero-shot, greedy, block 32, sub-block 8,
# threshold 1 (one token per step); GSM8K with LM-Eval, HumanEval (base) with EvalPlus. The parent row of Table 1
# is "Qwen2.5-1.5B" (the paper does not say instruct or base).
PUBLISHED = {"parent": {"gsm8k": 57.0, "humaneval": 42.1}, "threshold_1.0": {"gsm8k": 62.0, "humaneval": 43.9}}


def load(task, config):
    f = GEN / task / f"{config}.jsonl"
    return (read_jsonl(f), read_json(f.with_suffix(".json"))) if f.exists() else (None, None)


def main():
    cfg = load_config()
    nb = cfg["part1"]["stats"]["bootstrap"]
    rows, base = {}, None
    par, _ = load("gsm8k", "parent")
    par_c = np.array([r["correct"] for r in par]) if par else None
    for c in ORDER:
        recs, meta = load("gsm8k", c)
        if recs is None:
            continue
        corr = np.array([r["correct"] for r in recs])
        lo, hi = wilson(int(corr.sum()), len(corr))
        tpp = np.mean([r["n_tokens"] / r["passes"] for r in recs])
        row = {"config": c, "n": len(recs), "acc": float(corr.mean()), "ci": [lo, hi],
               "tokens_per_pass": float(tpp), "mean_len": float(np.mean([r["n_tokens"] for r in recs])),
               "cut_or_empty": float(np.mean([r["cut"] or r["empty"] for r in recs])),
               "boxed_share": float(np.mean([r["pred_source"] == "boxed" for r in recs])),
               "seconds": meta["seconds"], "gpu": meta["gpu"].get("device")}
        if par_c is not None and c != "parent":
            row["vs_parent"] = {**mcnemar(par_c, corr), **paired_bootstrap(par_c, corr, nb)}
        he, hm = load("humaneval", c)
        if he:
            row["humaneval"] = float(np.mean([r["passed"] for r in he]))
            row["humaneval_n"] = len(he)
            row["humaneval_tokens_per_pass"] = float(np.mean([r["n_tokens"] / r["passes"] for r in he]))
        rows[c] = row
    # paired comparisons between diffusion settings that the write-up uses
    pairs = [("threshold_1.0", t) for t in ("threshold_0.9", "threshold_0.8", "threshold_0.7", "threshold_0.5")]
    pairs += [(f"low_confidence_k{k}", f"random_k{k}") for k in (2, 4)] + [("threshold_1.0", "random_k1")]
    pairs += [(f"low_confidence_k{k}", f"margin_k{k}") for k in (2, 4)]
    cmp = {}
    for a, b in pairs:
        ra, _ = load("gsm8k", a)
        rb, _ = load("gsm8k", b)
        if ra and rb:
            ca, cb = np.array([r["correct"] for r in ra]), np.array([r["correct"] for r in rb])
            cmp[f"{a} vs {b}"] = {**mcnemar(ca, cb), **paired_bootstrap(ca, cb, nb)}
    he_par, _ = load("humaneval", "parent")
    for c in ("threshold_1.0", "threshold_0.9"):
        hc, _ = load("humaneval", c)
        if he_par and hc:
            a, b = np.array([r["passed"] for r in he_par]), np.array([r["passed"] for r in hc])
            cmp[f"humaneval parent vs {c}"] = {**mcnemar(a, b), **paired_bootstrap(a, b, nb)}
    h1, _ = load("humaneval", "threshold_1.0")
    h9, _ = load("humaneval", "threshold_0.9")
    if h1 and h9:
        a, b = np.array([r["passed"] for r in h1]), np.array([r["passed"] for r in h9])
        cmp["humaneval threshold_1.0 vs threshold_0.9"] = {**mcnemar(a, b), **paired_bootstrap(a, b, nb)}
    speed = read_json(ROOT / "results" / "part1" / "speed.json") if (ROOT / "results/part1/speed.json").exists() else None
    out = {"gsm8k": rows, "paired": cmp, "speed": speed, "published": PUBLISHED}
    write_json(ROOT / "results" / "part1" / "summary.json", out)
    write_table(out)
    plots(out)


def pct(x):
    return f"{100 * x:.1f}"


def write_table(out):
    L = ["| configuration | GSM8K acc (95% CI) | vs parent: diff [95% CI], McNemar p | HumanEval pass@1 | "
         "answer tokens / pass | mean answer length | cut at 512 or empty | published (Table 1) |",
         "|---|---|---|---|---|---|---|---|"]
    for c, r in out["gsm8k"].items():
        vp = r.get("vs_parent")
        vps = f"{pct(vp['diff'])} [{pct(vp['lo'])}, {pct(vp['hi'])}], p={vp['p']:.3f}" if vp else "-"
        he = pct(r["humaneval"]) if "humaneval" in r else "-"
        pb = out["published"].get(c, {})
        pub = f"GSM8K {pb['gsm8k']}, HumanEval {pb['humaneval']}" if pb else ""
        L.append(f"| {c} | {pct(r['acc'])} ({pct(r['ci'][0])}-{pct(r['ci'][1])}) | {vps} | {he} | "
                 f"{r['tokens_per_pass']:.2f} | {r['mean_len']:.0f} | {pct(r['cut_or_empty'])}% | {pub} |")
    L += ["", "Paired comparisons (difference = second - first, GSM8K unless stated):", "",
          "| pair | diff [95% bootstrap CI] | first only / second only | McNemar p |", "|---|---|---|---|"]
    for k, v in out["paired"].items():
        L.append(f"| {k} | {pct(v['diff'])} [{pct(v['lo'])}, {pct(v['hi'])}] | {v['a_only']} / {v['b_only']} | {v['p']:.3f} |")
    if out["speed"]:
        L += ["", f"Speed (48 problems, {out['speed']['gpu'].get('device')}, fp16, use_block_cache=False):", "",
              "| configuration | batch | answer tok/s | speedup vs parent | calls / answer token | ms / call | "
              "calls ratio (parent / this) | time-per-call ratio (parent / this) |", "|---|---|---|---|---|---|---|---|"]
        for r in out["speed"]["runs"]:
            L.append(f"| {r['config']} | {r['batch_size']} | {r['tokens_per_second']:.1f} | {r.get('speedup', float('nan')):.2f} | "
                     f"{r['calls_per_answer_token']:.3f} | {1000 * r['seconds_per_call']:.1f} | "
                     f"{r.get('calls_ratio', float('nan')):.2f} | {r.get('time_per_call_ratio', float('nan')):.2f} |")
    (ROOT / "results" / "part1" / "table.md").write_text("\n".join(L) + "\n")


def plots(out):
    import matplotlib.pyplot as plt

    sp = out["speed"]
    if not sp:
        return
    FIG.mkdir(parents=True, exist_ok=True)
    acc = {c: r["acc"] for c, r in out["gsm8k"].items()}
    ci = {c: r["ci"] for c, r in out["gsm8k"].items()}
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for r in sp["runs"]:
        if r["batch_size"] != 1:
            continue
        c = r["config"]
        key = c
        if key not in acc:
            continue
        a = 100 * acc[key]
        err = [[a - 100 * ci[key][0]], [100 * ci[key][1] - a]]
        is_par = c == "parent"
        ax.errorbar(r["tokens_per_second"], a, yerr=err, fmt="s" if is_par else "o", color="black" if is_par else "#1f6feb",
                    capsize=3)
        ax.annotate(c, (r["tokens_per_second"], a), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel("answer tokens per second, batch size 1")
    ax.set_ylabel("GSM8K accuracy, % (300 problems, 95% CI)")
    ax.set_title(f"Accuracy vs speed ({sp['gpu'].get('device')})")
    fig.tight_layout()
    fig.savefig(FIG / "p1_accuracy_vs_speed.png", dpi=150)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for c, color in (("threshold_0.9", "#1f6feb"),):
        rs = sorted([r for r in sp["runs"] if r["config"] == c], key=lambda r: r["batch_size"])
        ax.plot([r["batch_size"] for r in rs], [r["speedup"] for r in rs], "o-", color=color, label=f"{c} / parent")
        ax.plot([r["batch_size"] for r in rs], [r["calls_ratio"] for r in rs], "--", color=color, alpha=0.6,
                label="calls-per-token ratio")
        ax.plot([r["batch_size"] for r in rs], [r["time_per_call_ratio"] for r in rs], ":", color=color, alpha=0.6,
                label="time-per-call ratio")
    ax.axhline(1, color="black", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("batch size")
    ax.set_ylabel("speedup over the parent (tokens/s ratio)")
    ax.legend()
    ax.set_title("Speedup = calls ratio x time-per-call ratio")
    fig.tight_layout()
    fig.savefig(FIG / "p1_speedup_vs_batch.png", dpi=150)


if __name__ == "__main__":
    main()
