"""Markdown tables of every measured result (results/tables.md); missing runs are skipped."""

import json
from pathlib import Path

import numpy as np

R = Path("results")
P1, P2 = R / "part1", R / "part2"
VARIANTS = ["V1", "V2", "V3", "V4"]
VLABEL = {"V1": "V1 (S4: static Δ, B, C)", "V2": "V2 (selective Δ)", "V3": "V3 (selective B)", "V4": "V4 (S6: unmodified)"}
MODELS = ["base", "sft_a", "sft_b", "instruct"]
MLABEL = {"base": "Granite-4.0-H-1B-Base", "sft_a": "SFT a (in_proj)", "sft_b": "SFT b (in_proj + MLP + attention)",
          "instruct": "Granite-4.0-H-1B (official instruct)"}


def md(header, rows) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def runs(variant):
    out = {}
    for d in sorted((P1 / "runs").glob(f"{variant}_seed*")):
        r = load(d / "result.json")
        if r:
            out[r["seed"]] = r
    return out


def part1() -> list[str]:
    out = []
    base, zs, cal = load(P1 / "baseline.json"), load(P1 / "zeroshot.json") or {}, load(P1 / "calibration_ratios.json")
    rows = []
    if base:
        e = base["eval"]
        rows.append(["stock mamba-130m", f"{base['params']['total']:,}", f"{e['en']['perplexity']:.2f}",
                     f"{e['en']['bits_per_byte']:.4f}", f"{e['uk']['perplexity']:.2f}", f"{e['uk']['bits_per_byte']:.4f}"])
    for v in VARIANTS:
        if v in zs:
            e = zs[v]["eval"]
            rows.append([VLABEL[v], f"{zs[v]['params']['total']:,}", f"{e['en']['perplexity']:.2f}",
                         f"{e['en']['bits_per_byte']:.4f}", f"{e['uk']['perplexity']:.2f}", f"{e['uk']['bits_per_byte']:.4f}"])
    if rows:
        out += ["### Part 1: zero-shot (calibrated static quantities, no training)", "",
                md(["model", "parameters", "PPL en (Pile test)", "bpb en", "PPL uk (Kobza)", "bpb uk"], rows), ""]
        order = sorted((v for v in VARIANTS if v in zs), key=lambda v: zs[v]["eval"]["en"]["perplexity"])
        out += ["Measured zero-shot order by English perplexity: " + " < ".join(order) +
                " (pre-registered in PREDICTIONS.md: V4 < V2 < V3 < V1).", ""]

    rows, curve_rows = [], []
    for v in VARIANTS:
        rs = runs(v)
        for s, r in sorted(rs.items()):
            e = r["eval"]
            z = zs.get(v, {}).get("eval", {}).get("en", {}).get("perplexity")
            rows.append([VLABEL[v], s, f"{r['params']['trainable']:,}", f"{z:.2f}" if z else "n/a",
                         f"{e['en']['perplexity']:.2f}", f"{e['en']['bits_per_byte']:.4f}", f"{e['uk']['perplexity']:.2f}",
                         f"{e['uk']['bits_per_byte']:.4f}", f"{r['train_tokens']:,}", f"{r['sec_per_step']:.2f}",
                         f"{r['train_seconds'] / 60:.1f}", f"{r['peak_memory_gb']:.1f}", r["skipped_steps"], r["gpu"]["device"].replace("NVIDIA ", "")])
        if len(rs) > 1:
            en = [r["eval"]["en"]["perplexity"] for r in rs.values()]
            uk = [r["eval"]["uk"]["perplexity"] for r in rs.values()]
            rows.append([VLABEL[v] + " mean ± sd", f"{len(rs)} seeds", "", "", f"{np.mean(en):.2f} ± {np.std(en, ddof=1):.2f}",
                         "", f"{np.mean(uk):.2f} ± {np.std(uk, ddof=1):.2f}", "", "", "", "", "", "", ""])
    if rows:
        out += ["### Part 1: after recovery training (30M tokens of the Pile train split)", "",
                md(["variant", "seed", "trainable params", "PPL en zero-shot", "PPL en", "bpb en", "PPL uk", "bpb uk",
                    "train tokens", "s/step", "train min", "peak GB", "skipped steps", "GPU"], rows), ""]
        ev = []
        for v in VARIANTS:
            for s, r in sorted(runs(v).items()):
                k = r["kernel_calls_first_step"]
                ev.append([v, s, k.get("mixer.fused_train", 0), k.get("selective_scan_cuda.fwd", 0),
                           k.get("selective_scan_cuda.bwd", 0), k.get("causal_conv1d_cuda.fwd", 0),
                           k.get("causal_conv1d_cuda.bwd", 0), r["gpu"]["device"]])
        out += ["### Part 1: kernel calls in the first optimizer step (24 layers x 4 micro-batches)", "",
                md(["variant", "seed", "fused mixer calls", "selective_scan fwd", "selective_scan bwd", "causal_conv1d fwd",
                    "causal_conv1d bwd", "GPU"], ev), ""]
    if cal:
        out += ["### Part 1: calibration (1M tokens): ||mean B_k|| / mean ||B_k|| per layer", "",
                md(["quantity", "min", "median", "max"],
                   [[q, f"{min(cal[q]):.3f}", f"{np.median(cal[q]):.3f}", f"{max(cal[q]):.3f}"] for q in ("B", "C")]), ""]
    return out


def part2() -> list[str]:
    out = []
    judge = load(P2 / "judge" / "summary.json")
    rows = []
    for m in MODELS:
        val = load(P2 / "eval" / m / "val.json")
        ife = load(P2 / "eval" / m / "ifeval_scores.json")
        sft = load(P2 / m / "result.json") if m.startswith("sft") else None

        def wtl(opp):
            if not judge or not m.startswith("sft"):
                return "n/a"
            c = judge["comparisons"].get(f"{m}_vs_{opp}")
            return f"{c['win']} / {c['tie']} / {c['loss']}" if c else "n/a"

        rows.append([
            MLABEL[m], f"{val['loss']:.4f}" if val else "", f"{ife['prompt_level_strict_acc']:.3f}" if ife else "",
            f"{ife['inst_level_strict_acc']:.3f}" if ife else "", f"{ife['finished_share']:.3f}" if ife else "",
            f"{sft['params']['trainable']:,}" if sft else "n/a", wtl("base"), wtl("instruct"),
            f"{sft['sec_per_step_median']:.2f} ({sft['gpu']['device'].replace('NVIDIA ', '')})" if sft else "n/a",
            f"{sft['peak_memory']['train_max_allocated_gb']:.1f}" if sft else "n/a",
        ])
    out += ["### Part 2: chat models", "",
            md(["model", "val loss (assistant tokens)", "IFEval prompt strict", "IFEval inst strict", "stops before limit",
                "trainable params", "judge W/T/L vs base", "judge W/T/L vs instruct", "s/step", "peak train GB"], rows), ""]
    if judge:
        out += [f"Judge: `{judge['judge_model']}` (returned: {', '.join(judge['judge_versions_returned'])}), temperature 0, "
                f"{judge['calls']} calls, {judge['usage']['prompt_tokens']:,} prompt + "
                f"{judge['usage']['completion_tokens']:,} completion tokens, cost ${judge['usage']['cost_usd']:.2f}.", ""]
    for m in ("sft_a", "sft_b"):
        r = load(P2 / m / "result.json")
        if r:
            ev = load(P2 / m / "kernels_one_microbatch.json")
            out += [f"**{MLABEL[m]}**: {r['n_target_modules']} target modules, {r['params']['trainable']:,} trainable of "
                    f"{r['params']['total']:,} ({r['params']['trainable_pct']}%), {r['steps_done']} steps, "
                    f"{r['data']['tokens']:,} tokens ({r['data']['assistant_tokens']:,} assistant), "
                    f"{r['train_seconds'] / 60:.1f} min, {r['tokens_per_sec']:.0f} tokens/s, skipped steps {r['skipped_steps']}, "
                    f"all adapters had non-zero gradients at step {r['adapter_grad_check']['passed_at_step']}"
                    + (f"; kernels in micro-batch {ev['micro_batch']} of step 0: {ev['evidence']}" if ev else "") + ".", ""]
    return out


def main():
    text = ["# Tables (generated by scripts/make_tables.py)", ""] + part1() + part2()
    (R / "tables.md").write_text("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
