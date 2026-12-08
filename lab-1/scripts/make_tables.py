import json
from collections import defaultdict

import numpy as np

from lcmoe.config import load_config, resolve
from lcmoe.moe_metrics import random_router_max_vio

LABEL = {"none": "no scaling", "pi": "PI", "ntk": "NTK-aware", "dynamic_ntk": "dynamic NTK", "yarn": "YaRN"}
STRATEGIES = ["no_balance", "aux_1e-3", "aux_1e-2", "aux_1e-2_z", "aux_free", "frozen_router"]


def md(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def passkey_by_length(cells, lang):
    by_len = defaultdict(list)
    for c in cells:
        if c["lang"] == lang:
            by_len[c["length"]].append(c["accuracy"])
    return " / ".join(f"{np.mean(v):.0%}" for _, v in sorted(by_len.items()))


def part1_tables(p1) -> list[str]:
    out = []
    rows = []
    for tag, suffix in (("training_free", ""), ("finetuned_pi", " + LoRA FT")):
        f = p1 / tag / "results.json"
        if not f.exists():
            continue
        for m in json.loads(f.read_text())["methods"]:
            extra = ""
            if m["method"] == "dynamic_ntk":
                extra = " (stitched)"
            rows.append([LABEL[m["method"]] + suffix + extra, f"{m['nll_within_train']:.3f}", f"{m['nll_beyond_train']:.3f}",
                         f"{m['ppl_within_train']:.2f}", f"{m['ppl_beyond_train']:.2f}",
                         passkey_by_length(m["passkey"], "uk"), passkey_by_length(m["passkey"], "en"),
                         f"{m['loss_seconds'] + m['passkey_seconds']:.0f}", m["peak_memory_gb"]])
    if rows:
        out.append("### Part 1: loss and passkey per method\n")
        out.append(md(["method", "NLL pos 1-4095", "NLL pos 4096-16383", "PPL within L_train", "PPL beyond L_train",
                       "passkey uk 4k/8k/16k", "passkey en 4k/8k/16k", "eval s", "peak GB"], rows))
        bins = []
        f = p1 / "training_free" / "results.json"
        res = json.loads(f.read_text())["methods"]
        ends = res[0]["bin_ends"]
        for m in res:
            bins.append([LABEL[m["method"]]] + [f"{v:.2f}" for v in m["bin_nll"]])
        f = p1 / "finetuned_pi" / "results.json"
        if f.exists():
            m = json.loads(f.read_text())["methods"][0]
            bins.append(["PI + LoRA FT"] + [f"{v:.2f}" for v in m["bin_nll"]])
        out.append("\n### Part 1: mean NLL per 1024-token bin (bin end position)\n")
        out.append(md(["method"] + [f"{e // 1024}k" for e in ends], bins))
        dyn = [m for m in res if m["method"] == "dynamic_ntk"]
        if dyn:
            d = dyn[0]
            out.append("\n Dynamic NTK, mean NLL of each separate prefix pass: "
                       + ", ".join(f"{k.split('_')[-1]}: {v:.3f}" for k, v in d.items() if k.startswith("mean_nll_prefix")))
    f = p1 / "kv_cache.json"
    if f.exists():
        kv = json.loads(f.read_text())
        out.append("\n### KV cache: prediction vs measurement\n")
        out.append(f"Formula: `{kv['formula']}` with {kv['config']}\n")
        out.append(md(["tokens", "predicted MiB", "cache tensors MiB", "allocated delta MiB", "same model with MHA MiB"],
                      [[r["seq_len"], f"{r['predicted_mib']:.1f}", f"{r['cache_tensors_mib']:.1f}",
                        f"{r['allocated_delta_mib']:.1f}", f"{r['same_model_with_mha_mib']:.1f}"] for r in kv["rows"]]))
    return out


def part2_tables(p2) -> list[str]:
    base = json.loads((p2 / "base_analysis.json").read_text())
    runs = defaultdict(list)
    for f in sorted((p2 / "runs").glob("*/result.json")):
        r = json.loads(f.read_text())
        runs[r["strategy"]].append(r)
    out = ["### Part 2: model card\n"]
    card = base["model_card"]
    out.append(md(["field", "value"], [[k, f"{v:,}" if isinstance(v, int) else v] for k, v in card.items()]))
    rt = base["base"]["routing_test"]
    rows = [["base model", "-", f"{base['base']['lm_test']['ppl']:.3f}", f"{base['base']['lm_test']['bpb']:.4f}",
             f"{np.mean(rt['max_vio']):.2f}", f"{np.max(rt['max_vio']):.2f}", f"{np.mean(rt['entropy']):.3f}",
             "1.000", f"{np.mean(rt['lse_mean']):.3f}", "-"]]
    for s in STRATEGIES:
        rs = runs.get(s, [])
        if not rs:
            continue

        def stat(values, fmt):
            values = np.array(values)
            return f"{values.mean():{fmt}}" + (f" ± {values.std(ddof=1):{fmt}}" if len(values) > 1 else "")

        rows.append([s, len(rs), stat([r["test"]["ppl"] for r in rs], ".3f"), stat([r["test"]["bpb"] for r in rs], ".4f"),
                     stat([r["max_vio_mean"] for r in rs], ".2f"), stat([r["max_vio_max"] for r in rs], ".2f"),
                     stat([r["entropy_mean"] for r in rs], ".3f"), stat([r["jaccard_vs_base_mean"] for r in rs], ".3f"),
                     stat([np.mean(r["routing_test"]["lse_mean"]) for r in rs], ".3f"),
                     stat([r["train_seconds"] / 60 for r in rs], ".0f")])
    nf = base["noise_floor"]
    rows.append(["random router (noise floor)", "-", "-", "-", f"{nf['test_set']['mean']:.4f}",
                 f"p95 {nf['test_set']['p95']:.4f}", "-", "-", "-", "-"])
    out.append("\n### Part 2: strategies on the Ukrainian test set (1M tokens)\n")
    out.append(md(["strategy", "seeds", "test PPL", "test bits/byte", "MaxVio mean over layers", "MaxVio max over layers",
                   "load entropy (norm.)", "Jaccard vs base", "router logsumexp", "train min"], rows))
    out.append("\nNoise floor of a uniformly random top-8-of-64 router: "
               + ", ".join(f"{k}: {v['mean']:.4f} ± {v['std']:.4f} ({v['num_tokens']:,} tokens)" for k, v in nf.items()))
    pl = base["per_language"]
    out.append("\n### Part 2: base model per language (FLORES devtest)\n")
    out.append(md(["language", "PPL", "bits/byte", "MaxVio mean", "MaxVio max", "entropy"],
                  [[lang, f"{pl[lang]['lm']['ppl']:.2f}", f"{pl[lang]['lm']['bpb']:.4f}",
                    f"{np.mean(pl[lang]['routing']['max_vio']):.2f}", f"{np.max(pl[lang]['routing']['max_vio']):.2f}",
                    f"{np.mean(pl[lang]['routing']['entropy']):.3f}"] for lang in ("ukr", "eng")]))
    return out


P3_ORDER = ["base", "lora_r16", "lora_active_matched", "lora_param_matched", "mixlora_none", "mixlora_aux", "mixlora_bias"]


def part3_tables(p3) -> list[str]:
    results = {v: json.loads((p3 / v / "result.json").read_text()) for v in P3_ORDER if (p3 / v / "result.json").exists()}
    if not results:
        return []
    rows = []
    if "base" in results:
        c = results["base"]["copy_source_metrics"]
        rows.append(["copy the source", "-", "-", "-", f"{c['gleu']:.2f}", f"{c['bleu']:.2f}", f"{c['chrf++']:.2f}",
                     f"{c['exact_match']:.1f}", "-", "-", "-", "-"])
    for v, r in results.items():
        m = r["metrics"]
        if v.startswith("lora"):
            adapter = f"LoRA r={r['rank']}"
        elif v.startswith("mixlora"):
            adapter = f"MixLoRA {r['num_experts']}x r={r['expert_r']}, top-{r['top_k']}"
        else:
            adapter = "none (zero-shot)"
        mv = f"{r['max_vio_mean']:.2f} / {r['max_vio_max']:.2f}" if "max_vio_mean" in r else "-"
        rows.append([v, adapter, f"{r['trainable_params'] / 1e6:.1f}M", f"{r.get('active_params', 0) / 1e6:.1f}M",
                     f"{m['gleu']:.2f}", f"{m['bleu']:.2f}", f"{m['chrf++']:.2f}", f"{m['exact_match']:.1f}",
                     f"{r['val_loss']:.4f}", f"{r['seconds_per_step']:.2f}" if r["seconds_per_step"] else "-",
                     f"{r['peak_memory_gb']:.1f}", mv])
    out = ["### Part 3: Spivavtor GEC test set (LoRA vs MixLoRA, Qwen2.5-1.5B-Instruct)\n",
           md(["system", "adapter", "trainable", "active / token", "GLEU", "BLEU", "chrF++", "exact match %",
               "val loss", "s / step", "peak GB", "MaxVio mean / max"], rows)]
    mix = [r for v, r in results.items() if "routing_test" in r]
    if mix:
        r0 = mix[0]
        floor = random_router_max_vio(r0["routing_test"]["tokens"], r0["num_experts"], r0["top_k"], reps=200)
        out.append(f"\nRandom top-{r0['top_k']}-of-{r0['num_experts']} router on the same {floor['num_tokens']:,} test tokens: "
                   f"MaxVio {floor['mean']:.4f} ± {floor['std']:.4f}")
    return out


def main() -> None:
    load_config()
    p1, p2 = resolve("results/part1"), resolve("results/part2")
    parts = part1_tables(p1)
    if (p2 / "base_analysis.json").exists():
        parts += ["\n"] + part2_tables(p2)
    parts += ["\n"] + part3_tables(resolve("results/part3"))
    text = "\n".join(parts) + "\n"
    resolve("results/tables.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
