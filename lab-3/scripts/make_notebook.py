"""Build results.ipynb: every table and figure of the report, read from the files under results/.

    uv run --with nbformat --with nbconvert --with ipykernel python scripts/make_notebook.py

The notebook only reads JSON / JSONL / NPZ files written by the runs (no GPU); it is executed here so that the
committed notebook shows all outputs.
"""

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

from dlmdec.common import ROOT

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# AI500 Assignment 3: results

Every table and figure of the report, rebuilt from the files under `results/` (written by the scripts in
`scripts/`, run as the jobs in `remote/jobs/`). Part 1: Fast-dLLM v2 1.5B against its autoregressive parent
Qwen2.5-1.5B-Instruct. Part 2: Qwen3-0.6B converted into a decision model through four readouts.
""")
code("""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

R = Path("results")
P1, P2 = R / "part1", R / "part2"
load = lambda p: json.loads(Path(p).read_text())
jsonl = lambda p: [json.loads(x) for x in open(p)]
pd.set_option("display.width", 200, "display.max_columns", 30, "display.precision", 3)
""")

md("""
## Part 1: diffusion decoding against its autoregressive parent

### Setup check (task 1): five prompts of each model, same chat template, system prompt and greedy decoding
""")
code("""
smoke = load(P1 / "smoke.json")
print("same prompt token ids for both models:", smoke["same_prompt_ids"])
for which in ("parent_model", "diffusion_model"):
    o = smoke[which][0]
    print("=" * 100, f"\\n{which}, GSM8K id {o['id']}, stopped: {o['stopped']}\\n", o["answer"][:1500])
print({w: [o["stopped"] for o in smoke[w]] for w in ("parent_model", "diffusion_model")})
""")
md("### Sampler tests (task 3)")
code("""
t = load(P1 / "tests.json")
ref = t["reference"]
print(f"GPU {t['gpu']['device']}, {t['dtype']}, max_new_tokens {t['max_new_tokens']}")
print(f"threshold 0.9 == model.generate(threshold=0.9, small_block_size=8, use_block_cache=False, temperature=0): "
      f"{ref['threshold_0.9_equal']}/{ref['n']}")
print(f"threshold 1.0 == model.generate(threshold=1): {ref['threshold_1.0_equal']}/{ref['n']}")
print(f"low-confidence k=1 == threshold 1.0: {ref['low_confidence_k1_equals_threshold_1']}/{ref['n']}")
display(pd.DataFrame(ref["rows"]).set_index("id"))
bs = t["batch_vs_single"]
print(f"batch of 8 == one by one: {bs['same']}/{bs['n']}; medians over all commits:", bs["medians_over_all_commits"])
display(pd.DataFrame([{k: v for k, v in r.items() if k not in ("single_step", "batch_step")} for r in bs["rows"]]))
for r in bs["rows"]:
    if not r["same_answer"] and "single_step" in r:
        print(r["id"], "first differing step", r["first_diff_step"])
        print("  one by one:", r["single_step"])
        print("  in batch:  ", r["batch_step"])
""")
md("### Accuracy sweep (task 4) and HumanEval")
code("""
s1 = load(P1 / "summary.json")
rows = []
for c, r in s1["gsm8k"].items():
    vp = r.get("vs_parent", {})
    rows.append({"configuration": c, "GSM8K %": 100 * r["acc"], "95% CI": f"{100*r['ci'][0]:.1f}-{100*r['ci'][1]:.1f}",
                 "diff vs parent": 100 * vp["diff"] if vp else None,
                 "diff 95% CI": f"{100*vp['lo']:.1f}..{100*vp['hi']:.1f}" if vp else "",
                 "McNemar p": vp.get("p"), "HumanEval pass@1 %": 100 * r["humaneval"] if "humaneval" in r else None,
                 "answer tokens / pass": r["tokens_per_pass"], "mean answer length": r["mean_len"],
                 "cut at 512 or empty %": 100 * r["cut_or_empty"], "boxed %": 100 * r["boxed_share"],
                 "published (Table 1)": s1["published"].get(c, "")})
display(pd.DataFrame(rows).set_index("configuration"))
display(pd.DataFrame(s1["paired"]).T)
""")
md("### Speed (task 5)")
code("""
sp = s1["speed"]
print("GPU:", sp["gpu"], "| use_block_cache:", sp["use_block_cache"])
display(pd.DataFrame(sp["runs"]).set_index(["config", "batch_size"])[
    ["tokens_per_second", "speedup", "calls_per_answer_token", "seconds_per_call", "calls_ratio", "time_per_call_ratio",
     "mean_tokens_per_pass", "answer_tokens", "seconds"]])
display(Image(R / "figures" / "p1_accuracy_vs_speed.png"))
display(Image(R / "figures" / "p1_speedup_vs_batch.png"))
""")

md("""
## Part 2: converting Qwen3-0.6B into a decision model

### Data and tests
""")
code("""
print(json.dumps(load("data/part2/summary.json"), indent=1)[:1500])
print(open(R / "logs" / "p2_tests.log").read()[-2500:])
""")
md("### Readouts: accuracy, calibration, flip rate, cost")
code("""
s2 = load(P2 / "summary.json")
paired = s2.pop("paired_held_out")
rows = []
for k, r in s2.items():
    rows.append({"run": k, "seen %": 100 * r["acc_seen"], "held-out %": 100 * r["acc_held_out"],
                 "TD Choice %": 100 * r["td_choice"], "TD Noul %": 100 * r["td_noul"], "UAReviews %": 100 * r["ua_acc"],
                 "UA majority %": 100 * r["ua_majority_share"],
                 "ECE seen before/after": f"{100*r['ece_seen_before']['ece']:.1f} / {100*r['ece_seen_after']['ece']:.1f}",
                 "ECE held-out before/after": f"{100*r['ece_held_out_before']['ece']:.1f} / {100*r['ece_held_out_after']['ece']:.1f}",
                 "ECE UA before/after": f"{100*r['ece_ua_before']['ece']:.1f} / {100*r['ece_ua_after']['ece']:.1f}",
                 "flip rate %": 100 * r["flip_rate"], "prefill tokens / decision": r["prefill_tokens"],
                 "trainable params": r["trainable"]["total"], "T choice": r["temperature"]["choice"],
                 "T noul": r["temperature"]["noul"]})
display(pd.DataFrame(rows).set_index("run"))
print("held-out accuracy, paired over the same 680 queries (diff = second - first):")
display(pd.DataFrame(paired).T)
for k, r in s2.items():
    if "r0_option_mass_banking" in r:
        print(k, "probability mass on the option tokens: BANKING77", round(r["r0_option_mass_banking"], 3),
              "| TD Nouls", round(r["r0_option_mass_td_noul"], 3), "| UAReviews", round(r["r0_option_mass_ua"], 3))
""")
code("""
for f in sorted((R / "figures").glob("p2_reliability_*.png")):
    display(Image(f))
""")
md("### Training curves")
code("""
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8, 4))
for d in sorted((P2 / "runs").iterdir()):
    f = d / "train.json"
    if f.exists():
        c = load(f)["curve"]
        l = np.array([x["loss"] for x in c])
        k = 20
        ax.plot(np.convolve(l, np.ones(k) / k, mode="valid"), label=d.name)
        print(d.name, "steps", len(c), "skipped by the GradScaler", sum(x["skipped"] for x in c),
              "| gradient checks", load(f)["grad_checks"], "| train seconds", round(load(f)["seconds"]))
ax.set_xlabel("step"); ax.set_ylabel("training loss (moving average of 20)"); ax.legend()
plt.show()
""")
md("## Compute")
code("""
print(open(R / "logs" / "history.jsonl").read() if (R / "logs" / "history.jsonl").exists() else "")
print((R / "compute.md").read_text() if (R / "compute.md").exists() else "")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(ROOT)}})
nbf.write(nb, ROOT / "results.ipynb")
print("wrote results.ipynb")
