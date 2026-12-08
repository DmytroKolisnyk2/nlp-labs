"""Score the generated IFEval answers with the checker of lm-evaluation-harness (tasks/ifeval), on CPU.

Uses lm_eval.tasks.ifeval.utils.process_results (the harness's own port of the checker released with the
paper) and its instruction-level aggregation, so no check is reimplemented here.

  python scripts/part2_score_ifeval.py base instruct sft_a sft_b
"""

import argparse
import json
from pathlib import Path

import numpy as np
from lm_eval.tasks.ifeval.utils import agg_inst_level_acc, process_results

from selssm.common import load_config, write_json
from selssm.sft import read_jsonl, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--root", default="results/part2/eval")
    args = ap.parse_args()
    cfg = load_config(args.config)["part2"]
    docs = {d["key"]: d for d in read_jsonl(Path(cfg["data"]["processed"]) / "ifeval.jsonl")}

    for m in args.models:
        d = Path(args.root) / m
        answers = read_jsonl(d / "ifeval_answers.jsonl")
        assert {a["key"] for a in answers} == set(docs), f"{m}: answers do not cover all {len(docs)} prompts"
        per = []
        for a in answers:
            r = process_results(docs[a["key"]], [a["response"]])
            per.append({"key": a["key"], **r, "finished": a["finished"], "new_tokens": a["new_tokens"]})
        scores = {
            "model": m,
            "prompts": len(per),
            "prompt_level_strict_acc": float(np.mean([p["prompt_level_strict_acc"] for p in per])),
            "inst_level_strict_acc": agg_inst_level_acc([p["inst_level_strict_acc"] for p in per]),
            "prompt_level_loose_acc": float(np.mean([p["prompt_level_loose_acc"] for p in per])),
            "inst_level_loose_acc": agg_inst_level_acc([p["inst_level_loose_acc"] for p in per]),
            "finished_share": float(np.mean([p["finished"] for p in per])),
            "mean_new_tokens": float(np.mean([p["new_tokens"] for p in per])),
            "empty_answers": sum(not a["response"].strip() for a in answers),
        }
        write_jsonl(d / "ifeval_per_prompt.jsonl", per)
        write_json(d / "ifeval_scores.json", scores)
        print(json.dumps(scores), flush=True)


if __name__ == "__main__":
    main()
