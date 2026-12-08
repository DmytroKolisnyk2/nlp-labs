"""Pairwise LLM judge on 100 AlpacaEval prompts (CPU + OpenAI API).

Each SFT model is compared with the base model and with the official instruct model. Every pair is judged in
both answer orders by the same API model at temperature 0; a model wins a prompt only if it is preferred in
both orders, loses only if the opponent is preferred in both, and any other outcome is a tie. The answers were
already cut at their first end-of-turn token by the generation script. The judge prompt follows the pairwise
prompt of MT-Bench (Zheng et al., 2023), with a tie option.

Every call is cached in results/part2/judge/calls.jsonl, so the script can be resumed; usage tokens and cost
are recorded.

  OPENAI_API_KEY=... python scripts/part2_judge.py
"""

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from selssm.common import load_config, write_json
from selssm.sft import read_jsonl

SYSTEM = (
    "Please act as an impartial judge and evaluate the quality of the responses provided by two AI assistants to "
    "the user question displayed below. You should choose the assistant that follows the user's instructions and "
    "answers the user's question better. Your evaluation should consider factors such as the helpfulness, "
    "relevance, accuracy, depth, creativity, and level of detail of their responses. Begin your evaluation by "
    "comparing the two responses and provide a short explanation. Avoid any position biases and ensure that the "
    "order in which the responses were presented does not influence your decision. Do not allow the length of the "
    "responses to influence your evaluation. Do not favor certain names of the assistants. Be as objective as "
    "possible. After providing your explanation, output your final verdict by strictly following this format: "
    '"[[A]]" if assistant A is better, "[[B]]" if assistant B is better, and "[[C]]" for a tie.'
)
USER = (
    "[User Question]\n{question}\n\n"
    "[The Start of Assistant A's Answer]\n{a}\n[The End of Assistant A's Answer]\n\n"
    "[The Start of Assistant B's Answer]\n{b}\n[The End of Assistant B's Answer]"
)
URL = "https://api.openai.com/v1/chat/completions"


def call(model: str, question: str, a: str, b: str, max_tokens: int, retries: int = 6) -> dict:
    body = {"model": model, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": USER.format(question=question, a=a, b=b)}]}
    headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', 'missing')}"}
    for i in range(retries):
        try:
            r = requests.post(URL, json=body, headers=headers, timeout=120)
            if r.status_code == 200:
                d = r.json()
                return {"text": d["choices"][0]["message"]["content"], "usage": d["usage"], "model": d["model"]}
            if r.status_code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"{r.status_code}: {r.text[:300]}")
        except requests.RequestException:
            pass
        time.sleep(2 ** i)
    raise RuntimeError("judge API failed repeatedly")


def verdict(text: str) -> str:
    """'A', 'B' or 'C' (tie) from the last [[X]] in the judge's answer; 'C' if none is found."""
    found = re.findall(r"\[\[([ABC])\]\]", text)
    return found[-1] if found else "C"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--root", default="results/part2/eval")
    ap.add_argument("--out", default="results/part2/judge")
    ap.add_argument("--models", default="sft_a,sft_b")
    ap.add_argument("--opponents", default="base,instruct")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    ev = load_config(args.config)["part2"]["eval"]
    jm = ev["judge_model"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    answers = {m: {r["idx"]: r for r in read_jsonl(Path(args.root) / m / "alpaca_answers.jsonl")}
               for m in set(args.models.split(",")) | set(args.opponents.split(","))}

    cache_path = out / "calls.jsonl"
    cache = {}
    if cache_path.exists():
        for r in read_jsonl(cache_path):
            cache[(r["model"], r["opponent"], r["idx"], r["order"])] = r
    jobs = []
    for m in args.models.split(","):
        for o in args.opponents.split(","):
            for idx in sorted(answers[m]):
                for order in ("model_first", "opponent_first"):
                    if (m, o, idx, order) not in cache:
                        jobs.append((m, o, idx, order))
    print(f"{len(cache)} cached calls, {len(jobs)} to make", flush=True)

    def run(job):
        m, o, idx, order = job
        q = answers[m][idx]["instruction"]
        a, b = answers[m][idx]["response"], answers[o][idx]["response"]
        if order == "opponent_first":
            a, b = b, a
        r = call(jm, q, a, b, ev["judge_max_tokens"])
        v = verdict(r["text"])
        pref = {"A": "model" if order == "model_first" else "opponent",
                "B": "opponent" if order == "model_first" else "model", "C": "tie"}[v]
        return {"model": m, "opponent": o, "idx": idx, "order": order, "verdict": v, "preferred": pref,
                "judge": r["model"], "usage": r["usage"], "text": r["text"]}

    with open(cache_path, "a") as f, ThreadPoolExecutor(args.workers) as pool:
        for n, rec in enumerate(pool.map(run, jobs)):
            cache[(rec["model"], rec["opponent"], rec["idx"], rec["order"])] = rec
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if (n + 1) % 50 == 0:
                print(f"{n + 1}/{len(jobs)}", flush=True)

    summary = {"judge_model": jm, "temperature": 0, "max_tokens": ev["judge_max_tokens"], "system_prompt": SYSTEM,
               "user_prompt": USER, "rule": "win = preferred in both orders; loss = opponent preferred in both; "
               "otherwise tie", "comparisons": {}}
    tin = tout = 0
    for m in args.models.split(","):
        for o in args.opponents.split(","):
            wtl = {"win": 0, "tie": 0, "loss": 0}
            first_pos_pref = 0
            for idx in sorted(answers[m]):
                p1 = cache[(m, o, idx, "model_first")]["preferred"]
                p2 = cache[(m, o, idx, "opponent_first")]["preferred"]
                first_pos_pref += (cache[(m, o, idx, "model_first")]["verdict"] == "A") + \
                    (cache[(m, o, idx, "opponent_first")]["verdict"] == "A")
                if p1 == p2 == "model":
                    wtl["win"] += 1
                elif p1 == p2 == "opponent":
                    wtl["loss"] += 1
                else:
                    wtl["tie"] += 1
            summary["comparisons"][f"{m}_vs_{o}"] = {**wtl, "prompts": len(answers[m]),
                                                     "first_position_preferred": first_pos_pref}
    for r in cache.values():
        tin += r["usage"]["prompt_tokens"]
        tout += r["usage"]["completion_tokens"]
    price = ev["judge_price_per_mtok"]
    summary["calls"] = len(cache)
    summary["usage"] = {"prompt_tokens": tin, "completion_tokens": tout,
                        "cost_usd": round(tin / 1e6 * price["input"] + tout / 1e6 * price["output"], 4),
                        "price_per_mtok_usd": price}
    summary["judge_versions_returned"] = sorted({r["judge"] for r in cache.values()})
    write_json(out / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("comparisons", "calls", "usage")}, indent=1))


if __name__ == "__main__":
    main()
