"""Part 1: decode GSM8K (the fixed 300) or HumanEval with one configuration and save every answer.

    python scripts/p1_generate.py --task gsm8k --config parent
    python scripts/p1_generate.py --task gsm8k --config threshold_0.9
    python scripts/p1_generate.py --task humaneval --config threshold_1.0
    python scripts/p1_generate.py --task smoke            # 5 prompts of each model, printed in full

Output: results/part1/gen/<task>/<config>.jsonl (one row per problem) and <config>.json (meta, timing, GPU).
HumanEval answers are scored right after decoding with the official harness (results/.../<config>.jsonl,
field `passed`).
"""

from __future__ import annotations

import argparse
import time

from dlmdec import gsm8k, humaneval
from dlmdec.common import ROOT, git_rev, gpu_info, load_config, seed_all, write_json, write_jsonl
from dlmdec.part1 import chat_ids, load, run

OUT = ROOT / "results" / "part1" / "gen"


def prompts_for(task, tok, cfg1, limit=None):
    sysp = cfg1["system_prompt"]
    if task == "gsm8k":
        items = gsm8k.make_sample(cfg1["gsm8k"]["n"], cfg1["gsm8k"]["seed"])
        users = [cfg1["gsm8k"]["prompt"].format(question=x["question"]) for x in items]
        keys = [x["id"] for x in items]
    else:
        items = humaneval.load_problems()
        users = [cfg1["humaneval"]["prompt"].format(prompt=x["prompt"]) for x in items]
        keys = [x["task_id"] for x in items]
    if limit:
        items, users, keys = items[:limit], users[:limit], keys[:limit]
    return items, keys, [chat_ids(tok, sysp, u) for u in users]


def smoke(cfg, cfg1):
    """Both models, same chat template and system prompt, greedy: check five prompts for broken output."""
    out = {}
    for which in ("parent_model", "diffusion_model"):
        model, tok = load(cfg1[which], cfg1["dtype"])
        _, keys, prompts = prompts_for("gsm8k", tok, cfg1, limit=5)
        config = "parent" if which == "parent_model" else "threshold_0.9"
        rows, _ = run(model, prompts, config, cfg1, batch_size=5, seeds=list(range(5)))
        out[which] = [{"id": k, "prompt": tok.decode(p), "answer": tok.decode(r.tokens), "stopped": r.stopped}
                      for k, p, r in zip(keys, prompts, rows)]
        for o in out[which]:
            print("=" * 80, "\n", which, o["id"], "stopped:", o["stopped"], "\n", o["answer"])
        del model
    # the two tokenizers + templates must give the same prompt ids
    import torch

    torch.cuda.empty_cache()
    from transformers import AutoTokenizer

    t_par = AutoTokenizer.from_pretrained(cfg1["parent_model"])
    t_dif = AutoTokenizer.from_pretrained(cfg1["diffusion_model"], trust_remote_code=True)
    _, _, p1 = prompts_for("gsm8k", t_par, cfg1, limit=5)
    _, _, p2 = prompts_for("gsm8k", t_dif, cfg1, limit=5)
    out["same_prompt_ids"] = p1 == p2
    print("same prompt ids for both models:", p1 == p2)
    write_json(ROOT / "results" / "part1" / "smoke.json", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["gsm8k", "humaneval", "smoke"], required=True)
    ap.add_argument("--config", default="parent")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    cfg1 = cfg["part1"]
    seed_all(cfg["seed"])
    if args.task == "smoke":
        return smoke(cfg, cfg1)

    which = "parent_model" if args.config == "parent" else "diffusion_model"
    t_load = time.perf_counter()
    model, tok = load(cfg1[which], cfg1["dtype"])
    t_load = time.perf_counter() - t_load
    items, keys, prompts = prompts_for(args.task, tok, cfg1, args.limit)
    bs = args.batch or cfg1["sweep"]["batch_size"]
    # one seeded generator per problem (used by the random rule only)
    seeds = [cfg["seed"] * 100003 + i for i in range(len(prompts))]
    t0 = time.perf_counter()
    rows, batches = run(model, prompts, args.config, cfg1, bs, seeds)
    seconds = time.perf_counter() - t0

    recs = []
    for k, item, r in zip(keys, items, rows):
        text = tok.decode(r.tokens)
        rec = {"id": k, "answer": text, "n_tokens": len(r.tokens), "passes": r.passes, "stopped": r.stopped,
               "cut": (not r.stopped) and len(r.tokens) >= cfg1["max_answer_tokens"], "empty": len(r.tokens) == 0}
        if args.task == "gsm8k":
            pred, src = gsm8k.extract(text)
            rec.update(gold=item["gold"], pred=pred, pred_source=src, correct=gsm8k.is_correct(pred, item["gold"]))
        else:
            rec["completion"] = humaneval.extract_code(text)
        recs.append(rec)
    if args.task == "humaneval":
        probs = {x["task_id"]: x for x in items}
        res = humaneval.score(probs, {r["id"]: r["completion"] for r in recs}, cfg1["humaneval"]["timeout"])
        for r in recs:
            r["passed"], r["exec_result"] = res[r["id"]]["passed"], res[r["id"]]["result"]
    name = args.config + ("" if bs == cfg1["sweep"]["batch_size"] else f"_bs{bs}") + (f"_n{args.limit}" if args.limit else "")
    write_jsonl(OUT / args.task / f"{name}.jsonl", recs)
    metric = "correct" if args.task == "gsm8k" else "passed"
    acc = sum(r[metric] for r in recs) / len(recs)
    write_json(OUT / args.task / f"{name}.json", {
        "task": args.task, "config": args.config, "model": cfg1[which], "batch_size": bs, "n": len(recs),
        "accuracy": acc, "seconds": seconds, "load_seconds": t_load, "batches": batches, "gpu": gpu_info(),
        "git": git_rev(), "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    print(f"{args.task} {name}: {metric} {acc:.3f} on {len(recs)}, {seconds:.0f}s")


if __name__ == "__main__":
    main()
