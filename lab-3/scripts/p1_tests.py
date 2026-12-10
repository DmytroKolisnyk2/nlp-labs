"""Part 1, task 3: the batched sampler against the reference sampler, on the GPU, in fp16.

1. Batch size 1: threshold 0.9 reproduces model.generate(..., threshold=0.9, small_block_size=8,
   use_block_cache=False, temperature=0) token for token on 20 problems.
2. Low-confidence with k = 1 reproduces threshold 1.0 (and both reproduce model.generate(threshold=1)).
3. A batch of 8 gives the same answers as the 8 problems one by one; where a token differs, report at the first
   difference the top-1 margin, the distance to tau and the gap between the confidences of the competing positions,
   next to their medians over all commits.

Output: results/part1/tests.json
"""

from __future__ import annotations

import statistics
import time

import torch

from dlmdec.common import ROOT, git_rev, gpu_info, load_config, write_json
from dlmdec.part1 import chat_ids, load
from dlmdec.sampler import BLOCK, Rule, diffusion_generate
from dlmdec import gsm8k


def strip_stop(seq: list[int], stop: int) -> list[int]:
    return seq[: seq.index(stop)] if stop in seq else seq


def step_quantities(rec: dict, tau: float) -> dict:
    """Near-tie quantities of one denoising step (masked positions of the current sub-block)."""
    p1, p2 = rec["p1"], rec["p2"]
    srt = sorted(p1, reverse=True)
    return {
        "top1_margin": min(a - b for a, b in zip(p1, p2)),  # closest call between two tokens at one position
        "dist_to_tau": min(abs(a - tau) for a in p1),  # closest call against the threshold
        "position_gap": (srt[0] - srt[1]) if len(srt) > 1 else None,  # closest call between two positions
    }


def first_difference(a: list[dict], b: list[dict]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x["pos"] != y["pos"] or x["commit"] != y["commit"] or [
            t for t, c in zip(x["tok"], x["commit"]) if c
        ] != [t for t, c in zip(y["tok"], y["commit"]) if c]:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main():
    cfg = load_config()
    c1, ct = cfg["part1"], cfg["part1"]["tests"]
    model, tok = load(c1["diffusion_model"], c1["dtype"])
    items = gsm8k.make_sample(c1["gsm8k"]["n"], c1["gsm8k"]["seed"])
    prompts = [chat_ids(tok, c1["system_prompt"], c1["gsm8k"]["prompt"].format(question=x["question"])) for x in items]
    mask_id, stop = c1["mask_id"], c1["stop_id"]
    nb = ct["reference_max_new_tokens"] // BLOCK
    out = {"gpu": gpu_info(), "git": git_rev(), "dtype": c1["dtype"], "max_new_tokens": ct["reference_max_new_tokens"]}

    # 1 and 2: batch size 1 against model.generate
    t0 = time.perf_counter()
    rows = []
    for i, p in enumerate(prompts[: ct["n_reference"]]):
        r = {"id": items[i]["id"]}
        for tau in (0.9, 1.0):
            ref = model.generate(torch.tensor([p], device=model.device), tokenizer=tok,
                                 max_new_tokens=ct["reference_max_new_tokens"], threshold=tau, small_block_size=8,
                                 use_block_cache=False, temperature=0)
            ref = strip_stop(ref[0, len(p):].tolist(), stop)
            mine = diffusion_generate(model, [p], Rule("threshold", tau=tau), mask_id, stop, num_blocks=nb)[0][0].tokens
            r[f"threshold_{tau}_equal"] = ref == mine
            r[f"threshold_{tau}_len"] = len(ref)
            if ref != mine:
                j = next((j for j, (x, y) in enumerate(zip(ref, mine)) if x != y), min(len(ref), len(mine)))
                r[f"threshold_{tau}_first_diff"] = j
            if tau == 1.0:
                lc = diffusion_generate(model, [p], Rule("low_confidence", k=1), mask_id, stop, num_blocks=nb)[0][0].tokens
                r["low_confidence_k1_equals_threshold_1"] = lc == mine
        rows.append(r)
        print(r, flush=True)
    out["reference"] = {
        "rows": rows,
        "threshold_0.9_equal": sum(r["threshold_0.9_equal"] for r in rows),
        "threshold_1.0_equal": sum(r["threshold_1.0_equal"] for r in rows),
        "low_confidence_k1_equals_threshold_1": sum(r["low_confidence_k1_equals_threshold_1"] for r in rows),
        "n": len(rows), "seconds": time.perf_counter() - t0,
    }

    # 3: a batch of 8 against the 8 problems one by one (threshold 0.9, the eval cut at 512 answer tokens)
    tau = 0.9
    rule = Rule("threshold", tau=tau)
    P = prompts[: ct["batch"]]
    kw = dict(max_answer_tokens=c1["max_answer_tokens"], record_commits=True)
    bat = diffusion_generate(model, P, rule, mask_id, stop, seeds=list(range(len(P))), **kw)[0]
    one = [diffusion_generate(model, [p], rule, mask_id, stop, seeds=[i], **kw)[0][0] for i, p in enumerate(P)]
    all_q = {"top1_margin": [], "dist_to_tau": [], "position_gap": []}
    for r in one:
        for rec in r.commit_gaps:
            for key, v in step_quantities(rec, tau).items():
                if v is not None:
                    all_q[key].append(v)
    med = {k: statistics.median(v) for k, v in all_q.items()}
    brows = []
    for i, (a, b) in enumerate(zip(bat, one)):
        same = a.tokens == b.tokens
        row = {"id": items[i]["id"], "same_answer": same, "len_batch": len(a.tokens), "len_single": len(b.tokens),
               "same_text": tok.decode(a.tokens) == tok.decode(b.tokens)}
        if not same:
            j = first_difference(a.commit_gaps, b.commit_gaps)
            if j is not None and j < len(b.commit_gaps):
                q = step_quantities(b.commit_gaps[j], tau)
                qa = step_quantities(a.commit_gaps[j], tau) if j < len(a.commit_gaps) else None
                row.update(first_diff_step=j, single_step=b.commit_gaps[j], batch_step=a.commit_gaps[j] if qa else None,
                           single=q, batch=qa,
                           near_tie=[k for k, v in q.items() if v is not None and v < 0.02])
        brows.append(row)
        print(row, flush=True)
    out["batch_vs_single"] = {"rows": brows, "same": sum(r["same_answer"] for r in brows), "n": len(brows),
                              "medians_over_all_commits": med,
                              "n_steps": {k: len(v) for k, v in all_q.items()}}
    write_json(ROOT / "results" / "part1" / "tests.json", out)
    print("reference 0.9:", out["reference"]["threshold_0.9_equal"], "/", len(rows),
          "| 1.0:", out["reference"]["threshold_1.0_equal"],
          "| lowconf k1 == tau 1:", out["reference"]["low_confidence_k1_equals_threshold_1"],
          "| batch == single:", out["batch_vs_single"]["same"], "/", len(brows))


if __name__ == "__main__":
    main()
