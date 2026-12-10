"""Part 1 glue: loading both models, building prompts, and running one decoding configuration over a list of prompts."""

from __future__ import annotations

import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .sampler import Rule, ar_generate, diffusion_generate


def load(name: str, dtype: str = "float16", device: str = "cuda"):
    dt = getattr(torch, dtype)
    remote = "Fast_dLLM" in name
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=remote)
    model = AutoModelForCausalLM.from_pretrained(name, trust_remote_code=remote, torch_dtype=dt).to(device).eval()
    return model, tok


def chat_ids(tok, system: str, user: str) -> list[int]:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)


def parse_config(name: str) -> Rule | None:
    """'parent' -> None (autoregressive); 'threshold_0.9', 'low_confidence_k4', 'margin_k2', 'random_k1'."""
    if name == "parent":
        return None
    if name.startswith("threshold_"):
        return Rule("threshold", tau=float(name.split("_")[1]))
    kind, k = name.rsplit("_k", 1)
    return Rule(kind, k=int(k))


def run(model, prompts: list[list[int]], config: str, cfg1: dict, batch_size: int, seeds: list[int],
        max_answer_tokens: int | None = None, record_commits: bool = False, log=print) -> tuple[list, list]:
    """Decode all prompts in consecutive batches. Returns per-row records and per-batch records."""
    rule = parse_config(config)
    max_ans = max_answer_tokens or cfg1["max_answer_tokens"]
    rows, batches = [], []
    t0 = time.perf_counter()
    for s in range(0, len(prompts), batch_size):
        chunk = prompts[s : s + batch_size]
        if rule is None:
            res, st = ar_generate(model, chunk, cfg1["parent_stop_ids"], max_ans)
        else:
            res, st = diffusion_generate(model, chunk, rule, cfg1["mask_id"], cfg1["stop_id"],
                                         max_answer_tokens=max_ans, seeds=seeds[s : s + batch_size],
                                         record_commits=record_commits)
        batches.append({"start": s, "size": len(chunk), "calls": st.calls, "seconds": st.seconds,
                        "answer_tokens": sum(len(r.tokens) for r in res)})
        rows.extend(res)
        done = s + len(chunk)
        log(f"  {config} bs{batch_size}: {done}/{len(prompts)} {time.perf_counter() - t0:.0f}s "
            f"(batch {st.seconds:.1f}s, {st.calls} calls)")
    return rows, batches
