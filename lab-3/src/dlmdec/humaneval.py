"""HumanEval: the prompt, code extraction, and scoring with the official harness (src/human_eval, unchanged
copy of openai/human-eval at commit b9453e8, whose execution is already enabled at that commit)."""

from __future__ import annotations

import re

FENCE = re.compile(r"```(?:[Pp]ython3?|py)?[ \t]*\n(.*?)```", re.S)


def load_problems() -> list[dict]:
    from datasets import load_dataset

    return [dict(r) for r in load_dataset("openai/openai_humaneval", split="test")]


def extract_code(answer: str) -> str:
    """The first fenced Python block of the answer, otherwise the whole answer."""
    m = FENCE.search(answer)
    return m.group(1) if m else answer


def score(problems: dict, completions: dict, timeout: float = 10.0, workers: int = 8) -> dict:
    """task_id -> passed (bool), with the harness's check_correctness (prompt + completion + tests)."""
    from concurrent.futures import ThreadPoolExecutor

    from human_eval.execution import check_correctness

    out = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(check_correctness, problems[tid], "\n" + completions[tid], timeout, i): tid
            for i, tid in enumerate(completions)
        }
        for f, tid in futs.items():
            r = f.result()
            out[tid] = {"passed": r["passed"], "result": r["result"]}
    return out
