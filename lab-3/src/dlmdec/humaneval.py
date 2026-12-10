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
    """task_id -> passed (bool), with the harness's check_correctness (prompt + completion + tests).

    The harness forks a process per completion. It runs in a fresh interpreter (`python -m dlmdec.humaneval`) that
    imports nothing but the harness: in the generating process, libraries loaded with the model (filelock's fork
    audit hook, tokenizers' thread pool) make forking unsafe or refused."""
    import json
    import subprocess
    import sys
    import tempfile

    jobs = [{"problem": problems[tid], "completion": "\n" + completions[tid], "timeout": timeout, "i": i}
            for i, tid in enumerate(completions)]
    with tempfile.TemporaryDirectory() as d:
        src, dst = f"{d}/in.json", f"{d}/out.json"
        with open(src, "w") as f:
            json.dump({"jobs": jobs, "workers": workers}, f)
        subprocess.run([sys.executable, "-m", "dlmdec.humaneval", src, dst], check=True)
        with open(dst) as f:
            res = json.load(f)
    return {tid: res[str(i)] for i, tid in enumerate(completions)}


def _score_in_this_process(src: str, dst: str) -> None:
    import json
    from concurrent.futures import ThreadPoolExecutor

    from human_eval.execution import check_correctness

    spec = json.load(open(src))
    out = {}
    with ThreadPoolExecutor(max_workers=spec["workers"]) as ex:
        futs = {ex.submit(check_correctness, j["problem"], j["completion"], j["timeout"], j["i"]): j["i"]
                for j in spec["jobs"]}
        for f, i in futs.items():
            r = f.result()
            out[str(i)] = {"passed": r["passed"], "result": r["result"]}
    json.dump(out, open(dst, "w"))


if __name__ == "__main__":
    import sys

    _score_in_this_process(sys.argv[1], sys.argv[2])
