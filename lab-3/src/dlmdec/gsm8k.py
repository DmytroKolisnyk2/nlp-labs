"""GSM8K: the fixed sample, the prompt, and one answer-extraction rule for both models."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .common import ROOT, read_json, write_json

SAMPLE = ROOT / "data" / "gsm8k_300.json"


def gold_of(answer: str) -> str:
    return answer.split("####")[-1].strip()


def make_sample(n: int, seed: int, path: Path = SAMPLE) -> list[dict]:
    """n test problems chosen with a seeded permutation; saved once and reused by every configuration."""
    if path.exists():
        return read_json(path)
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    idx = np.random.default_rng(seed).permutation(len(ds))[:n].tolist()
    rows = [{"id": int(i), "question": ds[i]["question"], "gold": gold_of(ds[i]["answer"])} for i in idx]
    write_json(path, rows)
    return rows


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...}, with nested braces."""
    start = text.rfind("\\boxed")
    while start != -1:
        i = text.find("{", start)
        if i == -1:
            return None
        depth, j = 0, i
        while j < len(text):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    return text[i + 1 : j]
            j += 1
        start = text.rfind("\\boxed", 0, start)  # unclosed: try an earlier one
    return None


NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def to_number(s: str) -> float | None:
    """A number from an answer string after removing thousands separators, currency signs and units."""
    if s is None:
        return None
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\\text\{[^}]*\}|\\mathrm\{[^}]*\}", "", s)  # units written in LaTeX
    s = s.replace("\\!", "").replace("{,}", ",").replace("\\,", "")
    fr = re.search(r"\\d?frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", s)
    if fr:
        try:
            return float(fr.group(1)) / float(fr.group(2))
        except (ValueError, ZeroDivisionError):
            pass
    m = NUM.findall(s)
    if not m:
        return None
    try:
        return float(m[-1].replace(",", ""))
    except ValueError:
        return None


def extract(text: str) -> tuple[float | None, str]:
    """The content of \\boxed{}, otherwise the last number of the answer. Returns (number, source)."""
    b = last_boxed(text)
    if b is not None:
        v = to_number(b)
        if v is not None:
            return v, "boxed"
    return to_number(text), "last_number"


def is_correct(pred: float | None, gold: str) -> bool:
    g = to_number(gold)
    return pred is not None and g is not None and abs(pred - g) < 1e-6 * max(1.0, abs(g))
