from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pandas as pd
import sacrebleu

from lcmoe.config import resolve

WORD = re.compile(r"\w+|[^\w\s]")


def source_sentence(src: str) -> str:
    return src.split(": ", 1)[1] if ": " in src else src


def load_gec(config: dict) -> dict[str, pd.DataFrame]:
    p3 = config["part3"]
    train = pd.read_parquet(resolve(p3["raw_train"])).query("task == 'gec'")
    test = pd.read_parquet(resolve(p3["raw_test"])).query("task == 'gec'")
    train = train.sample(frac=1.0, random_state=config["seed"]).reset_index(drop=True)
    n_val = p3["val_examples"]
    test = test.sample(n=min(p3["test_examples"], len(test)), random_state=config["seed"]).reset_index(drop=True)
    train_part = train.iloc[n_val:].reset_index(drop=True)
    if p3.get("max_train_examples"):
        train_part = train_part.head(p3["max_train_examples"])
    return {"train": train_part, "val": train.iloc[:n_val].reset_index(drop=True), "test": test}


def chat_example(tokenizer, src: str, tgt: str, max_len: int) -> tuple[list[int], list[int]]:
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": src}], tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    target_ids = tokenizer(tgt + "<|im_end|>", add_special_tokens=False).input_ids
    ids = (prompt_ids + target_ids)[:max_len]
    labels = ([-100] * len(prompt_ids) + target_ids)[:max_len]
    return ids, labels


def prompt_ids(tokenizer, src: str) -> list[int]:
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": src}], tokenize=False, add_generation_prompt=True)
    return tokenizer(prompt, add_special_tokens=False).input_ids


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def gleu(sources: list[str], hypotheses: list[str], references: list[str], max_n: int = 4) -> float:
    num = np.zeros(max_n)
    den = np.zeros(max_n)
    hyp_len = ref_len = 0
    for s, h, r in zip(sources, hypotheses, references):
        s_tok, h_tok, r_tok = WORD.findall(s), WORD.findall(h), WORD.findall(r)
        hyp_len += len(h_tok)
        ref_len += len(r_tok)
        for n in range(1, max_n + 1):
            s_ng, h_ng, r_ng = _ngrams(s_tok, n), _ngrams(h_tok, n), _ngrams(r_tok, n)
            s_not_r = s_ng - r_ng
            num[n - 1] += max(sum((h_ng & r_ng).values()) - sum((h_ng & s_not_r).values()), 0)
            den[n - 1] += max(len(h_tok) + 1 - n, 0)
    if hyp_len == 0 or np.any(num == 0):
        return 0.0
    log_bp = min(0.0, 1 - ref_len / hyp_len)
    return math.exp(log_bp + np.mean(np.log(num / den))) * 100


def gec_metrics(sources: list[str], hypotheses: list[str], references: list[str]) -> dict:
    hyp = [h.strip() for h in hypotheses]
    return {
        "gleu": gleu(sources, hyp, references),
        "bleu": sacrebleu.corpus_bleu(hyp, [references]).score,
        "chrf++": sacrebleu.corpus_chrf(hyp, [references], word_order=2).score,
        "exact_match": float(np.mean([h == r.strip() for h, r in zip(hyp, references)]) * 100),
    }
