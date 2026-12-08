from __future__ import annotations

import json

import numpy as np
import pandas as pd

from lcmoe.config import resolve

LIST_PREFIXES = ("Список", "Перелік", "Депутати", "Хронологія")


def is_prose(text: str) -> bool:
    lines = [line for line in text.split("\n") if line.strip()]
    short = sum(len(line) < 60 for line in lines) / max(len(lines), 1)
    return short < 0.5 and not text.startswith(LIST_PREFIXES)


def tokenize_np(tokenizer, texts: list[str], batch: int = 64) -> list[np.ndarray]:
    out = []
    for i in range(0, len(texts), batch):
        enc = tokenizer(texts[i : i + batch], add_special_tokens=False, return_attention_mask=False)
        out.extend(np.asarray(ids, dtype=np.int32) for ids in enc.input_ids)
    return out


def _first_long(tokenizer, df: pd.DataFrame, n: int, min_tokens: int, max_chars: int) -> list[tuple[str, np.ndarray]]:
    found: list[tuple[str, np.ndarray]] = []
    for start in range(0, len(df), 64):
        rows = df.iloc[start : start + 64]
        for doc_id, ids in zip(rows.id, tokenize_np(tokenizer, rows.text.str[:max_chars].tolist())):
            if len(ids) >= min_tokens:
                found.append((doc_id, ids[:min_tokens]))
        if len(found) >= n:
            return found[:n]
    raise ValueError(f"only {len(found)} documents with >= {min_tokens} tokens, need {n}")


def prepare_part1(config: dict, tokenizer) -> dict:
    p1 = config["part1"]
    rng = np.random.default_rng(config["seed"])
    doc_tokens = p1["scale"] * p1["train_len"] - 1

    df = pd.read_parquet(resolve(config["data"]["raw_long_docs"]), columns=["id", "source", "text"])
    df = df[~df.text.str[:2000].duplicated()]
    df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
    fiction = df[df.source == "fiction"]
    wiki = df[(df.source == "wikipedia") & df.text.map(is_prose)]

    n_fiction = round(p1["eval_docs"] * p1["eval_fiction_share"])
    eval_docs = _first_long(tokenizer, fiction, n_fiction, doc_tokens, 80_000)
    eval_docs += _first_long(tokenizer, wiki, p1["eval_docs"] - n_fiction, doc_tokens, 80_000)
    eval_ids = [doc_id for doc_id, _ in eval_docs]
    eval_sources = ["fiction"] * n_fiction + ["wikipedia"] * (p1["eval_docs"] - n_fiction)

    per_book = 2
    n_books = -(-p1["finetune"]["train_windows"] // per_book)
    train_pool = fiction[~fiction.id.isin(eval_ids)]
    books = _first_long(tokenizer, train_pool, n_books, per_book * doc_tokens, 160_000)
    windows = [
        np.concatenate([[tokenizer.bos_token_id], ids[w * doc_tokens : (w + 1) * doc_tokens]]).astype(np.int32)
        for _, ids in books
        for w in range(per_book)
    ][: p1["finetune"]["train_windows"]]
    train_ids = sorted({doc_id for doc_id, _ in books})
    assert not set(train_ids) & set(eval_ids), "training windows overlap the evaluation documents"

    out = resolve(config["data"]["processed"])
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "part1_eval.npy", np.stack([ids for _, ids in eval_docs]))
    np.save(out / "part1_train.npy", np.stack(windows))
    meta = {
        "eval_docs": len(eval_docs),
        "eval_source_counts": {s: eval_sources.count(s) for s in set(eval_sources)},
        "eval_doc_tokens": doc_tokens,
        "train_windows": len(windows),
        "train_books": len(train_ids),
        "eval_ids": eval_ids,
        "eval_sources": eval_sources,
        "train_ids": train_ids,
    }
    (out / "part1_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    return {k: v for k, v in meta.items() if not k.endswith(("_ids", "_sources"))}


def _pack(token_arrays: list[np.ndarray], seq_len: int) -> np.ndarray:
    flat = np.concatenate(token_arrays)
    n = len(flat) // seq_len
    return flat[: n * seq_len].reshape(n, seq_len)


def _with_boundaries(tokenizer, arrays: list[np.ndarray]) -> list[np.ndarray]:
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    return [np.concatenate([[bos], ids, [eos]]).astype(np.int32) for ids in arrays]


def prepare_part2(config: dict, tokenizer) -> dict:
    p2 = config["part2"]
    rng = np.random.default_rng(config["seed"])
    df = pd.read_parquet(resolve(config["data"]["raw_general"]), columns=["id", "source", "text"])
    df = df[~df.text.duplicated()]
    df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
    ids = _with_boundaries(tokenizer, tokenize_np(tokenizer, df.text.tolist()))
    n_tokens = np.array([len(x) for x in ids])
    n_bytes = df.text.map(lambda t: len(t.encode("utf-8"))).to_numpy()

    cum = np.cumsum(n_tokens)
    split = np.where(cum <= p2["test_tokens"], "test", np.where(cum <= p2["test_tokens"] + p2["val_tokens"], "val", "train"))

    out = resolve(config["data"]["processed"])
    out.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name in ("train", "val", "test"):
        mask = split == name
        packed = _pack([x for x, m in zip(ids, mask) if m], p2["seq_len"])
        np.save(out / f"part2_{name}.npy", packed)
        meta[name] = {
            "docs": int(mask.sum()),
            "sequences": len(packed),
            "tokens": int(n_tokens[mask].sum()),
            "bytes_per_token": float(n_bytes[mask].sum() / n_tokens[mask].sum()),
            "sources": df.source[mask].value_counts().to_dict(),
        }
    (out / "part2_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    return meta


def prepare_flores(config: dict, tokenizer, seq_len: int = 512) -> dict:
    df = pd.read_parquet(resolve(config["data"]["raw_flores"]))
    out = resolve(config["data"]["processed"])
    out.mkdir(parents=True, exist_ok=True)
    meta = {}
    for lang in ("ukr", "eng"):
        ids = tokenize_np(tokenizer, df[lang].tolist())
        np.save(out / f"flores_{lang}.npy", _pack(_with_boundaries(tokenizer, ids), seq_len))
        n_tokens = int(sum(len(x) for x in ids))
        meta[lang] = {
            "sentences": len(ids),
            "tokens": n_tokens,
            "tokens_per_sentence": n_tokens / len(ids),
            "chars_per_token": float(df[lang].str.len().sum() / n_tokens),
            "bytes_per_token": float(df[lang].map(lambda t: len(t.encode("utf-8"))).sum() / n_tokens),
        }
    meta["uk_over_en_tokens"] = meta["ukr"]["tokens"] / meta["eng"]["tokens"]
    (out / "flores_meta.json").write_text(json.dumps(meta, indent=1))
    return meta
