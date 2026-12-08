"""Text sources, held-out evaluation samples and packed training sequences for Part 1.

English: the uncopyrighted Pile (monology/pile-uncopyrighted). `test.jsonl.zst` gives the held-out
evaluation sample, `val.jsonl.zst` the fixed 200k-token sample for the recovery curves, and the beginning of
`train/00.jsonl.zst` (streamed, never downloaded whole) the calibration set and the recovery-training pool.
Ukrainian: Kobza (Goader/kobza), one parquet shard, used for evaluation only.

Evaluation samples are stored as documents (one token array each, cut to the fixed length); training data as
packed sequences of `seq_len` tokens with the end-of-text token between documents, which is how the Pile was
fed to mamba-130m in pretraining.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import requests
import zstandard

PILE_REPO = "monology/pile-uncopyrighted"
HF_RESOLVE = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"


# ---------------------------------------------------------------------------------------------- reading


def iter_jsonl_zst(path_or_url: str, max_bytes: int | None = None):
    """Yield the JSON records of a .jsonl.zst file, local or streamed over HTTP (stops after max_bytes read)."""
    if str(path_or_url).startswith("http"):
        resp = requests.get(path_or_url, stream=True, timeout=60)
        resp.raise_for_status()
        raw = resp.raw
    else:
        raw = open(path_or_url, "rb")
    try:
        reader = zstandard.ZstdDecompressor(max_window_size=2**31).stream_reader(raw)
        text = io.TextIOWrapper(reader, encoding="utf-8")
        for line in text:
            if max_bytes is not None and raw.tell() > max_bytes:
                break
            line = line.strip()
            if line:
                yield json.loads(line)
    finally:
        raw.close()


def pile_url(path: str) -> str:
    return HF_RESOLVE.format(repo=PILE_REPO, path=path)


# --------------------------------------------------------------------------------------------- tokens


def bytes_to_unicode() -> dict[int, str]:
    """The GPT-2 byte-to-character table used by byte-level BPE vocabularies."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def token_byte_lengths(tokenizer) -> np.ndarray:
    """UTF-8 byte length of every token of a byte-level BPE tokenizer (special tokens count 0 bytes).

    Summing it over the token ids of a text gives exactly len(text.encode('utf-8')), also for a token
    sequence cut in the middle of a multi-byte character.
    """
    byte_decoder = {c: b for b, c in bytes_to_unicode().items()}
    special = set(tokenizer.all_special_ids)
    added = {i for i in tokenizer.added_tokens_decoder} if hasattr(tokenizer, "added_tokens_decoder") else set()
    out = np.zeros(len(tokenizer), dtype=np.int32)
    for i, tok in enumerate(tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))):
        if i in special or tok is None:
            continue
        if i in added:  # added (non-BPE) tokens are stored as plain text, e.g. runs of spaces
            out[i] = len(tok.encode("utf-8"))
        else:
            out[i] = len(bytes(byte_decoder[c] for c in tok))
    return out


# ------------------------------------------------------------------------------------ evaluation docs


class ArrowTexts:
    """Index an Arrow string column lazily (a Kobza shard holds several GB of text)."""

    def __init__(self, column):
        self.column = column

    def __len__(self):
        return len(self.column)

    def __getitem__(self, i):
        return self.column[int(i)].as_py()



def sample_eval_docs(
    texts,
    ids: list[str],
    tokenizer,
    seed: int,
    target_tokens: int,
    min_docs: int,
    max_doc_tokens: int,
    batch: int = 256,
) -> dict:
    """Draw documents in a seeded random order, cut each to max_doc_tokens, until both targets are met.

    Returns {"tokens": concatenated uint16 ids, "offsets": (n+1,) int64, "ids": [...], "orig_lengths": [...]}.
    """
    order = np.random.default_rng(seed).permutation(len(texts))
    chunks, offsets, picked, orig = [], [0], [], []
    total = 0
    for start in range(0, len(order), batch):
        idx = order[start : start + batch]
        enc = tokenizer([texts[i] for i in idx], add_special_tokens=False).input_ids
        for i, toks in zip(idx, enc):
            if not toks:
                continue
            orig.append(len(toks))
            toks = toks[:max_doc_tokens]
            chunks.append(np.asarray(toks, dtype=np.uint16))
            total += len(toks)
            offsets.append(total)
            picked.append(ids[i])
            if total >= target_tokens and len(picked) >= min_docs:
                return {
                    "tokens": np.concatenate(chunks),
                    "offsets": np.asarray(offsets, dtype=np.int64),
                    "ids": picked,
                    "orig_lengths": np.asarray(orig, dtype=np.int64),
                }
    raise ValueError(f"not enough documents: {len(picked)} docs, {total} tokens")


def save_docs(path: Path, sample: dict, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, tokens=sample["tokens"], offsets=sample["offsets"], orig_lengths=sample["orig_lengths"])
    meta = dict(meta, n_docs=len(sample["ids"]), n_tokens=int(sample["offsets"][-1]))
    path.with_suffix(".json").write_text(json.dumps({"meta": meta, "ids": sample["ids"]}, indent=1))


def load_docs(path: Path) -> list[np.ndarray]:
    z = np.load(path)
    tok, off = z["tokens"], z["offsets"]
    return [tok[off[i] : off[i + 1]] for i in range(len(off) - 1)]


# ---------------------------------------------------------------------------------------- packing


class Packer:
    """Concatenate documents with an end-of-text token and cut fixed-length sequences."""

    def __init__(self, seq_len: int, eos_id: int):
        self.seq_len, self.eos_id = seq_len, eos_id
        self.buf: list[int] = []
        self.seqs: list[np.ndarray] = []

    def add(self, toks: list[int]) -> None:
        self.buf.extend(toks)
        self.buf.append(self.eos_id)
        while len(self.buf) >= self.seq_len:
            self.seqs.append(np.asarray(self.buf[: self.seq_len], dtype=np.uint16))
            self.buf = self.buf[self.seq_len :]

    def array(self) -> np.ndarray:
        return np.stack(self.seqs) if self.seqs else np.zeros((0, self.seq_len), np.uint16)


def pack_stream(records, tokenizer, seq_len: int, n_seqs: int, eos_id: int, batch: int = 256):
    """Pack documents from `records` (iterator of dicts with 'text') into exactly n_seqs sequences.

    Returns (array (n_seqs, seq_len) uint16, number of documents consumed). The tail of the last
    document stays unused.
    """
    packer = Packer(seq_len, eos_id)
    docs = 0
    pending = []
    for rec in records:
        pending.append(rec["text"])
        if len(pending) < batch:
            continue
        for toks in tokenizer(pending, add_special_tokens=False).input_ids:
            packer.add(toks)
            docs += 1
            if len(packer.seqs) >= n_seqs:
                return packer.array()[:n_seqs], docs
        pending = []
    for toks in tokenizer(pending, add_special_tokens=False).input_ids if pending else []:
        packer.add(toks)
        docs += 1
        if len(packer.seqs) >= n_seqs:
            return packer.array()[:n_seqs], docs
    raise ValueError(f"stream ended after {len(packer.seqs)} sequences, wanted {n_seqs}")
