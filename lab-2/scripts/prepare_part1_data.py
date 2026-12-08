"""Build every Part 1 data file (CPU only; run once).

data/part1/eval_en.npz     held-out English sample: documents of test.jsonl.zst, seeded order, each cut to 2,047
                           tokens (+1 end-of-text token in front at evaluation = 2,048), >= 2M tokens, >= 1,000 docs
data/part1/eval_uk.npz     the same for Kobza (Ukrainian)
data/part1/val_curve.npy   200k tokens of val.jsonl.zst packed into 2,048-token sequences (recovery curves)
data/part1/calib.npy       1M tokens from the start of train/00.jsonl.zst, packed (calibration of static params)
data/part1/train_pool.npy  the following documents of train/00, packed: steps x 16 sequences (recovery training)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from selssm.data import ArrowTexts, iter_jsonl_zst, pack_stream, pile_url, sample_eval_docs, save_docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))["part1"]
    dcfg, seq_len = cfg["data"], cfg["seq_len"]
    raw, out = Path(dcfg["raw_dir"]), Path(dcfg["processed"])
    raw.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    eos = tok.eos_token_id
    summary = {}

    # held-out English sample (test split)
    p = out / "eval_en.npz"
    if not p.exists():
        t0 = time.time()
        f = hf_hub_download("monology/pile-uncopyrighted", "test.jsonl.zst", repo_type="dataset", local_dir=raw)
        texts, ids, sets = [], [], []
        for i, rec in enumerate(iter_jsonl_zst(f)):
            texts.append(rec["text"])
            ids.append(f"test:{i}")
            sets.append(rec.get("meta", {}).get("pile_set_name"))
        c = dcfg["eval_en"]
        s = sample_eval_docs(texts, ids, tok, c["seed"], c["target_tokens"], c["min_docs"], seq_len - 1)
        pos = {k: j for j, k in enumerate(ids)}
        subsets = {}
        for k in s["ids"]:
            name = sets[pos[k]]
            subsets[name] = subsets.get(name, 0) + 1
        save_docs(p, s, {"source": "monology/pile-uncopyrighted test.jsonl.zst", "file_docs": len(texts),
                         "seed": c["seed"], "max_doc_tokens": seq_len - 1, "pile_subsets": subsets})
        summary["eval_en"] = {"docs": len(s["ids"]), "tokens": int(s["offsets"][-1]), "sec": round(time.time() - t0)}
        del texts, ids, sets
        print(summary["eval_en"], flush=True)

    # held-out Ukrainian sample (Kobza, one shard)
    p = out / "eval_uk.npz"
    if not p.exists():
        t0 = time.time()
        c = dcfg["eval_uk"]
        fname = Path(c["file"]).name
        f = hf_hub_download("Goader/kobza", fname, repo_type="dataset", local_dir=raw / "kobza")
        table = pq.read_table(f, columns=["id", "text", "source"])
        texts, ids = ArrowTexts(table.column("text")), table.column("id").to_pylist()
        s = sample_eval_docs(texts, ids, tok, c["seed"], c["target_tokens"], c["min_docs"], seq_len - 1)
        src = table.column("source").to_pylist()
        pos = {k: j for j, k in enumerate(ids)}
        sources = {}
        for k in s["ids"]:
            sources[src[pos[k]]] = sources.get(src[pos[k]], 0) + 1
        save_docs(p, s, {"source": f"Goader/kobza {fname}", "file_docs": len(texts), "seed": c["seed"],
                         "max_doc_tokens": seq_len - 1, "kobza_sources": sources})
        summary["eval_uk"] = {"docs": len(s["ids"]), "tokens": int(s["offsets"][-1]), "sec": round(time.time() - t0)}
        del texts, ids, table
        print(summary["eval_uk"], flush=True)

    # fixed validation sample for the recovery curves (val split), packed
    p = out / "val_curve.npy"
    if not p.exists():
        f = hf_hub_download("monology/pile-uncopyrighted", "val.jsonl.zst", repo_type="dataset", local_dir=raw)
        c = dcfg["val_curve"]
        recs = list(iter_jsonl_zst(f))
        order = np.random.default_rng(c["seed"]).permutation(len(recs))
        n_seqs = -(-c["tokens"] // seq_len)
        arr, ndocs = pack_stream((recs[i] for i in order), tok, seq_len, n_seqs, eos)
        np.save(p, arr)
        summary["val_curve"] = {"seqs": len(arr), "tokens": int(arr.size), "docs": ndocs}
        del recs
        print(summary["val_curve"], flush=True)

    # calibration set and recovery-training pool: one pass over the start of train/00
    pc, pt = out / "calib.npy", out / "train_pool.npy"
    if not (pc.exists() and pt.exists()):
        t0 = time.time()
        r = cfg["recovery"]
        n_train = r["steps"] * r["micro_batch"] * r["grad_accum"]
        n_cal = -(-dcfg["calibration_tokens"] // seq_len)
        stream = iter_jsonl_zst(pile_url(dcfg["train_file"]))
        cal, cal_docs = pack_stream(stream, tok, seq_len, n_cal, eos)
        train, train_docs = pack_stream(stream, tok, seq_len, n_train, eos)
        np.save(pc, cal)
        np.save(pt, train)
        summary["calib"] = {"seqs": len(cal), "tokens": int(cal.size), "docs": cal_docs}
        summary["train_pool"] = {"seqs": len(train), "tokens": int(train.size), "docs": train_docs,
                                 "sec": round(time.time() - t0)}
        print(summary["calib"], summary["train_pool"], flush=True)

    sp = out / "summary.json"
    old = json.loads(sp.read_text()) if sp.exists() else {}
    old.update(summary)
    sp.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
