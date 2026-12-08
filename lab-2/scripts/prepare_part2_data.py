"""Part 2 data (CPU only): tokenised chat data with assistant-only labels, IFEval and AlpacaEval prompts.

train: a seeded sample of smol-smoltalk (train split) conversations of at most max_len tokens after the chat
       template, in a fixed order (the training script takes a prefix of it, sized by the timing run), plus all
       everyday-conversations train_sft dialogues
val:   held-out conversations from the test splits of both datasets (never used for training)
ifeval.jsonl:  the 541 IFEval prompts with their instruction ids and kwargs
alpaca100.jsonl: 100 AlpacaEval instructions sampled with a fixed seed (pairwise judge)
"""

import argparse
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from huggingface_hub import hf_hub_download

from selssm.chat import check_encoding, encode, load_tokenizer
from selssm.common import load_config


def tokenised(tok, convs, max_len, keep=None):
    out = []
    for c in convs:
        msgs = [{"role": m["role"], "content": m["content"]} for m in c["messages"]]
        if not any(m["role"] == "assistant" and m["content"].strip() for m in msgs):
            continue
        ids, labels = encode(tok, msgs)
        if len(ids) > max_len:
            continue
        out.append({"source": c["source"], "id": c["id"], "input_ids": ids, "labels": labels, "messages": msgs})
        if keep and len(out) >= keep:
            break
    return out


def dump(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)["part2"]
    d = cfg["data"]
    out = Path(d["processed"])
    tok = load_tokenizer(cfg["base_model"])
    rng = np.random.default_rng(d["seed"])
    summary = {}

    smol = load_dataset("HuggingFaceTB/smol-smoltalk")
    every = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k")
    check_encoding(tok, [{"role": m["role"], "content": m["content"]} for m in smol["train"][0]["messages"]])

    # training pool: seeded order of smol-smoltalk train, filtered to max_len, plus everyday train_sft
    order = rng.permutation(len(smol["train"]))[: d["smol_pool_scan"]]
    sm = smol["train"].select(order)
    convs = ({"messages": r["messages"], "source": f"smol:{r['source']}", "id": f"smol-train:{int(i)}"}
             for r, i in zip(sm, order))
    smol_train = tokenised(tok, convs, d["max_len"], keep=d["smol_pool"])
    ev = ({"messages": r["messages"], "source": "everyday", "id": f"everyday-train:{i}"}
          for i, r in enumerate(every["train_sft"]))
    every_train = tokenised(tok, ev, d["max_len"])
    dump(out / "train_smol.jsonl", smol_train)
    dump(out / "train_everyday.jsonl", every_train)

    # validation: held-out test splits
    vorder = rng.permutation(len(smol["test"]))[: d["val_smol"] * 2]
    vs = ({"messages": smol["test"][int(i)]["messages"], "source": f"smol:{smol['test'][int(i)]['source']}",
           "id": f"smol-test:{int(i)}"} for i in vorder)
    val = tokenised(tok, vs, d["max_len"], keep=d["val_smol"])
    ve = ({"messages": r["messages"], "source": "everyday", "id": f"everyday-test:{i}"}
          for i, r in enumerate(every["test_sft"]))
    val += tokenised(tok, ve, d["max_len"])
    dump(out / "val.jsonl", val)

    for name, rows in (("train_smol", smol_train), ("train_everyday", every_train), ("val", val)):
        n_tok = [len(r["input_ids"]) for r in rows]
        n_lab = [sum(t != -100 for t in r["labels"]) for r in rows]
        summary[name] = {"conversations": len(rows), "tokens": int(sum(n_tok)), "assistant_tokens": int(sum(n_lab)),
                         "mean_tokens": round(float(np.mean(n_tok)), 1), "max_tokens": int(max(n_tok))}
        print(name, summary[name], flush=True)

    # evaluation prompts
    ife = load_dataset("google/IFEval")["train"]
    dump(out / "ifeval.jsonl", [dict(r) for r in ife])
    f = hf_hub_download("tatsu-lab/alpaca_eval", "alpaca_eval.json", repo_type="dataset")
    alpaca = json.load(open(f))
    pick = np.random.default_rng(d["alpaca_seed"]).choice(len(alpaca), size=d["alpaca_n"], replace=False)
    dump(out / "alpaca100.jsonl", [{"idx": int(i), "instruction": alpaca[int(i)]["instruction"],
                                     "dataset": alpaca[int(i)]["dataset"]} for i in sorted(pick)])
    summary["ifeval"] = len(ife)
    summary["alpaca"] = {"file_size": len(alpaca), "sampled": len(pick), "seed": d["alpaca_seed"]}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
