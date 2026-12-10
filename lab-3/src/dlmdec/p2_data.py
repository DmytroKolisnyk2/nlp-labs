"""Part 2 data: every decision as one record with its option list, built once with fixed seeds and saved to disk.

A record:
    {"id", "source": banking|td|ua, "split", "qtype": choice|noul, "context", "question", "options": [str],
     "gold": index of the gold option, "intent_seen": bool (BANKING77 only), "statement": str (Nouls, for R3)}

BANKING77: label names with "_" -> " " and a trailing "?" removed; 17 intents held out of training. Every item is a
Choice with K = 8 options in a seeded random order: the gold intent and 7 distractors (seen intents for training
items and for test queries of seen intents; the other held-out intents for test queries of held-out intents).
Typed Decisions: the Choice and Noul questions (Score is not used); Choice options are "name: description"; for the
option readouts a Noul becomes two options "yes: {description of true}" / "no: {description of false}" (plain "yes" /
"no" when it has no descriptions), gold true -> yes. UAReviews: the five intent categories as options.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from .common import ROOT, read_jsonl, write_json, write_jsonl

DATA = ROOT / "data" / "part2"

HELD_OUT = [
    "automatic top up", "balance not updated after bank transfer", "beneficiary not allowed",
    "card payment not recognised", "declined cash withdrawal", "exchange rate", "failed transfer",
    "get disposable virtual card", "passcode forgotten", "pending top up", "pending transfer", "receiving money",
    "reverted card payment", "top up reverted", "topping up by card", "transfer fee charged", "transfer into account",
]
K_BANKING = 8
BANKING_Q = "Which intent does this banking customer query express?"
UA_Q = "What is the intent of this customer review?"


def intent_name(label: str) -> str:
    return label.replace("_", " ").rstrip("?").strip()


def banking_records(seed: int, val_frac: float) -> dict[str, list[dict]]:
    from datasets import load_dataset

    ds = load_dataset("legacy-datasets/banking77")
    names = [intent_name(n) for n in ds["train"].features["label"].names]
    assert len(set(names)) == 77 and set(HELD_OUT) <= set(names), "held-out names must match the label names"
    held = set(HELD_OUT)
    seen = [n for n in names if n not in held]
    assert len(seen) == 60
    rng = random.Random(seed)

    def make(i, split, text, gold_name):
        pool = [n for n in (HELD_OUT if gold_name in held else seen) if n != gold_name]
        opts = rng.sample(pool, K_BANKING - 1) + [gold_name]
        rng.shuffle(opts)
        return {"id": f"b77_{split}_{i}", "source": "banking", "split": split, "qtype": "choice", "context": text,
                "question": BANKING_Q, "options": opts, "gold": opts.index(gold_name),
                "intent_seen": gold_name not in held}

    train = [(i, r["text"], names[r["label"]]) for i, r in enumerate(ds["train"]) if names[r["label"]] not in held]
    order = list(range(len(train)))
    random.Random(seed).shuffle(order)
    n_val = round(val_frac * len(train))
    val_idx = set(order[:n_val])
    out = {"train": [], "val": [], "test": []}
    for j, (i, text, g) in enumerate(train):
        out["val" if j in val_idx else "train"].append(make(i, "val" if j in val_idx else "train", text, g))
    for i, r in enumerate(ds["test"]):
        out["test"].append(make(i, "test", r["text"], names[r["label"]]))
    return out


def _context_of_state(state: str) -> str:
    return json.dumps(json.loads(state), indent=1, ensure_ascii=False)


def td_records(seed: int, val_frac: float) -> dict[str, list[dict]]:
    from datasets import load_dataset

    ds = load_dataset("LocalLLaMA/typed-decisions", "all")
    out = {"train": [], "val": [], "test": []}

    def case_records(x, split):
        recs = []
        qs, gold = json.loads(x["questions"]), json.loads(x["gold"])
        ctx = _context_of_state(x["state"])
        for qname, q in qs.items():
            g = gold[qname]["label"]
            base = {"id": f"td_{x['id']}_{qname}", "source": "td", "split": split, "case": x["id"],
                    "workflow": x["workflow"], "context": ctx, "question": q["instructions"]}
            if q["type"] == "choice":
                names = list(q["criteria"])
                recs.append(dict(base, qtype="choice", options=[f"{n}: {q['criteria'][n]}" for n in names],
                                 gold=names.index(g)))
            elif q["type"] == "noul":
                crit = q.get("criteria")
                opts = [f"yes: {crit['true']}", f"no: {crit['false']}"] if crit else ["yes", "no"]
                stmt = q["instructions"] + (f" (true means: {crit['true']})" if crit else "")
                recs.append(dict(base, qtype="noul", options=opts, gold=0 if g == "true" else 1, statement=stmt))
        return recs

    cases = list(ds["train"])
    order = list(range(len(cases)))
    random.Random(seed + 1).shuffle(order)
    val_cases = set(order[: round(val_frac * len(cases))])
    for j, x in enumerate(cases):
        sp = "val" if j in val_cases else "train"
        out[sp].extend(case_records(x, sp))
    for x in ds["test"]:
        out["test"].extend(case_records(x, "test"))
    return out


def ua_records() -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("KSE-RESEARCH-Group/UAReviews")["train"]
    cats = sorted(set(ds["final_category"]))
    assert len(cats) == 5
    return [{"id": f"ua_{r['id']}", "source": "ua", "split": "test", "qtype": "choice", "context": r["content"],
             "question": UA_Q, "options": cats, "gold": cats.index(r["final_category"])}
            for r in ds if r["split"] == "test"]


def build(seed: int, val_frac: float, path: Path = DATA) -> dict:
    """Write every split with its option lists; the training order is a seeded shuffle of banking + td train."""
    b, t = banking_records(seed, val_frac), td_records(seed, val_frac)
    files = {
        "train": b["train"] + t["train"],
        "val_banking": b["val"],
        "val_td": t["val"],
        "test_banking": b["test"],
        "test_td": t["test"],
        "test_ua": ua_records(),
    }
    random.Random(seed).shuffle(files["train"])
    for name, recs in files.items():
        write_jsonl(path / f"{name}.jsonl.gz", recs)
    summary = {name: {"n": len(r), "choice": sum(x["qtype"] == "choice" for x in r),
                      "noul": sum(x["qtype"] == "noul" for x in r)} for name, r in files.items()}
    summary["held_out_intents"] = HELD_OUT
    write_json(path / "summary.json", summary)
    return summary


def load(name: str, path: Path = DATA) -> list[dict]:
    return read_jsonl(path / f"{name}.jsonl.gz")


def reversed_options(rec: dict) -> dict:
    opts = rec["options"][::-1]
    return dict(rec, options=opts, gold=len(opts) - 1 - rec["gold"], id=rec["id"] + "_rev")
