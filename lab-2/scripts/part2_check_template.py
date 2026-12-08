"""Decode the label mask of one training conversation (report evidence for the assistant-only loss).

Writes results/part2/label_mask_example.txt: the rendered conversation with the labelled spans in [[...]],
and the labelled tokens decoded on their own.
"""

import json
from pathlib import Path

from selssm.chat import IGNORE, check_encoding, encode, load_tokenizer
from selssm.common import load_config
from selssm.sft import read_jsonl


def main():
    cfg = load_config("config.yaml")["part2"]
    tok = load_tokenizer(cfg["base_model"])
    row = next(r for r in read_jsonl(Path(cfg["data"]["processed"]) / "train_everyday.jsonl")
               if sum(m["role"] == "assistant" for m in r["messages"]) >= 2)
    check_encoding(tok, row["messages"])
    ids, labels = encode(tok, row["messages"])
    assert ids == row["input_ids"] and labels == row["labels"]
    pieces, cur, cur_lab = [], [], None
    for t, y in zip(ids, labels):
        lab = y != IGNORE
        if cur and lab != cur_lab:
            pieces.append((tok.decode(cur), cur_lab))
            cur = []
        cur.append(t)
        cur_lab = lab
    pieces.append((tok.decode(cur), cur_lab))
    marked = "".join(f"[[{p}]]" if lab else p for p, lab in pieces)
    labelled = tok.decode([t for t, y in zip(ids, labels) if y != IGNORE])
    text = (f"conversation {row['id']}: {len(ids)} tokens, {sum(y != IGNORE for y in labels)} labelled\n\n"
            f"--- rendered with the chat template; labelled spans in [[...]] ---\n{marked}\n\n"
            f"--- labelled tokens decoded on their own ---\n{labelled}\n\n"
            f"--- token ids / labels ---\n{json.dumps(list(zip(ids, labels)))}\n")
    out = Path("results/part2/label_mask_example.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text[: text.index("--- token ids")])


if __name__ == "__main__":
    main()
