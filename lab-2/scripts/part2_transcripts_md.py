"""Collect the transcripts of the 10 fixed prompts of every evaluated model into one Markdown attachment.

  python scripts/part2_transcripts_md.py base sft_a sft_b instruct
"""

import argparse
import json
from pathlib import Path

NAMES = {"base": "Granite-4.0-H-1B-Base (no fine-tuning)", "sft_a": "SFT, configuration a (in_proj)",
         "sft_b": "SFT, configuration b (in_proj + MLP + attention)", "instruct": "Granite-4.0-H-1B (official instruct)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--root", default="results/part2/eval")
    ap.add_argument("--out", default="results/part2/transcripts.md")
    args = ap.parse_args()
    data = {m: json.loads((Path(args.root) / m / "transcripts.json").read_text()) for m in args.models}
    prompts = json.loads(Path("configs/chat_prompts.json").read_text())["prompts"]
    lines = ["# Chat transcripts of the 10 fixed prompts", "",
             "Greedy decoding, at most 512 new tokens per answer, the chat template of the instruct model with its "
             "default system message for every model. Each answer is cut at its first end-of-turn token; "
             "**[limit]** marks an answer that reached the 512-token limit without one.", ""]
    for p in prompts:
        lines += [f"## {p['id']} ({len(p['turns'])} turn{'s' if len(p['turns']) > 1 else ''})", ""]
        for m in args.models:
            conv = next(c for c in data[m]["conversations"] if c["id"] == p["id"])
            lines += [f"### {NAMES.get(m, m)}", ""]
            for t in conv["turns"]:
                lines += [f"**User:** {t['user']}", "", "**Assistant:**" + ("" if t["finished"] else " **[limit]**"), ""]
                lines += ["> " + x if x else ">" for x in t["assistant"].splitlines() or [""]]
                lines += [""]
    Path(args.out).write_text("\n".join(lines))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
