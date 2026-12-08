"""Minimal multi-turn chat with a Granite model (greedy decoding, the conversation history is kept).

  python scripts/chat.py --model sft_b --adapter results/part2/sft_b/adapter
  python scripts/chat.py --model instruct

Commands: /reset clears the history, /history prints it, /exit quits.
"""

import argparse

from selssm.chat import generate, load_tokenizer
from selssm.common import load_config
from selssm.sft import load_model


class Chat:
    def __init__(self, model, tok, max_new_tokens: int = 512):
        self.model, self.tok, self.max_new_tokens = model, tok, max_new_tokens
        self.history: list[dict] = []

    def send(self, text: str) -> dict:
        self.history.append({"role": "user", "content": text})
        r = generate(self.model, self.tok, [self.history], self.max_new_tokens, batch_size=1)[0]
        self.history.append({"role": "assistant", "content": r["text"]})
        return r

    def reset(self) -> None:
        self.history = []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--model", default="sft_b", help="base | instruct | sft_a | sft_b")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--max_new_tokens", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)["part2"]
    name = cfg["instruct_model"] if args.model == "instruct" else cfg["base_model"]
    adapter = args.adapter or (f"results/part2/{args.model}/adapter" if args.model.startswith("sft") else None)
    tok = load_tokenizer(cfg["base_model"])
    chat = Chat(load_model(name, adapter=adapter), tok, args.max_new_tokens or cfg["eval"]["answer_max_new_tokens"])
    print(f"[{args.model}] ready; /reset, /history, /exit")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text == "/exit":
            break
        if text == "/reset":
            chat.reset()
            print("(history cleared)")
            continue
        if text == "/history":
            for m in chat.history:
                print(f"{m['role']}: {m['content']}")
            continue
        if text:
            r = chat.send(text)
            note = "" if r["finished"] else f"  [stopped at the {chat.max_new_tokens}-token limit]"
            print(f"bot> {r['text']}{note}")


if __name__ == "__main__":
    main()
