"""Part 2 evaluation on the GPU: validation loss and greedy answers of one model.

Every Granite model uses the same tokenizer with the chat template of the instruct repository (including its
default system message), fp16 weights and greedy decoding. Answers are cut at the first end-of-turn token;
`finished` records whether that token came before the limit.

  python scripts/part2_generate.py --model base
  python scripts/part2_generate.py --model sft_a --adapter results/part2/sft_a/adapter
  python scripts/part2_generate.py --model base --tasks ifeval --ifeval_limit 32 --out results/part2/gen_timing

Outputs (results/part2/eval/<model>/): val.json, ifeval_answers.jsonl, alpaca_answers.jsonl,
transcripts.json, generation.json (timings and kernel calls).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from selssm import kernels
from selssm.chat import generate, load_tokenizer
from selssm.common import git_rev, gpu_info, load_config, seed_all, write_json
from selssm.sft import load_model, read_jsonl, run_conversation, val_loss, write_jsonl


def timed_generate(model, tok, convs, max_new, batch):
    torch.cuda.synchronize()
    t = time.time()
    res = generate(model, tok, convs, max_new, batch_size=batch)
    torch.cuda.synchronize()
    sec = time.time() - t
    new = sum(r["new_tokens"] for r in res)
    return res, {"seconds": round(sec, 1), "new_tokens": new, "new_tokens_per_sec": round(new / sec, 1),
                 "finished_share": sum(r["finished"] for r in res) / len(res), "n": len(res), "batch": batch}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--model", required=True, help="base | instruct | sft_a | sft_b")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tasks", default="val,ifeval,alpaca,transcripts")
    ap.add_argument("--ifeval_limit", type=int, default=None)
    ap.add_argument("--gen_batch", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)["part2"]
    ev = cfg["eval"]
    batch = args.gen_batch or ev["gen_batch"]
    out = Path(args.out or f"results/part2/eval/{args.model}")
    out.mkdir(parents=True, exist_ok=True)
    seed_all(0)
    kernels.load()
    kernels.install_mamba2_counters()
    name = cfg["instruct_model"] if args.model == "instruct" else cfg["base_model"]
    if args.model.startswith("sft"):
        assert args.adapter, "an SFT model needs --adapter"
    tok = load_tokenizer(cfg["base_model"])  # base tokenizer + instruct chat template for every model
    model = load_model(name, adapter=args.adapter)
    d = Path(cfg["data"]["processed"])
    tasks = args.tasks.split(",")
    info_path = out / "generation.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    info.update(model=args.model, checkpoint=name, adapter=args.adapter, dtype=str(model.dtype), gpu=gpu_info(),
                kernels=kernels.status(), git=git_rev(), argv=sys.argv)

    if "val" in tasks:
        t = time.time()
        r = val_loss(model, read_jsonl(d / "val.jsonl"), tok.pad_token_id, cfg["sft"]["val_batch_tokens"])
        r["seconds"] = round(time.time() - t, 1)
        write_json(out / "val.json", r)
        print("val", r, flush=True)

    if "ifeval" in tasks:
        docs = read_jsonl(d / "ifeval.jsonl", limit=args.ifeval_limit)
        kernels.reset_counters()
        res, timing = timed_generate(model, tok, [[{"role": "user", "content": x["prompt"]}] for x in docs],
                                     ev["ifeval_max_new_tokens"], batch)
        timing["kernel_calls"] = kernels.snapshot()
        info["ifeval"] = timing
        write_jsonl(out / "ifeval_answers.jsonl", [{"key": x["key"], "prompt": x["prompt"], "response": r["text"],
                                                    "new_tokens": r["new_tokens"], "finished": r["finished"]}
                                                   for x, r in zip(docs, res)])
        print("ifeval", timing, flush=True)

    if "alpaca" in tasks:
        docs = read_jsonl(d / "alpaca100.jsonl")
        res, timing = timed_generate(model, tok, [[{"role": "user", "content": x["instruction"]}] for x in docs],
                                     ev["answer_max_new_tokens"], batch)
        info["alpaca"] = timing
        write_jsonl(out / "alpaca_answers.jsonl", [{"idx": x["idx"], "instruction": x["instruction"],
                                                    "response": r["text"], "new_tokens": r["new_tokens"],
                                                    "finished": r["finished"]} for x, r in zip(docs, res)])
        print("alpaca", timing, flush=True)

    if "transcripts" in tasks:
        prompts = json.loads((Path(__file__).resolve().parents[1] / "configs" / "chat_prompts.json").read_text())
        t = time.time()
        conv = [{"id": p["id"], "turns": run_conversation(model, tok, p["turns"], ev["answer_max_new_tokens"])}
                for p in prompts["prompts"]]
        write_json(out / "transcripts.json", {"model": args.model, "max_new_tokens": ev["answer_max_new_tokens"],
                                               "conversations": conv})
        info["transcripts_seconds"] = round(time.time() - t, 1)
        print("transcripts done", info["transcripts_seconds"], flush=True)

    write_json(info_path, info)


if __name__ == "__main__":
    main()
