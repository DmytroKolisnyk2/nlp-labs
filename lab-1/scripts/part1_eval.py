import argparse
import json
import time

import numpy as np
import torch

from lcmoe.config import load_config, resolve, seed_everything
from lcmoe.longctx_eval import (
    bin_positions,
    build_passkey,
    generate_passkey,
    passkey_keys,
    per_token_nll,
    score_passkey,
)
from lcmoe.modeling import load_model
from lcmoe.rope_scaling import apply_rope_scaling
from lcmoe.train_utils import peak_memory_gb


def load_finetuned(model, adapter_dir):
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    norms = torch.load(resolve(adapter_dir) / "norms.pt", map_location=model.device)
    missing = model.load_state_dict(norms, strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys
    return model


def evaluate_method(model, tokenizer, method, docs, config, out_dir, passkey_cfg, log):
    p1 = config["part1"]
    L, s = p1["train_len"], p1["scale"]
    summary = apply_rope_scaling(model, method, s)
    print(f"[{method}] rotary table: {json.dumps(summary)}", flush=True)
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    t0 = time.time()
    record = {"method": method, "rotary": summary}

    if method == "dynamic_ntk":
        segments = []
        for mult in (1, 2, s):
            nll = per_token_nll(model, docs, mult * L, tokenizer.bos_token_id)
            np.save(out_dir / f"nll_{method}_{mult}x.npy", nll.astype(np.float16))
            record[f"mean_nll_prefix_{mult}x"] = float(nll.mean())
            segments.append(nll[:, sum(seg.shape[1] for seg in segments) :])
        nll = np.concatenate(segments, axis=1)
    else:
        nll = per_token_nll(model, docs, s * L, tokenizer.bos_token_id)
    np.save(out_dir / f"nll_{method}.npy", nll.astype(np.float16))
    ends, means = bin_positions(nll, p1["bin_size"])
    record.update(
        bin_ends=ends.tolist(),
        bin_nll=means.tolist(),
        nll_within_train=float(nll[:, : L - 1].mean()),
        nll_beyond_train=float(nll[:, L - 1 :].mean()),
        ppl_within_train=float(np.exp(nll[:, : L - 1].mean())),
        ppl_beyond_train=float(np.exp(nll[:, L - 1 :].mean())),
        loss_seconds=round(time.time() - t0, 1),
    )

    t1 = time.time()
    keys = passkey_keys(passkey_cfg["trials"], passkey_cfg["seed"])
    cells = []
    for lang in passkey_cfg["langs"]:
        for mult in passkey_cfg["length_multiples"]:
            for depth in passkey_cfg["depths"]:
                hits, logprobs = [], []
                for key in keys:
                    prompt, answer = build_passkey(tokenizer, lang, mult * L, depth, key)
                    hit, lp = score_passkey(model, prompt, answer)
                    hits.append(hit)
                    logprobs.append(lp)
                cells.append({"lang": lang, "length": mult * L, "prompt_tokens": len(prompt), "depth": depth,
                              "accuracy": float(np.mean(hits)), "mean_logprob": float(np.mean(logprobs))})
                log(f"[{method}] passkey {lang} {mult}x depth={depth}: {np.mean(hits):.2f}")
    record["passkey"] = cells
    record["passkey_seconds"] = round(time.time() - t1, 1)
    record["peak_memory_gb"] = round(peak_memory_gb(), 2)
    return record


def generation_cross_check(model, tokenizer, config, n=3):
    L = config["part1"]["train_len"]
    rows = []
    for lang in ("uk", "en"):
        for key in passkey_keys(n, 99):
            prompt, answer = build_passkey(tokenizer, lang, L, 0.5, key)
            hit, _ = score_passkey(model, prompt, answer)
            text = generate_passkey(model, tokenizer, prompt)
            rows.append({"lang": lang, "key": key, "teacher_forced_hit": hit, "generated": text,
                         "agree": hit == text.strip().startswith(key)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--methods", nargs="*")
    parser.add_argument("--docs", type=int, help="limit the number of evaluation documents (smoke tests)")
    parser.add_argument("--adapter", help="fine-tuned LoRA directory from part1_finetune.py")
    parser.add_argument("--tag", default="training_free")
    args = parser.parse_args()

    config = load_config(args.config, args.set)
    seed_everything(config["seed"])
    out_dir = resolve("results/part1") / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_model(config["model"], config["dtype"])
    model.eval()
    if args.adapter:
        model = load_finetuned(model, args.adapter)
    docs = np.load(resolve(config["data"]["processed"]) / "part1_eval.npy")
    if args.docs:
        docs = docs[: args.docs]
    methods = args.methods or config["part1"]["methods"]

    def log(msg):
        print(msg, flush=True)

    results = {"config": config["part1"], "model": config["model"], "adapter": args.adapter,
               "n_docs": len(docs), "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"}
    apply_rope_scaling(model, "none", 1)
    results["generation_cross_check"] = generation_cross_check(model, tokenizer, config)
    results["methods"] = []
    for method in methods:
        results["methods"].append(evaluate_method(model, tokenizer, method, docs, config, out_dir,
                                                  config["part1"]["passkey"], log))
        (out_dir / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
        m = results["methods"][-1]
        log(f"[{method}] ppl within L_train {m['ppl_within_train']:.2f}, beyond {m['ppl_beyond_train']:.2f}, "
            f"{m['loss_seconds']}s loss + {m['passkey_seconds']}s passkey, peak {m['peak_memory_gb']} GB")


if __name__ == "__main__":
    main()
