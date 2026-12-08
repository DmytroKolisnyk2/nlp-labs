"""Part 1, items 1, 4 and 6: baseline, calibration and zero-shot surgery.

1. the unmodified mamba-130m (fp32) on the English and Ukrainian evaluation samples (perplexity, bits/byte);
2. calibration of the static parameters on 1M train tokens (beta, mean B_k, mean C_k per layer) and the ratio
   ||mean B_k|| / mean ||B_k|| (and for C) of every layer;
3. every variant V1-V4 without training on both samples.
The predicted zero-shot ordering was committed in PREDICTIONS.md before this script was first run.
"""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch

from selssm import kernels

kernels.load()
kernels.install_counters()

from transformers import AutoTokenizer, MambaForCausalLM  # noqa: E402

from selssm.common import gpu_info, load_config, write_json  # noqa: E402
from selssm.data import load_docs, token_byte_lengths  # noqa: E402
from selssm.metrics import evaluate_docs  # noqa: E402
from selssm.selection import Calibration, apply_variant, calibrate, count_parameters  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="results/part1")
    ap.add_argument("--variants", nargs="+", default=["V1", "V2", "V3", "V4"])
    args = ap.parse_args()
    cfg = load_config(args.config)["part1"]
    out = Path(args.out)
    data = Path(cfg["data"]["processed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    status = {"kernels": kernels.status(), "transformers_paths": kernels.transformers_mamba_paths(), "gpu": gpu_info()}
    print(status, flush=True)
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    byte_len = token_byte_lengths(tok)
    byte_len = np.concatenate([byte_len, np.zeros(65536 - len(byte_len), np.int32)])
    samples = {"en": load_docs(data / "eval_en.npz"), "uk": load_docs(data / "eval_uk.npz")}
    eos = tok.eos_token_id
    bt = cfg["eval_batch_tokens"]

    def evaluate(model, tag):
        res = {}
        for lang, docs in samples.items():
            kernels.reset_counters()
            res[lang] = evaluate_docs(model, docs, byte_len, eos, batch_tokens=bt)
            res[lang]["kernel_calls"] = kernels.snapshot()
            print(tag, lang, {k: res[lang][k] for k in ("perplexity", "bits_per_byte", "tokens", "seconds")},
                  flush=True)
        return res

    stock = MambaForCausalLM.from_pretrained(cfg["model"], dtype=torch.float32).cuda().eval()
    assert stock.dtype == torch.float32

    # 1. baseline of the unmodified model
    bpath = out / "baseline.json"
    if not bpath.exists():
        write_json(bpath, {"status": status, "params": count_parameters(stock), "eval": evaluate(stock, "stock")})

    # 2. calibration on the stock model (eval mode, padded positions excluded; packed data has none)
    cpath = out / "calibration.pt"
    if not cpath.exists():
        cal = np.load(data / "calib.npy")
        t0 = time.time()
        batches = (
            (torch.from_numpy(cal[i : i + 16].astype(np.int64)).cuda(), None) for i in range(0, len(cal), 16)
        )
        calib = calibrate(stock, batches)
        torch.save(calib.state_dict(), cpath)
        r = calib.ratios()
        write_json(out / "calibration_ratios.json", {
            "tokens": calib.tokens, "seconds": round(time.time() - t0, 1), "B": r["B"], "C": r["C"],
            "beta_mean_per_layer": calib.beta.mean(-1).tolist(),
            "softplus_beta_mean_per_layer": torch.nn.functional.softplus(calib.beta).mean(-1).tolist(),
        })
    calib = Calibration.from_state_dict(torch.load(cpath))

    # 3. zero-shot surgery
    zpath = out / "zeroshot.json"
    zs = {}
    if zpath.exists():
        import json

        zs = json.loads(zpath.read_text())
    for v in args.variants:
        if v in zs:
            continue
        model = apply_variant(copy.deepcopy(stock), v, calib).eval()
        zs[v] = {"params": count_parameters(model), "eval": evaluate(model, v)}
        write_json(zpath, zs)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
