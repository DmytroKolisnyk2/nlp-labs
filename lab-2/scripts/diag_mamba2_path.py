"""Which implementation the Granite-4.0-H Mamba-2 layers use in training and in evaluation.

Prints what each kernel-backed function of the transformers module resolved to (the mamba-ssm / causal-conv1d
package or the PyTorch reference), then profiles one training micro-batch (forward + backward with LoRA on
in_proj) and one evaluation forward, listing the CUDA kernels that ran and the kernel call counters.

  python scripts/diag_mamba2_path.py
"""

import inspect
import json
from collections import Counter

import torch
from torch.profiler import ProfilerActivity, profile

from selssm import kernels
from selssm.chat import IGNORE, assistant_loss, collate, load_tokenizer
from selssm.common import load_config, write_json
from selssm.sft import add_lora, load_model, read_jsonl


def resolved(fn) -> dict:
    cv = inspect.getclosurevars(fn)
    impl = cv.nonlocals.get("implementation")
    return {"implementation": f"{getattr(impl, '__module__', '?')}.{getattr(impl, '__name__', '?')}",
            "is_new_implementation": cv.nonlocals.get("is_new_implementation")}


def profiled(fn) -> dict:
    kernels.reset_counters()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    names = Counter()
    for e in prof.events():
        if e.device_type.name == "CUDA":
            names[e.name] += 1
    mamba = {k: v for k, v in names.items() if any(s in k.lower() for s in ("chunk", "ssd", "conv1d", "bmm", "state",
                                                                          "selective", "scan", "rmsnorm", "layer_norm"))}
    return {"kernel_calls": kernels.snapshot(), "mamba_like_cuda_kernels": dict(sorted(mamba.items())),
            "n_cuda_kernel_types": len(names)}


def main():
    cfg = load_config("config.yaml")["part2"]
    assert kernels.load()
    kernels.install_mamba2_counters()
    from transformers.models.granitemoehybrid import modeling_granitemoehybrid as gm

    out = {"status": kernels.status(), "resolved": {}}
    for name in ("mamba2_split_conv1d_scan_combined", "causal_conv1d_fn", "mamba2_chunk_scan",
                 "mamba2_selective_state_update", "causal_conv1d_update"):
        f = getattr(gm, name, None)
        try:
            out["resolved"][name] = resolved(f) if f is not None else "absent"
        except Exception as exc:
            out["resolved"][name] = f"not inspectable: {exc}"
    print(json.dumps(out["resolved"], indent=1), flush=True)

    tok = load_tokenizer(cfg["base_model"])
    model = load_model(cfg["base_model"])
    model.config.use_cache = False
    model, _ = add_lora(model, cfg["sft"]["configs"]["a"]["target_modules"], 16, 32, 0.0)
    rows = read_jsonl(f"{cfg['data']['processed']}/train_everyday.jsonl", limit=8)
    batch = {k: v.cuda() for k, v in collate([(r["input_ids"], r["labels"]) for r in rows], tok.pad_token_id).items()}
    print("batch", tuple(batch["input_ids"].shape), flush=True)

    layer = next(m for n, m in model.named_modules() if n.endswith("layers.0.mamba"))
    flags = {}

    def train_step():
        model.train()
        flags["mamba_layer_training_flag_in_train"] = layer.training
        with torch.autocast("cuda", dtype=torch.float16):
            loss, _ = assistant_loss(model, batch, "mean")
        loss.backward()

    @torch.no_grad()
    def eval_fwd():
        model.eval()
        with torch.autocast("cuda", dtype=torch.float16):
            assistant_loss(model, batch, "mean")

    train_step()  # compile the Triton kernels first
    eval_fwd()
    out["train_step"] = profiled(train_step)
    out["eval_forward"] = profiled(eval_fwd)
    out.update(flags)
    print(json.dumps({k: out[k] for k in ("train_step", "eval_forward")}, indent=1), flush=True)
    write_json("results/part2/diag_mamba2_path.json", out)


if __name__ == "__main__":
    main()
