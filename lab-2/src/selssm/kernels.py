"""Access to the fused Mamba kernels and a call counter that proves which path ran.

The kernels come from the `mamba-ssm` and `causal-conv1d` packages (route B of the assignment).
`transformers` resolves its Mamba functions to these packages at import time, so this module must be
imported (and `load()` called) before any `transformers` Mamba model is built.

The counter wraps the CUDA extension entry points themselves (`selective_scan_cuda.fwd/bwd` and
`causal_conv1d_cuda.causal_conv1d_fwd/bwd`), which every kernel path goes through, so a non-zero count
is direct evidence that the fused kernels ran and a zero count that a PyTorch fallback ran instead.
"""

from __future__ import annotations

import functools
import importlib
from collections import Counter
from types import SimpleNamespace

import torch

CALLS: Counter = Counter()
# Training on CUDA through the PyTorch fallback is many times slower and is never what we want to measure.
REQUIRE_KERNELS_FOR_TRAINING = True
_STATE = SimpleNamespace(loaded=False, available=False, error=None, counters=False, fns=None)


def load() -> bool:
    """Import the kernel packages once; return True if both CUDA extensions are importable."""
    if _STATE.loaded:
        return _STATE.available
    _STATE.loaded = True
    try:
        ssi = importlib.import_module("mamba_ssm.ops.selective_scan_interface")
        cc = importlib.import_module("causal_conv1d")
        _STATE.fns = SimpleNamespace(
            mamba_inner_fn=ssi.mamba_inner_fn,
            selective_scan_fn=ssi.selective_scan_fn,
            selective_scan_ref=ssi.selective_scan_ref,
            causal_conv1d_fn=cc.causal_conv1d_fn,
            ssi=ssi,
        )
        _STATE.available = True
    except Exception as exc:  # ImportError or a missing CUDA extension
        _STATE.error = f"{type(exc).__name__}: {exc}"
        _STATE.available = False
    return _STATE.available


def available() -> bool:
    return load()


def fns() -> SimpleNamespace:
    if not load():
        raise RuntimeError(f"fused Mamba kernels are not available ({_STATE.error})")
    return _STATE.fns


def _wrap(module, name: str, key: str) -> None:
    original = getattr(module, name)
    if getattr(original, "_selssm_counted", False):
        return

    @functools.wraps(original)
    def counted(*args, **kwargs):
        CALLS[key] += 1
        return original(*args, **kwargs)

    counted._selssm_counted = True
    setattr(module, name, counted)


def install_counters() -> None:
    """Count every call of the selective-scan and causal-conv1d CUDA extensions."""
    if _STATE.counters or not load():
        return
    import causal_conv1d_cuda
    import selective_scan_cuda

    _wrap(selective_scan_cuda, "fwd", "selective_scan_cuda.fwd")
    _wrap(selective_scan_cuda, "bwd", "selective_scan_cuda.bwd")
    _wrap(causal_conv1d_cuda, "causal_conv1d_fwd", "causal_conv1d_cuda.fwd")
    _wrap(causal_conv1d_cuda, "causal_conv1d_bwd", "causal_conv1d_cuda.bwd")
    _STATE.counters = True


def install_mamba2_counters() -> None:
    """Count the Mamba-2 (SSD) chunked-scan kernels of mamba-ssm used by the Granite hybrid layers.

    Both the fused training function (mamba_split_conv1d_scan_combined) and the chunked prefill scan call
    the module-level `_mamba_chunk_scan_combined_fwd/_bwd` of `ssd_combined`, so wrapping those globals
    counts every forward and backward pass that went through the Triton kernels.
    """
    install_counters()
    ssd = importlib.import_module("mamba_ssm.ops.triton.ssd_combined")
    _wrap(ssd, "_mamba_chunk_scan_combined_fwd", "ssd_chunk_scan.fwd")
    _wrap(ssd, "_mamba_chunk_scan_combined_bwd", "ssd_chunk_scan.bwd")


def reset_counters() -> None:
    CALLS.clear()


def snapshot() -> dict:
    return dict(sorted(CALLS.items()))


def status() -> dict:
    """Versions and availability, printed at the start of every script."""
    load()
    info = {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "kernels_available": _STATE.available,
        "kernels_error": _STATE.error,
    }
    for pkg in ("mamba_ssm", "causal_conv1d", "triton", "transformers"):
        try:
            info[pkg] = importlib.import_module(pkg).__version__
        except Exception:
            info[pkg] = None
    return info


def transformers_mamba_paths() -> dict:
    """Which implementation each transformers Mamba function resolved to (package or torch fallback).

    transformers wraps these functions in different objects across versions, so this only reports what it
    can see; the kernel call counter is the evidence that is actually used.
    """
    from transformers.models.mamba import modeling_mamba as mm

    out = {}
    for name in ("mamba_inner_fn", "mamba_selective_scan", "causal_conv1d_fn"):
        fn = getattr(mm, name)
        seen = []
        for obj in [fn, *[getattr(fn, a, None) for a in ("func", "fn", "_func", "__wrapped__", "forward")]]:
            for cell in getattr(obj, "__closure__", None) or ():
                try:
                    val = cell.cell_contents
                except ValueError:
                    continue
                mod = getattr(val, "__module__", "") or ""
                if callable(val) and mod.split(".")[0] in ("mamba_ssm", "causal_conv1d"):
                    seen.append(f"{mod}.{getattr(val, '__name__', '?')}")
        out[name] = sorted(set(seen)) or "not visible (see kernel call counts)"
    return out
