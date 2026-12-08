from __future__ import annotations

import math
import types
from dataclasses import dataclass

import torch

METHODS = ("none", "pi", "ntk", "dynamic_ntk", "yarn")


@dataclass(frozen=True)
class RopeSpec:
    base: float
    dim: int
    train_len: int

    @classmethod
    def from_config(cls, config) -> "RopeSpec":
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        return cls(base=float(config.rope_parameters["rope_theta"]), dim=head_dim, train_len=config.max_position_embeddings)


def default_inv_freq(base: float, dim: int) -> torch.Tensor:
    exponents = torch.arange(0, dim, 2, dtype=torch.float64) / dim
    return (1.0 / base**exponents).float()


def wavelengths(inv_freq: torch.Tensor) -> torch.Tensor:
    return 2 * math.pi / inv_freq.double()


def pi_inv_freq(spec: RopeSpec, factor: float) -> torch.Tensor:
    return default_inv_freq(spec.base, spec.dim) / factor


def ntk_base(spec: RopeSpec, factor: float) -> float:
    return spec.base * factor ** (spec.dim / (spec.dim - 2))


def ntk_inv_freq(spec: RopeSpec, factor: float) -> torch.Tensor:
    return default_inv_freq(ntk_base(spec, factor), spec.dim)


def dynamic_ntk_scale(spec: RopeSpec, seq_len: int, factor: float = 1.0) -> float:
    seq_len = max(seq_len, spec.train_len)
    return factor * seq_len / spec.train_len - (factor - 1)


def dynamic_ntk_inv_freq(spec: RopeSpec, seq_len: int, factor: float = 1.0) -> torch.Tensor:
    return ntk_inv_freq(spec, dynamic_ntk_scale(spec, seq_len, factor))


def yarn_attention_factor(factor: float) -> float:
    return 1.0 if factor <= 1 else 0.1 * math.log(factor) + 1.0


def yarn_inv_freq(
    spec: RopeSpec, factor: float, beta_fast: float = 32.0, beta_slow: float = 1.0, truncate: bool = True
) -> tuple[torch.Tensor, float]:
    half = spec.dim // 2

    def pair_index(rotations: float) -> float:
        return half * math.log(spec.train_len / (2 * math.pi * rotations)) / math.log(spec.base)

    low, high = pair_index(beta_fast), pair_index(beta_slow)
    if truncate:
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, spec.dim - 1)
    if low == high:
        high += 0.001
    ramp = ((torch.arange(half, dtype=torch.float64) - low) / (high - low)).clamp(0, 1)
    keep = 1.0 - ramp
    base_freq = default_inv_freq(spec.base, spec.dim).double()
    inv_freq = base_freq * keep + (base_freq / factor) * (1.0 - keep)
    return inv_freq.float(), yarn_attention_factor(factor)


def scaled_inv_freq(spec: RopeSpec, method: str, factor: float, seq_len: int | None = None) -> tuple[torch.Tensor, float]:
    if method == "none":
        return default_inv_freq(spec.base, spec.dim), 1.0
    if method == "pi":
        return pi_inv_freq(spec, factor), 1.0
    if method == "ntk":
        return ntk_inv_freq(spec, factor), 1.0
    if method == "dynamic_ntk":
        return dynamic_ntk_inv_freq(spec, seq_len or spec.train_len), 1.0
    if method == "yarn":
        return yarn_inv_freq(spec, factor)
    raise ValueError(f"unknown RoPE method {method!r}; expected one of {METHODS}")


def _set_inv_freq(rotary: torch.nn.Module, inv_freq: torch.Tensor, attention_scaling: float) -> None:
    device = rotary.inv_freq.device
    rotary.inv_freq = inv_freq.to(device)
    rotary.original_inv_freq = inv_freq.clone().to(device)
    rotary.attention_scaling = attention_scaling


def apply_rope_scaling(model, method: str, factor: float) -> dict:
    rotary = model.model.rotary_emb
    spec = RopeSpec.from_config(model.config)
    if not hasattr(rotary, "_lcmoe_forward"):
        rotary._lcmoe_forward = rotary.forward
    rotary.forward = rotary._lcmoe_forward
    rotary._lcmoe_method = method

    if method == "dynamic_ntk":
        cache: dict[int, torch.Tensor] = {}
        original_forward = rotary._lcmoe_forward

        def dynamic_forward(self, x, position_ids):
            seq_len = int(position_ids.max().item()) + 1
            if seq_len not in cache:
                cache[seq_len] = dynamic_ntk_inv_freq(spec, seq_len)
            self.inv_freq = cache[seq_len].to(x.device)
            return original_forward(x, position_ids)

        rotary.forward = types.MethodType(dynamic_forward, rotary)
        _set_inv_freq(rotary, default_inv_freq(spec.base, spec.dim), 1.0)
    else:
        inv_freq, attention_scaling = scaled_inv_freq(spec, method, factor)
        _set_inv_freq(rotary, inv_freq, attention_scaling)
    return describe_rotary(model)


def describe_rotary(model) -> dict:
    rotary = model.model.rotary_emb
    inv_freq = rotary.inv_freq.detach().float().cpu()
    spec = RopeSpec.from_config(model.config)
    ratio = inv_freq.double() / default_inv_freq(spec.base, spec.dim).double()
    return {
        "method": getattr(rotary, "_lcmoe_method", "none"),
        "attention_scaling": float(rotary.attention_scaling),
        "inv_freq_first3": [float(v) for v in inv_freq[:3]],
        "inv_freq_last3": [float(v) for v in inv_freq[-3:]],
        "ratio_c_first_last": [float(ratio[0]), float(ratio[-1])],
        "max_wavelength": float(wavelengths(inv_freq).max()),
    }
