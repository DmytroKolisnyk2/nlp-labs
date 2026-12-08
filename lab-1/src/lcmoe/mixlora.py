from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def _kaiming(shape, fan_in) -> torch.Tensor:
    bound = 1 / math.sqrt(fan_in)
    return torch.empty(shape).uniform_(-bound, bound)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.r, self.scale = r, alpha / r
        dtype, device = base.weight.dtype, base.weight.device
        self.lora_A = nn.Parameter(_kaiming((r, base.in_features), base.in_features).to(device, dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=device, dtype=dtype))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale


class ExpertRouter(nn.Module):
    def __init__(self, hidden: int, num_experts: int, top_k: int, layer_idx: int, device, dtype):
        super().__init__()
        self.num_experts, self.top_k, self.layer_idx = num_experts, top_k, layer_idx
        self.weight = nn.Parameter((torch.randn(num_experts, hidden) * 0.02).to(device, dtype))
        self.register_buffer("expert_bias", torch.zeros(num_experts, dtype=torch.float32, device=device))
        self.use_bias = False
        self.token_mask: torch.Tensor | None = None
        self.last: dict[str, torch.Tensor] | None = None

    def forward(self, x):
        logits = F.linear(x, self.weight)
        probs = torch.softmax(logits.float(), dim=-1)
        selection = logits.float() + self.expert_bias if self.use_bias else probs
        indices = torch.topk(selection, self.top_k, dim=-1).indices
        weights = probs.gather(1, indices)
        weights = weights / weights.sum(-1, keepdim=True)
        keep = self.token_mask
        if keep is not None and keep.shape[0] == x.shape[0]:
            self.last = {"logits": logits[keep], "probs": probs[keep], "indices": indices[keep]}
        else:
            self.last = {"logits": logits, "probs": probs, "indices": indices}
        return weights.to(x.dtype), indices


class MixLoRAFFN(nn.Module):
    def __init__(self, mlp: nn.Module, num_experts: int, top_k: int, r: int, alpha: float, layer_idx: int):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj, self.act_fn = mlp.gate_proj, mlp.up_proj, mlp.down_proj, mlp.act_fn
        d, ff = self.gate_proj.in_features, self.gate_proj.out_features
        dtype, device = self.gate_proj.weight.dtype, self.gate_proj.weight.device
        self.num_experts, self.scale = num_experts, alpha / r

        def a(fan_in):
            return nn.Parameter(torch.stack([_kaiming((r, fan_in), fan_in) for _ in range(num_experts)]).to(device, dtype))

        def b(out):
            return nn.Parameter(torch.zeros(num_experts, out, r, device=device, dtype=dtype))

        self.gate_A, self.gate_B = a(d), b(ff)
        self.up_A, self.up_B = a(d), b(ff)
        self.down_A, self.down_B = a(ff), b(d)
        self.router = ExpertRouter(d, num_experts, top_k, layer_idx, device, dtype)

    def forward(self, x):
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        weights, indices = self.router(x)
        gate0, up0 = self.gate_proj(x), self.up_proj(x)
        out = torch.zeros_like(x)
        s = self.scale
        for e in range(self.num_experts):
            tok, slot = torch.where(indices == e)
            if tok.numel() == 0:
                continue
            xe = x[tok]
            g = gate0[tok] + F.linear(F.linear(xe, self.gate_A[e]), self.gate_B[e]) * s
            u = up0[tok] + F.linear(F.linear(xe, self.up_A[e]), self.up_B[e]) * s
            h = self.act_fn(g) * u
            y = self.down_proj(h) + F.linear(F.linear(h, self.down_A[e]), self.down_B[e]) * s
            out.index_add_(0, tok, y * weights[tok, slot, None])
        return out.view(shape)


ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")


def freeze_all(model) -> None:
    for p in model.parameters():
        p.requires_grad_(False)


def apply_lora(model, r: int, alpha: float, targets=ATTENTION + MLP) -> None:
    freeze_all(model)
    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name in targets:
                if hasattr(parent, name):
                    setattr(parent, name, LoRALinear(getattr(parent, name), r, alpha))


def apply_mixlora(model, attn_r: int, expert_r: int, num_experts: int, top_k: int, alpha_ratio: float = 2.0) -> list[ExpertRouter]:
    freeze_all(model)
    routers = []
    for idx, layer in enumerate(model.model.layers):
        for name in ATTENTION:
            setattr(layer.self_attn, name, LoRALinear(getattr(layer.self_attn, name), attn_r, alpha_ratio * attn_r))
        layer.mlp = MixLoRAFFN(layer.mlp, num_experts, top_k, expert_r, alpha_ratio * expert_r, idx)
        routers.append(layer.mlp.router)
    return routers


def lora_params_per_rank(config) -> int:
    d, ff = config.hidden_size, config.intermediate_size
    head_dim = getattr(config, "head_dim", None) or d // config.num_attention_heads
    kv = config.num_key_value_heads * head_dim
    attn = (d + d) + (d + kv) + (d + kv) + (d + d)
    mlp = 3 * (d + ff)
    return (attn + mlp) * config.num_hidden_layers


def mixlora_param_counts(config, attn_r: int, expert_r: int, num_experts: int, top_k: int) -> dict:
    d, ff, layers = config.hidden_size, config.intermediate_size, config.num_hidden_layers
    head_dim = getattr(config, "head_dim", None) or d // config.num_attention_heads
    kv = config.num_key_value_heads * head_dim
    attn = attn_r * ((d + d) + (d + kv) + (d + kv) + (d + d))
    expert = expert_r * 3 * (d + ff)
    router = num_experts * d
    return {
        "total": layers * (attn + num_experts * expert + router),
        "active_per_token": layers * (attn + top_k * expert + router),
    }


def trainable_state_dict(model) -> dict[str, torch.Tensor]:
    state = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    state.update({n: b.cpu() for n, b in model.named_buffers() if n.endswith("expert_bias")})
    return state


def set_token_mask(routers: list[ExpertRouter], mask: torch.Tensor | None) -> None:
    flat = None if mask is None else mask.reshape(-1).bool()
    for r in routers:
        r.token_mask = flat
