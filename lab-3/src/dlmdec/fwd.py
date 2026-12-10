"""One forward pass of a Qwen2-architecture decoder with a per-row key-value cache.

Fast-dLLM v2 and its parent Qwen2.5-1.5B-Instruct share the Qwen2 architecture, so both are run through this one
function (same kernels, same cache), which is what makes the timing comparison fair. The function reuses the
loaded model's own modules (norms, projections, MLP, rotary table) and transformers' SDPA attention function, so at
batch size 1 it computes exactly what the model's own forward computes.

Why a custom forward: in a batch every row decodes on its own (a diffusion row commits a variable number of tokens
per pass, and rows finish at different times), so the rows' caches have different lengths and the rows' current
blocks sit at different positions. The cache is therefore a preallocated tensor per layer, [B, kv_heads, T_max, d],
with a valid length per row; keys beyond a row's length are masked out of attention, and every row carries its
own position ids.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(q, k, cos, sin):
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


@dataclass
class RowCache:
    """Keys and values per layer, [B, kv_heads, T_max, head_dim], and the number of valid positions per row.

    Zero-initialised: masked slots get attention weight 0, but 0 * NaN is NaN, so uninitialised memory must not
    reach the attention product."""

    k: list[torch.Tensor]
    v: list[torch.Tensor]
    lens: torch.Tensor  # [B] long

    @classmethod
    def empty(cls, model, batch: int, t_max: int) -> "RowCache":
        cfg = model.config
        d = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        p = next(model.parameters())
        shape = (batch, cfg.num_key_value_heads, t_max, d)
        n = cfg.num_hidden_layers
        return cls(
            [torch.zeros(shape, dtype=p.dtype, device=p.device) for _ in range(n)],
            [torch.zeros(shape, dtype=p.dtype, device=p.device) for _ in range(n)],
            torch.zeros(batch, dtype=torch.long, device=p.device),
        )

    def select(self, rows: torch.Tensor) -> "RowCache":
        """Keep only the given rows (finished rows leave the batch)."""
        return RowCache([k[rows] for k in self.k], [v[rows] for v in self.v], self.lens[rows])

    @property
    def t_max(self) -> int:
        return self.k[0].shape[2]


def layers_of(model):
    inner = model.model
    return inner.embed_tokens, inner.layers, inner.norm, inner.rotary_emb, model.lm_head


@torch.no_grad()
def forward(
    model,
    input_ids: torch.Tensor,  # [B, T]
    position_ids: torch.Tensor,  # [B, T]
    cache: RowCache,
    block_mask: torch.Tensor,  # bool, [B or 1, T, T]: which input positions each input position attends to
    advance: torch.Tensor,  # [B] long: how many of the T input positions become part of the row's cache
    logits_for: str | torch.Tensor = "all",  # "all", "last", or a [B, n] index of positions
) -> torch.Tensor:
    """Run the decoder on `input_ids` after each row's cached prefix and return logits.

    Every row writes the keys and values of all T inputs at its own cache length; only the first `advance[r]` of
    them count (the rest is masked out and later overwritten). Attention: row r sees its cached positions
    [0, lens[r]) and the input positions allowed by `block_mask`.
    """
    embed, layers, norm, rotary, lm_head = layers_of(model)
    B, T = input_ids.shape
    lens = cache.lens
    l_ctx = int(lens.max().item()) if B else 0
    assert l_ctx + T <= cache.t_max, "cache too small"
    dev = input_ids.device

    ctx_valid = torch.arange(l_ctx, device=dev)[None, :] < lens[:, None]  # [B, l_ctx]
    mask = torch.cat(
        [ctx_valid[:, None, :].expand(B, T, l_ctx), block_mask.expand(B, T, T)], dim=-1
    )[:, None]  # [B, 1, T, l_ctx + T]
    # cache slots written by this call: rows x positions lens[r] .. lens[r] + T - 1
    w_pos = lens[:, None] + torch.arange(T, device=dev)[None, :]
    w_row = torch.arange(B, device=dev)[:, None].expand(B, T)

    h = embed(input_ids)
    cos, sin = rotary(h, position_ids)
    for li, layer in enumerate(layers):
        attn = layer.self_attn
        x = layer.input_layernorm(h)
        hs = (B, T, -1, attn.head_dim)
        q = attn.q_proj(x).view(hs).transpose(1, 2)
        k = attn.k_proj(x).view(hs).transpose(1, 2)
        v = attn.v_proj(x).view(hs).transpose(1, 2)
        q, k = apply_rotary(q, k, cos, sin)
        kc, vc = cache.k[li], cache.v[li]
        keys = torch.cat([kc[:, :, :l_ctx], k], dim=2)
        vals = torch.cat([vc[:, :, :l_ctx], v], dim=2)
        # write this call's keys/values at each row's own offset (a [B, T_max, kv, d] view of the cache)
        kc.transpose(1, 2)[w_row, w_pos] = k.transpose(1, 2)
        vc.transpose(1, 2)[w_row, w_pos] = v.transpose(1, 2)
        o, _ = sdpa_attention_forward(attn, q, keys, vals, mask, dropout=0.0, scaling=attn.scaling, is_causal=False)
        h = h + attn.o_proj(o.reshape(B, T, -1).contiguous())
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    cache.lens = lens + advance
    h = norm(h)
    if isinstance(logits_for, str):
        if logits_for == "last":
            h = h[:, -1:]
    else:
        h = torch.gather(h, 1, logits_for[..., None].expand(-1, -1, h.shape[-1]))
    return lm_head(h)
