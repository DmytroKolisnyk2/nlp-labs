"""Selection variants of a pretrained Mamba-1 mixer (Part 1).

Notation (Mamba paper, Section 3 / Algorithm 2): with h = x_proj(u) and r = time_step_rank,

    delta_k = softplus(beta + W_up W_down u_k)   beta = dt_proj.bias, W_up = dt_proj.weight, W_down = x_proj[:r]
    B_k     = W_B u_k                            W_B = x_proj[r:r+N]
    C_k     = W_C u_k                            W_C = x_proj[r+N:r+2N]

A static quantity follows the S4 baseline of the paper (Algorithm 1): delta = softplus(beta) with a learned
per-channel beta, and B, C learned (d, N) matrices with one N-vector per channel.

Variants: V1 static delta, B, C (S4: the SSM is linear time-invariant); V2 selective delta only;
V3 selective B only; V4 selective delta, B, C (S6, the unmodified layer).

Implementation choices, all required by the fused kernels (see the assignment notes):
* static delta: dt_proj.weight is set to zero and frozen, dt_proj.bias (= beta) stays trainable;
* static B / C: x_proj keeps only its live rows ([dt | B? | C?]), so the kernel never reads, and its
  backward never leaves uninitialised gradient rows for, a static quantity; the static matrices are fp32
  parameters of shape (d, N) passed to the kernel directly;
* both branches of the mixer are overridden: the fused `mamba_inner_fn` used in training mode, and the
  causal_conv1d + selective_scan path used in evaluation mode (use_cache=False only).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import kernels

VARIANTS = {
    "V1": {"delta": False, "B": False, "C": False},
    "V2": {"delta": True, "B": False, "C": False},
    "V3": {"delta": False, "B": True, "C": False},
    "V4": {"delta": True, "B": True, "C": True},
}
VARIANT_NAMES = {
    "V1": "V1 (S4): static delta, B, C",
    "V2": "V2: selective delta, static B, C",
    "V3": "V3: selective B, static delta, C",
    "V4": "V4 (S6): selective delta, B, C",
}


def _mask_padding(x: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
    """Zero padded positions of a (batch, length, channels) tensor, as the stock mixer does."""
    if attention_mask is None:
        return x
    return (x * attention_mask[:, :, None]).to(x.dtype)


def selective_scan_torch(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False):
    """Reference selective scan in PyTorch (same contract as mamba_ssm's selective_scan_ref).

    u, delta, z: (b, d, L); A: (d, N); B, C: (d, N) static or (b, N, L) selective; D, delta_bias: (d,).
    Used on CPU (tests) and as a cross-check of the CUDA kernel; it materialises (b, d, L, N).
    """
    dtype_in = u.dtype
    u, delta = u.float(), delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    dA = torch.exp(torch.einsum("bdl,dn->bdln", delta, A.float()))
    if B.dim() == 2:
        dBu = torch.einsum("bdl,dn,bdl->bdln", delta, B.float(), u)
    else:
        dBu = torch.einsum("bdl,bnl,bdl->bdln", delta, B.float(), u)
    x = u.new_zeros(u.shape[0], u.shape[1], A.shape[1])
    ys = []
    for i in range(u.shape[2]):
        x = dA[:, :, i] * x + dBu[:, :, i]
        if C.dim() == 2:
            ys.append(torch.einsum("bdn,dn->bd", x, C.float()))
        else:
            ys.append(torch.einsum("bdn,bn->bd", x, C[:, :, i].float()))
    y = torch.stack(ys, dim=2)
    if D is not None:
        y = y + u * D.float()[None, :, None]
    if z is not None:
        y = y * F.silu(z.float())
    return y.to(dtype_in)


class SelectionVariantMixer(nn.Module):
    """Mixer whose delta, B and C are each either selective (token-dependent) or static.

    Built from a stock `MambaMixer` by `convert_mixer`; it takes over that module's parameters.
    """

    # set by convert_mixer
    variant: str
    selective_delta: bool
    selective_B: bool
    selective_C: bool

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if cache is not None:
            raise RuntimeError("selection variants are evaluated with use_cache=False only")
        dtype = hidden_states.dtype
        hidden_states = _mask_padding(hidden_states, attention_mask)
        xz = self.in_proj(hidden_states).transpose(1, 2)  # (b, 2d, L)
        A = -torch.exp(self.A_log.float())
        B_static = None if self.selective_B else self.B_static.float()
        C_static = None if self.selective_C else self.C_static.float()
        use_kernels = xz.is_cuda and kernels.available()

        if self.training and use_kernels:
            kernels.CALLS["mixer.fused_train"] += 1
            return kernels.fns().mamba_inner_fn(
                xz,
                self.conv1d.weight,
                self.conv1d.bias,
                self.x_proj.weight,  # live rows only: [dt | B? | C?]
                self.dt_proj.weight,  # zero and frozen for a static delta
                self.out_proj.weight,
                self.out_proj.bias.float() if self.out_proj.bias is not None else None,
                A,
                B_static,  # None = selective, taken from x_proj inside the kernel
                C_static,
                self.D.float(),
                delta_bias=self.dt_proj.bias.float(),
                delta_softplus=True,
            )
        if xz.is_cuda and self.training and kernels.REQUIRE_KERNELS_FOR_TRAINING:
            raise RuntimeError("training on CUDA without the fused kernels (slow path) is disabled")

        x, z = xz.chunk(2, dim=1)
        seq_len = x.shape[-1]
        if use_kernels:
            kernels.CALLS["mixer.unfused"] += 1
            x = kernels.fns().causal_conv1d_fn(x, self.conv1d.weight.squeeze(1), self.conv1d.bias, activation="silu")
        else:
            kernels.CALLS["mixer.torch"] += 1
            x = F.silu(self.conv1d(x)[..., :seq_len])
        x = _mask_padding(x.transpose(1, 2), attention_mask)  # (b, L, d)
        x_dbl = self.x_proj(x)  # (b, L, rows)
        r, n = self.time_step_rank, self.ssm_state_size
        dt = self.dt_proj.weight @ x_dbl[..., :r].transpose(1, 2)  # (b, d, L); zero for a static delta
        col = r
        if self.selective_B:
            B = x_dbl[..., col : col + n].transpose(1, 2).contiguous()  # (b, N, L)
            col += n
        else:
            B = B_static  # (d, N)
        if self.selective_C:
            C = x_dbl[..., col : col + n].transpose(1, 2).contiguous()
            col += n
        else:
            C = C_static
        assert col == x_dbl.shape[-1], "x_proj rows do not match the variant"
        x = x.transpose(1, 2)  # (b, d, L)

        if self.trace is not None:
            self.trace["delta"] = F.softplus(dt.float() + self.dt_proj.bias.float()[None, :, None]).detach()
            self.trace["B"] = B.detach().float()
            self.trace["C"] = C.detach().float()

        scan = kernels.fns().selective_scan_fn if use_kernels else selective_scan_torch
        y = scan(x, dt, A, B, C, self.D.float(), z, delta_bias=self.dt_proj.bias.float(), delta_softplus=True)
        return self.out_proj(y.transpose(1, 2).to(dtype))

    def extra_repr(self) -> str:
        return (
            f"variant={self.variant}, delta={'sel' if self.selective_delta else 'static'}, "
            f"B={'sel' if self.selective_B else 'static'}, C={'sel' if self.selective_C else 'static'}, "
            f"x_proj_rows={self.x_proj.out_features}"
        )


@dataclass
class Calibration:
    """Per-layer statistics of the stock model on the calibration set (all fp32, on CPU).

    beta: (L, d)   mean over tokens of the pre-softplus step h[:r] @ W_up^T + dt_proj.bias
    B, C: (L, N)   mean over tokens of B_k and C_k
    B_norm_mean, C_norm_mean: (L,)  mean over tokens of ||B_k||, ||C_k||
    tokens: number of (non-padded) tokens used
    """

    beta: torch.Tensor
    B: torch.Tensor
    C: torch.Tensor
    B_norm_mean: torch.Tensor
    C_norm_mean: torch.Tensor
    tokens: int

    def ratios(self) -> dict:
        """||mean B_k|| / mean ||B_k|| per layer (1 = B_k constant, ~0 = averaging cancels it)."""
        return {
            "B": (self.B.norm(dim=-1) / self.B_norm_mean).tolist(),
            "C": (self.C.norm(dim=-1) / self.C_norm_mean).tolist(),
        }

    def state_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("beta", "B", "C", "B_norm_mean", "C_norm_mean", "tokens")}

    @classmethod
    def from_state_dict(cls, sd: dict) -> "Calibration":
        return cls(**sd)


def mamba_mixers(model) -> list:
    return [layer.mixer for layer in model.backbone.layers]


@torch.no_grad()
def calibrate(model, batches, device=None) -> Calibration:
    """Collect beta, mean B_k and mean C_k of every layer of a stock (unmodified) model.

    Runs in eval mode, where the stock mixer calls `x_proj` as a module, so a forward hook on `x_proj`
    sees h for every token (on the fused training path it would not fire). `batches` yields
    (input_ids, attention_mask) pairs; padded positions are excluded.
    """
    was_training = model.training
    model.eval()
    mixers = mamba_mixers(model)
    for m in mixers:
        if isinstance(m, SelectionVariantMixer):
            raise ValueError("calibrate the stock model, not a converted one")
    L, d = len(mixers), mixers[0].intermediate_size
    n, r = mixers[0].ssm_state_size, mixers[0].time_step_rank
    acc = {
        "beta": torch.zeros(L, d, dtype=torch.float64),
        "B": torch.zeros(L, n, dtype=torch.float64),
        "C": torch.zeros(L, n, dtype=torch.float64),
        "Bn": torch.zeros(L, dtype=torch.float64),
        "Cn": torch.zeros(L, dtype=torch.float64),
    }
    state = {"mask": None, "tokens": 0}

    def make_hook(i, mixer):
        def hook(_module, _inp, out):
            h = out.float()  # (b, L, r + 2N)
            mask = state["mask"]
            keep = mask.reshape(-1).bool() if mask is not None else slice(None)
            h = h.reshape(-1, h.shape[-1])[keep]
            pre = h[:, :r] @ mixer.dt_proj.weight.float().T + mixer.dt_proj.bias.float()
            Bk, Ck = h[:, r : r + n], h[:, r + n : r + 2 * n]
            acc["beta"][i] += pre.sum(0).double().cpu()
            acc["B"][i] += Bk.sum(0).double().cpu()
            acc["C"][i] += Ck.sum(0).double().cpu()
            acc["Bn"][i] += Bk.norm(dim=-1).sum().double().cpu()
            acc["Cn"][i] += Ck.norm(dim=-1).sum().double().cpu()

        return hook

    handles = [m.x_proj.register_forward_hook(make_hook(i, m)) for i, m in enumerate(mixers)]
    try:
        for input_ids, attention_mask in batches:
            input_ids = input_ids.to(device or input_ids.device)
            if attention_mask is not None:
                attention_mask = attention_mask.to(input_ids.device)
            state["mask"] = attention_mask
            state["tokens"] += int(attention_mask.sum()) if attention_mask is not None else input_ids.numel()
            model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)
    t = state["tokens"]
    return Calibration(
        beta=(acc["beta"] / t).float(),
        B=(acc["B"] / t).float(),
        C=(acc["C"] / t).float(),
        B_norm_mean=(acc["Bn"] / t).float(),
        C_norm_mean=(acc["Cn"] / t).float(),
        tokens=t,
    )


@torch.no_grad()
def convert_mixer(mixer, variant: str, layer: int, calib: Calibration | None) -> SelectionVariantMixer:
    """Turn a stock MambaMixer into the given variant in place (keeps all its parameters)."""
    spec = VARIANTS[variant]
    if not all(spec.values()) and calib is None:
        raise ValueError(f"{variant} needs a calibration")
    mixer.__class__ = SelectionVariantMixer
    mixer.variant = variant
    mixer.selective_delta, mixer.selective_B, mixer.selective_C = spec["delta"], spec["B"], spec["C"]
    mixer.trace = None
    d, n, r = mixer.intermediate_size, mixer.ssm_state_size, mixer.time_step_rank
    W = mixer.x_proj.weight  # (r + 2N, d)
    dev = W.device

    if not spec["delta"]:
        mixer.dt_proj.weight.zero_()
        mixer.dt_proj.weight.requires_grad_(False)
        mixer.dt_proj.bias.copy_(calib.beta[layer].to(dev, mixer.dt_proj.bias.dtype))

    rows = [W[:r]]
    if spec["B"]:
        rows.append(W[r : r + n])
    else:
        mixer.B_static = nn.Parameter(calib.B[layer].to(dev, torch.float32).expand(d, n).clone())
    if spec["C"]:
        rows.append(W[r + n : r + 2 * n])
    else:
        mixer.C_static = nn.Parameter(calib.C[layer].to(dev, torch.float32).expand(d, n).clone())
    if not (spec["B"] and spec["C"]):
        live = torch.cat(rows, dim=0)
        new = nn.Linear(d, live.shape[0], bias=False, device=dev, dtype=W.dtype)
        new.weight.copy_(live)
        mixer.x_proj = new
    return mixer


def apply_variant(model, variant: str, calib: Calibration | None):
    """Convert every mixer of a stock Mamba model to `variant` (in place) and return the model."""
    for i, m in enumerate(mamba_mixers(model)):
        convert_mixer(m, variant, i, calib)
    model.config.selection_variant = variant
    model.config.use_cache = False  # the variants implement the use_cache=False branch only
    return model


def set_trace(model, on: bool) -> list[dict | None]:
    traces = []
    for m in mamba_mixers(model):
        m.trace = {} if on else None
        traces.append(m.trace)
    return traces


def count_parameters(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_zero = sum(m.dt_proj.weight.numel() for m in mamba_mixers(model) if not m.dt_proj.weight.requires_grad)
    return {"total": total, "trainable": trainable, "frozen_zero_dt_proj_weight": frozen_zero}
