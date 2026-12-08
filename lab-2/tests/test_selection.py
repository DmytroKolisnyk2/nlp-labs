"""Tests of the selection variants (assignment Part 1, item 5).

CPU tests use a tiny random Mamba and the PyTorch reference scan; tests marked `gpu` use the real
mamba-130m checkpoint and the fused kernels (train-mode path) against the unfused kernel path (eval mode).
"""

import copy

import pytest
import torch
import torch.nn.functional as F
from transformers import MambaConfig, MambaForCausalLM

from selssm import kernels
from selssm.selection import (
    VARIANTS,
    apply_variant,
    calibrate,
    mamba_mixers,
    selective_scan_torch,
    set_trace,
)

HAS_GPU = torch.cuda.is_available() and kernels.available()
gpu = pytest.mark.skipif(not HAS_GPU, reason="needs CUDA and the fused kernels")
REAL = "state-spaces/mamba-130m-hf"


def tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = MambaConfig(
        vocab_size=97, hidden_size=32, intermediate_size=64, state_size=4, time_step_rank=8,
        num_hidden_layers=2, conv_kernel=4, use_cache=False,
    )
    return MambaForCausalLM(cfg).eval()


def calib_batches(vocab, n=3, b=2, L=24, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randint(1, vocab, (b, L), generator=g), torch.ones(b, L, dtype=torch.long)) for _ in range(n)]


def converted(model, variant, calib):
    return apply_variant(copy.deepcopy(model), variant, calib)


# --------------------------------------------------------------------------------------------- CPU


def test_v4_reproduces_stock_logits_cpu():
    m = tiny_model()
    calib = calibrate(m, calib_batches(97))
    v4 = converted(m, "V4", calib)
    x = torch.randint(0, 97, (2, 20))
    with torch.no_grad():
        d = (m(x).logits - v4(x).logits).abs().max().item()
    assert d < 1e-5, d


@pytest.mark.parametrize("variant", ["V1", "V2", "V3"])
def test_static_quantities_do_not_depend_on_input(variant):
    m = tiny_model()
    calib = calibrate(m, calib_batches(97))
    v = converted(m, variant, calib)
    spec = VARIANTS[variant]
    traces = []
    for seed in (10, 11):
        x = torch.randint(0, 97, (2, 16), generator=torch.Generator().manual_seed(seed))
        tr = set_trace(v, True)
        with torch.no_grad():
            v(x)
        traces.append(tr)
    for layer, (t1, t2) in enumerate(zip(*traces)):
        # delta: (b, d, L); static means one value per channel, the same for every token and every input
        if spec["delta"]:
            assert (t1["delta"] - t2["delta"]).abs().max() > 1e-4
        else:
            ref = F.softplus(mamba_mixers(v)[layer].dt_proj.bias.float())[None, :, None]
            assert torch.allclose(t1["delta"], ref.expand_as(t1["delta"]), atol=1e-6)
            assert torch.equal(t1["delta"], t2["delta"])
        for q in ("B", "C"):
            if spec[q]:
                assert t1[q].dim() == 3 and (t1[q] - t2[q]).abs().max() > 1e-4
            else:
                assert t1[q].shape == (64, 4) and torch.equal(t1[q], t2[q])
                # initialised to the calibration mean, copied to every channel
                mean = getattr(calib, q)[layer]
                assert torch.allclose(t1[q], mean.expand(64, 4))


@pytest.mark.parametrize("variant", ["V1", "V2", "V3", "V4"])
def test_parameters_of_variant(variant):
    m = tiny_model()
    calib = calibrate(m, calib_batches(97))
    v = converted(m, variant, calib)
    spec = VARIANTS[variant]
    for mix in mamba_mixers(v):
        rows = 8 + 4 * spec["B"] + 4 * spec["C"]
        assert mix.x_proj.weight.shape == (rows, 64)
        assert mix.dt_proj.weight.requires_grad == spec["delta"]
        if not spec["delta"]:
            assert mix.dt_proj.weight.abs().max() == 0
        assert hasattr(mix, "B_static") != spec["B"]
        assert hasattr(mix, "C_static") != spec["C"]


def test_calibration_matches_manual_computation():
    m = tiny_model()
    batches = calib_batches(97, n=2)
    calib = calibrate(m, batches)
    mix = mamba_mixers(m)[1]
    hs = []
    h = mix.x_proj.register_forward_hook(lambda _m, _i, o: hs.append(o.reshape(-1, o.shape[-1])))
    with torch.no_grad():
        for ids, mask in batches:
            m(ids, attention_mask=mask)
    h.remove()
    H = torch.cat(hs)
    pre = H[:, :8] @ mix.dt_proj.weight.T + mix.dt_proj.bias
    assert torch.allclose(calib.beta[1], pre.mean(0), atol=1e-5)
    assert torch.allclose(calib.B[1], H[:, 8:12].mean(0), atol=1e-5)
    assert torch.allclose(calib.C[1], H[:, 12:16].mean(0), atol=1e-5)
    r = calib.ratios()
    assert 0 < r["B"][1] <= 1 and 0 < r["C"][1] <= 1


def test_calibration_excludes_padding():
    m = tiny_model()
    ids = torch.randint(1, 97, (2, 12))
    mask = torch.ones(2, 12, dtype=torch.long)
    mask[1, 6:] = 0
    full = calibrate(m, [(ids, mask)])
    # same statistics as the unpadded prefix of row 1 plus all of row 0
    a = calibrate(m, [(ids[:1], mask[:1])])
    b = calibrate(m, [(ids[1:, :6], mask[1:, :6])])
    beta = (a.beta * a.tokens + b.beta * b.tokens) / (a.tokens + b.tokens)
    assert full.tokens == 18
    assert torch.allclose(full.beta, beta, atol=1e-5)


def test_static_ssm_is_a_convolution():
    """With delta, B and C constant, the scan equals a causal convolution with K_l = C diag(Abar^l) Bbar."""
    torch.manual_seed(0)
    b, d, n, L = 2, 3, 4, 10
    u = torch.randn(b, d, L, dtype=torch.float64)
    A = -torch.rand(d, n, dtype=torch.float64) - 0.1
    B, C = torch.randn(d, n, dtype=torch.float64), torch.randn(d, n, dtype=torch.float64)
    beta = torch.randn(d, dtype=torch.float64)
    y = selective_scan_torch(u.float(), torch.zeros_like(u).float(), A, B, C, delta_bias=beta,
                             delta_softplus=True).double()
    delta = F.softplus(beta)[:, None]  # (d, 1)
    Abar = torch.exp(delta * A)  # (d, N)
    Bbar = delta * B  # zero-order hold of B as in the Mamba kernel: delta * B
    K = torch.stack([(C * Abar**l * Bbar).sum(-1) for l in range(L)], dim=-1)  # (d, L)
    conv = torch.zeros_like(u)
    for t in range(L):
        conv[..., t] = (K[:, : t + 1].flip(-1) * u[..., : t + 1]).sum(-1)
    assert torch.allclose(y, conv, atol=1e-4)


def test_token_byte_lengths_are_exact():
    from transformers import AutoTokenizer

    from selssm.data import token_byte_lengths

    tok = AutoTokenizer.from_pretrained(REAL)
    lens = token_byte_lengths(tok)
    for text in ["Hello  world\n\n   x", "Привіт, світе! Як справи? ґєї", "def f(x):\n\treturn x**2  # ok", "日本語 🙂"]:
        ids = tok(text, add_special_tokens=False).input_ids
        assert lens[ids].sum() == len(text.encode("utf-8")), text


# --------------------------------------------------------------------------------------------- GPU


@pytest.fixture(scope="module")
def real():
    if not HAS_GPU:
        pytest.skip("needs CUDA")
    kernels.install_counters()
    m = MambaForCausalLM.from_pretrained(REAL, dtype=torch.float32).cuda().eval()
    g = torch.Generator().manual_seed(0)
    batches = [(torch.randint(10, 50000, (4, 512), generator=g), None) for _ in range(2)]
    calib = calibrate(m, [(x.cuda(), None) for x, _ in batches])
    x = torch.randint(10, 50000, (2, 1024), generator=torch.Generator().manual_seed(1)).cuda()
    return m, calib, x


@gpu
def test_v4_reproduces_stock_logits_gpu(real):
    m, calib, x = real
    v4 = converted(m, "V4", calib).eval()
    with torch.no_grad():
        d = (m(x, use_cache=False).logits - v4(x, use_cache=False).logits).abs().max().item()
    assert d < 1e-3, d


@gpu
@pytest.mark.parametrize("variant", ["V1", "V2", "V3", "V4"])
def test_train_and_eval_mode_agree(real, variant):
    """Fused training path (mamba_inner_fn) and unfused eval path give the same fp32 logits."""
    m, calib, x = real
    v = converted(m, variant, calib)
    kernels.reset_counters()
    with torch.no_grad():
        v.train()
        lt = v(x, use_cache=False).logits
        v.eval()
        le = v(x, use_cache=False).logits
    calls = kernels.snapshot()
    assert calls.get("mixer.fused_train") == 24 and calls.get("mixer.unfused") == 24, calls
    rel = ((lt - le).abs().max() / le.abs().max()).item()
    assert rel < 1e-4, rel


@gpu
def test_static_quantities_do_not_depend_on_input_gpu(real):
    m, calib, x = real
    v = converted(m, "V1", calib).eval()
    t1 = set_trace(v, True)
    with torch.no_grad():
        v(x, use_cache=False)
    t2 = set_trace(v, True)
    with torch.no_grad():
        v(torch.flip(x, dims=[1]), use_cache=False)
    for a, b in zip(t1, t2):
        for q in ("delta", "B", "C"):
            assert torch.equal(a[q], b[q])
        assert a["delta"].std(dim=-1).max() == 0


@gpu
@pytest.mark.parametrize("variant", ["V1", "V3", "V4"])
def test_backward_is_finite_and_repeatable(real, variant):
    """Two identical fp16-autocast backward calls give finite conv1d gradients that agree to ~3 digits."""
    m, calib, x = real
    v = converted(m, variant, calib).train()
    grads = []
    for _ in range(2):
        v.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = v(x[:, :512], labels=x[:, :512]).loss
        loss.backward()
        g = torch.cat([mix.conv1d.weight.grad.flatten() for mix in mamba_mixers(v)])
        assert torch.isfinite(g).all()
        grads.append(g)
        for mix in mamba_mixers(v):
            for name in ("B_static", "C_static"):
                if hasattr(mix, name):
                    gp = getattr(mix, name).grad
                    assert gp is not None and torch.isfinite(gp).all() and gp.abs().max() > 0
            assert torch.isfinite(mix.x_proj.weight.grad).all()
    rel = ((grads[0] - grads[1]).norm() / grads[0].norm()).item()
    assert rel < 2e-3, rel


@gpu
def test_kernel_scan_matches_torch_reference_with_static_B_C():
    torch.manual_seed(0)
    b, d, n, L = 2, 64, 16, 256
    u = torch.randn(b, d, L, device="cuda")
    dt = torch.randn(b, d, L, device="cuda") * 0.1
    A = -torch.rand(d, n, device="cuda") - 0.5
    B, C = torch.randn(d, n, device="cuda"), torch.randn(d, n, device="cuda")
    D, z, bias = torch.randn(d, device="cuda"), torch.randn(b, d, L, device="cuda"), torch.randn(d, device="cuda")
    ref = selective_scan_torch(u, dt, A, B, C, D, z, bias, True)
    out = kernels.fns().selective_scan_fn(u, dt, A, B, C, D, z, bias, True)
    assert (ref - out).abs().max() < 1e-3
