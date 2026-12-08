import math

import pytest
import torch
from transformers import MixtralConfig, MixtralForCausalLM
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.models.mixtral.modeling_mixtral import MixtralRotaryEmbedding

from lcmoe.rope_scaling import (
    RopeSpec,
    apply_rope_scaling,
    default_inv_freq,
    dynamic_ntk_inv_freq,
    ntk_base,
    ntk_inv_freq,
    pi_inv_freq,
    yarn_inv_freq,
)

TOL = 1e-5
SPECS = [(500_000.0, 128, 4096), (10_000.0, 64, 2048), (10_000.0, 128, 4096)]


def hf_config(base, head_dim, train_len, **rope):
    return MixtralConfig(
        hidden_size=head_dim * 2,
        num_attention_heads=2,
        head_dim=head_dim,
        max_position_embeddings=train_len,
        rope_parameters={"rope_theta": base, **rope},
    )


def max_diff(a, b):
    return (a.double() - b.double()).abs().max().item()


@pytest.mark.parametrize("base,dim,train_len", SPECS)
def test_default_matches_hf(base, dim, train_len):
    config = hf_config(base, dim, train_len, rope_type="default")
    hf_inv, _ = MixtralRotaryEmbedding.compute_default_rope_parameters(config)
    assert max_diff(default_inv_freq(base, dim), hf_inv) < TOL


@pytest.mark.parametrize("base,dim,train_len", SPECS)
@pytest.mark.parametrize("factor", [2.0, 4.0, 8.0])
def test_pi_matches_hf_linear(base, dim, train_len, factor):
    config = hf_config(base, dim, train_len, rope_type="linear", factor=factor)
    hf_inv, hf_scale = ROPE_INIT_FUNCTIONS["linear"](config, "cpu")
    assert max_diff(pi_inv_freq(RopeSpec(base, dim, train_len), factor), hf_inv) < TOL
    assert hf_scale == 1.0


@pytest.mark.parametrize("base,dim,train_len", SPECS)
@pytest.mark.parametrize("multiple", [1, 2, 3, 4])
@pytest.mark.parametrize("factor", [1.0, 4.0])
def test_dynamic_ntk_matches_hf(base, dim, train_len, multiple, factor):
    config = hf_config(base, dim, train_len, rope_type="dynamic", factor=factor)
    seq_len = multiple * train_len
    hf_inv, _ = ROPE_INIT_FUNCTIONS["dynamic"](config, "cpu", seq_len=seq_len)
    mine = dynamic_ntk_inv_freq(RopeSpec(base, dim, train_len), seq_len, factor=factor)
    assert max_diff(mine, hf_inv) < TOL


@pytest.mark.parametrize("base,dim,train_len", SPECS)
@pytest.mark.parametrize("factor", [2.0, 4.0, 8.0])
def test_static_ntk_equals_hf_dynamic_at_target_length(base, dim, train_len, factor):
    config = hf_config(base, dim, train_len, rope_type="dynamic", factor=1.0)
    hf_inv, _ = ROPE_INIT_FUNCTIONS["dynamic"](config, "cpu", seq_len=int(factor * train_len))
    assert max_diff(ntk_inv_freq(RopeSpec(base, dim, train_len), factor), hf_inv) < TOL


@pytest.mark.parametrize("base,dim,train_len", SPECS)
def test_ntk_profile_endpoints(base, dim, train_len):
    spec, s = RopeSpec(base, dim, train_len), 4.0
    c = ntk_inv_freq(spec, s).double() / default_inv_freq(base, dim).double()
    assert c[0].item() == pytest.approx(1.0, rel=1e-6)
    assert c[-1].item() == pytest.approx(1 / s, rel=1e-6)
    i = torch.arange(dim // 2, dtype=torch.float64)
    assert torch.allclose(c, s ** (-2 * i / (dim - 2)), rtol=1e-6)


def test_ntk_base_exercise_value():
    assert ntk_base(RopeSpec(1e4, 128, 4096), 4.0) == pytest.approx(1e4 * 4 ** (128 / 126))
    assert ntk_base(RopeSpec(1e4, 128, 4096), 4.0) == pytest.approx(40_890, rel=1e-3)


@pytest.mark.parametrize("base,dim,train_len", SPECS)
@pytest.mark.parametrize("factor", [2.0, 4.0, 8.0])
@pytest.mark.parametrize("truncate", [True, False])
def test_yarn_matches_hf(base, dim, train_len, factor, truncate):
    config = hf_config(
        base, dim, train_len, rope_type="yarn", factor=factor,
        original_max_position_embeddings=train_len, truncate=truncate,
    )
    hf_inv, hf_scale = ROPE_INIT_FUNCTIONS["yarn"](config, "cpu")
    inv, scale = yarn_inv_freq(RopeSpec(base, dim, train_len), factor, truncate=truncate)
    assert max_diff(inv, hf_inv) < TOL
    assert scale == pytest.approx(hf_scale, abs=1e-12)
    assert scale == pytest.approx(0.1 * math.log(factor) + 1)


def tiny_mixtral(train_len=64, **rope):
    config = MixtralConfig(
        vocab_size=97, hidden_size=64, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_local_experts=4,
        num_experts_per_tok=2, max_position_embeddings=train_len,
        rope_parameters={"rope_theta": 10_000.0, "rope_type": "default", **rope},
        attn_implementation="eager",
    )
    torch.manual_seed(0)
    return MixtralForCausalLM(config).eval()


@pytest.mark.parametrize(
    "method,rope",
    [
        ("pi", {"rope_type": "linear", "factor": 4.0}),
        ("yarn", {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 64}),
        ("dynamic_ntk", {"rope_type": "dynamic", "factor": 1.0}),
    ],
)
def test_patched_model_matches_hf_model(method, rope):
    ours = tiny_mixtral()
    reference = tiny_mixtral(**rope)
    reference.load_state_dict(ours.state_dict())
    apply_rope_scaling(ours, method, 4.0)
    ids = torch.randint(0, 97, (1, 200))
    with torch.no_grad():
        a = ours(ids).logits
        b = reference(ids).logits
    assert (a - b).abs().max().item() < 1e-4


def test_dynamic_ntk_depends_on_prefix_length():
    model = tiny_mixtral()
    apply_rope_scaling(model, "dynamic_ntk", 4.0)
    ids = torch.randint(0, 97, (1, 256))
    with torch.no_grad():
        short = model(ids[:, :64]).logits
        long = model(ids).logits[:, :64]
        plain = tiny_mixtral()
        plain.load_state_dict(model.state_dict())
        unscaled = plain(ids[:, :64]).logits
    assert torch.allclose(short, unscaled, atol=1e-5)
    assert not torch.allclose(short, long, atol=1e-3)
