import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from lcmoe.gec import gleu
from lcmoe.mixlora import (
    LoRALinear,
    apply_lora,
    apply_mixlora,
    lora_params_per_rank,
    mixlora_param_counts,
    set_token_mask,
    trainable_state_dict,
)
from lcmoe.moe_router import expert_counts, switch_aux_loss

E, K = 4, 2


def tiny_qwen():
    config = Qwen2Config(vocab_size=97, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                         attn_implementation="eager")
    torch.manual_seed(0)
    return Qwen2ForCausalLM(config).eval()


def randomize_b(model):
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("lora_B", "_B")):
                p.normal_(0, 0.05)


def test_lora_starts_as_identity():
    base = torch.nn.Linear(8, 5)
    x = torch.randn(3, 8)
    assert torch.allclose(LoRALinear(base, 4, 8)(x), base(x))


def test_mixlora_starts_as_base_model():
    model = tiny_qwen()
    ids = torch.randint(0, 97, (2, 12))
    with torch.no_grad():
        before = model(ids).logits
        apply_mixlora(model, attn_r=4, expert_r=4, num_experts=E, top_k=K)
        after = model(ids).logits
    assert torch.allclose(before, after, atol=1e-5)


def test_parameter_accounting():
    model = tiny_qwen()
    apply_mixlora(model, attn_r=4, expert_r=3, num_experts=E, top_k=K)
    counts = mixlora_param_counts(model.config, 4, 3, E, K)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == counts["total"]
    plain = tiny_qwen()
    apply_lora(plain, 5, 10)
    assert sum(p.numel() for p in plain.parameters() if p.requires_grad) == 5 * lora_params_per_rank(plain.config)


def test_mixlora_matches_dense_reference():
    model = tiny_qwen()
    original_mlp = model.model.layers[0].mlp
    apply_mixlora(model, attn_r=4, expert_r=4, num_experts=E, top_k=K)
    randomize_b(model)
    ffn = model.model.layers[0].mlp
    x = torch.randn(10, 32)
    with torch.no_grad():
        out = ffn(x)
        logits = F.linear(x, ffn.router.weight)
        probs = torch.softmax(logits.float(), -1)
        top = probs.topk(K, -1)
        weights = top.values / top.values.sum(-1, keepdim=True)
        ref = torch.zeros_like(x)
        for t in range(10):
            for slot in range(K):
                e = top.indices[t, slot]
                g = original_mlp.gate_proj(x[t]) + ffn.gate_B[e] @ (ffn.gate_A[e] @ x[t]) * ffn.scale
                u = original_mlp.up_proj(x[t]) + ffn.up_B[e] @ (ffn.up_A[e] @ x[t]) * ffn.scale
                h = F.silu(g) * u
                y = original_mlp.down_proj(h) + ffn.down_B[e] @ (ffn.down_A[e] @ h) * ffn.scale
                ref[t] += weights[t, slot] * y
    assert torch.allclose(out, ref, atol=1e-5)


def test_padding_is_excluded_from_router_statistics():
    model = tiny_qwen()
    routers = apply_mixlora(model, attn_r=2, expert_r=2, num_experts=E, top_k=K)
    ids = torch.randint(0, 97, (2, 6))
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
    set_token_mask(routers, mask)
    with torch.no_grad():
        model(ids, attention_mask=mask)
    assert torch.all(expert_counts(routers).sum(1) == 9 * K)


def test_aux_loss_and_lm_loss_train_the_router():
    model = tiny_qwen().train()
    routers = apply_mixlora(model, attn_r=2, expert_r=2, num_experts=E, top_k=K)
    randomize_b(model)
    ids = torch.randint(0, 97, (2, 8))
    out = model(ids, labels=ids)
    (out.loss + 1e-2 * switch_aux_loss(routers)).backward()
    for r in routers:
        assert r.weight.grad is not None and r.weight.grad.abs().sum() > 0
    state = trainable_state_dict(model)
    assert any(k.endswith("gate_A") for k in state) and any(k.endswith("expert_bias") for k in state)


def test_gleu():
    src = ["він пішов до дому вчора"]
    ref = ["він пішов додому вчора"]
    assert gleu(src, ref, ref) == pytest.approx(100.0)
    assert gleu(src, src, ref) < 50
