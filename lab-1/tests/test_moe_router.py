import pytest
import torch
from transformers import MixtralConfig, MixtralForCausalLM

from lcmoe.moe_metrics import max_vio, normalized_entropy, random_router_max_vio, topk_jaccard
from lcmoe.moe_router import (
    expert_counts,
    hf_pooled_aux_loss,
    install_routers,
    router_z_loss,
    switch_aux_loss,
    update_expert_bias,
)

N_EXPERTS, TOP_K = 8, 2


def tiny_moe(layers=2):
    config = MixtralConfig(
        vocab_size=101, hidden_size=32, intermediate_size=16, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, num_local_experts=N_EXPERTS,
        num_experts_per_tok=TOP_K, max_position_embeddings=128, attn_implementation="eager",
    )
    torch.manual_seed(0)
    return MixtralForCausalLM(config)


def test_router_is_identical_to_hf_with_zero_bias():
    model = tiny_moe().eval()
    ids = torch.randint(0, 101, (2, 40))
    with torch.no_grad():
        before = model(ids).logits
        install_routers(model)
        after = model(ids).logits
    assert torch.equal(before, after)


def test_pooled_aux_loss_reproduces_transformers():
    model = tiny_moe().eval()
    routers = install_routers(model)
    ids = torch.randint(0, 101, (2, 40))
    with torch.no_grad():
        out = model(ids, output_router_logits=True)
    assert out.aux_loss is not None and out.aux_loss.item() > 0
    assert hf_pooled_aux_loss(routers).item() == pytest.approx(out.aux_loss.item(), rel=1e-5)


def test_switch_loss_is_k_times_smaller_than_hf_for_one_layer():
    model = tiny_moe(layers=1).eval()
    routers = install_routers(model)
    with torch.no_grad():
        model(torch.randint(0, 101, (2, 40)))
    assert hf_pooled_aux_loss(routers).item() == pytest.approx(TOP_K * switch_aux_loss(routers).item(), rel=1e-5)


def test_switch_loss_is_one_at_perfect_balance():
    model = tiny_moe(layers=1)
    router = install_routers(model)[0]
    tokens = N_EXPERTS * 4
    indices = torch.stack([torch.arange(TOP_K) + TOP_K * (t % (N_EXPERTS // TOP_K)) for t in range(tokens)])
    router.last = {"indices": indices, "probs": torch.full((tokens, N_EXPERTS), 1 / N_EXPERTS),
                   "logits": torch.zeros(tokens, N_EXPERTS)}
    assert switch_aux_loss([router]).item() == pytest.approx(1.0)
    assert router_z_loss([router]).item() == pytest.approx(torch.log(torch.tensor(N_EXPERTS * 1.0)).item() ** 2)


@pytest.mark.parametrize("checkpointing", [False, True])
def test_aux_and_z_loss_reach_router_weights(checkpointing):
    model = tiny_moe().train()
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    routers = install_routers(model)
    ids = torch.randint(0, 101, (2, 40))
    model(ids)
    loss = 1e-2 * switch_aux_loss(routers) + 1e-3 * router_z_loss(routers)
    assert loss.item() > 0
    loss.backward()
    for r in routers:
        assert r.weight.grad is not None and r.weight.grad.abs().sum() > 0


def test_bias_changes_selection_but_not_gate_weights():
    model = tiny_moe(layers=1).eval()
    router = install_routers(model)[0]
    hidden = torch.randn(50, 32)
    router.use_bias = True
    router.expert_bias[3] = 100.0
    _, scores, indices = router(hidden)
    assert (indices == 3).any(dim=1).all()
    probs = torch.softmax(torch.nn.functional.linear(hidden, router.weight).float(), -1)
    expected = probs.gather(1, indices)
    assert torch.allclose(scores, expected / expected.sum(-1, keepdim=True))


def test_sign_update_moves_bias_against_load():
    model = tiny_moe(layers=1)
    routers = install_routers(model)
    counts = torch.tensor([[10.0, 0, 0, 0, 0, 0, 0, 6]])
    update_expert_bias(routers, counts, rate=0.1)
    bias = routers[0].expert_bias
    assert bias[0].item() == pytest.approx(-0.1) and bias[7].item() == pytest.approx(-0.1)
    assert torch.allclose(bias[1:7], torch.full((6,), 0.1))
    assert bias.dtype == torch.float32


def test_expert_counts_sum_to_tokens_times_k():
    model = tiny_moe().eval()
    routers = install_routers(model)
    with torch.no_grad():
        model(torch.randint(0, 101, (3, 10)))
    assert torch.all(expert_counts(routers).sum(1) == 30 * TOP_K)


def test_balance_metrics():
    uniform = torch.full((N_EXPERTS,), 5.0)
    collapsed = torch.zeros(N_EXPERTS)
    collapsed[0] = 40.0
    assert max_vio(uniform).item() == 0
    assert normalized_entropy(uniform).item() == pytest.approx(1.0)
    assert max_vio(collapsed).item() == pytest.approx(N_EXPERTS - 1)
    assert normalized_entropy(collapsed).item() == pytest.approx(0.0)


def test_random_router_noise_floor_shrinks_with_tokens():
    small = random_router_max_vio(1_000, 64, 8, reps=20)
    large = random_router_max_vio(100_000, 64, 8, reps=20)
    assert 0 < large["mean"] < small["mean"]


def test_jaccard():
    a = torch.tensor([[0, 1], [2, 3]])
    assert torch.allclose(topk_jaccard(a, a, 4), torch.ones(2))
    b = torch.tensor([[0, 2], [0, 1]])
    assert torch.allclose(topk_jaccard(a, b, 4), torch.tensor([1 / 3, 0.0]))
