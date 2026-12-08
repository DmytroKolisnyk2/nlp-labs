from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers.models.mixtral.modeling_mixtral import MixtralTopKRouter


class BalancedRouter(MixtralTopKRouter):
    def __init__(self, router: MixtralTopKRouter, layer_idx: int):
        torch.nn.Module.__init__(self)
        self.top_k, self.num_experts, self.hidden_dim = router.top_k, router.num_experts, router.hidden_dim
        self.weight = router.weight
        self.layer_idx = layer_idx
        self.register_buffer("expert_bias", torch.zeros(self.num_experts, dtype=torch.float32, device=router.weight.device))
        self.use_bias = False
        self.last: dict[str, torch.Tensor] | None = None

    def forward(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states, self.weight)
        router_probs = torch.softmax(router_logits.float(), dim=-1)
        if self.use_bias:
            selection = router_logits.float() + self.expert_bias
            _, router_indices = torch.topk(selection, self.top_k, dim=-1)
        else:
            _, router_indices = torch.topk(router_probs, self.top_k, dim=-1)
        router_scores = router_probs.gather(1, router_indices)
        router_scores = router_scores / router_scores.sum(dim=-1, keepdim=True)
        self.last = {"logits": router_logits, "probs": router_probs, "indices": router_indices}
        return router_logits, router_scores, router_indices


def install_routers(model) -> list[BalancedRouter]:
    routers = []
    for idx, layer in enumerate(model.model.layers):
        router = BalancedRouter(layer.mlp.gate, idx)
        layer.mlp.gate = router
        routers.append(router)
    return routers


def expert_counts(routers: list[BalancedRouter]) -> torch.Tensor:
    return torch.stack(
        [torch.bincount(r.last["indices"].reshape(-1), minlength=r.num_experts) for r in routers]
    ).float()


def switch_aux_loss(routers: list[BalancedRouter]) -> torch.Tensor:
    losses = []
    for r in routers:
        indices, probs = r.last["indices"], r.last["probs"]
        f = torch.bincount(indices.reshape(-1), minlength=r.num_experts).float() / indices.numel()
        losses.append(r.num_experts * (f.detach() * probs.mean(0)).sum())
    return torch.stack(losses).mean()


def hf_pooled_aux_loss(routers: list[BalancedRouter]) -> torch.Tensor:
    num_experts = routers[0].num_experts
    counts = sum(torch.bincount(r.last["indices"].reshape(-1), minlength=num_experts).float() for r in routers)
    prob_sum = sum(r.last["probs"].sum(0) for r in routers)
    rows = sum(r.last["probs"].shape[0] for r in routers)
    return num_experts * ((counts / rows) * (prob_sum / rows)).sum()


def router_z_loss(routers: list[BalancedRouter]) -> torch.Tensor:
    return torch.stack([torch.logsumexp(r.last["logits"].float(), dim=-1).pow(2).mean() for r in routers]).mean()


@torch.no_grad()
def update_expert_bias(routers: list[BalancedRouter], counts: torch.Tensor, rate: float) -> None:
    for r, c in zip(routers, counts):
        r.expert_bias += rate * torch.sign(c.mean() - c).to(r.expert_bias.device)
