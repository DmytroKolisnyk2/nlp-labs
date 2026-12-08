from __future__ import annotations

import math

import numpy as np
import torch

from lcmoe.modeling import lm_nll
from lcmoe.moe_metrics import RoutingAccumulator


def model_card(model) -> dict:
    c = model.config
    experts = sum(p.numel() for n, p in model.named_parameters() if ".experts." in n)
    embeddings = model.model.embed_tokens.weight.numel()
    total = sum(p.numel() for p in model.parameters())
    active = total - experts + experts * c.num_experts_per_tok // c.num_local_experts
    return {
        "architecture": type(model).__name__,
        "routed_experts": c.num_local_experts,
        "shared_experts": 0,
        "top_k": c.num_experts_per_tok,
        "gating": "softmax over all experts, top-k on probabilities, selected weights renormalised to sum 1",
        "router_aux_loss_coef_in_config": c.router_aux_loss_coef,
        "router_jitter_noise": c.router_jitter_noise,
        "layers": c.num_hidden_layers,
        "hidden_size": c.hidden_size,
        "expert_intermediate_size": c.intermediate_size,
        "total_params": total,
        "active_params_per_token": active,
        "expert_params": experts,
        "embedding_params_tied": embeddings,
        "attention_params": sum(p.numel() for n, p in model.named_parameters() if ".self_attn." in n),
        "router_params": sum(p.numel() for n, p in model.named_parameters() if ".mlp.gate." in n),
    }


def select_trainable(model, groups: list[str], freeze_router: bool) -> dict[str, list[torch.nn.Parameter]]:
    selected = {"attention": [], "router": [], "norms": []}
    for name, param in model.named_parameters():
        param.requires_grad_(False)
        if ".self_attn." in name and "attention" in groups:
            selected["attention"].append(param)
        elif ".mlp.gate." in name and "router" in groups and not freeze_router:
            selected["router"].append(param)
        elif name.endswith("norm.weight") and "norms" in groups:
            selected["norms"].append(param)
    for params in selected.values():
        for p in params:
            p.requires_grad_(True)
    return selected


@torch.no_grad()
def evaluate_lm_and_routing(model, routers, sequences: np.ndarray, batch: int, bytes_per_token: float,
                            keep_indices_tokens: int = 0) -> tuple[dict, RoutingAccumulator]:
    was_training = model.training
    model.eval()
    acc = RoutingAccumulator(len(routers), routers[0].num_experts, keep_indices_tokens)
    total_nll, total_tokens = 0.0, 0
    for start in range(0, len(sequences), batch):
        ids = torch.from_numpy(np.asarray(sequences[start : start + batch], dtype=np.int64)).to(model.device)
        nll = lm_nll(model, ids)
        acc.add(routers)
        total_nll += nll.double().sum().item()
        total_tokens += nll.numel()
    model.train(was_training)
    mean = total_nll / total_tokens
    return {"nll": mean, "ppl": math.exp(mean), "bpb": mean / (math.log(2) * bytes_per_token),
            "tokens": total_tokens}, acc
