import argparse
import json

import numpy as np
import torch

from lcmoe.config import load_config, resolve, seed_everything
from lcmoe.modeling import load_model
from lcmoe.moe_metrics import load_fractions, random_router_max_vio
from lcmoe.moe_router import install_routers
from lcmoe.part2 import evaluate_lm_and_routing, model_card


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def expert_extremes(fractions: np.ndarray) -> dict:
    uniform = 1 / fractions.shape[1]
    return {
        "overloaded_per_layer": (fractions > 2 * uniform).sum(1).tolist(),
        "rare_per_layer": (fractions < uniform / 4).sum(1).tolist(),
        "max_share_per_layer": fractions.max(1).tolist(),
        "min_share_per_layer": fractions.min(1).tolist(),
        "top_expert_per_layer": fractions.argmax(1).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    p2 = config["part2"]
    seed_everything(config["seed"])
    processed = resolve(config["data"]["processed"])
    out_dir = resolve("results/part2")
    out_dir.mkdir(parents=True, exist_ok=True)

    model, _ = load_model(config["model"], config["dtype"])
    card = model_card(model)
    routers = install_routers(model)
    meta = json.loads((processed / "part2_meta.json").read_text())
    flores_meta = json.loads((processed / "flores_meta.json").read_text())
    c = model.config

    test = np.load(processed / "part2_test.npy")
    lm, acc = evaluate_lm_and_routing(model, routers, test, p2["micro_batch"], meta["test"]["bytes_per_token"],
                                      keep_indices_tokens=p2["drift_tokens"])
    torch.save(acc.kept_indices(), out_dir / "base_test_topk.pt")
    base = {"lm_test": lm, "routing_test": acc.summary()}

    per_lang = {}
    for lang in ("ukr", "eng"):
        seqs = np.load(processed / f"flores_{lang}.npy")
        lm_lang, acc_lang = evaluate_lm_and_routing(model, routers, seqs, p2["micro_batch"],
                                                    flores_meta[lang]["bytes_per_token"])
        per_lang[lang] = {"lm": lm_lang, "routing": acc_lang.summary()}
    f_uk = np.array(per_lang["ukr"]["routing"]["load_fractions"])
    f_en = np.array(per_lang["eng"]["routing"]["load_fractions"])
    per_lang["js_divergence_uk_en_per_layer"] = [js_divergence(a, b) for a, b in zip(f_uk, f_en)]

    tokens_per_step = p2["micro_batch"] * p2["grad_accum"] * p2["seq_len"]
    noise = {
        "test_set": random_router_max_vio(acc.tokens, c.num_local_experts, c.num_experts_per_tok, reps=30),
        "training_batch": random_router_max_vio(tokens_per_step, c.num_local_experts, c.num_experts_per_tok, reps=200),
        "eval_subset": random_router_max_vio(p2["eval_sequences"] * p2["seq_len"], c.num_local_experts,
                                             c.num_experts_per_tok, reps=200),
        "flores_ukr": random_router_max_vio(per_lang["ukr"]["routing"]["tokens"], c.num_local_experts,
                                            c.num_experts_per_tok, reps=200),
        "flores_eng": random_router_max_vio(per_lang["eng"]["routing"]["tokens"], c.num_local_experts,
                                            c.num_experts_per_tok, reps=200),
    }
    fractions = load_fractions(acc.counts).numpy()
    result = {"model_card": card, "data": meta, "base": base, "extremes": expert_extremes(fractions),
              "per_language": per_lang, "noise_floor": noise}
    (out_dir / "base_analysis.json").write_text(json.dumps(result, indent=1))
    mv = np.array(base["routing_test"]["max_vio"])
    print(json.dumps({"card": card, "test_ppl": lm["ppl"], "test_bpb": lm["bpb"],
                      "max_vio_mean": mv.mean(), "max_vio_max": mv.max(), "noise_floor_test": noise["test_set"],
                      "flores_ppl": {k: per_lang[k]["lm"]["ppl"] for k in ("ukr", "eng")}}, indent=1))


if __name__ == "__main__":
    main()
