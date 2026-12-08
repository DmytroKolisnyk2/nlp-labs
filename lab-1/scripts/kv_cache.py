import argparse
import json

import torch

from lcmoe.config import load_config, resolve
from lcmoe.modeling import efficient_attention, load_model
from lcmoe.rope_scaling import apply_rope_scaling


def predicted_bytes(config, seq_len: int, batch: int = 1, bytes_per_value: int = 2) -> int:
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    return 2 * config.num_hidden_layers * config.num_key_value_heads * head_dim * seq_len * batch * bytes_per_value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    model, _ = load_model(config["model"], config["dtype"])
    model.eval()
    apply_rope_scaling(model, "yarn", config["part1"]["scale"])
    L = config["part1"]["train_len"]
    rows = []
    for mult in (1, 2, config["part1"]["scale"]):
        seq_len = mult * L
        ids = torch.randint(10, 1000, (1, seq_len), device=model.device)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated()
        with torch.no_grad(), efficient_attention():
            out = model(ids, use_cache=True, logits_to_keep=1)
        del out.logits
        torch.cuda.synchronize()
        cache = out.past_key_values
        tensor_bytes = sum(layer.keys.numel() * layer.keys.element_size() + layer.values.numel() * layer.values.element_size()
                           for layer in cache.layers)
        allocated = torch.cuda.memory_allocated() - before
        pred = predicted_bytes(model.config, seq_len)
        mha = pred * model.config.num_attention_heads // model.config.num_key_value_heads
        rows.append({"seq_len": seq_len, "predicted_mib": pred / 2**20, "cache_tensors_mib": tensor_bytes / 2**20,
                     "allocated_delta_mib": allocated / 2**20, "same_model_with_mha_mib": mha / 2**20,
                     "bytes_per_token": pred // seq_len})
        print(json.dumps(rows[-1]), flush=True)
        del out, cache
    c = model.config
    result = {"formula": "2 * n_layers * n_kv_heads * head_dim * seq_len * batch * bytes",
              "config": {"num_hidden_layers": c.num_hidden_layers, "num_key_value_heads": c.num_key_value_heads,
                         "head_dim": c.head_dim, "num_attention_heads": c.num_attention_heads, "dtype": config["dtype"]},
              "rows": rows}
    out_dir = resolve("results/part1")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "kv_cache.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
