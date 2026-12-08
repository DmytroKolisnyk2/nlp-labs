### Part 1: loss and passkey per method

| method | NLL pos 1-4095 | NLL pos 4096-16383 | PPL within L_train | PPL beyond L_train | passkey uk 4k/8k/16k | passkey en 4k/8k/16k | eval s | peak GB |
|---|---|---|---|---|---|---|---|---|
| no scaling | 2.251 | 6.726 | 9.50 | 833.82 | 100% / 0% / 0% | 100% / 0% / 0% | 359 | 6.86 |
| PI | 5.302 | 5.337 | 200.68 | 207.85 | 0% / 0% / 0% | 0% / 0% / 0% | 365 | 6.86 |
| NTK-aware | 2.270 | 4.348 | 9.68 | 77.33 | 100% / 100% / 0% | 100% / 100% / 0% | 370 | 6.86 |
| dynamic NTK (stitched) | 2.251 | 4.826 | 9.50 | 124.75 | 100% / 0% / 0% | 100% / 0% / 0% | 496 | 6.86 |
| YaRN | 2.300 | 2.337 | 9.98 | 10.35 | 100% / 100% / 90% | 100% / 100% / 100% | 371 | 6.86 |
| PI + LoRA FT | 2.685 | 2.601 | 14.67 | 13.48 | 3% / 3% / 0% | 0% / 0% / 0% | 371 | 6.86 |

### Part 1: mean NLL per 1024-token bin (bin end position)

| method | 1k | 2k | 3k | 4k | 5k | 6k | 7k | 8k | 9k | 10k | 11k | 12k | 13k | 14k | 15k | 16k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no scaling | 2.26 | 2.22 | 2.26 | 2.27 | 4.46 | 6.16 | 6.32 | 6.45 | 6.39 | 6.40 | 6.50 | 6.99 | 7.59 | 7.80 | 7.84 | 7.84 |
| PI | 5.25 | 5.29 | 5.33 | 5.34 | 5.31 | 5.29 | 5.32 | 5.35 | 5.34 | 5.33 | 5.34 | 5.34 | 5.35 | 5.36 | 5.37 | 5.34 |
| NTK-aware | 2.27 | 2.23 | 2.29 | 2.29 | 2.23 | 2.22 | 2.23 | 2.49 | 3.04 | 3.63 | 5.61 | 5.94 | 6.04 | 6.24 | 6.26 | 6.24 |
| dynamic NTK | 2.26 | 2.22 | 2.26 | 2.27 | 2.21 | 2.45 | 4.39 | 5.87 | 3.04 | 3.63 | 5.61 | 5.94 | 6.04 | 6.24 | 6.26 | 6.24 |
| YaRN | 2.30 | 2.26 | 2.32 | 2.32 | 2.26 | 2.26 | 2.31 | 2.32 | 2.32 | 2.32 | 2.33 | 2.36 | 2.37 | 2.39 | 2.40 | 2.41 |
| PI + LoRA FT | 2.72 | 2.65 | 2.69 | 2.68 | 2.61 | 2.59 | 2.61 | 2.61 | 2.61 | 2.60 | 2.59 | 2.61 | 2.59 | 2.62 | 2.62 | 2.56 |

 Dynamic NTK, mean NLL of each separate prefix pass: 1x: 2.251, 2x: 2.991, 4x: 3.829

### KV cache: prediction vs measurement

Formula: `2 * n_layers * n_kv_heads * head_dim * seq_len * batch * bytes` with {'num_hidden_layers': 24, 'num_key_value_heads': 2, 'head_dim': 128, 'num_attention_heads': 8, 'dtype': 'bfloat16'}

| tokens | predicted MiB | cache tensors MiB | allocated delta MiB | same model with MHA MiB |
|---|---|---|---|---|
| 4096 | 96.0 | 96.0 | 104.4 | 384.0 |
| 8192 | 192.0 | 192.0 | 192.2 | 768.0 |
| 16384 | 384.0 | 384.0 | 384.2 | 1536.0 |


### Part 2: model card

| field | value |
|---|---|
| architecture | MixtralForCausalLM |
| routed_experts | 64 |
| shared_experts | 0 |
| top_k | 8 |
| gating | softmax over all experts, top-k on probabilities, selected weights renormalised to sum 1 |
| router_aux_loss_coef_in_config | 0.01 |
| router_jitter_noise | 0.0 |
| layers | 24 |
| hidden_size | 1,024 |
| expert_intermediate_size | 512 |
| total_params | 2,611,528,704 |
| active_params_per_token | 497,599,488 |
| expert_params | 2,415,919,104 |
| embedding_params_tied | 131,072,000 |
| attention_params | 62,914,560 |
| router_params | 1,572,864 |

### Part 2: strategies on the Ukrainian test set (1M tokens)

| strategy | seeds | test PPL | test bits/byte | MaxVio mean over layers | MaxVio max over layers | load entropy (norm.) | Jaccard vs base | router logsumexp | train min |
|---|---|---|---|---|---|---|---|---|---|
| base model | - | 6.569 | 0.5498 | 5.31 | 6.90 | 0.893 | 1.000 | 0.013 | - |
| no_balance | 2 | 5.620 ± 0.001 | 0.5042 ± 0.0001 | 5.38 ± 0.01 | 6.95 ± 0.00 | 0.889 ± 0.000 | 0.860 ± 0.000 | 0.004 ± 0.002 | 42 ± 0 |
| aux_1e-3 | 1 | 5.620 | 0.5042 | 5.36 | 6.94 | 0.891 | 0.860 | 0.013 | 37 |
| aux_1e-2 | 2 | 5.627 ± 0.001 | 0.5046 ± 0.0000 | 5.22 ± 0.00 | 6.91 ± 0.01 | 0.904 ± 0.000 | 0.843 ± 0.001 | 0.046 ± 0.001 | 37 ± 6 |
| aux_1e-2_z | 1 | 5.626 | 0.5045 | 5.22 | 6.91 | 0.903 | 0.843 | 0.045 | 39 |
| aux_free | 2 | 11.957 ± 0.005 | 0.7247 ± 0.0001 | 0.13 ± 0.00 | 0.21 ± 0.01 | 1.000 ± 0.000 | 0.447 ± 0.001 | 0.144 ± 0.004 | 39 ± 4 |
| frozen_router | 1 | 5.626 | 0.5045 | 5.37 | 6.94 | 0.890 | 0.880 | 0.004 | 42 |
| random router (noise floor) | - | - | - | 0.0061 | p95 0.0073 | - | - | - | - |

Noise floor of a uniformly random top-8-of-64 router: test_set: 0.0061 ± 0.0009 (999,424 tokens), training_batch: 0.0358 ± 0.0070 (32,768 tokens), eval_subset: 0.0242 ± 0.0048 (65,536 tokens), flores_ukr: 0.0299 ± 0.0056 (43,520 tokens), flores_eng: 0.0360 ± 0.0067 (30,720 tokens)

### Part 2: base model per language (FLORES devtest)

| language | PPL | bits/byte | MaxVio mean | MaxVio max | entropy |
|---|---|---|---|---|---|
| ukr | 12.97 | 0.6265 | 5.58 | 6.99 | 0.876 |
| eng | 19.85 | 0.9424 | 1.52 | 2.56 | 0.951 |


### Part 3: Spivavtor GEC test set (LoRA vs MixLoRA, Qwen2.5-1.5B-Instruct)

| system | adapter | trainable | active / token | GLEU | BLEU | chrF++ | exact match % | val loss | s / step | peak GB | MaxVio mean / max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| copy the source | - | - | - | 69.70 | 83.34 | 92.14 | 44.5 | - | - | - | - |
| base | none (zero-shot) | 0.0M | 0.0M | 20.09 | 22.37 | 53.81 | 1.2 | 0.4040 | - | 3.9 | - |
| lora_r16 | LoRA r=16 | 18.5M | 18.5M | 76.91 | 83.78 | 91.95 | 45.9 | 0.1557 | 1.14 | 9.8 | - |
| lora_active_matched | LoRA r=29 | 33.5M | 33.5M | 77.52 | 84.25 | 92.17 | 46.7 | 0.1510 | 1.16 | 10.0 | - |
| lora_param_matched | LoRA r=102 | 117.7M | 117.7M | 78.70 | 85.17 | 92.64 | 48.0 | 0.1456 | 1.22 | 11.3 | - |
| mixlora_none | MixLoRA 8x r=16, top-2 | 117.6M | 32.9M | 77.36 | 84.25 | 92.16 | 47.1 | 0.1519 | 2.58 | 16.1 | 1.78 / 2.68 |
| mixlora_aux | MixLoRA 8x r=16, top-2 | 117.6M | 32.9M | 78.01 | 84.65 | 92.33 | 47.2 | 0.1508 | 2.54 | 16.2 | 0.20 / 0.51 |
| mixlora_bias | MixLoRA 8x r=16, top-2 | 117.6M | 32.9M | 77.80 | 84.50 | 92.27 | 47.4 | 0.1513 | 2.54 | 16.2 | 0.05 / 0.14 |

Random top-2-of-8 router on the same 375,833 test tokens: MaxVio 0.0044 ± 0.0015
