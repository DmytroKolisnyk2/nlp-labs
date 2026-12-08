# Pre-registered predictions

Written on 2026-10-19 before any GPU run, after building the data and testing the code on a tiny
random model only. Model: EuroMoE-2.6B-A0.6B (Mixtral architecture, L_train = 4096,
rope_theta = 500,000, head_dim 128, 64 experts, top-8). Each prediction is checked against the
measurement in the report's prediction-error table.

## Part 1: context extension, s = 4 (4096 -> 16384)

Background used for the predictions: with base 500k and d = 128 the wavelength
lambda_i = 2 pi * 500000^(2i/128) exceeds 4096 for pair index i >= 32, so half of the 64 rotary pairs
never complete a rotation inside the training window.

| id | prediction |
|----|-----------|
| P1.1 | **No scaling** shows a cliff right after 4096: mean NLL over positions 4096-16383 is at least 1.0 nat above the mean NLL over positions 1-4095. |
| P1.2 | **No scaling** passkey: >= 80% at 4k, <= 20% at 8k and 16k (both languages). |
| P1.3 | **PI** costs resolution inside the training window: NLL over 1-4095 is 0.05-0.30 nat worse than no scaling. No cliff: NLL beyond 4096 is within 0.3 nat of its own NLL within 4096. |
| P1.4 | **NTK** (static, b' = 500000 * 4^(128/126) ~ 2.04M) changes NLL within 4096 by <= 0.05 nat and beats PI beyond 4096 without fine-tuning. |
| P1.5 | **Dynamic NTK** is identical to no scaling on the 4k prefix (by construction) and its stitched curve has the lowest NLL beyond 4096 among the training-free methods except possibly YaRN (within 0.05 nat). |
| P1.6 | **YaRN** changes NLL within 4096 by <= 0.05 nat and has the best (lowest) NLL beyond 4096 among the static training-free methods. |
| P1.7 | Training-free passkey at 16k: YaRN and dynamic NTK >= 50%, PI and NTK 20-70%, no scaling <= 20%. |
| P1.8 | **PI + LoRA fine-tuning** (200 steps x 16k tokens = 3.3M tokens, 16 GB cap) lowers NLL beyond 4096 by >= 0.1 nat relative to training-free PI and reaches passkey >= 60% at 16k. |
| P1.9 | Perplexity and passkey disagree on at least one method: some method ranks better by perplexity than by retrieval. |
| P1.10 | KV cache: 2 x 24 layers x 2 KV heads x 128 x 2 bytes = 24,576 bytes/token, i.e. 96 / 192 / 384 MiB at 4k / 8k / 16k; the measured allocation is within 5% of the prediction. |

## Part 2: load balancing under continued pretraining

Setup used for the predictions: 300 steps x 32,768 tokens (~9.8M tokens) of Ukrainian text,
attention + router + norms trainable, experts and embeddings frozen.

| id | prediction |
|----|-----------|
| P2.1 | Random top-8-of-64 router noise floor: global MaxVio ~0.01 on the 1M-token test set and ~0.05-0.08 on a 32k-token training batch. |
| P2.2 | Base model global MaxVio on the Ukrainian test set (mean over layers) is between 0.5 and 2.0, i.e. far above the noise floor, with at least one layer above 2.0. |
| P2.3 | Base model routes Ukrainian and English FLORES differently, and the per-layer Jensen-Shannon divergence between the two load distributions is largest in the first three layers. |
| P2.4 | **No balancing** improves test perplexity over the base model by >= 5% (domain adaptation) and increases mean global MaxVio relative to the base model. |
| P2.5 | **Aux 1e-3** behaves like no balancing: mean MaxVio within 10% of it. |
| P2.6 | **Aux 1e-2** lowers mean MaxVio by >= 20% relative to the base model and costs <= 1% relative test perplexity versus no balancing. |
| P2.7 | **Auxiliary-loss-free bias** (u = 0.01 on logits) reaches the lowest mean MaxVio of all strategies with test perplexity within 0.5% of no balancing. |
| P2.8 | **Z-loss** (1e-3, added to aux 1e-2) lowers the mean router log-partition clearly (>= 10%) and leaves MaxVio and perplexity within the seed spread of aux 1e-2. |
| P2.9 | **Frozen router** keeps the highest routing overlap with the base model (Jaccard >= 0.9) and improves perplexity less than no balancing. |
| P2.10 | Perplexity differences between balancing strategies are below 1% relative and comparable to the seed-to-seed spread. |
