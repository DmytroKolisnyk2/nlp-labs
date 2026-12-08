# AI500 Assignment 1: Long Context and Mixture of Experts

One model for both parts: **EuroMoE-2.6B-A0.6B** (`utter-project/EuroMoE-2.6B-A0.6B-2512`), a
Mixtral-architecture MoE with a 4,096-token native context, rotary base 500,000, 64 routed experts,
top-8 softmax routing and Ukrainian in its pretraining languages. Part 1 extends its context 4x
(4,096 -> 16,384); Part 2 instruments its router on Ukrainian text and continues pretraining under
six load-balancing strategies. The optional Part 3 compares a from-scratch MixLoRA (mixture of LoRA experts)
with parameter-matched plain LoRA on Ukrainian grammatical error correction.

Every number below is produced by the scripts in this repository and stored under `results/`;
`results/tables.md` and `results/figures/` are regenerated with `make_tables.py` / `make_figures.py`.
The predictions in [`PREDICTIONS.md`](PREDICTIONS.md) were written before the first GPU run and are
scored at the end.

## Setup

| | |
|---|---|
| model | EuroMoE-2.6B-A0.6B: 2,611,528,704 total / 497,599,488 active parameters per token; 24 layers, d_model 1024, 8 query heads and 2 KV heads of size 128, 64 experts (FFN width 512), top-8, vocabulary 128k (tied) |
| why this model | short native context (4,096) so a 4x extension fits in 24 GB; Ukrainian among its training languages; its router is a plain linear layer we can patch and train; one tokenizer and one model card for both parts |
| hardware | 1x RTX 3090 24 GB (RunPod community cloud, $0.22/h); the Part 1 fine-tuning is capped at 16 GB (`torch.cuda.set_per_process_memory_fraction`) to respect a T4's memory |
| software | Python 3.12, torch 2.14.1+cu126, transformers 5.20.1, peft 0.21.2 (all pinned in `uv.lock`); bf16 everywhere (the T4 itself has no bf16, there one would use fp16) |
| seeds | data and order seed 0 (Part 2 key comparison also seed 1); passkey keys seed 1234 |

### Data

All Ukrainian text comes from **Malyuk** (`lang-uk/malyuk`, which contains UberText 2.0), the corpus of
NLP Assignment 1. UberText's court subcorpus is not in Malyuk, so the long documents are fiction books
and Wikipedia articles.

| set | content | size |
|---|---|---|
| Part 1 evaluation | 60 fiction books + 40 prose Wikipedia articles (list/table pages filtered out), first 16,383 tokens of each | 100 docs, 1.64M tokens |
| Part 1 fine-tuning | two 16,383-token windows from each of 200 other books (disjoint from evaluation by document id, asserted in code) | 400 windows, 200 used |
| Part 2 train / val / test | 7,000 random documents from each of 4 Malyuk shards (UberText news, ukrainian-news, OSCAR, UberText Wikipedia), split by document, packed into 1,024-token sequences with BOS/EOS | 15.7M / 0.50M / 1.00M tokens |
| per-language routing | FLORES-200 devtest `ukr_Cyrl` and `eng_Latn` (mteb/flores mirror), 1,012 parallel sentences | 41,665 uk / 28,875 en tokens |

The same FLORES sentences take **1.44x more tokens in Ukrainian** (3.23 vs 4.57 characters per token),
so a "16k-token context" holds roughly 30% less Ukrainian content than English.

## Part 1: extending the context window 4x

### Implementation

`src/lcmoe/rope_scaling.py` computes the inverse-frequency table for each method and writes it into
the loaded model's rotary module (the module keeps `rope_type="default"`, so transformers' own scaling
never runs). Dynamic NTK replaces the rotary `forward` with one that recomputes the table from the
current maximum position. Every table is checked against `transformers.modeling_rope_utils` in
`tests/test_rope_scaling.py` (maximum absolute difference < 1e-5, three base/dim/length settings,
several factors):

| method | profile c_i = theta'_i / theta_i | reference used in the test |
|---|---|---|
| PI | 1/s | `linear` |
| NTK-aware | b' = b s^(d/(d-2)) = 500000 * 4^(128/126) = 2.04M, c_i = s^(-2i/(d-2)) | transformers has no static NTK; `dynamic` with factor 1 at length s L_train equals it exactly; plus c_0 = 1, c_{d/2-1} = 1/s |
| dynamic NTK | NTK with s = max(1, l / L_train) | `dynamic` (factor 1 is the YaRN-paper definition; the generalised HF factor is also covered) |
| YaRN | 1 for pairs with > 32 rotations in L_train, 1/s below 1 rotation, linear ramp in pair index between; attention factor 0.1 ln s + 1 = 1.139 | `yarn` (with and without `truncate`) |

The tests also patch a tiny random Mixtral and compare its logits on a 3x-longer-than-training input
with a model built by transformers with the corresponding `rope_parameters` (max |diff| < 1e-4).
Note: the YaRN paper writes the ramp as linear in the number of rotations r, while the reference code
(and transformers) ramps linearly in the pair index; the two differ inside the ramp, and the
implementation follows the code so it can be verified.

The loss never materialises `[16384, 128000]` logits: hidden states are projected and scored in
2,048-token chunks. Attention runs under `sdpa_kernel([FLASH_ATTENTION, EFFICIENT_ATTENTION])`, so a
silent fallback to the math kernel would fail instead of exhausting memory. The rotary table is
printed after every patch (`results/part1/*/results.json`, field `rotary`).

**Passkey** prompts follow Landmark Attention / RULER: an instruction, a repeated filler, the needle
"The pass key is 48213. Remember it. 48213 is the pass key." (Ukrainian: "Ключ доступу — 48213...") at
10/50/90% depth, and the question; 10 random keys per cell, 2 languages x 3 lengths x 3 depths. The
tokenizer splits digits individually, so greedy decoding outputs the key iff the argmax at each of the
6 answer positions equals the answer token under teacher forcing; we score that in one forward pass.
On 6 prompts the score agreed with real `generate()` output 6/6 (`generation_cross_check` in
`results/part1/training_free/results.json`).

### Results (100 held-out Ukrainian documents, 16,384 tokens each)

![loss vs position](results/figures/p1_loss_vs_position.png)

| method | NLL pos 1-4095 | NLL pos 4096-16383 | PPL within L_train | PPL beyond L_train | passkey uk 4k/8k/16k | passkey en 4k/8k/16k |
|---|---|---|---|---|---|---|
| no scaling | 2.251 | 6.726 | 9.50 | 833.82 | 100% / 0% / 0% | 100% / 0% / 0% |
| PI | 5.302 | 5.337 | 200.68 | 207.85 | 0% / 0% / 0% | 0% / 0% / 0% |
| NTK-aware | 2.270 | 4.348 | 9.68 | 77.33 | 100% / 100% / 0% | 100% / 100% / 0% |
| dynamic NTK (prefixes stitched) | 2.251 | 4.826 | 9.50 | 124.75 | 100% / 0% / 0% | 100% / 0% / 0% |
| **YaRN** | 2.300 | **2.337** | 9.98 | **10.35** | **100% / 100% / 90%** | **100% / 100% / 100%** |
| PI + LoRA fine-tuning | 2.685 | 2.601 | 14.67 | 13.48 | 3% / 3% / 0% | 0% / 0% / 0% |

![passkey](results/figures/p1_passkey.png)

Dynamic NTK on separate prefixes: mean NLL 2.251 on the 4k pass (identical to no scaling, as it must
be), 2.991 on the 8k pass and 3.829 on the 16k pass. The stitched curve takes positions up to 4k from the
4k pass, 4k-8k from the 8k pass and the rest from the 16k pass (the jump at 8,192 in the figure). Per-bin
values for every method are in `results/tables.md`; evaluating one method takes ~6 minutes (8 for
dynamic NTK) with a 6.9 GB peak.

**Fine-tuning** (`scripts/part1_finetune.py`): PI at s = 4, LoRA r = 16 / alpha = 32 on q, k, v, o plus
trainable RMSNorm weights (LongLoRA), 2,606,080 trainable parameters, AdamW with fp32 master weights,
lr 1e-4 (20 warm-up steps, cosine to 10%), 200 steps of one 16,384-token window = 3.28M tokens,
26 minutes, **8.75 GB peak under the 16 GB cap**. Training loss went from 5.90 to ~3.0
(`results/figures/p1_finetune_loss.png`).

### Analysis

**Why the cliff is exactly at 4,096.** With b = 500,000 and d = 128 the wavelength of pair i is
2 pi b^(2i/d); it exceeds 4,096 for i >= 32 (`results/figures/p1_frequency_profile.png`). Those 32
pairs never completed a rotation during training, so beyond 4,096 they produce phases the attention
weights have never seen, and every query attends with garbage for those dimensions: the loss jumps
from 2.27 to 4.46 in the first 1k tokens past the limit and plateaus around 6.4-7.8 nats.

**Why NTK only reaches ~8k and dynamic NTK breaks at ~6k.** NTK divides the frequency of pair i by
s^(2i/(d-2)), which is 1/s only for the last pair. The first unrotated pair, i* = 32 = d/4, is slowed
only by c = 4^(-64/126) = 0.495, so its phase leaves the trained range at L_train / c = 8.3k tokens:
the measured NTK curve starts rising in the 7-8k bin. For dynamic NTK on the 8k pass, s = 2 gives
c = 0.70 and a limit of 5.8k, matching the rise in the 5-6k bin of that pass. In general, for this
model NTK-aware scaling extends the usable context by about sqrt(s) rather than s, because the
critical pair sits at d/4 (for b = 10,000 and L = 4,096 it sits at i ~ 45 and the extension would be
~s^0.7). YaRN interpolates every pair with i >= 32 by exactly 1/s, so their maximal phase at 16k equals
the trained maximum, and leaves the 15 fastest pairs untouched: that is why its loss stays flat
(2.26-2.41 per bin) to 16k.

**Why PI breaks even inside the window.** PI also divides the fastest pairs by 4: the phase step
between neighbouring tokens in pair 0 drops from 1 rad to 0.25 rad, so local order (which these
high-frequency pairs encode) is blurred everywhere. For this 0.5B-active model that costs 3.05 nats
at every position, and retrieval fails even at 4k. LoRA fine-tuning recovers the language model
(NLL 2.60 beyond 4k, second best overall and better than its own in-window loss) but not exact
retrieval: the passkey log-probability improved from about -18 to -4...-7 (YaRN: -0.3...-1.4) without
the 6-token argmax coming out right.

**Which method to ship: YaRN.** It is training-free, costs only +0.049 nats inside the original window
(the attention temperature slightly sharpens short-range attention), keeps the loss flat to 16k and
retrieves the key in 90-100% of the 16k prompts in both languages. 200 steps of PI fine-tuning were
not enough to match it; with a fine-tuning budget, YaRN + fine-tuning would be the next experiment.

**Do perplexity and passkey agree?** For no scaling, NTK and YaRN, yes: both show where the usable
context ends. They disagree for the two PI variants. Fine-tuned PI ranks second by perplexity beyond
4k (13.5, far better than NTK's 77) but retrieves nothing, while NTK retrieves 100% at 8k. Plain PI has
a 4x lower beyond-window perplexity than no scaling (208 vs 834), but no scaling retrieves everything
at 4k and PI nothing. Averaged perplexity rewards a model that predicts typical next tokens from
local context; retrieval needs precise long-range attention, which is what PI damages.

### KV-cache memory

`2 x n_layers x n_kv_heads x head_dim x tokens x bytes = 2 x 24 x 2 x 128 x 2 = 24,576 bytes/token`.
Hidden size, FFN/expert width, number of experts and number of query heads do not enter (scripts/kv_cache.py
measures it with a YaRN-scaled prefill):

| tokens | predicted | cache tensors | allocated delta | same model with MHA (8 KV heads) |
|---|---|---|---|---|
| 4,096 | 96.0 MiB | 96.0 MiB | 104.4 MiB | 384 MiB |
| 8,192 | 192.0 MiB | 192.0 MiB | 192.2 MiB | 768 MiB |
| 16,384 | 384.0 MiB | 384.0 MiB | 384.2 MiB | 1,536 MiB |

The cache tensors match the formula exactly; the allocator delta adds 0.2 MiB at 8k and 16k and 8.4 MiB
at 4k (not investigated; most likely caching-allocator block rounding, which matters only for the
smallest allocation). GQA with 2 KV heads saves 4x
against MHA; 16k tokens of cache cost 384 MiB next to 5.2 GB of weights, so memory at 16k is dominated
by weights and transient activations, not by the cache.

## Part 2: load balancing in the mixture-of-experts router

### Model card

| field | value |
|---|---|
| routed / shared experts | 64 / 0 per layer, 24 MoE layers (every layer) |
| top-k | 8 |
| gating | softmax over all 64 logits (fp32), top-8 on the probabilities, the 8 selected weights renormalised to sum 1 |
| balancing in pretraining | config ships `router_aux_loss_coef = 0.01` (transformers' pooled Switch loss) and no jitter; the published card does not document more. The router log-partition of the released model is ~0.01 on our text (see below), which is what a router z-loss converges to, so a z-loss was probably also used |
| parameters | 2,611,528,704 total; 497,599,488 active per token (embeddings 131M tied, attention 62.9M, routers 1.57M, experts 2,416M of which 1/8 active) |

### Implementation

* `BalancedRouter` (`src/lcmoe/moe_router.py`) replaces each `MixtralTopKRouter`; with zero bias it
  produces bit-identical logits (test). It records logits, probabilities and the selected experts, so
  every metric uses the experts actually chosen.
* **Auxiliary loss** (Switch/GShard): per layer `N * sum_i f_i P_i` with f_i = share of routed token
  slots (sums to 1, so the loss is **1** at perfect balance) and P_i the mean probability; averaged over
  layers. transformers' built-in `load_balancing_loss_func` pools all layers together and normalises f
  to sum to k, so it equals **k = 8** at balance: its coefficient 0.01 corresponds to ~0.08 in the
  per-layer convention used here and in the papers. A test checks that our pooled variant reproduces
  transformers exactly and that, for one layer, transformers' value is k times ours.
* **Router z-loss**: mean over tokens of `logsumexp(logits)^2`, averaged over layers.
* **Auxiliary-loss-free balancing**: a float32 buffer `expert_bias` per layer, not in the optimizer;
  top-k is taken on `logits + bias`, the gate weights stay the softmax probabilities of the chosen
  experts (test: a +100 bias forces an expert into every top-k but leaves the gate weights unchanged).
  After every optimizer step `b_i += u * sign(mean load - load_i)` with u = 0.01 (logit units), loads
  counted over the whole 32k-token step.
* Before every run the script asserts the auxiliary loss is non-zero and moves the total loss when its
  coefficient moves (`sanity_check` in each `result.json`).
* **Continued pretraining** (`scripts/part2_train.py`): attention, routers and RMSNorm weights trainable
  (64.5M parameters; 63.0M for the frozen router), experts and embeddings frozen, as the assignment
  suggests for small GPUs ("4-bit experts for training the router and attention"); bf16 weights with
  fp32 AdamW master copies; lr 1e-4 (30 warm-up steps, cosine to 1e-5), betas (0.9, 0.95), clip 1.0;
  300 steps x 32 x 1,024 tokens = **9.83M tokens per run**; identical data order, budget and
  hyperparameters for every strategy within a seed; seeds 0 and 1 for the key comparison. 33-42 minutes
  per run (3,900-5,000 tokens/s), 20.3 GB peak without gradient checkpointing (16.0 GB with it, which
  would fit a T4).

### Base model analysis

Metrics on the 1M-token Ukrainian test set: per layer, load fractions f_i, **MaxVio = (max load -
mean load) / mean load**, normalised load entropy and the mean router log-partition.
The **noise floor** (a router choosing 8 of 64 experts uniformly at random on the same number of tokens)
is MaxVio 0.0061 +/- 0.0009 on the test set and 0.036 +/- 0.007 on a 32k-token training batch.

The base model is extremely unbalanced on Ukrainian: mean MaxVio **5.31** over layers, maximum 6.90.
For top-8 of 64 the largest possible MaxVio is 7.0, reached when one expert is in every token's top-8:
in layers 20-23 the two most used experts are each selected by 95-99% of Ukrainian tokens (11.9-12.4%
of all routed slots), and 22-37 of the 64 experts receive less than a quarter of the uniform share.
Imbalance is lowest in layers 6-7 (MaxVio 1.3-1.6) and in layers 11 and 15.

![per language](results/figures/p2_languages.png)

**Ukrainian vs English (FLORES, same sentences).** English is routed far more evenly: mean MaxVio
1.52 (max 2.56) against 5.58 (max 6.99) for Ukrainian. The Jensen-Shannon divergence between the two
load distributions is U-shaped over depth: 0.40 in layer 0, 0.02-0.11 in layers 5-17, rising to 0.54
in layer 23. Early layers see token identity (Cyrillic vs Latin subwords) and late layers prepare the
next Cyrillic token, so both ends are language-specific; middle layers are closer to language-agnostic.
The model has effectively grown "Ukrainian experts" that act as shared experts for Ukrainian text,
which a batch-level balancing loss on an English-dominated pretraining mix does not penalise.
Bits per byte favour Ukrainian (0.63 vs 0.94) only because Cyrillic takes 2 bytes per character in
UTF-8; per character it is 1.15 vs 0.94 bits.

### Results after continued pretraining

| strategy | seeds | test PPL | bits/byte | MaxVio mean / max over layers | load entropy | Jaccard vs base | router logsumexp |
|---|---|---|---|---|---|---|---|
| base model (no training) | - | 6.569 | 0.5498 | 5.31 / 6.90 | 0.893 | 1.000 | 0.013 |
| no balancing (control) | 2 | 5.620 +/- 0.001 | 0.5042 | 5.38 / 6.95 | 0.889 | 0.860 | 0.004 |
| aux loss 1e-3 | 1 | 5.620 | 0.5042 | 5.36 / 6.94 | 0.891 | 0.860 | 0.013 |
| aux loss 1e-2 | 2 | 5.627 +/- 0.001 | 0.5046 | 5.22 / 6.91 | 0.904 | 0.843 | 0.046 |
| aux loss 1e-2 + z-loss 1e-3 | 1 | 5.626 | 0.5045 | 5.22 / 6.91 | 0.903 | 0.843 | 0.045 |
| **aux-loss-free bias (u = 0.01)** | 2 | **11.957 +/- 0.005** | 0.7247 | **0.13 / 0.21** | **1.000** | 0.447 | 0.144 |
| frozen router (router lr 0) | 1 | 5.626 | 0.5045 | 5.37 / 6.94 | 0.890 | 0.880 | 0.004 |
| random router (noise floor) | - | - | - | 0.006 | - | - | - |

Seed-to-seed standard deviations of MaxVio are <= 0.01 and of perplexity <= 0.005 (`results/tables.md`).
Jaccard is the mean overlap of the top-8 sets of the base and trained model on the same 131,072 test tokens.

![heatmaps](results/figures/p2_load_heatmaps.png)
![per-layer MaxVio](results/figures/p2_maxvio_per_layer.png)
![training curves](results/figures/p2_training_curves.png)

### Analysis

**Which strategy balances best: the auxiliary-loss-free bias, by a factor of 40.** It brings mean
MaxVio from 5.3 to 0.13 (entropy 1.000); nothing else moves MaxVio by more than 0.16. Batch MaxVio falls
steadily for ~200 steps and then oscillates around 0.2-0.4, above the 0.036 batch noise floor: with a
sign rule the bias keeps stepping by u every step, a limit cycle of amplitude ~u around the balanced
point. The final biases range from -2.0 (experts pushed out for 200 steps) to +3.0 (experts that were
under-loaded at all 300 steps, 300 x 0.01).

**What it costs: test perplexity doubles (5.62 -> 11.96), worse than the untrained model (6.57).**
The validation curve shows the trade-off directly: until step ~50 the run improves almost like the others
(1.84 vs 1.81 nats); as MaxVio drops below ~2 around step 100 the loss climbs to 2.6 and stays near 2.5.
The imbalance of this model on Ukrainian is not a pathology to be removed: the always-selected
experts carry the Ukrainian-specific computation. Forcing a uniform load sends Ukrainian tokens to
experts specialised for other languages, and because experts are frozen in our budget they cannot
re-specialise to their new tokens. Routing drift confirms the scale of the change: only 45% top-8
overlap with the base model (19% in layer 23) against 84-88% for every other strategy. In pretraining
from scratch, as in DeepSeek-V3, experts co-adapt with the bias from the first step, which is the
setting the method was designed for; on a pretrained model it should use a much smaller u or a target
load that is not uniform.

**Auxiliary loss: a real but tiny effect in 300 steps.** Coefficient 1e-2 lowers mean MaxVio from 5.38
(control) to 5.22 and raises entropy from 0.889 to 0.904, ~15x the seed spread, at a cost of +0.12% in
perplexity (5.620 -> 5.627, ~7 seed standard deviations). 1e-3 is indistinguishable from no balancing.
The loss is a gradient on router logits that competes with the language-modeling gradient, and Adam
normalises the combined update, so with a coefficient this small the router barely turns; unlike the
bias controller it never overrides the LM objective, which is why its quality cost stays small.

**z-loss: no measurable effect.** The base model's router log-partition is already ~0.01, so
`1e-3 * lse^2` is about 1e-6 per token and contributes nothing; with or without it the log-partition
rose to ~0.045 under the aux loss and to 0.14 under the bias. A z-loss matters when logits grow large
enough to lose precision in bf16 softmax, which never happens here.

**Frozen router and no balancing are statistically the same model** (5.626 vs 5.620): almost all of the
14% perplexity gain over the base model comes from adapting attention and norms to the domain. Even
with frozen router weights, 12% of top-8 choices change (Jaccard 0.88), because the router's input
(the residual stream) changes. Without balancing the imbalance drifts slightly up (5.31 -> 5.38): the
self-reinforcing direction of routing collapse is visible, but slow at this budget.

## Part 3 (bonus): mixture of LoRA experts

### Setup

* **Task and data**: Ukrainian grammatical error correction from Spivavtor (`grammarly/spivavtor`,
  `task == "gec"`), an NLP Assignment 3 task: 26,929 training pairs (1,000 more held out for validation
  loss) and Spivavtor's 3,103 validation GEC pairs as the test set (the dataset has no test split).
  45% of the test sentences need no correction, so **copying the input** is a strong baseline.
* **Model**: Qwen2.5-1.5B-Instruct (28 layers, d 1536, SwiGLU FFN 8960, GQA 12/2 heads) in bf16, chat
  template, loss on the answer only. The NLP Assignment 3 PDF does not fix a GEC metric (it refers to the
  "classical generation metrics from Lab 2"), so we report BLEU and chrF++ (sacrebleu), **GLEU**
  (Napoles et al., the standard GEC metric, which penalises n-grams copied from the source that the
  reference changed) and exact match.
* **MixLoRA** (`src/lcmoe/mixlora.py`, ~200 lines, no MixLoRA/PEFT dependency): in every FFN, 8 experts,
  each a rank-16 LoRA on the frozen gate, up and down projections; a linear top-2 softmax router; plain
  rank-16 LoRA on q, k, v, o. The shared gate/up outputs are computed once per token, only the down
  projection runs per selected expert. Tests check that it equals the base model at initialisation,
  matches a token-by-token dense reference, counts exactly the parameters predicted by the formula,
  excludes padding from router statistics and passes gradients to the router. The router reuses the
  Part 2 interface, so the balancing variants are the **same code**: no balancing, Switch aux loss
  1e-2, and the sign-rule bias (u = 0.01). Trainable weights are saved with `trainable_state_dict`
  because routed adapters cannot be merged into the base weights.
* **Baselines** (`LoRALinear`, same code path): LoRA on all seven projections with r = 16, with r = 29
  (same **active** parameters per token as MixLoRA: 32.9M) and r = 102 (same **total** trainable
  parameters: 117.6M). Ranks are computed from the parameter formula in `build_model`.
* **Training** (identical for all six): 1 epoch, 32 examples per step (841 steps), AdamW with fp32 master
  weights, lr 2e-4 (50 warm-up steps, cosine to 10%), alpha = 2r, max length 256, seed 0, one RTX 3090.
  Greedy decoding for the test set.

### Results (3,103 test sentences)

| system | trainable | active / token | GLEU | BLEU | chrF++ | exact match | val loss | s / step | peak GB | MaxVio mean / max |
|---|---|---|---|---|---|---|---|---|---|---|
| copy the input | - | - | 69.70 | 83.34 | 92.14 | 44.5% | - | - | - | - |
| Qwen2.5-1.5B-Instruct zero-shot | 0 | 0 | 20.09 | 22.37 | 53.81 | 1.2% | 0.4040 | - | 3.9 | - |
| LoRA r = 16 | 18.5M | 18.5M | 76.91 | 83.78 | 91.95 | 45.9% | 0.1557 | 1.14 | 9.8 | - |
| LoRA r = 29 (active-matched) | 33.5M | 33.5M | 77.52 | 84.25 | 92.17 | 46.7% | 0.1510 | 1.16 | 10.0 | - |
| **LoRA r = 102 (parameter-matched)** | 117.7M | 117.7M | **78.70** | **85.17** | **92.64** | **48.0%** | **0.1456** | 1.22 | 11.3 | - |
| MixLoRA, no balancing | 117.6M | 32.9M | 77.36 | 84.25 | 92.16 | 47.1% | 0.1519 | 2.58 | 16.1 | 1.78 / 2.68 |
| MixLoRA, aux loss 1e-2 | 117.6M | 32.9M | 78.01 | 84.65 | 92.33 | 47.2% | 0.1508 | 2.54 | 16.2 | 0.20 / 0.51 |
| MixLoRA, aux-free bias | 117.6M | 32.9M | 77.80 | 84.50 | 92.27 | 47.4% | 0.1513 | 2.54 | 16.2 | 0.05 / 0.14 |

MaxVio for top-2 of 8 experts is at most 3.0; a random router on the same 375,833 test tokens gives
0.004. Paired bootstrap over test sentences (2,000 resamples, `scripts/part3_bootstrap.py`; it does not
capture training-seed variance, all runs use seed 0):

| comparison | GLEU difference | 95% CI |
|---|---|---|
| MixLoRA aux - LoRA r = 102 (parameter-matched) | -0.69 | [-1.10, -0.32] |
| MixLoRA aux - LoRA r = 29 (active-matched) | +0.49 | [+0.17, +0.82] |
| MixLoRA bias - LoRA r = 29 (active-matched) | +0.27 | [-0.07, +0.62] |
| MixLoRA aux - MixLoRA without balancing | +0.65 | [+0.32, +0.97] |
| MixLoRA bias - MixLoRA without balancing | +0.43 | [+0.10, +0.76] |
| LoRA r = 102 - LoRA r = 16 | +1.79 | [+1.39, +2.24] |

![MixLoRA balance](results/figures/p3_mixlora_balance.png)
![MixLoRA heatmaps](results/figures/p3_mixlora_heatmaps.png)

### Analysis

**Does the mixture beat a parameter-matched LoRA? No.** With the same 117.6M trainable parameters,
plain LoRA r = 102 is better on every metric (GLEU +0.69, significant), trains 2.1x faster per step
(1.22 vs 2.54 s), needs 30% less memory (11.3 vs 16.2 GB) and decodes 3x faster (131 vs 385 s for the
test set). MixLoRA's argument is compute per token: against LoRA r = 29, which has the same active
parameters, the balanced MixLoRA is better (+0.49 GLEU with the aux loss, significant; +0.27 with the
bias, not significant). In our implementation that compute advantage does not show in wall-clock time,
because the per-expert loop and the k extra down projections cost more than the saved LoRA FLOPs; a
fused grouped kernel would be needed to cash it in.

**What happens to the router without balancing: partial collapse.** Batch MaxVio rises during training
from 1.2 to 1.8 and stays there (the self-reinforcing loop: chosen experts get the gradient, improve,
get chosen more). On the test set the worst layer reaches MaxVio 2.68 of a possible 3.0, the most used
expert of a layer takes up to 46% of all routed slots (i.e. it is in ~92% of the tokens' top-2), and 57
of the 224 layer-expert slots receive less than a quarter of the uniform load: those adapters are
almost never trained or used. Both remedies remove the dead experts (MaxVio 0.20 with the aux loss,
0.05 with the bias) and **improve quality** (+0.65 and +0.43 GLEU, lower validation and test loss).

This is the opposite of the Part 2 result, for a reason that is visible in the setup: here the experts
are trained together with the router from identical initialisations, so balancing just spreads the
data over experts that can all specialise, whereas in Part 2 the experts were frozen and pretrained, and
balancing sent tokens to experts that could not adapt.

**Other observations.** Every fine-tuned system beats copying on GLEU (69.7 -> 76.9-78.7) but only
slightly on chrF++ (92.1 -> 92.6), because most of each sentence is copied anyway; GLEU is the metric
that separates the systems. The zero-shot instruct model rewrites instead of correcting (it changes
words, inserts Russian forms such as "комикса", and sometimes explains its edit), which is why it scores
far below copying.

## Pre-registered predictions vs measurements

| id | prediction | measured | verdict |
|---|---|---|---|
| P1.1 | no scaling: NLL beyond 4k >= 1 nat above NLL within | 6.726 vs 2.251 (+4.48) | correct |
| P1.2 | no scaling passkey >= 80% at 4k, <= 20% at 8k/16k | 100% / 0% / 0% | correct |
| P1.3 | PI costs 0.05-0.30 nat within 4k; no cliff | +3.05 nats; no cliff (5.30 vs 5.34) | wrong (10x larger cost) |
| P1.4 | NTK changes within-4k NLL <= 0.05 and beats PI beyond 4k | +0.019; 4.35 vs 5.34 | correct |
| P1.5 | dynamic NTK = no scaling on 4k prefix; best beyond 4k except YaRN | 2.251 = 2.251; but 4.83, worse than static NTK (4.35) | half |
| P1.6 | YaRN within-4k change <= 0.05; best static beyond 4k | +0.049; 2.34 best | correct |
| P1.7 | passkey 16k: YaRN, dynamic >= 50%; PI, NTK 20-70%; none <= 20% | YaRN 90-100%, dynamic 0%, PI 0%, NTK 0%, none 0% | half (2 of 5 groups) |
| P1.8 | PI + FT: NLL beyond -0.1 nat vs PI; passkey >= 60% at 16k | -2.74 nats; 0% | half |
| P1.9 | perplexity and passkey disagree for some method | PI + FT: 2nd-best perplexity, ~0% retrieval | correct |
| P1.10 | KV cache 24,576 B/token, 96/192/384 MiB, measured within 5% | tensors exact; allocation +0.1% at 8k/16k, +8.7% at 4k | mostly correct |
| P2.1 | noise floor ~0.01 (test), 0.05-0.08 (batch) | 0.006, 0.036 | half (batch value lower) |
| P2.2 | base MaxVio mean 0.5-2.0, a layer above 2.0 | mean 5.31 | wrong (far more imbalanced) |
| P2.3 | uk/en divergence largest in first 3 layers | U-shape, largest in layer 23 (0.54), layer 0 third | wrong |
| P2.4 | no balancing: >= 5% better PPL, MaxVio up | -14.4%, 5.31 -> 5.38 | correct |
| P2.5 | aux 1e-3 within 10% of no balancing | 5.36 vs 5.38 | correct |
| P2.6 | aux 1e-2: MaxVio -20% vs base, PPL cost <= 1% | -1.7%; +0.12% | half |
| P2.7 | aux-free: lowest MaxVio, PPL within 0.5% of control | 0.13 (lowest); +113% | half |
| P2.8 | z-loss lowers logsumexp >= 10%, else like aux 1e-2 | -2%; MaxVio and PPL equal | half |
| P2.9 | frozen router: Jaccard >= 0.9, smaller PPL gain | 0.880; 5.626 vs 5.620 | half |
| P2.10 | PPL differences between strategies < 1% and ~ seed spread | true except aux-free (+113%) | wrong |

8 correct, 8 half, 4 wrong out of 20 (P1.10 counted as correct). The systematic errors: I underestimated how much the high-frequency
rotary pairs matter (PI), assumed the pretrained router was roughly balanced on Ukrainian, and
assumed balance would be nearly free.

## Failure cases, negative results and limitations

* **PI without fine-tuning is unusable** on this model (perplexity 200 inside the original window), and
  200 steps of PI fine-tuning restore perplexity but not retrieval.
* **Dynamic NTK on prefixes is worse than static NTK** beyond 4k: s = l / L_train under-extends at every
  length (the sqrt(s) argument above); it is only free inside the training window.
* **The auxiliary-loss-free bias reached its goal and broke the model**; aux loss and z-loss had
  almost no effect. Differences between the gradient-based strategies are real (larger than the seed
  spread) but tiny.
* Experts and embeddings were frozen in Part 2, so the results describe re-routing a pretrained MoE, not
  pretraining one; this is the main reason the bias cost so much. The perplexity gains are mostly
  domain adaptation of attention.
* Part 3 runs use a single training seed; its bootstrap intervals cover test-set sampling only.
* One model, one scale factor (s = 4), 100 evaluation documents, 10 keys per passkey cell (a 90% cell
  has a binomial standard error of ~10 points), 300 training steps; Part 1 numbers are single runs.
* Hardware differs from the assignment's T4: an RTX 3090 with bf16; the Part 1 fine-tuning respected a
  16 GB cap (8.75 GB peak); Part 2 used 20.3 GB without gradient checkpointing (16.0 GB with it).

## Compute

| step | GPU time |
|---|---|
| Part 1, five training-free methods (loss + passkey) | 33 min |
| KV-cache measurement | 0.3 min |
| Part 1 fine-tuning (200 x 16k tokens) | 26 min |
| Part 1 evaluation of the fine-tuned model | 6 min |
| Part 2 base analysis (test set, FLORES, noise floor) | 3 min |
| Part 2, 9 continued-pretraining runs incl. test evaluation | 6 h 10 min (33-42 min of training each) |
| setup, smoke tests and timing runs | ~55 min |
| **Parts 1-2 pod time** | **8.2 h on one RTX 3090, $1.87** |
| Part 3: zero-shot + 3 LoRA + 3 MixLoRA runs (17-18 / 38 min of training each) and test decoding | 3 h 29 min |
| Part 3 setup and timing run | ~17 min |
| **Part 3 pod time** | **3.8 h on one RTX 3090, $0.88** |

## Reproducing

```bash
uv sync --frozen                                   # torch 2.14.1+cu126, transformers 5.20.1 (pinned in uv.lock)
uv run pytest                                      # 90 tests: RoPE equivalence, router, metrics, MixLoRA
uv run python scripts/prepare_data.py              # needs data/raw/* (see "Data")
bash remote/run_all.sh                             # every Part 1-2 GPU experiment, in order
bash remote/run_part3.sh                           # Part 3 (needs data/raw/spivavtor_*.parquet)
uv run python scripts/make_tables.py && uv run python scripts/make_figures.py
```

All defaults (model, lengths, budgets, learning rates, seeds, strategy coefficients) live in
[`config.yaml`](config.yaml); every script takes `--set key=value` overrides. The RunPod tooling used
for the runs is in `remote/` (`runpod_ctl.py` creates/stops the pod, `pod.sh` syncs code and results,
`setup.sh` installs the locked environment on the pod).

### Repository layout

| path | content |
|---|---|
| `src/lcmoe/rope_scaling.py` | PI, NTK-aware, dynamic NTK and YaRN on the inverse-frequency table; patches a loaded model |
| `src/lcmoe/longctx_eval.py` | position-binned teacher-forced loss, passkey prompts and scoring |
| `src/lcmoe/modeling.py` | model loading, chunked cross-entropy (no `[T, vocab]` logits), memory-efficient SDPA guard |
| `src/lcmoe/moe_router.py` | instrumented router, Switch aux loss, z-loss, aux-loss-free bias update |
| `src/lcmoe/moe_metrics.py` | MaxVio, load entropy, random-router noise floor, top-k Jaccard, accumulators |
| `src/lcmoe/data.py` | long-document selection, document-level splits, packing, FLORES |
| `src/lcmoe/train_utils.py` | AdamW with fp32 master weights, cosine schedule, JSONL logging |
| `scripts/part1_eval.py`, `part1_finetune.py`, `kv_cache.py` | Part 1 experiments |
| `scripts/part2_base.py`, `part2_train.py` | Part 2 experiments |
| `src/lcmoe/mixlora.py`, `src/lcmoe/gec.py` | Part 3: LoRA / MixLoRA modules, Spivavtor data, GLEU |
| `scripts/part3_train.py`, `part3_bootstrap.py` | Part 3 experiments and significance |
| `tests/` | equivalence tests against transformers and unit tests of the balancing code |
