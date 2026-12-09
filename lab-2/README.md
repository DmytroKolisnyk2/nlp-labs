# AI500 Assignment 2: Selective State Spaces and Mamba-2 Chat Models

Part 1 turns a pretrained **mamba-130m** (`state-spaces/mamba-130m-hf`) back into a time-invariant
S4-style model piece by piece (variants V1-V4 of the selection of Δ and B), measures the zero-shot damage
and gives every variant the same 30M-token recovery training. Part 2 fine-tunes
**Granite-4.0-H-1B-Base** (`ibm-granite/granite-4.0-h-1b-base`, 36 Mamba-2 + 4 attention layers) for chat
with LoRA on two sets of target modules and compares it with the base model and the official instruct
model on IFEval and a pairwise LLM judge.

Every number below is produced by the scripts in this repository and stored under `results/`;
`results/tables.md` and `results/figures/` are regenerated with `scripts/make_tables.py` and
`scripts/make_figures.py`, and [`results.ipynb`](results.ipynb) rebuilds every table and figure from the same
files (CPU only, a few seconds). The zero-shot ordering in [`PREDICTIONS.md`](PREDICTIONS.md) was committed
before any variant was evaluated and is scored below.

## Setup

| | |
|---|---|
| Part 1 model | mamba-130m: 129,135,360 parameters, 24 Mamba-1 layers, d_model 768, d_inner 1,536, N = 16, Δ rank 48, GPT-NeoX tokenizer, weights in fp32 |
| Part 2 model | Granite-4.0-H-1B-Base: 1,461,538,368 parameters, 40 layers (36 Mamba-2 with 48 heads of size 64 and state 128, 4 attention layers without positional encoding), a shared MLP in every layer, hidden size 1,536, tied embeddings; frozen base in fp16 |
| why Granite | the default model of the assignment; base and official instruct versions share one tokenizer and its role tokens, so the instruct model is a direct reference; it has MLP and attention projections, so configurations a and b differ; Apache-2.0; 1.5B parameters fit LoRA training in 16 GB |
| hardware | one GPU per run, recorded in every result file: NVIDIA L4 24 GB and A100-SXM4 40 GB (Google Colab Pro), RTX 4090 24 GB (Runpod); the GPU test suite also passed on a T4 (sm_75). No training run used more than 16 GB: the SFT runs are capped at 16 GB with `torch.cuda.set_per_process_memory_fraction` (see Compute) |
| software | Python 3.12, torch 2.10.0+cu128, transformers 5.27.0, peft 0.22, mamba-ssm 2.3.2.post1 and causal-conv1d 1.7.0 (prebuilt wheels, route B), Triton 3.6.0, lm-eval (IFEval checker); all pinned in `uv.lock` |
| precision | fp32 master weights (Part 1) or fp32 LoRA weights on a frozen fp16 base (Part 2), fp16 autocast and a GradScaler, as on a T4; no bf16 anywhere |
| seeds | `config.yaml`: data seed 0 everywhere; recovery seeds 0 and 1 for all four variants (seed 1 was required for the two closest); SFT batch-order seed 0; AlpacaEval sample seed 0 |

Install and run:

```bash
uv sync --frozen
```

```bash
uv run pytest tests -q
```

The Colab jobs that produced the results are the shell files in `remote/jobs/` (run in name order by
`remote/runner.py`; `remote/setup_colab.sh` installs the environment).

## Data

| set | source | size |
|---|---|---|
| Part 1 English evaluation | Pile uncopyrighted `test.jsonl.zst`, documents sampled with seed 0, each cut to its first 2,048 tokens | 2,919 docs, 2,000,869 tokens |
| Part 1 Ukrainian evaluation | Kobza `000_ukr_corpus_00000.parquet` (fineweb-2, HPLT, CulturaX, ukrainian-news, UberText 2.0 documents), seed 0, cut to 2,048 tokens | 1,962 docs, 2,000,117 tokens |
| Part 1 recovery curve | Pile `val.jsonl.zst`, packed into 2,048-token sequences | 98 seqs, 200,704 tokens |
| Part 1 calibration | Pile `train/00.jsonl.zst`, first documents, packed | 489 seqs, 1,001,472 tokens |
| Part 1 recovery training | the documents of the same train file after the calibration documents (disjoint from calibration and from the val/test files), packed with EOS between documents | 14,720 seqs, 30,146,560 tokens |
| Part 2 training pool | smol-smoltalk `train`: 40,000 conversations in a seeded order, those of at most 2,048 tokens kept | 12,000 convs, 9.44M tokens (787 per conversation) |
| Part 2 everyday | everyday-conversations `train_sft`, all | 2,260 convs, 477,150 tokens |
| Part 2 validation | 300 conversations of smol-smoltalk `test` + all 119 of everyday-conversations `test_sft` | 419 convs, 199,463 assistant tokens |
| IFEval | google/IFEval | 541 prompts |
| judge prompts | tatsu-lab/alpaca_eval, 100 of 805 instructions sampled with seed 0 | 100 prompts |

Every document is cut to at most 2,048 tokens instead of keeping only documents that reach that length.
Bits per byte is the total negative log2-likelihood of the predicted tokens divided by the UTF-8 byte
count of exactly those tokens (`token_byte_lengths` maps every GPT-NeoX token to its byte length and is
tested on 2,000 documents, `tests/test_selection.py::test_token_byte_lengths_are_exact`). The everyday
conversations are shorter with the Granite template than the assignment's estimate (477k instead of about
1.3M tokens).

## Part 1: from S6 back to S4

### Implementation (`src/selssm/selection.py`)

`convert_mixer` replaces each `MambaMixer` with a `SelectionVariantMixer` that takes over its weights.

| variant | Δ | B | C | `x_proj` rows passed to the kernel | static parameters |
|---|---|---|---|---|---|
| V1 (S4) | static | static | static | Δ rows only (48) | β = `dt_proj.bias`; B, C (1536, 16) fp32 |
| V2 | selective | static | static | Δ rows (48) | B, C (1536, 16) |
| V3 | static | selective | static | Δ + B rows (64) | β; C (1536, 16) |
| V4 (S6) | selective | selective | selective | all 80 | none (the stock layer) |

* **Static Δ** = softplus(β): `dt_proj.weight` is set to zero and frozen, `dt_proj.bias` stays trainable.
  The Δ rows of `x_proj` remain in the call (their product with a zero matrix is zero), so the gradient
  buffer of `x_proj` has no unwritten rows.
* **Static B and C**: the static rows are removed from `x_proj`, so the fused kernel only sees the live rows
  and allocates no gradient for rows it never writes. The static matrices are fp32 `(d, N)` parameters
  passed to the kernel directly. `tests/test_selection.py::test_backward_is_finite_and_repeatable` runs
  two identical backward passes on one batch and checks that the `conv1d` gradients are finite and agree.
* **Both branches** of the mixer are overridden: the fused `mamba_inner_fn` in training mode and
  `causal_conv1d_fn` + `selective_scan_fn` in evaluation mode (with `use_cache=False`). Without CUDA the
  same branch falls back to a PyTorch scan that accepts `(d, N)` matrices.
* **Calibration** (`calibrate`): a forward hook on `x_proj` in eval mode over the 1M calibration tokens,
  padding excluded. β is the per-channel mean of the pre-softplus step `h[..., :r] @ W_up.T + b`; B and C
  are the token means of B_k and C_k, copied to every channel. The stock model is calibrated once and the
  saved means (`results/part1/calibration.pt`) are used for V1-V3.

Tests (`tests/test_selection.py`, all pass on CPU and on the L4: `results/logs/010_gpu_tests_L4.log`):

| check | result |
|---|---|
| V4 reproduces the stock logits, fp32, eval mode | max abs diff < 1e-3 (CPU and GPU) |
| V1-V3 static quantities unchanged when the input changes | Δ, B or C traced inside the layer are identical for two different inputs |
| train-mode and eval-mode logits agree, every variant, no padding | max abs diff / max abs logit < 1e-4 (fused kernel in train mode vs selective scan in eval mode, 24 calls of each counted) |
| a static SSM is a convolution | with constant Δ, B, C the scan equals a causal convolution with kernel K_l = Σ_n C Ā^l B̄ (float64 reference) |
| fused kernel with static B, C matches the PyTorch reference | `selective_scan_fn` vs `selective_scan_torch` |
| calibration means equal a manual computation and ignore padding | yes |

### Kernel path

| run | evidence |
|---|---|
| recovery training | call counters on the installed kernels in the first optimizer step (24 layers x 4 micro-batches = 96): `mamba_inner_fn` 96, `selective_scan_cuda.fwd` 96 and `.bwd` 96, `causal_conv1d_cuda.fwd` 192 (forward + recomputation) and `.bwd` 96; the PyTorch fallback counter is 0 and is disabled for training on CUDA |
| evaluation | `causal_conv1d_cuda.fwd` and `selective_scan_cuda.fwd` once per layer and batch (792 calls on the English sample), the fused training kernel never called |
| time per step | 2.28 s per 32,768-token step on the L4 (V4) |

### Zero-shot (no training)

Calibrated static quantities, no training; both samples of 2M tokens, every document cut to 2,048 tokens.

| variant | PPL en | bpb en | bpb uk | reference |
|---|---|---|---|---|
| V4 (S6, the stock model) | 10.17 | 0.8149 | 1.0472 | published 10.56 (full Pile, validation split); Table 7: 8.71 |
| V2 (selective Δ) | 46.85 | 1.3516 | 2.1043 | Table 7 "selective Δ only": 9.81 |
| V3 (selective B) | 234.98 | 1.9182 | 3.3329 | Table 7 "selective B only": 10.15 |
| V1 (S4, static Δ, B, C) | 362.18 | 2.0702 | 3.9391 | Table 7 "none selective": 10.93 |

The Table 7 models are 350M models trained from scratch for each setting, so only the ordering is comparable.
Our V4 perplexity (10.17) is below the published 10.56 because the sample differs: the uncopyrighted Pile
test file instead of the full Pile validation split, and documents cut to 2,048 tokens. Ukrainian is compared in bits per byte only (the GPT-NeoX
tokenizer needs many more tokens per Ukrainian word).

Pre-registered ordering (`PREDICTIONS.md`): **V4 < V2 < V3 < V1**. Measured: **V4 < V2 < V3 < V1**, the
same order on English perplexity and on Ukrainian bits per byte. Mamba Table 7 (350M models trained from
scratch) has the same order for these four rows (8.71 < 9.81 < 10.15 < 10.93), but the gaps are of a
different kind: removing selection from a model trained with it costs a factor of 4.6 (V2) to 36 (V1) in
perplexity, while the from-scratch models differ by at most 26%.

![calibration ratios](results/figures/part1_calibration_ratios.png)

The calibration ratio ||mean B_k|| / mean ||B_k|| is between 0.7 and 0.98 in most layers, so the mean
keeps most of B. The exception is **layer 17, where B keeps only 6%**: its static B starts close to zero
and the SSM path of that layer is almost switched off in V1 and V2. C is averaged out more evenly (median
0.74, minimum 0.30).

### Recovery training

All variants: the same packed train sequences in the same order (seed 0), 920 optimizer steps of 16 x 2,048
tokens (30,146,560 tokens), AdamW lr 3e-4 with 50 warm-up steps and cosine decay to 3e-5, betas
(0.9, 0.95), weight decay 0.1 on matrices only (not on biases, norms, `A_log`, `D` and the static B, C),
gradient clipping 1.0, fp16 autocast with a GradScaler. All parameters are trained except the zero
`dt_proj.weight` of a static Δ: 129,135,360 trainable parameters in V4 and V2, 127,365,888 in V3 and V1
(1,769,472 frozen). Every variant has the same total of 129,135,360, because a static B or C of shape
(1536, 16) per layer replaces exactly the 16 rows of `x_proj` it removes. The recovery curve is the loss on the fixed 200k-token sample of
`val.jsonl.zst`, every 46 steps.

Seed 0 (seed 1 below). PPL and bpb on the same two 2M-token samples as the zero-shot table; val loss is
the recovery-curve sample.

| variant | PPL en zero-shot → after | bpb en zero-shot → after | bpb uk zero-shot → after | val loss step 0 → 920 | Table 7 | GPU, s/step |
|---|---|---|---|---|---|---|
| V4 (S6, control) | 10.17 → **10.70** | 0.815 → 0.833 | 1.047 → 1.121 | 2.105 → 2.150 | 8.71 | L4, 2.28 |
| V2 (selective Δ) | 46.85 → **14.97** | 1.352 → 0.951 | 2.104 → 1.440 | 3.817 → 2.571 | 9.81 | L4, 2.02 |
| V3 (selective B) | 234.98 → **23.15** | 1.918 → 1.104 | 3.333 → 1.895 | 5.569 → 3.121 | 10.15 | A100, 0.63 |
| V1 (S4) | 362.18 → **30.70** | 2.070 → 1.203 | 3.939 → 2.136 | 5.970 → 3.437 | 10.93 | RTX 4090, 0.57 |

Every run read the same 30,146,560 tokens in the same order; the runs differ only in the GPU, which
changes the step time and nothing else (peak memory 11.5 GB on all four, 0 to 2 skipped fp16 steps).

**Second seed.** The seed sets the permutation of the training sequences (`--seed`), so seed 1 trains on
the same 30M tokens in a different order. All four variants were rerun, not only the closest pair in
English perplexity after recovery (V4 and V2, 4.27 apart); all seed-1 runs used the RTX 4090.

| variant | PPL en, seed 0 / 1 | bpb en, seed 0 / 1 | bpb uk, seed 0 / 1 | val loss at step 920, seed 0 / 1 |
|---|---|---|---|---|
| V4 (control) | 10.70 / 10.69 | 0.8327 / 0.8324 | 1.1212 / 1.1130 | 2.150 / 2.151 |
| V2 | 14.97 / 14.98 | 0.9507 / 0.9510 | 1.4399 / 1.4219 | 2.571 / 2.570 |
| V3 | 23.15 / 23.16 | 1.1039 / 1.1041 | 1.8948 / 1.8458 | 3.121 / 3.114 |
| V1 | 30.70 / 30.67 | 1.2032 / 1.2027 | 2.1357 / 2.0651 | 3.437 / 3.427 |

![recovery curves](results/figures/part1_recovery_curves.png)

![zero-shot vs recovered](results/figures/part1_zeroshot_vs_recovered.png)

### Write-up

**Δ or B?** This checkpoint depends much more on selective Δ than on selective B. With only Δ selective
(V2) the zero-shot perplexity is 46.85; with only B selective (V3) it is 234.98, not far from the fully
static V1 (362.18). After recovery the order stays: V2 14.97, V3 23.15, V1 30.70, against 10.70 for the
control V4. Relative to the control, removing selection costs +40% perplexity when Δ stays selective,
+116% when only B does and +187% when nothing does. A selective Δ sets both how fast the state forgets
(Ā = exp(ΔA)) and how strongly the current token is written (B̄ ≈ ΔB), so it can reset the state or skip
a token; a selective B only chooses the direction of the write while the decay stays fixed, which is
still a time-invariant filter for everything already in the state.

**Does the ranking match Table 7?** Yes, at zero-shot and after recovery: V4 < V2 < V3 < V1 on English
perplexity, English bpb and Ukrainian bpb, as in Table 7 (8.71 < 9.81 < 10.15 < 10.93). The size of the
gaps does not match: the Table 7 models differ by at most 26%, ours by a factor of 1.4 to 2.9 after
recovery. It could have gone differently for several reasons, and these are why the values are not
comparable:

- Table 7 trains every setting from scratch, so the rest of the network is learned for the mechanism it
  has. Here every other weight (in_proj, conv1d, x_proj, out_proj) was learned for input-dependent Δ, B
  and C, and replacing them with their means breaks features that relied on them. The question is how
  much this checkpoint depends on selection, not which architecture is better.
- 30M tokens is 0.01% of the 300B tokens mamba-130m was pretrained on. The curves are still going down
  at step 920 (V1 3.534 → 3.437 over the last 368 steps, V3 3.198 → 3.121), so longer training would
  narrow the gaps further and could swap close neighbours.
- The static quantities are calibrated means. Where the mean is a poor summary the static model starts
  further behind: in layer 17 the mean keeps 6% of B, so that layer's SSM path is nearly switched off
  in V1 and V2. Recovery barely moves the static quantities (median relative change 0.8% to 2.4%), except
  in exactly this layer (V2: B 17%, C 10%); the network repairs itself through the other weights.
- Table 7 uses 350M models and the full Pile; we use 130M and the uncopyrighted subset.

**The control got worse.** V4 trained on the same tokens goes from 10.17 to 10.70 (English) and from
1.047 to 1.121 bpb (Ukrainian); its validation loss rises from 2.105 to 2.178 at step 368 and comes back only to 2.150 as the learning
rate decays. The likely causes are a peak learning rate of 3e-4, which is large for a model at the end of
a decayed pretraining schedule, and the different mix of sources in the uncopyrighted subset. This is why the variants are
compared with V4 after recovery (10.70), not with the stock model: the recipe alone costs about 5%.

**Ukrainian.** The Pile is mostly English, yet recovery on English text also repairs Ukrainian: V1 goes
from 3.94 to 2.14 bpb. The repair is less complete than in English: after recovery the bpb ratio to V4 is
1.28 / 1.69 / 1.91 (V2 / V3 / V1) in Ukrainian against 1.14 / 1.33 / 1.44 in English. The order of the
variants is the same in both languages.

**Two seeds.** On English the second seed changes perplexity by at most 0.03 and bits per byte by at most
0.0005, while neighbouring variants are at least 4.27 perplexity apart, so the ranking and the gaps above
are not an accident of the data order. Ukrainian moves more (bpb lower with seed 1 by 0.008, 0.018, 0.049
and 0.071 for V4, V2, V3 and V1): the Ukrainian sample is outside the training distribution, and how
much of it the recovery repairs depends on the order of the English sequences, most of all for the
variants that are furthest from the stock model. The order V4 < V2 < V3 < V1 holds on all three metrics
for both seeds.

## Part 2: chat fine-tuning of Granite-4.0-H-1B-Base

### Chat template and loss mask (`src/selssm/chat.py`)

The base tokenizer has the role tokens of the instruct model but no chat template, so
`configs/granite_chat_template.jinja` (copied from `ibm-granite/granite-4.0-h-1b`) is attached to it, and
this tokenizer is used for training and for every evaluated model, including the official instruct model.

* **System turns.** The template inserts the default system message ("You are a helpful assistant. Please
  ensure responses are professional, accurate, and safe.") into every conversation without a system turn.
  This is kept everywhere, in training and in evaluation, so that the SFT models and the instruct model see
  the same prompt format. 1,791 of the 12,000 smol-smoltalk pool conversations have their own system turn,
  which replaces the default one, as the template does.
  System and user tokens are never labelled.
* **Loss mask.** Labels cover the assistant content and its `<|end_of_text|>` token; the assistant header
  and the newline after `<|end_of_text|>` are excluded. `encode` builds the ids turn by turn and
  `check_encoding` asserts that they equal `apply_chat_template` on the whole conversation. The decoded
  mask of one example is in [`results/part2/label_mask_example.txt`](results/part2/label_mask_example.txt)
  (208 tokens, 101 labelled).
* **Padding.** Right padding in training (the fused kernel gets no mask and the convolution has a bias, so
  left padding would put a non-zero state in front of the first token); left padding in batched
  generation. `tests/test_chat.py` checks that right padding does not change the loss of a sequence and that
  left-padded batched generation equals one-by-one generation.
* **Batches.** Token-budget batches (at most 4,096 padded tokens) with length bucketing and a fixed seed,
  so both configurations see the same batches in the same order; no packing.

### LoRA SFT (`scripts/part2_sft.py`)

| | configuration a | configuration b |
|---|---|---|
| target modules | `mamba.in_proj` (36 layers) | `mamba.in_proj`, `shared_mlp.input_linear`, `shared_mlp.output_linear`, `self_attn.{q,k,v,o}_proj` |
| trainable parameters | 4,598,784 (0.314%) | 15,084,544 (1.02%) |

Shared settings: rank 16, alpha 32, dropout 0.05, LoRA weights in fp32 on the frozen fp16 base, AdamW lr
2e-4 (3% warm-up, cosine to 2e-5), betas (0.9, 0.999), no weight decay, gradient clipping 1.0, fp16
autocast and a GradScaler, gradient norm logged every step, 8 micro-batches of at most 4,096 padded tokens
per optimizer step. No adapter on `out_proj` (`add_lora` asserts it). After the first optimizer steps the
script checks that every `lora_A` and `lora_B` matrix has a non-zero gradient (`lora_B` starts at zero, so
`lora_A` only gets a gradient from the second step on) and stops if any is still zero after 20 steps.

**Budget and timing run.** A 20-step timing run per configuration (`results/part2/timing_a`, `timing_b`,
A100-40GB) measured 9,071 tokens/s (padding not counted) for a under the 16 GB cap and 6,006 for b without
the cap. At these rates the whole pool of 12,000 smol-smoltalk conversations plus the 2,260 everyday
conversations (9,920,909 tokens, 2,819 micro-batches, **353 optimizer steps**, 11 warm-up) takes about 18
and 28 minutes, so the training set is the whole pool, not a smaller prefix. Both configurations see the
same 2,819 micro-batches in the same order, with the same seed, rank and number of steps.

**16 GB cap.** Every SFT run calls `torch.cuda.set_per_process_memory_fraction` so that no run uses more
memory than a T4 has, whatever the GPU. Configuration b does not fit at 4,096-token micro-batches: it
peaks at 17.9 GB without the cap and runs out of memory with it
([`results/logs/0316_sft_timing_cap16.log`](results/logs/0316_sft_timing_cap16.log)). For b each
micro-batch is therefore run in parts of at most 2,048 padded tokens (`split_batch`, conversations
grouped by length) before the optimizer step. The loss of a step is divided by the number of labelled
tokens of the whole step, so the gradient is the same as for the unsplit micro-batch
(`tests/test_chat.py::test_split_micro_batch_gives_the_same_gradient`); only the time per step changes.
Peak training memory: a 15.21 GB, b 10.58 GB.

**Kernel path.** Python call counters do not see the Mamba-2 kernels of transformers (they are wrapped as
hub-kernel functions at import time), so the evidence is the list of CUDA kernels that the profiler records
for one training micro-batch (`kernels_one_microbatch.json` of each run, the second micro-batch of step 0, and
`results/part2/diag_mamba2_path.json`): the Triton kernels of the fused
`mamba_split_conv1d_scan_combined` path, one per Mamba-2 layer: `_layer_norm_fwd_1pass_kernel` (the gated
RMSNorm inside the fused function; the unfused path uses a PyTorch norm) 36,
`_chunk_scan_chunk_state_bwd_dx_kernel` 36, `_chunk_state_fwd_kernel` 72 (forward + recomputation in the
backward pass), and `causal_conv1d_channellast_fwd` 72 / `_bwd` 36. Evaluation runs the unfused kernels
(`causal_conv1d_fn` + `mamba_chunk_scan_combined`, 36 each). The first micro-batch is not used for this
count: Triton's autotuner launches every candidate configuration several times there.

### Evaluation

The same tokenizer and template, greedy decoding, the fp16 weights and batched generation (64 sequences,
left padding) for every model; at most 1,280 new tokens for IFEval and 512 for judge answers and
transcripts. IFEval is scored with the checker of lm-evaluation-harness
(`lm_eval.tasks.ifeval.utils.process_results`), applied to our own generations
(`scripts/part2_score_ifeval.py`). Batched generation was measured first on 64 IFEval prompts: 107 new
tokens/s at batch 16 and 265 at batch 64 (`results/part2/gen_timing_b*`).

| model | val loss (assistant tokens) | IFEval prompt strict | IFEval inst strict | stops before limit | trainable params | judge W/T/L vs base | judge W/T/L vs instruct | s/step | peak train GB |
|---|---|---|---|---|---|---|---|---|---|
| Granite-4.0-H-1B-Base | 1.1261 | 0.118 | 0.209 | 0.536 | n/a | n/a | n/a | n/a | n/a |
| SFT a (in_proj) | 0.8113 | 0.457 | 0.583 | 0.813 | 4,598,784 | 95 / 5 / 0 | 25 / 21 / 54 | 3.13 (A100) | 15.2 |
| SFT b (in_proj + MLP + attention) | **0.7955** | 0.477 | 0.592 | 0.850 | 15,084,544 | 96 / 4 / 0 | 23 / 26 / 51 | 7.03 (RTX 4090, split micro-batches) | 10.6 |
| Granite-4.0-H-1B (official instruct) | 0.9524 | **0.739** | **0.813** | **0.922** | n/a | n/a | n/a | n/a | n/a |

"Stops before limit" is the share of the 541 IFEval answers that end with `<|end_of_text|>` within 1,280
new tokens. Loose IFEval accuracy (prompt / instruction): base 0.146 / 0.234, a 0.492 / 0.614,
b 0.505 / 0.620, instruct 0.765 / 0.832. The time per step is from different GPUs (see the SFT setup);
on the same A100 without the cap the timing runs give a 3.12 s and b 3.81 s per step. Per-prompt results
are in `results/part2/eval/<model>/ifeval_per_prompt.jsonl`.

Judge: `gpt-4.1-mini-2025-04-14`, temperature 0, at most 512 output tokens, 800 calls (2 SFT models x 2
opponents x 100 prompts x 2 orders), 638,588 input and 145,354 output tokens, **$0.49** at the list price
($0.40 / $1.60 per million tokens). Every call with its verdict and explanation is in
`results/part2/judge/calls.jsonl`, the counts in `results/part2/judge/summary.json`. Position bias is small:
the first answer is preferred in 99 to 100 of 200 calls against the base model and in 110 to 112 of 200
against the instruct model.

The judge prompt is the pairwise prompt of MT-Bench (Zheng et al., 2023), unchanged, in
`scripts/part2_judge.py`. Each answer is cut at its first `<|end_of_text|>`. Every pair is judged twice
with the answers swapped; a model wins a prompt only if the judge prefers it in both orders, loses only if
the opponent is preferred in both, and any other result is a tie.

![SFT validation loss](results/figures/part2_sft_val_loss.png)

The transcripts of the 10 fixed prompts (`configs/chat_prompts.json`, committed before training; 4 of
them multi-turn with scripted follow-ups) for all four models are in
[`results/part2/transcripts.md`](results/part2/transcripts.md). The chat demo is
[`chat_demo.ipynb`](chat_demo.ipynb) (or `uv run python scripts/chat.py --adapter <dir>`), which keeps the
history and has `/reset`.

### Write-up

**Which target modules give the better chat model at the same budget?** Configuration b is better on
every measure, but by little: validation loss 0.7955 against 0.8113, IFEval prompt-level strict 0.477
against 0.457, instruction-level 0.592 against 0.583, 85% against 81% of the answers stopping before the
limit, and 51 instead of 54 judge losses against the instruct model. On IFEval the two models disagree on
93 prompts, 52 for b and 41 for a; an exact McNemar test gives p = 0.30, so the difference is within the
noise of 541 prompts. The judge counts barely differ either (96 / 4 / 0 against 95 / 5 / 0 versus the base
model, 23 / 26 / 51 against 25 / 21 / 54 versus the instruct model; a and b were not judged against each
other). The transcripts show why: on many prompts the two models give the same answer word for word (the
haiku) or nearly so (the sky, Canberra). With the same data, order and steps the adapters learn the same
format, and what the answer says comes from the frozen base. b trains 3.3 times as many parameters and
costs more per step (3.81 against 3.12 s on the same A100, uncapped; under the 16 GB cap it also has to
split its micro-batches). For this budget, in_proj alone gives almost all of the gain; adding the MLP and
attention projections buys a small improvement in loss that the evaluations cannot confirm.

**How close do the SFT models come to the official instruct model?** Not close. On IFEval they close 54%
(a) and 58% (b) of the gap between the base model (0.118) and the instruct model (0.739). The judge prefers
the instruct model on about half of the AlpacaEval prompts (51 to 54) and the SFT model on about a quarter
(23 to 25). The instruct model has a worse validation loss (0.952) only because our validation set comes
from the same two datasets as our training set; that loss measures fit to this data, not chat quality.

**What the SFT does learn first is to answer at all.** With the chat template, the base model ends the
turn immediately on 199 of 541 IFEval prompts and on 79 of the 100 judge prompts, and on others it repeats
the prompt (transcripts: haiku). Both SFT models give no empty answer. Most of the 95-96 judge wins
against the base model are against an empty or repeated answer, so this comparison shows that SFT works,
not how good the answers are.

## Compute

Every result file records its GPU (`gpu` field). Training times exclude model loading and evaluation.

| run | GPU | time |
|---|---|---|
| GPU test suite (34 tests) | L4, A100, T4, RTX 4090 | logs in `results/logs/01*_gpu_tests_*.log` |
| Part 1 calibration, 1M tokens | L4 | 49 s |
| Part 1 zero-shot, 4 variants x 2 samples of 2M tokens | L4 | 88 to 100 s per sample, 12.4 min in all |
| recovery V4 seed 0 | L4 | 35.0 min (2.28 s/step) + 3.5 min evaluation |
| recovery V2 seed 0 | L4 | 30.9 min (2.02 s/step) + 3.2 min evaluation |
| recovery V3 seed 0 | A100-SXM4-40GB | 9.7 min (0.63 s/step) + 1.3 min evaluation |
| recovery V1 seed 0 | RTX 4090 | 8.8 min (0.57 s/step) + 0.7 min evaluation |
| recovery V4, V2, V3, V1 seed 1 | RTX 4090 | 10.0, 8.8, 9.1, 8.8 min + 0.7 min evaluation each |
| SFT timing runs a, b (20 steps) | A100-SXM4-40GB | 1.3, 1.7 min |
| SFT a (353 steps) | A100-SXM4-40GB | 20.2 min (3.13 s/step) |
| SFT b (353 steps, split micro-batches) | RTX 4090 | 45.1 min (7.03 s/step) |
| generation for evaluation: IFEval (541) + judge answers (100) + transcripts (10), per model | RTX 4090 | base 12.8, instruct 14.8, SFT a 15.0, SFT b 19.0 min (whole job) |
| IFEval scoring | CPU | under a minute per model |
| judge, 800 calls | OpenAI API | $0.49 |

Peak memory in training: 11.5 GB for every recovery run, 15.2 GB for SFT a and 10.6 GB for SFT b under the
16 GB cap. In all, about 4.6 GPU-hours of finished runs: about 1.5 on the L4, 0.6 on the A100 and 2.6 on
the RTX 4090, against the 18 T4-hours the assignment plans for. The Colab runs used Colab Pro
compute units, including the runtimes that were lost (see Failure cases). The Runpod RTX 4090 (secure
cloud, $0.89/h) ran from 11:48 to 14:40 UTC, 2 h 52 min, about $2.55.

## Failure cases and negative results

* **Lost runtimes.** Three Colab runtimes were reclaimed during the work: an idle L4, an A100 overnight
  (it took the V1 recovery run and the first evaluations with it) and a T4 during SFT b. Each job writes
  its results only at the end, so these runs were repeated from the start: V1 and SFT b on a Runpod
  RTX 4090, the evaluations and the second seeds there too. The job queue (`remote/`) was written after the
  first loss so that every finished job is copied off the machine before the next one starts.
* **SFT b does not fit in 16 GB** at 4,096-token micro-batches (17.9 GB without the cap; out of memory with
  it, [`results/logs/0316_sft_timing_cap16.log`](results/logs/0316_sft_timing_cap16.log)). Fixed by running
  each micro-batch in parts of at most 2,048 tokens, which keeps the gradient but costs time: 7.03 s per
  step on the RTX 4090, against 3.81 s for unsplit micro-batches without the cap on the A100.
* **The T4 is too slow for this model.** On the T4 (sm_75, no bf16, Triton kernels compiled for it on
  first use) SFT b took about 29 s per step and the first validation pass about 10 minutes, so 353 steps
  would have taken almost 3 hours; it was stopped by the runtime loss and moved to the RTX 4090. (Seen in
  the job log before the runtime was reclaimed; that log was lost with it.) The GPU tests pass on the T4
  ([`results/logs/012_gpu_tests_T4.log`](results/logs/012_gpu_tests_T4.log)).
* **Recovery made the control worse.** V4 goes from 10.17 to 10.70 perplexity after 30M tokens (see the
  write-up). The recovered variants are compared with the recovered V4, not with the stock model.
* **Kernel counts in the first micro-batch are wrong.** Triton's autotuner runs every candidate
  configuration on the first call, so the profiler saw 686 launches of a kernel that runs once per layer
  (36). The kernel evidence is taken from the second micro-batch of step 0.
* **fp16 overflow.** The GradScaler skipped 0 to 2 of 920 steps in recovery, and in SFT the first two
  steps of both runs (the scale falls from 65,536 to 16,384) plus a few isolated steps later (a: 40, 43,
  135; b: 276). Because `lora_B` starts at zero, `lora_A` gets its first gradient only after the first
  applied update, so the check that every adapter has a gradient runs at step 4.
* **IFEval checker data.** The checker needs NLTK's `punkt_tab`; download it once with
  `python -m nltk.downloader punkt_tab` (or point `NLTK_DATA` at a copy) before
  `scripts/part2_score_ifeval.py`.

## Predictions scored

Scored against [`PREDICTIONS.md`](PREDICTIONS.md), which was committed before any variant was evaluated.

| prediction | result | |
|---|---|---|
| zero-shot order V4 < V2 < V3 < V1 (English perplexity) | V4 < V2 < V3 < V1 (10.17, 46.85, 234.98, 362.18) | right |
| every modified variant far worse, perplexity in the hundreds or more | V3 and V1 yes; V2 only 46.85 | half right |
| caveat: if the calibration ratio of C is near 0, V1-V3 end up close together | C keeps 0.30 to 0.95 of its norm (median 0.74), and the three are far apart | did not happen |
| Ukrainian bpb: same order, smaller relative differences | same order; the differences are larger: bpb ratio to V4 2.01 / 3.18 / 3.76 in Ukrainian against 1.66 / 2.35 / 2.54 in English | order right, size wrong |
| after recovery: same order as Table 7 | V4 < V2 < V3 < V1, with both seeds | right |
| after recovery: much smaller gaps than at zero-shot | perplexity ratio to V4 from 4.6 / 23 / 36 to 1.4 / 2.2 / 2.9 | right |
| V4 changes little, may get slightly worse on English | 10.17 → 10.70 (+5%) | right |

The wrong prediction on Ukrainian is the instructive one: I expected a model that is already poor on
Ukrainian to have less to lose. Instead the static variants lose more there, and recovery on English text
repairs less of it (write-up above).
