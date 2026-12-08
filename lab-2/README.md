# AI500 Assignment 2: Selective State Spaces and Mamba-2 Chat Models

Part 1 turns a pretrained **mamba-130m** (`state-spaces/mamba-130m-hf`) back into a time-invariant
S4-style model piece by piece (variants V1-V4 of the selection of Δ and B), measures the zero-shot damage
and gives every variant the same 30M-token recovery training. Part 2 fine-tunes
**Granite-4.0-H-1B-Base** (`ibm-granite/granite-4.0-h-1b-base`, 36 Mamba-2 + 4 attention layers) for chat
with LoRA on two sets of target modules and compares it with the base model and the official instruct
model on IFEval and a pairwise LLM judge.

Every number below is produced by the scripts in this repository and stored under `results/`;
`results/tables.md` and `results/figures/` are regenerated with `scripts/make_tables.py` and
`scripts/make_figures.py`. The zero-shot ordering in [`PREDICTIONS.md`](PREDICTIONS.md) was committed
before any variant was evaluated and is scored below.

## Setup

| | |
|---|---|
| Part 1 model | mamba-130m: 129,135,360 parameters, 24 Mamba-1 layers, d_model 768, d_inner 1,536, N = 16, Δ rank 48, GPT-NeoX tokenizer, weights in fp32 |
| Part 2 model | Granite-4.0-H-1B-Base: PENDING_TOTAL parameters, 40 layers (36 Mamba-2 with 48 heads of size 64 and state 128, 4 attention layers without positional encoding), a shared MLP in every layer, hidden size 1,536, tied embeddings; frozen base in fp16 |
| why Granite | the default model of the assignment; base and official instruct versions share one tokenizer and its role tokens, so the instruct model is a direct reference; it has MLP and attention projections, so configurations a and b differ; Apache-2.0; 1.5B parameters fit LoRA training in 16 GB |
| hardware | 1x NVIDIA L4 24 GB (22 GB usable, sm_89), Google Colab Pro, for every run; no run used more than 16 GB (peak memory in each table) |
| software | Python 3.12, torch 2.10.0+cu128, transformers 5.27.0, peft 0.22, mamba-ssm 2.3.2.post1 and causal-conv1d 1.7.0 (prebuilt wheels, route B), Triton 3.6.0, lm-eval (IFEval checker); all pinned in `uv.lock` |
| precision | fp32 master weights (Part 1) or fp32 LoRA weights on a frozen fp16 base (Part 2), fp16 autocast and a GradScaler, as on a T4; no bf16 anywhere |
| seeds | `config.yaml`: data seed 0 everywhere; recovery seed 0 for all variants and seed 1 for the two closest variants; SFT batch-order seed 0; AlpacaEval sample seed 0 |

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

PENDING_ZERO_SHOT_TABLE

Pre-registered ordering (`PREDICTIONS.md`): **V4 < V2 < V3 < V1**. Measured: **V4 < V2 < V3 < V1**, the
same order on English perplexity and on Ukrainian bits per byte. Mamba Table 7 (350M models trained from
scratch) has the same order for these four rows (8.71 < 9.81 < 10.15 < 10.93), but the gaps are of a
different kind: removing selection from a model trained with it costs a factor of 4.6 (V2) to 36 (V1) in
perplexity, while the from-scratch models differ by at most 25%.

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
`dt_proj.weight` of a static Δ. The recovery curve is the loss on the fixed 200k-token sample of
`val.jsonl.zst`, every 46 steps.

PENDING_RECOVERY_TABLE

![recovery curves](results/figures/part1_recovery_curves.png)

![zero-shot vs recovered](results/figures/part1_zeroshot_vs_recovered.png)

PENDING_PART1_WRITEUP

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

PENDING_SFT_SETUP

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

PENDING_PART2_TABLE

Judge: PENDING_JUDGE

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

PENDING_PART2_WRITEUP

## Compute

PENDING_COMPUTE

## Failure cases and negative results

PENDING_FAILURES

## Predictions scored

PENDING_PREDICTIONS
