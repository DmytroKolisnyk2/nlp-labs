# AI500 Assignment 3: Diffusion Language Models and Decision Models

Part 1 runs the block-diffusion model **Fast-dLLM v2 1.5B** next to its autoregressive parent
**Qwen2.5-1.5B-Instruct** with one batched sampler of my own (four unmasking rules), checks it token for token
against the reference sampler, and measures what each decoding setting costs in GSM8K accuracy and buys in speed.
Part 2 converts **Qwen3-0.6B** into a decision model through four readouts (R0 letter logits, R1 packed option
markers with a bidirectional option block, R2 pointer head, R3 packed yes/no questions) trained on the same items
in the same order, and measures accuracy, calibration, flip rate under reversed options and accuracy on 17
BANKING77 intents held out of training.

Every number below is produced by the scripts in this repository and stored under `results/`.
`results/part1/table.md` and `results/part2/table.md` are written by `scripts/p1_analyze.py` and
`scripts/p2_analyze.py` (CPU only, seconds), and [`results.ipynb`](results.ipynb) rebuilds every table and figure
from the same files. The predictions in [`PREDICTIONS.md`](PREDICTIONS.md) were committed before the runs they
predict and are scored at the end.

## Setup

| | |
|---|---|
| Part 1 diffusion model | Fast-dLLM v2 1.5B (`Efficient-Large-Model/Fast_dLLM_v2_1.5B`, `trust_remote_code`): 1,543,714,304 parameters, the Qwen2 architecture of its parent (28 layers, hidden 1,536, 12 query / 2 key-value heads, tied embeddings), fine-tuned from Qwen2.5-1.5B-Instruct into a block-diffusion model (blocks of 32 tokens, sub-blocks of 8, mask token `\|<MASK>\|` id 151665); Apache-2.0 |
| Part 1 parent | Qwen2.5-1.5B-Instruct: 1,543,714,304 parameters, same tokenizer; decoded greedily with its key-value cache |
| Part 2 backbone | Qwen3-0.6B: 596,049,920 parameters (28 layers, hidden 1,024, tied embeddings), frozen in fp16; trainable: LoRA rank 16 on q/k/v/o/gate/up/down (10,092,544) plus the readout head (R1 1,024, R2 524,800, R3 none) |
| why these models | the default models of the assignment: the diffusion model and its parent share the architecture, tokenizer and chat template, so one forward function and one prompt serve both; both fit a T4 in fp16; Qwen3-0.6B has the rarely used special tokens that the readouts reuse as markers |
| hardware | one RTX 4090 24 GB (Runpod, secure cloud), recorded in every result file (`gpu` field); every timing below is on this GPU |
| software | Python 3.12, torch 2.7.1+cu126, transformers 4.53.3, peft 0.16.0, datasets 3.6.0, the official HumanEval harness (`src/human_eval`, an unchanged copy of openai/human-eval at commit b9453e8); all pinned in `uv.lock` |
| precision | Part 1: both models in fp16. Part 2: backbone fp16, LoRA and head weights fp32, heads and softmax in fp32, fp16 autocast with a GradScaler (the T4 recipe), no bf16 |
| seeds | `config.yaml`: seed 0 for the GSM8K sample, the random-rule generators (one per problem: generator seed = problem index), the Part 2 option orders, splits, training order and LoRA/head initialisation; seed 1 for the second Part 2 runs |

Install and test (the slow tests load Qwen3-0.6B on the CPU):

```bash
uv sync --frozen
```

```bash
uv run pytest -q
```

The GPU runs are the shell files in `remote/jobs/`, executed in name order on the pod by `remote/agent.py`
(a small HTTP job runner) and driven with `remote/runpod_ctl.py`; their logs are in `results/logs/`.

## Data

| set | source | size |
|---|---|---|
| GSM8K sample | `openai/gsm8k` main test, 300 problems drawn with seed 0 (`data/gsm8k_300.json`, ids saved) | 300 problems |
| HumanEval | `openai/openai_humaneval` | 164 problems |
| BANKING77 train / validation | `legacy-datasets/banking77` train, only the 60 seen intents; 10% of these items (seed 0) for validation | 6,903 + 767 items |
| BANKING77 test | all test queries: 2,400 of seen intents, 680 of held-out intents | 3,080 queries |
| Typed Decisions train / validation | `LocalLLaMA/typed-decisions` all, train split: Choice and Noul questions (Score not used); 10% of the cases (seed 1) for validation | 1,080 cases: 3,240 decisions (1,630 Choice, 1,610 Noul); validation 120 cases: 360 decisions (170 Choice, 190 Noul) |
| Typed Decisions test | the 400 test cases | 600 Choice + 600 Noul |
| UAReviews test | `KSE-RESEARCH-Group/UAReviews`, the 1,737 `test` rows, the five intent categories as options | 1,737 reviews (majority class 64.0%) |

Every option list is written to `data/part2/*.jsonl.gz` before training (`scripts/p2_prepare.py`). A BANKING77
item is a Choice with K = 8 options in a seeded random order: the gold intent and seven distractors from the other
seen intents (training items and test queries of seen intents) or from the other held-out intents (test queries of
held-out intents). A Typed Decisions Choice lists its options as `name: description`; for R0-R2 a Noul becomes the
two options `yes: {description of true}` / `no: {description of false}` (plain `yes` / `no` without descriptions),
with gold true mapped to yes; for R3 it is one question. `p2_prepare.py` checks that no held-out intent name is an
option of any training item (0 found, exact match) and that no training text equals a test text (0 found). The
training set is the shuffled union of both sources: 10,143 items, 634 steps of 16.

---

## Part 1: diffusion decoding against its autoregressive parent

### Protocol

Both models get the same chat template and the same explicit system prompt (`You are a helpful assistant.`; the two
templates differ only in their default system prompt, and both tokenizers give the same prompt ids, checked in
`results/part1/smoke.json`). GSM8K prompt: *"Solve the following math problem step by step. Put the final answer
in \boxed{}."* plus the question. Every answer of both models is cut at 512 tokens, and one extraction rule scores
both: the content of the last `\boxed{}`, otherwise the last number; answer and gold are compared as numbers after
removing thousands separators, `$`, `%`, `\text{...}` units and `\frac` (`src/dlmdec/gsm8k.py`, tested in
`tests/test_part1_eval.py`). HumanEval gets *"Complete the following Python function. Answer with the complete
function in one Python code block."* plus the signature and docstring; the first fenced Python block (otherwise the
whole answer) is run by the official harness (timeout 10 s), greedy pass@1. The parent decodes greedily with its
key-value cache; the diffusion model with `use_block_cache=False`, temperature 0.

### The batched sampler (`src/dlmdec/sampler.py`, `src/dlmdec/fwd.py`)

The reference sampler (`Fast_dLLM_QwenForCausalLM.generate`) is copied as a batched loop on one forward function
that runs the model's own modules with a per-row key-value cache, per-row position ids and a 4D boolean mask, so
rows of different prompt and answer lengths share one call:

* the prompt's complete 32-token blocks are prefilled under a block-causal mask; if the prompt ends on a block
  boundary the first answer token comes from the last prefill logit;
* each pass feeds the current 32-token block; the logit for position i is read at i − 1 (the model keeps the
  autoregressive shift); the masked positions of the current 8-token sub-block are unmasked by the rule, sub-blocks
  left to right;
* a full block is fed once more to write its keys and values into the cache, and the next block's first token is
  the greedy prediction at its last position;
* a row stops on its own when its block holds `<|im_end|>` with no mask before it (or at 512 answer tokens) and
  leaves the batch. The reference stops the whole batch on the first row's stop token (`nonzero()[0]`).

Rules for the masked positions of the current sub-block (top-1 probability p, top-2 q):
threshold τ commits every position with p > τ and always the most confident one; low-confidence(k) the k largest
p; margin(k) the k largest p − q; random(k) k positions drawn with one seeded generator per problem.

### Tests

| test | result |
|---|---|
| threshold τ = 0.9 at batch size 1 = `model.generate(..., threshold=0.9, small_block_size=8, use_block_cache=False, temperature=0)`, 20 problems, 256 new tokens | 20 / 20 identical token for token (RTX 4090, fp16) |
| τ = 1.0 at batch size 1 = `model.generate(..., threshold=1.0, ...)` | 20 / 20 identical |
| low-confidence k = 1 = threshold τ = 1.0 | 20 / 20 identical |
| a batch of 8 = the same 8 problems one by one (τ = 0.9, 512 tokens) | 7 / 8 identical; problem 130 differs (below) |
| CPU unit tests (`tests/test_sampler.py`, tiny random Qwen2): forward = HF forward, cache then step = full forward, rows with different cache lengths, each rule, batch = single (float64), low-confidence k = 1 = τ = 1, greedy AR = HF greedy | pass |

The one difference in the batch test is a near-tie at τ. At step 24 of problem 130, position 12 of the sub-block
has top-1 probability 0.9019 alone and 0.8999 in the batch: alone it clears τ = 0.9 and is committed, in the batch
it is not. At this first difference the distance to τ is 0.0019 (alone) and 0.0001 (batch), against a median of
0.078 over all 814 commits; the top-1 margin of the competing position is 0.011-0.016 (median 0.35) and the gap
between the confidences of the competing positions 0.0088 (median 0.013). The fp16 kernels differ with the batch
shape, so a position this close to τ can go either way (`results/part1/tests.json`, `batch_vs_single`).

### Results

GSM8K: 300 problems, batch 16; HumanEval: 164 problems, greedy pass@1. Accuracy in %, Wilson 95% interval; "vs parent" is the paired difference (bootstrap 95% interval, 10,000 resamples) and the exact McNemar p on the same problems. Answer tokens per pass: per row, answer tokens up to the first `<|im_end|>` divided by the passes in which the row was unfinished, the prefill included, averaged over rows. The published column is Fast-dLLM v2 Table 1 (authors' protocol; compare the ordering, not the values).

| configuration | GSM8K acc (95% CI) | vs parent: diff [95% CI], McNemar p | HumanEval pass@1 | answer tokens / pass | mean answer length | cut at 512 or empty | published (Table 1) |
|---|---|---|---|---|---|---|---|
| parent | 72.0 (66.7-76.8) | - | 60.4 | 1.00 | 306 | 3.3% | GSM8K 57.0, HumanEval 42.1 |
| threshold_1.0 | 65.0 (59.4-70.2) | -7.0 [-12.3, -1.7], p=0.017 | 41.5 | 0.99 | 293 | 3.0% | GSM8K 62.0, HumanEval 43.9 |
| threshold_0.9 | 63.7 (58.1-68.9) | -8.3 [-13.7, -3.0], p=0.004 | 40.2 | 2.75 | 291 | 2.7% |  |
| threshold_0.8 | 62.3 (56.7-67.6) | -9.7 [-15.0, -4.3], p=0.001 | - | 3.18 | 290 | 2.3% |  |
| threshold_0.7 | 60.7 (55.0-66.0) | -11.3 [-17.0, -5.7], p=0.000 | - | 3.50 | 288 | 2.0% |  |
| threshold_0.5 | 50.3 (44.7-56.0) | -21.7 [-27.3, -15.7], p=0.000 | - | 4.13 | 293 | 3.7% |  |
| low_confidence_k2 | 60.7 (55.0-66.0) | -11.3 [-17.0, -5.7], p=0.000 | - | 1.85 | 290 | 1.3% |  |
| low_confidence_k4 | 48.7 (43.1-54.3) | -23.3 [-29.3, -17.3], p=0.000 | - | 3.46 | 293 | 6.0% |  |
| margin_k2 | 60.3 (54.7-65.7) | -11.7 [-17.3, -6.0], p=0.000 | - | 1.85 | 288 | 2.7% |  |
| margin_k4 | 48.3 (42.7-54.0) | -23.7 [-30.0, -17.7], p=0.000 | - | 3.46 | 299 | 7.3% |  |
| random_k1 | 54.3 (48.7-59.9) | -17.7 [-23.7, -11.7], p=0.000 | - | 0.99 | 296 | 3.0% |  |
| random_k2 | 49.3 (43.7-55.0) | -22.7 [-28.7, -16.7], p=0.000 | - | 1.85 | 294 | 4.3% |  |
| random_k4 | 36.0 (30.8-41.6) | -36.0 [-42.3, -29.7], p=0.000 | - | 3.45 | 303 | 12.7% |  |

Paired comparisons (difference = second − first; GSM8K unless stated):

| pair | diff [95% bootstrap CI] | first only / second only | McNemar p |
|---|---|---|---|
| threshold_1.0 vs threshold_0.9 | -1.3 [-4.0, 1.3] | 10 / 6 | 0.454 |
| threshold_1.0 vs threshold_0.8 | -2.7 [-6.0, 0.7] | 18 / 10 | 0.185 |
| threshold_1.0 vs threshold_0.7 | -4.3 [-8.3, -0.3] | 27 / 14 | 0.060 |
| threshold_1.0 vs threshold_0.5 | -14.7 [-20.3, -9.0] | 63 / 19 | 0.000 |
| low_confidence_k2 vs random_k2 | -11.3 [-17.0, -5.7] | 56 / 22 | 0.000 |
| low_confidence_k4 vs random_k4 | -12.7 [-18.7, -6.3] | 66 / 28 | 0.000 |
| threshold_1.0 vs random_k1 | -10.7 [-16.0, -5.7] | 49 / 17 | 0.000 |
| low_confidence_k2 vs margin_k2 | -0.3 [-4.7, 4.0] | 23 / 22 | 1.000 |
| low_confidence_k4 vs margin_k4 | -0.3 [-6.0, 5.0] | 37 / 36 | 1.000 |
| humaneval parent vs threshold_1.0 | -18.9 [-26.2, -11.6] | 38 / 7 | 0.000 |
| humaneval parent vs threshold_0.9 | -20.1 [-27.5, -12.8] | 40 / 7 | 0.000 |
| humaneval threshold_1.0 vs threshold_0.9 | -1.2 [-3.0, 0.0] | 2 / 0 | 0.500 |

### Speed

Timing on the first 48 of the 300 problems, the same sampler code for every diffusion row, `use_block_cache=False`,
fp16, one warm-up batch before each measurement; answer tokens per second = all answer tokens / wall time of all
batches (CUDA-synchronised); calls = batched forward calls (the prefill included). The speedup over the parent at the
same batch size is the product of the two ratios in the last columns.

| configuration | batch | answer tok/s | speedup vs parent | calls / answer token | ms / call | calls ratio (parent / this) | time-per-call ratio (parent / this) |
|---|---|---|---|---|---|---|---|
| parent | 1 | 91.2 | 1.00 | 1.003 | 10.9 | 1.00 | 1.00 |
| parent | 4 | 279.3 | 1.00 | 0.322 | 11.1 | 1.00 | 1.00 |
| parent | 16 | 880.5 | 1.00 | 0.100 | 11.3 | 1.00 | 1.00 |
| threshold_1.0 | 1 | 78.2 | 0.86 | 1.007 | 12.7 | 1.00 | 0.86 |
| threshold_0.9 | 1 | 204.7 | 2.25 | 0.380 | 12.9 | 2.64 | 0.85 |
| threshold_0.7 | 1 | 263.9 | 2.90 | 0.300 | 12.6 | 3.34 | 0.87 |
| low_confidence_k2 | 1 | 146.2 | 1.60 | 0.538 | 12.7 | 1.86 | 0.86 |
| threshold_0.9 | 4 | 588.4 | 2.11 | 0.131 | 12.9 | 2.45 | 0.86 |
| threshold_0.9 | 16 | 1624.1 | 1.84 | 0.038 | 16.3 | 2.66 | 0.69 |

![accuracy vs speed](results/figures/p1_accuracy_vs_speed.png)
![speedup vs batch size](results/figures/p1_speedup_vs_batch.png)

### Write-up

**Below which τ does the accuracy fall below the parent's?** Below every τ we ran, τ = 1.0 included. On the same
300 problems the parent solves 72.0%; the diffusion model at one token per step solves 65.0%, 7.0 points less
(paired bootstrap 95% interval [−12.3, −1.7], McNemar p = 0.017), and every lower threshold is further below
(τ = 0.9: −8.3, p = 0.004; 0.8: −9.7; 0.7: −11.3; 0.5: −21.7). Under our protocol the order of the authors' Table 1
(62.0 for the diffusion model above 57.0 for "Qwen2.5-1.5B") does not hold; their parent row is measured with their
own protocol and may not be the instruct model. Among the thresholds themselves, τ = 0.9 and 0.8 are not
distinguishable from τ = 1.0 (−1.3 [−4.0, 1.3], p = 0.45; −2.7 [−6.0, 0.7], p = 0.19), τ = 0.7 is borderline
(−4.3 [−8.3, −0.3], p = 0.06) and τ = 0.5 loses 14.7 points (p < 0.001). On HumanEval the gap is larger: the parent passes 60.4% of the 164 problems, the diffusion model 41.5% at τ = 1.0 and 40.2% at τ = 0.9 (−18.9 and −20.1 points, McNemar p < 0.001 for both); τ = 0.9 against τ = 1.0 differs on 2 problems (p = 0.5) at 2.13 answer tokens per pass. The diffusion model's 41.5% is close to the published 43.9, while the parent is 18 points above the published 42.1 for "Qwen2.5-1.5B", again reversing the published order.

**Above which τ is diffusion decoding slower than the parent at batch size 1?** Only at τ = 1.0: 78.2 against 91.2
tokens per second (0.86×). One token per pass makes as many calls as the parent (1.007 against 1.003 calls per answer
token), and each diffusion call processes a 32-token block instead of one token (12.7 against 10.9 ms). From τ = 0.9
down, the calls fall faster than the time per call rises: τ = 0.9 makes 2.64 times fewer calls and is 2.25 times
faster (204.7 tokens/s; 2.66 answer tokens per pass), τ = 0.7 2.90 times. The crossover is between 0.9 and 1.0. The
most accurate fixed-k rule, low-confidence k = 2 (60.7%), is 1.60 times faster than the parent, slower than τ = 0.9
at a lower accuracy (60.7 against 63.7%): a threshold spends passes where the model is unsure and saves them where
it is sure, a fixed k cannot.

**How large is the gap between confidence order and random order?**

| tokens per step | confidence order | random order | gap (paired) |
|---|---|---|---|
| k = 1 | 65.0 (τ = 1.0 = low-confidence k = 1) | 54.3 | 10.7 [5.7, 16.0], p < 0.001 |
| k = 2 | 60.7 (low-confidence) | 49.3 | 11.3 [5.7, 17.0], p < 0.001 |
| k = 4 | 48.7 (low-confidence) | 36.0 | 12.7 [6.3, 18.7], p < 0.001 |

The gap is 10.7-12.7 points and grows slowly with k, against 48.7 points for LLaDA 8B Base (70.0 against 21.3) at one
token per step over a 256-token canvas. Here the canvas is an 8-token sub-block inside a 32-token block, generated
left to right after an exact cache: a random order can only permute the commits inside 8 positions whose left context
is fixed, while LLaDA's random order can commit a token anywhere in 256 positions before its left context exists.
Margin and low-confidence give the same accuracy (k = 2: 60.3 against 60.7, k = 4: 48.3 against 48.7, McNemar
p = 1.0 for both), although they are not the same rule: they disagree on 45 (k = 2) and 73 (k = 4) of the 300 problems,
equally often in each direction.
Going from 2 to 4 tokens per pass costs 12 points with either confidence rule (60.7 → 48.7, 60.3 → 48.3) and 13 with
the random one (49.3 → 36.0);
answers cut at 512 tokens or empty rise to 6.0-12.7% (from 1.3-4.3% at k = 2).

**How does the speedup change with the batch size, and why?** For τ = 0.9 it falls from 2.25× at batch 1 to 2.11×
at 4 and 1.84× at 16. The calls ratio stays at 2.5-2.7 (2.66 answer tokens per pass at every batch size; the dip to
2.45 at batch 4 is in the calls of whole batches, which run until their longest row stops, so it depends on how
answer lengths fall into batches). What changes is the time per call. The parent's call costs 10.9-11.3 ms at every batch size: one new token
per row is a matrix-vector product whose cost is dominated by reading the weights, so 16 rows cost about the same as
one (10.9 → 11.3 ms).
A diffusion call feeds 32 positions per row: at batch 1 it is 12.9 ms (2 ms more than the parent's), at batch 16
it is 512 positions and 16.3 ms, so the time-per-call ratio drops from 0.85 to 0.69. As the batch grows, the parent
gets the extra rows almost for free, while the diffusion model's extra work per call (32 positions per row for
2.66 accepted tokens) starts to cost compute. The speedup is therefore largest at batch size 1, where the GPU is otherwise idle, and
shrinks as the batch grows.

---

## Part 2: converting Qwen3-0.6B into a decision model

### Readouts (`src/dlmdec/readouts.py`)

The state is the user turn with the context and the question (`<|im_start|>user\n{context}\n\nQuestion:
{question}\nOptions:`). Markers are rarely used special tokens of the Qwen3 vocabulary: `<|box_start|>` before and
`<|box_end|>` after each option, `<|fim_suffix|>` as the decision token. Every mask is an explicit 4D additive mask
(0 allowed, `finfo(fp16).min` blocked) passed together with explicit position ids, so transformers never replaces
it.

| readout | sequence | mask | score |
|---|---|---|---|
| R0 (no training) | chat template, `enable_thinking=False`, options listed as `A. ...`, *Answer with the letter of the correct option only.*; a Noul lists its two options without letters and asks yes or no | causal | softmax of the logits of the K letter tokens `A`..`H` (ids 32-39, no leading space: the token that follows the template) at the answer position; Noul: `yes` / `no` |
| R1 | state, then `<|box_start|> option <|box_end|>` for each option | state causal, the whole option block attends in both directions | z_k = wᵀh at the `<|box_start|>` before option k |
| R2 | the same, then `<|fim_suffix|>` | ordinary causal | z_k = (W_q h_q + b_q)ᵀ(W_k h_k + b_k)/√256, h_q at `<|fim_suffix|>`, h_k at the `<|box_end|>` of option k |
| R3 | state, then K questions ` Is the answer {option}? Answer:` (Noul: one question ` Is the statement true? {statement} Answer:`) packed after it | block mask: each question sees the state and itself, not the other questions; position ids restart at the end of the state for every question | p_k = σ(z_yes − z_no) from the frozen output-layer rows of ` yes` / ` no` at the last token of question k; π_k = p_k / Σ p_j; a Noul is [p, 1 − p] |

R1, R2 and R3 are trained with the same LoRA (rank 16, α 32, dropout 0.05 on q/k/v/o/gate/up/down), one epoch over
the same 10,143 items in the same order with the same seed: 634 steps of 16, AdamW (LoRA lr 2e-4, head lr 1e-3, no
weight decay), 5% warm-up then cosine, gradient clipping at 1, fp16 autocast with a GradScaler and gradient
checkpointing (needed to fit a batch of 16 in 24 GB, see Failure cases). Loss: cross-entropy over the options for
R1 and R2, binary cross-entropy per option (gold = 1, others 0) for R3. The embeddings and output layer stay frozen;
the heads are initialised randomly (std 0.25/√1024), not at zero.

After training, one temperature per readout and question type is fitted by minimising the NLL (bounded search
over T ∈ [0.02, 50]): on the 767 BANKING77 validation items for Choices and on the 190 Typed Decisions validation
Nouls for Nouls. R0-R2 divide the option logits by T; R3 divides z_yes − z_no by T before renormalising. UAReviews
uses the BANKING77 (Choice) temperature.

### Tests (`tests/test_readouts.py`, run on the pod before training: `results/logs/p2_tests.log`)

| test | result |
|---|---|
| packed R3 pass = K separate calls (Qwen3-0.6B, fp32) | max abs difference of the log-probabilities < 1e-3: pass |
| R3 gives the same distribution with the options reversed | pass (fp32); on the GPU in fp16 the reversed test set changes 1 of 3,080 R3 decisions (flip rate below) |
| R1 option block is bidirectional and the state causal; under R2's causal mask an option's closing marker does not see later options | pass |
| padding a batch does not change any score | pass |
| no held-out intent name is an option of any training item (exact match) | pass (0 of 10,143 items) |
| gradients reach every trainable weight (tiny Qwen3, all three trained readouts, with and without gradient checkpointing) | pass |
| in every real training run (`train.json`, `grad_checks`): at the first step the GradScaler does not skip, every `lora_B` and head weight has a finite non-zero gradient and every `lora_A` gradient is exactly zero; at the next applied step every `lora_A` has a finite non-zero gradient | pass for all five runs (first applied step 0-2; the R1 run reported above is the second R1 seed-0 run, see Failure cases) |

### Results

All runs on the RTX 4090. Accuracy in %, ECE in points (15 equal-width bins), flip rate = share of the 3,080
BANKING77 test queries whose chosen option (compared by text) changes when the option list is reversed. "drop" is
seen minus held-out accuracy, next to the drop of the untrained R0 (the two distractor pools differ in difficulty).
Prefill tokens per decision: for R3 the length of the packed sequence.

| run | seen | held-out | drop (R0 drop) | TD Choice | TD Noul | UAReviews (majority) | ECE seen before/after | ECE held-out before/after | ECE UA before/after | flip rate | prefill tokens BANKING77 / TD | trainable | T choice / Noul |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R0_s0 | 62.5 | 54.3 | 8.2 (8.2) | 36.3 | 50.8 | 77.9 (64.0) | 18.2 / 5.7 | 26.2 / 7.4 | 15.5 / 5.2 | 42.5 | 98.4 / 344.5 | 0 | 2.12 / 50.00 |
| R1_s0 | 96.8 | 84.7 | 12.1 (8.2) | 61.8 | 75.7 | 72.8 (64.0) | 1.1 / 0.6 | 10.2 / 8.1 | 2.2 / 10.1 | 2.4 | 71.4 / 326.2 | 10,093,568 | 1.36 / 0.62 |
| R2_s0 | 97.6 | 85.9 | 11.7 (8.2) | 65.0 | 76.2 | 74.9 (64.0) | 1.1 / 0.8 | 9.6 / 7.2 | 6.0 / 4.6 | 1.8 | 72.4 / 327.2 | 10,617,344 | 1.47 / 0.60 |
| R2_s1 | 97.5 | 85.7 | 11.8 (8.2) | 68.2 | 80.5 | 73.7 (64.0) | 1.5 / 0.8 | 10.4 / 6.7 | 5.5 / 12.2 | 2.0 | 72.4 / 327.2 | 10,617,344 | 1.88 / 0.72 |
| R3_s0 | 97.9 | 85.7 | 12.1 (8.2) | 68.0 | 83.0 | 80.1 (64.0) | 3.9 / 2.1 | 7.1 / 9.1 | 25.2 / 17.8 | 0.0 | 103.4 / 335.9 | 10,092,544 | 0.73 / 0.69 |
| R3_s1 | 97.9 | 86.0 | 11.9 (8.2) | 67.0 | 83.3 | 77.0 (64.0) | 3.6 / 2.2 | 8.0 / 10.1 | 24.5 / 17.7 | 0.0 | 103.4 / 335.9 | 10,092,544 | 0.73 / 0.65 |

Held-out accuracy, paired over the same 680 queries (difference = second - first):

| pair | diff [95% bootstrap CI] | first only / second only | McNemar p |
|---|---|---|---|
| R0_s0 vs R1_s0 | 30.4 [26.6, 34.3] | 15 / 222 | 0.000 |
| R0_s0 vs R2_s0 | 31.6 [27.8, 35.6] | 14 / 229 | 0.000 |
| R0_s0 vs R3_s0 | 31.5 [27.6, 35.4] | 16 / 230 | 0.000 |
| R1_s0 vs R2_s0 | 1.2 [-0.4, 2.8] | 11 / 19 | 0.200 |
| R1_s0 vs R3_s0 | 1.0 [-0.7, 2.9] | 17 / 24 | 0.349 |
| R2_s0 vs R3_s0 | -0.1 [-1.9, 1.6] | 18 / 17 | 1.000 |

R0 puts only part of its probability mass on the option letters: 66.3% on BANKING77, 59.2% on UAReviews and 97.8%
on the Typed Decisions Nouls; renormalised over the letters its distribution looks more confident than the model is,
and its seen-intent ECE before the temperature is 18.2 points.

![reliability](results/figures/p2_reliability_R2_s0.png)

### Write-up

**How close do R0-R2 come to the order invariance of R3, and why is the pointer head not order-invariant?**
R3 changes 1 of 3,080 decisions when the option list is reversed (0.03%; both seeds), and its accuracy on the
reversed list is the same to the second decimal (95.2%): its packed questions do not see each other, their position
ids restart at the end of the state, and the renormalisation is symmetric, so only fp16 rounding is left. R1 flips
2.4% and R2 1.8% (2.0% with seed 1): about 60-80 times more than R3, but 20 times less than the untrained R0, which
flips 42.5% (R0 is closer to a letter prior than to a reading of the options: its letter mass is 66%). The pointer
head cannot be order-invariant because of where it reads: under the causal mask, h_k at the closing marker of option
k has seen the options before it and not those after it, so the same option text gets a different state in another
position; h_q at the decision token sees all options, but in an order. Its rotary positions also change with the
order. Training on one random order per item teaches the head to tolerate this, but nothing in the architecture
removes it. R1 removes the causal part (every marker sees all options) but keeps the positions inside the block,
and it flips no less than R2 here (2.4 against 1.8-2.0%). Order sensitivity grows with uncertainty: on
held-out intents R1 and R2 flip 4.0-5.3% against 1.1-1.8% on seen intents.

**Which readout loses least accuracy from seen to held-out intents, and at what cost in prefill tokens?** The
untrained R0 drops 8.2 points (62.5 → 54.3): this is the difference in difficulty between the two distractor pools
(R0 is not trained, so its drop measures only how much harder the held-out pool is). The trained
readouts drop 11.7-12.1 points (R2 11.7 / 11.8, R3 12.1 / 11.9, R1 12.1), about 3.5-4 points more than R0: training
on 60 label names costs some of the gain on new names, the same for all three. On the held-out queries the three
trained readouts are within 1.2 points of one another, and no pair differs in a paired test (McNemar p ≥ 0.20,
bootstrap intervals all include 0; table above); the second seed moves R2 by −0.2 and R3 by +0.3 points. So no
readout loses clearly less; the measurable difference is the cost: R1 needs 71.4 prefill tokens per BANKING77
decision, R2 72.4 (one decision token more), R3 103.4 (+45%, each option is a question of its own), all in one
forward pass. R0 needs 98.4 because of its instruction text; on Typed Decisions, where the context dominates, the
four are within 6% (326-345 tokens).

**Does a temperature fitted on seen English intents still calibrate the held-out intents and the Ukrainian
reviews?** Not reliably. On the seen intents it works (ECE after T: R1 0.6, R2 0.8, R3 2.1 points). On the held-out
intents the same temperature leaves R1 and R2 overconfident (mean confidence 92% against 85-86% accuracy; ECE 8.1
and 7.2 after T, from 10.2 and 9.6 before), and for R3 it makes calibration worse (7.1 → 9.1; T = 0.73 sharpens a
readout that was underconfident on seen intents and about right on held-out ones). On UAReviews the effect depends on
the readout: R0 goes from 15.5 to 5.2 and R2 from 6.0 to 4.6, but R1 from 2.2 to 10.1 (its T = 1.36 softens a
readout that was already calibrated there, so it becomes underconfident: 62.9% confidence for 72.8% accuracy), and
R3 stays far off (25.2 → 17.8: 62% confidence for 80% accuracy). Its yes-probabilities sum to 1.57 over the five
categories of a review on average, against 1.02 over the eight intents of a BANKING77 query: on the reviews it says
yes to more than one category, and renormalising spreads the mass, so it is underconfident. The R2 second seed shows the
same instability: 5.5 → 12.2 on UAReviews with T = 1.88. A temperature fitted on one distribution of labels and
language is a correction for that distribution only; under a change of label set it does not hold, and under a
change of language and domain it can move ECE either way.

**Other observations.** UAReviews has a majority class of 64.0% (*Gratitude / Positive Feedback*); every readout
is above it, but the untrained R0 (77.9%) beats the trained R1 (72.8%) and R2 (74.9%): training on English banking
intents and Typed Decisions narrowed the option heads to those label sets, while R3, which asks the frozen language
model a question, keeps 80.1% (77.0% with seed 1). On Typed Decisions R3 is best on Nouls (83.0 / 83.3%) and R2
with seed 1 on Choices (68.2%); R0 answers *yes* to every Noul (50.8% = the share of true Nouls) and its Noul
temperature goes to the upper bound T = 50, i.e. a uniform distribution is the best it can do.

---

## Compute

All GPU work ran on Runpod RTX 4090 24 GB pods (fp16), driven by `remote/runpod_ctl.py`; jobs are `remote/jobs/*.sh`,
run in name order by `remote/agent.py`. Times in UTC, 10 December 2026.

| pod | cloud, location | price | up | result |
|---|---|---|---|---|
| z8o0yhv6dwsgov | community, Taiwan | $0.34/h | 15:30:51-16:21:32 (51 min) | none: environment download at 0.3-1 MB/s, then CUDA failed to initialise on the host; terminated |
| 6drdsotduqrpvc | secure, Romania | $0.89/h | 16:21:33-19:12:05 (2 h 51 min) | every result in this repository |

Runpod balance before and after: $7.67 and $4.82, i.e. $2.85 in all (about $0.29 + $2.54).

Jobs on the second pod (`results/logs/history.jsonl`; a job that ran twice keeps the log of its last run):

| job | seconds | return code | what happened |
|---|---|---|---|
| 010_setup | 1,097 | 1 | environment, models, datasets installed; 19 / 20 tests passed, one fp32 tolerance failed (fixed) |
| 020_p1_smoke_tests | 792 | 0 | five prompts per model; sampler tests against the reference |
| 025_p2 | 1,175 | 1 | data, readout tests, R0 evaluated; R1 out of memory at step 0 |
| 030_p1_sweep | 2,939 | -15 | parent and 8 diffusion configurations on GSM8K; stopped to move to the local environment |
| 026_p2_resume (1st) / 031 (1st) / 040 (1st) | 4 / 6 / 52 | 1 / 1 / -15 | the first local environment was incomplete (an interrupted copy); rebuilt, then rerun |
| 027_local_env | 0 | 0 | marker job (the local environment was built by hand from the same lock file) |
| 026_p2_resume | 2,204 | 0 | R1, R2, R3 (seed 0), analysis, R2 and R3 seed 1 |
| 031_p1_sweep_rest (2nd) | 414 | 1 | remaining 4 GSM8K configurations; HumanEval scoring refused to fork |
| 040_p1_speed | 706 | 0 | all timing runs |
| 031_p1_sweep_rest (3rd) | 74 | 1 | HumanEval scoring refused to fork again (with an older filelock) |
| 035_p2_rerun_R1 | 438 | 0 | R1 seed 0 again with the corrected gradient check |
| 036_p1_humaneval | 192 | 0 | HumanEval for the parent, tau = 1.0 and 0.9, scored in a fresh interpreter |

GPU time of the finished runs (decoding / training only, without model loading):

| run | time |
|---|---|
| GSM8K, 300 problems, batch 16: parent / tau 1.0 / 0.9 / 0.8 / 0.7 / 0.5 | 110 / 150 / 63 / 53 / 47 / 41 s |
| GSM8K: low-confidence k 2, 4 / margin k 2, 4 / random k 1, 2, 4 | 78, 43 / 79, 42 / 147, 80, 44 s |
| HumanEval, 164 problems, batch 16 (decoding + scoring): parent / tau 1.0 / 0.9 | 43 / 77 / 37 s |
| sampler tests (20 reference problems x 3 + batch test) | about 12 min (job 020) |
| speed, 48 problems, 9 measurements + warm-up | 706 s (job 040) |
| Part 2 training, 634 steps: R1 / R2 / R3 seed 0; R2 / R3 seed 1 | 387 / 390 / 400; 386 / 396 s |
| Part 2 evaluation, 6 sets (10,224 decisions): R0 / R1 / R2 / R3 | 32 / 37 / 37 / 43 s |

## Failure cases and negative results

* **A broken GPU host.** The first pod (Runpod community cloud, RTX 4090) downloaded Python wheels at 0.3-1 MB/s,
  and when the environment was finally installed, CUDA did not initialise at all (`CUDA unknown error`, also with
  the torch of the pod image itself, while `nvidia-smi` saw the GPU). It was terminated after 51 minutes without
  any result, and everything ran on a secure-cloud RTX 4090.
* **Python on a network volume.** On the second pod `/workspace` is a network filesystem; starting a script took
  about 4 minutes (imports of thousands of small files and 64 s to load a model), against 40-150 s of decoding per
  GSM8K configuration. After nine configurations the remaining jobs moved to the same locked environment and model
  cache on the local disk (`remote/jobs/027_local_env.sh`, `local_env.sh`): model loading 64 s → 3 s
  (`load_seconds` in `results/part1/gen/gsm8k/*.json`).
* **Out of memory in Part 2.** The first R1 run stopped at step 0 with batch 16 on the 24 GB GPU (Typed Decisions
  sequences are up to 650-690 tokens for R1 on the validation and test cases, against at most 135 for BANKING77). Gradient checkpointing without reentrant autograd fixed it
  without changing the batch or the gradients (`tests/test_readouts.py::test_gradients_reach_every_trainable_weight`
  runs with and without it); R0, which needs no training, had finished and was kept.
* **A wrong decision rule in the first analysis.** For an R3 Noul the analysis took `argmax` over a single score
  z_yes − z_no, which always picks *yes*: R3 Noul agreement came out as 50.8%. The decision is the sign of the
  score (`predict` in `scripts/p2_analyze.py`, `tests/test_p2_analyze.py`); the correct value is 83.0%. The raw
  scores were saved, so no run had to be repeated. The progress lines of the first R3 runs in
  `results/logs/026_p2_resume.log` still show the old value.
* **A gradient check on a skipped step.** In the first R1 run the GradScaler skipped steps 0, 1 and 3 (fp16
  overflow while the scale fell from 65,536 to 8,192); the first applied step was 2, and the `lora_A` check looked at
  step 3, which was skipped, so it reported *False*. The check now waits for the next applied step, and R1 seed 0 was
  trained again (`remote/jobs/035_p2_rerun_R1.sh`); its numbers above are from the second run.
* **HumanEval scoring could not fork.** The harness checks every completion in a thread that starts a process with
  `fork`. In the process that had just generated the answers (model, tokenizer threads and filelock's fork audit
  hook loaded), the fork was refused (`os.fork is unsafe while filelock is changing descriptor ownership`) and the
  first HumanEval job stopped. Pinning an older filelock did not help on the pod (a second failure). The scoring now
  runs in a fresh interpreter that imports only the harness (`python -m dlmdec.humaneval`), checked with a tokenizer
  loaded and used first: 40 / 40 canonical solutions pass, 40 / 40 wrong ones fail.
* **A test tolerance.** On the pod CPU, `test_r1_block_is_bidirectional_and_state_causal` saw a 9e-5 difference in
  state hidden states of size ~27 between two sequences of different length (the CPU kernels block the matmul
  differently); the check is now relative to the activation size.
* **Diffusion is below its parent at every threshold.** See the write-up of Part 1: τ = 1.0 is 7.0 points below the
  parent on the same 300 problems (McNemar p = 0.017), the opposite of the order in the authors' Table 1.
* **R0 is not a usable Noul reader.** It answers *yes* to every Typed Decisions Noul, and its fitted Noul
  temperature reaches the upper bound (T = 50).

## Predictions scored

Scored against [`PREDICTIONS.md`](PREDICTIONS.md): the Part 1 predictions were committed before any GPU decoding,
the Part 2 predictions before any readout was trained or evaluated.

| prediction | result | |
|---|---|---|
| GSM8K at τ = 0.9: 57% (range 50-63) | 63.7% (58.1-68.9) | just above the range: wrong |
| τ = 1.0 about 59%, τ = 0.9 about 2 points lower and not separated by a paired test | 65.0%; τ = 0.9 is 1.3 lower, p = 0.45 | the gap and the test right, the level 6 points too low |
| parent about 62%, slightly above the diffusion model | 72.0%, 7.0 above τ = 1.0 (p = 0.017) | direction right, size wrong |
| k = 4 ranking: low-confidence > margin > random | 48.7 > 48.3 > 36.0 | order right, but low-confidence and margin are tied (p = 1.0) |
| random more than 15 points below at k = 4 | 12.7 points below low-confidence | wrong |
| flip rate R0 > R2 > R1, R3 about 0 | R0 42.5 > R1 2.4 > R2 1.8, R3 0.03 | R0 first and R3 at 0 right, R1/R2 order wrong |
| flip rate R0 20-35%, R2 5-10%, R1 2-6% | R0 42.5, R2 1.8-2.0, R1 2.4 | only R1 in its range |
| held-out accuracy R3 > R1 > R2 > R0 | R2 85.9 ≈ R3 85.7 ≈ R1 84.7 > R0 54.3; the three trained readouts are not distinguishable (paired p ≥ 0.20) | R0 last right, the order of the trained readouts not supported |
| the temperature transfers to held-out intents (ECE within a few points of seen) | seen 0.6-2.1 after T, held-out 6.7-10.1 | wrong: about 10 times the seen ECE |
| UAReviews ECE after the temperature above 10 points for every readout | R0 5.2, R1 10.1, R2 4.6 / 12.2, R3 17.8 / 17.7 | wrong for R0 and R2 seed 0 |

Two wrong predictions are worth keeping. I expected the confidence-random gap to explode at k = 4 because the LLaDA
gap is so large; inside an 8-token sub-block the random order has little room to do damage, and the gap stays near
11-13 points at every k. And I expected the causal pointer head to be the most order-sensitive trained readout;
measured, it flips no more than the bidirectional option block (1.8-2.0% against R1's 2.4%), so seeing all options
is not enough for order invariance while the positions inside the block still change with the order.
