#!/usr/bin/env bash
# Part 1, tasks 1 and 4: the parent and every diffusion configuration on the 300 GSM8K problems (batch 16),
# HumanEval for the parent and threshold 1.0 / 0.9.
set -euo pipefail
G="uv run python scripts/p1_generate.py"
$G --task gsm8k --config parent
for c in threshold_1.0 threshold_0.9 threshold_0.8 threshold_0.7 threshold_0.5 \
         low_confidence_k2 low_confidence_k4 margin_k2 margin_k4 random_k1 random_k2 random_k4; do
  $G --task gsm8k --config $c
done
for c in parent threshold_1.0 threshold_0.9; do
  $G --task humaneval --config $c
done
