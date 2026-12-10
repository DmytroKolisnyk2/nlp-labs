#!/usr/bin/env bash
# The rest of 030_p1_sweep (stopped to move to the local environment): the same runs, skipping those already saved.
set -euo pipefail
source remote/jobs/local_env.sh
G="uv run python scripts/p1_generate.py"
for c in parent threshold_1.0 threshold_0.9 threshold_0.8 threshold_0.7 threshold_0.5 \
         low_confidence_k2 low_confidence_k4 margin_k2 margin_k4 random_k1 random_k2 random_k4; do
  [ -f results/part1/gen/gsm8k/$c.json ] || $G --task gsm8k --config $c
done
for c in parent threshold_1.0 threshold_0.9; do
  [ -f results/part1/gen/humaneval/$c.json ] || $G --task humaneval --config $c
done
