#!/usr/bin/env bash
set -uo pipefail
cd /workspace/lab-1
export PATH=$HOME/.local/bin:$PATH HF_HOME=/workspace/hf PYTHONUNBUFFERED=1
step() { echo "=== $(date -u +%H:%M:%S) $*"; uv run python "$@" || echo "!!! FAILED: $*"; }

step scripts/part1_eval.py --tag training_free
step scripts/kv_cache.py
step scripts/part1_finetune.py
step scripts/part1_eval.py --methods pi --adapter checkpoints/part1_pi_lora --tag finetuned_pi

[ -f results/part2/base_analysis.json ] || step scripts/part2_base.py
for seed in 0 1; do
  for strategy in no_balance aux_1e-2 aux_free; do
    step scripts/part2_train.py --strategy "$strategy" --seed "$seed"
  done
done
for strategy in aux_1e-3 aux_1e-2_z frozen_router; do
  step scripts/part2_train.py --strategy "$strategy" --seed 0
done
echo "=== $(date -u +%H:%M:%S) ALL DONE"
