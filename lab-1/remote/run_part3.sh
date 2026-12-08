#!/usr/bin/env bash
set -uo pipefail
cd /workspace/lab-1
export PATH=$HOME/.local/bin:$PATH HF_HOME=/workspace/hf PYTHONUNBUFFERED=1
step() { echo "=== $(date -u +%H:%M:%S) $*"; uv run python "$@" || echo "!!! FAILED: $*"; }
for variant in base lora_r16 lora_active_matched lora_param_matched mixlora_none mixlora_aux mixlora_bias; do
  step scripts/part3_train.py --variant "$variant"
done
echo "=== $(date -u +%H:%M:%S) ALL DONE"
