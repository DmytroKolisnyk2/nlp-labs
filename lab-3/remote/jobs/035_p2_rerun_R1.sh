#!/usr/bin/env bash
# R1 seed 0 again: in the first run the step after the first applied step was skipped by the GradScaler, so its
# lora_A check looked at a skipped step. The check now waits for the next applied step (p2_train.py).
set -euo pipefail
source remote/jobs/local_env.sh
uv run python scripts/p2_run.py --readout R1
uv run python scripts/p2_analyze.py
