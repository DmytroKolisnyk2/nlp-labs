#!/usr/bin/env bash
# Part 2 after 025_p2 ran out of GPU memory at the first R1 step (batch 16 without gradient checkpointing on the
# 24 GB RTX 4090): R0 (no training) had finished; R1-R3 with gradient checkpointing, analysis, second seed.
set -euo pipefail
source remote/jobs/local_env.sh
for r in R1 R2 R3; do
  uv run python scripts/p2_run.py --readout $r
done
uv run python scripts/p2_analyze.py
S2=$(uv run python -c "from dlmdec.common import load_config; print(load_config()['part2']['second_seed'])")
for r in $(uv run python scripts/p2_pick_second_seed.py); do
  uv run python scripts/p2_run.py --readout $r --seed $S2
done
uv run python scripts/p2_analyze.py
