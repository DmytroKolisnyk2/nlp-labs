#!/usr/bin/env bash
# Part 1, task 5: timing on the first 48 problems (batch 1, 4, 16), use_block_cache=False.
set -euo pipefail
source remote/jobs/local_env.sh
uv run python scripts/p1_speed.py --best_k auto
