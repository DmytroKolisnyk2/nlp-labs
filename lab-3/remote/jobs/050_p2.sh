#!/usr/bin/env bash
# Part 2: data checks and readout tests, R0-R3 (seed 0), analysis, then the two trained readouts closest in
# held-out accuracy again with the second seed.
set -euo pipefail
mkdir -p results/logs
uv run python scripts/p2_prepare.py
uv run pytest -v tests/test_readouts.py 2>&1 | tee results/logs/p2_tests.log
for r in R0 R1 R2 R3; do
  uv run python scripts/p2_run.py --readout $r
done
uv run python scripts/p2_analyze.py
S2=$(uv run python -c "from dlmdec.common import load_config; print(load_config()['part2']['second_seed'])")
for r in $(uv run python scripts/p2_pick_second_seed.py); do
  uv run python scripts/p2_run.py --readout $r --seed $S2
done
uv run python scripts/p2_analyze.py
