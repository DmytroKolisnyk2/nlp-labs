set -x
cd /content/lab-2
uv run --frozen python scripts/part1_recovery.py --variant V1 --seed 0 --steps 30 --out runs/timing
