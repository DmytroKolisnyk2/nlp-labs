set -x
cd /content/lab-2
export UV_NO_SYNC=1 PYTHONUNBUFFERED=1
uv run --frozen pytest -q -rs tests 2>&1 | tail -40
uv run --frozen python scripts/part1_zeroshot.py
uv run --frozen python scripts/part1_recovery.py --variant V1 --seed 0 --steps 30 --out runs/timing
