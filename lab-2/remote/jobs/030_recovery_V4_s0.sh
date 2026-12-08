set -x
cd /content/lab-2
export UV_NO_SYNC=1 PYTHONUNBUFFERED=1
uv run --frozen python scripts/part1_recovery.py --variant V4 --seed 0
