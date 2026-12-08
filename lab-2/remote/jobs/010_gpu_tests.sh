set -x
cd /content/lab-2
uv run --frozen pytest -rA -q tests 2>&1 | grep -vE "Warning|warn\(" | tail -60
