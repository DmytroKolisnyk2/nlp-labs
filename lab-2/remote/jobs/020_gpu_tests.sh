cd /content/lab-2
export UV_NO_SYNC=1 PYTHONUNBUFFERED=1
uv run --frozen pytest -rA -q tests 2>&1 | grep -vE "Warning|warn\(" | tail -60
