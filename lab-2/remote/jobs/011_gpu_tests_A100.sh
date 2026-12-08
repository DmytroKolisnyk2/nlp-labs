set -x
cd /content/lab-2
mkdir -p results/logs
uv run --frozen pytest -rA -q tests 2>&1 | grep -vE "Warning|warn\(" | tail -60 | tee results/logs/011_gpu_tests_A100.log
