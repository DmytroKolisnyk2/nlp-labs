set -x
cd /content/lab-2
mkdir -p results/logs
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
uv run --frozen pytest -rA -q tests 2>&1 | grep -vE "Warning|warn\(" | tail -60 | tee results/logs/013_gpu_tests_RTX4090.log
