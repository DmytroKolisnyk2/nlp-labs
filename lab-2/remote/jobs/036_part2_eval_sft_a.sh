set -x
cd /content/lab-2
uv run --frozen python scripts/part2_generate.py --model sft_a --adapter results/part2/sft_a/adapter
