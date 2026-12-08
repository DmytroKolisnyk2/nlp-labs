set -x
cd /content/lab-2
uv run --frozen python scripts/part2_sft.py --lora a --steps 20 --out results/part2/timing_a
uv run --frozen python scripts/part2_sft.py --lora b --steps 20 --out results/part2/timing_b
