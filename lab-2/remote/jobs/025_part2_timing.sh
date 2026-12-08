set -x
cd /content/lab-2
export UV_NO_SYNC=1 PYTHONUNBUFFERED=1
uv run --frozen python scripts/part2_sft.py --lora a --steps 20 --out results/part2/timing_a
uv run --frozen python scripts/part2_sft.py --lora b --steps 20 --out results/part2/timing_b
uv run --frozen python scripts/part2_generate.py --model base --tasks val,ifeval --ifeval_limit 32 --gen_batch 16 --out results/part2/gen_timing_b16
uv run --frozen python scripts/part2_generate.py --model base --tasks ifeval --ifeval_limit 64 --gen_batch 64 --out results/part2/gen_timing_b64
