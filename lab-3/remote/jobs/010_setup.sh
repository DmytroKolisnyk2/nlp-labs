#!/usr/bin/env bash
# Environment from uv.lock, checkpoints and datasets into the persistent volume, CPU unit tests.
set -euo pipefail
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
command -v uv || (curl -LsSf https://astral.sh/uv/install.sh | sh)
export PATH=/root/.local/bin:$PATH
uv sync --frozen --python 3.12
uv run python - <<'PY'
import torch; print("torch", torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
from huggingface_hub import snapshot_download as s
for r in ["Efficient-Large-Model/Fast_dLLM_v2_1.5B", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen3-0.6B"]:
    print(s(r, allow_patterns=["*.json", "*.py", "*.jinja", "*.safetensors", "*.txt"]))
from datasets import load_dataset as l
l("openai/gsm8k", "main"); l("openai/openai_humaneval"); l("legacy-datasets/banking77")
l("LocalLLaMA/typed-decisions", "all"); l("KSE-RESEARCH-Group/UAReviews")
PY
uv run pytest -q
