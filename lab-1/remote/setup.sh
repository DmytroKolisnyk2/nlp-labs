#!/usr/bin/env bash
set -euo pipefail
cd /workspace/lab-1
export PATH=$HOME/.local/bin:$PATH HF_HOME=/workspace/hf
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --frozen
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"
uv run python -c "from huggingface_hub import snapshot_download; print(snapshot_download('utter-project/EuroMoE-2.6B-A0.6B-2512'))"
uv run pytest -q
