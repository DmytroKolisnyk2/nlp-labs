#!/usr/bin/env bash
# Environment on a Colab GPU runtime (or any Linux x86_64 machine with a CUDA 12 driver):
# Python 3.12 + the exact packages of uv.lock, including the prebuilt mamba-ssm / causal-conv1d wheels
# (torch 2.10, CUDA 12, cxx11 ABI). Colab's own Python/torch are not used.
set -euo pipefail
cd "$(dirname "$0")/.."

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
nvcc --version | tail -2 || echo "no nvcc (not needed: the kernels come as prebuilt wheels)"
python3 -c "import torch; print('Colab system torch', torch.__version__, torch.version.cuda)" || true

pip install -q uv
export UV_LINK_MODE=copy
uv sync --frozen --python 3.12
uv run --frozen python - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "device", torch.cuda.get_device_name(0))
import selective_scan_cuda, causal_conv1d_cuda  # the CUDA extensions themselves
from selssm import kernels
print(kernels.status())
print(kernels.transformers_mamba_paths())  # informational
EOF
