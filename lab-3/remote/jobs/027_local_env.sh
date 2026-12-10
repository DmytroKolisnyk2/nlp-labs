#!/usr/bin/env bash
# The same uv.lock environment and model/dataset cache on the pod's local disk (see local_env.sh).
set -euo pipefail
[ -d /root/hf ] || cp -a /workspace/hf /root/hf
UV_PROJECT_ENVIRONMENT=/root/venv uv sync --frozen --python 3.12
touch /root/venv_done
