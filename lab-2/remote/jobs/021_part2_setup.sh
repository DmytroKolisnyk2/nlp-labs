set -x
cd /content/lab-2
export UV_NO_SYNC=1 PYTHONUNBUFFERED=1
tar xzf /content/part2_bundle.tgz -C /content/lab-2
uv run --frozen python -c "
from huggingface_hub import snapshot_download
for m in ('ibm-granite/granite-4.0-h-1b-base', 'ibm-granite/granite-4.0-h-1b'):
    print(snapshot_download(m))
"
uv run --frozen pytest -q tests/test_chat.py 2>&1 | tail -3
uv run --frozen python scripts/part2_check_template.py | head -5
