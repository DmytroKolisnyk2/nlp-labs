set -x
cd /content/lab-2
uv run --frozen python -c "
from huggingface_hub import snapshot_download
for m in ('ibm-granite/granite-4.0-h-1b-base', 'ibm-granite/granite-4.0-h-1b'):
    print(snapshot_download(m))
"
uv run --frozen python scripts/part2_check_template.py | head -5
