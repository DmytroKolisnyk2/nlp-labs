#!/usr/bin/env bash
# Part 1, tasks 1 and 3: five prompts of each model; the sampler against the reference sampler.
set -euo pipefail
uv run python scripts/p1_generate.py --task smoke
uv run python scripts/p1_tests.py
