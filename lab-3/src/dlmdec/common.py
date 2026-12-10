"""Small helpers shared by the scripts."""

from __future__ import annotations

import json
import os
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = ROOT / "config.yaml") -> dict:
    return yaml.safe_load(open(path))


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str))


def read_json(path):
    return json.loads(Path(path).read_text())


def _open(path, mode):
    import gzip

    return gzip.open(path, mode + "t") if str(path).endswith(".gz") else open(path, mode)


def write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")


def read_jsonl(path) -> list[dict]:
    with _open(path, "r") as f:
        return [json.loads(line) for line in f]


def gpu_info() -> dict:
    if not torch.cuda.is_available():
        return {"device": "cpu"}
    p = torch.cuda.get_device_properties(0)
    info = {"device": p.name, "memory_gb": round(p.total_memory / 2**30, 1), "capability": f"{p.major}.{p.minor}"}
    try:
        info["driver"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True
        ).stdout.strip()
    except Exception:
        pass
    return info


def git_rev() -> str | None:
    rev = os.environ.get("DLMDEC_GIT_REV")
    if rev:
        return rev
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=ROOT).stdout.strip() or None
    except Exception:
        return None


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
