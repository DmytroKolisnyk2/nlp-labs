"""Copy files to and from a GPU machine over its Jupyter contents API (a Colab runtime or a Runpod pod).

Colab: the runtime's URL and short-lived proxy token come from the Colab API (get_runtime -> connectionInfo) and
are read from the environment variables COLAB_URL and COLAB_TOKEN. Runpod: COLAB_URL is the pod's Jupyter proxy
URL (https://<pod>-8888.proxy.runpod.net) and JUPYTER_TOKEN the Jupyter token.

    python remote/colab_sync.py up   LOCAL_FILE  content/path/on/runtime
    python remote/colab_sync.py down content/path/on/runtime  LOCAL_FILE
"""

import base64
import os
import sys
from pathlib import Path

import requests

CHUNK = 32 * 2**20


def _session():
    s = requests.Session()
    if os.environ.get("JUPYTER_TOKEN"):
        s.headers["Authorization"] = f"token {os.environ['JUPYTER_TOKEN']}"
    else:
        s.headers["X-Colab-Runtime-Proxy-Token"] = os.environ["COLAB_TOKEN"]
    return s, os.environ["COLAB_URL"].rstrip("/")


def mkdirs(s, url, remote_dir: str) -> None:
    parts = [p for p in remote_dir.strip("/").split("/") if p]
    for i in range(1, len(parts) + 1):
        path = "/".join(parts[:i])
        r = s.get(f"{url}/api/contents/{path}", params={"content": 0})
        if r.status_code == 404:
            s.put(f"{url}/api/contents/{path}", json={"type": "directory"}).raise_for_status()


def upload(local: str, remote: str) -> None:
    s, url = _session()
    mkdirs(s, url, str(Path(remote).parent))
    data = Path(local).read_bytes()
    chunks = [data[i : i + CHUNK] for i in range(0, len(data), CHUNK)] or [b""]
    for n, piece in enumerate(chunks, start=1):
        body = {"type": "file", "format": "base64", "content": base64.b64encode(piece).decode()}
        if len(chunks) > 1:
            body["chunk"] = -1 if n == len(chunks) else n
        s.put(f"{url}/api/contents/{remote}", json=body).raise_for_status()
    print(f"uploaded {local} -> {remote} ({len(data) / 2**20:.1f} MiB, {len(chunks)} chunk(s))")


def download(remote: str, local: str) -> None:
    s, url = _session()
    r = s.get(f"{url}/files/{remote}", stream=True)
    r.raise_for_status()
    Path(local).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(local, "wb") as f:
        for piece in r.iter_content(2**20):
            f.write(piece)
            n += len(piece)
    print(f"downloaded {remote} -> {local} ({n / 2**20:.1f} MiB)")


if __name__ == "__main__":
    cmd, a, b = sys.argv[1:4]
    {"up": upload, "down": download}[cmd](a, b)
