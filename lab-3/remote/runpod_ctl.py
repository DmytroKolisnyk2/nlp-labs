"""Create, drive and remove the Runpod GPU pod; no SSH needed.

The pod runs remote/agent.py (passed in as an environment variable and started by the pod's start command), which
is reached over the Runpod HTTPS proxy at https://<pod id>-8000.proxy.runpod.net with a random token.

    python remote/runpod_ctl.py balance
    python remote/runpod_ctl.py create [--gpu "NVIDIA GeForce RTX 4090"] [--cloud COMMUNITY]
    python remote/runpod_ctl.py wait                 # until the agent answers
    python remote/runpod_ctl.py push                 # this directory (code + data, without .venv/results) to the pod
    python remote/runpod_ctl.py job remote/jobs/010_setup.sh
    python remote/runpod_ctl.py status | log NAME [N] | exec "CMD"
    python remote/runpod_ctl.py pull                 # results/ from the pod into ./results
    python remote/runpod_ctl.py stop | start | terminate

The API key is read from RUNPOD_API_KEY (any value works where a proxy injects the real key).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import secrets
import sys
import tarfile
import time
from pathlib import Path

import requests

API = "https://api.runpod.io/graphql"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATE = HERE / ".pod.json"
IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"


def gql(query: str, variables: dict | None = None) -> dict:
    r = requests.post(API, json={"query": query, "variables": variables or {}}, timeout=60,
                      headers={"Authorization": f"Bearer {os.environ.get('RUNPOD_API_KEY', 'proxy-injected')}"})
    r.raise_for_status()
    d = r.json()
    if d.get("errors"):
        sys.exit(f"Runpod API error: {json.dumps(d['errors'], indent=1)}")
    return d["data"]


def state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(st: dict) -> None:
    STATE.write_text(json.dumps(st, indent=1))


def agent(method: str, path: str, **kw):
    st = state()
    url = f"https://{st['pod_id']}-8000.proxy.runpod.net{path}"
    for attempt in range(5):
        try:
            r = requests.request(method, url, headers={"X-Token": st["token"]}, timeout=kw.pop("timeout", 120), **kw)
            if r.status_code in (502, 503, 504):
                raise requests.ConnectionError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if attempt == 4:
                raise
            time.sleep(3 * (attempt + 1))


def cmd_balance(_):
    me = gql("query { myself { clientBalance currentSpendPerHr pods { id name desiredStatus costPerHr "
             "runtime { uptimeInSeconds } } } }")["myself"]
    print(json.dumps(me, indent=1))


def cmd_create(a):
    if state().get("pod_id"):
        sys.exit(f"a pod is already tracked in {STATE}; terminate it first")
    token = secrets.token_urlsafe(24)
    agent_b64 = base64.b64encode((HERE / "agent.py").read_bytes()).decode()
    inp = {
        "cloudType": a.cloud, "gpuCount": 1, "gpuTypeId": a.gpu, "name": "ai500-lab3",
        "imageName": a.image, "containerDiskInGb": a.disk, "volumeInGb": a.volume, "volumeMountPath": "/workspace",
        "minVcpuCount": a.vcpu, "minMemoryInGb": a.mem, "ports": "8000/http",
        "dockerArgs": "bash -c 'echo $AGENT_B64 | base64 -d > /agent.py && exec python3 /agent.py'",
        "env": [{"key": "AGENT_B64", "value": agent_b64}, {"key": "AGENT_TOKEN", "value": token}],
    }
    q = """mutation($input: PodFindAndDeployOnDemandInput) {
      podFindAndDeployOnDemand(input: $input) { id costPerHr machine { gpuDisplayName location } } }"""
    pod = gql(q, {"input": inp})["podFindAndDeployOnDemand"]
    save({"pod_id": pod["id"], "token": token, "cost_per_hr": pod["costPerHr"], "gpu": pod["machine"]["gpuDisplayName"],
          "created": time.strftime("%Y-%m-%d %H:%M:%S")})
    print(json.dumps(pod, indent=1))


def cmd_wait(_):
    t0 = time.time()
    while time.time() - t0 < 900:
        try:
            r = requests.get(f"https://{state()['pod_id']}-8000.proxy.runpod.net/status",
                             headers={"X-Token": state()["token"]}, timeout=20)
            if r.ok:
                print("agent up after", round(time.time() - t0), "s:", r.json()["state"])
                return
        except requests.RequestException:
            pass
        time.sleep(10)
    sys.exit("agent did not answer in 15 min")


def _tar(paths_filter) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        tf.add(ROOT, arcname="lab-3", filter=paths_filter)
    return buf.getvalue()


def cmd_push(_):
    skip = {".venv", "results", "__pycache__", ".pytest_cache", ".pod.json", "checkpoints"}

    def flt(ti):
        parts = Path(ti.name).parts
        return None if any(p in skip for p in parts[1:]) else ti

    data = _tar(flt)
    agent("POST", "/file", params={"path": "/workspace/lab-3.tgz"}, data=data, timeout=300)
    r = agent("POST", "/exec", data=json.dumps({"cmd": "mkdir -p lab-3/results && tar xzf lab-3.tgz && ls lab-3"}))
    print(len(data) // 1024, "KiB pushed;", r.json()["out"].split())


def cmd_job(a):
    name = Path(a.script).stem
    print(agent("POST", "/job", params={"name": name}, data=Path(a.script).read_bytes()).json())


def cmd_status(_):
    print(json.dumps(agent("GET", "/status").json(), indent=1))


def cmd_log(a):
    print(agent("GET", "/log", params={"job": a.name, "n": a.n}).text)


def cmd_exec(a):
    r = agent("POST", "/exec", data=json.dumps({"cmd": a.command})).json()
    print(r["out"], r["err"], f"[rc {r['rc']}]")


def cmd_pull(_):
    agent("POST", "/exec", data=json.dumps({"cmd": "cd lab-3 && tar czf /workspace/results_now.tgz results"}))
    data = agent("GET", "/file", params={"path": "/workspace/results_now.tgz"}, timeout=600).content
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        tf.extractall(ROOT, filter="data")
    print(len(data) // 1024, "KiB of results pulled")


def _pod_mut(name: str):
    q = f'mutation {{ {name}(input: {{podId: "{state()["pod_id"]}"}}) {{ id desiredStatus }} }}'
    print(gql(q))


def cmd_stop(_):
    _pod_mut("podStop")


def cmd_start(_):
    q = f'mutation {{ podResume(input: {{podId: "{state()["pod_id"]}", gpuCount: 1}}) {{ id desiredStatus }} }}'
    print(gql(q))


def cmd_terminate(_):
    q = f'mutation {{ podTerminate(input: {{podId: "{state()["pod_id"]}"}}) }}'
    print(gql(q))
    st = state()
    st["terminated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (HERE / f".pod_{st['pod_id']}.json").write_text(json.dumps(st, indent=1))
    STATE.unlink()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("balance")
    c = sub.add_parser("create")
    c.add_argument("--gpu", default="NVIDIA GeForce RTX 4090")
    c.add_argument("--cloud", default="COMMUNITY")
    c.add_argument("--image", default=IMAGE)
    c.add_argument("--disk", type=int, default=40)
    c.add_argument("--volume", type=int, default=40)
    c.add_argument("--vcpu", type=int, default=4)
    c.add_argument("--mem", type=int, default=16)
    for n in ("wait", "push", "status", "pull", "stop", "start", "terminate"):
        sub.add_parser(n)
    j = sub.add_parser("job")
    j.add_argument("script")
    lg = sub.add_parser("log")
    lg.add_argument("name")
    lg.add_argument("n", nargs="?", default=40)
    e = sub.add_parser("exec")
    e.add_argument("command")
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
