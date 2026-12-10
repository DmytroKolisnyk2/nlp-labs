"""Job agent on the GPU pod: a small HTTP server (standard library only) behind the Runpod HTTPS proxy.

Started by the pod's start command (see runpod_ctl.py). Every request needs the header `X-Token: $AGENT_TOKEN`.

    GET  /status                    state of the runner, current job, finished jobs
    GET  /log?job=NAME&n=40         last n lines of a job log
    GET  /file?path=P               download a file
    POST /file?path=P               upload a file (request body)
    POST /exec   {"cmd": "..."}     run a short shell command (60 s) and return its output
    POST /job?name=NAME             enqueue a shell script (request body); jobs run one at a time in name order

Jobs run from /workspace/lab-3 with their output in /workspace/logs/NAME.log; after every job results/ is packed
into /workspace/results.tgz.
"""

import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

W = Path("/workspace")
QUEUE, LOGS, DONE = W / "queue", W / "logs", W / "done"
for d in (QUEUE, LOGS, DONE):
    d.mkdir(parents=True, exist_ok=True)
TOKEN = os.environ["AGENT_TOKEN"]
STATE = {"state": "idle", "job": None, "started": None}
ENV = dict(os.environ, PYTHONUNBUFFERED="1", HF_HOME="/workspace/hf", UV_LINK_MODE="copy",
           PATH=f"/root/.local/bin:{os.environ.get('PATH', '')}", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
ENV.pop("AGENT_B64", None)
ENV.pop("AGENT_TOKEN", None)


def runner():
    while True:
        jobs = sorted(QUEUE.glob("*.sh"))
        if not jobs:
            STATE.update(state="idle", job=None, started=None)
            time.sleep(5)
            continue
        job = DONE / jobs[0].name
        jobs[0].rename(job)
        STATE.update(state="running", job=job.stem, started=time.time())
        t0 = time.time()
        with open(LOGS / f"{job.stem}.log", "w") as log:
            rc = subprocess.run(["bash", str(job)], stdout=log, stderr=subprocess.STDOUT, cwd=W / "lab-3", env=ENV).returncode
        subprocess.run("tar czf /workspace/results.tmp.tgz results && mv /workspace/results.tmp.tgz /workspace/results.tgz",
                       shell=True, cwd=W / "lab-3")
        with open(LOGS / "history.jsonl", "a") as f:
            f.write(json.dumps({"job": job.stem, "returncode": rc, "seconds": round(time.time() - t0),
                                "finished": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")


class H(BaseHTTPRequestHandler):
    def _ok(self, body, ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _auth(self):
        if self.headers.get("X-Token") != TOKEN:
            self.send_error(403)
            return False
        return True

    def _q(self):
        u = urlparse(self.path)
        return u.path, {k: v[0] for k, v in parse_qs(u.query).items()}

    def _body(self):
        return self.rfile.read(int(self.headers.get("Content-Length", 0)))

    def do_GET(self):
        if not self._auth():
            return
        path, q = self._q()
        if path == "/status":
            hist = []
            if (LOGS / "history.jsonl").exists():
                hist = [json.loads(x) for x in (LOGS / "history.jsonl").read_text().splitlines()]
            st = dict(STATE, queue=[p.stem for p in sorted(QUEUE.glob("*.sh"))], history=hist[-30:])
            if st["started"]:
                st["running_seconds"] = round(time.time() - st["started"])
            return self._ok(st)
        if path == "/log":
            f = LOGS / f"{q['job']}.log"
            lines = f.read_text(errors="replace").splitlines() if f.exists() else ["(no log)"]
            return self._ok("\n".join(lines[-int(q.get("n", 40)):]), "text/plain")
        if path == "/file":
            f = Path(q["path"])
            if not f.is_file():
                return self.send_error(404)
            return self._ok(f.read_bytes(), "application/octet-stream")
        self.send_error(404)

    def do_POST(self):
        if not self._auth():
            return
        path, q = self._q()
        if path == "/file":
            f = Path(q["path"])
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(self._body())
            return self._ok({"written": str(f), "bytes": f.stat().st_size})
        if path == "/exec":
            cmd = json.loads(self._body())["cmd"]
            try:
                r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60, env=ENV, cwd=W)
                return self._ok({"rc": r.returncode, "out": r.stdout[-20000:], "err": r.stderr[-5000:]})
            except subprocess.TimeoutExpired:
                return self._ok({"rc": -1, "out": "", "err": "timeout"})
        if path == "/job":
            (QUEUE / f"{q['name']}.sh").write_bytes(self._body())
            return self._ok({"queued": q["name"]})
        self.send_error(404)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    threading.Thread(target=runner, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", 8000), H).serve_forever()
