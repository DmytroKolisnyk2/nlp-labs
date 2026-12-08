"""Job runner on the GPU runtime: runs every *.sh dropped into /content/queue, one at a time, in name order.

Jobs are uploaded and logs read over the runtime's HTTP contents API (remote/colab_sync.py), so the runtime
needs one start command and is driven from outside afterwards. Logs: /content/logs/<job>.log;
state: /content/logs/status.json (heartbeat every 15 s) and /content/logs/history.jsonl.
"""

import json
import subprocess
import time
from pathlib import Path

QUEUE, LOGS, DONE = Path("/content/queue"), Path("/content/logs"), Path("/content/done")
for d in (QUEUE, LOGS, DONE):
    d.mkdir(parents=True, exist_ok=True)


def status(**kw):
    (LOGS / "status.json").write_text(json.dumps(dict(kw, heartbeat=time.strftime("%Y-%m-%d %H:%M:%S"))))


while True:
    jobs = sorted(QUEUE.glob("*.sh"))
    if not jobs:
        status(state="idle")
        time.sleep(15)
        continue
    job = DONE / jobs[0].name
    jobs[0].rename(job)
    t0 = time.time()
    with open(LOGS / f"{job.stem}.log", "w") as log:
        proc = subprocess.Popen(["bash", str(job)], stdout=log, stderr=subprocess.STDOUT, cwd="/content/lab-2")
        while proc.poll() is None:
            status(state="running", job=job.stem, seconds=round(time.time() - t0))
            time.sleep(15)
    rec = {"job": job.stem, "returncode": proc.returncode, "seconds": round(time.time() - t0),
           "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(LOGS / "history.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
