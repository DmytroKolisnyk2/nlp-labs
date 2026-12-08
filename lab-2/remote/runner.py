"""Job runner on the GPU runtime: runs every *.sh dropped into /content/queue, one at a time, in name order.

Jobs are uploaded and logs read over the runtime's HTTP contents API (remote/colab_sync.py), so the runtime
needs one start command and is driven from outside afterwards. Logs: /content/logs/<job>.log;
state: /content/logs/status.json (heartbeat every 15 s) and /content/logs/history.jsonl.
"""

import json
import os
import subprocess
import time
from pathlib import Path

QUEUE, LOGS, DONE = Path("/content/queue"), Path("/content/logs"), Path("/content/done")
for d in (QUEUE, LOGS, DONE):
    d.mkdir(parents=True, exist_ok=True)
ENV = dict(os.environ, UV_NO_SYNC="1", PYTHONUNBUFFERED="1", PYTORCH_ALLOC_CONF="expandable_segments:True")


def snapshot_results():
    """Pack results/ and runs/ into one archive after every job, so they can be fetched in one download."""
    subprocess.run("tar czf /content/results.tmp.tgz results runs 2>/dev/null; mv /content/results.tmp.tgz "
                   "/content/results.tgz", shell=True, cwd="/content/lab-2")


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
        proc = subprocess.Popen(["bash", str(job)], stdout=log, stderr=subprocess.STDOUT, cwd="/content/lab-2",
                                env=ENV)
        while proc.poll() is None:
            status(state="running", job=job.stem, seconds=round(time.time() - t0))
            time.sleep(15)
    rec = {"job": job.stem, "returncode": proc.returncode, "seconds": round(time.time() - t0),
           "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    snapshot_results()
    with open(LOGS / "history.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
