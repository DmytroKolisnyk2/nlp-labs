"""Print the two trained readouts (seed 0) closest to each other in held-out accuracy (task 5d)."""

import itertools

from dlmdec.common import ROOT, load_config, read_json

s = read_json(ROOT / "results" / "part2" / "summary.json")
seed = load_config()["part2"]["seed"]
acc = {r: s[f"{r}_s{seed}"]["acc_held_out"] for r in ("R1", "R2", "R3")}
pair = min(itertools.combinations(acc, 2), key=lambda p: abs(acc[p[0]] - acc[p[1]]))
print(" ".join(pair))
