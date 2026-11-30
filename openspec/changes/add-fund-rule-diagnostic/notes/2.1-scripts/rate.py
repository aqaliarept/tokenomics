"""Measured-vs-estimated rate of the read so far (run from the EXP dir)."""
import json
from collections import Counter
s = json.load(open("sizes.json")); total = s["estimate"]["cpu_seconds_total"]
t = json.load(open("artifacts/timing/timing.json"))["seconds"]
est = meas = 0.0; c = Counter()
for line in open("artifacts/run/rows.live.jsonl"):
    r = json.loads(line); tt = t[str(r["size"])][r["arm"]][r["fd_rule"]]
    twin = r.get("fd_reference") == "twin"
    est += tt["observed"] + (tt["plain"] if twin else 0)
    meas += float(r["fd_play_seconds"]) + float(r.get("fd_twin_seconds") or 0); c[(r["size"], r["arm"])] += 1
print(sum(c.values()), dict(c)); print("est done", round(est), "of", round(total), "meas", round(meas),
      "ratio", round(meas / est, 3), "projected CPU-s", round(total - est + meas))
