"""add-gate-v3 16.2: the widening's estimate from the first pass as it ran (measured continuation): per thin cell
(short of gates or of 2 reserves) 4 x (gates + 2) more candidates at that cell's mean measured cost per read candidate
(its rows x packed seconds per job of timing.json). Usage: python widen_estimate.py N PRESCREEN_DIR timing.json"""

from __future__ import annotations

import csv
import json
import sys

from tokenomics.eval import prescreen as p

N, D, T = int(sys.argv[1]), sys.argv[2], sys.argv[3]
sec = json.load(open(T))["seconds"]
sel = json.load(open(f"{D}/selection.json"))
cost: dict[str, float] = {}
for r in csv.DictReader(open(f"{D}/episodes.csv")):
    fam = r["world"].split("-")[2]
    cost[r["world"]] = cost.get(r["world"], 0.0) + sec[f"{r['size']}/{fam}/{r['subject']}"]
cpu, thin = 0.0, []
first = sum(cost.values())
for c in sel["cells"]:
    if not (c["short_gates"] or len(c["reserves"]) < p.R9_RESERVES):
        continue
    pre = f"pre-{c['split'][:3]}-{c['family']}-{c['size']}-{c['regime']}-c"
    mine = [v for w, v in cost.items() if w.startswith(pre)]
    per = sum(mine) / len(mine) if mine else 0.0
    n = p.WIDEN_FACTOR * (c["target_gates"] + p.R9_RESERVES)
    cpu += n * per
    thin.append(f"{c['split']}/{c['family']}/{c['size']}/{c['regime']}")
longest = max(sec.values())
wall = max(cpu / N, longest if cpu else 0.0) * 1.10
print(json.dumps({"first_pass_cpu_h_measured": first / 3600, "thin": thin, "widening_cpu_h": cpu / 3600,
                  "widening_billed": (wall + 145) * N / 3600 if cpu else 0.0, "stop_widen_s": int(1.5 * wall) + 60}))
