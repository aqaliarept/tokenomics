"""add-gate-v3 16.2: the staged pre-screen's estimate (R10 ruling 8), first pass + one widening, billed vCPU-h on N
workers. Seconds per job per (size, family, member) come from the packed timing (`timing.py`, or `--seconds` for a
local estimate). Every cell is assumed to read its whole first-pass budget (keep rates under r10 are low: EXP-0152
keeps 8 of 24 present gate worlds), and every cell to be thin and widened by 4 x (gates + 2).
Continuation after a stage (the share of candidates that play the next member):
- after `k5_rf5x` x makeable_split: (1 - r) x (1 - q), with r = the cell's share of EXP-0150's candidates whose
  `k5_rf5` x makeable_split fill reached the line (candidates.csv) and q = the share of present gate worlds inside the
  band with `k5_rf5` that rise above it with the expansion (EXP-0152: ws_loaded 12 6/12, 42 4/5, ws_wide 42 6/7),
  halved for one router alone;
- after `k5_rf5x` x MWW: the same share again less the deaths (none seen in EXP-0152): taken equal.
Usage: python estimate.py N timing.json [CANDIDATES_CSV]"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict

from tokenomics.eval import prescreen as p

N = int(sys.argv[1])
sec = json.load(open(sys.argv[2]))["seconds"]  # "size/family/member" -> packed seconds per job
CAND = sys.argv[3] if len(sys.argv) > 3 else (
    "/srv/research/tokenomics/experiments/EXP-0150-gate-v3-widening/artifacts/prescreen/candidates.csv")
LINE = {"calm": 0.93, "shocked": 0.88}
Q = {(12, "ws_loaded"): 6 / 12, (42, "ws_loaded"): 4 / 5, (42, "ws_wide"): 6 / 7}
SETUP_S, TAIL = 145, 1.10  # setup per launch; waves leave workers idle at their ends (EXP-0149: 8.2 vs 7.8)

hit: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
for r in csv.DictReader(open(CAND)):
    if r["played"] == "True":
        k = (r["split"], int(r["size"]), r["family"], r["regime"])
        hit[k][0] += 1
        hit[k][1] += float(r["fill_makeable_split"]) >= LINE[r["regime"]]


def per_candidate(split: str, size: int, fam: str, regime: str) -> float:
    n, h = hit[(split, size, fam, regime)]
    r = h / n if n else 0.5
    go = (1 - r) * (1 - Q[(size, fam)] / 2)
    s = lambda m: sec[f"{size}/{fam}/{m}"]  # noqa: E731
    reps = {m: n_ for (p_, o, n_), m in zip(p.R10.members, p.R10.member_ids)}
    ms, mww, rnd = p.R10.member_ids
    eps = p.R9_SELECTION_EPISODES
    return eps * (reps[ms] * s(ms) + go * reps[mww] * s(mww) + go * reps[rnd] * s(rnd))


cells = [c for g in p.plan_cells(p.SPLITS, p.SIZES, None, p.REGIMES, 1, p.R10.budget_factor) for c in g]
first = sum(min(c.budget, len(c.candidates)) * per_candidate(c.split, c.size, c.family, c.regime) for c in cells)
widen = sum(min(p.WIDEN_FACTOR * (c.target + p.R9_RESERVES), max(0, len(c.candidates) - c.budget))
            * per_candidate(c.split, c.size, c.family, c.regime) for c in cells)
longest = max(sec.values())


def billed(cpu: float) -> float:
    return (max(cpu / N, longest) * TAIL + SETUP_S) * N / 3600


doc = {"workers": N, "first_pass_cpu_h": first / 3600, "widening_cpu_h": widen / 3600,
       "first_pass_billed": billed(first), "widening_billed": billed(widen),
       "total_billed": billed(first) + billed(widen), "stop_first_s": int(1.5 * (max(first / N, longest) * TAIL)),
       "stop_widen_s": int(1.5 * (max(widen / N, longest) * TAIL))}
print(json.dumps(doc))
