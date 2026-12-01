"""add-gate-v3 15.2 step 2: time `ws_loaded` at 42 producers before the pre-screen (the 15.1 estimate priced it at
`ws_wide` 42's seconds). Plays the pre-screen's selection members (k5_rf5 x makeable_split R 1, x MWW R 2) on the
first 4 calm and 4 shocked development candidates of `ws_loaded` 42 and of `ws_wide` 42, first selection episode,
in one pool (same load), and writes per-family seconds per selection world-episode and their ratio r. The 15.2
estimate's ws_loaded-42 share (pre-screen 4.9 + re-pilot 8.0 compute vCPU-h of 27.6) scales by r; the run stops when
the estimate rises by more than 20%.
Usage (from tokenomics/): python time_ws_loaded42.py OUT.json --workers N"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from statistics import fmean

from tokenomics.eval import gate_cli as g
from tokenomics.eval import prescreen as p

BASE_COMPUTE, LOADED42_COMPUTE, BASE_ESTIMATE = 27.6, 4.9 + 8.0, 33.0  # notes/15.1.md (R = 2)
RISE_LIMIT = 0.20


def timed(job: dict) -> tuple[dict, float]:
    t = time.perf_counter()
    row = g.run_job(job)
    return {k: row.get(k) for k in ("world", "subject", "replicate", "dead", "units", "check")}, time.perf_counter() - t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--horizon", type=int, default=100)
    a = ap.parse_args()
    roster = p.selection_roster()
    jobs, fam_of = [], {}
    for family in ("ws_loaded", "ws_wide"):
        for regime in ("calm", "shocked"):
            cands = [d for d in p.draws("development", family, 42, regime) if d.candidate is not None][:4]
            for d in cands:
                e = p.candidate_entry("development", family, 42, regime, d)
                for j in g.build_jobs([e], roster, None, episodes_per_world=1):
                    jobs.append(j)
                    fam_of[j["world"]] = family
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("spawn"),
                             initializer=g._worker_init, initargs=(a.horizon, None, None)) as ex:
        res = list(ex.map(timed, jobs))
    failures = [r for r, _ in res if r.get("check")]
    per_we: dict[str, dict[str, float]] = {}
    for (r, s), j in zip(res, jobs):
        per_we.setdefault(fam_of[j["world"]], {}).setdefault(j["world"], 0.0)
        per_we[fam_of[j["world"]]][j["world"]] += s
    cost = {f: fmean(v.values()) for f, v in per_we.items()}
    r = cost["ws_loaded"] / cost["ws_wide"]
    compute = BASE_COMPUTE + LOADED42_COMPUTE * (r - 1)
    estimate = BASE_ESTIMATE * compute / BASE_COMPUTE
    rise = estimate / BASE_ESTIMATE - 1
    doc = {"jobs": len(jobs), "failures": failures, "seconds_per_selection_world_episode": cost, "ratio": r,
           "compute_vcpu_h": compute, "estimate_vcpu_h": estimate, "rise": rise, "limit": RISE_LIMIT,
           "decision": "stop" if rise > RISE_LIMIT or failures else "continue",
           "per_job": [{**rr, "seconds": s} for rr, s in res]}
    with open(a.out, "w") as fh:
        json.dump(doc, fh, indent=1)
    print(json.dumps({k: v for k, v in doc.items() if k != "per_job"}))
    return 0 if doc["decision"] == "continue" else 10


if __name__ == "__main__":
    sys.exit(main())
