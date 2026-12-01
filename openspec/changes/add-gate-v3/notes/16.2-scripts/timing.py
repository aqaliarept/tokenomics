"""add-gate-v3 16.2: packed timing of the pre-screen's members (the 16.1 pricing lesson). One candidate per (size,
family) of the development streams (the first candidate), every selection job of all three r10 members, horizon 100,
copied until every worker is busy; mean seconds per job per (size, family, member) -> OUT (the `seconds` map
estimate.py reads). Usage (from tokenomics/): python timing.py N OUT.json"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from tokenomics.eval import gate_cli as g
from tokenomics.eval import prescreen as p


def timed(job: dict) -> tuple[str, float, str]:
    g._worker_init(100, None, None)
    t = time.perf_counter()
    row = g.run_job(job)
    return job["subject"], time.perf_counter() - t, row.get("units", "FAILED")


def main() -> None:
    n, out = int(sys.argv[1]), sys.argv[2]
    once = []
    for size in p.SIZES:
        for fam in __import__("tokenomics.eval.registry", fromlist=["r9_families"]).r9_families(size):
            d = next(x for x in p.draws("development", fam, size, "calm") if x.candidate is not None)
            e = p.candidate_entry("development", fam, size, "calm", d)
            once += [j | {"_key": f"{size}/{fam}/{j['subject']}"} for j in p.selection_jobs(e, "r10")]
    jobs = once * -(-n // len(once))
    with ProcessPoolExecutor(n) as ex:
        res = list(ex.map(timed, [{k: v for k, v in j.items() if k != "_key"} for j in jobs]))
    acc: dict[str, list[float]] = {}
    for j, (subj, s, units) in zip(jobs, res):
        if units == "FAILED":
            raise SystemExit(f"timing job failed: {j['world']} {subj}")
        acc.setdefault(j["_key"], []).append(s)
    doc = {"seconds": {k: sum(v) / len(v) for k, v in sorted(acc.items())}, "packed_jobs": len(jobs), "workers": n}
    json.dump(doc, open(out, "w"), indent=1)
    print(json.dumps(doc))


if __name__ == "__main__":
    main()
