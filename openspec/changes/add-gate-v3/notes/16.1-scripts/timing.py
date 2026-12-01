"""add-gate-v3 16.1: price the forced arm by timing. One world per (size, family) of the diagnostic's world set (the
first by id), its first episode, every member (both arms x both routers, replicate 0), horizon 100, copied until every
worker is busy, so the seconds are packed seconds as the run plays them (the first run's version timed each job alone
and priced MWW as `makeable_split`: its stop was 1.75 x short, EXP-0152); then the run's compute from the mean packed
seconds per (size, family, member) and its wall on N workers.
Usage (from tokenomics/): python timing.py N OUT.json [HORIZON (a local smoke only)]"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from tokenomics.eval import expansion_diagnostic as ed
from tokenomics.eval import gate_cli as g
from tokenomics.eval.registry import load_registry


HORIZON = int(sys.argv[3]) if len(sys.argv) > 3 else ed.HORIZON


def timed(job: dict) -> tuple[str, float, str]:
    g._worker_init(HORIZON, None, None)
    ed.register()
    t = time.perf_counter()
    row = ed.run_job(job)
    return job["subject"], time.perf_counter() - t, row.get("units", "FAILED")


def main() -> None:
    n, out = int(sys.argv[1]), sys.argv[2]
    ed.register()
    reg = load_registry(ed.REGISTRY)
    ws = ed.worlds(reg)
    pick = {}
    for e in sorted(ws, key=lambda e: e.id):
        pick.setdefault((e.size, e.family), e)
    probe = ed.roster(1)
    once = [j for e in pick.values() for j in g.build_jobs([e], probe, None)
            if j["episode"] == e.episode_seeds[0] and j["replicate"] == 0]
    jobs = once * -(-n // len(once))  # packed: at least one job per worker
    with ProcessPoolExecutor(n) as ex:
        res = list(ex.map(timed, jobs))
    acc: dict[tuple, list[float]] = {}
    for j, (subj, s, units) in zip(jobs, res):
        if units == "FAILED":
            raise SystemExit(f"timing job failed: {j['world']} {subj}")
        acc.setdefault((j["size"], reg.entry(j["world"]).family, subj), []).append(s)
    sec = {k: sum(v) / len(v) for k, v in acc.items()}
    full = [j for j in g.build_jobs(ws, ed.roster(), None)
            if j["episode"] in reg.entry(j["world"]).episode_seeds[:ed.EPISODES]]
    cost = [sec[(j["size"], reg.entry(j["world"]).family, j["subject"])] for j in full]
    wall = max(sum(cost) / n, max(cost))
    doc = {"seconds": {f"{s}/{f}/{p}": round(v, 2) for (s, f, p), v in sorted(sec.items())},
           "ratio_forced_over_as_is": {f"{s}/{f}/{o}": round(sec[(s, f, f"{ed.FORCED}/{o}")] /
                                                              sec[(s, f, f"{ed.K5}/{o}")], 3)
                                       for (s, f, p) in sec if p.startswith(ed.K5 + "/") for o in [p.split("/")[1]]},
           "packed_jobs": len(jobs),
           "jobs": len(full), "compute_cpu_s": round(sum(cost)), "workers": n, "wall_s": round(wall),
           "stop_s": round(1.5 * wall), "billed_vcpu_h_at_wall": round(wall * n / 3600, 3)}
    json.dump(doc, open(out, "w"), indent=1)
    print(json.dumps(doc))


if __name__ == "__main__":
    main()
