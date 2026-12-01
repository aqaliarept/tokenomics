"""add-gate-v3 16.1: price the forced arm by timing. One world per (size, family) of the diagnostic's world set (the
first by id), its first episode, `k5_rf5` and `diag_k5_exp` with `makeable_split`, horizon 100, all side by side; then
the run's compute from these seconds (MWW priced as `makeable_split`) and its wall on N workers.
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
    probe = type(probe)(name=probe.name, replicates=1,
                        members=tuple(m for m in probe.members if m.ordering == "makeable_split"))
    jobs = [j for e in pick.values() for j in g.build_jobs([e], probe, None)
            if j["episode"] == e.episode_seeds[0]]
    with ProcessPoolExecutor(min(n, len(jobs))) as ex:
        res = list(ex.map(timed, jobs))
    sec = {}
    for j, (subj, s, units) in zip(jobs, res):
        if units == "FAILED":
            raise SystemExit(f"timing job failed: {j['world']} {subj}")
        sec[(j["size"], reg.entry(j["world"]).family, subj.split("/")[0])] = s
    full = [j for j in g.build_jobs(ws, ed.roster(), None)
            if j["episode"] in reg.entry(j["world"]).episode_seeds[:ed.EPISODES]]
    cost = [sec[(j["size"], reg.entry(j["world"]).family, j["producing"])] for j in full]
    wall = max(sum(cost) / n, max(cost))
    doc = {"seconds": {f"{s}/{f}/{p}": round(v, 2) for (s, f, p), v in sorted(sec.items())},
           "ratio_forced_over_as_is": {f"{s}/{f}": round(sec[(s, f, ed.FORCED)] / sec[(s, f, ed.K5)], 3)
                                       for (s, f, p) in sec if p == ed.K5},
           "jobs": len(full), "compute_cpu_s": round(sum(cost)), "workers": n, "wall_s": round(wall),
           "stop_s": round(1.5 * wall), "billed_vcpu_h_at_wall": round(wall * n / 3600, 3)}
    json.dump(doc, open(out, "w"), indent=1)
    print(json.dumps(doc))


if __name__ == "__main__":
    main()
