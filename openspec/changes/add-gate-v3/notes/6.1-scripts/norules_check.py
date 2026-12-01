"""add-gate-v3 6.1, the no-rules replay check (supervisor's request): a handful of the pilot's v2-world jobs played
again under NO world rule (registry v2 draft entries: no fund mechanism, all-or-nothing) through the gate's own job
runner (`gate_cli.build_jobs` / `_run_job`) must reproduce EXP-0047's rows (EXP-0048's for round_robin) on every
column EXP-0047 has, so a difference between the pilot's v2-world rows and those records comes from the v3 rules
alone. Five entity_planner members (proportional and even_split deterministic, random at R = 5; from EXP-0048
round_robin and random_whole at R = 5) on the first development gate world of each sparse_wide (size, regime) cell, first episode.
Usage (from tokenomics/): python norules_check.py OUT_DIR [--horizon H] [--workers N] [--sizes 12,42]"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tokenomics.eval import gate_cli
from tokenomics.eval.registry import DEVELOPMENT, build_worlds_v2
from tokenomics.eval.roster import Roster, load_roster

REPO = Path(os.environ.get("TOKENOMICS_REPO") or Path(__file__).resolve().parents[5])  # the worker runs a copy
DRAFTS = REPO / "openspec" / "changes" / "add-gate-v3" / "drafts"
REFS = {"EXP-0047": REPO / "experiments" / "EXP-0047-registry-v2-calibration" / "episodes.csv",
        "EXP-0048": REPO / "experiments" / "EXP-0048-random-routing-diagnosis" / "artifacts" / "episodes.csv"}
KEEP = ("entity_planner/proportional", "entity_planner/even_split", "entity_planner/random",
        "entity_planner/round_robin", "entity_planner/random_whole")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--sizes", default="12,42")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pilot = load_roster(DRAFTS / "roster_v3_pilot_ep.json")
    sub = Roster(name="pilot-norules-check", replicates=pilot.replicates,
                 members=tuple(m for m in pilot.members if m.id in KEEP))
    assert len(sub.members) == len(KEEP), sub.member_ids
    reg = build_worlds_v2()
    assert reg.fund_mechanism is None and reg.partial_delivery is None
    sizes = {int(s) for s in a.sizes.split(",")}
    cells: dict[tuple[int, str], object] = {}
    for e in sorted(reg.gate_worlds(DEVELOPMENT), key=lambda e: e.id):
        if e.family == "sparse_wide" and e.size in sizes:
            cells.setdefault((e.size, e.regime), e)
    jobs = [j for e in cells.values() for j in gate_cli.build_jobs([e], sub, None, episodes_per_world=1)]
    from multiprocessing import get_context

    with ProcessPoolExecutor(max_workers=a.workers, mp_context=get_context("spawn"),
                             initializer=gate_cli._worker_init, initargs=(a.horizon, None, None)) as ex:
        rows = list(ex.map(gate_cli._run_job, jobs))
    path = out / "episodes.csv"
    path.unlink(missing_ok=True)
    for r in rows:
        gate_cli._append_row(path, r)
    keys = {(r["world"], r["episode"], r["subject"], r["replicate"]) for r in rows}
    ref: dict[tuple, dict] = {}
    for name, p in REFS.items():
        with p.open(newline="") as fh:
            for d in csv.DictReader(fh):
                k = (d["world"], d["episode"], d["subject"], d["replicate"])
                if k in keys:
                    ref.setdefault(k, {**d, "_source": name})
    with REFS["EXP-0047"].open(newline="") as fh:
        cols = [c for c in next(csv.reader(fh))]
    result = {"horizon": a.horizon, "worlds": sorted(e.id for e in cells.values()), "rows": len(rows),
              "rule_columns_in_rows": sorted({c for r in rows for c in gate_cli.RULE_COLUMNS if c in r}),
              "missing_reference": [], "equal": 0, "differ": []}
    for r in rows:
        k = (r["world"], r["episode"], r["subject"], r["replicate"])
        d = ref.get(k)
        if d is None:
            result["missing_reference"].append(list(k))
            continue
        diff = [c for c in cols if str(r.get(c, "")) != d.get(c, "")]
        if diff:
            result["differ"].append({"key": list(k), "source": d["_source"], "columns": diff})
        else:
            result["equal"] += 1
    (out / "norules_check.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: (v if k not in ("differ",) else len(v)) for k, v in result.items()}))
    ok = a.horizon != 100 or (not result["differ"] and not result["missing_reference"])
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
