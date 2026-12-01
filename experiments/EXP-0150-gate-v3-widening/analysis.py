"""EXP-0150 (add-gate-v3 15.4) tables from the pulled worker directory. Standard library only; writes `analysis.json`
and prints it.

- **Widening, per thin cell** (EXP-0149's six): candidates used before / after, extra candidates played, kept among
  them, gates and reserves before / after, still short; the lock chain (new sha256 beside `acaa60c4…`); the two
  reports for the director (`gate_to_reserve`, `short_42_sibling_spare`).
- **Timing probe** (`timing_probe.jsonl`): seconds per member and per class member at horizon 100, per family × size,
  failures, deaths.
- **The director's flag (ii):** on each 42-producer world-episode the probe played, the member with the most units
  among the probe's members; whether a `k5_rf5` member other than the two fixed selection members
  (`makeable_split`, `makeable_weighted_whole`) has the most units there. The probe plays only its class members
  (`k5_rf5` × round_robin / makeable_weighted_whole / proportional / makeable_split), one episode per world.
Usage: python analysis.py"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
OLD = HERE.parent / "EXP-0149-gate-v3-prescreen" / "artifacts" / "prescreen" / "selection.json"
K5 = "entity_planner_buyahead_k5_rf5"
FIXED = {f"{K5}/makeable_split", f"{K5}/makeable_weighted_whole"}


def key(c: dict) -> tuple:
    return c["split"], c["family"], c["size"], c["regime"]


def main() -> int:
    old = {key(c): c for c in json.loads(OLD.read_text())["cells"]}
    new_doc = json.loads((ART / "prescreen" / "selection.json").read_text())
    lock = json.loads((ART / "prescreen" / "selection_lock.json").read_text())
    spec = json.loads((ART / "prescreen" / "spec.json").read_text())
    out: dict = {"lock": {"selection_sha256": lock["selection_sha256"], "extends": lock["extends"]},
                 "widening": spec["widenings"][-1], "cells": []}
    for c in new_doc["cells"]:
        o = old[key(c)]
        if not c.get("widened_by") and c["candidates_used"] == o["candidates_used"]:
            continue
        ids_old = {x["candidate"] for x in o["gates"] + o["reserves"]}
        out["cells"].append({
            "cell": "/".join(map(str, key(c))), "target_gates": c["target_gates"],
            "used_before": o["candidates_used"], "used_after": c["candidates_used"],
            "extra_budget_played": c.get("widened_by", 0), "extra_read_until_filled": c["candidates_used"] - o["candidates_used"],
            "kept_new": [x["candidate"] for x in c["gates"] + c["reserves"] if x["candidate"] not in ids_old],
            "gates": [len(o["gates"]), len(c["gates"])], "reserves": [len(o["reserves"]), len(c["reserves"])],
            "short_after": [c["short_gates"], c["short_reserves"]], "decided": c["decided"]})
    rows = [json.loads(ln) for ln in (ART / "timing_probe.jsonl").read_text().splitlines() if ln.strip()]
    ok = [r for r in rows if r["failure"] is None and r["horizon"] == 100]
    by_member: dict = defaultdict(list)
    by_cell: dict = defaultdict(list)
    for r in ok:
        by_member[(r["family"], r["size"], r["member"])].append(r["seconds"])
        by_cell[(r["family"], r["size"])].append(r["seconds"])
    out["probe"] = {"rows": len(rows), "failures": [r for r in rows if r["failure"] is not None],
                    "dead": sum(bool(r["dead"]) for r in ok),
                    "per_cell": {f"{f} {s}": {"jobs": len(v), "mean_s": fmean(v), "max_s": max(v), "cpu_s": sum(v)}
                                 for (f, s), v in sorted(by_cell.items())},
                    "per_member": {f"{f} {s} {m}": {"mean_s": fmean(v), "median_s": median(v), "max_s": max(v)}
                                   for (f, s, m), v in sorted(by_member.items())}}
    we: dict = defaultdict(dict)
    for r in ok:
        if r["size"] == 42:
            we[(r["world"], r["episode"])][r["member"]] = r["units"]
    top = []
    for (w, ep), mem in sorted(we.items()):
        best = max(mem.values())
        winners = sorted(m for m, u in mem.items() if u == best)
        top.append({"world": w, "episode": ep, "best_units": best, "winners": winners,
                    "k5_other_wins": [m for m in winners if m.startswith(K5 + "/") and m not in FIXED]})
    out["k5_at_42"] = {"world_episodes": len(top), "k5_members_played": sorted(
        {m for mem in we.values() for m in mem if m.startswith(K5 + "/")}),
        "fires": [t for t in top if t["k5_other_wins"]], "winners": top}
    (HERE / "analysis.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "k5_at_42"} | {
        "k5_at_42": {k: v for k, v in out["k5_at_42"].items() if k != "winners"}}, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
