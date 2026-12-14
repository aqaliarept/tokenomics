"""add-gate-v4 3.2: the preview's reading (ruling 2), from its two dry reports' rows alone (no play).

Per size and regime (gate worlds of the v4 draft):
- the candidate's units ratio twice: against the best of all the preview's members (ratio A, D8's line reads it) and
  against the best of its deterministic members only (ratio B); the worlds the candidate loses (world ratio < 1);
- the paired guards under the working-capacity measure (ADR-0077) with the projection beside them, the full-order
  ratio, and the overlap section (with / without the overlap worlds), each from `gate.compute_report`;
- the coverage of v3's baseline setters (EXP-0154, pre-stated in notes/3.2.md);
- D8's line on ratio A (12 producers: calm >= 1.05 and shocked >= 1.10; 42 producers: within 0.03 of them), a cell
  that passes on one ratio and fails on the other named;
- the headroom pre-check (ruling 1.3): per family and size the median over gate worlds of the best fill among the
  preview's members (per world-episode the largest member fill = fulfilled / ordered units, world = mean over its
  episodes), the worlds at or above the registry's saturation ceiling, and the exit-3 flag (a median at or above it).

    python read_preview.py --report REP12 --report REP42 --out reading.json"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import replace
from pathlib import Path

from tokenomics.eval import gate as G
from tokenomics.eval import gate_cli as g
from tokenomics.eval.gate import params_from_dict
from tokenomics.eval.roster import roster_from_dict

LINE_42_SLACK = 0.03  # D8: the 42-producer cells pass within 0.03 of the margins
SATURATION = 0.95  # the registry's saturation ceiling (`worlds_v4_draft.json`)
COVERAGE = {"12:calm": 0.75, "12:shocked": 0.95, "42:calm": 1.00, "42:shocked": 1.00}  # notes/3.1.md, EXP-0154


def _cells(rep: G.GateReport) -> dict[str, dict]:
    out = {}
    for r in rep.regimes:
        ws = [w for w in rep.worlds if w.world in set(r.worlds)]
        out[f"{r.size}:{r.regime}"] = {
            "worlds": len(r.worlds), "ratio": r.mean_ratio, "margin": r.margin,
            "losing_worlds": sorted(w.world for w in ws if w.ratio is not None and w.ratio < G.NO_LOSING_FLOOR),
            "run_down_ratio": r.run_down_ratio, "worst_fill_ratio": r.worst_fill_ratio,
            "projected_ratio": r.projected_ratio, "full_orders_ratio": r.full_orders_ratio,
            "deaths": sum(w.deaths for w in ws)}
    return out


def read_report(out: Path) -> dict:
    spec = json.loads((out / "spec.json").read_text())
    pins = spec["pins"]
    roster = roster_from_dict(spec["roster"])
    params = params_from_dict(spec["side_effect_params"])
    rows = g.read_rows(out / "episodes.csv")
    sizes = sorted({r.size for r in rows})
    fam = g.grid_families(pins["grid"])
    kw = dict(gate_sizes=sizes, world_family=fam, guard_worlds=g.grid_guards(pins["grid"]),
              overlap_worlds=pins.get("overlap_worlds", ()))
    a = G.compute_report(rows, roster, params, pins["registry_version"], **kw)
    det = replace(roster, members=tuple(m for m in roster.members if not m.random))
    keep = set(det.member_ids) | {G.CANDIDATE, G.TWIN}
    b = G.compute_report([r for r in rows if r.subject in keep], det, params, pins["registry_version"], **kw)
    cells_a, cells_b = _cells(a), _cells(b)
    cells = {}
    for k, ca in cells_a.items():
        size, regime = k.split(":")
        line = G.MARGINS[regime] - (LINE_42_SLACK if size == "42" else 0.0)
        pa = ca["ratio"] is not None and ca["ratio"] >= line
        pb = cells_b[k]["ratio"] is not None and cells_b[k]["ratio"] >= line
        cells[k] = {**ca, "ratio_deterministic": cells_b[k]["ratio"],
                    "losing_worlds_deterministic": cells_b[k]["losing_worlds"], "coverage": COVERAGE.get(k),
                    "line": line, "passes": pa, "passes_deterministic": pb, "split": pa != pb}
    # headroom pre-check: the members' best fill (candidate and twins excluded)
    best: dict[str, dict[int, float]] = {}
    for r in rows:
        if r.subject in (G.CANDIDATE, G.TWIN) or not r.ordered_units:
            continue
        f = r.fulfilled_units / r.ordered_units  # type: ignore[operator]
        ep = best.setdefault(r.world, {})
        ep[r.episode] = max(ep.get(r.episode, 0.0), f)
    worlds = {w: statistics.fmean(eps.values()) for w, eps in best.items()}
    head = {}
    for f_ in sorted(set(fam.values())):
        for size in sizes:
            ws = {w: v for w, v in worlds.items() if fam[w] == f_ and int(pins["grid"][w]["size"]) == size}
            if ws:
                med = statistics.median(ws.values())
                head[f"{f_}:{size}"] = {"worlds": len(ws), "median_best_fill": med, "max": max(ws.values()),
                                        "at_or_above": sorted(w for w, v in ws.items() if v >= SATURATION),
                                        "exit3": med >= SATURATION}
    return {"report": out.name, "members": list(roster.member_ids), "cells": cells, "headroom": head,
            "overlap": a.overlap, "deaths_candidate": sum(w.deaths for w in a.worlds)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="append", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    parts = [read_report(Path(p)) for p in args.report]
    played = {k: v for p in parts for k, v in p["cells"].items() if v["worlds"]}
    doc = {"format": "gate-v4-preview-reading-v1", "parts": parts,
           "d8_line": {"passes": all(v["passes"] for v in played.values()) and len(played) == 4,
                       "cells": {k: v["passes"] for k, v in played.items()},
                       "split_cells": sorted(k for k, v in played.items() if v["split"])},
           "exit3": sorted(k for p in parts for k, h in p["headroom"].items() if h["exit3"])}
    Path(args.out).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(json.dumps(doc["d8_line"]), doc["exit3"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
