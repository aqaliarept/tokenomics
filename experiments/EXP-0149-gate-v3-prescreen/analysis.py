"""EXP-0149 (add-gate-v3 15.2) tables, from the pre-screen's selection and the re-pilot's rows, plus EXP-0148's guard-world
rows (the same jobs under the same rules, reused). Standard library only. Writes `analysis.json` and prints Markdown.

- **Pre-screen, per (split, family, size, regime):** candidates used, kept, dropped by the line / the 0.50 fill floor /
  death, out of band; gates, reserves, trims and `short` (ruling 11); the gates' best-member fill.
- **Re-pilot (development gate worlds):** headroom per family × size (median over worlds of the per-episode argmax
  member's fill); perfect-fill ratio (ordered units / hindsight-baseline units) per size × regime of gate worlds
  against the margins 1.05 calm / 1.10 shocked; deaths.
- **Full-order clause on the roster (R8, Z = 0.95)** per gate cell and per guard cell: the hindsight baseline's
  full-order share (the units-argmax member per world-episode); for the five members with most units, the cell's
  equal-weight mean of world ratios (as `gate.compute_report`) and its lowest world.
- **Guard cells (R9 rulings 12, 13):** for every replicated member, every ordered pair of replicates (a, b): the
  deciding ratio (equal-weight mean over the cell's guard worlds of world-mean units a / b) and the pooled ratio
  (Σ units a / Σ units b); min, 5th percentile (nearest rank) and median over members and pairs.
Usage: python analysis.py [--z 0.95]"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
GUARD_ROWS = HERE.parent / "EXP-0148-gate-v3-pilot" / "artifacts" / "screen" / "episodes.csv"
ROSTER = HERE.parents[1] / "openspec" / "changes" / "add-gate-v3" / "drafts" / "roster_v3_pilot_ep.json"
MARGINS = {"calm": 1.05, "shocked": 1.10}


def short(m: str) -> str:
    return m.replace("entity_planner_buyahead_k5_rf5/", "k5_rf5/").replace("entity_planner/", "EP/")


def pct(v: list[float], q: float) -> float:
    s = sorted(v)
    return s[max(0, -(-int(q * len(s) * 1000) // 1000) - 1)]


def load(path: Path, keep=lambda r: True) -> dict:
    """world -> episode -> member -> [rows]"""
    by: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in csv.DictReader(path.open(newline="")):
        if keep(r):
            by[r["world"]][int(r["episode"])][r["subject"]].append(r)
    return by


def ep_val(rs: list[dict]) -> tuple[float, float, float, float]:
    """(units, full-order share, ordered, fulfilled) replicate means."""
    u = fmean(float(r["units"]) for r in rs)
    sh = fmean(int(r["orders_full"]) / int(r["orders_placed"]) for r in rs)
    return u, sh, fmean(float(r["ordered_units"]) for r in rs), fmean(float(r["fulfilled_units"]) for r in rs)


def bests(by: dict) -> dict:
    """world -> episode -> (bar member, bar units, bar share, ordered)"""
    out: dict = defaultdict(dict)
    for w, eps in by.items():
        for ep, mem in eps.items():
            vals = {m: ep_val(rs) for m, rs in mem.items()}
            top = max(v[0] for v in vals.values())
            m = min(k for k, v in vals.items() if v[0] == top)
            out[w][ep] = (m, top, vals[m][1], vals[m][2], vals[m][3] / vals[m][2] if vals[m][2] else None)
    return out


def cell_of(by: dict) -> dict:
    out: dict = defaultdict(list)
    for w, eps in by.items():
        r = next(iter(next(iter(eps.values())).values()))[0]
        out[(int(r["size"]), r["regime"])].append(w)
    return out


def clause_table(by: dict, z: float) -> dict:
    out = {}
    bb = bests(by)
    members = sorted({m for eps in by.values() for mem in eps.values() for m in mem})
    for (size, regime), ws in sorted(cell_of(by).items()):
        bar_share = {w: fmean(bb[w][ep][2] for ep in by[w]) for w in ws}
        units = {m: fmean(fmean(ep_val(by[w][ep][m])[0] for ep in by[w]) for w in ws) for m in members}
        top = sorted(members, key=lambda m: -units[m])[:5]
        rows = {}
        for m in top:
            wr = [fmean(ep_val(by[w][ep][m])[1] for ep in by[w]) / bar_share[w] for w in ws if bar_share[w]]
            rows[short(m)] = {"units": units[m], "ratio": fmean(wr), "min_world": min(wr), "fails": fmean(wr) < z}
        counts: dict = defaultdict(int)
        for w in ws:
            for ep in by[w]:
                counts[short(bb[w][ep][0])] += 1
        out[f"{size} {regime}"] = {"worlds": len(ws), "bar_share": fmean(bar_share.values()), "bar_set_by": dict(counts),
                                   "top5": rows}
    return out


def replicate_noise(by: dict, stochastic: set[str]) -> dict:
    out = {}
    for (size, regime), ws in sorted(cell_of(by).items()):
        dec, pooled = [], []
        for m in sorted(stochastic):
            reps = sorted({int(r["replicate"]) for w in ws for ep in by[w] for r in by[w][ep].get(m, [])})
            per = {k: {w: fmean(float(r["units"]) for ep in by[w] for r in by[w][ep][m] if int(r["replicate"]) == k)
                       for w in ws} for k in reps}
            for a in reps:
                for b in reps:
                    if a != b:
                        dec.append(fmean(per[a][w] / per[b][w] for w in ws if per[b][w]))
                        pooled.append(sum(per[a].values()) / sum(per[b].values()))
        out[f"{size} {regime}"] = {k: {"min": min(v), "p5": pct(v, 0.05), "median": median(v), "pairs": len(v)}
                                   for k, v in (("deciding", dec), ("pooled", pooled))}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--z", type=float, default=0.95)
    a = ap.parse_args()
    sel = json.loads((ART / "prescreen" / "selection.json").read_text())
    lock = json.loads((ART / "prescreen" / "selection_lock.json").read_text())
    roster = json.loads(ROSTER.read_text())
    stochastic = {f"{m['producing']}/{m['ordering']}" for m in roster["members"] if m.get("random")}
    out: dict = {"selection_sha256": lock["selection_sha256"], "short": sel["short"], "cells": []}
    for c in sel["cells"]:
        fills = [g["best_fill"] for g in c["gates"]]
        out["cells"].append({k: c[k] for k in ("split", "family", "size", "regime", "target_gates", "budget",
                                               "candidates_used", "decided", "out_of_band", "short_gates",
                                               "short_reserves", "trimmed", "short", "choices_kept")}
                            | {"gates": len(c["gates"]), "reserves": len(c["reserves"]),
                               "gate_best_fill": {"mean": fmean(fills), "min": min(fills), "max": max(fills)}
                               if fills else None})
    gate = load(ART / "repilot" / "episodes.csv")
    guard = load(GUARD_ROWS, lambda r: r["world"].split("-")[1] == "sparse_wide")
    reg = json.loads((ART / "worlds_v3_draft.json").read_text())
    fam = {e["id"]: e["family"] for e in reg["entries"]}
    bb = bests(gate)
    head: dict = defaultdict(list)
    for w in gate:
        r = next(iter(next(iter(gate[w].values())).values()))[0]
        head[(fam[w], int(r["size"]))].append(fmean(bb[w][ep][4] for ep in gate[w]))
    out["headroom"] = {f"{f} {s}": {"worlds": len(v), "median_best_fill": median(v)} for (f, s), v in sorted(head.items())}
    pf = {}
    for (size, regime), ws in sorted(cell_of(gate).items()):
        ratio = fmean(sum(bb[w][ep][3] for ep in gate[w]) / sum(bb[w][ep][1] for ep in gate[w]) for w in ws)
        pf[f"{size} {regime}"] = {"worlds": len(ws), "perfect_fill_ratio": ratio, "margin": MARGINS[regime],
                                  "attainable": ratio >= MARGINS[regime]}
    out["perfect_fill"] = pf
    out["clause_gate"] = clause_table(gate, a.z)
    out["clause_guard"] = clause_table(guard, a.z)
    out["guard_noise"] = replicate_noise(guard, stochastic)
    deaths: dict = defaultdict(int)
    for w, eps in gate.items():
        for ep, mem in eps.items():
            for m, rs in mem.items():
                for r in rs:
                    if r["dead"] == "true":
                        deaths[f"{fam[w]} {r['size']} {r['regime']} {short(m)}"] += 1
    out["repilot_deaths"] = dict(deaths)
    out["repilot_rows"] = sum(len(rs) for eps in gate.values() for mem in eps.values() for rs in mem.values())
    (HERE / "analysis.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1, sort_keys=True)[:20000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
