"""EXP-0148 (add-gate-v3 6.1) tables from the pilot's rows alone; no extra jobs. Standard library only.

Inputs: the pilot's `artifacts/screen/episodes.csv`, the v3 draft registry (family per world), the pilot roster
(which members are stochastic), EXP-0047 / EXP-0048 `episodes.csv` (the v2-world comparison) and the no-rules check
(`artifacts/norules/norules_check.json`). Writes `analysis.json` beside this file and prints Markdown tables.

Definitions (the director's requests of 2026-12-01, design R8):
- **full-order share** of a row = `orders_full / orders_placed`. A member's share on a world-episode is the mean over
  its replicates; on a world, the mean over its episodes; in a cell, the mean over its worlds (equal weight, as the
  gate's units clause).
- **Table 1, noise**: per replicated member and (size, regime), each replicate's world-mean share (replicate r's share
  per world = the mean over that world's episodes; then the mean over the cell's worlds); the ratio a / b for every
  ordered pair of replicates (a != b); min, 5th percentile (nearest rank) and median of those ratios. Also pooled over
  the replicated members of the cell.
- **Table 2, the clause on the roster**: per world-episode the hindsight baseline's share = the share of the member
  whose replicate-mean units set that episode's baseline (`gate.episode_bests`: the max, ties to the smallest member
  id). Per world the baseline share = the mean over episodes of that share; a member's world ratio = its world share
  / the baseline world share; the cell value = the equal-weight mean of the world ratios (`gate.regime_ratio`, as the
  units clause aggregates `world_ratio`), with the lowest world ratio beside it (the units clause's no-losing check
  uses the per-world ratio). The five members with the most mean units in the cell; "fails at Z" = cell value < Z.
- **Table 3**: `k5_rf5` with `makeable_split` against `k5_rf5` with `makeable_weighted_whole`, units and share.
Usage: python analysis.py [--z 0.95] [--rows episodes.csv --out analysis.json]"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROWS = HERE / "artifacts" / "screen" / "episodes.csv"
REGISTRY = REPO / "openspec" / "changes" / "add-gate-v3" / "drafts" / "worlds_v3_draft.json"
ROSTER = REPO / "openspec" / "changes" / "add-gate-v3" / "drafts" / "roster_v3_pilot_ep.json"
REFS = (REPO / "experiments" / "EXP-0047-registry-v2-calibration" / "episodes.csv",
        REPO / "experiments" / "EXP-0048-random-routing-diagnosis" / "artifacts" / "episodes.csv")
NORULES = HERE / "artifacts" / "norules" / "norules_check.json"
K5 = "entity_planner_buyahead_k5_rf5"
COMPARE_SKIP = {"fund_mechanism", "partial_delivery", "orders_placed", "orders_full", "orders_partial",
                "partial_units"}


def share(r: dict) -> float | None:
    placed = int(r["orders_placed"]) if r.get("orders_placed") else 0
    return int(r["orders_full"]) / placed if placed else None


def short(member: str) -> str:
    return member.replace("entity_planner_buyahead_k5_rf5/", "k5_rf5/").replace("entity_planner/", "EP/")


def pct(values: list[float], q: float) -> float:
    v = sorted(values)
    return v[max(0, min(len(v) - 1, -(-int(q * len(v) * 1000) // 1000) - 1))] if v else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--z", type=float, default=0.95)
    ap.add_argument("--rows", default=str(ROWS), help="default: the pilot's rows")
    ap.add_argument("--out", default=str(HERE / "analysis.json"))
    a = ap.parse_args()
    fam = {e["id"]: e["family"] for e in json.loads(REGISTRY.read_text())["entries"]}
    roster = json.loads(ROSTER.read_text())
    stochastic = {f"{m['producing']}/{m['ordering']}" for m in roster["members"] if m.get("random")}
    rows = list(csv.DictReader(Path(a.rows).open(newline="")))
    out: dict = {"rows": len(rows), "z": a.z}

    # world -> episode -> member -> [rows]
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        by[r["world"]][int(r["episode"])][r["subject"]].append(r)
    cell_of = {w: (int(next(iter(next(iter(eps.values())).values()))[0]["size"]),
                   next(iter(next(iter(eps.values())).values()))[0]["regime"]) for w, eps in by.items()}
    members = sorted({r["subject"] for r in rows})

    def member_ep(w: str, ep: int, m: str) -> tuple[float, float | None]:
        rs = by[w][ep][m]
        shares = [share(r) for r in rs]
        return fmean(float(r["units"]) for r in rs), (fmean(shares) if None not in shares else None)

    # --- share and units by family x size x regime and member
    table: dict = defaultdict(dict)
    for key_fn, name in ((lambda w: (fam[w], *cell_of[w]), "by_family"), (lambda w: cell_of[w], "by_cell")):
        groups = defaultdict(list)
        for w in by:
            groups[key_fn(w)].append(w)
        res = {}
        for g, ws in sorted(groups.items()):
            per = {}
            for m in members:
                u = [fmean(member_ep(w, ep, m)[0] for ep in by[w]) for w in ws]
                s = [fmean(member_ep(w, ep, m)[1] for ep in by[w]) for w in ws]
                per[m] = {"units": fmean(u), "share": fmean(s)}
            res[" ".join(map(str, g))] = {"worlds": len(ws), "members": per}
        table[name] = res
    out["share_tables"] = table

    # --- Table 1: noise of the share across replicates
    noise = {}
    cells = defaultdict(list)
    for w, c in cell_of.items():
        cells[c].append(w)
    for c, ws in sorted(cells.items()):
        pooled: list[float] = []
        per = {}
        for m in sorted(stochastic):
            reps = sorted({int(r["replicate"]) for w in ws for ep in by[w] for r in by[w][ep][m]})
            rep_share = {}
            for k in reps:  # replicate k's world shares (mean over the world's episodes), then their mean
                rep_share[k] = fmean(
                    fmean(next(share(r) for r in by[w][ep][m] if int(r["replicate"]) == k) for ep in by[w])
                    for w in ws)
            ratios = [rep_share[x] / rep_share[y] for x in reps for y in reps if x != y]
            pooled += ratios
            per[short(m)] = {"replicate_shares": [rep_share[k] for k in reps], "min": min(ratios),
                             "p5": pct(ratios, 0.05), "median": median(ratios)}
        noise[f"{c[0]} {c[1]}"] = {"members": per, "pooled": {"min": min(pooled), "p5": pct(pooled, 0.05),
                                                              "median": median(pooled), "ratios": len(pooled)}}
    out["noise"] = noise

    # --- Table 2: the clause on the roster
    clause = {}
    for c, ws in sorted(cells.items()):
        world_bar_share = {}
        bar_count = defaultdict(int)
        for w in ws:
            eps = []
            for ep in sorted(by[w]):
                vals = {m: member_ep(w, ep, m) for m in members}
                best = max(v[0] for v in vals.values())
                bar = min(m for m, v in vals.items() if v[0] == best)
                bar_count[short(bar)] += 1
                eps.append(vals[bar][1])
            world_bar_share[w] = fmean(eps)
        units = {m: fmean(fmean(member_ep(w, ep, m)[0] for ep in by[w]) for w in ws) for m in members}
        top = sorted(members, key=lambda m: -units[m])[:5]
        per = {}
        for m in top:
            wr = [fmean(member_ep(w, ep, m)[1] for ep in by[w]) / world_bar_share[w] for w in ws]
            per[short(m)] = {"units": units[m], "ratio": fmean(wr), "min_world_ratio": min(wr),
                             "fails_at_z": fmean(wr) < a.z}
        clause[f"{c[0]} {c[1]}"] = {"worlds": len(ws), "bar_share": fmean(world_bar_share.values()),
                                    "bar_members": dict(sorted(bar_count.items(), key=lambda x: -x[1])),
                                    "top5": per}
    out["clause"] = clause

    # --- Table 3: makeable_split against MWW, both with k5_rf5
    t3 = {}
    for c, ws in sorted(cells.items()):
        d = {}
        for o in ("makeable_weighted_whole", "makeable_split"):
            m = f"{K5}/{o}"
            d[o] = {"units": fmean(fmean(member_ep(w, ep, m)[0] for ep in by[w]) for w in ws),
                    "share": fmean(fmean(member_ep(w, ep, m)[1] for ep in by[w]) for w in ws)}
        t3[f"{c[0]} {c[1]}"] = d
    out["k5_split_vs_whole"] = t3

    # --- v2 worlds against EXP-0047 / EXP-0048
    keys = {(r["world"], r["episode"], r["subject"], r["replicate"]): r for r in rows
            if fam.get(r["world"]) == "sparse_wide"}
    ref: dict = {}
    for p in REFS:
        for d in csv.DictReader(p.open(newline="")):
            k = (d["world"], d["episode"], d["subject"], d["replicate"])
            if k in keys and k not in ref:
                ref[k] = d
    cols = [c for c in next(csv.reader(REFS[0].open(newline=""))) if c not in COMPARE_SKIP]
    differ, diffs, by_cell = 0, [], defaultdict(list)
    for k, d in ref.items():
        r = keys[k]
        if any(r.get(c, "") != d.get(c, "") for c in cols):
            differ += 1
        du = float(r["units"]) - float(d["units"])
        diffs.append(du)
        by_cell[f"{r['size']} {r['regime']}"].append((du, float(d["units"])))
    out["v2_vs_recorded"] = {
        "pilot_v2_rows": len(keys), "with_a_reference": len(ref), "differ": differ,
        "median_units_diff": median(diffs) if diffs else None,
        "by_cell": {c: {"rows": len(v), "median_diff": median(x for x, _ in v),
                        "median_rel": median(x / y for x, y in v if y)} for c, v in sorted(by_cell.items())},
        "subjects_compared": sorted({k[2] for k in ref}),
    }
    if NORULES.exists():
        n = json.loads(NORULES.read_text())
        out["norules"] = {k: n[k] for k in ("horizon", "worlds", "rows", "equal", "rule_columns_in_rows")} | {
            "differ": len(n["differ"]), "missing_reference": len(n["missing_reference"])}
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")

    print("## full-order share and units by family x size x regime (member: units / share)")
    for g, v in out["share_tables"]["by_family"].items():
        print(f"- {g} ({v['worlds']} worlds): " + "; ".join(
            f"{short(m)} {x['units']:.0f} / {x['share']:.3f}" for m, x in sorted(
                v["members"].items(), key=lambda kv: -kv[1]["units"])))
    print("\n## Table 1: noise")
    for c, v in noise.items():
        p = v["pooled"]
        print(f"- {c}: pooled min {p['min']:.4f} p5 {p['p5']:.4f} median {p['median']:.4f} ({p['ratios']} ratios); "
              + "; ".join(f"{m} min {x['min']:.4f} p5 {x['p5']:.4f} med {x['median']:.4f}"
                          for m, x in v["members"].items()))
    print("\n## Table 2: the clause on the roster")
    for c, v in clause.items():
        print(f"- {c}: bar share {v['bar_share']:.3f}; bar set by {v['bar_members']}")
        for m, x in v["top5"].items():
            print(f"    {m}: units {x['units']:.0f}, ratio {x['ratio']:.4f}, min world {x['min_world_ratio']:.4f}"
                  f"{'  FAILS' if x['fails_at_z'] else ''}")
    print("\n## Table 3: k5_rf5 makeable_split vs makeable_weighted_whole (units / share)")
    for c, v in t3.items():
        print(f"- {c}: MWW {v['makeable_weighted_whole']['units']:.0f} / {v['makeable_weighted_whole']['share']:.3f}"
              f"; split {v['makeable_split']['units']:.0f} / {v['makeable_split']['share']:.3f}")
    print("\n## v2 worlds against EXP-0047 / EXP-0048")
    print(json.dumps(out["v2_vs_recorded"], indent=1))
    if "norules" in out:
        print("no-rules check:", out["norules"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
