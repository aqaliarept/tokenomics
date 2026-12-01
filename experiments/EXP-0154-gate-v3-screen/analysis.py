"""EXP-0154's report tables from the screen's rows (add-gate-v3 16.3; R10 ruling 9): per family the run-down values
behind X (sorted, with member / world / episode); per cell the members setting the hindsight baseline, the full-order
share and held stock at the baseline beside units, how often a random-producer / random-router member sets it.
Usage (from tokenomics/): ../.venv/bin/python ../experiments/EXP-0154-gate-v3-screen/analysis.py > analysis.json"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from tokenomics.eval import gate_cli as g
from tokenomics.eval.gate import episode_bests, quantile_nearest_rank
from tokenomics.eval.registry import DEVELOPMENT, load_registry
from tokenomics.eval.roster import load_roster

D = Path(__file__).resolve().parent / "artifacts" / "screen"
REG = Path(__file__).resolve().parents[1] / "EXP-0153-gate-v3-prescreen-r10" / "artifacts" / "worlds_v3_draft.json"


def main() -> None:
    reg = load_registry(REG)
    frozen = load_roster(D / "frozen" / "roster_v3.json")
    played = {e.id: e for e in reg.played_worlds(DEVELOPMENT)}
    kept = set(frozen.member_ids)
    rows = [r for r in g.read_rows(D / "episodes.csv") if r.world in played and r.subject in kept]
    bests = episode_bests(rows, frozen)
    by_rep: dict[tuple, list] = defaultdict(list)
    for r in rows:
        by_rep[(r.world, r.episode, r.subject)].append(r)
    q = json.loads((D / "spec.json").read_text()).get("q", 0.05)
    out: dict = {"x_behind": {}, "cells": {}}
    fam: dict[str, list] = defaultdict(list)
    for b in bests:
        e = played[b.world]
        if b.run_down is not None:
            fam[e.family].append((b.run_down, b.member, b.world, b.episode))
    for f, vals in sorted(fam.items()):
        vals.sort()
        x = quantile_nearest_rank([v[0] for v in vals], q)
        out["x_behind"][f] = {"x": x, "n": len(vals), "rank": max(1, -(-int(round(q * len(vals) * 1e9)) // 10 ** 9)),
                              "lowest": [{"run_down": round(v, 4), "member": m, "world": w, "episode": ep,
                                          "replicates": len(by_rep[(w, ep, m)])} for v, m, w, ep in vals[:12]]}
    # Y: per-consumer fill of the best member (replicate mean per consumer), as episode_bests reduces it
    yfam: dict[str, list] = defaultdict(list)
    for b in bests:
        reps = by_rep[(b.world, b.episode, b.member)]
        cons = sorted({c for r in reps for c, _ in r.consumer_fill_rate})
        for c in cons:
            vals = [dict(r.consumer_fill_rate)[c] for r in reps if dict(r.consumer_fill_rate).get(c) is not None]
            if vals:
                yfam[played[b.world].family].append((fmean(vals), b.member, b.world, b.episode, c, len(reps)))
    out["y_behind"] = {}
    for f, vals in sorted(yfam.items()):
        vals.sort()
        y = quantile_nearest_rank([v[0] for v in vals], q)
        out["y_behind"][f] = {"y": y, "n": len(vals), "lowest": [
            {"fill": round(v, 4), "member": m, "world": w, "episode": ep, "consumer": c, "replicates": n}
            for v, m, w, ep, c, n in vals[:12]]}
    out["w2"] = sorted(json.loads((D / "screening.json").read_text())["w2"])
    cells: dict[tuple, list] = defaultdict(list)
    for b in bests:
        e = played[b.world]
        reps = by_rep[(b.world, b.episode, b.member)]
        placed = [float(r.orders_placed or 0) for r in reps]
        full = [float(r.orders_full or 0) for r in reps]
        cells[(e.family, e.size, e.regime, e.status)].append({
            "member": b.member, "units": b.units, "fill": b.fill,
            "full_share": sum(full) / sum(placed) if sum(placed) else None,
            "held": fmean(float(r.holding_units_per_cycle or 0.0) for r in reps)})
    for k, v in sorted(cells.items()):
        mem = defaultdict(int)
        for x in v:
            mem[x["member"]] += 1
        rp = sum(x["member"].startswith("random/") for x in v)
        rr = sum(x["member"].endswith("/random") for x in v)
        out["cells"]["/".join(map(str, k))] = {
            "episodes": len(v), "baseline_members": dict(sorted(mem.items(), key=lambda kv: -kv[1])),
            "random_producer_sets_it": rp, "random_router_sets_it": rr,
            "units": round(fmean(x["units"] for x in v), 1), "fill": round(fmean(x["fill"] for x in v if x["fill"] is not None), 4),
            "full_order_share": round(fmean(x["full_share"] for x in v if x["full_share"] is not None), 4),
            "held_units_per_cycle": round(fmean(x["held"] for x in v), 1)}
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
