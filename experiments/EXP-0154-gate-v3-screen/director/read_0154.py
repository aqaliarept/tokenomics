"""Director's own read of EXP-0154 (gate v3 screen 7.1) from episodes.csv, stdlib only.

Re-derives, without importing the gate code: per world-episode the member that sets the
hindsight baseline (argmax of replicate-mean units, ties to the smallest id), the headroom
check per gate family x size, X / Y per family (nearest-rank q-quantile), the full-order
share and held stock at the baseline, and how often a `random` producer or router sets it.
Compared with screening.json when it exists.

  python3 read_0154.py <screen dir> <draft registry json>
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

csv.field_size_limit(10**9)

RANDOM_ROUTERS = {"random", "random_whole", "makeable_weighted_whole"}


def nearest_rank(values: list[float], q: float) -> float:
    xs = sorted(values)
    return xs[max(math.ceil(q * len(xs)), 1) - 1]


def fnum(v: str) -> float | None:
    return float(v) if v != "" else None


def main(screen_dir: str, registry_path: str) -> None:
    sd = Path(screen_dir)
    reg = json.loads(Path(registry_path).read_text())
    ceiling = float(reg["saturation_ceiling"])
    entry = {e["id"]: e for e in reg["entries"]}
    spec = json.loads((sd / "spec.json").read_text())
    q = float(spec["pins"]["q"])
    print(f"status {spec.get('status')}  q {q}  ceiling {ceiling}  commit {spec['source']['commit'][:8]}")

    # (world, episode) -> member -> replicate rows
    by_ep: dict[tuple[str, int], dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    n = 0
    digests: dict[tuple[str, int], set[tuple[str, str]]] = defaultdict(set)
    with (sd / "episodes.csv").open() as f:
        for r in csv.DictReader(f):
            n += 1
            key = (r["world"], int(r["episode"]))
            by_ep[key][r["subject"]].append(r)
            digests[key].add((r["demand_digest"], r["shock_digest"]))
    print(f"rows {n}  world-episodes {len(by_ep)}")
    bad = [k for k, v in digests.items() if len(v) != 1]
    print(f"world-episodes with more than one demand/shock digest: {len(bad)} {bad[:3]}")

    cf = (sd / "contract_failures.csv").read_text().strip().splitlines()
    print(f"contract_failures rows: {len(cf) - 1}")

    bests: list[dict[str, object]] = []
    members_per_world: dict[str, set[str]] = defaultdict(set)
    rep_problems = 0
    for (world, ep), subj in sorted(by_ep.items()):
        values: dict[str, float] = {}
        for mid, reps in subj.items():
            members_per_world[world].add(mid)
            want = 5 if mid.split("/")[1] in RANDOM_ROUTERS or mid.split("/")[0] == "random" else 1
            got = sorted(int(r["replicate"]) for r in reps)
            if got != list(range(want)):
                rep_problems += 1
            values[mid] = fmean(float(r["units"]) for r in reps)
        best = max(values.values())
        member = min(m for m, v in values.items() if v == best)
        reps = subj[member]
        run_downs = [float(r["r_end"]) / float(r["r_start"]) for r in reps
                     if r["r_start"] not in ("", "0", "0.0") and r["r_end"] != ""]
        cfr = [json.loads(r["consumer_fill_rate"]) for r in reps]
        consumers = sorted({c for d in cfr for c in d})
        fill_rates = []
        for c in consumers:
            vals = [d[c] for d in cfr if d.get(c) is not None]
            if vals:
                fill_rates.append(fmean(vals))
        fills = [float(r["fulfilled_units"]) / float(r["ordered_units"]) for r in reps
                 if float(r["ordered_units"]) > 0]
        placed = sum(int(r["orders_placed"]) for r in reps if r["orders_placed"] != "")
        full = sum(int(r["orders_full"]) for r in reps if r["orders_full"] != "")
        hold = fmean(float(r["holding_units_per_cycle"]) for r in reps)
        dead = sum(r["dead"] == "true" for r in reps)
        # runner-up: best member with another producer, for the margin of the argmax
        second = max((v for m, v in values.items() if m != member), default=float("nan"))
        ordered = fmean(float(r["ordered_units"]) for r in reps)
        bests.append({
            "world": world, "ep": ep, "member": member, "units": best,
            "run_down": fmean(run_downs) if run_downs else None, "fill_rates": fill_rates,
            "fill": fmean(fills) if fills else None,
            "full_share": full / placed if placed else None, "hold": hold, "dead": dead,
            "second": second, "ordered": ordered, "n_members": len(values),
            "values": values,
        })
    print(f"member/replicate set problems (my replicate rule): {rep_problems}")

    def cell(w: str) -> tuple[str, str, int, str]:
        e = entry[w]
        return (e["status"], e["family"], int(e["size"]), e["regime"])

    worlds = sorted({b["world"] for b in bests})
    print("\nworlds played by cell (members per world):")
    cc: dict[tuple[str, str, int, str], list[str]] = defaultdict(list)
    for w in worlds:
        cc[cell(w)].append(w)
    for k, ws in sorted(cc.items()):
        print(f"  {k}: {len(ws)} worlds, members {sorted({len(members_per_world[w]) for w in ws})}")

    # --- headroom per gate family x size
    print("\nheadroom (gate families; median over worlds of the baseline member's mean fill):")
    per_world_fill: dict[str, list[float]] = defaultdict(list)
    for b in bests:
        if b["fill"] is not None:
            per_world_fill[b["world"]].append(b["fill"])  # type: ignore[arg-type]
    groups: dict[tuple[str, int], list[float]] = defaultdict(list)
    for w, fl in per_world_fill.items():
        st, fam, size, _ = cell(w)
        if st == "gate":
            groups[(fam, size)].append(fmean(fl))
    for (fam, size), vals in sorted(groups.items()):
        med = median(vals)
        print(f"  {fam} {size}: worlds {len(vals)}  median {med:.4f}  min {min(vals):.4f} max {max(vals):.4f}"
              f"  {'PASS' if med < ceiling else 'FAIL'}")
    print("  per cell (family, size, regime), gate and guard:")
    g2: dict[tuple[str, str, int, str], list[float]] = defaultdict(list)
    for w, fl in per_world_fill.items():
        g2[cell(w)].append(fmean(fl))
    for k, vals in sorted(g2.items()):
        print(f"    {k}: n {len(vals)}  median fill {median(vals):.4f}  range {min(vals):.4f}..{max(vals):.4f}")

    # --- X / Y per family (pooled over sizes), as calibrate_families
    print("\nX / Y per family (nearest-rank q-quantile over the baseline members' values):")
    fam_rd: dict[str, list[float]] = defaultdict(list)
    fam_fr: dict[str, list[float]] = defaultdict(list)
    fam_x_members: dict[tuple[str, int, str], Counter[str]] = defaultdict(Counter)
    for b in bests:
        _, fam, size, regime = cell(b["world"])  # type: ignore[arg-type]
        if b["run_down"] is not None:
            fam_rd[fam].append(b["run_down"])  # type: ignore[arg-type]
        fam_fr[fam].extend(b["fill_rates"])  # type: ignore[arg-type]
    xy: dict[str, tuple[float, float]] = {}
    for fam in sorted(fam_rd):
        x = nearest_rank(fam_rd[fam], q)
        y = nearest_rank(fam_fr[fam], q)
        xy[fam] = (x, y)
        print(f"  {fam}: X {x:.4f} (n {len(fam_rd[fam])}, distinct {len(set(fam_rd[fam]))}, min {min(fam_rd[fam]):.4f})"
              f"  Y {y:.4f} (n {len(fam_fr[fam])}, distinct {len(set(fam_fr[fam]))}, min {min(fam_fr[fam]):.4f})")
    # members at or below X per cell
    for b in bests:
        _, fam, size, regime = cell(b["world"])  # type: ignore[arg-type]
        if b["run_down"] is not None and b["run_down"] <= xy[fam][0]:  # type: ignore[operator]
            fam_x_members[(fam, size, regime)][b["member"]] += 1  # type: ignore[index]
    print("  members whose run-down sits at or below X, per cell:")
    for k, c in sorted(fam_x_members.items()):
        print(f"    {k}: {dict(c)}")

    # --- who sets the baseline
    print("\nbaseline members per cell (count of world-episodes), full-order share, held stock, run-down:")
    by_cell: dict[tuple[str, str, int, str], list[dict[str, object]]] = defaultdict(list)
    for b in bests:
        by_cell[cell(b["world"])].append(b)  # type: ignore[arg-type]
    tot = Counter()
    for k, bs in sorted(by_cell.items()):
        c = Counter(b["member"] for b in bs)
        prod = Counter(str(b["member"]).split("/")[0] for b in bs)
        rout = Counter(str(b["member"]).split("/")[1] for b in bs)
        fs = [b["full_share"] for b in bs if b["full_share"] is not None]
        rd = [b["run_down"] for b in bs if b["run_down"] is not None]
        print(f"  {k}: episodes {len(bs)}")
        print(f"    producers {dict(prod)}")
        print(f"    routers   {dict(rout)}")
        print(f"    fill mean {fmean(b['fill'] for b in bs):.4f}  full-order share mean {fmean(fs):.4f} min {min(fs):.4f}"
              f"  held/cycle mean {fmean(b['hold'] for b in bs):.1f} max {max(b['hold'] for b in bs):.1f}"
              f"  run-down mean {fmean(rd):.4f} min {min(rd):.4f}  dead replicates {sum(b['dead'] for b in bs)}")
        margin = [(b["units"] - b["second"]) / b["units"] for b in bs if b["units"]]
        print(f"    lead over the runner-up member: median {median(margin):.4f} min {min(margin):.4f}")
        for b in bs:
            p, r = str(b["member"]).split("/")
            tot["episodes", k[0]] += 1
            tot["random_producer", k[0]] += p == "random"
            tot["random_router", k[0]] += r == "random"
            tot["stochastic_router", k[0]] += r in RANDOM_ROUTERS
            tot["k5_rf5x", k[0]] += p == "entity_planner_buyahead_k5_rf5_ex"
    print("\nhow often, by status:")
    for st in ("gate", "guard"):
        e = tot["episodes", st]
        if e:
            print(f"  {st}: episodes {e}  k5_rf5x producer {tot['k5_rf5x', st]}  random producer {tot['random_producer', st]}"
                  f"  `random` router {tot['random_router', st]}  any stochastic router {tot['stochastic_router', st]}")

    # --- best k5_rf5x member vs best other producer, per world (is the baseline hollow?)
    print("\nper world: baseline units / best non-k5_rf5x member's units (mean over episodes):")
    pw: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for b in bests:
        vals: dict[str, float] = b["values"]  # type: ignore[assignment]
        ex = max((v for m, v in vals.items() if m.startswith("entity_planner_buyahead_k5_rf5_ex/")), default=float("nan"))
        other = max((v for m, v in vals.items() if not m.startswith("entity_planner_buyahead_k5_rf5_ex/")), default=float("nan"))
        rnd = max((v for m, v in vals.items() if m.startswith("random/")), default=float("nan"))
        pw[b["world"]].append((ex, other, rnd))  # type: ignore[index]
    for k, ws in sorted(cc.items()):
        if k[0] != "gate":
            continue
        row = []
        for w in ws:
            ex = fmean(t[0] for t in pw[w]); ot = fmean(t[1] for t in pw[w]); rn = fmean(t[2] for t in pw[w])
            row.append(f"{w.split('-')[-1]}: x/other {ex / ot:.3f} rand/x {rn / ex:.3f}" if ot and ex else f"{w}: n/a")
        print(f"  {k}: " + " | ".join(row))

    # --- X under variants: what the run-down line would be if a `random` producer could not set it
    print("\nX variants per family (run-down of the member that sets each episode's line):")
    def run_down_of(reps: list[dict[str, str]]) -> float | None:
        v = [float(r["r_end"]) / float(r["r_start"]) for r in reps
             if r["r_start"] not in ("", "0", "0.0") and r["r_end"] != ""]
        return fmean(v) if v else None

    var: dict[str, dict[str, list[tuple[float, str, str, int]]]] = defaultdict(lambda: defaultdict(list))
    for b in bests:
        _, fam, _, _ = cell(b["world"])  # type: ignore[arg-type]
        subj = by_ep[(b["world"], b["ep"])]  # type: ignore[index]
        vals: dict[str, float] = b["values"]  # type: ignore[assignment]
        if b["run_down"] is not None:
            var[fam]["as_rule"].append((b["run_down"], b["member"], b["world"], b["ep"]))  # type: ignore[arg-type]
            if not str(b["member"]).startswith("random/"):
                var[fam]["drop_random_producer_episodes"].append((b["run_down"], b["member"], b["world"], b["ep"]))  # type: ignore[arg-type]
        nr = {m: v for m, v in vals.items() if not m.startswith("random/")}
        top = max(nr.values())
        m2 = min(m for m, v in nr.items() if v == top)
        rd2 = run_down_of(subj[m2])
        if rd2 is not None:
            var[fam]["best_non_random_producer"].append((rd2, m2, b["world"], b["ep"]))  # type: ignore[arg-type]
    for fam in sorted(var):
        for name, vals2 in var[fam].items():
            xs = sorted(vals2)
            k = max(math.ceil(q * len(xs)), 1)
            low = ", ".join(f"{v:.3f} {m.replace('entity_planner_buyahead_', '')}@{w.split('-', 1)[1]}" for v, m, w, _ in xs[:5])
            print(f"  {fam} {name}: n {len(xs)} k {k} X {xs[k - 1][0]:.4f}  lowest: {low}")

    # --- is a `random`-producer win inside the replicate noise?
    print("\nepisodes whose baseline is set by a `random` producer (units mean, replicate sd, runner-up):")
    for b in bests:
        if not str(b["member"]).startswith("random/"):
            continue
        subj = by_ep[(b["world"], b["ep"])]  # type: ignore[index]
        vals = b["values"]  # type: ignore[assignment]
        nr = {m: v for m, v in vals.items() if not m.startswith("random/")}
        m2 = max(nr, key=lambda m: nr[m])
        def rep_sd(reps: list[dict[str, str]]) -> float:
            u = [float(r["units"]) for r in reps]
            mu = fmean(u)
            return (sum((x - mu) ** 2 for x in u) / max(len(u) - 1, 1)) ** 0.5
        print(f"  {b['world']} {b['ep']}: {b['member']} {b['units']:.0f} (sd {rep_sd(subj[b['member']]):.0f}, n {len(subj[b['member']])})"  # type: ignore[index]
              f"  vs {m2} {nr[m2]:.0f} (sd {rep_sd(subj[m2]):.0f}, n {len(subj[m2])})  lead {(b['units'] - nr[m2]) / nr[m2]:+.4f}")  # type: ignore[operator]

    scr = sd / "screening.json"
    if scr.exists():
        s = json.loads(scr.read_text())
        print("\nscreening.json keys:", sorted(s))
        for key in ("headroom", "families", "x_members", "zero_baseline", "pruned", "kept_members"):
            if key in s:
                print(f"  {key}: {json.dumps(s[key])[:1500]}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
