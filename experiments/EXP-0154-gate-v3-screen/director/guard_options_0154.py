"""Director's read of EXP-0154: the side-effect guards under three forms, on the roster's rows.

(1) as derived: X / Y per family (the pre-registered rule);
(2) pooled: one X and one Y over every admitted world (the v1 / v2 rule);
(3) paired: per world-episode the member's run-down and its worst-served consumer's fill over the
    same values of the member that sets the hindsight baseline, capped at 1, mean over a world's
    episodes, equal-weight mean over a cell's worlds, against a margin.

Each form is tried on roster members as stand-in candidates (never a verdict).

  python3 guard_options_0154.py <screen dir> <draft registry json>
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

csv.field_size_limit(10**9)
K = "entity_planner_buyahead_"
STAND_INS = [K + "k5_rf5_ex/makeable_split", K + "k5_rf5_ex/random", K + "k5_rf5_ex/even_split",
             K + "k5_rf5/makeable_split", K + "k4/makeable_split", "random/makeable_weighted_whole"]


def nearest_rank(values: list[float], q: float) -> float:
    xs = sorted(values)
    return xs[max(math.ceil(q * len(xs)), 1) - 1]


def main(screen_dir: str, registry_path: str) -> None:
    sd = Path(screen_dir)
    entry = {e["id"]: e for e in json.loads(Path(registry_path).read_text())["entries"]}
    scr = json.loads((sd / "screening.json").read_text())
    q = float(scr["q"])
    fam_xy = {f: (v["x"], v["y"]) for f, v in scr["families"].items()}
    by_ep: dict[tuple[str, int], dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    with (sd / "episodes.csv").open() as f:
        for r in csv.DictReader(f):
            by_ep[(r["world"], int(r["episode"]))][r["subject"]].append(r)

    def stats(reps: list[dict[str, str]]) -> tuple[float, float, dict[str, float], bool]:
        units = fmean(float(r["units"]) for r in reps)
        rd = fmean(float(r["r_end"]) / float(r["r_start"]) for r in reps)
        cfr = [json.loads(r["consumer_fill_rate"]) for r in reps]
        per = {c: fmean(d[c] for d in cfr if d.get(c) is not None)
               for c in sorted({c for d in cfr for c in d}) if any(d.get(c) is not None for d in cfr)}
        return units, rd, per, any(r["dead"] == "true" for r in reps)

    eps: dict[tuple[str, int], dict[str, tuple[float, float, dict[str, float], bool]]] = {}
    ref: dict[tuple[str, int], str] = {}
    for key, subj in by_ep.items():
        st = {m: stats(reps) for m, reps in subj.items()}
        best = max(v[0] for v in st.values())
        eps[key] = st
        ref[key] = min(m for m, v in st.items() if v[0] == best)

    def cell(w: str) -> tuple[str, int, str]:
        e = entry[w]
        return (e["status"], int(e["size"]), e["regime"])

    # (2) pooled lines
    rds = [eps[k][ref[k]][1] for k in eps]
    fills = [f for k in eps for f in eps[k][ref[k]][2].values()]
    px, py = nearest_rank(rds, q), nearest_rank(fills, q)
    gate_keys = [k for k in eps if entry[k[0]]["status"] == "gate"]
    gx = nearest_rank([eps[k][ref[k]][1] for k in gate_keys], q)
    gy = nearest_rank([f for k in gate_keys for f in eps[k][ref[k]][2].values()], q)
    print(f"(2) pooled over every admitted world: X {px:.4f} (n {len(rds)})  Y {py:.4f} (n {len(fills)})")
    print(f"    pooled over gate worlds only:      X {gx:.4f}  Y {gy:.4f}")

    def absolute(lines: dict[str, tuple[float, float]] | tuple[float, float]) -> None:
        none_pass: dict[tuple[str, int, str], list[int]] = defaultdict(lambda: [0, 0])
        ref_pass = [0, 0]
        for k, st in eps.items():
            x, y = lines[entry[k[0]]["family"]] if isinstance(lines, dict) else lines
            ok = {m for m, v in st.items() if not v[3] and v[1] >= x and all(f >= y for f in v[2].values())}
            c = none_pass[cell(k[0])]
            c[1] += 1
            c[0] += not ok
            ref_pass[1] += 1
            ref_pass[0] += ref[k] in ok
        print(f"    the baseline-setting member passes both lines on {ref_pass[0]}/{ref_pass[1]} world-episodes")
        print("    world-episodes on which NO played member passes both lines, per cell: "
              + ", ".join(f"{c[0]}-{c[1]}-{c[2]} {v[0]}/{v[1]}" for c, v in sorted(none_pass.items())))
        for m in STAND_INS:
            fails: dict[tuple[str, int, str], list[int]] = defaultdict(lambda: [0, 0, 0])
            for k, st in eps.items():
                if m not in st:
                    continue
                x, y = lines[entry[k[0]]["family"]] if isinstance(lines, dict) else lines
                v = st[m]
                f = fails[cell(k[0])]
                f[2] += 1
                f[0] += v[1] < x
                f[1] += any(val < y for val in v[2].values())
            tot = [sum(f[i] for f in fails.values()) for i in range(3)]
            print(f"      stand-in {m.replace(K, ''):34s} episodes {tot[2]:3d}: run-down fails {tot[0]:3d}, starvation fails {tot[1]:3d}")

    print("\n(1) as derived, per family:", {f: (round(x, 4), round(y, 4)) for f, (x, y) in fam_xy.items()})
    absolute(fam_xy)
    print(f"\n(2) pooled, one X / one Y: ({px:.4f}, {py:.4f})")
    absolute((px, py))

    # (3) paired form
    print("\n(3) paired against the member that sets the hindsight baseline (capped at 1; per world mean over"
          " episodes; cell = equal-weight mean over worlds):")
    cells = sorted({cell(k[0]) for k in eps})
    print("    stand-in".ljust(40) + " | ".join(f"{c[0][:2]}-{c[1]}-{c[2][:4]}" for c in cells))
    for m in STAND_INS:
        out_rd, out_st = [], []
        for c in cells:
            wr: dict[str, list[float]] = defaultdict(list)
            ws: dict[str, list[float]] = defaultdict(list)
            for k, st in eps.items():
                if cell(k[0]) != c or m not in st:
                    continue
                r = st[ref[k]]
                v = st[m]
                wr[k[0]].append(min(1.0, v[1] / r[1]) if r[1] > 0 else 1.0)
                rmin, vmin = min(r[2].values()), min(v[2].values())
                ws[k[0]].append(min(1.0, vmin / rmin) if rmin > 0 else 1.0)
            out_rd.append(f"{fmean(fmean(x) for x in wr.values()):.3f}" if wr else "  -  ")
            out_st.append(f"{fmean(fmean(x) for x in ws.values()):.3f}" if ws else "  -  ")
        print(f"    {m.replace(K, ''):34s} run-down   " + "     | ".join(out_rd))
        print(f"    {'':34s} worst fill " + "     | ".join(out_st))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
