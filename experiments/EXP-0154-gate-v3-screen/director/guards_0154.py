"""Director's read of EXP-0154: how hard the derived X / Y lines bind on the roster itself.

For every world-episode: does the member that sets the hindsight baseline pass the run-down and
starvation clauses under the derived per-family X / Y (replicate means, as `_replicated_failures`)?
How many played members pass both, and what share of the baseline's units does the best passing
member reach?

  python3 guards_0154.py <screen dir> <draft registry json>
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

csv.field_size_limit(10**9)


def main(screen_dir: str, registry_path: str) -> None:
    sd = Path(screen_dir)
    entry = {e["id"]: e for e in json.loads(Path(registry_path).read_text())["entries"]}
    fam_xy = {f: (v["x"], v["y"]) for f, v in json.loads((sd / "screening.json").read_text())["families"].items()}
    by_ep: dict[tuple[str, int], dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    with (sd / "episodes.csv").open() as f:
        for r in csv.DictReader(f):
            by_ep[(r["world"], int(r["episode"]))][r["subject"]].append(r)

    def stats(reps: list[dict[str, str]]) -> tuple[float, float | None, dict[str, float]]:
        units = fmean(float(r["units"]) for r in reps)
        rd = [float(r["r_end"]) / float(r["r_start"]) for r in reps if r["r_start"] not in ("", "0", "0.0") and r["r_end"] != ""]
        cfr = [json.loads(r["consumer_fill_rate"]) for r in reps]
        per: dict[str, float] = {}
        for c in sorted({c for d in cfr for c in d}):
            vals = [d[c] for d in cfr if d.get(c) is not None]
            if vals:
                per[c] = fmean(vals)
        return units, (fmean(rd) if rd else None), per

    cells: dict[tuple[str, str, int, str], list[dict[str, object]]] = defaultdict(list)
    for (world, ep), subj in sorted(by_ep.items()):
        e = entry[world]
        x, y = fam_xy[e["family"]]
        st = {m: stats(reps) for m, reps in subj.items()}
        best = max(v[0] for v in st.values())
        member = min(m for m, v in st.items() if v[0] == best)
        _, rd, per = st[member]
        below = [c for c, v in per.items() if v < y]
        passing = {m: v for m, v in st.items()
                   if (v[1] is None or v[1] >= x) and all(f >= y for f in v[2].values())
                   and not any(r["dead"] == "true" for r in subj[m])}
        best_pass = max((v[0] for v in passing.values()), default=0.0)
        cells[(e["status"], e["family"], int(e["size"]), e["regime"])].append({
            "world": world, "ep": ep, "member": member, "rd_ok": rd is None or rd >= x,
            "starve": len(below), "consumers": len(per), "min_fill": min(per.values()),
            "n_pass": len(passing), "n_members": len(st), "best_pass_ratio": best_pass / best if best else None,
        })
    print(f"X / Y per family: {fam_xy}")
    for k, rows in sorted(cells.items()):
        n = len(rows)
        rd_fail = sum(not r["rd_ok"] for r in rows)
        st_fail = sum(r["starve"] > 0 for r in rows)
        both_ok = sum(r["rd_ok"] and r["starve"] == 0 for r in rows)
        none_pass = sum(r["n_pass"] == 0 for r in rows)
        ratios = [r["best_pass_ratio"] for r in rows]
        cons = sum(r["consumers"] for r in rows); below = sum(r["starve"] for r in rows)
        print(f"{k}: episodes {n}")
        print(f"   baseline member: passes both {both_ok}/{n}; run-down fails {rd_fail}; starvation fails {st_fail}"
              f" (consumer values below Y {below}/{cons}); min consumer fill median {median(r['min_fill'] for r in rows):.3f}"
              f" lowest {min(r['min_fill'] for r in rows):.3f}")
        print(f"   members passing both lines: median {median(r['n_pass'] for r in rows)} of {rows[0]['n_members']};"
              f" episodes where none passes {none_pass}; best passing member / baseline: median {median(ratios):.3f} min {min(ratios):.3f}")
        worlds: dict[str, list[dict[str, object]]] = defaultdict(list)
        for r in rows:
            worlds[r["world"]].append(r)  # type: ignore[index]
        line = []
        for w, rs in sorted(worlds.items()):
            line.append(f"{w.rsplit('-', 1)[1]}: ok {sum(r['rd_ok'] and r['starve'] == 0 for r in rs)}/{len(rs)}"
                        f" minfill {min(r['min_fill'] for r in rs):.2f} bestpass {min(r['best_pass_ratio'] for r in rs):.2f}")
        print("   per world (baseline member passes both; lowest consumer fill; worst best-passing ratio): " + " | ".join(line))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
