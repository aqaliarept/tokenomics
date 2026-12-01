"""Director's check of EXP-0157 (add-gate-v3 17.3): the re-derived v3 set against EXP-0154's files and the
director's own read of EXP-0154's rows (stdlib only).

  python3 director_check.py <EXP-0154 screen dir> <EXP-0157 dir> <guard_options_0154.py output is recomputed here>
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(a_dir: str, b_dir: str) -> None:
    a, b = Path(a_dir), Path(b_dir)
    ok = True
    for name in ("worlds_v3.json", "roster_v3.json"):
        same = (a / "frozen" / name).read_bytes() == (b / "frozen" / name).read_bytes()
        ok &= same
        print(f"{name}: byte-equal {same}  sha256 {sha(b / 'frozen' / name)[:16]}")
    pa = json.loads((a / "frozen" / "side_effect_params_v3.json").read_text())
    pb = json.loads((b / "frozen" / "side_effect_params_v3.json").read_text())

    def flat(d: object, pre: str = "") -> dict[str, object]:
        out: dict[str, object] = {}
        if isinstance(d, dict):
            for k, v in d.items():
                out.update(flat(v, f"{pre}{k}."))
        else:
            out[pre[:-1]] = d
        return out

    fa, fb = flat(pa), flat(pb)
    diff = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
    print(f"parameter keys that differ: {diff}")
    print("  new values:", {k: fb.get(k) for k in diff})
    expect = {"run_down_margin", "worst_fill_margin"}
    other = [k for k in diff if k not in expect and "hash" not in k and "version" not in k]
    ok &= not other and fb.get("run_down_margin") == 0.95 and fb.get("worst_fill_margin") == 0.95
    print(f"  differences beyond the two margins and the content hash / version: {other}")
    print("  families:", {f: (round(v["x"], 4), round(v["y"], 4)) for f, v in pb["families"].items()},
          " Z", pb.get("full_orders_margin"), " G", pb.get("no_regression_margin"), " q", pb.get("q"),
          " screened_on", str(pb.get("screened_on"))[:12])
    sa = json.loads((a / "screening.json").read_text())
    sb = json.loads((b / "screening.json").read_text())
    sdiff = sorted(k for k in set(sa) | set(sb) if sa.get(k) != sb.get(k))
    print(f"screening.json keys that differ: {sdiff}")
    ok &= set(sdiff) <= {"paired_stand_in"}
    for name in ("headroom.csv", "attainability.csv", "routing.csv"):
        same = (a / name).read_bytes() == (b / name).read_bytes()
        ok &= same
        print(f"{name}: byte-equal {same}")

    reg = json.loads((b / "frozen" / "worlds_v3.json").read_text())
    c = Counter((e["split"], e["status"], e["family"], e["size"], e["regime"]) for e in reg["entries"])
    print("\nfrozen registry:", reg.get("name"), "entries", len(reg["entries"]), "screened_on", str(reg.get("screened_on"))[:12],
          "fund", reg.get("fund_mechanism"), "partial", reg.get("partial_delivery"), "ceiling", reg.get("saturation_ceiling"))
    for split in ("development", "sealed"):
        for status in ("gate", "guard", "reserve"):
            rows = {k[2:]: v for k, v in c.items() if k[0] == split and k[1] == status}
            print(f"  {split:11s} {status:7s} {sum(rows.values()):3d}: " + ", ".join(f"{f}-{s}-{r} {n}" for (f, s, r), n in sorted(rows.items())))
    ro = json.loads((b / "frozen" / "roster_v3.json").read_text())
    members = ro.get("members") or ro.get("entries") or []
    print(f"frozen roster: {ro.get('name')} members {len(members)} frozen {ro.get('frozen')} screened_on {str(ro.get('screened_on'))[:12]}")
    prod = Counter((m.get("producing") or m.get("producer") or str(m.get('id', '')).split('/')[0]) for m in members)
    print("  producers:", dict(prod))

    # stand-in table: every (cell, member) passes both margins?
    rows = list(csv.DictReader((b / "paired_stand_in.csv").open()))
    cells = sorted({(r["status"], r["size"], r["regime"]) for r in rows})
    print(f"\nstand-in table: {len(rows)} rows, {len(cells)} cells, members {len({r['member'] for r in rows})}")
    by: dict[str, list[tuple[tuple[str, str, str], float | None, float | None]]] = {}
    for r in rows:
        f = lambda v: float(v) if v not in ("", "None") else None  # noqa: E731
        by.setdefault(r["member"], []).append(((r["status"], r["size"], r["regime"]), f(r["run_down_ratio"]), f(r["worst_fill_ratio"])))
    full = {m: v for m, v in by.items() if len(v) == len(cells)}
    passing = [m for m, v in full.items() if all(rd is not None and wf is not None and rd >= 0.95 and wf >= 0.95 for _, rd, wf in v)]
    print(f"  members with all {len(cells)} cells: {len(full)}; passing both margins in every cell: {passing}")
    best = sorted(full.items(), key=lambda kv: -min(min(rd or 0, wf or 0) for _, rd, wf in kv[1]))[:5]
    for m, v in best:
        worst = min(v, key=lambda t: min(t[1] or 0, t[2] or 0))
        print(f"  {m.replace('entity_planner_buyahead_', ''):28s} lowest ratio {min(worst[1] or 0, worst[2] or 0):.3f} at {worst[0]}"
              f"  run-down min {min(rd or 0 for _, rd, _ in v):.3f}  worst-fill min {min(wf or 0 for _, _, wf in v):.3f}")
    rnd = [m for m in full if m.startswith("random/")]
    for m in rnd:
        print(f"  {m:28s} run-down {min(rd or 0 for _, rd, _ in by[m]):.3f}..{max(rd or 0 for _, rd, _ in by[m]):.3f} (fails everywhere: "
              f"{all((rd or 0) < 0.95 for _, rd, _ in by[m])})")
    print("\nCHECK", "OK" if ok else "FAILED")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
