"""Offline attainability, headroom and routing analysis of gate-format rows (add-gate-v3 task 5.1,
design D3 step 0 / step 4). Standard library only; runs in seconds on EXP-0047-sized files.

From gate-format `episodes.csv` rows (one row per world, episode, subject, replicate) it computes:

- **headroom** per family x size under a member set: per world the mean over its episodes of the
  per-episode argmax member's fill (fulfilled / ordered units, mean over the member's replicates);
  the argmax is the member with the largest replicate-mean units, ties to the smallest member id
  (`gate.episode_bests`); the family x size value is the median over worlds (`gate.headroom`);
- **perfect-fill ratios** per (size, regime, family): per world the sum over its episodes of the
  ordered units over the sum of the per-episode hindsight baseline (the best member's
  replicate-mean units), the mean over worlds, flagged `unattainable` below the regime's margin
  (calm 1.05, shocked 1.10). This is the computation that reproduces the review's table (design
  Context, `sw_maxratio.py`): the ordered units a perfect candidate would complete, over the bar;
- **the routing reading** per world and the family rule (design D3 step 4): `reach_gain_w` =
  (best of {MWW, `makeable_split`} - best blind) / best blind on world means, all with
  `entity_planner`; a world counts at a gain >= 0.05 and an absolute gain above its floor:
  - shocked world: 3 * sd(paired per-episode differences of the two sides) / sqrt(n_ep), the
    sides' replicate means; undefined with one episode (the world does not count);
  - calm world, a stochastic side: 3 * sqrt(sum over stochastic sides of s_side^2 / n_side), s
    over the side's episode x replicate runs, n_side = their count;
  - calm world, both sides deterministic: 0.
  A family reads `routing_matters` when the counting worlds are >= 1/3 of its worlds, else
  `routing_flat` (`insufficient_members` when no world has the routers).
  `--floor cut-only` drops the floor (the 0.05 cut alone) and lets missing blind routers be
  skipped: the reading of one-episode screen rows (EXP-0051), as `routing_rule_check.py` /
  the design's D3 table were computed. The pre-registered rule is the default.

The same rules as `gate_cli`'s two-wave screen tables (`attainability`, `routing_world`,
`routing_reading`); `test_attainability_v3.py` checks the two agree on screen rows. Usage:

    python attainability_v3.py headroom --episodes EXP-0047/episodes.csv \\
        --episodes EXP-0048/artifacts/episodes.csv@entity_planner/round_robin,... \\
        --members <id,...|all> [--family sparse_wide | --registry worlds.json]
    python attainability_v3.py routing --episodes EXP-0051/artifacts/episodes.csv \\
        --worlds-csv EXP-0051/worlds.csv --rho-band 0.28,3.1 --slice choice --floor cut-only
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence

csv.field_size_limit(10 ** 9)

MARGINS = {"calm": 1.05, "shocked": 1.10}  # agent-acceptance margins (gate.MARGINS)
PRODUCER = "entity_planner"
INPUT_AWARE = ("makeable_weighted_whole", "makeable_split")
BLIND = ("blend_0.5", "even_split", "obs_price", "proportional", "random", "shock_reactive",
         "round_robin", "even_split_rotating", "random_whole")
STOCHASTIC_ORDERING = ("random", "random_whole", "makeable_weighted_whole")
ROUTING_GAIN = 0.05
ROUTING_SHARE = 1 / 3
PREREGISTERED, CUT_ONLY = "preregistered", "cut-only"
NEED = ("world", "size", "regime", "episode", "subject", "replicate", "units", "dead",
        "ordered_units", "fulfilled_units")


def load_rows(path: str | Path, subjects: Iterable[str] | None = None) -> list[dict]:
    """The rows of one gate-format CSV (only the columns used), optionally only `subjects`."""
    keep = set(subjects) if subjects else None
    out = []
    with open(path, newline="") as fh:
        for d in csv.DictReader(fh):
            if keep is not None and d["subject"] not in keep:
                continue
            out.append({k: d.get(k) for k in NEED})
    return out


def _num(v: object) -> float | None:
    return None if v in (None, "") else float(v)  # type: ignore[arg-type]


def is_stochastic(member: str) -> bool:
    """A member whose producing or ordering policy samples (roster.is_stochastic)."""
    producing, ordering = member.split("/", 1)
    return producing == "random" or ordering in STOCHASTIC_ORDERING


def by_episode(rows: Iterable[Mapping], members: Iterable[str] | None = None
               ) -> dict[str, dict[int, dict[str, list[Mapping]]]]:
    """world -> episode -> member -> its replicate rows (replicate order)."""
    keep = set(members) if members is not None else None
    out: dict[str, dict[int, dict[str, list[Mapping]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list)))
    for r in sorted(rows, key=lambda r: (r["world"], int(r["episode"]), r["subject"],
                                         int(r["replicate"]))):
        if keep is not None and r["subject"] not in keep:
            continue
        out[r["world"]][int(r["episode"])][r["subject"]].append(r)
    return out


def _mean(vals: Sequence[float]) -> float:
    return statistics.fmean(vals)


def episode_best(members: Mapping[str, list[Mapping]]) -> tuple[str, float]:
    """(argmax member, its replicate-mean units); ties to the smallest member id."""
    means = {m: _mean([float(r["units"]) for r in rs]) for m, rs in members.items()}
    top = max(means.values())
    best = min(m for m, v in means.items() if v == top)
    return best, top


def member_fill(rs: Sequence[Mapping]) -> float | None:
    """Mean over the replicates with ordered units > 0 of fulfilled / ordered."""
    fills = [float(r["fulfilled_units"]) / float(r["ordered_units"]) for r in rs
             if _num(r["ordered_units"]) and _num(r["fulfilled_units"]) is not None]
    return _mean(fills) if fills else None


def world_meta(rows: Iterable[Mapping]) -> dict[str, tuple[int, str]]:
    return {r["world"]: (int(r["size"]), r["regime"]) for r in rows}


def headroom(rows: Sequence[Mapping], members: Iterable[str] | None,
             family: Mapping[str, str]) -> dict[tuple[str, int], dict]:
    """(family, size) -> {worlds, median_fill, max_fill} under the member set (all if None)."""
    eps = by_episode(rows, members)
    meta = world_meta(rows)
    per: dict[tuple[str, int], list[float]] = defaultdict(list)
    for w, by_ep in eps.items():
        fills = []
        for ep, ms in by_ep.items():
            best, _ = episode_best(ms)
            f = member_fill(ms[best])
            if f is not None:
                fills.append(f)
        if fills:
            per[(family[w], meta[w][0])].append(_mean(fills))
    return {k: {"worlds": len(v), "median_fill": statistics.median(v), "max_fill": max(v)}
            for k, v in sorted(per.items())}


def perfect_fill(rows: Sequence[Mapping], members: Iterable[str] | None,
                 family: Mapping[str, str]) -> dict[str, list[dict]]:
    """Perfect-fill ratios (module docstring): per world sum(ordered) / sum(baseline) over its
    episodes, the ordered units of the episode taken from the argmax member (replicate mean);
    cells per (size, regime) and per (family, size, regime), flagged against the margin."""
    eps = by_episode(rows, members)
    meta = world_meta(rows)
    per_world: dict[str, float | None] = {}
    for w, by_ep in eps.items():
        ordered = base = 0.0
        ok = True
        for ep, ms in by_ep.items():
            best, top = episode_best(ms)
            o = [_num(r["ordered_units"]) for r in ms[best]]
            if any(v is None for v in o):
                ok = False
                break
            ordered += _mean(o)  # type: ignore[arg-type]
            base += top
        per_world[w] = ordered / base if ok and base > 0 else None

    def cell(ids: list[str], regime: str) -> dict:
        vals = [per_world[w] for w in ids if per_world[w] is not None]
        mean = statistics.fmean(vals) if vals else None  # type: ignore[arg-type]
        return {"worlds": len(ids), "measured": len(vals), "perfect_fill_ratio": mean,
                "margin": MARGINS[regime], "unattainable": mean is not None
                and mean < MARGINS[regime]}

    groups: dict[tuple[int, str], list[str]] = defaultdict(list)
    fam: dict[tuple[str, int, str], list[str]] = defaultdict(list)
    for w in sorted(per_world):
        size, regime = meta[w]
        groups[(size, regime)].append(w)
        fam[(family[w], size, regime)].append(w)
    return {"by_size_regime": [{"size": z, "regime": g, **cell(ids, g)}
                               for (z, g), ids in sorted(groups.items())],
            "by_family": [{"family": f, "size": z, "regime": g, **cell(ids, g)}
                          for (f, z, g), ids in sorted(fam.items())],
            "by_world": [{"world": w, "perfect_fill_ratio": per_world[w]}
                         for w in sorted(per_world)]}


def routing_world(world: str, regime: str, by_ep: Mapping[int, Mapping[str, list[Mapping]]],
                  floor_mode: str = PREREGISTERED) -> dict:
    """One world's routing reading (module docstring)."""
    want = {o: f"{PRODUCER}/{o}" for o in INPUT_AWARE + BLIND}
    present = {o for o, mid in want.items() if all(mid in ms for ms in by_ep.values())}
    blind = [o for o in BLIND if o in present]
    out: dict = {"world": world, "regime": regime}
    missing_ia = [o for o in INPUT_AWARE if o not in present]
    if missing_ia or (floor_mode == PREREGISTERED and len(blind) < len(BLIND)) or not blind:
        return out | {"reading": "insufficient_members", "counts": False}
    runs = {o: {ep: [float(r["units"]) for r in ms[want[o]]] for ep, ms in by_ep.items()}
            for o in present}
    means = {o: _mean([_mean(v) for v in runs[o].values()]) for o in present}

    def best(group: Sequence[str]) -> str:
        top = max(means[o] for o in group)
        return min(o for o in group if means[o] == top)

    ia, bl = best(INPUT_AWARE), best(blind)
    diff = means[ia] - means[bl]
    gain = diff / means[bl] if means[bl] > 0 else None
    if floor_mode == CUT_ONLY:
        floor, floor_type = 0.0, CUT_ONLY
    elif regime == "shocked":
        d = [_mean(runs[ia][ep]) - _mean(runs[bl][ep]) for ep in sorted(runs[ia])]
        floor = 3 * statistics.stdev(d) / math.sqrt(len(d)) if len(d) >= 2 else None
        floor_type = "shocked"
    elif any(is_stochastic(want[o]) for o in (ia, bl)):
        terms = []
        for o in (ia, bl):
            if is_stochastic(want[o]):
                vals = [u for v in runs[o].values() for u in v]
                terms.append(statistics.stdev(vals) ** 2 / len(vals))
        floor, floor_type = 3 * math.sqrt(sum(terms)), "calm_stochastic"
    else:
        floor, floor_type = 0.0, "calm_deterministic"
    counts = (gain is not None and floor is not None and gain >= ROUTING_GAIN
              and (diff > floor if floor_mode == PREREGISTERED else True))
    top = max(means.values())
    return out | {"reading": "computed", "input_aware": ia, "blind": bl,
                  "input_aware_units": means[ia], "blind_units": means[bl], "reach_gain": gain,
                  "floor": floor, "floor_type": floor_type, "counts": counts,
                  "blind_routers": len(blind),
                  "router_spread": (top - min(means.values())) / top if top > 0 else None}


def family_rule(readings: Sequence[Mapping]) -> dict:
    n = len(readings)
    k = sum(1 for r in readings if r["counts"])
    missing = sum(1 for r in readings if r["reading"] != "computed")
    return {"worlds": n, "counting_worlds": k, "insufficient": missing,
            "share": k / n if n else None,
            "reading": ("insufficient_members" if missing == n
                        else "routing_matters" if k / n >= ROUTING_SHARE else "routing_flat")}


def routing(rows: Sequence[Mapping], group: Mapping[str, object], *,
            floor_mode: str = PREREGISTERED) -> dict:
    """Per-world readings and the family rule per group (`group`: world -> group key; worlds
    not in `group` are skipped)."""
    eps = by_episode(rows)
    meta = world_meta(rows)
    worlds = [routing_world(w, meta[w][1], eps[w], floor_mode) | {"group": group[w]}
              for w in sorted(eps) if w in group]
    groups: dict[object, list[dict]] = defaultdict(list)
    for r in worlds:
        groups[r["group"]].append(r)
    return {"worlds": worlds,
            "groups": [{"group": g, **family_rule(rs)} for g, rs in sorted(groups.items(),
                                                                         key=lambda x: str(x[0]))]}


# --- CLI ---


def _episodes_args(specs: Sequence[str]) -> list[dict]:
    rows: list[dict] = []
    for spec in specs:
        path, _, subj = spec.partition("@")
        rows += load_rows(path, subj.split(",") if subj else None)
    return rows


def _families(rows: Sequence[Mapping], family: str | None, registry: str | None
              ) -> dict[str, str]:
    worlds = {r["world"] for r in rows}
    if registry:
        doc = json.loads(Path(registry).read_text())
        fam = {e["id"]: e["family"] for e in doc["entries"]}
        return {w: fam[w] for w in worlds}
    return {w: family or "sparse_wide" for w in worlds}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=("headroom", "routing"))
    ap.add_argument("--episodes", action="append", required=True,
                    help="gate-format episodes.csv, optionally @subject1,subject2 (repeatable)")
    ap.add_argument("--members", default="all", help="headroom: member ids, or 'all'")
    ap.add_argument("--family", help="headroom: every world's family (default sparse_wide)")
    ap.add_argument("--registry", help="headroom: a registry json giving each world's family")
    ap.add_argument("--worlds-csv", help="routing: an atlas worlds.csv (choice, rho, anchor)")
    ap.add_argument("--rho-band", help="routing: lo,hi, keep worlds with lo < rho <= hi")
    ap.add_argument("--slice", default="choice", help="routing: worlds.csv column to group by")
    ap.add_argument("--floor", choices=(PREREGISTERED, CUT_ONLY), default=PREREGISTERED)
    a = ap.parse_args(argv)
    rows = _episodes_args(a.episodes)
    if a.mode == "headroom":
        members = None if a.members == "all" else a.members.split(",")
        fam = _families(rows, a.family, a.registry)
        out: dict = {"headroom": {f"{f}/{z}": v for (f, z), v in
                                  headroom(rows, members, fam).items()},
                     "perfect_fill": perfect_fill(rows, members, fam)}
        out["perfect_fill"].pop("by_world")
    else:
        group: dict[str, object] = {}
        if a.worlds_csv:
            lo, hi = (float(x) for x in a.rho_band.split(",")) if a.rho_band else (-1e9, 1e9)
            with open(a.worlds_csv, newline="") as fh:
                for d in csv.DictReader(fh):
                    if d.get("anchor") == "true" or not lo < float(d["rho"]) <= hi:
                        continue
                    group[d["world"]] = f"{d['size']} {d[a.slice]}"
        else:
            group = {r["world"]: r["size"] for r in rows}
        res = routing(rows, group, floor_mode=a.floor)
        out = {"floor": a.floor, "groups": res["groups"]}
    json.dump(out, sys.stdout, indent=1, sort_keys=True, default=str)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
