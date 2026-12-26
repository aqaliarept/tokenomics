"""add-champion-iteration-2 D2, task 1.1: the headroom map of the champion `s7`. Where in the world space, under set
v4's rules, does `s7` leave room after the warm-up, how much, and what loses the units there (from the events)? Play
only; not an acceptance read.

**The sample** (`champion2_worlds`, the leaf module; fresh streams, source `champion2_map` in the newest tier):
- `space`: the world space at 12 producers, atlas `champion2-map`, 256 worlds (as EXP-0186);
- `heavy`: the `ws_heavy` region, 96 worlds at 12 and 32 at 42, half calm, half shocked (as EXP-0187).
One episode a world, horizon 100, set v4's rule values on both samples (`registry.V4_HEAVY_RULES`: fund
`spend_receipts` with `fund_use = asked`, partial delivery, the replenish bound, accept slots 256 / 96 / 96 at 12 and
2,048 / 128 / 96 at 42), W = 30.

**Plays** (the gate's job runner through `buffer_check.play`; rows in the gate's format with the after-W cells):
- `s7` (the champion record's checkpoints, `tokenomics/champion_rebuilt.json`) on every world, **recorded** with its
  `decision_intent`;
- the five members U4 and `k5_rf5x` x `random` (replicate 0, its keyed draw), unrecorded: the best hand-written
  reference per world;
- the labeller (`gate_v4_heavy.play_labeller`'s path, its world hashed against `s7`'s recorded world) on a seeded subset
  of the worlds where `s7` fills under 0.95 after W and did not die (`labeller_subset`): ordered by sha256 of
  `LABELLER_SALT` and the world id, the first 16 at 12 (both samples pooled) and 8 at 42; fewer such worlds, all of them
  (`labeller_short`). Recorded; its units after W from the events (`fill_by_placement_v2.sql`).

**Per world** (`s7`'s fill after W, `aw_units` / `aw_ordered_units`): `dead` (`s7` died), `full` (0.98 or more),
`near` (0.95 to under 0.98), `room` (under 0.95). Reported beside it: `s7`'s units after W over the best member's; a
world where an `s7` list passed its accept slots (`accept_lists.sql`) is flagged, its class still read.

**From the events, on the `room` worlds per size** (`s7`'s episodes; each query named literally, DIAGNOSTICS 69):
lost consumer units by the group of the last failing bid (`thin_stock_lost.sql`, `thin_stock_other.sql`); input orders
by buyer tier and reason (`thin_stock_tier.sql`, `lost_by_reason.sql`); capacity asked against held by tier
(`thin_stock_cap.sql`); the producer-cycles whose wanted input asks were cut at placement, by the inventory limit when
its headroom explains the cut, else apart (`champion2_limit_cuts.sql`).

**The readings** (pre-stated, `reading.json`):
- `room_exists` at a size when one of its samples (12: `space` and `heavy`; 42: `heavy`) has at least 10% `room`
  worlds, else `room_thin` (D2 as settled: decided per sample; a `dead` world counts in the denominator); the pooled
  share reported;
- the map by lever: the `room` share per tercile of load k_c x m_q, capacity scale and each heterogeneity spread, and
  per value of choice, pattern and shocks; per sample; reported;
- `leading_loss` per size: the group of the last failing bid with the largest pooled share of the unfilled consumer
  units of orders placed after W on the `room` worlds, when it leads the next by 0.10 or more; else `none`;
- the labeller per size: `labeller_ahead` when the equal-weight mean over the subset's worlds of `s7`'s units after W
  over the labeller's is under 0.97 (the pooled ratio reported); beside it `labeller_short` when fewer than the
  subset's 16 / 8 worlds were played (a short subset or failed plays), else `labeller_complete`, else `labeller_level`; `undefined` without a subset (D2 names them `teacher_ahead` / `teacher_level`,
  glossary labels of rebuild D8.3 with another meaning: renamed, the superviser asked).

**Validity** (a miss: `invalid`, exit 2): no `s7` or member play failed; every world holds its six rows; every play of a
world has equal demand and shock digests; the labeller's world digest equals `s7`'s recorded one; the dataset verifies
and holds exactly the recorded rows' episodes; every recorded `s7` row's units equal the event query; every `s7` row
carries its intent rows. A labeller failure leaves its cell empty and is named.

**Order and size:** a timing step first (every arm on the lightest and the heaviest world, by load, of each sample,
size and regime: twelve worlds; the labeller on the heaviest heavy world at 12); then `s7` on every world, heaviest first; then the five
members and the labeller's subset (drawn on `s7`'s rows) in one pool, the labeller's plays first. The price
(`price`): every job at its cell's fit for its arm, a + b x load over the cell's timing plays (`fit`), the labeller at 12 at its timing play
and at 42 at the larger of EXP-0182's and EXP-0191's recorded mean and longest play (`LABELLER42_S`; the labeller at
42 is not timed); the timing round's own wall is added; wall = the
two phases' max(CPU-s / workers, longest play) summed x 1.2 + the serial merge + setup + tail. An estimate over `LINE`
(20 vCPU-h) stops the run (exit 3, `sizes.json`); the stop is 1.5 x the estimate (`sizes.json` `stop_vcpu_h`).

    python -m tokenomics.eval.champion2_map --mode run|recompute|seeds --out-dir D [...]"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import buffer_check as B
from . import champion2_worlds as W
from . import gate_v4_labeller as LB

DRIVER = "tokenomics.eval.champion2_map"
FORMAT = "champion2-map-v1"
REPO = LB.REPO
DATASET = "EXP-0197-champion2-map"
CHAMPION = REPO / "tokenomics/champion_rebuilt.json"
S7_PT = REPO / "experiments/EXP-0194-rb-s7-round/artifacts/fit/s7.pt"
S7_SHA256 = "2dce3ee07d342e859ef84ae5e9abf06c231b57660d0cc025b0d2398ec2cb52d3"
HEAD = REPO / "experiments/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt"
HEAD_SHA256 = "148593487673329d528a792f6f8eb8ca56999bd64ef00391113f2582f32fba83"
S6 = REPO / "experiments/EXP-0179-rb-dagger42d/artifacts/run/read/models/s6.pt"  # the workers' rebuilt pair (as EXP-0196)
HORIZON = 100
WARMUP = 30
FULL, NEAR = 0.98, 0.95
CLASSES = ("full", "near", "room", "dead", "no_orders")  # `no_orders`: none placed after W (dry runs only)
_W = [WARMUP]  # the warm-up of the run in hand (a dry run may shorten it; pinned)
ROOM_SHARE, LEAD, TEACHER_LINE = 0.10, 0.10, 0.97
LABELLER_SALT = "champion2-map-labeller"
LABELLER_N = {12: 16, 42: 8}
LABELLER = "labeller"
TERCILE_LEVERS = ("load", "capacity_scale", "h_cap", "h_deg", "h_cost")
VALUE_LEVERS = ("choice", "pattern", "shocks")
ANALYSES = LB.ANALYSES
UNITS_QUERY = ANALYSES / "fill_by_placement_v2.sql"
LISTS_QUERY = ANALYSES / "accept_lists.sql"
QUERIES = {  # every query named literally (DIAGNOSTICS 69)
    "lost": ANALYSES / "thin_stock_lost.sql",
    "other": ANALYSES / "thin_stock_other.sql",
    "tier": ANALYSES / "thin_stock_tier.sql",
    "cap": ANALYSES / "thin_stock_cap.sql",
    "reason": ANALYSES / "lost_by_reason.sql",
    "cuts": ANALYSES / "champion2_limit_cuts.sql",
}
LIST_KINDS = ("bids", "reservations", "pending")
LINE, STOP_FACTOR, MARGIN = 20.0, 1.5, 1.2  # the line raised from 15 to 20 by the director (D2, 2026-12-26)
# The labeller at 42, priced (never timed): per statistic the larger of its two recorded families (the review of
# c29f8f65): EXP-0182's 11 plays (mean 1,185.8 s, longest 2,670.5 s) and EXP-0191's 12 on set v4's `ws_heavy` gate
# worlds at 42, `heavy42`'s family (mean 905.8 s, longest 4,613.1 s); the files pinned, a test re-derives the numbers
LABELLER42_ROWS = {"EXP-0182": ("experiments/EXP-0182-gate-v4-labeller/artifacts/rows.jsonl",
                                "765d190d1ac5b221b6047847059a4851bc521623e01e6f6d5c89f765c7ac46cc"),
                   "EXP-0191": ("experiments/EXP-0191-gate-v4-reference/artifacts/rows.jsonl",
                                "39119ddbb35891fa0577b764e6202a75685a071ec7a6fe4858b3942df08200d9")}
LABELLER42_S = (1185.8, 4613.1)  # (mean, longest): the larger of the two families' per statistic
CLOSE_S = 0.35  # the parent's merge per recorded episode (EXP-0196: 0.353 s)
SETUP_S, TAIL_S = 420.0, 1200.0
VCPU = {"ccx23": 4, "ccx33": 8, "ccx43": 16, "ccx53": 32}
ROWS, FAILURES, STAGING, MEMBERS = LB.ROWS, LB.FAILURES, LB.STAGING, B.MEMBERS
LABELLER_ROWS = "labeller.jsonl"


# --- the sample and the jobs ---


def points(filters: Mapping[str, Any] | None = None) -> list[Any]:
    """The map's worlds: the space sample, then the region at 12 and at 42 (dry runs: the first n of each)."""
    f = filters or {}
    out = W.space_points()[: f.get("space")] if "space" in f else W.space_points()
    for size in W.HEAVY_SIZES:
        hs = W.heavy_points(size)
        if f"heavy{size}" in f:
            n = int(f[f"heavy{size}"])
            hs = [p for r in W.REGIMES for p in [q for q in hs if regime_of(q) == r][: (n + 1) // 2]][:n]
        out += hs
    return list(out)


def regime_of(point: Any) -> str:
    return "shocked" if point.levers.shocks else "calm"


def load_of(point: Any) -> float:
    return float(point.levers.k_c) * float(point.levers.m_q)


def cell_of(point: Any) -> str:
    return f"{W.sample_of(point)}{point.size}"


def members() -> tuple[Any, ...]:
    from .roster import K5X, U4, RosterMember, contract_for, is_stochastic

    out = []
    for mid in (*U4, f"{K5X}/random"):
        p, o = mid.split("/", 1)
        out.append(RosterMember(p, o, contract_for(p, o), is_stochastic(p, o)))
    return tuple(out)


def member_ids() -> tuple[str, ...]:
    from .roster import member_id

    return tuple(member_id(m.producing, m.ordering) for m in members())


def rules(size: int) -> dict[str, Any]:
    """Set v4's rule values on both samples (D2 as settled): `registry.V4_HEAVY_RULES` (256 / 96 / 96 at 12, 2,048 /
    128 / 96 at 42), the values registry v4 stamps on every world and `s7` was judged under (a test holds them equal)."""
    from .registry import V4_HEAVY_RULES, V4_HEAVY_WARMUP, slots_text

    if V4_HEAVY_WARMUP != WARMUP:
        raise ValueError(f"set v4 records W = {V4_HEAVY_WARMUP}, the map reads {WARMUP}")
    out = {k: v for k, v in V4_HEAVY_RULES.items() if k != "accept_slots"}
    return out | {"accept_slots": slots_text(V4_HEAVY_RULES["accept_slots"][size]),  # type: ignore[index]
                  "warmup_cycles": _W[0]}


def _base(point: Any) -> dict[str, Any]:
    return {"world": point.world_id, "size": point.size, "regime": regime_of(point), "world_seed": int(point.seed),
            "episode": W.episode_of(point),
            "generator": {"generator": "world_space", "params": {
                "producers": point.size, "levers": point.levers.to_dict(),
                "shock_window": list(point.shock_window)}}} | rules(point.size)


def jobs_for(point: Any) -> list[dict]:
    """The world's six jobs: `s7` (recorded, kind `arm`) and the five members (unrecorded, kind `member`)."""
    from . import gate_cli as g
    from .gate_events import job_key_text
    from .seeding import replicate_seed

    base = _base(point)
    family = W.sample_of(point)
    s7 = base | {"subject": g.CANDIDATE, "replicate": 0, "producing": g.REBUILT, "ordering": g.REBUILT,
                 "contract": g.JOINT_STACK, "action_seed": None, "arm": B.S7_ARM, "kind": "arm", "family": family,
                 "twin": False, "s7_models": str(S7_PT)}
    out = [s7 | {"key": B.key_of(s7)}]
    for m, mid in zip(members(), member_ids()):
        j = base | {"subject": mid, "replicate": 0, "producing": m.producing, "ordering": m.ordering,
                    "contract": m.contract, "action_seed": replicate_seed(point.world_id, base["episode"], 0)
                    if m.random else None, "kind": B.MEMBER_KIND, "family": family}
        out.append(j | {"key": job_key_text(j)})
    return out


def labeller_job(point: Any, horizon: int) -> dict:
    """The labeller's job on a world, as `gate_v4_heavy.labeller_job` (the entry under `spend_cutoff`, turned to
    `spend_receipts` + `fund_use = asked` at play; `bound = headroom`; the size's slots), with this map's episode."""
    from .registry import WorldEntry

    ep = W.episode_of(point)
    e = WorldEntry(id=point.world_id, split="development", family="ws_heavy", size=point.size, regime=regime_of(point),
                   world_seed=int(point.seed), episode_seeds=(ep,), generator=_base(point)["generator"])
    entry = e.to_dict() | {"fund_mechanism": "spend_cutoff", "partial_delivery": "by_part"}
    slots = [int(x) for x in rules(point.size)["accept_slots"].split("/")]
    job = {"kind": "labeller", "part": "G4", "size": point.size, "world": point.world_id, "episode": ep,
           "regime": e.regime, "family": e.family, "replicate": 0, "horizon": horizon, "entry": entry,
           "combo": LB.COMBO, "bound": LB.BOUND, "subject": LB.LABELLER, "slots": slots, "arm": LABELLER}
    return job | {"key": LB.key_of({k: v for k, v in job.items() if k != "arm"})}


def labeller_subset(worlds: Sequence[Mapping[str, Any]], limits: Mapping[int, int] = LABELLER_N) -> dict[int, list[str]]:
    """Per size the worlds where `s7` fills under 0.95 after W and did not die, by sha256(salt | world id), the first
    `limits[size]`."""
    out: dict[int, list[str]] = {}
    for size, n in limits.items():
        cand = [w["world"] for w in worlds if w["size"] == size and not w["dead"] and w["fill"] is not None
                and w["fill"] < NEAR]
        cand.sort(key=lambda x: hashlib.sha256(f"{LABELLER_SALT}|{x}".encode()).hexdigest())
        out[size] = cand[:n]
    return out


# --- the labeller's plays (in workers) ---


def _labeller_play(args: tuple[dict, str, str, str]) -> dict[str, Any]:
    from . import gate_v4_heavy as H

    t0 = time.perf_counter()
    r = H.play_labeller(args)
    return r | {"wall_seconds": round(time.perf_counter() - t0, 3)}


def _play_labellers(out: Path, jobs: Sequence[dict], wants: Mapping[str, str], dataset: str, workers: int,
                    horizon: int, con: Any, log: Callable[[str], None]) -> None:
    from . import gate_v4_heavy as H

    have = {r["key"] for r in B._lines(out / LABELLER_ROWS)} | {f["key"] for f in B._lines(out / FAILURES)}
    todo = [j for j in jobs if j["key"] not in have]
    if not todo:
        return
    eids: list[str] = []
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(todo))), mp_context=get_context("spawn"),
                             initializer=H._init_labeller, initargs=(horizon,)) as pool:
        futs = [pool.submit(_labeller_play, (j, str(out), dataset, wants[j["world"]])) for j in todo]
        for f in as_completed(futs):
            r = f.result()
            if "failure" in r:
                LB._append(out / FAILURES, r | {"kind": LABELLER})
                log(f"[map] labeller FAILURE {r['world']}: {r['check']} {r['message'][:200]}")
                continue
            LB._append(out / LABELLER_ROWS, r)
            eids.append(r["es_episode_id"])
            log(f"[map] labeller {r['world']} {r['wall_seconds']:.0f}s")
    LB._close(out, con, eids, log)


def _mixed_init(horizon: int, pair: tuple[str, str]) -> None:
    B._init(horizon, pair)  # the labeller's path (`rb_receipts_v_read.play`) does not go through `gate_rebuilt.play`


def _mixed_play(args: tuple[dict, str, str, str | None]) -> dict[str, Any]:
    job, out, dataset, want = args
    if job["kind"] == "labeller":
        r = _labeller_play((job, out, dataset, str(want)))
        return r | {"kind": LABELLER}
    return B.play((job, out, dataset))


def _play_mixed(out: Path, jobs: Sequence[dict], wants: Mapping[str, str], dataset: str, workers: int, horizon: int,
                pair: tuple[str, str], con: Any, log: Callable[[str], None]) -> None:
    """The members (unrecorded) and the labeller's subset (recorded) in one pool, the labeller's plays first, at 42
    first: they are the longest."""
    order = sorted(jobs, key=lambda j: (j["kind"] != "labeller", -int(j["size"])))
    eids: list[str] = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=_mixed_init,
                             initargs=(horizon, pair)) as pool:
        futs = [pool.submit(_mixed_play, (j, str(out), dataset, wants.get(j["world"]))) for j in order]
        for f in as_completed(futs):
            r = f.result()
            if "failure" in r:
                LB._append(out / FAILURES, r)
                log(f"[map] FAILURE {r['key']}: {r['check']} {r['message'][:200]}")
            elif r["kind"] == LABELLER:
                LB._append(out / LABELLER_ROWS, r)
                eids.append(r["es_episode_id"])
                log(f"[map] labeller {r['world']} {r['wall_seconds']:.0f}s")
            else:
                LB._append(out / MEMBERS, r)
    LB._close(out, con, eids, log)


def s7_table(rows: Sequence[Mapping[str, Any]]) -> list[dict]:
    """`s7`'s fill after W and death per world, from its rows alone (the labeller's subset is drawn on them)."""
    from . import gate as G

    out = []
    for r in rows:
        g = G.row_from_dict(r["row"])
        out.append({"world": r["world"], "size": int(r["size"]), "dead": bool(g.dead),
                    "fill": _fill(float(g.aw_units), float(g.aw_ordered_units))})
    return out


def recorded_digests(con: Any, out: Path) -> dict[int, str]:
    ep = out / "events" / "dataset" / "episodes"
    return {int(e): str(d) for e, d in con.execute(
        f"SELECT episode_id, config_digest FROM read_parquet('{ep}/*.parquet')").fetchall()}


# --- the readings ---


def _fill(u: float, o: float) -> float | None:
    return u / o if o else None


def class_of(dead: bool, fill: float | None) -> str:
    if dead:
        return "dead"
    if fill is None:
        return "no_orders"
    if fill < NEAR:
        return "room"
    return "full" if fill >= FULL else "near"


def world_table(pts: Sequence[Any], rows: Sequence[Mapping[str, Any]], members_: Sequence[Mapping[str, Any]],
                fails: Sequence[Mapping[str, Any]], lists: Mapping[int, Mapping[str, int]]
                ) -> tuple[list[dict], list[str]]:
    """Per world: `s7`'s fill after W, its class, the best member and `s7`'s units over it, the slot flag."""
    from . import gate as G

    s7 = {r["world"]: r for r in rows}
    mem: dict[str, dict[str, Mapping]] = defaultdict(dict)
    for m in members_:
        mem[m["world"]][m["subject"]] = m
    mids = member_ids()
    problems = [f"play failed: {f['key']} {f.get('check')}" for f in fails if f.get("kind") != LABELLER]
    out = []
    for p in pts:
        if p.world_id not in s7 or any(m not in mem[p.world_id] for m in mids):
            problems.append(f"{p.world_id}: a play has no row")
            continue
        r = G.row_from_dict(s7[p.world_id]["row"])
        ms = {m: G.row_from_dict(mem[p.world_id][m]["row"]) for m in mids}
        if len({(x.demand_digest, x.shock_digest) for x in (r, *ms.values())}) != 1:
            problems.append(f"{p.world_id}: demand or shock digests differ across plays")
        best = max(mids, key=lambda m: (ms[m].aw_units, -mids.index(m)))
        fill = _fill(float(r.aw_units), float(r.aw_ordered_units))
        slots = [int(x) for x in rules(p.size)["accept_slots"].split("/")]
        lst = lists.get(int(s7[p.world_id]["es_episode_id"]), {})
        flagged = [k for k, cap in zip(LIST_KINDS, slots) if int(lst.get(k, 0)) > cap]
        lv = p.levers.to_dict()
        out.append({"world": p.world_id, "sample": W.sample_of(p), "size": p.size, "regime": regime_of(p),
                    "levers": lv, "load": load_of(p), "fill": fill, "dead": bool(r.dead),
                    "class": class_of(bool(r.dead), fill), "aw_units": float(r.aw_units),
                    "best_member": best, "best_fill": _fill(float(ms[best].aw_units), float(ms[best].aw_ordered_units)),
                    "over_best": float(r.aw_units) / float(ms[best].aw_units) if ms[best].aw_units else None,
                    "slots_passed": flagged})
    return out, problems


def _terciles(vals: Sequence[float]) -> tuple[float, float]:
    v = sorted(vals)
    return v[len(v) // 3], v[(2 * len(v)) // 3]


def lever_table(worlds: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per sample and size: the `room` share per tercile of the continuous levers and per value of the categorical
    ones (reported)."""
    out: dict[str, Any] = {}
    groups: dict[str, list[Mapping]] = defaultdict(list)
    for w in worlds:
        groups[f"{w['sample']}{w['size']}"].append(w)
    for g, ws in sorted(groups.items()):
        out[g] = {}
        for name in (*TERCILE_LEVERS, *VALUE_LEVERS):
            val = (lambda w: w["load"]) if name == "load" else (lambda w, n=name: w["levers"][n])
            if name in TERCILE_LEVERS:
                lo, hi = _terciles([float(val(w)) for w in ws])

                def bin_of(w: Mapping, lo: float = lo, hi: float = hi, val: Callable = val) -> str:
                    x = float(val(w))
                    return f"t1 (< {lo:.3g})" if x < lo else f"t3 (>= {hi:.3g})" if x >= hi else \
                        f"t2 [{lo:.3g}, {hi:.3g})"
            else:
                def bin_of(w: Mapping, val: Callable = val) -> str:
                    return str(val(w))
            bins: dict[str, list[Mapping]] = defaultdict(list)
            for w in ws:
                bins[bin_of(w)].append(w)
            out[g][name] = {b: {"n": len(x), "room": sum(y["class"] == "room" for y in x) / len(x),
                                "dead": sum(y["class"] == "dead" for y in x)} for b, x in sorted(bins.items())}
    return out


def leading_loss(other_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The group of the last failing bid with the largest pooled share of the unfilled consumer units, when it leads
    the next by `LEAD`; else `none`."""
    by: dict[str, float] = defaultdict(float)
    for r in other_rows:
        if r["kind"] == "consumer":
            by[str(r["grp"])] += float(r["unfilled"] or 0)
    tot = sum(by.values())
    if not tot:
        return {"leading": "undefined", "shares": {}}
    shares = {k: v / tot for k, v in sorted(by.items(), key=lambda kv: -kv[1])}
    top = list(shares.items())
    lead = top[0][1] - (top[1][1] if len(top) > 1 else 0.0)
    return {"leading": top[0][0] if lead >= LEAD else "none", "lead": lead, "shares": shares,
            "unfilled_units": tot}


def teacher_reading(worlds: Sequence[Mapping[str, Any]], subset: Mapping[int, Sequence[str]],
                    lab: Mapping[str, float | None], limits: Mapping[int, int] = LABELLER_N) -> dict[str, Any]:
    """Per size: the equal-weight mean over the subset's worlds of `s7`'s units after W over the labeller's (the gate's
    arithmetic, D2 as settled); under `TEACHER_LINE`: `labeller_ahead`. The pooled ratio is reported."""
    by = {w["world"]: w for w in worlds}
    out: dict[str, Any] = {}
    for size, ws in sorted(subset.items()):
        played = [w for w in ws if lab.get(w) is not None]
        ratios = [by[w]["aw_units"] / float(lab[w]) for w in played if lab[w]]  # type: ignore[arg-type]
        ratio = statistics.fmean(ratios) if ratios else None
        s, t = sum(by[w]["aw_units"] for w in played), sum(float(lab[w]) for w in played)  # type: ignore[arg-type]
        want = int(limits.get(size, 0))
        out[str(size)] = {"subset": list(ws), "played": played, "short": len(played) < want,
                          "count": "labeller_short" if len(played) < want else "labeller_complete", "wanted": want,
                          "missing": [w for w in ws if lab.get(w) is None], "ratio": ratio,
                          "pooled_ratio": s / t if t else None,
                          "reading": "undefined" if ratio is None else
                          "labeller_ahead" if ratio < TEACHER_LINE else "labeller_level"}
    return out


def reading(pts: Sequence[Any], rows: Sequence[Mapping], members_: Sequence[Mapping], fails: Sequence[Mapping],
            lists: Mapping[int, Mapping[str, int]], tables: Mapping[str, Any], lab: Mapping[str, float | None],
            subset: Mapping[int, Sequence[str]], dry_run: bool, limits: Mapping[int, int] = LABELLER_N
            ) -> dict[str, Any]:
    worlds, problems = world_table(pts, rows, members_, fails, lists)
    doc: dict[str, Any] = {"format": f"{FORMAT}-reading", "status": "invalid" if problems else "valid",
                           "problems": problems[:50], "dry_run": dry_run, "worlds_planned": len(pts)}
    if problems:
        return doc
    per: dict[str, Any] = {}
    for size in sorted({w["size"] for w in worlds}):
        ws = [w for w in worlds if w["size"] == size]
        share = sum(w["class"] == "room" for w in ws) / len(ws)
        samples = {s_: [w for w in ws if w["sample"] == s_] for s_ in ("space", "heavy")}
        by_sample = {s_: sum(w["class"] == "room" for w in x) / len(x) for s_, x in samples.items() if x}
        per[str(size)] = {"worlds": len(ws), "room_share": share,  # pooled: reported (D2: decided per sample)
                          "reading": "room_exists" if any(v >= ROOM_SHARE for v in by_sample.values()) else
                          "room_thin",
                          "room_samples": sorted(s_ for s_, v in by_sample.items() if v >= ROOM_SHARE),
                          "classes": {c: sum(w["class"] == c for w in ws) for c in CLASSES},
                          "by_sample": {s: {"worlds": len(x), "room_share": sum(w["class"] == "room" for w in x)
                                            / len(x)} for s in ("space", "heavy")
                                        if (x := [w for w in ws if w["sample"] == s])},
                          "leading_loss": leading_loss((tables.get(f"other{size}") or {}).get("rows_dict", [])),
                          "median_over_best": statistics.median([w["over_best"] for w in ws
                                                                 if w["over_best"] is not None] or [float("nan")]),
                          "slots_flagged": sorted(w["world"] for w in ws if w["slots_passed"])}
    lab_fails = [f["world"] for f in fails if f.get("kind") == LABELLER]
    return doc | {"sizes": per, "by_lever": lever_table(worlds), "labeller": teacher_reading(worlds, subset, lab, limits),
                  "labeller_failed": lab_fails, "worlds": worlds}


# --- the event tables ---


def _plain(v: Any) -> Any:
    from decimal import Decimal

    if isinstance(v, (bool, int, float, str, type(None))):
        return v
    return float(v) if isinstance(v, Decimal) else str(v)


def run_query(con: Any, name: str, eids: Sequence[int], label: str, kind: str = "consumer") -> dict[str, Any]:
    """One committed query over the episodes `eids` (the temp table `ep`, its arm column the label)."""
    con.execute("SET enable_progress_bar = false")
    con.execute("DROP TABLE IF EXISTS ep")
    con.execute("CREATE TEMP TABLE ep AS SELECT episode_id, ? AS arm, world, episode_seed FROM episodes "
                "WHERE episode_id IN (SELECT unnest(?))", [label, [int(e) for e in eids]])
    con.execute("DROP TABLE IF EXISTS match_kind")
    con.execute("CREATE TEMP TABLE match_kind AS SELECT ? AS kind", [kind])
    con.execute("DROP TABLE IF EXISTS wcut")
    con.execute("CREATE TEMP TABLE wcut AS SELECT CAST(? AS INTEGER) AS w", [_W[0]])  # `champion2_limit_cuts.sql`'s W
    if name == "reason":  # `lost_by_reason.sql` reads every episode: filtered on `ep` after
        cur = con.execute(f"SELECT * FROM ({QUERIES[name].read_text().rstrip().rstrip(';')}) q "
                          "WHERE q.episode_id IN (SELECT episode_id FROM ep)")
    else:
        cur = con.execute(QUERIES[name].read_text())
    cols = [d[0] for d in cur.description]
    rows = [[_plain(x) for x in r] for r in cur.fetchall()]
    return {"query": QUERIES[name].name, "episodes": len(eids), "columns": cols, "rows": rows,
            "rows_dict": [dict(zip(cols, r)) for r in rows]}


def event_tables(con: Any, worlds: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    eid = {r["world"]: int(r["es_episode_id"]) for r in rows}
    out: dict[str, Any] = {}
    for size in sorted({w["size"] for w in worlds}):
        room = [eid[w["world"]] for w in worlds if w["size"] == size and w["class"] == "room"]
        label = f"s7:room{size}"
        for name in ("lost", "other", "tier", "cap", "reason", "cuts"):
            out[f"{name}{size}"] = run_query(con, name, room, label) if room else {"episodes": 0, "rows": [],
                                                                                    "rows_dict": []}
    return out


def lists_of(con: Any) -> dict[int, dict[str, int]]:
    return {int(e): {"bids": int(b), "reservations": int(r), "pending": int(p)}
            for e, b, r, p in con.execute(LISTS_QUERY.read_text()).fetchall()}


def labeller_units(con: Any, lab_rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """The labeller's units on the orders placed after W, from `fill_by_placement_v2.sql`."""
    want = {int(r["es_episode_id"]): r["world"] for r in lab_rows}
    out: dict[str, float] = {}
    for e, placed, _o, units in con.execute(
            f"SELECT episode_id, placed, ordered, units FROM ({UNITS_QUERY.read_text()})").fetchall():
        if int(e) in want and int(placed) > _W[0]:
            out[want[int(e)]] = out.get(want[int(e)], 0.0) + float(units)
    return out


# --- size ---


def timing_points(pts: Sequence[Any]) -> list[Any]:
    """The lightest and the heaviest world (by load) of each sample, size and regime (EXP-0187's rule)."""
    by: dict[tuple[str, str], list[Any]] = defaultdict(list)
    for p in pts:
        by[(cell_of(p), regime_of(p))].append(p)
    out: list[Any] = []
    for k in sorted(by):
        for p in (min(by[k], key=lambda q: (load_of(q), q.index)), max(by[k], key=lambda q: (load_of(q), -q.index))):
            if p not in out:
                out.append(p)
    return out


def fit(points_: Sequence[Any], rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], tuple[float, float]]:
    """Per cell and arm, the seconds a + b x load by least squares over the cell's timing plays (b >= 0, a >= 0)."""
    by_id = {p.world_id: p for p in points_}
    xs: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for r in rows:
        p = by_id[r["world"]]
        xs[(cell_of(p), r.get("arm") or r["subject"])].append((load_of(p), float(r["seconds"])))
    out = {}
    for k, v in xs.items():
        mx, my = statistics.fmean(x for x, _ in v), statistics.fmean(y for _, y in v)
        sxx = sum((x - mx) ** 2 for x, _ in v)
        b = max(0.0, sum((x - mx) * (y - my) for x, y in v) / sxx) if sxx else 0.0
        out[k] = (max(0.0, my - b * mx), b)
    return out


def labeller_timing_points(pts: Sequence[Any]) -> list[Any]:
    """The heaviest heavy world at 12 (the labeller's timing; at 42 it is priced from EXP-0182's recorded plays)."""
    hs = [p for p in pts if W.sample_of(p) == "heavy" and p.size == 12]
    return [max(hs, key=load_of)] if hs else []


def price(pts: Sequence[Any], fits: Mapping[tuple[str, str], tuple[float, float]], lab_secs: Mapping[int, float],
          subset_n: Mapping[int, int], type_: str, done_keys: set[str], timing_wall_s: float = 0.0) -> dict[str, Any]:
    """Two phases: `s7` on every world, then the members and the labeller's subset in one pool (the labeller's plays
    first). Each job at its cell's fit for its arm (`fit`), the labeller at 12 at its timing play, at 42 at
    the larger recorded mean (CPU) and longest play (`LABELLER42_S`); wall = the timing round's wall + (each phase's
    max(CPU-s / workers, its
    longest play)) summed x 1.2 + the serial merge + setup + tail."""
    w = VCPU[type_]
    cpu = {"s7": 0.0, "rest": 0.0}
    longest = {"s7": 0.0, "rest": 0.0}
    missing: set[str] = set()
    n_s7 = 0
    for p in pts:
        for j in jobs_for(p):
            arm = j.get("arm") or j["subject"]
            ph = "s7" if j["kind"] == "arm" else "rest"
            ab = fits.get((cell_of(p), arm))
            if ab is None:
                missing.add(f"{cell_of(p)}|{arm}")
                continue
            s = max(1.0, ab[0] + ab[1] * load_of(p))
            longest[ph] = max(longest[ph], s)
            if j["key"] not in done_keys:
                cpu[ph] += s
                n_s7 += int(ph == "s7")
    for size, n in subset_n.items():
        if not n:
            continue
        mean, top = (LABELLER42_S if size == 42 else (lab_secs.get(size), lab_secs.get(size)))
        if mean is None:
            missing.add(f"labeller{size}")
            continue
        cpu["rest"] += float(mean) * n
        longest["rest"] = max(longest["rest"], float(top))  # type: ignore[arg-type]
    merge = n_s7 * CLOSE_S
    wall = timing_wall_s + sum(max(cpu[k] / w, longest[k]) for k in cpu) * MARGIN + merge + SETUP_S + TAIL_S
    est = wall * w / 3600
    return {"type": type_, "workers": w, "cpu_s": {k: round(v, 1) for k, v in cpu.items()},
            "longest_s": {k: round(v, 1) for k, v in longest.items()}, "merge_s": round(merge, 1),
            "timing_wall_s": round(timing_wall_s, 1),
            "wall_s": round(wall, 1), "estimate_vcpu_h": round(est, 3), "stop_vcpu_h": round(STOP_FACTOR * est, 3),
            "tail_s": TAIL_S, "line": LINE, "run": est <= LINE and not missing, "missing": sorted(missing)}


# --- the run ---


def _pins(dataset: str, pts: Sequence[Any], horizon: int, dry_run: bool, filters: Mapping[str, Any],
          source_commit: str) -> dict[str, Any]:
    return {"format": FORMAT, "driver": DRIVER, "dataset": dataset, "horizon": horizon, "warmup": _W[0],
            "dry_run": dry_run, "filters": dict(filters), "source_commit": source_commit,
            "worlds": [p.world_id for p in pts], "members": list(member_ids()), "rules": {s: rules(s) for s in (12, 42)},
            "s7_sha256": S7_SHA256, "head_sha256": HEAD_SHA256, "registry_version": B.registry().version,
            "queries": {k: LB._sha(p) for k, p in {**QUERIES, "units": UNITS_QUERY, "lists": LISTS_QUERY}.items()},
            "labeller_n": {str(k): v for k, v in LABELLER_N.items()}, "line": LINE}


def run(out: Path, *, workers: int, type_: str, source_commit: str, dataset: str, dry_run: bool = False,
        horizon: int = HORIZON, filters: Mapping[str, Any] | None = None, labeller_n: Mapping[int, int] | None = None,
        warmup: int = WARMUP, log: Callable[[str], None] = print) -> int:
    import shutil

    from .events import store

    filters = dict(filters or {})
    if not dry_run and (filters or horizon != HORIZON or labeller_n is not None or warmup != WARMUP):
        raise ValueError("filters, another horizon, warm-up or labeller subset need --dry-run")
    _W[0] = int(warmup)
    if not dry_run and (len(source_commit) != 40 or any(c not in "0123456789abcdef" for c in source_commit)):
        raise ValueError("a real run needs a full 40-hex --source-commit")
    if not dry_run and platform.machine() not in ("x86_64", "AMD64"):
        raise ValueError(f"a real run needs an x86 host, got {platform.machine()}")
    for p, want in ((S7_PT, S7_SHA256), (HEAD, HEAD_SHA256)):
        if LB._sha(p) != want:
            raise ValueError(f"{p} does not hash to the champion record's {want[:12]}")
    rec = json.loads(CHAMPION.read_text())
    if rec["stack"]["models_sha256"] != S7_SHA256 or rec["stack"]["accept_head_sha256"] != HEAD_SHA256:
        raise ValueError("the champion record names other checkpoints")
    bad = W.clashes()
    if bad:
        raise ValueError(f"map seeds held by another source: {bad}")
    lab_n = dict(labeller_n) if labeller_n is not None else dict(LABELLER_N)
    pts = points(filters)
    out.mkdir(parents=True, exist_ok=True)
    pins = _pins(dataset, pts, horizon, dry_run, filters, source_commit) | {"labeller_n": {str(k): v for k, v in
                                                                                          lab_n.items()}}
    plan_p = out / "plan.json"
    if plan_p.exists() and json.loads(plan_p.read_text())["pins"] != pins:
        raise ValueError(f"{out} holds a map with other pins; refusing to resume")
    if not plan_p.exists():
        B._write(plan_p, {"pins": pins, "host": {"machine": platform.machine(), "node": platform.node()}})
    pair = (str(S6), str(HEAD))
    con = store.connect(memory="2GB")
    LB._close(out, con, [r["es_episode_id"] for r in LB._rows(out)] +
              [r["es_episode_id"] for r in B._lines(out / LABELLER_ROWS)], log)
    B.convert_driver(out, con)
    staged = out / "events" / STAGING
    if staged.is_dir():
        shutil.rmtree(staged)

    def done_keys() -> set[str]:
        return {r["key"] for r in LB._rows(out)} | {m["key"] for m in B._lines(out / MEMBERS)} | \
            {f["key"] for f in B._lines(out / FAILURES)}

    # 1. timing: every arm on the heaviest world of each cell and regime, the labeller on the heaviest heavy worlds
    tp = timing_points(pts)
    t_jobs = [j for p in tp for j in jobs_for(p)]
    todo = [j for j in t_jobs if j["key"] not in done_keys()]
    t_start = time.time()
    if todo:
        log(f"[map] timing: {len(tp)} worlds, {len(todo)} plays")
        B._play_all(out, todo, dataset, workers, horizon, pair, con, log)
    if any(f["key"] in {j["key"] for j in t_jobs} for f in B._lines(out / FAILURES)):
        return finalise(out, dataset, source_commit, con, pts, {}, dry_run, log)
    wants = recorded_digests(con, out)
    s7_eid = {r["world"]: int(r["es_episode_id"]) for r in LB._rows(out)}
    lt = [labeller_job(p, horizon) for p in labeller_timing_points(pts) if lab_n.get(p.size)]
    _play_labellers(out, lt, {j["world"]: wants[s7_eid[j["world"]]] for j in lt}, dataset, workers, horizon, con, log)
    sizes_p = out / "sizes.json"
    if not sizes_p.exists():
        tkeys = {j["key"] for j in t_jobs}
        played = [r for r in LB._rows(out) if r["key"] in tkeys] + \
            [m for m in B._lines(out / MEMBERS) if m["key"] in tkeys]
        by_id = {p.world_id: p for p in pts}
        fits = fit(pts, played)
        lab_secs = {by_id[r["world"]].size: float(r["wall_seconds"])
                    for r in B._lines(out / LABELLER_ROWS) if r["world"] in by_id}
        sp = price(pts, fits, lab_secs, lab_n, type_, set(), timing_wall_s=time.time() - t_start)
        if dry_run:
            sp["run"] = True
        B._write(sizes_p, sp | {"fit": {"|".join(k): [round(a, 4), round(b, 4)] for k, (a, b) in sorted(fits.items())},
                                "timing": {r["key"]: float(r["seconds"]) for r in played},
                                "labeller_seconds": {str(k): v for k, v in lab_secs.items()}})
    sp = json.loads(sizes_p.read_text())
    if not sp["run"]:
        log(f"[map] no run: estimate {sp['estimate_vcpu_h']} over {LINE} ({sp.get('missing', [])[:3]})")
        return 3
    log(f"[map] estimate {sp['estimate_vcpu_h']} vCPU-h, stop {sp['stop_vcpu_h']}")
    # 2. `s7` on every world (heaviest first)
    by_id = {p.world_id: p for p in pts}
    s7_jobs = sorted((j for p in pts for j in jobs_for(p) if j["kind"] == "arm" and j["key"] not in done_keys()),
                     key=lambda j: (-load_of(by_id[j["world"]]), j["world"]))
    if s7_jobs:
        B._play_all(out, s7_jobs, dataset, workers, horizon, pair, con, log)
    if any(f.get("kind") == "arm" for f in B._lines(out / FAILURES)):  # the review: as the timing step does
        log("[map] an s7 play failed: no members or labeller played; finalise")
        return finalise(out, dataset, source_commit, con, pts, {}, dry_run, log)
    # 3. the members and the labeller's subset, drawn on `s7`'s rows, in one pool
    subset = labeller_subset(s7_table(LB._rows(out)), lab_n)
    wants = recorded_digests(con, out)
    s7_eid = {r["world"]: int(r["es_episode_id"]) for r in LB._rows(out)}
    lj = [labeller_job(by_id[w], horizon) for ws in subset.values() for w in ws]
    mj = [j for p in pts for j in jobs_for(p) if j["kind"] != "arm"]
    todo = [j for j in (*lj, *mj) if j["key"] not in done_keys() | {r["key"] for r in B._lines(out / LABELLER_ROWS)}]
    if todo:
        _play_mixed(out, todo, {j["world"]: wants[s7_eid[j["world"]]] for j in lj if j["world"] in s7_eid},
                    dataset, workers, horizon, pair, con, log)
    return finalise(out, dataset, source_commit, con, pts, subset, dry_run, log)


def _state(out: Path, con: Any, dataset: str) -> tuple[list[dict], list[dict], list[dict], list[dict], list[str]]:
    from . import gate_events as ge

    rows, members_, lab = LB._rows(out), B._lines(out / MEMBERS), B._lines(out / LABELLER_ROWS)
    fails = B._lines(out / FAILURES)
    bad = ge.verify(out, con)
    have = ge.episode_ids(out, con)
    want = {int(r["es_episode_id"]) for r in (*rows, *lab)}
    bad += [f"row without an episode: {e}" for e in sorted(want - have)[:20]]
    bad += [f"episode without a row: {e}" for e in sorted(have - want)[:20]]
    bad += B.unit_problems(out, con, rows)
    bad += [f"no decision_intent rows: {r['key']}" for r in rows if not r.get("intent_rows")][:20]
    return rows, members_, lab, fails, bad


def _lab_digest_problems(con: Any, out: Path, rows: Sequence[Mapping], lab: Sequence[Mapping]) -> list[str]:
    rec = recorded_digests(con, out)
    s7 = {r["world"]: int(r["es_episode_id"]) for r in rows}
    return [f"labeller world differs from s7's: {r['world']}" for r in lab
            if rec.get(int(r["es_episode_id"])) != rec.get(s7.get(r["world"], -1))]


def _subset_of(out: Path) -> dict[int, list[str]]:
    p = out / "labeller_subset.json"
    return {int(k): v for k, v in json.loads(p.read_text()).items()} if p.exists() else {}


def finalise(out: Path, dataset: str, source_commit: str, con: Any, pts: Sequence[Any],
             subset: Mapping[int, Sequence[str]], dry_run: bool, log: Callable[[str], None] = print) -> int:
    B.finish_events(out, con, source_commit, dataset)
    B._write(out / "labeller_subset.json", {str(k): list(v) for k, v in subset.items()})
    doc = _read(out, con, pts, subset, dry_run)
    doc["source_commit"] = source_commit
    doc["time"] = datetime.now(timezone.utc).isoformat()
    B._write(out / "tables.json", doc.pop("_tables"))
    B._write(out / "reading.json", doc)
    log(f"[map] {doc['status']}: " + json.dumps({k: v.get("reading") for k, v in (doc.get("sizes") or {}).items()}))
    return 0 if doc["status"] == "valid" else 2


def _read(out: Path, con: Any, pts: Sequence[Any], subset: Mapping[int, Sequence[str]], dry_run: bool) -> dict:
    from .events import driver_tables, store

    rows, members_, lab, fails, bad = _state(out, con, "")
    bad += _lab_digest_problems(con, out, rows, lab)
    store.attach_views(con, out / "events" / "dataset")
    driver_tables.attach_views(con, str(out / "events" / "dataset"))  # `decision_intent` for the cuts query
    lists = lists_of(con)
    worlds, wbad = world_table(pts, rows, members_, fails, lists)
    tables = event_tables(con, worlds, rows) if not (bad or wbad) else {}
    lab_units = labeller_units(con, lab)
    lab_by = {w: lab_units.get(w) for ws in subset.values() for w in ws}
    pins = json.loads((out / "plan.json").read_text())["pins"]
    limits = {int(k): int(v) for k, v in pins["labeller_n"].items()}
    doc = reading(pts, rows, members_, fails, lists, tables, lab_by, subset, dry_run, limits)
    doc["dataset_problems"] = bad[:50]
    if bad:
        doc["status"] = "invalid"
    return doc | {"_tables": {k: {kk: vv for kk, vv in v.items() if kk != "rows_dict"} for k, v in tables.items()}}


READ_KEYS = ("status", "sizes", "by_lever", "labeller", "worlds", "labeller_failed", "problems", "dataset_problems")


def recompute(out: Path) -> list[str]:
    """The checks again, `reading.json` and `tables.json` rebuilt equal (but for their time), one `s7` episode per size
    and one labeller episode replayed exactly. Empty: MATCH."""
    from . import gate_events as ge
    from .events import store

    pins = json.loads((out / "plan.json").read_text())["pins"]
    _W[0] = int(pins["warmup"])
    by = {p.world_id: p for p in points(pins["filters"])}
    pts = [by[w] for w in pins["worlds"]]
    con = store.connect(memory="2GB")
    subset = _subset_of(out)
    limits = {int(k): int(v) for k, v in pins["labeller_n"].items()}
    s7_failed = any(f.get("kind") == "arm" for f in B._lines(out / FAILURES))
    again = {} if s7_failed else labeller_subset(s7_table(LB._rows(out)), limits)  # the review: re-derived
    subset_bad = [] if {int(k): list(v) for k, v in again.items()} == subset else \
        ["labeller_subset.json differs from the subset re-derived from s7's rows"]
    doc = _read(out, con, pts, subset, bool(pins["dry_run"]))
    old = json.loads((out / "reading.json").read_text())
    problems = subset_bad + [f"reading.json differs in {k}" for k in READ_KEYS
                if json.dumps(doc.get(k), sort_keys=True, default=str) != json.dumps(old.get(k), sort_keys=True,
                                                                                    default=str)]
    tabs = doc.pop("_tables")
    if json.loads(json.dumps(tabs, default=str)) != json.loads((out / "tables.json").read_text()):
        problems.append("tables.json differs")
    if doc["status"] != "valid":
        problems.append(f"the map is {doc['status']}: {(doc.get('problems') or doc.get('dataset_problems'))[:2]}")
    rows = LB._rows(out)
    picks = {f"s7 at {z}": next((r for r in rows if int(r["size"]) == z), None) for z in sorted({int(r["size"])
                                                                                                 for r in rows})}
    lab = B._lines(out / LABELLER_ROWS)
    picks["labeller"] = lab[0] if lab else None
    problems += [f"no episode to replay: {k}" for k, r in picks.items() if r is None and k != "labeller"]
    for k, r in picks.items():
        if r is not None and not problems:
            problems += [f"replay {k}: {p}" for p in ge.replay_problems(out, con, int(r["es_episode_id"]))]
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=DRIVER, allow_abbrev=False)
    ap.add_argument("--mode", choices=("run", "recompute", "seeds"), required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--type", default="ccx33", choices=sorted(VCPU))
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--space", type=int, help="dry run: the first n space worlds")
    ap.add_argument("--heavy12", type=int, help="dry run: n heavy worlds at 12 (half per regime)")
    ap.add_argument("--heavy42", type=int, help="dry run: n heavy worlds at 42 (half per regime)")
    ap.add_argument("--labeller", help="dry run: the labeller subset's size per size, `12:1,42:0`")
    ap.add_argument("--warmup", type=int, default=WARMUP, help="dry run: another warm-up (horizon-12 smokes)")
    a = ap.parse_args(argv)
    if a.mode == "seeds":
        bad = W.clashes()
        print("[map] seeds: " + ("free" if not bad else "; ".join(bad)))
        return 0 if not bad else 2
    if not a.out_dir:
        ap.error("--out-dir is required")
    out = Path(a.out_dir)
    (out / f"{a.mode}.exit").unlink(missing_ok=True)
    filters = {k: getattr(a, k) for k in ("space", "heavy12", "heavy42") if getattr(a, k) is not None}
    if filters:  # a filtered dry run: a sample not named plays none
        filters = {k: filters.get(k, 0) for k in ("space", "heavy12", "heavy42")}
    lab = {int(k): int(v) for k, v in (x.split(":") for x in a.labeller.split(","))} if a.labeller else None
    try:
        if a.mode == "recompute":
            problems = recompute(out)
            print("[map] recompute " + ("MATCH" if not problems else f"MISMATCH {problems[:5]}"))
            code = 0 if not problems else 2
        else:
            code = run(out, workers=a.workers, type_=a.type, source_commit=a.source_commit, dataset=a.dataset,
                       dry_run=a.dry_run, horizon=a.horizon, filters=filters, labeller_n=lab, warmup=a.warmup)
    except ValueError as exc:
        print(f"[map] refused: {exc}", file=sys.stderr)
        B._exit_marker(out, a.mode, 2, str(exc))
        return 2
    except Exception as exc:  # noqa: BLE001 - the marker names the error, then it re-raises
        B._exit_marker(out, a.mode, 1, repr(exc))
        raise
    B._exit_marker(out, a.mode, code)
    return code


if __name__ == "__main__":
    sys.exit(main())
