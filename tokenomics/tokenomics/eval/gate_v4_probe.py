"""add-gate-v4 D10 steps 2-3, task 6.2 (rulings 10, 11): a probe of the world space at 12 producers for room after
the start. Under D9 (ADR-0078) the gate reads the orders placed after cycle W = 30, and the v4 draft registry's hard
families are filled there (the best member fills a median 0.999). Where in the world space does a strong stack still
leave room after the start?

**The sample** (ruling 11): `world_space.sample_worlds` under atlas `gate-v4-probe` (ADR-0057's lever ranges unchanged:
consumer and quantity multipliers, capacity scale, heterogeneity, shock rate, magnitude and duration, choice, shocks
on / off, demand pattern and its parameters), 12 producers, worlds 0 to N - 1 (N = 256, cut to 192 by the timing),
no drop by load (rho is reported as a coordinate). One episode a world (`episode_seeds(world, 1, "gate-v4-probe")`),
horizon 100, the world rules of D1 (`registry.V4_RULES`), W = 30. A world is shocked when its sample's `shocks`
column is on (the shock levers vary around the gate's `shocks-i`; reported). Every world and episode seed is reserved
in the newest tier (`order_es_worlds.post_v29_reserved_seeds`, source `gate_v4_probe`); a seed another source holds
refuses the run.

**Plays** (through the gate's job runner, `gate_cli.run_job`, rows in the gate's format with the after-W cells; events
on every play, `gate_events`): the five members U4 (`roster.U4`) and `k5_rf5x` x `random` (replicate 0, its keyed
draw), and `s6` as subject `rebuilt` (EXP-0179 `s6.pt` + EXP-0176 `s5_accept.pt`). Every `s6` play reports its bids
past the accept slots (`env.turn_beyond_k`; 64 / 48 / 48 at 12).

**Per world** (rows only; the classes rest on the five members): the best member = the member with the most units
delivered on the orders placed after W (ties to the lowest id), its fill after W (`aw_units` / `aw_ordered_units`)
and whether it died; the class:
- `dead`: the best member died;
- `saturated`: fill 0.95 or more;
- `thin`: from the cell's line (0.93 calm, 0.88 shocked) to under 0.95;
- `in_band`: 0.50 to under the line, split by the best member's fill of the orders placed in cycles 31-50 / 51-75 /
  76-100 (`fill_by_placement_v2.sql` over the dataset): `in_band_rising` when the last block is above the first by
  more than 0.05, else `in_band_flat`;
- `low`: under 0.50 (D10 names no class there; reported).
`s6` is reported, never deciding a class: its units after W over the best member's; a failed `s6` play leaves the
cell empty (the probe stays valid); a world where any `s6` bid passed the slots is flagged and its `s6` cell not read.

**The reading** (D10 step 3, pre-stated): **`room_found`** when at least a tenth of the sample is `in_band` (rising
and flat), with the lever bins named on which the in-band share is 0.25 or more; else **`no_room_12`**. The table by
lever: continuous levers and rho in quartile bins of the sample, categorical levers by value; per bin the share of
each class, the worlds whose best member died, the worlds where every member died, and `s6`'s median ratio.

**Validity** (a miss = `invalid`, exit 2): no member play failed; every world holds its five member rows; every row's
demand and shock digests equal across its world's plays; the dataset verifies and holds exactly the rows' episodes;
every recorded row's units equal the event query (`gate_events.unit_problems`).

**Timing** (ruling 11; the review): the run plays eight timing worlds first (all six arms, among worlds 0 to 191, at
the lever extremes: the corners of (load k_c x m_q, capacity scale, choice), shocks on in half), fits each arm's
seconds on load (a + b x load) and prices the sample (`size_plan`; wall x 1.2, EXP-0184 ran 1.19 x its raw price).
Over the priced factor (3 x EXP-0181's recorded 38 s a world), or an estimate over 10 vCPU-h at 256, the sample is
cut to 192; an estimate over 10 at 192 stops the run (exit 3, `sizes.json`): back to the superviser, who relaunches
with a guard of 1.5 x the estimate inside the director's 12. The launch's guard is 15 (>= 1.5 x 10).

**Play order and deadline** (the review): worlds 0 to 191 first (heaviest first inside), then 192 to 255, so a cut
leaves a prefix of the sample. On a deadline the finalise mode reads every planned world when all ended, else the first
192 when they ended (`deadline.cut`, the unfinished worlds named), else nothing: `undefined`, back to the director (exit
3). A member failure or a missing row inside a world read stays `invalid`. Dataset segments are closed every 16 rows;
a resume merges the rows written before their batch closed.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import platform
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import gate_v4_labeller as LB

REPO = LB.REPO
ATLAS = "gate-v4-probe"
SIZE = 12
N_WORLDS, N_CUT = 256, 192
HORIZON = 100
WARMUP = 30
DATASET = "EXP-0186-gate-v4-probe"
RESERVED_SOURCE = "gate_v4_probe"
S6_MODELS = REPO / "experiments/EXP-0179-rb-dagger42d/artifacts/run/read/models/s6.pt"
S6_HEAD = REPO / "experiments/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt"
UNITS_QUERY = LB.ANALYSES / "fill_by_placement_v2.sql"
LINES = {"calm": 0.93, "shocked": 0.88}
SATURATED, FLOOR, RISE = 0.95, 0.50, 0.05
BLOCKS = ((31, 50), (51, 75), (76, 100))
ROOM_SHARE, LEVER_SHARE = 0.10, 0.25
CLASSES = ("dead", "saturated", "thin", "in_band_rising", "in_band_flat", "low")
IN_BAND = ("in_band_rising", "in_band_flat")
# pricing (ruling 11): EXP-0181's recorded seconds a world at 12 (four U4 members + k5_rf5x x random ~ 23 s, s6 15.1 s)
BASE_WORLD_S, PRICED_FACTOR = 38.0, 3.0
ALLOWANCE, STOP_FACTOR, MARGIN = 10.0, 1.5, 1.2  # the superviser: the guard 15 >= 1.5 x the estimate; EXP-0184 1.19x
SETUP_S, TAIL_S = 420.0, 600.0
VCPU = {"ccx23": 4, "ccx33": 8, "ccx43": 16}
N_TIMING = 8
CLOSE_EVERY = 16  # dataset segments closed every ~16 rows (the review: not one per row)
ROWS, FAILURES, STAGING = LB.ROWS, LB.FAILURES, LB.STAGING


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


# --- the sample ---


def sample(n: int = N_WORLDS) -> list[Any]:
    return list(_sample(n))


@functools.lru_cache(maxsize=4)
def _sample(n: int) -> tuple[Any, ...]:
    from .world_space import sample_worlds

    return tuple(sample_worlds(ATLAS, SIZE, n))


def episode_of(point: Any) -> int:
    from .world_space import episode_seeds

    return int(episode_seeds(point.world_id, 1, ATLAS)[0])


def probe_seeds(n: int = N_WORLDS) -> set[int]:
    """Every world seed and episode seed of the probe (reserved as `RESERVED_SOURCE`)."""
    pts = sample(n)
    return {int(p.seed) for p in pts} | {episode_of(p) for p in pts}


def seed_problems(n: int = N_WORLDS) -> list[str]:
    """A probe seed another reserved source holds."""
    from ..train.order_es_worlds import every_reserved_seeds

    mine = probe_seeds(n)
    out = []
    for src, seeds in every_reserved_seeds().items():
        if src == RESERVED_SOURCE:
            continue
        both = mine & seeds
        if both:
            out.append(f"{len(both)} probe seeds held by {src}")
    return out


def regime_of(point: Any) -> str:
    return "shocked" if point.levers.shocks else "calm"


def load_of(point: Any) -> float:
    return float(point.levers.k_c) * float(point.levers.m_q)


def timing_worlds(points: Sequence[Any]) -> list[str]:
    """Eight worlds among 0 to N_CUT - 1 at the lever extremes (ruling 11; the review): the corners of (load k_c x m_q,
    capacity scale, choice), load and capacity scale by their rank in the pool, choice its first and last level, shocks
    on in half of the corners (the corner's parity); per corner the nearest world not yet taken (rank distance), with
    the shock wish dropped when no world of the corner has it."""
    pool = list(points[:N_CUT])
    if not pool:
        return []
    order_l = {p.world_id: i for i, p in enumerate(sorted(pool, key=lambda p: (load_of(p), p.index)))}
    order_c = {p.world_id: i for i, p in enumerate(sorted(pool, key=lambda p: (p.levers.capacity_scale, p.index)))}
    top = max(1, len(pool) - 1)
    choices = sorted({p.levers.choice for p in pool})
    taken: list[str] = []
    for a in (0, 1):
        for b in (0, 1):
            for k, c in enumerate((choices[0], choices[-1])):
                shocks = bool((a + b + k) % 2)

                def dist(p: Any) -> float:
                    return abs(order_l[p.world_id] / top - a) + abs(order_c[p.world_id] / top - b)

                free = [p for p in pool if p.world_id not in taken]
                cand = [p for p in free if p.levers.choice == c and p.levers.shocks == shocks] or \
                    [p for p in free if p.levers.choice == c] or free
                if cand:
                    taken.append(min(cand, key=lambda p: (dist(p), p.index)).world_id)
    return taken[:N_TIMING]


def jobs_for(point: Any) -> list[dict]:
    """The world's six jobs, in the gate's job format (v4 rules, W)."""
    from . import gate_cli as g
    from .registry import V4_RULES, slots_for, slots_text
    from .seeding import replicate_seed

    ep = episode_of(point)
    base: dict[str, Any] = {"world": point.world_id, "size": SIZE, "regime": regime_of(point),
                            "world_seed": int(point.seed), "episode": ep, "warmup_cycles": WARMUP,
                            "generator": {"generator": "world_space", "params": {
                                "producers": SIZE, "levers": point.levers.to_dict(),
                                "shock_window": list(point.shock_window)}}}
    for f in ("fund_mechanism", "partial_delivery", "fund_use", "replenish_bound"):
        base[f] = V4_RULES[f]
    slots = slots_for(V4_RULES["accept_slots"], SIZE)
    if slots is not None:
        base["accept_slots"] = slots_text(slots)
    out = [base | {"subject": g.CANDIDATE, "replicate": 0, "producing": g.REBUILT, "ordering": g.REBUILT,
                   "contract": g.JOINT_STACK, "action_seed": None, "arm": "s6"}]
    for m, mid in zip(members(), member_ids()):
        out.append(base | {"subject": mid, "replicate": 0, "producing": m.producing, "ordering": m.ordering,
                           "contract": m.contract, "action_seed": replicate_seed(point.world_id, ep, 0) if m.random
                           else None, "arm": mid})
    return [j | {"key": LB.key_of(j)} for j in out]


# --- plays (in workers) ---

_BEYOND: dict[str, int] = {}


def _init(horizon: int, pair: tuple[str, str]) -> None:
    from . import gate_cli as g
    from . import gate_rebuilt as grb

    g._init_worker(horizon, None, None, pair)
    orig = grb.play

    def play(job: Mapping[str, Any], env: Any, monitor: Any, p: tuple[str, str]) -> None:
        orig(job, env, monitor, p)
        if not hasattr(env, "turn_beyond_k"):
            raise RuntimeError("the rebuilt path's env keeps no turn_beyond_k: the accept-slot overflow is unread")
        _BEYOND["last"] = int(env.turn_beyond_k)

    grb.play = play  # type: ignore[assignment]  # this worker's process only


def play(args: tuple[dict, str, str]) -> dict[str, Any]:
    from . import gate_cli as g
    from .events import record as erec

    job, out, dataset = args
    eid = erec.episode_id(dataset, job["key"])
    _BEYOND.pop("last", None)
    t0 = time.perf_counter()
    gate_job = {k: v for k, v in job.items() if k not in ("arm", "key")}
    try:
        row = g.run_job(gate_job | {"es_dataset": dataset, "es_episode_id": eid,
                                    "es_work": str(Path(out) / "events" / STAGING / str(eid))})
    except Exception as e:  # noqa: BLE001 - a failure is a row (an s6 failure leaves its cell empty)
        row = {"check": "exception", "error_type": type(e).__name__, "message": str(e)}
    base = {"key": job["key"], "world": job["world"], "arm": job["arm"], "subject": job["subject"],
            "seconds": round(time.perf_counter() - t0, 3)}
    if "check" in row:
        return base | {"failure": row.get("error_type"), "check": row["check"],
                       "message": str(row.get("message", ""))[:2000]}
    return base | {"row": row, "es_episode_id": str(eid),
                   "beyond_k": _BEYOND.get("last") if job["arm"] == "s6" else None}


# --- the reading ---


def _fill(u: float, o: float) -> float | None:
    return u / o if o else None


def world_table(points: Sequence[Any], rows: Sequence[Mapping[str, Any]], fails: Sequence[Mapping[str, Any]],
                blocks: Mapping[int, Mapping[int, tuple[float, float]]]) -> tuple[list[dict], list[str]]:
    """Per world: the members' fills after W, the best member, its class and blocks, s6 (module docstring)."""
    from . import gate as G

    by: dict[str, dict[str, Mapping]] = {}
    for r in rows:
        by.setdefault(r["world"], {})[r["arm"]] = r
    failed = {(f["world"], f["arm"]) for f in fails}
    mids = member_ids()
    problems = [f"member play failed: {w} {a}" for w, a in sorted(failed) if a != "s6"]
    out = []
    for p in points:
        got = by.get(p.world_id, {})
        miss = [m for m in mids if m not in got]
        if miss:
            problems.append(f"{p.world_id}: no row for {miss[:2]}")
            continue
        mem = {m: G.row_from_dict(got[m]["row"]) for m in mids}
        digests = {(x.demand_digest, x.shock_digest) for x in mem.values()}
        s6r = G.row_from_dict(got["s6"]["row"]) if "s6" in got else None
        if s6r is not None:
            digests.add((s6r.demand_digest, s6r.shock_digest))
        if len(digests) != 1:
            problems.append(f"{p.world_id}: demand or shock digests differ across plays")
        best = max(mids, key=lambda m: (mem[m].aw_units, -mids.index(m)))
        b = mem[best]
        fill = _fill(float(b.aw_units), float(b.aw_ordered_units))
        reg = regime_of(p)
        eid = int(got[best]["es_episode_id"])
        bf = [(_fill(*_sum_blocks(blocks[eid], lo, hi)) if blocks.get(eid) else None)
              for lo, hi in BLOCKS]
        if b.dead:
            cls = "dead"
        elif fill is None or fill < FLOOR:
            cls = "low"
        elif fill >= SATURATED:
            cls = "saturated"
        elif fill >= LINES[reg]:
            cls = "thin"
        else:
            cls = "in_band_rising" if bf[0] is not None and bf[2] is not None and bf[2] > bf[0] + RISE \
                else "in_band_flat"
        s6 = {"failed": (p.world_id, "s6") in failed, "beyond_k": got.get("s6", {}).get("beyond_k")}
        if s6r is not None and not s6["beyond_k"]:
            s6 |= {"ratio": (s6r.aw_units / b.aw_units) if b.aw_units else None, "dead": s6r.dead,
                   "fill": _fill(float(s6r.aw_units), float(s6r.aw_ordered_units))}
        out.append({"world": p.world_id, "index": p.index, "regime": reg, "levers": p.levers.to_dict(),
                    "load": load_of(p), "best_member": best, "best_fill": fill, "best_dead": b.dead,
                    "all_dead": all(x.dead for x in mem.values()), "class": cls, "blocks": bf,
                    "fills": {m: _fill(float(x.aw_units), float(x.aw_ordered_units)) for m, x in mem.items()},
                    "s6": s6, "s6_flagged": bool(s6["beyond_k"])})
    return out, problems


def _sum_blocks(by_cycle: Mapping[int, tuple[float, float]], lo: int, hi: int) -> tuple[float, float]:
    """(units, ordered) of the orders placed in cycles lo to hi."""
    u = sum(v[1] for c, v in by_cycle.items() if lo <= c <= hi)
    o = sum(v[0] for c, v in by_cycle.items() if lo <= c <= hi)
    return u, o


def lever_table(worlds: Sequence[Mapping[str, Any]], rho: Mapping[str, float]) -> dict[str, Any]:
    """Per lever bin: the share of each class, the deaths, s6's median ratio (module docstring)."""
    from .world_space import CATEGORICAL, LEVERS

    cols: dict[str, dict[str, Any]] = {}
    for name in (*LEVERS, "rho"):
        vals = sorted(w["levers"][name] if name != "rho" else rho[w["world"]] for w in worlds)
        if not vals:
            continue
        q = [vals[min(len(vals) - 1, int(math.floor(k * len(vals) / 4)))] for k in (1, 2, 3)]

        def bin_of(v: float) -> str:
            i = sum(v >= x for x in q)
            lo = vals[0] if i == 0 else q[i - 1]
            hi = vals[-1] if i == 3 else q[i]
            return f"q{i + 1} [{lo:.3g}, {hi:.3g}]"

        cols[name] = {w["world"]: bin_of(w["levers"][name] if name != "rho" else rho[w["world"]]) for w in worlds}
    for name in CATEGORICAL:
        cols[name] = {w["world"]: str(w["levers"][name]) for w in worlds}
    params = sorted({k for w in worlds for k in (w["levers"].get("pattern_params") or {})})
    for name in params:  # D10: the demand pattern's parameters, quartiles over the worlds whose pattern has it
        vals = sorted(float(w["levers"]["pattern_params"][name]) for w in worlds
                      if name in (w["levers"].get("pattern_params") or {}))
        q = [vals[min(len(vals) - 1, int(math.floor(k * len(vals) / 4)))] for k in (1, 2, 3)]

        def pbin(w: Mapping[str, Any], name: str = name, vals: list = vals, q: list = q) -> str:
            pp = w["levers"].get("pattern_params") or {}
            if name not in pp:
                return "n/a"
            i = sum(float(pp[name]) >= x for x in q)
            lo = vals[0] if i == 0 else q[i - 1]
            hi = vals[-1] if i == 3 else q[i]
            return f"q{i + 1} [{lo:.3g}, {hi:.3g}]"

        cols[f"pattern:{name}"] = {w["world"]: pbin(w) for w in worlds}
    out: dict[str, Any] = {}
    for name, assign in cols.items():
        bins: dict[str, list[Mapping]] = {}
        for w in worlds:
            bins.setdefault(assign[w["world"]], []).append(w)
        out[name] = {}
        for b, ws in sorted(bins.items()):
            n = len(ws)
            ratios = [w["s6"]["ratio"] for w in ws if w["s6"].get("ratio") is not None]
            out[name][b] = {"n": n, **{c: sum(w["class"] == c for w in ws) / n for c in CLASSES},
                            "in_band": sum(w["class"] in IN_BAND for w in ws) / n,
                            "best_dead": sum(w["best_dead"] for w in ws), "all_dead": sum(w["all_dead"] for w in ws),
                            "s6_median_ratio": statistics.median(ratios) if ratios else None}
    return out


def complete_worlds(points: Sequence[Any], rows: Sequence[Mapping], fails: Sequence[Mapping]) -> list[str]:
    """Worlds whose five member plays all ended (a row or a failure); `s6` need not have."""
    ended: dict[str, set[str]] = {}
    for r in (*rows, *fails):
        ended.setdefault(r["world"], set()).add(r["arm"])
    mids = set(member_ids())
    return [p.world_id for p in points if mids <= ended.get(p.world_id, set())]


def read_set(points: Sequence[Any], rows: Sequence[Mapping], fails: Sequence[Mapping]) -> tuple[list[Any], dict]:
    """The worlds a reading rests on after a deadline (the review): every planned world when all ended; else, the
    plan's first N_CUT when those ended (the play order makes a cut leave a prefix); else none (`undefined`)."""
    done = set(complete_worlds(points, rows, fails))
    unfinished = [p.world_id for p in points if p.world_id not in done]
    if not unfinished:
        return list(points), {"cut": False, "unfinished": []}
    if len(points) > N_CUT and all(p.world_id in done for p in points[:N_CUT]):
        return list(points[:N_CUT]), {"cut": True, "read": N_CUT, "unfinished": unfinished}
    return [], {"cut": True, "read": 0, "unfinished": unfinished}


def reading(points: Sequence[Any], rows: Sequence[Mapping], fails: Sequence[Mapping],
            blocks: Mapping[int, Mapping[int, tuple[float, float]]], rho: Mapping[str, float],
            dry_run: bool = False, deadline: bool = False) -> dict[str, Any]:
    cut: dict[str, Any] = {"cut": False, "unfinished": []}
    if deadline:
        points, cut = read_set(points, rows, fails)
        if not points:
            return {"format": "gate-v4-probe-reading-v1", "status": "undefined", "problems": [], "dry_run": dry_run,
                    "label": None, "deadline": cut | {"why": f"fewer than {N_CUT} worlds ended before the deadline: "
                                                          "back to the director"}, "worlds_planned": 0}
    worlds, problems = world_table(points, rows, fails, blocks)
    doc: dict[str, Any] = {"format": "gate-v4-probe-reading-v1", "status": "invalid" if problems else "valid",
                           "problems": problems, "dry_run": dry_run, "worlds_planned": len(points), "deadline": cut}
    if problems:
        return doc
    n = len(worlds)
    share = {c: sum(w["class"] == c for w in worlds) / n for c in CLASSES} if n else {}
    in_band = sum(w["class"] in IN_BAND for w in worlds) / n if n else 0.0
    table = lever_table(worlds, rho)
    named = sorted(f"{lv}={b}" for lv, bins in table.items() for b, x in bins.items() if x["in_band"] >= LEVER_SHARE)
    label = "room_found" if n and in_band >= ROOM_SHARE else "no_room_12"
    return doc | {"label": label, "in_band_share": in_band, "class_shares": share, "levers_named": named
                  if label == "room_found" else [], "levers_at_quarter": named, "by_lever": table, "worlds": worlds,
                  "s6_flagged": sorted(w["world"] for w in worlds if w["s6_flagged"]),
                  "s6_failed": sorted(w["world"] for w in worlds if w["s6"]["failed"])}


def block_rows(con: Any) -> dict[int, dict[int, tuple[float, float]]]:
    """Per recorded episode: placement cycle -> (ordered, units), from `fill_by_placement_v2.sql`."""
    out: dict[int, dict[int, tuple[float, float]]] = {}
    for eid, placed, ordered, units in con.execute(
            f"SELECT episode_id, placed, ordered, units FROM ({UNITS_QUERY.read_text()})").fetchall():
        out.setdefault(int(eid), {})[int(placed)] = (float(ordered), float(units))
    return out


# --- size ---


def size_plan(points: Sequence[Any], timing_rows: Sequence[Mapping], type_: str = "ccx33") -> dict[str, Any]:
    """Each arm's seconds fitted on load over the timing worlds (least squares, a + b x load), the sample priced; over
    the priced factor cut to N_CUT; an estimate over ALLOWANCE at N_CUT: no run (module docstring)."""
    w = VCPU[type_]
    loads = {p.world_id: load_of(p) for p in points}
    by_arm: dict[str, list[tuple[float, float]]] = {}
    for r in timing_rows:
        by_arm.setdefault(r["arm"], []).append((loads[r["world"]], float(r["seconds"])))
    fit = {}
    for arm, xs in by_arm.items():
        mx, my = statistics.fmean(x for x, _ in xs), statistics.fmean(y for _, y in xs)
        sxx = sum((x - mx) ** 2 for x, _ in xs)
        b = sum((x - mx) * (y - my) for x, y in xs) / sxx if sxx else 0.0
        fit[arm] = (max(0.0, my - b * mx), max(0.0, b))

    def price(n: int) -> dict[str, Any]:
        cs = [max(1.0, a + b * loads[p.world_id]) for p in points[:n] for a, b in fit.values()]
        wall = max(sum(cs) / w, max(cs)) * MARGIN + SETUP_S + TAIL_S
        est = wall * w / 3600
        return {"worlds": n, "cpu_s": round(sum(cs), 1), "longest_s": round(max(cs), 1), "wall_s": round(wall, 1),
                "per_world_s": round(sum(cs) / n, 1), "estimate_vcpu_h": round(est, 3),
                "stop_vcpu_h": round(STOP_FACTOR * est, 3)}

    full = price(N_WORLDS)
    over = full["per_world_s"] > PRICED_FACTOR * BASE_WORLD_S or full["estimate_vcpu_h"] > ALLOWANCE
    plan = price(N_CUT) if over else full
    return {"run": plan["estimate_vcpu_h"] <= ALLOWANCE, "type": type_, "workers": w, "fit": fit, "full": full,
            "over_priced_factor": over, "plan": plan, "allowance": ALLOWANCE,
            "rule": f"each arm a + b x load over the {N_TIMING} timing worlds; over {PRICED_FACTOR} x "
                    f"{BASE_WORLD_S} s a world, or an estimate over {ALLOWANCE} at {N_WORLDS}, the sample is cut to "
                    f"{N_CUT}; an estimate over {ALLOWANCE} at {N_CUT} stops (exit 3, back to the superviser)"}


# --- the run ---


def run(out: Path, dataset: str, workers: int, source_commit: str, dry_run: bool, n: int, horizon: int,
        type_: str, log: Callable[[str], None] = print) -> int:
    import shutil

    from .events import store
    from .gate_rebuilt import checkpoint_problems

    out.mkdir(parents=True, exist_ok=True)
    pair = (str(S6_MODELS), str(S6_HEAD))
    bad = checkpoint_problems({"rebuilt_models": pair[0], "rebuilt_head": pair[1]},
                              {"rebuilt_models": LB._sha(S6_MODELS), "rebuilt_head": LB._sha(S6_HEAD)})
    if bad:
        raise ValueError(f"the checkpoint pair is not s6's: {bad}")
    points = sample(n)
    pins = {"format": "gate-v4-probe-v1", "dataset": dataset, "atlas": ATLAS, "n": n, "horizon": horizon,
            "warmup": WARMUP, "dry_run": dry_run, "source_commit": source_commit, "members": list(member_ids()),
            "query_sha256": LB._sha(UNITS_QUERY), "s6_sha256": [LB._sha(S6_MODELS), LB._sha(S6_HEAD)]}
    spec = out / "plan.json"
    if spec.exists() and json.loads(spec.read_text())["pins"] != pins:
        raise ValueError(f"{out} holds a run with other pins; refusing to resume")
    if not spec.exists():
        LB._write_atomic(spec, json.dumps({"pins": pins, "host": {"machine": platform.machine(),
                                                                  "node": platform.node()}}, indent=2) + "\n")
    con = store.connect(memory="2GB")
    done = LB._rows(out)
    LB._close(out, con, [r["es_episode_id"] for r in done if "es_episode_id" in r], log)
    staged = out / "events" / STAGING
    if staged.is_dir():
        shutil.rmtree(staged)
    failed_keys = {json.loads(x)["key"] for x in (out / FAILURES).read_text().splitlines()} \
        if (out / FAILURES).exists() else set()

    pending: list[str] = []  # rows written whose episodes wait for the next segment (closed every CLOSE_EVERY)

    def flush() -> None:
        if pending:
            LB._close(out, con, list(pending), log)
            pending.clear()

    def finish(r: dict) -> None:
        if "failure" in r:
            LB._append(out / FAILURES, r)
            log(f"[probe] FAILURE {r['key']}: {r['check']} {r['message'][:200]}")
            return
        LB._append(out / ROWS, r)
        pending.append(r["es_episode_id"])
        if len(pending) >= CLOSE_EVERY:
            flush()
        log(f"[probe] {r['arm']} {r['world']} units={float(r['row']['units']):g} {r['seconds']:.0f}s")

    def play_all(js: Sequence[dict]) -> None:
        have = {r["key"] for r in LB._rows(out)} | failed_keys
        todo = [j for j in js if j["key"] not in have]
        if todo:
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=_init,
                                     initargs=(horizon, pair)) as pool:
                for f in as_completed([pool.submit(play, (j, str(out), dataset)) for j in todo]):
                    finish(f.result())
        flush()

    by_id = {p.world_id: p for p in points}
    timing = [w for w in timing_worlds(points) if w in by_id]
    t_jobs = [j for w in timing for j in jobs_for(by_id[w])]
    log(f"[probe] timing: {len(timing)} worlds, {len(t_jobs)} plays")
    play_all(t_jobs)
    t_keys = {j["key"] for j in t_jobs}
    sp = size_plan(points, [r for r in LB._rows(out) if r["key"] in t_keys], type_)
    if dry_run:
        sp = sp | {"run": True, "plan": sp["plan"] | {"worlds": n}}
    LB._write_atomic(out / "sizes.json", json.dumps(sp, indent=2, sort_keys=True) + "\n")
    if not sp["run"]:
        log(f"[probe] no run: estimate {sp['plan']['estimate_vcpu_h']} over {ALLOWANCE} at {sp['plan']['worlds']}")
        return 3
    keep = points[:min(n, int(sp["plan"]["worlds"]))]
    log(f"[probe] {len(keep)} worlds, estimate {sp['plan']['estimate_vcpu_h']} vCPU-h")
    # the play order (the review): worlds 0 to N_CUT - 1 first, heaviest first inside, then the rest, so a deadline
    # leaves a prefix and, with the first N_CUT ended, the reading of the N_CUT plan
    js = sorted((j for p in keep for j in jobs_for(p)),
                key=lambda j: (by_id[j["world"]].index >= N_CUT, -load_of(by_id[j["world"]]), by_id[j["world"]].index))
    play_all(js)
    return finalise(out, dataset, source_commit, con, keep, dry_run, log)


def finalise(out: Path, dataset: str, source_commit: str, con: Any, points: Sequence[Any], dry_run: bool,
             log: Callable[[str], None] = print, deadline: bool = False) -> int:
    from ..train.order_es_worlds import _rho
    from . import gate as G
    from . import gate_events as ge

    keep = {p.world_id for p in points}
    rows = [r for r in LB._rows(out) if r["world"] in keep]
    fails = [json.loads(x) for x in (out / FAILURES).read_text().splitlines()] if (out / FAILURES).exists() else []
    fails = [f for f in fails if f["world"] in keep]
    ge.finish(out, con, source_commit, dataset)
    bad = ge.verify(out, con)
    have = ge.episode_ids(out, con)
    want = {int(r["es_episode_id"]) for r in LB._rows(out)}
    bad += [f"row without an episode: {e}" for e in sorted(want - have)] + [
        f"episode without a row: {e}" for e in sorted(have - want)]
    grows = [G.row_from_dict(r["row"]) for r in LB._rows(out)]
    bad += ge.unit_problems(out, con, grows, dataset, (SIZE,))
    blocks = block_rows(con)
    rho = {p.world_id: _rho(p) for p in points}
    doc = reading(points, rows, fails, blocks, rho, dry_run, deadline)
    doc["dataset_problems"] = bad
    if bad:
        doc["status"] = "invalid"
    doc["source_commit"] = source_commit
    LB._write_atomic(out / "blocks.json", json.dumps({str(k): {str(c): v for c, v in sorted(d.items())}
                                                      for k, d in sorted(blocks.items())}, sort_keys=True) + "\n")
    LB._write_atomic(out / "reading.json", json.dumps(doc, indent=2, sort_keys=True, default=str) + "\n")
    log(f"[probe] status {doc['status']}; label {doc.get('label')}; in band {doc.get('in_band_share')}")
    return 0 if doc["status"] == "valid" else 3 if doc["status"] == "undefined" else 2


def recompute(out: Path) -> int:
    """The reading rebuilt from rows.jsonl and the saved block table, the dataset verified, the query re-run against
    the saved blocks: MATCH 0 / MISMATCH 2."""
    from ..train.order_es_worlds import _rho
    from . import gate_events as ge
    from .events import store

    pins = json.loads((out / "plan.json").read_text())["pins"]
    old = json.loads((out / "reading.json").read_text())
    n = int(json.loads((out / "sizes.json").read_text())["plan"]["worlds"])
    points = sample(int(pins["n"]))[:n]
    keep = {p.world_id for p in points}
    rows = [r for r in LB._rows(out) if r["world"] in keep]
    fails = [json.loads(x) for x in (out / FAILURES).read_text().splitlines()] if (out / FAILURES).exists() else []
    saved = {int(k): {int(c): tuple(v) for c, v in d.items()} for k, d in json.loads(
        (out / "blocks.json").read_text()).items()}
    con = store.connect(memory="2GB")
    vbad = ge.verify(out, con)
    store.attach_views(con, out / "events" / "dataset")
    again = block_rows(con)
    from . import gate as G

    ubad = ge.unit_problems(out, con, [G.row_from_dict(r["row"]) for r in LB._rows(out)], pins["dataset"], (SIZE,))
    deadline = bool((old.get("deadline") or {}).get("cut"))
    doc = reading(points, rows, [f for f in fails if f["world"] in keep], saved,
                  {p.world_id: _rho(p) for p in points}, bool(pins["dry_run"]), deadline)
    if old.get("dataset_problems") or ubad or vbad:
        doc["status"] = "invalid"
    keys = ("status", "label", "in_band_share", "class_shares", "levers_named", "by_lever", "worlds", "deadline")
    diff = [k for k in keys if json.dumps(doc.get(k), sort_keys=True, default=str)
            != json.dumps(old.get(k), sort_keys=True, default=str)]
    ok = not diff and again == saved
    if ok and doc["status"] == "invalid":
        print(f"[probe] recompute MATCH (invalid as recorded: {(old.get('dataset_problems') or ubad or vbad)[:2]})")
        return 2
    print("[probe] recompute " + ("MATCH" if ok else f"MISMATCH {diff} verify {vbad[:2]} units {ubad[:2]} "
                                  f"blocks {'equal' if again == saved else 'differ'}"))
    return 0 if ok else 2


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("run", "finalise", "recompute", "seeds"), required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--type", default="ccx33", choices=sorted(VCPU))
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worlds", type=int, default=N_WORLDS, help="dry run: the first n worlds")
    ap.add_argument("--horizon", type=int, default=HORIZON, help="dry run: the horizon")
    a = ap.parse_args(argv)
    if a.mode == "seeds":
        bad = seed_problems()
        print("[probe] seeds: " + ("free" if not bad else "; ".join(bad)))
        return 0 if not bad else 2
    if not a.out_dir:
        ap.error("--out-dir is required")
    out = Path(a.out_dir)
    if a.mode == "recompute":
        return recompute(out)
    if a.mode == "finalise":  # the deadline path: the dataset, the checks and the reading from the rows played
        from .events import store

        pins = json.loads((out / "plan.json").read_text())["pins"]
        n = int(json.loads((out / "sizes.json").read_text())["plan"]["worlds"])
        con = store.connect(memory="2GB")
        LB._close(out, con, [r["es_episode_id"] for r in LB._rows(out) if "es_episode_id" in r], print)
        return finalise(out, pins["dataset"], pins["source_commit"], con, sample(int(pins["n"]))[:n],
                        bool(pins["dry_run"]), deadline=True)
    if not a.dry_run:
        problems = seed_problems()
        if a.worlds != N_WORLDS or a.horizon != HORIZON:
            problems.append("a filter needs --dry-run")
        if len(a.source_commit) != 40:
            problems.append("a real run needs a 40-hex --source-commit")
        if platform.machine() not in ("x86_64", "AMD64"):
            problems.append(f"a real run needs an x86 host, got {platform.machine()}")
        if problems:
            print("[probe] refused: " + "; ".join(problems))
            return 2
    return run(out, a.dataset, a.workers, a.source_commit, a.dry_run, a.worlds, a.horizon, a.type)


if __name__ == "__main__":
    sys.exit(main())
