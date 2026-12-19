"""add-gate-v4 D11, ruling 13, tasks 7.1 / 7.2: the corner read of the hard family `ws_heavy` (heavy load on thin
capacity) at 12 and 42 producers. Play only, no fit; not an acceptance read.

**The sample** (`gate_v4_worlds`, the leaf module; rulings 14, 15): per size two streams, calm (no shocks, the demand
pattern from the hypercube, every kind) and shocked (`shocks-i`: `drift` with shocks at the neutral levers). Each is the atlas's lever distribution with k_c and m_q on
[9.1 / 8, 8] and the capacity scale on [0.25, 0.5], log-uniform, and a draw is kept when its load k_c x m_q is above
9.1. The first 48 kept draws per regime at 12 and the first 16 at 42, in draw order. One episode a world (stage
`gate-v4-heavy`), horizon 100, the world rules of D1 (`registry.V4_RULES`), W = 30. Every draw of the pools is reserved
in the newest tier (source `gate_v4_heavy`).

**Plays** (the gate's job runner, `gate_cli.run_job`, rows in the gate's format with the after-W cells; events on every
play), eight a world:
- the seven hand-written members: the four of U4, `k5_rf5x` x `random` (replicate 0, its keyed draw), and the member
  without the upgrade refusal, `k5_rf3x_nocap` (EXP-0161, rebuild ruling 43: `k5_rf5x_nocap` with rf5's upgrade
  refusal off), with `makeable_split` and with `mww_keyed`;
- `s6` as subject `rebuilt` (EXP-0179 `s6.pt` + EXP-0176 `s5_accept.pt`).

**The family's accept slots** (D11 step 2; ADR-0075's rule): at 12, 256 / 96 / 96, from EXP-0186's recorded `s6` lists
(`accept_lists.sql`: the longest bid list 75, reservations 2, pending 0); at 42, 2,048 / 128 / 96 (ruling 14 as amended,
d27a866b): short local `s6` plays on the family's 42-producer worlds reached 390 bids, rising on a shocked `sparse_f14`
world, so the v4 value 1,024 would leave its half line (512) close.
Every job of the size carries them. **The timing step checks them first** on its `s6` plays (`accept_lists.sql` over the timing
episodes): any list longer than half its slots stops the run before the read (exit 3, back to the superviser): bids
over 128 at 12 / 1,024 at 42, reservations over 48 / 64, pending over 48 / 48. The counts go to `timing.json`. In the
read, a world where any `s6` bid passed the slots (`env.turn_beyond_k`) is flagged and its `s6` cell not read.

**The labeller** (the stage-B planner with level buying, `gate_v4_labeller`'s job path, its world configuration hashed
against the gate job's): on the first eight in-band worlds at 12 in a fixed order (calm and shocked alternating, each in
draw order), played after the 12-producer read; with fewer in band it plays on those, and the record says so
(`labeller_short`). Its units after W come from the event record (`fill_by_placement_v2.sql`
over its episode). A reference, never a member (D4); a failure of its play leaves its cell empty.

**Per world** (the seven members decide): the best member = the most units on the orders placed after W (ties to the
lowest id); the class from its fill after W, as the probe's: `dead`, `saturated` (0.95 or more), `thin` (the cell's line,
0.93 calm / 0.88 shocked, to 0.95), `in_band_rising` / `in_band_flat` (0.50 to the line; rising when its fill of the
orders placed in cycles 76-100 is above that of cycles 31-50 by more than 0.05), `low` (under 0.50).

**The reading** (D11 step 5, pre-stated):
- **`family_stands`** when at least a third of the worlds are in band in each of the four cells (12 / 42 x calm /
  shocked); else **`family_thin`**, the short cells named;
- **the roster:** `no_refusal_joins` when a `k5_rf3x_nocap` member, each counted on its own, sets the baseline on a
  tenth or more of the in-band worlds (both sizes pooled; the joining members named), else `no_refusal_stays_out`.

Reported, never deciding: per world the member that sets the baseline, `s6` and the labeller over it, `s6`'s working
capacity at the end and held stock over the best member's, the fill by block after W; per cell the class shares and the
baseline members.

**Validity** (a miss: `invalid`, exit 2): no member play failed; every world holds its seven member rows; every play of a
world has equal demand and shock digests; the labeller's world digest, at play and as recorded, equals the one the
dataset records on its world's gate member episode; the dataset verifies and holds
exactly the rows' episodes; every recorded gate row's units equal the event query (`gate_events.unit_problems`).

**Size:** the timing step plays every arm on four worlds per size (per regime the lightest and the heaviest kept), and
the labeller on the heaviest calm and shocked timing world at 12 (reported apart unless chosen later); it fits each
arm's seconds per size as a + b x load, prices the labeller at its longest timing play, and prices the read: wall = max(CPU-s / workers, the longest play) x 1.2 +
setup + tail. An estimate over 20 vCPU-h (the allowance on G2), a list over half its slots, or a size x regime pool
short of its target (never widened), stops the run (exit 3). The load k_c x m_q is named so everywhere; the tightness
rho is reported per world beside it."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import gate_v4_labeller as LB
from . import gate_v4_probe as P
from . import gate_v4_worlds as V

REPO = LB.REPO
SIZES = V.HEAVY_SIZES
HORIZON = 100
WARMUP = 30
DATASET = "EXP-0187-gate-v4-heavy"
S6_MODELS, S6_HEAD = P.S6_MODELS, P.S6_HEAD
UNITS_QUERY = LB.ANALYSES / "fill_by_placement_v2.sql"
LISTS_QUERY = LB.ANALYSES / "accept_lists.sql"  # named literally (DIAGNOSTICS 69)
SLOTS = {12: (256, 96, 96), 42: (2048, 128, 96)}  # ruling 14 as amended (d27a866b)
LIST_KINDS = ("bids", "reservations", "pending")
LINES = P.LINES
SATURATED, FLOOR, RISE = P.SATURATED, P.FLOOR, P.RISE
BLOCKS = P.BLOCKS
CLASSES, IN_BAND = P.CLASSES, P.IN_BAND
STAND_SHARE, ROSTER_SHARE = 1 / 3, 0.10
N_LABELLER = 8
ALLOWANCE, MARGIN = 20.0, 1.2
SETUP_S, TAIL_S = 420.0, 1200.0  # TAIL_S: finalise + recompute, in the estimate and in the job's stop (sizes.json)
N_LABELLER_TIMING = 2  # the labeller in the timing step: the heaviest calm and the heaviest shocked timing world at 12
VCPU = P.VCPU
ROWS, FAILURES, STAGING = LB.ROWS, LB.FAILURES, LB.STAGING
LABELLER = "labeller"


def members() -> tuple[Any, ...]:
    from .baselines import K5_RF3X_NOCAP
    from .roster import K5X, U4, RosterMember, contract_for, is_stochastic

    out = []
    for mid in (*U4, f"{K5X}/random", f"{K5_RF3X_NOCAP}/makeable_split", f"{K5_RF3X_NOCAP}/mww_keyed"):
        p, o = mid.split("/", 1)
        out.append(RosterMember(p, o, contract_for(p, o), is_stochastic(p, o)))
    return tuple(out)


def member_ids() -> tuple[str, ...]:
    from .roster import member_id

    return tuple(member_id(m.producing, m.ordering) for m in members())


def no_refusal_ids() -> tuple[str, ...]:
    from .baselines import K5_RF3X_NOCAP

    return tuple(m for m in member_ids() if m.startswith(K5_RF3X_NOCAP + "/"))


def points(size: int, targets: Mapping[int, int] | None = None) -> list[Any]:
    return V.heavy_points(size, None if targets is None else dict(targets))


def regime_of(point: Any) -> str:
    return "shocked" if point.levers.shocks else "calm"


load_of = V.load_of


def _base(point: Any) -> dict[str, Any]:
    from .registry import V4_RULES, slots_text

    base: dict[str, Any] = {"world": point.world_id, "size": point.size, "regime": regime_of(point),
                            "world_seed": int(point.seed), "episode": V.heavy_episode(point),
                            "warmup_cycles": WARMUP,
                            "generator": {"generator": "world_space", "params": {
                                "producers": point.size, "levers": point.levers.to_dict(),
                                "shock_window": list(point.shock_window)}}}
    for f in ("fund_mechanism", "partial_delivery", "fund_use", "replenish_bound"):
        base[f] = V4_RULES[f]
    base["accept_slots"] = slots_text(SLOTS[point.size])
    return base


def jobs_for(point: Any) -> list[dict]:
    """The world's eight gate jobs (v4 rules, W, the family's slots)."""
    from . import gate_cli as g
    from .seeding import replicate_seed

    base = _base(point)
    ep = base["episode"]
    out = [base | {"subject": g.CANDIDATE, "replicate": 0, "producing": g.REBUILT, "ordering": g.REBUILT,
                   "contract": g.JOINT_STACK, "action_seed": None, "arm": "s6"}]
    for m, mid in zip(members(), member_ids()):
        out.append(base | {"subject": mid, "replicate": 0, "producing": m.producing, "ordering": m.ordering,
                           "contract": m.contract, "action_seed": replicate_seed(point.world_id, ep, 0) if m.random
                           else None, "arm": mid})
    return [j | {"key": LB.key_of(j)} for j in out]


def labeller_job(point: Any, horizon: int) -> dict:
    """The labeller's job on a world, as `gate_v4_labeller.labeller_job` carries a gate entry (the entry under
    `spend_cutoff`, turned to `spend_receipts` + `fund_use = asked` at play; `bound = headroom`; the family's slots)."""
    from .registry import WorldEntry

    ep = V.heavy_episode(point)
    e = WorldEntry(id=point.world_id, split="development", family=V.HEAVY_FAMILY, size=point.size,
                   regime=regime_of(point), world_seed=int(point.seed), episode_seeds=(ep,),
                   generator=_base(point)["generator"])
    entry = e.to_dict() | {"fund_mechanism": "spend_cutoff", "partial_delivery": "by_part"}
    job = {"kind": "labeller", "part": "G4", "size": point.size, "world": point.world_id, "episode": ep,
           "regime": e.regime, "family": e.family, "replicate": 0, "horizon": horizon, "entry": entry,
           "combo": LB.COMBO, "bound": LB.BOUND, "subject": LB.LABELLER, "slots": list(SLOTS[point.size]),
           "arm": LABELLER}
    return job | {"key": LB.key_of({k: v for k, v in job.items() if k != "arm"})}


def recorded_digests(con: Any, out: Path) -> dict[int, str]:
    """Per recorded episode, the `config_digest` the dataset's `episodes` table holds (the review: the labeller's world is
    checked against the gate member's recorded world, not a re-built one). The dataset is not finished during the run:
    the one table is read directly."""
    ep = out / "events" / "dataset" / "episodes"
    return {int(e): str(d) for e, d in con.execute(
        f"SELECT episode_id, config_digest FROM read_parquet('{ep}/*.parquet')").fetchall()}


def member_digest(con: Any, out: Path, dataset: str, point: Any) -> str:
    """The recorded world digest of the world's first member play (U4's first), which every gate play shares."""
    from .events import record as erec

    key = jobs_for(point)[1]["key"]
    return recorded_digests(con, out)[int(erec.episode_id(dataset, key))]


def labeller_digest_problems(con: Any, out: Path, dataset: str, rows: Sequence[Mapping[str, Any]],
                             pts: Sequence[Any]) -> list[str]:
    """Each labeller episode's recorded world digest against its world's member episode's (finalise and recompute)."""
    by_id = {p.world_id: p for p in pts}
    rec = recorded_digests(con, out)
    from .events import record as erec

    bad = []
    for r in rows:
        if r["arm"] != LABELLER or r["world"] not in by_id:
            continue
        want = rec.get(int(erec.episode_id(dataset, jobs_for(by_id[r["world"]])[1]["key"])))
        got = rec.get(int(r["es_episode_id"]))
        if want is None or got != want:
            bad.append(f"labeller world differs from the gate member's: {r['world']} {str(got)[:12]} / {str(want)[:12]}")
    return bad


# --- plays (in workers) ---


def _init_labeller(horizon: int) -> None:
    from . import gate_cli as g

    g._init_worker(horizon, None, None)


def play_labeller(args: tuple[dict, str, str, str]) -> dict[str, Any]:
    """`gate_v4_labeller.play_labeller`'s path (`rb_receipts_v_read.play` of the stage-B planner under `invest:utilg`,
    recorded through `rb_record`), with the world hashed against this world's gate job (`want`)."""
    from ..train import rb_dagger_level as L
    from . import rb_receipts_v_read as rv
    from .contract import ContractViolation
    from .events import rb_record as rr
    from .events import record as erec
    from .routing_audit import config_digest

    job, out, dataset, want = args
    key = job["key"]
    try:
        envs: list = []
        gjob = {k: v for k, v in job.items() if k != "arm"}
        with rr.recorded(envs):
            j = rv._with_signal(gjob | {"job_id": f"invest:utilg|{job['world']}|{job['episode']}",
                                        "kind": "teacher_b", "arm": "invest:utilg"}, LB.SIGNAL)
            with L._Patched():
                row = rv.play(j)
        got = config_digest(envs[-1].config)
        if got != want:
            raise ContractViolation("config_digest", f"{key}: the labeller's world hashes {got[:12]}, the gate job's "
                                                     f"{want[:12]}")
        eid = erec.episode_id(dataset, key)
        work = Path(out) / "events" / STAGING / str(eid)
        rr.write_job(work, eid, rr.job_tables(envs[-1], dataset=dataset, job_key=key, arm=LABELLER,
                                              world=job["world"], world_seed=int(job["entry"]["world_seed"]),
                                              seed=int(job["episode"]), horizon=int(job["horizon"]),
                                              seconds=float(row.get("seconds") or 0.0)))
    except Exception as exc:  # noqa: BLE001 - a failure is a row
        from .contract import ContractViolation as CV

        return {"key": key, "world": job["world"], "arm": LABELLER, "failure": type(exc).__name__,
                "check": exc.check if isinstance(exc, CV) else "exception", "message": str(exc)[:2000]}
    return {"key": key, "world": job["world"], "arm": LABELLER, "subject": LB.LABELLER,
            "units": float(row["units"]), "dead": bool(row.get("dead")), "demand_digest": row.get("demand_digest"),
            "shock_digest": row.get("shock_digest"), "seconds": float(row.get("seconds") or 0.0),
            "config_digest": got, "es_episode_id": str(eid)}


# --- the reading ---


def _fill(u: float, o: float) -> float | None:
    return u / o if o else None


def lists_of(con: Any) -> dict[int, dict[str, int]]:
    """Per recorded episode with accept turns: its longest lists (`accept_lists.sql`)."""
    return {int(e): {"bids": int(b), "reservations": int(r), "pending": int(p)}
            for e, b, r, p in con.execute(LISTS_QUERY.read_text()).fetchall()}


def slot_problems(lists: Mapping[int, Mapping[str, int]], sizes_of: Mapping[int, int]) -> list[str]:
    """Lists longer than half their slots (the timing step's check)."""
    out = []
    for e, d in sorted(lists.items()):
        s = sizes_of.get(e)
        if s is None:
            continue
        for k, cap in zip(LIST_KINDS, SLOTS[s]):
            if d[k] > cap // 2:
                out.append(f"episode {e} at {s}: {k} list {d[k]} over half of {cap}")
    return out


def world_table(pts: Sequence[Any], rows: Sequence[Mapping[str, Any]], fails: Sequence[Mapping[str, Any]],
                blocks: Mapping[int, Mapping[int, tuple[float, float]]]) -> tuple[list[dict], list[str]]:
    """Per world: the members' fills after W, the best member, its class and blocks, `s6`, the labeller; the load
    k_c x m_q and, beside it, the tightness rho (reported)."""
    from ..train.order_es_worlds import _rho
    from . import gate as G

    by: dict[str, dict[str, Mapping]] = {}
    for r in rows:
        by.setdefault(r["world"], {})[r["arm"]] = r
    failed = {(f["world"], f["arm"]) for f in fails}
    mids = member_ids()
    problems = [f"member play failed: {w} {a}" for w, a in sorted(failed) if a not in ("s6", LABELLER)]
    problems += [f"labeller world differs: {f['world']} {f['message'][:120]}" for f in fails
                 if f["arm"] == LABELLER and f.get("check") == "config_digest"]
    out = []
    for p in pts:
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
        lab = got.get(LABELLER)
        if lab is not None:
            digests.add((lab["demand_digest"], lab["shock_digest"]))
        if len(digests) != 1:
            problems.append(f"{p.world_id}: demand or shock digests differ across plays")
        best = max(mids, key=lambda m: (mem[m].aw_units, -mids.index(m)))
        b = mem[best]
        fill = _fill(float(b.aw_units), float(b.aw_ordered_units))
        reg = regime_of(p)
        eid = int(got[best]["es_episode_id"])
        bf = [(_fill(*P._sum_blocks(blocks[eid], lo, hi)) if blocks.get(eid) else None) for lo, hi in BLOCKS]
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
                   "fill": _fill(float(s6r.aw_units), float(s6r.aw_ordered_units)),
                   "working_ratio": (s6r.working_end / b.working_end) if b.working_end else None,
                   "held_ratio": (s6r.holding_units_per_cycle / b.holding_units_per_cycle)
                   if b.holding_units_per_cycle else None}
        labeller: dict[str, Any] | None = None
        if lab is not None:
            lb = blocks.get(int(lab["es_episode_id"]))
            lu, lo = P._sum_blocks(lb, WARMUP + 1, 10 ** 9) if lb else (None, None)
            labeller = {"aw_units": lu, "aw_ordered_units": lo, "dead": lab["dead"],
                        "ratio": (lu / b.aw_units) if lu is not None and b.aw_units else None}
        elif (p.world_id, LABELLER) in failed:
            labeller = {"failed": True}
        out.append({"world": p.world_id, "size": p.size, "index": p.index, "regime": reg,
                    "levers": p.levers.to_dict(), "load": load_of(p), "rho": _rho(p), "best_member": best, "best_fill": fill,
                    "best_dead": b.dead, "all_dead": all(x.dead for x in mem.values()), "class": cls, "blocks": bf,
                    "fills": {m: _fill(float(x.aw_units), float(x.aw_ordered_units)) for m, x in mem.items()},
                    "s6": s6, "s6_flagged": bool(s6["beyond_k"]), "labeller": labeller})
    return out, problems


def labeller_worlds(worlds: Sequence[Mapping[str, Any]], n: int = N_LABELLER, any_class: bool = False) -> list[str]:
    """The first n in-band worlds at 12 in the fixed order: calm and shocked alternating, each in draw order. A dry run
    at a horizon under W reads nothing after W, so no world is in band: `any_class` takes every world instead."""
    by = {r: [w for w in worlds if w["size"] == 12 and w["regime"] == r and (any_class or w["class"] in IN_BAND)]
          for r in V.REGIMES}
    for r in by:
        by[r].sort(key=lambda w: w["index"])
    order: list[str] = []
    for i in range(max((len(v) for v in by.values()), default=0)):
        for r in V.REGIMES:
            if i < len(by[r]):
                order.append(by[r][i]["world"])
    return order[:n]


def reading(pts: Sequence[Any], rows: Sequence[Mapping], fails: Sequence[Mapping],
            blocks: Mapping[int, Mapping[int, tuple[float, float]]], dry_run: bool = False,
            n_labeller: int = N_LABELLER, any_class: bool = False) -> dict[str, Any]:
    worlds, problems = world_table(pts, rows, fails, blocks)
    doc: dict[str, Any] = {"format": "gate-v4-heavy-reading-v1", "status": "invalid" if problems else "valid",
                           "problems": problems, "dry_run": dry_run, "worlds_planned": len(pts)}
    if problems:
        return doc
    cells: dict[str, Any] = {}
    for s in sorted({w["size"] for w in worlds}):
        for r in V.REGIMES:
            ws = [w for w in worlds if w["size"] == s and w["regime"] == r]
            n = len(ws)
            base: dict[str, int] = {}
            for w in ws:
                base[w["best_member"]] = base.get(w["best_member"], 0) + 1
            ratios = [w["s6"]["ratio"] for w in ws if w["s6"].get("ratio") is not None]
            cells[f"{s}:{r}"] = {"n": n, **{c: (sum(w["class"] == c for w in ws) / n if n else None) for c in CLASSES},
                                 "in_band": sum(w["class"] in IN_BAND for w in ws) / n if n else None,
                                 "baseline_members": dict(sorted(base.items())),
                                 "s6_median_ratio": statistics.median(ratios) if ratios else None,
                                 "s6_flagged": sum(w["s6_flagged"] for w in ws)}
            if r == "calm":  # ruling 15: the calm cells by pattern kind (reported)
                kinds: dict[str, list[Mapping[str, Any]]] = {}
                for w in ws:
                    kinds.setdefault(w["levers"]["pattern"], []).append(w)
                cells[f"{s}:{r}"]["by_pattern"] = {k: {"n": len(v), "in_band": sum(w["class"] in IN_BAND for w in v)
                                                       / len(v), "never_deciding": True}
                                                   for k, v in sorted(kinds.items())}
    short = sorted(k for k, c in cells.items() if c["in_band"] is None or c["in_band"] < STAND_SHARE)
    missing = [f"{s}:{r}" for s in SIZES for r in V.REGIMES if f"{s}:{r}" not in cells]
    family = "family_stands" if not short and not missing else "family_thin"
    band = [w for w in worlds if w["class"] in IN_BAND]
    # D11: a member that sets the baseline on a tenth of the in-band worlds or more (each member on its own)
    share = {m: (sum(w["best_member"] == m for w in band) / len(band) if band else None) for m in no_refusal_ids()}
    joins = sorted(m for m, x in share.items() if x is not None and x >= ROSTER_SHARE)
    roster = "no_refusal_joins" if joins else "no_refusal_stays_out"
    chosen = labeller_worlds(worlds, n_labeller, any_class)
    lab = [w for w in worlds if w["world"] in chosen]
    timing_lab = {w["world"]: w["labeller"] for w in worlds if w["labeller"] is not None and w["world"] not in chosen}
    return doc | {"labeller_worlds": chosen, "labeller_short": len(chosen) < n_labeller,
                  "labeller_timing": timing_lab, "family": family, "cells_short": short + missing, "cells": cells, "roster": roster,
                  "no_refusal_baseline_share_in_band": share, "no_refusal_joining": joins, "in_band_worlds": len(band),
                  "labeller": {w["world"]: w["labeller"] for w in lab}, "worlds": worlds,
                  "s6_flagged": sorted(w["world"] for w in worlds if w["s6_flagged"]),
                  "s6_failed": sorted(w["world"] for w in worlds if w["s6"]["failed"])}


def block_rows(con: Any) -> dict[int, dict[int, tuple[float, float]]]:
    out: dict[int, dict[int, tuple[float, float]]] = {}
    for eid, placed, ordered, units in con.execute(
            f"SELECT episode_id, placed, ordered, units FROM ({UNITS_QUERY.read_text()})").fetchall():
        out.setdefault(int(eid), {})[int(placed)] = (float(ordered), float(units))
    return out


# --- size ---


def timing_worlds(pts: Sequence[Any]) -> list[str]:
    """Per size and regime the lightest and the heaviest kept world (by load)."""
    out: list[str] = []
    for s in sorted({p.size for p in pts}):
        for r in V.REGIMES:
            ws = sorted((p for p in pts if p.size == s and regime_of(p) == r), key=lambda p: (load_of(p), p.index))
            for p in (ws[:1] + ws[-1:]) if len(ws) > 1 else ws:
                if p.world_id not in out:
                    out.append(p.world_id)
    return out


def size_plan(pts: Sequence[Any], timing_rows: Sequence[Mapping], lab_n: int, type_: str = "ccx33",
              lab_s: Sequence[float] = ()) -> dict:
    """Each arm's seconds per size fitted on load over the timing worlds (a + b x load), the read priced; an estimate
    over ALLOWANCE stops (module docstring)."""
    w = VCPU[type_]
    by_id = {p.world_id: p for p in pts}
    by: dict[tuple[int, str], list[tuple[float, float]]] = {}
    for r in timing_rows:
        p = by_id[r["world"]]
        by.setdefault((p.size, r["arm"]), []).append((load_of(p), float(r["seconds"])))
    fit: dict[str, tuple[float, float]] = {}
    for (s, arm), xs in by.items():
        mx, my = statistics.fmean(x for x, _ in xs), statistics.fmean(y for _, y in xs)
        sxx = sum((x - mx) ** 2 for x, _ in xs)
        b = sum((x - mx) * (y - my) for x, y in xs) / sxx if sxx else 0.0
        fit[f"{s}|{arm}"] = (max(0.0, my - b * mx), max(0.0, b))
    cs = [max(1.0, a + b * load_of(p)) for p in pts for k, (a, b) in fit.items() if int(k.split("|")[0]) == p.size]
    lab = max(lab_s) if lab_s else 0.0  # its longest timing play (the superviser, 7.1); a missing play stops in `run`
    cs += [lab] * lab_n
    wall = max(sum(cs) / w, max(cs)) * MARGIN + SETUP_S + TAIL_S
    est = wall * w / 3600
    per_size = {s: round(sum(max(1.0, a + b * load_of(p)) for p in pts if p.size == s
                             for k, (a, b) in fit.items() if int(k.split("|")[0]) == s), 1)
                for s in sorted({p.size for p in pts})}
    return {"run": est <= ALLOWANCE, "type": type_, "workers": w, "fit": fit, "worlds": len(pts),
            "cpu_s": round(sum(cs), 1), "cpu_s_by_size": per_size, "labeller_s": lab * lab_n, "labeller_play_s": lab,
            "longest_s": round(max(cs), 1), "wall_s": round(wall, 1), "estimate_vcpu_h": round(est, 3),
            "stop_vcpu_h": round(1.5 * est, 3), "allowance": ALLOWANCE, "tail_s": TAIL_S,
            "rule": f"each arm a + b x load per size over the timing worlds; wall = max(CPU-s / {w}, longest) x "
                    f"{MARGIN} + {SETUP_S:g} + {TAIL_S:g} s; an estimate over {ALLOWANCE} stops (exit 3)"}


# --- the run ---


def _fails(out: Path) -> list[dict]:
    p = out / FAILURES
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def run(out: Path, dataset: str, workers: int, source_commit: str, dry_run: bool, targets: Mapping[int, int] | None,
        horizon: int, type_: str, n_labeller: int = N_LABELLER, log: Callable[[str], None] = print) -> int:
    import shutil

    from .events import record as erec
    from .events import store
    from .gate_rebuilt import checkpoint_problems

    out.mkdir(parents=True, exist_ok=True)
    pair = (str(S6_MODELS), str(S6_HEAD))
    bad = checkpoint_problems({"rebuilt_models": pair[0], "rebuilt_head": pair[1]},
                              {"rebuilt_models": LB._sha(S6_MODELS), "rebuilt_head": LB._sha(S6_HEAD)})
    if bad:
        raise ValueError(f"the checkpoint pair is not s6's: {bad}")
    sizes = tuple(s for s in SIZES if targets is None or targets.get(s, 0) > 0)
    short = pool_short(sizes, targets)
    if short:  # a pool short of its target stops the run; it is never widened (the superviser, 7.1)
        log(f"[heavy] no run: {'; '.join(short)}")
        return 3
    pts = [p for s in sizes for p in points(s, targets)]
    pins = {"format": "gate-v4-heavy-v1", "dataset": dataset, "targets": {str(s): sum(
        1 for p in pts if p.size == s) for s in sizes}, "horizon": horizon, "warmup": WARMUP, "dry_run": dry_run,
            "source_commit": source_commit, "members": list(member_ids()), "slots": {str(k): list(v) for k, v in
                                                                                     SLOTS.items()},
            "labeller": n_labeller, "query_sha256": LB._sha(UNITS_QUERY), "lists_sha256": LB._sha(LISTS_QUERY),
            "s6_sha256": [LB._sha(S6_MODELS), LB._sha(S6_HEAD)]}
    spec = out / "plan.json"
    if spec.exists() and json.loads(spec.read_text())["pins"] != pins:
        raise ValueError(f"{out} holds a run with other pins; refusing to resume")
    if not spec.exists():
        LB._write_atomic(spec, json.dumps({"pins": pins, "host": {"machine": platform.machine(),
                                                                  "node": platform.node()}}, indent=2) + "\n")
    con = store.connect(memory="2GB")
    LB._close(out, con, [r["es_episode_id"] for r in LB._rows(out) if "es_episode_id" in r], log)
    staged = out / "events" / STAGING
    if staged.is_dir():
        shutil.rmtree(staged)
    failed_keys = {f["key"] for f in _fails(out)}
    pending: list[str] = []

    def flush() -> None:
        if pending:
            LB._close(out, con, list(pending), log)
            pending.clear()

    def finish(r: dict) -> None:
        if "failure" in r:
            LB._append(out / FAILURES, r)
            log(f"[heavy] FAILURE {r['key']}: {r['check']} {r['message'][:200]}")
            return
        LB._append(out / ROWS, r)
        pending.append(r["es_episode_id"])
        if len(pending) >= P.CLOSE_EVERY:
            flush()
        log(f"[heavy] {r['arm']} {r['world']} {r['seconds']:.0f}s")

    def play_all(js: Sequence[dict], labeller: Sequence[tuple[dict, str]] = ()) -> None:
        have = {r["key"] for r in LB._rows(out)} | failed_keys
        todo = [j for j in js if j["key"] not in have]
        lab = [(j, d) for j, d in labeller if j["key"] not in have]
        if lab:  # the labeller's pool first (its plays are the longest at 12)
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                     initializer=_init_labeller, initargs=(horizon,)) as pool:
                for f in as_completed([pool.submit(play_labeller, (j, str(out), dataset, d)) for j, d in lab]):
                    finish(f.result())
        if todo:
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=P._init,
                                     initargs=(horizon, pair)) as pool:
                for f in as_completed([pool.submit(P.play, (j, str(out), dataset)) for j in todo]):
                    finish(f.result())
        flush()

    by_id = {p.world_id: p for p in pts}
    timing = timing_worlds(pts)
    t_jobs = [j for w in timing for j in jobs_for(by_id[w])]
    log(f"[heavy] timing: {len(timing)} worlds, {len(t_jobs)} plays")
    play_all(t_jobs)
    t_lab = []
    if 12 in sizes and n_labeller:  # the labeller's seconds from the timing step: the heaviest calm and shocked at 12
        for r in V.REGIMES:
            ws = [by_id[w] for w in timing if by_id[w].size == 12 and regime_of(by_id[w]) == r]
            if ws:
                p = max(ws, key=lambda p: (load_of(p), p.index))
                t_lab.append((labeller_job(p, horizon), member_digest(con, out, dataset, p)))
    play_all([], t_lab[:N_LABELLER_TIMING])
    t_keys = {j["key"] for j in t_jobs}
    t_rows = [r for r in LB._rows(out) if r["key"] in t_keys]
    lab_keys = {j["key"] for j, _ in t_lab}
    lab_rows = [r for r in LB._rows(out) if r["key"] in lab_keys]
    size_of = {int(erec.episode_id(dataset, j["key"])): int(j["size"]) for j in t_jobs if j["arm"] == "s6"}
    td = out / "events" / "dataset" / "turn_decision"  # the dataset is not finished yet: the one table the query reads
    con.execute(f"CREATE OR REPLACE VIEW turn_decision AS SELECT * FROM read_parquet('{td}/*.parquet')")
    t_lists = {e: d for e, d in lists_of(con).items() if e in size_of}
    sp = size_plan(pts, t_rows, n_labeller if 12 in sizes else 0, type_, [float(r["seconds"]) for r in lab_rows])
    sp["timing_lists"] = {str(e): d | {"size": size_of[e]} for e, d in sorted(t_lists.items())}
    sp["slot_problems"] = slot_problems(t_lists, size_of)
    sp["labeller_problems"] = ([f"labeller timing plays: {len(lab_rows)} ended of {len(t_lab)}"]
                               if len(lab_rows) < len(t_lab) else [])  # the review: never priced at 0
    eid_world = {int(erec.episode_id(dataset, j["key"])): j["world"] for j in t_jobs if j["arm"] == "s6"}
    LB._write_atomic(out / "timing.json", json.dumps({
        "format": "gate-v4-heavy-timing-v1", "worlds": timing,
        "seconds": [{k: r[k] for k in ("world", "arm", "seconds")} for r in (*t_rows, *lab_rows)],
        "s6_lists": {eid_world[e]: d | {"size": size_of[e]} for e, d in sorted(t_lists.items())},
        "slot_lines": {str(s): {k: c // 2 for k, c in zip(LIST_KINDS, SLOTS[s])} for s in sorted(SLOTS)},
        "slot_problems": sp["slot_problems"], "labeller_s": [float(r["seconds"]) for r in lab_rows]},
        indent=2, sort_keys=True) + "\n")
    if sp["slot_problems"] or sp["labeller_problems"]:
        sp["run"] = False
    if dry_run:
        sp["run"] = True
    LB._write_atomic(out / "sizes.json", json.dumps(sp, indent=2, sort_keys=True) + "\n")
    if not sp["run"]:
        log(f"[heavy] no run: estimate {sp['estimate_vcpu_h']} (allowance {ALLOWANCE}); slots {sp['slot_problems']}; "
            f"labeller {sp['labeller_problems']}")
        return 3
    log(f"[heavy] {len(pts)} worlds, estimate {sp['estimate_vcpu_h']} vCPU-h")
    heavy_first = lambda j: (-load_of(by_id[j["world"]]), by_id[j["world"]].index)  # noqa: E731
    if 12 in sizes:
        play_all(sorted((j for p in pts if p.size == 12 for j in jobs_for(p)), key=heavy_first))
        # the in-band worlds at 12 (the classes need no blocks; rising / flat does not choose the labeller's worlds)
        w12, _ = world_table([p for p in pts if p.size == 12], LB._rows(out), _fails(out), {})
        chosen = labeller_worlds(w12, n_labeller, dry_run and horizon <= WARMUP)
        if len(chosen) < n_labeller:
            log(f"[heavy] {len(chosen)} in-band worlds at 12 for the labeller, fewer than {n_labeller}: it plays on those")
        labs = [labeller_job(by_id[w], horizon) for w in chosen]
        lab = [(j, member_digest(con, out, dataset, by_id[j["world"]])) for j in labs]
        play_all(sorted((j for p in pts if p.size == 42 for j in jobs_for(p)), key=heavy_first), lab)
    else:
        play_all(sorted((j for p in pts for j in jobs_for(p)), key=heavy_first))
    return finalise(out, dataset, source_commit, con, pts, dry_run, log)


def unfinished(pts: Sequence[Any], rows: Sequence[Mapping], fails: Sequence[Mapping]) -> list[str]:
    """Worlds whose eight gate plays have not all ended (a row or a failure)."""
    ended: dict[str, set[str]] = {}
    for r in (*rows, *fails):
        ended.setdefault(r["world"], set()).add(r["arm"])
    arms = {"s6", *member_ids()}
    return [p.world_id for p in pts if not arms <= ended.get(p.world_id, set())]


def undefined_doc(pts: Sequence[Any], rows: Sequence[Mapping], fails: Sequence[Mapping],
                  blocks: Mapping[int, Mapping[int, tuple[float, float]]], dry_run: bool, late: Sequence[str],
                  n_labeller: int, any_class: bool) -> dict[str, Any]:
    """The reading after a stop: `undefined`; each size whose worlds all ended is reported, never deciding (the
    review)."""
    done = {s: reading([p for p in pts if p.size == s], rows, fails, blocks, dry_run, n_labeller, any_class)
            for s in sorted({p.size for p in pts}) if not any(w in late for w in
                                                               (p.world_id for p in pts if p.size == s))}
    return {"format": "gate-v4-heavy-reading-v1", "status": "undefined", "problems": [], "dry_run": dry_run,
            "worlds_planned": len(pts), "family": None, "roster": None, "deadline": {"unfinished": list(late)},
            "finished_sizes": {str(s): {k: d.get(k) for k in ("status", "problems", "cells", "cells_short",
                                                              "no_refusal_baseline_share_in_band", "labeller")}
                               | {"never_deciding": True} for s, d in done.items()}}


def finalise(out: Path, dataset: str, source_commit: str, con: Any, pts: Sequence[Any], dry_run: bool,
             log: Callable[[str], None] = print, deadline: bool = False) -> int:
    from . import gate as G
    from . import gate_events as ge

    rows, fails = LB._rows(out), _fails(out)
    ge.finish(out, con, source_commit, dataset)
    bad = ge.verify(out, con)
    have = ge.episode_ids(out, con)
    want = {int(r["es_episode_id"]) for r in rows}
    bad += [f"row without an episode: {e}" for e in sorted(want - have)] + [
        f"episode without a row: {e}" for e in sorted(have - want)]
    grows = [G.row_from_dict(r["row"]) for r in rows if "row" in r]
    bad += ge.unit_problems(out, con, grows, dataset, SIZES)
    bad += labeller_digest_problems(con, out, dataset, rows, pts)
    blocks = block_rows(con)
    lists = lists_of(con)
    late = unfinished(pts, rows, fails) if deadline else []
    if late:  # a play stopped at the run's stop: no reading, back to the director (the dataset still verified)
        doc = undefined_doc(pts, rows, fails, blocks, dry_run, late, *_lab_pins(out))
    else:
        doc = reading(pts, rows, fails, blocks, dry_run, *_lab_pins(out))
    doc["dataset_problems"] = bad
    if bad:
        doc["status"] = "invalid"
    s6_eids = {int(r["es_episode_id"]): r["world"] for r in rows if r["arm"] == "s6"}
    doc["s6_lists"] = {s6_eids[e]: d for e, d in sorted(lists.items()) if e in s6_eids}
    doc["source_commit"] = source_commit
    LB._write_atomic(out / "blocks.json", json.dumps({str(k): {str(c): v for c, v in sorted(d.items())}
                                                      for k, d in sorted(blocks.items())}, sort_keys=True) + "\n")
    LB._write_atomic(out / "reading.json", json.dumps(doc, indent=2, sort_keys=True, default=str) + "\n")
    log(f"[heavy] status {doc['status']}; family {doc.get('family')}; roster {doc.get('roster')}")
    return 0 if doc["status"] == "valid" else 3 if doc["status"] == "undefined" else 2


def _lab_pins(out: Path) -> tuple[int, bool]:
    """The labeller's count and, on a dry run under W, the any-class choice, from the run's pins."""
    pins = json.loads((out / "plan.json").read_text())["pins"]
    return int(pins["labeller"]), bool(pins["dry_run"]) and int(pins["horizon"]) <= WARMUP


def pool_short(sizes: Sequence[int], targets: Mapping[int, int] | None) -> list[str]:
    """Size x regime pools whose kept draws fall short of the target."""
    out = []
    for s in sizes:
        for r in V.REGIMES:
            t = V.TARGET[s] if targets is None else targets.get(s, 0)
            got = len(V.heavy_kept(s, r, t))
            if got < t:
                out.append(f"{s} {r}: {got} kept of {t} in a pool of {V.POOL[s]}")
    return out


def _plan_points(pins: Mapping[str, Any]) -> list[Any]:
    t = {int(k): int(v) // len(V.REGIMES) for k, v in pins["targets"].items()}
    return [p for s in SIZES if t.get(s, 0) > 0 for p in points(s, t)]


def recompute(out: Path) -> int:
    """The reading rebuilt from rows.jsonl and the saved block table, the dataset verified, both queries re-run
    against the saved tables: MATCH 0 / MISMATCH 2."""
    from . import gate as G
    from . import gate_events as ge
    from .events import store

    pins = json.loads((out / "plan.json").read_text())["pins"]
    old = json.loads((out / "reading.json").read_text())
    pts = _plan_points(pins)
    rows, fails = LB._rows(out), _fails(out)
    saved = {int(k): {int(c): tuple(v) for c, v in d.items()} for k, d in json.loads(
        (out / "blocks.json").read_text()).items()}
    con = store.connect(memory="2GB")
    vbad = ge.verify(out, con)
    store.attach_views(con, out / "events" / "dataset")
    again = block_rows(con)
    lists = lists_of(con)
    ubad = ge.unit_problems(out, con, [G.row_from_dict(r["row"]) for r in rows if "row" in r], pins["dataset"],
                            SIZES)
    ubad += labeller_digest_problems(con, out, pins["dataset"], rows, pts)
    late = (old.get("deadline") or {}).get("unfinished")
    doc = (undefined_doc(pts, rows, fails, saved, bool(pins["dry_run"]), unfinished(pts, rows, fails), *_lab_pins(out))
           if late else reading(pts, rows, fails, saved, bool(pins["dry_run"]), *_lab_pins(out)))
    if old.get("dataset_problems") or ubad or vbad:
        doc["status"] = "invalid"
    s6_eids = {int(r["es_episode_id"]): r["world"] for r in rows if r["arm"] == "s6"}
    doc["s6_lists"] = {s6_eids[e]: d for e, d in sorted(lists.items()) if e in s6_eids}
    keys = ("status", "family", "cells_short", "cells", "roster", "no_refusal_baseline_share_in_band",
            "no_refusal_joining", "labeller", "finished_sizes",
            "labeller_worlds", "labeller_short", "labeller_timing", "worlds", "s6_lists", "deadline")
    diff = [k for k in keys if json.dumps(doc.get(k), sort_keys=True, default=str)
            != json.dumps(old.get(k), sort_keys=True, default=str)]
    ok = not diff and again == saved
    if ok and doc["status"] == "invalid":
        print(f"[heavy] recompute MATCH (invalid as recorded: {(old.get('dataset_problems') or ubad or vbad)[:2]})")
        return 2
    print("[heavy] recompute " + ("MATCH" if ok else f"MISMATCH {diff} verify {vbad[:2]} units {ubad[:2]} "
                                  f"blocks {'equal' if again == saved else 'differ'}"))
    return 0 if ok else 2


def seed_problems() -> list[str]:
    """A `ws_heavy` seed another reserved source holds."""
    from ..train.order_es_worlds import every_reserved_seeds

    mine = V.heavy_seeds()
    return [f"{len(mine & s)} heavy seeds held by {src}" for src, s in every_reserved_seeds().items()
            if src != V.HEAVY_SOURCE and mine & s]


def _targets(text: str | None) -> dict[int, int] | None:
    if not text:
        return None
    return {int(k): int(v) for k, v in (x.split(":") for x in text.split(","))}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("run", "finalise", "recompute", "seeds"), required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--type", default="ccx33", choices=sorted(VCPU))
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--targets", default=None, help="dry run: kept worlds per regime and size, e.g. 12:1,42:0")
    ap.add_argument("--labeller", type=int, default=N_LABELLER, help="dry run: labeller worlds at 12")
    ap.add_argument("--horizon", type=int, default=HORIZON, help="dry run: the horizon")
    a = ap.parse_args(argv)
    if a.mode == "seeds":
        bad = seed_problems()
        print("[heavy] seeds: " + ("free" if not bad else "; ".join(bad)))
        return 0 if not bad else 2
    if not a.out_dir:
        ap.error("--out-dir is required")
    out = Path(a.out_dir)
    if a.mode == "recompute":
        return recompute(out)
    if a.mode == "finalise":  # after a stopped play: the dataset, the checks and the reading from the rows played
        from .events import store

        pins = json.loads((out / "plan.json").read_text())["pins"]
        con = store.connect(memory="2GB")
        LB._close(out, con, [r["es_episode_id"] for r in LB._rows(out) if "es_episode_id" in r], print)
        return finalise(out, pins["dataset"], pins["source_commit"], con, _plan_points(pins), bool(pins["dry_run"]),
                        deadline=True)
    if not a.dry_run:
        problems = seed_problems()
        if a.targets or a.horizon != HORIZON or a.labeller != N_LABELLER:
            problems.append("a filter needs --dry-run")
        if len(a.source_commit) != 40:
            problems.append("a real run needs a 40-hex --source-commit")
        if platform.machine() not in ("x86_64", "AMD64"):
            problems.append(f"a real run needs an x86 host, got {platform.machine()}")
        if problems:
            print("[heavy] refused: " + "; ".join(problems))
            return 2
    return run(out, a.dataset, a.workers, a.source_commit, a.dry_run, _targets(a.targets), a.horizon, a.type,
               a.labeller)


if __name__ == "__main__":
    sys.exit(main())
