"""EXP-0185: the fit check (rebuild ruling 85, with its "Settled before the build", 25b99bd3). Play only: no fit, no
solve. EXP-0184 read `start_neither`: the zero first purchase is not the start's limit. In the start the orders do not
fit what the receiving supplier can make: at 42 the intermediate tier's stock and the final tier's input orders do not
meet (`ws_wide`, cycles 2 to 5 / 6 to 15: 0.40 / 0.54 of what could meet product by product, the labeller 0.97 / 0.95),
and a whole-order router that raises the meeting share then loses 0.24 to 0.36 of the routed units as orders larger
than the supplier's stock. Hypothesis: while stock is thin, a sub-order must reach a supplier that can make it, in a
size that supplier can make.

**Worlds and play path:** EXP-0184's (`rb_start_check`): V at 42 (9 world-episodes) and V at 12 (28), horizon 100,
`s6` with `acc:exp` and `s5`'s accept head on EXP-0179's play path, the decode replaced for the job by
`rb_level_arms42`'s hooked copy (drift guard), events recorded on every play.

**Arms** (each `s6` with one override):
- `own`: the neutrality replays of EXP-0184 (`rb_start_check.OWN`), equal to `s6`'s EXP-0179 rows on the whole row;
- `start:fit`: every ordering agent routes by `fit_routers.ordering_fit_split` in cycles 1 to 15
  (`System.cycle_counter` <= 15), `s6`'s orderer after. Diagnostic: the bound on what fitting the orders in the start
  is worth;
- `fit:inputs`: the producers' ordering agents (`gate_v4_routing.producers_agent`) by `fit_split` for the whole
  episode, `s6`'s orderer for the consumers' orders;
- `fit`: every ordering agent by `fit_split` for the whole episode;
- `msplit`: every ordering agent by the uncapped `rotation_routers.ordering_makeable_split` for the whole episode;
  **reported only, never deciding** (what the cap is worth);
- `mid:follow`: the intermediate tier's (`fund_trace.producer_roles` = `intermediate`) level L-hat of input g by
  `start:seed`'s rule, **3 x (need_g + sum_x 0.7^(n_x - 1) x share_{x,g})**, from that producer's own view by the
  final tier's functions (`rb_start_check.shares`: need_g = `rb_level_arms42.routed_need`; share_{x,g} =
  `derived_demand`(x) / `declarers`(x) x `product_input_required`(x, g) for declared x with placed demand; n_x =
  round(sum(`placed_history`) / `placed_mean`), the weight 0 from n_x = 14); the final tier and the orderer unchanged.
`fit_split` (`eval/fit_routers.py`): for an order of q units with eligible suppliers able to make m_i now
(`makeable_qty_now`): sum m_i >= q -> exactly `makeable_split`; 0 < sum m_i < q -> every supplier with m_i > 0 gets
m_i and the remainder goes whole to the lowest-index supplier with m_i = 0, or, when none has, is added to the
supplier with the smallest m_i (ties to the lowest index); all zero -> `makeable_split`'s even split. The whole
quantity is always routed (`ordering_agent._check_conservation`). A hand-written router never enters a candidate.

**Pre-stated reading** (ruling 85), on units against `s6`'s EXP-0179 rows on the same world-episodes (digests equal),
the labeller (EXP-0166 `invest:utilg`) beside:
- an arm **lifts at 42** by ruling 84's line: (sum arm - sum `s6`) / (sum labeller - sum `s6`) >= 0.5 over the nine
  and ahead of `s6` on at least 7 of the 9 (`rb_start_check.lift_42` with base `s6`);
- it **holds at 12** when it is not behind `s6` beyond the 3 SE floor (`rb_dagger.paired`, per world) in either cell
  in units (label not `short`), in the full-order share and in the worst-served consumer's fill (the paired guards
  not `worse`);
- in every case no play of the arm dies and its fill of consumer orders placed after cycle 30 is not below `s6`'s by
  more than 0.005 (pooled over the nine at 42, per cell at 12);
- an arm **qualifies** when it lifts at 42 and holds at 12 (the director, 2026-12-19: "qualifies" in every label
  below; an arm that lifts at 42 but fails at 12 is not a remedy, it is named in the tables);
- **`route_fits`**: `fit:inputs` or `fit` qualifies and `mid:follow` does not qualify; the form is the qualifying fit arm
  (both: the one with more pooled units at 42);
- **`stock_follows`**: `mid:follow` qualifies and neither `fit:inputs` nor `fit` does;
- **`both_lift`**: `mid:follow` and a whole-episode fit arm qualify;
- **`start_only`**: `start:fit` lifts at 42 and no other deciding arm does;
- **`fit_neither`**: no deciding arm lifts at 42;
- **`unnamed`**: any other outcome (e.g. a fit arm lifting at 42 but not holding at 12): back to the director.
Deciding arms: `start:fit`, `fit:inputs`, `fit`, `mid:follow`.

Reported for every arm (never deciding): EXP-0184's tables (fill by placement block, gain over `s6` by block,
`startup_by_tier.sql` per tier in cycles 1 to 15, stock / full-order / working-capacity ratios to `s6`), and per tier
(intermediate, final) and block (2 to 5, 6 to 15, 16 to 30) from `stock_order_match.sql` (the director's
`/srv/research/scratch/pv183/match_v.py`, ported): the met share (matched / colocatable), the holders and receivers a
product, makeable / routed / accepted over the block's consumer demand, and the routed units declined as larger than
the supplier's stock; `s6`'s from EXP-0179's dataset by the same queries.

**Validity** (a miss = `invalid`, exit 2): EXP-0184's (one row per planned play, no failure, digests equal to `s6`'s
and the labeller's rows, `own` equal on the whole row, the dataset and EXP-0179's verify, the shortest play replayed
exact, the decode copy's guard), plus: every `mid:follow` play changed some intermediate-tier level and no other
tier's, every n it saw equals min(cycle, 14); every fit / msplit play routed by its router (`start:fit` never after
cycle 15, `fit:inputs` never a consumer's order); no router or hook on an arm without one.

**Size (DIAGNOSTICS 61 / 70):** each play at EXP-0184's measured seconds of its heaviest arm (`start:floor`) on its
world-episode (recorded, on a ccx23, four in parallel; `own` at EXP-0184's `own` seconds); wall = max(CPU-s / vCPU,
longest) x 1.1 + setup + finalise and recompute; estimate = wall x vCPU / 3600, stop = 1.5 x estimate, refused above
`ALLOWANCE` (3.0, the director).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import rb_start_check as SC

DRIVER = "tokenomics.eval.rb_fit_check"
FORMAT = "rb-fit-check-v1"
DATASET = "EXP-0185-rb-fit-check"
ARMS = ("own", "start:fit", "fit:inputs", "fit", "msplit", "mid:follow")
DECIDING = ("start:fit", "fit:inputs", "fit", "mid:follow")
READ = ("start:fit", "fit:inputs", "fit", "msplit", "mid:follow")
ROUTER = {"start:fit": "fit", "fit:inputs": "fit", "fit": "fit", "msplit": "msplit"}
HOOKED = {"mid:follow": "intermediate"}
OWN = SC.OWN
EXP0184 = "experiments/EXP-0184-rb-start-check/artifacts"
EXP0184_ROWS = f"{EXP0184}/rows.jsonl"
PRICE_ARM = "start:floor"
MATCH_QUERY = "stock_order_match.sql"
QUERIES = (SC.FILL_QUERY, SC.STARTUP_QUERY, MATCH_QUERY)
MATCH_BLOCKS = ((2, 5), (6, 15), (16, 30))
ROUTE_LAST = SC.ROUTE_LAST
ALLOWANCE = 3.0  # the director (ruling 85, 25b99bd3): five arms, estimate at most 3.0
STOP_FACTOR, MARGIN, SETUP_S, TAIL_S = SC.STOP_FACTOR, SC.MARGIN, SC.SETUP_S, SC.TAIL_S
TYPES = SC.TYPES
PREREG = Path(__file__).resolve().parents[1] / "train" / "registry" / "rb_prereg_fit_check_v1.json"
PREREG_SHA256 = "b3a5426ab449f3de28492bd4d0919dcecb6c2ce91cee3dd7c0da12f48c7ae390"
_key = SC._key


# --- the overrides ---


def tier_hook(tier: str) -> SC.LevelHook:
    """`start:seed`'s rule on one tier's L-hat (`fund_trace.producer_roles`); other tiers pass through."""
    from . import rb_level_arms42 as M

    cache: dict = {}
    stats: dict[str, Any] = {"tier": tier, "tier_calls": 0, "tier_changed": 0, "other_calls": 0, "n_seen": []}

    def members(env: Any) -> set[str]:
        key = id(env.system)
        if key not in cache:
            from .fund_trace import producer_roles

            cache.clear()
            got = {str(p) for p, t in producer_roles(env.system).items() if t == tier}
            if not got or not got <= {str(p) for p in env.system.producing_agents}:
                raise ValueError(f"producer_roles' {tier} producers {sorted(got)[:3]} are not the system's ids")
            cache[key] = got
        return cache[key]

    def hook(env: Any, pid: str, f: dict, lev: np.ndarray) -> np.ndarray:
        if str(pid) not in members(env) or not len(lev):
            stats["other_calls"] += 1
            return lev
        stats["tier_calls"] += 1
        view = env.system.producer_entity_view(pid)
        need = M.routed_need(view)
        _share, seeded, ns = SC.shares(view, env.system.market_view(pid))
        if ns and len(stats["n_seen"]) < 4096:
            stats["n_seen"].append([int(env.system.cycle_counter), sorted(set(ns))])
        out = np.asarray([SC.SEED_WINDOW * (need.get(int(g), 0.0) + seeded.get(int(g), 0.0)) for g in f["inputs"]],
                         np.float64)
        stats["tier_changed"] += int(not np.array_equal(out, lev))
        return out

    hook.stats = stats  # type: ignore[attr-defined]
    return hook


def arm_router(arm: str, order: Any, stats: dict[str, int]) -> Any:
    """The arm's ordering policy over `s6`'s `order` (module docstring)."""
    from . import gate_v4_routing as R
    from . import rotation_routers as rr
    from .fit_routers import ordering_fit_split

    router = ordering_fit_split if ROUTER[arm] == "fit" else rr.ordering_makeable_split

    def policy(env: Any, agent: str) -> Any:
        prod = R.producers_agent(env, agent)
        c = int(env.system.cycle_counter)
        use = (arm == "start:fit" and c <= ROUTE_LAST) or arm in ("fit", "msplit") or (arm == "fit:inputs" and prod)
        if use:
            stats["routed"] += 1
            stats["routed_after_15"] += int(c > ROUTE_LAST)
            stats["routed_consumer"] += int(not prod)
            return router(env, agent)
        stats["own"] += 1
        return order(env, agent)

    return policy


def play(job: dict, out: str, models: str, head_path: str, dataset: str) -> dict[str, Any]:
    """One `s6` play with the arm's override on EXP-0179's play path (`rb_start_check.play`'s, its hook and router
    replaced); the head's declines in `accept_head`."""
    from ..train import rb_accept_head as H
    from ..train import rb_dagger_42d as R42
    from ..train import rb_dagger_level_amend as A
    from . import rb_level_arms42 as M
    from .events import driver_tables, store

    arm = job["arm"]
    pol = H.StudentAccept(H.load_head(head_path))
    hook = tier_hook(HOOKED[arm]) if arm in HOOKED else None
    rstats = {"routed": 0, "routed_after_15": 0, "routed_consumer": 0, "own": 0}
    orig = A.decode_policies

    def wrapped(dec: Any, intent: list) -> Any:
        build = M.decode_policies_hooked(dec, intent, hook)

        def f(*a: Any) -> Any:
            prod, order, _default = build(*a)
            return prod, (arm_router(arm, order, rstats) if arm in ROUTER else order), pol

        return f

    A.decode_policies = wrapped  # type: ignore[assignment]
    try:
        with R42.routed_need_heads():
            A.DATASET = dataset
            row = A.play_labelled((job, models, R42.DECODE, out, arm, False))
    finally:
        A.decode_policies = orig  # type: ignore[assignment]
    if pol.rows:
        w = store.SegmentWriter(Path(row["es_work"]))
        driver_tables.write(w, int(row["es_episode_id"]), {"accept_head": [dict(r, seq=i)
                                                                           for i, r in enumerate(pol.rows)]})
        w.close()
    hs = dict(getattr(hook, "stats", {"tier_calls": 0, "tier_changed": 0, "other_calls": 0, "n_seen": []}))
    return dict(row) | {"job_id": job["job_id"], "arm": arm, "hook": hs, "route": rstats,
                        "head_declines": int(sum(r["declined"] for r in pol.rows)),
                        "head_composites": int(sum(r["composites"] for r in pol.rows))}


def play_key(job: Mapping[str, Any], models: str) -> str:
    from ..train import rb_dagger_42d as R42

    return f"{job['arm']}:{Path(models).stem}:{R42.DECODE}|{_key(job)}"


def work_dir(ev: Path, job: Mapping[str, Any], models: str) -> Path:
    from .events import record as erec

    return ev / "event_work" / str(erec.episode_id(DATASET, play_key(job, models)))


def play_job(args: tuple[dict, str, str, str]) -> dict[str, Any]:
    import torch

    job, out, models, head = args
    torch.set_num_threads(1)
    try:
        return play(job, out, models, head, DATASET)
    except Exception as e:  # noqa: BLE001 - a failed job is a row, never a crash of the pool
        return {"job_id": job["job_id"], "arm": job["arm"], "failure": type(e).__name__,
                "message": traceback.format_exc()[-2000:]}


def jobs(horizon: int | None = None, sizes: Sequence[int] = (12, 42), limit: int | None = None,
         arms: Sequence[str] = ARMS) -> list[dict]:
    return [j | {"kind": "fitcheck"} for j in SC.jobs(horizon, sizes, limit, ("own",)) if j["arm"] in arms] + [
        dict(j) | {"job_id": f"{a}|{_key(j)}", "arm": a, "kind": "fitcheck"}
        for j in SC.jobs(horizon, sizes, limit, ("start:rule",)) for a in arms if a != "own"]


# --- the reading ---


def arm_of_key(job_key: str) -> str | None:
    head = job_key.split("|", 1)[0]
    for a in sorted(ARMS, key=len, reverse=True):
        if head.startswith(f"{a}:s6:"):
            return a
    return None


def hold_12(arm: Mapping[str, dict], s6: Mapping[str, dict], fa: Mapping, f6: Mapping) -> dict[str, Any]:
    """Not behind `s6` beyond 3 SE in either cell in units, full-order share and worst fill; no death; late fill."""
    from ..train import rb_dagger as dg
    from ..train import rb_dagger_level as L

    cells = {}
    for c, ks in L.cells_of({k: s6[k] for k in arm}).items():
        p = dg.paired(arm, s6, ks)
        la, l6 = SC.late_fill(fa, ks), SC.late_fill(f6, ks)
        worse = sorted(g for g in ("full_share", "worst_fill") if (p.get("guards") or {}).get(g, {}).get("worse"))
        cells[c] = {"label": p["label"], "guards_worse": worse, "paired": p, "late_fill": la, "s6_late_fill": l6,
                    "late_ok": la is not None and l6 is not None and la >= l6 - SC.LATE_TOL,
                    "deaths": sorted(k for k in ks if arm[k]["dead"])}
    holds = len(cells) == 2 and all(x["label"] != "short" and not x["guards_worse"] and x["late_ok"]
                                    and not x["deaths"] for x in cells.values())
    return {"holds": bool(holds), "cells": cells}


def label(lift42: Mapping[str, bool], hold12: Mapping[str, bool],
          units42: Mapping[str, float]) -> tuple[str, str | None, str]:
    """Ruling 85's branch; (label, form, why)."""
    q = {a: lift42[a] and hold12[a] for a in DECIDING}
    fits = [a for a in ("fit:inputs", "fit") if q[a]]
    if fits and not q["mid:follow"]:
        form = max(fits, key=lambda a: units42[a]) if len(fits) == 2 else fits[0]
        return "route_fits", form, f"{', '.join(fits)} lift at 42 and hold at 12; mid:follow does not"
    if q["mid:follow"] and not fits:
        return "stock_follows", "mid:follow", "mid:follow lifts at 42 and holds at 12; no whole-episode fit arm does"
    if q["mid:follow"] and fits:
        return "both_lift", None, f"mid:follow and {', '.join(fits)} lift at 42 and hold at 12"
    lifted = [a for a in DECIDING if lift42[a]]
    if lifted == ["start:fit"]:
        return "start_only", None, "only start:fit lifts at 42"
    if not lifted:
        return "fit_neither", None, "no deciding arm lifts at 42"
    return "unnamed", None, f"{', '.join(lifted)} lift at 42 without a named branch (back to the director)"


def match_table(rows: Sequence[Mapping[str, Any]], prefix: Callable[[str], str | None],
                sizes: Mapping[str, int]) -> dict[str, Any]:
    """Per (size, family, stack, tier, block) from `stock_order_match.sql` (`match_v_read.py`'s measures)."""
    F = ("demand", "routed", "accepted", "makeable", "matched", "colocatable", "declined_larger", "declined_nostock",
         "holders", "receivers")
    acc: dict[tuple, dict[str, float]] = {}
    n: dict[tuple, int] = {}
    for r in rows:
        st = prefix(r["job_key"])
        k = f"{r['world']}|{int(r['episode_seed'])}"
        if st is None or k not in sizes:
            continue
        fam = "ws_wide" if "ws_wide" in r["world"] else "ws_loaded"
        for a, b in MATCH_BLOCKS:
            if a <= int(r["cycle"]) <= b:
                key = (sizes[k], fam, st, r["tier"], f"{a}-{b}")
                d = acc.setdefault(key, dict.fromkeys(F, 0.0))
                n[key] = n.get(key, 0) + 1
                for f in F:
                    d[f] += float(r[f] or 0.0)
    out = {}
    for key, d in sorted(acc.items()):
        dem = d["demand"] or None
        out["|".join(map(str, key))] = {
            "met_share": d["matched"] / d["colocatable"] if d["colocatable"] else None,
            "makeable": d["makeable"] / dem if dem else None, "routed": d["routed"] / dem if dem else None,
            "matched": d["matched"] / dem if dem else None, "accepted": d["accepted"] / dem if dem else None,
            "declined_larger_share": d["declined_larger"] / d["routed"] if d["routed"] else None,
            "declined_nostock_share": d["declined_nostock"] / d["routed"] if d["routed"] else None,
            "holders": d["holders"] / n[key], "receivers": d["receivers"] / n[key]}
    return out


def reading(rows: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]], qa: Mapping[str, Sequence],
            q6: Mapping[str, Sequence], dry: bool = False) -> dict[str, Any]:
    from . import rb_teacher_read as tr

    s6, lab = SC.s6_rows(), SC.lab_rows()
    by_id = {r["job_id"]: r for r in rows}
    invalid = [f"{j['job_id']}: no row" for j in plan if j["job_id"] not in by_id]
    invalid += [f"{r['job_id']}: failed ({r['failure']})" for r in rows if "failure" in r]
    ok = [r for r in rows if "failure" not in r]
    for r in ok:
        k = _key(r)
        ref, lr = s6.get(k), lab.get(k)
        if not dry and (ref is None or (ref["demand_digest"], ref["shock_digest"]) !=
                        (r["demand_digest"], r["shock_digest"])):
            invalid.append(f"{r['job_id']}: digests differ from s6's EXP-0179 row (or none)")
        if not dry and (lr is None or (lr["demand_digest"], lr["shock_digest"]) !=
                        (r["demand_digest"], r["shock_digest"])):
            invalid.append(f"{r['job_id']}: no EXP-0166 labeller row with equal digests")
        if not dry and r["arm"] == "own" and (ref is None or SC.own_fields(ref) != SC.own_fields(r)):
            d = sorted(x for x in set(SC.own_fields(r)) | set(SC.own_fields(ref or {}))
                       if SC.own_fields(r).get(x) != SC.own_fields(ref or {}).get(x))
            invalid.append(f"{r['job_id']}: own differs from s6's EXP-0179 row in {d[:6]}")
        h, rt = r.get("hook") or {}, r.get("route") or {}
        if r["arm"] in HOOKED and not h.get("tier_changed"):
            invalid.append(f"{r['job_id']}: the hook changed no {HOOKED[r['arm']]}-tier level")
        if r["arm"] not in HOOKED and (h.get("tier_calls") or h.get("tier_changed")):
            invalid.append(f"{r['job_id']}: a level hook ran on a hook-free arm")
        if r["arm"] in ROUTER and not rt.get("routed"):
            invalid.append(f"{r['job_id']}: the arm's router routed nothing")
        if r["arm"] == "start:fit" and rt.get("routed_after_15"):
            invalid.append(f"{r['job_id']}: start:fit routed after cycle {ROUTE_LAST}")
        if r["arm"] == "fit:inputs" and rt.get("routed_consumer"):
            invalid.append(f"{r['job_id']}: fit:inputs routed a consumer's order")
        if r["arm"] not in ROUTER and rt.get("routed"):
            invalid.append(f"{r['job_id']}: a router ran on a route-free arm")
    from . import rb_level_arms42 as M

    invalid += M.copied_problems() + n_seen_problems(ok)
    doc: dict[str, Any] = {"format": FORMAT, "status": "invalid" if invalid else "valid", "invalid": invalid,
                           "dry_run": dry}
    if invalid:
        return doc
    fa = SC.fills_by_key(qa[SC.FILL_QUERY], arm_of_key)
    f6 = SC.fills_by_key(q6[SC.FILL_QUERY], SC.s6_of_key).get("s6", {})
    from ..train import rb_dagger_level as L

    arms: dict[str, Any] = {}
    lift42: dict[str, bool] = {}
    hold12: dict[str, bool] = {}
    units42: dict[str, float] = {}
    for arm in READ:
        ar = {_key(r): r for r in ok if r["arm"] == arm}
        k42 = sorted(k for k, r in ar.items() if int(r["size"]) == 42)
        a12 = {k: r for k, r in ar.items() if int(r["size"]) == 12}
        r42 = SC.lift_42(ar, s6, s6, lab, fa.get(arm, {}), f6, k42) if k42 else {"lifts": False, "undefined": True}
        r12 = hold_12(a12, s6, fa.get(arm, {}), f6) if a12 else {"holds": False, "undefined": True}
        lift42[arm], hold12[arm] = bool(r42["lifts"]), bool(r12["holds"])
        units42[arm] = float(r42.get("units") or 0.0)
        per = {}
        for k, r in sorted(ar.items()):
            ref = s6.get(k)
            per[k] = {"units": r["units"], "of_s6": float(r["units"]) / float(ref["units"]) if ref else None,
                      "of_labeller": float(r["units"]) / float(lab[k]["units"]) if k in lab else None,
                      "dead": bool(r["dead"]),
                      "full_ratio_to_s6": (tr._full_share(r) / tr._full_share(ref))
                      if ref and tr._full_share(r) is not None and tr._full_share(ref) else None,
                      "stock_ratio_to_s6": SC._ratio(r["gate_row"].get("holding_units_per_cycle"),
                                                     ref["gate_row"].get("holding_units_per_cycle")) if ref else None,
                      "working_end_ratio_to_s6": SC._ratio(r["capacity"]["cap_end"], ref["capacity"]["cap_end"])
                      if ref else None,
                      "hook": {x: y for x, y in (r.get("hook") or {}).items() if x != "n_seen"},
                      "route": r.get("route")}
        scopes = {"42": k42} | {f"12:{c}": ks for c, ks in L.cells_of({k: s6[k] for k in a12}).items()}
        sizes_keys = {s: sorted(k for k, r in ar.items() if int(r["size"]) == s) for s in (12, 42)}
        arms[arm] = {"deciding": arm in DECIDING, "at_42": r42, "at_12": r12, "per_world_episode": per,
                     "gain_by_block": {sc: SC.gain_by_block(fa.get(arm, {}), f6, ks) for sc, ks in scopes.items()
                                       if ks},
                     "blocks": {str(s): {"arm": SC.blocks(fa.get(arm, {}), ks), "s6": SC.blocks(f6, ks)}
                                for s, ks in sizes_keys.items() if ks}}
    lab_, form, why = label(lift42, hold12, units42)
    sizes = {_key(r): int(r["size"]) for r in ok}
    startup = SC.startup_table(list(qa[SC.STARTUP_QUERY]), arm_of_key, sizes) | SC.startup_table(
        list(q6[SC.STARTUP_QUERY]), SC.s6_of_key, sizes)
    match = match_table(qa[MATCH_QUERY], arm_of_key, sizes) | match_table(q6[MATCH_QUERY], SC.s6_of_key, sizes)
    return doc | {"label": lab_, "form": form, "why": why,
                  "lift_42": lift42, "hold_12": hold12, "arms": arms, "startup": startup, "match": match}


def n_seen_problems(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    out = []
    for r in rows:
        for c, ns in (r.get("hook") or {}).get("n_seen", []):
            if ns != [min(int(c), SC.HISTORY_CAP)]:
                out.append(f"{r['job_id']}: cycle {c} n_x {ns}")
                break
    return out


# --- size ---


def size_plan(js: Sequence[Mapping[str, Any]], type_: str = "ccx23") -> dict[str, Any]:
    from . import rb_teacher_read as tr

    w = TYPES[type_]
    r84 = {(r["arm"], _key(r)): float(r["seconds"]) for r in tr._read(SC._repo() / EXP0184_ROWS)}
    cs = [r84[("own" if j["arm"] == "own" else PRICE_ARM, _key(j))] for j in js]
    play_wall = max(sum(cs) / w, max(cs)) * MARGIN
    wall = play_wall + SETUP_S + TAIL_S
    est = wall * w / 3600
    return {"run": est <= ALLOWANCE, "type": type_, "workers": w, "plays": len(cs), "cpu_s": round(sum(cs), 1),
            "longest_s": round(max(cs), 1), "play_wall_s": round(play_wall, 1), "wall_s": round(wall, 1),
            "estimate_vcpu_h": round(est, 3), "stop_vcpu_h": round(STOP_FACTOR * est, 3), "allowance": ALLOWANCE,
            "rule": f"each play at EXP-0184's measured {PRICE_ARM} seconds on its world-episode (own: EXP-0184's own); "
                    "wall = max(CPU-s / vCPU, longest) x 1.1 + setup + finalise/recompute; stop = 1.5 x estimate"}


# --- the run ---


def run(out: Path, js: Sequence[dict], workers: int, source_commit: str, dry: bool, models: str, head: str,
        exp0179_dataset: Path, log: Callable[[str], None] = print) -> int:
    import shutil
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    from . import rb_teacher_read as tr
    from .events import rb_record as rr

    out.mkdir(parents=True, exist_ok=True)
    plan = {"ids": [j["job_id"] for j in js], "horizon": int(js[0]["horizon"]), "dry_run": dry,
            "source_commit": source_commit}
    pp = out / "plan.json"
    if pp.exists() and json.loads(pp.read_text()) != plan:
        raise ValueError(f"{out} holds another plan; refusing to resume")
    pp.write_text(json.dumps(plan) + "\n")
    rows_path = out / "rows.jsonl"
    done_rows = tr._read(rows_path) if rows_path.exists() else []
    done = {r["job_id"] for r in done_rows}
    s6 = SC.s6_rows()
    todo = sorted([j for j in js if j["job_id"] not in done], key=lambda j: -float(s6[_key(j)]["seconds"]))
    ev = out / "events"
    ev.mkdir(parents=True, exist_ok=True)
    segs = rr.Segments(ev, DATASET)
    for r in done_rows:  # a row whose segment a crash left unclosed
        if "failure" not in r and Path(r["es_work"]).exists():
            segs.close([(int(r["es_episode_id"]), Path(r["es_work"]))])
    for j in todo:  # a play killed after its tables were written but before its row: its tables go, it plays again
        stale = work_dir(ev, j, models)
        if stale.exists():
            shutil.rmtree(stale)
    log(f"[fit] {len(js)} plays, {len(done)} done, {len(todo)} to play")

    def finish(r: dict) -> None:
        tr._append_row(rows_path, r)
        if "failure" not in r:
            segs.close([(int(r["es_episode_id"]), Path(r["es_work"]))])
        log(f"[fit] {r['job_id']} {r.get('units', r.get('failure'))}")

    if workers <= 1:
        for j in todo:
            finish(play_job((j, str(ev), models, head)))
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            for fu in as_completed([ex.submit(play_job, (j, str(ev), models, head)) for j in todo]):
                finish(fu.result())
    return finalise(out, js, source_commit, dry, exp0179_dataset, log)


def finalise(out: Path, js: Sequence[dict], source_commit: str, dry: bool, exp0179_dataset: Path,
             log: Callable[[str], None] = print) -> int:
    from ..train import rb_dagger_42c as C
    from . import rb_teacher_read as tr
    from .events import rb_record as rr
    from .events import replay, store

    ev = out / "events"
    rows = tr._read(out / "rows.jsonl")
    ok = [r for r in rows if "failure" not in r]
    segs = rr.Segments(ev, DATASET)
    pend = [(int(r["es_episode_id"]), Path(r["es_work"])) for r in ok if Path(r["es_work"]).exists()]
    if pend:
        segs.close(pend)
    man = segs.finish(source_commit)
    problems = [f"dataset: {x}" for x in store.verify(store.connect(), ev / "dataset", man)]
    con = SC._connect(ev / "dataset")
    have = {int(x[0]) for x in con.execute("SELECT episode_id FROM episodes").fetchall()}
    problems += [f"{r['job_id']}: episode not in the dataset" for r in ok if int(r["es_episode_id"]) not in have]
    problems += C.head_check(con, ok)
    short = min(ok, key=lambda r: float(r.get("seconds") or 0.0))
    eid = int(short["es_episode_id"])
    tables = replay.load_tables(con, eid)
    replayed, prow = replay.replay_episode(tables)
    bad = replay.compare_rows({t: store.read_table(con, t, eid) for t in replay.ev.TABLES}, replayed)
    diff = replay.compare_episode_row(tables["episodes"][0]["row"], prow)
    if bad or diff:
        problems.append(f"the replay of {short['job_id']} differs")
    qa = {q: SC.query_rows(con, q) for q in QUERIES}
    q6: dict[str, list] = {q: [] for q in QUERIES}
    if exp0179_dataset.exists():
        ver = store.verify(store.connect(), exp0179_dataset, json.loads((SC._repo() / SC.EXP0179_MANIFEST).read_text()))
        if ver:
            problems += [f"EXP-0179 dataset: {x}" for x in ver[:5]]
        else:
            c6 = SC._connect(exp0179_dataset)
            q6 = {q: [r for r in SC.query_rows(c6, q) if SC.s6_of_key(r["job_key"])] for q in QUERIES}
    elif not dry:
        problems.append(f"EXP-0179's dataset is missing: {exp0179_dataset}")
    SC._dump(out / "queries.json", {"this": qa, "exp0179": q6})
    doc = reading(rows, js, qa, q6, dry)
    doc["finalise_problems"] = problems
    if problems:
        doc |= {"status": "invalid", "invalid": list(doc.get("invalid") or []) + problems}
    doc |= {"source_commit": source_commit, "queries": [f"eval/events/analyses/{q}" for q in QUERIES],
            "events": {"manifest_sha256": store.manifest_sha256(man),
                       "replay": {"job_id": short["job_id"], "exact": not bad and not diff}}}
    SC._dump(out / "reading.json", doc)
    log(f"[fit] status {doc['status']}; label {doc.get('label')} {doc.get('form') or ''}")
    return 0 if doc["status"] == "valid" else 2


def recompute(out: Path) -> int:
    """The reading rebuilt from rows.jsonl and the saved query rows; the dataset re-verified and the three queries
    re-run against queries.json; the checks a recompute does not repeat carried from `finalise_problems`."""
    from ..train import m6_event_slice as es
    from . import rb_teacher_read as tr
    from .events import store

    old = json.loads((out / "reading.json").read_text())
    plan = json.loads((out / "plan.json").read_text())
    qs = json.loads((out / "queries.json").read_text())
    ids = set(plan["ids"])
    rows = [r for r in tr._read(out / "rows.jsonl") if r["job_id"] in ids]
    new = reading(rows, [{"job_id": i} for i in plan["ids"]], qs["this"], qs["exp0179"], bool(plan["dry_run"]))
    fin = list(old.get("finalise_problems") or [])
    if fin:
        new |= {"status": "invalid", "invalid": list(new.get("invalid") or []) + fin}
    mp = out / "events" / es.MANIFEST_FILE
    man = json.loads(mp.read_text()) if mp.exists() else None
    vbad = store.verify(store.connect(), out / "events" / "dataset", man) if man is not None else ["no manifest"]
    con = SC._connect(out / "events" / "dataset")
    again = {q: SC.query_rows(con, q) for q in QUERIES}
    qok = json.loads(json.dumps(again, sort_keys=True, default=str)) == json.loads(
        json.dumps(qs["this"], sort_keys=True, default=str))
    keys = ("status", "label", "form", "lift_42", "hold_12", "arms", "startup", "match")
    diff = [k for k in keys if json.dumps(new.get(k), sort_keys=True, default=str) !=
            json.dumps(old.get(k), sort_keys=True, default=str)]
    ok = not diff and not vbad and qok
    if ok:
        print("MATCH" + (f" (invalid, as recorded: {fin[:3]})" if fin else ""))
    else:
        named = [f"reading.{k}" for k in diff] + [f"verify: {x}" for x in vbad[:3]] + \
            ([] if qok else ["queries differ from queries.json"]) + \
            [f"recomputed invalid: {x}" for x in (new.get("invalid") or [])[:3] if "status" in diff]
        print("MISMATCH " + "; ".join(named))
    return 0 if ok else 2


# --- the pre-registration ---


def document() -> dict[str, Any]:
    from ..train import rb_dagger_42d as R42
    from ..train import rb_dagger_level_amend as A
    from ..train import rb_dagger_level_amend2 as A2
    from . import fit_routers as FR
    from . import gate_v4_routing as R
    from . import rb_level_arms42 as M
    from . import rotation_routers as RR
    from .events import driver_tables

    src = Path(__file__).read_text().splitlines()
    body = "\n".join(x for x in src if not x.startswith("PREREG_SHA256 = "))
    an = Path(driver_tables.__file__).parent / "analyses"
    repo = SC._repo()
    return json.loads(json.dumps({
        "format": "rb-prereg-fit-check-v1", "driver": DRIVER,
        "ruling": "rebuild ruling 85 with 'Settled before the build' (25b99bd3)",
        "method": __doc__, "arms": list(ARMS), "deciding": list(DECIDING), "own": list(OWN), "dataset": DATASET,
        "constants": {"route_last": ROUTE_LAST, "match_blocks": [list(b) for b in MATCH_BLOCKS], "allowance": ALLOWANCE,
                      "price_arm": PRICE_ARM, "stop_factor": STOP_FACTOR, "margin": MARGIN, "setup_s": SETUP_S,
                      "tail_s": TAIL_S},
        "inputs": {p: SC._sha(repo / p) for p in (SC.S6, SC.S6_HEAD, *SC.S6_ROWS, *SC.LAB_ROWS, SC.EXP0179_MANIFEST,
                                                   EXP0184_ROWS)},
        "pins": {"amend1": A.PREREG_SHA256, "amend2": A2.PREREG_SHA256, "dagger42d": R42.PREREG_SHA256,
                 "level_arms42_decode": M.DECODE_SOURCE_SHA256, "start_check": SC.PREREG_SHA256},
        "module_sha256": {m.__name__.rsplit(".", 1)[1]: SC._sha(Path(m.__file__)) for m in (SC, M, R, RR, FR)} |
        {q: SC._sha(an / q) for q in QUERIES},
        "x86": True, "source_sha256": hashlib.sha256(body.encode()).hexdigest()}))


def prereg_problems() -> list[str]:
    if not PREREG_SHA256 or not PREREG.exists():
        return [f"{PREREG.name} is not pinned"]
    out = [] if SC._sha(PREREG) == PREREG_SHA256 else [f"{PREREG.name}: not the pinned sha256"]
    doc, want = json.loads(PREREG.read_bytes()), document()
    return out + [f"{PREREG.name}: {k} differs" for k in sorted(set(doc) | set(want)) if doc.get(k) != want.get(k)]


def freeze() -> str:
    text = json.dumps(document(), indent=1, sort_keys=True) + "\n"
    PREREG.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("size", "run", "finalise", "recompute", "freeze"), required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--type", default="ccx23", choices=sorted(TYPES))
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--exp0179-dataset", default=SC.EXP0179_DATASET)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=None)
    ap.add_argument("--sizes", default="12,42")
    ap.add_argument("--limit", type=int, default=None, help="dry run: world-episodes per size")
    ap.add_argument("--arms", default=",".join(ARMS))
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    if not a.out_dir:
        ap.error("--out-dir is required")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    marker = out / f"{a.mode}.exit"
    marker.unlink(missing_ok=True)

    def exit_(code: int, err: str = "") -> int:
        SC._dump(marker, {"exit_code": code, "error": err, "host": platform.node(), "time": time.time()})
        return code

    try:
        sizes = tuple(int(x) for x in a.sizes.split(",") if x)
        arms = tuple(x for x in a.arms.split(",") if x)
        filt = a.horizon is not None or a.limit is not None or sizes != (12, 42) or arms != ARMS
        js = jobs(a.horizon, sizes, a.limit, arms)
        if a.mode == "size":
            sp = size_plan(js, a.type)
            SC._dump(out / "sizes.json", sp)
            print(json.dumps(sp))
            return exit_(0 if sp["run"] else 3)
        if a.mode == "recompute":
            return exit_(recompute(out))
        if not a.dry_run:
            problems = prereg_problems()
            if filt:
                problems.append("a filter needs --dry-run")
            if len(a.source_commit) != 40:
                problems.append("a real run needs a 40-hex --source-commit")
            if platform.machine() not in ("x86_64", "AMD64"):
                problems.append(f"a real run needs an x86 host, got {platform.machine()}")
            if problems:
                print("[fit] refused: " + "; ".join(problems))
                return exit_(2, "; ".join(problems))
        repo = SC._repo()
        if a.mode == "finalise":
            return exit_(finalise(out, js, a.source_commit, a.dry_run, Path(a.exp0179_dataset)))
        return exit_(run(out, js, a.workers, a.source_commit, a.dry_run, str(repo / SC.S6), str(repo / SC.S6_HEAD),
                         Path(a.exp0179_dataset)))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        traceback.print_exc()
        return exit_(1, traceback.format_exc()[-2000:])


if __name__ == "__main__":
    sys.exit(main())
