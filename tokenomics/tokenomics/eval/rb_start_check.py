"""EXP-0184: the start check (rebuild ruling 84, with its "Settled before the build"; add-gate-v4 ruling 8). Play only:
no fit, no solve. `s6` (EXP-0179, `acc:exp`, `s5`'s accept head) loses most of its gap to the labeller in the first 15
cycles: its final tier places no input order in cycle 1 (its level is taught from the rule `follow:1`, whose average of
routed units is zero at the first producing turn) and at 42 the intermediate tier's input bids are outbid at the raw
tier. Does an own-state seed of the final tier's level, or a hand-written router for the producers' orders in the
start, close it?

**Worlds:** V at 42 (EXP-0170's nine world-episodes, `rb_transfer42_read.jobs`) and V at 12 (EXP-0166's 28,
`rb_dagger_level.v12_jobs`), horizon 100, the world rules of new world sets; events recorded on every play.

**Arms** (each `s6` with one override, on EXP-0179's play path `rb_dagger_level_amend.play_labelled`, labels off,
`rb_dagger_42d.routed_need_heads`; the decode policies replaced for the job by `rb_level_arms42`'s hooked copy, whose
drift guard pins `rb_dagger_level_amend.decode_policies`):
- `own`: `s6` unchanged, the neutrality replay on one world-episode at each size (`OWN`); its row must equal EXP-0179's
  (`rb_orderer_swap42._own_fields`: units, death, the full-order fields, the head's counts);
- `start:seed`: at the final tier (`fund_trace.producer_roles`) the level L-hat of input g is replaced by
  **3 x (need_g + sum_x w_x x share_{x,g})**:
  - need_g = ruling 81's routed need (`rb_level_arms42.routed_need`: sum over the producer's product rows x of
    `recent_routed_qty`(x) x `product_input_required`(x, g));
  - share_{x,g} = `derived_demand`(x) / `declarers`(x) x `product_input_required`(x, g), from the producer's market
    view (`System.market_view`) at the producing turn, for each declared product x with placed demand
    (`placed_mean` > 0); a product with no placed demand has no share and no seed;
  - w_x = 0.7^(n_x - 1) with **n_x = round(sum(`placed_history`(x)) / `placed_mean`(x))**, the cycles played, exact to
    14 (ADR-0073: the mean is over the cycles played, at most 14); w_x = 0 from n_x = 14 on (0.7^13 < 0.01). No cycle
    counter is read; `tests/test_rb_start_check.py` checks n_x against the true cycle on played states;
- `start:floor`: at the final tier L-hat = **3 x max(need_g, sum_x share_{x,g})** (no count);
- `start:rule`: at the final tier L-hat = **3 x need_g**, ruling 81's rule as EXP-0178 played it (`follow:1`), no
  seed: the base the seed forms are read against (they replace `s6`'s learned level by the rule for the whole episode,
  so only the difference to the rule without the seed is the seed's); reported against `s6` as the level head's
  fidelity in play;
- `start:route`: `mww_keyed` (`routing_diagnostics.ordering_mww_keyed`, the job's draw key) for the producers' ordering
  agents (`gate_v4_routing.producers_agent`) in cycles 1 to 15 only (`System.cycle_counter` <= 15), `s6`'s orderer
  after and for the consumers' orders throughout. Diagnostic: a hand-written router never enters a candidate;
- `start:seed+route`: `start:seed`'s level and `start:route`'s routing.

**Pre-stated reading** (ruling 84), on units against `s6`'s EXP-0179 rows on the same world-episodes (digests equal),
the labeller (EXP-0166's `invest:utilg` rows, the director's pairing, 37 of 37) beside:
- an arm **lifts at 42** when its pooled units over the nine exceed its **base**'s by at least half of `s6`'s pooled
  gap to the labeller ((sum arm - sum base) / (sum labeller - sum s6) >= 0.5) and it is ahead of its base (more units)
  on at least 7 of the 9; it **lifts at 12** when it is `better` than its base by the 3 SE floor of the paired
  per-world differences (`rb_dagger.paired`) in both cells (V calm, the shocked panel). **The base** of `start:seed`
  and `start:floor` is `start:rule` on the same world-episodes (rebuild ruling 84, 2fc946b4); of the routing arms
  `s6` (`start:seed+route` is also reported against `start:route`). In every case, against `s6`: no play of the arm at
  that size dies and its fill of consumer orders placed after cycle 30 (`fill_by_placement.sql`, pooled over the size's world-episodes at 42, per cell at 12) is not
  below `s6`'s (EXP-0179's dataset, the same query) by more than 0.005;
- **`start_seed`**: `start:seed` or `start:floor` lifts at both sizes; when both do, the one with more pooled units on
  V at 42 is the form, `start:floor` when they are within 0.5% of each other (`form` in the reading);
- **`start_route`**: neither `start:seed` nor `start:floor` lifts at 42, and `start:route` or `start:seed+route` does;
- **`start_neither`**: no arm lifts at 42;
- **`unnamed`**: any other outcome, for example a seed form lifting at 42 but not at 12 with no routing arm lifting
  at 42, or a seed form lifting at 12 only while a routing arm lifts at 42 (the seed form at 42 decides `start_route`
  only when it does not lift there): the ruling names no branch; back to the director with the tables.
Reported for every arm (never deciding): fill by placement block (1 to 5, 6 to 15, 16 to 30, 31 on) against `s6`'s;
the gain over `s6` in units of consumer orders placed in cycles 1 to 15 and from 16 on (`gain_by_block`; at 42 pooled
over the nine, at 12 per cell): a seed or floor arm replaces `s6`'s level head by the rule for the whole episode, so a
gain from 16 on is the rule's edge over the head, not the seed's; per tier in cycles 1 to 15 the input order units, the stock, the budget share and the outbid input-bid units
(`startup_by_tier.sql`, against `s6`'s on EXP-0179's dataset); the held stock, the full-order ratio and the working
capacity at the end against `s6`'s rows; the hook's and the router's counts.

**Validity** (a miss = `invalid`, exit 2): one row per planned play, no failed job; every row's digests equal to
`s6`'s EXP-0179 row and to the labeller's EXP-0166 row of the same world-episode (each must exist); `own` equal to
`s6`'s row on every field but the timing and the run's own (`own_fields`: the whole gate row, the capacity record,
units, death, the head's counts, the probe, the decode); every seed / floor play changed some final-tier level and no other tier's;
every route play routed some producer order by `mww_keyed` and none after cycle 15, no seed-free play changed a level;
every row's episode in the dataset, the dataset verifies against its manifest; EXP-0179's dataset verifies against
its committed manifest; the shortest play replayed exact; the decode copy's drift guard.

**Size (DIAGNOSTICS 61 / 70):** each play at `s6`'s measured seconds on its world-episode (EXP-0179's V rows,
recorded), every arm at 1.0 (EXP-0183's whole-order routing arms ran at 0.76 to 0.91 of `s6` at 42); wall =
max(CPU-s / vCPU, longest) x 1.1 + setup (`SETUP_S`, with the EXP-0179 dataset's copy) + finalise and recompute
(`TAIL_S`); estimate = wall x vCPU / 3600, stop = 1.5 x estimate, refused above `ALLOWANCE` (2.7, the director).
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

DRIVER = "tokenomics.eval.rb_start_check"
FORMAT = "rb-start-check-v1"
DATASET = "EXP-0184-rb-start-check"
ARMS = ("own", "start:rule", "start:seed", "start:floor", "start:route", "start:seed+route")
DECIDING = ("start:seed", "start:floor", "start:route", "start:seed+route")
READ = ("start:rule", *DECIDING)  # `start:rule` reported (the level head's fidelity in play) and the seed forms' base
SEEDED = {"start:rule": "rule", "start:seed": "seed", "start:floor": "floor", "start:seed+route": "seed"}
BASE = {"start:seed": "start:rule", "start:floor": "start:rule"}  # the units lines' base (ruling 84, 2fc946b4); else s6
ALSO = {"start:seed+route": "start:route"}  # reported beside: the lines against this arm too
ROUTED = ("start:route", "start:seed+route")
OWN = ("rb-v-ws_loaded-42-calm-004|1654544087", "rb-v-ws_loaded-12-calm-020|451129306")
EXP0179 = "experiments/EXP-0179-rb-dagger42d/artifacts/run"
S6 = f"{EXP0179}/read/models/s6.pt"
S6_HEAD = "experiments/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt"
S6_ROWS = (f"{EXP0179}/read/v12_rows.jsonl", f"{EXP0179}/read/v42_rows.jsonl")
EXP0179_MANIFEST = f"{EXP0179}/events/manifest.json"
EXP0179_DATASET = "/srv/research/event-data/EXP-0179-rb-dagger42d/run/read/events/dataset"  # outside git
LAB_ROWS = ("experiments/EXP-0166-rb-receipts-v-read/artifacts/run/read/rows.jsonl",
            "experiments/EXP-0166-rb-receipts-v-read/artifacts/run42/read/rows.jsonl")
LAB_ARM = "invest:utilg"
FILL_QUERY = "fill_by_placement.sql"
STARTUP_QUERY = "startup_by_tier.sql"
SEED_DECAY = 0.7
SEED_WINDOW = 3  # cycles: ruling 81's factor (`rb_level_arms42.FOLLOW_WINDOW`)
HISTORY_CAP = 14  # `market_view.DEMAND_HISTORY`: n_x is exact to 14, the weight 0 from there on
ROUTE_LAST = 15  # cycles 1 to 15
HALF, MIN_AHEAD_42, LATE_AFTER, LATE_TOL, FORM_TIE = 0.5, 7, 30, 0.005, 0.005
BLOCKS = ((1, 5), (6, 15), (16, 30), (31, 10_000))
START_LAST = 15
ALLOWANCE = 2.7  # the director (ruling 84, 2fc946b4): estimate at most 2.7 with start:rule
STOP_FACTOR, MARGIN = 1.5, 1.1
SETUP_S, TAIL_S = 240.0, 150.0  # create + sync + worker_check + the EXP-0179 dataset (86 MB); finalise + recompute
TYPES = {"ccx23": 4, "ccx33": 8}
PREREG = Path(__file__).resolve().parents[1] / "train" / "registry" / "rb_prereg_start_check_v1.json"
PREREG_SHA256 = "edb29e77aacb318db1d12bacdd7f04de89a2078c2cce9a02a5e717792b9116a9"
LevelHook = Callable[[Any, str, dict, np.ndarray], np.ndarray]


def _repo() -> Path:
    from . import rb_teacher_read as tr

    return tr.REPO


def _key(x: Mapping[str, Any]) -> str:
    return f"{x['world']}|{int(x['episode'])}"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# --- the seed (own state only) ---


def cycles_played(dm: Any) -> int | None:
    """n_x = sum(placed_history) / placed_mean, the cycles played (exact to 14); None without placed demand."""
    if not dm.placed_mean or dm.placed_mean <= 0:
        return None
    return int(round(sum(dm.placed_history) / dm.placed_mean))


def seed_weight(n: int) -> float:
    return SEED_DECAY ** (n - 1) if n < HISTORY_CAP else 0.0


def shares(view: Any, market: Any) -> tuple[dict[int, float], dict[int, float], list[int]]:
    """Per input g: (sum_x share_{x,g}, sum_x w_x share_{x,g}) over declared products x with placed demand, and the
    n_x seen. share_{x,g} = derived_demand(x) / declarers(x) x product_input_required(x, g)."""
    dec = {int(d.product): d for d in market.declared}
    share: dict[int, float] = {}
    seeded: dict[int, float] = {}
    ns: list[int] = []
    for (xi, gi), units in view.relations.product_input_required.items():
        x = int(view.product_rows[xi].product)
        d = dec.get(x)
        n = cycles_played(d) if d is not None else None
        if n is None or not d.declarers:
            continue
        ns.append(n)
        g = int(view.input_rows[gi].input_product)
        s = float(d.derived_demand) / float(d.declarers) * float(units)
        share[g] = share.get(g, 0.0) + s
        seeded[g] = seeded.get(g, 0.0) + seed_weight(n) * s
    return share, seeded, ns


def start_hook(kind: str) -> LevelHook:
    """`rule`, `seed` or `floor` on the final tier's L-hat (module docstring); other tiers pass through."""
    from . import rb_level_arms42 as M

    if kind not in ("rule", "seed", "floor"):
        raise ValueError(f"unknown start hook {kind}")
    cache: dict = {}
    stats: dict[str, Any] = {"final_calls": 0, "final_changed": 0, "other_calls": 0, "n_seen": []}

    def hook(env: Any, pid: str, f: dict, lev: np.ndarray) -> np.ndarray:
        if str(pid) not in M._finals(env, cache) or not len(lev):
            stats["other_calls"] += 1
            return lev
        stats["final_calls"] += 1
        view = env.system.producer_entity_view(pid)
        need = M.routed_need(view)
        share, seeded, ns = shares(view, env.system.market_view(pid))
        if ns and len(stats["n_seen"]) < 4096:
            stats["n_seen"].append([int(env.system.cycle_counter), sorted(set(ns))])
        if kind == "rule":
            new = [SEED_WINDOW * need.get(int(g), 0.0) for g in f["inputs"]]
        elif kind == "seed":
            new = [SEED_WINDOW * (need.get(int(g), 0.0) + seeded.get(int(g), 0.0)) for g in f["inputs"]]
        else:
            new = [SEED_WINDOW * max(need.get(int(g), 0.0), share.get(int(g), 0.0)) for g in f["inputs"]]
        out = np.asarray(new, np.float64)
        stats["final_changed"] += int(not np.array_equal(out, lev))
        return out

    hook.stats = stats  # type: ignore[attr-defined]
    return hook


def start_router(order: Any, stats: dict[str, int]) -> Any:
    """`mww_keyed` for the producers' ordering agents in cycles 1 to ROUTE_LAST, `order` otherwise."""
    from . import gate_v4_routing as R
    from . import routing_diagnostics as rd

    def policy(env: Any, agent: str) -> Any:
        if R.producers_agent(env, agent):
            if int(env.system.cycle_counter) <= ROUTE_LAST:
                stats["routed"] += 1
                return rd.ordering_mww_keyed(env, agent)
            stats["producers_after"] += 1
        return order(env, agent)

    return policy


# --- plays ---


def play(job: dict, out: str, models: str, head_path: str, dataset: str) -> dict[str, Any]:
    """One `s6` play with the arm's overrides on EXP-0179's play path; the head's declines in `accept_head`."""
    from ..train import rb_accept_head as H
    from ..train import rb_dagger_42d as R42
    from ..train import rb_dagger_level_amend as A
    from . import rb_level_arms42 as M
    from .events import driver_tables, store

    arm = job["arm"]
    pol = H.StudentAccept(H.load_head(head_path))
    hook = start_hook(SEEDED[arm]) if arm in SEEDED else None
    rstats = {"routed": 0, "producers_after": 0}
    orig = A.decode_policies

    def wrapped(dec: Any, intent: list) -> Any:
        build = M.decode_policies_hooked(dec, intent, hook)

        def f(*a: Any) -> Any:
            prod, order, _default = build(*a)
            return prod, (start_router(order, rstats) if arm in ROUTED else order), pol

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
    hs = dict(getattr(hook, "stats", {"final_calls": 0, "final_changed": 0, "other_calls": 0, "n_seen": []}))
    return dict(row) | {"job_id": job["job_id"], "arm": arm, "hook": hs, "route": rstats,
                        "head_declines": int(sum(r["declined"] for r in pol.rows)),
                        "head_composites": int(sum(r["composites"] for r in pol.rows))}


def play_key(job: Mapping[str, Any], models: str) -> str:
    """Amendment 1's play key for this run's jobs (group = the arm): `<arm>:<form>:<decode>|<world>|<episode>`."""
    from ..train import rb_dagger_42d as R42

    return f"{job['arm']}:{Path(models).stem}:{R42.DECODE}|{_key(job)}"


def work_dir(ev: Path, job: Mapping[str, Any], models: str) -> Path:
    """The play's event work directory (`rb_dagger_level_amend.play_labelled`'s)."""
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
    from ..train import rb_dagger_level as L
    from . import rb_teacher_read as tr
    from . import rb_transfer42_read as T

    h = horizon or tr.HORIZON
    base: list[dict] = []
    if 42 in sizes:
        base += [j for j in T.jobs(h) if j["stack"] == "s2"][:limit]
    if 12 in sizes:
        base += L.v12_jobs(limit, h)
    out = []
    for j in base:
        for arm in arms:
            if arm == "own" and _key(j) not in OWN:
                continue
            out.append(dict(j) | {"job_id": f"{arm}|{_key(j)}", "arm": arm, "kind": "startcheck"})
    return out


# --- references ---


def s6_rows() -> dict[str, dict]:
    from . import rb_teacher_read as tr

    return {_key(r): r for p in S6_ROWS for r in tr._read(_repo() / p)}


def lab_rows() -> dict[str, dict]:
    from . import rb_teacher_read as tr

    return {_key(r): r for p in LAB_ROWS for r in tr._read(_repo() / p) if r["arm"] == LAB_ARM}


def _size(r: Mapping[str, Any]) -> int:
    return int(r["size"])


# --- the reading ---


def late_fill(fills: Mapping[str, Mapping[int, tuple[float, float]]], keys: Sequence[str]) -> float | None:
    """Pooled fill of consumer orders placed after cycle LATE_AFTER over `keys` (world|episode)."""
    o = u = 0.0
    for k in keys:
        for c, (oo, uu) in fills.get(k, {}).items():
            if c > LATE_AFTER:
                o, u = o + oo, u + uu
    return u / o if o else None


def lift_42(arm: Mapping[str, dict], base: Mapping[str, dict], s6: Mapping[str, dict], lab: Mapping[str, dict],
            fa: Mapping, f6: Mapping, keys: Sequence[str]) -> dict[str, Any]:
    """The 42 lines: (sum arm - sum base) >= 0.5 x `s6`'s pooled gap to the labeller, ahead of the base on 7 of 9; no
    death and the late fill against `s6`. Undefined (no lift) when the base lacks a world-episode."""
    if any(k not in base for k in keys):
        return {"lifts": False, "undefined": "the base lacks world-episodes",
                "units": sum(float(arm[k]["units"]) for k in keys)}
    sa, sb, s6s, sl = (sum(float(d[k]["units"]) for k in keys) for d in (arm, base, s6, lab))
    gap = sl - s6s
    closed = (sa - sb) / gap if gap > 0 else None
    ahead = sum(float(arm[k]["units"]) > float(base[k]["units"]) for k in keys)
    deaths = sorted(k for k in keys if arm[k]["dead"])
    la, l6 = late_fill(fa, keys), late_fill(f6, keys)
    late_ok = la is not None and l6 is not None and la >= l6 - LATE_TOL
    lifts = closed is not None and closed >= HALF and ahead >= MIN_AHEAD_42 and not deaths and late_ok
    return {"lifts": bool(lifts), "units": sa, "base": sb, "s6": s6s, "labeller": sl, "gap": gap, "closed": closed,
            "ahead": ahead, "of": len(keys), "deaths": deaths, "late_fill": la, "s6_late_fill": l6, "late_ok": late_ok}


def lift_12(arm: Mapping[str, dict], base: Mapping[str, dict], s6: Mapping[str, dict], fa: Mapping,
            f6: Mapping) -> dict[str, Any]:
    """The 12 lines: `better` than the base by 3 SE (paired per world) in both cells; no death and the late fill
    against `s6`. Undefined (no lift) when the base lacks a world-episode."""
    from ..train import rb_dagger as dg
    from ..train import rb_dagger_level as L

    if any(k not in base for k in arm):
        return {"lifts": False, "undefined": "the base lacks world-episodes"}
    cells = {}
    for c, ks in L.cells_of({k: s6[k] for k in arm}).items():
        p = dg.paired(arm, base, ks)
        la, l6 = late_fill(fa, ks), late_fill(f6, ks)
        cells[c] = {"label": p["label"], "paired": p, "late_fill": la, "s6_late_fill": l6,
                    "late_ok": la is not None and l6 is not None and la >= l6 - LATE_TOL,
                    "deaths": sorted(k for k in ks if arm[k]["dead"])}
    lifts = len(cells) == 2 and all(x["label"] == "better" and x["late_ok"] and not x["deaths"]
                                    for x in cells.values())
    return {"lifts": bool(lifts), "cells": cells}


def label(lifts: Mapping[str, Mapping[str, bool]], units42: Mapping[str, float]) -> tuple[str, str | None, str]:
    """Ruling 84's branch from per arm {42: lifts, 12: lifts} and the pooled units at 42; (label, form, why)."""
    both = [a for a in ("start:seed", "start:floor") if lifts[a][42] and lifts[a][12]]
    if both:
        if len(both) == 2:
            s, f = units42["start:seed"], units42["start:floor"]
            form = "start:floor" if abs(s - f) <= FORM_TIE * max(s, f) or f > s else "start:seed"
        else:
            form = both[0]
        return "start_seed", form, f"{', '.join(both)} lift at both sizes"
    seed42 = any(lifts[a][42] for a in ("start:seed", "start:floor"))
    route42 = [a for a in ROUTED if lifts[a][42]]
    if not seed42 and route42:
        return "start_route", None, f"no seed form lifts at 42; {', '.join(route42)} does"
    if not any(lifts[a][42] for a in DECIDING):
        return "start_neither", None, "no arm lifts at 42"
    return "unnamed", None, "an outcome the ruling names no branch for (back to the director)"


def fills_by_key(rows: Sequence[Sequence[Any]], prefix: Callable[[str], str | None]) -> dict[str, dict[str, dict]]:
    """{arm: {world|episode: {placed: (ordered, units)}}} from `fill_by_placement.sql` rows."""
    out: dict[str, dict[str, dict]] = {}
    for r in rows:
        arm = prefix(r["job_key"])
        if arm is None:
            continue
        k = f"{r['world']}|{int(r['episode_seed'])}"
        out.setdefault(arm, {}).setdefault(k, {})[int(r["placed"])] = (float(r["ordered"]), float(r["units"]))
    return out


def arm_of_key(job_key: str) -> str | None:
    """This run's job keys: `<arm>:s6:acc:exp|<world>|<episode>` (amendment 1's key, group = the arm)."""
    head = job_key.split("|", 1)[0]
    for a in sorted(ARMS, key=len, reverse=True):
        if head.startswith(f"{a}:s6:"):
            return a
    return None


def s6_of_key(job_key: str) -> str | None:
    """EXP-0179's V plays: `v42:s6:acc:exp|…` and `v12:s6:acc:exp|…`."""
    return "s6" if job_key.split("|", 1)[0] in ("v42:s6:acc:exp", "v12:s6:acc:exp") else None


def gain_by_block(fa: Mapping[str, Mapping[int, tuple[float, float]]], f6: Mapping[str, Mapping[int, tuple]],
                  keys: Sequence[str]) -> dict[str, float]:
    """The arm's consumer units minus `s6`'s over `keys`, by the cycle the order was placed: 1 to 15 and 16 on."""
    def tot(f: Mapping, lo: int, hi: int) -> float:
        return sum(v[1] for k in keys for c, v in f.get(k, {}).items() if lo <= c <= hi)

    return {"1-15": tot(fa, 1, START_LAST) - tot(f6, 1, START_LAST),
            "16-end": tot(fa, START_LAST + 1, 10_000) - tot(f6, START_LAST + 1, 10_000)}


def blocks(f: Mapping[str, Mapping[int, tuple[float, float]]], keys: Sequence[str]) -> dict[str, float | None]:
    out = {}
    for a, b in BLOCKS:
        o = sum(v[0] for k in keys for c, v in f.get(k, {}).items() if a <= c <= b)
        u = sum(v[1] for k in keys for c, v in f.get(k, {}).items() if a <= c <= b)
        out[f"{a}-{b if b < 10_000 else 'end'}"] = u / o if o else None
    return out


def startup_table(rows: Sequence[Mapping[str, Any]], prefix: Callable[[str], str | None],
                  sizes: Mapping[str, int]) -> dict[str, Any]:
    """Per (size, stack, tier) over cycles 1 to START_LAST: input units, outbid input-bid units and accepted ones over
    the consumer units placed; the budget share (budget / fund, cycles 2 on); the stock at cycle START_LAST over a
    cycle's mean consumer units. Reported only."""
    acc: dict[tuple, float] = {}
    for r in rows:
        st = prefix(r["job_key"])
        k = f"{r['world']}|{int(r['episode_seed'])}"
        if st is None or k not in sizes or int(r["cycle"]) > START_LAST:
            continue
        key = (sizes[k], st, r["tier"], r["measure"], int(r["cycle"]))
        acc[key] = acc.get(key, 0.0) + float(r["value"] or 0.0)
    out: dict[str, Any] = {}
    for size, st in sorted({(k[0], k[1]) for k in acc}):
        dem = sum(v for k, v in acc.items() if k[:4] == (size, st, "consumer", "consumer_units"))
        fund = {c: v for k, v in acc.items() if k[:4] == (size, st, "all", "fund") for c in [k[4]]}
        per_cycle = dem / START_LAST if dem else 0.0
        for tier in ("final", "intermediate", "raw"):
            def tot(m: str) -> float:
                return sum(v for k, v in acc.items() if k[:4] == (size, st, tier, m))
            bud = [acc.get((size, st, tier, "budget", c), 0.0) / fund[c] for c in range(2, START_LAST + 1)
                   if fund.get(c)]
            out[f"{size}|{st}|{tier}"] = {
                "input_units": tot("replenishment_units") / dem if dem else None,
                "outbid_input_units": tot("outbid_input_units") / dem if dem else None,
                "accepted_input_units": tot("accepted_input_units") / dem if dem else None,
                "budget_share": sum(bud) / len(bud) if bud else None,
                "stock_at_15": acc.get((size, st, tier, "stock", START_LAST), 0.0) / per_cycle if per_cycle else None}
    return out


def reading(rows: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]], fill_rows: Sequence[Mapping],
            fill6_rows: Sequence[Mapping], startup_rows: Sequence[Mapping] = (),
            startup6_rows: Sequence[Mapping] = (), dry: bool = False) -> dict[str, Any]:
    from . import rb_teacher_read as tr

    s6, lab = s6_rows(), lab_rows()
    by_id = {r["job_id"]: r for r in rows}
    invalid = [f"{j['job_id']}: no row" for j in plan if j["job_id"] not in by_id]
    invalid += [f"{r['job_id']}: failed ({r['failure']})" for r in rows if "failure" in r]
    ok = [r for r in rows if "failure" not in r]
    for r in ok:
        ref = s6.get(_key(r))
        if not dry and (ref is None or (ref["demand_digest"], ref["shock_digest"]) !=
                        (r["demand_digest"], r["shock_digest"])):
            invalid.append(f"{r['job_id']}: digests differ from s6's EXP-0179 row (or none)")
        if not dry and r["arm"] == "own" and (ref is None or own_fields(ref) != own_fields(r)):
            d = sorted(k for k in set(own_fields(r)) | set(own_fields(ref or {}))
                       if own_fields(r).get(k) != own_fields(ref or {}).get(k))
            invalid.append(f"{r['job_id']}: own differs from s6's EXP-0179 row in {d[:6]}")
        lr = lab.get(_key(r))
        if not dry and (lr is None or (lr["demand_digest"], lr["shock_digest"]) !=
                        (r["demand_digest"], r["shock_digest"])):
            invalid.append(f"{r['job_id']}: no EXP-0166 labeller row with equal digests")
        h, rt = r.get("hook") or {}, r.get("route") or {}
        if r["arm"] in SEEDED and not h.get("final_changed"):
            invalid.append(f"{r['job_id']}: the hook changed no final-tier level")
        if r["arm"] not in SEEDED and (h.get("final_calls") or h.get("final_changed")):
            invalid.append(f"{r['job_id']}: a level hook ran on a seed-free arm")
        if r["arm"] in ROUTED and not rt.get("routed"):
            invalid.append(f"{r['job_id']}: the start router routed no producer order")
        if r["arm"] not in ROUTED and rt.get("routed"):
            invalid.append(f"{r['job_id']}: a router ran on a route-free arm")
    from . import rb_level_arms42 as M

    invalid += M.copied_problems()
    doc: dict[str, Any] = {"format": FORMAT, "status": "invalid" if invalid else "valid", "invalid": invalid,
                           "dry_run": dry}
    if invalid:
        return doc
    fa = fills_by_key(fill_rows, arm_of_key)
    f6 = fills_by_key(fill6_rows, s6_of_key).get("s6", {})
    arms: dict[str, Any] = {}
    lifts: dict[str, dict[int, bool]] = {}
    units42: dict[str, float] = {}
    by_arm = {a: {_key(r): r for r in ok if r["arm"] == a} for a in READ}

    def lines(ar: Mapping[str, dict], base: Mapping[str, dict], fx: Mapping) -> tuple[dict, dict]:
        k42 = sorted(k for k, r in ar.items() if _size(r) == 42)
        a12 = {k: r for k, r in ar.items() if _size(r) == 12}
        r42 = lift_42(ar, base, s6, lab, fx, f6, k42) if k42 else {"lifts": False, "undefined": True}
        r12 = lift_12(a12, base, s6, fx, f6) if a12 else {"lifts": False, "undefined": True}
        return r42, r12

    for arm in READ:
        ar = by_arm[arm]
        k42 = sorted(k for k, r in ar.items() if _size(r) == 42)
        a12 = {k: r for k, r in ar.items() if _size(r) == 12}
        base_name = BASE.get(arm, "s6")
        base = s6 if base_name == "s6" else by_arm[base_name]
        r42, r12 = lines(ar, base, fa.get(arm, {}))
        if arm in DECIDING:
            lifts[arm] = {42: bool(r42["lifts"]), 12: bool(r12["lifts"])}
            units42[arm] = float(r42.get("units") or 0.0)
        per = {}
        for k, r in sorted(ar.items()):
            ref = s6.get(k)
            per[k] = {"units": r["units"], "of_s6": float(r["units"]) / float(ref["units"]) if ref else None,
                      "of_labeller": float(r["units"]) / float(lab[k]["units"]) if k in lab else None,
                      "dead": bool(r["dead"]),
                      "full_ratio_to_s6": (tr._full_share(r) / tr._full_share(ref))
                      if ref and tr._full_share(r) is not None and tr._full_share(ref) else None,
                      "stock_ratio_to_s6": _ratio(r["gate_row"].get("holding_units_per_cycle"),
                                                  ref["gate_row"].get("holding_units_per_cycle")) if ref else None,
                      "working_end_ratio_to_s6": _ratio(r["capacity"]["cap_end"], ref["capacity"]["cap_end"])
                      if ref else None,
                      "hook": {x: y for x, y in (r.get("hook") or {}).items() if x != "n_seen"},
                      "route": r.get("route")}
        sizes_keys = {s: sorted(k for k, r in ar.items() if _size(r) == s) for s in (12, 42)}
        from ..train import rb_dagger_level as L

        scopes = {"42": k42} | {f"12:{c}": ks for c, ks in L.cells_of({k: s6[k] for k in a12}).items()}
        gain = {sc: gain_by_block(fa.get(arm, {}), f6, ks) for sc, ks in scopes.items() if ks}
        extra: dict[str, Any] = {}
        if base_name != "s6":
            extra["gain_by_block_over_base"] = {sc: gain_by_block(fa.get(arm, {}), fa.get(base_name, {}), ks)
                                                for sc, ks in scopes.items() if ks}
            extra["against_s6"] = dict(zip(("at_42", "at_12"), lines(ar, s6, fa.get(arm, {}))))
        if arm in ALSO:
            extra[f"against_{ALSO[arm]}"] = dict(zip(("at_42", "at_12"), lines(ar, by_arm[ALSO[arm]],
                                                                               fa.get(arm, {}))))
        arms[arm] = extra | {"base": base_name, "deciding": arm in DECIDING, "at_42": r42, "at_12": r12,
                             "per_world_episode": per, "gain_by_block": gain,
                     "blocks": {str(s): {"arm": blocks(fa.get(arm, {}), ks), "s6": blocks(f6, ks)}
                                for s, ks in sizes_keys.items() if ks}}
    lab_, form, why = label(lifts, units42)
    sizes = {_key(r): _size(r) for r in ok}
    startup = startup_table(list(startup_rows), arm_of_key, sizes) | startup_table(list(startup6_rows), s6_of_key,
                                                                                    sizes)
    return doc | {"label": lab_, "form": form, "why": why, "lifts": {a: {str(s): v for s, v in x.items()}
                                                                      for a, x in lifts.items()},
                  "arms": arms, "startup": startup}


def _ratio(a: Any, b: Any) -> float | None:
    try:
        return float(a) / float(b) if a not in (None, "") and b not in (None, "") and float(b) else None
    except (TypeError, ValueError):
        return None


OWN_SKIP = frozenset({"seconds", "job_id", "es_episode_id", "es_work", "play_key", "group", "arm", "kind", "hook",
                      "route", "models", "form", "part"})


def own_fields(r: Mapping[str, Any]) -> dict[str, Any]:
    """Every field of a row but the timing and the run's own (`OWN_SKIP`); the gate row whole."""
    return json.loads(json.dumps({k: v for k, v in r.items() if k not in OWN_SKIP}, sort_keys=True, default=str))


def n_seen_problems(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Every n_x a seed play saw equals min(cycle, 14) (the cycle the hook was called in, from 1)."""
    out = []
    for r in rows:
        for c, ns in (r.get("hook") or {}).get("n_seen", []):
            if ns != [min(int(c), HISTORY_CAP)]:
                out.append(f"{r['job_id']}: cycle {c} n_x {ns}")
                break
    return out


# --- queries ---


def query_rows(con: Any, name: str) -> list[dict]:
    from .events import driver_tables

    cur = con.execute((Path(driver_tables.__file__).parent / "analyses" / name).read_text())
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def _connect(dataset: Path) -> Any:
    from .events import driver_tables, store

    con = store.connect()
    con.execute("SET threads = 1; SET memory_limit = '1GB'")
    store.attach_views(con, str(dataset))
    driver_tables.attach_views(con, str(dataset))
    return con


# --- size ---


def size_plan(js: Sequence[Mapping[str, Any]], type_: str = "ccx23") -> dict[str, Any]:
    w = TYPES[type_]
    s6 = s6_rows()
    cs = [float(s6[_key(j)]["seconds"]) for j in js]
    play_wall = max(sum(cs) / w, max(cs)) * MARGIN
    wall = play_wall + SETUP_S + TAIL_S
    est = wall * w / 3600
    return {"run": est <= ALLOWANCE, "type": type_, "workers": w, "plays": len(cs), "cpu_s": round(sum(cs), 1),
            "longest_s": round(max(cs), 1), "play_wall_s": round(play_wall, 1), "wall_s": round(wall, 1),
            "estimate_vcpu_h": round(est, 3), "stop_vcpu_h": round(STOP_FACTOR * est, 3),
            "play_deadline_s": int(STOP_FACTOR * play_wall), "allowance": ALLOWANCE,
            "rule": "each play at s6's measured EXP-0179 seconds x 1.0; wall = max(CPU-s / vCPU, longest) x 1.1 + "
                    "setup + finalise/recompute; stop = 1.5 x estimate"}


# --- the run ---


def run(out: Path, js: Sequence[dict], workers: int, source_commit: str, dry: bool, models: str, head: str,
        exp0179_dataset: Path, log: Callable[[str], None] = print) -> int:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    from . import rb_teacher_read as tr

    out.mkdir(parents=True, exist_ok=True)
    plan = {"ids": [j["job_id"] for j in js], "horizon": int(js[0]["horizon"]), "dry_run": dry,
            "source_commit": source_commit}
    pp = out / "plan.json"
    if pp.exists() and json.loads(pp.read_text()) != plan:
        raise ValueError(f"{out} holds another plan; refusing to resume")
    pp.write_text(json.dumps(plan) + "\n")
    rows_path = out / "rows.jsonl"
    done = {r["job_id"] for r in tr._read(rows_path)} if rows_path.exists() else set()
    s6 = s6_rows()
    todo = sorted([j for j in js if j["job_id"] not in done], key=lambda j: -float(s6[_key(j)]["seconds"]))
    from .events import rb_record as rr

    ev = out / "events"
    ev.mkdir(parents=True, exist_ok=True)
    segs = rr.Segments(ev, DATASET)
    for r in tr._read(rows_path) if rows_path.exists() else []:  # a row whose segment a crash left unclosed
        if "failure" not in r and Path(r["es_work"]).exists():
            segs.close([(int(r["es_episode_id"]), Path(r["es_work"]))])
    for j in todo:  # a play killed after its tables were written but before its row: its tables go, it plays again
        stale = work_dir(ev, j, models)
        if stale.exists():
            import shutil

            shutil.rmtree(stale)
    log(f"[start] {len(js)} plays, {len(done)} done, {len(todo)} to play")

    def finish(r: dict) -> None:
        tr._append_row(rows_path, r)
        if "failure" not in r:
            segs.close([(int(r["es_episode_id"]), Path(r["es_work"]))])  # per row: the deadline's tail stays short
        log(f"[start] {r['job_id']} {r.get('units', r.get('failure'))}")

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
    con = store.connect()
    problems = [f"dataset: {x}" for x in store.verify(con, ev / "dataset", man)]
    con = _connect(ev / "dataset")
    have = {int(x[0]) for x in con.execute("SELECT episode_id FROM episodes").fetchall()}
    problems += [f"{r['job_id']}: episode not in the dataset" for r in ok if int(r["es_episode_id"]) not in have]
    problems += C.head_check(con, ok) + n_seen_problems(ok)
    short = min(ok, key=lambda r: float(r.get("seconds") or 0.0))
    eid = int(short["es_episode_id"])
    tables = replay.load_tables(con, eid)
    replayed, prow = replay.replay_episode(tables)
    bad = replay.compare_rows({t: store.read_table(con, t, eid) for t in replay.ev.TABLES}, replayed)
    diff = replay.compare_episode_row(tables["episodes"][0]["row"], prow)
    if bad or diff:
        problems.append(f"the replay of {short['job_id']} differs")
    q = {FILL_QUERY: query_rows(con, FILL_QUERY), STARTUP_QUERY: query_rows(con, STARTUP_QUERY)}
    q6: dict[str, list] = {FILL_QUERY: [], STARTUP_QUERY: []}
    if exp0179_dataset.exists():
        c6 = store.connect()
        ver = store.verify(c6, exp0179_dataset, json.loads((_repo() / EXP0179_MANIFEST).read_text()))
        if ver:
            problems += [f"EXP-0179 dataset: {x}" for x in ver[:5]]
        else:
            c6 = _connect(exp0179_dataset)
            q6 = {FILL_QUERY: query_rows(c6, FILL_QUERY), STARTUP_QUERY: query_rows(c6, STARTUP_QUERY)}
    elif not dry:
        problems.append(f"EXP-0179's dataset is missing: {exp0179_dataset}")
    _dump(out / "queries.json", {"this": q, "exp0179": {k: [r for r in v if s6_of_key(r["job_key"])]
                                                        for k, v in q6.items()}})
    doc = reading(rows, js, q[FILL_QUERY], q6[FILL_QUERY], q[STARTUP_QUERY], q6[STARTUP_QUERY], dry)
    doc["finalise_problems"] = problems
    if problems:
        doc |= {"status": "invalid", "invalid": list(doc.get("invalid") or []) + problems}
    doc |= {"source_commit": source_commit, "queries": [f"eval/events/analyses/{FILL_QUERY}",
                                                        f"eval/events/analyses/{STARTUP_QUERY}"],
            "events": {"manifest_sha256": store.manifest_sha256(man),
                       "replay": {"job_id": short["job_id"], "exact": not bad and not diff}}}
    _dump(out / "reading.json", doc)
    log(f"[start] status {doc['status']}; label {doc.get('label')} {doc.get('form') or ''}")
    return 0 if doc["status"] == "valid" else 2


def _dump(p: Path, doc: Any) -> None:
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    t.replace(p)


def recompute(out: Path) -> int:
    """The reading rebuilt from rows.jsonl and the saved query rows; the dataset re-verified and both queries re-run
    against queries.json."""
    from . import rb_teacher_read as tr
    from .events import store

    old = json.loads((out / "reading.json").read_text())
    plan = json.loads((out / "plan.json").read_text())
    qs = json.loads((out / "queries.json").read_text())
    ids = set(plan["ids"])
    js = [{"job_id": i} for i in plan["ids"]]
    rows = [r for r in tr._read(out / "rows.jsonl") if r["job_id"] in ids]
    new = reading(rows, js, qs["this"][FILL_QUERY], qs["exp0179"][FILL_QUERY], qs["this"][STARTUP_QUERY],
                  qs["exp0179"][STARTUP_QUERY], bool(plan["dry_run"]))
    fin = list(old.get("finalise_problems") or [])  # the finalise checks a recompute does not repeat (replay, heads)
    if fin:
        new |= {"status": "invalid", "invalid": list(new.get("invalid") or []) + fin}
    from ..train import m6_event_slice as es

    mp = out / "events" / es.MANIFEST_FILE
    man = json.loads(mp.read_text()) if mp.exists() else None
    vbad = store.verify(store.connect(), out / "events" / "dataset", man) if man is not None else ["no manifest"]
    con = _connect(out / "events" / "dataset")
    again = {FILL_QUERY: query_rows(con, FILL_QUERY), STARTUP_QUERY: query_rows(con, STARTUP_QUERY)}
    qok = json.loads(json.dumps(again, sort_keys=True, default=str)) == json.loads(
        json.dumps(qs["this"], sort_keys=True, default=str))
    keys = ("status", "label", "form", "lifts", "arms", "startup")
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
    from . import gate_v4_routing as R
    from . import rb_level_arms42 as M
    from .events import driver_tables

    src = Path(__file__).read_text().splitlines()
    body = "\n".join(x for x in src if not x.startswith("PREREG_SHA256 = "))
    an = Path(driver_tables.__file__).parent / "analyses"
    repo = _repo()
    return json.loads(json.dumps({
        "format": "rb-prereg-start-check-v1", "driver": DRIVER,
        "ruling": "rebuild ruling 84 with 'Settled before the build' (5d4b49a5); add-gate-v4 ruling 8",
        "method": __doc__, "arms": list(ARMS), "own": list(OWN), "dataset": DATASET,
        "constants": {"seed_decay": SEED_DECAY, "seed_window": SEED_WINDOW, "history_cap": HISTORY_CAP,
                      "route_last": ROUTE_LAST, "half": HALF, "min_ahead_42": MIN_AHEAD_42,
                      "late_after": LATE_AFTER, "late_tol": LATE_TOL, "form_tie": FORM_TIE,
                      "blocks": [list(b) for b in BLOCKS], "allowance": ALLOWANCE, "stop_factor": STOP_FACTOR,
                      "margin": MARGIN, "setup_s": SETUP_S, "tail_s": TAIL_S},
        "inputs": {p: _sha(repo / p) for p in (S6, S6_HEAD, *S6_ROWS, *LAB_ROWS, EXP0179_MANIFEST)},
        "pins": {"amend1": A.PREREG_SHA256, "amend2": A2.PREREG_SHA256, "dagger42d": R42.PREREG_SHA256,
                 "level_arms42_decode": M.DECODE_SOURCE_SHA256},
        "module_sha256": {"rb_level_arms42": _sha(Path(M.__file__)), "gate_v4_routing": _sha(Path(R.__file__)),
                          FILL_QUERY: _sha(an / FILL_QUERY), STARTUP_QUERY: _sha(an / STARTUP_QUERY)},
        "x86": True, "source_sha256": hashlib.sha256(body.encode()).hexdigest()}))


def prereg_problems() -> list[str]:
    if not PREREG_SHA256 or not PREREG.exists():
        return [f"{PREREG.name} is not pinned"]
    raw = PREREG.read_bytes()
    out = [] if _sha(PREREG) == PREREG_SHA256 else [f"{PREREG.name}: not the pinned sha256"]
    doc, want = json.loads(raw), document()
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
    ap.add_argument("--exp0179-dataset", default=EXP0179_DATASET)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=None)
    ap.add_argument("--sizes", default="12,42")
    ap.add_argument("--limit", type=int, default=None, help="dry run: world-episodes per size")
    ap.add_argument("--arms", default=",".join(ARMS))
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    out = Path(a.out_dir) if a.out_dir else None
    if out is None:
        ap.error("--out-dir is required")
    out.mkdir(parents=True, exist_ok=True)
    marker = out / f"{a.mode}.exit"
    marker.unlink(missing_ok=True)

    def exit_(code: int, err: str = "") -> int:
        _dump(marker, {"exit_code": code, "error": err, "host": platform.node(), "time": time.time()})
        return code

    try:
        sizes = tuple(int(x) for x in a.sizes.split(",") if x)
        arms = tuple(x for x in a.arms.split(",") if x)
        filt = a.horizon is not None or a.limit is not None or sizes != (12, 42) or arms != ARMS
        js = jobs(a.horizon, sizes, a.limit, arms)
        if a.mode == "size":
            sp = size_plan(js, a.type)
            _dump(out / "sizes.json", sp)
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
                print("[start] refused: " + "; ".join(problems))
                return exit_(2, "; ".join(problems))
        repo = _repo()
        if a.mode == "finalise":
            return exit_(finalise(out, js, a.source_commit, a.dry_run, Path(a.exp0179_dataset)))
        return exit_(run(out, js, a.workers, a.source_commit, a.dry_run, str(repo / S6), str(repo / S6_HEAD),
                         Path(a.exp0179_dataset)))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        traceback.print_exc()
        return exit_(1, traceback.format_exc()[-2000:])


if __name__ == "__main__":
    sys.exit(main())
