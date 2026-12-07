"""The stage-B teacher's read on V (rebuild ruling 53; ruling 41): `invest:utilg` (stage B's floored teacher, EXP-0162
attempt 2) on 3.2's frame, beside the pinned 3.2 read (`rb_teacher_read`, whose pre-registration stays untouched).

- **Frame:** EXP-0160's world-episodes, rules, slots and R (`rb_teacher_read.sample` / `jobs_for`): V at 12 and the
  shocked panel decide, 42 reported under `accept_slots`; R's members replayed with the capacity probe at 12; **at 42
  EXP-0160's member rows are read, by hash** (a deviation, `DEVIATIONS`). Every 12-producer job finishes before any
  42-producer job starts, so a stop can cut only reported cells.
- **Arms:** `invest:utilg` only, plus the present teacher (`rb_teacher`) replayed at 12, which must equal EXP-0160's
  rows (neutrality; it also fills the probe's later fields); at 42 its EXP-0160 rows are read, by hash. One twin of
  `invest:utilg` (no probe) per 12-producer cell (the probes change no play).
- **Read 1, against R:** 3.2's pinned reading (`rb_teacher_read.reading`) on the rows with `invest:utilg` in the deciding
  arm's place: its labels per 12-producer cell, the secondary rule, the licence and the reported cells.
- **Read 2, against the present teacher**, paired per world in each 12-producer cell: d = utilg − present units (a
  panel world = the mean of its 3 episodes), `ahead` / `level` / `behind` by 3 SE over worlds (`undefined` below 2
  worlds); working capacity at the end beside it (per world-episode utilg / present, the gate's order: each capped at 1,
  then the mean over a world's episodes, then over worlds; the plain mean of the uncapped ratios decides "not lower").
- **The death clause:** no death on any V world-episode, 12 or 42, that R's member or the present teacher survives.
- **Who labels DAgger** (`labeller`): the stage-B teacher when read 1 licenses it (`teacher_ahead` or
  `secondary_rule`), read 2 is not `behind` in either cell, its working capacity at the end is not lower than the present
  teacher's in either cell and the death clause holds; else the present teacher, the failing clauses named.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

from . import rb_teacher_read as tr

DRIVER = "tokenomics.eval.rb_stageb_read"
FORMAT = "rb-stageb-read-v1"
ARM = "invest:utilg"
PRESENT = tr.DECIDING  # "rb_teacher"
TWIN_B = "twin:" + ARM
FLOOR_SE = 3.0
LICENSED = ("teacher_ahead", "secondary_rule")
REPO = tr.REPO
EXP0160_ROWS = ("experiments/EXP-0160-rb-teacher-read/artifacts/read/rows.jsonl",
                "4b9ad40ecdbead7bf622f6b819c59b84ada194d11b7899aabfd0b7fa01016c49")
EXP0162_READ = "experiments/EXP-0162-rb-teacher-invest/artifacts/attempt-2/teacher/invest2/invest2.json"
PREREG = Path(__file__).resolve().parents[1] / "train" / "registry" / "rb_prereg_stageb_read_v1.json"
PREREG_SHA256 = "06360d8c50a94e06db97b965e3abfdab344ffa58aaa4e5fb2e46e1e08b059fe7"  # frozen for rebuild ruling 53 (the stage-B teacher's V read; both deviations, the director 2026-12-07)
TIMING_FIELDS = ("seconds", "solve", "measure")
# DIAGNOSTICS 61's prices (seconds per job, the class's largest measured wall x 1.5, or the proxy for an untimed class)
PRICES = {
    "12/V/invest:utilg": 34.05, "12/panel/invest:utilg": 34.05,  # EXP-0162 attempt 2: utilg 22.7 s max on 59 w-e
    "12/V/rb_teacher": 19.35, "12/panel/rb_teacher": 21.75,  # EXP-0160: 12.9 / 14.5 s max (16 / 12 w-e)
    "12/V/member": 7.35, "12/panel/member": 8.4,  # EXP-0160: 4.9 / 5.6 s max (64 / 48)
    # untimed at 42: EXP-0160's present-teacher class max (891.1 / 104.0 s) x the utilg / present cost ratio measured at
    # 12 (attempt 2: 22.7 / 12.7 = 1.787) x 1.5 (the superviser's sizing note, 2026-12-07)
    "42/V/invest:utilg": 2389.0, "42/panel/invest:utilg": 278.8,
}
PRICES["12/V/" + TWIN_B] = PRICES["12/V/invest:utilg"]
PRICES["12/panel/" + TWIN_B] = PRICES["12/panel/invest:utilg"]
DEVIATIONS = {
    "utilg_42_price": "DIAGNOSTICS 61 prices a class timed on fewer than three world-episodes at its largest timing x 30 "
                      "(an LP-planner arm at 42); invest:utilg was never played at 42, so x 30 of EXP-0160's present "
                      "teacher maxima gives about 47 vCPU-h, impossible inside stage 3. Priced instead at EXP-0160's "
                      "present-teacher class max per part x the utilg / present cost ratio measured at 12 (EXP-0162 "
                      "attempt 2: 22.7 / 12.7 = 1.787 on 59 world-episodes) x 1.5 (the superviser, 2026-12-07). 12 plays "
                      "first; a stop at 42 cuts only reported cells, resumed from the measured maxima (DIAGNOSTICS 61).",
    "members_42": "ruling 53 says R's members are replayed; at 42 EXP-0160's member rows are read by hash instead (the same "
                  "commit's deterministic code, 45 jobs saved; the superviser, 2026-12-07). Neither those rows nor "
                  "EXP-0160's present-teacher rows carry the 20-cycle projection (the capacity probe gained it after "
                  "EXP-0160), so at 42 the projection is reported for invest:utilg alone, without a ratio."}
SETUP_S = 145
STOP_FACTOR = 1.5
TYPES = {"ccx23": 4, "ccx33": 8}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# --- jobs and plays ---


def make_teacher_b(combo: str) -> Any:
    """Stage B's floored `util` arm (ruling 50) at the chosen combination, its own routing (no off-plan step)."""
    from .rb_teacher_grid import GAMMA
    from .rb_teacher_invest import InvestTeacher

    _, rule, h, w = combo.split("|")
    return InvestTeacher(invest="util", rule=rule, horizon=int(h), w_forecast=float(w), gamma=GAMMA, floor=True)


def jobs_for(s: Sequence[Mapping[str, Any]], horizon: int, combo: str) -> list[dict]:
    """3.2's jobs with the deciding arm: per world-episode `invest:utilg`, R's members, the present teacher at 12;
    one `invest:utilg` twin per 12-producer cell."""
    out = []
    for j in tr.jobs_for(s, horizon, combo, (PRESENT,)):
        key = f"{j['world']}|{j['episode']}"
        if j["kind"] == "teacher":
            out.append(j | {"job_id": f"{ARM}|{key}", "kind": "teacher_b", "arm": ARM})
            if int(j["size"]) == 12:
                out.append(j)
        elif j["kind"] == "twin":
            if int(j["size"]) == 12:
                out.append(j | {"job_id": f"{TWIN_B}|{key}", "kind": "twin_b", "arm": TWIN_B})
        elif int(j["size"]) == 12 or horizon != tr.HORIZON:  # at 42 EXP-0160's member rows (DEVIATIONS); a dry run
            out.append(j)  # off EXP-0160's horizon replays them
    return out


def class_of(job: Mapping[str, Any]) -> str:
    arm = "member" if job["kind"] == "member" else job["arm"]
    return f"{job['size']}/{job['part']}/{arm}"


def _play_teacher_b(job: Mapping[str, Any]) -> dict[str, Any]:
    """`rb_teacher_read._play_teacher` with stage B's teacher; the row adds restorations by source, orders wanted at a
    fraction and not placed, the plan's placements and the budget shares (`rb_teacher_grid._spend_probe`)."""
    from ..env.producer_turns import default_fund_policy
    from .gate_cli import pin_blas
    from .runner import run_episode

    pin_blas()
    from .rb_teacher_grid import CapacityProbe, _env_for, _spend_probe

    env = _env_for(job)
    teacher = make_teacher_b(job["combo"])
    probe, capacity = tr.Probe(), CapacityProbe()
    capacity.attach(env)
    spend, order = _spend_probe(probe.ordering(teacher.ordering))
    t0 = time.perf_counter()
    run_episode(env, probe.producing(teacher.producing), order, seed=int(job["episode"]), action_seed=None,
                fund_policy=default_fund_policy, accept_policy=teacher.accept)
    secs = time.perf_counter() - t0
    st = env.episode_stats
    u = st["consumer_fulfilled_units"]
    row = tr._row(job, st, float(sum(u.values()) if isinstance(u, dict) else u), secs, probe, capacity)
    solves = teacher.solves
    return row | {
        "declines": dict(teacher.declines), "beyond_k": int(getattr(env, "turn_beyond_k", 0) or 0),
        "solve_cycles": len(solves),
        "unsolved": [[int(x["cycle"]), str(x["status"])[:300]] for x in solves if x["status"] != "optimal"],
        "solve": {"total_s": round(sum(x["seconds"] for x in solves), 3),
                  "max_s": round(max((x["seconds"] for x in solves), default=0.0), 3)},
        "restore_sources": dict(teacher.restore_src), "wanted_not_placed": dict(teacher.wanted),
        "placed": dict(teacher.placed), "check_blocked": int(teacher.check_blocked),
        "spend": dict(spend) | {"investment_share": spend["investment"] / spend["budget"] if spend["budget"] else None}}


def _play_twin_b(job: Mapping[str, Any]) -> dict[str, Any]:
    """Stage B's teacher with no probe (`rb_teacher_read._play_twin`'s form)."""
    from ..env.producer_turns import default_fund_policy
    from .gate import row_from_stats, row_to_dict, with_order_counts
    from .gate_cli import pin_blas
    from .runner import run_episode

    pin_blas()
    from .rb_teacher_grid import _env_for

    env = _env_for(job)
    teacher = make_teacher_b(job["combo"])
    t0 = time.perf_counter()
    run_episode(env, teacher.producing, teacher.ordering, seed=int(job["episode"]), action_seed=None,
                fund_policy=default_fund_policy, accept_policy=teacher.accept)
    st = env.episode_stats
    u = st["consumer_fulfilled_units"]
    gr = row_to_dict(with_order_counts(row_from_stats(job["world"], job["size"], job["regime"], job["episode"],
                                                      ARM, tr.REPLICATE, st), st))
    return {k: job[k] for k in ("job_id", "kind", "arm", "part", "size", "world", "episode", "regime", "family")} | {
        "units": float(sum(u.values()) if isinstance(u, dict) else u), "dead": bool(st["dead"]),
        "demand_digest": st.get("demand_digest"), "shock_digest": st.get("shock_digest"), "gate_row": gr,
        "seconds": round(time.perf_counter() - t0, 3)}


def play(job: dict) -> dict[str, Any]:
    if job["kind"] == "teacher_b":
        return _play_teacher_b(job)
    if job["kind"] == "twin_b":
        return _play_twin_b(job)
    return tr.play(job)


# --- the readings ---


def exp0160_rows(root: Path = REPO) -> dict[str, Mapping[str, Any]]:
    """EXP-0160's present-teacher rows by world-episode."""
    out = {}
    for r in tr._read(root / EXP0160_ROWS[0]):
        if r["arm"] == PRESENT:
            out[f"{r['world']}|{r['episode']}"] = r
    return out


def exp0160_members_42(plan: Sequence[Mapping[str, Any]], root: Path = REPO) -> tuple[list[dict], list[dict]]:
    """EXP-0160's member rows (and their plan entries) for the 42-producer world-episodes this plan plays."""
    want = {f"{j['world']}|{j['episode']}" for j in plan if j["kind"] == "teacher_b" and int(j["size"]) == 42}
    rows = [r for r in tr._read(root / EXP0160_ROWS[0]) if r["arm"].startswith("ref:") and int(r["size"]) == 42
            and f"{r['world']}|{r['episode']}" in want]
    keys = ("job_id", "kind", "arm", "part", "size", "world", "episode", "regime", "family")
    return rows, [{k: r[k] for k in keys} for r in rows]


def _cap(r: Mapping[str, Any]) -> float | None:
    v = (r.get("capacity") or {}).get("cap_end")
    return None if v is None else float(v)


def _ratio(x: float | None, y: float | None) -> float | None:
    return None if x is None or y is None else (1.0 if y == 0 else x / y)


def _renamed(rows: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]]) -> tuple[list, list]:
    """Rows and plan with `invest:utilg` in the deciding arm's place (its twin in the twin's), the present teacher's
    replays left out: 3.2's pinned reading then reads the stage-B arm against R unchanged."""
    def ren(x: Mapping[str, Any]) -> dict[str, Any] | None:
        key = f"{x['world']}|{x['episode']}"
        if x["arm"] == ARM:
            return dict(x) | {"arm": PRESENT, "kind": "teacher", "job_id": f"{PRESENT}|{key}"}
        if x["arm"] == TWIN_B:
            return dict(x) | {"arm": tr.TWIN, "kind": "twin", "job_id": f"{tr.TWIN}|{key}"}
        if x["arm"] == PRESENT:
            return None
        return dict(x)

    return [y for y in map(ren, rows) if y is not None], [y for y in map(ren, plan) if y is not None]


def read_two(rows_b: Mapping[str, Mapping[str, Any]], present: Mapping[str, Mapping[str, Any]],
             plan: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Read 2 per 12-producer cell (module docstring)."""
    cells: dict[str, Any] = {}
    for cell in ("calm", "shocked"):
        keys = sorted({f"{j['world']}|{j['episode']}" for j in plan if int(j["size"]) == 12 and j["kind"] == "teacher_b"
                       and tr.cell_of(j["part"], j["regime"]) == cell})
        worlds: dict[str, dict[str, list[float]]] = {}
        for k in keys:
            b, p = rows_b.get(k), present.get(k)
            if b is None or p is None:
                continue
            w = worlds.setdefault(k.split("|")[0], {"d": [], "cap": [], "capped": []})
            w["d"].append(float(b["units"]) - float(p["units"]))
            c = _ratio(_cap(b), _cap(p))
            if c is not None:
                w["cap"].append(c)
                w["capped"].append(min(1.0, c))
        d = [fmean(v["d"]) for v in worlds.values()]
        cap = [fmean(v["cap"]) for v in worlds.values() if v["cap"]]
        capped = [fmean(v["capped"]) for v in worlds.values() if v["capped"]]
        n = len(d)
        m = fmean(d) if d else None
        se = stdev(d) / n ** 0.5 if n >= 2 else None
        label = ("undefined" if se is None else "ahead" if m > FLOOR_SE * se else "behind" if m < -FLOOR_SE * se
                 else "level")
        cap_plain = fmean(cap) if cap else None
        cells[cell] = {"worlds": n, "world_episodes": len(keys), "d": m, "se": se,
                       "floor": FLOOR_SE * se if se is not None else None, "label": label,
                       "worlds_ahead": sum(x > 0 for x in d),
                       "working_capacity": {"plain_mean": cap_plain,
                                            "gate_order": fmean(capped) if capped else None,
                                            "not_lower": cap_plain is not None and cap_plain >= 1.0}}
    return cells


def death_clause(rows: Sequence[Mapping[str, Any]], present: Mapping[str, Mapping[str, Any]],
                 plan: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Every V world-episode (12 and 42) where `invest:utilg` dies while R's member or the present teacher survives."""
    by: dict[str, dict[str, Mapping[str, Any]]] = {}
    for r in rows:
        by.setdefault(f"{r['world']}|{r['episode']}", {})[r["arm"]] = r
    killed = []
    for k in sorted({f"{j['world']}|{j['episode']}" for j in plan if j["kind"] == "teacher_b"}):
        arms = by.get(k, {})
        b = arms.get(ARM)
        if b is None or not b["dead"]:
            continue
        members = [dict(r, member=a[4:]) for a, r in arms.items() if a.startswith("ref:")]
        rm = tr.r_member(members) if members else None
        p = arms.get(PRESENT) or present.get(k)
        if (rm is not None and not rm["dead"]) or (p is not None and not p["dead"]):
            killed.append(k)
    return {"killed": killed, "holds": not killed}


def labeller(read1: Mapping[str, Any], read2: Mapping[str, Any], death: Mapping[str, Any]) -> dict[str, Any]:
    clauses = {"read 1 licenses (teacher_ahead or secondary_rule)": read1.get("licence") in LICENSED,
               **{f"read 2 {c}: not behind": read2[c]["label"] != "behind" for c in read2},
               **{f"read 2 {c}: working capacity not lower": read2[c]["working_capacity"]["not_lower"] for c in read2},
               "death clause": death["holds"]}
    ok = all(clauses.values())
    return {"labeller": "stage_b" if ok else "present", "clauses": clauses,
            "failing": [k for k, v in clauses.items() if not v]}


def _sum(rows: Sequence[Mapping[str, Any]], field: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for r in rows:
        for k, v in (r.get(field) or {}).items():
            if isinstance(v, (int, float)):
                out[k] = out.get(k, 0) + v
    return out


def reported_b(rows: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]],
               read1: Mapping[str, Any], present: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Ruling 53's reported list beyond read 1's own: per cell, units against R at >= 1.05 / >= 1.10 per world,
    working capacity against R's member and against the present teacher (its replay at 12, EXP-0160's rows at 42) in
    the gate's order, the projection 20 cycles past the end against R's member (at 12) and absolute beside the arm's own
    working capacity at the end,
    restorations by source, orders wanted at a fraction and not placed, the investment share of the budget."""
    by: dict[str, dict[str, Mapping[str, Any]]] = {}
    for r in rows:
        by.setdefault(f"{r['world']}|{r['episode']}", {})[r["arm"]] = r
    out: dict[str, Any] = {}
    for size in (12, 42):
        for cell in tr.CELLS:
            keys = sorted({f"{j['world']}|{j['episode']}" for j in plan if j["kind"] == "teacher_b"
                           and int(j["size"]) == size and tr.cell_of(j["part"], j["regime"]) == cell})
            if not keys:
                continue
            per_w: dict[str, dict[str, list[float]]] = {}
            b_rows = []
            for k in keys:
                arms = by.get(k, {})
                b = arms.get(ARM)
                members = [dict(r, member=a[4:]) for a, r in arms.items() if a.startswith("ref:")]
                if b is None or not members:
                    continue
                b_rows.append(b)
                rm = tr.r_member(members)
                w = per_w.setdefault(k.split("|")[0], {"u": [], "cap": [], "proj": [], "capp": [], "capp_raw": []})
                p = (present or {}).get(k)
                cp = _ratio(_cap(b), _cap(p)) if p is not None else None  # against the present teacher's cap_end
                if cp is not None:
                    w["capp"].append(min(1.0, cp))
                    w["capp_raw"].append(cp)
                w["u"].append(_ratio(float(b["units"]), float(rm["units"])) or 0.0)
                c = _ratio(_cap(b), _cap(rm))
                if c is not None:
                    w["cap"].append(min(1.0, c))
                pj = _ratio((b.get("capacity") or {}).get("cap_projected_20"),
                            (rm.get("capacity") or {}).get("cap_projected_20"))
                if pj is not None:
                    w["proj"].append(pj)
            units = [fmean(v["u"]) for v in per_w.values()]
            caps = [fmean(v["cap"]) for v in per_w.values() if v["cap"]]
            projs = [fmean(v["proj"]) for v in per_w.values() if v["proj"]]
            capp = [fmean(v["capp"]) for v in per_w.values() if v["capp"]]
            capp_raw = [fmean(v["capp_raw"]) for v in per_w.values() if v["capp_raw"]]
            own = [float((r.get("capacity") or {})["cap_projected_20"]) for r in b_rows
                   if (r.get("capacity") or {}).get("cap_projected_20") is not None]
            spend = _sum(b_rows, "spend")
            out[f"{size}/{cell}"] = {
                "worlds": len(units), "units_over_R_per_world": units,
                "worlds_at_1_05": sum(u >= 1.05 for u in units), "worlds_at_1_10": sum(u >= 1.10 for u in units),
                "working_capacity_over_R_gate_order": fmean(caps) if caps else None,
                "projected_20_over_R": fmean(projs) if projs else None,
                "projected_20_utilg_mean": fmean(own) if own else None,  # absolute (no ratio at 42: DEVIATIONS)
                "cap_end_utilg_mean": fmean([_cap(r) for r in b_rows if _cap(r) is not None]) if b_rows else None,
                "working_capacity_over_present": {"gate_order": fmean(capp) if capp else None,
                                                  "plain_mean": fmean(capp_raw) if capp_raw else None},
                "restore_sources": _sum(b_rows, "restore_sources"),
                "wanted_not_placed": _sum(b_rows, "wanted_not_placed"), "placed": _sum(b_rows, "placed"),
                "investment_share": spend["investment"] / spend["budget"] if spend.get("budget") else None,
                "deaths": sum(bool(r["dead"]) for r in b_rows)}
    return out


def reading(rows: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]], horizon: int,
            root: Path = REPO) -> dict[str, Any]:
    """Validity, read 1 (3.2's pinned reading on the renamed rows), read 2, the death clause, the labeller rule and the
    reported list, from the rows alone (a recompute rebuilds it)."""
    planned = {j["job_id"] for j in plan}
    seen = {r["job_id"]: r for r in rows if r["job_id"] in planned}
    invalid: list[str] = []
    if _sha(root / EXP0160_ROWS[0]) != EXP0160_ROWS[1]:
        invalid.append("EXP-0160's rows are not the pinned ones")
    present_rec = exp0160_rows(root)
    neutral = {"rows": 0, "differences": []}
    for r in seen.values():  # the present teacher's replay at 12 equals EXP-0160's row (its probe's later fields aside)
        if r["arm"] != PRESENT:
            continue
        key = f"{r['world']}|{r['episode']}"
        e = present_rec.get(key)
        neutral["rows"] += 1
        if e is None:
            neutral["differences"].append(f"{key}: no EXP-0160 row")
            continue
        a = {k: v for k, v in r.items() if k not in TIMING_FIELDS}
        b = {k: v for k, v in e.items() if k not in TIMING_FIELDS}
        a["capacity"] = {k: v for k, v in (a.get("capacity") or {}).items() if k in (b.get("capacity") or {})}
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        if diff:
            neutral["differences"].append(f"{key}: {diff}")
    for r in seen.values():
        if r["arm"] == ARM and int((r.get("capacity") or {}).get("upgrades_past_sustainable_max") or 0) > 0:
            invalid.append(f"{r['world']}|{r['episode']}: an upgrade completed past the sustainable max")
    if horizon == tr.HORIZON:
        invalid += neutral["differences"]
    m42_rows, m42_plan = exp0160_members_42(plan, root) if horizon == tr.HORIZON else ([], [])
    if {f"{j['world']}|{j['episode']}" for j in plan if j["kind"] == "teacher_b" and int(j["size"]) == 42} - \
            {f"{r['world']}|{r['episode']}" for r in m42_rows}:
        if horizon == tr.HORIZON:
            invalid.append("a 42-producer world-episode has no EXP-0160 member rows")
    seen |= {r["job_id"]: r for r in m42_rows}
    plan = list(plan) + m42_plan
    rr, rp = _renamed(list(seen.values()), plan)
    ceiling, gb = tr.reading_inputs(rp, root)
    read1 = tr.reading(rr, rp, ceiling, gb, horizon)
    invalid += [f"read 1: {x}" for x in read1.get("invalid", [])]
    doc: dict[str, Any] = {"format": FORMAT, "status": "invalid" if invalid else "valid", "invalid": invalid,
                           "neutrality_present": neutral | {"checked": horizon == tr.HORIZON}}
    if invalid:
        return doc
    rows_b = {f"{r['world']}|{r['episode']}": r for r in seen.values() if r["arm"] == ARM}
    present = {f"{r['world']}|{r['episode']}": r for r in seen.values() if r["arm"] == PRESENT}
    present_all = dict(present_rec) | present  # at 42 EXP-0160's recorded rows
    read2 = read_two(rows_b, present, plan)
    death = death_clause(list(seen.values()), present_all, plan)
    lab = labeller(read1, read2, death)
    return doc | {"read1_against_R": {k: read1[k] for k in ("reading", "licence", "secondary_rule", "cells", "deciding",
                                                             "twin", "neutrality") if k in read1},
                  "read1_reported": read1.get("reported"), "read2_against_present": read2, "death_clause": death,
                  "who_labels_dagger": lab, "reported": reported_b(list(seen.values()), plan, read1, present_all),
                  "note": "read 1 is 3.2's pinned reading (rb_teacher_read.reading) with invest:utilg in the deciding "
                          "arm's place; its arm name `rb_teacher` there means invest:utilg"}


# --- size, pre-registration, run ---


def size_plan(js: Sequence[Mapping[str, Any]], billed: float, type_: str = "ccx23") -> dict[str, Any]:
    """DIAGNOSTICS 61: CPU-s = sum of the class prices; work per phase (12, then 42) = max(its CPU-s / workers, its
    longest job); wall = the phases' work + setup; billed = wall x vCPU; the job's stop = 1.5 x the work."""
    missing = sorted({class_of(j) for j in js} - set(PRICES))
    if missing:
        return {"run": False, "reason": f"no price for {missing}"}
    w = TYPES[type_]
    cpu = sum(PRICES[class_of(j)] for j in js)
    longest = max(PRICES[class_of(j)] for j in js)
    # two phases (12, then 42): each phase's work = max(its CPU-s / workers, its longest job)
    work = sum(max(sum(PRICES[class_of(j)] for j in js if int(j["size"]) == z) / w,
                   max(PRICES[class_of(j)] for j in js if int(j["size"]) == z))
               for z in sorted({int(j["size"]) for j in js}))
    counts: dict[str, int] = {}
    for j in js:
        counts[class_of(j)] = counts.get(class_of(j), 0) + 1
    est = (work + SETUP_S) * w / 3600
    return {"run": True, "reason": None, "type": type_, "workers": w, "counts": counts, "cpu_s": round(cpu, 1),
            "phases": "12 then 42",
            "longest_s": longest, "work_s": round(work, 1), "estimate_vcpu_h": round(est, 3),
            "stop_s": int(STOP_FACTOR * work), "billed_before": billed,
            "to_director": est > 5.0}


def code_fingerprints() -> dict[str, str]:
    from . import rb_teacher_invest

    return {"stage_b_teacher": _sha(Path(rb_teacher_invest.__file__)),
            "read_32": tr.code_fingerprints()["readings"], "jobs_32": tr.code_fingerprints()["jobs"],
            "this": tr._src([make_teacher_b, jobs_for, class_of, _play_teacher_b, _play_twin_b, play, exp0160_rows,
                             exp0160_members_42, _run_pool,
                             _renamed, read_two, death_clause, labeller, reported_b, reading, size_plan])}


def document(root: Path = REPO) -> dict[str, Any]:
    s = tr.sample(root)
    lst = tr.sample_list(s)
    return {"format": "rb-prereg-stageb-read-v1", "driver": DRIVER, "ruling": "rebuild ruling 53 (ruling 41)",
            "arm": ARM, "teacher": "rb_teacher_invest.InvestTeacher(invest='util', floor=True) at the 3.2 combination",
            "combination": tr.combination(root), "horizon": tr.HORIZON,
            "sample": {"world_episodes": lst, "sha256": hashlib.sha256(json.dumps(lst).encode()).hexdigest()},
            "inputs": {"exp0160_rows": {"path": EXP0160_ROWS[0], "sha256": _sha(root / EXP0160_ROWS[0])},
                       "exp0162_attempt2_read": {"path": EXP0162_READ, "sha256": _sha(root / EXP0162_READ)},
                       "rb_prereg_teacher_v1": tr.PREREG_SHA256},
            "present_teacher": "replayed at 12 (must equal EXP-0160's rows, timing fields and the capacity probe's "
                               "later keys aside); at 42 EXP-0160's rows", "twins": "one invest:utilg twin per "
                               "12-producer cell (3.2's twin rule; none at 42)",
            "read1": "3.2's pinned reading on the rows with invest:utilg in the deciding arm's place",
            "read2": {"floor_se": FLOOR_SE, "unit": "world (a panel world = the mean of its 3 episodes)",
                      "labels": "ahead d > 3 SE / behind d < -3 SE / level / undefined below 2 worlds",
                      "working_capacity": "per world-episode utilg / present cap_end; not lower = the plain mean over "
                                          "worlds of the per-world mean >= 1; the gate's order (each capped first) beside"},
            "death_clause": "no death on any V world-episode, 12 or 42, that R's member or the present teacher survives",
            "labeller": "stage_b when read 1 licenses (teacher_ahead or secondary_rule), read 2 is not behind in either "
                        "12-producer cell, working capacity not lower in either, and the death clause holds; else present",
            "prices": PRICES, "setup_s": SETUP_S, "stop_factor": STOP_FACTOR, "deviations": DEVIATIONS,
            "order": "every 12-producer job finishes before any 42-producer job starts",
            "members": "R's members replayed with the capacity probe at 12; at 42 EXP-0160's member rows by hash",
            "size_rule": "DIAGNOSTICS 61 (classes priced from their largest timing x 1.5; untimed utilg at 42 by the "
                         "present teacher's class max x the utilg / present cost ratio at 12 x 1.5)",
            "x86": True, "code_fingerprints": code_fingerprints()}


def prereg_problems(root: Path = REPO) -> list[str]:
    if not PREREG_SHA256:
        return [f"{PREREG.name} is not pinned (PREREG_SHA256 empty)"]
    if not PREREG.exists():
        return [f"{PREREG.name} is missing"]
    raw = PREREG.read_bytes()
    out = [] if hashlib.sha256(raw).hexdigest() == PREREG_SHA256 else [f"{PREREG.name}: not the pinned sha256"]
    doc, want = json.loads(raw), document(root)
    return out + [f"{PREREG.name}: {k} differs from the code" for k in sorted(set(doc) | set(want))
                  if doc.get(k) != want.get(k)]


def freeze() -> str:
    text = json.dumps(document(), indent=1, sort_keys=True) + "\n"
    PREREG.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def _run_pool(js: Sequence[dict], workers: int, rows_path: Path) -> None:
    from concurrent.futures import as_completed

    done = {r["job_id"] for r in tr._read(rows_path)}
    for size in sorted({int(j["size"]) for j in js}):  # every 12-producer job finishes before any 42 job starts
        todo = [j for j in js if j["job_id"] not in done and int(j["size"]) == size]
        if workers <= 1:
            for j in todo:
                tr._append_row(rows_path, play(j))
            continue
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            for f in as_completed([ex.submit(play, j) for j in todo]):
                tr._append_row(rows_path, f.result())


def run(out: Path, js: Sequence[dict], workers: int, horizon: int, dry_run: bool, pins: Mapping[str, Any]) -> int:
    out.mkdir(parents=True, exist_ok=True)
    pins = json.loads(json.dumps(dict(pins)))
    plan = tr.plan_doc(js)
    rj = out / "run.json"
    if rj.exists():
        old = json.loads(rj.read_text())
        if old.get("pins") != pins or old.get("plan") != plan:
            raise ValueError(f"{out} holds a run with other pins; refusing to resume")
    else:
        tmp = rj.with_name("run.json.tmp")
        tmp.write_text(json.dumps({"format": FORMAT, "pins": pins, "plan": plan}, indent=1, sort_keys=True) + "\n")
        tmp.replace(rj)
    rows_path = out / "rows.jsonl"
    _run_pool(js, workers, rows_path)
    rd = reading(tr._read(rows_path), plan, horizon) | ({"note_dry": "dry run: not a reading"} if dry_run else {})
    (out / "reading.json").write_text(json.dumps(rd, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: rd.get(k) for k in ("status", "invalid", "who_labels_dagger")})[:3000])
    return 0 if rd["status"] == "valid" else 2


def recompute(out: Path) -> int:
    rj = json.loads((out / "run.json").read_text())
    problems = [f"{n}: sha256 differs" for n, (p, h) in rj["pins"]["inputs"].items() if _sha(REPO / p) != h]
    old = json.loads((out / "reading.json").read_text())
    new = reading(tr._read(out / "rows.jsonl"), rj["plan"], rj["pins"]["horizon"]) | (
        {"note_dry": old["note_dry"]} if "note_dry" in old else {})
    same = json.dumps(new, sort_keys=True) == json.dumps(old, sort_keys=True)
    print("MATCH" if same and not problems else f"MISMATCH {problems[:3] if problems else 'reading differs'}")
    return 0 if same and not problems else 2


def _exit(out: Path | None, mode: str, code: int, error: str = "") -> None:
    if out is None:
        return
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{mode}.exit.tmp"
    tmp.write_text(json.dumps({"format": FORMAT + "-exit", "exit_code": code, "error": error, "host": platform.node(),
                               "time": datetime.now(timezone.utc).isoformat()}) + "\n")
    tmp.replace(out / f"{mode}.exit")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("size", "run", "recompute", "freeze"), required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=1, help="dry run: processes (a real run: sizes.json's)")
    ap.add_argument("--source-commit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worlds", help="dry run: first n worlds per size or part, e.g. 12:2")
    ap.add_argument("--episodes", type=int, help="dry run: the first n episodes of each world")
    ap.add_argument("--horizon", type=int, default=tr.HORIZON)
    ap.add_argument("--billed-vcpu-h", type=float, default=0.0)
    ap.add_argument("--type", default="ccx23", choices=tuple(TYPES))
    ap.add_argument("--sizes", help="run: the sizes.json of --mode size (a real run)")
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    out = Path(a.out_dir) if a.out_dir else None
    try:
        if out is None:
            raise ValueError("--out-dir is required")
        out.mkdir(parents=True, exist_ok=True)
        stale = out / f"{a.mode}.exit"
        if stale.exists():
            stale.unlink()
        if a.mode == "recompute":
            code = recompute(out)
            _exit(out, a.mode, code)
            return code
        filters = {"worlds": a.worlds, "episodes": a.episodes, "horizon": a.horizon}
        if not a.dry_run:
            problems = prereg_problems() + tr.prereg_problems() + tr.input_problems()
            if a.worlds or a.episodes or a.horizon != tr.HORIZON:
                problems.append("a filter needs --dry-run")
            if a.mode == "run" and (not a.source_commit or len(a.source_commit) != 40):
                problems.append("a real run needs a 40-hex --source-commit")
            if platform.machine() not in ("x86_64", "AMD64"):
                problems.append(f"a real run needs an x86 host, got {platform.machine()}")
            if problems:
                raise ValueError("; ".join(problems))
        combo = tr.combination()
        s = tr.select(tr.sample(), tr._parse_worlds(a.worlds), a.episodes)
        if not s:
            raise ValueError("the filters leave no world-episode")
        js = jobs_for(s, a.horizon, combo)
        if a.mode == "size":
            plan = size_plan(js, a.billed_vcpu_h, a.type) | {"prereg_sha256": PREREG_SHA256, "dry_run": a.dry_run}
            (out / "sizes.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
            print(json.dumps(plan))
            code = 0 if plan["run"] else 3
            _exit(out, a.mode, code, plan["reason"] or "")
            return code
        workers = a.workers
        pins: dict[str, Any] = {"prereg_sha256": PREREG_SHA256, "source_commit": a.source_commit, "dry_run": a.dry_run,
                                "horizon": a.horizon, "filters": filters, "combo": combo, "host_arch": platform.machine(),
                                "inputs": {"exp0160_rows": [EXP0160_ROWS[0], _sha(REPO / EXP0160_ROWS[0])]}}
        if not a.dry_run:
            if not a.sizes:
                raise ValueError("a real run needs --sizes")
            sz = json.loads(Path(a.sizes).read_text())
            again = size_plan(js, sz["billed_before"], sz["type"]) | {"prereg_sha256": PREREG_SHA256, "dry_run": False}
            if sz != again:
                raise ValueError(f"{a.sizes}: not this pre-registration's size, or the rule does not reproduce it")
            if (os.cpu_count() or 0) < sz["workers"]:
                raise ValueError(f"sizes.json chose {sz['type']}; this host has {os.cpu_count()} vCPU")
            workers = int(sz["workers"])
            pins |= {"sizes_sha256": _sha(Path(a.sizes))}
        code = run(out, js, workers, a.horizon, a.dry_run, pins)
        _exit(out, a.mode, code, "" if code == 0 else "reading invalid")
        return code
    except ValueError as exc:
        print(f"[rb_stageb_read] refused: {exc}", file=sys.stderr)
        _exit(out, a.mode, 2, str(exc))
        return 2
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        _exit(out, a.mode, 1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
