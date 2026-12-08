"""The fund signal read (rebuild ruling 56; EXP-0165): `spend_receipts` against `spend_cutoff` (ADR-0066 / ADR-0068),
on the training worlds T at 12 (83 world-episodes; T-hard its own reported cell), for R's four members, the present
teacher and the stage-B teacher (`invest:utilg`), each under both signals; everything else as EXP-0162 attempt 2
(`headroom`, the same seeds and draw keys). No V, no panel, no gate world: the world rule is the user's, read here on
T first (rebuild ruling 22(b)).

- **Validity:** every `spend_cutoff` play equals its recorded row (EXP-0159 attempt 4's grid for the members and the
  present teacher, EXP-0162 attempt 2 for `invest:utilg`) on units, deaths, r_end and held stock; else invalid.
- **Reading, per stack and cell** (family x regime, and T-hard): receipts - cutoff in units, paired per world (a world
  = its episode), `gains` / `level` / `loses` by 3 SE over worlds; beside it, each as receipts over cutoff: deaths (a
  death under receipts where the cutoff play survives is named), working capacity at the end, the full-order share,
  the worst-served consumer's fill. R = the best member under each signal per world-episode.
- **Fund tables, per stack and signal:** budget share by tier (raw / intermediate / final) and quarter, the unspent
  share of the fund by tier, input units and investment asks granted nothing, the raw tier's cut-off, and the count of
  world-episodes whose intermediates end (the last quarter) under 5% of the fund.
- **Reported:** the stage-B teacher against the present teacher under each signal on T-hard; three 42-producer T worlds
  (the slot timing play's) with R's members (`k5_rf5x_nocap` x makeable_split / MWWk) and both teachers under
  `accept_slots`. Cut order on cost: the stage-B teacher at 42, then the whole 42 part; 12 is never cut.
- `spend_receipts` exactly as ADR-0066 defines it (`domain/budget_first.py`: floor 0.10, average 0.5); nothing tuned.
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
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

DRIVER = "tokenomics.eval.rb_fund_signal_read"
FORMAT = "rb-fund-signal-read-v1"
REPO = Path(__file__).resolve().parents[3]
HORIZON = 100
MECHS = ("spend_cutoff", "spend_receipts")
PRESENT = "forecast|mean|5|0.5"
STAGE_B = "invest:utilg|mean|5|0.5"
MEMBERS_12 = ("ref:makeable_split", "ref:mww_keyed", "ref:nocap:makeable_split", "ref:nocap:mww_keyed")
MEMBERS_42 = ("ref:nocap:makeable_split", "ref:nocap:mww_keyed")
SLOTS_42 = (1024, 128, 96)
FLOOR_SE = 3.0
STARVED = 0.05  # an intermediates' last-quarter fund share under this counts the world-episode
ATT4 = REPO / "experiments/EXP-0159-rb-teacher-grid/artifacts/attempt-4/teacher"
REFS = {"grid": ("experiments/EXP-0159-rb-teacher-grid/artifacts/attempt-4/teacher/grid/rows.jsonl", ""),
        "invest2": ("experiments/EXP-0162-rb-teacher-invest/artifacts/attempt-2/teacher/invest2/rows.jsonl", "")}
NEUTRAL_FIELDS = ("units", "dead", "r_end", "held")
PREREG = Path(__file__).resolve().parents[1] / "train" / "registry" / "rb_prereg_fund_signal_v1.json"
PREREG_SHA256 = "4a32171b98143a82d33492265aa4679ecf788943b87dcc40e2f1a21bc2d20443"  # frozen for rebuild ruling 56 (the fund signal read, EXP-0165)
SETUP_S = 145
STOP_FACTOR = 1.5
ALLOWANCE = 7.4  # the reserve (ruling 56); the guard 1.5 x the estimate within it
TYPES = {"ccx23": 4, "ccx33": 8}
CUT_ORDER = ("42:stage_b", "42:all")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stack_of(arm: str) -> str:
    return "stage_b" if arm.startswith("invest:") else "present" if arm == PRESENT else "member"


# --- the jobs ---


def worlds_12() -> list[Any]:
    from . import rb_teacher_grid as gr

    return [e for e in gr.t_worlds(12, None) + gr.extension_worlds(ATT4) if "-12-" in str(e.id)]


def worlds_42() -> list[Any]:
    """The slot timing play's 42-producer worlds: the first calm T world of each family (`accept_slots_timing.jobs`)."""
    from . import rb_teacher_grid as gr

    seen: dict[str, Any] = {}
    for e in gr.t_worlds(42, None):
        if e.regime == "calm":
            seen.setdefault(e.family, e)
    return list(seen.values())


def t_hard() -> set[str]:
    return set(json.loads((ATT4 / "grid" / "choice.json").read_text())["kept_worlds"])


def jobs(horizon: int = HORIZON, n12: int | None = None, n42: int | None = None) -> list[dict]:
    from . import rb_teacher_grid as gr

    out = []
    w12 = worlds_12()[:n12] if n12 is not None else worlds_12()
    w42 = worlds_42()[:n42] if n42 is not None else worlds_42()
    for size, es, members in ((12, w12, MEMBERS_12), (42, w42, MEMBERS_42)):
        for e in es:
            for arm in (*members, PRESENT, STAGE_B):
                combo = None if arm.startswith("ref:") else arm
                base = gr._job(e, horizon, arm, combo, gr.HEADROOM) | {"size": size, "regime": e.regime}
                if size == 42 and combo is not None:
                    base |= {"slots": list(SLOTS_42)}
                for mech in MECHS:
                    out.append(base | {"mechanism": mech, "stack": stack_of(arm),
                                       "job_id": f"{mech}|{arm}|{e.id}|{base['episode']}"})
    return out


def class_of(job: Mapping[str, Any]) -> str:
    return f"{job['size']}/{job['stack']}"


# --- the play: the grid's `play` on an env under the job's fund signal, with the fund probe ---


class FundProbe:
    """Read-only: wraps the system's budget-first fund step (`start_ordering`, bound per instance) and records, per
    cycle and producer, the budget, the asks' grants by kind (input units and investment asks granted nothing) and the
    held cut-off price; summarised by tier and quarter (`cells`)."""

    def __init__(self) -> None:
        self.cyc: list[dict[str, Any]] = []

    def attach_system(self, sysm: Any) -> None:
        from .fund_trace import producer_roles
        from .rb_teacher import _buyer

        roles = producer_roles(sysm)
        orig = sysm.start_ordering

        def start_ordering() -> Any:
            out = orig()
            c = int(sysm.cycle_counter)
            b = sysm.producer_budgets()
            per: dict[Any, dict[str, int]] = {}
            for oid, tok in (sysm.last_budget_grants or {}).items():
                od = sysm.orders.get(oid)
                if od is None:
                    continue
                r = per.setdefault(_buyer(od), {"granted": 0, "in_units": 0, "in_zero": 0, "inv": 0, "inv_zero": 0})
                r["granted"] += int(tok)
                if od.kind() == "replenishment":
                    r["in_units"] += od.quantity
                    r["in_zero"] += od.quantity if tok == 0 else 0
                else:
                    r["inv"] += 1
                    r["inv_zero"] += tok == 0
            for pid, p in sysm.producing_agents.items():
                self.cyc.append({"c": c, "role": roles.get(pid), "budget": int(b.get(pid, 0)),
                                 "cutoff": float(p.cut_off_price),
                                 **per.get(pid, {"granted": 0, "in_units": 0, "in_zero": 0, "inv": 0, "inv_zero": 0})})
            return out

        sysm.start_ordering = start_ordering

    def cells(self, horizon: int) -> dict[str, Any]:
        import math

        q_len = max(1, horizon // 4)
        quarters = []
        for q in range(4):
            rs = [r for r in self.cyc if q * q_len < r["c"] <= (q + 1) * q_len]
            tot = sum(r["budget"] for r in rs) or 1
            row: dict[str, Any] = {}
            for role in ("raw", "intermediate", "final"):
                row[role] = round(sum(r["budget"] for r in rs if r["role"] == role) / tot, 4)
            cut = [r["cutoff"] for r in rs if r["role"] == "raw" and not math.isnan(r["cutoff"])]
            row["raw_cutoff"] = round(fmean(cut), 4) if cut else None
            quarters.append(row)
        tb = sum(r["budget"] for r in self.cyc) or 1
        return {"quarters": quarters,
                "unspent": {role: round(sum(r["budget"] - r["granted"] for r in self.cyc if r["role"] == role) / tb, 4)
                            for role in ("raw", "intermediate", "final")},
                "input_units": sum(r["in_units"] for r in self.cyc),
                "input_units_unfunded": sum(r["in_zero"] for r in self.cyc),
                "investment_asks": sum(r["inv"] for r in self.cyc),
                "investment_asks_unfunded": sum(r["inv_zero"] for r in self.cyc),
                "intermediates_last_quarter": quarters[-1]["intermediate"]}


class _Mech:
    """A world entry under the job's fund signal (and the grid's replenishment bound and slots)."""

    def __init__(self, entry: Any, mech: str, bound: str | None, slots: Any) -> None:
        self._e, self._mech, self._bound, self._slots = entry, mech, bound, slots

    def config(self) -> Any:
        from dataclasses import replace

        cfg = self._e.config()
        cfg = replace(cfg, replenish_bound=self._bound) if self._bound else cfg
        cfg = replace(cfg, accept_slots=tuple(self._slots)) if self._slots else cfg
        return replace(cfg, fund_mechanism=self._mech)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._e, name)


def play(job: dict) -> dict[str, Any]:
    """`rb_teacher_grid.play` on an env under the job's fund signal, the fund probe attached at reset; the row adds the
    gate's full-order share and worst fill and the fund cells."""
    from ..train import rb_imitation as ri
    from . import rb_teacher_grid as gr
    from .gate_cli import pin_blas

    pin_blas()
    probe, box = FundProbe(), {}

    def env_for(j: Mapping[str, Any]) -> Any:
        env = ri.make_env(_Mech(ri._entry(j), j["mechanism"], j.get("bound"), j.get("slots")), j["episode"],
                          j["replicate"], j["horizon"])
        orig = env.reset

        def reset(*a: Any, **k: Any) -> Any:
            out = orig(*a, **k)
            assert env.system.fund_mechanism == j["mechanism"]
            probe.attach_system(env.system)
            return out

        env.reset = reset
        box["env"] = env
        return env

    saved = gr._env_for
    gr._env_for = env_for
    try:
        row = gr.play(job)
    finally:
        gr._env_for = saved
    st = box["env"].episode_stats
    placed, full = st.get("consumer_orders_placed"), st.get("consumer_orders_full")
    fills = [float(v) for v in (st.get("consumer_fill_rate") or {}).values() if v is not None]
    return row | {"mechanism": job["mechanism"], "stack": job["stack"], "t_hard": job["world"] in t_hard(),
                  "full_share": (full / placed) if placed else None, "worst_fill": min(fills) if fills else None,
                  "fund": probe.cells(int(job["horizon"]))}


# --- the reading ---


def references() -> dict[tuple[str, str, str], Mapping[str, Any]]:
    """(arm, world, episode) -> the recorded `spend_cutoff` row (attempt 4's grid for the members and the present
    teacher, attempt 2 for `invest:utilg`)."""
    out = {}
    for name, (path, _sha) in REFS.items():
        for line in (REPO / path).read_text().splitlines():
            r = json.loads(line)
            if name == "invest2" and not r["arm"].startswith("invest:utilg"):
                continue
            out[(r["arm"], r["world"], str(r["episode"]))] = r
    return out


def _cap(r: Mapping[str, Any]) -> float | None:
    v = (r.get("reported") or {}).get("cap_end")
    return None if v is None else float(v)


def _ratio(a: Sequence[float], b: Sequence[float]) -> float | None:
    sa, sb = sum(a), sum(b)
    return None if not a or sb == 0 else sa / sb


def _r_of(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """R: the best member (largest units, ties to the smallest arm)."""
    top = max(float(r["units"]) for r in rows)
    return min((r for r in rows if float(r["units"]) == top), key=lambda r: r["arm"])


def paired_signal(cut: Mapping[str, Mapping[str, Any]], rec: Mapping[str, Mapping[str, Any]],
                  keys: Sequence[str]) -> dict[str, Any]:
    """receipts - cutoff per world (a world = its episode here), 3 SE over worlds; beside it the ratios."""
    ks = [k for k in keys if k in cut and k in rec]
    d = [float(rec[k]["units"]) - float(cut[k]["units"]) for k in ks]
    if len(d) < 2:
        m, se, lab = (fmean(d) if d else None), None, "undefined"
    else:
        m, se = fmean(d), stdev(d) / len(d) ** 0.5
        lab = "gains" if m > FLOOR_SE * se else "loses" if m < -FLOOR_SE * se else "level"
    newly_dead = [k for k in ks if rec[k]["dead"] and not cut[k]["dead"]]

    def ratio(f: Any) -> float | None:
        pairs = [(f(rec[k]), f(cut[k])) for k in ks]
        pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
        return _ratio([a for a, _ in pairs], [b for _, b in pairs])

    return {"world_episodes": len(ks), "d": m, "se": se, "label": lab,
            "deaths": {"receipts": sum(bool(rec[k]["dead"]) for k in ks), "cutoff": sum(bool(cut[k]["dead"]) for k in ks),
                       "dead_under_receipts_only": newly_dead},
            "ratio_receipts_over_cutoff": {"units": ratio(lambda r: float(r["units"])), "cap_end": ratio(_cap),
                                           "full_share": ratio(lambda r: r.get("full_share")),
                                           "worst_fill": ratio(lambda r: r.get("worst_fill"))}}


def fund_table(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    qs = [[r["fund"]["quarters"][q] for r in rows] for q in range(4)]
    return {"world_episodes": len(rows),
            "budget_share_by_quarter": [{t: round(fmean(x[t] for x in q), 4) for t in ("raw", "intermediate", "final")}
                                        for q in qs],
            "raw_cutoff_by_quarter": [round(fmean(x["raw_cutoff"] for x in q if x["raw_cutoff"] is not None), 4)
                                      if any(x["raw_cutoff"] is not None for x in q) else None for q in qs],
            "unspent_by_tier": {t: round(fmean(r["fund"]["unspent"][t] for r in rows), 4)
                                for t in ("raw", "intermediate", "final")},
            "input_units": sum(r["fund"]["input_units"] for r in rows),
            "input_units_unfunded": sum(r["fund"]["input_units_unfunded"] for r in rows),
            "investment_asks": sum(r["fund"]["investment_asks"] for r in rows),
            "investment_asks_unfunded": sum(r["fund"]["investment_asks_unfunded"] for r in rows),
            "intermediates_starved": sum(r["fund"]["intermediates_last_quarter"] < STARVED for r in rows)}


def reading(rows: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]],
            check_neutral: bool = True) -> dict[str, Any]:
    planned = {j["job_id"]: j for j in plan}
    seen: dict[str, Mapping[str, Any]] = {}
    invalid: list[str] = []
    for r in rows:
        if r["job_id"] in planned:
            if r["job_id"] in seen:
                invalid.append(f"doubled row {r['job_id']}")
            seen[r["job_id"]] = r
    missing = sorted(set(planned) - set(seen))
    if missing:
        invalid.append(f"{len(missing)} planned jobs without a row, e.g. {missing[0]}")
    neutral = {"checked": check_neutral, "rows": 0, "differences": []}
    if check_neutral:
        refs = references()
        for r in seen.values():
            if r["mechanism"] != "spend_cutoff" or int(r["size"]) != 12:
                continue
            e = refs.get((r["arm"], r["world"], str(r["episode"])))
            neutral["rows"] += 1
            diff = ["no recorded row"] if e is None else [f for f in NEUTRAL_FIELDS if r.get(f) != e.get(f)]
            if diff:
                neutral["differences"].append(f"{r['job_id']}: {diff}")
        invalid += neutral["differences"]
    doc: dict[str, Any] = {"format": FORMAT, "status": "invalid" if invalid else "valid", "invalid": invalid,
                           "neutrality": neutral}
    if invalid:
        return doc
    # per (size, stack, mechanism): world-episode -> row; R = the best member per world-episode and signal
    by: dict[tuple[int, str, str], dict[str, Mapping[str, Any]]] = {}
    members: dict[tuple[int, str], dict[str, list]] = {}
    for r in seen.values():
        key = f"{r['world']}|{r['episode']}"
        if r["stack"] == "member":
            members.setdefault((int(r["size"]), r["mechanism"]), {}).setdefault(key, []).append(r)
        else:
            by[(int(r["size"]), r["stack"], r["mechanism"])] = by.get((int(r["size"]), r["stack"], r["mechanism"]),
                                                                       {}) | {key: r}
    for (size, mech), ws in members.items():
        by[(size, "R", mech)] = {k: _r_of(v) for k, v in ws.items()}
    hard = t_hard()
    cells: dict[str, Any] = {}
    for stack in ("R", "present", "stage_b"):
        cut, rec = by.get((12, stack, "spend_cutoff"), {}), by.get((12, stack, "spend_receipts"), {})
        groups: dict[str, list[str]] = {}
        for k, r in cut.items():
            groups.setdefault(f"{r['family']}/{r['regime']}", []).append(k)
            if r["world"] in hard:
                groups.setdefault("T-hard", []).append(k)
        groups["all T"] = list(cut)
        cells[stack] = {g: paired_signal(cut, rec, sorted(ks)) for g, ks in sorted(groups.items())}
    fund = {f"{size}/{stack}/{mech}": fund_table(list(v.values()))
            for (size, stack, mech), v in sorted(by.items()) if stack != "R"}
    fund |= {f"{size}/members/{mech}": fund_table([r for rs in ws.values() for r in rs])
             for (size, mech), ws in sorted(members.items())}
    stage_b_vs_present = {}
    for mech in MECHS:
        b, p = by.get((12, "stage_b", mech), {}), by.get((12, "present", mech), {})
        ks = sorted(k for k in b if k in p and b[k]["world"] in hard)
        d = [float(b[k]["units"]) - float(p[k]["units"]) for k in ks]
        stage_b_vs_present[mech] = {"world_episodes": len(d), "d": fmean(d) if d else None,
                                    "se": stdev(d) / len(d) ** 0.5 if len(d) >= 2 else None,
                                    "ahead": sum(x > 0 for x in d)}
    at42 = {}
    for stack in ("R", "present", "stage_b"):
        cut, rec = by.get((42, stack, "spend_cutoff"), {}), by.get((42, stack, "spend_receipts"), {})
        if cut or rec:
            at42[stack] = paired_signal(cut, rec, sorted(cut))
    return doc | {"cells": cells, "fund_tables": fund, "stage_b_vs_present_t_hard": stage_b_vs_present,
                  "at_42": at42, "note": "spend_receipts as ADR-0066 defines it (floor 0.10, average 0.5); the world "
                                         "rule is the user's (rebuild ruling 56)"}


# --- size, pre-registration, run ---


def prices(root: Path = REPO) -> dict[str, float]:
    """DIAGNOSTICS 61: each class priced at its largest recorded wall x 1.5 (every class timed on three or more
    world-episodes): 12 from the references' rows, 42 from EXP-0160 (the present teacher, the members) and EXP-0163
    (`invest:utilg`, under `accept_slots`). A play under receipts is priced as its cutoff twin."""
    def mx(path: str, pred: Any) -> float:
        xs = [float(json.loads(x)["seconds"]) for x in (root / path).read_text().splitlines()
              if pred(json.loads(x)) and json.loads(x).get("seconds") is not None]
        return max(xs) if len(xs) >= 3 else float("nan")

    g, i2 = REFS["grid"][0], REFS["invest2"][0]
    e160 = "experiments/EXP-0160-rb-teacher-read/artifacts/read/rows.jsonl"
    e163 = "experiments/EXP-0163-rb-stageb-v-read/artifacts/read/rows.jsonl"
    return {"12/member": STOP_FACTOR * mx(g, lambda r: r["arm"].startswith("ref:")),
            "12/present": STOP_FACTOR * mx(g, lambda r: r["arm"] == PRESENT),
            "12/stage_b": STOP_FACTOR * mx(i2, lambda r: r["arm"].startswith("invest:utilg")),
            "42/member": STOP_FACTOR * mx(e160, lambda r: r["arm"].startswith("ref:") and int(r["size"]) == 42),
            "42/present": STOP_FACTOR * mx(e160, lambda r: r["arm"] == "rb_teacher" and int(r["size"]) == 42),
            "42/stage_b": STOP_FACTOR * mx(e163, lambda r: r["arm"] == "invest:utilg" and int(r["size"]) == 42)}


def size_plan(js: Sequence[Mapping[str, Any]], type_: str = "ccx23", pr: Mapping[str, float] | None = None
              ) -> dict[str, Any]:
    """The plan's cost under `ALLOWANCE` (the guard at 1.5 x the estimate within it); the cut order applied until it
    fits: the stage-B teacher at 42, then the whole 42 part; 12 never cut (exit 3 if 12 alone does not fit)."""
    pr = dict(pr or prices())
    w = TYPES[type_]
    cuts: list[str] = []

    def est(jj: Sequence[Mapping[str, Any]]) -> tuple[float, float]:
        cpu = sum(pr[class_of(j)] for j in jj)
        longest = max((pr[class_of(j)] for j in jj), default=0.0)
        wall = max(cpu / w, longest) + SETUP_S
        return cpu, wall * w / 3600

    keep = list(js)
    for cut in CUT_ORDER:
        _, e = est(keep)
        if STOP_FACTOR * e <= ALLOWANCE:
            break
        cuts.append(cut)
        keep = [j for j in keep if not (int(j["size"]) == 42 and (cut == "42:all" or j["stack"] == "stage_b"))]
    cpu, e = est(keep)
    work = max(cpu / w, max((pr[class_of(j)] for j in keep), default=0.0))
    return {"run": STOP_FACTOR * e <= ALLOWANCE, "type": type_, "workers": w, "prices": pr, "cuts": cuts,
            "jobs": len(keep), "cpu_s": round(cpu), "estimate_vcpu_h": round(e, 3),
            "guard_vcpu_h": round(STOP_FACTOR * e, 2), "stop_s": int(STOP_FACTOR * work), "allowance": ALLOWANCE,
            "job_ids": sorted(j["job_id"] for j in keep)}


def code_fingerprints() -> dict[str, str]:
    import inspect

    def src(fns: Sequence[Any]) -> str:
        return hashlib.sha256("".join(inspect.getsource(f) for f in fns).encode()).hexdigest()

    from ..domain import budget_first

    return {"budget_first": _sha(Path(budget_first.__file__)),
            "driver": src([stack_of, worlds_12, worlds_42, t_hard, jobs, class_of, FundProbe, _Mech, play, references,
                           _cap, _ratio, _r_of, paired_signal, fund_table, reading, prices, size_plan])}


def document(root: Path = REPO) -> dict[str, Any]:
    from ..domain.budget_first import RECEIPTS_ALPHA, RECEIPTS_FLOOR

    return {"format": "rb-prereg-fund-signal-v1", "driver": DRIVER, "ruling": "rebuild ruling 56 (the user, 2026-12-08)",
            "signals": list(MECHS), "spend_receipts": {"floor": str(RECEIPTS_FLOOR), "average": str(RECEIPTS_ALPHA),
                                                       "source": "ADR-0066, domain/budget_first.py; nothing tuned"},
            "worlds_12": [e.id for e in worlds_12()], "t_hard": sorted(t_hard()),
            "worlds_42": [e.id for e in worlds_42()], "slots_42": list(SLOTS_42),
            "stacks": {"members_12": list(MEMBERS_12), "members_42": list(MEMBERS_42), "present": PRESENT,
                       "stage_b": STAGE_B},
            "references": {k: {"path": p, "sha256": _sha(root / p)} for k, (p, _s) in REFS.items()},
            "validity": f"every spend_cutoff play at 12 equals its recorded row on {list(NEUTRAL_FIELDS)}",
            "reading": {"floor_se": FLOOR_SE, "paired": "per world (its episode), receipts - cutoff in units",
                        "labels": "gains / level / loses; undefined below 2 worlds",
                        "beside": "receipts / cutoff: deaths (named), working capacity at the end, full-order share, "
                                  "worst fill", "R": "the best member per world-episode under each signal",
                        "cells": "family x regime at 12, T-hard, all T"},
            "fund_tables": {"starved_line": STARVED}, "cut_order": list(CUT_ORDER), "allowance_vcpu_h": ALLOWANCE,
            "size_rule": "DIAGNOSTICS 61: class max x 1.5 from recorded rows (three or more world-episodes each)",
            "horizon": HORIZON, "x86": True, "code_fingerprints": code_fingerprints()}


def prereg_problems(root: Path = REPO) -> list[str]:
    if not PREREG_SHA256:
        return [f"{PREREG.name} is not pinned"]
    raw = PREREG.read_bytes()
    out = [] if hashlib.sha256(raw).hexdigest() == PREREG_SHA256 else [f"{PREREG.name}: not the pinned sha256"]
    doc, want = json.loads(raw), document(root)
    return out + [f"{PREREG.name}: {k} differs from the code" for k in sorted(set(doc) | set(want))
                  if doc.get(k) != want.get(k)]


def freeze() -> str:
    text = json.dumps(document(), indent=1, sort_keys=True) + "\n"
    PREREG.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def _pool(js: Sequence[dict], workers: int, rows_path: Path) -> None:
    """Rows as jobs complete (resumable: a job with a row is not played again); 12 before 42."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    done = {json.loads(x)["job_id"] for x in rows_path.read_text().splitlines()} if rows_path.exists() else set()
    for size in (12, 42):
        todo = [j for j in js if j["job_id"] not in done and int(j["size"]) == size]
        if not todo:
            continue
        with rows_path.open("a") as fh:
            if workers <= 1:
                for j in todo:
                    fh.write(json.dumps(play(j), sort_keys=True, default=str) + "\n")
                    fh.flush()
                continue
            with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
                for f in as_completed([ex.submit(play, j) for j in todo]):
                    fh.write(json.dumps(f.result(), sort_keys=True, default=str) + "\n")
                    fh.flush()


def _read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("size", "run", "recompute", "freeze"), required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--source-commit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worlds-12", type=int)
    ap.add_argument("--worlds-42", type=int)
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--type", default="ccx23", choices=tuple(TYPES))
    ap.add_argument("--sizes")
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    out = Path(a.out_dir) if a.out_dir else None

    def exit_(code: int, err: str = "") -> int:
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            tmp = out / f"{a.mode}.exit.tmp"
            tmp.write_text(json.dumps({"format": FORMAT + "-exit", "exit_code": code, "error": err,
                                       "host": platform.node(), "time": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                      time.gmtime())}) + "\n")
            tmp.replace(out / f"{a.mode}.exit")
        return code

    try:
        if out is None:
            raise ValueError("--out-dir is required")
        out.mkdir(parents=True, exist_ok=True)
        if a.mode == "recompute":
            rj = json.loads((out / "run.json").read_text())
            old = json.loads((out / "reading.json").read_text())
            new = reading(_read(out / "rows.jsonl"), rj["plan"], rj["pins"]["horizon"] == HORIZON) | (
                {"note_dry": old["note_dry"]} if "note_dry" in old else {})
            same = json.dumps(new, sort_keys=True, default=str) == json.dumps(old, sort_keys=True, default=str)
            print("MATCH" if same else "MISMATCH")
            return exit_(0 if same else 2)
        if not a.dry_run:
            problems = prereg_problems()
            if a.worlds_12 is not None or a.worlds_42 is not None or a.horizon != HORIZON:
                problems.append("a filter needs --dry-run")
            if a.mode == "run" and (not a.source_commit or len(a.source_commit) != 40):
                problems.append("a real run needs a 40-hex --source-commit")
            if platform.machine() not in ("x86_64", "AMD64"):
                problems.append("a real run needs an x86 host")
            if problems:
                raise ValueError("; ".join(problems))
        js = jobs(a.horizon, a.worlds_12, a.worlds_42)
        if a.mode == "size":
            plan = size_plan(js, a.type) | {"prereg_sha256": PREREG_SHA256, "dry_run": a.dry_run}
            (out / "sizes.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
            print(json.dumps({k: v for k, v in plan.items() if k != "job_ids"}))
            return exit_(0 if plan["run"] else 3)
        workers = a.workers
        pins = {"prereg_sha256": PREREG_SHA256, "source_commit": a.source_commit, "dry_run": a.dry_run,
                "horizon": a.horizon, "filters": {"worlds_12": a.worlds_12, "worlds_42": a.worlds_42}}
        if not a.dry_run:
            if not a.sizes:
                raise ValueError("a real run needs --sizes")
            sz = json.loads(Path(a.sizes).read_text())
            again = size_plan(js, sz["type"]) | {"prereg_sha256": PREREG_SHA256, "dry_run": False}
            if sz != again or not sz["run"]:
                raise ValueError(f"{a.sizes}: not this pre-registration's size, or run: false")
            workers = int(sz["workers"])
            js = [j for j in js if j["job_id"] in set(sz["job_ids"])]
            pins |= {"sizes_sha256": _sha(Path(a.sizes)), "cuts": sz["cuts"]}
        plan = [{k: j[k] for k in ("job_id", "arm", "stack", "mechanism", "size", "world", "episode", "family",
                                   "regime")} for j in js]
        rjp = out / "run.json"
        if rjp.exists() and json.loads(rjp.read_text())["pins"] != pins:
            raise ValueError(f"{out} holds a run with other pins; refusing to resume")
        rjp.write_text(json.dumps({"format": FORMAT, "pins": pins, "plan": plan}, indent=1, sort_keys=True) + "\n")
        _pool(js, workers, out / "rows.jsonl")
        rd = reading(_read(out / "rows.jsonl"), plan, a.horizon == HORIZON) | (
            {"note_dry": "dry run: not a reading"} if a.dry_run else {})
        (out / "reading.json").write_text(json.dumps(rd, indent=1, sort_keys=True, default=str) + "\n")
        print(json.dumps({"status": rd["status"], "invalid": rd["invalid"][:5]}))
        return exit_(0 if rd["status"] == "valid" else 2)
    except ValueError as exc:
        print(f"[rb_fund_signal_read] refused: {exc}", file=sys.stderr)
        return exit_(2, str(exc))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        exit_(1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
