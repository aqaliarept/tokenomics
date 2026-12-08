"""The teachers' read on V under the receipts signal (rebuild ruling 57; EXP-0166; ADR-0076): the first play under the
fund rule of new world sets, on EXP-0163's frame (3.2's world-episodes, rules and slots), every stack under
`spend_receipts`.

- **Stacks:** R's members (3.2's read members, ruling 37's uncapped members beside them), the present teacher
  (`rb_teacher`) and the stage-B teacher (`invest:utilg`), all under `spend_receipts` (ADR-0066's definition: floor
  0.10, average 0.5; `domain/budget_first.py`, pinned by hash). 12 decides; 42 is reported, the teachers under
  `accept_slots` (3.2's 1,024 / 128 / 96), R on the plain env as before. One twin per teacher per 12-producer cell (no
  probe). Every 12-producer job finishes before any 42 job starts.
- **The signal is a parameter of the pre-registration** (rebuild ruling 58: the user picks plain receipts or one of
  the two use-factor forms after EXP-0167): `spend_receipts`, `asked` or `need`. It reaches a job's world through its
  own fields (a teacher job's `entry.fund_mechanism`, a member's gate job `fund_mechanism`, set to `spend_receipts`;
  both `spend_cutoff` in 3.2's sample, a job that is not is refused); for `asked` / `need` / `burnt` the world also
  carries `fund_use` (`domain/fund_use.py`): the teacher's entry through `_Use`, a member's gate world through
  `registry.with_world_rules` (wrapped for the job, restored in a `finally`), so every builder, the record and a replay
  read the same value. The wrapper covers every call inside `rb_stageb_read.play`, the twins included; a form on a
  `spend_cutoff` world raises (`validate_fund_use`), so a cutoff copy never carries one.
- **Events (the events-first rule):** every 12-producer job but the twins plays under the event record
  (`eval/events/rb_record.py`; dataset `EXP-0166-v-read`); the twins, unprobed and unrecorded, are the record's
  neutrality reference as well as the probes'. Every row records the form its system ran under, read at
  reset (`mechanism_in_force`). Nothing pinned is edited: the plays are
  3.2's and EXP-0163's own (`rb_stageb_read.play`), with the fund probe of EXP-0165 attached.
- **The recorded `spend_cutoff` rows** (the references): EXP-0160's for R's members and the present teacher, EXP-0163's
  for `invest:utilg`, by hash. **Reproducibility check:** on the first world-episode of each 12-producer cell every
  stack's job is also played under `spend_cutoff` and must equal its recorded row (units, death, digests, the gate
  row); every receipts row's digests must equal its recorded row's. A dry run off horizon 100 plays every job under
  both signals and reads against its own cutoff plays (`references: local`).
- **Reading 1, the tripwire (the user's condition, as given):** per stack and 12-producer cell, receipts − recorded cutoff in
  units paired per world (a panel world = the mean of its 3 episodes; R = the best member per world-episode under each
  signal), 3 SE over worlds → `gains` / `level` / `loses` (`undefined` below 2 worlds); the 42 cells reported. Deaths
  on every V world-episode, 12 and 42: a stack dead under the signal where its cutoff row survived is named. **The
  tripwire fires** when R or the present teacher `loses` in a 12-producer cell, or R or the present teacher dies under
  the signal where its cutoff row survived: then the decision goes back to the user before anything else is built on
  the rule. Stage B's deaths decide in reading 2's death clause and the labeller, as EXP-0163's.
- **Reading 2:** each teacher against R by 3.2's pinned reading (`rb_teacher_read.reading`, the teacher in the deciding
  arm's place; EXP-0156's member rows and bounds were recorded under `spend_cutoff`, so its neutrality and room
  measures are not read: `DEVIATIONS`); the stage-B teacher against the present one (`rb_stageb_read.read_two`); the
  death clause and **ruling 53's labeller rule** (`rb_stageb_read.labeller`) under the adopted signal.
- **Reported:** EXP-0165's fund tables per size and stack, per teacher the worlds at >= 1.05 / >= 1.10 x R, working
  capacity in the gate's order, the 20-cycle projection (`rb_stageb_read.reported_b`), 3.2's reported cells, the 42
  cells.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
import sys
import traceback
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

from . import rb_fund_signal_read as fsr
from . import rb_stageb_read as sb
from . import rb_teacher_read as tr

DRIVER = "tokenomics.eval.rb_receipts_v_read"
FORMAT = "rb-receipts-v-read-v1"
RECEIPTS = "spend_receipts"
RECORDED = "spend_cutoff"
FORMS = (RECEIPTS, "asked", "need", "burnt")  # plain receipts, or one of ruling 58's use-factor forms (domain/budget_used.py)


def prereg_signal() -> str:
    """The signal this read plays: a parameter of the pre-registration (`--mode freeze --signal`), read from the frozen
    file; plain receipts while none is frozen (dry runs and tests)."""
    try:
        return str(json.loads(PREREG.read_text())["signal"])
    except (OSError, KeyError, ValueError):
        return RECEIPTS


PRESENT = sb.PRESENT  # "rb_teacher"
STAGE_B = sb.ARM  # "invest:utilg"
STACKS = ("R", "present", "stage_b")
TRIPWIRE_STACKS = ("R", "present")  # the user's condition: R or the present teacher loses in a 12-producer cell
FLOOR_SE = 3.0
REPO = tr.REPO
EXP0160_ROWS = sb.EXP0160_ROWS
EXP0163_ROWS = ("experiments/EXP-0163-rb-stageb-v-read/artifacts/read/rows.jsonl",
                "4bf79b9f691c2b24907e4a3af317a03b6ad50a7a841a64f81221a6ac1ef4171b")
CUTOFF_FIELDS = ("units", "dead", "demand_digest", "shock_digest", "gate_row")
CUTOFF_PREFIX = "cutoff|"
PREREG = Path(__file__).resolve().parents[1] / "train" / "registry" / "rb_prereg_receipts_v_read_v1.json"
DATASET = "EXP-0166-v-read"  # the event dataset (the events-first rule)
SEGMENT_EPISODES = 32
SOURCE_COMMIT: dict[str, str] = {}
PREREG_SHA256 = "7a96a4d871f934cc0edec21c60c3448fca841bbfadb837dc37f0eabab535a250"  # frozen for rebuild ruling 61 (the receipts V read under fund_use = asked, EXP-0166)
ALLOWANCE = 9.0  # ruling 57: the reserve's free 5.6 + 3.4 moved from stage 4
SETUP_S = 145
STOP_FACTOR = 1.5
TYPES = {"ccx23": 4, "ccx33": 8}
CUT = {"42:stage_b": "the stage-B teacher's nine 42-producer plays are cut (the director, option (a)): they become their "
                     "own step, run only if this read names the stage-B teacher labeller and before it labels "
                     "anything; that step reads its 42 death clause and working capacity, priced from EXP-0163's "
                     "measured plays, and goes to the director above 6 vCPU-h"}
DEATH_SCOPE = ("the labeller's death clause covers the stage-B teacher at 12 producers only until its 42 step (CUT); "
               "R and the present teacher play 12 and 42, so the tripwire is whole")
DEVIATIONS = {
    "read1_neutrality": "3.2's pinned reading checks R's members against EXP-0156's rows and reads the room measures "
                        "from EXP-0156's bounds; both were recorded under spend_cutoff, so under receipts neither is "
                        "read (the reading is called off its registered horizon, which skips exactly those two); the "
                        "labels, the secondary rule, the licence and the twin check are read unchanged. "
                        "Reproducibility at HEAD is checked instead by the cutoff sample against EXP-0160 / EXP-0163.",
    "prices": "DIAGNOSTICS 61: every class priced at its largest recorded wall (EXP-0160, EXP-0163; each class played "
              "on three or more world-episodes there) x 1.5; a receipts play priced as its cutoff class."}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _key(x: Mapping[str, Any]) -> str:
    return f"{x['world']}|{x['episode']}"


# --- jobs and plays ---


def _with_signal(job: Mapping[str, Any], signal: str) -> dict[str, Any]:
    """The job under `signal`: its world entry's (a teacher, a twin) or its gate job's (a member) fund mechanism
    (`spend_receipts` for every receipts form; the form itself rides on the job and is chosen at play)."""
    j = dict(job)
    mech = RECORDED if signal == RECORDED else RECEIPTS
    for f in ("entry", "member"):
        if f in j:
            if j[f].get("fund_mechanism") != RECORDED:
                raise ValueError(f"{j['job_id']}: {f} fund_mechanism {j[f].get('fund_mechanism')!r}, not {RECORDED}")
            j[f] = dict(j[f]) | {"fund_mechanism": mech}
    return j | {"signal": signal}


def jobs_for(s: Sequence[Mapping[str, Any]], horizon: int, combo: str, signal: str | None = None) -> list[dict]:
    """Per world-episode R's members, the present teacher and `invest:utilg` under receipts; one twin per teacher per
    12-producer cell; the cutoff copies (the first world-episode of each 12-producer cell, every stack; every job off
    horizon 100)."""
    SIGNAL = signal or prereg_signal()
    if SIGNAL not in FORMS:
        raise ValueError(f"signal must be one of {FORMS}, got {SIGNAL!r}")
    out = []
    for j in tr.jobs_for(s, horizon, combo, (PRESENT,)):
        if j["kind"] == "teacher":
            if int(j["size"]) == 12:  # CUT: stage B at 42 is its own step (run only if this read names it labeller)
                out.append(_with_signal(j | {"job_id": f"{STAGE_B}|{_key(j)}", "kind": "teacher_b", "arm": STAGE_B},
                                        SIGNAL))
            out.append(_with_signal(j, SIGNAL))
        elif j["kind"] == "twin":
            if int(j["size"]) == 12:
                out.append(_with_signal(j, SIGNAL))
                out.append(_with_signal(j | {"job_id": f"{sb.TWIN_B}|{_key(j)}", "kind": "twin_b", "arm": sb.TWIN_B},
                                        SIGNAL))
        else:
            out.append(_with_signal(j, SIGNAL))
    firsts: dict[str, str] = {}
    for x in s:
        if int(x["size"]) == 12:
            firsts.setdefault(tr.cell_of(x["part"], x["regime"]), _key(x))
    sampled = set(firsts.values())
    cut = []
    for j in out:
        if j["kind"] in ("twin", "twin_b"):
            continue
        if horizon != tr.HORIZON or (int(j["size"]) == 12 and _key(j) in sampled):
            back = {f: dict(j[f]) | {"fund_mechanism": RECORDED} for f in ("entry", "member") if f in j}
            cut.append(j | back | {"job_id": CUTOFF_PREFIX + j["job_id"], "signal": RECORDED})
    return out + cut


def class_of(job: Mapping[str, Any]) -> str:
    """A job's price class: size, part and arm (a twin costs its arm, a member any member, a cutoff copy its arm)."""
    a = job["arm"]
    arm = "member" if a.startswith("ref:") else PRESENT if a == tr.TWIN else STAGE_B if a == sb.TWIN_B else a
    return f"{job['size']}/{job['part']}/{arm}"


class _Use:
    """A teacher's world entry under the grid's bound and slots (`rb_teacher_grid._Bounded`) with the world's use
    factor (`config.fund_use`, `domain/fund_use.py`): every builder, the record and a replay read it."""

    def __init__(self, entry: Any, bound: str | None, slots: Any, use: str) -> None:
        from . import rb_teacher_grid as gr

        self._inner, self._use = gr._Bounded(entry, bound, slots), use

    def config(self) -> Any:
        from dataclasses import replace

        return replace(self._inner.config(), fund_use=self._use)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def play(job: dict) -> dict[str, Any]:
    """`rb_stageb_read.play` (3.2's and EXP-0163's plays, unchanged) with the job's signal checked at reset and EXP-0165's
    fund probe attached (not on a twin): a teacher's env through `rb_teacher_grid._env_for`, a member's system at the
    first producing call through `gate_cli._policies` (both module attributes, restored in a `finally`)."""
    from . import gate_cli as g
    from . import rb_teacher_grid as gr

    twin = job["kind"] in ("twin", "twin_b")
    probe = None if twin else fsr.FundProbe()
    seen: dict[str, Any] = {}

    def attach(sysm: Any) -> None:
        from ..domain.budget_used import UsedReceiptsSystem

        if seen.get("system") is sysm:
            return
        seen["system"] = sysm
        seen["mechanism"] = (sysm.used_signal if isinstance(sysm, UsedReceiptsSystem)
                             else getattr(sysm, "fund_mechanism", None))
        if seen["mechanism"] != job["signal"]:
            raise RuntimeError(f"{job['job_id']}: the system runs {seen['mechanism']!r}, the job wants {job['signal']}")
        if probe is not None:
            probe.attach_system(sysm)

    from . import registry as reg

    saved_env, saved_pol, saved_rules = gr._env_for, g._policies, reg.with_world_rules
    use = job["signal"] if job["signal"] in FORMS[1:] else None  # ruling 58's forms: a world value (`fund_use`)

    def env_for(j: Mapping[str, Any]) -> Any:
        if use is None:
            env = saved_env(j)
        else:
            from ..train import rb_imitation as ri

            env = ri.make_env(_Use(ri._entry(j), j.get("bound"), j.get("slots"), use), j["episode"], j["replicate"],
                              j["horizon"])
        orig = env.reset

        def reset(*a: Any, **k: Any) -> Any:
            out = orig(*a, **k)
            attach(env.system)
            return out

        env.reset = reset
        return env

    def policies(gj: Any) -> tuple[Any, Any]:
        p, o = saved_pol(gj)

        def producing(env: Any, agent: str) -> Any:
            attach(env.system)
            return p(env, agent)

        return producing, o

    def world_rules(*args: Any, **kwargs: Any) -> Any:  # a member's gate world: the same value
        from dataclasses import replace

        cfg = saved_rules(*args, **kwargs)
        return replace(cfg, fund_use=use) if use is not None else cfg

    gr._env_for, g._policies, reg.with_world_rules = env_for, policies, world_rules
    try:
        row = sb.play(job)
    finally:
        gr._env_for, g._policies, reg.with_world_rules = saved_env, saved_pol, saved_rules
    row = dict(row) | {"job_id": job["job_id"], "signal": job["signal"], "mechanism_in_force": seen.get("mechanism")}
    if probe is not None:
        row["fund"] = probe.cells(int(job["horizon"]))
    return row


def plan_doc(js: Sequence[Mapping[str, Any]]) -> list[dict]:
    keys = ("job_id", "kind", "arm", "part", "size", "world", "episode", "regime", "family", "signal")
    return [{k: j[k] for k in keys} for j in js]


# --- the readings ---


def recorded(root: Path = REPO) -> dict[tuple[str, str], Mapping[str, Any]]:
    """(arm, world|episode) -> the recorded `spend_cutoff` row: EXP-0160's members and present teacher, EXP-0163's
    `invest:utilg`."""
    out: dict[tuple[str, str], Mapping[str, Any]] = {}
    for r in tr._read(root / EXP0160_ROWS[0]):
        if r["arm"] == PRESENT or r["arm"].startswith("ref:"):
            out[(r["arm"], _key(r))] = r
    for r in tr._read(root / EXP0163_ROWS[0]):
        if r["arm"] == STAGE_B:
            out[(r["arm"], _key(r))] = r
    return out


def _r_of(members: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    return tr.r_member([dict(r, member=r["arm"][4:]) for r in members])


def _stack_rows(rows: Sequence[Mapping[str, Any]], size_of: Mapping[str, int]) -> dict[str, dict[str, Mapping]]:
    """stack -> world|episode -> its row (R = the best member there); members must be complete per world-episode."""
    out: dict[str, dict[str, Mapping[str, Any]]] = {s: {} for s in STACKS}
    mem: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        k = _key(r)
        if r["arm"].startswith("ref:"):
            mem.setdefault(k, []).append(r)
        elif r["arm"] == PRESENT:
            out["present"][k] = r
        elif r["arm"] == STAGE_B:
            out["stage_b"][k] = r
    for k, ms in mem.items():
        if len(ms) == len(tr.read_members(size_of[k])):
            out["R"][k] = _r_of(ms)
    return out


def paired(rec: Mapping[str, Mapping[str, Any]], cut: Mapping[str, Mapping[str, Any]], keys: Sequence[str]
           ) -> dict[str, Any]:
    """receipts - cutoff per world (the mean over its episodes), 3 SE over worlds."""
    by: dict[str, list[float]] = {}
    for k in keys:
        if k in rec and k in cut:
            by.setdefault(k.split("|")[0], []).append(float(rec[k]["units"]) - float(cut[k]["units"]))
    d = [fmean(v) for v in by.values()]
    n = len(d)
    m = fmean(d) if d else None
    se = stdev(d) / n ** 0.5 if n >= 2 else None
    lab = "undefined" if se is None else "gains" if m > FLOOR_SE * se else "loses" if m < -FLOOR_SE * se else "level"
    ks = [k for k in keys if k in rec and k in cut]
    tot_r, tot_c = sum(float(rec[k]["units"]) for k in ks), sum(float(cut[k]["units"]) for k in ks)
    return {"worlds": n, "world_episodes": len(ks), "d": m, "se": se, "floor": FLOOR_SE * se if se else None,
            "label": lab, "worlds_ahead": sum(x > 0 for x in d), "worlds_behind": sum(x < 0 for x in d),
            "units_ratio": tot_r / tot_c if tot_c else None}


def tripwire(rec: Mapping[str, Mapping[str, Mapping[str, Any]]], cut: Mapping[str, Mapping[str, Mapping[str, Any]]],
             plan: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Reading 1 (module docstring)."""
    info = {_key(j): j for j in plan if j["arm"] == PRESENT and j["signal"] != RECORDED}  # every V world-episode
    cells: dict[str, Any] = {}
    for size in (12, 42):
        for cell in tr.CELLS:
            keys = sorted(k for k, j in info.items() if int(j["size"]) == size and tr.cell_of(j["part"], j["regime"]) == cell)
            if keys:
                cells[f"{size}/{cell}"] = {s: paired(rec[s], cut[s], keys) for s in STACKS}
    deaths = {s: sorted(k for k in info if k in rec[s] and k in cut[s] and rec[s][k]["dead"] and not cut[s][k]["dead"])
              for s in STACKS}
    loses = [f"{c} {s}" for c, v in cells.items() if c.startswith("12/") for s in TRIPWIRE_STACKS
             if v[s]["label"] == "loses"]
    died = [f"{s} {k}" for s in TRIPWIRE_STACKS for k in deaths[s]]  # stage B's deaths: reading 2's death clause
    return {"cells": cells, "dead_under_receipts_only": deaths, "fires": bool(loses or died),
            "because": loses + [f"death: {x}" for x in died],
            "rule": "fires when R or the present teacher loses in a 12-producer cell (below -3 SE against the recorded "
                    "spend_cutoff rows), or R or the present teacher dies under the signal on a V world-episode (12 or "
                    "42) where its cutoff row survived; stage B's deaths are reported here and decide only in reading "
                    "2's death clause and the labeller"}


def _read1(rows: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]], arm: str) -> dict[str, Any]:
    """3.2's pinned reading with `arm` in the deciding arm's place (DEVIATIONS: neutrality and room not read)."""
    keep = [r for r in rows if r["arm"] != (STAGE_B if arm == PRESENT else PRESENT)
            and r["arm"] != (sb.TWIN_B if arm == PRESENT else tr.TWIN)]
    kp = [j for j in plan if j["arm"] != (STAGE_B if arm == PRESENT else PRESENT)
          and j["arm"] != (sb.TWIN_B if arm == PRESENT else tr.TWIN)]
    if arm == STAGE_B:
        keep, kp = sb._renamed(keep, kp)
    kp = [j | {"kind": "teacher" if j["kind"] == "teacher_b" else "twin" if j["kind"] == "twin_b" else j["kind"]}
          for j in kp]
    doc = tr.reading(keep, kp, {}, {}, -1)
    doc["neutrality"] = {"checked": False, "note": DEVIATIONS["read1_neutrality"]}
    return {k: doc[k] for k in ("status", "invalid", "reading", "licence", "secondary_rule", "cells", "deciding",
                                "twin", "neutrality", "reported") if k in doc}


def reading(rows: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]], horizon: int,
            root: Path = REPO) -> dict[str, Any]:
    """Validity, the tripwire, reading 2 and the reported list, from the rows alone (a recompute rebuilds it)."""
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
    local = horizon != tr.HORIZON
    if not local:
        for name, (p, h) in (("EXP-0160", EXP0160_ROWS), ("EXP-0163", EXP0163_ROWS)):
            if _sha(root / p) != h:
                invalid.append(f"{name}'s rows are not the pinned ones")
    for r in seen.values():
        if r.get("mechanism_in_force") != r["signal"]:
            invalid.append(f"{r['job_id']}: ran under {r.get('mechanism_in_force')!r}, not {r['signal']}")
        if r["arm"] == STAGE_B and int((r.get("capacity") or {}).get("upgrades_past_sustainable_max") or 0) > 0:
            invalid.append(f"{r['job_id']}: an upgrade completed past the sustainable max")
    rec_rows = [r for r in seen.values() if r["signal"] != RECORDED]
    form = sorted({r["signal"] for r in rec_rows}) or [prereg_signal()]
    if len(form) != 1:
        invalid.append(f"rows under several signals: {form}")
    SIGNAL = form[0]
    cut_rows = [dict(r, job_id=r["job_id"][len(CUTOFF_PREFIX):]) for r in seen.values() if r["signal"] == RECORDED]
    if local:
        refs = {(r["arm"], _key(r)): r for r in cut_rows}
    else:
        refs = dict(recorded(root))
    sample = {"references": "local (the run's own cutoff plays)" if local else "EXP-0160 / EXP-0163", "rows": 0,
              "differences": []}
    if not local:
        for r in cut_rows:
            e = refs.get((r["arm"], _key(r)))
            sample["rows"] += 1
            diff = ["no recorded row"] if e is None else [f for f in CUTOFF_FIELDS if r.get(f) != e.get(f)]
            if diff:
                sample["differences"].append(f"{r['job_id']}: {diff}")
        invalid += sample["differences"]
    digest = []
    for r in rec_rows:
        if r["kind"] in ("twin", "twin_b"):
            continue
        e = refs.get((r["arm"], _key(r)))
        if e is None:
            digest.append(f"{r['job_id']}: no cutoff row")
        elif (r["demand_digest"], r["shock_digest"]) != (e["demand_digest"], e["shock_digest"]):
            digest.append(f"{r['job_id']}: digests differ from the cutoff row's")
    invalid += digest
    doc: dict[str, Any] = {"format": FORMAT, "status": "invalid" if invalid else "valid", "invalid": invalid,
                           "cutoff_sample": sample}
    if invalid:
        return doc
    rec_plan = [j for j in plan if j["signal"] != RECORDED]
    size_of = {_key(j): int(j["size"]) for j in plan}
    rec = _stack_rows([r for r in rec_rows if r["kind"] not in ("twin", "twin_b")], size_of)
    cut = _stack_rows(list(refs.values()), size_of)
    wire = tripwire(rec, cut, rec_plan)
    read1 = {"present": _read1(rec_rows, rec_plan, PRESENT), "stage_b": _read1(rec_rows, rec_plan, STAGE_B)}
    bad = [f"read 1 {a}: {x}" for a, d in read1.items() for x in d.get("invalid", [])]
    if bad:
        return doc | {"status": "invalid", "invalid": bad}
    present = rec["present"]
    read2 = sb.read_two(rec["stage_b"], present, rec_plan)
    death = sb.death_clause([r for r in rec_rows if r["kind"] not in ("twin", "twin_b")], present, rec_plan)
    lab = sb.labeller(read1["stage_b"], read2, death) | {"death_clause_scope": DEATH_SCOPE}
    # reported: ruling 53's list per teacher (the present teacher read by the same function in the stage-B arm's place)
    pres_rows = [dict(r, arm=STAGE_B) if r["arm"] == PRESENT else r for r in rec_rows
                 if r["arm"] not in (STAGE_B, sb.TWIN_B, tr.TWIN)]
    pres_plan = [j | {"arm": STAGE_B, "kind": "teacher_b"} if j["arm"] == PRESENT else j for j in rec_plan
                 if j["arm"] not in (STAGE_B, sb.TWIN_B, tr.TWIN)]
    reported = {"stage_b": sb.reported_b(rec_rows, rec_plan, read1["stage_b"], present),
                "present": sb.reported_b(pres_rows, pres_plan, read1["present"], None)}
    fund: dict[str, Any] = {}
    for sig, rs in ((SIGNAL, rec_rows), (RECORDED, cut_rows)):
        for size in (12, 42):
            for stack, pred in (("members", lambda a: a.startswith("ref:")), ("present", lambda a: a == PRESENT),
                                ("stage_b", lambda a: a == STAGE_B)):
                sel = [r for r in rs if int(r["size"]) == size and pred(r["arm"]) and "fund" in r]
                if sel:
                    fund[f"{size}/{stack}/{sig}"] = fsr.fund_table(sel)
    return doc | {"tripwire": wire, "read1_against_R": read1, "read2_stage_b_against_present": read2,
                  "death_clause": death, "who_labels_dagger": lab, "reported": reported, "fund_tables": fund,
                  "signal": SIGNAL, "note": "every row of the reading under the pre-registered signal (ADR-0076, rebuild "
                                            "rulings 57-58); the references "
                                            "are the recorded spend_cutoff rows; 12 decides, 42 reported"}


# --- size, pre-registration, run ---


def prices(root: Path = REPO) -> dict[str, float]:
    """DIAGNOSTICS 61: per class the largest recorded wall over EXP-0160's and EXP-0163's rows x 1.5."""
    acc: dict[str, list[float]] = {}
    for p in (EXP0160_ROWS[0], EXP0163_ROWS[0]):
        for r in tr._read(root / p):
            if r.get("seconds") is None:
                continue
            a = r["arm"]
            arm = "member" if a.startswith("ref:") else PRESENT if a == tr.TWIN else STAGE_B if a == sb.TWIN_B else a
            if arm in ("member", PRESENT, STAGE_B):
                acc.setdefault(f"{r['size']}/{r['part']}/{arm}", []).append(float(r["seconds"]))
    return {k: round(STOP_FACTOR * max(v), 2) for k, v in sorted(acc.items()) if len(v) >= 3}


def size_plan(js: Sequence[Mapping[str, Any]], billed: float, type_: str = "ccx23",
              pr: Mapping[str, float] | None = None) -> dict[str, Any]:
    """CPU-s = the sum of the class prices; work per phase (12, then 42) = max(its CPU-s / workers, its longest job);
    estimate = (work + setup) x vCPU; runs when 1.5 x the estimate <= the allowance (else to the superviser)."""
    pr = dict(pr or prices())
    missing = sorted({class_of(j) for j in js} - set(pr))
    if missing:
        return {"run": False, "reason": f"no price for {missing}"}
    w = TYPES[type_]
    work, phases = 0.0, {}
    for z in sorted({int(j["size"]) for j in js}):
        cs = [pr[class_of(j)] for j in js if int(j["size"]) == z]
        phases[str(z)] = {"jobs": len(cs), "cpu_s": round(sum(cs), 1), "longest_s": max(cs),
                          "work_s": round(max(sum(cs) / w, max(cs)), 1)}
        work += max(sum(cs) / w, max(cs))
    est = (work + SETUP_S) * w / 3600
    guard = STOP_FACTOR * est
    counts: dict[str, int] = {}
    for j in js:
        counts[class_of(j)] = counts.get(class_of(j), 0) + 1
    ok = guard <= ALLOWANCE
    return {"run": ok, "reason": None if ok else f"1.5 x estimate {guard:.2f} > allowance {ALLOWANCE}",
            "type": type_, "workers": w, "counts": counts, "prices": pr, "phases": phases,
            "work_s": round(work, 1), "estimate_vcpu_h": round(est, 3), "guard_vcpu_h": round(guard, 2),
            "stop_s": int(STOP_FACTOR * work), "allowance": ALLOWANCE, "billed_before": billed,
            "rule": "DIAGNOSTICS 61 (class max x 1.5 from EXP-0160 / EXP-0163's rows); 12 then 42"}


def code_fingerprints() -> dict[str, str]:
    from ..domain import budget_first

    def src(fns: Sequence[Any]) -> str:
        return hashlib.sha256("".join(inspect.getsource(f) for f in fns).encode()).hexdigest()

    from ..domain import budget_used

    return {"budget_first": _sha(Path(budget_first.__file__)), "budget_used": _sha(Path(budget_used.__file__)),
            "stageb_read": _sha(Path(sb.__file__)),
            "teacher_read": _sha(Path(tr.__file__)), "fund_probe": src([fsr.FundProbe, fsr.fund_table]),
            "this": src([_with_signal, jobs_for, class_of, _Use, play, is_recorded, play_job, plan_doc, recorded, _r_of, _stack_rows, paired,
                         tripwire, _read1, reading, prices, size_plan, _pool, run, recompute])}


def document(root: Path = REPO, signal: str | None = None) -> dict[str, Any]:
    from ..domain.budget_first import RECEIPTS_ALPHA, RECEIPTS_FLOOR

    signal = signal or prereg_signal()
    if signal not in FORMS:
        raise ValueError(f"signal must be one of {FORMS}, got {signal!r}")

    s = tr.sample(root)
    lst = tr.sample_list(s)
    return {"format": "rb-prereg-receipts-v-read-v1", "driver": DRIVER,
            "ruling": "rebuild rulings 57-58 (the user adopted receipts for new world sets, 2026-12-08; its form, plain "
                      "or with a use factor, picked after EXP-0167; ADR-0076)",
            "signal": signal, "forms": {"spend_receipts": "plain (ADR-0066)", "asked": "receipts x use factor, used = "
                                        "any ask (domain/budget_used.py)", "need": "receipts x use factor, used = "
                                        "min(1, asks' targets / budget) (domain/budget_used.py)",
                                "burnt": "receipts x use factor, used = min(1, own orders' tokens burnt / budget) "
                                         "(domain/budget_used.py)"},
            "spend_receipts": {"floor": str(RECEIPTS_FLOOR), "average": str(RECEIPTS_ALPHA),
                               "source": "ADR-0066, domain/budget_first.py; nothing tuned"},
            "stacks": {"members_12": list(tr.read_members(12)), "members_42": list(tr.read_members(42)),
                       "present": PRESENT, "stage_b": STAGE_B,
                       "stage_b_teacher": "rb_teacher_invest.InvestTeacher(invest='util', floor=True)"},
            "combination": tr.combination(root), "horizon": tr.HORIZON, "slots_42": list(tr.ACCEPT_SLOTS[42]),
            "sample": {"world_episodes": lst, "sha256": hashlib.sha256(json.dumps(lst).encode()).hexdigest()},
            "inputs": {"exp0160_rows": {"path": EXP0160_ROWS[0], "sha256": EXP0160_ROWS[1]},
                       "exp0163_rows": {"path": EXP0163_ROWS[0], "sha256": EXP0163_ROWS[1]},
                       "rb_prereg_teacher_v1": tr.PREREG_SHA256, "rb_prereg_stageb_read_v1": sb.PREREG_SHA256},
            "references": "the recorded spend_cutoff rows: EXP-0160 (members, the present teacher), EXP-0163 "
                          "(invest:utilg)",
            "validity": {"cutoff_sample": "the first world-episode of each 12-producer cell, every stack, played under "
                                          f"spend_cutoff, equal to its recorded row on {list(CUTOFF_FIELDS)}",
                         "digests": "every receipts row's demand and shock digests equal its recorded row's",
                         "mechanism": "every row ran under its job's signal, read at reset",
                         "twins": "one twin per teacher per 12-producer cell equals its probed row (3.2's twin check)",
                         "upgrades": "no invest:utilg upgrade past the sustainable max"},
            "tripwire": {"floor_se": FLOOR_SE, "unit": "world (a panel world = the mean of its 3 episodes)",
                         "R": "the best member per world-episode under each signal",
                         "labels": "gains / level / loses; undefined below 2 worlds",
                         "fires": "R or the present teacher loses in a 12-producer cell (below -3 SE against its "
                                  "recorded spend_cutoff rows), or R or the present teacher dies under the signal on a V "
                                  "world-episode (12 or 42) where its cutoff row survived; the stage-B teacher's deaths "
                                  "decide only reading 2's death clause and the labeller",
                         "then": "back to the user before anything else is built on the rule (rulings 57, 61)"},
            "read2": {"against_R": "3.2's pinned reading per teacher in the deciding arm's place",
                      "stage_b_against_present": "rb_stageb_read.read_two", "death_clause": "rb_stageb_read.death_clause",
                      "labeller": "ruling 53's rule (rb_stageb_read.labeller) under spend_receipts"},
            "reported": ["EXP-0165's fund tables per size and stack (both signals where played)",
                         "per teacher: worlds at >= 1.05 / >= 1.10 x R, working capacity in the gate's order, the "
                         "20-cycle projection (rb_stageb_read.reported_b)", "3.2's reported cells", "the 42 cells"],
            "events": {"dataset": DATASET, "recorded": "every 12-producer job (both signals' plays) but the twins, which "
                       "stay unprobed and unrecorded: the twin check (3.2's) is then the record's neutrality too, and the "
                       "cutoff sample's equality with EXP-0160 / EXP-0163 likewise", "segment_episodes": SEGMENT_EPISODES,
                       "where": "under the run directory, pulled outside git and git-lfs (/srv/research/event-data/); "
                                "its manifest.json committed in the EXP directory"},
            "deviations": DEVIATIONS, "cut": CUT, "death_clause_scope": DEATH_SCOPE, "allowance_vcpu_h": ALLOWANCE,
            "setup_s": SETUP_S, "stop_factor": STOP_FACTOR,
            "prices": prices(root), "order": "every 12-producer job finishes before any 42-producer job starts",
            "x86": True, "code_fingerprints": code_fingerprints()}


def prereg_problems(root: Path = REPO) -> list[str]:
    if not PREREG_SHA256:
        return [f"{PREREG.name} is not pinned (PREREG_SHA256 empty)"]
    if not PREREG.exists():
        return [f"{PREREG.name} is missing"]
    raw = PREREG.read_bytes()
    out = [] if hashlib.sha256(raw).hexdigest() == PREREG_SHA256 else [f"{PREREG.name}: not the pinned sha256"]
    doc = json.loads(raw)
    want = document(root, doc.get("signal"))
    return out + [f"{PREREG.name}: {k} differs from the code" for k in sorted(set(doc) | set(want))
                  if doc.get(k) != want.get(k)]


def freeze(signal: str) -> str:
    """The pre-registration with the user's pick of the signal (`--signal`, required: no default form is frozen)."""
    text = json.dumps(document(signal=signal), indent=1, sort_keys=True) + "\n"
    PREREG.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def is_recorded(job: Mapping[str, Any]) -> bool:
    """The events-first rule: every 12-producer episode is recorded, but the twins (unprobed and unrecorded: the
    neutrality reference of both the probes and the record)."""
    return int(job["size"]) == 12 and job["kind"] not in ("twin", "twin_b")


def play_job(args: tuple[dict, str | None]) -> dict[str, Any]:
    """`play`, under the event record for a recorded job (`eval/events/rb_record.py`): the job's tables to its work
    directory under `events`; the row carries `es_episode_id` / `es_work`."""
    from .events import rb_record as rr
    from .events import record as erec

    job, events = args
    if events is None or not is_recorded(job):
        return play(job)
    envs: list = []
    with rr.recorded(envs):
        row = play(job)
    eid = erec.episode_id(DATASET, job["job_id"])
    work = Path(events) / "event_work" / str(eid)
    seed = (job.get("entry") or {}).get("world_seed", (job.get("member") or {}).get("world_seed"))
    rr.write_job(work, eid, rr.job_tables(envs[-1], dataset=DATASET, job_key=job["job_id"], arm=job["arm"],
                                          world=job["world"], world_seed=int(seed), seed=int(job["episode"]),
                                          horizon=int(job["horizon"]), seconds=float(row.get("seconds") or 0.0)))
    return row | {"es_episode_id": str(eid), "es_work": str(work)}


def _pool(js: Sequence[dict], workers: int, rows_path: Path, events: Path | None = None) -> None:
    """Rows as jobs complete (resumable: a job with a row is not played again); every 12 job before any 42 job; the
    recorded jobs' tables merged into a Parquet segment every `SEGMENT_EPISODES` episodes, the dataset finished at the
    end (`rb_record.Segments`)."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    rows = tr._read(rows_path)
    done = {r["job_id"] for r in rows}
    segs = None
    pending: list[tuple[int, Path]] = []
    if events is not None:
        from .events import rb_record as rr

        events.mkdir(parents=True, exist_ok=True)
        segs = rr.Segments(events, DATASET)
        pending = [(int(r["es_episode_id"]), Path(r["es_work"])) for r in rows
                   if r.get("es_work") and Path(r["es_work"]).exists()]

    played = [0]

    def take(row: dict) -> None:
        played[0] += 1
        tr._append_row(rows_path, row)
        if segs is not None and row.get("es_work"):
            pending.append((int(row["es_episode_id"]), Path(row["es_work"])))
            if len(pending) >= SEGMENT_EPISODES:
                segs.close(list(pending))
                pending.clear()

    ev = str(events) if events is not None else None
    for size in sorted({int(j["size"]) for j in js}):
        todo = [j for j in js if j["job_id"] not in done and int(j["size"]) == size]
        if workers <= 1:
            for j in todo:
                take(play_job((j, ev)))
            continue
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            for f in as_completed([ex.submit(play_job, (j, ev)) for j in todo]):
                take(f.result())
    if segs is not None:
        if pending:
            segs.close(list(pending))
        if played[0] or not (events / "manifest.json").exists():  # a resume with nothing played keeps the dataset
            segs.finish(SOURCE_COMMIT.get("c") or "0" * 40)


def run(out: Path, js: Sequence[dict], workers: int, horizon: int, dry_run: bool, pins: Mapping[str, Any],
        events: Path | None = None) -> int:
    out.mkdir(parents=True, exist_ok=True)
    pins = json.loads(json.dumps(dict(pins)))
    plan = plan_doc(js)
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
    SOURCE_COMMIT["c"] = str(pins.get("source_commit") or "")
    _pool(js, workers, rows_path, events)
    rd = reading(tr._read(rows_path), plan, horizon) | ({"note_dry": "dry run: not a reading"} if dry_run else {})
    (out / "reading.json").write_text(json.dumps(rd, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps({k: rd.get(k) for k in ("status", "invalid")} |
                     {"tripwire": (rd.get("tripwire") or {}).get("because"),
                      "labeller": (rd.get("who_labels_dagger") or {}).get("labeller")})[:3000])
    return 0 if rd["status"] == "valid" else 2


def recompute(out: Path) -> int:
    rj = json.loads((out / "run.json").read_text())
    problems = [f"{n}: sha256 differs" for n, (p, h) in rj["pins"]["inputs"].items() if _sha(REPO / p) != h]
    old = json.loads((out / "reading.json").read_text())
    new = reading(tr._read(out / "rows.jsonl"), rj["plan"], rj["pins"]["horizon"]) | (
        {"note_dry": old["note_dry"]} if "note_dry" in old else {})
    same = json.dumps(new, sort_keys=True, default=str) == json.dumps(old, sort_keys=True, default=str)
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
    ap.add_argument("--events", help="the event dataset's directory (default: <out-dir>/../events; outside git)")
    ap.add_argument("--signal", choices=FORMS, help="freeze: the form to pre-register; dry run: the form to play "
                                                    "(a real run plays the pre-registration's)")
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        if not a.signal:
            print("[rb_receipts_v_read] refused: freeze needs --signal (the user's pick)", file=sys.stderr)
            return 2
        print(freeze(a.signal))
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
            problems = prereg_problems() + sb.prereg_problems() + tr.prereg_problems() + tr.input_problems()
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
        if a.signal and not a.dry_run and a.signal != prereg_signal():
            raise ValueError(f"--signal {a.signal} is not the pre-registration's ({prereg_signal()})")
        js = jobs_for(s, a.horizon, combo, a.signal if a.dry_run else None)
        if a.mode == "size":
            plan = size_plan(js, a.billed_vcpu_h, a.type) | {"prereg_sha256": PREREG_SHA256, "dry_run": a.dry_run}
            (out / "sizes.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
            print(json.dumps({k: v for k, v in plan.items() if k != "prices"}))
            code = 0 if plan["run"] else 3
            _exit(out, a.mode, code, plan["reason"] or "")
            return code
        workers = a.workers
        pins: dict[str, Any] = {"prereg_sha256": PREREG_SHA256, "source_commit": a.source_commit, "dry_run": a.dry_run,
                                "signal": next(j["signal"] for j in js if j["signal"] != RECORDED),
                                "events_dataset": DATASET,
                                "horizon": a.horizon, "filters": filters, "combo": combo, "host_arch": platform.machine(),
                                "inputs": {"exp0160_rows": [EXP0160_ROWS[0], _sha(REPO / EXP0160_ROWS[0])],
                                           "exp0163_rows": [EXP0163_ROWS[0], _sha(REPO / EXP0163_ROWS[0])]}}
        if not a.dry_run:
            if not a.sizes:
                raise ValueError("a real run needs --sizes")
            sz = json.loads(Path(a.sizes).read_text())
            again = size_plan(js, sz["billed_before"], sz["type"]) | {"prereg_sha256": PREREG_SHA256, "dry_run": False}
            if sz != again or not sz["run"]:
                raise ValueError(f"{a.sizes}: not this pre-registration's size, or run: false")
            if (os.cpu_count() or 0) < sz["workers"]:
                raise ValueError(f"sizes.json chose {sz['type']}; this host has {os.cpu_count()} vCPU")
            workers = int(sz["workers"])
            pins |= {"sizes_sha256": _sha(Path(a.sizes))}
        events = Path(a.events) if a.events else out.parent / "events"
        code = run(out, js, workers, a.horizon, a.dry_run, pins, events)
        _exit(out, a.mode, code, "" if code == 0 else "reading invalid")
        return code
    except ValueError as exc:
        print(f"[rb_receipts_v_read] refused: {exc}", file=sys.stderr)
        _exit(out, a.mode, 2, str(exc))
        return 2
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        _exit(out, a.mode, 1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
