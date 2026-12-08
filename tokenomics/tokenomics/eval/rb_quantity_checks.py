"""Ruling 64's two play-only checks (EXP-0168; no fit): which part of the stage-B teacher's behaviour carries its edge,
and whether the mean rule of DAgger's student fails only on V's level range. Events recorded on every play.

**Check 1, the student side (closes 59.2):** arm E's saved model (59.2, `artifacts/offline2/models/e.pt`, by SHA-256)
in closed loop on the six held-out loaded T world-episodes of EXP-0164, under the rules it was fitted on (EXP-0164's
env: `spend_cutoff`, `rb_teacher_grid._env_for`), the base stack replayed beside it on the same world-episodes. The
base stack's replay must equal its EXP-0164 rollout row in units and death (else invalid); the base stack's and the
teacher's EXP-0164 rows are the references. **Reading:** E within 3% of the base stack's units on at least five of the
six -> `level_range` (59.2's closed-loop failure is V's level range); else `unstable` (the mean rule is unstable in
closed loop wherever it plays).

**Check 2, the teacher side (decides the target):** T-hard (EXP-0159 attempt 4's 16 kept world-episodes, 12
producers) under the world rules of new world sets (`spend_receipts` + `fund_use = asked`, ADR-0076, a world value;
EXP-0165's jobs otherwise: `headroom`, the same seeds). Re-played as references: the stage-B teacher `invest:utilg` and
R's four members (R = the best member per world-episode); each must equal its EXP-0167 row under `asked` in units,
death, r_end and held stock (else invalid: the world value plays as EXP-0167's class seam). The arms change **only the
teacher's input quantities** (its gates, investments, routing and accept turn as planned; the plan re-solved every
cycle on the state the arm leaves): `q:ref` the reference rule's quantities (`k5_rf5x_nocap`'s buy-ahead,
`baselines.K5_RF5X_NOCAP`) on the same state; `q:mean` = ceil(the plan's asks of the input summed over every ask cycle of its horizon, t
included, / the number of those cycles); `q:level` = max(0, ceil(the input's planned consumption in t, t+1 and t+2) -
stock - outstanding inbound), consumption = planned production x the recipe's content, inbound = the producer's
`outstanding_inbound` of the input (the ceil, after subtracting `CEIL_TOL`, is deliberate: a wanted unit is never rounded to zero forever; the
next solve corrects an overshoot). Investment products stay as planned; the plan's asks and production come from the
same solve through `eval/rb_teacher_plan_copy.py` (the pinned extraction copied beside, drift-guarded), which every
stage-B play here (the reference included) uses: the reference's equality with EXP-0167 checks the copy too. Reported
for every arm from the events (`eval/events/analyses/replenish_by_tier.sql` and `stock_and_fill.sql` over this run's
dataset): input units asked and delivered by tier, the share of producer-cycles with an ask, the mean and the largest
order; the mean stock per producer-cycle and the consumer fill. **Reading (pre-stated,
rebuild ruling 64, "keeps" as the director worded it):** per arm, paired per world
against `invest:utilg` and against R, floor 3 SE over worlds; an arm **keeps** when it is not behind `invest:utilg`
(`level` or `ahead` by the floor) and ahead of R by 3 SE; an arm **ahead** of `invest:utilg` is named
(`ahead_of_teacher`) and goes to the director (it would need its own read on V before it labels anything); the share of the edge over R it keeps (sum(arm - R) / sum(stage B - R)) reported. `q:ref` keeps
-> `imitate_gates_investments_routing`; else `q:level` keeps -> `labeller_level`; else `q:mean` keeps ->
`labeller_mean`; none keeps -> `to_user`. Prices: DIAGNOSTICS 61's rule, every class at its largest recorded play x
1.5 (`q:ref`: the stage-B teacher's class + the `k5_rf5x_nocap` member's); `q:mean` and `q:level` leave other states
than the teacher's, so they are priced at the larger of their own plays on the heaviest T-hard world-episode at full
horizon (the run's timing step, on the run's worker) x 1.5. The references and `q:ref` play first.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

from . import rb_fund_signal_read as fsr
from . import rb_teacher_read as tr

DRIVER = "tokenomics.eval.rb_quantity_checks"
FORMAT = "rb-quantity-checks-v1"
REPO = tr.REPO
DATASET = "EXP-0168-quantity"
E_MODEL = "experiments/EXP-0164-rb-dagger/artifacts/offline2/models/e.pt"
E_SHA256 = "5fa5fdc42fca1dcea695ae9799a35b5572d48468a31dc30c6b30de3e4bd92ad4"  # 59.2's offline2.json
EXP0164_ROWS = "experiments/EXP-0164-rb-dagger/artifacts/run/rollout_rows.jsonl"
EXP0167_ROWS = "experiments/EXP-0167-rb-used-signal/artifacts/read/rows.jsonl"
SIGNAL = "asked"
RECEIPTS = "spend_receipts"
CLOSE = 0.03
NEED = 5  # of the six check-1 world-episodes
FLOOR_SE = 3.0
STAGE_B = fsr.STAGE_B
MEMBERS = fsr.MEMBERS_12
ARMS_Q = ("q:ref", "q:mean", "q:level")
LEVEL_CYCLES = 3  # q:level covers the planned consumption in t, t+1 and t+2
CEIL_TOL = 1e-7  # the pinned extraction's zero line: HiGHS solutions sit about 1e-8 off an integer
REF_RULE = "k5_rf5x_nocap"
NEUTRAL_FIELDS = ("units", "dead", "r_end", "held")
SETUP_S = 145
STOP_FACTOR = 1.5
TYPES = {"ccx23": 4, "ccx33": 8}
RECORD_S = 1.65  # 59.1's measured recording cost per 12-producer episode at horizon 100
CHECK1_S = 19.208342541999997  # EXP-0164's timed `record/student` (the slowest of its classes at 12 producers)
ALLOWANCE = 2.5  # rebuild ruling 64, from stage 3
PREREG = Path(__file__).resolve().parents[1] / "train" / "registry" / "rb_prereg_quantity_checks_v1.json"
PREREG_SHA256 = "c8e24ecce06cad18e59e21f56ec06a1ea05d614be999e341e4b251ef8efa8ae2"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _key(x: Mapping[str, Any]) -> str:
    return f"{x['world']}|{x['episode']}"


# --- jobs ---


def check1_jobs(n: int | None = None) -> list[dict]:
    """EXP-0164's held-out loaded world-episodes (its round-0 base-driven jobs), each with arm E and the base stack."""
    from ..train import rb_dagger as dg
    from ..train import rb_dagger_offline as rbo

    js = rbo.regen_jobs()
    held = dg.heldout_worlds([{"world": j["world"]} for j in js])
    base = [j for j in js if j["driver"] == "base" and j["world"] in held and "ws_loaded" in j["world"]][:n]
    out = []
    for j in base:
        for arm in ("c1:e", "c1:base"):
            out.append(j | {"check": 1, "arm": arm, "ref_job_id": j["job_id"], "size": 12,
                            "job_id": f"{arm}|{_key(j)}"})
    return out


def check2_jobs(n: int | None = None) -> list[dict]:
    """T-hard at 12 under the world rules of new world sets: R's members and the stage-B teacher (references), the
    q-arms on the stage-B teacher's job."""
    hard = fsr.t_hard()
    tmpl = [j for j in fsr.jobs() if j["world"] in hard and j["size"] == 12 and j["mechanism"] == RECEIPTS
            and j["arm"] in (*MEMBERS, STAGE_B)]
    keys = sorted({_key(j) for j in tmpl})[:n]
    out = []
    for j in tmpl:
        if _key(j) not in keys:
            continue
        base = {k: v for k, v in j.items() if k != "job_id"} | {"check": 2, "signal": SIGNAL}
        out.append(base | {"job_id": f"c2:{j['arm']}|{_key(j)}"})
        if j["arm"] == STAGE_B:
            for q in ARMS_Q:
                out.append(base | {"q": q, "job_id": f"c2:{q}|{_key(j)}"})
    return out


# --- plays ---


def _row(job: Mapping[str, Any], env: Any, seconds: float) -> dict[str, Any]:
    st = env.episode_stats
    u = st["consumer_fulfilled_units"]
    placed, full = st.get("consumer_orders_placed"), st.get("consumer_orders_full")
    return {"job_id": job["job_id"], "check": job["check"], "arm": job.get("q") or job["arm"], "world": job["world"],
            "episode": job["episode"], "units": float(sum(u.values()) if isinstance(u, dict) else u),
            "dead": bool(st["dead"]), "r_end": st.get("r_end"), "held": st.get("holding_units_per_cycle"),
            "full_share": (full / placed) if placed else None, "seconds": round(seconds, 3)}


def play_check1(job: dict) -> tuple[dict[str, Any], Any]:
    import torch

    from ..env.producer_turns import default_accept_policy, default_fund_policy
    from ..train import rb_dagger as dg
    from ..train import rb_student_v2 as v2
    from .rb_teacher_grid import _env_for
    from .runner import run_episode

    torch.set_num_threads(1)
    if job["arm"] == "c1:e":
        sp, so = v2.load(str(REPO / E_MODEL))
        p, o, a = v2.policies(sp, so)
    else:
        p, o, a = dg.base_stack()
    env = _env_for(job)
    t0 = time.perf_counter()
    run_episode(env, p, o, seed=int(job["episode"]), action_seed=None, fund_policy=default_fund_policy,
                accept_policy=a or default_accept_policy)
    return _row(job, env, time.perf_counter() - t0), env


class _Use:
    """A world entry under the world rules of new world sets (`spend_receipts` + `fund_use = asked`) and the grid's
    replenishment bound and slots (`rb_fund_signal_read._Mech` with the world value)."""

    def __init__(self, entry: Any, bound: str | None, slots: Any) -> None:
        self._m = fsr._Mech(entry, RECEIPTS, bound, slots)

    def config(self) -> Any:
        from dataclasses import replace

        return replace(self._m.config(), fund_use=SIGNAL)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._m, name)


def _q_teacher(q: str) -> Any:
    """The stage-B teacher with only its input quantities replaced (the q-arm `q`; module docstring)."""
    import math

    from ..env.spaces import ACTION_LOGIT_BOUND as B
    from ..env.spaces import REPLENISH_SCALE_MAX
    from . import baselines as bl
    from .rb_teacher_invest import InvestTeacher

    class QTeacher(InvestTeacher):
        def __init__(self, *a: Any, **k: Any) -> None:
            super().__init__(*a, **k)
            self.ref = bl.producing_policy(bl.K5_RF5X_NOCAP) if q == "q:ref" else None

        def _qty(self, env: Any, pid: str, g: Any) -> int:
            plan = self.plan(env)
            if q == "q:mean":
                cyc = plan.ask_cycles
                tot = sum(plan.planned_asks.get((pid, g, a), 0.0) for a in cyc)
                return int(math.ceil(tot / len(cyc) - CEIL_TOL)) if cyc else 0
            sysm = env.system
            pa = sysm.producing_agents[pid]
            t = sysm.cycle_counter
            cons = sum(plan.production.get((pid, x, tau), 0.0) * pa.sheets[x].inputs[g]
                       for x in pa.produces if x in pa.sheets and g in pa.sheets[x].inputs
                       for tau in range(t, t + LEVEL_CYCLES))
            inbound = int(pa.outstanding_inbound.get(g, 0))  # the domain's inbound (= the open funded orders' rest)
            return max(0, int(math.ceil(cons - CEIL_TOL)) - int(pa.inventory.get(g, 0)) - inbound)

        def producing(self, env: Any, agent: str) -> Any:
            act = super().producing(env, agent)
            sp = env.spec_
            g_n = sp.num_inputs
            pid = env._role[agent][1]
            if q == "q:ref":
                act[:g_n] = self.ref(env, agent)[:g_n]
                return act
            if q not in ("q:mean", "q:level"):
                raise ValueError(f"unknown q-arm {q!r}")
            max_r = max(1, sp.max_replenish[pid])
            top = float(REPLENISH_SCALE_MAX) if sp.replenish_bound == "headroom" else 1.0  # the teacher's own bound
            for g in sp.producer_inputs[pid]:
                qty = self._qty(env, pid, g)
                act[sp.input_index[g]] = min(top, qty / max_r) * B if qty > 0 else -B
            return act

    return QTeacher


def play_check2(job: dict) -> tuple[dict[str, Any], Any]:
    """`rb_teacher_grid.play` on an env under the world rules of new world sets; a q-arm swaps the stage-B teacher's
    class for its quantity variant (a module attribute, restored in a `finally`)."""
    from ..train import rb_imitation as ri
    from . import rb_teacher_grid as gr
    from . import rb_teacher_invest as ti
    from .gate_cli import pin_blas

    pin_blas()
    box: dict[str, Any] = {}

    def env_for(j: Mapping[str, Any]) -> Any:
        env = ri.make_env(_Use(ri._entry(j), j.get("bound"), j.get("slots")), j["episode"], j["replicate"],
                          j["horizon"])
        orig = env.reset

        def reset(*a: Any, **k: Any) -> Any:
            out = orig(*a, **k)
            sysm = env.system
            got = getattr(sysm, "used_signal", None)
            if sysm.fund_mechanism != RECEIPTS or got != SIGNAL:
                raise RuntimeError(f"{job['job_id']}: the system runs {sysm.fund_mechanism} / {got}")
            box["in_force"] = got
            return out

        env.reset = reset
        box["env"] = env
        return env

    from .rb_teacher_plan_copy import build_plan_invest_copy

    saved = (gr._env_for, ti.InvestTeacher, ti.build_plan_invest)
    gr._env_for = env_for
    if job["arm"] == STAGE_B:  # every stage-B play through the copy (the reference too: its EXP-0167 check)
        ti.build_plan_invest = build_plan_invest_copy  # type: ignore[assignment]
    if job.get("q"):
        ti.InvestTeacher = _q_teacher(job["q"])  # type: ignore[misc]
    try:
        row = gr.play(job)
    finally:
        gr._env_for, ti.InvestTeacher, ti.build_plan_invest = saved
    out = _row(job, box["env"], float(row["seconds"])) | {"signal_in_force": box.get("in_force")}
    return out, box["env"]


def play_job(args: tuple[dict, str | None]) -> dict[str, Any]:
    """One play under the event record (`eval/events/rb_record.py`), its tables to the work directory."""
    from .events import rb_record as rr
    from .events import record as erec

    job, events = args
    envs: list = []
    with rr.recorded(envs):
        row, env = (play_check1 if job["check"] == 1 else play_check2)(job)
    if events is None:
        return row
    eid = erec.episode_id(DATASET, job["job_id"])
    work = Path(events) / "event_work" / str(eid)
    seed = job["entry"]["world_seed"] if "entry" in job else 0
    rr.write_job(work, eid, rr.job_tables(envs[-1], dataset=DATASET, job_key=job["job_id"], arm=row["arm"],
                                          world=job["world"], world_seed=int(seed), seed=int(job["episode"]),
                                          horizon=int(job["horizon"]), seconds=float(row["seconds"])))
    return row | {"es_episode_id": str(eid), "es_work": str(work)}


# --- the readings ---


def references(root: Path = REPO) -> tuple[dict[Any, Mapping[str, Any]], dict[Any, Mapping[str, Any]]]:
    """EXP-0164's round-0 rollout rows by (driver, world|episode): `base` = round 0 with no teacher-acted producing
    decision (beta 0), `teacher` = round 0 with no student-acted one (beta 1); EXP-0167's rows under `asked` by (arm,
    world|episode)."""
    r164: dict[Any, Mapping[str, Any]] = {}
    for line in (root / EXP0164_ROWS).read_text().splitlines():
        r = json.loads(line)
        if r["arm"] != "dagger:r0":
            continue
        t, s = r["acted"]["producer"]
        drv = "base" if t == 0 else "teacher" if s == 0 else None
        if drv:
            r164[(drv, _key(r))] = {"units": float(r["units"]), "dead": str(r["dead"]).lower() == "true"}
    r167 = {}
    for line in (root / EXP0167_ROWS).read_text().splitlines():
        r = json.loads(line)
        if r["job_id"].startswith(f"{SIGNAL}|"):
            r167[(r["arm"], _key(r))] = r
    return r164, r167


def _paired(a: Mapping[str, float], b: Mapping[str, float]) -> dict[str, Any]:
    by: dict[str, list[float]] = {}
    for k in a:
        if k in b:
            by.setdefault(k.split("|")[0], []).append(a[k] - b[k])
    d = [fmean(v) for v in by.values()]
    n = len(d)
    if n < 2:
        return {"worlds": n, "label": "undefined"}
    m, se = fmean(d), stdev(d) / n ** 0.5
    return {"d": m, "se": se, "floor": FLOOR_SE * se, "worlds": n, "worlds_ahead": sum(x > 0 for x in d),
            "label": "ahead" if m > FLOOR_SE * se else "behind" if m < -FLOOR_SE * se else "level"}


def reading_check1(rows: Sequence[Mapping[str, Any]], r164: Mapping[Any, Mapping[str, Any]], dry: bool = False
                   ) -> dict[str, Any]:
    invalid = []
    by = {(r["arm"], _key(r)): r for r in rows if r["check"] == 1}
    keys = sorted({_key(r) for r in rows if r["check"] == 1})
    per = {}
    for k in keys:
        e, b = by.get(("c1:e", k)), by.get(("c1:base", k))
        ref_b = r164.get(("base", k))
        ref_t = r164.get(("teacher", k))
        if e is None or b is None:
            invalid.append(f"check 1 {k}: a play is missing")
            continue
        if not dry and (ref_b is None or (float(ref_b["units"]), bool(ref_b["dead"])) != (b["units"], b["dead"])):
            invalid.append(f"check 1 {k}: the base stack's replay differs from its EXP-0164 row")
        per[k] = {"e": e["units"], "base": b["units"], "teacher_exp0164": ref_t and float(ref_t["units"]),
                  "e_dead": e["dead"], "ratio": e["units"] / b["units"] if b["units"] else None}
    within = sum(v["ratio"] is not None and v["ratio"] >= 1 - CLOSE for v in per.values())
    label = "level_range" if within >= NEED else "unstable"
    return {"invalid": invalid, "per_world_episode": per, "within_3pct": within, "of": len(per), "need": NEED,
            "label": label if not invalid else "invalid"}


def reading_check2(rows: Sequence[Mapping[str, Any]], r167: Mapping[tuple[str, str], Mapping[str, Any]],
                   dry: bool = False) -> dict[str, Any]:
    invalid = []
    c2 = [r for r in rows if r["check"] == 2]
    for r in c2:
        if r.get("signal_in_force") != SIGNAL:
            invalid.append(f"{r['job_id']}: ran {r.get('signal_in_force')!r}")
        if r["arm"] in (*MEMBERS, STAGE_B) and not dry:
            ref = r167.get((r["arm"], _key(r)))
            if ref is None or any(ref.get(f) != r.get(f) for f in NEUTRAL_FIELDS):
                invalid.append(f"{r['job_id']}: differs from its EXP-0167 row on {list(NEUTRAL_FIELDS)}")
    units: dict[str, dict[str, float]] = {}
    mem: dict[str, list[float]] = {}
    for r in c2:
        if r["arm"] in MEMBERS:
            mem.setdefault(_key(r), []).append(r["units"])
        else:
            units.setdefault(r["arm"], {})[_key(r)] = r["units"]
    R = {k: max(v) for k, v in mem.items() if len(v) == len(MEMBERS)}
    sb = units.get(STAGE_B, {})
    edge = sum(sb[k] - R[k] for k in sb if k in R)
    arms = {}
    for q in ARMS_Q:
        a = units.get(q, {})
        vs_b, vs_r = _paired(a, sb), _paired(a, R)
        kept = sum(a[k] - R[k] for k in a if k in R)
        arms[q] = {"vs_stage_b": vs_b, "vs_R": vs_r, "edge_share_kept": kept / edge if edge else None,
                   "keeps": vs_b.get("label") in ("level", "ahead") and vs_r.get("label") == "ahead"}
    keeps = {q: v["keeps"] for q, v in arms.items()}
    decision = ("imitate_gates_investments_routing" if keeps.get("q:ref") else "labeller_level" if keeps.get("q:level")
                else "labeller_mean" if keeps.get("q:mean") else "to_user")
    ahead = [q for q, v in arms.items() if v["vs_stage_b"].get("label") == "ahead"]
    return {"invalid": invalid, "stage_b_vs_R": _paired(sb, R), "edge_units": edge, "arms": arms, "keeps": keeps,
            "decision": decision if len(ARMS_Q) == 3 else f"{decision} (on {list(ARMS_Q)} only)",
            "ahead_of_teacher": ahead, "ahead_to_director": bool(ahead)}


def reading(rows: Sequence[Mapping[str, Any]], plan: Sequence[Mapping[str, Any]], dry: bool = False) -> dict[str, Any]:
    r164, r167 = references()
    have = {r["job_id"] for r in rows}
    missing = [j["job_id"] for j in plan if j["job_id"] not in have]
    c1, c2 = reading_check1(rows, r164, dry), reading_check2(rows, r167, dry)
    invalid = [f"{m}: no row" for m in missing] + c1["invalid"] + c2["invalid"]
    return {"format": FORMAT, "status": "invalid" if invalid else "valid", "invalid": invalid, "check1": c1,
            "check2": c2}


# --- size, pre-registration, run ---


def class_max(r167: Mapping[tuple[str, str], Mapping[str, Any]]) -> dict[str, float]:
    """DIAGNOSTICS 61: each check-2 class at its largest recorded play on T-hard under `asked` (EXP-0167)."""
    hard = fsr.t_hard()
    out: dict[str, float] = {}
    for (arm, k), r in r167.items():
        if k.split("|")[0] in hard and r.get("size") == 12:
            out[arm] = max(out.get(arm, 0.0), float(r["seconds"]))
    return out


def heaviest(r167: Mapping[tuple[str, str], Mapping[str, Any]]) -> str:
    """The T-hard world-episode on which the stage-B teacher's EXP-0167 play took longest (the q-arms' timing play)."""
    hard = fsr.t_hard()
    rows = [(float(r["seconds"]), k) for (arm, k), r in r167.items() if arm == STAGE_B and k.split("|")[0] in hard]
    return max(rows)[1]


def price(job: Mapping[str, Any], cmax: Mapping[str, float], timing: Mapping[str, Any] | None = None) -> float:
    """DIAGNOSTICS 61: a play at its class's largest recorded wall x 1.5, + the recording. Check 1: EXP-0164's slowest
    timed class; the references at their EXP-0167 class; `q:ref` at the stage-B teacher's class + the `k5_rf5x_nocap`
    member's; `q:mean` and `q:level` at the larger of their own timing plays (`--mode timing`: the heaviest T-hard
    world-episode, full horizon), since they leave other states than the teacher's."""
    if job["check"] == 1:
        return STOP_FACTOR * CHECK1_S + RECORD_S
    q = job.get("q")
    if q in ("q:mean", "q:level"):
        if not timing:
            raise ValueError("pricing q:mean / q:level needs the timing step's timing.json")
        return STOP_FACTOR * max(float(timing["seconds"][a]) for a in ("q:mean", "q:level")) + RECORD_S
    s = cmax[STAGE_B if q else job["arm"]]
    if q == "q:ref":
        s += cmax["ref:nocap:makeable_split"]
    return STOP_FACTOR * s + RECORD_S


def order_key(job: Mapping[str, Any], cmax: Mapping[str, float], timing: Mapping[str, Any] | None) -> tuple:
    """The references (check 1, R's members, the stage-B teacher) and `q:ref` before `q:mean` / `q:level`; longest
    first within each group."""
    late = job.get("q") in ("q:mean", "q:level")
    return (late, -price(job, cmax, timing))


def timing_play(out: Path) -> dict[str, Any]:
    """`q:mean` and `q:level` once each on the heaviest T-hard world-episode at full horizon (not recorded: a timing
    play, never read)."""
    _, r167 = references()
    k = heaviest(r167)
    js = [j for j in check2_jobs() if j.get("q") in ("q:mean", "q:level") and _key(j) == k]
    secs = {}
    for j in js:
        t0 = time.perf_counter()
        row, _env = play_check2(j)
        secs[j["q"]] = round(time.perf_counter() - t0, 3)
    doc = {"format": FORMAT + "-timing", "world_episode": k, "seconds": secs, "host": platform.node(),
           "arch": platform.machine(), "stage_b_exp0167_s": float(r167[(STAGE_B, k)]["seconds"])}
    (out / "timing.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return doc


def size_plan(js: Sequence[Mapping[str, Any]], billed: float, type_: str = "ccx23",
              timing: Mapping[str, Any] | None = None) -> dict[str, Any]:
    _, r167 = references()
    cmax = class_max(r167)
    w = TYPES[type_]
    cs = [price(j, cmax, timing) for j in js]
    work = max(sum(cs) / w, max(cs))
    timing_s = sum(float(v) for v in ((timing or {}).get("seconds") or {}).values())  # the timing step, played serially
    est = (work + SETUP_S + timing_s) * w / 3600
    guard = STOP_FACTOR * est
    ok = guard <= ALLOWANCE
    return {"run": ok, "reason": None if ok else f"1.5 x estimate {guard:.2f} > allowance {ALLOWANCE}",
            "type": type_, "workers": w, "plays": len(cs), "cpu_s": round(sum(cs), 1), "longest_s": round(max(cs), 1),
            "work_s": round(work, 1), "timing_s": round(timing_s, 1), "estimate_vcpu_h": round(est, 3), "guard_vcpu_h": round(guard, 2),
            "stop_s": int(STOP_FACTOR * work), "allowance": ALLOWANCE, "billed_before": billed, "timing": timing}


def document() -> dict[str, Any]:
    from . import rb_teacher_invest as ti

    src = Path(__file__).read_text().splitlines()
    body = "\n".join(x for x in src if not x.startswith("PREREG_SHA256 = "))
    return {"format": "rb-prereg-quantity-checks-v1", "driver": DRIVER, "ruling": "rebuild ruling 64 (the director)",
            "method": __doc__, "arms_q": list(ARMS_Q), "ref_rule": REF_RULE, "signal": SIGNAL, "close": CLOSE,
            "need": NEED, "floor_se": FLOOR_SE, "dataset": DATASET, "allowance_vcpu_h": ALLOWANCE,
            "setup_s": SETUP_S, "stop_factor": STOP_FACTOR, "record_s": RECORD_S, "check1_s": CHECK1_S,
            "inputs": {E_MODEL: E_SHA256, EXP0164_ROWS: _sha(REPO / EXP0164_ROWS), EXP0167_ROWS: _sha(REPO / EXP0167_ROWS)},
            "teacher_invest_sha256": _sha(Path(ti.__file__)), "level_cycles": LEVEL_CYCLES,
            "plan_copy_sha256": _sha(Path(ti.__file__).parent / "rb_teacher_plan_copy.py"), "x86": True,
            "source_sha256": hashlib.sha256(body.encode()).hexdigest()}


def prereg_problems() -> list[str]:
    if not PREREG_SHA256 or not PREREG.exists():
        return [f"{PREREG.name} is not pinned"]
    raw = PREREG.read_bytes()
    out = [] if hashlib.sha256(raw).hexdigest() == PREREG_SHA256 else [f"{PREREG.name}: not the pinned sha256"]
    doc, want = json.loads(raw), document()
    return out + [f"{PREREG.name}: {k} differs" for k in sorted(set(doc) | set(want)) if doc.get(k) != want.get(k)]


def freeze() -> str:
    text = json.dumps(document(), indent=1, sort_keys=True) + "\n"
    PREREG.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def input_problems() -> list[str]:
    from .rb_teacher_plan_copy import copied_problems

    return ([] if _sha(REPO / E_MODEL) == E_SHA256 else [f"{E_MODEL} is not 59.2's"]) + copied_problems()


def run(out: Path, js: Sequence[dict], workers: int, events: Path, source_commit: str, dry: bool,
        timing: Mapping[str, Any] | None = None) -> int:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    from .events import rb_record as rr
    from .events import store

    out.mkdir(parents=True, exist_ok=True)
    plan = [{k: j[k] for k in ("job_id", "check", "arm", "world", "episode") if k in j} | {"q": j.get("q")}
            for j in js]
    rj = out / "run.json"
    pins = {"prereg_sha256": PREREG_SHA256, "source_commit": source_commit, "dry_run": dry,
            "host_arch": platform.machine(), "dataset": DATASET}
    if rj.exists() and json.loads(rj.read_text()) != {"format": FORMAT, "pins": pins, "plan": plan}:
        raise ValueError(f"{out} holds a run with other pins; refusing to resume")
    rj.write_text(json.dumps({"format": FORMAT, "pins": pins, "plan": plan}, indent=1, sort_keys=True) + "\n")
    rows_path = out / "rows.jsonl"
    done = {r["job_id"] for r in tr._read(rows_path)}
    _, r167 = references()
    cmax = class_max(r167)
    tim = timing or {"seconds": {"q:mean": 0.0, "q:level": 0.0}}  # a dry run orders without a timing step
    todo = sorted([j for j in js if j["job_id"] not in done], key=lambda j: order_key(j, cmax, tim))
    ev = str(events)
    events.mkdir(parents=True, exist_ok=True)
    if workers <= 1:
        for j in todo:
            tr._append_row(rows_path, play_job((j, ev)))
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            for f in as_completed([ex.submit(play_job, (j, ev)) for j in todo]):
                tr._append_row(rows_path, f.result())
    rows = tr._read(rows_path)
    segs = rr.Segments(events, DATASET)
    pend = [(int(r["es_episode_id"]), Path(r["es_work"])) for r in rows if Path(r["es_work"]).exists()]
    if pend:
        segs.close(pend)
    man = segs.finish(source_commit) if pend or not (events / "manifest.json").exists() else \
        json.loads((events / "manifest.json").read_text())
    ver = store.verify(store.connect(), events / "dataset", man)
    rd = reading(rows, plan, dry) | {"events": {"manifest_sha256": store.manifest_sha256(man), "episodes": len(rows),
                                                "verify": ver or "MATCH"}, "buying": buying(events / "dataset")}
    if ver:
        rd |= {"status": "invalid", "invalid": rd["invalid"] + [f"dataset: {x}" for x in ver]}
    if dry:
        rd["note_dry"] = "dry run: not a reading"
    (out / "reading.json").write_text(json.dumps(rd, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps({"status": rd["status"], "invalid": rd["invalid"][:5], "check1": rd["check1"]["label"],
                      "check2": rd["check2"]["decision"]}))
    return 0 if rd["status"] == "valid" else 2


def buying(dataset: Path) -> dict[str, Any]:
    """Every arm's input buying by tier from the events (`replenish_by_tier.sql`): per arm and tier the units asked and
    delivered and the delivered share summed over its world-episodes, the share of producer-cycles with an ask (mean
    over world-episodes), the mean order (asked / orders) and the largest order; and per arm the mean stock per
    producer-cycle and the consumer fill (`stock_and_fill.sql`). Reported, never deciding."""
    from .events import store

    con = store.connect()
    con.execute("SET threads = 1")
    store.attach_views(con, str(dataset))
    cur = con.execute((Path(store.__file__).parent / "analyses" / "replenish_by_tier.sql").read_text())
    cols = [d[0] for d in cur.description]
    acc: dict[str, dict[str, Any]] = {}
    for r in (dict(zip(cols, x)) for x in cur.fetchall()):
        a = acc.setdefault(f"{r['arm']}/{r['tier']}", {"world_episodes": 0, "orders": 0, "asked": 0, "delivered": 0,
                                                     "ask_cycle_share": [], "max_order": 0})
        a["world_episodes"] += 1
        a["orders"] += int(r["orders"])
        a["asked"] += int(r["asked"])
        a["delivered"] += int(r["delivered"])
        a["ask_cycle_share"].append(float(r["ask_cycle_share"] or 0.0))
        a["max_order"] = max(a["max_order"], int(r["max_order"] or 0))
    out = {k: v | {"ask_cycle_share": fmean(v["ask_cycle_share"]) if v["ask_cycle_share"] else None,
                   "delivered_share": v["delivered"] / v["asked"] if v["asked"] else None,
                   "mean_order": v["asked"] / v["orders"] if v["orders"] else None} for k, v in sorted(acc.items())}
    cur = con.execute((Path(store.__file__).parent / "analyses" / "stock_and_fill.sql").read_text())
    cols = [d[0] for d in cur.description]
    sf: dict[str, dict[str, Any]] = {}
    for r in (dict(zip(cols, x)) for x in cur.fetchall()):
        a = sf.setdefault(str(r["arm"]), {"world_episodes": 0, "mean_stock": [], "ordered": 0, "delivered": 0})
        a["world_episodes"] += 1
        a["mean_stock"].append(float(r["mean_stock"]))
        a["ordered"] += int(r["ordered"] or 0)
        a["delivered"] += int(r["delivered"] or 0)
    for v in sf.values():
        v["mean_stock"] = fmean(v["mean_stock"])
        v["fill"] = v["delivered"] / v["ordered"] if v["ordered"] else None
    return {"by_tier": out, "stock_and_fill": dict(sorted(sf.items()))}


def recompute(out: Path) -> int:
    rj = json.loads((out / "run.json").read_text())
    old = json.loads((out / "reading.json").read_text())
    new = reading(tr._read(out / "rows.jsonl"), rj["plan"], rj["pins"]["dry_run"]) | {"events": old.get("events"),
                                                                                       "buying": old.get("buying")}
    ver = (old.get("events") or {}).get("verify")
    if ver and ver != "MATCH":
        new |= {"status": "invalid", "invalid": new["invalid"] + [f"dataset: {x}" for x in ver]}
    if "note_dry" in old:
        new["note_dry"] = old["note_dry"]
    same = json.dumps(new, sort_keys=True, default=str) == json.dumps(old, sort_keys=True, default=str)
    print("MATCH" if same else "MISMATCH")
    return 0 if same else 2


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("timing", "size", "run", "recompute", "freeze"), required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--events", help="the event dataset's directory (default: <out-dir>/../events)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--type", default="ccx23", choices=tuple(TYPES))
    ap.add_argument("--billed-vcpu-h", type=float, default=0.0)
    ap.add_argument("--sizes")
    ap.add_argument("--timing", help="size: the timing step's timing.json")
    ap.add_argument("--source-commit", default="0" * 40)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--n1", type=int, help="dry run: the first n check-1 world-episodes")
    ap.add_argument("--n2", type=int, help="dry run: the first n check-2 world-episodes")
    ap.add_argument("--horizon", type=int, help="dry run: every play's horizon")
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    if not a.out_dir:
        print("[rb_quantity_checks] refused: --out-dir is required", file=sys.stderr)
        return 2
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stale = out / f"{a.mode}.exit"
    if stale.exists():
        stale.unlink()

    def exit_(code: int, err: str = "") -> int:
        tmp = out / f"{a.mode}.exit.tmp"
        tmp.write_text(json.dumps({"format": FORMAT + "-exit", "exit_code": code, "error": err, "host": platform.node(),
                                   "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        tmp.replace(out / f"{a.mode}.exit")
        return code

    try:
        if a.mode == "recompute":
            return exit_(recompute(out))
        if not a.dry_run:
            problems = prereg_problems() + input_problems()
            if a.n1 is not None or a.n2 is not None or a.horizon is not None:
                problems.append("a filter needs --dry-run")
            if a.mode == "run" and len(a.source_commit) != 40:
                problems.append("a real run needs a 40-hex --source-commit")
            if platform.machine() not in ("x86_64", "AMD64"):
                problems.append(f"a real run needs an x86 host, got {platform.machine()}")
            if problems:
                raise ValueError("; ".join(problems))
        if a.mode == "timing":
            if a.dry_run:
                raise ValueError("the timing step plays the real heaviest world-episode only (no dry run)")
            print(json.dumps(timing_play(out)))
            return exit_(0)
        js = check1_jobs(a.n1) + check2_jobs(a.n2)
        if a.horizon is not None:
            js = [j | {"horizon": a.horizon} for j in js]
        tim = json.loads(Path(a.timing).read_text()) if a.timing else None
        if a.mode == "size":
            if not a.dry_run and tim is None:
                raise ValueError("a real size needs --timing")
            tim = tim or {"seconds": {"q:mean": 0.0, "q:level": 0.0}}
            plan = size_plan(js, a.billed_vcpu_h, a.type, tim) | {"prereg_sha256": PREREG_SHA256, "dry_run": a.dry_run}
            (out / "sizes.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
            print(json.dumps(plan))
            return exit_(0 if plan["run"] else 3, plan["reason"] or "")
        if not a.dry_run:
            if not a.sizes:
                raise ValueError("a real run needs --sizes")
            sz = json.loads(Path(a.sizes).read_text())
            again = size_plan(js, sz["billed_before"], sz["type"], sz["timing"]) | {"prereg_sha256": PREREG_SHA256,
                                                                                      "dry_run": False}
            if sz != again or not sz["run"]:
                raise ValueError("sizes.json is not this size rule's on these plays, or says no run")
            tim = sz["timing"]
        events = Path(a.events) if a.events else out.parent / "events"
        return exit_(run(out, js, a.workers, events, a.source_commit, a.dry_run, tim))
    except ValueError as exc:
        print(f"[rb_quantity_checks] refused: {exc}", file=sys.stderr)
        return exit_(2, str(exc))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        exit_(1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
