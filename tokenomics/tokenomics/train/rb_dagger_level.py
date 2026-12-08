"""DAgger with the level labeller (EXP-0169; rebuild rulings 65, 66): the stage-B teacher with level buying (`q:level`,
EXP-0168) labels; the student's quantity head predicts the level and its decode subtracts the position. Under the world
rules of new world sets (`spend_receipts` + `fund_use = asked`, ADR-0076) throughout; one run in three phases, each a
pre-registered gate; events recorded on every play, the labels written into the record (`label_decision`).

**The labeller.** `invest:utilg` (stage B's floored `util` arm at the chosen combination, with the off-plan accept
step, as EXP-0164's `invest`) whose input quantities are `q:level` (`eval/rb_quantity_checks._q_teacher`); its plan
read through the plan copy (`eval/rb_teacher_plan_copy.py`). **The quantity label** is the level L = the input's planned
consumption over t, t+1, t+2 (planned production x the recipe's content), from a fresh solve on every state, per input
row, **as the integer level the labeller acts on, ceil(L - 1e-7)** (ruling 66 (a): DAgger imitates the action taken;
the labeller asks ceil(L) - p and the student's decode rounds L-hat - p, so a fractional label would leave a perfect
student about half a unit short per order, about 2.5% of units at a mean order of 19.6, against the 0.97 gate; the
decode stays a round, so form A's equality start survives); the gate labels are the teacher's toggles; the orderer labels its routing (EXP-0164's).

**The student, two forms** (ruling 66), both ruling 60's v2 student (`train/rb_student_v2.py`: the base stack's
normaliser kept, copies at zero weight; copies chosen on the training worlds' round-0 records only) with the
quantity head replaced; position p = stock + outstanding inbound of the input and m = `max_replenish`, both read from
the producer's own features (input columns 0 and 1, global column 9, log1p-scaled: exact):
- **form A:** u = log1p(sigmoid(old(x)) + p / m) + delta(x), the old head the carried-over base head (trainable), delta
  at zero: L-hat / m = expm1(u). Before any fit the student asks exactly what the base stack asks (checked as ruling
  60);
- **form B:** eta = b0 + delta_L(x), L-hat / m = exp(eta), b0 = log of the mean of L / m on round 0's training
  records, delta_L at zero; the gates, investments and orderer start as the base stack's (checked);
- **both:** ask = max(0, L-hat - p); the action min(64, ask / m) x B (the 64 x bound on the ask, ADR-0074; the level
  itself uncapped; the domain's `headroom` scaling after); the loss M1's deviance on L / m (form A through the log
  form with u's clamp continued linearly, as arm E; form B with eta's clamp [-20, 8] straight-through); the gates
  and the orderer as EXP-0164; `rb_dagger.fit_student`'s schedule (a copy with a drift guard).

**Phase 0, reads on V at 12** (EXP-0166's 28 world-episodes): (a) the `q:level` teacher (played as EXP-0166 played
`invest:utilg`) against EXP-0166's `invest:utilg` rows: per cell (V calm, the shocked panel) not behind by 3 SE (paired
per world), no death, end working capacity not lower (a paired 3 SE test on `cap_end`, `rb_dagger.paired`'s guard),
else stop (`labeller_fails`); a missing row stops (`phase0_missing`); R (EXP-0166's members) reported; (b) the base stack under the new rules against its EXP-0164 `spend_cutoff` monitor rows: `short` in a cell
or a death -> stop and to the director (`base_moved`).
**Phase 1:** round 0 on T (both drivers: the base stack, the labeller) under the new rules; both forms fitted as the
first student on the same records; **the gate:** each form's first student plays the swap's three V worlds and
`calm-082`; a form passes at >= 0.97 of the base stack's units on all four (the base stack under the new rules on the
same four); phase 2 takes the passing form with the larger sum of units over the four; none passes -> stop
(`gate_fails`). Reported for both: the level head's loss against the cell's constant on the held-out loaded T cells by
driver, the series-mean slope, the share returned of levels above one m, and the stock held per producer against the
base stack's and the labeller's on the gate's four worlds only (from the events).
**Memory:** the phase-1 aggregate with both forms' fits relies on 59.2's measured peak (10.4 to 11.1 GB on a ccx23 for
s2's aggregate and a fit; EXP-0164 part 7); the round-0 copies use 59.2's two-pass blocks.
**Phase 2:** rounds beta 0.5 and 0 (EXP-0164's plan C), the students' read on V at 12 against the base stack (under the
new rules, phase 0's rows), the labeller (phase 0's rows) and R; `rb_dagger.final_reading`'s rule on the last student;
the third round's closure rule (ruling 54) evaluated: when it holds the run stops with `round3_due` (its own size step
and stop, ruling 66).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import platform
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np

from . import rb_dagger as dg

DRIVER = "tokenomics.train.rb_dagger_level"
FORMAT = "rb-dagger-level-v1"
REPO = dg.REPO
DATASET = "EXP-0169-level"
RECEIPTS = "spend_receipts"
SIGNAL = "asked"
HORIZON = dg.HORIZON
FORMS = ("A", "B")
GATE_LINE = 0.97
GATE_EXTRA = "rb-t-ws_loaded-12-calm-082"  # the T world-episode added to the swap's three V worlds (ruling 65)
COL_STOCK, COL_INBOUND, COL_MAXR = 0, 1, 9  # input columns (log1p stock, log1p inbound); global column log1p(m)
ETA_MIN, ETA_MAX = -20.0, 8.0
ACT_TOP = 64.0  # the action's bound on the ask (ADR-0074 under `headroom`)
CEIL_TOL = 1e-7  # q:level's ceil tolerance (eval/rb_quantity_checks.CEIL_TOL)
LABEL_CEIL = True  # the quantity label is the integer level the labeller acts on, ceil(L - CEIL_TOL) (ruling 66 (a))
EXP0166_ROWS = "experiments/EXP-0166-rb-receipts-v-read/artifacts/run/read/rows.jsonl"
EXP0164_BASE = "experiments/EXP-0164-rb-dagger/artifacts/run/monitor/base.jsonl"
FLOOR_SE = dg.FLOOR_SE
COPIED = {"rb_dagger.fit_student": "60fc018ad5caf2304d21f40a2ea8a97923d67220f4fc9a5e0e0a5905564ad349",
          "rb_dagger.record_job": "f5f315b63efb61f4fbd439f1aeb3ff48208de0225f3533e7ac1c60a2f09269b3",
          "rb_dagger.play_monitor": "3b80055cf63efa3d62cefca9f32f1a4a68038bd6de4fcab3c799434083f26167"}
# sizing (DIAGNOSTICS 61: a class at its largest measured play x 1.5; fits at their measured seconds x E's measured
# ratio; file loads at 59.1's measured 0.443 s)
PRICE = {"labeller_v12": 24.558, "base_v12": 13.174836935000002, "rollout_t": 22.462, "student_v12": 19.208342541999997}
RECORD_S = 1.65
LOAD_S = 514.5 / 1162
FIT_S = {"s0": 194.9, "s1": 438.0, "s2": 466.3}
FIT_RATIO = 1.192
SETUP_S = 214
STOP_FACTOR = 1.5
TYPES = {"ccx23": 4, "ccx33": 8}
ALLOWANCE = 12.69  # rebuild rulings 65-66: stage 3's room (billed 38.862)
PREREG = Path(__file__).resolve().parent / "registry" / "rb_prereg_dagger_level_v1.json"
PREREG_SHA256 = "264a8d4d7cb4fa4445dcaf8a20acdd5cb2e53172ace8a9b98cf3255c4ab045b6"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _src_sha(obj: Any) -> str:
    return hashlib.sha256(inspect.getsource(obj).encode()).hexdigest()


def copied_problems() -> list[str]:
    from ..eval import rb_teacher_plan_copy as pc

    objs = {"rb_dagger.fit_student": dg.fit_student, "rb_dagger.record_job": dg.record_job,
            "rb_dagger.play_monitor": dg.play_monitor}
    out = [f"{n} changed since it was copied ({h[:12]} -> {_src_sha(objs[n])[:12]})"
           for n, h in COPIED.items() if h and _src_sha(objs[n]) != h]
    return out + pc.copied_problems()


def _key(x: Mapping[str, Any]) -> str:
    return f"{x['world']}|{x['episode']}"


# --- the world rules of new world sets, the labeller ---


class _NewRules:
    """A world entry under `spend_receipts` + `fund_use = asked` (ADR-0076) with the grid's bound and slots."""

    def __init__(self, entry: Any, bound: str | None, slots: Any = None) -> None:
        from ..eval import rb_teacher_grid as gr

        self._b = gr._Bounded(entry, bound, slots)

    def config(self) -> Any:
        from dataclasses import replace

        return replace(self._b.config(), fund_mechanism=RECEIPTS, fund_use=SIGNAL)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._b, name)


def env_for(job: Mapping[str, Any]) -> Any:
    """`rb_teacher_grid._env_for` under the world rules of new world sets; the rule checked at reset."""
    from . import rb_imitation as ri

    env = ri.make_env(_NewRules(ri._entry(job), job.get("bound"), job.get("slots")), job["episode"], job["replicate"],
                      job["horizon"])
    orig = env.reset

    def reset(*a: Any, **k: Any) -> Any:
        out = orig(*a, **k)
        sysm = env.system
        if sysm.fund_mechanism != RECEIPTS or getattr(sysm, "used_signal", None) != SIGNAL:
            raise RuntimeError(f"{job.get('job_id')}: the system runs {sysm.fund_mechanism} / "
                               f"{getattr(sysm, 'used_signal', None)}")
        return out

    env.reset = reset
    return env


class _Patched:
    """The plan copy in `rb_teacher_invest.build_plan_invest`'s place, and (with `q_level`) the q:level teacher in
    `InvestTeacher`'s (module attributes, restored on exit): the labeller's plays."""

    def __init__(self, q_level: bool = True) -> None:
        self.q = q_level

    def __enter__(self) -> None:
        from ..eval import rb_quantity_checks as qc
        from ..eval import rb_teacher_invest as ti
        from ..eval.rb_teacher_plan_copy import build_plan_invest_copy

        self.saved = (ti.build_plan_invest, ti.InvestTeacher)
        ti.build_plan_invest = build_plan_invest_copy  # type: ignore[assignment]
        if self.q:
            ti.InvestTeacher = qc._q_teacher("q:level")  # type: ignore[misc]

    def __exit__(self, *a: Any) -> None:
        from ..eval import rb_teacher_invest as ti

        ti.build_plan_invest, ti.InvestTeacher = self.saved


def make_labeller(combo: str) -> Any:
    """`rb_dagger.make_teacher("invest", combo)` with the q:level input quantities (call inside `_Patched`)."""
    from ..eval import rb_teacher_invest as ti
    from ..eval.rb_teacher_grid import GAMMA
    from ..eval.rb_teacher_offplan import with_off_plan

    _, rule, h, w = combo.split("|")
    return with_off_plan(ti.InvestTeacher)(invest="util", rule=rule, horizon=int(h), w_forecast=float(w), gamma=GAMMA,
                                           floor=True)


def level_of(teacher: Any, env: Any, pid: str, g: Any) -> float:
    """L: the input's planned consumption over t, t+1, t+2 from the teacher's plan of this state (a fresh solve)."""
    from ..eval.rb_quantity_checks import LEVEL_CYCLES

    plan = teacher.plan(env)
    sysm = env.system
    pa = sysm.producing_agents[pid]
    t = sysm.cycle_counter
    return float(sum(plan.production.get((pid, x, tau), 0.0) * pa.sheets[x].inputs[g]
                     for x in pa.produces if x in pa.sheets and g in pa.sheets[x].inputs
                     for tau in range(t, t + LEVEL_CYCLES)))


# --- the student: two forms of the quantity head ---


def position_and_m(f: Mapping[str, Any]) -> tuple[np.ndarray, float]:
    """(p per input row, m) from a student-format feature view: stock + inbound and `max_replenish`, exact."""
    inp = np.asarray(f["input"], np.float64)
    p = (np.expm1(inp[:, COL_STOCK]) + np.expm1(inp[:, COL_INBOUND])) if inp.shape[0] else np.zeros(0)
    m = max(1.0, float(round(np.expm1(float(np.asarray(f["global"], np.float64)[0, COL_MAXR])))))
    return np.round(p), m


def _level_class() -> Any:
    import torch
    from torch import nn

    from . import m6_gnn as g
    from . import rb_student_v2 as v2

    class LevelProducer(v2.StudentV2Producer):
        """The v2 producer with the level head of form A or B (module docstring)."""

        def __init__(self, hidden: int = g.HIDDEN, rounds: int = g.ROUNDS,
                     copies: Mapping[str, Sequence[int]] | None = None, form: str = "A", b0: float = 0.0) -> None:
            super().__init__(hidden, rounds, copies)
            self.form = form
            self.level_delta = nn.Linear(5 * hidden, 1)
            with torch.no_grad():
                self.level_delta.weight.zero_()
                self.level_delta.bias.zero_()
            self.register_buffer("b0", torch.tensor(float(b0)))

        def level_raw(self, x: Any, p_over_m: Any) -> Any:
            """Form A: u (L-hat / m = expm1(u)); form B: eta (L-hat / m = exp(eta))."""
            if self.form == "A":
                return torch.log1p(torch.sigmoid(self.replenish(x)).squeeze(-1) + p_over_m) + \
                    self.replenish_delta(x).squeeze(-1)
            return self.b0 + self.level_delta(x).squeeze(-1)

        def level_over_m(self, raw: Any) -> Any:
            if self.form == "A":
                return torch.expm1(raw.clamp(min=0.0, max=math.log1p(math.exp(ETA_MAX))))
            return torch.exp(raw.clamp(ETA_MIN, ETA_MAX))

    return LevelProducer


def heads_batch(net: Any, fs: Sequence[Mapping[str, Any]]) -> tuple[Any, Any, np.ndarray, np.ndarray]:
    """(gate logits, the level head's raw output per input row, p / m per row, m per row) over a minibatch."""
    import torch

    from . import rb_student_v2 as v2

    h, pooled, seg, _ = v2.student_trunk_batch(net, list(fs))
    gates = net.gates(pooled)
    pm = [position_and_m(f) for f in fs]
    p = np.concatenate([a for a, _ in pm]) if pm else np.zeros(0)
    m = np.concatenate([np.full(len(a), b) for a, b in pm]) if pm else np.zeros(0)
    if not h["input"].shape[0]:
        return gates, torch.zeros(0), p, m
    x = torch.cat([h["input"], pooled[seg["input"]]], 1)
    raw = net.level_raw(x, torch.from_numpy((p / m).astype(np.float32)))
    return gates, raw, p, m


def level_deviance(net: Any, raw: Any, y: Any, mask: Any) -> Any:
    """M1's loss as a deviance on y = L / m: form A through u (arm E's form: eta = log(expm1(u)), u clamped so eta stays
    in [-20, 8] and continued linearly beyond); form B with eta clamped to [-20, 8] straight-through."""
    import torch

    if net.form == "A":  # arm E's form with the level's own upper clamp (eta <= 8, not the old head's 64 x edge)
        lo, hi = math.log1p(math.exp(ETA_MIN)), math.log1p(math.exp(ETA_MAX))
        uc = raw.clamp(lo, hi)
        eta = torch.log(torch.expm1(uc)) + (raw - uc)
    else:
        eta = raw + (raw.clamp(ETA_MIN, ETA_MAX) - raw).detach()
    sat = torch.where(y > 0, y - y * torch.log(y.clamp_min(1e-30)), torch.zeros_like(y))
    return ((torch.exp(eta) - y * eta - sat) * mask).sum()


def level_losses(sp: Any, so: Any, batch: Mapping[str, list]) -> dict[str, Any]:
    """The gates (BCE), the level (`level_deviance`), the orderer (EXP-0164's), per decision."""
    import torch

    from . import rb_imitation as ri
    from . import rb_student_v2 as v2

    out = {"gates": torch.zeros(()), "inputs": torch.zeros(())}
    prod = batch.get("producer") or []
    if prod:
        gates, raw, _p, _m = heads_batch(sp, [f for f, _ in prod])
        tog = torch.from_numpy(np.stack([y["toggles"] for _, y in prod]))
        out["gates"] = torch.nn.functional.binary_cross_entropy_with_logits(gates, tog, reduction="sum") / len(prod)
        if raw.shape[0]:
            y = torch.from_numpy(np.concatenate([y["level"] for _, y in prod]).astype(np.float32))
            mask = torch.from_numpy(np.concatenate([y["mask"] for _, y in prod]).astype(np.float32))
            out["inputs"] = level_deviance(sp, raw, y, mask) / len(prod)
    orders = [(v2.with_copies(f, so.copies), y) for f, y in (batch.get("orderer") or [])]
    out["orderer"] = ri.losses_batched(None, so, {"producer": [], "orderer": orders, "accept": []})["orderer"]
    return out


def new_students(pm: Any, om: Any, files: Sequence[tuple[str, Path, str]], b0: float) -> dict[str, tuple[Any, Any]]:
    """Both forms from the base stack: the v2 start (copies on the training worlds' round-0 records, block by block),
    the level head added. Form A's old head and delta are the v2 student's."""
    from . import rb_dagger_offline2 as o2

    sp, so, rec = o2.e_start(pm, om, files)
    cls = _level_class()
    out = {}
    for form in FORMS:
        net = cls(pm.hidden, pm.rounds, sp.copies, form, b0)
        if sp.turn is not None:
            net.add_turn_heads(**sp.turn.config())
        state = dict(sp.state_dict())
        state["level_delta.weight"] = net.level_delta.weight.detach().clone()
        state["level_delta.bias"] = net.level_delta.bias.detach().clone()
        state["b0"] = net.b0.detach().clone()
        net.load_state_dict(state)
        import copy

        out[form] = (net, copy.deepcopy(so))
    out["_copies"] = rec  # type: ignore[assignment]
    return out


def save_level(path: Path, sp: Any, so: Any) -> str:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"producer": sp.state_dict(), "orderer": so.state_dict(), "producer_copies": sp.copies,
                "orderer_copies": so.copies, "form": sp.form, "b0": float(sp.b0),
                "turn": sp.turn.config() if sp.turn is not None else None}, path)
    return _sha(path)


def load_level(path: str) -> tuple[Any, Any]:
    import torch

    from . import rb_student_v2 as v2

    d = torch.load(path, weights_only=True)
    sp = _level_class()(copies=d["producer_copies"], form=d["form"], b0=d["b0"])
    if d.get("turn"):
        sp.add_turn_heads(**d["turn"])
    sp.load_state_dict(d["producer"])
    so = v2.StudentV2Orderer(copies=d["orderer_copies"])
    so.load_state_dict(d["orderer"])
    return sp, so


def policies(sp: Any, so: Any, edge: Any = None, clip: Any = None) -> tuple[Any, Any, Any]:
    """`rb_student_v2.policies` with the level decode: ask = max(0, L-hat - p), action min(64, ask / m) x B (the
    teacher's encoding under `headroom`), the edge watch on the ask."""
    import torch

    from ..env.producer_turns import default_accept_policy
    from ..env.spaces import ACTION_LOGIT_BOUND as B
    from . import rb_student_v2 as v2

    _p, order, _a = v2.policies(sp, so, None, clip)
    sp.eval()

    def prod(env: Any, agent: str) -> np.ndarray:
        pid = env._role[agent][1]
        f = v2.producer_features(env, pid, env.system.producer_entity_view(pid), sp)
        if clip is not None:
            clip.add("producer", sp.norm, f)
        with torch.no_grad():
            gates, raw, p, m = heads_batch(sp, [_strip_copies(f, sp.copies)])
            lev = sp.level_over_m(raw).numpy().astype(np.float64) * m if raw.shape[0] else np.zeros(0)
        s = env.spec_
        top = ACT_TOP if s.replenish_bound == "headroom" else 1.0
        mr = float(max(1, s.max_replenish[pid]))
        act = np.zeros(s.producing_action_dim, dtype=np.float32)
        for gp, lv, pos in zip(f["inputs"], lev, p):
            if gp in s.input_index:
                ask = max(0.0, float(lv) - float(pos))
                frac = ask / mr
                if edge is not None:
                    edge.n += 1
                    edge.edge += int(frac >= top)
                act[s.input_index[gp]] = min(top, frac) * B if ask > 0 else -B
        g_n = s.num_inputs
        act[g_n:g_n + 3] = np.where(gates.numpy()[0] > 0, B, -B)
        return act

    return prod, order, default_accept_policy


def _strip_copies(f: Mapping[str, Any], copies: Mapping[str, Sequence[int]]) -> dict[str, Any]:
    """The student-format view without its appended copies (`heads_batch` appends them itself)."""
    out = dict(f)
    for k, cols in copies.items():
        if cols and k in out and isinstance(out[k], np.ndarray) and out[k].ndim == 2:
            out[k] = out[k][:, : out[k].shape[1] - len(cols)]
    return out


# --- rollouts with the level labels and the record ---


def train_jobs(round_: int, beta: float, models: str | None, combo: str, n: int | None = None,
               horizon: int = HORIZON) -> list[dict]:
    return [j | {"teacher": "q_level", "job_id": j["job_id"].replace("dagger:", "level:")}
            for j in dg.train_jobs(round_, beta, "invest", combo, models, n, horizon)]


def record_job(job: dict) -> dict[str, Any]:
    """`rb_dagger.record_job` (copied: the labeller and the labels changed): the driver acts, the labeller labels every
    producing and ordering decision; the producer's label is the teacher's toggles and the level L / m per input row
    the env indexes; one `label_decision` row per producing decision."""
    import torch

    from ..env.producer_turns import default_accept_policy, default_fund_policy
    from ..eval.runner import run_episode
    from . import rb_imitation as ri
    from . import rb_nets as rn
    from . import rb_student as st

    torch.set_num_threads(1)
    with _Patched():
        env = env_for(job)
        teacher = make_labeller(job["combo"])
        if job.get("models"):
            sp_, so_ = load_level(job["models"])
            dp, do, _da = policies(sp_, so_)
        else:
            dp, do, _da = dg.base_stack()
        beta = float(job["beta"])
        prod, orde, labels = [], [], []
        acted = {"producer": [0, 0], "orderer": [0, 0]}
        by_teacher: set[tuple[int, str]] = set()
        seq = [0]

        def p(e: Any, agent: str) -> Any:
            pid = e._role[agent][1]
            t_act = teacher.producing(e, agent)
            f = st.producer_features(e, pid, e.system.producer_entity_view(pid))
            sp = e.spec_
            mr = float(max(1, sp.max_replenish[pid]))
            lev, mask = [], []
            levels: dict[str, float] = {}
            for gp in f["inputs"]:
                if gp in sp.input_index:
                    L = level_of(teacher, e, pid, gp)
                    if LABEL_CEIL:
                        L = float(math.ceil(L - CEIL_TOL)) if L > CEIL_TOL else 0.0
                    lev.append(L / mr)
                    mask.append(1.0)
                    levels[str(int(gp))] = L
                else:
                    lev.append(0.0)
                    mask.append(0.0)
            g = sp.num_inputs
            tog = (np.asarray(t_act, np.float64)[g:g + 3] > 0).astype(np.float32)
            c = e.system.cycle_counter
            prod.append((rn.index_arrays(f, rn.PRODUCER_EDGES), {"toggles": tog, "level": np.asarray(lev, np.float32),
                                                                   "mask": np.asarray(mask, np.float32), "pid": pid,
                                                                   "cycle": int(c)}))
            if dg.mix_draw(job, agent, c) < beta:
                acted["producer"][0] += 1
                by_teacher.add((c, pid))
                a_, who = t_act, "teacher"
            else:
                acted["producer"][1] += 1
                a_, who = dp(e, agent), ("student" if job.get("models") else "base")
            asks = {str(int(gp)): int(round(min(float(a_[sp.input_index[gp]]), ACT_TOP * B_()) / B_() * mr))
                    for gp in f["inputs"] if gp in sp.input_index and float(a_[sp.input_index[gp]]) > 0}
            labels.append({"cycle": int(c), "seq": seq[0], "agent": pid, "role": "producer", "acted_by": who,
                           "driver_action": json.dumps({"toggles": [bool(x > 0) for x in np.asarray(a_)[g:g + 3]],
                                                        "asks": asks}, sort_keys=True),
                           "label_action": json.dumps({"toggles": [bool(x) for x in tog], "level": levels},
                                                      sort_keys=True)})
            seq[0] += 1
            return a_

        def o(e: Any, agent: str) -> Any:
            t_act = teacher.ordering(e, agent)
            slots, f = st.orderer_features(e, agent)
            if f is not None:
                ys = ri._split_labels(e, slots, f, t_act)
                if any(len(y) > 1 for y in ys):
                    orde.append((rn.orderer_arrays(f), ys))
            if dg.mix_draw(job, agent, e.system.cycle_counter) < beta:
                acted["orderer"][0] += 1
                return t_act
            acted["orderer"][1] += 1
            return do(e, agent)

        def a(e: Any, agent: str) -> Any:
            pid = e._role[agent][1]
            if (e.system.cycle_counter, pid) in by_teacher:
                return teacher.accept(e, agent)
            return default_accept_policy(e, agent)

        t0 = time.perf_counter()
        run_episode(env, p, o, seed=int(job["episode"]), action_seed=None, fund_policy=default_fund_policy,
                    accept_policy=a)
        secs = time.perf_counter() - t0
    row = ri._row(env, job | {"stack": "rb_dagger_level"}, f"level:r{job['round']}") | {
        "acted": acted, "offplan": dict(getattr(teacher, "offplan", {})), "declines": dict(teacher.declines),
        "seconds": round(secs, 3)}
    return {"job": job["job_id"], "producer": prod, "orderer": orde, "row": row, "labels": labels, "env": env}


def B_() -> float:
    from ..env.spaces import ACTION_LOGIT_BOUND

    return float(ACTION_LOGIT_BOUND)


def _rec_path(out: Path, job: Mapping[str, Any]) -> Path:
    safe = job["job_id"].replace("|", "_").replace(":", "_")
    return out / "records" / f"r{job['round']}" / f"{safe}.pkl.gz"


def record_and_save(args: tuple[dict, str]) -> dict[str, Any]:
    """A worker's rollout, recorded (`eval/events/rb_record.py`), its records saved, its tables and labels written."""
    from ..eval.events import rb_record as rr
    from ..eval.events import record as erec

    job, out = args
    envs: list = []
    with rr.recorded(envs):
        rec = record_job(job)
    dg.save_records(_rec_path(Path(out), job), rec)
    eid = erec.episode_id(DATASET, job["job_id"])
    work = Path(out) / "event_work" / str(eid)
    rr.write_job(work, eid, rr.job_tables(envs[-1], dataset=DATASET, job_key=job["job_id"], arm=f"level:r{job['round']}"
                                          f":b{job['beta']}", world=job["world"],
                                          world_seed=int(job["entry"]["world_seed"]), seed=int(job["episode"]),
                                          horizon=int(job["horizon"]), seconds=float(rec["row"]["seconds"])),
                 {"label_decision": rec["labels"]})
    return rec["row"] | {"records": {"producer": len(rec["producer"]), "orderer": len(rec["orderer"])},
                         "job_id": job["job_id"], "es_episode_id": str(eid), "es_work": str(work)}


# --- plays: the monitors (V at 12), the gate, phase 0 ---


def v12_jobs(n: int | None = None, horizon: int = HORIZON) -> list[dict]:
    """EXP-0166's 28 world-episodes at 12 (V calm and the shocked panel): `rb_dagger.monitor_jobs` at 12."""
    js = [j for j in dg.monitor_jobs(None, None, horizon) if int(j["size"]) == 12]
    return js[:n] if n else js


def gate_jobs(combo: str, horizon: int = HORIZON) -> list[dict]:
    """The swap's three V-12 calm world-episodes and `calm-082` (its EXP-0164 round-0 job, episode 0)."""
    from . import rb_dagger_offline as rbo

    keys = {_key(j) for j in rbo.v_jobs(horizon)}
    vs = [j for j in v12_jobs(None, horizon) if _key(j) in keys]
    t = [j for j in dg.train_jobs(0, 0.0, "invest", combo, None, None, horizon) if j["world"] == GATE_EXTRA][0]
    return vs + [t | {"part": "T", "size": 12, "regime": "calm", "family": "ws_loaded", "kind": "gate"}]


def play_key(group: str, stack: str, job: Mapping[str, Any]) -> str:
    """A play's key (and its episode id's job key): the play group, the stack, the world-episode."""
    return f"{group}:{stack if stack in ('base', 'labeller') else Path(stack).stem}|{_key(job)}"


def play_row(args: tuple[dict, str, str, str]) -> dict[str, Any]:
    """One monitor or gate play under the new rules, recorded: `stack` = `base`, `labeller` (the q:level teacher as
    EXP-0166 played `invest:utilg`, through `rb_receipts_v_read.play`) or a level student's model path."""
    from ..eval import rb_receipts_v_read as rv
    from ..eval import rb_teacher_grid as gr
    from ..eval import rb_teacher_read as tr
    from ..eval.events import rb_record as rr
    from ..eval.events import record as erec

    job, stack, out, group = args
    envs: list = []
    key = play_key(group, stack, job)
    with rr.recorded(envs):
        if stack == "labeller":
            j = rv._with_signal(job | {"job_id": f"invest:utilg|{_key(job)}", "kind": "teacher_b", "arm": "invest:utilg"},
                                SIGNAL)
            with _Patched():
                row = rv.play(j)
            row = dict(row) | {"stack": "labeller"}
        else:
            saved = gr._env_for
            gr._env_for = env_for
            try:
                if stack == "base":
                    row = dg.play_monitor(job | {"models": None}) | {"stack": "base"}
                else:
                    row = play_student(job, stack)
            finally:
                gr._env_for = saved
    eid = erec.episode_id(DATASET, key)
    work = Path(out) / "event_work" / str(eid)
    seed = (job.get("entry") or {}).get("world_seed", 0)
    rr.write_job(work, eid, rr.job_tables(envs[-1], dataset=DATASET, job_key=key, arm=row.get("stack", stack),
                                          world=job["world"], world_seed=int(seed), seed=int(job["episode"]),
                                          horizon=int(job["horizon"]), seconds=float(row.get("seconds") or 0.0)))
    return dict(row) | {"play_key": key, "es_episode_id": str(eid), "es_work": str(work),
                        "size": int(job.get("size", 12)), "part": job.get("part"), "regime": job.get("regime")}


def play_student(job: dict, models: str) -> dict[str, Any]:
    """`rb_dagger.play_monitor` (copied) with the level student's policies."""
    import torch

    from ..env.producer_turns import default_fund_policy
    from ..eval import rb_teacher_read as tr
    from ..eval.rb_teacher_grid import CapacityProbe, _env_for
    from ..eval.runner import run_episode
    from . import rb_student as st

    torch.set_num_threads(1)
    env = _env_for(job)
    clip, edge = st.ClipCount(), st.EdgeCount()
    sp, so = load_level(models)
    p, o, a = policies(sp, so, edge, clip)
    probe, capacity = tr.Probe(), CapacityProbe()
    capacity.attach(env)
    t0 = time.perf_counter()
    run_episode(env, probe.producing(p), probe.ordering(o), seed=int(job["episode"]), action_seed=None,
                fund_policy=default_fund_policy, accept_policy=a)
    st_ = env.episode_stats
    u = st_["consumer_fulfilled_units"]
    row = tr._row(job | {"job_id": job.get("job_id", _key(job)), "kind": job.get("kind", "monitor"),
                         "arm": job.get("arm", "level"), "family": job.get("family", "ws_loaded")},
                  st_, float(sum(u.values()) if isinstance(u, dict) else u), time.perf_counter() - t0, probe, capacity)
    return row | {"stack": Path(models).stem, "clip": clip.report(), "edge": {"n": edge.n, "at_edge": edge.edge}}


# --- readings ---


def references(root: Path = REPO) -> dict[str, dict[str, Mapping[str, Any]]]:
    """EXP-0166's `invest:utilg` and members' rows at 12, EXP-0164's base-stack monitor rows at 12 (spend_cutoff)."""
    out: dict[str, dict[str, Mapping[str, Any]]] = {"invest": {}, "members": {}, "base_cutoff": {}}
    for line in (root / EXP0166_ROWS).read_text().splitlines():
        r = json.loads(line)
        if int(r["size"]) != 12 or r["job_id"].startswith("cutoff|") or r["kind"] in ("twin", "twin_b"):
            continue
        if r["arm"] == "invest:utilg":
            out["invest"][_key(r)] = r
        elif r["arm"].startswith("ref:"):
            out["members"].setdefault(_key(r), []).append(r)  # type: ignore[union-attr]
    for line in (root / EXP0164_BASE).read_text().splitlines():
        r = json.loads(line)
        if int(r["size"]) == 12:
            out["base_cutoff"][_key(r)] = r
    return out


def r_rows(members: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Mapping[str, Any]]:
    from ..eval import rb_teacher_read as tr

    return {k: tr.r_member([dict(r, member=r["arm"][4:]) for r in ms]) for k, ms in members.items()}


def cells_of(rows: Mapping[str, Mapping[str, Any]]) -> dict[str, list[str]]:
    from ..eval import rb_teacher_read as tr

    out: dict[str, list[str]] = {}
    for k, r in rows.items():
        out.setdefault(tr.cell_of(r["part"], r["regime"]), []).append(k)
    return {c: sorted(v) for c, v in out.items()}


def phase0_reading(lab: Mapping[str, Mapping[str, Any]], base_new: Mapping[str, Mapping[str, Any]],
                   refs: Mapping[str, Any]) -> dict[str, Any]:
    """(a) the labeller against EXP-0166's `invest:utilg` per cell: not `short` (3 SE, paired per world), no death,
    end working capacity not worse; R reported. (b) the base stack under the new rules against its `spend_cutoff`
    rows: `short` in a cell or a death -> stop."""
    inv, R, cut = refs["invest"], r_rows(refs["members"]), refs["base_cutoff"]
    a_cells, b_cells, fails_a, fails_b = {}, {}, [], []
    for c, ks in cells_of(inv).items():
        x = dg.paired(lab, inv, ks)
        a_cells[c] = {"vs_invest": x, "vs_R": dg.paired(lab, R, ks)}
        if x["label"] == "short":
            fails_a.append(f"{c}: behind invest:utilg")
        if x["guards"]["cap_end"]["worse"]:
            fails_a.append(f"{c}: working capacity lower")
    if any(bool(r["dead"]) for r in lab.values()):
        fails_a.append("a labeller death")
    for c, ks in cells_of(cut).items():
        x = dg.paired(base_new, cut, ks)
        b_cells[c] = x
        if x["label"] == "short":
            fails_b.append(f"{c}: the base stack loses under the new rules")
    if any(bool(r["dead"]) for r in base_new.values()):
        fails_b.append("a base-stack death under the new rules")
    missing = sorted(set(inv) - set(lab)) + sorted(set(cut) - set(base_new))
    return {"labeller": {"cells": a_cells, "fails": fails_a}, "base_new_rules": {"cells": b_cells, "fails": fails_b},
            "missing": missing, "pass": not fails_a and not fails_b and not missing,
            "stop": "labeller_fails" if fails_a else "base_moved" if fails_b else "phase0_missing" if missing else None}


def gate_reading(students: Mapping[str, Mapping[str, Mapping[str, Any]]], base: Mapping[str, Mapping[str, Any]]
                 ) -> dict[str, Any]:
    """Ruling 66: a form passes at >= 0.97 of the base stack's units on all four worlds; the passing form with the
    larger sum of units goes on; none -> stop."""
    out: dict[str, Any] = {"forms": {}}
    for form, rows in students.items():
        per = {k: rows[k]["units"] / base[k]["units"] if base[k]["units"] else None for k in base if k in rows}
        ok = len(per) == len(base) and all(v is not None and v >= GATE_LINE for v in per.values())
        out["forms"][form] = {"ratio": per, "passes": bool(ok), "units": sum(float(rows[k]["units"]) for k in per)}
    passing = [f for f, v in out["forms"].items() if v["passes"]]
    out["chosen"] = max(passing, key=lambda f: out["forms"][f]["units"]) if passing else None
    out["stop"] = None if passing else "gate_fails"
    return out


def offline_report(forms: Mapping[str, Any], hold: Mapping[str, list], tags: Sequence[tuple[str, str, int]],
                   batch: int = 512) -> dict[str, Any]:
    """Both forms on the held-out loaded T cells by driver: the level head's loss (M1's form) against the cell's
    constant over decision rows, the slope of the series means (a series = rollout x producer x input product, ruling
    64: the forms' mean level over the label's), the share returned of levels above one m."""
    import torch

    from . import rb_dagger_offline as rbo
    from . import rb_dagger_offline2 as o2

    out: dict[str, Any] = {}
    recs = hold["producer"]
    for form, (sp, _so) in forms.items():
        sp.eval()
        preds, ys, cells, series = [], [], [], []
        with torch.no_grad():
            for i in range(0, len(recs), batch):
                ch = recs[i:i + batch]
                _g, raw, _p, _m = heads_batch(sp, [f for f, _ in ch])
                if not raw.shape[0]:
                    continue
                mask = np.concatenate([y["mask"] for _, y in ch]) > 0
                preds.append(sp.level_over_m(raw).numpy()[mask])
                ys.append(np.concatenate([y["level"] for _, y in ch])[mask])
                for j, (f, y) in enumerate(ch):
                    w, d, fid = tags[i + j]
                    for k in np.flatnonzero(np.asarray(y["mask"]) > 0):
                        cells.append(f"{rbo.family_of(w)}/{d}")
                        series.append(f"{fid}|{y.get('pid')}|{int(f['inputs'][k])}")
        mu, y = np.concatenate(preds).astype(np.float64), np.concatenate(ys).astype(np.float64)
        cells_a, series_a = np.array(cells), np.array(series)
        rep: dict[str, Any] = {}
        for c in sorted(set(cells_a.tolist())):
            if not c.startswith("ws_loaded/"):
                continue
            mk = cells_a == c
            yy, mm = y[mk], mu[mk]
            eta = np.log(np.maximum(mm, math.exp(ETA_MIN)))
            loss, const = o2.m1_loss(yy, eta), o2.m1_constant(yy)
            big = yy > 1.0
            keys, inv = np.unique(series_a[mk], return_inverse=True)
            cnt = np.bincount(inv)
            sy, sm = np.bincount(inv, yy) / cnt, np.bincount(inv, mm) / cnt
            sl = float(np.polyfit(sy, sm, 1)[0]) if len(keys) > 2 and sy.std() > 0 else None
            rep[c] = {"rows": int(mk.sum()), "series": int(len(keys)), "loss_ratio": loss / const if const > 0 else None,
                      "series_mean_slope": sl,
                      "returned_above_one_m": float(mm[big].sum() / yy[big].sum()) if big.any() else None}
        out[form] = rep
    return out


def stock_report(dataset: Path, combo: str, horizon: int) -> dict[str, Any]:
    """Ruling 66's report: the mean stock a producer holds per cycle and the consumer fill on the gate's four worlds, by
    stack (the base stack, the labeller's round-0 play on `calm-082` and its V plays, each form's first student), from
    the events (`eval/events/analyses/stock_and_fill.sql`). Reported, never deciding."""
    from ..eval.events import store

    if not any(dataset.glob("world_config/*.parquet")):
        return {}
    con = store.connect()
    con.execute("SET threads = 1")
    store.attach_views(con, str(dataset))
    cur = con.execute((Path(store.__file__).parent / "analyses" / "stock_and_fill.sql").read_text())
    cols = [d[0] for d in cur.description]
    worlds = {j["world"] for j in gate_jobs(combo, horizon)}
    out: dict[str, dict[str, Any]] = {}
    for r in (dict(zip(cols, x)) for x in cur.fetchall()):
        if r["world"] not in worlds:
            continue
        arm = "labeller" if str(r["arm"]).startswith(("labeller", "level:r0:b1.0")) else str(r["arm"])
        out.setdefault(arm, {})[r["world"]] = {"mean_stock": r["mean_stock"], "fill": r["fill"]}
    return out


# --- size, run, pre-registration ---


def size_plan(type_: str = "ccx23", n_train: int = 83, n_v12: int = 28) -> dict[str, Any]:
    """Phases 0-2 by DIAGNOSTICS 61 (module constants); the third round sized apart (ruling 66)."""
    w = TYPES[type_]
    f = STOP_FACTOR
    p0 = n_v12 * (f * PRICE["labeller_v12"] + RECORD_S) + n_v12 * (f * PRICE["base_v12"] + RECORD_S)
    p0_work = max(p0 / w, f * PRICE["labeller_v12"])
    roll = 2 * n_train * (f * PRICE["rollout_t"] + RECORD_S)
    files_r0 = 2 * n_train
    gate = len(FORMS) * 4 * (f * PRICE["student_v12"] + RECORD_S) + (f * PRICE["base_v12"] + RECORD_S)
    p1_work = roll / w + (2 * files_r0 + 2 * files_r0) * LOAD_S + len(FORMS) * FIT_S["s0"] * FIT_RATIO + gate / w
    roll2 = 2 * n_train * (f * PRICE["rollout_t"] + RECORD_S)
    loads2 = 2 * (3 * n_train) + 2 * (4 * n_train)
    read = 3 * n_v12 * (f * PRICE["student_v12"] + RECORD_S)
    p2_work = roll2 / w + loads2 * LOAD_S + (FIT_S["s1"] + FIT_S["s2"]) * FIT_RATIO + read / w
    work = p0_work + p1_work + p2_work
    est = (work + SETUP_S) * w / 3600
    guard = f * est
    return {"run": guard <= ALLOWANCE, "type": type_, "workers": w,
            "work_s": {"phase0": round(p0_work), "phase1": round(p1_work), "phase2": round(p2_work), "all": round(work)},
            "estimate_vcpu_h": round(est, 3), "guard_vcpu_h": round(guard, 2), "stop_s": int(f * work),
            "allowance": ALLOWANCE, "round3": "sized apart when the closure rule holds (ruling 66)"}


def fit_level(sp: Any, so: Any, train: Mapping[str, list], held: Mapping[str, list], seed: int = 0) -> dict:
    """`rb_dagger.fit_student` (copied, `COPIED`) with the level losses (`level_losses`) and the v2 trunk's divergence
    probe (`rb_dagger_offline2.e_trunk_max`); the schedule, the stops and the played epoch unchanged."""
    import torch

    from . import rb_dagger_offline2 as o2
    from . import rb_imitation as ri

    def losses(b: Mapping[str, list]) -> dict[str, Any]:
        return level_losses(sp, so, b)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    params = list(sp.parameters()) + list(so.parameters())
    opt = torch.optim.Adam(params, lr=ri.FIT["lr"])
    batch = ri.FIT["batch"]
    kinds = ("producer", "orderer")
    n = max(len(train[k]) for k in kinds)
    steps = max(1, n // batch)

    def evaluate() -> dict[str, float]:
        tot: dict[str, float] = {}
        m = max(len(held[k]) for k in kinds)
        hs = max(1, m // batch)
        with torch.no_grad():
            for s_ in range(hs):
                b = {k: held[k][s_ * len(held[k]) // hs:(s_ + 1) * len(held[k]) // hs] for k in kinds}
                for k, v in losses(b).items():
                    tot[k] = tot.get(k, 0.0) + float(v) / hs
        return tot

    def score(h: Sequence[Mapping[str, float]], e: int) -> float:
        return sum(h[e][k] / h[0][k] if h[0][k] > 0 else 1.0 for k in h[0]) / len(h[0])

    curve, heldc, offsets, states, lrs = [], [], [], [], []
    stop, ep, planned = None, 0, dg.EPOCHS["first"]
    probe_fs = [f for f, _ in (held["producer"] or train["producer"])[:dg.TRUNK_PROBE]]
    h0 = o2.e_trunk_max(sp, probe_fs)
    trunk = [h0]
    t0 = time.perf_counter()
    while ep < planned:
        lrs.append(ri.epoch_lr(ep, dg.EPOCHS["max"]))
        for grp in opt.param_groups:
            grp["lr"] = lrs[-1]
        idx = {k: rng.permutation(len(train[k])) for k in kinds}
        tot: dict[str, float] = {}
        probe: list = []
        for s_ in range(steps):
            b = {k: [train[k][int(i)] for i in idx[k][s_ * len(idx[k]) // steps:(s_ + 1) * len(idx[k]) // steps]]
                 for k in kinds}
            ri._SLOT_PROBE = probe
            try:
                ls = losses(b)
            finally:
                ri._SLOT_PROBE = None
            loss = sum(ls.values())
            if not getattr(loss, "requires_grad", False):
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, ri.FIT["clip"])
            opt.step()
            for k, v in ls.items():
                tot[k] = tot.get(k, 0.0) + float(v.detach()) / steps
        curve.append(tot)
        offsets.append(ri.slot_stats(probe)[0])
        states.append({"producer": {k: v.detach().clone() for k, v in sp.state_dict().items()},
                       "orderer": {k: v.detach().clone() for k, v in so.state_dict().items()}})
        stop = ri.diverged(curve, offsets)
        trunk.append(o2.e_trunk_max(sp, probe_fs))
        if stop is None and h0 > 0 and trunk[-1] > dg.TRUNK_STOP * h0:
            stop = {"epoch": len(curve), "trunk": True, "max_h": trunk[-1], "max_h_start": h0}
        if stop is not None:
            break
        heldc.append(evaluate())
        ep += 1
        if ep == planned and planned < dg.EPOCHS["max"] and len(heldc) >= 2 and \
                score(heldc, -2) - score(heldc, -1) > dg.EPOCHS["fall"] * score(heldc, -2):
            planned = min(dg.EPOCHS["max"], planned + dg.EPOCHS["more"])
    pick = ri.played_epoch(heldc) if heldc and stop is None else len(states) - 1
    sp.load_state_dict(states[pick]["producer"])
    so.load_state_dict(states[pick]["orderer"])
    still = (stop is None and len(heldc) >= 2 and len(heldc) == dg.EPOCHS["max"]
             and score(heldc, -2) - score(heldc, -1) > dg.EPOCHS["fall"] * score(heldc, -2))
    return {"epochs": len(curve), "played_epoch": pick + 1, "curve": curve, "heldout_curve": heldc, "epoch_lr": lrs,
            "slot_offset_median": offsets, "diverged": stop, "still_falling_at_max": still, "trunk_max_h": trunk,
            "steps_per_epoch": steps, "decisions": {k: len(train[k]) for k in kinds},
            "heldout_decisions": {k: len(held[k]) for k in kinds}, "seconds": round(time.perf_counter() - t0, 1)}


def b0_of(files: Sequence[tuple[str, Path, str]], held: set[str]) -> float:
    """Form B's start: log of the mean of L / m over round 0's training records (masked rows)."""
    tot, n = 0.0, 0
    for w, p, _d in files:
        if w in held:
            continue
        for _f, y in dg.load_records(p)["producer"]:
            mk = np.asarray(y["mask"]) > 0
            tot += float(np.asarray(y["level"], np.float64)[mk].sum())
            n += int(mk.sum())
    return math.log(max(tot / max(n, 1), math.exp(ETA_MIN)))


def start_check(forms: Mapping[str, tuple[Any, Any]], hold: Mapping[str, list], batch: int = 512) -> dict[str, Any]:
    """Ruling 60's start check per form on the held-out records: the gates and the orderer equal the base stack's;
    form A's ask (L-hat - p) equals the base stack's old-head ask (q_base), to float32."""
    import torch

    from . import rb_dagger_offline2 as o2
    from . import rb_imitation as ri
    from . import rb_student as st

    pm, om = ri.load_models(str(dg.base_models_path()))
    sp1, so1 = st.from_base(pm, om)
    out = {}
    for form, (sp, so) in forms.items():
        gd = qd = 0.0
        fs = [f for f, _ in hold["producer"]]
        with torch.no_grad():
            for i in range(0, len(fs), batch):
                ch = fs[i:i + batch]
                g2, raw, p, m = heads_batch(sp, ch)
                h, pooled, seg, _ = st.student_trunk_batch(sp1, ch)
                gd = max(gd, float((g2 - sp1.gates(pooled)).abs().max()) if g2.numel() else 0.0)
                if form == "A" and raw.shape[0]:
                    frac = torch.sigmoid(sp1.replenish(torch.cat([h["input"], pooled[seg["input"]]], 1))).squeeze(-1)
                    ask = np.maximum(0.0, sp.level_over_m(raw).numpy().astype(np.float64) * m - p)
                    qd = max(qd, float(np.abs(ask - frac.numpy().astype(np.float64) * m).max()))
        od = o2.start_check(sp, so, {"producer": [], "orderer": hold["orderer"]})["orderer_max_diff"]
        ok = gd <= 1e-5 and od <= 5e-5 and (form != "A" or qd <= 1e-3)
        out[form] = {"equal": ok, "gates_max_diff": gd, "orderer_max_diff": od,
                     "ask_max_diff_units": qd if form == "A" else None}
    return out


def run(out: Path, workers: int, n: int | None, n_v12: int | None, horizon: int, dry: bool,
        source_commit: str = "0" * 40) -> int:
    """The three phases, resumable on the same `out`; each gate stops the run with its doc."""
    import gc

    from ..eval import rb_teacher_read as tr
    from ..eval.events import rb_record as rr
    from . import rb_dagger_offline2 as o2
    from . import rb_imitation as ri

    out.mkdir(parents=True, exist_ok=True)
    stamps = {"start": time.time()}
    combo = tr.combination()
    segs = rr.Segments(out / "events", DATASET)
    doc: dict[str, Any] = {"format": FORMAT, "dry_run": dry, "source_commit": source_commit}

    def write(d: Mapping[str, Any]) -> None:
        """Every exit, a stop included: the dataset finished (its manifest) and verified, the stock per producer from
        the events (`stock_and_fill.sql`) on the gate's worlds, then the reading."""
        from ..eval.events import store

        man = segs.finish(source_commit)
        ver = store.verify(store.connect(), out / "events" / "dataset", man)
        d = dict(d) | {"events": {"manifest_sha256": store.manifest_sha256(man), "verify": ver or "MATCH"},
                       "stock": stock_report(out / "events" / "dataset", combo, horizon)}
        if ver:
            d |= {"status": "invalid", "invalid": list(d.get("invalid") or []) + [f"dataset: {x}" for x in ver]}
        (out / "reading.json").write_text(json.dumps(d | {"seconds": {k: round(v - stamps["start"], 1)
                                                                       for k, v in stamps.items()}},
                                                     indent=1, sort_keys=True, default=str) + "\n")

    def plays(name: str, jobs: Sequence[dict], stack: str) -> dict[str, Mapping[str, Any]]:
        path = out / "plays" / f"{name}.jsonl"
        done = {r["play_key"] for r in dg._read(path)}
        todo = [(j, stack, str(out), name) for j in jobs if play_key(name, stack, j) not in done]
        rows = dg._pool(play_row, todo, workers)
        dg._append(path, rows)
        segs.close([(int(r["es_episode_id"]), Path(r["es_work"])) for r in rows if Path(r["es_work"]).exists()]) \
            if rows else None
        return {_key(r): r for r in dg._read(path)}

    n_of: dict[str, Mapping[str, int]] = {}

    def rollouts(round_: int, beta: float, models: str | None) -> list[tuple[str, Path, str]]:
        js = train_jobs(round_, beta, models, combo, n, horizon)
        todo = [(j, str(out)) for j in js if not _rec_path(out, j).exists()]
        rows = dg._pool(record_and_save, todo, workers)
        dg._append(out / "rollout_rows.jsonl", rows)
        if rows:
            segs.close([(int(r["es_episode_id"]), Path(r["es_work"])) for r in rows])
        by_id = {r["job_id"]: r for r in dg._read(out / "rollout_rows.jsonl")}
        for j in js:
            n_of[str(_rec_path(out, j))] = by_id[j["job_id"]]["records"]
        drv = "base" if round_ == 0 and beta == 0.0 else "teacher" if round_ == 0 else f"r{round_}"
        return [(j["world"], _rec_path(out, j), drv) for j in js]

    # phase 0
    refs = references()
    v12 = v12_jobs(n_v12, horizon)
    lab = plays("labeller_v12", v12, "labeller")
    base_new = plays("base_v12", v12, "base")
    p0 = phase0_reading(lab, base_new, refs)
    doc["phase0"] = p0
    stamps["phase0"] = time.time()
    if p0["stop"] and not dry:
        write(doc | {"status": "stopped", "stop": p0["stop"]})
        return 3
    # phase 1: round 0, both forms, the gate
    files = rollouts(0, 0.0, None) + rollouts(0, 1.0, None)
    held = dg.heldout_worlds([{"world": w} for w, _p, _d in files])
    stamps["round0"] = time.time()
    forms_p = {f: out / "models" / f"s0{f}.pt" for f in FORMS}
    if not all(p.exists() for p in forms_p.values()):
        pm, om = ri.load_models(str(dg.base_models_path()))
        b0 = b0_of(files, held)
        forms = new_students(pm, om, [x for x in files if x[0] not in held], b0)
        copies = forms.pop("_copies")
        train, hold, counts = dg.aggregate([(w, p) for w, p, _d in files], held)
        doc["start_check"] = start_check(forms, hold)
        (out / "fits").mkdir(parents=True, exist_ok=True)
        (out / "fits" / "s0_start_check.json").write_text(json.dumps(doc["start_check"], indent=1, sort_keys=True,
                                                                     default=str) + "\n")
        bad = [f for f, v in doc["start_check"].items() if not v["equal"]]
        if bad and not dry:
            write(doc | {"status": "stopped", "stop": f"start check: forms {bad}"})
            return 4
        tags = o2.train_tags(files, n_of, held)
        fits = {}
        for f in FORMS:
            sp, so = forms[f]
            fr = fit_level(sp, so, train, hold) | {"counts": counts, "b0": b0, "copies": copies}
            fits[f] = fr
            fr["models_sha256"] = save_level(forms_p[f], sp, so)
            (out / "fits").mkdir(parents=True, exist_ok=True)
            (out / "fits" / f"s0{f}.json").write_text(json.dumps(fr, indent=1, sort_keys=True, default=str) + "\n")
        held_tags = [(w, d, fid) for fid, (w, p, d) in enumerate(files) if w in held
                     for _ in range(int(n_of[str(p)]["producer"]))]
        doc["offline"] = offline_report(forms, hold, held_tags)
        (out / "fits" / "s0_offline.json").write_text(json.dumps(doc["offline"], indent=1, sort_keys=True,
                                                                 default=str) + "\n")
        del train, hold, forms
        gc.collect()
    for name, f in (("start_check", "s0_start_check.json"), ("offline", "s0_offline.json")):  # a resume keeps them
        if name not in doc and (out / "fits" / f).exists():
            doc[name] = json.loads((out / "fits" / f).read_text())
    stamps["fit0"] = time.time()
    gj = gate_jobs(combo, horizon)
    base_gate = {k: v for k, v in base_new.items() if k in {_key(j) for j in gj}}
    base_gate |= plays("base_gate", [j for j in gj if _key(j) not in base_new], "base")
    studs = {f: plays(f"gate_s0{f}", gj, str(forms_p[f])) for f in FORMS}
    g = gate_reading(studs, base_gate)
    doc["gate"] = g
    stamps["gate"] = time.time()
    if g["stop"] and not dry:
        write(doc | {"status": "stopped", "stop": g["stop"]})
        return 3
    form = g["chosen"] or "A"
    doc["form"] = form
    # phase 2
    m = str(forms_p[form])
    reads = {"s0": dg.round_reading(plays("v12_s0", v12, m), base_new, lab)}
    for r in (1, 2):
        files += rollouts(r, dg.BETAS[r], m)
        mp = out / "models" / f"s{r}.pt"
        if not mp.exists():
            sp, so = load_level(m)
            held = dg.heldout_worlds([{"world": w} for w, _p, _d in files])
            train, hold, counts = dg.aggregate([(w, p) for w, p, _d in files], held)
            fr = fit_level(sp, so, train, hold) | {"counts": counts, "warm": m}
            fr["models_sha256"] = save_level(mp, sp, so)
            (out / "fits" / f"s{r}.json").write_text(json.dumps(fr, indent=1, sort_keys=True, default=str) + "\n")
            del train, hold
            gc.collect()
            if fr["diverged"]:
                write(doc | {"status": "stopped", "stop": f"s{r} diverged", "rounds": reads})
                return 3
        m = str(mp)
        reads[f"s{r}"] = dg.round_reading(plays(f"v12_s{r}", v12, m), base_new, lab)
        stamps[f"round{r}"] = time.time()
    r3 = dg.round3_due(reads["s1"]["closure"], reads["s2"]["closure"])
    final = dg.final_reading(reads, "s2", r3)
    R = r_rows(refs["members"])
    doc |= {"status": "valid" if not final["invalid"] else "invalid", "reading": final, "round3_due": r3["play"],
            "s2_vs_R": dg.paired(plays("v12_s2", v12, m), R, sorted(R)),
            "labeller_vs_R": dg.paired(lab, R, sorted(R))}
    stamps["end"] = time.time()
    write(doc)
    return 0 if doc["status"] == "valid" else 2


def recompute(out: Path) -> int:
    """Phase 0's reading, the gate and the students' reading rebuilt from the saved plays (`plays/*.jsonl`), compared
    with `reading.json`: MATCH 0 / MISMATCH 2."""
    old = json.loads((out / "reading.json").read_text())

    def rows(name: str) -> dict[str, Mapping[str, Any]]:
        return {_key(r): r for r in dg._read(out / "plays" / f"{name}.jsonl")}

    lab, base_new = rows("labeller_v12"), rows("base_v12")
    new: dict[str, Any] = {"phase0": phase0_reading(lab, base_new, references())}
    if "gate" in old:
        base_gate = {k: v for k, v in base_new.items() if k in old["gate"]["forms"][FORMS[0]]["ratio"]} | rows("base_gate")
        new["gate"] = gate_reading({f: rows(f"gate_s0{f}") for f in FORMS}, base_gate)
    if "reading" in old:
        reads = {k: dg.round_reading(rows(f"v12_{k}"), base_new, lab) for k in ("s0", "s1", "s2")}
        new["reading"] = dg.final_reading(reads, "s2", dg.round3_due(reads["s1"]["closure"], reads["s2"]["closure"]))
    same = all(json.dumps(new[k], sort_keys=True, default=str) == json.dumps(old.get(k), sort_keys=True, default=str)
               for k in new)
    print("MATCH" if same else f"MISMATCH {[k for k in new if json.dumps(new[k], sort_keys=True, default=str) != json.dumps(old.get(k), sort_keys=True, default=str)]}")
    return 0 if same else 2


def document() -> dict[str, Any]:
    from ..eval import rb_quantity_checks as qc
    from ..eval import rb_teacher_plan_copy as pc
    from . import rb_student_v2 as v2

    src = Path(__file__).read_text().splitlines()
    body = "\n".join(x for x in src if not x.startswith("PREREG_SHA256 = "))
    return {"format": "rb-prereg-dagger-level-v1", "driver": DRIVER, "ruling": "rebuild rulings 65-66 (the director)",
            "method": __doc__, "forms": list(FORMS), "gate_line": GATE_LINE, "gate_extra": GATE_EXTRA,
            "signal": SIGNAL, "dataset": DATASET, "eta": [ETA_MIN, ETA_MAX], "act_top": ACT_TOP,
            "label_ceil": LABEL_CEIL, "ceil_tol": CEIL_TOL,
            "columns": {"stock": COL_STOCK, "inbound": COL_INBOUND, "max_replenish": COL_MAXR},
            "betas": {str(k): v for k, v in dg.BETAS.items()}, "round3": dict(dg.ROUND3), "epochs": dict(dg.EPOCHS), "sample": dict(dg.SAMPLE),
            "price": PRICE, "record_s": RECORD_S, "load_s": LOAD_S, "fit_s": FIT_S, "fit_ratio": FIT_RATIO,
            "setup_s": SETUP_S, "stop_factor": STOP_FACTOR, "allowance_vcpu_h": ALLOWANCE, "copied": COPIED,
            "inputs": {EXP0166_ROWS: _sha(REPO / EXP0166_ROWS), EXP0164_BASE: _sha(REPO / EXP0164_BASE),
                       dg.BASE_MODELS: dg.BASE_MODELS_SHA256},
            "module_sha256": {"rb_quantity_checks": _sha(Path(qc.__file__)), "rb_teacher_plan_copy": _sha(Path(pc.__file__)),
                              "rb_student_v2": _sha(Path(v2.__file__)), "rb_dagger": _sha(Path(dg.__file__))},
            "x86": True, "source_sha256": hashlib.sha256(body.encode()).hexdigest()}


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


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("size", "run", "recompute", "freeze"), required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--type", default="ccx23", choices=tuple(TYPES))
    ap.add_argument("--source-commit", default="0" * 40)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worlds", type=int, help="dry run: the first n training worlds")
    ap.add_argument("--v12", type=int, help="dry run: the first n V-12 world-episodes")
    ap.add_argument("--horizon", type=int, default=HORIZON)
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    if not a.out_dir:
        print("[rb_dagger_level] refused: --out-dir is required", file=sys.stderr)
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
            problems = prereg_problems() + copied_problems()
            if a.worlds is not None or a.v12 is not None or a.horizon != HORIZON:
                problems.append("a filter needs --dry-run")
            if a.mode == "run" and len(a.source_commit) != 40:
                problems.append("a real run needs a 40-hex --source-commit")
            if platform.machine() not in ("x86_64", "AMD64"):
                problems.append(f"a real run needs an x86 host, got {platform.machine()}")
            if problems:
                raise ValueError("; ".join(problems))
        if a.mode == "size":
            plan = size_plan(a.type) | {"prereg_sha256": PREREG_SHA256}
            (out / "sizes.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
            print(json.dumps(plan))
            return exit_(0 if plan["run"] else 3)
        return exit_(run(out, a.workers, a.worlds, a.v12, a.horizon, a.dry_run, a.source_commit))
    except ValueError as exc:
        print(f"[rb_dagger_level] refused: {exc}", file=sys.stderr)
        return exit_(2, str(exc))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        exit_(1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["record_job", "policies", "heads_batch", "level_losses", "new_students", "phase0_reading", "gate_reading",
           "size_plan"]
