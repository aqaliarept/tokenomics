"""The forecast planner's T-world runs before the 3.2 form (rebuild-learned-stack task 3.1, ruling 23; notes/3.1.md R4-R6).

Three modes, each on T worlds only (`train.rb_worlds.train_list`), never V or the panel:
- `grid`: the 8 combinations of notes/3.1.md R4 (rule x H x w, gamma 0.9) and the reference R (`k5_rf5x` x
  `makeable_split` and x MWWk, the larger per world-episode) on every 12-producer T world, first episode, replicate 0,
  horizon 100. The choice (`choice.json`): the highest mean delivered units; a combination within 3 SE of it (paired per
  world-episode) ties, and among ties the simplest wins (`mean` before `periodic`, then H 5 before 8, then w 0.5
  before 0.9).
- `swap`: the swap table (ruling 23, the second loss) with the chosen combination on the same world-episodes: buying
  (planner P / reference K) x routing (P / reference R) x accept (P / R). Reference buying with the planner's routing
  plays `kbuy` (the reference's asks fixed in the program). `swap.json` reports each planner decision against the
  reference's under equal buying, paired per world-episode, flagged beyond 3 SE; the cell K|R|R must equal R's
  `makeable_split` rows.
- `timing`: at 42 producers, two T world-episodes, the chosen combination as `forecast`, `kbuy` and `future`, plus
  `visible` and the reference; seconds per episode for 3.2's size rule.
T-hard (ruling 24 and its addition, bd6720b8): `--t-subset hard:<rate>` plays R on every 12-producer T world first;
the T-hard worlds are T's `ws_loaded` worlds where `k5_rf5x` x `makeable_split` rejects at least `rate` of consumer
orders on the first episode. At least 12 of them decide the grid: fewer, and the run stops after that pass
(`hardness.json`, exit 4 `too_few_hard`), with no grid and no fallback to all of T. The grid chooses on T-hard and
reports the same table on every T world beside it (`table_all_t`).

The T worlds read are a pinned parameter (`--t-subset`, recorded in each mode's `spec.json`): `all` (every
12-producer T world), `family:<name>`, `list:<path>` (a JSON list of world ids, pinned by its sha256), or
`hard:<rate>` (above). `ceiling` (ruling 29 (B)): on the grid's T-hard world-episodes, `rb_teacher_future` at H 5
and H 8 and R's member observed for EXP-0156's chain (C_buy, C_all) -> `ceiling.json` (per world teacher - R, future -
teacher, C_buy - future, each over R; the replayed member must equal its grid row). Every row also carries `reported` (ruling 30's addition, never deciding; `CapacityProbe`): capacity at the end and
averaged, max capacity at the end, investments applied, restoration accept delay. `recompute` rebuilds `choice.json` /
`swap.json` / `timing.json` / `ceiling.json` from the rows (MATCH 0 / MISMATCH 2). Rows are
written as jobs complete, 12 producers first; a rerun on the same `--out-dir` plays only the missing jobs. Every mode
writes `<mode>.exit` last.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..env.decode import replenish_edge
from ..env.spaces import ACTION_LOGIT_BOUND as BOUND

FORMAT = "rb-teacher-grid-v1"
HORIZON = 100
GAMMA = 0.9
GRID = [(rule, h, w) for rule in ("mean", "periodic") for h in (5, 8) for w in (0.5, 0.9)]  # notes/3.1.md R4
REFS = ("makeable_split", "mww_keyed")
NOCAP = "nocap:"  # ADR-0074 (rebuild ruling 37): `ref:nocap:<orderer>` = `k5_rf5x_nocap` x the orderer, under `headroom`
RF3NOCAP = "rf3nocap:"  # rebuild ruling 43: `ref:rf3nocap:<orderer>` = `k5_rf3x_nocap` (no upgrade refusal) x the orderer
HEADROOM = "headroom"
FUTURE_H = 5  # ruling 37: `future` at H 5 under the setting; the ceiling's chain rows stand (not replayed)
INVEST_ARM = "invest:"  # stage B (rulings 41, 42, 46, 47): `invest:util|<rule>|<H>|<w>` / `invest:path|...`
HARD_MEMBER = "ref:makeable_split"  # ruling 24's addition: hardness = k5_rf5x x makeable_split's rejection rate
HARD_MIN = 12  # at least this many T-hard worlds decide the grid; fewer: exit 4, no grid, no fallback
TOO_FEW_HARD = 4
HARD_WANT = 16  # ruling 24: the extension stops at 16 T-hard worlds found (T's and its own) or EXTENSION_MAX played
EXT_BATCH = 4  # extension candidates per wave at least (wall time only; decisions read in draw order)
EXT_FILE, EXT_LOCK = "extension.json", "extension_lock.json"
FLOOR_SE = 3.0
CELLS = [(b, r, a) for b in "PK" for r in "PR" for a in "PR"]


def combo_arm(rule: str, h: int, w: float) -> str:
    return f"forecast|{rule}|{h}|{w}"


def simplicity(arm: str) -> tuple:
    _, rule, h, w = arm.split("|")
    return (("mean", "periodic").index(rule), int(h), float(w))


def _job(e: Any, horizon: int, arm: str, combo: str | None = None, bound: str | None = None) -> dict[str, Any]:
    from ..train import rb_imitation as ri

    j = ri._job(e, int(e.episode_seeds[0]), 0, horizon, "rb_imit_split", "teacher", None)
    return j | {"job_id": f"{arm}|{e.id}|{j['episode']}", "arm": arm, "combo": combo, "family": e.family} | (
        {"bound": bound} if bound else {})  # ADR-0074: the replenishment bound, on jobs of a `headroom` attempt only


class _Bounded:
    """A world entry whose configuration carries the replenishment bound (ADR-0074); `rb_imitation.make_env` (pinned)
    builds the env from it unchanged."""

    def __init__(self, entry: Any, bound: str | None, slots: Any = None) -> None:
        self._entry, self._bound, self._slots = entry, bound, slots

    def config(self) -> Any:
        from dataclasses import replace

        cfg = replace(self._entry.config(), replenish_bound=self._bound) if self._bound else self._entry.config()
        # the accept turn's slot counts (rebuild ruling 45), on jobs that carry them only
        return replace(cfg, accept_slots=tuple(self._slots)) if self._slots else cfg

    def __getattr__(self, name: str) -> Any:
        return getattr(self._entry, name)


def _env_for(job: Mapping[str, Any]) -> Any:
    """The job's env (`rb_imitation.make_env`), under the job's replenishment bound when it carries one."""
    from ..train import rb_imitation as ri

    entry = ri._entry(job)
    wrap = job.get("bound") or job.get("slots")
    return ri.make_env(_Bounded(entry, job.get("bound"), job.get("slots")) if wrap else entry, job["episode"],
                       job["replicate"], job["horizon"])


def _ref_policy(member: str) -> tuple[Any, str]:
    """`ref:<orderer>` -> (`k5_rf5x`, orderer); `ref:nocap:<orderer>` -> (`k5_rf5x_nocap`, orderer) (ADR-0074)."""
    from ..train import rb_imitation as ri
    from .baselines import K5_RF3X_NOCAP, K5_RF5X_NOCAP, producing_policy

    if member.startswith(RF3NOCAP):
        return producing_policy(K5_RF3X_NOCAP), member[len(RF3NOCAP):]
    if member.startswith(NOCAP):
        return producing_policy(K5_RF5X_NOCAP), member[len(NOCAP):]
    return producing_policy(ri.TEACHER_PRODUCER), member


def _edge(st: Mapping[str, Any]) -> dict[str, Any]:
    """ADR-0074's watch, on a row: the input asks decoded at the box's edge and their units (under `headroom` only)."""
    return {k: st[k] for k in ("replenish_edge_asks", "replenish_edge_units") if k in st}


def grid_bound(out: Path) -> str | None:
    """The attempt's replenishment bound, pinned in its grid spec (`replenish_bound`); None = today's (the cap)."""
    sp = out / "grid" / "spec.json"
    return json.loads(sp.read_text()).get("replenish_bound") if sp.exists() else None


class CapacityProbe:
    """Reported cells, never deciding (ruling 30's addition, ruling 31.3): per episode the producers' summed current
    and max capacity at reset and at the end, current capacity averaged over the played cycles, `r0_end` (the mean
    over producers of their mean over capacity types of min(1, current / max at reset): r with the denominator held
    at reset, so it equals r for a stack that never upgrades), the restorations / upgrades / inventory expansions
    applied, and each restoration order's accept delay (cycles from its placement to its first accepted unit).
    Read-only: it wraps the system's `complete_cycle` and each producer's `investment_completed` for the episode and
    changes no state. `attach` hooks the env's reset (exact); `wrap` hooks a policy's first call of an episode, for a
    path that builds its env out of reach (max at that call = max at reset; current may already carry a cycle-1
    capacity hit)."""

    def __init__(self) -> None:
        self._sys: Any = None

    def wrap(self, policy: Any) -> Any:
        def p(env: Any, agent: str) -> Any:
            if env.system is not self._sys:
                self._system(env.system)
            return policy(env, agent)
        return p

    def attach(self, env: Any) -> None:
        inner_reset = env.reset

        def reset(*args: Any, **kwargs: Any) -> Any:
            out = inner_reset(*args, **kwargs)
            self._system(env.system)
            return out

        env.reset = reset

    def _system(self, system: Any) -> None:
        from ..domain.requests import InvestmentType

        self._sys = system
        self.max0 = {pid: dict(p.max_capacities) for pid, p in system.producing_agents.items()}
        self.reset = (sum(sum(p.capacities.values()) for p in system.producing_agents.values()),
                      sum(sum(m.values()) for m in self.max0.values()))
        self.cur: list[int] = []
        self.applied = {k: 0 for k in ("restoration", "upgrade", "inventory_expansion")}
        # rebuild ruling 48: upgrades whose completion took ceil(d x max) past `restores` (restoration no longer covers
        # the decay; the domain's own arithmetic, as `rb_teacher_invest.upgrades_held` and rf5's refusal test it)
        self.past_sustainable = 0
        self.placed: dict[str, int] = {}
        self.delay: dict[str, int] = {}
        self.end: tuple[int, int] = (0, 0)
        inner = system.complete_cycle

        def complete_cycle() -> Any:
            c = int(system.cycle_counter)
            rest = {oid: o for oid, o in system.orders.items()
                    if o.investment_request is not None and o.investment_request.type == InvestmentType.RESTORATION}
            for oid in rest:
                self.placed.setdefault(str(oid), c)
            out = inner()
            for oid, o in rest.items():
                if o.accepted_qty and str(oid) not in self.delay:
                    self.delay[str(oid)] = c - self.placed[str(oid)]
            ps = system.producing_agents.values()
            self.end = (sum(sum(p.capacities.values()) for p in ps), sum(sum(p.max_capacities.values()) for p in ps))
            self.cur.append(self.end[0])
            return out

        system.complete_cycle = complete_cycle  # type: ignore[method-assign]
        for pa in system.producing_agents.values():
            ic = pa.investment_completed

            def investment_completed(*a: Any, _ic: Any = ic, _pa: Any = pa, **k: Any) -> Any:  # the domain's signature
                req = k["request"] if "request" in k else a[0]
                self.applied[req.type.name.lower()] += 1
                up, rs = _pa.upgrade, _pa.restoration
                if req.type.name.lower() == "upgrade" and up is not None and math.ceil(
                        _pa.degradation * (_pa.max_capacities[up.type] + up.increases) / 100) > (
                        rs.restores if rs is not None and rs.type == up.type else 0):
                    self.past_sustainable += 1
                return _ic(*a, **k)

            pa.investment_completed = investment_completed  # type: ignore[method-assign]

    def r0(self) -> float | None:
        """`r0_end`: the mean over producers of each producer's mean over its capacity types of min(1, current / max
        at reset); in today's one-type worlds it equals the mean over (producer, type) pairs."""
        per = []
        for pid, p in self._sys.producing_agents.items():
            terms = [min(1.0, p.capacities[ct] / m) for ct, m in self.max0[pid].items() if m > 0]
            if terms:
                per.append(sum(terms) / len(terms))
        return sum(per) / len(per) if per else None

    def debt(self, cycles: int = 20) -> dict[str, int]:
        """Rebuild ruling 48, every row: per producer and capacity type at the end, the excess decay max(0, ceil(d x max)
        - `restores`) (0 restores without a restoration of the type), and the working capacity projected `cycles` past
        the end under restoration alone, min(max, max(0, K + cycles x (`restores` - ceil(d x max)))); summed."""
        ex = proj = 0
        for p in self._sys.producing_agents.values():
            rs = p.restoration
            for ct, k in p.capacities.items():
                r = rs.restores if rs is not None and rs.type == ct else 0
                deg = p.degradation_for(ct)
                ex += max(0, deg - r)
                proj += min(p.max_capacities[ct], max(0, k + cycles * (r - deg)))
        return {"excess_decay_end": int(ex), "cap_projected_20": int(proj)}

    def cells(self) -> dict[str, Any]:
        d = list(self.delay.values())
        return {"cap_reset": self.reset[0], "cap_max_reset": self.reset[1], "r0_end": self.r0(),
                "cap_end": self.end[0], "cap_max_end": self.end[1],
                "cap_mean": round(sum(self.cur) / len(self.cur), 3) if self.cur else None,
                "applied": dict(self.applied), "upgrades_past_sustainable_max": int(self.past_sustainable),
                **self.debt(),
                "restoration_accept_delay": {"0": d.count(0), "1": d.count(1), "2": d.count(2),
                                             "more": sum(1 for x in d if x > 2),
                                             "never": len(self.placed) - len(d)}}


class LimitProbe:
    """The director's audit of implicit limits (2026-12-07), reported per world-episode and arm on a `headroom` attempt,
    never deciding: units the joint headroom rule cut from decoded asks; the largest bid list a producer saw at its
    accept turn, and the bids past the turn's slots (`turn_beyond_k`); the producers whose max capacity at the end
    reached 0.9 x the restoration-sustainable max (100 x `restores` / degradation %); the producers with max capacity
    <= 10 at reset and their share of the units made. Read-only: it wraps decode (the module attribute, restored by
    `close`), the accept policy and each producer's `produce` for the episode, and changes no state."""

    SMALL = 10  # max capacity at reset at most this: a "small" producer (the audit's cell d)
    NEAR = 0.9  # the share of the sustainable max that counts as reaching it (cell c)

    def __init__(self) -> None:
        self.cut = 0
        self.max_bids = 0
        self.max_res = 0  # ruling 41: the largest carried-reservation and pending-claim lists at an accept turn
        self.max_pend = 0
        self.made: dict[str, int] = {}
        self._sys: Any = None
        self._inner: Any = None

    def attach(self, env: Any) -> None:
        from ..env import aec_env as ae

        inner_reset = env.reset

        def reset(*args: Any, **kwargs: Any) -> Any:
            out = inner_reset(*args, **kwargs)
            self._system(env.system)
            return out

        env.reset = reset
        self._inner = ae.decode_producing

        def decode(spec: Any, action: Any, view: Any) -> Any:
            cmd = self._inner(spec, action, view)
            raw = np.asarray(action, dtype=np.float64)
            edge = replenish_edge(spec)
            want = sum(0 if raw[spec.input_index[x]] <= 0 else
                       int(round(min(float(raw[spec.input_index[x]]), edge) / BOUND * spec.max_replenish[view.id]))
                       for x in spec.producer_inputs[view.id])
            self.cut += want - sum(cmd.replenishments.values())
            return cmd

        ae.decode_producing = decode

    def close(self) -> None:
        from ..env import aec_env as ae

        if self._inner is not None:
            ae.decode_producing = self._inner
            self._inner = None

    def accept(self, policy: Any) -> Any:
        def a(env: Any, agent: str) -> Any:
            pid = env._role[agent][1]
            lists = env.system.producing_agents[pid].turn_lists()
            self.max_bids = max(self.max_bids, len(lists.bids))
            self.max_res = max(self.max_res, len(lists.reservations))
            self.max_pend = max(self.max_pend, len(lists.pending))
            return policy(env, agent)
        return a

    def _system(self, system: Any) -> None:
        self._sys = system
        self.max0 = {pid: sum(p.max_capacities.values()) for pid, p in system.producing_agents.items()}
        self.made = {pid: 0 for pid in system.producing_agents}
        for pid, p in system.producing_agents.items():
            inner = p.produce

            def produce(*args: Any, _inner: Any = inner, _pid: str = pid, **kwargs: Any) -> Any:
                res = _inner(*args, **kwargs)
                self.made[_pid] += sum(int(b.quantity) for b in res.completed)
                return res

            p.produce = produce

    def cells(self, env: Any) -> dict[str, Any]:
        sys_ = self._sys
        near = []
        for pid, p in sys_.producing_agents.items():
            r = p.restoration
            if r is None or not p.degradation:
                continue
            sustain = 100.0 * float(r.restores) / float(p.degradation)
            if float(p.max_capacities.get(r.type, 0)) >= self.NEAR * sustain:
                near.append(pid)
        small = sorted(pid for pid, m in self.max0.items() if m <= self.SMALL)
        made = sum(self.made.values())
        return {"headroom_cut_units": int(self.cut), "max_bid_list": int(self.max_bids),
                "max_reservation_list": int(self.max_res), "max_pending_list": int(self.max_pend),
                "turn_beyond_k": int(getattr(env, "turn_beyond_k", 0) or 0),
                "near_sustainable_max": {"producers": len(near), "of": len(sys_.producing_agents)},
                "small_at_reset": {"producers": len(small), "units_made_share":
                                   (sum(self.made[p] for p in small) / made) if made else None}}


def _cost_cap_counter(policy: Any) -> tuple[Any, dict[str, int]]:
    """The audit's D1, reported: per producer-cycle of a capped planner, whether its hidden cost cap (the planner's
    headroom cut to int(funding budget // `replenish_cost_per_unit`), `producer_planner._plan_replenishments`) lies below
    the inventory headroom (`below_headroom`) and whether its decoded asks then reach it (`binds`)."""
    from .baselines import planner_funding_budget

    c = {"producer_cycles": 0, "below_headroom": 0, "binds": 0}

    def p(env: Any, agent: str) -> Any:
        act = policy(env, agent)
        pid = env._role[agent][1]
        unit = env.spec_.producer_mechanics[pid].replenish_cost_per_unit
        if env.spec_.producer_inputs[pid]:
            c["producer_cycles"] += 1
            room = max(0, env.system.producing_agents[pid].headroom())
            if unit:
                cap = int(float(planner_funding_budget(env.system, pid)) // float(unit))
                if cap < room:
                    c["below_headroom"] += 1
                    raw = np.asarray(act, dtype=np.float64)
                    asked = sum(0 if raw[env.spec_.input_index[x]] <= 0 else int(round(
                        min(float(raw[env.spec_.input_index[x]]), replenish_edge(env.spec_)) / BOUND
                        * env.spec_.max_replenish[pid])) for x in env.spec_.producer_inputs[pid])
                    c["binds"] += int(asked >= cap)
        return act

    return p, c


def funnel_cells(env: Any, planned: Mapping[str, int] | None) -> dict[str, Any]:
    """Ruling 31.2, from the episode's event record (`env.event_log`, read-only): per recipe level of the buying
    producer (`fund_trace.producer_roles`) the input units planned (the teacher's asks of each cycle, None for a
    reference member) / asked (input orders placed) / funded (granted > 0) / accepted (accepted bids) / delivered,
    and per investment kind the orders placed / accepted (at least one accepted bid) / applied."""
    from ..domain import events as ev
    from .fund_trace import producer_roles

    roles = {str(k): v for k, v in producer_roles(env.system).items()}
    lv = {r: {"planned": 0 if planned is not None else None, "asked": 0, "funded": 0, "accepted": 0, "delivered": 0}
          for r in ("raw", "intermediate", "final")}
    inv = {k: {"placed": 0, "accepted": 0, "applied": 0} for k in ("restoration", "upgrade", "inventory_expansion")}
    for r, u in (planned or {}).items():
        lv[r]["planned"] += u
    repl: dict[str, tuple[str, int]] = {}
    invk: dict[str, str] = {}
    bids: dict[str, int] = {}
    inv_acc: set[str] = set()
    rows = [x for cyc in env.event_log for x in cyc]
    for x in rows:
        if isinstance(x, ev.OrderPlacedRow) and x.kind == "replenishment":
            repl[x.order_id] = (roles[str(x.owner)], int(x.quantity))
            lv[roles[str(x.owner)]]["asked"] += int(x.quantity)
        elif isinstance(x, ev.OrderPlacedRow) and x.kind == "investment":
            invk[x.order_id] = str(x.detail)
            inv[str(x.detail)]["placed"] += 1
        elif isinstance(x, ev.BidRoutedRow):
            bids[x.bid_key] = int(x.quantity)
    funded: set[str] = set()
    for x in rows:
        if isinstance(x, ev.FundGrantRow) and x.kind == "replenishment" and x.granted > 0 and x.order_id in repl:
            if x.order_id not in funded:
                funded.add(x.order_id)
                r, q = repl[x.order_id]
                lv[r]["funded"] += q
        elif isinstance(x, ev.BidOutcomeRow) and x.outcome == "accepted":
            if x.order_id in repl:
                lv[repl[x.order_id][0]]["accepted"] += bids.get(x.bid_key, 0)
            elif x.order_id in invk and x.order_id not in inv_acc:
                inv_acc.add(x.order_id)
                inv[invk[x.order_id]]["accepted"] += 1
        elif isinstance(x, ev.DeliveryRow) and x.order_id in repl:
            lv[repl[x.order_id][0]]["delivered"] += int(x.quantity)
        elif isinstance(x, ev.InvestmentAppliedRow):
            inv[x.investment_type]["applied"] += 1
    return {"levels": lv, "investments": inv}


def play_funnel(job: dict) -> dict[str, Any]:
    """Ruling 31.2: the job's inner arm (`funnel:<arm>`, the chosen setting or R's member) played as a recording
    system (`env.record_events`; every episode row equals the unrecorded one, ADR-0065), its row plus the funnel."""
    from ..env.producer_turns import default_accept_policy, default_fund_policy
    from ..train import rb_imitation as ri
    from .baselines import producing_policy
    from .rb_teacher import Teacher
    from .routing_audit import ordering_policy
    from .runner import run_episode

    inner = job["arm"].split(":", 1)[1]
    env = _env_for(job)
    env.record_events = True
    probe = CapacityProbe()
    probe.attach(env)
    planned: dict[str, int] | None = None
    clipped: dict[str, dict[str, int]] = {}  # the director's addition: units clipped between plan and order
    if inner.startswith("ref:"):
        p, orderer = _ref_policy(inner[4:])
        o, a = ordering_policy(orderer), default_accept_policy
    else:
        _, rule, h, w = inner.split("|")
        teacher = Teacher(mode="forecast", rule=rule, horizon=int(h), w_forecast=float(w), gamma=GAMMA)
        planned, seen = {}, set()

        def p(en: Any, agent: str) -> Any:
            plan = teacher.plan(en)
            if plan.cycle not in seen:  # the asks the plan places this cycle, by the buyer's recipe level
                from .fund_trace import producer_roles

                seen.add(plan.cycle)
                roles = {str(k): v for k, v in producer_roles(en.system).items()}
                for (b, _i), u in plan.asks.items():
                    planned[roles[str(b)]] = planned.get(roles[str(b)], 0) + int(u)
                    # the encode's min(1, q / max_r) (under `headroom`, ADR-0074: min(K, q / max_r))
                    over = max(0, int(u) - int(round(replenish_edge(en.spec_) / BOUND * en.spec_.max_replenish[b])))
                    if over:
                        c = clipped.setdefault(roles[str(b)], {"decoded": 0, "headroom_cut": 0, "raw_above_bound": 0})
                        c["over_max_replenish"] = c.get("over_max_replenish", 0) + over
            return teacher.producing(en, agent)

        o, a = teacher.ordering, teacher.accept
    from ..env import aec_env as ae
    from .fund_trace import producer_roles

    inner = ae.decode_producing

    def decode(spec: Any, action: Any, view: Any) -> Any:  # the director's addition: read at the decode step
        cmd = inner(spec, action, view)
        raw = np.asarray(action, dtype=np.float64)[:spec.num_inputs]
        max_r = spec.max_replenish[view.id]
        edge = replenish_edge(spec)  # ADR-0074: the box's edge, one max_replenish under today's bound
        want = [0 if raw[spec.input_index[x]] <= 0 else
                int(round(min(float(raw[spec.input_index[x]]), edge) / BOUND * max_r))
                for x in spec.producer_inputs[view.id]]  # after the edge clip, before the headroom rule
        cap_hit = sum(1 for x in spec.producer_inputs[view.id] if raw[spec.input_index[x]] > edge)
        role = producer_roles(env.system)[view.id]
        c = clipped.setdefault(role, {"decoded": 0, "headroom_cut": 0, "raw_above_bound": 0})
        c["decoded"] += sum(want)
        c["headroom_cut"] += sum(want) - sum(cmd.replenishments.values())
        c["raw_above_bound"] += cap_hit
        return cmd

    ae.decode_producing = decode
    t0 = time.perf_counter()
    try:
        run_episode(env, p, o, seed=job["episode"], action_seed=None, fund_policy=default_fund_policy,
                    accept_policy=a)
    finally:
        ae.decode_producing = inner
    st = env.episode_stats
    u = st["consumer_fulfilled_units"]
    return {"job_id": job["job_id"], "arm": job["arm"], "world": job["world"], "size": job["size"],
            "family": job["family"], "regime": job["regime"], "episode": job["episode"],
            "units": float(sum(u.values()) if isinstance(u, dict) else u), "dead": bool(st["dead"]),
            "r_end": st.get("r_end"), "held": st.get("holding_units_per_cycle"),
            "seconds": round(time.perf_counter() - t0, 3), "reported": probe.cells(),
            "funnel": funnel_cells(env, planned) | {"decode": clipped}} | _edge(st)


def funnel_jobs(out: Path, horizon: int, n: int | None = None) -> list[dict]:
    """Ruling 31.2, on the grid's T-hard world-episodes: the chosen setting and R's member, recorded (the choice the
    run was planned from, `played_choice`, so a choice re-derived later leaves its rows the plan's)."""
    doc = played_choice(out)
    rows = _read_sorted(out / "grid" / "rows.jsonl")
    keep = doc["kept_worlds"][:n] if n else doc["kept_worlds"]
    es = {e.id: e for e in t_worlds(12, None) + extension_worlds(out) if e.id in keep}
    js = []
    for wid in keep:
        e = es[wid]
        ref = r_member(rows, wid, int(e.episode_seeds[0]))
        js += [_job(e, horizon, "funnel:" + doc["chosen"], bound=grid_bound(out)),
               _job(e, horizon, "funnel:" + ref["arm"], bound=grid_bound(out))]
    return js


FUNNEL_SOURCES = {
    "planned": "the planner: its plan's asks of each cycle (`Plan.asks`), by the buyer's recipe level; None for R",
    "asked": "the event record: `order_placed` rows of kind replenishment (units)",
    "funded": "the event record: `fund_grant` rows of kind replenishment with granted > 0 (the order's units, once)",
    "accepted": "the event record: `bid_outcome` rows `accepted` of input orders, units from their `bid_routed` row",
    "delivered": "the event record: `delivery` rows of input orders (units)",
    "investments": "the event record: `order_placed` (placed), `bid_outcome` accepted (accepted, once per order), "
                   "`investment_applied` (applied), by investment kind",
    "decode": "read at the action's encode and decode (a read-only wrapper on `aec_env.decode_producing`): units the plan "
              "asked above `max_replenish` (`over_max_replenish`), units the decode produced before the headroom rule "
              "(`decoded`) and the units the headroom rule cut (`headroom_cut`), by the buyer's recipe level",
    "capacity": "`CapacityProbe` (read-only): r0_end, capacity and max at reset and at the end, investments applied",
    "twin": "every recorded play is checked against the same episode unrecorded: its grid row (units, death, r_end, "
            "held), one per world, so one per cell"}


def funnel_read(rows: Sequence[Mapping[str, Any]], grid_rows: Sequence[Mapping[str, Any]],
                choice_doc: Mapping[str, Any], compare: bool = True) -> dict[str, Any]:
    """Per world (never pooled, ruling 31.2): the chosen setting's and R's member's funnel and capacity cells; each
    recorded play must equal its grid row (units, death, r_end, held), else `neutral` is False."""
    # the decode counter (3360a37f) names its source only where the rows carry it: a funnel played before it (EXP-0159
    # attempt 3, 548f3293) keeps the sources it was read with, so its recompute still matches
    decoded = any("decode" in (r.get("funnel") or {}) for r in rows)
    out: dict[str, Any] = {"format": FORMAT + "-funnel", "chosen": choice_doc["chosen"], "worlds": {},
                           "neutral": True, "problems": [],
                           "sources": {k: v for k, v in FUNNEL_SOURCES.items() if k != "decode" or decoded}}
    for r in rows:
        inner = r["arm"].split(":", 1)[1]
        g = next((x for x in grid_rows if x["world"] == r["world"] and x["episode"] == r["episode"]
                  and x["arm"] == inner), None)
        if compare and (g is None or any(r[k] != g[k] for k in ("units", "dead", "r_end", "held"))):
            out["neutral"] = False
            out["problems"].append(f"{r['world']} {inner}: the recorded play differs from its grid row")
        cell = out["worlds"].setdefault(f"{r['world']}|{r['episode']}", {})
        cell["reference" if inner.startswith("ref:") else "teacher"] = {
            "arm": inner, "units": r["units"], "dead": r["dead"], "r_end": r["r_end"], "reported": r["reported"],
            "funnel": r["funnel"]}
    return out


def play(job: dict) -> dict[str, Any]:
    """One episode of one arm; the row: units, side effects, seconds, the planner's solve statistics and declines."""
    if job["arm"].startswith("funnel:"):
        return play_funnel(job)
    from ..env.producer_turns import default_accept_policy, default_fund_policy
    from ..train import rb_imitation as ri
    from .baselines import producing_policy
    from .rb_teacher import Teacher
    from .routing_audit import ordering_policy
    from .runner import run_episode

    env = _env_for(job)
    arm, teacher, obs = job["arm"], None, None
    if arm.startswith(("ceiling:", "kcheck:")):  # ruling 29 (B): R's member, observed for EXP-0156's chain; ruling 37:
        from . import plan_ceiling as pc  # R's capped member, observed for C_buy's purchases (ADR-0074's K check)

        p, o, a = producing_policy(ri.TEACHER_PRODUCER), ordering_policy(arm.split(":", 1)[1]), default_accept_policy
        obs = pc.PlanObserver()
        obs.attach(env)
    elif arm.startswith("ref:"):
        p, orderer = _ref_policy(arm[4:])
        o, a = ordering_policy(orderer), default_accept_policy
    else:
        kind = arm.split("|")[0]
        spec = (job["combo"] or arm).split("|")
        rule, h, w = (spec[1], int(spec[2]), float(spec[3])) if len(spec) == 4 else ("periodic", None, 0.5)
        if kind.startswith(INVEST_ARM):  # stage B: the teacher decides its investments (eval/rb_teacher_invest.py)
            from .rb_teacher_invest import FLOORED, InvestTeacher

            ik = kind[len(INVEST_ARM):]  # ruling 50: `utilg` / `pathg` = `util` / `path` with the restoration floor
            teacher = InvestTeacher(invest=FLOORED.get(ik, ik), rule=rule, horizon=h, w_forecast=w, gamma=GAMMA,
                                    floor=ik in FLOORED)
            p, o, a = teacher.producing, teacher.ordering, teacher.accept
        elif kind == "swap":
            _, buy, route, acc = arm.split("|")
            teacher = Teacher(mode="forecast" if buy == "P" else "kbuy", rule=rule, horizon=h, w_forecast=w, gamma=GAMMA)
            p = teacher.producing
            o = teacher.ordering if route == "P" else ordering_policy("makeable_split")
            a = teacher.accept if acc == "P" else default_accept_policy
        else:
            mode = {"forecast": "forecast", "kbuy": "kbuy", "future": "future", "visible": "visible"}[kind]
            teacher = Teacher(mode=mode, rule=rule, horizon=None if mode == "visible" else h, w_forecast=w, gamma=GAMMA)
            p, o, a = teacher.producing, teacher.ordering, teacher.accept
    probe = CapacityProbe()
    probe.attach(env)
    spend = None
    if job.get("spend"):  # stage B's read: the share of producers' budgets granted to investment orders (read-only)
        spend, o = _spend_probe(o)
    limits, cost = None, None
    if job.get("bound"):  # the director's audit of implicit limits (2026-12-07): reported on a `headroom` attempt
        limits = LimitProbe()
        limits.attach(env)
        a = limits.accept(a)
        if arm.startswith("ref:") and not arm.startswith((f"ref:{NOCAP}", f"ref:{RF3NOCAP}")):  # how often the capped member's cost cap
            p, cost = _cost_cap_counter(p)  # binds (ADR-0068 forbids it; k5_rf5x_nocap drops it)
    t0 = time.perf_counter()
    try:
        run_episode(env, p, o, seed=job["episode"], action_seed=None, fund_policy=default_fund_policy,
                    accept_policy=a)
    finally:
        if limits is not None:
            limits.close()
    st = env.episode_stats
    u = st["consumer_fulfilled_units"]
    row = {"job_id": job["job_id"], "arm": arm, "world": job["world"], "size": job["size"], "family": job["family"],
           "regime": job["regime"], "episode": job["episode"], "units": float(sum(u.values()) if isinstance(u, dict) else u),
           "dead": bool(st["dead"]), "r_end": st.get("r_end"), "held": st.get("holding_units_per_cycle"),
           "consumer_rejection_rate": st.get("consumer_rejection_rate"),
           "investment_rejection_rate": st.get("investment_rejection_rate"),
           "seconds": round(time.perf_counter() - t0, 3), "reported": probe.cells()} | _edge(st)
    if limits is not None:
        row["limits"] = limits.cells(env) | ({"cost_cap": cost} if cost is not None else {})
    if spend is not None:
        row["spend"] = dict(spend) | {"investment_share": spend["investment"] / spend["budget"] if spend["budget"]
                                      else None}
    if teacher is not None and hasattr(teacher, "placed"):
        row["placed"] = dict(teacher.placed)
        row["check_blocked"] = int(getattr(teacher, "check_blocked", 0))
        if getattr(teacher, "floor", False):  # ruling 50: restoration toggles by source
            row["restore_sources"] = dict(teacher.restore_src)
        if hasattr(teacher, "wanted"):  # ruling 50's report: orders planned at t in (0, 0.5], not placed
            row["wanted_not_placed"] = dict(teacher.wanted)
    if obs is not None and arm.startswith("kcheck:"):  # ADR-0074: K never binds C_buy (the ceiling's chain stands)
        from .c_buy_keys import bought_by_key, k_check
        from ..env.spaces import REPLENISH_SCALE_MAX

        t1 = time.perf_counter()
        play_ = obs.play()
        problems = list(obs.problems)
        if abs(play_.delivered - row["units"]) > 1e-9:
            problems.append(f"observer units {play_.delivered} != the episode's {row['units']}")
        value, bought = bought_by_key(obs.world, play_)
        row |= {"c_buy": value, "k_check": k_check(bought, env.spec_.max_replenish, REPLENISH_SCALE_MAX),
                "chain_s": round(time.perf_counter() - t1, 3), "problems": problems}
    elif obs is not None:
        from . import plan_ceiling as pc

        t1 = time.perf_counter()
        play_ = obs.play()
        c = pc.chain(obs.world, play_)
        problems = list(obs.problems) + list(c.problems)
        if abs(play_.delivered - row["units"]) > 1e-9:
            problems.append(f"observer units {play_.delivered} != the episode's {row['units']}")
        row |= {"bounds": {b: r.value for b, r in c.bounds.items()}, "status": {b: r.status for b, r in c.bounds.items()},
                "chain_s": round(time.perf_counter() - t1, 3), "problems": problems}
    if teacher is not None:
        row |= {"solve_s": round(sum(s["seconds"] for s in teacher.solves), 3),
                "unsolved": sum(1 for s in teacher.solves if s["status"] != "optimal"),
                "max_vars": max((s["variables"] for s in teacher.solves), default=0), "declines": dict(teacher.declines)}
    return row


# --- the readings ---


def _paired(a: Mapping[str, float], b: Mapping[str, float]) -> dict[str, Any]:
    keys = sorted(set(a) & set(b))
    d = [a[k] - b[k] for k in keys]
    n = len(d)
    if not n:
        return {"n": 0, "mean": None, "se": None}
    m = sum(d) / n
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n) if n > 1 else None
    return {"n": n, "mean": m, "se": se}


def _by_we(rows: Sequence[Mapping[str, Any]], arm: str, key: str = "units") -> dict[str, float]:
    return {f"{r['world']}|{r['episode']}": float(r[key] or 0.0) for r in rows if r["arm"] == arm}


def kept_worlds(rows: Sequence[Mapping[str, Any]], subset: str) -> list[str]:
    """The T worlds the readings use under `subset`, from the reference rows (every subset plays R on its worlds;
    `hard:<rate>` keeps a `ws_loaded` world when `k5_rf5x` x `makeable_split` rejects at least `rate` of consumer
    orders on its first episode, ruling 24's addition)."""
    worlds = sorted({r["world"] for r in rows if r["arm"].startswith("ref:")})
    if not subset.startswith("hard:"):
        return worlds
    rate = float(subset.split(":", 1)[1])
    return sorted(r["world"] for r in rows if r["arm"] == HARD_MEMBER and r.get("family") == "ws_loaded"
                  and float(r.get("consumer_rejection_rate") or 0.0) >= rate)


NEUTRAL_FIELDS = ("units", "dead", "r_end", "held", "consumer_rejection_rate", "investment_rejection_rate")


def capped_neutrality(rows: Sequence[Mapping[str, Any]], ref_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Rebuild ruling 37 step 2: the capped members' rows of a `headroom` run against the same jobs of a run under the
    cap (`--neutral-ref`), field by field (`NEUTRAL_FIELDS`); `holds` when every shared job is equal and at least one
    is shared."""
    ref = {x["job_id"]: x for x in ref_rows if x["arm"].startswith("ref:") and not x["arm"].startswith(f"ref:{NOCAP}")}
    mine = [x for x in rows if x["job_id"] in ref]
    diff = sorted(x["job_id"] for x in mine if any(x.get(k) != ref[x["job_id"]].get(k) for k in NEUTRAL_FIELDS))
    return {"n": len(mine), "equal": len(mine) - len(diff), "differ": diff[:20], "holds": bool(mine) and not diff}


RULE_R29, RULE_R34 = "r29", "r34"  # the tie rule's versions; a choice.json without `rule_version` was made under r29
RULE_TEXT = {
    RULE_R29: "highest mean units; within 3 SE of it (paired) ties; among ties a setting with no dead episode before "
              "one with, then mean < periodic, then H 5 < 8, then w 0.5 < 0.9 (ruling 29)",
    RULE_R34: "highest mean units; within 3 SE of it (paired) ties; among ties a setting with no dead episode before "
              "one with (ruling 29), then the most world-episodes ahead of R (ruling 34), then mean < periodic, then "
              "H 5 < 8, then w 0.5 < 0.9"}


def choice(rows: Sequence[Mapping[str, Any]], subset: str = "all", rule: str = RULE_R34) -> dict[str, Any]:
    """notes/3.1.md R4's rule, from the grid's rows, on the worlds `subset` keeps; under `hard:` the same table on
    every world played is reported beside it, never deciding."""
    kept = set(kept_worlds(rows, subset))
    decided = _choice_on([r for r in rows if r["world"] in kept], subset, kept, rule)
    if subset.startswith("hard:"):
        decided["table_all_t"] = _choice_on(rows, "all", set(kept_worlds(rows, "all")), rule)["table"]
    return decided


def _edge_sum(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """ADR-0074's watch summed over rows that carry it (a `headroom` run's): asks at the box's edge and their units,
    and the world-episodes with any; nothing for rows without it, so earlier reads derive unchanged."""
    if not any("replenish_edge_asks" in x for x in rows):
        return {}
    hit = sorted(f"{x['world']}|{x['episode']}" for x in rows if x.get("replenish_edge_asks"))
    return {"edge": {"asks": sum(int(x.get("replenish_edge_asks") or 0) for x in rows),
                     "units": sum(int(x.get("replenish_edge_units") or 0) for x in rows), "world_episodes": hit}}


def _choice_on(rows: Sequence[Mapping[str, Any]], subset: str, kept: set, rule: str = RULE_R34) -> dict[str, Any]:
    # R = the largest reference member per world-episode: the two capped `k5_rf5x` members, and under `headroom` the two
    # uncapped ones (ADR-0074, rebuild ruling 37)
    ref_arms = sorted({x["arm"] for x in rows if x["arm"].startswith("ref:")})
    refs = [_by_we(rows, a) for a in ref_arms]
    r = {k: max(x[k] for x in refs if k in x) for k in set().union(*refs)}
    arms = [combo_arm(*c) for c in GRID]
    mean = {a: (sum(v.values()) / len(v) if (v := _by_we(rows, a)) else None) for a in arms}
    played = [a for a in arms if mean[a] is not None]
    if not played:
        return {"format": FORMAT + "-choice", "chosen": None, "table": {}, "subset": subset, "kept_worlds": sorted(kept)}
    best = max(played, key=lambda a: (mean[a], -arms.index(a)))
    table = {}
    for a in arms:
        if mean[a] is None:
            table[a] = {"played": False}
            continue
        mine = [x for x in rows if x["arm"] == a]
        vs_best = _paired(_by_we(rows, a), _by_we(rows, best))
        tie = a == best or (vs_best["se"] is not None and vs_best["mean"] >= -FLOOR_SE * vs_best["se"])
        table[a] = {"mean_units": mean[a], "vs_best": vs_best, "ties_best": tie, "vs_R": _paired(_by_we(rows, a), r),
                    "deaths": sum(1 for x in mine if x["dead"]),
                    **({"ahead_of_R": sum(1 for k, u in _by_we(rows, a).items() if k in r and u > r[k])}
                       if rule == RULE_R34 else {}),
                    "held_mean": sum(float(x["held"] or 0) for x in mine) / len(mine),
                    "solve_s_mean": sum(float(x.get("solve_s") or 0) for x in mine) / len(mine),
                    "unsolved": sum(int(x.get("unsolved") or 0) for x in mine)} | _edge_sum(mine)
    # ruling 29 (8e7be2f9, amended after EXP-0159's data; ruling 26's licence reads deaths): among the ties a setting
    # with a dead episode loses to one without; ruling 34 (81e46bd7, the rule's last form, never amended again): then
    # the most world-episodes ahead of R; then the pinned order
    chosen = min((a for a in played if table[a]["ties_best"]),
                 key=lambda a: (table[a]["deaths"] > 0, -table[a].get("ahead_of_R", 0), simplicity(a)))
    return {"format": FORMAT + "-choice", "rule": RULE_TEXT[rule], "best": best, "chosen": chosen,
            "R_mean": sum(r.values()) / len(r) if r else None, "world_episodes": len(r), "table": table,
            "subset": subset, "kept_worlds": sorted(kept)} | (_refs_table(rows, ref_arms, r) if any(
                a.startswith(f"ref:{NOCAP}") for a in ref_arms) else {}) | (
                {"rule_version": rule} if rule != RULE_R29 else {})


def _refs_table(rows: Sequence[Mapping[str, Any]], ref_arms: Sequence[str], r: Mapping[str, float]) -> dict[str, Any]:
    """Under `headroom` (ADR-0074): each reference member's mean units, the world-episodes it sets R on (the first
    member name among ties, as `r_member`), deaths and its edge counts."""
    by = {a: _by_we(rows, a) for a in ref_arms}
    sets = {a: 0 for a in ref_arms}
    for k, top in r.items():
        sets[min(a for a in ref_arms if by[a].get(k) == top)] += 1
    return {"refs": {a: {"mean_units": sum(by[a].values()) / len(by[a]) if by[a] else None, "sets_R": sets[a],
                         "deaths": sum(1 for x in rows if x["arm"] == a and x["dead"])}
                     | _edge_sum([x for x in rows if x["arm"] == a]) for a in ref_arms}}


def swap_read(rows: Sequence[Mapping[str, Any]], ref_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Each planner decision against the reference's under equal buying (paired per world-episode, 3 SE)."""
    cell = {c: _by_we(rows, "swap|" + "|".join(c)) for c in CELLS}
    held = {c: _by_we(rows, "swap|" + "|".join(c), "held") for c in CELLS}
    out: dict[str, Any] = {"format": FORMAT + "-swap", "cells": {}, "comparisons": [], "losing": []}
    for c in CELLS:
        v = cell[c]
        out["cells"]["|".join(c)] = {"n": len(v), "mean_units": sum(v.values()) / len(v) if v else None,
                                     "held_mean": sum(held[c].values()) / len(held[c]) if held[c] else None}
    for b in "PK":
        for fixed in "PR":
            for what, pc, rc in (("routing", (b, "P", fixed), (b, "R", fixed)),
                                 ("accept", (b, fixed, "P"), (b, fixed, "R"))):
                d = _paired(cell[pc], cell[rc])
                loses = d["se"] is not None and d["mean"] < -FLOOR_SE * d["se"]
                entry = {"buying": b, "decision": what, "other_fixed": fixed, "planner": "|".join(pc),
                         "reference": "|".join(rc), **d, "planner_loses": loses}
                out["comparisons"].append(entry)
                if loses:
                    out["losing"].append(entry)
    ref = _by_we(ref_rows, "ref:makeable_split")
    krr = cell[("K", "R", "R")]
    eq = {"n": len(krr), "equal": sum(1 for k in krr if k in ref and ref[k] == krr[k])}
    eq["holds"] = bool(krr) and eq["equal"] == eq["n"]  # the swap is invalid unless K|R|R is R everywhere
    out["K|R|R_equals_R_makeable_split"] = eq
    return out


def timing_read(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"format": FORMAT + "-timing", "arms": {}}
    for arm in sorted({r["arm"] for r in rows}):
        mine = [r for r in rows if r["arm"] == arm]
        out["arms"][arm] = {"episodes": len(mine), "seconds": [r["seconds"] for r in mine],
                            "max_vars": max((int(r.get("max_vars") or 0) for r in mine), default=0),
                            "units": [r["units"] for r in mine]}
    return out


# --- jobs and the runner ---


# --- the T-hard extension (ruling 24, the superviser's step of 2026-12-02) ---


def extend(out: Path, *, workers: int, horizon: int, rate: float, found_in_t: int, max_extra: int, want: int,
           log: Any = print) -> list[Any]:
    """T's `ws_loaded` 12-producer streams continued (`rb_worlds.extension_draws`: beyond T's draws, two calm to one
    shocked): each candidate's first `rb-train` episode played by k5_rf5x x makeable_split, kept at `rate` consumer
    rejection or more, in waves, decisions read in draw order, until `want` T-hard worlds are found (T's `found_in_t`
    and the kept candidates) or `max_extra` candidates are played. Every candidate is checked against the reserved
    union (all sources but its own pool's) before anything plays. The kept worlds join T in the locked
    `extension.json`; `train_list` is unchanged (1.3's T is pinned)."""
    from ..train import rb_worlds as rw
    from ..train.order_es_worlds import every_reserved_seeds

    d = out / "extension"
    d.mkdir(parents=True, exist_ok=True)
    pool = rw.extension_draws()[:max_extra]
    entries = {rw.world_id("t", "ws_loaded", 12, r, x.index): rw.entry(rw.TRAIN_ATLAS, "ws_loaded", 12, r, x)
               for r, x in pool}
    reserved = {sd: src for src, seeds in every_reserved_seeds().items() if src != rw.TRAIN_EXTENSION_SOURCE
                for sd in seeds}
    for e in entries.values():
        rw._check(e, reserved, "T-hard extension candidate")
    order = list(entries)
    rows_path = d / "rows.jsonl"

    def decided() -> dict[str, float]:
        return {r["world"]: float(r.get("consumer_rejection_rate") or 0.0) for r in _read_sorted(rows_path)
                if r["arm"] == HARD_MEMBER}

    while True:
        dec = decided()
        prefix = []
        for w in order:
            if w not in dec:
                break
            prefix.append(w)
        found = found_in_t + sum(dec[w] >= rate for w in prefix)
        if found >= want or len(prefix) >= len(order):
            break
        todo = [w for w in order[len(prefix):] if w not in dec][:max(EXT_BATCH, 2 * (want - found))]
        log(f"[rb_teacher_grid] T-hard extension wave: {len(todo)} candidates ({found} found)")
        _run([_job(entries[w], horizon, HARD_MEMBER) for w in todo], workers, rows_path)
    used, n = [], found_in_t
    for w in prefix:
        if n >= want:
            break
        used.append(w)
        n += dec[w] >= rate
    kept = [w for w in used if dec[w] >= rate]
    doc = {"format": FORMAT + "-extension", "rate": rate, "member": HARD_MEMBER, "found_in_t": found_in_t,
           "want": want, "max_extra": max_extra, "order": "2 calm : 1 shocked, draw order beyond T's draws",
           "played": [{"world": w, "rejection_rate": dec[w]} for w in order if w in dec], "used": used, "kept": kept,
           "entries": [entries[w].to_dict() | {"fund_mechanism": entries[w].fund_mechanism,
                                               "partial_delivery": entries[w].partial_delivery} for w in kept]}
    text = (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode()
    digest = hashlib.sha256(text).hexdigest()
    lock = d / EXT_LOCK
    if lock.exists():
        if json.loads(lock.read_text())["sha256"] != digest:
            raise ValueError(f"{lock} locks another extension; refusing to overwrite")
    else:
        (d / EXT_FILE).write_bytes(text)
        lock.write_text(json.dumps({"sha256": digest, "locked_at": datetime.now(timezone.utc).isoformat()}) + "\n")
    log(f"[rb_teacher_grid] T-hard extension {digest[:12]}: {len(kept)} kept of {len(used)} used "
        f"({len(doc['played'])} played)")
    return [_entry_of(e) for e in doc["entries"]]


def _entry_of(d: Mapping[str, Any]) -> Any:
    from dataclasses import replace

    from .registry import WorldEntry

    return replace(WorldEntry.from_dict(d), fund_mechanism=d.get("fund_mechanism"),
                   partial_delivery=d.get("partial_delivery"))


def extension_worlds(out: Path) -> list[Any]:
    """The locked extension's kept worlds (none when the run has no extension)."""
    p, lock = out / "extension" / EXT_FILE, out / "extension" / EXT_LOCK
    if not p.exists():
        return []
    if not lock.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != json.loads(lock.read_text())["sha256"]:
        raise ValueError(f"{p} is not the locked extension")
    return [_entry_of(e) for e in json.loads(p.read_text())["entries"]]


def extension_problems(out: Path) -> list[str]:
    """Recompute's re-check: the lock, each decision against its row, and the kept list read in draw order."""
    p = out / "extension" / EXT_FILE
    if not p.exists():
        return []
    try:
        extension_worlds(out)
    except ValueError as exc:
        return [str(exc)]
    doc = json.loads(p.read_text())
    rows = {r["world"]: float(r.get("consumer_rejection_rate") or 0.0)
            for r in _read_sorted(out / "extension" / "rows.jsonl") if r["arm"] == HARD_MEMBER}
    bad = [f"{x['world']}: recorded {x['rejection_rate']}, row {rows.get(x['world'])}" for x in doc["played"]
           if rows.get(x["world"]) != x["rejection_rate"]]
    n, want_kept = doc["found_in_t"], []
    for w in doc["used"]:
        if rows.get(w, 0.0) >= doc["rate"]:
            want_kept.append(w)
        n += rows.get(w, 0.0) >= doc["rate"]
    if want_kept != doc["kept"]:
        bad.append("the kept list is not the decisions in draw order")
    return bad


def t_worlds(size: int, n: int | None, subset: str = "all") -> list[Any]:
    """The T worlds of a size; `family:` and `list:` subsets filter here (`hard:` filters on R's rows, `kept_worlds`)."""
    from ..train import rb_worlds as rw

    es = [e for e in rw.train_list() if e.size == size]
    if subset.startswith("family:"):
        es = [e for e in es if e.family == subset.split(":", 1)[1]]
    elif subset.startswith("list:"):
        ids = set(json.loads(Path(subset.split(":", 1)[1]).read_text()))
        es = [e for e in es if e.id in ids]
    elif subset != "all" and not subset.startswith("hard:"):
        raise ValueError(f"unknown --t-subset {subset!r}")
    return es[:n] if n else es


AS_RUN = "choice_as_run.json"


def played_choice(out: Path) -> dict[str, Any]:
    """The choice the swap and the timing were planned from: `grid/choice.json`, or, once a choice has been
    re-derived from the recorded rows under an amended rule (ruling 29), the as-run choice kept beside it
    (`grid/choice_as_run.json`), so their recorded rows stay the plan's."""
    p = out / "grid" / AS_RUN
    return json.loads((p if p.exists() else out / "grid" / "choice.json").read_text())


def jobs_for(mode: str, out: Path, n: int | None, horizon: int, n42: int, subset: str = "all",
             refs_only: bool = False) -> list[dict]:
    bound = grid_bound(out)  # ADR-0074: every job of a `headroom` attempt carries it
    if mode == "grid":
        es = t_worlds(12, n, subset) + extension_worlds(out)  # the extension's kept worlds join T (ruling 24)
        refs = [f"ref:{o}" for o in REFS] + ([f"ref:{NOCAP}{o}" for o in REFS] if bound == HEADROOM else [])
        js = [_job(e, horizon, r, bound=bound) for e in es for r in refs]  # ruling 37: R = the capped and uncapped
        if refs_only:
            return js
        # every combination on every T world: the choice reads T-hard, the all-T table is reported beside it
        return js + [_job(e, horizon, combo_arm(*c), bound=bound) for e in es for c in GRID]
    if mode == "ceiling":
        return ceiling_jobs(out, horizon, n)
    if mode == "funnel":
        return funnel_jobs(out, horizon, n)
    if mode == "future":
        return future_jobs(out, horizon, n)
    if mode == "invest":
        return invest_jobs(out, horizon, n)
    if mode == "invest2":
        return invest2_jobs(out, horizon, n)
    doc = played_choice(out)
    ch = doc["chosen"]
    if ch is None:
        raise ValueError("the grid chose nothing")
    if mode == "swap":
        keep = set(doc["kept_worlds"])
        return [_job(e, horizon, "swap|" + "|".join(c), ch, bound) for e in t_worlds(12, n) + extension_worlds(out)
                if e.id in keep  # the grid's
                for c in CELLS]
    seen: dict[str, Any] = {}
    for e in t_worlds(42, None):
        seen.setdefault(e.family, e)
    es = list(seen.values())[:n42]
    _, rule, h, w = ch.split("|")
    return [_job(e, horizon, arm, ch, bound) for e in es
            for arm in (ch, f"kbuy|{rule}|{h}|{w}", f"future|{rule}|{h}|{w}", "visible", "ref:makeable_split")]


CEILING_H = (5, 8, 16, 32)  # ruling 29 (B): the grid's horizons; ruling 31.1: also 16 and 32
H32_LIMIT_S = 600  # ruling 31.1: H 32 is dropped when its timed episode takes longer than 10 minutes
H32_FILE = "h32.json"  # the timed H 32 episode and the decision, written before any other H 32 job


def r_member(rows: Sequence[Mapping[str, Any]], world: str, episode: int, capped: bool = False) -> dict[str, Any]:
    """The reference row that sets R on a world-episode: the larger units, the first member name among ties (as
    `plan_ceiling_read.play_world`); `capped`: among the capped members only (ADR-0074)."""
    refs = [r for r in rows if r["world"] == world and r["episode"] == episode and r["arm"].startswith("ref:")
            and not (capped and r["arm"].startswith(f"ref:{NOCAP}"))]
    top = max(r["units"] for r in refs)
    return min((r for r in refs if r["units"] == top), key=lambda r: r["arm"])


def ceiling_jobs(out: Path, horizon: int, n: int | None = None) -> list[dict]:
    """Ruling 29 (B), on the grid's T-hard world-episodes: `rb_teacher_future` at H 5 and H 8 (the chosen
    combination's rule and weight) and R's member observed for EXP-0156's chain (C_buy, C_all); the choice is the
    one the run was planned from (`played_choice`)."""
    doc = played_choice(out)
    _, rule, _h, w = doc["chosen"].split("|")
    rows = _read_sorted(out / "grid" / "rows.jsonl")
    keep = doc["kept_worlds"][:n] if n else doc["kept_worlds"]
    es = {e.id: e for e in t_worlds(12, None) + extension_worlds(out) if e.id in keep}
    js = []
    for wid in keep:
        e = es[wid]
        ref = r_member(rows, wid, int(e.episode_seeds[0]))
        js.append(_job(e, horizon, "ceiling:" + ref["arm"][4:], bound=grid_bound(out)))
        js += [_job(e, horizon, f"future|{rule}|{h}|{w}", f"future|{rule}|{h}|{w}", grid_bound(out))
               for h in ceiling_hs(out)]
    h32 = out / "ceiling" / H32_FILE
    if h32.exists() and json.loads(h32.read_text())["dropped"]:  # ruling 31.1: only the timed H 32 episode stays
        timed = json.loads(h32.read_text())["job_id"]
        js = [j for j in js if not j["arm"].startswith(f"future|{rule}|32|") or j["job_id"] == timed]
    return js


def _spend_probe(policy: Any) -> tuple[dict[str, float], Any]:
    """Stage B's read, reported: at each cycle's first ordering call the fund step has run; the budgets set for the
    cycle (`producer_budgets`) and the tokens granted to investment orders and to input orders (`last_budget_grants`),
    summed over the episode. Read-only; a system without a budget-first mechanism records nothing."""
    acc = {"budget": 0.0, "investment": 0.0, "input": 0.0, "cycles": 0}
    seen: set[tuple[int, int]] = set()

    def o(env: Any, agent: str) -> Any:
        sysm = env.system
        key = (id(sysm), int(sysm.cycle_counter))
        if key not in seen and hasattr(sysm, "producer_budgets"):
            seen.add(key)
            acc["cycles"] += 1
            acc["budget"] += float(sum(sysm.producer_budgets().values()))
            for oid, tok in (getattr(sysm, "last_budget_grants", None) or {}).items():
                od = sysm.orders.get(oid)
                if od is not None and od.kind() in ("investment", "replenishment"):
                    acc["investment" if od.kind() == "investment" else "input"] += float(tok)
        return policy(env, agent)

    return acc, o


def invest_jobs(out: Path, horizon: int, n: int | None = None) -> list[dict]:
    """Stage B (rulings 42, 46, 47) on the grid's attempt: on the T-hard world-episodes the present teacher (the
    chosen setting, replayed: its row must equal its grid row), `invest:util` and `invest:path` (the path form, reported,
    T-hard only); on the rest of T `invest:util` (reported). Every job records the budget shares (`spend`)."""
    doc = played_choice(out)
    ch = doc["chosen"]
    _, rule, h, w = ch.split("|")
    keep = doc["kept_worlds"][:n] if n else doc["kept_worlds"]
    es = t_worlds(12, None) + extension_worlds(out)
    util, path = f"{INVEST_ARM}util|{rule}|{h}|{w}", f"{INVEST_ARM}path|{rule}|{h}|{w}"
    debt = f"{INVEST_ARM}debt|{rule}|{h}|{w}"  # ruling 48: T-hard only, reported, never promoted
    js = []
    for e in es:
        if e.id in keep:
            js += [_job(e, horizon, a, a, grid_bound(out)) for a in (ch, util, path, debt)]
            # ruling 48: R's members replayed too (their grid rows predate the end statistics), equal to their grid rows
            js += [_job(e, horizon, r, bound=grid_bound(out)) for r in [f"ref:{o}" for o in REFS] +
                   [f"ref:{NOCAP}{o}" for o in REFS]]
        elif n is None:
            js.append(_job(e, horizon, util, util, grid_bound(out)))
    return [j | {"spend": True} for j in js]


def invest_read(rows: Sequence[Mapping[str, Any]], grid_rows: Sequence[Mapping[str, Any]],
                choice_doc: Mapping[str, Any], compare: bool = True) -> dict[str, Any]:
    """Stage B's reading (ruling 41 item 3, ruling 42; pinned here before the run): on the T-hard world-episodes d =
    `invest:util` - the present teacher per world; `ahead` when d > 3 SE over worlds, the working capacity at the end
    not lower (the plain mean over worlds of util / present >= 1; the mean with each ratio capped at 1 reported) and
    deaths not worse; else `not_ahead`. A promoted teacher gets its own read on V (ruling 41). `neutral`: each replayed
    present-teacher row equals its grid row. Reported per world: units of util, path, the present teacher and R;
    restorations and upgrades applied beside R's member's; the share of budgets granted to investments; working capacity
    at the end against R's member's and the present teacher's; on the rest of T util / the present teacher.
    Ruling 48: `invest:debt` (T-hard, reported, never promoted) beside them; every arm's and R's working capacity and max
    at the end, excess decay and working capacity projected 20 cycles past the end under restoration alone, with its
    ratio to R's member's; a `util` or `path` row with an upgrade completed past the sustainable max is invalid (the
    read is then `invalid`)."""
    from statistics import fmean, stdev

    ch = choice_doc["chosen"]
    keep = set(choice_doc["kept_worlds"])
    by: dict[tuple[str, int], dict[str, Mapping[str, Any]]] = {}
    for r in rows:
        by.setdefault((r["world"], r["episode"]), {})[r["arm"]] = r
    out: dict[str, Any] = {"format": FORMAT + "-invest", "chosen": ch, "worlds": {}, "rest_of_t": {}, "neutral": True,
                           "problems": [], "invalid": []}

    def end(r: Mapping[str, Any] | None, rr: Mapping[str, Any]) -> dict[str, Any] | None:
        """Ruling 48's end statistics of a row, the projection's ratio to R's member's."""
        if r is None:
            return None
        rep_, rrep = r.get("reported") or {}, rr.get("reported") or {}
        return {"cap_end": rep_.get("cap_end"), "cap_max_end": rep_.get("cap_max_end"),
                "excess_decay_end": rep_.get("excess_decay_end"), "cap_projected_20": rep_.get("cap_projected_20"),
                "projected_over_R": ratio(rep_.get("cap_projected_20"), rrep.get("cap_projected_20")),
                "upgrades_past_sustainable_max": rep_.get("upgrades_past_sustainable_max")}

    def grid(w: str, ep: int, arm: str) -> Mapping[str, Any] | None:
        return next((x for x in grid_rows if x["world"] == w and x["episode"] == ep and x["arm"] == arm), None)

    def cap(r: Mapping[str, Any] | None) -> float | None:
        return (r.get("reported") or {}).get("cap_end") if r else None

    def ratio(x: float | None, y: float | None) -> float | None:
        return None if x is None or y is None else (1.0 if y == 0 else x / y)

    ds, caps, deaths = [], [], {"util": 0, "present": 0}
    for (w, ep), arms in sorted(by.items()):
        util = next((r for a, r in arms.items() if a.startswith(f"{INVEST_ARM}util")), None)
        if util is None:
            continue
        for a, r in arms.items():  # ruling 48: the held arms must not complete an upgrade past the sustainable max
            if a.startswith((f"{INVEST_ARM}util", f"{INVEST_ARM}path")) and \
                    int((r.get("reported") or {}).get("upgrades_past_sustainable_max") or 0) > 0:
                out["invalid"].append(f"{w}|{ep} {a}: an upgrade completed past the sustainable max")
        present_grid = grid(w, ep, ch)
        if w in keep:
            pres = arms.get(ch)
            path = next((r for a, r in arms.items() if a.startswith(f"{INVEST_ARM}path")), None)
            debt = next((r for a, r in arms.items() if a.startswith(f"{INVEST_ARM}debt")), None)
            if compare and (pres is None or present_grid is None or any(pres[k] != present_grid[k] for k in (
                    "units", "dead", "r_end", "held"))):
                out["neutral"] = False
                out["problems"].append(f"{w}|{ep}: the replayed present teacher differs from its grid row")
            rr = r_member(grid_rows, w, ep)
            rr_play = arms.get(rr["arm"], rr)  # R's member as replayed here (the end statistics), its grid row else
            for a, r in arms.items():
                g = grid(w, ep, a) if a.startswith("ref:") else None
                if compare and g is not None and any(r[k] != g[k] for k in ("units", "dead", "r_end", "held")):
                    out["neutral"] = False
                    out["problems"].append(f"{w}|{ep} {a}: the replayed member differs from its grid row")
            d = util["units"] - pres["units"] if pres else None
            c = ratio(cap(util), cap(pres))
            if d is not None:
                ds.append(d)
            if c is not None:
                caps.append(c)
            deaths["util"] += bool(util["dead"])
            deaths["present"] += bool(pres and pres["dead"])
            out["worlds"][f"{w}|{ep}"] = {
                "util": util["units"], "path": path and path["units"], "debt": debt and debt["units"],
                "present": pres and pres["units"],
                "end": {"util": end(util, rr_play), "path": end(path, rr_play), "debt": end(debt, rr_play),
                        "present": end(pres, rr_play), "R": end(rr_play, rr_play)},
                "R": rr["units"], "r_member": rr["arm"], "d": d,
                "upgrades_past_sustainable_max": {
                    "util": (util.get("reported") or {}).get("upgrades_past_sustainable_max"),
                    "path": path and (path.get("reported") or {}).get("upgrades_past_sustainable_max"),
                    "present": pres and (pres.get("reported") or {}).get("upgrades_past_sustainable_max"),
                    "R": (rr.get("reported") or {}).get("upgrades_past_sustainable_max")},
                "applied": {"util": (util.get("reported") or {}).get("applied"),
                            "path": path and (path.get("reported") or {}).get("applied"),
                            "present": pres and (pres.get("reported") or {}).get("applied"),
                            "R": (rr.get("reported") or {}).get("applied")},
                "investment_share": {"util": (util.get("spend") or {}).get("investment_share"),
                                     "path": path and (path.get("spend") or {}).get("investment_share"),
                                     "present": pres and (pres.get("spend") or {}).get("investment_share")},
                "cap_end_over_present": c, "cap_end_over_R": ratio(cap(util), cap(rr_play)),
                "placed": util.get("placed"), "dead": {"util": util["dead"], "present": pres and pres["dead"]}}
        else:
            out["rest_of_t"][f"{w}|{ep}"] = {"util": util["units"], "present": present_grid and present_grid["units"],
                                             "ratio": ratio(util["units"], present_grid and present_grid["units"]),
                                             "end": end(util, r_member(grid_rows, w, ep))}
    n = len(ds)
    se = stdev(ds) / n ** 0.5 if n >= 2 else None
    d = fmean(ds) if ds else None
    cap_plain = fmean(caps) if caps else None
    cap_capped = fmean(min(1.0, c) for c in caps) if caps else None
    clauses = {"d > 3 SE": se is not None and d > FLOOR_SE * se,
               "working capacity not lower (plain mean of ratios >= 1)": cap_plain is not None and cap_plain >= 1.0,
               "deaths not worse": deaths["util"] <= deaths["present"]}
    rest = [v["ratio"] for v in out["rest_of_t"].values() if v["ratio"] is not None]
    out |= {"reading": "invalid" if out["invalid"] else ("ahead" if all(clauses.values()) else "not_ahead"),
            "failing": [k for k, ok in clauses.items() if not ok], "world_episodes": n, "d": d, "se": se,
            "floor": FLOOR_SE * se if se is not None else None, "cap_end_over_present": {"plain_mean": cap_plain,
                                                                                         "capped_mean": cap_capped},
            "deaths": deaths, "worlds_ahead": sum(x > 0 for x in ds),
            "rest_of_t_ratio_mean": fmean(rest) if rest else None,
            "leads_to": "promoted (ruling 34's rule): its own read on V (ruling 41)" if all(clauses.values()) else
                        "the present teacher stays (stage B reported)"}
    return out


def invest2_jobs(out: Path, horizon: int, n: int | None = None) -> list[dict]:
    """EXP-0162 attempt 2 (rebuild ruling 50): on every T world-episode the present teacher (the chosen setting,
    replayed: equal to its grid row) and `invest:utilg` (`util` with the restoration floor); on T-hard also
    `invest:pathg` (reported). No `debt`, no R replays. A dry run's `n`: the first n kept worlds and the first n others."""
    doc = played_choice(out)
    ch = doc["chosen"]
    _, rule, h, w = ch.split("|")
    keep = set(doc["kept_worlds"])
    es = t_worlds(12, None) + extension_worlds(out)
    if n:
        es = [e for e in es if e.id in keep][:n] + [e for e in es if e.id not in keep][:n]
    utilg, pathg = f"{INVEST_ARM}utilg|{rule}|{h}|{w}", f"{INVEST_ARM}pathg|{rule}|{h}|{w}"
    js = []
    for e in es:
        js += [_job(e, horizon, a, a, grid_bound(out)) for a in ((ch, utilg, pathg) if e.id in keep else (ch, utilg))]
    return [j | {"spend": True} for j in js]


def invest2_read(rows: Sequence[Mapping[str, Any]], grid_rows: Sequence[Mapping[str, Any]],
                 choice_doc: Mapping[str, Any], compare: bool = True) -> dict[str, Any]:
    """EXP-0162 attempt 2's reading (rebuild ruling 50; pinned here before the run). `ahead` needs all four: (a) on
    T-hard d = `invest:utilg` - the present teacher > 3 SE over world-episodes; (b) on T-hard the working capacity at
    the end not lower (plain mean of utilg / present >= 1); (c) no death on any T world-episode the present teacher
    survives; (d) on the rest of T, per family, the paired mean d not below -3 SE (a family with fewer than two
    world-episodes fails it as undefined). `invalid`: a floored row with an upgrade completed past the sustainable max.
    `neutral`: each replayed present-teacher row equals its grid row. Reported per part (T-hard / rest) and family:
    working capacity at the end against the present teacher's; restoration toggles by the plan alone, the gate alone and
    both; restorations, upgrades and expansions applied against the present teacher's; investment orders planned at t
    in (0, 0.5] (wanted, not placed) by kind; `invest:pathg` on T-hard."""
    from statistics import fmean, stdev

    ch = choice_doc["chosen"]
    keep = set(choice_doc["kept_worlds"])
    by: dict[tuple[str, int], dict[str, Mapping[str, Any]]] = {}
    for r in rows:
        by.setdefault((r["world"], r["episode"]), {})[r["arm"]] = r
    out: dict[str, Any] = {"format": FORMAT + "-invest2", "chosen": ch, "worlds": {}, "neutral": True, "problems": [],
                           "invalid": []}
    grid_by = {(x["world"], x["episode"], x["arm"]): x for x in grid_rows}

    def rep(r: Mapping[str, Any] | None, k: str) -> Any:
        return (r.get("reported") or {}).get(k) if r else None

    def ratio(x: float | None, y: float | None) -> float | None:
        return None if x is None or y is None else (1.0 if y == 0 else x / y)

    def mse(xs: Sequence[float]) -> tuple[float | None, float | None]:
        return (fmean(xs) if xs else None), (stdev(xs) / len(xs) ** 0.5 if len(xs) >= 2 else None)

    parts: dict[str, dict[str, Any]] = {}
    hard_d, hard_cap, path_d, killed = [], [], [], []
    for (w, ep), arms in sorted(by.items()):
        pres = arms.get(ch)
        util = next((r for a, r in arms.items() if a.startswith(f"{INVEST_ARM}utilg")), None)
        path = next((r for a, r in arms.items() if a.startswith(f"{INVEST_ARM}pathg")), None)
        if util is None or pres is None:
            out["problems"].append(f"{w}|{ep}: missing the present teacher or utilg")
            continue
        for r in (util, path):
            if r is not None and int(rep(r, "upgrades_past_sustainable_max") or 0) > 0:
                out["invalid"].append(f"{w}|{ep} {r['arm']}: an upgrade completed past the sustainable max")
        g = grid_by.get((w, ep, ch))
        if compare and (g is None or any(pres[k] != g[k] for k in ("units", "dead", "r_end", "held"))):
            out["neutral"] = False
            out["problems"].append(f"{w}|{ep}: the replayed present teacher differs from its grid row")
        hard = w in keep
        d = util["units"] - pres["units"]
        c = ratio(rep(util, "cap_end"), rep(pres, "cap_end"))
        if util["dead"] and not pres["dead"]:
            killed.append(f"{w}|{ep}")
        if hard:
            hard_d.append(d)
            if c is not None:
                hard_cap.append(c)
            if path is not None:
                path_d.append(path["units"] - pres["units"])
        part = parts.setdefault(f"{'hard' if hard else 'rest'}:{util['family']}", {
            "d": [], "cap": [], "deaths": {"utilg": 0, "present": 0}, "restore_sources": {"plan": 0, "gate": 0, "both": 0},
            "applied": {"utilg": {}, "present": {}}, "wanted_not_placed": {"utilg": {}}})
        part["d"].append(d)
        if c is not None:
            part["cap"].append(c)
        part["deaths"]["utilg"] += bool(util["dead"])
        part["deaths"]["present"] += bool(pres["dead"])
        for k, v in (util.get("restore_sources") or {}).items():
            part["restore_sources"][k] += v
        for arm, r in (("utilg", util), ("present", pres)):
            for k, v in (rep(r, "applied") or {}).items():
                part["applied"][arm][k] = part["applied"][arm].get(k, 0) + v
        for k, v in (util.get("wanted_not_placed") or {}).items():
            part["wanted_not_placed"]["utilg"][k] = part["wanted_not_placed"]["utilg"].get(k, 0) + v
        out["worlds"][f"{w}|{ep}"] = {
            "part": "hard" if hard else "rest", "family": util["family"], "utilg": util["units"],
            "pathg": path and path["units"], "present": pres["units"], "d": d, "cap_end_over_present": c,
            "dead": {"utilg": util["dead"], "present": pres["dead"]},
            "restore_sources": util.get("restore_sources"), "wanted_not_placed": util.get("wanted_not_placed"),
            "applied": {"utilg": rep(util, "applied"), "present": rep(pres, "applied")},
            "cap_projected_20": {"utilg": rep(util, "cap_projected_20"), "present": rep(pres, "cap_projected_20")}}
    d, se = mse(hard_d)
    cap_plain = fmean(hard_cap) if hard_cap else None
    fam: dict[str, Any] = {}
    for k, part in sorted(parts.items()):
        m, s_ = mse(part.pop("d"))
        caps = part.pop("cap")
        part |= {"world_episodes": len([1 for v in out["worlds"].values()
                                        if f"{v['part']}:{v['family']}" == k]),
                 "d": m, "se": s_, "floor": -FLOOR_SE * s_ if s_ is not None else None,
                 "cap_end_over_present": {"plain_mean": fmean(caps) if caps else None,
                                          "capped_mean": fmean(min(1.0, c) for c in caps) if caps else None}}
        if k.startswith("rest:"):
            fam[k] = m is not None and s_ is not None and m >= -FLOOR_SE * s_
        parts[k] = part
    clauses = {"(a) T-hard d > 3 SE": se is not None and d > FLOOR_SE * se,
               "(b) T-hard working capacity at the end not lower": cap_plain is not None and cap_plain >= 1.0,
               "(c) no death where the present teacher survives": not killed}
    clauses |= {f"(d) {k}: d not below -3 SE": ok for k, ok in fam.items()}
    pm, pse = mse(path_d)
    out |= {"reading": "invalid" if out["invalid"] else ("ahead" if all(clauses.values()) else "not_ahead"),
            "clauses": clauses, "failing": [k for k, ok in clauses.items() if not ok], "d": d, "se": se,
            "floor": FLOOR_SE * se if se is not None else None, "world_episodes_hard": len(hard_d),
            "worlds_ahead_hard": sum(x > 0 for x in hard_d),
            "cap_end_over_present_hard": {"plain_mean": cap_plain,
                                          "capped_mean": fmean(min(1.0, c) for c in hard_cap) if hard_cap else None},
            "killed": killed, "parts": parts, "pathg_hard": {"d": pm, "se": pse},
            "leads_to": "promoted (ruling 34's rule): its own read on V (ruling 41)" if all(clauses.values()) and
                        not out["invalid"] else "the present teacher stays (stage B reported)"}
    return out


def future_jobs(out: Path, horizon: int, n: int | None = None) -> list[dict]:
    """Rebuild ruling 37, on the grid's T-hard world-episodes under the attempt's bound: `rb_teacher_future` at H 5
    (the chosen setting's rule and weight) and R's capped member observed for C_buy's purchases (ADR-0074's K check);
    the ceiling's chain rows stand, so nothing else of the ceiling is played."""
    doc = played_choice(out)
    _, rule, _h, w = doc["chosen"].split("|")
    rows = _read_sorted(out / "grid" / "rows.jsonl")
    keep = doc["kept_worlds"][:n] if n else doc["kept_worlds"]
    es = {e.id: e for e in t_worlds(12, None) + extension_worlds(out) if e.id in keep}
    arm = f"future|{rule}|{FUTURE_H}|{w}"
    js = []
    for wid in keep:
        e = es[wid]
        ref = r_member(rows, wid, int(e.episode_seeds[0]), capped=True)
        js += [_job(e, horizon, "kcheck:" + ref["arm"][4:], bound=grid_bound(out)),
               _job(e, horizon, arm, arm, grid_bound(out))]
    return js


def future_read(rows: Sequence[Mapping[str, Any]], grid_rows: Sequence[Mapping[str, Any]],
                choice_doc: Mapping[str, Any]) -> dict[str, Any]:
    """Per T-hard world-episode: the chosen teacher's units (the grid's row), `future` at H 5 and R (every member, the
    uncapped included), future - teacher over R; and the K check of C_buy (ADR-0074: 0 purchases over K expected).
    `neutral`: each K-check member's play equals its grid row (units, death, r_end, held)."""
    ch = choice_doc["chosen"]
    out: dict[str, Any] = {"format": FORMAT + "-future", "chosen": ch, "h": FUTURE_H, "worlds": {}, "neutral": True,
                           "problems": [], "k_check": {"over_k": 0, "over_k_units": 0.0, "max_over_cap": 0.0}}
    for r in rows:
        key = f"{r['world']}|{r['episode']}"
        cell = out["worlds"].setdefault(key, {})
        if r["arm"].startswith("kcheck:"):
            g = next((x for x in grid_rows if x["world"] == r["world"] and x["episode"] == r["episode"]
                      and x["arm"] == "ref:" + r["arm"].split(":", 1)[1]), None)
            if g is None or any(r[k] != g[k] for k in ("units", "dead", "r_end", "held")):
                out["neutral"] = False
                out["problems"].append(f"{key} {r['arm']}: the observed play differs from its grid row")
            out["problems"] += [f"{key}: {p}" for p in r.get("problems", [])]
            kc = r["k_check"]
            cell["k_check"] = kc | {"c_buy": r["c_buy"], "member": r["arm"].split(":", 1)[1]}
            out["k_check"]["over_k"] += kc["over_k"]
            out["k_check"]["over_k_units"] += kc["over_k_units"]
            out["k_check"]["max_over_cap"] = max(out["k_check"]["max_over_cap"], kc["max_over_cap"])
        else:
            t = next((x for x in grid_rows if x["world"] == r["world"] and x["episode"] == r["episode"]
                      and x["arm"] == ch), None)
            rr = r_member(grid_rows, r["world"], r["episode"])
            cell |= {"future": r["units"], "teacher": t["units"] if t else None, "R": rr["units"],
                     "r_member": rr["arm"], "future_minus_teacher": (r["units"] - t["units"]) / rr["units"]
                     if t and rr["units"] else None, "edge": _edge(r)}
    v = [c["future_minus_teacher"] for c in out["worlds"].values() if c.get("future_minus_teacher") is not None]
    out["future_minus_teacher"] = {"mean": sum(v) / len(v) if v else None,
                                   "median": sorted(v)[len(v) // 2] if v else None, "n": len(v)}
    return out


def ceiling_hs(out: Path) -> tuple[int, ...]:
    """The H values a ceiling run plays, pinned in its spec (`ceiling_h`); a run whose spec has none played 5 and 8
    (ceiling-1, before ruling 31)."""
    sp = out / "ceiling" / "spec.json"
    return tuple(json.loads(sp.read_text()).get("ceiling_h", (5, 8))) if sp.exists() else CEILING_H


def h32_gate(out: Path, horizon: int, n: int | None, rows_path: Path) -> dict[str, Any]:
    """Ruling 31.1: the first T-hard world's H 32 future episode is played alone first; above `H32_LIMIT_S` seconds
    H 32 is dropped for the rest. The decision is written before any other H 32 job (`ceiling/h32.json`)."""
    from ..train import rb_imitation as ri

    p = out / "ceiling" / H32_FILE
    if p.exists():
        return json.loads(p.read_text())
    if 32 not in ceiling_hs(out):
        return {"dropped": None, "note": "H 32 not in this run's ceiling_h"}
    j = next(j for j in ceiling_jobs(out, horizon, n) if j["arm"].split("|")[2:3] == ["32"])
    done = {r["job_id"]: r for r in ri._read(rows_path)}
    row = done.get(j["job_id"]) or play(j)
    if j["job_id"] not in done:
        ri._append_row(rows_path, row)
    doc = {"job_id": j["job_id"], "seconds": row["seconds"], "limit_s": H32_LIMIT_S,
           "dropped": row["seconds"] > H32_LIMIT_S}
    p.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return doc


def ceiling_read(rows: Sequence[Mapping[str, Any]], grid_rows: Sequence[Mapping[str, Any]],
                 choice_doc: Mapping[str, Any], compare: bool = True) -> dict[str, Any]:
    """Per world-episode, each over R: teacher - R (the grid's rows, every H of the chosen rule and weight), future -
    teacher and C_buy - future at the same H, C_all - C_buy; the replayed member must equal its grid row (units,
    death, r_end, held), else `neutral` is False."""
    _, rule, h_chosen, w = choice_doc["chosen"].split("|")
    hs = sorted({int(r["arm"].split("|")[2]) for r in rows if r["arm"].startswith("future|")})  # the H values played
    out: dict[str, Any] = {"format": FORMAT + "-ceiling", "chosen": choice_doc["chosen"], "worlds": {},
                           "neutral": True, "problems": []}
    for c in (r for r in rows if r["arm"].startswith("ceiling:")):
        wid, ep = c["world"], c["episode"]
        ref = r_member(grid_rows, wid, ep)
        same = all(c[k] == ref[k] for k in ("units", "dead", "r_end", "held")) and ref["arm"][4:] == c["arm"][8:]
        if compare and not same:  # a dry run at another horizon has no grid row to equal
            out["neutral"] = False
            out["problems"].append(f"{wid}: the replayed member differs from its grid row")
        if c.get("problems"):
            out["problems"].append(f"{wid}: chain {c['problems']}")
        R, b = ref["units"], c.get("bounds") or {}
        cell: dict[str, Any] = {"R": R, "member": ref["arm"][4:], "C_buy": b.get("C_buy"), "C_all": b.get("C_all"),
                                "C_all_minus_C_buy_over_R": (b["C_all"] - b["C_buy"]) / R if b else None, "by_h": {}}
        for h in hs:
            t = next((g for g in grid_rows if g["world"] == wid and g["episode"] == ep
                      and g["arm"] == combo_arm(rule, h, float(w))), None)
            extra: dict[str, Any] = {}
            if t is None:  # ruling 31.1: an H the grid did not play is read against the chosen setting's teacher
                t = next((g for g in grid_rows if g["world"] == wid and g["episode"] == ep
                          and g["arm"] == choice_doc["chosen"]), None)
                extra = {"teacher_arm": choice_doc["chosen"]}
            f = next((r for r in rows if r["world"] == wid and r["episode"] == ep
                      and r["arm"] == f"future|{rule}|{h}|{w}"), None)
            cell["by_h"][str(h)] = {
                "teacher": t and t["units"], "future": f and f["units"], "teacher_dead": t and t["dead"],
                "future_dead": f and f["dead"],
                "teacher_minus_R": t and (t["units"] - R) / R,
                "future_minus_teacher": (f["units"] - t["units"]) / R if t and f else None,
                "C_buy_minus_future": (b["C_buy"] - f["units"]) / R if f and b else None} | extra
        out["worlds"][f"{wid}|{ep}"] = cell
    for h in hs:
        for k in ("teacher_minus_R", "future_minus_teacher", "C_buy_minus_future"):
            v = sorted(x["by_h"][str(h)][k] for x in out["worlds"].values() if x["by_h"][str(h)][k] is not None)
            out.setdefault("summary", {}).setdefault(str(h), {})[k] = {
                "mean": sum(v) / len(v) if v else None, "median": v[len(v) // 2] if v else None, "n": len(v)}
    return out


def _run(js: Sequence[dict], workers: int, rows_path: Path) -> None:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    from ..train import rb_imitation as ri

    done = {r["job_id"] for r in ri._read(rows_path)}
    todo = sorted((j for j in js if j["job_id"] not in done), key=lambda j: j["size"])
    if workers <= 1:
        for j in todo:
            ri._append_row(rows_path, play(j))
        return
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        futs = [ex.submit(play, j) for j in todo]
        for f in as_completed(futs):
            ri._append_row(rows_path, f.result())


def _read_sorted(path: Path) -> list[dict]:
    from ..train import rb_imitation as ri

    return sorted(ri._read(path), key=lambda r: r["job_id"])


def _derive(mode: str, out: Path) -> dict[str, Any]:
    rows = _read_sorted(out / mode / "rows.jsonl")
    if mode == "grid":
        sp = json.loads((out / "grid" / "spec.json").read_text())
        # the rule the read was made under (recorded in its choice.json; absent = ruling 29's form), so a superseded
        # record recomputes as recorded; a new read takes the current rule
        old = out / "grid" / "choice.json"
        rule = json.loads(old.read_text()).get("rule_version", RULE_R29) if old.exists() else RULE_R34
        doc = choice(rows, sp["t_subset"], rule)
        if sp.get("neutral_ref"):  # ruling 37: the capped members unchanged under `headroom`
            doc["capped_neutrality"] = capped_neutrality(rows, _read_sorted(Path(sp["neutral_ref"])))
        return doc
    if mode == "swap":
        return swap_read(rows, _read_sorted(out / "grid" / "rows.jsonl"))
    if mode == "funnel":
        hz = [json.loads((out / m / "spec.json").read_text())["horizon"] for m in ("grid", "funnel")]
        return funnel_read(rows, _read_sorted(out / "grid" / "rows.jsonl"),
                           played_choice(out), compare=hz[0] == hz[1])
    if mode == "ceiling":
        hz = [json.loads((out / m / "spec.json").read_text())["horizon"] for m in ("grid", "ceiling")]
        return ceiling_read(rows, _read_sorted(out / "grid" / "rows.jsonl"),
                            played_choice(out), compare=hz[0] == hz[1])
    if mode == "future":
        return future_read(rows, _read_sorted(out / "grid" / "rows.jsonl"), played_choice(out))
    if mode == "invest":
        hz = [json.loads((out / m / "spec.json").read_text())["horizon"] for m in ("grid", "invest")]
        return invest_read(rows, _read_sorted(out / "grid" / "rows.jsonl"), played_choice(out), compare=hz[0] == hz[1])
    if mode == "invest2":
        hz = [json.loads((out / m / "spec.json").read_text())["horizon"] for m in ("grid", "invest2")]
        return invest2_read(rows, _read_sorted(out / "grid" / "rows.jsonl"), played_choice(out), compare=hz[0] == hz[1])
    return timing_read(rows)


READ_NAME = {"grid": "choice.json", "swap": "swap.json", "timing": "timing.json", "ceiling": "ceiling.json",
             "funnel": "funnel.json", "future": "future.json", "invest": "invest.json",
             "invest2": "invest2.json"}


def _plan_problems(mode: str, out: Path) -> list[str]:
    """Recompute's re-check of a mode's run: its spec's pins (format, the grid, gamma, the references, the floor, the
    subset's list hash) against the code, the swap's K|R|R check, and its rows against the plan its pins rebuild
    (no missing, doubled or foreign job)."""
    from ..train import rb_imitation as ri

    spec = json.loads((out / mode / "spec.json").read_text())
    want = {"format": FORMAT, "grid": [list(c) for c in GRID], "gamma": GAMMA, "refs": list(REFS), "floor_se": FLOOR_SE}
    out_p = [f"spec {k} {spec.get(k)!r} is not the code's {v!r}" for k, v in want.items() if spec.get(k) != v]
    sub = spec["t_subset"]
    if sub.startswith("list:") and hashlib.sha256(Path(sub[5:]).read_bytes()).hexdigest() != spec["t_subset_list_sha256"]:
        out_p.append("the subset list is not the pinned one")
    js = jobs_for(mode, out, spec["worlds"], spec["horizon"], spec["worlds_42"], sub)
    raw = ri._read(out / mode / "rows.jsonl")
    ids = [r["job_id"] for r in raw]
    planned = {j["job_id"] for j in js}
    missing, foreign = planned - set(ids), set(ids) - planned
    doubled = len(ids) - len(set(ids))
    out_p += [f"{len(missing)} planned jobs without a row"] if missing else []
    out_p += [f"{len(foreign)} rows of no planned job"] if foreign else []
    out_p += [f"{doubled} doubled rows"] if doubled else []
    if spec.get("neutral_ref") and hashlib.sha256(Path(spec["neutral_ref"]).read_bytes()).hexdigest() != \
            spec["neutral_ref_sha256"]:
        out_p.append("the neutrality reference is not the pinned one")
    if mode == "swap" and not swap_read(_read_sorted(out / "swap" / "rows.jsonl"),
                                        _read_sorted(out / "grid" / "rows.jsonl"))["K|R|R_equals_R_makeable_split"]["holds"]:
        out_p.append("K|R|R differs from R's makeable_split rows")
    return out_p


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
    ap.add_argument("--mode", choices=("grid", "swap", "timing", "ceiling", "funnel", "future", "invest", "invest2",
                                        "recompute"),
                    required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=1, help="0 = every usable vCPU")
    ap.add_argument("--source-commit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worlds", type=int, help="dry run: the first n 12-producer T worlds")
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--worlds-42", type=int, default=2)
    ap.add_argument("--t-subset", default="all", help="all | family:<name> | list:<path> | hard:<rate> (pinned)")
    ap.add_argument("--hard-min", type=int, default=HARD_MIN, help="dry run: the T-hard count gate (real: 12)")
    ap.add_argument("--extend", action="store_true", help="below the gate, the T-hard extension (ruling 24)")
    ap.add_argument("--ext-max", type=int, default=None, help="dry run: extension candidates at most (real: 192)")
    ap.add_argument("--ext-want", type=int, default=HARD_WANT, help="dry run: T-hard worlds wanted (real: 16)")
    ap.add_argument("--neutral-ref", help="grid under headroom: a capped run's grid rows.jsonl (pinned by sha256); "
                    "its capped members' rows must equal this run's (ruling 37)")
    ap.add_argument("--replenish-bound", choices=("max_replenish", HEADROOM), default="max_replenish",
                    help="grid: the attempt's replenishment bound (ADR-0074), pinned in its spec; later modes read it")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    try:
        if a.mode == "recompute":
            code = 0
            ep = extension_problems(out)
            if ep:
                print(f"[rb_teacher_grid] extension: {ep}")
                code = 2
            for mode, name in READ_NAME.items():
                p = out / mode / name
                if p.exists():
                    problems = _plan_problems(mode, out)
                    if problems:
                        print(f"[rb_teacher_grid] {mode}: {problems}")
                        code = 2
                    old = json.loads(p.read_text())
                    # a note added to a recorded read (`note_*`: a dry run's, or a superseded part's) is kept
                    new = _derive(mode, out) | {k: v for k, v in old.items() if k.startswith("note_")}
                    same = json.dumps(new, sort_keys=True) == json.dumps(old, sort_keys=True)
                    print(f"[rb_teacher_grid] {mode}: {'MATCH' if same else 'MISMATCH'}")
                    code = code if same else 2
            print("MATCH" if code == 0 else "MISMATCH")
            _exit(out, a.mode, code)
            return code
        if not a.dry_run and (not a.source_commit or len(a.source_commit) != 40 or a.worlds or
                              a.horizon != HORIZON or platform.machine() not in ("x86_64", "AMD64") or
                              a.worlds_42 != 2):
            raise ValueError("a real run needs a 40-hex --source-commit, an x86 host and no filter")
        if not a.dry_run and (a.hard_min != HARD_MIN or a.ext_max is not None or a.ext_want != HARD_WANT):
            raise ValueError(f"a real run gates T-hard at {HARD_MIN} worlds and extends to {HARD_WANT} / 192")
        workers = a.workers or len(os.sched_getaffinity(0))
        d = out / a.mode
        d.mkdir(parents=True, exist_ok=True)
        spec = {"format": FORMAT, "mode": a.mode, "dry_run": a.dry_run, "source_commit": a.source_commit,
                "horizon": a.horizon, "worlds": a.worlds, "worlds_42": a.worlds_42, "grid": [list(c) for c in GRID],
                "gamma": GAMMA, "refs": list(REFS), "floor_se": FLOOR_SE, "host_arch": platform.machine(),
                "extend": a.extend, "ext_max": a.ext_max, "ext_want": a.ext_want,
                "t_subset": a.t_subset, "t_subset_list_sha256": (hashlib.sha256(Path(a.t_subset[5:]).read_bytes())
                                                                 .hexdigest() if a.t_subset.startswith("list:") else None)}
        if a.mode == "ceiling":
            spec["ceiling_h"] = list(CEILING_H)
        if a.replenish_bound == HEADROOM:  # ADR-0074: pinned on every mode's spec; unset = the cap, as every earlier run
            spec["replenish_bound"] = HEADROOM
        if a.mode != "grid" and spec.get("replenish_bound") != grid_bound(out):
            raise ValueError(f"--replenish-bound {a.replenish_bound} is not the grid's ({grid_bound(out)})")
        if a.mode == "future":
            spec["future_h"] = FUTURE_H
        if a.neutral_ref:
            if a.mode != "grid" or a.replenish_bound != HEADROOM:
                raise ValueError("--neutral-ref belongs to a grid run under headroom")
            spec |= {"neutral_ref": str(Path(a.neutral_ref).resolve()),
                     "neutral_ref_sha256": hashlib.sha256(Path(a.neutral_ref).read_bytes()).hexdigest()}
        elif a.mode == "grid" and a.replenish_bound == HEADROOM and not a.dry_run:
            raise ValueError("a real grid under headroom needs --neutral-ref (ruling 37's neutrality sample)")
        sp = d / "spec.json"
        if sp.exists():
            old = json.loads(sp.read_text())
            if {k: v for k, v in old.items() if k != "workers"} != spec:
                raise ValueError(f"{d} holds a run with other pins; refusing to resume")
        else:
            sp.write_text(json.dumps(spec | {"workers": workers}, indent=1, sort_keys=True) + "\n")
        if a.mode == "grid" and a.t_subset.startswith("hard:"):  # R on every world first: it decides the subset
            _run(jobs_for(a.mode, out, a.worlds, a.horizon, a.worlds_42, a.t_subset, refs_only=True), workers,
                 d / "rows.jsonl")
            rows = _read_sorted(d / "rows.jsonl")
            kept = kept_worlds(rows, a.t_subset)
            if len(kept) < a.hard_min and a.extend:  # ruling 24: continue T's streams before any grid
                from ..train import rb_worlds as rw

                extend(out, workers=workers, horizon=a.horizon, rate=float(a.t_subset.split(":", 1)[1]),
                       found_in_t=len(kept), max_extra=a.ext_max or rw.EXTENSION_MAX, want=a.ext_want)
                _run(jobs_for(a.mode, out, a.worlds, a.horizon, a.worlds_42, a.t_subset, refs_only=True), workers,
                     d / "rows.jsonl")  # R on the kept extension worlds too
                rows = _read_sorted(d / "rows.jsonl")
                kept = kept_worlds(rows, a.t_subset)
            rej = {r["world"]: r.get("consumer_rejection_rate") for r in rows if r["arm"] == HARD_MEMBER}
            (d / "hardness.json").write_text(json.dumps({
                "format": FORMAT + "-hardness", "subset": a.t_subset, "member": HARD_MEMBER, "gate": a.hard_min,
                "extension": [e.id for e in extension_worlds(out)],
                "t_hard": kept, "count": len(kept), "rejection_rate": rej}, indent=1, sort_keys=True) + "\n")
            print(f"[rb_teacher_grid] T-hard ({a.t_subset}): {len(kept)} worlds (gate {a.hard_min})")
            if len(kept) < a.hard_min:  # ruling 24's addition: no grid on fewer, no fallback to all of T
                _exit(out, a.mode, TOO_FEW_HARD, f"too_few_hard: {len(kept)} < {a.hard_min}")
                return TOO_FEW_HARD
        if a.mode == "ceiling":
            print(f"[rb_teacher_grid] H 32 gate: {h32_gate(out, a.horizon, a.worlds, d / 'rows.jsonl')}")
        js = jobs_for(a.mode, out, a.worlds, a.horizon, a.worlds_42, a.t_subset)
        _run(js, workers, d / "rows.jsonl")
        rows = _read_sorted(d / "rows.jsonl")
        missing = sorted({j["job_id"] for j in js} - {r["job_id"] for r in rows})
        if missing:
            raise ValueError(f"{len(missing)} jobs have no row, e.g. {missing[0]}")
        doc = _derive(a.mode, out) | ({"note_dry": "dry run: not a choice"} if a.dry_run else {})
        (d / READ_NAME[a.mode]).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
        if a.mode in ("invest", "invest2") and doc.get("invalid"):
            raise ValueError(f"invest: invalid rows {doc['invalid'][:5]}")
        if a.mode in ("ceiling", "funnel", "future", "invest", "invest2") and (not doc["neutral"] or doc["problems"]):
            raise ValueError(f"ceiling: {doc['problems'][:5]}")
        if a.mode == "grid" and "capped_neutrality" in doc and not doc["capped_neutrality"]["holds"]:
            raise ValueError(f"the capped members moved under headroom: {doc['capped_neutrality']}")
        if a.mode == "swap" and not doc["K|R|R_equals_R_makeable_split"]["holds"]:
            raise ValueError(f"K|R|R differs from R's makeable_split rows: {doc['K|R|R_equals_R_makeable_split']}")
        print(json.dumps({k: doc[k] for k in ("best", "chosen", "losing", "K|R|R_equals_R_makeable_split", "summary",
                                              "reading", "failing", "d", "se", "cap_end_over_present")
                          if k in doc}, default=str)[:2000])
        _exit(out, a.mode, 0)
        return 0
    except ValueError as exc:
        print(f"[rb_teacher_grid] refused: {exc}", file=sys.stderr)
        _exit(out, a.mode, 2, str(exc))
        return 2
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        _exit(out, a.mode, 1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
