"""The teacher's accept turn for bids off the plan (rebuild ruling 51, task 3.3a; DAgger, stage 3b).

Under DAgger the student routes, so a producer can receive bids the teacher's own routing would not have sent it. The
teacher's accept turn (`rb_teacher.Teacher.accept`, pinned by the teacher read's pre-registration) declines every bid of
a planned order that the plan does not work now; that is right for the bids its own routing sends to be declined
(ruling 8) but leaves capacity idle under a student's routing. This module keeps `rb_teacher.py` untouched (a drift guard
pins the two methods it builds on) and adds, as a mixin for any teacher:

- `ordering` = a copy of `Teacher.ordering` that also records, per cycle, the units the teacher's routing sends to each
  producer for each order (`routed`);
- `accept`: (1) every bid the teacher's routing accounts for is decided as today: a bid whose quantity is at most the
  units the teacher routed to this producer for its order (a decline-routed bid included: declined as today); a bid of
  an order the teacher did not route this cycle, or of an investment order the program never saw, as today too;
  (2) every other bid is **off the plan**: a bid to a producer the teacher's routing sent no units of its order, or a
  bid larger than the units the teacher routed there (a student's larger sub-order or a split the teacher did not
  make). A bid is accepted whole, so its planned part cannot be separated from the excess: the whole bid is off the
  plan. Off-plan bids are accepted in the default auction's price order on the capacity the planned decisions leave
  (`ProducingAgent._new_work_budget` minus every bid accepted in (1)), after all planned bids, and run after them
  (priorities below every planned bid's).

Under the teacher's own routing every bid equals its routed quantity, so (2) is empty and the decisions are
`Teacher.accept`'s exactly (EXP-0160 neutral; tests/test_rb_teacher_offplan.py)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..env.spaces import ACTION_LOGIT_BOUND as B
from .rb_teacher import Teacher, _buyer, _investment_kind, _largest_remainder

ORDERING_SHA256 = "4cea3fc18d95fa8de380530adaa17b84a1a47b573ac33f2722c50dc1572a21ac"  # Teacher.ordering as copied
ACCEPT_SHA256 = "9c3ba72604c663d6495269777b978f29e600bb5608c03968e2ce1fad6ea57762"  # Teacher.accept as extended
TOL = 1e-9


class OffPlanAccept:
    """Mixin (before the teacher class in the bases): the teacher's routing recorded, off-plan bids accepted on the
    capacity left. Counters: `offplan` {seen, accepted} per run."""

    def reset(self) -> None:
        super().reset()  # type: ignore[misc]
        self.routed = {}
        self.offplan = {"seen": 0, "accepted": 0}

    def _offplan_init(self) -> None:
        if not hasattr(self, "routed"):
            self.routed: dict[tuple[int, str], dict[str, int]] = {}  # (cycle, order id) -> producer -> units routed
            self.offplan = {"seen": 0, "accepted": 0}

    def ordering(self, env: Any, agent: str) -> np.ndarray:  # a copy of Teacher.ordering (ORDERING_SHA256) + records
        from .rotation_routers import _flat, _matrix, _slots, split_logits

        self._offplan_init()
        plan = self.plan(env)  # type: ignore[attr-defined]
        sp = env.spec_
        mat = _matrix(env)
        base = None
        t = env.system.cycle_counter
        for k, oid, q, elig in _slots(env, agent):
            if not elig:
                continue
            order = env.system.orders[oid]
            if oid not in plan.known and order.kind() == "investment" and \
                    (order.investment_request.producer_id, order.product, _investment_kind(order)) not in plan.gated:
                # an investment order the program never saw: `makeable_split`'s routing
                if base is None:
                    base = np.asarray(self.unplanned_router(env, agent), np.float32).reshape(mat.shape)  # type: ignore[attr-defined]
                mat[k] = base[k]
                continue
            now, later = self._units_for(plan, order)  # type: ignore[attr-defined]
            pids = [sp.producer_ids[j] for j in elig]
            want = {p: now.get(p, 0.0) for p in pids}
            units = _largest_remainder(want, min(q, int(round(sum(want.values())))))
            rest = q - sum(units.values())
            if rest > 0:  # route, then decline (ruling 8): to a producer the plan does not work this order at now
                idle = [p for p in pids if units[p] == 0]
                pool = idle or pids
                d = max(pool, key=lambda p: (later.get(p, 0.0), -pids.index(p)))
                units[d] += rest
            mat[k, elig] = split_logits([units[p] for p in pids])
            self.routed[(t, oid)] = {p: int(u) for p, u in units.items() if u > 0}
        return _flat(mat)

    def accept(self, env: Any, agent: str) -> np.ndarray:  # Teacher.accept (ACCEPT_SHA256) + the off-plan step
        from ..domain.producing_agent import ProducingAgent, TurnDecision
        from ..env.producer_turns import accept_slots, encode_accept_action

        self._offplan_init()
        plan = self.plan(env)  # type: ignore[attr-defined]
        pid = env._role[agent][1]
        pa = env.system.producing_agents[pid]
        t = env.system.cycle_counter
        d = pa.default_turn_decision()
        lists = pa.turn_lists()
        n = len(lists.bids)
        accept: list[bool] = []
        prio: list[float] = []
        off: list[int] = []
        for j, bid in enumerate(lists.bids):
            order = env.system.orders.get(bid.order_id)
            if order is None or (order.id not in plan.known and order.kind() == "investment"
                                 and (_buyer(order), order.product, _investment_kind(order)) not in plan.gated):
                ok = bool(d.accept[j])
            else:
                routed = self.routed.get((t, order.id))
                if routed is not None and bid.quantity > routed.get(pid, 0) + TOL:  # off the plan: decided below
                    accept.append(False)
                    prio.append(-B)
                    off.append(j)
                    continue
                now, later = self._units_for(plan, order)  # type: ignore[attr-defined]
                ok = now.get(pid, 0.0) + 0.5 >= bid.quantity
                if not ok:
                    self.declines["later" if later.get(pid, 0.0) > 0.5 else "never"] += 1  # type: ignore[attr-defined]
            accept.append(ok)
            inv = order is not None and order.kind() == "investment"
            prio.append((B if inv else float(n - j) / max(1, n) * (B - 1)) if ok else -B)
        if off:  # the capacity the planned decisions leave, then the off-plan bids in the auction's price order
            budget = pa._new_work_budget(lists)
            for j, bid in enumerate(lists.bids):
                if accept[j]:
                    ProducingAgent._subtract(budget, bid.capacities)
            for j in off:  # lists.bids is price-descending (`turn_lists`)
                self.offplan["seen"] += 1
                if ProducingAgent._fits(budget, lists.bids[j].capacities):
                    ProducingAgent._subtract(budget, lists.bids[j].capacities)
                    accept[j] = True
                    prio[j] = -1.0 - float(j) / max(1, n) * (B - 2)  # below every planned bid, price order kept
                    self.offplan["accepted"] += 1
        dec = TurnDecision(accept=tuple(accept), bid_priority=tuple(prio),
                           reservation_priority=tuple(d.reservation_priority), pending_priority=tuple(d.pending_priority))
        return encode_accept_action(dec, accept_slots(env.spec_))  # the env's slots (rebuild ruling 45)


class OffPlanTeacher(OffPlanAccept, Teacher):
    """The present teacher with the off-plan accept step."""


def with_off_plan(teacher_cls: type) -> type:
    """Any teacher class (e.g. `rb_teacher_invest.InvestTeacher`) with the off-plan accept step."""
    return type(f"OffPlan{teacher_cls.__name__}", (OffPlanAccept, teacher_cls), {})
