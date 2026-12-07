"""Rebuild ruling 51 (task 3.3a): the teacher's accept turn for bids off the plan (`eval/rb_teacher_offplan.py`)."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace as N

import pytest

from tokenomics.domain.producing_agent import ProducingAgent, TurnDecision, TurnLists
from tokenomics.eval import rb_teacher as rt
from tokenomics.eval import rb_teacher_offplan as op

REPO = Path(__file__).resolve().parents[2]
EXP0160 = REPO / "experiments/EXP-0160-rb-teacher-read/artifacts/read/rows.jsonl"


def test_drift_guard_the_two_methods_the_module_builds_on() -> None:
    """`Teacher.ordering` is copied and `Teacher.accept` extended: an edit of either fails here until the module is
    checked against it."""
    assert hashlib.sha256(inspect.getsource(rt.Teacher.ordering).encode()).hexdigest() == op.ORDERING_SHA256
    assert hashlib.sha256(inspect.getsource(rt.Teacher.accept).encode()).hexdigest() == op.ACCEPT_SHA256


class _Hand(op.OffPlanTeacher):
    """A teacher whose plan is given: `now` (order -> producer -> units worked now), routing recorded by hand."""

    def __init__(self, now: dict[str, dict[str, float]]) -> None:  # no Teacher state needed
        self._now = now
        self.declines = {"later": 0, "never": 0}

    def plan(self, env):  # type: ignore[no-untyped-def]
        return N(known=frozenset(self._now), gated={})

    def _units_for(self, plan, order):  # type: ignore[no-untyped-def]
        return dict(self._now.get(order.id, {})), {}


def _bid(oid: str, q: int, caps: int, tokens: float) -> object:
    from tokenomics.domain.producing_agent import Bid

    return Bid(capacities={"c": caps}, tokens=tokens, order_id=oid, quantity=q)


def _env(bids: list, budget: int) -> object:
    lists = TurnLists(tuple(sorted(bids, key=lambda b: b.capacity_unit_price(), reverse=True)), (), ())
    pa = N(turn_lists=lambda: lists, _new_work_budget=lambda _l: {"c": budget},
           default_turn_decision=lambda: TurnDecision(accept=tuple(False for _ in lists.bids),
                                                      bid_priority=tuple(0.0 for _ in lists.bids),
                                                      reservation_priority=(), pending_priority=()))
    orders = {oid: N(id=oid, kind=lambda: "consumer", product=1) for oid in ("A", "B", "C")}
    return N(_role={"prod_p": ("producer", "p")}, system=N(producing_agents={"p": pa}, orders=orders, cycle_counter=7),
             spec_=None), lists


@pytest.fixture
def plain_encode(monkeypatch: pytest.MonkeyPatch) -> None:
    import tokenomics.env.producer_turns as pt

    monkeypatch.setattr(pt, "encode_accept_action", lambda dec, _slots: dec)
    monkeypatch.setattr(pt, "accept_slots", lambda _spec: None)


def test_off_plan_bids_take_only_the_capacity_the_planned_bids_leave(plain_encode: None) -> None:
    """Order A: the teacher routed 3 units to p, the student sent a bid of 5 (larger: off the plan, whole). Order B:
    planned, 4 routed and worked now (accepted as today). Order C: the teacher routed it elsewhere, the student sent 2
    to p (off the plan). Capacity 10: B first (4), then the off-plan bids in price order: A (5) fits, C (2) does not."""
    t = _Hand({"A": {"p": 3.0}, "B": {"p": 4.0}, "C": {"q": 2.0}})
    t.routed = {(7, "A"): {"p": 3}, (7, "B"): {"p": 4}, (7, "C"): {"q": 2}}
    t.offplan = {"seen": 0, "accepted": 0}
    bids = [_bid("A", 5, 5, 100.0), _bid("C", 2, 2, 30.0), _bid("B", 4, 4, 8.0)]
    env, lists = _env(bids, 10)
    dec = t.accept(env, "prod_p")
    acc = {b.order_id: a for b, a in zip(lists.bids, dec.accept)}
    pri = {b.order_id: p for b, p in zip(lists.bids, dec.bid_priority)}
    assert acc == {"A": True, "C": False, "B": True}
    assert pri["B"] > pri["A"] > -rt.B  # the off-plan bid runs after every planned bid
    assert t.offplan == {"seen": 2, "accepted": 1}
    # with capacity 5 the planned bid still comes first: nothing off the plan fits in the 1 unit it leaves
    t.offplan = {"seen": 0, "accepted": 0}
    env, lists = _env(bids, 5)
    dec = t.accept(env, "prod_p")
    assert {b.order_id: a for b, a in zip(lists.bids, dec.accept)} == {"A": False, "C": False, "B": True}


def test_under_the_teachers_own_routing_nothing_is_off_the_plan(plain_encode: None) -> None:
    """Bids equal to the routed units, a decline-routed bid included (ruling 8: routed, not worked now): decided as
    `Teacher.accept` decides them; nothing seen off the plan."""
    t = _Hand({"A": {"p": 3.0}, "B": {}})
    t.routed = {(7, "A"): {"p": 3}, (7, "B"): {"p": 2}}  # B's 2 routed to p to be declined
    t.offplan = {"seen": 0, "accepted": 0}
    env, lists = _env([_bid("A", 3, 3, 50.0), _bid("B", 2, 2, 40.0)], 100)
    dec = t.accept(env, "prod_p")
    assert {b.order_id: a for b, a in zip(lists.bids, dec.accept)} == {"A": True, "B": False}
    assert t.offplan == {"seen": 0, "accepted": 0} and t.declines["never"] == 1


def _exp0160_row(world: str) -> dict | None:
    if not EXP0160.exists() or EXP0160.read_bytes()[:40].startswith(b"version https://git-lfs"):
        return None
    for line in EXP0160.open():
        r = json.loads(line)
        if r["arm"] == "rb_teacher" and r["world"] == world:
            return r
    return None


def test_neutral_on_an_exp0160_teacher_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """EXP-0160's `rb_teacher` row at 12 (`rb-v-ws_loaded-12-calm-003`, horizon 100) replayed with the off-plan step:
    every recorded field equal, nothing off the plan (the 42 replay runs on the ledger worker:
    test_neutral_on_an_exp0160_teacher_row_at_42)."""
    _neutral("rb-v-ws_loaded-12-calm-003", monkeypatch)


def test_neutral_on_an_exp0160_teacher_row_at_42(monkeypatch: pytest.MonkeyPatch) -> None:
    _neutral("rb-v-ws_loaded-42-calm-004", monkeypatch)


def _neutral(world: str, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("scipy")
    rec = _exp0160_row(world)
    if rec is None:
        pytest.skip("EXP-0160's rows are not present (git lfs pull)")
    from tokenomics.eval import rb_teacher_read as tr

    s = [x for x in tr.sample() if x["world"] == world and int(x["episode"]) == int(rec["episode"])]
    job = next(j for j in tr.jobs_for(s, tr.HORIZON, tr.combination()) if j["arm"] == "rb_teacher")
    made: list = []

    def make(arm: str, combo: str) -> op.OffPlanTeacher:
        _, rule, h, w = combo.split("|")
        from tokenomics.eval.rb_teacher_grid import GAMMA

        t = op.OffPlanTeacher(mode=tr.ARM_MODES[arm], rule=rule, horizon=int(h), w_forecast=float(w), gamma=GAMMA)
        made.append(t)
        return t

    monkeypatch.setattr(tr, "make_teacher", make)
    row = tr._play_teacher(job)
    skip = {"seconds", "solve"}
    # the capacity probe gained ruling 48's end statistics after EXP-0160 ran: compared on the keys it recorded
    row["capacity"] = {k: v for k, v in row["capacity"].items() if k in rec["capacity"]}
    assert {k: v for k, v in row.items() if k not in skip} == {k: v for k, v in rec.items() if k not in skip}
    assert made and made[0].offplan == {"seen": 0, "accepted": 0} and made[0].routed
