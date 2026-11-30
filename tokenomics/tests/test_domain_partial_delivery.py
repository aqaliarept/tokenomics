"""Partial delivery by part of the order (ADR-0069; add-partial-delivery design D1, D2, D4, notes/1.1.md, ruling 2).

D4's order: off is today; on without a split is today (both stacks, horizon 12, today's fund rule and `spend_cutoff`);
hand-checked two-part orders; the rule composed with the record, the fund settings and the market view, and a deep
copy; ruling 2 (a system whose world sets the rule plays it or refuses, `build_market_system` applies it)."""

from __future__ import annotations

import contextlib
import copy
import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from tokenomics.domain import build_system, partial_delivery
from tokenomics.domain.common import ConsumerId, Product, Tokens
from tokenomics.domain.config import (
    Configuration,
    ConsumerConfig,
    ProcessSheet,
    ProducingAgentConfig,
    Restoration,
    Upgrade,
    load_config,
    validate_partial_delivery,
)
from tokenomics.domain.order import ORDER_TTL
from tokenomics.domain.ordering_agent import OrderingAgentCommand, SubOrder
from tokenomics.domain.producing_agent import ProducingAgentCommand
from tokenomics.domain.requests import ConsumerRequest
from tokenomics.domain.system import CycleResult, System
from tokenomics.eval.routing_audit import config_digest

REPO = Path(__file__).resolve().parents[2]
BY_PART = "by_part"


# --- a hand-built economy ---


class _OneShotConsumer:
    """Orders `quantity` x `product` once, in the first cycle, with its whole balance."""

    def __init__(self, consumer_id: ConsumerId, product: Product, quantity: int) -> None:
        self._id, self._product, self._quantity = consumer_id, product, quantity
        self.balance: Tokens = 0
        self._done = False

    def id(self) -> ConsumerId:
        return self._id

    def emit(self, tokens: Tokens) -> None:
        self.balance += tokens

    def order(self) -> list[ConsumerRequest]:
        if self._done or self._quantity == 0:
            return []
        self._done = True
        req = ConsumerRequest(self._id, self._product, self.balance, quantity=self._quantity)
        self.balance = 0
        return [req]


def _producer(pid: str, ctype: str, cap: int, products: set[Product], inventory_limit: int = 0) -> ProducingAgentConfig:
    return ProducingAgentConfig(
        id=pid, capacities={ctype: cap}, degradation=0,
        restoration=Restoration(require=10, restores=10, type=ctype),
        upgrade=Upgrade(require=10, increases=10, type=ctype),
        produces=frozenset(products), inventory_limit=inventory_limit,
    )


def _config(rule: str | None) -> Configuration:
    """Product 10 is primal (5 capacity-1 a unit), 20 primal (50 capacity-2 a unit), 30 composite (1 capacity-1 and one
    unit of 10), 40 composite (1 capacity-3 and one unit of 10). p1 makes 10 freely; p2 holds 100 capacity-2 (one unit
    of 20 a cycle with room for one more), p3 only 10 (never a unit of 20); p4 and p5 make 30, p5 with 10 in stock;
    `tiny` makes 10 with 4 capacity (never a unit); b makes 40 and buys 10."""
    return Configuration(
        cycle_emission=1000,
        process_sheets=[
            ProcessSheet(product=10, require={"capacity-1": 5}),
            ProcessSheet(product=20, require={"capacity-2": 50}),
            ProcessSheet(product=30, require={"capacity-1": 1}, inputs={10: 1}),
            ProcessSheet(product=40, require={"capacity-3": 1}, inputs={10: 1}),
        ],
        producer_configs=[
            _producer("p1", "capacity-1", 100, {10}),
            _producer("p2", "capacity-2", 100, {20}),
            _producer("p3", "capacity-2", 10, {20}),
            _producer("p4", "capacity-1", 100, {30}, inventory_limit=10),
            _producer("p5", "capacity-1", 100, {30}, inventory_limit=10),
            _producer("tiny", "capacity-1", 4, {10}),
            _producer("b", "capacity-3", 100, {40}, inventory_limit=10),
        ],
        consumers=[ConsumerConfig(id="c1", product=10), ConsumerConfig(id="c2", product=20),
                   ConsumerConfig(id="c3", product=30)],
        partial_delivery=rule,
    )


ROUTES_FIRST = {10: [("p1", None)], 20: [("p2", 1), ("p3", None)], 30: [("p4", 1), ("p5", None)]}
ROUTES_LATER = {10: [("p1", None)], 20: [("p3", None)], 30: [("p5", None)]}


def _economy(rule: str | None, record: bool = False, buy: int = 0) -> tuple[System, dict[str, _OneShotConsumer]]:
    cons = {"c1": _OneShotConsumer("c1", 10, 2), "c2": _OneShotConsumer("c2", 20, 3),
            "c3": _OneShotConsumer("c3", 30, 2)}
    system = partial_delivery.apply(build_system(_config(rule), consumers=dict(cons), record_events=record),
                                    _config(rule))
    system.producing_agents["p5"].inventory = {10: 1}  # one unit of input: p5 makes one 30, p4 none
    system._buy = buy  # type: ignore[attr-defined]  # b's input order in cycle 1 (test only)
    return system, cons


def _route(oi: Any, routes: dict[Product, list[tuple[str, int | None]]], kind_repl: bool,
           first: bool) -> list[SubOrder]:
    if kind_repl:  # b's input order of 10: one unit to p1, the rest to `tiny` (never accepted)
        return [SubOrder("p1", 1, oi.tokens // oi.quantity), SubOrder("tiny", oi.quantity - 1,
                                                                        oi.tokens - oi.tokens // oi.quantity)] \
            if first else [SubOrder("tiny", oi.quantity, oi.tokens)]
    plan = routes[oi.product]
    out, left_q, left_t = [], oi.quantity, oi.tokens
    for pid, q in plan:
        q = left_q if q is None else min(q, left_q)
        t = left_t if q == left_q else oi.tokens * q // oi.quantity
        if q:
            out.append(SubOrder(pid, q, t))
        left_q, left_t = left_q - q, left_t - t
    return out


def _play(system: System, cycle: int) -> CycleResult:
    for pid in system.producing_agents:
        reps = {10: system._buy} if pid == "b" and cycle == 1 and system._buy else {}  # type: ignore[attr-defined]
        system.producing_agent_action(pid, ProducingAgentCommand(False, False, replenishments=reps))
    system.start_ordering()
    for aid, agent in system.ordering_agents.items():
        view = agent.view(system.producer_infos)
        orders = {oid: _route(oi, ROUTES_FIRST if cycle == 1 else ROUTES_LATER, oi.kind == "replenishment",
                              cycle == 1)
                  for oid, oi in view.incoming.items()}
        system.ordering_agent_action(aid, OrderingAgentCommand(orders))
    return system.complete_cycle()


def _run(rule: str | None, cycles: int = ORDER_TTL + 1, **kw: Any) -> tuple[System, dict[str, _OneShotConsumer],
                                                                             list[CycleResult]]:
    system, cons = _economy(rule, **kw)
    return system, cons, [_play(system, c) for c in range(1, cycles + 1)]


# --- D4.1: off is today ---


def test_unset_is_left_out_of_the_digest_the_world_file_and_the_systems_attributes() -> None:
    off = _config(None)
    assert "partial_delivery" not in json.dumps(config_digest(off))
    assert config_digest(off) == config_digest(replace(off))  # unset is omitted
    assert config_digest(_config(BY_PART)) != config_digest(off)
    from tokenomics.env.spaces import _canonical_economy

    assert "partial_delivery" not in _canonical_economy(off)  # checkpoint fingerprints of unset worlds unchanged
    assert '"partial_delivery": "by_part"' in _canonical_economy(_config(BY_PART))
    from tokenomics.eval.events.world import config_json

    assert "partialDelivery" not in config_json(off) and '"partialDelivery":"by_part"' in config_json(_config(BY_PART))
    system = build_system(off, consumers={"c1": _OneShotConsumer("c1", 10, 1)})
    assert "partial_delivery" not in vars(system) and "partial_delivery_configured" not in vars(system)
    assert partial_delivery.apply(system, off) is system and system.partial_delivery is None


def test_the_setting_loads_and_is_validated(tmp_path: Path) -> None:
    cfg = load_config(REPO / "tokenomics" / "tokenomics" / "config" / "phase1.json")
    assert cfg.partial_delivery is None
    data = json.loads((REPO / "tokenomics" / "tokenomics" / "config" / "phase1.json").read_text())
    (tmp_path / "w.json").write_text(json.dumps({**data, "partialDelivery": BY_PART}))
    assert load_config(tmp_path / "w.json").partial_delivery == BY_PART
    (tmp_path / "bad.json").write_text(json.dumps({**data, "partialDelivery": "inside_part"}))
    with pytest.raises(ValueError, match="partial delivery must be one of"):
        load_config(tmp_path / "bad.json")
    validate_partial_delivery(replace(cfg, partial_delivery=BY_PART))


def test_all_or_nothing_is_todays_resolution() -> None:
    """The hand-built economy without the rule: c2's split order loses its delivered unit, c3's its made part."""
    system, cons, res = _run(None)
    assert res[0].consumer_completed_units == 2 and res[0].consumer_parts == ()
    assert res[-1].consumer_partial == 0 and res[-1].consumer_rejected == 2
    assert sum(r.consumer_completed_units for r in res) == 2


# --- D4.3: hand-checked two-part orders ---


def test_a_split_consumer_order_delivers_its_completed_part() -> None:
    """c2 wants 3 x 20: one unit to p2 (made in cycle 1), two to p3 (never accepted, bid again until the TTL). Under the
    rule the unit counts in cycle 1 and the order resolves partial at its TTL with the undelivered share of the TTL
    rejection score; the tokens of the two never-accepted units go back to c2, as a rejected order's do."""
    system, cons, res = _run(BY_PART)
    _, cons0, res0 = _run(None)
    c2_part = [p for p in res[0].consumer_parts if p.consumer_id == "c2"]
    assert [(p.product, p.quantity, p.placement_cycle) for p in c2_part] == [(20, 1, 1)]
    assert res[0].consumer_completed_units == res0[0].consumer_completed_units + 1 + 1  # c2's and c3's parts
    last = res[ORDER_TTL]
    out = {o.consumer_id: o for o in last.consumer_outcomes}
    assert (out["c2"].quantity, out["c2"].placement_cycle, out["c2"].completed, out["c2"].delivered) == (3, 1, False, 1)
    assert last.consumer_partial == 2 and last.consumer_partial_units == 2  # c2 and c3, one unit each
    assert cons["c2"].balance == cons0["c2"].balance  # the same refund: 250 - 100 burnt for the accepted unit
    assert sum(r.consumer_completed_units for r in res) == 2 + 1 + 1
    assert not system.orders


def test_a_part_that_fails_after_acceptance_leaves_the_other_part_delivered() -> None:
    """c3 wants 2 x 30: one unit to p4 (accepted, never made: p4 holds no input), one to p5 (made in cycle 1 from its
    stock). The made unit counts; p4's part fails with its tokens burnt, so nothing goes back to c3."""
    _, cons, res = _run(BY_PART)
    _, cons0, res0 = _run(None)
    assert [(p.consumer_id, p.quantity) for p in res[0].consumer_parts if p.product == 30] == [("c3", 1)]
    out = {o.consumer_id: o for r in res for o in r.consumer_outcomes}
    out0 = {o.consumer_id: o for r in res0 for o in r.consumer_outcomes}
    assert out["c3"].delivered == 1 and not out["c3"].completed and out0["c3"].delivered is None
    assert cons["c3"].balance == cons0["c3"].balance  # every token of c3's order was burnt at acceptance


def test_partial_scores_count_the_delivered_share() -> None:
    order_scores = {}
    for rule in (None, BY_PART):
        _, _, res = _run(rule)
        order_scores[rule] = res[ORDER_TTL].score
    # in the last cycle c2 (3 units, 1 delivered) resolves at its TTL (5 today) and c3 (2 units, 1 delivered) with
    # nothing left to bid or reserved once p4's part failed (3 today); under the rule each scores its undelivered share
    assert order_scores[None] - order_scores[BY_PART] == pytest.approx(5 + 3 - (5 * 2 / 3 + 3 * 1 / 2))


def test_a_split_input_order_part_arrives_and_the_inbound_follows() -> None:
    """b buys 3 x 10: one unit to p1 (made in cycle 1), two to `tiny` (never accepted). Under the rule the unit is in
    b's inventory from cycle 1's completion (usable from cycle 2) and its inbound falls to 2; at the TTL the order
    resolves partial and releases the other 2. All-or-nothing: nothing arrives, the inbound holds 3 until the TTL."""
    for rule, inv, inbound in ((BY_PART, [1, 1, 1], [2, 2, 0]), (None, [0, 0, 0], [3, 3, 0])):
        system, _ = _economy(rule, buy=3)
        b = system.producing_agents["b"]
        seen = []
        for c in range(1, ORDER_TTL + 2):
            r = _play(system, c)
            seen.append((b.inventory.get(10, 0), b.outstanding_inbound_units()))
        assert [s[0] for s in seen] == inv and [s[1] for s in seen] == inbound, rule
        assert (r.replenishment_partial, r.replenishment_rejected) == ((1, 0) if rule else (0, 1))


def test_an_order_with_nothing_delivered_resolves_rejected_as_today() -> None:
    """c2's order routed whole to p3 (never accepted) delivers nothing: it resolves rejected under both rules with the
    same outcome and refund, and no part of it is counted."""
    global ROUTES_FIRST
    keep = ROUTES_FIRST
    ROUTES_FIRST = {**keep, 20: [("p3", None)]}
    try:
        outs = {}
        for rule in (None, BY_PART):
            _, cons, res = _run(rule)
            outs[rule] = ([o for r in res for o in r.consumer_outcomes if o.consumer_id == "c2"], cons["c2"].balance,
                          [sum(p.quantity for p in r.consumer_parts if p.consumer_id == "c2") for r in res])
        assert outs[None] == outs[BY_PART]
        assert outs[None][0][0].completed is False and outs[None][0][0].delivered is None
    finally:
        ROUTES_FIRST = keep


# --- D4.4: composition and a deep copy ---


def test_the_record_carries_partial_resolutions_and_one_delivery_row_per_part() -> None:
    from tokenomics.domain import events as ev

    _, _, res = _run(BY_PART, record=True, buy=3)
    rows = [e for r in res for e in r.events]
    resolved = {e.order_id: e.outcome for e in rows if isinstance(e, ev.OrderResolvedRow)}
    assert sorted(v for v in resolved.values() if v == "partial") == ["partial"] * 3  # c2, c3 and b's input order
    deliveries = [(e.cycle, e.product, e.quantity) for e in rows if isinstance(e, ev.DeliveryRow)]
    assert deliveries == [(1, 10, 1)]


@pytest.mark.parametrize("mechanism", [None, "spend_cutoff"])
def test_the_rule_composes_with_the_fund_mechanism_and_a_deep_copy(mechanism: str | None) -> None:
    cfg = replace(_config(BY_PART), fund_mechanism=mechanism)
    cons = {"c1": _OneShotConsumer("c1", 10, 2), "c2": _OneShotConsumer("c2", 20, 3),
            "c3": _OneShotConsumer("c3", 30, 2)}
    system = partial_delivery.apply(build_system(cfg, consumers=cons), cfg)
    system.producing_agents["p5"].inventory = {10: 1}
    system._buy = 0  # type: ignore[attr-defined]
    fork = copy.deepcopy(system)
    assert fork.partial_delivery == BY_PART
    first = _play(system, 1)
    assert sum(p.quantity for p in first.consumer_parts) == 4
    again = _play(fork, 1)  # the copy plays apart; the live system's state is untouched by it
    assert again.consumer_parts == first.consumer_parts and system.cycle_counter == fork.cycle_counter


def test_the_rule_composes_with_the_fund_rule() -> None:
    cfg = replace(_config(BY_PART), fund_rule="cutoff_spill")
    cfg.validate()
    system = partial_delivery.apply(build_system(cfg, consumers={
        "c1": _OneShotConsumer("c1", 10, 2), "c2": _OneShotConsumer("c2", 20, 3), "c3": _OneShotConsumer("c3", 30, 0)}),
        cfg)
    system._buy = 3  # type: ignore[attr-defined]
    r = _play(system, 1)
    assert system.producing_agents["b"].inventory.get(10, 0) == 1 and r.consumer_completed_units == 3


# --- ruling 2: the rule is played or the system refuses ---


def test_a_system_whose_world_sets_the_rule_refuses_without_apply() -> None:
    system = build_system(_config(BY_PART), consumers={"c1": _OneShotConsumer("c1", 10, 1)})
    assert system.partial_delivery_configured == BY_PART and system.partial_delivery is None
    for pid in system.producing_agents:
        system.producing_agent_action(pid, ProducingAgentCommand(False, False))
    system.start_ordering()
    with pytest.raises(RuntimeError, match=r"domain\.partial_delivery\.apply"):
        system.complete_cycle()


def test_the_market_builder_applies_the_rule_itself() -> None:
    from tokenomics.domain.market_system import build_market_system

    for record in (False, True):
        system = build_market_system(_config(BY_PART), {"c1": _OneShotConsumer("c1", 10, 2)}, record_events=record)
        assert system.partial_delivery == BY_PART
        for pid in system.producing_agents:
            system.producing_agent_action(pid, ProducingAgentCommand(False, False))
        system.start_ordering()
        for aid, agent in system.ordering_agents.items():
            view = agent.view(system.producer_infos)
            system.ordering_agent_action(aid, OrderingAgentCommand(
                {oid: [SubOrder("p1", oi.quantity, oi.tokens)] for oid, oi in view.incoming.items()}))
        parts = system.complete_cycle().consumer_parts
        assert [(p.consumer_id, p.product, p.quantity) for p in parts] == [("c1", 10, 2)]


def test_the_env_applies_the_world_rule_at_reset() -> None:
    from tokenomics.env.aec_env import TokenomicsAECEnv

    cfg = load_config(REPO / "tokenomics" / "tokenomics" / "config" / "phase1.json")
    for rule in (None, BY_PART):
        env = TokenomicsAECEnv(replace(cfg, partial_delivery=rule), horizon=3)
        env.reset(seed=0)
        assert env.system.partial_delivery == rule


# --- D4.2: on without a split is today (both stacks, horizon 12, today's fund rule and `spend_cutoff`) ---

EXP0144 = REPO / "experiments" / "EXP-0144-m6-fund-budget-first" / "artifacts" / "run"
TURN = REPO / "experiments" / "EXP-0126-m6-turn-imitation-v15" / "artifacts" / "models.pt"
START = REPO / "experiments" / "EXP-0110-m6-stage0" / "artifacts" / "start_models.pt"
HAVE_SELECTION = (EXP0144 / "selection.json").exists() and (EXP0144 / "selection.json").stat().st_size > 1000
TIMING = ("seconds", "finished_at", "es_seconds")  # wall-clock fields only


@contextlib.contextmanager
def _delivering(rule: str | None) -> Iterator[None]:
    """The job path's world under `rule` (`routing_audit.job_config` swapped, as the fund drivers swap it)."""
    from tokenomics.eval import routing_audit as ra

    original = ra.job_config
    ra.job_config = lambda job: replace(original(job), partial_delivery=rule)  # type: ignore[assignment]
    try:
        yield
    finally:
        ra.job_config = original


def _rows_both_rules(arm: str, mechanism: bool) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    from tokenomics.train import m6_indep_read as ir
    from tokenomics.train import m6_slack_read as sr
    from tokenomics.train import m6_ttl_budget_first as m

    doc = sr.load_selection(EXP0144 / m.SELECTION_FILE)
    job = next(j for j in m.read_jobs(doc, EXP0144 / m.SELECTION_FILE, {12: 12, 42: 12}, str(TURN), str(START),
                                      record=False, worlds={12: 1}, episodes=1, replicates=[0], arms=[arm],
                                      ttls=[2]))
    play = m.play_job if mechanism else ir.play_job  # spend_cutoff, or today's fund rule
    in_force: list[str] = []
    from tokenomics.env import aec_env

    reset = aec_env.TokenomicsAECEnv.reset

    def seen_reset(self: Any, *a: Any, **k: Any) -> Any:
        out = reset(self, *a, **k)
        in_force.append(str(self.system.partial_delivery))
        return out

    aec_env.TokenomicsAECEnv.reset = seen_reset  # type: ignore[method-assign]
    try:
        plain = play(job)
        with _delivering(BY_PART):
            ruled = play(job)
    finally:
        aec_env.TokenomicsAECEnv.reset = reset  # type: ignore[method-assign]
    return plain, ruled, in_force


@pytest.mark.skipif(not HAVE_SELECTION, reason="EXP-0144's selection is not lfs-pulled")
@pytest.mark.parametrize("mechanism", [False, True])
def test_the_hand_written_stack_routes_whole_so_the_rule_changes_no_row(mechanism: bool) -> None:
    from tokenomics.train import m6_ttl_budget_first as m

    plain, ruled, in_force = _rows_both_rules(m.K5, mechanism)
    assert "units" in plain and in_force == ["None", "by_part"]
    assert {k: v for k, v in ruled.items() if k not in TIMING} == {k: v for k, v in plain.items() if k not in TIMING}


@pytest.mark.skipif(not (HAVE_SELECTION and TURN.exists() and START.exists()), reason="selection or checkpoints")
@pytest.mark.parametrize("mechanism", [False, True])
def test_the_learned_stack_under_producer_turns_routes_whole_so_the_rule_changes_no_row(mechanism: bool) -> None:
    pytest.importorskip("torch")
    from tokenomics.train import m6_ttl_budget_first as m

    plain, ruled, in_force = _rows_both_rules(m.V15, mechanism)
    assert "units" in plain and in_force == ["None", "by_part"]
    assert {k: v for k, v in ruled.items() if k not in TIMING} == {k: v for k, v in plain.items() if k not in TIMING}
