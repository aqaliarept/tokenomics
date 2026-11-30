"""The producing agent's market view (add-producer-market-observations task 1.1; design.md D1-D4.4, rulings 1-9;
ADR-0067). Off: `build_system` builds today's classes and no market statistic (the GOLDEN rows are
`test_domain_events.py`'s, run beside this file). On: no episode changes (plain auction, producer turns, acceptance
rule, budget-first, record on, shocks on). Hand-checked values on a tiny world with a three-step chain, two suppliers
of one product and a producer with two capacity types. Leak tests, outage -> `hidden`, coverage, deep copy."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import replace
from fractions import Fraction
from typing import Any

import pytest

from tokenomics.domain import RecordingSystem, System, build_system
from tokenomics.domain.budget_first import BUDGET_FIRST_COVERAGE, BudgetFirstSystem, RecordingBudgetFirstSystem
from tokenomics.domain.common import f32
from tokenomics.domain.config import (
    Configuration,
    ConsumerConfig,
    ProcessSheet,
    ProducingAgentConfig,
    Restoration,
    Upgrade,
)
from tokenomics.domain.market_system import (
    MARKET_VIEW_COVERAGE,
    BudgetFirstMarketViewSystem,
    MarketViewSystem,
    ProductionTap,
    RecordingBudgetFirstMarketViewSystem,
    RecordingMarketViewSystem,
    build_market_system,
    default_consumers,
)
from tokenomics.domain.market_view import (
    ECONOMY_GROUPS,
    SUPPLIER_GROUPS,
    HeldPrice,
    PriceRange,
    ProducerMarketView,
    reason_group,
    recipe_content,
)
from tokenomics.domain.order import Order
from tokenomics.domain.ordering_agent import OrderingAgentCommand, SubOrder
from tokenomics.domain.producing_agent import ProducingAgentCommand
from tokenomics.domain.recording import SNAPSHOT_COVERAGE
from tokenomics.domain.shocks import ShockEvent, ShockKind, ShockTarget
from tokenomics.env import aec_env
from tokenomics.eval.events import record

# --- a tiny world: raw 1 (two suppliers), raw 2, intermediate 3 (two capacity types), final 4 ---

NOOP = ProducingAgentCommand(False, False)


def _producer(pid: str, caps: dict[str, int], produces: set[int]) -> ProducingAgentConfig:
    t = sorted(caps)[0]
    return ProducingAgentConfig(pid, caps, 0, Restoration(1, 1, t, cost=10), Upgrade(1, 1, t, cost=10),
                                produces=frozenset(produces), inventory_limit=50, replenish_cost_per_unit=5)


def tiny(*, fund_mechanism: str | None = None) -> Configuration:
    cfg = Configuration(
        cycle_emission=200,
        process_sheets=[ProcessSheet(1, {"a": 1}), ProcessSheet(2, {"b": 2}),
                        ProcessSheet(3, {"a": 1, "b": 1}, {1: 2}), ProcessSheet(4, {"c": 1}, {3: 1, 2: 1})],
        producer_configs=[_producer("pR1", {"a": 4}, {1}), _producer("pR2", {"a": 10}, {1}),
                          _producer("pS", {"b": 10}, {2}), _producer("pM", {"a": 10, "b": 10}, {3}),
                          _producer("pF", {"c": 10}, {4})],
        consumers=[ConsumerConfig("cF", 4, schedule=((4, 2),)), ConsumerConfig("c1", 1, schedule=((1, 3),))],
        fund_mechanism=fund_mechanism)
    cfg.validate()
    return cfg


Router = Callable[[Order], list[tuple[str, int]] | None]


def step(s: System, cmds: dict[str, ProducingAgentCommand], router: Router) -> Any:
    """One cycle: commands (others NOOP, in producer order), the fund pass, routing (`router` gives each order's
    (producer, units) slices; None skips that order's ordering agent this cycle), production."""
    for pid in s.producing_agents:
        s.producing_agent_action(pid, cmds.get(pid, NOOP))
    s.start_ordering()
    for aid in s.ordering_agents:
        view = s.ordering_agent_view(aid)
        if not view.incoming:
            continue
        plan: dict[str, list[SubOrder]] = {}
        for oid, oi in view.incoming.items():
            slices = router(s.orders[oid])
            if slices is None:
                break
            left, subs = oi.tokens, []
            for i, (pid, q) in enumerate(slices):
                t = left if i == len(slices) - 1 else oi.tokens * q // oi.quantity
                subs.append(SubOrder(pid, q, t))
                left -= t
            plan[oid] = subs
        else:
            s.ordering_agent_action(aid, OrderingAgentCommand(plan))
    return s.complete_cycle()


def route(table: dict[tuple[str, int], list[tuple[str, int]] | None]) -> Router:
    """Route by (owner, product): consumer id or producer id. Quantities scale to what is left of the order."""

    def r(o: Order) -> list[tuple[str, int]] | None:
        owner = o.consumer_request.consumer_id if o.consumer_request else o.producer_id()
        plan = table[(owner, o.product)]
        if plan is None:
            return None
        q = o.unresolved_quantity()
        if len(plan) == 1:
            return [(plan[0][0], q)]
        return plan
    return r


BASE = {("c1", 1): [("pR1", 3)], ("cF", 4): [("pF", 2)]}


def _sup(v: ProducerMarketView, product: int, supplier: str, role: str = "input") -> Any:
    return next(r for r in v.suppliers if r.role == role and r.product == product and r.supplier == supplier)


# --- off: today's classes and nothing kept ---


def test_build_system_is_unchanged_and_keeps_no_market() -> None:
    cfg = tiny()
    assert type(build_system(cfg)) is System and type(build_system(cfg, record_events=True)) is RecordingSystem
    s = build_system(cfg)
    assert not hasattr(s, "market") and s.producer_entity_view("pM").market is None
    assert "produce" not in vars(s.producing_agents["pM"])
    assert type(build_system(tiny(fund_mechanism="spend_cutoff"))) is BudgetFirstSystem


def test_builders_make_the_same_consumers_and_compose_the_classes() -> None:
    for cfg in (tiny(), record.world_config(3), record.world_config(4, regime="shocked")):
        a, b = build_system(cfg), build_market_system(cfg)
        assert [(k, type(c).__name__, vars(c)) for k, c in a.consumers.items()] == \
               [(k, type(c).__name__, vars(c)) for k, c in b.consumers.items()]
        fresh = default_consumers(cfg)  # before the constructor's first cycle, as build_system makes them
        assert {k: (type(c), c._schedule if hasattr(c, "_schedule") else c._product) for k, c in fresh.items()} == \
               {k: (type(c), c._schedule if hasattr(c, "_schedule") else c._product) for k, c in a.consumers.items()}
    cases = {(None, False): MarketViewSystem, (None, True): RecordingMarketViewSystem,
             ("spend_cutoff", False): BudgetFirstMarketViewSystem,
             ("spend_cutoff", True): RecordingBudgetFirstMarketViewSystem}
    for (mech, rec), cls in cases.items():
        s = build_market_system(tiny(fund_mechanism=mech), record_events=rec)
        assert type(s) is cls and s.record_events is rec
        assert isinstance(s, RecordingSystem) is rec and isinstance(s, BudgetFirstSystem) is (mech is not None)
        assert all(isinstance(p.produce, ProductionTap) for p in s.producing_agents.values())
    assert RecordingBudgetFirstMarketViewSystem.__mro__[1:6] == (
        MarketViewSystem, RecordingBudgetFirstSystem, BudgetFirstSystem, RecordingSystem, System)


# --- on: no episode changes ---


def _play(cfg: Configuration, *, market: bool, horizon: int = 30, turns: bool = False, rec: bool = False,
          acceptance: bool = False, monkeypatch: pytest.MonkeyPatch) -> Any:
    from tokenomics.env import TokenomicsAECEnv
    from tokenomics.eval.baselines import PRODUCING_BASELINES
    from tokenomics.eval.rotation_routers import ordering_round_robin
    from tokenomics.eval.runner import run_episode

    with monkeypatch.context() as m:
        if market:
            m.setattr(aec_env, "build_system", build_market_system)
        env = TokenomicsAECEnv(config=cfg, horizon=horizon, producer_turns=turns)
        env.record_events = rec
        if acceptance:
            from tokenomics.eval.acceptance import ACCEPTANCE_POLICIES
            env.acceptance_rule = next(iter(ACCEPTANCE_POLICIES.values()))
        stats = run_episode(env, PRODUCING_BASELINES["entity_planner"], ordering_round_robin, seed=1)
    return record.stats_json(stats), env


@pytest.mark.parametrize("case", ["calm-auction", "shocked-auction", "shocked-turns", "shocked-acceptance",
                                  "shocked-record", "calm-spend_cutoff-turns", "shocked-spend_receipts-record"])
def test_the_market_view_changes_no_episode(case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    parts = case.split("-")
    cfg = record.world_config(3 if parts[0] == "calm" else 4, regime=parts[0])
    mech = next((p for p in parts if p.startswith("spend_")), None)
    if mech:
        cfg = replace(cfg, fund_mechanism=mech)
    kw = {"turns": "turns" in parts, "rec": "record" in parts, "acceptance": "acceptance" in parts}
    off, env_off = _play(cfg, market=False, monkeypatch=monkeypatch, **kw)
    on, env_on = _play(cfg, market=True, monkeypatch=monkeypatch, **kw)
    assert on == off
    assert repr(env_on.event_log) == repr(env_off.event_log)
    s = env_on.system
    assert isinstance(s, MarketViewSystem) and not isinstance(env_off.system, MarketViewSystem)
    for pid, p in s.producing_agents.items():  # receipts = the tokens of the last cycle's accepted bids
        assert s.market.receipts[pid][0] == p.funds
        if s.state == 0 and not s.is_dead():
            v = s.market_view(pid)
            assert len(v.suppliers) == sum(len(s.market.structure.declarers[g]) for _r, g in s.market.structure.slots[pid])


# --- hand-checked values (D4.2) ---


def test_recipe_content_three_step_chain_and_a_circular_recipe() -> None:
    sheets = {ps.product: ps for ps in tiny().process_sheets}
    c = recipe_content(sheets)
    assert c[4] == {4: 1, 3: 1, 1: 2, 2: 1} and c[3] == {3: 1, 1: 2} and c[1] == {1: 1}
    circ = {5: ProcessSheet(5, {"a": 1}, {6: 2}), 6: ProcessSheet(6, {"a": 1}, {5: 3, 7: 1}),
            7: ProcessSheet(7, {"a": 1})}
    cc = recipe_content(circ)
    assert cc[5] == {5: 1, 6: 2, 7: 2} and cc[6] == {6: 1, 5: 3, 7: 1}  # 5 inside 6 inside 5: not counted


def test_supplier_rows_follow_the_eligibility_rule() -> None:
    """Ruling 6: the producers declaring the slot's product (ADR-0028), the buyer itself only when it declares it;
    one row set per order slot (ruling 10)."""
    s = build_market_system(tiny())
    rows = {pid: [(r.role, r.product, r.supplier) for r in s.market_view(pid).suppliers] for pid in s.producing_agents}
    # pM buys product 1 as an input of 3 and for restoration and upgrade: three slots, never one
    assert rows["pM"] == [(role, 1, s_) for role in ("input", "restoration", "upgrade") for s_ in ("pR1", "pR2")]
    assert rows["pF"] == [("restoration", 1, "pR1"), ("restoration", 1, "pR2"), ("upgrade", 1, "pR1"),
                          ("upgrade", 1, "pR2"), ("input", 2, "pS"), ("input", 3, "pM")]
    # pR1 buys 1 for restoration and upgrade and declares it: itself included
    assert rows["pR1"] == [(role, 1, s_) for role in ("restoration", "upgrade") for s_ in ("pR1", "pR2")]
    for pid in s.producing_agents:
        v = s.market_view(pid)
        assert [(b.role, b.product) for b in v.slots] == list(s.market.structure.slots[pid])
        for role, g in s.market.structure.slots[pid]:
            eligible = sorted(q for q, a in s.producing_agents.items() if g in a.produces)
            assert [r.supplier for r in v.suppliers if (r.role, r.product) == (role, g)] == eligible


def test_hand_checked_chain_prices_outcomes_delay_unfunded_unrouted() -> None:
    s = build_market_system(tiny())
    # cycle 1: pM buys 3 units of 1 (target 15, funded 15), routed to pR1 where c1's dearer bid displaces it
    v1 = s.market_view("pM")
    assert v1.slot_row("input", 1).accepted_price == PriceRange(0.0, 0.0, 0, False)
    assert v1.declared[0].derived_demand == 2  # cF orders 2 units of 4; 3 is in 4 once
    assert s.market_view("pR1").declared[0].derived_demand == 2 * 2 + 3  # 2 x content(1, 4) + c1's 3
    step(s, {"pM": ProducingAgentCommand(False, False, replenishments={1: 3})},
         route({**BASE, ("pM", 1): [("pR1", 3)]}))
    v = s.market_view("pM")
    b = v.slot_row("input", 1)
    assert b is not None and b.suppliers == 2
    assert b.outcomes.flows == pytest.approx({"ordered": 0.9, "funded": 0.9, "accepted": 0.0, "delivered": 0.0})
    assert b.outcomes.lost == 0.0 and not b.outcomes.delivered_any  # still open: lost only when it resolves
    assert b.own_order_price == HeldPrice(5.0, 0, True) and b.own_lost_on_price == HeldPrice(5.0, 0, True)
    assert b.own_accepted_price == HeldPrice(0.0, 0, False)
    assert b.accepted_price == PriceRange(50 / 3, 50 / 3, 0, True)  # c1's bid: 50 tokens for 3 units
    assert b.lowest_entry_price == f32(50 / 3) and b.entry_known  # pR1's cut-off x 1 capacity unit; pR2 none
    r1, r2 = _sup(v, 1, "pR1"), _sup(v, 1, "pR2")
    assert r1.outcomes.flows == pytest.approx({"ordered": 0.9, "accepted": 0.0, "delivered": 0.0})
    assert r1.outcomes.lost_by_group == pytest.approx(
        {"price": 0.9, "capacity": 0.0, "late": 0.0, "declined": 0.0, "hidden": 0.0})
    assert r1.own_routed_price == HeldPrice(5.0, 0, True) and r1.own_lost_on_price == HeldPrice(5.0, 0, True)
    assert r2.outcomes.flows == {"ordered": 0.0, "accepted": 0.0, "delivered": 0.0}
    assert r2.accepted_price.known is False and r2.entry_known is False and r2.entry_price == 0.0
    assert (r1.entry_age, r2.entry_age, b.entry_unknown) == (0, 0, 1)  # pR2 has accepted nothing yet
    vr1 = s.market_view("pR1")
    assert (vr1.receipts, vr1.receipts_ema) == (50, 15.0) and (v.receipts, v.receipts_ema) == (0, 0.0)
    assert (vr1.declared[0].derived_demand, vr1.declared[0].downstream_stock) == (2 * 2 + 3, 3)  # pM's 3 in flight
    assert v.declared[0].derived_demand == 2 and v.declared[0].downstream_stock == 0
    assert (v.budget, v.budget_known, v.budget_share, v.fund) == (0, False, 0.0, 100)

    # cycle 2: the same order, routed whole to pR2, accepted and delivered: delay 1
    step(s, {}, route({**BASE, ("pM", 1): [("pR2", 3)]}))
    v = s.market_view("pM")
    b = v.slot_row("input", 1)
    assert b.outcomes.flows == pytest.approx({"ordered": 0.63, "funded": 0.63, "accepted": 0.9, "delivered": 0.9})
    assert (b.outcomes.delay, b.outcomes.delivered_any, b.outcomes.lost) == (1.0, True, 0.0)
    assert b.own_accepted_price == HeldPrice(5.0, 0, True) and b.own_lost_on_price == HeldPrice(5.0, 1, True)
    assert b.own_order_price == HeldPrice(5.0, 1, True)
    assert b.accepted_price == PriceRange(50 / 3, 5.0, 0, True) and b.lowest_entry_price == 5.0
    # ruling 12: the lowest accepted price's average (cycle 1's low 50/3, then cycle 2's 5) and the last displaced
    # price (pM's 5 per unit in cycle 1, none in cycle 2: held, age 1)
    assert b.accepted_low_avg.value == pytest.approx(0.3 * 5.0 + 0.7 * (50 / 3))
    assert (b.accepted_low_avg.age, b.accepted_low_avg.known) == (0, True)
    assert b.displaced_price == HeldPrice(5.0, 1, True)
    assert _sup(v, 1, "pR2").displaced_price == HeldPrice(0.0, 0, False)
    low1 = _sup(v, 1, "pR1").accepted_low_avg  # pR1: c1's 50/3 in both cycles
    assert low1.value == pytest.approx(50 / 3) and (low1.age, low1.known) == (0, True)
    r1, r2 = _sup(v, 1, "pR1"), _sup(v, 1, "pR2")
    assert r2.outcomes.flows == pytest.approx({"ordered": 0.9, "accepted": 0.9, "delivered": 0.9})
    # the supplier's delay runs from routing (cycle 2), the order's from placement (cycle 1)
    assert (r2.outcomes.delay, r2.entry_price, r2.accepted_price) == (0.0, 5.0, PriceRange(5.0, 5.0, 0, True))
    assert (r1.entry_age, r2.entry_age, b.entry_unknown) == (0, 0, 0)
    assert r1.outcomes.lost_by_group["price"] == pytest.approx(0.63) and not r1.outcomes.delivered_any
    assert r1.own_lost_on_price == HeldPrice(5.0, 1, True) and r1.accepted_price == PriceRange(50 / 3, 50 / 3, 0, True)
    assert s.market_view("pR1").declared[0].downstream_stock == 3  # pM holds 3 units of 1 now

    # cycle 3: pM asks 30 units (150 > its budget 100: funded 100) and an upgrade (unfunded, expires now); its
    # ordering agent routes nothing for three cycles, so the 30 units expire at cycle 5 unrouted. The upgrade buys
    # product 1 too, but it is its own slot (ruling 10): its loss never reaches the input slot
    skip = {**BASE, ("pM", 1): None}
    step(s, {"pM": ProducingAgentCommand(False, True, replenishments={1: 30})}, route(skip))
    up = s.market_view("pM").slot_row("upgrade", 1)
    assert up.outcomes.lost_by_group["unfunded"] == pytest.approx(0.3)
    assert up.outcomes.flows["ordered"] == pytest.approx(0.3) and up.outcomes.flows["funded"] == 0.0
    assert not up.own_order_price.known  # unfunded: it carried no tokens
    b = s.market_view("pM").slot_row("input", 1)
    assert b.outcomes.lost_by_group["unfunded"] == 0.0
    assert b.outcomes.flows["ordered"] == pytest.approx(0.3 * 30 + 0.7 * 0.63)
    assert b.outcomes.flows["funded"] == pytest.approx(0.3 * 30 + 0.7 * 0.63)
    assert b.own_order_price == HeldPrice(100 / 30, 0, True)  # funded orders only
    assert (b.outcomes.delay, b.outcomes.delivered_any) == (1.0, True)  # held: no delivery this cycle
    step(s, {}, route(skip))
    step(s, {}, route(skip))
    b = s.market_view("pM").slot_row("input", 1)
    assert b.outcomes.lost_by_group["unrouted"] == pytest.approx(9.0)
    assert s.market_view("pM").slot_row("upgrade", 1).outcomes.lost_by_group["unfunded"] == pytest.approx(0.3 * 0.49)
    assert b.outcomes.delay == 1.0 and not s.market.orders
    r2 = _sup(s.market_view("pM"), 1, "pR2")
    assert r2.entry_known and r2.entry_age == 3  # pR2 last accepted a bid in cycle 2; this is cycle 6


def test_one_product_as_input_and_restoration_stays_two_slots() -> None:
    """Ruling 10: pM buys product 1 as a recipe input and as its restoration product. In one cycle the restoration
    order (10 tokens for 1 unit) is routed to pR2 and delivered; the input order (10 tokens for 2 units) is routed to
    pR1, where c1's dearer bid displaces it. The two slots keep their own prices and fates; nothing mixes."""
    s = build_market_system(tiny())

    def router(o: Order) -> list[tuple[str, int]] | None:
        if o.consumer_request is not None:
            return {"c1": [("pR1", 3)], "cF": [("pF", 2)]}[o.consumer_request.consumer_id]
        return [("pR2", 1)] if o.investment_request is not None else [("pR1", o.unresolved_quantity())]

    step(s, {"pM": ProducingAgentCommand(True, False, replenishments={1: 2})}, router)
    v = s.market_view("pM")
    inp, rest = v.slot_row("input", 1), v.slot_row("restoration", 1)
    assert inp.own_order_price == HeldPrice(5.0, 0, True) and rest.own_order_price == HeldPrice(10.0, 0, True)
    assert inp.own_lost_on_price == HeldPrice(5.0, 0, True) and not rest.own_lost_on_price.known
    assert rest.own_accepted_price == HeldPrice(10.0, 0, True) and not inp.own_accepted_price.known
    assert rest.outcomes.flows == pytest.approx({"ordered": 0.3, "funded": 0.3, "accepted": 0.3, "delivered": 0.3})
    assert (rest.outcomes.delay, rest.outcomes.delivered_any) == (0.0, True)
    assert inp.outcomes.flows == pytest.approx({"ordered": 0.6, "funded": 0.6, "accepted": 0.0, "delivered": 0.0})
    assert not inp.outcomes.delivered_any and inp.outcomes.lost == 0.0  # still open
    assert _sup(v, 1, "pR1").outcomes.lost_by_group["price"] == pytest.approx(0.6)
    assert _sup(v, 1, "pR1", "restoration").outcomes.flows["ordered"] == 0.0
    assert _sup(v, 1, "pR2", "restoration").outcomes.flows["delivered"] == pytest.approx(0.3)
    assert _sup(v, 1, "pR2").outcomes.flows["ordered"] == 0.0
    # the market's prices are the product's: the same for both slots (c1's 50 / 3 and the restoration's 10)
    assert inp.accepted_price == rest.accepted_price == PriceRange(50 / 3, 10.0, 0, True)
    assert inp.accepted_low_avg == rest.accepted_low_avg == HeldPrice(10.0, 0, True)  # the first round sets it
    assert inp.displaced_price == rest.displaced_price == HeldPrice(5.0, 0, True)  # the product's, any buyer
    assert v.slot_row("upgrade", 1).outcomes.flows["ordered"] == 0.0


def test_an_own_order_outside_every_order_slot_is_refused() -> None:
    """A replenishment of a product none of pM's recipes takes (product 2) would be keyed ("input", 2), which is none of
    pM's order slots; the statistics raise, naming producer, product and role, instead of dropping it."""
    s = build_market_system(tiny())
    with pytest.raises(ValueError, match=r"producer pM placed a 'input' order for product 2"):
        step(s, {"pM": ProducingAgentCommand(False, False, replenishments={2: 1})},
             route({**BASE, ("pM", 2): [("pS", 1)]}))


def test_displaced_until_it_expires_reads_price_at_both_levels() -> None:
    """Spec: an order that fits its supplier's capacity but loses to dearer bids is lost in group `price`."""
    s = build_market_system(tiny())
    t = route({**BASE, ("pM", 1): [("pR1", 3)]})
    step(s, {"pM": ProducingAgentCommand(False, False, replenishments={1: 3})}, t)
    step(s, {}, t)
    step(s, {}, t)  # the order's TTL (2) fires
    b = s.market_view("pM").slot_row("input", 1)
    assert b.outcomes.lost_by_group == pytest.approx({g: (0.3 * 3 if g == "price" else 0.0) for g in ECONOMY_GROUPS})
    r1 = _sup(s.market_view("pM"), 1, "pR1")
    assert r1.outcomes.lost_by_group["price"] == pytest.approx(0.3 * 3 * (1 + 0.7 + 0.49))
    assert r1.own_lost_on_price == HeldPrice(5.0, 0, True)


def test_capacity_late_and_the_two_type_entry_price() -> None:
    """no_fit -> `capacity`; a reservation that waits past its TTL -> `late`; pM's recipe for 3 takes a and b, so its
    entry price for 3 is its cut-off x 2 capacity units (ruling 9)."""
    s = build_market_system(tiny())
    t = route({("c1", 1): [("pR2", 3)], ("cF", 4): [("pF", 2)], ("pM", 1): [("pR1", 6)], ("pF", 3): [("pM", 1)]})
    step(s, {"pM": ProducingAgentCommand(False, False, replenishments={1: 6}),
             "pF": ProducingAgentCommand(False, False, replenishments={3: 1})}, t)
    vm = s.market_view("pM")
    assert _sup(vm, 1, "pR1").outcomes.lost_by_group["capacity"] == pytest.approx(1.8)  # 6 units > pR1's 4
    vf = s.market_view("pF")
    rm = _sup(vf, 3, "pM")
    assert rm.outcomes.flows["accepted"] == pytest.approx(0.3)  # pM reserved: no input 1 in stock
    cut = s.producing_agents["pM"].cut_off_price
    assert rm.entry_price == cut * 2 and vf.slot_row("input", 3).lowest_entry_price == cut * 2
    assert rm.accepted_price == PriceRange(5.0, 5.0, 0, True)  # pF's order: 5 tokens for 1 unit
    t2 = route({("c1", 1): [("pR2", 3)], ("cF", 4): [("pF", 2)], ("pM", 1): None, ("pF", 3): [("pM", 1)]})
    step(s, {}, t2)
    step(s, {}, t2)
    vf = s.market_view("pF")
    assert vf.slot_row("input", 3).outcomes.lost_by_group["late"] == pytest.approx(0.3)
    assert _sup(vf, 3, "pM").outcomes.lost_by_group["late"] == pytest.approx(0.3)


def _outage(producer: str, start: int, duration: int) -> ShockEvent:
    return ShockEvent(ShockKind.PRODUCER_OUTAGE, ShockTarget(producer=producer), start, duration, 1.0)


def test_an_outage_reads_hidden_and_is_never_named() -> None:
    s = build_market_system(tiny(), consumers=None, shock_schedule=(_outage("pR2", 2, 1),))
    skip = route({**BASE, ("pM", 1): None})
    step(s, {"pM": ProducingAgentCommand(False, False, replenishments={1: 3})}, skip)
    res = step(s, {}, route({**BASE, ("pM", 1): [("pR2", 3)]}))
    assert any(b.reason == "outage" for b in res.bid_outcomes)  # the domain's diagnostic trace has it
    step(s, {}, skip)  # TTL fires
    v = s.market_view("pM")
    b, r2 = v.slot_row("input", 1), _sup(v, 1, "pR2")
    assert b.outcomes.lost_by_group["hidden"] == pytest.approx(0.9)
    assert r2.outcomes.lost_by_group["hidden"] == pytest.approx(0.3 * 3 * 0.7)
    assert "outage" not in repr(v) and "outage" not in repr(vars(s.market))
    assert reason_group("rejected", "outage") == "hidden" and reason_group("rejected", "a_policy_reason") == "declined"
    with pytest.raises(ValueError):
        reason_group("failed", "unknown")


def test_the_budget_is_known_under_a_budget_first_mechanism() -> None:
    s = build_market_system(tiny(fund_mechanism="spend_cutoff"))
    for _ in range(2):
        for pid in s.producing_agents:
            v = s.market_view(pid)
            assert v.budget_known and v.budget == s.producer_budget(pid) and v.fund == s.investment_fund
            assert v.budget_share == v.budget / v.fund
        step(s, {"pM": ProducingAgentCommand(False, False, replenishments={1: 3})},
             route({**BASE, ("pM", 1): [("pR2", 3)]}))
    assert sum(s.market_view(p).budget for p in s.producing_agents) == s.investment_fund
    assert Fraction(s.market_view("pR1").budget, s.investment_fund) != Fraction(1, 5)  # priced producers moved


# --- D1: the information set (leak tests) ---


def _mid(cfg: Configuration) -> System:
    s = build_market_system(cfg)
    t = route({**BASE, ("pM", 1): [("pR1", 3)], ("pF", 3): [("pM", 1)], ("pF", 2): [("pS", 1)]})
    step(s, {"pM": ProducingAgentCommand(False, False, replenishments={1: 3})}, t)
    step(s, {"pF": ProducingAgentCommand(False, False, replenishments={3: 1, 2: 1})}, t)
    return s


@pytest.mark.parametrize("mech", [None, "spend_cutoff"])
def test_the_view_ignores_acting_order_and_others_same_cycle_commands(mech: str | None) -> None:
    base = _mid(tiny(fund_mechanism=mech))
    others = {"pF": ProducingAgentCommand(True, False, replenishments={3: 2, 2: 2}),
              "pM": ProducingAgentCommand(False, True, replenishments={1: 7}),
              "pS": ProducingAgentCommand(True, False)}
    for reader in base.producing_agents:
        first = copy.deepcopy(base)
        want = first.producer_entity_view(reader)  # read before anyone acts
        for order in (list(base.producing_agents), list(reversed(base.producing_agents))):
            for cmds in ({}, others):
                s = copy.deepcopy(base)
                for pid in order:
                    if pid != reader:
                        s.producing_agent_action(pid, cmds.get(pid, NOOP))
                assert s.producer_entity_view(reader).market == want.market, (reader, order, bool(cmds))
                assert s.producer_entity_view(reader) == want, (reader, order, bool(cmds))


@pytest.mark.parametrize("turns", [False, True])
@pytest.mark.parametrize("mech", [None, "spend_cutoff"])
def test_the_view_is_the_same_at_the_accept_turn(turns: bool, mech: str | None) -> None:
    """The view is readable in the ordering phase too (the accept turn): after the other producers' commands, their
    fund-turn scores, the fund pass, routing and the other producers' accept turns, every producer's view equals its
    placement-phase read (plain auction path and producer-turn path)."""
    from tokenomics.domain.producing_agent import TurnDecision

    base = _mid(tiny(fund_mechanism=mech))
    others = {"pF": ProducingAgentCommand(True, False, replenishments={3: 2, 2: 2}),
              "pM": ProducingAgentCommand(False, True, replenishments={1: 7}),
              "pS": ProducingAgentCommand(True, False)}
    for reader in base.producing_agents:
        want = copy.deepcopy(base).market_view(reader)
        s = copy.deepcopy(base)
        for pid in s.producing_agents:
            s.producing_agent_action(pid, NOOP if pid == reader else others.get(pid, NOOP))
        if turns:
            for pid in s.producing_agents:
                if pid != reader:
                    s.set_funding_priorities(pid, [float(k) for k in range(len(s.funding_requests(pid)))])
        s.start_ordering()
        for aid in s.ordering_agents:
            view = s.ordering_agent_view(aid)
            if view.incoming:
                s.ordering_agent_action(aid, OrderingAgentCommand({
                    oid: [SubOrder(sorted(view.eligible[oid])[0], oi.quantity, oi.tokens)]
                    for oid, oi in view.incoming.items()}))
        if turns:
            for pid in s.producing_agents:
                if pid != reader:
                    lists = s.producer_turn_lists(pid)
                    s.set_producer_turn(pid, TurnDecision(
                        tuple(True for _ in lists.bids), tuple(1.0 for _ in lists.bids),
                        tuple(0.0 for _ in lists.reservations), tuple(0.0 for _ in lists.pending)))
        assert any(p.bids for p in s.producing_agents.values())  # something was routed
        assert reader not in s._market_views  # computed now, in the ordering phase, not served from a cache
        assert s.market_view(reader) == want, (reader, turns, mech)


# --- coverage and the deep copy ---


def test_market_view_coverage_lists_every_attribute() -> None:
    known = {**SNAPSHOT_COVERAGE["System"], **BUDGET_FIRST_COVERAGE}
    for mech in (None, "spend_cutoff"):
        for rec in (False, True):
            s = build_market_system(tiny(fund_mechanism=mech), record_events=rec)
            step(s, {"pM": ProducingAgentCommand(False, False, replenishments={1: 3})},
                 route({**BASE, ("pM", 1): [("pR1", 3)]}))
            attrs = set(vars(s))
            assert attrs <= set(known) | set(MARKET_VIEW_COVERAGE["System"]), attrs - set(known)
            assert set(MARKET_VIEW_COVERAGE["System"]) <= attrs
            for p in s.producing_agents.values():
                assert set(vars(p)) <= set(SNAPSHOT_COVERAGE["ProducingAgent"]) | set(
                    MARKET_VIEW_COVERAGE["ProducingAgent"])
            assert set(vars(s.market)) == set(MARKET_VIEW_COVERAGE["MarketStatistics"])
    for cls in MARKET_VIEW_COVERAGE.values():
        for kind, why in cls.values():
            assert kind in ("recorded", "excluded") and why
    assert set(SUPPLIER_GROUPS) < set(ECONOMY_GROUPS)


def _state(s: System) -> str:
    return repr(sorted(vars(s.market).items(), key=lambda kv: kv[0]))


def test_a_deep_copy_steps_apart_without_touching_the_live_statistics() -> None:
    """DIAGNOSTICS 22: the fork's taps feed the fork's buffer; the live statistics equal an un-forked twin's."""
    t = route({**BASE, ("pM", 1): [("pR1", 3)], ("pF", 3): [("pM", 1)], ("pF", 2): [("pS", 1)]})
    buy = {"pM": ProducingAgentCommand(False, False, replenishments={1: 3})}
    live, twin = build_market_system(tiny(), record_events=True), build_market_system(tiny(), record_events=True)
    for _ in range(2):
        step(live, buy, t)
        step(twin, buy, t)
    fork = copy.deepcopy(live)
    for p in fork.producing_agents.values():
        assert p.produce.agent is p and p.produce.sink is fork._market_production
    assert fork.market is not live.market
    other = route({**BASE, ("pM", 1): [("pR2", 3)], ("pF", 3): [("pM", 1)], ("pF", 2): [("pS", 1)]})
    for _ in range(3):
        step(fork, {"pM": ProducingAgentCommand(False, False, replenishments={1: 5}),
                    "pF": ProducingAgentCommand(False, False, replenishments={3: 1})}, other)
    assert _state(fork) != _state(live) and _state(live) == _state(twin)
    assert live.market_view("pM") == twin.market_view("pM")
    for _ in range(2):
        step(live, buy, t)
        step(twin, buy, t)
    assert _state(live) == _state(twin)
