"""Systems that keep the producing agent's market view (ADR-0067, add-producer-market-observations D3, rulings 1-2)
and their builder.

Why subclasses and a separate builder: `System` (`__init__`, `start_ordering`, the fund's stages) is fingerprinted by
pre-registrations v32-v34, and `build_system` by v35 / v36 (`m6_fund_budget_first.mechanism_fingerprint`), which have
data. `build_market_system` picks the class as `build_system` does and adds the market view; with it unused, every path
is today's code. The market view composes with the event record (ADR-0065) and the budget-first mechanism (ADR-0066)
as `RecordingBudgetFirstSystem` composes those two: `MarketViewSystem` first in the MRO, each override calling
`super()` unchanged.

The statistics need the tokens of accepted and displaced bids, which `CycleResult.bid_outcomes` does not carry (ruling
7: from the suppliers' bid lists). Each producer's `produce` is therefore wrapped per instance by a `ProductionTap`
that hands its `ProductionResult` to the system's buffer; the result is returned unchanged."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from . import partial_delivery
from .budget_first import BudgetFirstSystem, RecordingBudgetFirstSystem
from .common import ConsumerId, OrderId, Product, ProducerId, Tokens, WrongStateError, must_get
from .config import Configuration
from .consumer import Consumer, ScheduledConsumer, ScriptedConsumer
from .market_view import MarketStatistics, MarketStructure, ProducerMarketView, Slot
from .order import Order
from .producer_view import ProducerEntityView, _open_consumer_qty
from .producing_agent import Bid, ProducingAgent, ProductionResult
from .shocks import ShockEvent
from .system import (
    CycleResult,
    RecordingSystem,
    SequentialOrderIdGenerator,
    System,
    SystemState,
    product_stream_agents,
)

# The market system's own attributes, as `recording.SNAPSHOT_COVERAGE` lists `System`'s (kept here: the recording
# module is hashed whole by pre-registrations v34 / v35, ruling 2). Every statistic is excluded as derived from
# recorded flows; task 1.3's parity query proves it. A test checks this against built systems.
_DERIVED = "derived from order_placed, fund_grant, bid_routed, bid_outcome, order_resolved (task 1.3 parity)"
MARKET_VIEW_COVERAGE: dict[str, dict[str, tuple[str, str]]] = {
    "System": {
        "market": ("excluded", "the market statistics (MarketStatistics below), " + _DERIVED),
        "_market_views": ("excluded", "cache of this cycle's views, rebuilt from `market` on demand"),
        "_market_production": ("excluded", "this cycle's production results, empty between cycles"),
    },
    "ProducingAgent": {
        "produce": ("excluded", "the ProductionTap wrapping ProducingAgent.produce; holds no state"),
    },
    "MarketStatistics": {
        "structure": ("excluded", "static: from world_config (produces, process sheets, product streams)"),
        "orders": ("excluded", "derived: open producer-funded orders (order_placed, fund_grant, order_resolved)"),
        "economy": ("excluded", _DERIVED),
        "supplier": ("excluded", _DERIVED),
        "market_round": ("excluded", "derived: bid_routed.tokens / quantity of bid_outcome accepted rows"),
        "supplier_round": ("excluded", "derived: bid_routed.tokens / quantity of bid_outcome accepted rows"),
        "market_low_avg": ("excluded", "derived: the lowest accepted price per cycle (bid_routed, bid_outcome)"),
        "supplier_low_avg": ("excluded", "derived: the lowest accepted price per cycle and supplier"),
        "market_displaced": ("excluded", "derived: bid_outcome rejected / displaced rows with bid_routed prices"),
        "supplier_displaced": ("excluded", "derived: bid_outcome rejected / displaced rows per supplier"),
        "receipts": ("excluded", "derived: producer_state.funds"),
        "last_accept": ("excluded", "derived: the last cycle with a bid_outcome 'accepted' row of the supplier"),
        "derived_demand": ("excluded", "derived: order_state of open consumer orders, world_config sheets"),
        "downstream_stock": ("excluded", "derived: producer_stock (inventory, inbound), world_config sheets"),
        "placed": ("excluded", "derived: order_placed rows of consumer orders by cycle, world_config sheets (ADR-0073)"),
    },
}


class ProductionTap:
    """`ProducingAgent.produce` for one agent, handing each result to the system's buffer (ruling 7). Installed as
    the agent's instance attribute `produce`; a deep copy maps the agent and the buffer to the copy's."""

    def __init__(self, agent: ProducingAgent, sink: list[tuple[ProducerId, ProductionResult]]) -> None:
        self.agent = agent
        self.sink = sink

    def __call__(self, outage: bool = False) -> ProductionResult:
        result = type(self.agent).produce(self.agent, outage)
        self.sink.append((self.agent.id, result))
        return result


def market_structure(config: Configuration) -> MarketStructure:
    """The static structure: declarers from `produces` (the routing eligibility rule, ADR-0028) and each producer's
    order slots (ruling 10): ("input", g) per recipe input g of what it makes, and one slot per investment kind it is
    configured for, with that kind's product. Every slot's product is one of its product streams (ADR-0052)."""
    sheets = {ps.product: ps for ps in config.process_sheets}
    slots: dict[ProducerId, set[Slot]] = {}
    for p in config.producer_configs:
        own: set[Slot] = {("input", g) for made in p.produces for g in sheets[made].inputs}
        own |= {("restoration", p.restoration.require), ("upgrade", p.upgrade.require)}
        if p.inventory_expansion is not None:
            own.add(("inventory_expansion", p.inventory_expansion.require))
        slots[p.id] = own
    streams = {(s, g) for s, g in product_stream_agents(config)}
    assert all((pid, g) in streams for pid, own in slots.items() for _r, g in own), "slots outside the product streams"
    return MarketStructure.build(sheets, {p.id: p.produces for p in config.producer_configs}, slots)


def order_slot_role(order: Order) -> str:
    """The slot role of a producer-funded order (ruling 10): `input` for a replenishment order, else its investment
    kind (`restoration`, `upgrade`, `inventory_expansion`)."""
    if order.replenishment_request is not None:
        return "input"
    assert order.investment_request is not None
    return order.investment_request.type.name.lower()


class MarketViewSystem(System):
    """A `System` that keeps the producing agents' market view (ADR-0067). Built by `build_market_system`."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        config: Configuration = kwargs["config"] if "config" in kwargs else args[1]
        # set before the pinned constructor runs: its first `start_cycle` already takes the start-of-cycle quantities
        self.market = MarketStatistics(market_structure(config), [p.id for p in config.producer_configs])
        self._market_views: dict[ProducerId, ProducerMarketView] = {}
        self._market_production: list[tuple[ProducerId, ProductionResult]] = []
        super().__init__(*args, **kwargs)
        for p in self.producing_agents.values():
            p.produce = ProductionTap(p, self._market_production)  # type: ignore[method-assign]

    def start_cycle(self) -> None:
        super().start_cycle()
        # D1: the start of the cycle, before any producing agent acts (another producer's command changes its inbound)
        self._market_views = {}
        placed: dict[Product, int] = {}  # ADR-0073: the consumer orders placed this cycle (placed at its start)
        for o in self.orders.values():
            if o.consumer_request is not None and o.placement_cycle == self.cycle_counter:
                placed[o.product] = placed.get(o.product, 0) + o.quantity
        self.market.start_of_cycle(
            _open_consumer_qty(self.orders),
            [h for p in self.producing_agents.values() for h in (p.inventory, p.outstanding_inbound)], placed)

    def complete_cycle(self) -> CycleResult:
        if self.state != SystemState.ORDERING:
            raise WrongStateError()
        cycle = self.cycle_counter
        known = self.market.orders
        new: list[tuple[OrderId, ProducerId, str, Product, int, Tokens, bool]] = []
        for oid, o in self.orders.items():
            pid = o.producer_id()
            if pid is not None and oid not in known:  # producer-funded orders placed (and funded or not) this cycle
                funded = not o.requires_funding()
                new.append((oid, pid, order_slot_role(o), o.product, o.quantity, o.tokens if funded else 0, funded))
        routed: list[tuple[ProducerId, Bid]] = [(s, b) for s, p in self.producing_agents.items() for b in p.bids]
        self._market_production.clear()
        result = super().complete_cycle()
        self.market.fold(cycle, new, routed, list(self._market_production), result.bid_outcomes,
                         result.order_resolutions, by_part=self.partial_delivery is not None)
        self._market_production.clear()
        return result

    def market_view(self, pid: ProducerId) -> ProducerMarketView:
        """The producer's market view of this cycle (D1: the same whatever the producers' acting order). Readable in
        both phases of the cycle (its command and fund turn, and its accept turn): nothing it reads changes before
        `complete_cycle` (statistics fold there; derived demand and downstream stock are taken at the start of the
        cycle; cut-off prices change only in production)."""
        view = self._market_views.get(pid)
        if view is None:
            p = must_get(self.producing_agents, pid)
            budget = self.producer_budget(pid) if isinstance(self, BudgetFirstSystem) else None
            view = self.market.view(pid, self.cycle_counter, produces=p.produces, fund=self.investment_fund,
                                    budget=budget,
                                    cut_offs={s: q.cut_off_price for s, q in self.producing_agents.items()})
            self._market_views[pid] = view
        return view

    def producer_entity_view(self, pid: ProducerId) -> ProducerEntityView:
        return replace(super().producer_entity_view(pid), market=self.market_view(pid))


class RecordingMarketViewSystem(MarketViewSystem, RecordingSystem):
    """The market view with the event record (ADR-0065)."""


class BudgetFirstMarketViewSystem(MarketViewSystem, BudgetFirstSystem):
    """The market view under a budget-first mechanism (ADR-0066): the budget is known at the start of the cycle."""


class RecordingBudgetFirstMarketViewSystem(MarketViewSystem, RecordingBudgetFirstSystem):
    """The market view, the budget-first mechanism and the event record. MRO: this, `MarketViewSystem`,
    `RecordingBudgetFirstSystem`, `BudgetFirstSystem`, `RecordingSystem`, `System`."""


def default_consumers(config: Configuration) -> dict[ConsumerId, Consumer]:
    """`build_system`'s default consumers (its block, repeated here because `build_system` is pinned; a test proves
    both builders make the same consumers)."""
    return {
        c.id: ScheduledConsumer(c.id, list(c.schedule)) if c.schedule
        else ScriptedConsumer(c.id, c.product)
        for c in config.consumers
    }


def build_market_system(
    config: Configuration,
    consumers: dict | None = None,
    product_stream_ordering: bool = False,
    shock_schedule: Sequence[ShockEvent] = (),
    record_events: bool = False,
) -> System:
    """`build_system` with the market view on (ruling 1): the same class choice (`fund_mechanism` -> budget-first,
    `record_events` -> the event record), each composed with `MarketViewSystem`; a world that sets `fund_use` (rebuild
    ruling 58) gets the use-factor system's composition (`domain/fund_use.py`)."""
    if consumers is None:
        consumers = default_consumers(config)
    if getattr(config, "fund_use", None) is not None:
        from .fund_use import build_use

        return build_use(config, consumers, product_stream_ordering, shock_schedule, record_events, market=True)
    if config.fund_mechanism is not None:
        cls: type[System] = RecordingBudgetFirstMarketViewSystem if record_events else BudgetFirstMarketViewSystem
    else:
        cls = RecordingMarketViewSystem if record_events else MarketViewSystem
    system = cls(
        SequentialOrderIdGenerator(), config, consumers,
        product_stream_ordering=product_stream_ordering,
        shock_schedule=tuple(shock_schedule),
    )
    return partial_delivery.apply(system, config)  # ADR-0069 ruling 2: the world's rule, applied here itself
