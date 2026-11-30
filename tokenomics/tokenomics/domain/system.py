"""System: the cycle orchestrator. Port of emulation/domain/system.go.

Divergence from Go (intentional): Go computes `producerInfos` once in NewSystem
and never refreshes it, so ordering agents always saw the *initial* producer
state. That is a latent bug — for RL the ordering agent must see live capacity
and cut-off price (ADR-0002). Here producer_infos is refreshed each cycle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction
from collections.abc import Sequence
from typing import Any, Protocol

from .common import (
    Capacity,
    CapacityType,
    ConsumerId,
    OrderId,
    OrderingAgentId,
    ProducerId,
    Product,
    Tokens,
    WrongStateError,
    f32,
    from_consumer_id,
    from_producer_id,
    is_nan,
    must_get,
    stream_id,
)
from . import events as ev
from . import recording as rec
from .config import FUND_RULES, Configuration
from .shocks import ProducerFacts, ShockEvent, ShockKind, ShockModel, validate_shock_model
from .consumer import Consumer
from . import partial_delivery as pd
from .order import (
    ConsumerRequestCompleted,
    ConsumerRequestPartial,
    ConsumerRequestRejected,
    InvestmentRequestCompleted,
    InvestmentRequestRejected,
    Order,
    OrderStillProcessing,
    ReplenishmentRequestCompleted,
    ReplenishmentRequestPartial,
    ReplenishmentRequestRejected,
    Score,
)
from .orderer_view import (
    OrdererEconomyView,
    ProductStreamView,
    StreamViewCache,
    SubOrderOutcome,
    build_orderer_economy_view,
    build_product_stream_view,
)
from .producer_view import ProducerEntityView, build_producer_entity_view
from .ordering_agent import OrderingAgent, OrderingAgentCommand, OrderingAgentView
from .requests import ConsumerRequest, InvestmentType, ReplenishmentRequest
from .telemetry import EconomyTelemetry
from .producing_agent import (
    FAIL_TTL,
    REJECT_OUTAGE,
    Bid,
    ProducerInfo,
    ProducingAgent,
    ProducingAgentCommand,
    ProducingAgentView,
    TurnDecision,
    TurnLists,
    _Reservation,
)


class SystemState:
    ORDERS_PLACEMENT = 0
    ORDERING = 1


class OrderIdGenerator(Protocol):
    def new(self) -> OrderId: ...


class SequentialOrderIdGenerator:
    def __init__(self) -> None:
        self._n = 0

    def new(self) -> OrderId:
        self._n += 1
        return f"o{self._n}"


@dataclass(frozen=True)
class ConsumerOrderOutcome:
    """One consumer order resolved this cycle (design D2, add-measurement-gate-harness).
    Pure data so the env can attribute ordered/fulfilled units per consumer and audit
    token priority without re-deriving them from the aggregate counters.
    `placement_cycle` is the cycle the order was first played in (`Order.placement_cycle`)."""

    consumer_id: ConsumerId
    product: Product
    quantity: int
    tokens: Tokens  # backing tokens at placement (ConsumerRequest.tokens)
    placement_cycle: int
    completed: bool  # False = rejected (failed or TTL expired), or partly delivered under ADR-0069
    # ADR-0069 (`by_part` only): units delivered by the order's completed parts; None = all-or-nothing, where a
    # completed order delivered `quantity` and a rejected one nothing
    delivered: int | None = None


@dataclass(frozen=True)
class ConsumerPart:
    """A completed part of a consumer order delivered this cycle (ADR-0069, `by_part` only), counted in the cycle it
    completes whatever happens to the order's other parts. Pure data."""

    consumer_id: ConsumerId
    order_id: OrderId
    product: Product
    quantity: int
    placement_cycle: int


@dataclass(frozen=True)
class ProducerAuctionRecord:
    """One producer's auction this cycle (design D3, add-measurement-gate-harness): the
    raw inputs of the env's spare-fraction metric, pure data. `capacity` is the total
    current capacity over owned types when `produce()` runs, before this cycle's
    degradation; `accepted_units` is the summed capacity bundle of the bids accepted
    THIS cycle. Capacity still held by reservations carried from earlier cycles is not
    counted as accepted, so a spare fraction built from this can be overstated."""

    producer_id: ProducerId
    capacity: Capacity
    accepted_units: Capacity


@dataclass(frozen=True)
class BidOutcome:
    """What happened to one bid in this cycle's production (add-m3-development-audit D2,
    "Telemetry"), pure data. `outcome` is accepted / completed / failed / rejected; `reason`
    is a REJECT_* / FAIL_* constant of `producing_agent` for rejected / failed bids, else None.
    `order_kind` is consumer / replenishment / investment. DIAGNOSTIC ONLY: an `outage`
    reason reveals hidden shock state, so no policy or teacher fork may read it (design D4).
    `routed_cycle` is the cycle the bid was routed (`Bid.routed_cycle`), additive pure data
    (add-m4-orderer-redesign D5): the agent-local history's completion latency is dated from it,
    exactly as the telemetry's is."""

    producer_id: ProducerId
    order_id: OrderId
    order_kind: str
    product: Product
    quantity: int
    capacity_units: Capacity
    outcome: str
    reason: str | None
    routed_cycle: int = 0


@dataclass(frozen=True)
class OrderResolution:
    """An order completed or rejected this cycle, with the quantity actually delivered
    before it resolved (D2): a rejected order with `completed_qty > 0` wasted units that were
    produced. Pure data, diagnostic only."""

    order_id: OrderId
    order_kind: str
    product: Product
    quantity: int
    completed: bool
    completed_qty: int


def order_kind(order: Order) -> str:
    """consumer / replenishment / investment, from the request the order carries."""
    return order.kind()


@dataclass(frozen=True)
class CapacitySnapshot:
    """One producer's (current, max) capacity at the end of a played cycle, taken before the
    trailing `start_cycle` (add-shocks-i-drift D2), so a shock belonging to the next,
    possibly unplayed, cycle never reaches end-of-cycle metrics such as `r_end`. Satisfies
    the env's `HasCapacities` protocol."""

    producer_id: ProducerId
    capacities: dict[CapacityType, Capacity]
    max_capacities: dict[CapacityType, Capacity]


def capacity_hit_removal(capacity: Capacity, magnitude: float) -> Capacity:
    """Units a capacity hit removes: floor(m * c), exact (D2). `Fraction(str(m))` reads the
    magnitude as its decimal, so e.g. 0.29 * 100 removes 29, not the 28 a float product gives."""
    return math.floor(Fraction(str(magnitude)) * capacity)


@dataclass
class CycleResult:
    score: Score  # Go penalty score (parity only)
    consumer_completed: int = 0  # consumer orders fulfilled (the terminal objective)
    investment_completed: int = 0  # restoration/upgrade orders fulfilled (instrumental)
    in_progress: int = 0  # orders still processing
    consumer_rejected: int = 0  # consumer orders rejected or timed out
    investment_rejected: int = 0  # investment orders rejected or timed out
    replenishment_completed: int = 0  # input-purchase orders delivered (instrumental)
    replenishment_rejected: int = 0  # input-purchase orders rejected or timed out
    # Quantity-weighted consumer accounting (#3): a whole order completes/rejects as
    # a unit (ADR-0025), but a qty-3 order represents 3x the demand of a qty-1 one.
    # The env weights its training reward + metrics by these, not by order counts.
    consumer_completed_units: int = 0  # consumer units delivered
    consumer_rejected_units: int = 0  # consumer units demanded but not delivered
    # Per-order record of every consumer order completed or rejected this cycle
    # (design D2); additive — the counters above are unchanged.
    consumer_outcomes: tuple[ConsumerOrderOutcome, ...] = ()
    # One auction record per producer, in producer order (design D3); additive.
    producer_auctions: tuple[ProducerAuctionRecord, ...] = ()
    # Every producer's capacity at the end of this played cycle, in producer order, taken
    # before the next cycle's shocks apply (add-shocks-i-drift D2); additive.
    end_capacities: tuple[CapacitySnapshot, ...] = ()
    # Diagnostic-only production trace (add-m3-development-audit D2); additive. Never read
    # by the simulation, the env reward or any agent observation.
    bid_outcomes: tuple[BidOutcome, ...] = ()
    order_resolutions: tuple[OrderResolution, ...] = ()
    # The cycle's event record (decisions, flows, end-of-cycle snapshot; domain/events.py) when the system was built
    # with `record_events`; () otherwise (add-event-store D1). Additive, read by no simulation path.
    events: tuple[ev.EventRow, ...] = ()
    # ADR-0069 (`by_part` only; additive, 0 / () otherwise): consumer orders resolved partly delivered and their
    # delivered units, input orders resolved partly delivered, and every consumer part delivered this cycle (its units
    # are in `consumer_completed_units`).
    consumer_partial: int = 0
    consumer_partial_units: int = 0
    replenishment_partial: int = 0
    consumer_parts: tuple[ConsumerPart, ...] = ()

    @property
    def completed(self) -> int:
        return self.consumer_completed + self.investment_completed + self.replenishment_completed

    @property
    def rejected(self) -> int:
        return self.consumer_rejected + self.investment_rejected + self.replenishment_rejected


# Survival-first funding priority within a producer's budget (ADR-0025):
# restoration → replenishment → upgrade → inventory expansion (lower = first).
# Replenishment (input-purchase) orders are not investment orders → priority 1.
_INVEST_PRIORITY: dict[InvestmentType, int] = {
    InvestmentType.RESTORATION: 0,
    InvestmentType.UPGRADE: 2,
    InvestmentType.INVENTORY_EXPANSION: 3,
}


def _consumer_outcome(order: Order, request: ConsumerRequest, completed: bool,
                      delivered: int | None = None) -> ConsumerOrderOutcome:
    # System._place_consumer_orders tags every consumer order; an untagged one would
    # silently corrupt played-cycle accounting (design D2), so fail loudly.
    if order.placement_cycle is None:
        raise RuntimeError(f"consumer order [{order.id}] has no placement cycle")
    return ConsumerOrderOutcome(
        request.consumer_id, order.product, order.quantity, request.tokens,
        order.placement_cycle, completed, delivered,
    )


def _order_priority(order: Order) -> int:
    if order.investment_request is not None:
        return _INVEST_PRIORITY.get(order.investment_request.type, 1)
    return 1


def funding_groups(orders: dict[OrderId, Order]) -> dict[ProducerId, list[Order]]:
    """Each producer's orders that need funding this cycle, in today's stage-2 order (ADR-0025:
    survival-first priority, then creation order; the stable sort)."""
    return {pid: sorted(os, key=_order_priority) for pid, os in _groups(orders).items()}


def _groups(orders: dict[OrderId, Order]) -> dict[ProducerId, list[Order]]:
    groups: dict[ProducerId, list[Order]] = {}
    for order in orders.values():
        if not order.requires_funding():
            continue
        pid = order.producer_id()
        assert pid is not None  # only producer-funded orders require funding
        groups.setdefault(pid, []).append(order)
    return groups


def funding_budgets(orders: dict[OrderId, Order], investment_fund: Tokens
                    ) -> dict[ProducerId, Tokens]:
    """Stage 1 (physics, ADR-0025): the fund split across producers by cut-off price (NaN
    producers split the remainder equally). Pure; `distribute_investment_fund` spends it."""
    return _stage1(_groups(orders), investment_fund)


def distribute_investment_fund(orders: dict[OrderId, Order], investment_fund: Tokens,
                               priority: dict[OrderId, float] | None = None) -> None:
    """Two-stage producer-first allocation (ADR-0025). Stage 1 splits the fund
    across *producers* proportional to each producer's scalar cut-off price (NaN
    producers split the remainder equally) — so issuing more orders cannot raise a
    producer's share. Stage 2 distributes a producer's whole budget across its own
    orders in survival-first priority order, or (ADR-0062) in descending fund-turn score for a
    producer whose orders all carry one in `priority` (ties: today's order)."""
    groups = _groups(orders)
    if not groups:
        return
    budgets = _stage1(groups, investment_fund)
    # stage 2: spend each producer's budget greedily, survival-first (ADR-0027).
    # Walk orders by fixed priority; fill each up to its funding target (cost),
    # advancing to the next only with budget left over. The boundary order takes
    # whatever remains (partial); lower-priority orders get nothing and expire
    # unfunded. None target = unbounded (take the whole remaining budget).
    for pid, os in groups.items():
        remaining = budgets.get(pid, 0)
        os = sorted(os, key=_order_priority)
        if priority and all(o.id in priority for o in os):
            os = [o for _i, o in sorted(enumerate(os), key=lambda io: (-priority[io[1].id], io[0]))]
        for order in os:
            if remaining <= 0:
                break  # rest expire (rejected) this cycle
            target = order.funding_target()
            grant = remaining if target is None else min(target, remaining)
            if grant <= 0:
                continue  # zero-cost order claims nothing, never funded for free
            order.fund(grant)
            remaining -= grant


def _stage1(groups: dict[ProducerId, list[Order]], investment_fund: Tokens
            ) -> dict[ProducerId, Tokens]:
    """Stage 1's per-producer budgets over groups in creation order (unchanged arithmetic)."""
    # producer cut-off = the (shared) cut-off its orders were issued at
    priced: dict[ProducerId, float] = {}
    nan_pids: list[ProducerId] = []
    for pid, os in groups.items():
        c = os[0].cut_off_price()
        if is_nan(c):
            nan_pids.append(pid)
        else:
            priced[pid] = c

    # stage 1: per-producer budgets
    total = sum(priced.values())
    remains = investment_fund
    budgets: dict[ProducerId, Tokens] = {}
    for pid, c in priced.items():
        b = 0 if total == 0 else int(f32(c) * f32(investment_fund) / f32(total))
        budgets[pid] = b
        remains -= b
    if nan_pids:
        share = remains // len(nan_pids)
        for pid in nan_pids:
            budgets[pid] = share
            remains -= share
    return budgets


@dataclass(frozen=True)
class FundGrant:
    """One order's grants in a fund pass under a diagnostic rule (ADR-0064): `stage2` from today's stages 1 and 2,
    `extra` from stage 3 (`cutoff_spill`) or the ceiling (`all_asks`). Diagnostic record; no agent reads it."""

    order_id: OrderId
    producer_id: ProducerId
    priority: int
    target: Tokens | None
    stage2: Tokens
    extra: Tokens


def distribute_by_fund_rule(orders: dict[OrderId, Order], investment_fund: Tokens,
                            priority: dict[OrderId, float] | None, rule: str) -> tuple[FundGrant, ...]:
    """The fund under a diagnostic rule (ADR-0064, add-fund-rule-diagnostic D1). Stages 1 and 2 are today's
    `distribute_investment_fund`, unchanged (fund-turn scores still order stage 2). Then:

    - `cutoff_spill`, stage 3: the pool is the fund minus every stage-2 grant (unspent budgets and the stage-1
      remainder). The asks still below their funding target are filled from it, each up to its target, in one
      order over all producers: stage 2's priority class (survival first), then creation order; fund-turn scores
      do not reorder it. A partly funded order is topped up; an order without a target takes no part. Total
      grants stay within the fund.
    - `all_asks`, the ceiling: every ask with a target is granted its target whatever the fund holds (tokens
      beyond the emission are created; never a candidate rule); an ask without a target keeps today's grant.
    - `cutoff`: today's rule, nothing added.

    Returns one record per ask (orders requiring funding before the pass), in creation order."""
    if rule not in FUND_RULES:
        raise ValueError(f"unknown fund rule {rule!r}")
    asks = [o for o in orders.values() if o.requires_funding()]  # dict order = creation order
    distribute_investment_fund(orders, investment_fund, priority)
    stage2 = {o.id: (0 if o.requires_funding() else o.tokens) for o in asks}
    extra: dict[OrderId, Tokens] = {}
    if rule == "cutoff_spill":
        pool = investment_fund - sum(stage2.values())
        for order in sorted(asks, key=_order_priority):  # stable: creation order within a class
            if pool <= 0:
                break
            target = order.funding_target()
            if target is None:
                continue
            grant = min(target - stage2[order.id], pool)
            if grant > 0:
                _grant(order, grant)
                extra[order.id] = grant
                pool -= grant
    elif rule == "all_asks":
        for order in asks:
            target = order.funding_target()
            if target is not None and target - stage2[order.id] > 0:
                extra[order.id] = target - stage2[order.id]
                _grant(order, extra[order.id])
    out = []
    for o in asks:
        pid = o.producer_id()
        assert pid is not None  # only producer-funded orders require funding
        out.append(FundGrant(o.id, pid, _order_priority(o), o.funding_target(), stage2[o.id],
                             extra.get(o.id, 0)))
    return tuple(out)


def _grant(order: Order, tokens: Tokens) -> None:
    """Fund an ask stage 2 left unfunded, or top up one it funded below target."""
    if order.requires_funding():
        order.fund(tokens)
    else:
        order.top_up(tokens)


def product_stream_agents(config: Configuration) -> list[tuple[str, int]]:
    """Restricted product-stream coverage (ADR-0052): the (source, product) pairs a
    source can actually order, in deterministic order. Single source of truth for
    System (agent creation + placement) and the env (`possible_agents`).

    - consumer source: each product in its pool (the products it requests).
    - producer source: replenishment input products for everything it `produces`,
      plus its restoration / upgrade / inventory-expansion requirement products.
    """
    streams: list[tuple[str, int]] = []
    for c in config.consumers:
        for product in sorted(set(c.product_pool)):
            streams.append((c.id, product))
    for p in config.producer_configs:
        products: set[int] = set()
        for made in p.produces:
            products.update(config.inputs_of(made))
        products.add(p.restoration.require)
        products.add(p.upgrade.require)
        if p.inventory_expansion is not None:
            products.add(p.inventory_expansion.require)
        for product in sorted(products):
            streams.append((p.id, product))
    return streams


class System:
    # add-event-store D1: the record is a plain list owned by the system (deep-copied with it). Off by these class
    # defaults, so `__init__` stays as pre-registrations v32 / v33 hash it; `RecordingSystem` turns it on. When off no
    # row is built anywhere and nothing is installed.
    record_events: bool = False
    _events: list[ev.EventRow] | None = None
    # ADR-0069: the partial-delivery rule this system plays (set by `domain.partial_delivery.apply`) and the one its
    # configuration sets (recorded by `_check_shock_schedule`, the unpinned step of `__init__` that sees the config).
    # Class defaults = all-or-nothing; set on an instance only under the rule, so `__init__` keeps its pinned source.
    partial_delivery: str | None = None
    partial_delivery_configured: str | None = None

    def __init__(
        self,
        id_gen: OrderIdGenerator,
        config: Configuration,
        consumers: dict[ConsumerId, Consumer],
        product_stream_ordering: bool = False,
        shock_schedule: tuple[ShockEvent, ...] = (),
    ) -> None:
        self.state = SystemState.ORDERS_PLACEMENT
        self.id_gen = id_gen
        self.cycle_emission: Tokens = config.cycle_emission
        self.order_ttl: int = config.ttl  # task 7.12: the world's order TTL
        # ADR-0064: a diagnostic fund rule. Unset (= `cutoff`) keeps `start_ordering`, today's path, byte for byte;
        # another rule runs `_start_ordering_by_rule` in its place (see there why it is not a branch).
        self.fund_rule: str | None = config.fund_rule
        if self.fund_rule is not None and self.fund_rule not in FUND_RULES:
            raise ValueError(f"unknown fund rule {self.fund_rule!r}")
        # The last fund pass under a rule (stage-2 and extra grants per ask); empty on today's path.
        self.last_fund_grants: tuple[FundGrant, ...] = ()
        if self.fund_rule not in (None, "cutoff"):
            self.start_ordering = self._start_ordering_by_rule  # type: ignore[method-assign]
        self.investment_fund: Tokens = 0
        self.process_sheets = {ps.product: ps for ps in config.process_sheets}
        # each producer owns the recipes for the products it makes (ADR-0029), so it
        # can expand routed sub-orders into capacity bundles itself.
        self.producing_agents: dict[ProducerId, ProducingAgent] = {
            p.id: ProducingAgent(p, {prod: self.process_sheets[prod] for prod in p.produces},
                                 reservation_ttl=self.order_ttl)
            for p in config.producer_configs
        }
        self.ordering_agents: dict[OrderingAgentId, OrderingAgent] = {}
        self.orders: dict[OrderId, Order] = {}
        self.consumers = consumers
        self.cycle_counter = 0

        # EXP-0006A: domain-owned economy history (recent routed/produced/demand
        # EMAs) behind the enriched orderer observation. Each bid carries its own
        # routed cycle (see ProducingAgent.place_sub_orders), so production events are
        # attributed a completion/failure latency per bid.
        self.telemetry = EconomyTelemetry()
        # Producer rows shared by product-stream views while no producer row can change
        # (task 8.4, StreamViewCache): created at start_cycle / start_ordering, dropped at
        # every producer mutation (producing_agent_action, complete_cycle). None = build
        # views fresh.
        self._stream_view_cache: StreamViewCache | None = None

        self.producer_infos: dict[ProducerId, ProducerInfo] = self._snapshot_producer_infos()
        # ADR-0062: this cycle's fund-turn scores per order (empty = today's stage-2 order)
        self.funding_priority: dict[OrderId, float] = {}
        # ADR-0061 D2: last cycle's sub-order outcomes per routing agent (empty before cycle 1)
        self.last_sub_order_outcomes: dict[OrderingAgentId, tuple[SubOrderOutcome, ...]] = {}
        # Injected shock schedule (ADR-0055, add-shocks-i-drift D2): the env draws it, the
        # domain only replays it and never mutates it. Private: no view reads it, so agents
        # see a shock only through its consequences.
        self._shock_schedule: tuple[ShockEvent, ...] = self._check_shock_schedule(
            config, tuple(shock_schedule))
        self._hits_by_cycle: dict[int, list[ShockEvent]] = {}
        # played cycle -> producers in an outage that cycle (overlapping outages = union)
        self._outages_by_cycle: dict[int, set[ProducerId]] = {}
        for e in self._shock_schedule:
            if e.kind is ShockKind.CAPACITY_HIT:
                self._hits_by_cycle.setdefault(e.start_cycle, []).append(e)
            elif e.kind is ShockKind.PRODUCER_OUTAGE:
                for c in range(e.start_cycle, e.start_cycle + e.duration):
                    self._outages_by_cycle.setdefault(c, set()).add(e.target.producer)
        # ADR-0052: product-stream mode keys ordering agents by (source, product) so
        # one agent never multiplexes products; legacy mode keys them by source.
        self.product_stream_ordering = product_stream_ordering
        # aid -> the fixed product a stream agent serves (ADR-0052); lets an idle
        # stream still build a well-defined product-stream view.
        self.stream_products: dict[OrderingAgentId, int] = {}
        if product_stream_ordering:
            for source, product in product_stream_agents(config):
                aid = stream_id(source, product)
                self.ordering_agents[aid] = OrderingAgent(aid)
                self.stream_products[aid] = product
        else:
            for c in consumers.values():
                aid = from_consumer_id(c.id())
                self.ordering_agents[aid] = OrderingAgent(aid)
            for prod_id in self.producing_agents:
                aid = from_producer_id(prod_id)
                self.ordering_agents[aid] = OrderingAgent(aid)

        self.start_cycle()

    def _check_shock_schedule(
        self, config: Configuration, schedule: tuple[ShockEvent, ...]
    ) -> tuple[ShockEvent, ...]:
        """Validate the injected schedule against the config with the config-level rules
        (design D1); a kind without domain mechanics is refused rather than ignored.

        It is also the one step of the pinned `__init__` that sees the configuration, so it records the world's
        partial-delivery rule (ADR-0069, ruling 2): `complete_cycle` refuses to run until `partial_delivery.apply` has
        given the system that rule. Recorded only when set, so an all-or-nothing system's attributes are today's."""
        if config.partial_delivery is not None:
            self.partial_delivery_configured = config.partial_delivery
        if not schedule:
            return ()
        validate_shock_model(ShockModel(events=schedule), {
            p.id: ProducerFacts(frozenset(p.capacities), p.produces) for p in config.producer_configs
        })
        for e in schedule:
            if e.kind not in (ShockKind.CAPACITY_HIT, ShockKind.PRODUCER_OUTAGE):
                raise ValueError(f"shock kind {e.kind.value!r} has no domain mechanics yet")
        return schedule

    def _apply_capacity_hits(self) -> None:
        """Capacity hits starting this cycle (D2): after the previous cycle's degradation,
        before this cycle's observations and auction. Max capacity is untouched; m < 1 keeps
        a positive capacity positive, so a hit alone cannot cause system death."""
        for e in self._hits_by_cycle.get(self.cycle_counter, ()):
            p = must_get(self.producing_agents, e.target.producer)
            for t in e.target.capacity_types:
                before = p.capacities[t]
                p.capacities[t] -= capacity_hit_removal(p.capacities[t], e.magnitude)
                if self._events is not None:
                    self._events.append(ev.ShockAppliedRow(
                        self.cycle_counter, "capacity_hit", e.target.producer, t, before, before - p.capacities[t]))

    def _snapshot_end_capacities(self) -> tuple[CapacitySnapshot, ...]:
        return tuple(
            CapacitySnapshot(pid, dict(p.capacities), dict(p.max_capacities))
            for pid, p in self.producing_agents.items()
        )

    def _snapshot_producer_infos(self) -> dict[ProducerId, ProducerInfo]:
        return {pid: p.info() for pid, p in self.producing_agents.items()}

    def _record_production(self, kind: str, pid: ProducerId, bid: Bid) -> None:
        """Feed one production-result bid into the orderer telemetry (EXP-0006A).
        Latency is dated from when this bundle was routed (a same-cycle complete is
        latency 0; a reservation that assembles later ages from its routing)."""
        rc = bid.routed_cycle
        record = {
            "accepted": self.telemetry.record_accepted,
            "completed": self.telemetry.record_completed,
            "failed": self.telemetry.record_failed,
            "rejected": self.telemetry.record_rejected,
        }[kind]
        record(pid, bid.product, bid.quantity, rc, self.cycle_counter)

    # --- producing agent phase ---
    def producing_agent_view(self, pid: ProducerId) -> ProducingAgentView:
        if self.state != SystemState.ORDERS_PLACEMENT:
            raise WrongStateError()
        return must_get(self.producing_agents, pid).view()

    def producer_entity_view(self, pid: ProducerId) -> ProducerEntityView:
        """The entity-factored, authoritative feature bundle for one producing agent's
        decision (ADR-0053, EXP-0010A): capacity/product/input rows + recipe relations.
        The env layer normalizes this into the entity producer observation."""
        if self.state != SystemState.ORDERS_PLACEMENT:
            raise WrongStateError()
        return build_producer_entity_view(
            must_get(self.producing_agents, pid), self.telemetry, self.process_sheets, self.orders
        )

    def producing_agent_action(self, pid: ProducerId, cmd: ProducingAgentCommand) -> None:
        if self.state != SystemState.ORDERS_PLACEMENT:
            raise WrongStateError()
        self._stream_view_cache = None  # the producer's investments/inbound may change
        p = must_get(self.producing_agents, pid)
        if self._events is not None:
            self._events.append(ev.ProducerCommandRow(
                self.cycle_counter, pid, cmd.do_restoration, cmd.do_upgrade, cmd.do_inventory_expansion,
                rec.pairs(cmd.replenishments)))
        for r in p.handle_cmd(cmd):
            oid = self.id_gen.new()
            ps = must_get(self.process_sheets, r.product)
            if isinstance(r, ReplenishmentRequest):
                self.orders[oid] = Order.new_replenishment_order(oid, ps, r, ttl=self.order_ttl)
            else:
                self.orders[oid] = Order.new_investment_order(oid, ps, r, ttl=self.order_ttl)
            if self._events is not None:
                self._events.append(rec.order_placed_row(self.cycle_counter, self.orders[oid]))

    # --- ADR-0062: the fund turn and the accept turn ---
    def funding_requests(self, pid: ProducerId) -> list[Order]:
        """The producer's orders needing funding this cycle, in today's stage-2 order (the fund
        turn's slots); only before `start_ordering`."""
        if self.state != SystemState.ORDERS_PLACEMENT:
            raise WrongStateError()
        return funding_groups(self.orders).get(pid, [])

    def funding_budget(self, pid: ProducerId) -> Tokens:
        """The producer's stage-1 budget this cycle (its own allocation; physics)."""
        if self.state != SystemState.ORDERS_PLACEMENT:
            raise WrongStateError()
        return funding_budgets(self.orders, self.investment_fund).get(pid, 0)

    def set_funding_priorities(self, pid: ProducerId, scores: Sequence[float]) -> None:
        """One fund-turn score per `funding_requests(pid)` slot; stage 2 spends in descending score."""
        reqs = self.funding_requests(pid)
        if len(scores) != len(reqs):
            raise ValueError(f"{pid}: {len(scores)} funding scores for {len(reqs)} requests")
        for o, sc in zip(reqs, scores):
            self.funding_priority[o.id] = float(sc)
        if self._events is not None:
            for slot, (o, sc) in enumerate(zip(reqs, scores)):
                self._events.append(ev.FundingPriorityRow(self.cycle_counter, pid, slot, o.id, float(sc)))

    def producer_turn_lists(self, pid: ProducerId) -> TurnLists:
        if self.state != SystemState.ORDERING:
            raise WrongStateError()
        return must_get(self.producing_agents, pid).turn_lists()

    def set_producer_turn(self, pid: ProducerId, decision: TurnDecision) -> None:
        if self.state != SystemState.ORDERING:
            raise WrongStateError()
        p = must_get(self.producing_agents, pid)
        p.set_turn(decision)
        if self._events is not None:
            lists = p.turn_lists()  # nothing changes the slots between the turn and produce()
            self._events.append(ev.TurnDecisionRow(
                self.cycle_counter, pid, tuple(rec.bid_key(pid, b) for b in lists.bids), tuple(decision.accept),
                tuple(decision.bid_priority), tuple(rec.bid_key(pid, r.bid) for r in lists.reservations),
                tuple(decision.reservation_priority), tuple(rec.bid_key(pid, r.bid) for r in lists.pending),
                tuple(decision.pending_priority)))

    # --- ordering agent phase ---
    def ordering_agent_view(self, aid: OrderingAgentId) -> OrderingAgentView:
        if self.state != SystemState.ORDERING:
            raise WrongStateError()
        return must_get(self.ordering_agents, aid).view(self.producer_infos)

    def orderer_economy_view(self, aid: OrderingAgentId) -> OrdererEconomyView:
        """The enriched, authoritative feature bundle for one ordering agent's open
        orders (EXP-0006A). The env layer normalizes this into the observation."""
        agent = must_get(self.ordering_agents, aid)
        incoming = {oid: self.orders[oid] for oid in agent.incoming}
        view = build_orderer_economy_view(
            incoming, self.producing_agents, self.telemetry, self.process_sheets, self.orders
        )
        outcomes = self.last_sub_order_outcomes.get(aid, ())
        return replace(view, last_outcomes=outcomes) if outcomes else view

    def product_stream_view(self, aid: OrderingAgentId) -> ProductStreamView:
        """The product-stream feature bundle for one stream ordering agent (ADR-0052).
        The agent's fixed product comes from `stream_products`, so an idle stream still
        yields a well-defined view. The env layer normalizes this into the obs."""
        agent = must_get(self.ordering_agents, aid)
        incoming = {oid: self.orders[oid] for oid in agent.incoming}
        view = build_product_stream_view(
            self.stream_products[aid], incoming, self.producing_agents,
            self.telemetry, self.process_sheets, self.orders, self._stream_view_cache,
        )
        outcomes = self.last_sub_order_outcomes.get(aid, ())
        return replace(view, last_outcomes=outcomes) if outcomes else view

    def ordering_agent_action(self, aid: OrderingAgentId, cmd: OrderingAgentCommand) -> None:
        if self.state != SystemState.ORDERING:
            raise WrongStateError()
        agent = must_get(self.ordering_agents, aid)
        routed = agent.handle_cmd(cmd, self.producer_infos)
        if self._events is not None:
            for order_id, slices in cmd.orders.items():
                for s in slices:
                    self._events.append(ev.OrderingCommandRow(
                        self.cycle_counter, aid, order_id, s.producer_id, s.quantity, s.tokens))
        for prod_id, subs in routed.items():
            must_get(self.producing_agents, prod_id).place_sub_orders(subs, self.cycle_counter)
            if self._events is not None:
                self._record_routed_bids(aid, prod_id, len(subs))
            for s in subs:  # record realized routing for the orderer telemetry
                self.telemetry.record_routed(prod_id, s.product, s.quantity, self.cycle_counter)

    def _record_routed_bids(self, aid: OrderingAgentId, pid: ProducerId, n: int) -> None:
        """Stamp the placement ordinal on the `n` bids just placed and record them (add-event-store D2: with the
        routed cycle it makes the bid key unique)."""
        assert self._events is not None
        seen: dict[OrderId, int] = {}
        for bid in must_get(self.producing_agents, pid).bids[-n:]:
            bid.ordinal = seen.get(bid.order_id, 0)
            seen[bid.order_id] = bid.ordinal + 1
            self._events.append(rec.bid_routed_row(self.cycle_counter, pid, aid, bid))

    # --- cycle lifecycle ---
    def _emit(self) -> None:
        self.investment_fund = self.cycle_emission // 2
        if not self.consumers:
            return
        consumer_tokens = self.cycle_emission // 2 // len(self.consumers)
        for c in self.consumers.values():
            c.emit(consumer_tokens)

    def _place_consumer_orders(self) -> None:
        # Placed before start_cycle advances the counter, so these orders are first
        # played in cycle `cycle_counter + 1` (the first complete_cycle plays cycle 1).
        placement_cycle = self.cycle_counter + 1
        for c in self.consumers.values():
            for request in c.order():
                oid = self.id_gen.new()
                self.orders[oid] = Order.new_consumer_order(
                    oid, must_get(self.process_sheets, request.product), request,
                    placement_cycle=placement_cycle, ttl=self.order_ttl,
                )
                if self._events is not None:
                    self._events.append(rec.order_placed_row(placement_cycle, self.orders[oid]))
                # product-level demand history (true demand, not routed load).
                self.telemetry.record_demand(request.product, request.quantity)

    def start_cycle(self) -> None:
        self.state = SystemState.ORDERS_PLACEMENT
        # Production and the telemetry fold are done; until a producer acts, no producer
        # row can change (emission and consumer orders touch neither producers nor EMAs).
        self._stream_view_cache = StreamViewCache()
        self._emit()
        self._place_consumer_orders()
        self.cycle_counter += 1
        self._apply_capacity_hits()

    def start_ordering(self) -> None:
        if self.state != SystemState.ORDERS_PLACEMENT:
            raise WrongStateError()
        distribute_investment_fund(self.orders, self.investment_fund, self.funding_priority)
        self.funding_priority = {}
        # Refresh live producer state for ordering agents (see module docstring).
        self.producer_infos = self._snapshot_producer_infos()
        for order in self.orders.values():
            if order.requires_funding():
                continue  # expired this cycle (unfunded) -> rejected in complete_cycle
            aid = order.stream_agent_id() if self.product_stream_ordering else order.agent_id()
            must_get(self.ordering_agents, aid).place_order(order.info())
        self.state = SystemState.ORDERING
        # Fresh memo for this ordering phase (see StreamViewCache for why its rows
        # cannot change before complete_cycle).
        self._stream_view_cache = StreamViewCache()

    def _start_ordering_by_rule(self) -> None:
        """`start_ordering` under a diagnostic fund rule (ADR-0064): the same steps, with the fund run by
        `distribute_by_fund_rule`. A copy, not a branch, because `start_ordering` and the fund's stages are pinned
        by pre-registration v32 (its `fund_trace` fingerprint hashes their source); installed per instance only
        when a rule is set, so the default path is today's code. Keep the two in step (tests/test_fund_rule.py
        plays this copy under `cutoff` against `start_ordering`)."""
        if self.state != SystemState.ORDERS_PLACEMENT:
            raise WrongStateError()
        self.last_fund_grants = distribute_by_fund_rule(
            self.orders, self.investment_fund, self.funding_priority, self.fund_rule or "cutoff")
        self.funding_priority = {}
        # Refresh live producer state for ordering agents (see module docstring).
        self.producer_infos = self._snapshot_producer_infos()
        for order in self.orders.values():
            if order.requires_funding():
                continue  # expired this cycle (unfunded) -> rejected in complete_cycle
            aid = order.stream_agent_id() if self.product_stream_ordering else order.agent_id()
            must_get(self.ordering_agents, aid).place_order(order.info())
        self.state = SystemState.ORDERING
        self._stream_view_cache = StreamViewCache()

    def complete_cycle(self) -> CycleResult:
        if self.state != SystemState.ORDERING:
            raise WrongStateError()
        pd.check_applied(self)  # ADR-0069 ruling 2: a world's rule is played or nothing is
        by_part = self.partial_delivery is not None
        parts: dict[OrderId, int] = {}  # ADR-0069: units of each order's parts completed this cycle
        self._stream_view_cache = None  # production and the telemetry fold follow

        for oa in self.ordering_agents.values():
            oa.complete_cycle()

        producer_auctions: list[ProducerAuctionRecord] = []
        bid_outcomes: list[BidOutcome] = []
        # ADR-0061 D2: the routing agent of every live order, before resolution removes it
        router = {oid: (o.stream_agent_id() if self.product_stream_ordering else o.agent_id())
                  for oid, o in self.orders.items() if not o.requires_funding()}

        recording = self._events is not None
        cycle = self.cycle_counter

        def outcome(pid: ProducerId, bid: Bid, kind: str, reason: str | None) -> BidOutcome:
            if recording:
                assert self._events is not None
                self._events.append(rec.bid_outcome_row(
                    cycle, pid, bid, order_kind(must_get(self.orders, bid.order_id)), kind, reason))
            return BidOutcome(
                pid, bid.order_id, order_kind(must_get(self.orders, bid.order_id)), bid.product,
                bid.quantity, bid.total_capacity(), kind, reason, bid.routed_cycle,
            )

        # producers in an outage during this played cycle (D2)
        out = self._outages_by_cycle.get(self.cycle_counter, set())
        if recording:
            assert self._events is not None
            for pid in self.producing_agents:
                if pid in out:
                    self._events.append(ev.ShockAppliedRow(cycle, "producer_outage", pid, None, None, None))
        for pid, p in self.producing_agents.items():
            capacity_at_auction = sum(p.capacities.values())  # produce() degrades after
            result = p.produce(outage=pid in out)
            producer_auctions.append(ProducerAuctionRecord(
                pid, capacity_at_auction, sum(bid.total_capacity() for bid in result.accepted),
            ))
            # attribute each production event to the cycle the bundle was routed, so
            # the orderer telemetry can age completion/failure latency (EXP-0006A).
            for bid in result.accepted:
                must_get(self.orders, bid.order_id).sub_accepted(bid.quantity, bid.tokens)
                self._record_production("accepted", pid, bid)
                bid_outcomes.append(outcome(pid, bid, "accepted", None))
            for bid in result.completed:
                must_get(self.orders, bid.order_id).sub_completed(bid.quantity)
                if by_part:
                    parts[bid.order_id] = parts.get(bid.order_id, 0) + bid.quantity
                self._record_production("completed", pid, bid)
                bid_outcomes.append(outcome(pid, bid, "completed", None))
            for bid, reason in zip(result.failed, result.failure_reasons, strict=True):
                must_get(self.orders, bid.order_id).sub_failed(bid.quantity)
                self._record_production("failed", pid, bid)
                bid_outcomes.append(outcome(pid, bid, "failed", reason))
            for bid, reason in zip(result.rejected, result.rejection_reasons, strict=True):
                must_get(self.orders, bid.order_id).sub_rejected(bid.quantity)
                self._record_production("rejected", pid, bid)
                bid_outcomes.append(outcome(pid, bid, "rejected", reason))

        cycle_score: Score = 0
        completed_ids: list[OrderId] = []
        n_cons_done = n_inv_done = n_in_progress = n_cons_rej = n_inv_rej = 0
        n_repl_done = n_repl_rej = 0
        units_cons_done = units_cons_rej = 0
        n_cons_part = units_cons_part = n_repl_part = 0
        consumer_parts: list[ConsumerPart] = []
        consumer_outcomes: list[ConsumerOrderOutcome] = []
        order_resolutions: list[OrderResolution] = []
        removed_kinds: dict[OrderId, str] = {}
        for oid, order in self.orders.items():
            # an unfunded producer order expired this cycle (budget exhausted by
            # higher-priority orders) — reject it without an auction (ADR-0025).
            unfunded = order.requires_funding()
            if by_part and oid in parts:  # ADR-0069: this cycle's completed parts are delivered now
                units_cons_done += self._deliver_part(order, parts[oid], consumer_parts)
            score, event = (order.expire() if unfunded else pd.resolve(order) if by_part
                            else order.complete_cycle())
            cycle_score += score
            keep = False
            if isinstance(event, ConsumerRequestCompleted):
                n_cons_done += 1
                if not by_part:  # under ADR-0069 its units came in with its parts
                    units_cons_done += order.quantity  # whole order delivered (ADR-0025)
                consumer_outcomes.append(_consumer_outcome(order, event.request, completed=True))
            elif isinstance(event, InvestmentRequestCompleted):
                n_inv_done += 1
                agent = self.producing_agents[event.request.producer_id]
                if recording:
                    measure, ctype, was = rec.investment_measure(agent, event.request)
                agent.investment_completed(event.request)
                if recording:
                    assert self._events is not None
                    self._events.append(ev.InvestmentAppliedRow(
                        cycle, agent.id, event.request.type.name.lower(), ctype, measure, was,
                        rec.investment_measure(agent, event.request)[2]))
            elif isinstance(event, ReplenishmentRequestCompleted) and by_part:
                n_repl_done += 1  # ADR-0069: delivered with its parts, inbound already released
            elif isinstance(event, ReplenishmentRequestCompleted):
                n_repl_done += 1
                self.producing_agents[event.request.producer_id].replenishment_completed(event.request)
                if recording:
                    assert self._events is not None
                    self._events.append(ev.DeliveryRow(cycle, event.request.producer_id, event.request.product,
                                                       event.request.quantity, oid))
            elif isinstance(event, ConsumerRequestRejected):
                n_cons_rej += 1
                units_cons_rej += order.quantity  # whole order's demand went unmet
                consumer_outcomes.append(_consumer_outcome(order, event.request, completed=False))
                self.telemetry.record_consumer_rejected(order.product, order.quantity)
                self.consumers[event.request.consumer_id].emit(event.remaining)
            elif isinstance(event, ConsumerRequestPartial):  # ADR-0069, `by_part` only
                n_cons_part += 1
                units_cons_part += event.delivered
                units_cons_rej += order.quantity - event.delivered
                consumer_outcomes.append(_consumer_outcome(order, event.request, completed=False,
                                                           delivered=event.delivered))
                self.telemetry.record_consumer_rejected(order.product, order.quantity - event.delivered)
                self.consumers[event.request.consumer_id].emit(event.remaining)
            elif isinstance(event, ReplenishmentRequestPartial):  # ADR-0069, `by_part` only
                n_repl_part += 1
                self.producing_agents[event.request.producer_id].release_inbound(
                    event.request, event.request.quantity - event.delivered)
            elif isinstance(event, InvestmentRequestRejected):
                n_inv_rej += 1
                self.producing_agents[event.request.producer_id].investment_rejected(event.request)
            elif isinstance(event, ReplenishmentRequestRejected):
                n_repl_rej += 1
                self.producing_agents[event.request.producer_id].replenishment_rejected(event.request)
            elif isinstance(event, OrderStillProcessing):
                n_in_progress += 1
                keep = True
            else:
                raise RuntimeError("unsupported order event")
            if not keep:
                completed_ids.append(oid)
                removed_kinds[oid] = order_kind(order)
                order_resolutions.append(OrderResolution(
                    oid, removed_kinds[oid], order.product, order.quantity,
                    order.completed_qty == order.quantity, order.completed_qty,
                ))
                if recording:
                    assert self._events is not None
                    done = order.completed_qty == order.quantity
                    cons = order.consumer_request
                    self._events.append(ev.OrderResolvedRow(
                        cycle, oid, removed_kinds[oid],
                        "completed" if done else "expired" if unfunded
                        else "partial" if by_part and order.completed_qty else "rejected",
                        order.quantity, order.completed_qty, order.burnt_tokens,
                        event.remaining if isinstance(event, (ConsumerRequestRejected, ConsumerRequestPartial)) else 0,
                        None if cons is None else cons.consumer_id))

        removed = set(completed_ids)
        for oid in completed_ids:
            del self.orders[oid]

        # A composite reservation can outlive its parent order: the order's TTL may
        # fire while the reservation still waits for inputs. That accepted capacity
        # will never deliver, so surface it as failed production (the failure
        # pressure the enriched orderer needs, EXP-0006A) before dropping it —
        # otherwise the next produce() surfaces a bid for a deleted order and
        # must_get raises (ADR-0025). Record before the fold so it lands this cycle.
        if removed:
            for pid, p in self.producing_agents.items():
                survivors: list[_Reservation] = []
                for r in p.reservations:
                    if r.bid.order_id in removed:
                        self._record_production("failed", pid, r.bid)
                        if recording:
                            assert self._events is not None
                            self._events.append(rec.bid_outcome_row(
                                cycle, pid, r.bid, removed_kinds[r.bid.order_id], "failed", FAIL_TTL))
                        # the parent order's TTL fired: a TTL failure of the reservation
                        bid_outcomes.append(BidOutcome(
                            pid, r.bid.order_id, removed_kinds[r.bid.order_id], r.bid.product,
                            r.bid.quantity, r.bid.total_capacity(), "failed", FAIL_TTL,
                            r.bid.routed_cycle,
                        ))
                    else:
                        survivors.append(r)
                p.reservations = survivors
                if p.pending:  # ADR-0061: accepted claims of a removed order fail too
                    keep: list[_Reservation] = []
                    for r in p.pending:
                        if r.bid.order_id in removed:
                            # traced: an accepted claim that never ran and dies with its order
                            p.acceptance_stats["pending_failed_parent"] = (
                                p.acceptance_stats.get("pending_failed_parent", 0) + 1)
                            self._record_production("failed", pid, r.bid)
                            if recording:
                                assert self._events is not None
                                self._events.append(rec.bid_outcome_row(
                                    cycle, pid, r.bid, removed_kinds[r.bid.order_id], "failed", FAIL_TTL))
                            bid_outcomes.append(BidOutcome(
                                pid, r.bid.order_id, removed_kinds[r.bid.order_id],
                                r.bid.product, r.bid.quantity, r.bid.total_capacity(),
                                "failed", FAIL_TTL, r.bid.routed_cycle,
                            ))
                        else:
                            keep.append(r)
                    p.pending = keep

        # ADR-0061 D2: every sub-order's outcome, observable by its router next cycle
        per_agent: dict[OrderingAgentId, list[SubOrderOutcome]] = {}
        for b in bid_outcomes:
            aid = router.get(b.order_id)
            if aid is None:
                continue
            kind = "declined" if b.outcome == "rejected" else b.outcome
            reason = None if b.reason == REJECT_OUTAGE else b.reason
            per_agent.setdefault(aid, []).append(SubOrderOutcome(
                b.order_id, b.producer_id, b.product, b.quantity, kind, reason))
        self.last_sub_order_outcomes = {a: tuple(v) for a, v in per_agent.items()}

        # fold this cycle's telemetry accumulators into their EMAs (once per cycle).
        self.telemetry.end_cycle()

        end_capacities = self._snapshot_end_capacities()  # before the next cycle's shocks
        events: tuple[ev.EventRow, ...] = ()
        if self._events is not None:
            # the end-of-cycle snapshot, before the next start_cycle; the next cycle's rows start a fresh list
            self._events.extend(rec.snapshot_rows(self))
            events = tuple(self._events)
            self._events = []
        self.start_cycle()
        return CycleResult(
            cycle_score, n_cons_done, n_inv_done, n_in_progress, n_cons_rej, n_inv_rej,
            n_repl_done, n_repl_rej,
            consumer_completed_units=units_cons_done,
            consumer_rejected_units=units_cons_rej,
            consumer_outcomes=tuple(consumer_outcomes),
            producer_auctions=tuple(producer_auctions),
            end_capacities=end_capacities,
            bid_outcomes=tuple(bid_outcomes),
            order_resolutions=tuple(order_resolutions),
            events=events,
            consumer_partial=n_cons_part,
            consumer_partial_units=units_cons_part,
            replenishment_partial=n_repl_part,
            consumer_parts=tuple(consumer_parts),
        )

    def _deliver_part(self, order: Order, quantity: int, consumer_parts: list[ConsumerPart]) -> int:
        """ADR-0069 (`by_part`): deliver `quantity` units of `order` completed this cycle, before the order resolves.
        An input order's units enter the buyer's inventory (usable from the next cycle) and lower its outstanding
        inbound, with one `delivery` event row per part; a consumer order's units count now. Returns the consumer units
        delivered."""
        if order.replenishment_request is not None:
            req = order.replenishment_request
            self.producing_agents[req.producer_id].receive_part(req, quantity)
            if self._events is not None:
                self._events.append(ev.DeliveryRow(self.cycle_counter, req.producer_id, req.product, quantity,
                                                   order.id))
            return 0
        if order.consumer_request is not None:
            if order.placement_cycle is None:
                raise RuntimeError(f"consumer order [{order.id}] has no placement cycle")
            consumer_parts.append(ConsumerPart(order.consumer_request.consumer_id, order.id, order.product, quantity,
                                               order.placement_cycle))
            return quantity
        return 0  # an investment order is one unit: it completes whole and applies at resolution

    def is_dead(self) -> bool:
        """System death (ADR-0025/0028/0030): a product is permanently unmakeable
        when no producer that *declares* it (`produces`) still holds every capacity
        type its recipe requires. Since `produces` is authoritative, capacity is not
        interchangeable across owners — a type held by a producer that does not
        declare the product cannot supply it. The episode terminates the moment any
        process-sheet product becomes unmakeable."""
        for product, ps in self.process_sheets.items():
            makeable = any(
                all(p.capacities.get(t, 0) > 0 for t in ps.require)
                for p in self.producing_agents.values()
                if product in p.produces
            )
            if not makeable:
                return True
        return False

    # --- introspection ---
    def get_producer_infos(self) -> dict[ProducerId, ProducerInfo]:
        return self.producer_infos

    def get_ordering_agent_ids(self) -> list[OrderingAgentId]:
        return list(self.ordering_agents.keys())


class RecordingSystem(System):
    """A `System` that records its cycles (add-event-store D1): `CycleResult.events` carries each cycle's decisions, flows
    and end-of-cycle snapshot (`domain/events.py`). A subclass, not a flag of `System.__init__`, because pre-registrations
    v32 and v33 hash `System.__init__` and `start_ordering`: the flag and the list are set before the unchanged
    constructor runs (its first `start_cycle` already records), and `start_ordering` is wrapped per instance afterwards
    (a bound method, as ADR-0064 binds the rule's copy). Build one with `build_system(..., record_events=True)`."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.record_events = True
        self._events = []
        super().__init__(*args, **kwargs)
        self.start_ordering = self._start_ordering_recorded  # type: ignore[method-assign]

    def _start_ordering_recorded(self) -> None:
        """`start_ordering` of a recording system (add-event-store D2): today's fund pass or the rule's, run
        unchanged, with each producer's stage-1 budget and each ask's target and grant read around it (the same pure
        functions `eval/fund_trace.FundObserver` reads). Installed per instance only when `record_events` is on."""
        if self.state != SystemState.ORDERS_PLACEMENT:
            raise WrongStateError()
        assert self._events is not None
        cycle, fund = self.cycle_counter, self.investment_fund
        budgets = funding_budgets(self.orders, fund)
        asks = {pid: [(o, o.funding_target()) for o in os] for pid, os in funding_groups(self.orders).items()}
        if self.fund_rule not in (None, "cutoff"):
            self._start_ordering_by_rule()
        else:
            System.start_ordering(self)
        by_rule = {g.order_id: g for g in self.last_fund_grants}  # empty on today's path
        for pid, os in asks.items():
            self._events.append(ev.FundBudgetRow(cycle, pid, fund, budgets.get(pid, 0), os[0][0].cut_off_price(),
                                                 len(os)))
            for slot, (o, target) in enumerate(os):
                kind = "replenishment" if o.replenishment_request is not None else "investment"
                granted = o.tokens if o.funded else 0
                g = by_rule.get(o.id)
                stage2, extra = (granted, 0) if g is None else (g.stage2, g.extra)
                self._events.append(ev.FundGrantRow(cycle, pid, o.id, kind, slot, target, granted, stage2, extra))
