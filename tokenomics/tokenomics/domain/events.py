"""The per-cycle record of an episode (add-event-store D1/D2, prototype task 0.2): frozen rows of decisions, flows
and an end-of-cycle state snapshot, collected by a `RecordingSystem` (`build_system(..., record_events=True)`) and returned in `CycleResult.events`.

Pure data, no IO. Dict-valued fields are tuples of `(key, value)` pairs in the dict's order (the eval layer encodes
them as JSON text); a NaN price is a float NaN here and NULL in the store. Every row carries the played `cycle`;
`episode_id` and `seq` are added by the writer (seq = position among the table's rows of that cycle).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

Pairs = tuple[tuple[Any, Any], ...]


# --- decisions: the decoded command each agent handed the domain ---


@dataclass(frozen=True)
class ProducerCommandRow:
    cycle: int
    producer: str
    do_restoration: bool
    do_upgrade: bool
    do_inventory_expansion: bool
    replenishments: Pairs  # (product, quantity), the command's order


@dataclass(frozen=True)
class FundingPriorityRow:
    cycle: int
    producer: str
    slot: int  # index in `funding_requests(producer)`
    order_id: str
    score: float


@dataclass(frozen=True)
class TurnDecisionRow:
    """Accept turn of one producer: per slot of `turn_lists()` (bids price-descending, carried
    reservations, pending claims). `*_keys` name the slots; replay needs only the arrays."""

    cycle: int
    producer: str
    bid_keys: tuple[str, ...]
    accept: tuple[bool, ...]
    bid_priority: tuple[float, ...]
    reservation_keys: tuple[str, ...]
    reservation_priority: tuple[float, ...]
    pending_keys: tuple[str, ...]
    pending_priority: tuple[float, ...]


@dataclass(frozen=True)
class OrderingCommandRow:
    """One sub-order of an ordering agent's command, in the command's order (order of orders, then of slices)."""

    cycle: int
    agent: str
    order_id: str
    producer: str
    quantity: int
    tokens: int


# --- flows ---


@dataclass(frozen=True)
class OrderPlacedRow:
    cycle: int
    order_id: str
    kind: str  # consumer / replenishment / investment
    owner: str  # consumer id or producer id
    product: int
    quantity: int
    tokens: int
    ttl: int
    detail: str | None  # investment type
    target: int | None  # funding target (producer orders; None = unbounded)
    cut_off_price: float | None  # the stamp on a producer order (NaN = the producer never accepted a bid)


@dataclass(frozen=True)
class ShockAppliedRow:
    cycle: int
    kind: str  # capacity_hit / producer_outage
    producer: str
    capacity_type: str | None
    before: int | None
    removed: int | None


@dataclass(frozen=True)
class FundBudgetRow:
    """Stage-1 budget of one producer with an ask this cycle (`funding_budgets` before the fund runs)."""

    cycle: int
    producer: str
    fund: int
    budget: int
    cut_off_price: float | None
    n_asks: int


@dataclass(frozen=True)
class FundGrantRow:
    """One ask's grant after the fund ran. `asked` None = unbounded target. `slot` = index in the producer's
    `funding_groups` list (today's stage-2 order, before fund-turn scores). `granted` = `stage2` + `extra`; under a
    fund rule the two come from `System.last_fund_grants`."""

    cycle: int
    producer: str
    order_id: str
    kind: str  # replenishment / investment
    slot: int
    asked: int | None
    granted: int
    stage2: int  # of `granted`: today's stages 1 and 2 (= granted on today's path)
    extra: int  # of `granted`: stage 3 / the ceiling under a fund rule (ADR-0064; 0 on today's path)


@dataclass(frozen=True)
class BidRoutedRow:
    cycle: int
    bid_key: str
    producer: str
    agent: str
    order_id: str
    product: int
    quantity: int
    tokens: int
    capacities: Pairs
    inputs: Pairs
    price: float
    order_kind: str | None
    remaining_ttl: int | None


@dataclass(frozen=True)
class BidOutcomeRow:
    """The domain's per-bid outcome (accepted / completed / failed / rejected, `BidOutcome.outcome`), with the
    capacity bundle, the inputs a completed composite consumed and the tokens an accepted bid burnt."""

    cycle: int
    bid_key: str
    producer: str
    order_id: str
    order_kind: str
    outcome: str
    reason: str | None
    routed_cycle: int
    capacities: Pairs
    inputs_consumed: Pairs
    tokens_burnt: int | None


@dataclass(frozen=True)
class DeliveryRow:
    cycle: int
    producer: str
    product: int
    quantity: int
    order_id: str


@dataclass(frozen=True)
class InvestmentAppliedRow:
    """`measure`: current capacity (restoration), max capacity (upgrade) or inventory limit (expansion)."""

    cycle: int
    producer: str
    investment_type: str
    capacity_type: str | None
    measure: str
    before: int
    after: int


@dataclass(frozen=True)
class OrderResolvedRow:
    cycle: int
    order_id: str
    kind: str
    outcome: str  # completed / rejected / expired (never funded)
    quantity: int
    completed_qty: int
    tokens_burnt: int
    refund: int
    consumer: str | None


# --- the snapshot at the end of every played cycle (before the next start_cycle) ---


@dataclass(frozen=True)
class SystemStateRow:
    cycle: int
    id_counter: int | None  # the order-id generator's counter
    investment_fund: int


@dataclass(frozen=True)
class ProducerStateRow:
    cycle: int
    producer: str
    capacities: Pairs
    max_capacities: Pairs
    inventory_limit: int
    requested_capacity: int
    requested_by_type: Pairs
    funds: int
    cut_off_price: float | None
    outstanding_inbound: Pairs
    upgrade_running: bool
    restoration_running: bool
    inventory_expansion_running: bool


@dataclass(frozen=True)
class ProducerStockRow:
    cycle: int
    producer: str
    product: int
    quantity: int


@dataclass(frozen=True)
class ReservationStateRow:
    cycle: int
    producer: str
    kind: str  # reserved / pending
    bid_key: str
    order_id: str
    product: int
    quantity: int
    tokens: int
    routed_cycle: int
    cycles_waited: int
    priority: float
    capacities: Pairs
    inputs: Pairs


@dataclass(frozen=True)
class OrderStateRow:
    cycle: int
    order_id: str
    kind: str
    product: int
    quantity: int
    tokens: int
    funded: bool
    age: int  # `Order.cycle_counter`
    accepted_qty: int
    completed_qty: int
    failed_qty: int
    burnt_tokens: int


@dataclass(frozen=True)
class ConsumerStateRow:
    cycle: int
    consumer: str
    balance: int | None
    schedule_index: int | None


@dataclass(frozen=True)
class TelemetryStateRow:
    cycle: int
    series: str
    producer: str | None
    product: int | None
    value: float


@dataclass(frozen=True)
class SubOrderOutcomeStateRow:
    """`System.last_sub_order_outcomes`: what each router sees next cycle."""

    cycle: int
    agent: str
    order_id: str
    producer: str
    product: int
    quantity: int
    kind: str
    reason: str | None


# every row class a cycle's record may hold (CycleResult.events)
EventRow = (ProducerCommandRow | FundingPriorityRow | TurnDecisionRow | OrderingCommandRow | OrderPlacedRow
            | ShockAppliedRow | FundBudgetRow | FundGrantRow | BidRoutedRow | BidOutcomeRow | DeliveryRow
            | InvestmentAppliedRow | OrderResolvedRow | SystemStateRow | ProducerStateRow | ProducerStockRow
            | ReservationStateRow | OrderStateRow | ConsumerStateRow | TelemetryStateRow
            | SubOrderOutcomeStateRow)

TABLES: dict[str, type] = {
    "producer_command": ProducerCommandRow,
    "funding_priority": FundingPriorityRow,
    "turn_decision": TurnDecisionRow,
    "ordering_command": OrderingCommandRow,
    "order_placed": OrderPlacedRow,
    "shock_applied": ShockAppliedRow,
    "fund_budget": FundBudgetRow,
    "fund_grant": FundGrantRow,
    "bid_routed": BidRoutedRow,
    "bid_outcome": BidOutcomeRow,
    "delivery": DeliveryRow,
    "investment_applied": InvestmentAppliedRow,
    "order_resolved": OrderResolvedRow,
    "system_state": SystemStateRow,
    "producer_state": ProducerStateRow,
    "producer_stock": ProducerStockRow,
    "reservation_state": ReservationStateRow,
    "order_state": OrderStateRow,
    "consumer_state": ConsumerStateRow,
    "telemetry_state": TelemetryStateRow,
    "sub_order_outcome_state": SubOrderOutcomeStateRow,
}
DECISION_TABLES = ("producer_command", "funding_priority", "turn_decision", "ordering_command")
TABLE_OF: dict[type, str] = {cls: name for name, cls in TABLES.items()}


def table_of(row: object) -> str:
    return TABLE_OF[type(row)]


def field_names(table: str) -> tuple[str, ...]:
    return tuple(f.name for f in fields(TABLES[table]))
