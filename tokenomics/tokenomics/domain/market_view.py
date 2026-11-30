"""The producing agent's market view (ADR-0067, add-producer-market-observations design.md D1-D3 and rulings 1-9):
pure statistics over the economy's flows and the state at the start of the cycle, never read by the simulation.

What a producing agent may read at its decision in cycle t (D1): its own state; public state written before the
producing phase of cycle t (consumer orders, emission, budgets of a budget-first mechanism, every producer's
inventory, inbound and held cut-off price as they stood at the start of the cycle); statistics folded at the end of
cycle t - 1. Never another agent's decision of cycle t, a shock ahead of time or hidden shock state: a loss to an
outage reads as the group `hidden` and the string of its reason is never stored here.

This module holds the data classes, the static structure and the statistics (`MarketStatistics`); the systems that
keep them and the builder live in `market_system.py` (it imports `system`, this module must not: `producer_view`
imports this one). Nothing assumes one capacity type per producer or per recipe (ruling 9): prices and outcomes are
keyed by product and supplier, the entry price uses a recipe's capacity units over all its types."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .common import OrderId, Product, ProducerId, Tokens, is_nan
from .config import ProcessSheet
from .producing_agent import (
    FAIL_DROPPED,
    FAIL_TTL,
    REJECT_DECLINED,
    REJECT_DISPLACED,
    REJECT_NO_FIT,
    REJECT_OUTAGE,
    Bid,
    ProductionResult,
)

ALPHA = 0.3  # the telemetry's EMA constant (EconomyTelemetry), D2

# D2.5 + ruling 3: reason groups of lost units. `unfunded` and `unrouted` exist at economy level only.
PRICE, CAPACITY, LATE, DECLINED, UNFUNDED, UNROUTED, HIDDEN = (
    "price", "capacity", "late", "declined", "unfunded", "unrouted", "hidden")
ECONOMY_GROUPS: tuple[str, ...] = (PRICE, CAPACITY, LATE, DECLINED, UNFUNDED, UNROUTED, HIDDEN)
SUPPLIER_GROUPS: tuple[str, ...] = (PRICE, CAPACITY, LATE, DECLINED, HIDDEN)
PRODUCT_ROLES: tuple[str, ...] = ("input", "restoration", "upgrade", "inventory_expansion")
ECONOMY_FLOWS: tuple[str, ...] = ("ordered", "funded", "accepted", "delivered")
SUPPLIER_FLOWS: tuple[str, ...] = ("ordered", "accepted", "delivered")

# A bid's reason -> its group. An outage maps to `hidden` (ADR-0055, ADR-0061 D2: the routing agent sees no reason
# for it either). Any other rejection reason is an acceptance decision's own (ADR-0061) and reads `declined`.
REASON_GROUP: dict[str, str] = {
    REJECT_DISPLACED: PRICE, REJECT_NO_FIT: CAPACITY, FAIL_DROPPED: CAPACITY, FAIL_TTL: LATE,
    REJECT_DECLINED: DECLINED, REJECT_OUTAGE: HIDDEN,
}


def reason_group(outcome: str, reason: str | None) -> str:
    """The group of a rejected or failed bid (D2.5)."""
    if reason is not None and reason in REASON_GROUP:
        return REASON_GROUP[reason]
    if outcome == "rejected":
        return DECLINED
    raise ValueError(f"a failed bid with reason {reason!r} has no group")


# --- the view (what the producing agent reads) ---


@dataclass(frozen=True)
class HeldPrice:
    """One price in tokens per unit of product, held from the cycle that set it: `age` = cycles since (0 = the
    previous cycle), `known` = False when it was never set (then `value` and `age` read 0)."""

    value: float
    age: int
    known: bool


@dataclass(frozen=True)
class PriceRange:
    """Last round's highest and lowest accepted price (tokens per unit of product); the round is the last cycle with
    an accepted bid at that level, held with its age; `known` = False before the first one."""

    high: float
    low: float
    age: int
    known: bool


@dataclass(frozen=True)
class Outcomes:
    """EMAs (alpha 0.3, from 0, folded every cycle) of the units of the producer's own orders by flow, and of the lost
    units by reason group (D2.5, ruling 4); the unit-weighted delivery delay (D2.6, ruling 5)."""

    flows: Mapping[str, float]  # ECONOMY_FLOWS or SUPPLIER_FLOWS
    lost_by_group: Mapping[str, float]  # ECONOMY_GROUPS or SUPPLIER_GROUPS
    delay: float  # cycles from the order's placement to delivery; 0.0 while `delivered_any` is False
    delivered_any: bool

    @property
    def lost(self) -> float:
        return sum(self.lost_by_group.values())


@dataclass(frozen=True)
class DeclaredMarket:
    """Per declared product x (D2.4): units of x the cycle's open consumer orders take through the recipes, the
    producers declaring x, the units of x already below it (held, embodied or in flight, any producer)."""

    product: Product
    derived_demand: int
    declarers: int
    downstream_stock: int


@dataclass(frozen=True)
class BoughtMarket:
    """Per product the producer can order, economy level (D2.3, D2.5, D2.6, rulings 4, 7, 8)."""

    product: Product
    roles: tuple[str, ...]  # what the producer buys it for: of PRODUCT_ROLES, its own configuration
    suppliers: int  # producers its ordering agent may route the product to
    accepted_price: PriceRange  # all accepted bids for the product, any buyer, any supplier
    lowest_entry_price: float  # min over its suppliers with a held cut-off price; 0.0 when none
    entry_known: bool
    entry_unknown: int  # its suppliers without a held cut-off price (no accepted bid yet): left out of the minimum
    own_order_price: HeldPrice  # tokens per unit its funded orders carried (ruling 7)
    own_lost_on_price: HeldPrice  # its bids displaced on price (ruling 8)
    own_accepted_price: HeldPrice  # its bids accepted (ruling 8)
    outcomes: Outcomes


@dataclass(frozen=True)
class SupplierMarket:
    """Per (bought product, supplier) the buyer's ordering agent may route to (ruling 6), supplier level."""

    product: Product
    supplier: ProducerId
    accepted_price: PriceRange  # the supplier's accepted bids for the product, any buyer
    entry_price: float  # the supplier's held cut-off price x the product's capacity units; 0.0 when none
    entry_known: bool
    entry_age: int  # cycles since the supplier last accepted any bid (its cut-off covers all its products); 0 if none
    own_routed_price: HeldPrice  # tokens per unit of its sub-orders routed here (ruling 7)
    own_lost_on_price: HeldPrice
    own_accepted_price: HeldPrice
    outcomes: Outcomes


@dataclass(frozen=True)
class ProducerMarketView:
    """The market view of one producing agent at its decision (ADR-0067). Rows sorted by product, then supplier."""

    producer_id: ProducerId
    fund: Tokens  # this cycle's investment fund
    budget: Tokens  # this cycle's budget under a budget-first mechanism (ADR-0066); 0 when not known
    budget_known: bool
    budget_share: float  # budget / fund; 0.0 when not known or the fund is 0
    receipts: Tokens  # tokens of the bids it accepted in cycle t - 1
    receipts_ema: float
    declared: tuple[DeclaredMarket, ...]
    bought: tuple[BoughtMarket, ...]
    suppliers: tuple[SupplierMarket, ...]

    def bought_row(self, product: Product) -> BoughtMarket | None:
        """The economy-level row of a product (what the fund turn's request rows carry, ruling 8)."""
        for row in self.bought:
            if row.product == product:
                return row
        return None


# --- static structure ---


def recipe_content(sheets: Mapping[Product, ProcessSheet]) -> dict[Product, dict[Product, int]]:
    """content[f][x] = units of x one unit of f takes through the process sheets (D2.4): the sum over simple recipe
    paths f -> ... -> x of the product of the input quantities; content[f][f] = 1. A product already on the path is
    neither counted nor expanded again, so a circular recipe ends."""
    out: dict[Product, dict[Product, int]] = {}
    for f in sorted(sheets):
        acc: dict[Product, int] = {}

        def walk(p: Product, mult: int, path: frozenset[Product]) -> None:
            acc[p] = acc.get(p, 0) + mult
            sheet = sheets.get(p)
            if sheet is None:
                return
            for g, n in sorted(sheet.inputs.items()):
                if g not in path:
                    walk(g, mult * n, path | {g})

        walk(f, 1, frozenset({f}))
        out[f] = acc
    return out


@dataclass(frozen=True)
class MarketStructure:
    """What the world fixes: declarers per product (the routing eligibility rule, ADR-0028: a producer is eligible for
    a product iff it lists it in `produces`, the buyer itself included), the products each producer can order, the
    recipe content and each product's capacity units per unit over all types (ruling 9)."""

    declarers: Mapping[Product, tuple[ProducerId, ...]]
    bought: Mapping[ProducerId, tuple[Product, ...]]
    content: Mapping[Product, Mapping[Product, int]]
    capacity_units: Mapping[Product, int]
    roles: Mapping[ProducerId, Mapping[Product, tuple[str, ...]]]

    @classmethod
    def build(cls, sheets: Mapping[Product, ProcessSheet], produces: Mapping[ProducerId, Iterable[Product]],
              roles: Mapping[ProducerId, Mapping[Product, Iterable[str]]]) -> "MarketStructure":
        """`roles[pid][g]` = what producer pid buys product g for (PRODUCT_ROLES); its keys are the bought products."""
        declarers: dict[Product, list[ProducerId]] = {x: [] for x in sheets}
        for pid in produces:
            for x in produces[pid]:
                declarers.setdefault(x, []).append(pid)
        rl = {pid: {g: tuple(r for r in PRODUCT_ROLES if r in set(rs)) for g, rs in sorted(m.items())}
              for pid, m in roles.items()}
        return cls({x: tuple(sorted(v)) for x, v in declarers.items()},
                   {pid: tuple(m) for pid, m in rl.items()}, recipe_content(sheets),
                   {x: sum(ps.require.values()) for x, ps in sheets.items()}, rl)


# --- the statistics ---


@dataclass
class _OwnOrder:
    """A producer-funded order the statistics follow until it resolves."""

    buyer: ProducerId
    product: Product
    quantity: int
    placed: int  # the cycle it was placed (and funded or not) in
    funded: bool
    last_group: str | None = None  # the group of its last rejected or failed bid


@dataclass
class _Series:
    """One key's averages: flows and groups (EMA), the held delay and the held own prices (value, cycle)."""

    ema: dict[str, float]
    delay: float | None = None
    own_price: tuple[float, int] | None = None
    lost_on_price: tuple[float, int] | None = None
    accepted_price: tuple[float, int] | None = None


@dataclass
class _Acc:
    """One cycle's accumulators for a key."""

    units: dict[str, float] = field(default_factory=dict)
    delay_units: int = 0
    delay_sum: int = 0
    own_tokens: int = 0
    own_units: int = 0
    lost_on_price: float | None = None
    accepted_price: float | None = None

    def add(self, name: str, q: float) -> None:
        self.units[name] = self.units.get(name, 0.0) + q


def _unit_price(bid: Bid) -> float:
    return bid.tokens / bid.quantity


EconomyKey = tuple[ProducerId, Product]
SupplierKey = tuple[ProducerId, Product, ProducerId]


class MarketStatistics:
    """The market view's state: start-of-cycle quantities and the statistics folded at the end of each cycle. Kept by
    a market-view system (market_system.py); a deep copy carries it whole (DIAGNOSTICS 22)."""

    def __init__(self, structure: MarketStructure, producers: Sequence[ProducerId]) -> None:
        self.structure = structure
        self.orders: dict[OrderId, _OwnOrder] = {}
        self.economy: dict[EconomyKey, _Series] = {
            (b, g): _Series({n: 0.0 for n in ECONOMY_FLOWS + ECONOMY_GROUPS})
            for b in producers for g in structure.bought.get(b, ())}
        self.supplier: dict[SupplierKey, _Series] = {
            (b, g, s): _Series({n: 0.0 for n in SUPPLIER_FLOWS + SUPPLIER_GROUPS})
            for b in producers for g in structure.bought.get(b, ()) for s in structure.declarers.get(g, ())}
        self.market_round: dict[Product, tuple[float, float, int]] = {}  # (high, low, cycle)
        self.supplier_round: dict[tuple[Product, ProducerId], tuple[float, float, int]] = {}
        self.receipts: dict[ProducerId, tuple[Tokens, float]] = {b: (0, 0.0) for b in producers}
        self.last_accept: dict[ProducerId, int] = {}  # supplier -> last cycle it accepted any bid (its cut-off's age)
        self.derived_demand: dict[Product, int] = {}
        self.downstream_stock: dict[Product, int] = {}

    # --- the start of the cycle (D1: before any producing agent acts) ---

    def start_of_cycle(self, open_consumer_qty: Mapping[Product, int],
                       holdings: Iterable[Mapping[Product, int]]) -> None:
        """Derived demand from the open consumer quantity per product, downstream stock from every producer's
        inventory and outstanding inbound (`holdings`), both as they stand now."""
        content = self.structure.content
        demand: dict[Product, int] = {}
        for f, q in open_consumer_qty.items():
            for x, n in content.get(f, {f: 1}).items():
                demand[x] = demand.get(x, 0) + q * n
        below: dict[Product, int] = {}
        for held in holdings:
            for h, q in held.items():
                if q == 0:
                    continue
                for x, n in content.get(h, {h: 1}).items():
                    below[x] = below.get(x, 0) + q * n
        self.derived_demand, self.downstream_stock = demand, below

    # --- the end of the cycle ---

    def fold(self, cycle: int, new_orders: Sequence[tuple[OrderId, ProducerId, Product, int, Tokens, bool]],
             routed: Sequence[tuple[ProducerId, Bid]], production: Sequence[tuple[ProducerId, ProductionResult]],
             bid_outcomes: Sequence[Any], resolutions: Sequence[Any]) -> None:
        """Fold played cycle `cycle`: `new_orders` = producer-funded orders placed in it (id, buyer, product,
        quantity, tokens, funded); `routed` = every bid routed in it (supplier, bid), before production; `production`
        = each supplier's production result; `bid_outcomes` / `resolutions` = the cycle's `CycleResult` lists."""
        acc_e: dict[EconomyKey, _Acc] = {}
        acc_s: dict[SupplierKey, _Acc] = {}

        def ae(b: ProducerId, g: Product) -> _Acc:
            if (b, g) not in self.economy:  # never expected: an order for a product outside the producer's streams
                self.economy[(b, g)] = _Series({n: 0.0 for n in ECONOMY_FLOWS + ECONOMY_GROUPS})
            return acc_e.setdefault((b, g), _Acc())

        def as_(b: ProducerId, g: Product, s: ProducerId) -> _Acc:
            if (b, g, s) not in self.supplier:
                self.supplier[(b, g, s)] = _Series({n: 0.0 for n in SUPPLIER_FLOWS + SUPPLIER_GROUPS})
            return acc_s.setdefault((b, g, s), _Acc())

        for oid, b, g, q, tokens, funded in new_orders:
            self.orders[oid] = _OwnOrder(b, g, q, cycle, funded)
            a = ae(b, g)
            a.add("ordered", q)
            if funded:
                a.add("funded", q)
                a.own_tokens += tokens
                a.own_units += q
        for s, bid in routed:
            o = self.orders.get(bid.order_id)
            if o is None:
                continue
            a = as_(o.buyer, o.product, s)
            a.add("ordered", bid.quantity)
            a.own_tokens += bid.tokens
            a.own_units += bid.quantity
        # prices: every accepted bid (any order kind) sets its product's round; own bids set the own prices
        round_m: dict[Product, list[float]] = {}
        round_s: dict[tuple[Product, ProducerId], list[float]] = {}
        receipts: dict[ProducerId, Tokens] = {}
        for s, res in production:
            receipts[s] = receipts.get(s, 0) + sum(b.tokens for b in res.accepted)
            if res.accepted:
                self.last_accept[s] = cycle
            for bid in res.accepted:
                price = _unit_price(bid)
                round_m.setdefault(bid.product, []).append(price)
                round_s.setdefault((bid.product, s), []).append(price)
                o = self.orders.get(bid.order_id)
                if o is not None:  # the lowest accepted price of the cycle
                    for a in (ae(o.buyer, o.product), as_(o.buyer, o.product, s)):
                        a.accepted_price = price if a.accepted_price is None else min(a.accepted_price, price)
            for bid, reason in zip(res.rejected, res.rejection_reasons, strict=True):
                o = self.orders.get(bid.order_id)
                if o is None or reason != REJECT_DISPLACED:
                    continue
                price = _unit_price(bid)  # the highest price lost on price in the cycle
                for a in (ae(o.buyer, o.product), as_(o.buyer, o.product, s)):
                    a.lost_on_price = price if a.lost_on_price is None else max(a.lost_on_price, price)
        for bo in bid_outcomes:
            o = self.orders.get(bo.order_id)
            if o is None:
                continue
            s = bo.producer_id
            if bo.outcome == "accepted":
                ae(o.buyer, o.product).add("accepted", bo.quantity)
                as_(o.buyer, o.product, s).add("accepted", bo.quantity)
            elif bo.outcome == "completed":
                a = as_(o.buyer, o.product, s)
                a.add("delivered", bo.quantity)
                a.delay_units += bo.quantity  # from routing: a supplier is not charged for an earlier one's loss
                a.delay_sum += (cycle - bo.routed_cycle) * bo.quantity
            else:  # rejected or failed
                group = reason_group(bo.outcome, bo.reason)
                as_(o.buyer, o.product, s).add(group, bo.quantity)
                o.last_group = group
        for r in resolutions:
            o = self.orders.pop(r.order_id, None)
            if o is None:
                continue
            a = ae(o.buyer, o.product)
            if r.completed:
                a.add("delivered", o.quantity)
                a.delay_units += o.quantity
                a.delay_sum += (cycle - o.placed) * o.quantity
            else:  # orders are delivered whole: the whole order is lost (ruling 4)
                group = UNFUNDED if not o.funded else (o.last_group or UNROUTED)
                a.add(group, o.quantity)
        for series, accs in ((self.economy, acc_e), (self.supplier, acc_s)):
            for key, sr in series.items():  # type: ignore[attr-defined]
                _fold_series(sr, accs.get(key), cycle)  # type: ignore[arg-type]
        for g, prices in round_m.items():
            self.market_round[g] = (max(prices), min(prices), cycle)
        for gs, prices in round_s.items():
            self.supplier_round[gs] = (max(prices), min(prices), cycle)
        for b, (_last, ema) in self.receipts.items():
            x = receipts.get(b, 0)
            self.receipts[b] = (x, ALPHA * x + (1.0 - ALPHA) * ema)

    # --- the view ---

    def view(self, pid: ProducerId, cycle: int, *, produces: Iterable[Product], fund: Tokens, budget: Tokens | None,
             cut_offs: Mapping[ProducerId, float]) -> ProducerMarketView:
        """The view of producer `pid` in cycle `cycle` (statistics up to cycle - 1). `budget` None = not known (no
        budget exists before the asks); `cut_offs` = every producer's held cut-off price (NaN = none)."""
        st = self.structure
        declared = tuple(DeclaredMarket(x, self.derived_demand.get(x, 0), len(st.declarers.get(x, ())),
                                        self.downstream_stock.get(x, 0)) for x in sorted(produces))

        def entry(s: ProducerId, g: Product) -> float | None:
            c = cut_offs.get(s, float("nan"))
            return None if is_nan(c) else c * st.capacity_units.get(g, 0)

        bought: list[BoughtMarket] = []
        suppliers: list[SupplierMarket] = []
        for g in st.bought.get(pid, ()):
            sups = st.declarers.get(g, ())
            entries = [e for e in (entry(s, g) for s in sups) if e is not None]
            sr = self.economy[(pid, g)]
            bought.append(BoughtMarket(
                g, st.roles[pid][g], len(sups), _range(self.market_round.get(g), cycle),
                min(entries) if entries else 0.0, bool(entries), len(sups) - len(entries),
                _held(sr.own_price, cycle), _held(sr.lost_on_price, cycle), _held(sr.accepted_price, cycle),
                _outcomes(sr, ECONOMY_FLOWS, ECONOMY_GROUPS)))
            for s in sups:
                ss = self.supplier[(pid, g, s)]
                e = entry(s, g)
                last_acc = self.last_accept.get(s)
                suppliers.append(SupplierMarket(
                    g, s, _range(self.supplier_round.get((g, s)), cycle), 0.0 if e is None else e, e is not None,
                    0 if e is None or last_acc is None else _age(last_acc, cycle),
                    _held(ss.own_price, cycle), _held(ss.lost_on_price, cycle), _held(ss.accepted_price, cycle),
                    _outcomes(ss, SUPPLIER_FLOWS, SUPPLIER_GROUPS)))
        last, ema = self.receipts.get(pid, (0, 0.0))
        known = budget is not None
        b = budget if budget is not None else 0
        return ProducerMarketView(
            pid, fund, b, known, (b / fund) if known and fund > 0 else 0.0, last, ema, declared, tuple(bought),
            tuple(suppliers))


def _fold_series(sr: _Series, acc: _Acc | None, cycle: int) -> None:
    """EMA every flow and group (idle keys decay toward 0, as the telemetry's); the delay moves only in a cycle with a
    delivery, set by the first one (ruling 5); own prices are held from the cycle that set them."""
    units = acc.units if acc is not None else {}
    for name, prev in sr.ema.items():
        sr.ema[name] = ALPHA * units.get(name, 0.0) + (1.0 - ALPHA) * prev
    if acc is None:
        return
    if acc.delay_units > 0:
        mean = acc.delay_sum / acc.delay_units
        sr.delay = mean if sr.delay is None else ALPHA * mean + (1.0 - ALPHA) * sr.delay
    if acc.own_units > 0:
        sr.own_price = (acc.own_tokens / acc.own_units, cycle)
    if acc.lost_on_price is not None:
        sr.lost_on_price = (acc.lost_on_price, cycle)
    if acc.accepted_price is not None:
        sr.accepted_price = (acc.accepted_price, cycle)


def _age(set_in: int, cycle: int) -> int:
    return cycle - 1 - set_in


def _held(v: tuple[float, int] | None, cycle: int) -> HeldPrice:
    return HeldPrice(0.0, 0, False) if v is None else HeldPrice(v[0], _age(v[1], cycle), True)


def _range(v: tuple[float, float, int] | None, cycle: int) -> PriceRange:
    return PriceRange(0.0, 0.0, 0, False) if v is None else PriceRange(v[0], v[1], _age(v[2], cycle), True)


def _outcomes(sr: _Series, flows: tuple[str, ...], groups: tuple[str, ...]) -> Outcomes:
    return Outcomes({n: sr.ema[n] for n in flows}, {n: sr.ema[n] for n in groups},
                    0.0 if sr.delay is None else sr.delay, sr.delay is not None)
