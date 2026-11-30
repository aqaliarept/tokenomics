"""Budget-first fund mechanisms (ADR-0066, add-budget-first-fund-diagnostic D1), a diagnostic world setting
(`Configuration.fund_mechanism`). The user's principle (2026-11-30): no order without money, and a share a producer
can move. Each producer's budget is set at the start of the cycle, before any producing agent acts, from what the
producer did in earlier rounds; at the fund step the budget is spent whole over the producer's asks in proportion to
their funding targets, with no cap at the target.

- `spend_cutoff` (the original requirement as the user recalled it): shares by each producer's held cut-off price (the
  price of its last round with an accepted bid); a producer without price history keeps 1 / N, the priced producers
  split the rest in proportion to their prices. The first round is the equal split.
- `spend_receipts`: shares by r_i, an exponential average of the tokens producer i received for accepted bids
  (`funds`), r_i <- 0.5 r_i + 0.5 funds_i after each cycle from 0; share_i = 0.10 / N + 0.90 r_i / sum r (the equal
  split while sum r = 0).

Why subclasses and not a branch of `System`: pre-registrations v32 / v33 hash `System.__init__`, `start_ordering`, the
fund's stages and `Configuration.validate`. `build_system` builds `BudgetFirstSystem` (or `RecordingBudgetFirstSystem`
with the event record, ADR-0065) when the setting is set, so every unset path is today's code. The fund step reuses the
pinned `System.start_ordering` itself: the mechanism funds the asks first, then `start_ordering` runs on an emptied fund
(its stages split zero, so they fund nothing) and does the rest of its steps unchanged; the fund is restored after."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from . import events as ev
from .common import OrderId, ProducerId, Tokens, WrongStateError, is_nan
from .config import FUND_MECHANISMS, Configuration, validate_fund_mechanism
from .order import Order
from .system import RecordingSystem, System, SystemState, funding_groups

SPEND_CUTOFF, SPEND_RECEIPTS = FUND_MECHANISMS
RECEIPTS_ALPHA = Fraction(1, 2)  # D1: r <- (1 - alpha) r + alpha funds; set once before any data, never tuned
RECEIPTS_FLOOR = Fraction(1, 10)  # D1: the equal floor's share of the fund under spend_receipts

# The subclass's own attributes, as `recording.SNAPSHOT_COVERAGE` lists `System`'s (kept here: the recording module is
# hashed whole by pre-registration v34). A test checks it against a built system.
BUDGET_FIRST_COVERAGE: dict[str, tuple[str, str]] = {
    "fund_mechanism": ("excluded", "static: the world's setting (world_config.fundMechanism)"),
    "_budgets": ("recorded", "fund_budget.budget (every producer, every cycle with a fund pass)"),
    "_receipts": ("excluded", "derived: the average of producer_state.funds over the played cycles"),
    "last_budget_grants": ("recorded", "fund_grant.granted"),
}


def largest_remainder(total: int, weights: list[Fraction]) -> list[int]:
    """`total` split in proportion to `weights` into integers summing to `total`: each floor of its exact quota, the
    remainder one unit each to the largest fractional parts (ties: the earlier entry). All-zero weights give zeros."""
    w = sum(weights, Fraction(0))
    if total <= 0 or w <= 0:
        return [0] * len(weights)
    quotas = [Fraction(total) * x / w for x in weights]
    out = [q.numerator // q.denominator for q in quotas]
    left = total - sum(out)
    order = sorted(range(len(weights)), key=lambda i: (-(quotas[i] - out[i]), i))
    for i in order[:left]:
        out[i] += 1
    return out


def cutoff_weights(prices: list[float]) -> list[Fraction]:
    """`spend_cutoff`'s shares from each producer's held cut-off price (NaN = no history): 1 / N without history; the
    producers with a price split the rest, (|H| / N) in proportion to their prices (equally if every price is 0)."""
    n = len(prices)
    priced = [i for i, c in enumerate(prices) if not is_nan(c)]
    total = sum((Fraction(prices[i]) for i in priced), Fraction(0))
    out = [Fraction(1, n)] * n
    for i in priced:
        out[i] = (Fraction(len(priced), n) * Fraction(prices[i]) / total) if total > 0 else Fraction(1, n)
    return out


def receipts_weights(receipts: list[Fraction]) -> list[Fraction]:
    """`spend_receipts`'s shares: floor / N + (1 - floor) r_i / sum r; the equal split while sum r = 0."""
    n = len(receipts)
    total = sum(receipts, Fraction(0))
    if total <= 0:
        return [Fraction(1, n)] * n
    return [RECEIPTS_FLOOR / n + (1 - RECEIPTS_FLOOR) * r / total for r in receipts]


def spread_budget(budget: Tokens, asks: list[Order]) -> list[int]:
    """D1.2: a producer's budget over its asks (creation order) in proportion to their funding targets, whole, by the
    largest remainder, no cap at the target. An ask without a target weighs as the mean target of the producer's
    targeted asks; when none has a positive target (none set, or every target 0) they share the budget equally
    (ruling 3). An ask whose share is 0 stays unfunded, as today."""
    targets = [o.funding_target() for o in asks]
    known = [Fraction(t) for t in targets if t is not None]
    fill = (sum(known, Fraction(0)) / len(known)) if known else Fraction(1)
    weights = [fill if t is None else Fraction(t) for t in targets]
    if not any(w > 0 for w in weights):  # no ask carries a positive target: they share the budget equally
        weights = [Fraction(1)] * len(weights)
    return largest_remainder(int(budget), weights)


class BudgetFirstSystem(System):
    """A `System` under a budget-first mechanism (ADR-0066). Built by `build_system` when `config.fund_mechanism` is
    set; `System` itself is not edited (see the module docstring)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        config: Configuration = kwargs["config"] if "config" in kwargs else args[1]
        validate_fund_mechanism(config)
        if config.fund_mechanism is None:
            raise ValueError("BudgetFirstSystem needs a fund mechanism (build_system builds System otherwise)")
        # set before the pinned constructor runs: its first `start_cycle` already sets the first budgets
        self.fund_mechanism: str = config.fund_mechanism
        self._receipts: dict[ProducerId, Fraction] = {p.id: Fraction(0) for p in config.producer_configs}
        self._budgets: dict[ProducerId, Tokens] = {}
        self.last_budget_grants: dict[OrderId, Tokens] = {}
        super().__init__(*args, **kwargs)
        if not self.record_events:  # a recording system binds its own wrapper (RecordingBudgetFirstSystem)
            self.start_ordering = self._start_ordering_budget_first  # type: ignore[method-assign]

    # --- budgets at the start of the cycle (D1.1) ---
    def start_cycle(self) -> None:
        super().start_cycle()
        if self.cycle_counter > 1:  # after each played cycle: fold its receipts (the first call precedes every cycle)
            for pid, p in self.producing_agents.items():
                self._receipts[pid] = (1 - RECEIPTS_ALPHA) * self._receipts[pid] + RECEIPTS_ALPHA * int(p.funds)
        pids = list(self.producing_agents)
        if self.fund_mechanism == SPEND_CUTOFF:
            weights = cutoff_weights([float(self.producing_agents[p].cut_off_price) for p in pids])
        else:
            weights = receipts_weights([self._receipts[p] for p in pids])
        self._budgets = dict(zip(pids, largest_remainder(int(self.investment_fund), weights)))

    def producer_budget(self, pid: ProducerId) -> Tokens:
        """The producer's budget this cycle, set at the start of the cycle (D1.1); what the bar's planner spends."""
        return self._budgets[pid]

    def producer_budgets(self) -> dict[ProducerId, Tokens]:
        return dict(self._budgets)

    # --- the fund step (D1.2) ---
    def _fund_budgets(self) -> None:
        """Each producer's budget spread whole over its asks; `last_budget_grants` = order id -> tokens granted."""
        grants: dict[OrderId, Tokens] = {}
        pos = {oid: i for i, oid in enumerate(self.orders)}  # creation order (dict order)
        for pid, asks in funding_groups(self.orders).items():
            os = sorted(asks, key=lambda o: pos[o.id])
            for o, g in zip(os, spread_budget(self._budgets.get(pid, 0), os)):
                grants[o.id] = g
                if g > 0:
                    o.fund(g)
        self.last_budget_grants = grants

    def _start_ordering_budget_first(self) -> None:
        """`start_ordering` under the mechanism: the asks funded from the budgets, then the pinned `start_ordering` on
        an emptied fund (its stages split zero and fund nothing; an ask left at 0 still expires unfunded), the fund
        restored after. Fund-turn scores are cleared by it and order nothing here (the spread is proportional)."""
        if self.state != SystemState.ORDERS_PLACEMENT:
            raise WrongStateError()
        self._fund_budgets()
        fund = self.investment_fund
        self.investment_fund = 0
        try:
            System.start_ordering(self)
        finally:
            self.investment_fund = fund


class RecordingBudgetFirstSystem(BudgetFirstSystem, RecordingSystem):
    """The mechanism with the event record (ADR-0065): `fund_budget` carries every producer's cycle-start budget (with
    its held cut-off price and its number of asks) and `fund_grant` each ask's whole-budget grant (`stage2` = granted,
    `extra` = 0). MRO: this, `BudgetFirstSystem`, `RecordingSystem`, `System`."""

    def _start_ordering_recorded(self) -> None:
        if self.state != SystemState.ORDERS_PLACEMENT:
            raise WrongStateError()
        assert self._events is not None
        cycle, fund = self.cycle_counter, self.investment_fund
        asks = {pid: [(o, o.funding_target()) for o in os] for pid, os in funding_groups(self.orders).items()}
        self._start_ordering_budget_first()
        for pid, p in self.producing_agents.items():
            os = asks.get(pid, [])
            self._events.append(ev.FundBudgetRow(cycle, pid, fund, self._budgets[pid], p.cut_off_price, len(os)))
            for slot, (o, target) in enumerate(os):
                kind = "replenishment" if o.replenishment_request is not None else "investment"
                granted = o.tokens if o.funded else 0
                self._events.append(ev.FundGrantRow(cycle, pid, o.id, kind, slot, target, granted, granted, 0))
