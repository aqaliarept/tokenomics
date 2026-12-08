"""Receipts weighted by the share of the budget a producer used: three diagnostic refinements of `spend_receipts`
(rebuild ruling 58; the user's proposal, 2026-12-08; ADR-0076 leaves the signal open until they are read on T).

Under `spend_receipts` (ADR-0066) a producer's share of the fund follows r_i, the average of the tokens it received;
a producer that buys nothing keeps a share it never spends (EXP-0165: 22-25% of the fund idle, nearly all in the raw
tier). The refinements multiply r_i by a **use factor** u_i, the exponential average (the receipts' factor 0.5, from 1;
unchanged in a cycle whose budget is 0) of the part of its budget a producer used in a cycle:

- `asked` (A, by the fact of buying): used_t = 1 when the producer placed any ask in cycle t, else 0. Under the
  budget-first spread a producer with an ask is granted its whole budget (`budget_first.spread_budget`), so this is
  the granted part of the budget.
- `need` (B, by need): used_t = min(1, the summed funding targets of its asks in t / its budget); an ask without a
  target weighs as `spread_budget` weighs it (the mean of the targeted asks, 1 without any); 0 with no ask.
- `burnt` (C, by what was actually bought; ruling 58 as amended): used_t = min(1, the tokens of the producer's own
  orders burnt in cycle t / its budget in t). **Accounting:** a token counts in the cycle it is burnt (its sub-order
  clears an auction, `Order.sub_accepted`), whatever cycle granted it: an order funded in t whose bid clears in t + 1
  counts in t + 1, against t + 1's budget (hence the cap at 1). Measured on the orders held at each fund step, from
  that step to the next one (burning happens only in production, between them).

share_i = 0.10 / N + 0.90 r_i u_i / sum_j r_j u_j, the equal split while the sum is 0 (`receipts_weights` on r u). No
new constant. With u = 1 everywhere each equals `spend_receipts` exactly.

Beside the pinned mechanism: `budget_first.py`, `config.py`, `build_system` and `build_market_system` are pinned by
pre-registrations with data and are not edited. The world's configuration stays `fund_mechanism = spend_receipts`;
the refinement is chosen by the class (`build_used_system`), which a driver reaches through the env's builder seam.
Diagnostic only: no world file, registry, roster or gate world names it.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from typing import Any

from . import partial_delivery
from .budget_first import RECEIPTS_ALPHA, SPEND_RECEIPTS, BudgetFirstSystem, largest_remainder, receipts_weights
from .common import ProducerId, Tokens
from .config import Configuration
from .market_system import MarketViewSystem, default_consumers
from .order import Order
from .shocks import ShockEvent
from .system import SequentialOrderIdGenerator, System, funding_groups

USED_ASKED, USED_NEED, USED_BURNT = "asked", "need", "burnt"
USED_SIGNALS = (USED_ASKED, USED_NEED, USED_BURNT)  # one entry per reading; `burnt` is measured after the cycle


def used_of(signal: str, budget: Tokens, asks: Sequence[Order]) -> Fraction:
    """The part of a cycle's budget a producer used (module docstring); `budget` > 0."""
    if not asks:
        return Fraction(0)
    if signal == USED_ASKED:
        return Fraction(1)
    if signal == USED_BURNT:
        raise ValueError("`burnt` is measured after the cycle (`used_burnt`), not from the asks")
    if signal != USED_NEED:
        raise ValueError(f"use signal must be one of {USED_SIGNALS}, got {signal!r}")
    targets = [o.funding_target() for o in asks]
    known = [Fraction(t) for t in targets if t is not None]
    fill = (sum(known, Fraction(0)) / len(known)) if known else Fraction(1)
    need = sum((fill if t is None else Fraction(t) for t in targets), Fraction(0))
    return min(Fraction(1), need / Fraction(int(budget)))


def used_burnt(burnt: Tokens, budget: Tokens) -> Fraction:
    """C's used part: min(1, tokens burnt in the cycle / the cycle's budget); `budget` > 0."""
    return min(Fraction(1), Fraction(int(burnt), int(budget)))


def burnt_by_buyer(held: Sequence[tuple[ProducerId, Order, int]]) -> dict[ProducerId, int]:
    """Tokens burnt since the snapshot `held` = (buyer, order, its burnt tokens then), summed per buyer."""
    out: dict[ProducerId, int] = {}
    for pid, o, before in held:
        out[pid] = out.get(pid, 0) + int(o.burnt_tokens) - int(before)
    return out


def own_orders(orders: dict[Any, Order]) -> list[tuple[ProducerId, Order, int]]:
    """Every producer-funded order held now (its buyer, the order, its burnt tokens): C's and the probes' snapshot."""
    return [(o.producer_id(), o, int(o.burnt_tokens)) for o in orders.values() if o.producer_id() is not None]


def used_weights(receipts: Sequence[Fraction], used: Sequence[Fraction]) -> list[Fraction]:
    """ADR-0066's receipts shares with r_i u_i in place of r_i."""
    return receipts_weights([r * u for r, u in zip(receipts, used)])


class UsedReceiptsSystem(BudgetFirstSystem):
    """`spend_receipts` with the use factor (module docstring). The signal is passed to the constructor
    (`used_signal`); the world's configuration must say `spend_receipts`."""

    def __init__(self, *args: Any, used_signal: str, **kwargs: Any) -> None:
        config: Configuration = kwargs["config"] if "config" in kwargs else args[1]
        if used_signal not in USED_SIGNALS:
            raise ValueError(f"use signal must be one of {USED_SIGNALS}, got {used_signal!r}")
        if config.fund_mechanism != SPEND_RECEIPTS:
            raise ValueError(f"a use signal refines {SPEND_RECEIPTS}; the world says {config.fund_mechanism!r}")
        # set before the pinned constructor runs: its first `start_cycle` already sets the first budgets
        self.used_signal = used_signal
        self._use: dict[ProducerId, Fraction] = {p.id: Fraction(1) for p in config.producer_configs}
        self._used_last: dict[ProducerId, Fraction] = {}
        self._held: list[tuple[ProducerId, Order, int]] = []  # C: the orders held at the last fund step
        self.last_burnt: dict[ProducerId, int] = {}  # C: tokens burnt per buyer in the last played cycle
        super().__init__(*args, **kwargs)

    def start_cycle(self) -> None:
        prev = dict(getattr(self, "_budgets", {}) or {})
        super().start_cycle()  # folds the receipts and sets the plain-receipts budgets, replaced below
        if self.used_signal == USED_BURNT and self.cycle_counter > 1:
            self.last_burnt = burnt_by_buyer(self._held)
            self._used_last = {pid: used_burnt(self.last_burnt.get(pid, 0), b)
                               for pid, b in prev.items() if int(b) > 0}
        if self.cycle_counter > 1:  # after each played cycle: fold its use (unchanged where its budget was 0)
            for pid in self._use:
                if int(prev.get(pid, 0)) > 0:
                    u = self._used_last.get(pid, Fraction(0))
                    self._use[pid] = (1 - RECEIPTS_ALPHA) * self._use[pid] + RECEIPTS_ALPHA * u
        self._used_last, self._held = {}, []
        pids = list(self.producing_agents)
        weights = used_weights([self._receipts[p] for p in pids], [self._use[p] for p in pids])
        self._budgets = dict(zip(pids, largest_remainder(int(self.investment_fund), weights)))

    def _fund_budgets(self) -> None:
        if self.used_signal != USED_BURNT:
            groups = funding_groups(self.orders)
            for pid in self.producing_agents:
                b = int(self._budgets.get(pid, 0))
                self._used_last[pid] = used_of(self.used_signal, b, groups.get(pid, [])) if b > 0 else Fraction(0)
        super()._fund_budgets()
        if self.used_signal == USED_BURNT:
            self._held = own_orders(self.orders)

    def use_factor(self, pid: ProducerId) -> Fraction:
        return self._use[pid]


class UsedReceiptsMarketViewSystem(MarketViewSystem, UsedReceiptsSystem):
    """The use-factor system with the market view (as `BudgetFirstMarketViewSystem` composes the mechanism)."""


def build_used_system(
    config: Configuration,
    used_signal: str,
    consumers: dict | None = None,
    product_stream_ordering: bool = False,
    shock_schedule: Sequence[ShockEvent] = (),
    record_events: bool = False,
    market: bool = False,
) -> System:
    """`build_system` (market: `build_market_system`) for a `spend_receipts` world under a use signal; no event record
    (none of these reads records). The world's partial-delivery rule applied, as `build_market_system` does."""
    if record_events:
        raise ValueError("the use-factor systems carry no event record")
    cls: type[System] = UsedReceiptsMarketViewSystem if market else UsedReceiptsSystem
    system = cls(SequentialOrderIdGenerator(), config, consumers if consumers is not None else default_consumers(config),
                 product_stream_ordering=product_stream_ordering, shock_schedule=tuple(shock_schedule),
                 used_signal=used_signal)
    return partial_delivery.apply(system, config)
