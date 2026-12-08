"""Receipts weighted by the share of the budget a producer used: two diagnostic refinements of `spend_receipts`
(rebuild ruling 58; the user's proposal, 2026-12-08; ADR-0076 leaves the signal open until they are read on T).

Under `spend_receipts` (ADR-0066) a producer's share of the fund follows r_i, the average of the tokens it received;
a producer that buys nothing keeps a share it never spends (EXP-0165: 22-25% of the fund idle, nearly all in the raw
tier). Both refinements multiply r_i by a **use factor** u_i, the exponential average (the receipts' factor 0.5, from 1;
unchanged in a cycle whose budget is 0) of the part of its budget a producer used in a cycle:

- `asked` (A, by the fact of buying): used_t = 1 when the producer placed any ask in cycle t, else 0. Under the
  budget-first spread a producer with an ask is granted its whole budget (`budget_first.spread_budget`), so this is
  the granted part of the budget.
- `need` (B, by need): used_t = min(1, the summed funding targets of its asks in t / its budget); an ask without a
  target weighs as `spread_budget` weighs it (the mean of the targeted asks, 1 without any); 0 with no ask.

share_i = 0.10 / N + 0.90 r_i u_i / sum_j r_j u_j, the equal split while the sum is 0 (`receipts_weights` on r u). No
new constant. With u = 1 everywhere both equal `spend_receipts` exactly.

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

USED_ASKED, USED_NEED = "asked", "need"
USED_SIGNALS = (USED_ASKED, USED_NEED)


def used_of(signal: str, budget: Tokens, asks: Sequence[Order]) -> Fraction:
    """The part of a cycle's budget a producer used (module docstring); `budget` > 0."""
    if not asks:
        return Fraction(0)
    if signal == USED_ASKED:
        return Fraction(1)
    if signal != USED_NEED:
        raise ValueError(f"use signal must be one of {USED_SIGNALS}, got {signal!r}")
    targets = [o.funding_target() for o in asks]
    known = [Fraction(t) for t in targets if t is not None]
    fill = (sum(known, Fraction(0)) / len(known)) if known else Fraction(1)
    need = sum((fill if t is None else Fraction(t) for t in targets), Fraction(0))
    return min(Fraction(1), need / Fraction(int(budget)))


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
        super().__init__(*args, **kwargs)

    def start_cycle(self) -> None:
        prev = dict(getattr(self, "_budgets", {}) or {})
        super().start_cycle()  # folds the receipts and sets the plain-receipts budgets, replaced below
        if self.cycle_counter > 1:  # after each played cycle: fold its use (unchanged where its budget was 0)
            for pid in self._use:
                if int(prev.get(pid, 0)) > 0:
                    u = self._used_last.get(pid, Fraction(0))
                    self._use[pid] = (1 - RECEIPTS_ALPHA) * self._use[pid] + RECEIPTS_ALPHA * u
        self._used_last = {}
        pids = list(self.producing_agents)
        weights = used_weights([self._receipts[p] for p in pids], [self._use[p] for p in pids])
        self._budgets = dict(zip(pids, largest_remainder(int(self.investment_fund), weights)))

    def _fund_budgets(self) -> None:
        groups = funding_groups(self.orders)
        for pid in self.producing_agents:
            b = int(self._budgets.get(pid, 0))
            self._used_last[pid] = used_of(self.used_signal, b, groups.get(pid, [])) if b > 0 else Fraction(0)
        super()._fund_budgets()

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
