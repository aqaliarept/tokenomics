"""The use factor as a world value (rebuild rulings 58, 61; ADR-0076). A world sets `fund_mechanism = spend_receipts` and
`fund_use` (`config.FUND_USES`): **`asked` is the rule of new world sets** (ADR-0076: u from 1, its update "the budget
was granted to at least one ask", skipped in a cycle whose budget is 0); **`need` and `burnt` are diagnostic values**; every builder that reaches a system then builds the use-factor system of
`domain/budget_used.py` with the world's reading, also with the event record (a replay reads the same value from the
stored world and plays the same system).

Beside the pinned code: `build_system`, `budget_first.py`, `budget_used.py`, the env's `reset` and the recording files
are fingerprinted by pre-registrations with data and are not edited. `build_system` here is a dispatcher: with
`fund_use` unset it is `domain.build_system` itself (every path unchanged); the env imports it under that name (its
`reset` source unchanged), and `build_market_system` and the event replay call it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from . import partial_delivery
from .budget_first import RecordingBudgetFirstSystem
from .budget_used import UsedReceiptsMarketViewSystem, UsedReceiptsSystem
from .config import Configuration, validate_fund_use
from .market_system import MarketViewSystem, default_consumers
from .shocks import ShockEvent
from .system import SequentialOrderIdGenerator, System

# The use-factor system's own attributes, as `budget_first.BUDGET_FIRST_COVERAGE` lists the mechanism's: none is
# recorded as a column; each is derived from recorded tables, or static.
FUND_USE_COVERAGE: dict[str, tuple[str, str]] = {
    "used_signal": ("excluded", "static: the world's setting (world_config.fundUse)"),
    "_use": ("excluded", "derived: the average of the used parts from fund_budget, fund_grant, bid_outcome"),
    "_used_last": ("excluded", "derived: the cycle's used part (asks and their targets, or the tokens burnt)"),
    "_held": ("excluded", "derived: the producer-funded orders held at the fund step (order_state)"),
    "last_burnt": ("excluded", "derived: bid_outcome.tokens_burnt per buyer and cycle"),
}


class RecordingUsedReceiptsSystem(UsedReceiptsSystem, RecordingBudgetFirstSystem):
    """The use-factor system with the event record. MRO: this, `UsedReceiptsSystem`, `RecordingBudgetFirstSystem`,
    `BudgetFirstSystem`, `RecordingSystem`, `System`: the recorded fund step funds through the use factor's
    `_fund_budgets` and records its budgets."""


class RecordingUsedReceiptsMarketViewSystem(MarketViewSystem, RecordingUsedReceiptsSystem):
    """The same with the market view (as `RecordingBudgetFirstMarketViewSystem` composes the mechanism)."""


def build_use(config: Configuration, consumers: dict | None = None, product_stream_ordering: bool = False,
              shock_schedule: Sequence[ShockEvent] = (), record_events: bool = False, market: bool = False) -> System:
    """The use-factor system the world names (`config.fund_use`), with or without the record and the market view."""
    validate_fund_use(config)
    if config.fund_use is None:
        raise ValueError("build_use needs a world with fund_use set")
    cls: type[System]
    if record_events:
        cls = RecordingUsedReceiptsMarketViewSystem if market else RecordingUsedReceiptsSystem
    else:
        cls = UsedReceiptsMarketViewSystem if market else UsedReceiptsSystem
    system = cls(SequentialOrderIdGenerator(), config, consumers if consumers is not None else default_consumers(config),
                 product_stream_ordering=product_stream_ordering, shock_schedule=tuple(shock_schedule),
                 used_signal=config.fund_use)
    return partial_delivery.apply(system, config)


def build_system(config: Configuration, consumers: dict | None = None, product_stream_ordering: bool = False,
                 shock_schedule: Sequence[ShockEvent] = (), record_events: bool = False) -> Any:
    """`domain.build_system` unless the world sets `fund_use` (then `build_use`)."""
    if getattr(config, "fund_use", None) is None:
        from . import build_system as base

        return base(config, consumers, product_stream_ordering=product_stream_ordering,
                    shock_schedule=shock_schedule, record_events=record_events)
    return build_use(config, consumers, product_stream_ordering, shock_schedule, record_events, market=False)
