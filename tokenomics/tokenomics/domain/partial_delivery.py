"""Partial delivery by part of the order (ADR-0069; add-partial-delivery design D1, D2, notes/1.1.md).

Under the world rule `partial_delivery = by_part` every sub-order that its producer completes is delivered in the
cycle it completes, and an order resolves `completed`, `partial` or `rejected`. The rule lives here and in
`System.complete_cycle`, never in code a pre-registration with data pins: `build_system` (v37), `System.__init__`
(v33) and `Order` keep their source. So the rule reaches a system through `apply` after it is built, and a system
whose configuration sets the rule refuses its first completion step until `apply` has run (ruling 2). Under the rule
an order's delivered quantity is its `completed_qty` at the end of every completion step (a part is delivered in the
cycle it completes), so no `Order` attribute is added; `resolve` takes `Order.complete_cycle`'s place."""

from __future__ import annotations

from typing import Any, TypeVar

from .config import PARTIAL_DELIVERY_RULES, Configuration
from .order import (
    ConsumerRequestPartial,
    Order,
    OrderEvent,
    OrderStillProcessing,
    ReplenishmentRequestPartial,
    Score,
)

BY_PART = "by_part"
S = TypeVar("S")


def apply(system: S, config: Configuration) -> S:
    """Give a freshly built system its world's partial-delivery rule (a no-op when the world sets none). Every caller
    that builds a system for a world that may set the rule calls this right after `build_system`."""
    rule = config.partial_delivery
    if rule is not None:
        if rule not in PARTIAL_DELIVERY_RULES:
            raise ValueError(f"partial delivery must be one of {PARTIAL_DELIVERY_RULES}, got {rule!r}")
        system.partial_delivery = rule  # type: ignore[attr-defined]
    return system


def check_applied(system: Any) -> None:
    """Ruling 2: a system whose configuration sets the rule plays it, or does not play at all. Without this a caller
    that forgot `apply` would play all-or-nothing on a world that sets partial delivery, silently."""
    configured = system.partial_delivery_configured
    if configured != system.partial_delivery:
        raise RuntimeError(f"the world sets partial_delivery={configured!r} but this system plays "
                           f"{system.partial_delivery!r}: call domain.partial_delivery.apply(system, config) after "
                           "build_system")


def resolve(order: Order) -> tuple[Score | float, OrderEvent]:
    """`Order.complete_cycle` under `by_part`: the same `cycle_counter` step and the same events and scores for an
    order delivered in full or not at all; an order with some units delivered resolves partial when nothing is left to
    bid or reserved, or at its TTL, scoring the undelivered share of the rejection score it would get today."""
    order._must_be_funded()
    if order.completed_qty == order.quantity or order.completed_qty == 0:
        return order.complete_cycle()
    reserved_pending = order.accepted_qty - order.completed_qty - order.failed_qty
    if reserved_pending == 0 and order.unresolved_quantity() == 0:
        return _partial(order, 3)
    if order.cycle_counter == order.ttl:
        return _partial(order, 5)
    order.cycle_counter += 1
    return 1, OrderStillProcessing()


def _partial(order: Order, reject_score: int) -> tuple[float, OrderEvent]:
    """A partly delivered order (design D1.7): it counts its delivered share as completed (score 0) and the rest as
    rejected; the tokens of quantity never accepted go back as a rejected order's do."""
    share = (order.quantity - order.completed_qty) / order.quantity
    if order.consumer_request is not None:
        return reject_score * share, ConsumerRequestPartial(order.available_tokens(), order.consumer_request,
                                                            order.completed_qty)
    if order.replenishment_request is not None:
        return reject_score * share, ReplenishmentRequestPartial(order.replenishment_request, order.completed_qty)
    raise RuntimeError(f"investment order {order.id} delivered in part: investment orders are one unit")
