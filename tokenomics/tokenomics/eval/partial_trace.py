"""Order counts beside delivered units under partial delivery (ADR-0069; add-partial-delivery design D3, task 1.2).

A read-only observer of one episode, attached like `routing_trace.RoutingTracer` (a wrapper of the env's reset and the
system's `complete_cycle`). The routing tracer itself is hashed whole by pre-registrations v32 and v33, which have data,
so these counts live here and the tracer is left as it was: under the rule its `wasted_*` columns count the delivered
parts of partly delivered orders (they were wasted only under all-or-nothing), and `pd_wasted_units_*` below is the
measure D3 means, zero under the rule by construction.

Per order class (`consumer`, `input` = replenishment): orders in play (consumer orders first played; funded input
orders seen at an auction), resolved delivered in full, resolved partly delivered, the units of those parts, and the
completed units of orders that resolved with nothing counted (all-or-nothing's waste)."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ..domain.common import OrderId
from ..domain.system import CycleResult, System

if TYPE_CHECKING:
    from ..env.aec_env import TokenomicsAECEnv

PREFIX = "pd_"
CLASSES = ("consumer", "input")
FIELDS = ("orders_placed", "orders_full", "orders_partial", "partial_units", "wasted_units")


def cell_names() -> tuple[str, ...]:
    return tuple(f"{PREFIX}{f}_{c}" for c in CLASSES for f in FIELDS)


class PartialObserver:
    """`attach(env)` before the episode; `cells()` after it (CSV-ready strings)."""

    def __init__(self) -> None:
        self.rule: str | None = None
        self._placed: dict[str, set[OrderId]] = {c: set() for c in CLASSES}
        self._n: dict[str, int] = {}

    def attach(self, env: "TokenomicsAECEnv") -> None:
        original_reset = env.reset

        def reset(*args: Any, **kwargs: Any) -> Any:
            out = original_reset(*args, **kwargs)
            self.attach_system(env.system)
            return out

        env.reset = reset  # type: ignore[method-assign]

    def attach_system(self, system: System) -> None:
        self.rule = system.partial_delivery
        self._placed = {c: set() for c in CLASSES}
        self._n = {f"{f}_{c}": 0 for c in CLASSES for f in FIELDS if f != "orders_placed"}
        original: Callable[[], CycleResult] = system.complete_cycle

        def complete_cycle() -> CycleResult:
            cycle = system.cycle_counter
            for oid, o in system.orders.items():
                if o.consumer_request is not None and o.placement_cycle == cycle:
                    self._placed["consumer"].add(oid)
                elif o.replenishment_request is not None and not o.requires_funding():
                    self._placed["input"].add(oid)
            result = original()
            self._fold(result)
            return result

        system.complete_cycle = complete_cycle  # type: ignore[method-assign]

    def _fold(self, result: CycleResult) -> None:
        for r in result.order_resolutions:
            cls = {"consumer": "consumer", "replenishment": "input"}.get(r.order_kind)
            if cls is None:
                continue
            if r.completed:
                self._n[f"orders_full_{cls}"] += 1
            elif r.completed_qty > 0 and self.rule is not None:
                self._n[f"orders_partial_{cls}"] += 1
                self._n[f"partial_units_{cls}"] += r.completed_qty
            elif r.completed_qty > 0:  # all-or-nothing: made, never counted
                self._n[f"wasted_units_{cls}"] += r.completed_qty

    def summary(self) -> dict[str, int]:
        out = {f"orders_placed_{c}": len(self._placed[c]) for c in CLASSES}
        out.update(self._n)
        return {f"{PREFIX}{f}_{c}": out[f"{f}_{c}"] for c in CLASSES for f in FIELDS}

    def cells(self) -> dict[str, str]:
        return {k: str(v) for k, v in self.summary().items()}
