"""The orders placed after a warm-up (add-gate-v4 D9, ADR-0078): per episode, the consumer units ordered and delivered,
the orders placed, delivered in full and partly delivered, by the cycle each order was first played in.

A read-only observer on the episode's system: `attach(env)` wraps the env's `reset` on the instance so that, once
the system is built, its `complete_cycle` is wrapped too. Just before each `complete_cycle` it counts the consumer
orders first played in that cycle, as the env's own statistics do (`TokenomicsAECEnv._units_placed_for`, read at the
same point), and from each `CycleResult` it attributes delivered units to their order's placement cycle: under
partial delivery (ADR-0069) every delivered part (`consumer_parts`), else every completed order's quantity. The env
files that hold the statistics are pinned by frozen pre-registrations (v38 hashes `reset` and
`_accumulate_consumer_units`), so the counting lives here, in the eval layer, on the same domain data; with W = 0
its totals equal the env's whole-episode statistics (a test holds them equal)."""

from __future__ import annotations

import types
from collections.abc import Mapping
from typing import Any

PRE_BLOCK = 15  # the cycles W - 14 .. W reported beside the fill after W (D9)
# add-gate-v4 ruling 17: the orders placed in cycles 31-50, 51-75 and 76-100 (the rising flag's blocks, D11), reported
# beside the fill after W so the flag reads from the row at every size (`gate.BLOCK_COLUMNS`)
BLOCKS = ((31, 50), (51, 75), (76, 100))


class WarmupObserver:
    """Per placement cycle and consumer: units ordered and delivered; per placement cycle: orders placed, delivered in
    full and partly delivered, and the units of the partly delivered ones."""

    def __init__(self) -> None:
        self.ordered: dict[int, dict[str, int]] = {}
        self.delivered: dict[int, dict[str, int]] = {}
        self.placed: dict[int, int] = {}
        self.full: dict[int, int] = {}
        self.partial: dict[int, int] = {}
        self.partial_units: dict[int, int] = {}
        self.consumers: tuple[str, ...] = ()

    @classmethod
    def attach(cls, env: Any) -> WarmupObserver:
        obs = cls()
        orig_reset = env.reset

        def reset(*a: Any, **k: Any) -> Any:
            out = orig_reset(*a, **k)
            obs._wrap(env.system)
            return out

        env.reset = reset
        return obs

    def _wrap(self, system: Any) -> None:
        """Rebind the live system's `complete_cycle` (a bound method, so a deep copy rebinds it to the copy). A deep copy
        of an observed system stepped on its own (a search's fork, DIAGNOSTICS 22) would count into this observer or
        drive the live system's step: it is refused instead."""
        self.__init__()  # a reset starts the episode's counts again
        self.consumers = tuple(sorted(str(c) for c in system.consumers))
        orig = system.complete_cycle

        def complete_cycle(sys_: Any, *a: Any, **k: Any) -> Any:
            if sys_ is not system:
                raise RuntimeError("a deep copy of a system the warm-up observer counts was stepped (DIAGNOSTICS 22): "
                                   "the observer counts the live episode only")
            cycle = int(system.cycle_counter)
            for o in system.orders.values():
                req = o.consumer_request
                if req is not None and o.placement_cycle == cycle:
                    d = self.ordered.setdefault(cycle, {})
                    d[str(req.consumer_id)] = d.get(str(req.consumer_id), 0) + int(o.quantity)
                    self.placed[cycle] = self.placed.get(cycle, 0) + 1
            result = orig(*a, **k)
            self._fold(system, result)
            return result

        system.complete_cycle = types.MethodType(complete_cycle, system)

    def _fold(self, system: Any, result: Any) -> None:
        by_part = system.partial_delivery is not None
        if by_part:
            for part in result.consumer_parts:
                d = self.delivered.setdefault(int(part.placement_cycle), {})
                d[str(part.consumer_id)] = d.get(str(part.consumer_id), 0) + int(part.quantity)
        for out in result.consumer_outcomes:
            c = int(out.placement_cycle)
            if out.completed:
                self.full[c] = self.full.get(c, 0) + 1
                if not by_part:
                    d = self.delivered.setdefault(c, {})
                    d[str(out.consumer_id)] = d.get(str(out.consumer_id), 0) + int(out.quantity)
            elif by_part and (out.delivered or 0) > 0:
                self.partial[c] = self.partial.get(c, 0) + 1
                self.partial_units[c] = self.partial_units.get(c, 0) + int(out.delivered)

    def _sum(self, table: Mapping[int, Mapping[str, int]], lo: int, hi: int) -> dict[str, int]:
        out = {c: 0 for c in self.consumers}
        for cyc, d in table.items():
            if lo <= cyc <= hi:
                for c, v in d.items():
                    out[c] = out.get(c, 0) + v
        return out

    def cells(self, warmup: int) -> dict[str, Any]:
        """The row cells of a set with warm-up `warmup` (`gate.AFTER_COLUMNS`): after W (cycles > W), the start
        (cycles 1 to W) and the block of cycles W - 14 to W."""
        big = 1 << 30
        ordered, units = self._sum(self.ordered, warmup + 1, big), self._sum(self.delivered, warmup + 1, big)

        def count(t: Mapping[int, int], lo: int, hi: int) -> int:
            return sum(v for c, v in t.items() if lo <= c <= hi)

        lo_pre = max(1, warmup - PRE_BLOCK + 1)
        return {
            "warmup_cycles": int(warmup),
            "aw_ordered_units": sum(ordered.values()), "aw_units": sum(units.values()),
            "aw_orders_placed": count(self.placed, warmup + 1, big),
            "aw_orders_full": count(self.full, warmup + 1, big),
            "aw_orders_partial": count(self.partial, warmup + 1, big),
            "aw_partial_units": count(self.partial_units, warmup + 1, big),
            "aw_fill_rate": {c: (units.get(c, 0) / ordered[c] if ordered[c] else None) for c in sorted(ordered)},
            "start_ordered_units": sum(self._sum(self.ordered, 1, warmup).values()),
            "start_units": sum(self._sum(self.delivered, 1, warmup).values()),
            "pre_ordered_units": sum(self._sum(self.ordered, lo_pre, warmup).values()),
            "pre_units": sum(self._sum(self.delivered, lo_pre, warmup).values()),
        }

    def block_cells(self) -> dict[str, int]:
        """The units ordered and delivered of the orders placed in each block of `BLOCKS` (`gate.BLOCK_COLUMNS`;
        reported, never deciding)."""
        out: dict[str, int] = {}
        for lo, hi in BLOCKS:
            out[f"b{lo}_{hi}_ordered"] = sum(self._sum(self.ordered, lo, hi).values())
            out[f"b{lo}_{hi}_units"] = sum(self._sum(self.delivered, lo, hi).values())
        return out
