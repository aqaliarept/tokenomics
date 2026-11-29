"""Slack observer (add-capacity-slack-read design D3); the slack bounds (D4, task 1.2) follow in
this module.

Question it serves: on a played episode, how was each producer's installed capacity spent, and
which consumer units were lost? Capacity is a per-cycle rate, so capacity that sat free while
orders for its products were lost is slack some decision could have used (proposal.md).

Observer (read-only, outside `domain/`; the `eval/split_need.py` wrapper pattern, not its
arithmetic, which assumes the plain auction): each producer's `produce` is wrapped on the
instance and `System.complete_cycle` is wrapped, re-attached after every `reset` (a reset builds
a new `System`). Nothing is written back and nothing is drawn. It works on every production path
of `ProducingAgent.produce`: the plain auction, an acceptance rule (ADR-0061) and producer turns
(`_produce_scheduled`, ADR-0062).

Per producer, capacity type and played cycle (D3):
- `cap`: `capacities` snapshotted before `produce` (degradation runs at its end; a capacity hit
  of the cycle has already applied), `max`: `max_capacities` at the same point;
- `worked_<kind>`: capacity of the bids in `ProductionResult.completed`, by the kind of the bid's
  order (consumer / input = replenishment / investment);
- `held`: capacity of `reservations` right after `produce`: claims that took capacity this cycle
  and wait for inputs. A pending claim (`pending`, ADR-0061 / ADR-0062) holds no capacity and is
  in neither; a reservation that failed (TTL, dropped) gave its capacity back and is in neither;
- `free` = `cap` - worked - `held`; `degraded` = `max` - `cap` (`degraded()`).
Per producer, product and cycle: `inventory` right after `produce`: after this cycle's
assembly consumed its inputs, before this cycle's deliveries (booked in `complete_cycle`'s order
loop after every producer has produced). Per producer: `produces` and its process sheets.
Per consumer order that resolves with units undelivered: product, placement cycle, resolution
cycle, quantity and lost units (`quantity - completed_qty`, the routing tracer's measure); its
window is placement .. placement + `ttl`.

Per producer and cycle also the replenishment deliveries booked after production
(`deliveries`), and after the last played cycle each producer's stock after its deliveries
(`end_stock`, D5's "input units still in stock when the episode ended").

Identities (D3; a miss is recorded in `problems`, which makes a run invalid, D8):
- capacity: worked + held + free = cap with free >= 0 for every producer, type and cycle
  (`capacity_problems` re-checks a saved trace). `free` is the remainder, so the sum alone cannot
  catch an under-counted `worked` or `held` (it only inflates `free`); each term is therefore
  checked against a record the observer does not compute itself:
  - worked: per producer and order kind, the summed capacity equals the capacity of the system's
    `bid_outcomes` with outcome `completed` (and the `completed` units per product and kind their
    quantities);
  - held: per type, equals the domain's own `ProducingAgent.reserved_capacity()` after `produce`;
  - accepted bids: each is in exactly one of completed / held / pending, and their capacity equals
    the system's `ProducerAuctionRecord.accepted_units`;
  - free (auction path only, where the budget only falls during the auction): no bid rejected
    `no_fit` / `displaced` fits within the row's free capacity per type;
  - no bid is both completed and held, no pending claim is held or completed, and no worked / held
    capacity is of a type the producer does not own;
  - a snapshot-timing guard only: the summed `cap` equals `ProducerAuctionRecord.capacity`, which
    the system reads at the same instant, just before `produce`.
- stock: per producer and cycle, the emitted `stock` rows (the table the bounds read) plus the
  emitted `deliveries` rows equal the inventory after the cycle's deliveries, read from the domain
  at that point; this checks every `stock` and `deliveries` row of a played cycle (`end_stock` is
  that inventory itself).
- lost units: the recorded lost units sum to the routing tracer's lost consumer units
  (`lost_units_problems`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ..domain.common import CapacityType, OrderId, ProducerId
from ..domain.producing_agent import (REJECT_DISPLACED, REJECT_NO_FIT, ProducingAgent,
                                       ProductionResult)
from ..domain.system import CycleResult, System

TRACE_FORMAT = "slack-trace-v1"
CONSUMER, INPUT, INVESTMENT = "consumer", "input", "investment"
WORK_KINDS = (CONSUMER, INPUT, INVESTMENT)
# Order.kind() -> the D3 order kinds of worked capacity
KIND_OF_ORDER = {"consumer": CONSUMER, "replenishment": INPUT, "investment": INVESTMENT}
AUCTION, POLICY, SCHEDULED = "auction", "policy", "scheduled"  # production paths

# Row layouts (lists, so a trace is JSON / npz friendly and keeps int products as ints).
CAPACITY_COLUMNS = ("cycle", "producer", "type", "cap", "max", "worked_consumer", "worked_input",
                    "worked_investment", "held", "free", "outage")
PRODUCER_CYCLE_COLUMNS = ("cycle", "producer", "path", "outage", "inventory_limit", "held_claims",
                          "pending_claims")
STOCK_COLUMNS = ("cycle", "producer", "product", "units")  # zero stock omitted
COMPLETED_COLUMNS = ("cycle", "producer", "product", "kind", "units")  # units completed per kind
LOST_COLUMNS = ("order", "product", "placement_cycle", "resolved_cycle", "quantity", "lost_units")
DEMAND_COLUMNS = ("placement_cycle", "product", "units")  # consumer units placed
DELIVERED_COLUMNS = ("cycle", "units")  # consumer units completed per played cycle
DELIVERIES_COLUMNS = ("cycle", "producer", "product", "units")  # replenishment units received
END_STOCK_COLUMNS = ("producer", "product", "units")  # after the last cycle's deliveries

KindOf = Callable[[OrderId], str]
CycleOf = Callable[[], int]


def production_path(p: ProducingAgent) -> str:
    """Which branch `produce` will take (read before the call)."""
    if p.turn is not None:
        return SCHEDULED
    return POLICY if p.acceptance is not None else AUCTION


def _sheets(p: ProducingAgent) -> list[list[Any]]:
    return [[int(x), {str(t): int(c) for t, c in sorted(ps.require.items())},
             [[int(i), int(n)] for i, n in sorted(ps.inputs.items())]]
            for x, ps in sorted(p.sheets.items())]


class SlackObserver:
    """Read-only slack observer of one episode (module docstring). `attach(env)` before the
    episode (after the routing tracer or before it: both wrappers only read); `trace()` and
    `problems` after it."""

    def __init__(self) -> None:
        self._reset_trace(ttl=0)

    def _reset_trace(self, ttl: int) -> None:
        self.ttl = ttl
        self.producers: dict[ProducerId, dict[str, Any]] = {}
        self.capacity: list[list[Any]] = []
        self.producer_cycles: list[list[Any]] = []
        self.stock: list[list[Any]] = []
        self.completed: list[list[Any]] = []
        self.lost: list[list[Any]] = []
        self.demand: list[list[Any]] = []
        self.delivered: list[list[Any]] = []
        self.deliveries: list[list[Any]] = []
        self.end_stock: list[list[Any]] = []
        self.problems: list[str] = []
        self.cycles = 0
        # this cycle's per-producer sums, compared with the system's records in `_after_cycle`
        self._cycle: dict[ProducerId, dict[str, Any]] = {}

    # --- wiring ---
    def attach(self, env: Any) -> None:
        """Wrap `env.reset` so every new `System` is observed (counts restart per reset)."""
        original_reset = env.reset

        def reset(*args: Any, **kwargs: Any) -> Any:
            out = original_reset(*args, **kwargs)
            self.attach_system(env.system)
            return out

        env.reset = reset

    def attach_system(self, system: System) -> None:
        """Observe a bare `System` from its current cycle on. Resets the trace."""
        self._reset_trace(ttl=int(system.order_ttl))

        def kind_of(oid: OrderId) -> str:
            return KIND_OF_ORDER[system.orders[oid].kind()]

        def cycle_of() -> int:
            return int(system.cycle_counter)

        for pid, p in system.producing_agents.items():
            self.watch_producer(pid, p, kind_of, cycle_of)
        original: Callable[[], CycleResult] = system.complete_cycle

        def complete_cycle() -> CycleResult:
            cycle = int(system.cycle_counter)
            self._cycle = {}
            live = {oid: (int(o.product), o.placement_cycle, int(o.quantity))
                    for oid, o in system.orders.items() if o.kind() == "consumer"}
            inbound = {oid: (o.replenishment_request.producer_id, int(o.replenishment_request.product),
                             int(o.replenishment_request.quantity))
                       for oid, o in system.orders.items() if o.replenishment_request is not None}
            result = original()
            self._after_cycle(cycle, live, result)
            self._after_deliveries(cycle, inbound, result, system)
            return result

        system.complete_cycle = complete_cycle  # type: ignore[method-assign]

    def watch_producer(self, pid: ProducerId, p: ProducingAgent, kind_of: KindOf,
                       cycle_of: CycleOf) -> None:
        """Wrap one producer's `produce` on the instance (usable on a bare producer in tests)."""
        self.producers[pid] = {"produces": sorted(int(x) for x in p.produces), "sheets": _sheets(p)}
        original: Callable[..., ProductionResult] = p.produce

        def produce(outage: bool = False) -> ProductionResult:
            cycle = cycle_of()
            caps = dict(p.capacities)
            maxes = dict(p.max_capacities)
            path = production_path(p)
            res = original(outage=outage)
            self._after_produce(cycle, pid, p, caps, maxes, path, bool(outage), res, kind_of)
            return res

        p.produce = produce  # type: ignore[method-assign]

    # --- recording ---
    def _after_produce(self, cycle: int, pid: ProducerId, p: ProducingAgent,
                       caps: Mapping[CapacityType, int], maxes: Mapping[CapacityType, int],
                       path: str, outage: bool, res: ProductionResult, kind_of: KindOf) -> None:
        held_bids = [r.bid for r in p.reservations]
        held_ids = {id(b) for b in held_bids}
        done_ids = {id(b) for b in res.completed}
        pend_ids = {id(r.bid) for r in p.pending}
        where = f"cycle {cycle} producer {pid}"
        if held_ids & done_ids:
            self.problems.append(f"{where}: a bid is both completed and held")
        if pend_ids & (held_ids | done_ids):
            self.problems.append(f"{where}: a pending claim is held or completed")
        for b in res.accepted:  # every accepted bid ran, holds capacity, or waits pending
            if (id(b) in done_ids) + (id(b) in held_ids) + (id(b) in pend_ids) != 1:
                self.problems.append(f"{where}: accepted bid {b.order_id} is not in exactly one of "
                                     f"completed / held / pending")
        worked = {k: {t: 0 for t in caps} for k in WORK_KINDS}
        units: dict[tuple[int, str], int] = {}
        for b in res.completed:
            kind = kind_of(b.order_id)
            for t, c in b.capacities.items():
                if t not in caps:
                    self.problems.append(f"{where}: worked capacity of unowned type {t}")
                    continue
                worked[kind][t] += int(c)
            k = (int(b.product), kind)
            units[k] = units.get(k, 0) + int(b.quantity)
        held = {t: 0 for t in caps}
        for b in held_bids:
            for t, c in b.capacities.items():
                if t not in caps:
                    self.problems.append(f"{where}: held capacity of unowned type {t}")
                    continue
                held[t] += int(c)
        reserved = p.reserved_capacity()  # the domain's own sum over `reservations`
        if any(held.get(t, 0) != int(c) for t, c in reserved.items()) or \
                any(held[t] != int(reserved.get(t, 0)) for t in held):
            self.problems.append(f"{where}: held {held} != reserved capacity {reserved}")
        free: dict[CapacityType, int] = {}
        for t in sorted(caps):
            w = [worked[k][t] for k in WORK_KINDS]
            free[t] = int(caps[t]) - sum(w) - held[t]
            if free[t] < 0:
                self.problems.append(f"{where} type {t}: worked {sum(w)} + held {held[t]} > cap "
                                     f"{caps[t]}")
            self.capacity.append([cycle, pid, str(t), int(caps[t]), int(maxes.get(t, 0)), *w,
                                  held[t], free[t], outage])
        if path == AUCTION and not outage:  # the budget only falls during the plain auction
            for b, why in zip(res.rejected, res.rejection_reasons):
                if why in (REJECT_NO_FIT, REJECT_DISPLACED) and all(
                        free.get(t, 0) >= c for t, c in b.capacities.items()):
                    self.problems.append(f"{where}: bid {b.order_id} rejected {why} fits the free "
                                         f"capacity {free}")
        self._cycle[pid] = {
            "cap": sum(int(c) for c in caps.values()),
            "worked": {k: sum(worked[k].values()) for k in WORK_KINDS},
            "units": dict(units),
            "accepted": sum(int(b.total_capacity()) for b in res.accepted),
            "stock_rows": len(self.stock),  # where this producer-cycle's emitted stock rows start
        }
        self.producer_cycles.append([cycle, pid, path, outage, int(p.inventory_limit),
                                     len(held_bids), len(pend_ids)])
        for x, n in sorted(p.inventory.items()):
            if n:
                self.stock.append([cycle, pid, int(x), int(n)])
        self._cycle[pid]["stock_end"] = len(self.stock)
        for (x, kind), n in sorted(units.items()):
            self.completed.append([cycle, pid, x, kind, n])

    def _after_cycle(self, cycle: int, live: Mapping[OrderId, tuple[int, int | None, int]],
                     result: CycleResult) -> None:
        self.cycles += 1
        placed: dict[int, int] = {}
        for product, placement, qty in live.values():
            if placement == cycle:
                placed[product] = placed.get(product, 0) + qty
        for x, n in sorted(placed.items()):
            self.demand.append([cycle, x, n])
        self.delivered.append([cycle, int(result.consumer_completed_units)])
        # worked / completed units against the system's completed bid outcomes
        cap_units: dict[ProducerId, dict[str, int]] = {}
        qty: dict[ProducerId, dict[tuple[int, str], int]] = {}
        for o in result.bid_outcomes:
            if o.outcome != "completed":
                continue
            kind = KIND_OF_ORDER[o.order_kind]
            c = cap_units.setdefault(o.producer_id, {})
            c[kind] = c.get(kind, 0) + int(o.capacity_units)
            q = qty.setdefault(o.producer_id, {})
            q[(int(o.product), kind)] = q.get((int(o.product), kind), 0) + int(o.quantity)
        for pid, mine in self._cycle.items():
            where = f"cycle {cycle} producer {pid}"
            sys_cap = cap_units.get(pid, {})
            if any(mine["worked"][k] != sys_cap.get(k, 0) for k in WORK_KINDS):
                self.problems.append(f"{where}: worked {mine['worked']} != completed bid outcomes "
                                     f"{sys_cap}")
            if mine["units"] != qty.get(pid, {}):
                self.problems.append(f"{where}: completed units {mine['units']} != bid outcomes "
                                     f"{qty.get(pid, {})}")
        if set(cap_units) - set(self._cycle):
            self.problems.append(f"cycle {cycle}: completed bids of unobserved producers")
        for a in result.producer_auctions:
            mine = self._cycle.get(a.producer_id)
            if mine is None:
                self.problems.append(f"cycle {cycle} producer {a.producer_id}: not observed")
                continue
            if mine["cap"] != int(a.capacity):  # a snapshot-timing guard (module docstring)
                self.problems.append(f"cycle {cycle} producer {a.producer_id}: cap {mine['cap']} "
                                     f"!= auction record {a.capacity}")
            if mine["accepted"] != int(a.accepted_units):
                self.problems.append(f"cycle {cycle} producer {a.producer_id}: accepted capacity "
                                     f"{mine['accepted']} != auction record {a.accepted_units}")
        for r in result.order_resolutions:
            if r.order_kind != "consumer" or r.completed:
                continue
            product, placement, qty = live[r.order_id]
            if placement is None:
                self.problems.append(f"consumer order {r.order_id} has no placement cycle")
                continue
            self.lost.append([str(r.order_id), product, int(placement), cycle, qty,
                              int(r.quantity) - int(r.completed_qty)])

    def _after_deliveries(self, cycle: int, inbound: Mapping[OrderId, tuple[ProducerId, int, int]],
                          result: CycleResult, system: System) -> None:
        """Replenishment units received this cycle (booked after every `produce`), checked on the
        emitted rows: this cycle's `stock` rows + `deliveries` rows = inventory now (`start_cycle`
        touches no inventory)."""
        got: dict[ProducerId, dict[int, int]] = {}
        for r in result.order_resolutions:
            if r.order_kind == "replenishment" and r.completed:
                pid, x, n = inbound[r.order_id]
                got.setdefault(pid, {})[x] = got.setdefault(pid, {}).get(x, 0) + n
        start = len(self.deliveries)
        for pid in sorted(got):
            for x, n in sorted(got[pid].items()):
                self.deliveries.append([cycle, pid, x, n])
        emitted_in: dict[ProducerId, dict[int, int]] = {}  # the emitted rows, read back
        for r in self.deliveries[start:]:
            d = emitted_in.setdefault(r[1], {})
            d[int(r[2])] = d.get(int(r[2]), 0) + int(r[3])
        self.end_stock = []
        for pid, p in system.producing_agents.items():
            now = {int(x): int(n) for x, n in p.inventory.items() if n}
            for x, n in sorted(now.items()):
                self.end_stock.append([pid, x, n])
            mine = self._cycle.get(pid)
            if mine is None:
                continue
            # the emitted `stock` rows themselves (the table the bounds read), not a second copy
            rows = self.stock[mine["stock_rows"]:mine["stock_end"]]
            if any(r[0] != cycle or r[1] != pid for r in rows):
                self.problems.append(f"cycle {cycle} producer {pid}: stock rows out of place")
            emitted = {int(r[2]): int(r[3]) for r in rows}
            want = dict(emitted)
            for x, n in emitted_in.get(pid, {}).items():
                want[x] = want.get(x, 0) + n
            if {x: n for x, n in want.items() if n} != now:
                self.problems.append(f"cycle {cycle} producer {pid}: stock {emitted} + "
                                     f"deliveries {emitted_in.get(pid, {})} != inventory {now}")

    # --- results ---
    def trace(self) -> dict[str, Any]:
        """The episode's trace (the schema 1.2's bounds read; notes/1.1.md)."""
        return {
            "format": TRACE_FORMAT, "ttl": self.ttl, "cycles": self.cycles,
            "producers": {pid: dict(v) for pid, v in self.producers.items()},
            "capacity_columns": list(CAPACITY_COLUMNS), "capacity": [list(r) for r in self.capacity],
            "producer_cycle_columns": list(PRODUCER_CYCLE_COLUMNS),
            "producer_cycles": [list(r) for r in self.producer_cycles],
            "stock_columns": list(STOCK_COLUMNS), "stock": [list(r) for r in self.stock],
            "completed_columns": list(COMPLETED_COLUMNS),
            "completed": [list(r) for r in self.completed],
            "lost_columns": list(LOST_COLUMNS), "lost": [list(r) for r in self.lost],
            "demand_columns": list(DEMAND_COLUMNS), "demand": [list(r) for r in self.demand],
            "delivered_columns": list(DELIVERED_COLUMNS),
            "delivered": [list(r) for r in self.delivered],
            "deliveries_columns": list(DELIVERIES_COLUMNS),
            "deliveries": [list(r) for r in self.deliveries],
            "end_stock_columns": list(END_STOCK_COLUMNS),
            "end_stock": [list(r) for r in self.end_stock],
            "problems": list(self.problems),
        }

    def lost_units(self) -> int:
        return lost_units(self.trace())


# --- identities over a trace (also usable on a saved trace) ---


def lost_units(trace: Mapping[str, Any]) -> int:
    i = LOST_COLUMNS.index("lost_units")
    return sum(int(r[i]) for r in trace["lost"])


def degraded(row: Sequence[Any]) -> int:
    """`max` - `cap` of one capacity row."""
    return int(row[CAPACITY_COLUMNS.index("max")]) - int(row[CAPACITY_COLUMNS.index("cap")])


def capacity_problems(trace: Mapping[str, Any]) -> list[str]:
    """D3's capacity identity on every row: worked + held + free = cap, every term >= 0."""
    c = {k: i for i, k in enumerate(CAPACITY_COLUMNS)}
    out = []
    for r in trace["capacity"]:
        worked = [int(r[c[f"worked_{k}"]]) for k in WORK_KINDS]
        terms = [*worked, int(r[c["held"]]), int(r[c["free"]])]
        if sum(terms) != int(r[c["cap"]]) or min(terms) < 0:
            out.append(f"cycle {r[c['cycle']]} producer {r[c['producer']]} type {r[c['type']]}: "
                       f"worked {sum(worked)} + held {r[c['held']]} + free {r[c['free']]} vs cap "
                       f"{r[c['cap']]}")
    return out


def traced_lost_consumer_units(cells: Mapping[str, Any], prefix: str = "") -> float:
    """The routing tracer's lost consumer units: `RoutingTracer.summary()` (prefix "") or a row's
    trace cells (prefix `routing_audit.TRACE_PREFIX`), summed over every loss reason."""
    from .routing_trace import LOSS_REASONS

    return sum(float(cells[f"{prefix}lost_units_consumer_{r}"]) for r in LOSS_REASONS)


def lost_units_problems(trace: Mapping[str, Any], traced: float) -> list[str]:
    """D3's lost-units identity: the trace's lost units equal the routing tracer's."""
    mine = lost_units(trace)
    return [] if float(mine) == float(traced) else [
        f"lost consumer units: slack trace {mine} != routing tracer {traced}"]


def identity_problems(trace: Mapping[str, Any], traced: float) -> list[str]:
    """Both D3 identities plus what recording flagged; empty = the trace is valid."""
    return list(trace["problems"]) + capacity_problems(trace) + lost_units_problems(trace, traced)
