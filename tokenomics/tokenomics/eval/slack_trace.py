"""Slack observer (add-capacity-slack-read design D3) and the slack bounds (D4, task 1.2; their
section at the end of this module).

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
from dataclasses import dataclass, field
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


# --- slack bounds (design D4, task 1.2) ---
#
# One linear program per bound over a recorded trace (notes/1.2.md for the settled details):
# - variables: z[m, x, t] extra units of product x made by producer m in played cycle t (m declares
#   x, not in outage at t, every type x's sheet needs offered > 0); a[b, t] extra consumer units of
#   bucket b (lost units of one product placed in one cycle) made in t, t in b's window
#   placement .. placement + ttl; w[k, i, t] extra units of input i delivered to assembler k at the
#   end of t (F_B..F_D only), usable from t + 1; g[k, i, t] = extra use of i at k up to t
#   (inclusive) minus extra deliveries to k before t, the counterfactual stock's shortfall, bounded
#   above by the recorded stock right after `produce` of t (so the counterfactual stock is never
#   negative at any producer, product and later cycle: nothing that actually ran loses its inputs);
# - capacity: per producer, type and cycle, sum_x need_x[type] z <= the bound's offer;
# - balance: per product and cycle, consumer use + deliveries <= extra made (any declarer serves a
#   consumer order, any declarer makes an input, any assembler receives it);
# - demand: per bucket, sum_t a <= its lost units; objective max sum a.
F_A, F_B, F_C, F_D = "F_A", "F_B", "F_C", "F_D"
BOUNDS = (F_A, F_B, F_C, F_D)  # the fixed chain order (design D4); changing it moves units B/C/D
CLASSES = ("A", "B", "C", "D", "E")
OFFER = {F_A: "free", F_B: "free", F_C: "free+held", F_D: "max-worked"}
EXTRA_INPUTS = {F_A: False, F_B: True, F_C: True, F_D: True}
NEST_TOL = 1e-6  # nesting tolerance, relative to max(1, lost units); HiGHS feasibility is 1e-7
OPTIMAL, UNSOLVED = "optimal", "unsolved"
# HiGHS interior point with its default crossover (a basic optimal solution). The default choice
# (dual simplex here) grows ~T^3 with the horizon on these programs (notes/1.2.md: 109 s against
# 6.5 s at 42 producers x 48 cycles); the optimum is the same.
SOLVER = "highs-ipm"


@dataclass(frozen=True)
class LostBucket:
    """Lost consumer units of one product placed in one cycle; orders in a bucket are
    interchangeable once divisible (design D4 risks), and share the window first..last."""

    product: int
    placement: int
    first: int
    last: int
    lost: int


@dataclass
class BoundResult:
    name: str
    value: float | None  # None when the program did not reach an optimum
    status: str  # OPTIMAL | UNSOLVED
    message: str
    variables: int
    rows: int
    nonzeros: int
    seconds: float


@dataclass
class SlackResult:
    lost: int
    bounds: dict[str, BoundResult]
    classes: dict[str, float] | None  # None when a bound is unsolved or the chain does not nest
    problems: list[str] = field(default_factory=list)


def lost_buckets(trace: Mapping[str, Any]) -> list[LostBucket]:
    """`lost` rows summed by (product, placement cycle); window placement .. placement + ttl (D3),
    whatever cycle the order resolved in, clipped to the played cycles."""
    li = {k: i for i, k in enumerate(LOST_COLUMNS)}
    played = played_cycles(trace)
    last_played = played[-1] if played else 0
    sums: dict[tuple[int, int], int] = {}
    for r in trace["lost"]:
        k = (int(r[li["product"]]), int(r[li["placement_cycle"]]))
        sums[k] = sums.get(k, 0) + int(r[li["lost_units"]])
    ttl = int(trace["ttl"])
    return [LostBucket(x, p, p, min(p + ttl, last_played), n)
            for (x, p), n in sorted(sums.items()) if n > 0]


def played_cycles(trace: Mapping[str, Any]) -> list[int]:
    ci = CAPACITY_COLUMNS.index("cycle")
    return sorted({int(r[ci]) for r in trace["capacity"]})


@dataclass
class _SlackLp:
    n: int
    cost: list[float]
    bounds: list[tuple[float | None, float | None]]
    ub: list[tuple[int, int, float]]
    ub_rhs: list[float]
    eq: list[tuple[int, int, float]]
    n_eq: int


def _offer(trace: Mapping[str, Any], name: str) -> tuple[dict[tuple[str, str, int], int],
                                                         set[tuple[str, int]]]:
    """Capacity the bound offers per (producer, type, cycle), and the producer-cycles in outage."""
    c = {k: i for i, k in enumerate(CAPACITY_COLUMNS)}
    offer: dict[tuple[str, str, int], int] = {}
    out: set[tuple[str, int]] = set()
    for r in trace["capacity"]:
        worked = sum(int(r[c[f"worked_{k}"]]) for k in WORK_KINDS)
        v = {F_A: int(r[c["free"]]), F_B: int(r[c["free"]]),
             F_C: int(r[c["free"]]) + int(r[c["held"]]),
             F_D: int(r[c["max"]]) - worked}[name]
        offer[(str(r[c["producer"]]), str(r[c["type"]]), int(r[c["cycle"]]))] = max(0, v)
        if r[c["outage"]]:
            out.add((str(r[c["producer"]]), int(r[c["cycle"]])))
    return offer, out


def _program(trace: Mapping[str, Any], name: str) -> _SlackLp:
    played = played_cycles(trace)
    last = played[-1]
    buckets = lost_buckets(trace)
    offer, outage = _offer(trace, name)
    extra_inputs = EXTRA_INPUTS[name]
    # declared sheets: (producer, product) -> (need per type, inputs per unit)
    sheets: dict[tuple[str, int], tuple[dict[str, int], dict[int, int]]] = {}
    for pid, v in trace["producers"].items():
        declared = {int(x) for x in v["produces"]}
        for x, need, inputs in v["sheets"]:
            if int(x) in declared:
                sheets[(str(pid), int(x))] = ({str(t): int(n) for t, n in need.items()},
                                              {int(i): int(n) for i, n in inputs})
    # where a product is wanted: consumer windows, and (F_B..F_D) as an input before the last cycle
    wanted: dict[int, set[int]] = {}
    for b in buckets:
        wanted.setdefault(b.product, set()).update(range(b.first, b.last + 1))
    if extra_inputs:  # the inputs closure of the lost products, made before the last cycle
        early = {t for t in played if t < last}
        inputs_of: dict[int, set[int]] = {}
        for (_, y), (_, inputs) in sheets.items():
            inputs_of.setdefault(y, set()).update(inputs)
        seen: set[int] = set()
        todo = [i for x in wanted for i in inputs_of.get(x, ())]
        while todo:
            i = todo.pop()
            if i in seen:
                continue
            seen.add(i)
            wanted.setdefault(i, set()).update(early)
            todo += inputs_of.get(i, ())
    stock_i = {k: i for i, k in enumerate(STOCK_COLUMNS)}
    stock = {(str(r[stock_i["producer"]]), int(r[stock_i["product"]]), int(r[stock_i["cycle"]])):
             int(r[stock_i["units"]]) for r in trace["stock"]}

    lp = _SlackLp(0, [], [], [], [], [], 0)

    def col(cost: float, lo: float | None, hi: float | None) -> int:
        lp.cost.append(cost)
        lp.bounds.append((lo, hi))
        lp.n += 1
        return lp.n - 1

    def ub_row(rhs: float) -> int:
        lp.ub_rhs.append(rhs)
        return len(lp.ub_rhs) - 1

    z: dict[tuple[str, int, int], int] = {}
    for (m, x), (need, _) in sorted(sheets.items()):
        for t in sorted(wanted.get(x, ())):
            if (m, t) in outage or any(n > 0 and offer.get((m, ty, t), 0) <= 0
                                       for ty, n in need.items()):
                continue
            z[(m, x, t)] = col(0.0, 0.0, None)
    cap_rows: dict[tuple[str, str, int], int] = {}
    for (m, x, t), j in z.items():
        for ty, n in sheets[(m, x)][0].items():
            if n > 0:
                key = (m, ty, t)
                if key not in cap_rows:
                    cap_rows[key] = ub_row(float(offer[key]))
                lp.ub.append((cap_rows[key], j, float(n)))
    bal: dict[tuple[int, int], int] = {}

    def balance(x: int, t: int) -> int:
        if (x, t) not in bal:
            bal[(x, t)] = ub_row(0.0)
        return bal[(x, t)]

    for (m, x, t), j in z.items():
        lp.ub.append((balance(x, t), j, -1.0))
    made = {(x, t) for (_, x, t) in z}
    for b in buckets:
        cols = [col(-1.0, 0.0, None) for t in range(b.first, b.last + 1) if (b.product, t) in made]
        ts = [t for t in range(b.first, b.last + 1) if (b.product, t) in made]
        if not cols:
            continue
        d = ub_row(float(b.lost))
        for j, t in zip(cols, ts):
            lp.ub.append((d, j, 1.0))
            lp.ub.append((balance(b.product, t), j, 1.0))
    # counterfactual stock per (assembler, input): g[t] = g[t-1] + use[t] - w[t-1] <= stock(t)
    uses: dict[tuple[str, int], dict[int, list[tuple[int, float]]]] = {}
    for (m, y, t), j in z.items():
        for i, n in sheets[(m, y)][1].items():
            uses.setdefault((m, i), {}).setdefault(t, []).append((j, float(n)))
    for (k, i), by_t in sorted(uses.items()):
        made_at = [t for t in played if (i, t) in made] if extra_inputs else []
        first = min([*by_t, *made_at])  # before it the shortfall is 0
        prev_g: int | None = None
        prev_w: int | None = None
        for t in (c for c in played if c >= first):
            g = col(0.0, None, float(stock.get((k, i, t), 0)))
            e = lp.n_eq
            lp.n_eq += 1
            lp.eq.append((e, g, 1.0))
            if prev_g is not None:
                lp.eq.append((e, prev_g, -1.0))
            for j, n in by_t.get(t, ()):
                lp.eq.append((e, j, -n))
            if prev_w is not None:
                lp.eq.append((e, prev_w, 1.0))
            prev_g = g
            prev_w = None
            if extra_inputs and t < last and (i, t) in made and any(s > t for s in by_t):
                prev_w = col(0.0, 0.0, None)
                lp.ub.append((balance(i, t), prev_w, 1.0))
    return lp


def lp_size(trace: Mapping[str, Any], name: str) -> tuple[int, int, int]:
    """(variables, rows, nonzeros) of one bound's program."""
    if not lost_buckets(trace):
        return 0, 0, 0
    lp = _program(trace, name)
    return lp.n, len(lp.ub_rhs) + lp.n_eq, len(lp.ub) + len(lp.eq)


def solve_bound(trace: Mapping[str, Any], name: str) -> BoundResult:
    """One slack bound, solved to optimality by HiGHS (`SOLVER`, the `lp` extra); an unsolved
    program is reported with value None and its solver message, never raised (D8: run invalid)."""
    import time

    if not lost_buckets(trace):
        return BoundResult(name, 0.0, OPTIMAL, "no lost units", 0, 0, 0, 0.0)
    try:
        from scipy.optimize import linprog
        from scipy.sparse import coo_matrix
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError("slack bounds need scipy: pip install -e .[lp]") from exc
    t0 = time.perf_counter()
    lp = _program(trace, name)
    size = (lp.n, len(lp.ub_rhs) + lp.n_eq, len(lp.ub) + len(lp.eq))
    if lp.n == 0 or not any(c < 0 for c in lp.cost):
        return BoundResult(name, 0.0, OPTIMAL, "nothing makeable", *size,
                           time.perf_counter() - t0)

    def mat(trip: list[tuple[int, int, float]], rows: int) -> Any:
        rr, cc, vv = zip(*trip)
        return coo_matrix((vv, (rr, cc)), shape=(rows, lp.n)).tocsr()

    res = linprog(lp.cost, A_ub=mat(lp.ub, len(lp.ub_rhs)), b_ub=lp.ub_rhs,
                  A_eq=mat(lp.eq, lp.n_eq) if lp.n_eq else None,
                  b_eq=[0.0] * lp.n_eq if lp.n_eq else None, bounds=lp.bounds, method=SOLVER)
    secs = time.perf_counter() - t0
    if res.status != 0:
        return BoundResult(name, None, UNSOLVED, f"HiGHS status {res.status}: {res.message}",
                           *size, secs)
    return BoundResult(name, -float(res.fun), OPTIMAL, str(res.message), *size, secs)


def nesting_problems(values: Mapping[str, float | None], lost: float,
                     tol: float = NEST_TOL) -> list[str]:
    """F_A <= F_B <= F_C <= F_D <= lost, each within tol * max(1, lost); 0 <= F_A likewise."""
    eps = tol * max(1.0, float(lost))
    chain = [("0", 0.0)] + [(n, values[n]) for n in BOUNDS] + [("lost", float(lost))]
    out = []
    for (a, va), (b, vb) in zip(chain, chain[1:]):
        if va is None or vb is None:
            continue
        if vb < va - eps:
            out.append(f"slack chain does not nest: {b} {vb} < {a} {va} (tolerance {eps})")
    return out


def slack_classes(values: Mapping[str, float], lost: float) -> dict[str, float]:
    """A = F_A, B = F_B - F_A, C = F_C - F_B, D = F_D - F_C, E = lost - F_D, on the chain made
    monotone (running max, capped at lost) so the classes are >= 0 and sum to lost exactly; on a
    nesting chain this moves no value by more than the tolerance."""
    prev, out = 0.0, {}
    for n, cls in zip(BOUNDS, CLASSES):
        v = min(float(lost), max(prev, float(values[n])))
        out[cls] = v - prev
        prev = v
    out["E"] = float(lost) - prev
    return out


def slack_bounds(trace: Mapping[str, Any], tol: float = NEST_TOL) -> SlackResult:
    """The four bounds, the nesting check and the five classes of one episode's trace (D4)."""
    lost = lost_units(trace)
    bounds = {n: solve_bound(trace, n) for n in BOUNDS}
    problems = [f"{n} unsolved: {b.message}" for n, b in bounds.items() if b.status != OPTIMAL]
    values = {n: b.value for n, b in bounds.items()}
    problems += nesting_problems(values, lost, tol)
    classes = None if problems else slack_classes(
        {n: float(v) for n, v in values.items() if v is not None}, lost)
    return SlackResult(lost, bounds, classes, problems)
