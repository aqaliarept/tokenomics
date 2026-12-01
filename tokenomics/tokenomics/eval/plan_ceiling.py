"""The hindsight plan ceiling (rebuild-learned-stack design.md D8.2, rulings 4-6; the programs' form in
openspec/changes/rebuild-learned-stack/notes/2.1.md).

One reference member's play is recorded by `PlanObserver` (the slack observer of EXP-0140 by import, plus the routed
bids, the orders, the world and its demand and shock schedules). Five linear programs then bound the consumer units
the same world-episode allows, each freeing one more kind of decision:

- `C_work`  (reported, never deciding, ruling 4): only the sub-orders the reference accepted, free in how much and
  when (from the routing cycle to the end of the order's window);
- `C_accept`: every routed sub-order, accepted or not, as above;
- `C_route`: plus the routing and split of consumer orders over every declarer;
- `C_buy`: plus input buying (buyer, supplier, quantity, cycle; making ahead included);
- `C_all`: plus investments; the capacity path a decision (degradation and capacity hits relaxed linearly).

The first four hold the reference's capacity path, investment work and inventory limits as realised and run on its
played cycles; `C_all` runs the whole horizon (ruling 6). Every program relaxes the domain (hindsight, divisible
flows, no auction, no funding, no reservations, the stock limit after deliveries, no decision timing; ruling 5), so
R <= C_work <= C_accept <= C_route <= C_buy <= C_all holds by construction and `out_of_reach` is conclusive while
`attainable` is a permission. Linear programs: scipy HiGHS through the `lp` extra, as `slack_trace`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..domain.common import OrderId, ProducerId
from ..domain.producing_agent import ProducingAgent, ProductionResult
from ..domain.system import CycleResult, System
from .slack_trace import NEST_TOL, SOLVER, SlackObserver

C_WORK, C_ACCEPT, C_ROUTE, C_BUY, C_ALL = "C_work", "C_accept", "C_route", "C_buy", "C_all"
CHAIN = (C_ACCEPT, C_ROUTE, C_BUY, C_ALL)  # the deciding chain (D8.2)
BOUNDS = (C_WORK, *CHAIN)  # every program, in nesting order
OPTIMAL, UNSOLVED = "optimal", "unsolved"
CONSUMER, INPUT, INVESTMENT = "consumer", "input", "investment"
RESTORE, UPGRADE, EXPAND = "restoration", "upgrade", "inventory_expansion"
INVEST_KINDS = (RESTORE, UPGRADE, EXPAND)


# --- the world and the play ---


@dataclass(frozen=True)
class Sheet:
    need: dict[str, int]  # capacity per type per unit
    inputs: dict[int, int]  # input units per unit


@dataclass(frozen=True)
class ProducerSpec:
    produces: frozenset[int]
    caps0: dict[str, int]
    max0: dict[str, int]
    degradation: int  # percent of max capacity per cycle
    invest: dict[str, tuple[int, int, str | None]]  # kind -> (required product, increase, capacity type or None)
    limit0: int  # 0 = no inventory limit
    stock0: dict[int, int]


@dataclass(frozen=True)
class ConsumerOrder:
    order: str
    product: int
    quantity: int
    placement: int


@dataclass
class World:
    """What the world itself is, the same whichever member plays it (D8.2): horizon, lifetime, sheets, producers, the
    consumer orders of the whole horizon, the capacity hits and outages."""

    horizon: int
    ttl: int
    sheets: dict[int, Sheet]
    producers: dict[str, ProducerSpec]
    consumer_orders: list[ConsumerOrder]
    hits: dict[tuple[str, str, int], float]  # (producer, type, cycle) -> magnitude
    outages: set[tuple[str, int]]


@dataclass(frozen=True)
class RoutedBid:
    order: str
    producer: str
    product: int
    quantity: int
    routed: int
    accepted: bool
    kind: str  # consumer / input


@dataclass
class Play:
    """What one member did on the world-episode, as the bounds hold it fixed."""

    cycles: int  # played cycles (< horizon after a death)
    delivered: float  # R: consumer units delivered
    cap: dict[tuple[str, str, int], int]  # production capacity at t (after the hit, before degradation)
    invest_work: dict[tuple[str, str, int], int]  # capacity the realised investment work used
    invest_made: dict[tuple[str, int, int], int]  # (producer, product, cycle) -> investment units made
    limit: dict[tuple[str, int], int]
    bids: list[RoutedBid]
    orders: dict[str, tuple[str, int, int, int, str | None]]  # id -> (kind, product, qty, placement, buyer)


class PlanObserver(SlackObserver):
    """The slack observer (EXP-0140, by import) plus what the ceiling needs: each producer's routed bids before
    `produce` and whether it accepted them, every order with its first cycle, and the world read at reset (its
    sheets, producers, demand schedule, capacity hits and outages, which the domain holds already drawn). Read-only."""

    def attach(self, env: Any) -> None:
        original_reset = env.reset

        def reset(*args: Any, **kwargs: Any) -> Any:
            out = original_reset(*args, **kwargs)
            self.attach_system(env.system)
            self.world = world_of(env.system, _demand_schedules(env), int(getattr(env, "horizon", 100)))
            return out

        env.reset = reset

    def attach_system(self, system: System) -> None:
        self.bids_seen: list[RoutedBid] = []
        self.orders_seen: dict[str, tuple[str, int, int, int, str | None]] = {}
        super().attach_system(system)
        inner: Callable[[], CycleResult] = system.complete_cycle

        def complete_cycle() -> CycleResult:
            cycle = int(system.cycle_counter)
            for oid, o in system.orders.items():
                key = str(oid)
                if key in self.orders_seen:
                    continue
                kind = o.kind()
                if kind == "consumer":
                    self.orders_seen[key] = (CONSUMER, int(o.product), int(o.quantity), int(o.placement_cycle), None)
                elif o.replenishment_request is not None:
                    r = o.replenishment_request
                    self.orders_seen[key] = (INPUT, int(r.product), int(r.quantity), cycle, str(r.producer_id))
                else:
                    self.orders_seen[key] = (INVESTMENT, int(o.product), int(o.quantity), cycle, None)
            return inner()

        system.complete_cycle = complete_cycle  # type: ignore[method-assign]

    def _after_deliveries(self, cycle: int, inbound: Mapping[OrderId, tuple[ProducerId, int, int]],
                          result: CycleResult, system: System) -> None:
        """Not recorded: the slack observer books deliveries from completed input orders only, which misses the parts
        `by_part` delivers (ADR-0069), and the ceiling builds its stock from its own flows, never from these rows."""

    def watch_producer(self, pid: ProducerId, p: ProducingAgent, kind_of: Callable[[OrderId], str],
                       cycle_of: Callable[[], int]) -> None:
        super().watch_producer(pid, p, kind_of, cycle_of)
        inner: Callable[..., ProductionResult] = p.produce

        def produce(outage: bool = False) -> ProductionResult:
            cycle = cycle_of()
            routed = list(p.bids)
            kinds = [kind_of(b.order_id) for b in routed]
            res = inner(outage=outage)
            acc = {id(b) for b in res.accepted}
            for b, k in zip(routed, kinds):
                if k in (CONSUMER, INPUT):
                    self.bids_seen.append(RoutedBid(str(b.order_id), str(pid), int(b.product), int(b.quantity),
                                                    int(b.routed_cycle or cycle), id(b) in acc, k))
            return res

        p.produce = produce  # type: ignore[method-assign]

    def play(self) -> Play:
        tr = self.trace()
        c = {k: i for i, k in enumerate(tr["capacity_columns"])}
        cap, work = {}, {}
        for r in tr["capacity"]:
            key = (str(r[c["producer"]]), str(r[c["type"]]), int(r[c["cycle"]]))
            cap[key] = int(r[c["cap"]])
            work[key] = int(r[c["worked_investment"]])
        made: dict[tuple[str, int, int], int] = {}
        ci = {k: i for i, k in enumerate(tr["completed_columns"])}
        for r in tr["completed"]:
            if r[ci["kind"]] == INVESTMENT:
                k = (str(r[ci["producer"]]), int(r[ci["product"]]), int(r[ci["cycle"]]))
                made[k] = made.get(k, 0) + int(r[ci["units"]])
        pc = {k: i for i, k in enumerate(tr["producer_cycle_columns"])}
        limit = {(str(r[pc["producer"]]), int(r[pc["cycle"]])): int(r[pc["inventory_limit"]])
                 for r in tr["producer_cycles"]}
        return Play(cycles=int(tr["cycles"]), delivered=float(sum(int(r[1]) for r in tr["delivered"])), cap=cap,
                    invest_work=work, invest_made=made, limit=limit, bids=list(self.bids_seen),
                    orders=dict(self.orders_seen))


def _demand_schedules(env: Any) -> Mapping[str, Sequence[tuple[int, int]]]:
    for obj in (env, getattr(env, "aec_env", None), getattr(env, "env", None)):
        s = getattr(obj, "_demand_schedules", None)
        if s is not None:
            return s
    raise ValueError("the env exposes no demand schedule (`_demand_schedules`)")


def world_of(system: System, schedules: Mapping[str, Sequence[tuple[int, int]]], horizon: int) -> World:
    """The world as the system holds it right after reset: sheets, producers, the consumer orders the schedules place
    (one per consumer and cycle: a consumer's balance is refilled by every emission, so it orders every cycle), the
    capacity hits and outages already drawn."""
    sheets: dict[int, Sheet] = {}
    producers: dict[str, ProducerSpec] = {}
    for pid, p in system.producing_agents.items():
        for x, ps in p.sheets.items():
            sheets.setdefault(int(x), Sheet({str(t): int(n) for t, n in ps.require.items()},
                                            {int(i): int(n) for i, n in ps.inputs.items()}))
        inv = {RESTORE: (int(p.restoration.require), int(p.restoration.restores), str(p.restoration.type)),
               UPGRADE: (int(p.upgrade.require), int(p.upgrade.increases), str(p.upgrade.type))}
        if p.inventory_expansion is not None:
            inv[EXPAND] = (int(p.inventory_expansion.require), int(p.inventory_expansion.increases), None)
        producers[str(pid)] = ProducerSpec(
            frozenset(int(x) for x in p.produces), {str(t): int(c) for t, c in p.capacities.items()},
            {str(t): int(c) for t, c in p.max_capacities.items()}, int(p.degradation), inv, int(p.inventory_limit),
            {int(x): int(n) for x, n in p.inventory.items() if n})
    orders = [ConsumerOrder(f"{cid}@{t}", int(s[(t - 1) % len(s)][0]), int(s[(t - 1) % len(s)][1]), t)
              for cid, s in sorted(schedules.items()) for t in range(1, horizon + 1)]
    hits = {(str(e.target.producer), str(ty), int(c)): float(e.magnitude)
            for c, es in system._hits_by_cycle.items() for e in es for ty in e.target.capacity_types}
    outages = {(str(pid), int(c)) for c, ps in system._outages_by_cycle.items() for pid in ps}
    return World(horizon, int(system.order_ttl), sheets, producers, orders, hits, outages)


# --- the programs ---


@dataclass
class _Lp:
    cost: list[float] = field(default_factory=list)
    bounds: list[tuple[float | None, float | None]] = field(default_factory=list)
    ub: list[tuple[int, int, float]] = field(default_factory=list)
    ub_rhs: list[float] = field(default_factory=list)
    eq: list[tuple[int, int, float]] = field(default_factory=list)
    eq_rhs: list[float] = field(default_factory=list)

    def col(self, cost: float = 0.0, lo: float | None = 0.0, hi: float | None = None) -> int:
        self.cost.append(cost)
        self.bounds.append((lo, hi))
        return len(self.cost) - 1

    def row_ub(self, terms: Sequence[tuple[int, float]], rhs: float) -> None:
        r = len(self.ub_rhs)
        self.ub_rhs.append(rhs)
        self.ub.extend((r, j, v) for j, v in terms)

    def row_eq(self, terms: Sequence[tuple[int, float]], rhs: float) -> None:
        r = len(self.eq_rhs)
        self.eq_rhs.append(rhs)
        self.eq.extend((r, j, v) for j, v in terms)


@dataclass
class BoundResult:
    name: str
    value: float | None
    status: str
    message: str
    variables: int
    rows: int
    seconds: float


def _makers(world: World, x: int) -> list[str]:
    need = world.sheets[x].need
    return [m for m, s in world.producers.items() if x in s.produces and all(t in s.caps0 for t in need)]


def build(world: World, play: Play, name: str) -> tuple[_Lp, list[int]]:
    """One program (notes/2.1.md §3-5); returns it and the columns of delivered consumer units (the objective)."""
    if name not in BOUNDS:
        raise ValueError(f"unknown bound {name!r}")
    lp = _Lp()
    free_cap = name == C_ALL
    horizon = world.horizon if free_cap else play.cycles
    ttl = world.ttl
    cycles = range(1, horizon + 1)
    # units made: (producer, product, cycle) -> [(col, coef)]
    made: dict[tuple[str, int, int], list[tuple[int, float]]] = {}
    deliv: dict[tuple[str, int, int], list[tuple[int, float]]] = {}  # (buyer, input, cycle made) -> cols
    consumer_cols: list[int] = []

    def can_make(m: str, x: int, t: int) -> bool:
        if t < 1 or t > horizon or (m, t) in world.outages or x not in world.producers[m].produces:
            return False
        need = world.sheets[x].need
        if any(ty not in world.producers[m].caps0 for ty in need):
            return False
        if free_cap:
            return True
        return all(play.cap.get((m, ty, t), 0) - play.invest_work.get((m, ty, t), 0) > 0 for ty in need)

    def add_made(m: str, x: int, t: int, j: int) -> None:
        made.setdefault((m, x, t), []).append((j, 1.0))

    # consumer and input work
    if name in (C_WORK, C_ACCEPT, C_ROUTE):
        per_order: dict[str, list[int]] = {}
        for b in play.bids:
            if name == C_WORK and not b.accepted:
                continue
            if name == C_ROUTE and b.kind == CONSUMER:
                continue
            kind, product, qty, placement, buyer = play.orders[b.order]
            last = min(placement + ttl, horizon)
            cols = []
            for t in range(b.routed, last + 1):
                if not can_make(b.producer, b.product, t):
                    continue
                j = lp.col(-1.0 if b.kind == CONSUMER else 0.0)
                cols.append(j)
                add_made(b.producer, b.product, t, j)
                if b.kind == CONSUMER:
                    consumer_cols.append(j)
                else:
                    deliv.setdefault((str(buyer), b.product, t), []).append((j, 1.0))
            if cols:
                lp.row_ub([(j, 1.0) for j in cols], float(b.quantity))
                per_order.setdefault(b.order, []).extend(cols)
        for oid, cols in per_order.items():
            lp.row_ub([(j, 1.0) for j in cols], float(play.orders[oid][2]))
    if name in (C_ROUTE, C_BUY, C_ALL):
        orders = ([ConsumerOrder(oid, p, q, pl) for oid, (k, p, q, pl, _) in sorted(play.orders.items())
                   if k == CONSUMER and pl <= horizon] if not free_cap else
                  _all_consumer_orders(world, play))
        for o in orders:
            cols = []
            for m in _makers(world, o.product):
                for t in range(o.placement, min(o.placement + ttl, horizon) + 1):
                    if can_make(m, o.product, t):
                        j = lp.col(-1.0)
                        cols.append(j)
                        add_made(m, o.product, t, j)
                        consumer_cols.append(j)
            if cols:
                lp.row_ub([(j, 1.0) for j in cols], float(o.quantity))
    if name in (C_BUY, C_ALL):  # input buying: any declarer makes an input for any buyer that assembles with it
        users: dict[int, set[str]] = {}
        for m, s in world.producers.items():
            for x in s.produces:
                for i in world.sheets[x].inputs:
                    users.setdefault(i, set()).add(m)
        for i, buyers in sorted(users.items()):
            for sup in _makers(world, i):
                for k in sorted(buyers):
                    for t in range(1, horizon):  # made at t, usable from t + 1 <= horizon
                        if can_make(sup, i, t):
                            j = lp.col(0.0)
                            add_made(sup, i, t, j)
                            deliv.setdefault((k, i, t), []).append((j, 1.0))
    # investments: realised (fixed) or free (C_all)
    inv_made: dict[tuple[str, int, int], list[tuple[int, float]]] = {}
    fixed_inv: dict[tuple[str, int, int], float] = {}
    k_col: dict[tuple[str, str, int], int] = {}
    if free_cap:
        y: dict[tuple[str, str, int], int] = {}
        for m, s in sorted(world.producers.items()):
            for kind, (req, inc, ty) in s.invest.items():
                cum_y: list[tuple[int, float]] = []
                cum_make: list[tuple[int, float]] = []
                for t in range(1, horizon):
                    y[(m, kind, t)] = lp.col(0.0, 0.0, 1.0)
                    cum_y.append((y[(m, kind, t)], 1.0))
                    for sup in _makers(world, req):
                        if can_make(sup, req, t):  # in `inv_made` only (capacity and stock read both maps)
                            j = lp.col(0.0)
                            inv_made.setdefault((sup, req, t), []).append((j, 1.0))
                            cum_make.append((j, -1.0))
                    lp.row_ub(cum_y + cum_make, 0.0)  # completions so far <= investment products made so far
        for m, s in sorted(world.producers.items()):
            deg = s.degradation / 100.0
            for ty in sorted(s.caps0):
                prev_k = prev_m = None
                for t in cycles:
                    kc = lp.col(0.0, 0.0, None)
                    k_col[(m, ty, t)] = kc
                    if t == 1:
                        lp.row_eq([(kc, 1.0)], float(s.caps0[ty]))
                        mc = lp.col(0.0, float(s.max0[ty]), float(s.max0[ty]))
                    else:
                        mc = lp.col(0.0, 0.0, None)
                        # M[t] = M[t-1] + inc * y_upgrade[t-1] (upgrade type only)
                        terms = [(mc, 1.0), (prev_m, -1.0)]
                        inc_terms = []
                        r_terms = []
                        for kind, (req, inc, kty) in s.invest.items():
                            if kty == ty and kind == UPGRADE:
                                inc_terms.append((y[(m, kind, t - 1)], float(inc)))
                            if kty == ty and kind == RESTORE:
                                r_terms.append((y[(m, kind, t - 1)], float(inc)))
                        lp.row_eq(terms + [(j, -v) for j, v in inc_terms], 0.0)
                        # K[t] <= (1 - hit) * ((1 - d) K[t-1] + restores y_r + inc y_u) + 1[hit]
                        mag = world.hits.get((m, ty, t), 0.0)
                        f = 1.0 - mag
                        lp.row_ub([(kc, 1.0), (prev_k, -f * (1.0 - deg))]
                                  + [(j, -f * v) for j, v in r_terms + inc_terms], 1.0 if mag > 0 else 0.0)
                        lp.row_ub([(kc, 1.0), (mc, -1.0)], 0.0)
                    prev_k, prev_m = kc, mc
    else:
        for (m, x, t), n in play.invest_made.items():
            if t <= horizon:
                fixed_inv[(m, x, t)] = fixed_inv.get((m, x, t), 0.0) + float(n)
    # capacity rows
    by_cap: dict[tuple[str, str, int], list[tuple[int, float]]] = {}
    for (m, x, t), cols in list(made.items()) + list(inv_made.items()):
        for ty, n in world.sheets[x].need.items():
            if n > 0:
                by_cap.setdefault((m, ty, t), []).extend((j, float(n) * v) for j, v in cols)
    for (m, ty, t), terms in sorted(by_cap.items()):
        if free_cap:
            lp.row_ub(terms + [(k_col[(m, ty, t)], -1.0)], 0.0)
        else:
            lp.row_ub(terms, float(play.cap.get((m, ty, t), 0) - play.invest_work.get((m, ty, t), 0)))
    # stock rows per assembler and input: use at t <= stock(t-1); stock(t) = stock(t-1) - use(t) + deliv(t)
    use: dict[tuple[str, int, int], list[tuple[int, float]]] = {}
    use_fixed: dict[tuple[str, int, int], float] = {}
    for (m, x, t), cols in list(made.items()) + list(inv_made.items()):
        for i, n in world.sheets[x].inputs.items():
            use.setdefault((m, i, t), []).extend((j, float(n) * v) for j, v in cols)
    for (m, x, t), units in fixed_inv.items():
        for i, n in world.sheets[x].inputs.items():
            use_fixed[(m, i, t)] = use_fixed.get((m, i, t), 0.0) + float(n) * units
    pairs = {(m, i) for (m, i, _) in list(use) + list(use_fixed) + list(deliv)}
    stock_cols: dict[tuple[str, int], dict[int, int]] = {}
    for m, i in sorted(pairs):
        s0 = float(world.producers[m].stock0.get(i, 0))
        prev: int | None = None
        sc = stock_cols.setdefault((m, i), {})
        for t in cycles:
            terms_use = use.get((m, i, t), [])
            fixed = use_fixed.get((m, i, t), 0.0)
            # use(t) - stock(t-1) <= -fixed
            lp.row_ub(terms_use + ([(prev, -1.0)] if prev is not None else []), (s0 if prev is None else 0.0) - fixed)
            cur = lp.col(0.0, 0.0, None)
            sc[t] = cur
            terms = [(cur, 1.0)] + [(j, v) for j, v in terms_use] + [(j, -v) for j, v in deliv.get((m, i, t), [])]
            if prev is not None:
                terms.append((prev, -1.0))
            lp.row_eq(terms, (s0 if prev is None else 0.0) - fixed)
            prev = cur
    # inventory limits (after deliveries); 0 = none
    for m, s in sorted(world.producers.items()):
        cols_by_t: dict[int, list[int]] = {}
        for (mm, _), sc in stock_cols.items():
            if mm == m:
                for t, j in sc.items():
                    cols_by_t.setdefault(t, []).append(j)
        if free_cap:
            if s.limit0 <= 0:
                continue
            exp = s.invest.get(EXPAND)
            prev_l = None
            for t in cycles:
                lc = lp.col(0.0, float(s.limit0) if t == 1 else 0.0, float(s.limit0) if t == 1 else None)
                if prev_l is not None:
                    terms = [(lc, 1.0), (prev_l, -1.0)]
                    if exp is not None:
                        terms.append((y[(m, EXPAND, t - 1)], -float(exp[1])))
                    lp.row_eq(terms, 0.0)
                if t in cols_by_t:
                    lp.row_ub([(j, 1.0) for j in cols_by_t[t]] + [(lc, -1.0)], 0.0)
                prev_l = lc
        else:
            for t, cols in cols_by_t.items():
                lim = play.limit.get((m, t), s.limit0)
                if lim > 0:
                    lp.row_ub([(j, 1.0) for j in cols], float(lim))
    return lp, consumer_cols


def _all_consumer_orders(world: World, play: Play) -> list[ConsumerOrder]:
    """The realised consumer orders of the played cycles, then the schedule's orders after a death (ruling 6)."""
    out = [ConsumerOrder(oid, p, q, pl) for oid, (k, p, q, pl, _) in sorted(play.orders.items()) if k == CONSUMER]
    out += [o for o in world.consumer_orders if o.placement > play.cycles]
    return out


def solve(world: World, play: Play, name: str) -> BoundResult:
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    t0 = time.perf_counter()
    lp, cons = build(world, play, name)
    n = len(lp.cost)
    if not cons:
        return BoundResult(name, 0.0, OPTIMAL, "no consumer work", n, 0, time.perf_counter() - t0)

    def mat(trip: list[tuple[int, int, float]], rows: int) -> Any:
        if not rows:
            return None
        r, c, v = zip(*trip) if trip else ((), (), ())
        return coo_matrix((v, (r, c)), shape=(rows, n)).tocsr()

    res = linprog(np.asarray(lp.cost), A_ub=mat(lp.ub, len(lp.ub_rhs)), b_ub=np.asarray(lp.ub_rhs) if lp.ub_rhs else None,
                  A_eq=mat(lp.eq, len(lp.eq_rhs)), b_eq=np.asarray(lp.eq_rhs) if lp.eq_rhs else None,
                  bounds=lp.bounds, method=SOLVER)
    ok = res.status == 0
    return BoundResult(name, float(-res.fun) if ok else None, OPTIMAL if ok else UNSOLVED, str(res.message), n,
                       len(lp.ub_rhs) + len(lp.eq_rhs), time.perf_counter() - t0)


@dataclass
class ChainResult:
    reference: float
    bounds: dict[str, BoundResult]
    problems: list[str]
    death: int | None  # the played cycles when the reference died before the horizon


def schedule_problems(world: World, play: Play) -> list[str]:
    """The review of 2.1: C_all takes the demand after a death from the schedules (`world_of`'s `(t - 1) % len`
    indexing); on every played cycle the schedules' orders must equal the realised consumer orders as a multiset of
    (product, quantity, placement), else the schedule reading is wrong and the chain is invalid."""
    from collections import Counter

    want = Counter((o.product, o.quantity, o.placement) for o in world.consumer_orders if o.placement <= play.cycles)
    got = Counter((p, q, pl) for k, p, q, pl, _ in play.orders.values() if k == CONSUMER and pl <= play.cycles)
    if want == got:
        return []
    diff = sorted((want - got) + (got - want))[:3]
    return [f"the schedules' consumer orders differ from the realised ones on the played cycles (e.g. {diff})"]


def world_doc(world: World) -> dict[str, Any]:
    """A JSON form of the world (the saved trace's), read back by `world_from`."""
    return {"horizon": world.horizon, "ttl": world.ttl,
            "sheets": {str(x): [s.need, {str(i): n for i, n in s.inputs.items()}] for x, s in world.sheets.items()},
            "producers": {m: {"produces": sorted(s.produces), "caps0": s.caps0, "max0": s.max0,
                              "degradation": s.degradation, "invest": {k: list(v) for k, v in s.invest.items()},
                              "limit0": s.limit0, "stock0": {str(x): n for x, n in s.stock0.items()}}
                          for m, s in world.producers.items()},
            "consumer_orders": [[o.order, o.product, o.quantity, o.placement] for o in world.consumer_orders],
            "hits": [[m, t, c, v] for (m, t, c), v in sorted(world.hits.items())],
            "outages": sorted([m, c] for m, c in world.outages)}


def world_from(d: Mapping[str, Any]) -> World:
    return World(int(d["horizon"]), int(d["ttl"]),
                 {int(x): Sheet(dict(v[0]), {int(i): int(n) for i, n in v[1].items()}) for x, v in d["sheets"].items()},
                 {m: ProducerSpec(frozenset(v["produces"]), dict(v["caps0"]), dict(v["max0"]), int(v["degradation"]),
                                  {k: (int(a), int(b), c) for k, (a, b, c) in v["invest"].items()}, int(v["limit0"]),
                                  {int(x): int(n) for x, n in v["stock0"].items()})
                  for m, v in d["producers"].items()},
                 [ConsumerOrder(o, int(p), int(q), int(pl)) for o, p, q, pl in d["consumer_orders"]],
                 {(m, t, int(c)): float(v) for m, t, c, v in d["hits"]}, {(m, int(c)) for m, c in d["outages"]})


def play_doc(play: Play) -> dict[str, Any]:
    return {"cycles": play.cycles, "delivered": play.delivered,
            "cap": [[m, t, c, v] for (m, t, c), v in sorted(play.cap.items())],
            "invest_work": [[m, t, c, v] for (m, t, c), v in sorted(play.invest_work.items())],
            "invest_made": [[m, x, c, v] for (m, x, c), v in sorted(play.invest_made.items())],
            "limit": [[m, c, v] for (m, c), v in sorted(play.limit.items())],
            "bids": [[b.order, b.producer, b.product, b.quantity, b.routed, b.accepted, b.kind] for b in play.bids],
            "orders": {k: list(v) for k, v in sorted(play.orders.items())}}


def play_from(d: Mapping[str, Any]) -> Play:
    return Play(int(d["cycles"]), float(d["delivered"]), {(m, t, int(c)): int(v) for m, t, c, v in d["cap"]},
                {(m, t, int(c)): int(v) for m, t, c, v in d["invest_work"]},
                {(m, int(x), int(c)): int(v) for m, x, c, v in d["invest_made"]},
                {(m, int(c)): int(v) for m, c, v in d["limit"]},
                [RoutedBid(o, m, int(x), int(q), int(r), bool(a), k) for o, m, x, q, r, a, k in d["bids"]],
                {k: (v[0], int(v[1]), int(v[2]), int(v[3]), v[4]) for k, v in d["orders"].items()})


def chain(world: World, play: Play, others: Sequence[float] = (), tol: float = NEST_TOL) -> ChainResult:
    """Every program on one play; the validity rules of D8.2 / ruling 4: all optimal, R <= C_work <= C_accept <=
    C_route <= C_buy <= C_all within tol x max(1, R), C_all not below any played member's units (`others`)."""
    out = {b: solve(world, play, b) for b in BOUNDS}
    problems = [f"{b}: {r.status} ({r.message})" for b, r in out.items() if r.status != OPTIMAL]
    problems += schedule_problems(world, play)
    if not problems:
        eps = tol * max(1.0, play.delivered)
        seq = [("R", play.delivered)] + [(b, out[b].value) for b in BOUNDS]
        for (a, va), (b, vb) in zip(seq, seq[1:]):
            if (va or 0.0) > (vb or 0.0) + eps:
                problems.append(f"{a} {va} > {b} {vb}")
        if out[C_ACCEPT].value is not None and out[C_WORK].value is not None and \
                out[C_WORK].value > out[C_ACCEPT].value + eps:
            problems.append("C_work above C_accept")
        for u in others:
            if float(u) > (out[C_ALL].value or 0.0) + eps:
                problems.append(f"C_all {out[C_ALL].value} below a played member's {u}")
    return ChainResult(play.delivered, out, problems, play.cycles if play.cycles < world.horizon else None)
