"""The planner teacher (`rb_teacher`), rebuild-learned-stack task 3.1 (design.md D8.3 and ruling 23; notes/3.1.md;
rulings 7-10, 18; ADR-0070).

A teacher and a measured reference only: it lives in `eval/`, is never a deployed policy and never joins a roster. Once
per cycle, at the first producer turn (the cycle's consumer orders placed, the budgets set), it solves one linear
program and caches the plan for every agent's turn. Its information (ruling 23.1): what the agents' views hold at t
and the consumer orders placed in cycles up to t (`Teacher.history`, recorded by the teacher itself). It never reads
the demand schedule, the shock schedule or an outage flag (leak test in `tests/test_rb_teacher.py`), except the
reported clairvoyant arm `future`, which reads the realised demand of the next H cycles and is marked so.

Arms (`Teacher(mode=...)`):
- `forecast` (`rb_teacher`, ruling 23): the open orders plus forecast consumer orders for t + 1 ... t + H (`forecast`:
  a trailing mean, or a repeat of the history when it repeats with a short period), weighed below real orders and
  less with distance; asks may be planned at later cycles too (only those of cycle t are placed), so the program buys
  ahead for the forecast;
- `visible` (`rb_teacher_visible`, reported): the planner as first built, horizon t ... t + TTL, no forecast, no later
  asks;
- `kbuy` (`rb_teacher_kbuy`, reported): `k5_rf5x`'s input quantities fixed as this cycle's asks, the forecast
  program routing and accepting around them;
- `future` (`rb_teacher_future`, reported, hidden information): the forecast replaced by the realised consumer demand
  of the next H cycles (shocks still unknown).

The program in every arm:
- it maximises the consumer units delivered within their windows, with small penalties on lateness and on input bought;
- investment orders (the `k5_rf5x` gates', ruling 18) are fixed work at the earliest cycle their supplier's capacity
  allows, restoration then upgrade then inventory expansion, before the program plans the rest around them (ruling
  30, `fix_investments`): the program does not model the capacity an investment brings, so nothing in it values an
  investment done early, and left free it put them at the window's end (DIAGNOSTICS 52);
- new input orders are asks (`buy`), made by a supplier in the ask's window and usable by the buyer the cycle after;
  the domain's inventory rule holds them (at t: the buyer's headroom; later: held + inbound + asked <= limit);
- the actions: the producer turn's input quantities from the plan's asks of cycle t and the gates from `k5_rf5x`;
  each order routed to the producers the plan works it at this cycle, the units the plan works later (or never)
  routed to a producer that declines them (ruling 8, "route, then decline"); the accept turn accepts a bid only when
  the plan works all of it at this cycle; the fund turn keeps its default (inert under `spend_cutoff`, ruling 9).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..env.spaces import ACTION_LOGIT_BOUND as B

GATES_FROM = "entity_planner_buyahead_k5_rf5_ex"  # `k5_rf5x`'s gates (ruling 18)
INVESTMENT_ORDER = ("restoration", "upgrade", "inventory_expansion")  # ruling 30: fixed in this order
UNPLANNED_ROUTER = "makeable_split"  # routes the orders the program never saw (the gates' asks of the cycle)
SOLVER = "highs"
W_INVESTMENT = 10.0  # an investment unit before any consumer unit: the gates' orders are fixed work (notes/3.1.md §2)
EPS_LATE = 1e-3  # per cycle of lateness of a delivered unit
EPS_BUY = 1e-4  # per input unit bought: nothing is bought that serves no order, real or forecast
MODES = ("forecast", "visible", "kbuy", "future")
RULES = ("mean", "periodic")
TRAIL = 14  # cycles of the trailing mean (two periods of the calm worlds' 7-cycle demand)
PMAX = 14  # the longest period the repeat rule looks for
RECIPE_DEPTH = 3  # every consumer product is a three-step chain (EXP-0141); H >= depth + TTL (ruling 23.3)


@dataclass
class Plan:
    """One cycle's plan (receding horizon). Work is keyed by (order id, producer) for the orders open at t; the asks
    placed now by (buyer, input, supplier). `t_work` = units worked at t, `later` = units worked in t+1 ... t+TTL."""

    cycle: int
    t_work: dict[tuple[str, str], float] = field(default_factory=dict)
    later: dict[tuple[str, str], float] = field(default_factory=dict)
    buy_t: dict[tuple[str, str, str], float] = field(default_factory=dict)
    buy_later: dict[tuple[str, str, str], float] = field(default_factory=dict)
    asks: dict[tuple[str, str], int] = field(default_factory=dict)  # (buyer, input) -> integer units asked now
    known: frozenset[str] = frozenset()  # the order ids open when the program was built
    # (buyer, product, investment kind) -> the gate's pseudo-order id: restoration and upgrade can need one product
    gated: dict[tuple[str, str, str], str] = field(default_factory=dict)
    status: str = "optimal"
    variables: int = 0
    rows: int = 0
    seconds: float = 0.0


class _Lp:
    def __init__(self) -> None:
        self.cost: list[float] = []
        self.ub: list[tuple[int, int, float]] = []
        self.ub_rhs: list[float] = []
        self.eq: list[tuple[int, int, float]] = []
        self.eq_rhs: list[float] = []

    def col(self, cost: float = 0.0) -> int:
        self.cost.append(cost)
        return len(self.cost) - 1

    def le(self, terms: Sequence[tuple[int, float]], rhs: float) -> None:
        r = len(self.ub_rhs)
        self.ub += [(r, c, v) for c, v in terms if v]
        self.ub_rhs.append(rhs)

    def equal(self, terms: Sequence[tuple[int, float]], rhs: float) -> None:
        r = len(self.eq_rhs)
        self.eq += [(r, c, v) for c, v in terms if v]
        self.eq_rhs.append(rhs)


def fix_investments(system: Any, t: int, taus: Sequence[int], invs: Sequence[tuple[str, str, str, int, int, int]]
                    ) -> dict[str, tuple[str, int]]:
    """Ruling 30: each investment order's work at the earliest cycle its supplier's capacity allows. `invs` = (order
    id, kind, product, quantity, first cycle, last cycle); taken restoration, then upgrade, then inventory expansion,
    then by first cycle and id; for each, the first (cycle, maker) in cycle then maker-id order whose remaining capacity
    of every type holds the whole order (the program's capacity row: capacity less degradation to that cycle, less the
    reserved capacity at t, less the investment work fixed before it). A product with inputs is left to the program
    (none of the rebuild's worlds has one); an order no cycle holds is left to the program too."""
    P = system.producing_agents
    rem: dict[tuple[str, str, int], float] = {}
    for m, p in P.items():
        reserved = p.reserved_capacity()
        for tau in taus:
            for ctype, cap in p.capacities.items():
                rem[(m, ctype, tau)] = (max(0.0, cap - (tau - t) * p.degradation_for(ctype))
                                        - (reserved.get(ctype, 0) if tau == t else 0))
    out: dict[str, tuple[str, int]] = {}
    for oid, kind, x, q, first, last in sorted(invs, key=lambda o: (INVESTMENT_ORDER.index(o[1]), o[4], o[0])):
        makers = _makers(system, x)
        if any(P[m].sheets[x].inputs for m in makers):
            continue
        done = False
        for tau in taus:
            if tau < first or tau > last:
                continue
            for m in makers:
                need = {ct: q * v for ct, v in P[m].sheets[x].require.items() if v}
                if all(rem.get((m, ct, tau), 0.0) >= v for ct, v in need.items()):
                    for ct, v in need.items():
                        rem[(m, ct, tau)] -= v
                    out[oid] = (m, tau)
                    done = True
                    break
            if done:
                break
    return out


def _investment_kind(order: Any) -> str:
    return order.investment_request.type.name.lower()


def _makers(system: Any, product: str) -> list[str]:
    return sorted(pid for pid, p in system.producing_agents.items() if product in p.produces and product in p.sheets)


def _buyer(order: Any) -> str | None:
    r = order.replenishment_request or order.investment_request
    return r.producer_id if r is not None else None


@dataclass(frozen=True)
class GateOrder:
    """An investment order the `k5_rf5x` gates will place this cycle (notes/3.1.md §2: fixed work in the program)."""

    id: str
    buyer: str
    product: str


def period_of(history: Mapping[int, Mapping[str, float]], t: int) -> int | None:
    """The shortest period P <= PMAX with which every product's per-cycle quantity repeats over the last P cycles
    (cycle s equal to s - P), seen over at least 2P cycles; None when there is none."""
    if not history:
        return None
    start = min(history)
    products = sorted({x for h in history.values() for x in h})
    for P in range(1, PMAX + 1):
        if t - start + 1 < 2 * P:
            break
        if all(history.get(s, {}).get(x, 0) == history.get(s - P, {}).get(x, 0)
               for s in range(t - P + 1, t + 1) for x in products):
            return P
    return None


def forecast(history: Mapping[int, Mapping[str, float]], t: int, horizon: int, rule: str) -> dict[tuple[str, int], float]:
    """Consumer quantity expected per (product, cycle) for t + 1 ... t + horizon from the orders placed in cycles up
    to t (ruling 23.2; a fixed rule, no fitted model). `mean`: the trailing mean over the last TRAIL cycles (fewer at
    the start). `periodic`: the history repeated when it repeats with a period <= PMAX, else the trailing mean."""
    if rule not in RULES:
        raise ValueError(f"unknown forecast rule {rule!r}")
    seen = {c: h for c, h in history.items() if c <= t}
    if not seen:
        return {}
    start = min(seen)
    products = sorted({x for h in seen.values() for x in h})
    P = period_of(seen, t) if rule == "periodic" else None
    window = range(max(start, t - TRAIL + 1), t + 1)
    mean = {x: sum(seen.get(c, {}).get(x, 0) for c in window) / len(window) for x in products}
    out: dict[tuple[str, int], float] = {}
    for c in range(t + 1, t + horizon + 1):
        for x in products:
            v = float(seen.get(c - P * math.ceil((c - t) / P), {}).get(x, 0)) if P else mean[x]
            if v > 0:
                out[(x, c)] = v
    return out


def realised(env: Any, t: int, horizon: int) -> dict[tuple[str, int], float]:
    """The clairvoyant arm's input (hidden information): the consumer quantity the schedules place per (product,
    cycle) in t + 1 ... t + horizon. Cycles count from 1 and a consumer's first order is its schedule's entry 0, so
    cycle c orders `schedule[(c - 1) % len]` (`ScheduledConsumer`; checked against the recorded orders in the tests)."""
    out: dict[tuple[str, int], float] = {}
    for sched in env._demand_schedules.values():
        for c in range(t + 1, t + horizon + 1):
            x, q = sched[(c - 1) % len(sched)]
            out[(x, c)] = out.get((x, c), 0.0) + float(q)
    return out


def build_plan(system: Any, horizon: int | None = None, gate_orders: Sequence[GateOrder] = (),
               demand: Mapping[tuple[str, int], float] | None = None, w_forecast: float = 0.5, gamma: float = 0.9,
               fixed_asks: Mapping[tuple[str, str], float] | None = None,
               ask_cap: Mapping[str, int] | None = None) -> Plan:
    """The cycle's program, solved (scipy HiGHS). `gate_orders` = this cycle's investment orders of the gates,
    computed first (one unit each, window t ... t + TTL). Without `demand` it is the planner as first built
    (`visible`): horizon t ... t + `horizon` (default TTL), asks only at t. With `demand` ((product, cycle) ->
    quantity for cycles t + 1 ... t + H) each entry is a consumer order placed in its cycle, its unit weighing
    `w_forecast` x `gamma` ** (cycle - t - 1) against a real order's 1 (ruling 23.4), and asks may also be planned at
    t + 1 ... t + H (only those of t are placed). `fixed_asks` ((buyer, input) -> units) fixes this cycle's asks
    (`kbuy`). `ask_cap` (buyer -> units): every ask of one input placed in one cycle is at most the env's
    `max_replenish` (decode caps each input's ask there, ADR-0025)."""
    import time

    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    t0 = time.perf_counter()
    t = system.cycle_counter
    ttl = system.order_ttl
    hp = ttl if horizon is None else horizon
    fc_cycles = sorted({c for _, c in demand}) if demand else []
    ask_cycles = [t] + (list(range(t + 1, t + hp + 1)) if demand is not None else [])
    taus = list(range(t, (t + hp + ttl if demand is not None else t + hp) + 1))
    P = system.producing_agents
    lp = _Lp()
    # open orders, funded and with something unresolved (investment and input orders are placed in the ordering phase;
    # at the producer turn the open ones are those of earlier cycles)
    orders = [o for o in system.orders.values() if o.funded and o.unresolved_quantity() > 0]
    prod_terms: dict[tuple[str, str, int], list[tuple[int, float]]] = {}  # (m, x, tau) -> columns making x
    arrivals: dict[tuple[str, str, int], list[tuple[int, float]]] = {}  # (buyer, input, tau) usable at tau+1
    work: dict[tuple[str, str, int], int] = {}  # (order id, m, tau) -> column
    objective_units: list[int] = []
    @dataclass
    class _Open:
        id: str
        product: str
        last: int
        kind: str
        q: int
        buyer: str | None
        first: int = t
        weight: float | None = None
        inv: str | None = None  # the investment kind (ruling 30)

    opens = [_Open(o.id, o.product, t + o.remaining_ttl(), o.kind(), o.unresolved_quantity(), _buyer(o),
                   inv=_investment_kind(o) if o.kind() == "investment" else None) for o in orders]
    opens += [_Open(g.id, g.product, t + ttl, "investment", 1, g.buyer, inv=g.id.rsplit(":", 1)[1]) for g in gate_orders]
    opens += [_Open(f"fc:{x}:{c}", x, c + ttl, "forecast", q, None, c, w_forecast * gamma ** (c - t - 1))
              for (x, c), q in sorted((demand or {}).items()) if c > t]
    fixed_inv = fix_investments(system, t, taus, [(o.id, o.inv, o.product, o.q, o.first, o.last)
                                                  for o in opens if o.kind == "investment" and o.inv is not None])
    for o in opens:
        last = o.last
        kind = o.kind
        weight = o.weight if o.weight is not None else (
            1.0 if kind == "consumer" else (W_INVESTMENT if kind == "investment" else 0.0))
        cols = []
        for m in _makers(system, o.product):
            for tau in taus:
                if tau > last or tau < o.first:
                    continue
                if o.id in fixed_inv and fixed_inv[o.id] != (m, tau):  # ruling 30: only its fixed cycle and maker
                    continue
                c = lp.col(-(weight - EPS_LATE * (tau - o.first)) if weight else EPS_LATE * (tau - t))
                work[(o.id, m, tau)] = c
                cols.append(c)
                prod_terms.setdefault((m, o.product, tau), []).append((c, 1.0))
                if kind == "replenishment":
                    arrivals.setdefault((o.buyer, o.product, tau), []).append((c, 1.0))
        if cols and o.id in fixed_inv:
            lp.equal([(c, 1.0) for c in cols], float(o.q))
        elif cols:
            lp.le([(c, 1.0) for c in cols], float(o.q))
    # asks: buy[b, i, s, tau] placed now, made by s at tau, usable by b at tau+1 (only inputs of products b makes);
    # with a forecast also later asks fbuy[b, i, s, a, tau] placed at a (planned, never placed by this cycle's actions)
    buy: dict[tuple[str, str, str, int], int] = {}
    later_asks: dict[tuple[str, int], list[tuple[int, int]]] = {}  # (buyer, placed a) -> [(column, tau made)]
    inflow: dict[str, list[tuple[int, int, int]]] = {}  # buyer -> [(column, placed, tau made)] of every planned ask
    for o in opens:  # the open input orders already placed: inbound until made
        if o.kind == "replenishment" and o.buyer is not None:
            for m in _makers(system, o.product):
                for tau in taus:
                    if (o.id, m, tau) in work:
                        inflow.setdefault(o.buyer, []).append((work[(o.id, m, tau)], t - 1, tau))
    for b, pb in sorted(P.items()):
        needs = sorted({i for x in pb.produces if x in pb.sheets for i in pb.sheets[x].inputs})
        for i in needs:
            fixed = []
            per_cycle: dict[int, list[int]] = {}
            for s in _makers(system, i):
                if s == b:
                    continue
                for a in ask_cycles:
                    for tau in taus:
                        if tau < a or tau > a + ttl or (a == t and demand is None and tau > t + hp):
                            continue
                        c = lp.col(EPS_BUY + EPS_LATE * (tau - t))  # the review: early asks valued as work is
                        per_cycle.setdefault(a, []).append(c)
                        if a == t:
                            buy[(b, i, s, tau)] = c
                            fixed.append(c)
                        else:
                            later_asks.setdefault((b, a), []).append((c, tau))
                        inflow.setdefault(b, []).append((c, a, tau))
                        prod_terms.setdefault((s, i, tau), []).append((c, 1.0))
                        arrivals.setdefault((b, i, tau), []).append((c, 1.0))
            if ask_cap is not None:
                for a, cs in sorted(per_cycle.items()):
                    lp.le([(c, 1.0) for c in cs], float(ask_cap.get(b, 0)))
            if fixed_asks is not None:  # `kbuy`: this cycle's asks are `k5_rf5x`'s
                lp.le([(c, 1.0) for c in fixed], float(fixed_asks.get((b, i), 0.0)))
                lp.le([(c, -1.0) for c in fixed], -float(fixed_asks.get((b, i), 0.0)))
        cols = [c for (bb, _, _, _), c in buy.items() if bb == b]
        if cols:  # the domain's inventory rule at the ask: held + inbound + asked <= limit
            lp.le([(c, 1.0) for c in cols], float(max(0, pb.headroom())))
    stock_cols: dict[tuple[str, int], list[int]] = {}  # (buyer, tau) -> its input stock columns
    # production: capacity per type, inputs from stock, stock carried (inputs only)
    by_m_tau: dict[tuple[str, int], list[tuple[str, int, float]]] = {}
    for (mm, x, tt), cs in prod_terms.items():
        by_m_tau.setdefault((mm, tt), []).extend((x, c, v) for c, v in cs)
    for m, p in sorted(P.items()):
        reserved = p.reserved_capacity()
        for tau in taus:
            for ctype, cap in sorted(p.capacities.items()):
                avail = max(0.0, cap - (tau - t) * p.degradation_for(ctype)) - (reserved.get(ctype, 0) if tau == t else 0)
                terms = [(c, v * p.sheets[x].require.get(ctype, 0)) for x, c, v in by_m_tau.get((m, tau), [])
                         if x in p.sheets]
                if terms:
                    lp.le(terms, max(0.0, avail))
        inputs = sorted({i for x in p.produces if x in p.sheets for i in p.sheets[x].inputs})
        for i in inputs:
            stock_prev: int | None = None
            for tau in taus:
                st = lp.col(0.0)
                # st[tau] = (inventory if tau == t else st[tau-1] - cons[tau-1] + arr[tau-1])
                if tau == t:
                    lp.equal([(st, 1.0)], float(p.inventory.get(i, 0)))
                else:
                    terms = [(st, 1.0), (stock_prev, -1.0)]
                    terms += [(c, v * p.sheets[x].inputs[i]) for x in p.produces if x in p.sheets
                              and i in p.sheets[x].inputs for c, v in prod_terms.get((m, x, tau - 1), [])]
                    terms += [(c, -v) for c, v in arrivals.get((m, i, tau - 1), [])]
                    lp.equal(terms, 0.0)
                cons = [(c, v * p.sheets[x].inputs[i]) for x in p.produces if x in p.sheets
                        and i in p.sheets[x].inputs for c, v in prod_terms.get((m, x, tau), [])]
                if cons:
                    lp.le(cons + [(st, -1.0)], 0.0)
                stock_cols.setdefault((m, tau), []).append(st)
                stock_prev = st
    # the inventory rule at a later ask: held + inbound (asks and open input orders not yet made) + asked <= limit
    for (b, a), cs in sorted(later_asks.items()):
        terms = [(st, 1.0) for st in stock_cols.get((b, a), [])]
        terms += [(c, 1.0) for c, placed, tau in inflow.get(b, []) if placed <= a and tau >= a]
        lp.le(terms, float(P[b].inventory_limit))
    plan = Plan(cycle=t, variables=len(lp.cost), rows=len(lp.ub_rhs) + len(lp.eq_rhs),
                known=frozenset(o.id for o in orders), gated={(g.buyer, g.product, g.id.rsplit(":", 1)[1]): g.id for g in gate_orders})
    if lp.cost:
        n = len(lp.cost)

        def mat(trip: list[tuple[int, int, float]], rows: int) -> Any:
            if not rows:
                return None
            r, c, v = zip(*trip) if trip else ((), (), ())
            return coo_matrix((v, (r, c)), shape=(rows, n)).tocsr()

        res = linprog(np.asarray(lp.cost), A_ub=mat(lp.ub, len(lp.ub_rhs)),
                      b_ub=np.asarray(lp.ub_rhs) if lp.ub_rhs else None, A_eq=mat(lp.eq, len(lp.eq_rhs)),
                      b_eq=np.asarray(lp.eq_rhs) if lp.eq_rhs else None, bounds=(0, None), method=SOLVER)
        if res.status != 0:
            plan.status = f"unsolved: {res.message}"
        else:
            x = res.x
            for (oid, m, tau), c in work.items():
                if x[c] > 1e-7:
                    d = plan.t_work if tau == t else plan.later
                    d[(oid, m)] = d.get((oid, m), 0.0) + float(x[c])
            for (b, i, s, tau), c in buy.items():
                if x[c] > 1e-7:
                    d = plan.buy_t if tau == t else plan.buy_later
                    d[(b, i, s)] = d.get((b, i, s), 0.0) + float(x[c])
    totals: dict[tuple[str, str], float] = {}
    for (b, i, _s), v in list(plan.buy_t.items()) + list(plan.buy_later.items()):
        totals[(b, i)] = totals.get((b, i), 0.0) + v
    plan.asks = _round_per_buyer(totals)
    plan.seconds = time.perf_counter() - t0
    return plan


def _largest_remainder(values: Mapping[Any, float], total: int) -> dict[Any, int]:
    keys = sorted(values)
    floors = {k: int(math.floor(values[k] + 1e-9)) for k in keys}
    rest = total - sum(floors.values())
    order = sorted(keys, key=lambda k: (-(values[k] - floors[k]), str(k)))
    for k in order[:max(0, rest)]:
        floors[k] += 1
    return floors


def _round_per_buyer(totals: Mapping[tuple[str, str], float]) -> dict[tuple[str, str], int]:
    """Integer asks: per buyer, its planned units rounded by largest remainder within their rounded total."""
    out: dict[tuple[str, str], int] = {}
    for b in sorted({k[0] for k in totals}):
        mine = {k: v for k, v in totals.items() if k[0] == b}
        out.update(_largest_remainder(mine, int(round(sum(mine.values())))))
    return {k: v for k, v in out.items() if v > 0}


class Teacher:
    """The planner's policies for one env (producer, ordering, accept; the fund turn keeps its default). The plan is
    solved at the cycle's first producer turn and cached by (system, cycle). Counters: declines by plan (`later` /
    `never`, ruling 8), per cycle."""

    def __init__(self, mode: str = "forecast", rule: str = "periodic", horizon: int | None = None,
                 w_forecast: float = 0.5, gamma: float = 0.9) -> None:
        """`horizon`: H (cycles of forecast and of later asks) for `forecast` / `kbuy` / `future`, default 5 (recipe
        depth 3 + order lifetime 2, ruling 23.3); the cycles after t for `visible`, default the order lifetime."""
        from .baselines import producing_policy
        from .routing_audit import ordering_policy

        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        self.mode, self.rule, self.w_forecast, self.gamma = mode, rule, w_forecast, gamma
        self.horizon = horizon if horizon is not None or mode == "visible" else RECIPE_DEPTH + 2
        if mode != "visible" and self.horizon < RECIPE_DEPTH + 2:
            raise ValueError(f"H {self.horizon} < recipe depth {RECIPE_DEPTH} + order lifetime 2 (ruling 23.3)")
        self.gates = producing_policy(GATES_FROM)
        self.unplanned_router = ordering_policy(UNPLANNED_ROUTER)
        self._plan: Plan | None = None
        self._gate_actions: dict[str, np.ndarray] = {}
        self._key: tuple[int, int] | None = None
        self.history: dict[int, dict[str, int]] = {}  # cycle -> product -> consumer quantity placed (ruling 23.1)
        self.declines = {"later": 0, "never": 0}
        self.solves: list[dict[str, Any]] = []

    def reset(self) -> None:
        """A new episode: the history and the cached plan are dropped (also done when the cycle goes back)."""
        self.history, self._plan, self._key = {}, None, None

    def _record(self, system: Any) -> None:
        """The consumer orders placed in this cycle, read at its first producer turn (they are all open then). A cycle
        at or before the last recorded one starts a new episode's history."""
        t = system.cycle_counter
        if self.history and t <= max(self.history):
            self.history = {}
        h: dict[str, int] = {}
        for o in system.orders.values():
            if o.kind() == "consumer" and o.placement_cycle == t:
                h[o.product] = h.get(o.product, 0) + int(o.quantity)
        self.history[t] = h

    def plan(self, env: Any) -> Plan:
        key = (id(env.system), env.system.cycle_counter)
        if self._key != key:
            system = env.system
            self._record(system)
            self._gate_actions, gates = self._gates_first(env)
            t = system.cycle_counter
            # the env's per-ask cap (ADR-0025) binds the program under today's bound only; under `headroom` (ADR-0074,
            # rebuild ruling 37) an ask is bounded by the program's own inventory rule
            cap = None if env.spec_.replenish_bound == "headroom" else dict(env.spec_.max_replenish)
            if self.mode == "visible":
                self._plan = build_plan(system, self.horizon, gates, ask_cap=cap)
            else:
                if self.horizon < RECIPE_DEPTH + system.order_ttl:
                    raise ValueError(f"H {self.horizon} < recipe depth + this world's order lifetime {system.order_ttl}")
                demand = realised(env, t, self.horizon) if self.mode == "future" else \
                    forecast(self.history, t, self.horizon, self.rule)
                self._plan = build_plan(system, self.horizon, gates, demand, self.w_forecast, self.gamma,
                                        self._k_asks(env) if self.mode == "kbuy" else None, cap)
            self._key = key
            self.solves.append({"cycle": self._plan.cycle, "status": self._plan.status, "seconds": self._plan.seconds,
                                "variables": self._plan.variables, "rows": self._plan.rows})
        assert self._plan is not None
        return self._plan

    def _k_asks(self, env: Any) -> dict[tuple[str, str], float]:
        """`kbuy`: the input units `k5_rf5x`'s actions ask this cycle, decoded as the env decodes them (ADR-0025:
        scaled into the headroom by largest remainder when they exceed it)."""
        from ..env.decode import _allocate_int, replenish_edge

        sp = env.spec_
        edge = replenish_edge(sp)
        out: dict[tuple[str, str], float] = {}
        for pid, a in self._gate_actions.items():
            max_r = sp.max_replenish[pid]
            ins = list(sp.producer_inputs[pid])
            want = [0 if a[sp.input_index[g]] <= 0 else
                    int(round(min(float(a[sp.input_index[g]]), edge) / B * max_r)) for g in ins]
            room = max(0, env.system.producing_agents[pid].headroom())
            if sum(want) > room:
                want = list(_allocate_int(np.asarray(want, np.float64) / sum(want), room))
            out.update({(pid, g): float(q) for g, q in zip(ins, want) if q > 0})
        return out

    def _gates_first(self, env: Any) -> tuple[dict[str, np.ndarray], list[GateOrder]]:
        """Every producer's `k5_rf5x` action at the cycle's first producer turn (its gates are the plan's), and the
        investment orders its fired gates will place (notes/3.1.md §2). Taken once per producer and cycle, before any
        producer acts: a producer's action stores a command that changes no state another producer's `k5_rf5x` reads
        before the ordering phase, so each equals the action at the producer's own turn (asserted for every producer
        of every cycle in `tests/test_rb_teacher.py`)."""
        sp = env.spec_
        acts, out = {}, []
        for pid in sp.producer_ids:
            agent = f"prod_{pid}"
            a = np.asarray(self.gates(env, agent), dtype=np.float32).copy()
            acts[pid] = a
            pa = env.system.producing_agents[pid]
            g = sp.num_inputs
            for j, (name, spec_, running) in enumerate((("restoration", pa.restoration, pa.restoration_running),
                                                        ("upgrade", pa.upgrade, pa.upgrade_running),
                                                        ("inventory_expansion", pa.inventory_expansion,
                                                         pa.inventory_expansion_running))):
                if spec_ is not None and not running and a[g + j] > 0:
                    out.append(GateOrder(f"gate:{pid}:{name}", pid, spec_.require))
        return acts, out

    def producing(self, env: Any, agent: str) -> np.ndarray:
        plan = self.plan(env)
        pid = env._role[agent][1]
        act = self._gate_actions[pid].copy()
        if self.mode == "kbuy":  # `k5_rf5x`'s own input quantities
            return act
        from ..env.spaces import REPLENISH_SCALE_MAX

        sp = env.spec_
        max_r = max(1, sp.max_replenish[pid])
        top = float(REPLENISH_SCALE_MAX) if sp.replenish_bound == "headroom" else 1.0  # ADR-0074: above one cap unit
        for g in sp.producer_inputs[pid]:
            q = plan.asks.get((pid, g), 0)
            act[sp.input_index[g]] = min(top, q / max_r) * B if q > 0 else -B
        return act

    def _units_for(self, plan: Plan, order: Any) -> tuple[dict[str, float], dict[str, float]]:
        """(units worked at t, units worked later) per producer for an order this cycle. A new input order (placed in
        this cycle, unknown to the program) reads the plan's asks by (buyer, input)."""
        if order.kind() == "investment" and order.id not in plan.known:
            gid = plan.gated.get((_buyer(order), order.product, _investment_kind(order)))
            now = {m: v for (oid, m), v in plan.t_work.items() if oid == gid}
            later = {m: v for (oid, m), v in plan.later.items() if oid == gid}
            return now, later
        if order.kind() == "replenishment" and order.id not in plan.known:
            b = _buyer(order)
            now = {s: v for (bb, i, s), v in plan.buy_t.items() if bb == b and i == order.product}
            later = {s: v for (bb, i, s), v in plan.buy_later.items() if bb == b and i == order.product}
            return now, later
        now = {m: v for (oid, m), v in plan.t_work.items() if oid == order.id}
        later = {m: v for (oid, m), v in plan.later.items() if oid == order.id}
        return now, later

    def ordering(self, env: Any, agent: str) -> np.ndarray:
        from .rotation_routers import _flat, _matrix, _slots, split_logits

        plan = self.plan(env)
        sp = env.spec_
        mat = _matrix(env)
        base = None
        for k, oid, q, elig in _slots(env, agent):
            if not elig:
                continue
            order = env.system.orders[oid]
            if oid not in plan.known and order.kind() == "investment" and \
                    (order.investment_request.producer_id, order.product, _investment_kind(order)) not in plan.gated:
                # an investment order the program never saw: `makeable_split`'s routing
                if base is None:
                    base = np.asarray(self.unplanned_router(env, agent), np.float32).reshape(mat.shape)
                mat[k] = base[k]
                continue
            now, later = self._units_for(plan, order)
            pids = [sp.producer_ids[j] for j in elig]
            want = {p: now.get(p, 0.0) for p in pids}
            units = _largest_remainder(want, min(q, int(round(sum(want.values())))))
            rest = q - sum(units.values())
            if rest > 0:  # route, then decline (ruling 8): to a producer the plan does not work this order at now
                idle = [p for p in pids if units[p] == 0]
                pool = idle or pids
                d = max(pool, key=lambda p: (later.get(p, 0.0), -pids.index(p)))
                units[d] += rest
            mat[k, elig] = split_logits([units[p] for p in pids])
        return _flat(mat)

    def accept(self, env: Any, agent: str) -> np.ndarray:
        from ..domain.producing_agent import TurnDecision
        from ..env.producer_turns import accept_slots, encode_accept_action

        plan = self.plan(env)
        pid = env._role[agent][1]
        pa = env.system.producing_agents[pid]
        d = pa.default_turn_decision()
        lists = pa.turn_lists()
        accept, prio = [], []
        for j, bid in enumerate(lists.bids):
            order = env.system.orders.get(bid.order_id)
            if order is None or (order.id not in plan.known and order.kind() == "investment"
                                 and (_buyer(order), order.product, _investment_kind(order)) not in plan.gated):
                ok = bool(d.accept[j])
            else:
                now, later = self._units_for(plan, order)
                ok = now.get(pid, 0.0) + 0.5 >= bid.quantity
                if not ok:
                    self.declines["later" if later.get(pid, 0.0) > 0.5 else "never"] += 1
            accept.append(ok)
            inv = order is not None and order.kind() == "investment"
            prio.append((B if inv else float(len(lists.bids) - j) / max(1, len(lists.bids)) * (B - 1)) if ok else -B)
        dec = TurnDecision(accept=tuple(accept), bid_priority=tuple(prio),
                           reservation_priority=tuple(d.reservation_priority), pending_priority=tuple(d.pending_priority))
        return encode_accept_action(dec, accept_slots(env.spec_))  # the env's slots (rebuild ruling 45)
