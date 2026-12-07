"""Stage B of the planner teacher (rebuild-learned-stack rulings 41, 42, 46, 47; notes/stage-b.md): the teacher decides
its investments under today's rule (one unit of a kind per order, one open order per kind) instead of playing
`k5_rf5x`'s gates.

A module of its own, not an edit of `rb_teacher.py`: that file is pinned whole by the teacher read's pre-registration
(`rb_prereg_teacher_v1`, "planner"), which has run. `build_plan_invest` is `rb_teacher.build_plan` copied with stage B's
rows (planned investment orders, working and max capacity as variables lifted by the investments made, the inventory
limit by the expansions made, the terminal value on working capacity at
the window's end); with `invest=None` it is the original's program (`tests/test_rb_teacher_invest.py` plays both and pins
the original's source hash, so an edit there fails until the copy is checked). `InvestTeacher` is the forecast teacher
with the plan's investments in place of the gates' toggles: `util` = the terminal value's path form x the producer's
trailing utilisation (the arm that decides), `path` = the path form alone (reported, T-hard only).

Upgrades and degradation (the review of 03f51735; ruling 48): degradation is ceil(d x max capacity), so an upgrade
adds d x `increases` of decay to every later cycle. In the window an upgrade made at tt takes d x `increases` x (tau -
tt - 1) off working capacity's bound at tau (the ceiling taken linear), in every arm. Past the sustainable max
(ceil(d x max) > `restores`) that decay is a debt restoration never returns; ruling 48 settles it with a rule, not a
price: `util` and `path` place no upgrade whose completion would take ceil(d x max) past `restores` (open upgrades
counted; a plan row, and a check on the action, `check_blocked`), and `debt` (T-hard, reported, never promoted) has no
such row. No arm pays a charge beyond the window. The terminal value counts end capacity only up to what the forecast's
last cycle needs of the producer (`capacity_need`, notes/stage-b.md 3b). The trailing utilisation is the plan's own work
at t over the producer's free capacity (the domain records no worked capacity), a stand-in for ruling 42's "the
producer's trailing utilisation" (a recorded deviation)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..env.spaces import ACTION_LOGIT_BOUND as B
from .rb_teacher import (EPS_BUY, EPS_LATE, RECIPE_DEPTH, SOLVER, TRAIL, W_INVESTMENT, GateOrder, Plan, Teacher, _buyer,
                         _investment_kind, _Lp, _makers, _round_per_buyer, fix_investments, forecast, realised)

INVEST = ("util", "path", "debt")  # ruling 48: `debt` = `util` without the sustainable-max row (T-hard, reported)
INVEST_KINDS = ("restoration", "upgrade", "inventory_expansion")
# rebuild ruling 50: the floored arms (EXP-0162 attempt 2): the restoration toggle is the plan's OR the present
# teacher's restoration gate in the same state (`k5_rf5x`'s), so the teacher never restores less than today's
FLOORED = {"utilg": "util", "pathg": "path"}
WANTED_MAX = 0.5  # the plan places an investment planned above one half; (0, WANTED_MAX] = wanted, not placed
LIFE_MAX = 200  # cycles of a capacity unit's life at most (degradation below 0.5% per cycle)


@dataclass
class InvestPlan(Plan):
    invest_now: set[tuple[str, str]] = field(default_factory=set)  # (producer, kind) placed at t
    util: dict[str, float] = field(default_factory=dict)  # producer -> planned work at t over its capacity
    invest_frac: dict[tuple[str, str], float] = field(default_factory=dict)  # (producer, kind) -> planned at t


@dataclass
class InvestSpec:
    """Stage B's inputs to the program: `util` (producer -> trailing utilisation in [0, 1]; 1 for the path form),
    `gamma` (the terminal value's discount), `hold` (ruling 48's sustainable-max row). No budget row: the domain spreads
    a producer's budget over whatever it asks under `spend_cutoff` (ADR-0066), so a budget is no cap on its asks
    (notes/stage-b.md §2; the A/B on shocked-258: 8,662 units with a budget row, 26,669 without)."""

    util: dict[str, float]
    gamma: float
    hold: bool = True  # ruling 48: no upgrade whose completion takes ceil(d x max) past `restores` (False: `debt`)


def content_factors(system: Any) -> dict[str, float]:
    """Units of each product one consumer unit contains along the recipe paths (the market view's derived-demand factor,
    ADR-0067): 1 for a consumer product, summed over the products it enters; the smallest over consumer products when
    a product enters several (the most consumer units one unit of it can serve)."""
    sheets: dict[str, Any] = {}
    for p in system.producing_agents.values():
        sheets.update(p.sheets)
    used = {i for sh in sheets.values() for i in sh.inputs}
    finals = sorted(x for x in sheets if x not in used)
    best: dict[str, float] = {}
    for y in finals:
        c = {y: 1.0}
        frontier = [y]
        while frontier:
            x = frontier.pop()
            for i, q in sheets[x].inputs.items():
                c[i] = c.get(i, 0.0) + c[x] * float(q)
                frontier.append(i)
        for x, v in c.items():
            best[x] = min(best.get(x, math.inf), v)
    return best


def content_by_final(system: Any) -> dict[str, dict[str, float]]:
    """Per consumer product y, the units of each product one unit of y contains along the recipe paths (1 for y)."""
    sheets: dict[str, Any] = {}
    for p in system.producing_agents.values():
        sheets.update(p.sheets)
    used = {i for sh in sheets.values() for i in sh.inputs}
    out: dict[str, dict[str, float]] = {}
    for y in sorted(x for x in sheets if x not in used):
        c = {y: 1.0}
        frontier = [y]
        while frontier:
            x = frontier.pop()
            for i, q in sheets[x].inputs.items():
                c[i] = c.get(i, 0.0) + c[x] * float(q)
                frontier.append(i)
        out[y] = c
    return out


def capacity_need(system: Any, m: str, ctype: str, demand: Mapping[tuple[str, int], float]) -> float:
    """The capacity of `ctype` the forecast's last cycle needs of `m`'s products (the derived demand of that cycle,
    ADR-0067, times each product's capacity per unit; every declarer's share counted whole, an upper bound): the end
    capacity the terminal value can count. notes/stage-b.md §3b."""
    if not demand:
        return 0.0
    last = max(c for _x, c in demand)
    per = content_by_final(system)
    p = system.producing_agents[m]
    need = 0.0
    for x in p.produces:
        if x not in p.sheets or not p.sheets[x].require.get(ctype, 0):
            continue
        dx = sum(q * per.get(y, {}).get(x, 0.0) for (y, c), q in demand.items() if c == last)
        need += float(p.sheets[x].require[ctype]) * dx
    return need


def _lam_life(system: Any, m: str, ctype: str, gamma: float, content: Mapping[str, float]) -> tuple[float, float, int]:
    """(lambda, the life sum, ceil(1 / d)) of `capacity_value`."""
    p = system.producing_agents[m]
    d = max(1e-9, p.degradation / 100.0)
    lam = max((1.0 / (float(p.sheets[x].require.get(ctype, 0)) * content[x]) for x in p.produces
               if x in p.sheets and p.sheets[x].require.get(ctype, 0) and content.get(x)), default=0.0)
    ell = min(LIFE_MAX, int(math.ceil(1.0 / d)))  # a producer that does not degrade: the life is capped
    return lam, sum((gamma * (1.0 - d)) ** j for j in range(1, ell + 1)), ell


def upgrades_held(p: Any, ctype: str, n_open: int = 0) -> int:
    """Ruling 48: how many more upgrades `p` can complete before ceil(d x max) passes `restores` (the domain's own
    arithmetic, `ProducingAgent.degradation_for`; `n_open` upgrade orders already open counted); 0 without a restoration
    of the type."""
    up, rs = p.upgrade, p.restoration
    if up is None or up.type != ctype or rs is None or rs.type != ctype:
        return 0
    n = 0
    while math.ceil(p.degradation * (p.max_capacities[ctype] + (n_open + n + 1) * up.increases) / 100) <= rs.restores:
        n += 1
        if n > 1000:
            break
    return n


def capacity_value(system: Any, m: str, ctype: str, gamma: float, content: Mapping[str, float]) -> float:
    """Stage B's terminal value of one unit of `m`'s working capacity of `ctype` at the window's end (notes/stage-b.md
    §3, ruling 42): the consumer units it serves per cycle when it binds, lambda = max over `m`'s products of
    1 / (capacity per unit x consumer content), times its expected life sum_{j=1..ceil(1/d)} (gamma (1 - d))^j, never
    cut at the episode's end; 0 when it makes nothing a consumer order contains."""
    lam, life, _ell = _lam_life(system, m, ctype, gamma, content)
    return lam * life


def _kinds(p: Any) -> list[tuple[str, Any, bool]]:
    return [("restoration", p.restoration, p.restoration_running), ("upgrade", p.upgrade, p.upgrade_running),
            ("inventory_expansion", p.inventory_expansion, p.inventory_expansion_running)]



def build_plan_invest(system: Any, horizon: int | None = None, gate_orders: Sequence[GateOrder] = (),
               demand: Mapping[tuple[str, int], float] | None = None, w_forecast: float = 0.5, gamma: float = 0.9,
               fixed_asks: Mapping[tuple[str, str], float] | None = None,
               ask_cap: Mapping[str, int] | None = None, invest: InvestSpec | None = None) -> InvestPlan:
    """The cycle's program, solved (scipy HiGHS). `gate_orders` = this cycle's investment orders of the gates,
    computed first (one unit each, window t ... t + TTL). Without `demand` it is the planner as first built
    (`visible`): horizon t ... t + `horizon` (default TTL), asks only at t. With `demand` ((product, cycle) ->
    quantity for cycles t + 1 ... t + H) each entry is a consumer order placed in its cycle, its unit weighing
    `w_forecast` x `gamma` ** (cycle - t - 1) against a real order's 1 (ruling 23.4), and asks may also be planned at
    t + 1 ... t + H (only those of t are placed). `fixed_asks` ((buyer, input) -> units) fixes this cycle's asks
    (`kbuy`). `ask_cap` (buyer -> units): every ask of one input placed in one cycle is at most the env's
    `max_replenish` (decode caps each input's ask there, ADR-0025). `invest` (stage B): planned investment orders
    replace the gates, working capacity and max capacity become variables lifted by the investments made, the inventory
    limit by the expansions made, and the terminal value on working
    capacity at the window's end (notes/stage-b.md; without it every row is today's)."""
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
    inv_orders: dict[tuple[str, str, int], str] = {}  # stage B: (producer, kind, placement cycle) -> planned order id
    if invest is not None:
        open_last: dict[tuple[str, str], int] = {}
        for o in opens:
            if o.kind == "investment" and o.inv is not None and o.buyer is not None:
                open_last[(o.buyer, o.inv)] = max(open_last.get((o.buyer, o.inv), t - 1), o.last)
        for m, p in sorted(P.items()):
            for kind, spec, running in _kinds(p):
                if spec is None:
                    continue
                start = open_last[(m, kind)] + 1 if (m, kind) in open_last else (t + 1 if running else t)
                for a in ask_cycles:
                    if a >= start:
                        inv_orders[(m, kind, a)] = oid = f"inv:{m}:{kind}:{a}"
                        opens.append(_Open(oid, spec.require, a + ttl, "investment", 1, m, a, 0.0, inv=kind))
    fixed_inv = fix_investments(system, t, taus, [(o.id, o.inv, o.product, o.q, o.first, o.last) for o in opens
                                                  if o.kind == "investment" and o.inv is not None
                                                  and not o.id.startswith("inv:")])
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
    made: dict[tuple[str, str, int], list[int]] = {}  # stage B: (buyer, kind, tau) -> investment work made at tau
    inv_cols: dict[tuple[str, str, int], list[int]] = {}
    if invest is not None:
        kind_of = {o.id: (o.buyer, o.inv) for o in opens if o.kind == "investment" and o.inv is not None}
        for (oid, _m, tau), c in work.items():
            if oid in kind_of and kind_of[oid][0] is not None:
                b, k = kind_of[oid]
                made.setdefault((b, k, tau), []).append(c)
        made_at: dict[tuple[str, str, int], list[tuple[int, int]]] = {}  # (m, kind, a) -> [(column, tau made)]
        for (m, kind, a), oid in inv_orders.items():
            made_at[(m, kind, a)] = [(c, tau) for (o2, _s, tau), c in work.items() if o2 == oid]
            inv_cols[(m, kind, a)] = [c for c, _tau in made_at[(m, kind, a)]]
        for (m, kind, cyc) in inv_orders:  # one open order per kind: an order placed at a and made at tau is open in
            terms = [(c, 1.0) for (mm, kk, a2), cs in made_at.items() if mm == m and kk == kind and a2 <= cyc
                     for c, tau in cs if tau >= cyc]  # a ... tau; the next can be placed at tau + 1
            if terms:
                lp.le(terms, 1.0)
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
    content = content_factors(system) if invest is not None else {}
    k_end: dict[tuple[str, str], int] = {}  # stage B: (producer, type) -> working capacity column at the window's end
    for m, p in sorted(P.items()):
        reserved = p.reserved_capacity()
        if invest is not None:  # stage B: K[tau] <= today's decay path + the restorations / upgrades made before tau,
            for ctype, cap in sorted(p.capacities.items()):  # K[tau] <= M[tau] (max capacity, lifted by upgrades)
                rspec, uspec = p.restoration, p.upgrade
                for tau in taus:
                    base = max(0.0, cap - (tau - t) * p.degradation_for(ctype))
                    kc, mc = lp.col(0.0), lp.col(0.0)
                    lift = [(c, -float(rspec.restores)) for tt in range(t, tau) for c in made.get((m, "restoration", tt), [])
                            if rspec is not None and rspec.type == ctype]
                    up = [(c, -float(uspec.increases)) for tt in range(t, tau) for c in made.get((m, "upgrade", tt), [])
                          if uspec is not None and uspec.type == ctype]
                    # the review of 03f51735 (form (i)): an upgrade made at tt lifts max capacity, so each cycle from
                    # tt + 2 on decays d x `increases` more (ceil(d x max), taken linear)
                    decay = [(c, float(p.degradation) / 100.0 * float(uspec.increases) * (tau - tt - 1))
                             for tt in range(t, tau - 1) for c in made.get((m, "upgrade", tt), [])
                             if uspec is not None and uspec.type == ctype]
                    lp.le([(kc, 1.0)] + lift + up + decay, base)
                    lp.equal([(mc, 1.0)] + up, float(p.max_capacities[ctype]))
                    lp.le([(kc, 1.0), (mc, -1.0)], 0.0)
                    terms = [(c, v * p.sheets[x].require.get(ctype, 0)) for x, c, v in by_m_tau.get((m, tau), [])
                             if x in p.sheets]
                    if terms:
                        lp.le(terms + [(kc, -1.0)], -float(reserved.get(ctype, 0) if tau == t else 0))
                    k_end[(m, ctype)] = kc
                # the terminal value counts end capacity up to what the forecast's last cycle needs of m (§3b): an
                # idle producer's added capacity is worth nothing at the window's end
                vk = lp.col(-invest.util.get(m, 1.0) * capacity_value(system, m, ctype, invest.gamma, content))
                lp.le([(vk, 1.0), (k_end[(m, ctype)], -1.0)], 0.0)
                lp.le([(vk, 1.0)], capacity_need(system, m, ctype, demand or {}))
                if invest.hold and uspec is not None and uspec.type == ctype:  # ruling 48: the sustainable-max row
                    ups = [(c, 1.0) for (mm, kind, _a), cs in inv_cols.items() if mm == m and kind == "upgrade"
                           for c in cs]
                    n_open = sum(1 for o in opens if o.kind == "investment" and o.inv == "upgrade" and o.buyer == m
                                 and not o.id.startswith("inv:"))
                    if ups:
                        lp.le(ups, float(upgrades_held(p, ctype, n_open)))
        for tau in (taus if invest is None else ()):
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
        ex = P[b].inventory_expansion
        if invest is not None and ex is not None:  # stage B: the limit grows by the expansions made before a
            terms += [(c, -float(ex.increases)) for tt in range(t, a) for c in made.get((b, "inventory_expansion", tt), [])]
        lp.le(terms, float(P[b].inventory_limit))
    plan = InvestPlan(cycle=t, variables=len(lp.cost), rows=len(lp.ub_rhs) + len(lp.eq_rhs),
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
            if invest is not None:  # stage B: the investments placed now (rounded: placed when planned above one half)
                for (m, kind, a), cs in inv_cols.items():
                    if a == t:  # ruling 50's report: the fraction planned now (placed above one half)
                        plan.invest_frac[(m, kind)] = sum(float(x[c]) for c in cs)
                    if a == t and sum(float(x[c]) for c in cs) > 0.5:
                        plan.invest_now.add((m, kind))
                        spec = dict((k, sp) for k, sp, _r in _kinds(P[m]))[kind]
                        plan.gated[(m, spec.require, kind)] = inv_orders[(m, kind, a)]
                for m, p in P.items():  # the share of its working capacity the plan works at t (utilisation)
                    used = sum(float(x[c]) * float(v) * sum(p.sheets[xx].require.values())
                               for xx, c, v in by_m_tau.get((m, t), []) if xx in p.sheets)
                    cap_t = max(1.0, float(sum(p.capacities.values())) - float(sum(p.reserved_capacity().values())))
                    plan.util[m] = min(1.0, used / cap_t)
    totals: dict[tuple[str, str], float] = {}
    for (b, i, _s), v in list(plan.buy_t.items()) + list(plan.buy_later.items()):
        totals[(b, i)] = totals.get((b, i), 0.0) + v
    plan.asks = _round_per_buyer(totals)
    plan.seconds = time.perf_counter() - t0
    return plan




class InvestTeacher(Teacher):
    """The forecast teacher deciding its investments (stage B). Its toggles come from the plan (`invest_now`); routing,
    accept and input asks as the forecast teacher's. Budgets recorded at each cycle's first producer turn."""

    def __init__(self, invest: str = "util", rule: str = "mean", horizon: int | None = None, w_forecast: float = 0.5,
                 gamma: float = 0.9, floor: bool = False) -> None:
        if invest not in INVEST:
            raise ValueError(f"unknown stage B arm {invest!r}, {INVEST}")
        if floor and invest == "debt":
            raise ValueError("ruling 50 floors `util` and `path` only")
        super().__init__(mode="forecast", rule=rule, horizon=horizon, w_forecast=w_forecast, gamma=gamma)
        self.invest = invest
        self.util_hist: dict[int, dict[str, float]] = {}  # cycle -> producer -> the plan's utilisation
        self.placed = {k: 0 for k in INVEST_KINDS}  # investment orders the plan placed, per kind (reported)
        self.check_blocked = 0  # ruling 48: upgrades the action check refused (the plan's row should leave none)
        self.floor = floor  # ruling 50: restoration = the plan's OR the present teacher's gate
        self.restore_src = {"plan": 0, "gate": 0, "both": 0}  # restoration toggles on, by source (floored arms)
        self.wanted = {k: 0 for k in INVEST_KINDS}  # investment orders planned at t in (0, 0.5]: wanted, not placed

    def reset(self) -> None:
        super().reset()
        self.util_hist = {}

    def _record(self, system: Any) -> None:
        t = system.cycle_counter
        if self.history and t <= max(self.history):
            self.util_hist = {}
        super()._record(system)

    def _invest_spec(self, system: Any, t: int) -> InvestSpec:
        """Stage B's inputs at t (ruling 42): each producer's trailing utilisation = the mean of the plan's own
        utilisation over the last TRAIL cycles, 1 before any (the path form: 1 always); ruling 48's row for the held
        arms. No budget (notes/stage-b.md §2)."""
        util: dict[str, float] = {}
        if self.invest in ("util", "debt"):
            past = [self.util_hist[c] for c in sorted(self.util_hist) if t - TRAIL <= c < t]
            for m in system.producing_agents:
                util[m] = min(1.0, sum(h.get(m, 0.0) for h in past) / len(past)) if past else 1.0
        else:
            util = {m: 1.0 for m in system.producing_agents}
        return InvestSpec(util=util, gamma=self.gamma, hold=self.invest != "debt")

    def plan(self, env: Any) -> InvestPlan:
        key = (id(env.system), env.system.cycle_counter)
        if self._key != key:
            system = env.system
            self._record(system)
            self._gate_actions, _gates = self._gates_first(env)  # the base action (inputs replaced, toggles replaced)
            t = system.cycle_counter
            if self.horizon < RECIPE_DEPTH + system.order_ttl:
                raise ValueError(f"H {self.horizon} < recipe depth + this world's order lifetime {system.order_ttl}")
            cap = None if env.spec_.replenish_bound == "headroom" else dict(env.spec_.max_replenish)
            demand = forecast(self.history, t, self.horizon, self.rule)
            self._plan = build_plan_invest(system, self.horizon, [], demand, self.w_forecast, self.gamma, None, cap,
                                           self._invest_spec(system, t))
            self.util_hist[t] = dict(self._plan.util)
            for _m, kind in self._plan.invest_now:
                self.placed[kind] += 1
            for (_m, kind), f in self._plan.invest_frac.items():
                if 1e-7 < f <= WANTED_MAX:
                    self.wanted[kind] += 1
            self._key = key
            self.solves.append({"cycle": self._plan.cycle, "status": self._plan.status, "seconds": self._plan.seconds,
                                "variables": self._plan.variables, "rows": self._plan.rows})
        assert self._plan is not None
        return self._plan  # type: ignore[return-value]

    def producing(self, env: Any, agent: str) -> np.ndarray:
        act = super().producing(env, agent)
        plan = self.plan(env)
        pid = env._role[agent][1]
        g = env.spec_.num_inputs
        pa = env.system.producing_agents[pid]
        for j, kind in enumerate(INVEST_KINDS):  # the plan's investments replace the gates' toggles
            on = (pid, kind) in plan.invest_now
            if on and kind == "upgrade" and self.invest != "debt" and pa.upgrade is not None and \
                    upgrades_held(pa, pa.upgrade.type) < 1:  # ruling 48's check on the action
                on = False
                self.check_blocked += 1
            if kind == "restoration" and self.floor:  # ruling 50: never fewer restorations than the present teacher
                gate = pa.restoration is not None and not pa.restoration_running and \
                    float(self._gate_actions[pid][g + j]) > 0
                if on or gate:
                    self.restore_src["both" if on and gate else ("plan" if on else "gate")] += 1
                on = on or gate
            act[g + j] = B if on else -B
        return act
