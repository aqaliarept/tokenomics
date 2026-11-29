"""The input-timing chain (add-input-timing-split design D2, D3; task 1.1): class B of the slack
read (F_B - F_A, `eval/slack_trace.py` D4) divided by when the missing input would have had to be
made, relative to the lost order's placement.

Four more bounds per episode, over a saved `slack-trace-v1` trace, between F_A and F_B (the
director's ruling of 2026-11-29, design D2):
- F_R1, bought after routing: an extra direct input of the lost product for a lost order placed in
  a is made in a + 1 .. last - 1 of the order's window (TTL 2: a + 1 only); deeper inputs from
  leftover stock only; stock within the inventory limit;
- F_R, bought when the order appeared: an extra direct input made in a .. last - 1 (TTL 2: a or
  a + 1); deeper inputs from leftover stock only; stock within the inventory limit;
- F_RX, with demand visible upstream: as F_R, at every level of the recipe;
- F_L, made ahead within the stock limit: F_B's program (inputs made in any earlier cycle) plus
  the inventory-limit rows.
They nest F_A <= F_R1 <= F_R <= F_RX <= F_L <= F_B, and class B divides into B1 = F_R1 - F_A
(bought after routing), B2 = F_R - F_R1 (bought when the order appeared), B2x = F_RX - F_R (a
deeper input made in the order's first cycles, by a producer that cannot see the demand today),
B3 = F_L - F_RX (made ahead within the limit), B4 = F_B - F_L (made ahead beyond it).

`eval/slack_trace.py` is pinned by pre-registration v30 and is not edited: this module reuses its
buckets (`lost_buckets`), offer (`_offer`), program record (`_SlackLp`), solver (`SOLVER`) and
tolerance (`NEST_TOL`). F_A, F_B and F_L are built by `_aggregate_program`, a copy of
`slack_trace._program` that also returns its variable maps (so the limit rows can be added); with
no limit rows it builds the identical program (tested). F_R1, F_R and F_RX are built by
`_tied_program`, whose extra production is indexed by the lost-demand bucket it serves (the tie of
an input to its order). F_R1 / F_R / F_RX differ only in `MAKE_OFFSET` and `LEVELS`. Settled
details: notes/1.1.md and notes/1.2.md of the change.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from . import slack_trace as stc
from .slack_trace import (DELIVERIES_COLUMNS, F_A, F_B, NEST_TOL, OPTIMAL, PRODUCER_CYCLE_COLUMNS,
                          SOLVER, STOCK_COLUMNS, UNSOLVED, BoundResult, LostBucket)

F_R1, F_R, F_RX, F_L = "F_R1", "F_R", "F_RX", "F_L"
CHAIN = (F_A, F_R1, F_R, F_RX, F_L, F_B)  # the fixed chain order (design D2)
# SUB_CLASSES[i] = CHAIN[i + 1] - CHAIN[i] on the chain made monotone
SUB_CLASSES = ("B1", "B2", "B2x", "B3", "B4")
# D4 (director 2026-11-29, after 1.2): WITHIN_WINDOW = the inputs could all have been made after the
# order appeared (the deciding share w); REACTIVE = reactive under today's observations (r, reported
# only); ANTICIPATION = made before the order existed (against demand persistence, reported)
WITHIN_WINDOW, REACTIVE, ANTICIPATION = ("B1", "B2", "B2x"), ("B1", "B2"), ("B3", "B4")
# First cycle an extra input for a bucket placed in a may be made, as an offset from a (D2);
# the last is the window's last cycle - 1 (an input made in t is usable from t + 1).
MAKE_OFFSET = {F_R1: 1, F_R: 0, F_RX: 0}
# Which recipe levels may be made extra in the make cycles: the lost product's direct inputs only
# (deeper inputs from leftover stock), or every level (D2, director 2026-11-29)
DIRECT, ALL_LEVELS = "direct", "all"
LEVELS = {F_R1: DIRECT, F_R: DIRECT, F_RX: ALL_LEVELS}
TIED = tuple(MAKE_OFFSET)
LIMITED = (F_R1, F_R, F_RX, F_L)  # the bounds with inventory-limit rows

Key3 = tuple[str, int, int]


@dataclass
class TimingResult:
    lost: int
    bounds: dict[str, BoundResult]  # every bound of CHAIN
    sub_classes: dict[str, float] | None  # None when a bound is unsolved or a D3 check failed
    class_b: float | None  # F_B - F_A on the chain made monotone (slack_trace.slack_classes' B)
    problems: list[str] = field(default_factory=list)  # D3 misses: any entry = run invalid
    # producer-cycles whose recorded stock after deliveries exceeds the recorded limit (the row's
    # room is then 0); reported, never a problem
    limit_excess: list[str] = field(default_factory=list)


# --- shared pieces ---


def _declared_sheets(trace: Mapping[str, Any]) -> dict[tuple[str, int], tuple[dict[str, int],
                                                                            dict[int, int]]]:
    """(producer, product) -> (need per type, inputs per unit), declared products only."""
    sheets: dict[tuple[str, int], tuple[dict[str, int], dict[int, int]]] = {}
    for pid, v in trace["producers"].items():
        declared = {int(x) for x in v["produces"]}
        for x, need, inputs in v["sheets"]:
            if int(x) in declared:
                sheets[(str(pid), int(x))] = ({str(t): int(n) for t, n in need.items()},
                                              {int(i): int(n) for i, n in inputs})
    return sheets


def _stock(trace: Mapping[str, Any]) -> dict[Key3, int]:
    si = {k: i for i, k in enumerate(STOCK_COLUMNS)}
    return {(str(r[si["producer"]]), int(r[si["product"]]), int(r[si["cycle"]])):
            int(r[si["units"]]) for r in trace["stock"]}


def limit_room(trace: Mapping[str, Any]) -> tuple[dict[tuple[str, int], float], list[str]]:
    """Per (producer, cycle) with a limit (> 0; 0 = none, `ProducingAgentConfig.inventory_limit`):
    the room for extra stock = recorded limit - recorded stock after that cycle's deliveries (the
    `stock` rows after `produce` plus the `deliveries` rows: the inventory held into the next
    decision, which `ProducingAgent.headroom` counts). A negative room is reported and read as 0."""
    pc = {k: i for i, k in enumerate(PRODUCER_CYCLE_COLUMNS)}
    held: dict[tuple[str, int], int] = {}
    si = {k: i for i, k in enumerate(STOCK_COLUMNS)}
    for r in trace["stock"]:
        key = (str(r[si["producer"]]), int(r[si["cycle"]]))
        held[key] = held.get(key, 0) + int(r[si["units"]])
    di = {k: i for i, k in enumerate(DELIVERIES_COLUMNS)}
    for r in trace.get("deliveries", ()):
        key = (str(r[di["producer"]]), int(r[di["cycle"]]))
        held[key] = held.get(key, 0) + int(r[di["units"]])
    room: dict[tuple[str, int], float] = {}
    excess: list[str] = []
    for r in trace["producer_cycles"]:
        limit = int(r[pc["inventory_limit"]])
        if limit <= 0:
            continue
        key = (str(r[pc["producer"]]), int(r[pc["cycle"]]))
        left = limit - held.get(key, 0)
        if left < 0:
            excess.append(f"cycle {key[1]} producer {key[0]}: stock {held.get(key, 0)} > limit "
                          f"{limit}")
        room[key] = float(max(0, left))
    return room, excess


def _col(lp: stc._SlackLp, cost: float, lo: float | None, hi: float | None) -> int:
    lp.cost.append(cost)
    lp.bounds.append((lo, hi))
    lp.n += 1
    return lp.n - 1


def _ub_row(lp: stc._SlackLp, rhs: float) -> int:
    lp.ub_rhs.append(rhs)
    return len(lp.ub_rhs) - 1


def _eq_row(lp: stc._SlackLp) -> int:
    lp.n_eq += 1
    return lp.n_eq - 1


# --- F_A, F_B, F_L: slack_trace's program, with its variable maps and the limit rows ---


@dataclass
class _Aggregate:
    lp: stc._SlackLp
    g: dict[Key3, int]  # (assembler, input, cycle) -> shortfall column
    w: dict[Key3, int]  # (assembler, input, cycle) -> extra delivery at the end of the cycle


def _aggregate_program(trace: Mapping[str, Any], name: str, limit: bool) -> _Aggregate:
    """`slack_trace._program(trace, name)` line for line (same columns and rows in the same
    order), returning the g / w maps; `limit` appends the inventory-limit rows (F_L)."""
    played = stc.played_cycles(trace)
    last = played[-1]
    buckets = stc.lost_buckets(trace)
    offer, outage = stc._offer(trace, name)
    extra_inputs = stc.EXTRA_INPUTS[name]
    sheets = _declared_sheets(trace)
    wanted: dict[int, set[int]] = {}
    for b in buckets:
        wanted.setdefault(b.product, set()).update(range(b.first, b.last + 1))
    if extra_inputs:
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
    stock = _stock(trace)

    lp = stc._SlackLp(0, [], [], [], [], [], 0)
    z: dict[tuple[str, int, int], int] = {}
    for (m, x), (need, _) in sorted(sheets.items()):
        for t in sorted(wanted.get(x, ())):
            if (m, t) in outage or any(n > 0 and offer.get((m, ty, t), 0) <= 0
                                       for ty, n in need.items()):
                continue
            z[(m, x, t)] = _col(lp, 0.0, 0.0, None)
    cap_rows: dict[tuple[str, str, int], int] = {}
    for (m, x, t), j in z.items():
        for ty, n in sheets[(m, x)][0].items():
            if n > 0:
                key = (m, ty, t)
                if key not in cap_rows:
                    cap_rows[key] = _ub_row(lp, float(offer[key]))
                lp.ub.append((cap_rows[key], j, float(n)))
    bal: dict[tuple[int, int], int] = {}

    def balance(x: int, t: int) -> int:
        if (x, t) not in bal:
            bal[(x, t)] = _ub_row(lp, 0.0)
        return bal[(x, t)]

    for (m, x, t), j in z.items():
        lp.ub.append((balance(x, t), j, -1.0))
    made = {(x, t) for (_, x, t) in z}
    for b in buckets:
        cols = [_col(lp, -1.0, 0.0, None) for t in range(b.first, b.last + 1)
                if (b.product, t) in made]
        ts = [t for t in range(b.first, b.last + 1) if (b.product, t) in made]
        if not cols:
            continue
        d = _ub_row(lp, float(b.lost))
        for j, t in zip(cols, ts):
            lp.ub.append((d, j, 1.0))
            lp.ub.append((balance(b.product, t), j, 1.0))
    uses: dict[tuple[str, int], dict[int, list[tuple[int, float]]]] = {}
    for (m, y, t), j in z.items():
        for i, n in sheets[(m, y)][1].items():
            uses.setdefault((m, i), {}).setdefault(t, []).append((j, float(n)))
    gmap: dict[Key3, int] = {}
    wmap: dict[Key3, int] = {}
    for (k, i), by_t in sorted(uses.items()):
        made_at = [t for t in played if (i, t) in made] if extra_inputs else []
        first = min([*by_t, *made_at])
        prev_g: int | None = None
        prev_w: int | None = None
        for t in (c for c in played if c >= first):
            g = _col(lp, 0.0, None, float(stock.get((k, i, t), 0)))
            gmap[(k, i, t)] = g
            e = _eq_row(lp)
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
                prev_w = _col(lp, 0.0, 0.0, None)
                wmap[(k, i, t)] = prev_w
                lp.ub.append((balance(i, t), prev_w, 1.0))
    if limit:
        _aggregate_limit_rows(trace, lp, gmap, wmap)
    return _Aggregate(lp, gmap, wmap)


def _aggregate_limit_rows(trace: Mapping[str, Any], lp: stc._SlackLp, gmap: Mapping[Key3, int],
                          wmap: Mapping[Key3, int]) -> None:
    """Per (k, t) with a limit, from k's first extra delivery on: the extra stock held after the
    cycle's deliveries, sum_i (w[k, i, t] - g[k, i, t]) (g = extra use to t minus extra deliveries
    before t), fits the room. Before k's first extra delivery the extra stock is -g <= 0."""
    room, _ = limit_room(trace)
    first_w: dict[str, int] = {}
    for (k, _, t) in wmap:
        first_w[k] = min(first_w.get(k, t), t)
    terms: dict[tuple[str, int], list[tuple[int, float]]] = {}
    for (k, i, t), g in gmap.items():
        if k in first_w and t >= first_w[k]:
            terms.setdefault((k, t), []).append((g, -1.0))
            if (k, i, t) in wmap:
                terms[(k, t)].append((wmap[(k, i, t)], 1.0))
    for key in sorted(terms):
        if key not in room:
            continue
        r = _ub_row(lp, room[key])
        for j, c in terms[key]:
            lp.ub.append((r, j, c))


# --- F_R1, F_R, F_RX: extra production tied to the bucket it serves ---


def _closure(x: int, inputs_of: Mapping[int, set[int]]) -> set[int]:
    seen: set[int] = set()
    todo = list(inputs_of.get(x, ()))
    while todo:
        i = todo.pop()
        if i in seen:
            continue
        seen.add(i)
        todo += inputs_of.get(i, ())
    return seen


def _tied_program(trace: Mapping[str, Any], name: str) -> stc._SlackLp:
    """F_R1 / F_R / F_RX (design D2). Per bucket b (lost units of one product placed in cycle a):
    - z[b, m, y, t] extra units of y made by m in t: the lost product in b's window, an input in
      b's make cycles a + MAKE_OFFSET .. b.last - 1 (a direct input of the lost product for F_R1 /
      F_R, any level of its recipe for F_RX: `LEVELS`; m declares y, not in outage, every needed
      type offered); capacity rows (free capacity) shared by all buckets;
    - a[b, t] extra consumer units; balance per (b, y, t): a + sum_k w <= sum_m z;
    - w[b, k, i, t] extra units of i delivered to k at the end of t, usable from t + 1, and only by
      b's own use at k (T[b, k, i, s] <= b's use of i at k in s; cumulative T <= deliveries before
      s; every delivery used); so an input made for b serves no other order; for F_R1 / F_R only
      the lost product's own assembly may use a delivery (a direct input that is also an input of
      another direct input, a diamond, feeds that other input from leftover stock only);
    - the rest of b's use, U - T, draws on k's recorded leftover stock, shared by all buckets and
      never refilled: per (k, i) at each use cycle s, g_s = g_prev + sum_b (U - T) <= the least
      recorded stock of every cycle >= s (nothing that actually ran loses its inputs);
    - inventory limit per (k, t): extra stock held after t's deliveries, sum_b,i (deliveries to t
      - T to t) - sum_i g at t, fits `limit_room`."""
    played = stc.played_cycles(trace)
    buckets = stc.lost_buckets(trace)
    offer, outage = stc._offer(trace, F_A)  # free capacity
    off = MAKE_OFFSET[name]
    levels = LEVELS[name]
    sheets = _declared_sheets(trace)
    inputs_of: dict[int, set[int]] = {}
    for (_, y), (_, inputs) in sheets.items():
        inputs_of.setdefault(y, set()).update(inputs)
    stock = _stock(trace)
    lp = stc._SlackLp(0, [], [], [], [], [], 0)

    z: dict[tuple[int, str, int, int], int] = {}
    windows: list[list[int]] = []
    makes: list[list[int]] = []
    closures: list[set[int]] = []
    for bi, b in enumerate(buckets):
        window = [t for t in played if b.first <= t <= b.last]
        make = [t for t in played if b.placement + off <= t <= b.last - 1]
        closure = (_closure(b.product, inputs_of) if levels == ALL_LEVELS
                   else set(inputs_of.get(b.product, ())))
        windows.append(window)
        makes.append(make)
        closures.append(closure)
        wanted: dict[int, set[int]] = {b.product: set(window)}
        for i in closure:
            wanted.setdefault(i, set()).update(make)
        for (m, y), (need, _) in sorted(sheets.items()):
            for t in sorted(wanted.get(y, ())):
                if (m, t) in outage or any(n > 0 and offer.get((m, ty, t), 0) <= 0
                                           for ty, n in need.items()):
                    continue
                z[(bi, m, y, t)] = _col(lp, 0.0, 0.0, None)
    cap_rows: dict[tuple[str, str, int], int] = {}
    for (bi, m, y, t), j in z.items():
        for ty, n in sheets[(m, y)][0].items():
            if n > 0:
                key = (m, ty, t)
                if key not in cap_rows:
                    cap_rows[key] = _ub_row(lp, float(offer[key]))
                lp.ub.append((cap_rows[key], j, float(n)))
    bal: dict[tuple[int, int, int], int] = {}

    def balance(bi: int, y: int, t: int) -> int:
        if (bi, y, t) not in bal:
            bal[(bi, y, t)] = _ub_row(lp, 0.0)
        return bal[(bi, y, t)]

    for (bi, m, y, t), j in z.items():
        lp.ub.append((balance(bi, y, t), j, -1.0))
    made = {(bi, y, t) for (bi, _, y, t) in z}
    for bi, b in enumerate(buckets):
        ts = [t for t in windows[bi] if (bi, b.product, t) in made]
        if not ts:
            continue
        d = _ub_row(lp, float(b.lost))
        for t in ts:
            j = _col(lp, -1.0, 0.0, None)
            lp.ub.append((d, j, 1.0))
            lp.ub.append((balance(bi, b.product, t), j, 1.0))
    # b's use of input i at assembler k in cycle s: every use (`uses`) and the uses an extra
    # delivery may serve (`tie_uses`): every use at ALL_LEVELS; in DIRECT mode only the lost
    # product's own assembly (director 2026-11-29: "direct inputs of the lost product only"), so
    # in a diamond recipe a direct input made extra never feeds another input's assembly, which
    # draws on leftover stock (review round 1)
    uses: dict[tuple[int, str, int], dict[int, list[tuple[int, float]]]] = {}
    tie_uses: dict[tuple[int, str, int], dict[int, list[tuple[int, float]]]] = {}
    for (bi, m, y, t), j in z.items():
        for i, n in sheets[(m, y)][1].items():
            uses.setdefault((bi, m, i), {}).setdefault(t, []).append((j, float(n)))
            if levels == ALL_LEVELS or y == buckets[bi].product:
                tie_uses.setdefault((bi, m, i), {}).setdefault(t, []).append((j, float(n)))
    leftover: dict[tuple[str, int], dict[int, list[tuple[int, float]]]] = {}  # U - T terms
    held: dict[tuple[str, int], list[tuple[int, float]]] = {}  # (k, t) -> extra stock terms
    for (bi, k, i), by_s in sorted(uses.items()):
        tie_s = tie_uses.get((bi, k, i), {})
        w: dict[int, int] = {}
        if i in closures[bi]:
            for t in makes[bi]:
                if (bi, i, t) in made and any(s > t for s in tie_s):
                    w[t] = _col(lp, 0.0, 0.0, None)
                    lp.ub.append((balance(bi, i, t), w[t], 1.0))
        tied: dict[int, int] = {}
        for s in sorted(by_s):
            terms = leftover.setdefault((k, i), {}).setdefault(s, [])
            terms += by_s[s]
            if s not in tie_s or not any(t < s for t in w):
                continue
            tc = _col(lp, 0.0, 0.0, None)
            tied[s] = tc
            terms.append((tc, -1.0))
            r = _ub_row(lp, 0.0)  # T <= U (the uses a delivery may serve)
            lp.ub.append((r, tc, 1.0))
            for j, n in tie_s[s]:
                lp.ub.append((r, j, -n))
            r = _ub_row(lp, 0.0)  # T to s <= deliveries before s
            for s2, c in tied.items():
                lp.ub.append((r, c, 1.0))
            for t, c in w.items():
                if t < s:
                    lp.ub.append((r, c, -1.0))
        if not w:
            continue
        e = _eq_row(lp)  # every tied delivery is used (WLOG: an unused one only takes room)
        for c in w.values():
            lp.eq.append((e, c, 1.0))
        for c in tied.values():
            lp.eq.append((e, c, -1.0))
        for t in range(min(w), max(tied)):  # extra stock held after t's deliveries
            if t not in played:
                continue
            terms_t = held.setdefault((k, t), [])
            terms_t += [(c, 1.0) for t2, c in w.items() if t2 <= t]
            terms_t += [(c, -1.0) for s2, c in tied.items() if s2 <= t]
    gcols: dict[tuple[str, int], list[tuple[int, int]]] = {}  # (k, i) -> [(cycle, g column)]
    for (k, i), by_s in sorted(leftover.items()):
        prev: int | None = None
        for s in sorted(by_s):
            least = min(stock.get((k, i, t), 0) for t in played if t >= s)
            g = _col(lp, 0.0, None, float(least))
            e = _eq_row(lp)
            lp.eq.append((e, g, 1.0))
            if prev is not None:
                lp.eq.append((e, prev, -1.0))
            for j, n in by_s[s]:
                lp.eq.append((e, j, -n))
            gcols.setdefault((k, i), []).append((s, g))
            prev = g
    room, _ = limit_room(trace)
    for (k, t), terms in sorted(held.items()):
        if (k, t) not in room:
            continue
        r = _ub_row(lp, room[(k, t)])
        for j, c in terms:
            lp.ub.append((r, j, c))
        for (k2, _), gs in gcols.items():
            if k2 != k:
                continue
            latest = [g for s, g in gs if s <= t]
            if latest:
                lp.ub.append((r, latest[-1], -1.0))
    return lp


# --- solving and the chain ---


def program(trace: Mapping[str, Any], name: str) -> stc._SlackLp:
    """The program of one bound of CHAIN."""
    if name in TIED:
        return _tied_program(trace, name)
    if name == F_L:
        return _aggregate_program(trace, F_B, limit=True).lp
    if name in (F_A, F_B):
        return _aggregate_program(trace, name, limit=False).lp
    raise ValueError(f"unknown timing bound {name}")


def solve(trace: Mapping[str, Any], name: str) -> BoundResult:
    """One bound of CHAIN, solved as `slack_trace.solve_bound` solves its programs (same solver
    call); an unsolved program is reported, never raised."""
    if not stc.lost_buckets(trace):
        return BoundResult(name, 0.0, OPTIMAL, "no lost units", 0, 0, 0, 0.0)
    try:
        from scipy.optimize import linprog
        from scipy.sparse import coo_matrix
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError("timing bounds need scipy: pip install -e .[lp]") from exc
    t0 = time.perf_counter()
    lp = program(trace, name)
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


def chain_problems(values: Mapping[str, float | None], lost: float,
                   tol: float = NEST_TOL) -> list[str]:
    """0 <= F_A <= F_R1 <= F_R <= F_RX <= F_L <= F_B <= lost, each within tol * max(1, lost)
    (D3)."""
    eps = tol * max(1.0, float(lost))
    chain = [("0", 0.0)] + [(n, values[n]) for n in CHAIN] + [("lost", float(lost))]
    out = []
    for (a, va), (b, vb) in zip(chain, chain[1:]):
        if va is None or vb is None:
            continue
        if vb < va - eps:
            out.append(f"timing chain does not nest: {b} {vb} < {a} {va} (tolerance {eps})")
    return out


def sub_classes(values: Mapping[str, float], lost: float) -> dict[str, float]:
    """SUB_CLASSES on the chain made monotone: F_A and F_B exactly as `slack_trace.slack_classes`
    makes them (so the sub-classes sum to its class B), each middle bound clamped between them and
    run through a running max; on a nesting chain this moves no value by more than the
    tolerance."""
    lo = min(float(lost), max(0.0, float(values[F_A])))
    hi = min(float(lost), max(lo, float(values[F_B])))
    prev, out = lo, {}
    for n, cls in zip(CHAIN[1:-1], SUB_CLASSES[:-1]):
        v = min(hi, max(prev, float(values[n])))
        out[cls] = v - prev
        prev = v
    out[SUB_CLASSES[-1]] = hi - prev
    return out


def timing_bounds(trace: Mapping[str, Any], recorded: Mapping[str, float] | None = None,
                  tol: float = NEST_TOL) -> TimingResult:
    """The six bounds of CHAIN, D3's checks and the five sub-classes of one episode's trace.
    `recorded` (EXP-0140's row): F_A and F_B, optionally the class "B"; each re-solved bound must
    equal its record within tol * max(1, lost), and the sub-classes must sum to the recorded
    class B (F_B - F_A when "B" is absent) within the same tolerance. Any miss -> `problems`."""
    lost = stc.lost_units(trace)
    eps = tol * max(1.0, float(lost))
    problems: list[str] = []
    if "producer_cycles" not in trace:
        problems.append("trace has no producer_cycles: the inventory limit is unknown")
        return TimingResult(lost, {}, None, None, problems)
    _, excess = limit_room(trace)
    bounds = {n: solve(trace, n) for n in CHAIN}
    problems += [f"{n} unsolved: {b.message}" for n, b in bounds.items() if b.status != OPTIMAL]
    values = {n: b.value for n, b in bounds.items()}
    problems += chain_problems(values, lost, tol)
    if recorded is not None:
        for n in (F_A, F_B):
            v = values[n]
            if v is not None and abs(v - float(recorded[n])) > eps:
                problems.append(f"{n} not reproduced: {v} != recorded {recorded[n]} "
                                f"(tolerance {eps})")
    if problems:
        return TimingResult(lost, bounds, None, None, problems, excess)
    vals = {n: float(v) for n, v in values.items() if v is not None}
    subs = sub_classes(vals, lost)
    lo = min(float(lost), max(0.0, vals[F_A]))
    class_b = min(float(lost), max(lo, vals[F_B])) - lo  # slack_classes' B on these values
    want = class_b
    if recorded is not None:
        want = float(recorded["B"]) if "B" in recorded else \
            float(recorded[F_B]) - float(recorded[F_A])
    if abs(sum(subs.values()) - want) > eps:
        problems.append(f"sub-classes sum {sum(subs.values())} != class B {want} "
                        f"(tolerance {eps})")
        return TimingResult(lost, bounds, None, class_b, problems, excess)
    return TimingResult(lost, bounds, subs, class_b, problems, excess)


def lp_size(trace: Mapping[str, Any], name: str) -> tuple[int, int, int]:
    """(variables, rows, nonzeros) of one bound's program (the size rule's input)."""
    if not stc.lost_buckets(trace):
        return 0, 0, 0
    lp = program(trace, name)
    return lp.n, len(lp.ub_rhs) + lp.n_eq, len(lp.ub) + len(lp.eq)


__all__ = ["ALL_LEVELS", "ANTICIPATION", "CHAIN", "DIRECT", "F_L", "F_R",
           "F_R1", "F_RX", "LEVELS", "LIMITED", "LostBucket", "MAKE_OFFSET", "REACTIVE",
           "SUB_CLASSES", "TIED", "TimingResult", "WITHIN_WINDOW", "chain_problems",
           "limit_room", "lp_size", "program", "solve", "sub_classes", "timing_bounds"]
