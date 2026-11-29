"""The input-timing chain (add-input-timing-split design D2 / D3, tasks 1.1 and 1.2's amendment) on
hand-built traces.

Products: 1 primal; 2 = 1 x 3; 3 primal; 4 = 1 x 5; 5 = 1 x 6; 6 primal; 7 primal (filler stock);
8 = 1 x 9; 10 = 1 x 11; 12 = 1 x 13; 9, 11, 13 primal. One capacity type "c", one unit of it
per unit of every product. TTL 2: an order placed in a may be delivered in a .. a + 2.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

pytest.importorskip("scipy")

from tokenomics.eval import slack_timing as stm  # noqa: E402
from tokenomics.eval import slack_trace as stc  # noqa: E402

SHEETS = {1: [], 2: [[3, 1]], 3: [], 4: [[5, 1]], 5: [[6, 1]], 6: [], 7: [], 8: [[9, 1]], 9: [],
          10: [[11, 1]], 11: [], 12: [[13, 1]], 13: []}
CYC = (1, 2, 3, 4)


def cap_rows(pid: str, cycles: Sequence[int], worked: int | dict[int, int] = 0,
             cap: int = 10) -> list[list[Any]]:
    """Capacity rows; `worked` per cycle (a dict) or for every cycle; free = cap - worked."""
    def w(t: int) -> int:
        return worked.get(t, 10) if isinstance(worked, dict) else worked
    return [[t, pid, "c", cap, cap, w(t), 0, 0, 0, cap - w(t), False] for t in cycles]


def make_trace(produces: dict[str, list[int]], capacity: list[list[Any]],
               lost: Sequence[tuple[int, int, int]],
               stock: Sequence[tuple[int, str, int, int]] = (),
               limits: dict[str, int] | None = None, ttl: int = 2) -> dict[str, Any]:
    """`lost` = (product, placement, lost units); `stock` = (cycle, producer, product, units)
    after `produce`; `limits` = inventory limit per producer (default 10; 0 = none)."""
    cycles = sorted({r[0] for r in capacity})
    sheets = [[x, {"c": 1}, [list(i) for i in SHEETS[x]]] for x in sorted(SHEETS)]
    producers = {pid: {"produces": sorted(xs), "sheets": sheets} for pid, xs in produces.items()}
    limits = limits or {}
    pcs = [[t, pid, "auction", False, limits.get(pid, 10), 0, 0] for pid in produces for t in cycles]
    tr = {"format": stc.TRACE_FORMAT, "ttl": ttl, "cycles": len(cycles), "producers": producers,
          "capacity": capacity, "producer_cycles": pcs, "stock": [list(s) for s in stock],
          "deliveries": [], "lost": [[f"o{n}", x, p, p + ttl, q, q] for n, (x, p, q) in
                                     enumerate(lost)], "problems": []}
    assert stc.capacity_problems(tr) == []
    return tr


def check(tr: dict[str, Any]) -> stm.TimingResult:
    """Every bound optimal, D3's checks pass, F_A / F_B / class B equal slack_trace's."""
    ref = stc.slack_bounds(tr)
    assert ref.problems == [] and ref.classes is not None
    rec = {stc.F_A: ref.bounds[stc.F_A].value, stc.F_B: ref.bounds[stc.F_B].value,
           "B": ref.classes["B"]}
    res = stm.timing_bounds(tr, recorded=rec)  # type: ignore[arg-type]
    assert res.problems == [], res.problems
    assert all(b.status == stc.OPTIMAL for b in res.bounds.values())
    assert res.sub_classes is not None and min(res.sub_classes.values()) >= 0
    assert sum(res.sub_classes.values()) == pytest.approx(ref.classes["B"], abs=1e-9)
    for n, b in res.bounds.items():
        assert stm.lp_size(tr, n) == (b.variables, b.rows, b.nonzeros)
    return res


def chain(res: stm.TimingResult) -> dict[str, float]:
    return {n: round(float(res.bounds[n].value), 6) for n in stm.CHAIN}  # type: ignore[arg-type]


def subs(res: stm.TimingResult) -> dict[str, float]:
    assert res.sub_classes is not None
    return {k: round(v, 6) for k, v in res.sub_classes.items()}


# --- one trace per sub-class in isolation ---


def trace_b1() -> dict[str, Any]:  # input makeable only in the order's second cycle
    rows = cap_rows("a", CYC, {3: 5, 4: 5}) + cap_rows("u", CYC, {2: 5})
    return make_trace({"a": [2], "u": [3]}, rows, [(2, 1, 4)])


def trace_b2() -> dict[str, Any]:  # input makeable only in the order's first cycle
    rows = cap_rows("a", CYC, {2: 5, 3: 5}) + cap_rows("u", CYC, {1: 5})
    return make_trace({"a": [2], "u": [3]}, rows, [(2, 1, 4)])


def trace_b3(limit: int = 10, filler: int = 0) -> dict[str, Any]:
    """Order placed in 2; the input makeable only in 1, before the order existed. `filler` units
    of product 7 sit in the assembler's stock every cycle, against its inventory limit."""
    rows = cap_rows("a", CYC, {2: 5, 3: 5, 4: 5}) + cap_rows("u", CYC, {1: 5})
    stock = [(t, "a", 7, filler) for t in CYC] if filler else []
    return make_trace({"a": [2], "u": [3]}, rows, [(2, 2, 4)], stock=stock, limits={"a": limit})


def trace_b4() -> dict[str, Any]:  # as B3, but the assembler's stock fills its limit
    return trace_b3(limit=3, filler=3)


def trace_b2x() -> dict[str, Any]:
    """4 <- 5 <- 6, order placed in 1: only a deeper input made in the order's first cycle
    recovers it (6 made in 1, 5 in 2, 4 assembled in 3). F_R makes direct inputs only (5, in 1
    or 2, needs 6 from leftover stock: none); F_RX makes every level (director 2026-11-29)."""
    rows = (cap_rows("a", CYC, {3: 5}) + cap_rows("u", CYC, {2: 5})
            + cap_rows("v", CYC, {1: 5}))
    return make_trace({"a": [4], "u": [5], "v": [6]}, rows, [(4, 1, 3)])


@pytest.mark.parametrize("build,cls", [(trace_b1, "B1"), (trace_b2, "B2"), (trace_b3, "B3"),
                                       (trace_b4, "B4")])
def test_each_sub_class_in_isolation(build: Any, cls: str) -> None:
    res = check(build())
    assert subs(res) == {c: (4.0 if c == cls else 0.0) for c in stm.SUB_CLASSES}
    assert res.class_b == pytest.approx(4.0)


def test_the_chain_values_of_the_isolated_sub_classes() -> None:
    names = stm.CHAIN
    assert chain(check(trace_b1())) == dict(zip(names, (0, 4, 4, 4, 4, 4)))
    assert chain(check(trace_b2())) == dict(zip(names, (0, 0, 4, 4, 4, 4)))
    assert chain(check(trace_b2x())) == dict(zip(names, (0, 0, 0, 3, 3, 3)))
    assert chain(check(trace_b3())) == dict(zip(names, (0, 0, 0, 0, 4, 4)))
    assert chain(check(trace_b4())) == dict(zip(names, (0, 0, 0, 0, 0, 4)))


def test_b2x_in_isolation_a_deeper_input_made_in_the_first_cycle() -> None:
    res = check(trace_b2x())
    assert subs(res) == {c: (3.0 if c == "B2x" else 0.0) for c in stm.SUB_CLASSES}
    assert res.class_b == pytest.approx(3.0)
    # the deeper input in leftover stock: the direct input made in 2 (after routing) suffices,
    # B1 then, not B2x
    tr = trace_b2x()
    tr["stock"] = [[t, "u", 6, 3] for t in CYC]
    assert subs(check(tr)) == {c: (3.0 if c == "B1" else 0.0) for c in stm.SUB_CLASSES}


def test_the_inventory_limit_counts_recorded_stock_and_zero_means_none() -> None:
    # room 4 - 2 = 2: two units held ahead fit, two do not
    assert subs(check(trace_b3(limit=4, filler=2))) == {"B1": 0, "B2": 0, "B2x": 0, "B3": 2,
                                                         "B4": 2}
    # limit 0 = no limit (ProducingAgentConfig.inventory_limit)
    assert subs(check(trace_b3(limit=0, filler=3))) == {"B1": 0, "B2": 0, "B2x": 0, "B3": 4,
                                                         "B4": 0}


def test_the_limit_binds_reactive_stock_too() -> None:
    # B2's input waits one cycle in the assembler's stock; full stock leaves no room for it
    rows = cap_rows("a", CYC, {2: 5, 3: 5}) + cap_rows("u", CYC, {1: 5})
    tr = make_trace({"a": [2], "u": [3]}, rows, [(2, 1, 4)],
                    stock=[(t, "a", 7, 3) for t in CYC], limits={"a": 3})
    assert chain(check(tr)) == dict(zip(stm.CHAIN, (0, 0, 0, 0, 0, 4)))


def test_recorded_deliveries_count_against_the_limit() -> None:
    tr = trace_b3(limit=4)
    tr["deliveries"] = [[1, "a", 7, 4]]  # stock after cycle 1's deliveries = 4 = limit
    assert chain(check(tr))[stm.F_L] == 0
    room, excess = stm.limit_room(tr)
    assert room[("a", 1)] == 0 and room[("a", 2)] == 4 and excess == []


# --- the chain's structure ---


def test_a_two_level_chain_fits_inside_the_reactive_window_only_in_f_rx() -> None:
    """4 <- 5 <- 6, order placed in 1: 6 made in 1, 5 in 2, 4 assembled in 3 fits F_RX (every
    level); F_R and F_R1 make direct inputs only (director 2026-11-29)."""
    assert chain(check(trace_b2x())) == dict(zip(stm.CHAIN, (0, 0, 0, 3, 3, 3)))


def test_f_r1_and_f_r_make_direct_inputs_only() -> None:
    assert stm.LEVELS == {stm.F_R1: stm.DIRECT, stm.F_R: stm.DIRECT, stm.F_RX: stm.ALL_LEVELS}
    tr = trace_b2x()
    assert stm.lp_size(tr, stm.F_R)[0] < stm.lp_size(tr, stm.F_RX)[0]


DIAMOND = {14: [[15, 1], [16, 1]], 15: [], 16: [[15, 1]]}  # 14 = 15 + 16, 16 = 15


def trace_diamond() -> dict[str, Any]:
    """A diamond recipe, order of 14 placed in 1: 15 is a direct input of 14 and an input of 16,
    the other direct input. 15 is makeable only in 1 (v), 16 only in 2 (u), 14 only in 3 (a); no
    stock. Recovering it needs 15 made in 1 and delivered to u for 16: a two-level chain inside
    the window, like B2x's 4 <- 5 <- 6."""
    rows = (cap_rows("a", CYC, {3: 5}) + cap_rows("u", CYC, {2: 5})
            + cap_rows("v", CYC, {1: 5}))
    tr = make_trace({"a": [14], "u": [16], "v": [15]}, rows, [(14, 1, 2)])
    sheets = [[x, {"c": 1}, [list(i) for i in ins]] for x, ins in sorted(DIAMOND.items())]
    for v in tr["producers"].values():
        v["sheets"] = sheets
    return tr


def test_a_direct_input_feeding_another_direct_input_is_b2x_not_b2() -> None:
    """Review round 1: in F_R1 / F_R only the lost product's own assembly may use an extra direct
    input. 15 made in 1 for 16's assembly at u is the two-level chain F_RX alone allows, so the
    2 units land in B2x, not in B2 (direct mode used to tie the delivery to u's use of 15
    because 15 is a direct input of 14)."""
    res = check(trace_diamond())
    assert chain(res) == dict(zip(stm.CHAIN, (0, 0, 0, 2, 2, 2)))
    assert subs(res) == {c: (2.0 if c == "B2x" else 0.0) for c in stm.SUB_CLASSES}
    # with 15 in u's leftover stock, F_R recovers it: 15 made in 1 for a, 16 in 2 from stock
    tr = trace_diamond()
    tr["stock"] = [[t, "u", 15, 2] for t in CYC]
    assert chain(check(tr))[stm.F_R] == 2.0


def test_an_input_made_for_one_order_does_not_serve_a_later_order() -> None:
    """Orders of product 2 placed in 1 (1 unit) and 3 (4 units). The input is makeable only in 2,
    the first order's second cycle. Tied, it serves only that order (assembled in 3); the order
    placed in 3 needs its input made in 3 or 4 (F_R) or 4 (F_R1). Made ahead (F_L), the same
    idle cycle serves both."""
    cyc = (1, 2, 3, 4, 5)
    rows = cap_rows("a", cyc, {3: 9, 5: 5}) + cap_rows("u", cyc, {2: 5})
    tr = make_trace({"a": [2], "u": [3]}, rows, [(2, 1, 1), (2, 3, 4)])
    assert chain(check(tr)) == dict(zip(stm.CHAIN, (0, 1, 1, 1, 5, 5)))
    assert subs(check(tr)) == {"B1": 1, "B2": 0, "B2x": 0, "B3": 4, "B4": 0}


def test_an_extra_unit_never_takes_stock_a_realised_assembly_needed() -> None:
    """Stock 2 after cycle 1's produce, 0 after: a realised assembly used it. No bound spends it."""
    rows = cap_rows("a", CYC, 5)
    used = make_trace({"a": [2]}, rows, [(2, 1, 2)],
                      stock=[(1, "a", 3, 2)] + [(t, "a", 3, 0) for t in (2, 3, 4)])
    assert chain(check(used)) == dict(zip(stm.CHAIN, (0, 0, 0, 0, 0, 0)))
    half = make_trace({"a": [2]}, rows, [(2, 1, 2)],
                      stock=[(1, "a", 3, 2)] + [(t, "a", 3, 1) for t in (2, 3, 4)])
    assert chain(check(half)) == dict(zip(stm.CHAIN, (1, 1, 1, 1, 1, 1)))


def test_a_tied_input_does_not_refill_stock_a_realised_assembly_needed() -> None:
    """Settled detail (notes/1.1.md): the assembler is idle in 1 and (1 unit) in 4; its stock 2
    in 1 is needed by a realised assembly in 2; the upstream is idle only in 1. F_B / F_L spend
    the stock in 1 for the order placed in 1 and refill it with inputs made in 1, one more of
    which serves the order placed in 3 in cycle 4. F_R1 / F_R / F_RX may not refill (the refilled
    stock could then pass an input made for one order to a later one): both orders get 0; the
    stock-and-replace swap counts as B3 (director 2026-11-29: kept)."""
    rows = cap_rows("a", CYC, {1: 5, 4: 9}) + cap_rows("u", CYC, {1: 5})
    tr = make_trace({"a": [2], "u": [3]}, rows, [(2, 1, 2), (2, 3, 1)],
                    stock=[(1, "a", 3, 2)] + [(t, "a", 3, 0) for t in (2, 3, 4)])
    assert chain(check(tr)) == dict(zip(stm.CHAIN, (0, 0, 0, 0, 3, 3)))
    # without a later extra use at the assembler slack_trace creates no delivery: no refill
    only_first = make_trace({"a": [2], "u": [3]}, cap_rows("a", CYC, {1: 5})
                            + cap_rows("u", CYC, {1: 5}), [(2, 1, 2)],
                            stock=[(1, "a", 3, 2)] + [(t, "a", 3, 0) for t in (2, 3, 4)])
    assert chain(check(only_first)) == dict(zip(stm.CHAIN, (0, 0, 0, 0, 0, 0)))


def test_leftover_stock_serves_every_bound_from_f_a_on() -> None:
    rows = cap_rows("a", CYC, 5)
    tr = make_trace({"a": [2]}, rows, [(2, 1, 4)], stock=[(t, "a", 3, 10) for t in CYC])
    assert chain(check(tr)) == dict(zip(stm.CHAIN, (4, 4, 4, 4, 4, 4)))
    assert subs(check(tr)) == {c: 0.0 for c in stm.SUB_CLASSES}


def test_the_sub_classes_sum_to_class_b() -> None:
    """A, B1, B2, B2x, B3, B4 in one trace on disjoint products and producers."""
    rows = (cap_rows("a0", CYC, 5)  # A: product 1 with free capacity
            + cap_rows("a1", CYC, {3: 5, 4: 5}) + cap_rows("u1", CYC, {2: 5})  # B1 on 2 <- 3
            + cap_rows("a2", CYC, {2: 5, 3: 5}) + cap_rows("u2", CYC, {1: 5})  # B2 on 8 <- 9
            + cap_rows("a3", CYC, {2: 5, 3: 5, 4: 5}) + cap_rows("u3", CYC, {1: 5})  # B3 10 <- 11
            + cap_rows("a4", CYC, {2: 5, 3: 5, 4: 5}) + cap_rows("u4", CYC, {1: 5})  # B4 12 <- 13
            + cap_rows("a5", CYC, {3: 5}) + cap_rows("u5", CYC, {2: 5})  # B2x on 4 <- 5 <- 6
            + cap_rows("v5", CYC, {1: 5}))
    tr = make_trace({"a0": [1], "a1": [2], "u1": [3], "a2": [8], "u2": [9], "a3": [10],
                     "u3": [11], "a4": [12], "u4": [13], "a5": [4], "u5": [5], "v5": [6]}, rows,
                    [(1, 1, 3), (2, 1, 4), (8, 1, 4), (10, 2, 4), (12, 2, 4), (4, 1, 3)],
                    stock=[(t, "a4", 7, 3) for t in CYC], limits={"a4": 3})
    res = check(tr)
    assert chain(res) == dict(zip(stm.CHAIN, (3, 7, 11, 14, 18, 22)))
    assert subs(res) == {"B1": 4, "B2": 4, "B2x": 3, "B3": 4, "B4": 4}
    ref = stc.slack_bounds(tr)
    assert ref.classes is not None and sum(res.sub_classes.values()) == ref.classes["B"] == 19


# --- F_A and F_B from this module's path ---


ALL_TRACES = [trace_b1, trace_b2, trace_b2x, trace_b3, trace_b4]


@pytest.mark.parametrize("build", ALL_TRACES)
@pytest.mark.parametrize("name", [stc.F_A, stc.F_B])
def test_f_a_and_f_b_are_slack_traces_programs(build: Any, name: str) -> None:
    tr = build()
    mine = stm._aggregate_program(tr, name, limit=False).lp
    assert mine == stc._program(tr, name)  # the identical program, column and row order included
    assert stm.solve(tr, name).value == stc.solve_bound(tr, name).value


def test_f_a_and_f_b_match_on_a_played_trace() -> None:
    """The observer's trace of a played horizon-12 phase1 episode (the EXP-0140 trace format)."""
    from tokenomics.env import TokenomicsAECEnv
    from tokenomics.eval.baselines import ORDERING_BASELINES, PRODUCING_BASELINES
    from tokenomics.eval.runner import run_episode

    env = TokenomicsAECEnv(horizon=12)
    obs = stc.SlackObserver()
    obs.attach(env)
    prod = PRODUCING_BASELINES["restore_when_low"]
    order = ORDERING_BASELINES["proportional"]
    run_episode(env, prod, order, seed=3)
    tr = obs.trace()
    for name in (stc.F_A, stc.F_B):
        assert stm._aggregate_program(tr, name, limit=False).lp == stc._program(tr, name)
    res = stm.timing_bounds(tr)
    assert res.problems == []
    ref = stc.slack_bounds(tr)
    assert ref.classes is not None and res.sub_classes is not None
    assert res.bounds[stc.F_A].value == ref.bounds[stc.F_A].value
    assert res.bounds[stc.F_B].value == ref.bounds[stc.F_B].value
    assert sum(res.sub_classes.values()) == pytest.approx(ref.classes["B"], abs=1e-6)


# --- D3's checks ---


def test_a_chain_that_does_not_nest_is_a_problem() -> None:
    vals = {stc.F_A: 1.0, stm.F_R1: 2.0, stm.F_R: 1.5, stm.F_RX: 2.5, stm.F_L: 3.0,
            stc.F_B: 3.0}
    assert len(stm.chain_problems(vals, 5)) == 1
    vals[stm.F_R] = 2.0 - 1e-9  # within tolerance
    assert stm.chain_problems(vals, 5) == []
    assert stm.chain_problems({**vals, stc.F_B: 6.0}, 5)  # above the lost units


def test_a_bound_not_reproduced_is_a_problem() -> None:
    res = stm.timing_bounds(trace_b1(), recorded={stc.F_A: 0.0, stc.F_B: 3.0})
    assert res.sub_classes is None and any("F_B not reproduced" in p for p in res.problems)


def test_sub_classes_off_the_recorded_class_b_are_a_problem() -> None:
    res = stm.timing_bounds(trace_b1(), recorded={stc.F_A: 0.0, stc.F_B: 4.0, "B": 3.5})
    assert res.sub_classes is None and any("sum" in p for p in res.problems)


def test_an_unsolved_bound_is_a_problem(monkeypatch: pytest.MonkeyPatch) -> None:
    import scipy.optimize

    class Fail:
        status, message, fun = 4, "numerical difficulties", 0.0

    monkeypatch.setattr(scipy.optimize, "linprog", lambda *a, **k: Fail())
    res = stm.timing_bounds(trace_b1())
    assert res.sub_classes is None and len(res.problems) == len(stm.CHAIN)


def test_a_trace_without_producer_cycles_is_a_problem() -> None:
    tr = trace_b1()
    del tr["producer_cycles"]
    assert stm.timing_bounds(tr).problems


def test_no_lost_units_solve_trivially() -> None:
    res = check(make_trace({"a": [1]}, cap_rows("a", CYC), []))
    assert subs(res) == {c: 0.0 for c in stm.SUB_CLASSES}
