"""C_buy's purchases per (buyer, input, cycle made) (ADR-0074's K check, rebuild ruling 37; DIAGNOSTICS 54).

`plan_ceiling.build` (pinned by the ceiling's pre-registration, never edited here) creates its columns without names.
This module solves C_buy as `plan_ceiling.solve` does and reads back, for each input-buying column, its supplier,
buyer, input and cycle: the column's creation is observed at `plan_ceiling._Lp.col` (the caller's frame, at the line
`build` creates input columns on), so the program is the pinned one exactly. Read-only, one LP per call.
"""

from __future__ import annotations

import inspect
import sys
from collections.abc import Mapping
from typing import Any

from . import plan_ceiling as pc

INPUT_LINE = "j = lp.col(0.0)"  # `build`'s first such line creates the input-buying columns (C_buy, C_all)


def _input_lines() -> set[int]:
    src, start = inspect.getsourcelines(pc.build)
    lines = [start + k for k, line in enumerate(src) if line.strip() == INPUT_LINE]
    if not lines:
        raise ValueError(f"plan_ceiling.build has no line {INPUT_LINE!r}: the K check cannot label its columns")
    return {lines[0]}


def bought_by_key(world: pc.World, play: pc.Play, bound: str = pc.C_BUY) -> tuple[float, dict[tuple[str, int, int], float]]:
    """(C_buy's value, units bought per (buyer, input, cycle made), summed over suppliers)."""
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    lines = _input_lines()
    labels: dict[int, tuple[str, int, int]] = {}
    orig = pc._Lp.col

    def col(self: pc._Lp, cost: float = 0.0, lo: float | None = 0.0, hi: float | None = None) -> int:
        j = orig(self, cost, lo, hi)
        f = sys._getframe(1)
        if f.f_code is pc.build.__code__ and f.f_lineno in lines:
            loc = f.f_locals
            labels[j] = (str(loc["k"]), int(loc["i"]), int(loc["t"]))
        return j

    pc._Lp.col = col  # type: ignore[method-assign]
    try:
        lp, _cons = pc.build(world, play, bound)
    finally:
        pc._Lp.col = orig  # type: ignore[method-assign]
    n = len(lp.cost)

    def mat(trip: list, rows: int) -> Any:
        if not rows:
            return None
        r, c, v = zip(*trip) if trip else ((), (), ())
        return coo_matrix((v, (r, c)), shape=(rows, n)).tocsr()

    res = linprog(np.asarray(lp.cost), A_ub=mat(lp.ub, len(lp.ub_rhs)),
                  b_ub=np.asarray(lp.ub_rhs) if lp.ub_rhs else None, A_eq=mat(lp.eq, len(lp.eq_rhs)),
                  b_eq=np.asarray(lp.eq_rhs) if lp.eq_rhs else None, bounds=lp.bounds, method=pc.SOLVER)
    if res.status != 0:
        raise ValueError(f"{bound} unsolved: {res.message}")
    out: dict[tuple[str, int, int], float] = {}
    for j, key in labels.items():
        v = float(res.x[j])
        if v > 1e-9:
            out[key] = out.get(key, 0.0) + v
    return float(-res.fun), out


def k_check(bought: Mapping[tuple[str, int, int], float], max_replenish: Mapping[str, int], k: int) -> dict[str, Any]:
    """ADR-0074's check on one solution: the largest purchase over the buyer's `max_replenish`, its 99th percentile, and
    the purchases (count, units) above K x `max_replenish` (0 expected: the box's edge never binds the ceiling)."""
    ratios = sorted(v / max_replenish[b] for (b, _i, _t), v in bought.items() if max_replenish.get(b, 0) > 0)
    over = [(key, v) for key, v in bought.items() if max_replenish.get(key[0], 0) > 0
            and v > k * max_replenish[key[0]] + 1e-6]
    return {"keys": len(bought), "max_over_cap": ratios[-1] if ratios else 0.0,
            "p99_over_cap": ratios[int(0.99 * (len(ratios) - 1))] if ratios else 0.0,
            "over_k": len(over), "over_k_units": sum(v - k * max_replenish[key[0]] for key, v in over), "k": k}
