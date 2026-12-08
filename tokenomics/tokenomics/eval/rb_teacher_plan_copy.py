"""The stage-B planner's extraction, copied beside the pinned `eval/rb_teacher_invest.py` (rebuild ruling 64): the same
program and the same solution, the plan also carrying what the LP solves and the pinned extraction drops:

- `planned_asks[(buyer, input, a)]`: the units the plan asks of the input at ask cycle a (t, t+1, ..., t+H; only t's
  are placed), summed over suppliers and the cycles they are made;
- `production[(producer, product, tau)]`: the units the plan has the producer make at tau (work on orders, on the
  asks it supplies, on investment products);
- `ask_cycles`: the program's ask cycles.

`rb_teacher_invest.py` is fingerprinted by pre-registrations with data and is not edited. The copy is the pinned
function's own source (`inspect.getsource`), checked against `PINNED_SHA256` (the drift guard: a change there fails
`copied_problems` and refuses to build), with five insertions at anchors that must each occur once (`INSERTIONS`),
compiled in that module's own namespace (`vars(rb_teacher_invest)`, so the copy sees the very globals the pinned
function sees; the module gains the name `build_plan_invest_copy`, nothing else). The program, its solve and every field the pinned function returns are unchanged
(tested: `invest:utilg` through the copy plays identical rows).
"""

from __future__ import annotations

import hashlib
import inspect
from collections.abc import Callable
from typing import Any

from . import rb_teacher_invest as ti

PINNED_SHA256 = "3f5ab5251fb40f7f71022f9583404ffcc1a2c99c08c64be2b74e8c960419bd07"  # ti.build_plan_invest's source
# (anchor, inserted text, after or before the anchor): each anchor must occur exactly once in the pinned source
INSERTIONS: tuple[tuple[str, str, str], ...] = (
    ("    for b, pb in sorted(P.items()):\n        needs =",
     "    ask_cols: dict[tuple[str, str, int], list[int]] = {}  # COPY+ (buyer, input, a) -> ask columns\n", "before"),
    ("                        per_cycle.setdefault(a, []).append(c)\n",
     "                        ask_cols.setdefault((b, i, a), []).append(c)  # COPY+\n", "after"),
    ("                known=frozenset(o.id for o in orders), gated=",
     "", "none"),  # an anchor only: the plan object is built here (checked)
    ("            x = res.x\n",
     "            plan.planned_asks = {k: sum(float(x[c]) for c in cs) for k, cs in ask_cols.items()}  # COPY+\n"
     "            plan.production = {k: sum(float(x[c]) * v for c, v in cs) for k, cs in prod_terms.items()}  # COPY+\n",
     "after"),
    ("    plan.asks = _round_per_buyer(totals)\n",
     "    plan.ask_cycles = list(ask_cycles)  # COPY+\n"
     "    plan.planned_asks = getattr(plan, 'planned_asks', {})  # COPY+ (empty when unsolved)\n"
     "    plan.production = getattr(plan, 'production', {})  # COPY+\n", "after"),
)


def _source() -> str:
    return inspect.getsource(ti.build_plan_invest)


def copied_problems() -> list[str]:
    src = _source()
    got = hashlib.sha256(src.encode()).hexdigest()
    out = [] if got == PINNED_SHA256 else [f"rb_teacher_invest.build_plan_invest changed since it was copied "
                                           f"({PINNED_SHA256[:12]} -> {got[:12]})"]
    out += [f"anchor {a[:40]!r} occurs {src.count(a)} times, not once" for a, _t, _w in INSERTIONS if src.count(a) != 1]
    return out


def copied_source() -> str:
    """The pinned source with the insertions (every inserted line ends with `# COPY+` or carries it)."""
    src = _source()
    for anchor, text, where in INSERTIONS:
        if where == "after":
            src = src.replace(anchor, anchor + text)
        elif where == "before":
            src = src.replace(anchor, text + anchor)
    return src.replace("def build_plan_invest(", "def build_plan_invest_copy(", 1)


def _build() -> Callable[..., Any]:
    bad = copied_problems()
    if bad:
        raise RuntimeError("; ".join(bad))
    ns = vars(ti)  # the pinned module's own namespace: the copy sees the very globals the pinned function sees
    exec(compile(copied_source(), "<rb_teacher_plan_copy>", "exec"), ns)  # noqa: S102 - the pinned source + insertions
    return ns["build_plan_invest_copy"]


build_plan_invest_copy = _build()


__all__ = ["build_plan_invest_copy", "copied_problems", "copied_source", "PINNED_SHA256", "INSERTIONS"]
