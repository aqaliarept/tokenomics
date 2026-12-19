"""`fit_split`: a diagnostic router that sizes each sub-order to what its supplier can make now (rebuild ruling 85,
"Settled before the build", 25b99bd3). Never in `baselines.ORDERING_BASELINES` or a roster; it lives beside
`rotation_routers.py`, whose `ordering_makeable_split` it caps.

`makeable_split` routes an order of q units over its eligible suppliers in proportion to their makeable units m_i
(`domain.metrics.makeable_qty_now`: free capacity and input stock). When the suppliers together can make less than
the order (sum m_i < q, the state of the start), every sub-order is larger than its supplier can make. `fit_split`:
- sum m_i >= q: exactly `makeable_split` (the same proportions and the same largest remainder);
- 0 < sum m_i < q: every supplier with m_i > 0 gets m_i; the remainder q - sum m_i goes whole to one eligible
  supplier with m_i = 0 (the lowest eligible index), or, when every supplier has m_i > 0, is added to the supplier
  with the smallest m_i (ties to the lowest index);
- every m_i = 0: `makeable_split`'s even split.
The whole quantity is always routed: the domain requires it (`ordering_agent._check_conservation`), and no decode
can leave part of an order unrouted. Tokens follow the quantities in the decode (`env.allocator.allocate_suborders`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from ..env.allocator import _allocate_int
from .rotation_routers import _flat, _makeables, _matrix, _slots, split_logits

if TYPE_CHECKING:
    from ..env import TokenomicsAECEnv


def fit_units(made: Sequence[int], q: int) -> list[int]:
    """The integer sub-order sizes for one order of `q` units over suppliers able to make `made` now (docstring)."""
    m = [int(x) for x in made]
    total = sum(m)
    if total <= 0:
        return list(_allocate_int(np.full(len(m), 1.0 / len(m)), q))
    if total >= q:
        return list(_allocate_int(np.asarray(m, dtype=np.float64) / total, q))
    units = list(m)
    rest = q - total
    zeros = [i for i, x in enumerate(m) if x == 0]
    if zeros:
        units[zeros[0]] += rest
    else:
        units[min(range(len(m)), key=lambda i: (m[i], i))] += rest
    return units


def ordering_fit_split(env: "TokenomicsAECEnv", agent: str) -> np.ndarray:
    """Each order split by `fit_units` over its eligible producers' `makeable_units` (module docstring)."""
    mat = _matrix(env)
    for k, oid, q, elig in _slots(env, agent):
        if not elig:
            continue
        mat[k, elig] = split_logits(fit_units(_makeables(env, oid, elig), q))
    return _flat(mat)
