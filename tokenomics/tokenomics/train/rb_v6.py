"""Feature version `v6` and its producer network (rebuild-learned-stack ruling 24, ADR-0073).

`v6` = `v5` plus, on each product row the producer declares, the derived demand of the consumer orders placed in each of
the last 14 cycles (t - 13 ... t, the current one last, zero before the episode's first cycle) and its mean over the
cycles played (at most 14): `DeclaredMarket.placed_history` / `placed_mean` of the market view. A product row the
producer does not declare carries zeros. `v5` (`m6_gnn.producer_features_v5`) and `rb_nets.RbProducerNet` are not
edited: this module builds on them.

`RbProducerNetV6` is `RbProducerNet` with the product encoder widened by those columns; `widen_v5` carries a v5-fitted
network over with the new columns' weights at zero and their normaliser at the identity, so its function on v6 inputs
is the v5 network's on v5 inputs (tested). Stage 1 (task 1.3) runs on `v5` and is not repeated for this (ruling 24).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ..domain.market_view import DEMAND_HISTORY
from . import m6_gnn as g
from . import rb_nets as rn

FEATURES_V6 = "v6"
V6_PRODUCT_COLS = tuple(f"placed_demand_{k}" for k in range(DEMAND_HISTORY)) + ("placed_demand_mean",)
V6_DIMS = dict(rn.V5_DIMS) | {"product": rn.V5_DIMS["product"] + len(V6_PRODUCT_COLS)}


def producer_features_v6(view: Any, ctx: Any) -> dict[str, Any]:
    """`v5` + the placed-demand columns on the product rows (module docstring)."""
    f = g.producer_features_v5(view, ctx)
    dec = {d.product: d for d in view.market.declared}
    zero = [0.0] * len(V6_PRODUCT_COLS)
    extra = [[g._q(v) for v in dec[x.product].placed_history] + [g._q(dec[x.product].placed_mean)]
             if x.product in dec else zero for x in view.product_rows]  # quantities as v5's (`m6_gnn._q`)
    prods = np.concatenate([f["product"], np.asarray(extra, np.float32).reshape(-1, len(V6_PRODUCT_COLS))], 1)
    return f | {"product": prods.astype(np.float32)}


class RbProducerNetV6(rn.RbProducerNet):
    """`RbProducerNet` on `v6`: the product encoder and normaliser take the placed-demand columns."""

    def __init__(self, hidden: int = g.HIDDEN, rounds: int = g.ROUNDS) -> None:
        super().__init__(hidden, rounds)
        self.features = FEATURES_V6
        self.enc["product"] = g._mlp(V6_DIMS["product"], hidden)
        self.norm = g.FeatureNorm(dict(V6_DIMS), g.PRODUCER_LOG1P)


def widen_v5(v5: rn.RbProducerNet) -> RbProducerNetV6:
    """A v6 network whose function on v6 inputs is `v5`'s on v5 inputs: every weight copied, the product encoder's
    first layer widened with zero columns, the new columns' normaliser at (0, 1)."""
    out = RbProducerNetV6(v5.hidden, v5.rounds)
    if v5.turn is not None:
        out.add_turn_heads(**v5.turn.config())
    state = v5.state_dict()
    first = "enc.product.0.weight"
    w = state[first]
    state[first] = torch.cat([w, torch.zeros(w.shape[0], len(V6_PRODUCT_COLS), dtype=w.dtype)], 1)
    for buf, fill in (("norm.c_product", 0.0), ("norm.s_product", 1.0)):
        state[buf] = torch.cat([state[buf], torch.full((len(V6_PRODUCT_COLS),), fill, dtype=state[buf].dtype)])
    out.load_state_dict(state)
    out.norm.clip = v5.norm.clip
    return out

