"""The rebuilt stack's networks (rebuild-learned-stack design.md D2, task 1.2; notes/1.2.md).

- `RbProducerNet`: M6's typed message passing (`m6_gnn.ProducerGNN`: 2 rounds, hidden 32, topology-agnostic, no ids
  as features) on feature version `v5`, the producer's own view plus the market view (ADR-0067): the v4 row sets
  widened by the market columns, and two new row sets, `slot` (one per order slot: input product or investment kind)
  and `supplier` (one per slot and supplier the producer's ordering agent may route to), linked by `slot_in` (input
  slot -> input row) and `sup_slot` (supplier -> slot). Slots and suppliers feed the input rows and the global row each
  round; the pooled view stays 4 x hidden, so the M6 heads apply unchanged: 3 gate logits, an input fraction per input
  row, and `m6_gnn.TurnHeads` for the accept turn (its fund part unused: no fund head in stages 1-3, ruling 10).
  `ProducerGNN(features="v5")` still raises; this is a class of its own, `m6_gnn` is not edited.
- `RbOrdererNet`: `m6_gnn.OrdererGNN`'s trunk plus one edge feature per (order slot, eligible producer): slog1p of the
  order's unresolved quantity over the producer's makeable quantity now (D2: the order's size against what each
  producer can make). One score per edge; the stack's decode turns them into a split (the env's allocator) or a
  whole order (one keyed draw).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from . import m6_gnn as g

V5_DIMS = {"global": 13 + g.V5_ADDED["global"], "capacity": g.CAPACITY_DIM[g.FEATURES_V4],
           "product": 18 + g.V5_ADDED["product"], "input": 6 + g.V5_ADDED["input"],
           "slot": g.V5_NEW["slot"], "supplier": g.V5_NEW["supplier"]}
EDGE_DIM = 1


class RbProducerNet(g.ProducerGNN):
    """A producer network on `v5` (module docstring); `forward`, `heads`, `accept_outputs` and `add_turn_heads` are
    `ProducerGNN`'s, over this trunk."""

    def __init__(self, hidden: int = g.HIDDEN, rounds: int = g.ROUNDS) -> None:
        nn.Module.__init__(self)
        self.hidden, self.rounds, self.features = hidden, rounds, g.FEATURES_V5
        self.capacity_extra, self.cap_extra = 0, None
        self.enc = nn.ModuleDict({k: g._mlp(d, hidden) for k, d in V5_DIMS.items()})
        self.norm = g.FeatureNorm(dict(V5_DIMS), g.PRODUCER_LOG1P)
        self.upd = nn.ModuleList([nn.ModuleDict({
            "product": g._mlp(3 * hidden, hidden), "capacity": g._mlp(2 * hidden, hidden),
            "input": g._mlp(3 * hidden, hidden), "slot": g._mlp(2 * hidden, hidden),
            "global": g._mlp(3 * hidden, hidden)}) for _ in range(rounds)])
        self.gates = nn.Linear(4 * hidden, 3)
        self.replenish = nn.Linear(5 * hidden, 1)
        self.turn = None

    def _trunk(self, f: dict[str, Any]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        t = {k: self.norm(k, f[k]) for k in V5_DIMS}
        h = {k: self._encode(k, v) for k, v in t.items()}
        for layer in self.upd:
            n_p, n_i, n_s = h["product"].shape[0], h["input"].shape[0], h["slot"].shape[0]
            pc = g._mean_ctx(f["prod_cap"], n_p, h["capacity"], True)
            pi = g._mean_ctx(f["prod_in"], n_p, h["input"], True)
            cp = g._mean_ctx(f["prod_cap"], h["capacity"].shape[0], h["product"], False)
            ip = g._mean_ctx(f["prod_in"], n_i, h["product"], False)
            si = g._mean_ctx(f["slot_in"], n_i, h["slot"], False)  # input row <- its slot
            ss = g._mean_ctx(f["sup_slot"], n_s, h["supplier"], False)  # slot <- its suppliers
            glob = h["global"]
            gctx = torch.cat([g._mean(h["slot"], self.hidden), g._mean(h["supplier"], self.hidden)]).unsqueeze(0)
            h = {"global": glob + layer["global"](torch.cat([glob, gctx], 1)),
                 "product": h["product"] + (layer["product"](torch.cat([h["product"], pc, pi], 1)) if n_p else 0),
                 "capacity": h["capacity"] + (layer["capacity"](torch.cat([h["capacity"], cp], 1))
                                              if h["capacity"].shape[0] else 0),
                 "input": h["input"] + (layer["input"](torch.cat([h["input"], ip, si], 1)) if n_i else 0),
                 "slot": h["slot"] + (layer["slot"](torch.cat([h["slot"], ss], 1)) if n_s else 0),
                 "supplier": h["supplier"]}
        pooled = torch.cat([h["global"][0], *[g._mean(h[k], self.hidden) for k in ("capacity", "product", "input")]])
        return h, pooled

    def _encode(self, k: str, v: torch.Tensor) -> torch.Tensor:
        if not v.shape[0]:
            return torch.zeros((0, self.hidden))
        return self.enc[k](v)


def orderer_edges(view: Any, slots: Any, feats: dict[str, Any]) -> list[np.ndarray]:
    """Per slot, per eligible column of `feats["elig"]`: slog1p(unresolved quantity / max(1, makeable_qty_now))."""
    by_id = {s.order_id: s for s in view.backlog}
    out = []
    for (_k, oid, _q, _el), cols in zip(slots, feats["elig"]):
        s = by_id.get(oid)
        q = float(s.unresolved_quantity) if s is not None else 0.0
        vals = [q / max(1.0, float(view.producer_products[feats["pids"][c]].makeable_qty_now)) for c in cols]
        out.append(g.slog1p(np.asarray(vals, np.float32).reshape(-1, EDGE_DIM)))
    return out


class RbOrdererNet(g.OrdererGNN):
    """`OrdererGNN`'s trunk with the edge feature added to each (slot, eligible producer) score (module docstring).
    `f["edge"][k]` holds slot k's edges in `f["elig"][k]` order."""

    def __init__(self, hidden: int = g.HIDDEN, rounds: int = g.ROUNDS) -> None:
        super().__init__(hidden, rounds)
        self.edge = nn.Linear(EDGE_DIM, hidden)
        self.score = g._mlp(4 * hidden, hidden)

    def forward(self, f: dict[str, Any]) -> list[torch.Tensor]:
        glob, hp, ho = self._trunk(f)
        out = []
        for k, el in enumerate(f["elig"]):
            if not el:
                out.append(torch.zeros(0))
                continue
            e = self.edge(torch.from_numpy(np.asarray(f["edge"][k], np.float32).reshape(len(el), EDGE_DIM)))
            x = torch.cat([ho[k].unsqueeze(0).expand(len(el), -1), hp[el], glob.unsqueeze(0).expand(len(el), -1),
                           e], 1)
            out.append(self.out(torch.relu(self.score(x))).squeeze(-1))
        return out
