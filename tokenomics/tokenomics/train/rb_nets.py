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

from collections.abc import Sequence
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


# --- batched forwards (1.3's fit; the superviser's option (a), 2026-12-02) ---
# A minibatch of decisions is one disjoint union of their views: every row block concatenated, every edge offset by its
# blocks' starts, the per-view means taken per segment. Each decision's outputs equal its own forward's up to the
# order of float sums (tests/test_rb_imitation.py: losses and gradients within 1e-6 relative of the per-sample loop).


def _rows(fs: Sequence[dict[str, Any]], k: str, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Block k's rows of every view, concatenated, and each view's first row."""
    xs = [f[k] for f in fs]
    n = np.asarray([x.shape[0] for x in xs], np.int64)
    start = np.concatenate([[0], np.cumsum(n)[:-1]]) if len(n) else n
    return (np.concatenate(xs, 0) if xs and n.sum() else np.zeros((0, dim), np.float32)), start


def _seg(fs: Sequence[dict[str, Any]], k: str) -> torch.Tensor:
    return torch.from_numpy(np.repeat(np.arange(len(fs)), [f[k].shape[0] for f in fs]).astype(np.int64))


PRODUCER_EDGES = ("prod_cap", "prod_in", "slot_in", "sup_slot")
ACCEPT_EDGES = ("bid_cap", "bid_in", "claim_cap", "claim_in")


def _ix(edges: Sequence[tuple[int, int]]) -> np.ndarray:
    return np.asarray(edges, np.int64).reshape(-1, 2)


def index_arrays(f: dict[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    """The view with each edge list of `keys` also held as an (n, 2) int64 array under `<key>_ix` (the superviser's
    lever 2, 2026-12-02: built once at record time, so a minibatch is collated by array offsets, not Python loops).
    The original entries are kept unchanged."""
    return f | {f"{k}_ix": _ix(f[k]) for k in keys}


def orderer_arrays(f: dict[str, Any]) -> dict[str, Any]:
    """The orderer view with its (slot, eligible producer) pairs (`elig_ix`), slots' edge counts (`elig_n`) and edge
    features (`edge_cat`) as arrays; the original entries kept."""
    pairs = [(k, int(j)) for k, el in enumerate(f["elig"]) for j in el]
    edges = [np.asarray(f["edge"][k], np.float32).reshape(len(el), EDGE_DIM) for k, el in enumerate(f["elig"]) if el]
    return f | {"elig_ix": _ix(pairs), "elig_n": np.asarray([len(el) for el in f["elig"]], np.int64),
                "edge_cat": np.concatenate(edges, 0) if edges else np.zeros((0, EDGE_DIM), np.float32)}


def _edges(fs: Sequence[Any], key: str, start_a: np.ndarray, start_b: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """The (a, b) edges of every view, each end offset by its block's start in that view (from `<key>_ix` when the
    record holds it, else from the list)."""
    parts = []
    for i, f in enumerate(fs):
        e = f.get(f"{key}_ix")
        e = _ix(f[key]) if e is None else e
        if e.shape[0]:
            parts.append(e + np.asarray([start_a[i], start_b[i]], np.int64))
    if not parts:
        return torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)
    cat = torch.from_numpy(np.concatenate(parts, 0))
    return cat[:, 0].contiguous(), cat[:, 1].contiguous()


def _ctx(dst: torch.Tensor, src_idx: torch.Tensor, n_dst: int, src: torch.Tensor) -> torch.Tensor:
    """`m6_gnn._mean_ctx` on index tensors: the mean of the source rows per destination row (0 without edges)."""
    out = torch.zeros((n_dst, src.shape[1]))
    if not dst.numel() or n_dst == 0 or src.shape[0] == 0:
        return out
    out = out.index_add(0, dst, src[src_idx])
    cnt = torch.zeros(n_dst).index_add(0, dst, torch.ones(dst.shape[0])).clamp(min=1)
    return out / cnt.unsqueeze(1)


def _segmean(h: torch.Tensor, seg: torch.Tensor, n: int) -> torch.Tensor:
    """Per view the mean of its rows (`m6_gnn._mean`: zeros when it has none)."""
    out = torch.zeros((n, h.shape[1]))
    if not h.shape[0]:
        return out
    out = out.index_add(0, seg, h)
    cnt = torch.zeros(n).index_add(0, seg, torch.ones(h.shape[0])).clamp(min=1)
    return out / cnt.unsqueeze(1)


ProducerBatch = tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor], dict[str, np.ndarray]]


def producer_trunk_batch(net: RbProducerNet, fs: Sequence[dict[str, Any]]) -> ProducerBatch:
    """`RbProducerNet._trunk` over a minibatch: (rows per block, pooled per view [B, 4 x hidden], each block's
    segment ids, each block's start per view)."""
    B, H = len(fs), net.hidden
    x, start = {}, {}
    for k, d in V5_DIMS.items():
        x[k], start[k] = _rows(fs, k, d)
    seg = {k: _seg(fs, k) for k in V5_DIMS}
    h = {k: net._encode(k, net.norm(k, x[k])) for k in V5_DIMS}
    pc_p, pc_c = _edges(fs, "prod_cap", start["product"], start["capacity"])
    pi_p, pi_i = _edges(fs, "prod_in", start["product"], start["input"])
    si_s, si_i = _edges(fs, "slot_in", start["slot"], start["input"])
    ss_u, ss_s = _edges(fs, "sup_slot", start["supplier"], start["slot"])
    for layer in net.upd:
        n_p, n_i, n_s, n_c = (h[k].shape[0] for k in ("product", "input", "slot", "capacity"))
        pc = _ctx(pc_p, pc_c, n_p, h["capacity"])
        pi = _ctx(pi_p, pi_i, n_p, h["input"])
        cp = _ctx(pc_c, pc_p, n_c, h["product"])
        ip = _ctx(pi_i, pi_p, n_i, h["product"])
        si = _ctx(si_i, si_s, n_i, h["slot"])
        ss = _ctx(ss_s, ss_u, n_s, h["supplier"])
        glob = h["global"]
        gctx = torch.cat([_segmean(h["slot"], seg["slot"], B), _segmean(h["supplier"], seg["supplier"], B)], 1)
        h = {"global": glob + layer["global"](torch.cat([glob, gctx], 1)),
             "product": h["product"] + (layer["product"](torch.cat([h["product"], pc, pi], 1)) if n_p else 0),
             "capacity": h["capacity"] + (layer["capacity"](torch.cat([h["capacity"], cp], 1)) if n_c else 0),
             "input": h["input"] + (layer["input"](torch.cat([h["input"], ip, si], 1)) if n_i else 0),
             "slot": h["slot"] + (layer["slot"](torch.cat([h["slot"], ss], 1)) if n_s else 0),
             "supplier": h["supplier"]}
    pooled = torch.cat([h["global"], *[_segmean(h[k], seg[k], B) for k in ("capacity", "product", "input")]], 1)
    assert h["global"].shape[0] == B and H == net.hidden
    return h, pooled, seg, start


def producer_heads_batch(net: RbProducerNet, fs: Sequence[dict[str, Any]], trunk: ProducerBatch | None = None
                         ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(gate logits [B, 3], the replenish fraction per input row of every view, the input rows' segment ids)."""
    h, pooled, seg, _ = trunk if trunk is not None else producer_trunk_batch(net, fs)
    gates = net.gates(pooled)
    n_in = h["input"].shape[0]
    logit = (net.replenish(torch.cat([h["input"], pooled[seg["input"]]], 1)).squeeze(-1) if n_in
             else torch.zeros(0))
    return gates, torch.sigmoid(logit), seg["input"]


def accept_batch(net: RbProducerNet, fs: Sequence[dict[str, Any]], ts: Sequence[dict[str, Any]],
                 trunk: ProducerBatch | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                                              torch.Tensor, torch.Tensor]:
    """`accept_outputs` over a minibatch: (accept logit per bid, priority per bid, priority per claim, the bids' and
    the claims' view ids); each view's bids and claims are one turn (`TurnHeads.accept_out`'s turn ids)."""
    assert net.turn is not None
    h, pooled, _, start = trunk if trunk is not None else producer_trunk_batch(net, fs)
    th = net.turn
    emb, turn = {}, {}
    for kind in ("bid", "claim"):
        x, xs = _rows(ts, kind, th.dims[kind])
        seg = _seg(ts, kind)
        turn[kind] = seg
        if not x.shape[0]:
            emb[kind] = torch.zeros((0, th.width))
            continue
        e = th.enc[kind](th.norm(kind, x))
        dc, sc = _edges(ts, f"{kind}_cap", xs, start["capacity"])
        di, si = _edges(ts, f"{kind}_in", xs, start["input"])
        cc = _ctx(dc, sc, x.shape[0], h["capacity"])
        ci = _ctx(di, si, x.shape[0], h["input"])
        emb[kind] = torch.relu(th.mix[kind](torch.cat([e, cc, ci, pooled[seg]], 1)))
    a, bp, cp = th.accept_out(emb["bid"], turn["bid"], emb["claim"], turn["claim"])
    return a, bp, cp, turn["bid"], turn["claim"]


def orderer_batch(net: RbOrdererNet, fs: Sequence[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """`RbOrdererNet.forward` over a minibatch: every (slot, eligible producer) logit, flat, with its slot's group id
    (slots numbered across the views in order) and the number of slots per view."""
    B = len(fs)
    gx, _ = _rows(fs, "global", fs[0]["global"].shape[1])
    assert gx.shape[0] == B, "an orderer view has exactly one global row"
    g = net.enc["global"](net.norm("global", gx))
    px, ps = _rows(fs, "producer", fs[0]["producer"].shape[1])
    ox, os_ = _rows(fs, "order", fs[0]["order"].shape[1])
    hp = net.enc["producer"](net.norm("producer", px)) if px.shape[0] else torch.zeros((0, net.hidden))
    ho = net.enc["order"](net.norm("order", ox)) if ox.shape[0] else torch.zeros((0, net.hidden))
    seg_p = torch.from_numpy(np.repeat(np.arange(B), [f["producer"].shape[0] for f in fs]).astype(np.int64))
    seg_o = torch.from_numpy(np.repeat(np.arange(B), [f["order"].shape[0] for f in fs]).astype(np.int64))
    pairs, groups, edge_x, slots = [], [], [], []
    gid = 0
    for i, f in enumerate(fs):
        g_ = f if "elig_ix" in f else orderer_arrays(f)
        n_sl = len(g_["elig_n"])
        slots.append(n_sl)
        if g_["elig_ix"].shape[0]:
            pairs.append(g_["elig_ix"] + np.asarray([os_[i], ps[i]], np.int64))
            groups.append(np.repeat(np.arange(gid, gid + n_sl), g_["elig_n"]))
            edge_x.append(g_["edge_cat"])
        gid += n_sl
    cat = np.concatenate(pairs, 0) if pairs else np.zeros((0, 2), np.int64)
    eo, ep = cat[:, 0], cat[:, 1]
    eo_t, ep_t = torch.from_numpy(eo.copy()), torch.from_numpy(ep.copy())
    for layer in net.upd:
        oc = _ctx(eo_t, ep_t, ho.shape[0], hp)
        pc = _ctx(ep_t, eo_t, hp.shape[0], ho)
        ho = ho + (layer["order"](torch.cat([ho, oc, g[seg_o]], 1)) if ho.shape[0] else 0)
        hp = hp + (layer["producer"](torch.cat([hp, pc, g[seg_p]], 1)) if hp.shape[0] else 0)
    if not len(eo):
        return torch.zeros(0), torch.zeros(0, dtype=torch.long), slots
    e = net.edge(torch.from_numpy(np.concatenate(edge_x, 0)))
    x = torch.cat([ho[eo_t], hp[ep_t], g[seg_o[eo_t]], e], 1)
    return net.out(torch.relu(net.score(x))).squeeze(-1), torch.from_numpy(np.concatenate(groups)), slots
