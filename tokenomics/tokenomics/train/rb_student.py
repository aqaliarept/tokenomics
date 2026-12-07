"""DAgger's student (rebuild ruling 52: the audit's C3 and C2, `v6` at stage 3b).

- **Features `v6` + shares.** The producer reads `v6` (`rb_v6`: `v5` plus the 14-cycle series of placed consumer demand
  and its mean on each declared product row, ruling 24). The topology counts are already log1p'd in `v5` (product
  `declarers`, input and slot `suppliers` through `m6_gnn._q`; the orderer's `eligible_producer_count` through its
  normaliser's slog1p): none is replaced, so no weight is dropped. Each gets a **share of the economy's producers**
  beside it, appended as the last column of its block (`SHARE_COLS`), so a 42-producer economy is not out of range of a
  12-producer one. New columns start at zero weight.
- **C2, the normaliser.** `fit_norm` fits every block once (before the first fit) on round-0 records of both drivers,
  equal weight: median, scale = max(IQR, (p99 - median) / 5, (median - p1) / 5), 1 for a constant column; frozen for
  every round. `fold_first_layers` rewrites each encoder's first layer for the new scales, so a network's outputs are
  unchanged on rows the old clip did not bind (tested). `clip_report` gives per block and column the share of rows at
  the +-5 clip (named above 5% held-out).
- **C3, the replenish head.** `RbStudentProducer.replenish_log` predicts u = log1p(q / `max_replenish`), labels on the
  same scale (`replenish_label`), decoded as min(64, expm1(u)) x the action bound, exactly as the teacher writes its
  ask (`Teacher.producing`: min(top, q / max_r) x B). The head is new (seeded init); the trunk and the gates come from
  the base stack. Predictions at the upper edge (u >= log1p(64)) are counted (`EdgeCount`, ADR-0074's watch).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from ..env.spaces import ACTION_LOGIT_BOUND as B
from ..env.spaces import REPLENISH_SCALE_MAX
from . import m6_gnn as g
from . import rb_nets as rn
from . import rb_v6 as v6

U_MAX = math.log1p(REPLENISH_SCALE_MAX)  # the replenish head's upper edge (64 x max_replenish under `headroom`)
HEAD_SEED = 52
# the share columns, appended last to their blocks: (block, the count column it is a share of)
SHARE_COLS = {"product": ("declarers", 18 + g.V5_PRODUCT_COLS.index("declarers")),
              "input": ("suppliers", 6 + g.V5_ECONOMY_COLS.index("suppliers")),
              "slot": ("suppliers", g.V5_SLOT_COLS.index("suppliers"))}
ORDERER_SHARE = ("eligible_producer_count", 8)  # osc._ORDERER_PRODUCT_FEATURES index (raw count, slog1p'd in the norm)
S_DIMS = dict(v6.V6_DIMS) | {k: v6.V6_DIMS[k] + 1 for k in SHARE_COLS}


# --- features ---


def _share_col(x: np.ndarray, col: int, n: int, logged: bool) -> np.ndarray:
    c = np.expm1(x[:, col]) if logged else x[:, col]
    return np.concatenate([x, (c / max(1, n)).reshape(-1, 1).astype(np.float32)], 1)


def producer_features(env: Any, pid: str, view: Any) -> dict[str, Any]:
    """`v6` + the share columns (module docstring)."""
    f = v6.producer_features_v6(view, g.producer_context(env, pid))
    n = env.spec_.num_producers
    return f | {k: _share_col(f[k], col, n, True) for k, (_name, col) in SHARE_COLS.items()}


def orderer_features(env: Any, agent: str) -> tuple[list, dict[str, Any] | None]:
    """`rb_imitation._orderer_features` + the eligible producers' share on the global row."""
    from . import rb_imitation as ri

    slots, f = ri._orderer_features(env, agent)
    if f is None:
        return slots, f
    return slots, f | {"global": _share_col(f["global"], ORDERER_SHARE[1], env.spec_.num_producers, False)}


# --- the networks ---


class RbStudentProducer(v6.RbProducerNetV6):
    """`RbProducerNetV6` with the share columns and the log-scale replenish head (C3)."""

    def __init__(self, hidden: int = g.HIDDEN, rounds: int = g.ROUNDS) -> None:
        super().__init__(hidden, rounds)
        for k in SHARE_COLS:
            self.enc[k] = g._mlp(S_DIMS[k], hidden)
        self.norm = g.FeatureNorm(dict(S_DIMS), g.PRODUCER_LOG1P)
        with torch.random.fork_rng():  # a seeded init that leaves the caller's RNG untouched
            torch.manual_seed(HEAD_SEED)
            self.replenish_log = nn.Linear(5 * hidden, 1)

    def student_heads(self, f: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        """(3 gate logits, u per input row: the head's raw output; decode clamps it to [0, U_MAX])."""
        h, pooled = self._trunk(f)
        gates = self.gates(pooled)
        if not h["input"].shape[0]:
            return gates, torch.zeros(0)
        x = torch.cat([h["input"], pooled.unsqueeze(0).expand(h["input"].shape[0], -1)], 1)
        return gates, self.replenish_log(x).squeeze(-1)


class RbStudentOrderer(rn.RbOrdererNet):
    """`RbOrdererNet` with the eligible-producer share on the global row."""

    def __init__(self, hidden: int = g.HIDDEN, rounds: int = g.ROUNDS) -> None:
        super().__init__(hidden, rounds)
        d = self.norm.c_global.shape[0] + 1
        self.enc["global"] = g._mlp(d, hidden)
        dims = {"global": d, "producer": self.norm.c_producer.shape[0], "order": self.norm.c_order.shape[0]}
        self.norm = g.FeatureNorm(dims, g.ORDERER_LOG1P)


def _widen(state: dict[str, torch.Tensor], prefix: str, block: str, n_new: int) -> None:
    """Append `n_new` input columns to `prefix`'s encoder of `block`: zero weights, the normaliser at (0, 1)."""
    w = state[f"{prefix}enc.{block}.0.weight"]
    state[f"{prefix}enc.{block}.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], n_new, dtype=w.dtype)], 1)
    for buf, fill in ((f"{prefix}norm.c_{block}", 0.0), (f"{prefix}norm.s_{block}", 1.0)):
        state[buf] = torch.cat([state[buf], torch.full((n_new,), fill, dtype=state[buf].dtype)])


def from_base(pm: rn.RbProducerNet, om: rn.RbOrdererNet) -> tuple[RbStudentProducer, RbStudentOrderer]:
    """The student carried over from the base stack (stage 1's v5 nets): `rb_v6.widen_v5` for the placed-demand
    columns, then the share columns at zero weight; every other weight and the normaliser copied. Its function on the
    new features equals the base stack's on v5 (tested); the replenish head `replenish_log` is new (C3)."""
    w6 = v6.widen_v5(pm)
    sp = RbStudentProducer(pm.hidden, pm.rounds)
    if w6.turn is not None:
        sp.add_turn_heads(**w6.turn.config())
    state = w6.state_dict()
    for k in SHARE_COLS:
        _widen(state, "", k, 1)
    state["replenish_log.weight"] = sp.replenish_log.weight.detach().clone()
    state["replenish_log.bias"] = sp.replenish_log.bias.detach().clone()
    sp.load_state_dict(state)
    sp.norm.clip = pm.norm.clip
    so = RbStudentOrderer(om.hidden, len(om.upd))
    ostate = om.state_dict()
    _widen(ostate, "", "global", 1)
    so.load_state_dict(ostate)
    so.norm.clip = om.norm.clip
    return sp, so


# --- C2: the normaliser fit, the fold, the clip report ---


def robust_scale(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per column (median, scale): scale = max(IQR, (p99 - median) / 5, (median - p1) / 5); 1 for a constant column."""
    q1, q25, q50, q75, q99 = np.quantile(x, [0.01, 0.25, 0.5, 0.75, 0.99], axis=0)
    scale = np.maximum.reduce([q75 - q25, (q99 - q50) / g.NORM_CLIP, (q50 - q1) / g.NORM_CLIP])
    const = np.ptp(x, axis=0) == 0
    return q50, np.where(const | (scale <= 0), 1.0, scale)


def equal_weight(a: Sequence[dict[str, Any]], b: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Both drivers' decisions at equal weight: the larger set thinned by a fixed stride to the smaller's size."""
    n = min(len(a), len(b))

    def thin(xs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(xs) <= n:
            return list(xs)
        idx = np.floor(np.arange(n) * len(xs) / n).astype(int)
        return [xs[i] for i in idx]

    return thin(a) + thin(b)


def fit_norm(norm: g.FeatureNorm, feats: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """C2: every block's (median, scale) from `feats` (the transformed rows), into `norm`'s buffers; the fit record."""
    rec = {}
    for k in norm.blocks:
        rows = [f[k] for f in feats if f[k].shape[0]]
        if not rows:
            continue
        x = norm.transform(k, np.concatenate(rows, 0).astype(np.float64))
        c, s = robust_scale(x)
        getattr(norm, f"c_{k}").copy_(torch.from_numpy(c.astype(np.float32)))
        getattr(norm, f"s_{k}").copy_(torch.from_numpy(s.astype(np.float32)))
        rec[k] = {"rows": int(x.shape[0]), "median": c.tolist(), "scale": s.tolist()}
    return rec


def fold_first_layers(net: nn.Module, old: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> None:
    """Rewrite each encoder's first layer so z_new feeds it what z_old fed it: z_old = (z_new s_new + c_new - c_old) /
    s_old, so W' = W diag(s_new / s_old), b' = b + W (c_new - c_old) / s_old. `old` = block -> (c_old, s_old)."""
    with torch.no_grad():
        for k, (c_o, s_o) in old.items():
            lin = net.enc[k][0]
            c_n, s_n = getattr(net.norm, f"c_{k}"), getattr(net.norm, f"s_{k}")
            w = lin.weight.clone()
            lin.bias.add_(w @ ((c_n - c_o) / s_o))
            lin.weight.copy_(w * (s_n / s_o).unsqueeze(0))


def old_scales(net: nn.Module) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    return {k: (getattr(net.norm, f"c_{k}").clone(), getattr(net.norm, f"s_{k}").clone()) for k in net.norm.blocks}


def refit(net: nn.Module, feats: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """C2 on one network: fit its normaliser on `feats`, then fold its first layers for the new scales."""
    old = old_scales(net)
    rec = fit_norm(net.norm, feats)
    fold_first_layers(net, {k: v for k, v in old.items() if k in rec})
    return rec


def clip_report(norm: g.FeatureNorm, feats: Sequence[dict[str, Any]], line: float = 0.05) -> dict[str, Any]:
    """Per block and column the share of rows at the clip; columns above `line` named."""
    out: dict[str, Any] = {"blocks": {}, "above": []}
    for k in norm.blocks:
        rows = [f[k] for f in feats if f[k].shape[0]]
        if not rows:
            continue
        x = np.concatenate(rows, 0)
        z = ((torch.from_numpy(norm.transform(k, x)) - getattr(norm, f"c_{k}")) / getattr(norm, f"s_{k}")).numpy()
        share = (np.abs(z) >= norm.clip).mean(0)
        out["blocks"][k] = {"rows": int(x.shape[0]), "share": share.round(6).tolist()}
        out["above"] += [f"{k}[{c}] {share[c]:.3f}" for c in np.flatnonzero(share > line)]
    return out


# --- C3: labels, decode, the edge watch, the policies ---


def replenish_label(env: Any, pid: str, action: Any, inputs: Sequence[Any]) -> dict[str, np.ndarray]:
    """The teacher's action as the student's label: the 3 gates (raw > 0) and, per input row the env indexes,
    u = log1p(clip(raw / B, 0, 64)) (rows it does not index masked)."""
    sp = env.spec_
    a = np.asarray(action, np.float64)
    tog = (a[sp.num_inputs:sp.num_inputs + 3] > 0).astype(np.float32)
    u, mask = [], []
    for gp in inputs:
        if gp in sp.input_index:
            u.append(math.log1p(float(np.clip(a[sp.input_index[gp]] / B, 0.0, REPLENISH_SCALE_MAX))))
            mask.append(1.0)
        else:
            u.append(0.0)
            mask.append(0.0)
    return {"toggles": tog, "replenish_u": np.asarray(u, np.float32), "mask": np.asarray(mask, np.float32)}


def decode_u(u: float) -> float:
    """The raw action component for a predicted u: min(64, expm1(clamp(u, 0, U_MAX))) x B (the teacher's form)."""
    if float(u) >= U_MAX:  # exactly the box's edge, so the env's own watch (raw >= 64 x B) agrees with `EdgeCount`
        return float(REPLENISH_SCALE_MAX) * B
    return min(float(REPLENISH_SCALE_MAX), math.expm1(max(float(u), 0.0))) * B


class EdgeCount:
    """ADR-0074's watch on the head: predictions, and those at the upper edge (u >= U_MAX)."""

    def __init__(self) -> None:
        self.n, self.edge = 0, 0

    def add(self, u: np.ndarray) -> None:
        self.n += int(u.size)
        self.edge += int((u >= U_MAX).sum())


def policies(sp: RbStudentProducer, so: RbStudentOrderer, edge: EdgeCount | None = None) -> tuple[Any, Any, Any]:
    """The student's (producing, ordering, accept): the new heads, split decode, the domain's default accept turn."""
    from ..env.producer_turns import default_accept_policy
    from ..eval.rotation_routers import _flat, _matrix

    sp.eval()
    so.eval()

    def prod(env: Any, agent: str) -> np.ndarray:
        pid = env._role[agent][1]
        f = producer_features(env, pid, env.system.producer_entity_view(pid))
        with torch.no_grad():
            gates, u = sp.student_heads(f)
        u = u.numpy()
        if edge is not None:
            edge.add(u)
        s = env.spec_
        act = np.zeros(s.producing_action_dim, dtype=np.float32)
        for gp, x in zip(f["inputs"], u):
            if gp in s.input_index:
                act[s.input_index[gp]] = decode_u(x)
        act[s.num_inputs:s.num_inputs + 3] = np.where(gates.numpy() > 0, B, -B)
        return act

    def order(env: Any, agent: str) -> np.ndarray:
        slots, f = orderer_features(env, agent)
        mat = _matrix(env)
        if f is None:
            return _flat(mat)
        with torch.no_grad():
            logits = so(f)
        col = {p_: i for i, p_ in enumerate(env.spec_.producer_ids)}
        for (k, _oid, _q, el), lg, cols in zip(slots, logits, f["elig"]):
            if not el or not len(cols) or k >= env.spec_.k_stream:
                continue
            row = np.full(len(env.spec_.producer_ids), -B)
            for c, v in zip(cols, lg.numpy().astype(np.float64)):
                row[col[f["pids"][c]]] = float(np.clip(v, -B, B))
            mat[k] = row
        return _flat(mat)

    return prod, order, default_accept_policy
