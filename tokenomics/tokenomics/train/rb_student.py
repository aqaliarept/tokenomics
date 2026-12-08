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
    # the new head starts at zero weight (a random layer on the base trunk's large hidden states put 85% of its first
    # predictions at the upper edge, u up to 4.6e7); its bias is set from the round-0 labels (`init_head`)
    state["replenish_log.weight"] = torch.zeros_like(sp.replenish_log.weight)
    state["replenish_log.bias"] = torch.zeros_like(sp.replenish_log.bias)
    sp.load_state_dict(state)
    sp.norm.clip = pm.norm.clip
    so = RbStudentOrderer(om.hidden, len(om.upd))
    ostate = om.state_dict()
    _widen(ostate, "", "global", 1)
    so.load_state_dict(ostate)
    so.norm.clip = om.norm.clip
    return sp, so


def init_head(sp: RbStudentProducer, labels: Sequence[dict[str, np.ndarray]]) -> float:
    """The re-initialised replenish head (C3): zero weights, the bias = the mean label u over the given producer labels
    (masked rows), so the head starts at the labels' scale; returns the bias."""
    u = np.concatenate([y["replenish_u"][y["mask"] > 0] for y in labels]) if labels else np.zeros(0)
    b = float(u.mean()) if u.size else 0.0
    with torch.no_grad():
        sp.replenish_log.weight.zero_()
        sp.replenish_log.bias.fill_(b)
    return b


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


FOLD_MAX_RATIO = 2.0  # a column folds when s_new / s_old <= this; above, it restarts at zero weight (`fold_first_layers`)


def fold_first_layers(net: nn.Module, old: dict[str, tuple[torch.Tensor, torch.Tensor]],
                      feats: Sequence[dict[str, Any]] | None = None, max_ratio: float | None = None) -> dict[str, Any]:
    """Rewrite each encoder's first layer for the new scales. A column whose scale grew at most `max_ratio`-fold is
    folded exactly: z_old = (z_new s_new + c_new - c_old) / s_old, so W' = W diag(s_new / s_old), b' = b + W (c_new -
    c_old) / s_old, the outputs unchanged where neither clip binds. A column whose scale grew more (an old scale near 0,
    the IQR = 0 -> std rule: down to 5e-10 on stage 1's records) would feed the layer its unclamped old-scale value,
    10^3 to 10^8 times what it was trained on: it restarts like a new column instead, its weights zero and its mean
    clamped old contribution over `feats` moved into the bias. `max_ratio` None = fold every column. Returns, per
    block, the columns restarted (derived by the rule, never listed by hand), each with its ratio and its clamped old
    mean."""
    restarted: dict[str, list[dict[str, float]]] = {}
    with torch.no_grad():
        for k, (c_o, s_o) in old.items():
            lin = net.enc[k][0]
            c_n, s_n = getattr(net.norm, f"c_{k}"), getattr(net.norm, f"s_{k}")
            ratio = s_n / s_o
            fold = torch.ones_like(ratio, dtype=torch.bool) if max_ratio is None else ratio <= max_ratio
            w = lin.weight.clone()
            if (~fold).any():
                rows = [f[k] for f in (feats or []) if f[k].shape[0]]
                if rows:
                    x = np.concatenate(rows, 0)
                    z_old = ((torch.from_numpy(net.norm.transform(k, x)) - c_o) / s_o).clamp(-net.norm.clip,
                                                                                         net.norm.clip)
                    zbar = z_old.mean(0)
                else:
                    zbar = torch.zeros_like(c_o)
                keep = (~fold).float()
                lin.bias.add_(w @ (zbar * keep))
                restarted[k] = [{"col": int(c), "ratio": float(ratio[c]), "z_old_mean": float(zbar[c])}
                                for c in torch.nonzero(~fold).flatten().tolist()]
            f_ = fold.float()
            lin.bias.add_(w @ (((c_n - c_o) / s_o) * f_))
            lin.weight.copy_(w * (s_n / s_o * f_).unsqueeze(0))
    return restarted


def old_scales(net: nn.Module) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    return {k: (getattr(net.norm, f"c_{k}").clone(), getattr(net.norm, f"s_{k}").clone()) for k in net.norm.blocks}


def refit(net: nn.Module, feats: Sequence[dict[str, Any]], max_ratio: float | None = FOLD_MAX_RATIO) -> dict[str, Any]:
    """C2 on one network: fit its normaliser on `feats`, then fold its first layers for the new scales (columns whose
    scale grew more than `max_ratio`-fold restart at zero weight)."""
    old = old_scales(net)
    rec = fit_norm(net.norm, feats)
    rec["restarted"] = fold_first_layers(net, {k: v for k, v in old.items() if k in rec}, feats, max_ratio)
    return rec


def clip_report(norm: g.FeatureNorm, feats: Sequence[dict[str, Any]], line: float = 0.05) -> dict[str, Any]:
    """Per block and column the share of rows beyond the clip (|z| > clip: clamped, information lost; a value on the
    clip is unchanged); columns above `line` named."""
    out: dict[str, Any] = {"blocks": {}, "above": []}
    for k in norm.blocks:
        rows = [f[k] for f in feats if f[k].shape[0]]
        if not rows:
            continue
        x = np.concatenate(rows, 0)
        z = ((torch.from_numpy(norm.transform(k, x)) - getattr(norm, f"c_{k}")) / getattr(norm, f"s_{k}")).numpy()
        share = (np.abs(z) > norm.clip).mean(0)  # strictly beyond: a value on the clip loses nothing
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


def policies(sp: RbStudentProducer, so: RbStudentOrderer, edge: EdgeCount | None = None,
             clip: "ClipCount | None" = None) -> tuple[Any, Any, Any]:
    """The student's (producing, ordering, accept): the new heads, split decode, the domain's default accept turn."""
    from ..env.producer_turns import default_accept_policy
    from ..eval.rotation_routers import _flat, _matrix

    sp.eval()
    so.eval()

    def prod(env: Any, agent: str) -> np.ndarray:
        pid = env._role[agent][1]
        f = producer_features(env, pid, env.system.producer_entity_view(pid))
        if clip is not None:
            clip.add("producer", sp.norm, f)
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
        if clip is not None:
            clip.add("orderer", so.norm, f)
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


# --- the student's batched forward and losses (DAgger's fit; ruling 54) ---

# C3: the replenish head's Huber loss on u. Kept at stage 1's 0.1 (not scaled by log1p(64) to 0.42): below one
# `max_replenish` u = log1p(f) ~ f, so 0.1 on u is stage 1's 0.1 on the fraction exactly where its labels lay; above it
# the loss stays near-L1, so the heavy tail of large asks (u up to 4.17) does not dominate the fit (ruling 54)
HUBER_DELTA = 0.1


def student_trunk_batch(net: RbStudentProducer, fs: Sequence[dict[str, Any]]) -> Any:
    """`rb_nets.producer_trunk_batch` over the student's block widths (`S_DIMS`); the same message passing."""
    B = len(fs)
    x, start = {}, {}
    for k, d in S_DIMS.items():
        x[k], start[k] = rn._rows(fs, k, d)
    seg = {k: rn._seg(fs, k) for k in S_DIMS}
    h = {k: net._encode(k, net.norm(k, x[k])) for k in S_DIMS}
    pc_p, pc_c = rn._edges(fs, "prod_cap", start["product"], start["capacity"])
    pi_p, pi_i = rn._edges(fs, "prod_in", start["product"], start["input"])
    si_s, si_i = rn._edges(fs, "slot_in", start["slot"], start["input"])
    ss_u, ss_s = rn._edges(fs, "sup_slot", start["supplier"], start["slot"])
    for layer in net.upd:
        n_p, n_i, n_s, n_c = (h[k].shape[0] for k in ("product", "input", "slot", "capacity"))
        pc = rn._ctx(pc_p, pc_c, n_p, h["capacity"])
        pi = rn._ctx(pi_p, pi_i, n_p, h["input"])
        cp = rn._ctx(pc_c, pc_p, n_c, h["product"])
        ip = rn._ctx(pi_i, pi_p, n_i, h["product"])
        si = rn._ctx(si_i, si_s, n_i, h["slot"])
        ss = rn._ctx(ss_s, ss_u, n_s, h["supplier"])
        glob = h["global"]
        gctx = torch.cat([rn._segmean(h["slot"], seg["slot"], B), rn._segmean(h["supplier"], seg["supplier"], B)], 1)
        h = {"global": glob + layer["global"](torch.cat([glob, gctx], 1)),
             "product": h["product"] + (layer["product"](torch.cat([h["product"], pc, pi], 1)) if n_p else 0),
             "capacity": h["capacity"] + (layer["capacity"](torch.cat([h["capacity"], cp], 1)) if n_c else 0),
             "input": h["input"] + (layer["input"](torch.cat([h["input"], ip, si], 1)) if n_i else 0),
             "slot": h["slot"] + (layer["slot"](torch.cat([h["slot"], ss], 1)) if n_s else 0),
             "supplier": h["supplier"]}
    pooled = torch.cat([h["global"], *[rn._segmean(h[k], seg[k], B) for k in ("capacity", "product", "input")]], 1)
    return h, pooled, seg, start


def student_heads_batch(net: RbStudentProducer, fs: Sequence[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
    """(gate logits [B, 3], u per input row of every view): `student_heads` over a minibatch."""
    h, pooled, seg, _ = student_trunk_batch(net, fs)
    gates = net.gates(pooled)
    if not h["input"].shape[0]:
        return gates, torch.zeros(0)
    return gates, net.replenish_log(torch.cat([h["input"], pooled[seg["input"]]], 1)).squeeze(-1)


def student_losses(sp: RbStudentProducer, so: RbStudentOrderer, batch: Mapping[str, list]) -> dict[str, torch.Tensor]:
    """Per head, the mean loss of a minibatch: gates (BCE), inputs (Huber on u, delta `HUBER_DELTA`, masked), the
    orderer (stage 1's term, `rb_imitation.losses_batched`'s, unchanged)."""
    from . import rb_imitation as ri

    out = {"gates": torch.zeros(()), "inputs": torch.zeros(())}
    prod = batch.get("producer") or []
    if prod:
        gates, u = student_heads_batch(sp, [f for f, _ in prod])
        tog = torch.from_numpy(np.stack([y["toggles"] for _, y in prod]))
        out["gates"] = torch.nn.functional.binary_cross_entropy_with_logits(gates, tog, reduction="sum") / len(prod)
        if u.shape[0]:
            yu = torch.from_numpy(np.concatenate([y["replenish_u"] for _, y in prod]))
            mask = torch.from_numpy(np.concatenate([y["mask"] for _, y in prod]))
            out["inputs"] = (torch.nn.functional.huber_loss(u, yu, reduction="none", delta=HUBER_DELTA) * mask).sum() \
                / len(prod)
    out["orderer"] = ri.losses_batched(None, so, {"producer": [], "orderer": batch.get("orderer") or [],  # type: ignore[arg-type]
                                                  "accept": []})["orderer"]
    return out


class ClipCount:
    """`clip_report` streamed over a play: per network, block and column the rows at the clip (every fit's and every
    monitor's report, ruling 52 point 4)."""

    def __init__(self) -> None:
        self.hit: dict[str, np.ndarray] = {}
        self.rows: dict[str, int] = {}

    def add(self, tag: str, norm: g.FeatureNorm, f: dict[str, Any]) -> None:
        for k in norm.blocks:
            x = f.get(k)
            if x is None or not x.shape[0]:
                continue
            z = ((torch.from_numpy(norm.transform(k, x)) - getattr(norm, f"c_{k}")) / getattr(norm, f"s_{k}")).numpy()
            key = f"{tag}.{k}"
            hit = (np.abs(z) > norm.clip).sum(0)  # strictly beyond the clip (`clip_report`)
            self.hit[key] = self.hit.get(key, 0) + hit
            self.rows[key] = self.rows.get(key, 0) + int(x.shape[0])

    def report(self, line: float = 0.05) -> dict[str, Any]:
        share = {k: (self.hit[k] / max(1, self.rows[k])) for k in self.hit}
        return {"rows": dict(self.rows), "share": {k: v.round(6).tolist() for k, v in share.items()},
                "above": [f"{k}[{c}] {v[c]:.3f}" for k, v in share.items() for c in np.flatnonzero(v > line)]}


def trunk_max(net: RbStudentProducer, fs: Sequence[dict[str, Any]]) -> float:
    """The trunk's largest |hidden state| over `fs` (every block's rows after the message passing): the director's
    divergence check on the fold (ruling 54's addition)."""
    if not fs:
        return 0.0
    with torch.no_grad():
        h, pooled, _seg, _ = student_trunk_batch(net, fs)
    return float(max([pooled.abs().max()] + [v.abs().max() for v in h.values() if v.numel()]))
