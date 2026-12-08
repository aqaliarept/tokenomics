"""DAgger's student, second form (rebuild ruling 60): an exact start, with C2's repair kept.

Ruling 52's student refitted the normaliser and folded the first layers, restarting a column whose scale grew more than
2x; EXP-0164 part 5 found the student entering its first fit far under the base stack (the restart changed the gates,
the new replenish head started at a constant). Here:

- **Every existing column keeps the base stack's normaliser, unchanged**: no fold, no restart. A column whose robust
  scale on round-0 records (ruling 52's `robust_scale`) is more than `COPY_RATIO` x its old scale gets a **copy**,
  appended last to its block with that robust scale and its own centre, entering the first layer at zero weight
  (`rb_student._widen`, as v6's columns entered). The base stack's function is kept on every row, clip included; a fit
  reads the copy, clipped at +-`NORM_CLIP` in its own (wider) scale, so values the old column clamped reach it.
- **The replenish head starts as the base stack's:** u = log1p(the old head's fraction of `max_replenish`) + delta(x),
  delta a new linear layer at zero weight and bias. Before any fit the student asks exactly what the base stack asks
  (to the decode's rounding); the range to 64 x comes through delta.
- The orderer gets the same copies.

Beside the pinned `rb_student.py` (fingerprinted whole by EXP-0164's pre-registration): the student's batched forward,
heads, losses and policies are copied here over per-instance widths; `COPIED` pins the SHA-256 of the `rb_student`
functions they were copied from (a drift guard, as `eval/rb_teacher_offplan.py` does).
"""

from __future__ import annotations

import hashlib
import inspect
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from ..env.spaces import ACTION_LOGIT_BOUND as B
from . import m6_gnn as g
from . import rb_nets as rn
from . import rb_student as st

COPY_RATIO = 2.0  # a column gets a copy when its robust scale on round-0 records is more than this x its old scale
# the rb_student functions copied here (drift guard: a change there fails `copied_problems` until ported)
COPIED = {
    "student_trunk_batch": "e8da7370f0bfe4093bdd3aa9176152ff74df6cb19e20330fdd1cd6d7dce85327",
    "student_heads_batch": "e11c3539f2c7cc3885875b73343d439b20ce1a39c92fb145d9b419d09f7889e5",
    "student_losses": "1ef1c1b5f00203bb65b8c2ffd420cbad6d5dac7c29758713a5bb0f329e66e142",
    "policies": "057bbc965c49384fe44ad89c22257560eeeb518bd27fcfa221f38ad2dca539a1",
    "RbStudentProducer.student_heads": "b3632e10b6f6e6810df6c6f821ff319c40720cb31f89d924bb41da25929154a3",
}


def _src_sha(name: str) -> str:
    obj: Any = st
    for part in name.split("."):
        obj = getattr(obj, part)
    return hashlib.sha256(inspect.getsource(obj).encode()).hexdigest()


def copied_problems() -> list[str]:
    return [f"rb_student.{n} changed since it was copied ({h[:12]} -> {_src_sha(n)[:12]})"
            for n, h in COPIED.items() if _src_sha(n) != h]


# --- copies ---


def with_copies(f: Mapping[str, Any], copies: Mapping[str, Sequence[int]]) -> dict[str, Any]:
    """A view's blocks with each copied column appended last to its block (raw values; the copy's own normaliser)."""
    out = dict(f)
    for k, cols in copies.items():
        if cols and k in out and isinstance(out[k], np.ndarray) and out[k].ndim == 2:
            out[k] = np.concatenate([out[k], out[k][:, list(cols)]], 1).astype(out[k].dtype)
    return out


def choose_copies(norm: g.FeatureNorm, feats: Sequence[Mapping[str, Any]], ratio: float = COPY_RATIO
                  ) -> tuple[dict[str, list[int]], dict[str, dict[str, list[float]]]]:
    """Per block the columns whose robust scale on `feats` passes `ratio` x their old scale, with the copy's (centre,
    scale) (`rb_student.robust_scale` on the old transform: the copy is log1p'd where its column is)."""
    copies: dict[str, list[int]] = {}
    stats: dict[str, dict[str, list[float]]] = {}
    for k in norm.blocks:
        rows = [f[k] for f in feats if k in f and f[k].shape[0]]
        if not rows:
            continue
        x = norm.transform(k, np.concatenate(rows, 0).astype(np.float64))
        c, s = st.robust_scale(x)
        old = getattr(norm, f"s_{k}").numpy().astype(np.float64)
        cols = [int(i) for i in np.flatnonzero(s / np.maximum(old, 1e-30) > ratio)]
        if cols:
            copies[k] = cols
            stats[k] = {"centre": [float(c[i]) for i in cols], "scale": [float(s[i]) for i in cols],
                        "ratio": [float(s[i] / max(old[i], 1e-30)) for i in cols]}
    return copies, stats


def _widened_norm(norm: g.FeatureNorm, copies: Mapping[str, Sequence[int]],
                  stats: Mapping[str, Mapping[str, Sequence[float]]]) -> g.FeatureNorm:
    """The old normaliser with each copy's column appended (its centre and scale; log1p'd where its column is)."""
    dims = {k: getattr(norm, f"c_{k}").shape[0] + len(copies.get(k, ())) for k in norm.blocks}
    log1p = {}
    for k in norm.blocks:
        base = list(norm.log1p.get(k, ()))
        n0 = getattr(norm, f"c_{k}").shape[0]
        log1p[k] = tuple(base + [n0 + j for j, c in enumerate(copies.get(k, ())) if c in base])
    new = g.FeatureNorm(dims, log1p)
    new.clip = norm.clip
    with torch.no_grad():
        for k in norm.blocks:
            c0, s0 = getattr(norm, f"c_{k}"), getattr(norm, f"s_{k}")
            n_new = len(copies.get(k, ()))
            extra_c = torch.tensor(list(stats.get(k, {}).get("centre", [0.0] * n_new)), dtype=c0.dtype)
            extra_s = torch.tensor(list(stats.get(k, {}).get("scale", [1.0] * n_new)), dtype=s0.dtype)
            getattr(new, f"c_{k}").copy_(torch.cat([c0, extra_c]))
            getattr(new, f"s_{k}").copy_(torch.cat([s0, extra_s]))
    return new


# --- the networks ---


class StudentV2Producer(st.RbStudentProducer):
    """`RbStudentProducer` with per-instance block widths (the copies) and the replenish head as the old head + delta."""

    def __init__(self, hidden: int = g.HIDDEN, rounds: int = g.ROUNDS,
                 copies: Mapping[str, Sequence[int]] | None = None) -> None:
        super().__init__(hidden, rounds)
        self.copies = {k: [int(c) for c in v] for k, v in (copies or {}).items() if v}
        self.dims = {k: d + len(self.copies.get(k, ())) for k, d in st.S_DIMS.items()}
        for k, cols in self.copies.items():
            self.enc[k] = g._mlp(self.dims[k], hidden)
        self.norm = _widened_norm(self.norm, self.copies, {})  # sized; the values come with the state
        self.replenish_delta = nn.Linear(5 * hidden, 1)
        with torch.no_grad():
            self.replenish_delta.weight.zero_()
            self.replenish_delta.bias.zero_()

    def head_u(self, x: torch.Tensor) -> torch.Tensor:
        """u = log1p(the old head's fraction) + delta."""
        return torch.log1p(torch.sigmoid(self.replenish(x))).squeeze(-1) + self.replenish_delta(x).squeeze(-1)

    def student_heads(self, f: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        h, pooled = self._trunk(f)
        gates = self.gates(pooled)
        if not h["input"].shape[0]:
            return gates, torch.zeros(0)
        return gates, self.head_u(torch.cat([h["input"], pooled.unsqueeze(0).expand(h["input"].shape[0], -1)], 1))


class StudentV2Orderer(st.RbStudentOrderer):
    """`RbStudentOrderer` with per-instance block widths (the copies)."""

    def __init__(self, hidden: int = g.HIDDEN, rounds: int = g.ROUNDS,
                 copies: Mapping[str, Sequence[int]] | None = None) -> None:
        super().__init__(hidden, rounds)
        self.copies = {k: [int(c) for c in v] for k, v in (copies or {}).items() if v}
        for k, cols in self.copies.items():
            self.enc[k] = g._mlp(getattr(self.norm, f"c_{k}").shape[0] + len(cols), hidden)
        self.norm = _widened_norm(self.norm, self.copies, {})


def _state_with_copies(net: nn.Module, copies: Mapping[str, Sequence[int]],
                       stats: Mapping[str, Mapping[str, Sequence[float]]]) -> dict[str, torch.Tensor]:
    state = {k: v.clone() for k, v in net.state_dict().items()}
    for k, cols in copies.items():
        st._widen(state, "", k, len(cols))  # zero first-layer weights; the normaliser at (0, 1) ...
        n = state[f"norm.c_{k}"].shape[0]
        state[f"norm.c_{k}"][n - len(cols):] = torch.tensor(list(stats[k]["centre"]), dtype=torch.float32)
        state[f"norm.s_{k}"][n - len(cols):] = torch.tensor(list(stats[k]["scale"]), dtype=torch.float32)
    return state


def from_base(pm: rn.RbProducerNet, om: rn.RbOrdererNet, producer_feats: Sequence[Mapping[str, Any]],
              orderer_feats: Sequence[Mapping[str, Any]], ratio: float = COPY_RATIO
              ) -> tuple[StudentV2Producer, StudentV2Orderer, dict[str, Any]]:
    """The student carried over from the base stack (`rb_student.from_base`: exact on v6 + shares), the copies chosen on
    round-0 records (`*_feats`: the student-format features of both drivers), the delta head at zero."""
    sp1, so1 = st.from_base(pm, om)
    pc, pstats = choose_copies(sp1.norm, producer_feats, ratio)
    oc, ostats = choose_copies(so1.norm, orderer_feats, ratio)
    sp = StudentV2Producer(pm.hidden, pm.rounds, pc)
    if sp1.turn is not None:
        sp.add_turn_heads(**sp1.turn.config())
    state = _state_with_copies(sp1, pc, pstats)
    state["replenish_delta.weight"] = torch.zeros_like(sp.replenish_delta.weight)
    state["replenish_delta.bias"] = torch.zeros_like(sp.replenish_delta.bias)
    sp.load_state_dict(state)
    so = StudentV2Orderer(om.hidden, len(om.upd), oc)
    so.load_state_dict(_state_with_copies(so1, oc, ostats))
    return sp, so, {"producer": {"copies": pc, **({"stats": pstats} if pstats else {})},
                    "orderer": {"copies": oc, **({"stats": ostats} if ostats else {})}}


# --- features, batched forward, losses and policies (copied from rb_student over per-instance widths) ---


def producer_features(env: Any, pid: str, view: Any, sp: StudentV2Producer) -> dict[str, Any]:
    return with_copies(st.producer_features(env, pid, view), sp.copies)


def orderer_features(env: Any, agent: str, so: StudentV2Orderer) -> tuple[list, dict[str, Any] | None]:
    slots, f = st.orderer_features(env, agent)
    return slots, (None if f is None else with_copies(f, so.copies))


def student_trunk_batch(net: StudentV2Producer, fs: Sequence[dict[str, Any]]) -> Any:
    """`rb_student.student_trunk_batch` over the instance's widths (`net.dims`); `fs` are student-format records, the
    copies appended here."""
    fs = [with_copies(f, net.copies) for f in fs]
    Bn = len(fs)
    x, start = {}, {}
    for k, d in net.dims.items():
        x[k], start[k] = rn._rows(fs, k, d)
    seg = {k: rn._seg(fs, k) for k in net.dims}
    h = {k: net._encode(k, net.norm(k, x[k])) for k in net.dims}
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
        gctx = torch.cat([rn._segmean(h["slot"], seg["slot"], Bn), rn._segmean(h["supplier"], seg["supplier"], Bn)], 1)
        h = {"global": glob + layer["global"](torch.cat([glob, gctx], 1)),
             "product": h["product"] + (layer["product"](torch.cat([h["product"], pc, pi], 1)) if n_p else 0),
             "capacity": h["capacity"] + (layer["capacity"](torch.cat([h["capacity"], cp], 1)) if n_c else 0),
             "input": h["input"] + (layer["input"](torch.cat([h["input"], ip, si], 1)) if n_i else 0),
             "slot": h["slot"] + (layer["slot"](torch.cat([h["slot"], ss], 1)) if n_s else 0),
             "supplier": h["supplier"]}
    pooled = torch.cat([h["global"], *[rn._segmean(h[k], seg[k], Bn) for k in ("capacity", "product", "input")]], 1)
    return h, pooled, seg, start


def student_heads_batch(net: StudentV2Producer, fs: Sequence[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
    """(gate logits [B, 3], u per input row of every view): `StudentV2Producer.student_heads` over a minibatch."""
    h, pooled, seg, _ = student_trunk_batch(net, fs)
    gates = net.gates(pooled)
    if not h["input"].shape[0]:
        return gates, torch.zeros(0)
    return gates, net.head_u(torch.cat([h["input"], pooled[seg["input"]]], 1))


def student_losses(sp: StudentV2Producer, so: StudentV2Orderer, batch: Mapping[str, list],
                   inputs_loss: Any = None) -> dict[str, torch.Tensor]:
    """`rb_student.student_losses` with the v2 heads; `inputs_loss(u, label_u, mask) -> sum` (default: ruling 52's Huber
    on u; the loss form is the offline measurement's to settle)."""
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
            if inputs_loss is None:
                loss = (torch.nn.functional.huber_loss(u, yu, reduction="none", delta=st.HUBER_DELTA) * mask).sum()
            else:
                loss = inputs_loss(u, yu, mask)
            out["inputs"] = loss / len(prod)
    orders = [(with_copies(f, so.copies), y) for f, y in (batch.get("orderer") or [])]
    out["orderer"] = ri.losses_batched(None, so, {"producer": [], "orderer": orders,  # type: ignore[arg-type]
                                                  "accept": []})["orderer"]
    return out


def policies(sp: StudentV2Producer, so: StudentV2Orderer, edge: "st.EdgeCount | None" = None,
             clip: "st.ClipCount | None" = None) -> tuple[Any, Any, Any]:
    """`rb_student.policies` over the v2 nets: the v2 heads, split decode, the domain's default accept turn; `edge`
    (ADR-0074's watch on asks at the 64 x edge, which delta can reach once fitted) and `clip` as there."""
    from ..env.producer_turns import default_accept_policy
    from ..eval.rotation_routers import _flat, _matrix

    sp.eval()
    so.eval()

    def prod(env: Any, agent: str) -> np.ndarray:
        pid = env._role[agent][1]
        f = producer_features(env, pid, env.system.producer_entity_view(pid), sp)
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
                act[s.input_index[gp]] = st.decode_u(x)
        act[s.num_inputs:s.num_inputs + 3] = np.where(gates.numpy() > 0, B, -B)
        return act

    def order(env: Any, agent: str) -> np.ndarray:
        slots, f = orderer_features(env, agent, so)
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


def save(path: Any, sp: StudentV2Producer, so: StudentV2Orderer) -> str:
    torch.save({"producer": sp.state_dict(), "orderer": so.state_dict(), "producer_copies": sp.copies,
                "orderer_copies": so.copies, "turn": sp.turn.config() if sp.turn is not None else None}, path)
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def load(path: Any) -> tuple[StudentV2Producer, StudentV2Orderer]:
    d = torch.load(path, weights_only=True)
    sp = StudentV2Producer(copies=d["producer_copies"])
    if d.get("turn"):
        sp.add_turn_heads(**d["turn"])
    sp.load_state_dict(d["producer"])
    so = StudentV2Orderer(copies=d["orderer_copies"])
    so.load_state_dict(d["orderer"])
    return sp, so


__all__ = ["COPY_RATIO", "StudentV2Producer", "StudentV2Orderer", "from_base", "choose_copies", "with_copies",
           "student_trunk_batch", "student_heads_batch", "student_losses", "policies", "copied_problems"]
