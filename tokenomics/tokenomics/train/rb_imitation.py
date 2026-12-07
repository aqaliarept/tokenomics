"""Stage 1 of the learned-stack rebuild: imitation of the two strongest hand-written stacks under the new rules
(rebuild-learned-stack design.md D2, D7, D8.1, rulings 11-14; notes/1.2.md).

Two stacks, each one `RbProducerNet` + one `RbOrdererNet` fitted on its own teacher's recordings:
- `rb_imit_split`: teacher `k5_rf5x` x `makeable_split`; the orderer's scores decode as a split (the env's allocator);
- `rb_imit_whole`: teacher `k5_rf5x` x MWWk; the scores decode whole by one keyed draw (MWWk's key).
The teachers' producer is `k5_rf5x` (ruling 18: confirmed by EXP-0152; ADR-0071, held stock is free); the arms keep
their names.

Every recording and monitor episode runs under `spend_cutoff` + `by_part`, TTL 2, horizon 100, producer turns on
(the default turn policies reproduce the auction), the market view on (`v5`). No fund head (rulings 3, 10).
Labels: the teacher's gates and input fractions; the default accept decision (accept bits, priorities by rank); the
orderer's soft label (the split teacher's shares = softmax of its action row; MWW's weights for the whole teacher).

The monitor plays V (both episodes, replicates 0 / 1) with each stack, its `_def` arm (its producer and orderer with
the default accept turn; reported, never deciding, ruling 12) and its teacher. Reading per stack: `faithful` when the
paired difference of units to its teacher (EXP-0137's rule, 3 SE over worlds) is not below -3 SE at 12 and at 42 and
no guard is worse (deaths, run-down, starvation by `m6_fund_rule.guard_check`; the full-order share worse when its
paired difference is below -3 SE); else `not_faithful`, naming the size and clause.

Pre-registration `PREREG` (`--mode freeze` rewrites it from the code). Modes `timing`, `size`, `run`, `recompute`,
`freeze`; every mode but `freeze` writes `<mode>.exit` as its last act.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import pickle
import platform
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..env.spaces import ACTION_LOGIT_BOUND as B
from . import m6_gnn as g
from . import rb_nets as rn

DRIVER = "tokenomics.train.rb_imitation"
FORMAT = "rb-imitation-v1"
DIVERGED = 5  # run(): a stack's fit stopped on the divergence check (ruling 32); no monitor is played
TEACHER_PRODUCER = "entity_planner_buyahead_k5_rf5_ex"  # `k5_rf5x` (ruling 18)
SPLIT, WHOLE = "split", "whole"
STACKS = {"rb_imit_split": ("makeable_split", SPLIT), "rb_imit_whole": ("mww_keyed", WHOLE)}
DEF = "_def"
REPLICATES = (0, 1)
HORIZON = 100
# Provisional (ruling 32, after EXP-0158 attempt 4's diverged fit; DIAGNOSTICS 53): lr 1e-3 decaying geometrically to
# 1e-4 over the epochs, a checkpoint per epoch with the played one chosen on the held-out curves, a divergence stop.
# The orderer's offset penalty (the director, after the fit trace): the cross-entropy over a slot's options is blind to a
# term common to all of them, so nothing pulled the common offset back and it drifted until float32 lost the options'
# differences. `offset_penalty` x (the slot's mean logit)^2, added per multi-option slot to the orderer's loss, gives
# that offset a restoring force; one fixed coefficient, set once, never searched: at a mean of 0.03 (the
# initialisation's) it adds 1e-6, at 30 it adds about 1, the size of the cross-entropy itself.
FIT = {"epochs": 20, "batch": 64, "lr": 1e-3, "lr_end": 1e-4, "seed": 0, "clip": 1.0, "norm_decisions": 50_000,
       "diverge_factor": 10.0, "offset_penalty": 1e-3}
FLOOR_SE = 3.0
FAITHFUL, NOT_FAITHFUL = "faithful", "not_faithful"
SIZES = (12, 42)
# ruling 28: the allowances (the vCPU-h a mode's stop must fit, less what is billed) are launch arguments
# (`--allowance-vcpu-h`, recorded in sizes.json / sizes42.json / run.json), never frozen and never defaulted
R_MEMBER = {12: "k5_rf5x x makeable_split", 42: "k5_rf5x x MWW"}  # ruling 28.4: the member that sets R per size
PLAN_TRAIN_42 = 0  # ruling 25: stage 1 trains on T's 12-producer worlds only
PLAN_MONITOR_REPS_42 = ()  # ruling 27: the main run monitors V at 12 only; 42 is the second mode (`monitor42`)
MONITOR42_REPS = (0,)  # ruling 27: the second mode plays V at 42 with one replicate, on the main run's checkpoints
# Ruling 33: the 11 T-hard extension worlds (EXP-0159 attempt 2's locked extension, reserved as
# `rb_train_extension`) join imitation's T as training worlds; the report splits T's curves into T-hard (R rejects at
# least 10% on the first episode, EXP-0159's 16 kept worlds) and the rest.
REPO = Path(__file__).resolve().parents[3]
EXTENSION = REPO / "experiments" / "EXP-0159-rb-teacher-grid" / "artifacts" / "attempt-2" / "teacher"
T_HARD = ("rb-t-ws_loaded-12-calm-009", "rb-t-ws_loaded-12-calm-010", "rb-t-ws_loaded-12-calm-021",
          "rb-t-ws_loaded-12-calm-028", "rb-t-ws_loaded-12-calm-040", "rb-t-ws_loaded-12-calm-044",
          "rb-t-ws_loaded-12-calm-064", "rb-t-ws_loaded-12-calm-069", "rb-t-ws_loaded-12-calm-082",
          "rb-t-ws_loaded-12-calm-098", "rb-t-ws_loaded-12-calm-109", "rb-t-ws_loaded-12-shocked-258",
          "rb-t-ws_loaded-12-shocked-275", "rb-t-ws_loaded-12-shocked-298", "rb-t-ws_loaded-12-shocked-300",
          "rb-t-ws_loaded-12-shocked-307")
HELDOUT_SIZE, HELDOUT_REPLICATE = 12, 0  # ruling 25: held-out = the teacher monitor jobs on V at 12, replicate 0
STOP_FACTOR = 1.5
KINDS = ("producer", "orderer", "accept")
SETUP_S = 145
PREREG = Path(__file__).resolve().parent / "registry" / "rb_prereg_imitation_v1.json"
PREREG_SHA256 = "4bb413ba6609d719eb82ca7590dffcd2cf9915b37cbacfd0d4dc8388659248b9"


# --- worlds and envs ---


def entries_of(path: Path) -> list[Any]:
    """World entries of a `rb_worlds` list file (`valid_worlds.json`) with their rules."""
    from ..eval.registry import WorldEntry

    return [replace(WorldEntry.from_dict(d), fund_mechanism=d.get("fund_mechanism"),
                    partial_delivery=d.get("partial_delivery")) for d in json.loads(Path(path).read_text())["worlds"]]


def make_env(entry: Any, episode: int, replicate: int, horizon: int) -> Any:
    from ..eval.joint_stack import joint_stack_env
    from ..eval.market_env import enable_market_view
    from ..eval.routing_diagnostics import DrawKey, set_draw_key

    env = enable_market_view(joint_stack_env(entry.config(), horizon, producer_turns=True))
    set_draw_key(env, DrawKey(str(entry.id), int(episode), int(replicate)))
    return env


def _turn_view(env: Any, pid: str) -> Any:
    return replace(g._turn_view(env, pid), market=env.system.market_view(pid))


def _features(env: Any, pid: str, view: Any) -> dict[str, Any]:
    return g.features_for(view, g.producer_context(env, pid), g.FEATURES_V5)


def _orderer_features(env: Any, agent: str) -> tuple[list, dict[str, Any] | None]:
    from ..eval.rotation_routers import _slots

    aid = env._role[agent][1]
    slots = _slots(env, agent)
    if not slots:
        return slots, None
    view = env.system.product_stream_view(aid)
    f = g.orderer_features(view, slots, env.spec_.producer_ids)
    f["edge"] = rn.orderer_edges(view, slots, f)  # from the ordering agent's own view only (ruling 13)
    return slots, f


# --- recording (the teacher plays; every decision with something to decide is recorded) ---


def _split_labels(env: Any, slots: list, f: dict[str, Any], action: np.ndarray) -> list[np.ndarray]:
    """The split teacher's shares: softmax of its action row over the slot's eligible producers (the allocator's)."""
    mat = np.asarray(action, np.float64).reshape(env.spec_.k_stream, env.spec_.num_producers)
    col = {p: i for i, p in enumerate(env.spec_.producer_ids)}
    out = []
    for (k, _oid, _q, _el), cols in zip(slots, f["elig"]):
        if not cols or k >= env.spec_.k_stream:
            out.append(np.zeros(0, np.float32))
            continue
        z = np.asarray([mat[k, col[f["pids"][c]]] for c in cols])
        w = np.exp(z - z.max())
        out.append((w / w.sum()).astype(np.float32))
    return out


def record_job(job: dict) -> dict:
    from ..env.producer_turns import default_fund_policy, encode_accept_action
    from ..eval.baselines import producing_policy
    from ..eval.routing_audit import ordering_policy
    from ..eval.runner import run_episode
    from .m6_imitation import orderer_labels, producer_label

    torch.set_num_threads(1)
    entry = _entry(job)
    env = make_env(entry, job["episode"], job["replicate"], job["horizon"])
    orderer, decode = STACKS[job["stack"]]
    base_p, base_o = producing_policy(TEACHER_PRODUCER), ordering_policy(orderer)
    prod, orde, acc = [], [], []

    def p(e: Any, agent: str) -> np.ndarray:
        a = base_p(e, agent)
        pid = e._role[agent][1]
        f = _features(e, pid, e.system.producer_entity_view(pid))
        prod.append((rn.index_arrays(f, rn.PRODUCER_EDGES), producer_label(e, pid, a, f["inputs"])))
        return a

    def o(e: Any, agent: str) -> np.ndarray:
        a = base_o(e, agent)
        slots, f = _orderer_features(e, agent)
        if f is not None:
            ys = _split_labels(e, slots, f, a) if decode == SPLIT else orderer_labels(e, slots, f)
            if any(len(y) > 1 for y in ys):
                orde.append((rn.orderer_arrays(f), ys))
        return a

    def accept(e: Any, agent: str) -> np.ndarray:
        pid = e._role[agent][1]
        pa = e.system.producing_agents[pid]
        d = pa.default_turn_decision()
        lists = pa.turn_lists()
        if lists.bids or lists.reservations or lists.pending:
            view = _turn_view(e, pid)
            t = g.accept_features(pa, lists, view)
            acc.append((rn.index_arrays(_features(e, pid, view), rn.PRODUCER_EDGES), rn.index_arrays(t, rn.ACCEPT_EDGES),
                        {"acc": np.asarray(d.accept, np.float32), "y_bid": np.asarray(d.bid_priority, np.float32),
                         "y_claim": np.asarray(d.reservation_priority + d.pending_priority, np.float32)}))
        return encode_accept_action(d)

    run_episode(env, p, o, seed=job["episode"], action_seed=None, fund_policy=default_fund_policy,
                accept_policy=accept)
    return {"job": job["job_id"], "producer": prod, "orderer": orde, "accept": acc, "row": _row(env, job, "teacher")}


# --- the stack's policies ---


def policies(pm: rn.RbProducerNet, om: rn.RbOrdererNet, decode: str, default_accept: bool) -> tuple[Any, Any, Any]:
    from ..domain.producing_agent import TurnDecision
    from ..env.producer_turns import default_accept_policy, encode_accept_action
    from ..eval.rotation_routers import _flat, _matrix, _whole
    from ..eval.routing_diagnostics import draw_key, inverse_cdf, keyed_uniform

    pm.eval()
    om.eval()

    def prod(env: Any, agent: str) -> np.ndarray:
        pid = env._role[agent][1]
        f = _features(env, pid, env.system.producer_entity_view(pid))
        with torch.no_grad():
            gates, frac = pm(f)
        sp = env.spec_
        act = np.zeros(sp.producing_action_dim, dtype=np.float32)
        for gp, x in zip(f["inputs"], frac.numpy()):
            if gp in sp.input_index:
                act[sp.input_index[gp]] = float(x) * B
        act[sp.num_inputs:sp.num_inputs + 3] = np.where(gates.numpy() > 0, B, -B)
        return act

    def order(env: Any, agent: str) -> np.ndarray:
        slots, f = _orderer_features(env, agent)
        mat = _matrix(env)
        if f is None:
            return _flat(mat)
        with torch.no_grad():
            logits = om(f)
        col = {p_: i for i, p_ in enumerate(env.spec_.producer_ids)}
        key, cycle = draw_key(env), env.system.cycle_counter
        for (k, _oid, q, el), lg, cols in zip(slots, logits, f["elig"]):
            if not el or not len(cols) or k >= env.spec_.k_stream:
                continue
            z = lg.numpy().astype(np.float64)
            if decode == WHOLE:
                w = np.exp(z - z.max())
                pick = inverse_cdf(w, keyed_uniform(key, agent, cycle, k))
                mat[k, el] = _whole(el, el.index(col[f["pids"][cols[pick]]]), q)
            else:
                row = np.full(len(env.spec_.producer_ids), -B)
                for c, v in zip(cols, z):
                    row[col[f["pids"][c]]] = float(np.clip(v, -B, B))
                mat[k] = row
        return _flat(mat)

    def accept(env: Any, agent: str) -> np.ndarray:
        if default_accept:
            return default_accept_policy(env, agent)
        pid = env._role[agent][1]
        pa = env.system.producing_agents[pid]
        lists = env.system.producer_turn_lists(pid)
        if not (lists.bids or lists.reservations or lists.pending):
            return encode_accept_action(TurnDecision((), (), (), ()))
        view = _turn_view(env, pid)
        t = g.accept_features(pa, lists, view)
        with torch.no_grad():
            a, bp, cp = (x.numpy() for x in pm.accept_outputs(_features(env, pid, view), t))
        clip = lambda v: tuple(float(x) for x in np.clip(v, -B, B))  # noqa: E731
        nr = t["n_res"]
        return encode_accept_action(TurnDecision(tuple(bool(x > 0) for x in a), clip(bp), clip(cp[:nr]),
                                                 clip(cp[nr:])))

    return prod, order, accept


def _row(env: Any, job: Mapping[str, Any], arm: str) -> dict[str, Any]:
    from ..eval.gate import row_from_stats, row_to_dict, with_order_counts

    st = env.episode_stats
    r = with_order_counts(row_from_stats(job["world"], job["size"], job["regime"], job["episode"], arm,
                                         job["replicate"], st), st)
    return {**row_to_dict(r), "arm": arm, "stack": job["stack"], "world": job["world"],
            "episode": str(job["episode"]), "replicate": str(job["replicate"])}


def play_job(job: dict) -> dict[str, Any]:
    from ..env.producer_turns import default_fund_policy
    from ..eval.baselines import producing_policy
    from ..eval.routing_audit import ordering_policy
    from ..eval.runner import run_episode

    torch.set_num_threads(1)
    entry = _entry(job)
    env = make_env(entry, job["episode"], job["replicate"], job["horizon"])
    orderer, decode = STACKS[job["stack"]]
    if job["arm"] == "teacher":
        from ..env.producer_turns import default_accept_policy

        p, o, a = producing_policy(TEACHER_PRODUCER), ordering_policy(orderer), default_accept_policy
    else:
        pm, om = load_models(job["models"])
        p, o, a = policies(pm, om, decode, job["arm"].endswith(DEF))
    t0 = time.perf_counter()
    run_episode(env, p, o, seed=job["episode"], action_seed=None, fund_policy=default_fund_policy, accept_policy=a)
    return {**_row(env, job, job["arm"]), "seconds": round(time.perf_counter() - t0, 3)}


def _entry(job: Mapping[str, Any]) -> Any:
    from ..eval.registry import WorldEntry

    d = job["entry"]
    return replace(WorldEntry.from_dict(d), fund_mechanism=d.get("fund_mechanism"),
                   partial_delivery=d.get("partial_delivery"))


# --- fit ---


def _pair_loss(score: torch.Tensor, y: np.ndarray) -> torch.Tensor:
    """Pairwise logistic loss: for every pair with y_i > y_j, softplus(s_j - s_i); only the order matters."""
    if score.shape[0] < 2:
        return torch.zeros(())
    yt = torch.from_numpy(y)
    m = (yt.unsqueeze(1) > yt.unsqueeze(0)).float()
    if not m.sum():
        return torch.zeros(())
    return (torch.nn.functional.softplus(score.unsqueeze(0) - score.unsqueeze(1)) * m).sum() / m.sum()


# ruling 33 (the director's change to the stop): while a fit's training steps run, the loss functions append each
# multi-option orderer slot's mean logit and within-slot spread (max - min) here; None otherwise (held-out and
# training-set evaluations are not read).
_SLOT_PROBE: list[tuple[np.ndarray, np.ndarray]] | None = None


def slot_stats(probe: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[float, float]:
    """The epoch's median |slot mean logit| and median within-slot spread over every multi-option orderer slot its
    training steps saw; (0, 0) without one."""
    if not probe:
        return 0.0, 0.0
    means = np.concatenate([a for a, _ in probe])
    spreads = np.concatenate([b for _, b in probe])
    if not means.size:
        return 0.0, 0.0
    return float(np.median(np.abs(means))), float(np.median(spreads))


def losses(pm: rn.RbProducerNet, om: rn.RbOrdererNet, batch: Mapping[str, list]) -> dict[str, torch.Tensor]:
    out = {k: torch.zeros(()) for k in ("gates", "inputs", "orderer", "accept", "priority")}
    for f, y in batch["producer"]:
        gates, frac = pm(f)
        out["gates"] = out["gates"] + torch.nn.functional.binary_cross_entropy_with_logits(
            gates, torch.from_numpy(y["toggles"]), reduction="sum")
        if frac.shape[0]:
            out["inputs"] = out["inputs"] + (torch.nn.functional.huber_loss(
                frac, torch.from_numpy(y["replenish"]), reduction="none", delta=0.1) * torch.from_numpy(y["mask"])).sum()
    for f, ys in batch["orderer"]:
        for lg, y in zip(om(f), ys):
            if len(y) > 1:
                out["orderer"] = out["orderer"] - (torch.from_numpy(y) * torch.log_softmax(lg, 0)).sum() \
                    + FIT["offset_penalty"] * lg.mean() ** 2
                if _SLOT_PROBE is not None:
                    d = lg.detach()
                    _SLOT_PROBE.append((np.array([float(d.mean())]), np.array([float(d.max() - d.min())])))
    for f, t, y in batch["accept"]:
        a, bp, cp = pm.accept_outputs(f, t)
        if a.shape[0]:
            out["accept"] = out["accept"] + torch.nn.functional.binary_cross_entropy_with_logits(
                a, torch.from_numpy(y["acc"]), reduction="sum")
            out["priority"] = out["priority"] + _pair_loss(bp, y["y_bid"])
        if cp.shape[0]:
            out["priority"] = out["priority"] + _pair_loss(cp, y["y_claim"])
    n = {k: max(1, len(v)) for k, v in batch.items()}
    return {"gates": out["gates"] / n["producer"], "inputs": out["inputs"] / n["producer"],
            "orderer": out["orderer"] / n["orderer"], "accept": out["accept"] / n["accept"],
            "priority": out["priority"] / n["accept"]}


def losses_batched(pm: rn.RbProducerNet, om: rn.RbOrdererNet, batch: Mapping[str, list]) -> dict[str, torch.Tensor]:
    """`losses` with one forward per minibatch and kind (`rb_nets`' batched forwards): the same terms, each decision's
    outputs equal to its own forward's up to the order of float sums (the superviser's option (a), 2026-12-02;
    equivalence within 1e-6 relative in tests/test_rb_imitation.py)."""
    out = {k: torch.zeros(()) for k in ("gates", "inputs", "orderer", "accept", "priority")}
    prod = batch["producer"]
    if prod:
        fs = [f for f, _ in prod]
        gates, frac, seg_in = rn.producer_heads_batch(pm, fs)
        tog = torch.from_numpy(np.stack([y["toggles"] for _, y in prod]))
        out["gates"] = torch.nn.functional.binary_cross_entropy_with_logits(gates, tog, reduction="sum")
        if frac.shape[0]:
            rep = torch.from_numpy(np.concatenate([y["replenish"] for _, y in prod]))
            mask = torch.from_numpy(np.concatenate([y["mask"] for _, y in prod]))
            out["inputs"] = (torch.nn.functional.huber_loss(frac, rep, reduction="none", delta=0.1) * mask).sum()
    orde = batch["orderer"]
    if orde:
        logits, groups, _ = rn.orderer_batch(om, [f for f, _ in orde])
        ys = [y for _, ys in orde for y in ys]
        if logits.shape[0]:
            n_g = len(ys)
            m = torch.full((n_g,), -torch.inf).scatter_reduce(0, groups, logits.detach(), "amax")
            lse = torch.log(torch.zeros(n_g).index_add(0, groups, torch.exp(logits - m[groups]))) + m
            logp = logits - lse[groups]
            yt = torch.from_numpy(np.concatenate([np.asarray(y, np.float32) for y in ys if len(y)]))
            keep = torch.from_numpy(np.repeat([len(y) > 1 for y in ys], [len(y) for y in ys]))
            n_opt = torch.zeros(n_g).index_add(0, groups, torch.ones(logits.shape[0]))
            mean = torch.zeros(n_g).index_add(0, groups, logits) / n_opt.clamp(min=1)
            multi = torch.as_tensor([len(y) > 1 for y in ys])
            out["orderer"] = -(yt * logp * keep).sum() + FIT["offset_penalty"] * (mean[multi] ** 2).sum()
            if _SLOT_PROBE is not None:
                spread = (m - torch.full((n_g,), torch.inf).scatter_reduce(0, groups, logits.detach(), "amin"))
                _SLOT_PROBE.append((mean.detach()[multi].numpy().copy(), spread[multi].numpy().copy()))
    acc = batch["accept"]
    if acc:
        a, bp, cp, tb, tc = rn.accept_batch(pm, [f for f, _, _ in acc], [t for _, t, _ in acc])
        if a.shape[0]:
            y = torch.from_numpy(np.concatenate([y["acc"] for _, _, y in acc]))
            out["accept"] = torch.nn.functional.binary_cross_entropy_with_logits(a, y, reduction="sum")
        nb = np.cumsum([0] + [len(y["y_bid"]) for _, _, y in acc])
        nc = np.cumsum([0] + [len(y["y_claim"]) for _, _, y in acc])
        for i, (_, _, y) in enumerate(acc):
            if nb[i + 1] > nb[i]:
                out["priority"] = out["priority"] + _pair_loss(bp[nb[i]:nb[i + 1]], y["y_bid"])
            if nc[i + 1] > nc[i]:
                out["priority"] = out["priority"] + _pair_loss(cp[nc[i]:nc[i + 1]], y["y_claim"])
    n = {k: max(1, len(v)) for k, v in batch.items()}
    return {"gates": out["gates"] / n["producer"], "inputs": out["inputs"] / n["producer"],
            "orderer": out["orderer"] / n["orderer"], "accept": out["accept"] / n["accept"],
            "priority": out["priority"] / n["accept"]}


class MemoryStore:
    """Samples held in memory, read by global index per kind (the fit's view of `RecStore`)."""

    def __init__(self, samples: Mapping[str, list]) -> None:
        self.samples = samples

    def count(self, kind: str) -> int:
        return len(self.samples[kind])

    def get(self, kind: str, idx: Any) -> list:
        return [self.samples[kind][int(i)] for i in idx]


class RecStore:
    """A stack's record jobs, every decision addressed by its global index per kind (job order, then its position in
    the job): one `pread` and unpickle per decision (the superviser's review of 08637987: the fit keeps the per-sample
    method's global minibatches, so it needs random access, not shards). The parent holds the index (file, offset,
    length per decision), never the samples."""

    def __init__(self, paths: Sequence[Path]) -> None:
        self.data = [Path(p).with_suffix(".dec") for p in paths]
        idx = [np.load(p) for p in paths]
        self.where = {}
        for k in KINDS:
            fid = np.concatenate([np.full(len(i[k]), n, np.int32) for n, i in enumerate(idx)]) if idx else \
                np.zeros(0, np.int32)
            pos = np.concatenate([i[k] for i in idx]) if idx else np.zeros((0, 2), np.int64)
            self.where[k] = (fid, pos.reshape(-1, 2))
        self._fds: list[int] | None = None

    def count(self, kind: str) -> int:
        return int(self.where[kind][0].shape[0])

    def get(self, kind: str, idx: Any) -> list:
        import os

        if self._fds is None:
            self._fds = [os.open(p, os.O_RDONLY) for p in self.data]
        fid, pos = self.where[kind]
        return [pickle.loads(os.pread(self._fds[fid[i]], int(pos[i, 1]), int(pos[i, 0]))) for i in idx]

    def close(self) -> None:
        import os

        for fd in self._fds or []:
            os.close(fd)
        self._fds = None


def epoch_lr(epoch: int, epochs: int, lr: float = FIT["lr"], lr_end: float = FIT["lr_end"]) -> float:
    """The learning rate of epoch `epoch` (0-based): geometric from `lr` to `lr_end` over the epochs."""
    return lr if epochs <= 1 else lr * (lr_end / lr) ** (epoch / (epochs - 1))


def diverged(curve: Sequence[Mapping[str, float]], slot_offset: Sequence[float],
             factor: float = FIT["diverge_factor"]) -> dict[str, Any] | None:
    """The divergence stop (ruling 32; the logit clause as the director changed it with ruling 33): after an epoch, a
    head's mean training loss above `factor` x its first-epoch value, or the epoch's median |slot mean logit| (over
    the multi-option orderer slots of its training steps) above `factor` x the first epoch's; None while neither. The
    largest logit and the within-slot spread are reported, never stopping (they carry the learned spread)."""
    if len(curve) < 2:
        return None
    heads = [k for k, v in curve[-1].items() if curve[0].get(k, 0.0) > 0 and v > factor * curve[0][k]]
    offset = bool(slot_offset and slot_offset[0] > 0 and slot_offset[-1] > factor * slot_offset[0])
    if not heads and not offset:
        return None
    return {"epoch": len(curve), "heads": heads, "slot_offset": offset,
            "losses": dict(curve[-1]), "slot_offset_median": slot_offset[-1] if slot_offset else None}


def played_epoch(held: Sequence[Mapping[str, float]]) -> int:
    """The played checkpoint (ruling 32, stated before the run): the epoch (0-based) with the lowest equal-weight mean
    over heads of (held-out loss / that head's epoch-1 held-out loss), the earlier epoch on a tie; a head whose
    epoch-1 loss is 0 counts 1."""
    if not held:
        return -1
    heads = sorted(held[0])
    score = [sum((h[k] / held[0][k]) if held[0][k] > 0 else 1.0 for k in heads) / len(heads) for h in held]
    return min(range(len(score)), key=lambda e: (score[e], e))


def fit_store(store: Any, epochs: int = FIT["epochs"], seed: int = FIT["seed"], lr: float = FIT["lr"],
              batch: int = FIT["batch"], loss_fn: Any = None, heldout: Any = None, lr_end: float = FIT["lr_end"],
              diverge_factor: float = FIT["diverge_factor"], train_eval: Mapping[str, Any] | None = None
              ) -> tuple[rn.RbProducerNet, rn.RbOrdererNet, dict]:
    """Adam over shuffled minibatches (each kind in proportion), gradient-norm clip, the normalisers fitted first on a
    fixed stride of the samples; deterministic under its seed. The per-sample method exactly: one permutation per kind
    over the global job-order index each epoch (drawn in the order producer, orderer, accept), the same steps per
    epoch, each minibatch read from `store` by index; one forward per minibatch and kind (`losses_batched`, the
    superviser's option (a)). `loss_fn` = `losses` gives the per-sample loop (the equivalence test). `heldout` (a store):
    after each epoch its loss per head (`evaluate`, ruling 25's report), never used by the fit."""
    loss_fn = losses_batched if loss_fn is None else loss_fn
    torch.manual_seed(seed)
    pm, om = rn.RbProducerNet(), rn.RbOrdererNet()
    pm.add_turn_heads()
    picked, held = 0, []
    for k, net in (("producer", pm), ("orderer", om)):
        n_k = store.count(k)
        sub = store.get(k, range(0, n_k, max(1, n_k // FIT["norm_decisions"])))
        picked += len(sub)
        net.norm.fit([f for f, _ in sub])
        del sub
    # the turn heads' own normaliser (`TurnHeads.norm`), fitted on the accept turns' bid and claim rows as M6 fits it
    # (`m6_turn_imitation`); left at the identity it clipped every raw column at 5 (the director's audit C1, 2026-12-07)
    n_a = store.count("accept")
    if pm.turn is not None and n_a:
        sub = store.get("accept", range(0, n_a, max(1, n_a // FIT["norm_decisions"])))
        picked += len(sub)
        blank = {k: np.zeros((0, v), np.float32) for k, v in pm.turn.dims.items()}
        pm.turn.norm.fit([{**blank, **{k: t[k] for k in pm.turn.dims if k in t}} for _, t, _ in sub])
        del sub
    params = list(pm.parameters()) + list(om.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    rng = np.random.default_rng(seed)
    curve: list[dict[str, float]] = []
    n = max(store.count(k) for k in KINDS)
    steps = max(1, n // batch)
    seen = {"max": 0.0}
    hook = om.out.register_forward_hook(
        lambda m, i, o: seen.__setitem__("max", max(seen["max"], float(o.detach().abs().max()))) if o.numel() else None)
    states: list[dict[str, Any]] = []
    tev: list[dict[str, dict[str, float]]] = []
    max_logit: list[float] = []
    offsets: list[float] = []
    spreads: list[float] = []
    global _SLOT_PROBE
    lrs: list[float] = []
    stop = None
    for ep in range(epochs):
        lrs.append(epoch_lr(ep, epochs, lr, lr_end))
        for grp in opt.param_groups:
            grp["lr"] = lrs[-1]
        seen["max"] = 0.0
        idx = {k: rng.permutation(store.count(k)) for k in KINDS}
        tot: dict[str, float] = {}
        probe: list[tuple[np.ndarray, np.ndarray]] = []
        for st in range(steps):
            b = {k: store.get(k, idx[k][st * len(idx[k]) // steps:(st + 1) * len(idx[k]) // steps]) for k in KINDS}
            _SLOT_PROBE = probe
            try:
                ls = loss_fn(pm, om, b)
            finally:
                _SLOT_PROBE = None
            loss = sum(ls.values())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, FIT["clip"])
            opt.step()
            for k, v in ls.items():
                tot[k] = tot.get(k, 0.0) + float(v.detach()) / steps
        curve.append(tot)
        max_logit.append(seen["max"])
        off, spr = slot_stats(probe)
        del probe
        offsets.append(off)
        spreads.append(spr)
        states.append({"producer": {k: v.detach().clone() for k, v in pm.state_dict().items()},
                       "orderer": {k: v.detach().clone() for k, v in om.state_dict().items()}})
        stop = diverged(curve, offsets, diverge_factor)
        if stop is not None:  # the divergence stop: the run reports and plays no monitor
            break
        seen_max = seen["max"]
        if heldout is not None:
            held.append(evaluate(pm, om, heldout, batch))
        if train_eval:  # ruling 33: T-hard and the rest of T, apart
            tev.append({k: evaluate(pm, om, s, batch) for k, s in train_eval.items()})
        seen["max"] = seen_max
    hook.remove()
    pick = played_epoch(held) if heldout is not None and held and stop is None else len(states) - 1
    pm.load_state_dict(states[pick]["producer"])
    om.load_state_dict(states[pick]["orderer"])
    return pm, om, {"curve": curve, "steps_per_epoch": steps, "norm_picked": picked, "epoch_lr": lrs,
                    "max_orderer_logit": max_logit, "slot_offset_median": offsets, "slot_spread_median": spreads,
                    "played_epoch": pick + 1, "diverged": stop,
                    "played_rule": "lowest equal-weight mean over heads of held-out / epoch-1 held-out, earlier on a tie"
                    } | ({"heldout_curve": held} if heldout is not None else {}) | (
                        {"train_eval_curve": tev} if train_eval else {})


def evaluate(pm: rn.RbProducerNet, om: rn.RbOrdererNet, store: Any, batch: int = FIT["batch"]) -> dict[str, float]:
    """The loss per head on every decision of `store`, in job order, by minibatches as the fit takes them (each kind
    in proportion), averaged over the minibatches; no gradient (ruling 25: the per-epoch held-out curve)."""
    n = max(store.count(k) for k in KINDS)
    steps = max(1, n // batch)
    tot: dict[str, float] = {}
    with torch.no_grad():
        for st in range(steps):
            b = {k: store.get(k, range(st * store.count(k) // steps, (st + 1) * store.count(k) // steps)) for k in KINDS}
            for k, v in losses_batched(pm, om, b).items():
                tot[k] = tot.get(k, 0.0) + float(v) / steps
    return tot


def input_fidelity(pm: rn.RbProducerNet, store: "RecStore", producers: int = HELDOUT_SIZE) -> dict[str, Any]:
    """Ruling 25's report: the input-quantity head's mean absolute error against k5_rf5x's replenish fractions, split by
    whether the teacher's fraction moved since the same producer's previous cycle (any masked input differing) or not;
    a record holds one decision per producer per cycle, in producer order, so the previous one is `producers` back.
    The first cycle and producers without input rows are left out."""
    out = {"moved": [0, 0.0], "unchanged": [0, 0.0]}
    with torch.no_grad():
        for fi in range(len(store.data)):
            sel = [i for i in range(store.count("producer")) if store.where["producer"][0][i] == fi]
            samples = store.get("producer", sel)
            for i0 in range(0, len(samples), 256):
                part = samples[i0:i0 + 256]
                if not any(f["input"].shape[0] for f, _ in part):
                    continue
                _, frac, seg = rn.producer_heads_batch(pm, [f for f, _ in part])
                frac = frac.numpy()
                seg = seg.numpy()
                for j, (f, y) in enumerate(part):
                    i = i0 + j
                    m = y["mask"] > 0
                    if not m.any() or i < producers:
                        continue
                    prev = samples[i - producers][1]
                    moved = prev["replenish"].shape == y["replenish"].shape and \
                        bool(np.any(np.abs(prev["replenish"][m] - y["replenish"][m]) > 0))
                    err = float(np.abs(frac[seg == j][m] - y["replenish"][m]).mean())
                    cell = out["moved" if moved else "unchanged"]
                    cell[0] += 1
                    cell[1] += err
    return {k: {"decisions": n, "mae": (e / n if n else None)} for k, (n, e) in out.items()}


def orderer_fidelity(om: rn.RbOrdererNet, store: "RecStore") -> dict[str, Any]:
    """The orderer head on the held-out routing decisions (the director, 2026-12-02): over every slot with more than
    one eligible producer, the share whose highest score is the teacher's highest weight (top-1) and the mean
    cross-entropy against the teacher's weights."""
    n = top = 0
    nll = 0.0
    with torch.no_grad():
        idx = list(range(store.count("orderer")))
        for i0 in range(0, len(idx), 256):
            part = store.get("orderer", idx[i0:i0 + 256])
            logits, groups, _ = rn.orderer_batch(om, [f for f, _ in part])
            ys = [np.asarray(y, np.float64) for _, yy in part for y in yy]
            g = groups.numpy()
            lg = logits.numpy().astype(np.float64)
            for gid, y in enumerate(ys):
                if len(y) <= 1:
                    continue
                z = lg[g == gid]
                logp = z - (np.log(np.exp(z - z.max()).sum()) + z.max())
                n += 1
                top += int(np.argmax(z) == np.argmax(y))
                nll -= float((y * logp).sum())
    return {"slots": n, "top1": top / n if n else None, "nll": nll / n if n else None}


def flat_epoch(curve: Sequence[Mapping[str, float]] | None, rel: float = 0.01) -> dict[str, int | None]:
    """Per head, the first epoch (1-based) whose held-out loss is within `rel` of the last epoch's: how early the
    curve flattens (reported, for the epoch count of a later fit)."""
    if not curve:
        return {}
    last = curve[-1]
    return {k: next((e + 1 for e, c in enumerate(curve) if abs(c[k] - last[k]) <= rel * abs(last[k])), None)
            for k in last}


def _fit_stack(task: tuple) -> dict[str, Any]:
    """One stack's fit in its own process (the superviser's lever 1): single-threaded torch and the same seeds, so it
    gives what a serial fit gives; the checkpoint goes to `<path>.tmp` (moved into place by the parent). With held-out
    records (ruling 25): the per-epoch held-out loss per head and, after the fit, the input head's fidelity split."""
    stack, paths, epochs, mpath = task[:4]
    held_paths = task[4] if len(task) > 4 else []
    groups = task[5] if len(task) > 5 else {}  # ruling 33: {"hard": paths, "rest": paths}, evaluated each epoch
    torch.set_num_threads(1)
    store = RecStore([Path(p) for p in paths])
    held = RecStore([Path(p) for p in held_paths]) if held_paths else None
    tev = {k: RecStore([Path(p) for p in ps]) for k, ps in groups.items() if ps}
    try:
        pm, om, info = fit_store(store, epochs=epochs, heldout=held, train_eval=tev or None)
        if held is not None:
            info["input_fidelity"] = input_fidelity(pm, held)
            info["orderer_fidelity"] = orderer_fidelity(om, held)
    finally:
        store.close()
        if held is not None:
            held.close()
        for s in tev.values():
            s.close()
    return info | {"models_sha256": save_models(Path(mpath), pm, om, publish=False)}


def fit_stacks(tasks: Sequence[tuple], workers: int) -> dict[str, dict[str, Any]]:
    """Each stack's fit, in parallel processes when `workers` > 1 (one per stack), else serially in this process."""
    if workers <= 1 or len(tasks) <= 1:
        return {t[0]: _fit_stack(t) for t in tasks}
    with ProcessPoolExecutor(min(workers, len(tasks)), mp_context=get_context("spawn")) as ex:
        return dict(zip([t[0] for t in tasks], ex.map(_fit_stack, tasks)))


def fit(samples: Mapping[str, list], epochs: int = FIT["epochs"], seed: int = FIT["seed"],
        lr: float = FIT["lr"], batch: int = FIT["batch"]) -> tuple[rn.RbProducerNet, rn.RbOrdererNet, dict]:
    """`fit_store` on samples held in memory."""
    return fit_store(MemoryStore(samples), epochs, seed, lr, batch)


def save_models(path: Path, pm: rn.RbProducerNet, om: rn.RbOrdererNet, publish: bool = True) -> str:
    """Written to `<path>.tmp`; `publish` moves it into place (a kill never leaves a cut checkpoint under `path`)."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"producer": pm.state_dict(), "orderer": om.state_dict()}, tmp)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    if publish:
        tmp.replace(path)
    return digest


def load_models(path: str) -> tuple[rn.RbProducerNet, rn.RbOrdererNet]:
    d = torch.load(path, weights_only=True)
    pm, om = rn.RbProducerNet(), rn.RbOrdererNet()
    pm.add_turn_heads()
    pm.load_state_dict(d["producer"])
    om.load_state_dict(d["orderer"])
    return pm, om


# --- the reading ---


def _share(r: Mapping[str, Any]) -> float:
    placed = float(r.get("orders_placed") or 0)
    return float(r.get("orders_full") or 0) / placed if placed else 0.0


def reading(rows: Sequence[Mapping[str, Any]], sizes: Sequence[int] = SIZES) -> dict[str, Any]:
    """Per stack and size the paired difference to its teacher (EXP-0137's rule), the guards, the label; the `_def`
    arms reported the same way, never deciding."""
    from .m6_fund_rule import guard_check, paired_units

    from . import order_es_worlds as ow

    out: dict[str, Any] = {"format": FORMAT, "stacks": {}, "lines": {
        "run_down_x": ow.X_RUNDOWN, "starvation_y": ow.Y_STARVATION, "side_effect_params": ow.SIDE_EFFECT_PARAMS.name,
        "note": "the run-down and starvation guards read v2's X / Y (`m6_fund_rule.guard_check`)"}}
    for stack in STACKS:
        res: dict[str, Any] = {"sizes": {}}
        failing = []
        for size in sizes:
            mine = [r for r in rows if r["stack"] == stack and int(r["size"]) == size]
            teacher = [r for r in mine if r["arm"] == "teacher"]
            cell: dict[str, Any] = {}
            for arm in (stack, stack + DEF):
                arm_rows = [r for r in mine if r["arm"] == arm]
                if not arm_rows or not teacher:
                    cell[arm] = {"reading": "not_played"}
                    continue
                units = paired_units(teacher, arm_rows)
                full = paired_units(teacher, arm_rows, _share)
                gc = guard_check(arm_rows, [r | {"arm": arm} for r in teacher], arm)  # one arm name per comparison
                full_worse = full["se"] is not None and full["mean"] is not None and full["mean"] < -FLOOR_SE * full["se"]
                below = units["se"] is not None and units["mean"] is not None and units["mean"] < -FLOOR_SE * units["se"]
                worse = list(gc["worse"]) + (["full_order_share"] if full_worse else [])
                held = paired_units(teacher, arm_rows, lambda r: float(r.get("holding_units_per_cycle") or 0.0))
                cell[arm] = {"units": {k: v for k, v in units.items() if k != "diffs"}, "full_order_share":
                             {k: v for k, v in full.items() if k != "diffs"}, "guards_worse": worse,
                             "units_below_3se": below, "deciding": arm == stack,
                             # ruling 17: held stock is reported in every reading, never deciding
                             "held_stock": {k: v for k, v in held.items() if k != "diffs"} | {"deciding": False}}
                if arm == stack and (below or worse):
                    failing.append(f"{size}: " + ", ".join((["units below -3 SE"] if below else []) + worse))
            res["sizes"][str(size)] = cell
        played = all(res["sizes"][str(s)][stack].get("reading") != "not_played" for s in sizes)
        res["reading"] = (NOT_FAITHFUL if failing else FAITHFUL) if played else "undefined"
        res["failing"] = failing
        # ruling 27: the 12 part read on its own; `faithful` needs both parts, so with 12 played and 42 not yet
        # the stack reads `pending_42` and its 12 part decides whether the 42 mode plays it
        f12 = [x for x in failing if x.startswith("12:")]
        if res["sizes"].get("12", {}).get(stack, {}).get("reading") != "not_played" and "12" in res["sizes"]:
            res["reading_12"] = NOT_FAITHFUL if f12 else FAITHFUL
            if res["sizes"].get("42", {}).get(stack, {}).get("reading") == "not_played":
                res["reading"] = "pending_42"
        out["stacks"][stack] = res
    return out


# --- pre-registration ---


def code_fingerprints() -> dict[str, str]:
    def src(fns: Sequence[Any]) -> str:
        return hashlib.sha256("".join(inspect.getsource(f) for f in fns).encode()).hexdigest()

    return {"networks": hashlib.sha256(Path(rn.__file__).read_bytes()).hexdigest(),
            "recording": src([make_env, _turn_view, _features, _orderer_features, _split_labels, record_job]),
            "policies": src([policies, play_job]), "fit": src([_pair_loss, losses, losses_batched, MemoryStore, RecStore, epoch_lr, slot_stats, diverged, played_epoch, fit_store, evaluate, input_fidelity,
                        orderer_fidelity, _fit_stack, fit_stacks, fit]),
            "reading": src([_share, reading, diverged_reading, reported, flat_epoch, monitor42]), "size_rule": src([size_plan, kind_of, counts_of]),
            "timing": src([timing_run, _timing_fit, _reset_peak, _measured, _measured_record, _measured_play]),
            "runner": src([run, train_list, _run_pool, _rec_path, _save_rec, _rec_counts, _rec_problems, _heal, _write_atomic,
                             _append_row, _read])}


# Freezes, all before any reading: 8a02987e687b (first); f5d98ab592c8 (ruling 20's rules); 0b3bed276778 (1.3's review
# fixes); 5b9f54a0a69a (option (a): the batched fit read by random access, the per-sample method's permutations, steps
# and seeds; parallel stack fits; edge index arrays). Frozen again for ruling 25 (the director, 2026-12-02, after
# EXP-0158): stage 1 trains on T's 12-producer worlds only (the 42 training floor 0) and monitors V at 12 with both
# replicates and at 42 with one; stage 1's share 18; the teacher's monitor jobs on V at 12, replicate 0, are recorded
# as the held-out set (per-epoch held-out loss per head; the input head's fidelity split by buy-ahead moves), reported
# only. The method is unchanged (no subsampling, 20 epochs). b391fee107ba was that freeze; its run (EXP-0158
# attempt 2) stopped at the size step. Frozen again after it: the director's report additions (the orderer head's
# held-out fidelity and each head's flattening epoch) and two size-model fixes (each record class at its own measured
# rate; a fit process at its own measured base, timed in child processes as the run's fits run). cab7281ed52a was
# that freeze, never run. Frozen again for ruling 27: the main run monitors V at 12 only and reads `pending_42`; the 42
# monitor is the pinned second mode (`size42` / `monitor42`: V at 42, replicate 0, the main run's checkpoints by
# SHA-256, the stacks faithful at 12 only, its stop inside stage 1's 20). No reading.
# 23c18ace5066 was that freeze; its run (EXP-0158 attempt 3) stopped at the size step (stop 14.51 > 18 - 9.28).
# Frozen again for ruling 28 (a16e4f49): the allowances out of the document (launch arguments: 27 for the main run,
# 32 for the 42 mode), `reason` naming stop, room and billed whenever `run` is false, the member that sets R per size
# named in the reported section. Method unchanged. No reading.
# ebb149ab46ff was that freeze; its run (EXP-0158 attempt 4) diverged (DIAGNOSTICS 53). Frozen again for ruling 33
# (5409f04d): the orderer's offset penalty, lr 1e-3 -> 1e-4, a checkpoint per epoch with the played epoch chosen on the
# held-out curves, the divergence stop (no monitor after it; its logit clause reads the median |slot mean logit|, the
# director's change: the largest logit carries the learned spread), the 11 T-hard extension worlds in T, T-hard's curves
# apart. 18210b68 (9cd1970f) was frozen before that change and never ran.
# 8e15240a was ruling 33's freeze, played by EXP-0158 attempt 5 (run commit e9e310cc). Frozen again for the director's
# audit of implicit limits (C1, 2026-12-07): the turn heads' FeatureNorm is now fitted on the accept turns' rows; it
# stayed the identity in attempts 4 and 5, so their accept heads read raw columns clipped at 5.
REFROZEN = {"previous_sha256": "8e15240a48cecfa6c43bb67a2ef42d68802c4ff568eac1d426760dc677cb997b",
            "first_sha256": "8a02987e687b57ba260f2dfd024101157f94908cdc29ffef82dfe417730f240d",
            "earlier": {"ebb149ab46fffb563d5ad42069820b1ff07b7156f7d0f7f382ce2ee3bab81e17": "attempt 4 (diverged)",
                        "8e15240a48cecfa6c43bb67a2ef42d68802c4ff568eac1d426760dc677cb997b": "attempt 5 (ruling 33)"},
            "reason": "the implicit-limits audit C1: the turn heads' normaliser fitted on the accept turns' bid and "
                      "claim rows (it was the identity); ruling 33's fit unchanged otherwise; no reading"}


def document() -> dict[str, Any]:
    return {"format": "rb-prereg-imitation-v1", "driver": DRIVER, "teacher_producer": TEACHER_PRODUCER,
            "stacks": {k: list(v) for k, v in STACKS.items()}, "def_suffix": DEF, "replicates": list(REPLICATES),
            "horizon": HORIZON, "fit": FIT, "floor_se": FLOOR_SE, "sizes": list(SIZES),
            "size_rule": {"estimate": "from the timing on the run's worker (size_plan / monitor42's size42)",
                          "stop_factor": STOP_FACTOR, "runs_if": "stop <= allowance - billed",
                          "allowance": "a launch argument (--allowance-vcpu-h), recorded in sizes.json / "
                                       "sizes42.json / run.json; a missing one is refused (ruling 28)",
                          "cut_order": [], "floors": {"train_worlds_42": PLAN_TRAIN_42, "12": "never cut",
                                                      "42_mode": "whole or not at all"}},
            "r_member": {str(k): v for k, v in R_MEMBER.items()},
            "train_extension": {"dir": str(EXTENSION.relative_to(REPO)), "sha256": hashlib.sha256(
                (EXTENSION / "extension" / "extension.json").read_bytes()).hexdigest()},
            "t_hard": list(T_HARD),
            "played_epoch_rule": "lowest equal-weight mean over heads of held-out / epoch-1 held-out, earlier on a tie",
            "divergence_stop": "a head's training loss above diverge_factor x its epoch-1 value, or the median |slot mean "
                               "logit| over the multi-option orderer slots of the epoch's training steps above "
                               "diverge_factor x epoch 1's; then no monitor. The largest orderer logit and the median "
                               "within-slot spread (max - min) are reported per epoch, never stopping",
            "plan": {"train_worlds_42": PLAN_TRAIN_42, "monitor_reps_42": list(PLAN_MONITOR_REPS_42),
                     "monitor42": {"replicates": list(MONITOR42_REPS),
                                   "plays": "stacks whose 12 part reads faithful, on the main run's checkpoints"},
                     "heldout": {"size": HELDOUT_SIZE, "replicate": HELDOUT_REPLICATE}}, "features": g.FEATURES_V5,
            "rules": ["spend_cutoff", "by_part", "ttl 2", "producer_turns", "market_view"], "x86": True,
            "refrozen": REFROZEN, "code_fingerprints": code_fingerprints()}


def prereg_problems() -> list[str]:
    if not PREREG.exists():
        return [f"{PREREG.name} is missing (run --mode freeze, then pin PREREG_SHA256)"]
    raw = PREREG.read_bytes()
    out = [] if hashlib.sha256(raw).hexdigest() == PREREG_SHA256 else [f"{PREREG.name}: not the pinned sha256"]
    doc, want = json.loads(raw), document()
    return out + [f"{PREREG.name}: {k} differs from the code" for k in sorted(set(doc) | set(want))
                  if doc.get(k) != want.get(k)]


def freeze() -> str:
    text = json.dumps(document(), indent=1, sort_keys=True) + "\n"
    PREREG.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


# --- jobs, size, driver ---


def jobs(train: Sequence[Any], valid: Sequence[Any], horizon: int, models: Mapping[str, str] | None = None,
         train_per_size: Mapping[int, int] | None = None,
         monitor_reps_42: Sequence[int] = REPLICATES) -> dict[str, list[dict]]:
    rec, mon = [], []
    for stack in STACKS:
        n_by: dict[int, int] = {}
        for e in train:
            if train_per_size and n_by.get(e.size, 0) >= train_per_size.get(e.size, 10 ** 9):
                continue
            n_by[e.size] = n_by.get(e.size, 0) + 1
            for ep in e.episode_seeds:
                rec.append(_job(e, ep, 0, horizon, stack, "teacher", None))
        for e in valid:
            for ep in e.episode_seeds:
                for r in (monitor_reps_42 if e.size == 42 else REPLICATES):
                    for arm in ("teacher", stack, stack + DEF):
                        mon.append(_job(e, ep, r, horizon, stack, arm, (models or {}).get(stack)))
    return {"record": rec, "monitor": mon}


def _job(e: Any, ep: int, r: int, horizon: int, stack: str, arm: str, models: str | None) -> dict:
    d = e.to_dict() | {"fund_mechanism": e.fund_mechanism, "partial_delivery": e.partial_delivery}
    return {"job_id": f"{stack}|{arm}|{e.id}|{ep}|{r}", "entry": d, "world": e.id, "size": e.size, "regime": e.regime,
            "episode": int(ep), "replicate": int(r), "horizon": horizon, "stack": stack, "arm": arm, "models": models}


def train_list() -> list[Any]:
    """Imitation's training worlds (ruling 33): T (`rb_worlds.train_list`) and the locked T-hard extension's kept
    worlds, in that order; the extension read through its lock (`rb_teacher_grid.extension_worlds`)."""
    from ..eval.rb_teacher_grid import extension_worlds
    from . import rb_worlds as rw

    return list(rw.train_list()) + list(extension_worlds(EXTENSION))


def kind_of(job: Mapping[str, Any], phase: str) -> str:
    """A job's price class (2.2's lesson, ruling 20 applied to stage 1): phase, size, family and, for the monitor,
    whether a teacher or a learned network plays (`_def` arms are learned)."""
    arm = "teacher" if job["arm"] == "teacher" else "learned"
    return f"{phase}/{job['size']}/{job['entry']['family']}/{arm}"


def counts_of(js: Mapping[str, list[dict]], horizon: int) -> dict[str, Any]:
    """Job counts per price class and the 42-producer training worlds; the decisions each record job gives are the
    timing's measured counts per class (`size_plan`, review fix 4)."""
    jobs_n: dict[str, int] = {}
    for phase in ("record", "monitor"):
        for j in js[phase]:
            k = kind_of(j, phase)
            jobs_n[k] = jobs_n.get(k, 0) + 1
    hard: dict[str, int] = {}
    for j in js["record"]:
        if j["world"] in T_HARD:
            k = kind_of(j, "record")
            hard[k] = hard.get(k, 0) + 1
    return {"jobs": dict(sorted(jobs_n.items())), "42_worlds": len({j["world"] for j in js["record"] if j["size"] == 42}),
            "hard_records": dict(sorted(hard.items()))}


def size_plan(timing: Mapping[str, Any], counts: Mapping[str, Any], billed: float, max_vcpu: int | None = None,
              train_cut: Sequence[int] = (), *, allowance: float) -> dict[str, Any]:
    """Arithmetic only (ruling 20's rules for stage 1): each job priced by its class (`timing["price_s"]`, its wall
    seconds measured under the timing's full load); `run` records each stack on the pool, fits it in the parent while
    the pool idles, then plays the monitor on the pool, so wall = sum over stacks of max(record / W, longest record) +
    fit + max(monitor / W, longest monitor) + setup, on each dedicated type with W its workers: its vCPU, capped so that
    W x the largest job's peak memory fits RAM_MARGIN of its RAM, and a type is skipped when the parent's peak does
    not (base + decisions of one stack x the larger of the fit's MB per decision and the held samples' plus their
    pickle's at assembly, all measured by the timing; review fix 3), billed = wall x vCPU; the fit's seconds = its
    measured seconds per decision x the decisions, each record class giving the timing's measured decisions per job
    (review fix 4); the type with the least billed vCPU-h is chosen, within `max_vcpu` (a real size: the timing's load
    width). Runs if 1.5 x estimate fits `allowance` (a launch argument, ruling 28) less what is billed. Ruling 25's plan: no 42-producer training
    world (`PLAN_TRAIN_42`), the 42 monitor with one replicate (`PLAN_MONITOR_REPS_42`), the held-out evaluation each
    epoch priced at the timing's measured seconds per held-out decision; no cut (`train_cut` stays for a later plan)."""
    from ..eval.plan_ceiling_read import CCX_RAM_GB, CCX_TYPES, RAM_MARGIN

    price, rss = timing["price_s"], timing["rss_mb"]
    missing = sorted(k for k in counts["jobs"] if k not in price)
    if missing:
        raise ValueError(f"the timing priced no job of class {missing[0]} (and {len(missing) - 1} more)")
    per_job = timing["decisions_per_job"]
    missing = sorted(k for k in counts["jobs"] if k.startswith("record/") and k not in per_job)
    if missing:
        raise ValueError(f"the timing measured no decisions for class {missing[0]} (and {len(missing) - 1} more)")
    mem = timing["memory"]
    mb_per = mem["mb_per_decision"]
    split = timing.get("decisions_per_job_kind", {})
    missing = sorted(k for k in counts["jobs"] if k.startswith("record/") and k not in split)
    if missing:
        raise ValueError(f"the timing measured no decisions for class {missing[0]} (and {len(missing) - 1} more)")
    n42_all = max(1, counts["42_worlds"])

    def decisions(n42: int) -> float:
        return sum(per_job[k] * n * (n42 / n42_all if k.split("/")[1] == "42" else 1.0)
                   for k, n in counts["jobs"].items() if k.startswith("record/"))

    def kind_n(n42: int, k: str) -> float:  # one stack's decisions of kind k
        return sum(split[c].get(k, 0) * n * (n42 / n42_all if c.split("/")[1] == "42" else 1.0)
                   for c, n in counts["jobs"].items() if c.startswith("record/")) / len(STACKS)

    def picked(n42: int) -> float:  # the normalisers' stride samples (producer and orderer) of one stack
        return sum(math.ceil(kind_n(n42, k) / max(1, int(kind_n(n42, k)) // FIT["norm_decisions"]))
                   for k in ("producer", "orderer") if kind_n(n42, k))

    # the held-out decisions (both stacks): V's teacher monitor jobs at 12, replicate 0, priced as their family's record
    held_dec = sum(per_job.get(c.replace("monitor/", "record/"), 0) * n / len(REPLICATES)
                   for c, n in counts["jobs"].items() if c.startswith(f"monitor/{HELDOUT_SIZE}/") and c.endswith("/teacher"))

    by_class = timing.get("fit_by_class", {})

    def rate(c: str, k: str) -> float:  # a record class's measured seconds per decision, else the blend
        blend = {"compute_s_per_decision_epoch": "fit_s_per_decision_epoch"}.get(k, k)
        return by_class.get(c, {}).get(k, timing.get(blend, 0.0))

    def fit_seconds(n42: int) -> float:  # both stacks' serial seconds: every epoch's compute and reads per record class,
        # the stride reads, and every epoch's held-out evaluation (priced as its family's 12-producer record class)
        train = sum(per_job[c] * n * (n42 / n42_all if c.split("/")[1] == "42" else 1.0) * FIT["epochs"]
                    * (rate(c, "compute_s_per_decision_epoch") + rate(c, "load_s_per_decision"))
                    for c, n in counts["jobs"].items() if c.startswith("record/"))
        held = sum(per_job.get(c.replace("monitor/", "record/"), 0) * n / len(REPLICATES) * FIT["epochs"]
                   * rate(c.replace("monitor/", "record/"), "heldout_s_per_decision")
                   for c, n in counts["jobs"].items() if c.startswith(f"monitor/{HELDOUT_SIZE}/") and c.endswith("/teacher"))
        # ruling 33: each epoch also evaluates T-hard's records and an equal-sized sample of the rest of T
        hard = sum(per_job[c] * n for c, n in counts.get("hard_records", {}).items()) * 2 * FIT["epochs"] * \
            rate("record/12/ws_loaded/teacher", "heldout_s_per_decision")
        return train + len(STACKS) * picked(n42) * timing["load_s_per_decision"] + held + hard

    largest_job = max((per_job[c] for c, n in counts["jobs"].items() if n and c.startswith("record/")), default=0)

    def best(n42: int, mon42: float) -> tuple[str, float, float, int, float]:
        rec = sum(price[k] * n * (n42 / n42_all if k.split("/")[1] == "42" else 1.0)
                  for k, n in counts["jobs"].items() if k.startswith("record/"))
        mon = sum(price[k] * n * (mon42 if k.split("/")[1] == "42" else 1.0)
                  for k, n in counts["jobs"].items() if k.startswith("monitor/"))
        fit_s = fit_seconds(n42)
        one = mem.get("fit_base_mb", mem["base_mb"]) + mb_per * picked(n42)  # one fit process at its stride's peak
        record_peak = mem["base_mb"] + mb_per * largest_job
        lrec = max((price[k] for k, n in counts["jobs"].items() if n and k.startswith("record/")), default=0.0)
        lmon = max((price[k] for k, n in counts["jobs"].items() if n and k.startswith("monitor/")), default=0.0)
        peak = max((rss[k] for k, n in counts["jobs"].items() if n and k in rss), default=0.0)
        out = []
        for t, v in CCX_TYPES.items():
            if max_vcpu is not None and v > max_vcpu:
                continue
            ram = CCX_RAM_GB[t] * 1024 * RAM_MARGIN
            par = min(len(STACKS), v)  # the stacks' fits in parallel processes, one per stack (lever 1)
            if max(record_peak, mem["base_mb"] + par * one) > ram:
                continue
            w = min(v, int(ram // peak)) if peak else v
            if w < 1:
                continue
            fit_wall = fit_s / len(STACKS) * math.ceil(len(STACKS) / par)
            wall = (sum(max(rec / len(STACKS) / w, lrec) for _ in STACKS) + fit_wall + max(mon / w, lmon) + SETUP_S)
            out.append((wall * v / 3600, t, wall, w, rec + fit_s + mon))
        if not out:  # review fix 3 of 1.3's size step: no type holds it -> `run: false` (exit 3), never a refusal
            return None, float("inf"), float("inf"), 0, rec + fit_s + mon
        e, t, wall, w, cpu = min(out)
        return t, e, wall, w, cpu

    cuts, n42 = [], min(counts["42_worlds"], PLAN_TRAIN_42)
    mon42 = len(PLAN_MONITOR_REPS_42) / len(REPLICATES)
    t, e, wall, w, cpu = best(n42, mon42)
    for c in train_cut:
        if STOP_FACTOR * e <= allowance - billed or c >= n42:
            continue
        n42 = c
        cuts.append(f"train@42:{c}")
        t, e, wall, w, cpu = best(n42, mon42)
    from ..eval.plan_ceiling_read import CCX_TYPES as _T

    held = t is not None
    room = allowance - billed
    runs = held and STOP_FACTOR * e <= room
    return {"train_worlds_42": n42, "monitor_reps_42": list(PLAN_MONITOR_REPS_42) if mon42 < 1 else list(REPLICATES),
            "cuts": cuts, "heldout_decisions": round(held_dec),
            "decisions": round(decisions(n42)),
            "fit_process_mb": round(mem.get("fit_base_mb", mem["base_mb"]) + mb_per * picked(n42), 1),
            "record_parent_mb": round(mem["base_mb"] + mb_per * largest_job, 1), "fit_s": round(fit_seconds(n42), 1),
            "cpu_s": cpu, "type": t, "vcpu": _T[t] if held else None, "workers": w, "max_vcpu": max_vcpu,
            "wall_s": round(wall, 1) if held else None, "estimate_vcpu_h": e if held else None,
            "stop_vcpu_h": STOP_FACTOR * e if held else None, "stop_s": round(STOP_FACTOR * wall) if held else None,
            "allowance_vcpu_h": allowance, "room_vcpu_h": room, "run": runs,
            "reason": None if runs else ("no dedicated type within the width holds the largest job and the parent"
                                         if not held else f"stop {STOP_FACTOR * e:.3f} vCPU-h > room {room:.3f} = "
                                         f"allowance {allowance} - billed {billed}"),
            "prereg_sha256": PREREG_SHA256}


def _run_pool(fn: Any, js: Sequence[dict], workers: int, on_done: Any) -> None:
    """Ruling 20: jobs run 12 producers first and each result is handed to `on_done` (which writes it) as soon as the
    job completes, so a stop loses only the jobs still running."""
    from concurrent.futures import as_completed

    js = sorted(js, key=lambda j: j["size"])
    if workers <= 1:
        for j in js:
            on_done(j, fn(j))
        return
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        futs = {ex.submit(fn, j): j for j in js}
        for f in as_completed(futs):
            on_done(futs[f], f.result())


def _rec_path(out: Path, job: Mapping[str, Any], sub: str = "rec") -> Path:
    """A record job's index (`<hash>.npz`, written last: the job is recorded when it exists); its decisions are in
    `<hash>.dec`. `sub` = `heldout`: the teacher's decisions on V (ruling 25), never trained on."""
    return out / "local" / sub / job["stack"] / f"{hashlib.sha256(job['job_id'].encode()).hexdigest()[:24]}.npz"


def _save_rec(out: Path, job: Mapping[str, Any], rec: Mapping[str, Any], sub: str = "rec") -> None:
    """The job's decisions, each pickled on its own and concatenated (`.dec`), then the index of (offset, length) per
    decision and kind (`.npz`); both atomic, the index last."""
    p = _rec_path(out, job, sub)
    p.parent.mkdir(parents=True, exist_ok=True)
    blobs: list[bytes] = []
    pos: dict[str, list[tuple[int, int]]] = {}
    at = 0
    for k in KINDS:
        pos[k] = []
        for d in rec[k]:
            b = pickle.dumps(d, protocol=pickle.HIGHEST_PROTOCOL)
            pos[k].append((at, len(b)))
            blobs.append(b)
            at += len(b)
    _write_atomic(p.with_suffix(".dec"), b"".join(blobs))
    import io

    buf = io.BytesIO()
    np.savez(buf, size=np.int64(at), job=np.asarray(str(rec.get("job", job["job_id"]))),
             **{k: np.asarray(pos[k], np.int64).reshape(-1, 2) for k in KINDS})
    _write_atomic(p, buf.getvalue())


def _rec_counts(p: Path) -> dict[str, int]:
    i = np.load(p)
    return {k: int(i[k].shape[0]) for k in KINDS}


def _rec_problems(p: Path) -> list[str]:
    """A record's index against its data: offsets contiguous in kind order, the last end = the file's size."""
    i = np.load(p)
    d = p.with_suffix(".dec")
    if not d.exists():
        return [f"{d.name} missing"]
    pos = np.concatenate([i[k] for k in KINDS]).reshape(-1, 2)
    ends = pos[:, 0] + pos[:, 1]
    ok = (pos.shape[0] == 0 or (pos[0, 0] == 0 and np.array_equal(pos[1:, 0], ends[:-1]))) and \
        int(ends[-1] if pos.shape[0] else 0) == int(i["size"]) == d.stat().st_size
    return [] if ok else [f"{p.name}: the index does not match {d.name}"]


def _heal(path: Path) -> None:
    """A line cut by a kill is truncated away (to the last newline) before the next append, so the append never glues
    onto the fragment."""
    import os

    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb+") as fh:
        fh.seek(-1, 2)
        if fh.read(1) == b"\n":
            return
        fh.seek(0)
        fh.truncate(fh.read().rfind(b"\n") + 1)
        fh.flush()
        os.fsync(fh.fileno())


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _append_row(path: Path, row: Mapping[str, Any]) -> None:
    import os

    _heal(path)
    with path.open("a") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _reset_peak() -> None:
    """Linux: reset this process's VmHWM (`/proc/self/clear_refs` <- 5), so the fit's peak is measured on its own."""
    try:
        with open("/proc/self/clear_refs", "w") as fh:
            fh.write("5")
    except OSError:
        pass


def _measured(fn: Any, job: dict) -> dict:
    """A timing job: the job's own result and its measures (CPU and wall seconds, peak threads and memory). The peak
    memory is the process's VmHWM: under load each job has its own process (`max_tasks_per_child=1`); with
    `--workers 1` (dry runs only, a real size needs a loaded timing) every job runs in the parent, so the peak is
    cumulative over the jobs played so far and the parent's samples."""
    from ..eval.plan_ceiling_read import _Meter

    m = _Meter()
    res = fn(job)
    return {"result": res, "measure": m.done()}


def _measured_record(job: dict) -> dict:
    return _measured(record_job, job)


def _measured_play(job: dict) -> dict:
    return _measured(play_job, job)


def _timing_fit(task: tuple) -> dict[str, Any]:
    """One record class of one stack, fitted for one epoch in its own process: warmed first (torch's lazy setup,
    untimed), then one epoch's reads (every decision once, random order), the epoch's fit and a held-out pass timed;
    the process's base and peak memory. The 12-producer `ws_loaded` class keeps its networks for the monitor's timing."""
    from ..eval.plan_ceiling_read import _Meter

    stack, cls, path, mpath = task
    torch.set_num_threads(1)
    st = RecStore([Path(path)])
    try:
        warm = {k: st.get(k, range(min(64, st.count(k)))) for k in KINDS}
        fit_store(MemoryStore(warm), epochs=1)
        del warm
        _reset_peak()
        base = _Meter._status("VmRSS:") / 1024
        n = sum(st.count(k) for k in KINDS)
        rng = np.random.default_rng(0)
        t1 = time.perf_counter()
        for k in KINDS:
            st.get(k, rng.permutation(st.count(k)))
        read = time.perf_counter() - t1
        t1 = time.perf_counter()
        pm, om, info = fit_store(st, epochs=1)
        compute = max(0.0, time.perf_counter() - t1 - read * (1 + info["norm_picked"] / max(1, n)))
        t1 = time.perf_counter()
        evaluate(pm, om, st)
        held = time.perf_counter() - t1
        peak = _Meter._status("VmHWM:") / 1024
        if mpath:
            Path(mpath).parent.mkdir(parents=True, exist_ok=True)
            save_models(Path(mpath), pm, om)
    finally:
        st.close()
    return {"stack": stack, "class": cls, "n": n, "read_s": read, "compute_s": compute, "held_s": held,
            "base_mb": base, "peak_mb": peak, "picked": info["norm_picked"]}


def timing_run(train: Sequence[Any], valid: Sequence[Any], horizon: int, workers: int, out: Path) -> dict[str, Any]:
    """Ruling 20's timing for stage 1, under the run's load. Record: one T world per family x size (its first
    episode), both stacks' teachers; then one fit epoch per stack on those samples (parent, serial; seconds per
    decision and peak memory); monitor: one V world per family x size (first episode, replicate 0), both teachers and
    the split stack's learned arms on the timing fit's networks. Each phase fills `workers` processes: while timed jobs
    remain, idle slots play copies of the 12-producer `ws_loaded` timing job of the phase (their results discarded).
    Price of a class = the largest measured wall of its timed jobs. Timed record jobs and teacher monitor rows are plan
    jobs and are kept (`local/rec/`, `monitor_rows.jsonl`); learned rows played on the timing fit are discarded."""
    from concurrent.futures import FIRST_COMPLETED, wait

    from ..eval.plan_ceiling_read import host_facts

    def first(entries: Sequence[Any]) -> list[Any]:
        seen: dict[tuple[int, str], Any] = {}
        for e in entries:
            seen.setdefault((e.size, e.family), e)
        return list(seen.values())

    def loaded(fn: Any, timed: list[dict], filler: dict, same: Any) -> list[tuple[dict, dict]]:
        """The timed jobs under full load; every filler's result must equal its timed job's (`same`, timing fields
        aside), else the timing fails (2.2's rule)."""
        done: list[tuple[dict, dict]] = []
        if workers <= 1:
            return [(j, fn(j)) for j in timed]
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), max_tasks_per_child=1) as ex:
            pending = {ex.submit(fn, j): j for j in timed}
            fill = {ex.submit(fn, filler) for _ in range(max(0, workers - len(timed)))}
            spent = []
            while pending:
                ready, _ = wait(set(pending) | fill, return_when=FIRST_COMPLETED)
                for f in ready:
                    if f in pending:
                        done.append((pending.pop(f), f.result()))
                    else:
                        fill.discard(f)
                        spent.append(f)
                        if pending and len(pending) + len(fill) < workers:
                            fill.add(ex.submit(fn, filler))
            for f in fill:
                f.cancel()
        extra = [f.result() for f in spent + [f for f in fill if not f.cancelled()]]
        ref = next(res for j, res in done if j["job_id"] == filler["job_id"])
        for res in extra:
            if not same(ref["result"], res["result"]):
                raise ValueError(f"a filler copy of {filler['job_id']} differs from its timed play")
        return done

    def same_record(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
        return pickle.dumps(a) == pickle.dumps(b)

    def same_row(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
        return {k: v for k, v in a.items() if k != "seconds"} == {k: v for k, v in b.items() if k != "seconds"}

    from ..eval.plan_ceiling_read import _Meter

    parent_base = _Meter._status("VmRSS:") / 1024  # the parent before any record result reaches it
    price: dict[str, float] = {}
    rss: dict[str, float] = {}
    measures: dict[str, list[dict]] = {}

    def note(kind: str, m: dict) -> None:
        price[kind] = max(price.get(kind, 0.0), m["wall_s"])
        rss[kind] = max(rss.get(kind, 0.0), float(m["peak_rss_mb"]))
        measures.setdefault(kind, []).append(m)

    rec_jobs = [j for e in first(train) for j in jobs([e], [], horizon)["record"]
                if j["episode"] == int(e.episode_seeds[0])]
    rfill = next(j for j in rec_jobs if j["size"] == 12 and j["entry"]["family"] == "ws_loaded")
    per_job: dict[str, int] = {}
    per_kind: dict[str, dict[str, int]] = {}
    for j, res in loaded(_measured_record, rec_jobs, rfill, same_record):  # saved, never held (random-access fit)
        kind = kind_of(j, "record")
        note(kind, res["measure"])
        _save_rec(out, j, res["result"])
        n_j = sum(len(res["result"][k]) for k in KINDS)
        if n_j >= per_job.get(kind, 0):
            per_job[kind] = n_j
            per_kind[kind] = {k: len(res["result"][k]) for k in KINDS}
        del res
    # the fits, each record class of each stack in its own process as the run's fits run (a fresh process's base,
    # its peak at the normalisers' stride; compute, reads and the held-out pass per decision, per class)
    tasks, tmodels = [], {}
    for j in rec_jobs:
        mp = out / "local" / f"timing_models_{j['stack']}.pt"
        keep = j["size"] == 12 and j["entry"]["family"] == "ws_loaded"  # the monitor timing plays these networks
        tasks.append((j["stack"], kind_of(j, "record"), str(_rec_path(out, j)), str(mp) if keep else None))
        if keep:
            tmodels[j["stack"]] = str(mp)
    if workers <= 1:
        fits = [_timing_fit(t) for t in tasks]
    else:
        with ProcessPoolExecutor(min(workers, len(tasks)), mp_context=get_context("spawn"), max_tasks_per_child=1) as ex:
            fits = list(ex.map(_timing_fit, tasks))
    by_class: dict[str, dict[str, float]] = {}
    for f in fits:
        c = by_class.setdefault(f["class"], {"n": 0, "compute": 0.0, "read": 0.0, "held": 0.0})
        c["n"] += f["n"]
        c["compute"] += f["compute_s"]
        c["read"] += f["read_s"]
        c["held"] += f["held_s"]
    fit_by_class = {k: {"compute_s_per_decision_epoch": v["compute"] / max(1, v["n"]),
                        "load_s_per_decision": v["read"] / max(1, v["n"]),
                        "heldout_s_per_decision": v["held"] / max(1, v["n"]), "decisions": v["n"]}
                    for k, v in sorted(by_class.items())}
    n_t = max(1, sum(f["n"] for f in fits))
    fit_s, load_s, held_s = (sum(f[k] for f in fits) for k in ("compute_s", "read_s", "held_s"))
    picked = max(f["picked"] for f in fits)
    fit_base = max(f["base_mb"] for f in fits)
    mb_per = max((f["peak_mb"] - f["base_mb"]) / max(1, f["picked"]) for f in fits)
    fit_rss = max(f["peak_mb"] for f in fits)
    split = next(iter(STACKS))
    mon_jobs = []
    for e in first(valid):
        for j in jobs([], [e], horizon, models=tmodels)["monitor"]:
            if j["episode"] == int(e.episode_seeds[0]) and j["replicate"] == 0 and \
                    (j["arm"] == "teacher" or j["stack"] == split):
                mon_jobs.append(j)
    mfill = next(j for j in mon_jobs if j["size"] == 12 and j["entry"]["family"] == "ws_loaded" and j["arm"] == "teacher")
    rows_path = out / "monitor_rows.jsonl"
    for j, res in loaded(_measured_play, mon_jobs, mfill, same_row):
        note(kind_of(j, "monitor"), res["measure"])
        if j["arm"] == "teacher":
            _append_row(rows_path, res["result"] | {"job_id": j["job_id"]})
    return {"format": FORMAT + "-timing", "price_s": dict(sorted(price.items())), "rss_mb": dict(sorted(rss.items())),
            "measures": measures, "fit_rss_mb": fit_rss,
            # the batched fit by random access (option (a)): one epoch's reads timed alone (every decision once in a
            # random order); compute per decision-epoch = the epoch's fit less those reads and the stride's
            "load_s_per_decision": load_s / n_t, "fit_s_per_decision_epoch": max(0.0, fit_s) / n_t,
            "heldout_s_per_decision": held_s / n_t, "fit_by_class": fit_by_class,
            "decisions_per_job": dict(sorted(per_job.items())), "decisions_per_job_kind": dict(sorted(per_kind.items())),
            "timing_decisions": n_t,
            "memory": {"base_mb": round(parent_base, 1), "fit_base_mb": round(fit_base, 1), "norm_picked": picked,
                       "mb_per_decision": max(0.0, mb_per)},
            "longest_s": max(price.values(), default=0.0), "load_workers": workers, "load_measured": workers > 1,
            "horizon": horizon, "host": host_facts()}


def _exit(out: Path | None, mode: str, code: int, error: str = "") -> None:
    if out is None:
        return
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{mode}.exit.tmp"
    tmp.write_text(json.dumps({"format": "rb-imitation-exit-v1", "exit_code": code, "error": error,
                               "host": platform.node(), "time": datetime.now(timezone.utc).isoformat()}) + "\n")
    tmp.replace(out / f"{mode}.exit")


def run(out: Path, train: Sequence[Any], valid: Sequence[Any], *, horizon: int, workers: int, epochs: int,
        dry_run: bool, train_per_size: Mapping[int, int] | None = None, monitor_reps_42: Sequence[int] = REPLICATES,
        pins: Mapping[str, Any] | None = None, log: Any = print) -> int:
    """Record -> fit (per stack) -> monitor -> reading. Each phase's output is saved; a rerun on the same `--out-dir`
    resumes from it only when every pin in `run.json` matches (inputs, sizes, source, host)."""
    out.mkdir(parents=True, exist_ok=True)
    pins = json.loads(json.dumps(dict(pins or {}) | {"horizon": horizon, "epochs": epochs, "dry_run": dry_run,
                                                     "train_per_size": {str(k): v for k, v in (train_per_size or {}).items()},
                                                     "monitor_reps_42": list(monitor_reps_42)}))
    rj = out / "run.json"
    if rj.exists():
        old = json.loads(rj.read_text())["pins"]
        if old != pins:
            diff = sorted(k for k in set(old) | set(pins) if old.get(k) != pins.get(k))
            raise ValueError(f"{out} holds a run with other pins ({diff}); refusing to resume")
    else:
        _write_atomic(rj, (json.dumps({"format": FORMAT, "pins": pins}, indent=1, sort_keys=True) + "\n").encode())
    js = jobs(train, valid, horizon, train_per_size=train_per_size, monitor_reps_42=monitor_reps_42)
    rows_path = out / "monitor_rows.jsonl"
    # ruling 25: the teacher's monitor jobs need no model, so they play first; those on V at 12, replicate 0, play
    # through `record_job` (the same row as `play_job`, tested) and their decisions are the held-out set
    teach = [j for j in js["monitor"] if j["arm"] == "teacher"]
    held_jobs = [j for j in teach if j["size"] == HELDOUT_SIZE and j["replicate"] == HELDOUT_REPLICATE]
    done = {r["job_id"] for r in _read(rows_path)}

    def on_held(j: dict, r: Mapping[str, Any]) -> None:
        _save_rec(out, j, r, "heldout")
        if j["job_id"] not in done:
            _append_row(rows_path, r["row"] | {"job_id": j["job_id"], "seconds": None})

    _run_pool(record_job, [j for j in held_jobs if not _rec_path(out, j, "heldout").exists()], workers, on_held)
    done = {r["job_id"] for r in _read(rows_path)}
    _run_pool(play_job, [j for j in teach if j["job_id"] not in done], workers,
              lambda j, r: _append_row(rows_path, r | {"job_id": j["job_id"]}))
    models: dict[str, str] = {}
    fitj = out / "fit.json"
    tasks, meta = [], {}
    for stack in STACKS:
        mpath = out / f"models_{stack}.pt"
        models[stack] = str(mpath)
        if mpath.exists():
            continue
        # each record job saved as it completes (ruling 20); the fit reads them by random access in job order
        mine = [j for j in js["record"] if j["stack"] == stack]
        todo = [j for j in mine if not _rec_path(out, j).exists()]
        _run_pool(record_job, todo, workers, lambda j, r: _save_rec(out, j, r))
        paths = [_rec_path(out, j) for j in mine]
        bad = [x for p in paths for x in _rec_problems(p)]
        if bad:
            raise ValueError(f"{len(bad)} records do not match their index, e.g. {bad[0]}")
        digest = hashlib.sha256("".join(hashlib.sha256(p.read_bytes() + p.with_suffix(".dec").read_bytes()).hexdigest()
                                        for p in paths).encode()).hexdigest()
        doc_rj = json.loads(rj.read_text())
        old_d = doc_rj.get("samples", {}).get(stack)
        if old_d is not None and old_d != digest:  # the review of 08637987: a resume never trains on other records
            raise ValueError(f"{stack}: the records are not the ones run.json records ({old_d[:12]} != {digest[:12]})")
        doc_rj.setdefault("samples", {})[stack] = digest
        _write_atomic(rj, (json.dumps(doc_rj, indent=1, sort_keys=True) + "\n").encode())
        cnt = [_rec_counts(p) for p in paths]
        decisions = {k: sum(c[k] for c in cnt) for k in KINDS}
        log(f"[rb_imitation] {stack}: {decisions['producer']} producer, {decisions['orderer']} orderer, "
            f"{decisions['accept']} accept decisions in {len(paths)} records")
        held = [_rec_path(out, j, "heldout") for j in held_jobs if j["stack"] == stack]
        bad = [x for p in held for x in _rec_problems(p)]
        if bad:
            raise ValueError(f"{len(bad)} held-out records do not match their index, e.g. {bad[0]}")
        hard = [str(_rec_path(out, j)) for j in mine if j["world"] in T_HARD]
        rest = [str(_rec_path(out, j)) for j in mine if j["world"] not in T_HARD and j["size"] == HELDOUT_SIZE]
        rest = rest[::max(1, len(rest) // max(1, len(hard)))][:len(hard)] if hard else []  # an equal-sized sample
        tasks.append((stack, [str(p) for p in paths], epochs, str(mpath), [str(p) for p in held],
                      {"hard": hard, "rest": rest}))
        meta[stack] = {"decisions": decisions, "samples_sha256": digest}
    for stack, info in fit_stacks(tasks, workers).items():  # the stacks' fits in parallel (lever 1)
        mpath = Path(models[stack])
        fit_info = json.loads(fitj.read_text()) if fitj.exists() else {}
        fit_info[stack] = info | meta[stack]
        # merged as each stack finishes; the checkpoint moves into place only after fit.json names it
        _write_atomic(fitj, (json.dumps(fit_info, indent=1, sort_keys=True) + "\n").encode())
        mpath.with_name(mpath.name + ".tmp").replace(mpath)
    fit_now = json.loads(fitj.read_text()) if fitj.exists() else {}
    bad = {s: i["diverged"] for s, i in fit_now.items() if i.get("diverged")}
    if bad:  # ruling 32: the curves are read before the monitor is paid for; a diverged fit plays no monitor
        (out / "reading.json").write_text(json.dumps(diverged_reading(fit_now, train_per_size),
                                                     indent=1, sort_keys=True) + "\n")
        log(json.dumps({"diverged": bad})[:2000])
        return DIVERGED
    done = {r["job_id"] for r in _read(rows_path)}
    todo = [j | {"models": models[j["stack"]]} for j in js["monitor"] if j["job_id"] not in done]
    _run_pool(play_job, todo, workers, lambda j, r: _append_row(rows_path, r | {"job_id": j["job_id"]}))
    rows = sorted(_read(rows_path), key=lambda r: r["job_id"])  # review fix 6: completion order never reaches it
    doc = reading(rows, list(SIZES)) | ({"note_dry": "dry run: not a reading"}
                                                                   if dry_run else {})
    doc["reported"] = reported(json.loads(fitj.read_text()) if fitj.exists() else {}, train_per_size)
    (out / "reading.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    result = out / "RESULT.md"
    if not result.exists():
        result.write_text(result_skeleton(doc, pins))
    log(json.dumps({s: v["reading"] for s, v in doc["stacks"].items()}))
    return 0


def diverged_reading(fit_info: Mapping[str, Any], train_per_size: Mapping[int, int] | None) -> dict[str, Any]:
    """The reading of a run whose fit stopped on the divergence check (ruling 32): no monitor, no reading of units;
    the stacks that diverged with the clause that fired, and the curves (`reported`) the stop was read on."""
    return {"format": FORMAT, "status": "diverged",
            "diverged": {s: i["diverged"] for s, i in fit_info.items() if i.get("diverged")},
            "reported": reported(fit_info, train_per_size)}


def reported(fit_info: Mapping[str, Any], train_per_size: Mapping[int, int] | None) -> dict[str, Any]:
    """Ruling 25's reported section, never deciding: per stack the training and held-out loss per head and epoch, the
    input head's fidelity split by whether k5_rf5x's buy-ahead moved; and the note that at 42 the reading is a transfer
    reading when no 42-producer world was trained on."""
    trained_42 = (train_per_size or {}).get(42, None) != 0
    return {"deciding": False,
            "note_42": None if trained_42 else
            "transfer reading: the networks saw no 42-producer world (ruling 25); the rule is unchanged",
            "curves": {s: {"train": i.get("curve"), "heldout": i.get("heldout_curve"),
                           # ruling 33: T-hard apart from the rest of T (an equal-sized sample), per epoch and head
                           "train_hard": [e.get("hard") for e in i.get("train_eval_curve") or []] or None,
                           "train_rest": [e.get("rest") for e in i.get("train_eval_curve") or []] or None,
                           # the director's change to the stop: the stop reads the slot offset; these two never stop
                           "slot_offset_median": i.get("slot_offset_median"),
                           "max_orderer_logit": i.get("max_orderer_logit"),
                           "slot_spread_median": i.get("slot_spread_median")}
                       for s, i in fit_info.items()},
            "input_fidelity": {s: i.get("input_fidelity") for s, i in fit_info.items()},
            # the director (2026-12-02): the orderer head's curve and fidelity beside the others', for a later
            # decision on thinning routing decisions in a full-size fit
            "orderer_fidelity": {s: i.get("orderer_fidelity") for s, i in fit_info.items()},
            "heldout_flat_epoch": {s: flat_epoch(i.get("heldout_curve")) for s, i in fit_info.items()},
            # ruling 28.4: each stack is read against its own teacher; R (the reference's larger member per
            # world-episode) is set by a different member at each size
            "r_member": {str(k): v for k, v in R_MEMBER.items()},
            "r_member_note": "at 12 R is set by the split member, at 42 by the whole member (MWW): a split stack "
                             "`faithful` at 42 is faithful to a member far below R there"}


def monitor42(out: Path, valid: Sequence[Any], *, horizon: int, workers: int, billed: float, size_only: bool,
              dry_run: bool, allowance: float | None = None) -> int:
    """Ruling 27's second mode: V at 42, replicate 0, the in-run monitor's job path, on the main run's final
    checkpoints (each checked against the SHA-256 fit.json records), for each stack whose 12 part reads `faithful`.
    `size42` prices it from the main run's timing (sizes.json) and writes `sizes42.json`: it plays only when its stop,
    1.5 x the estimate, fits `allowance` (ruling 28: a launch argument, required) less `billed`; `monitor42` plays it under that plan, appends its rows to
    `monitor_rows.jsonl` and writes `reading.json` again (both parts). With no stack faithful at 12: exit 3, nothing
    played (the 12 numbers go to the director; the checkpoints are kept)."""
    from ..eval.plan_ceiling_read import CCX_TYPES

    if size_only and allowance is None:
        raise ValueError("size42 needs --allowance-vcpu-h (ruling 28: never defaulted)")
    doc = json.loads((out / "reading.json").read_text())
    fit_info = json.loads((out / "fit.json").read_text())
    stacks = [s for s, v in doc["stacks"].items() if v.get("reading_12") == FAITHFUL]
    if not stacks:
        print("[rb_imitation] no stack reads faithful at 12: the 42 mode does not start")
        return 3
    models = {}
    for s in stacks:
        mp = out / f"models_{s}.pt"
        if hashlib.sha256(mp.read_bytes()).hexdigest() != fit_info[s]["models_sha256"]:
            raise ValueError(f"{mp.name} is not the checkpoint fit.json records")
        models[s] = str(mp)
    js = [j | {"models": models[j["stack"]]} for j in jobs([], [e for e in valid if e.size == 42], horizon,
                                                          monitor_reps_42=MONITOR42_REPS)["monitor"]
          if j["stack"] in stacks]
    if size_only:
        sz = json.loads((out / "sizes.json").read_text()) if (out / "sizes.json").exists() else None
        timing = sz["timing"] if sz else json.loads((out / "timing.json").read_text())
        price = timing["price_s"]
        cpu = sum(price[kind_of(j, "monitor")] for j in js)
        w = int(timing.get("load_workers") or workers or 1)
        v = CCX_TYPES.get(str((timing.get("host") or {}).get("server_type")), w)
        wall = max(cpu / w, max(price[kind_of(j, "monitor")] for j in js))
        est = wall * v / 3600
        plan = {"stacks": stacks, "jobs": len(js), "cpu_s": cpu, "wall_s": round(wall, 1), "estimate_vcpu_h": est,
                "stop_vcpu_h": STOP_FACTOR * est, "stop_s": round(STOP_FACTOR * wall), "billed_vcpu_h": billed,
                "allowance_vcpu_h": allowance, "room_vcpu_h": allowance - billed,
                "run": STOP_FACTOR * est <= allowance - billed, "prereg_sha256": PREREG_SHA256}
        plan["reason"] = None if plan["run"] else (f"stop {plan['stop_vcpu_h']:.3f} vCPU-h > room "
                                                   f"{plan['room_vcpu_h']:.3f} = allowance {allowance} - billed {billed}")
        (out / "sizes42.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
        print(json.dumps(plan))
        return 0 if plan["run"] else 3
    if not dry_run:
        plan = json.loads((out / "sizes42.json").read_text())
        if not plan.get("run") or plan.get("prereg_sha256") != PREREG_SHA256 or plan["stacks"] != stacks:
            raise ValueError("sizes42.json does not say run for these stacks under this pre-registration")
        rj = out / "run.json"  # ruling 28: the 42 mode's allowance beside the main run's pins (the pins unchanged)
        rdoc = json.loads(rj.read_text())
        rdoc["monitor42"] = {"allowance_vcpu_h": plan["allowance_vcpu_h"],
                             "sizes42_sha256": hashlib.sha256((out / "sizes42.json").read_bytes()).hexdigest()}
        _write_atomic(rj, (json.dumps(rdoc, indent=1, sort_keys=True) + "\n").encode())
    rows_path = out / "monitor_rows.jsonl"
    done = {r["job_id"] for r in _read(rows_path)}
    _run_pool(play_job, [j for j in js if j["job_id"] not in done], workers,
              lambda j, r: _append_row(rows_path, r | {"job_id": j["job_id"]}))
    rows = sorted(_read(rows_path), key=lambda r: r["job_id"])
    tps = {int(k): v for k, v in json.loads((out / "run.json").read_text())["pins"]["train_per_size"].items()}
    new = reading(rows, list(SIZES)) | ({"note_dry": doc["note_dry"]} if "note_dry" in doc else {})
    new["reported"] = reported(fit_info, tps)
    (out / "reading.json").write_text(json.dumps(new, indent=1, sort_keys=True) + "\n")
    print(json.dumps({s: v["reading"] for s, v in new["stacks"].items()}))
    return 0


def result_skeleton(doc: Mapping[str, Any], pins: Mapping[str, Any]) -> str:
    """The RESULT.md skeleton: the reading per stack with its failing clauses, the place for the plain-language answer
    (written by hand), never overwritten once present."""
    lines = ["# Stage 1: imitation of the k5_rf5x stacks (rebuild-learned-stack task 1.3)", "",
             "Not yet written: the plain-language answer goes here (what was asked, what was measured, what it means).",
             "", "## Reading (`reading.json`)", ""]
    for stack, v in doc["stacks"].items():
        lines.append(f"- `{stack}`: **{v['reading']}**" + (f" (failing: {'; '.join(v['failing'])})" if v["failing"]
                                                         else ""))
        for size, cell in v["sizes"].items():
            h = cell.get(stack, {}).get("held_stock")
            if h:
                lines.append(f"  - {size} producers: held stock per cycle against the teacher {h.get('mean')} "
                             f"(SE {h.get('se')}; reported, never deciding)")
    rep = doc.get("reported", {})
    if rep.get("note_42"):
        lines += ["", f"**42 producers: {rep['note_42']}.**"]
    if rep.get("r_member"):
        lines += ["", "**Which member sets R (ruling 28.4):** " + "; ".join(
            f"{s} producers `{m}`" for s, m in rep["r_member"].items()) + f". {rep.get('r_member_note', '')}."]
    if rep.get("input_fidelity"):
        lines += ["", "## Reported, never deciding (ruling 25)", ""]
        for stack, fid in rep["input_fidelity"].items():
            lines.append(f"- `{stack}` input head, mean absolute error: buy-ahead moved {fid and fid.get('moved')}, "
                         f"unchanged {fid and fid.get('unchanged')}")
        lines.append("- per-epoch training and held-out losses per head: `reading.json` `reported.curves`")
    if "note_dry" in doc:
        lines += ["", f"**{doc['note_dry']}**"]
    lines += ["", "## Pins", "", "```", json.dumps(dict(pins), indent=1, sort_keys=True), "```", ""]
    return "\n".join(lines)


def _read(path: Path) -> list[dict]:
    """The rows; a last line that does not parse (a write cut by a kill) is dropped, a bad line before it raises."""
    if not path.exists():
        return []
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    out = []
    for i, ln in enumerate(lines):
        try:
            out.append(json.loads(ln))
        except ValueError:
            if i == len(lines) - 1:
                break
            raise
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("timing", "size", "run", "size42", "monitor42", "recompute", "freeze"),
                    required=True)
    ap.add_argument("--valid", help="V's list (train.rb_worlds --mode valid), locked")
    ap.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--source-commit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--train-worlds", help="dry run: n:size,... e.g. 2:12")
    ap.add_argument("--valid-worlds", type=int, help="dry run: the first n V worlds")
    ap.add_argument("--epochs", type=int, default=FIT["epochs"])
    ap.add_argument("--billed-vcpu-h", type=float, default=0.0)
    ap.add_argument("--allowance-vcpu-h", type=float, help="size / size42: the vCPU-h the stop must fit less what is "
                    "billed (ruling 28: 27 for the main run, 32 for the 42 mode); required, never defaulted")
    ap.add_argument("--sizes", help="run: the sizes.json of --mode size (required for a real run)")
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    out = Path(a.out_dir) if a.out_dir else None
    try:
        if out is None:
            raise ValueError("--out-dir is required")
        if a.mode in ("size", "size42") and a.allowance_vcpu_h is None:
            raise ValueError(f"{a.mode} needs --allowance-vcpu-h (ruling 28: never defaulted)")
        if a.mode == "recompute":
            old = json.loads((out / "reading.json").read_text())
            tps = {int(k): v for k, v in json.loads((out / "run.json").read_text())["pins"]["train_per_size"].items()}
            fit_doc = json.loads((out / "fit.json").read_text()) if (out / "fit.json").exists() else {}
            if any(i.get("diverged") for i in fit_doc.values()):  # ruling 32: no monitor; the stop re-derived
                new = diverged_reading(fit_doc, tps)
            else:
                rows = sorted(_read(out / "monitor_rows.jsonl"), key=lambda r: r["job_id"])
                new = reading(rows, list(SIZES)) | (
                    {"note_dry": old["note_dry"]} if "note_dry" in old else {})
                new["reported"] = reported(fit_doc, tps)
            code = 0 if json.dumps(new, sort_keys=True) == json.dumps(old, sort_keys=True) else 2
            fitj = out / "fit.json"
            for stack, info in (json.loads(fitj.read_text()) if fitj.exists() else {}).items():
                mp = out / f"models_{stack}.pt"
                if not mp.exists() or hashlib.sha256(mp.read_bytes()).hexdigest() != info.get("models_sha256"):
                    print(f"[rb_imitation] {mp.name}: not the fitted checkpoint fit.json records")
                    code = 2
            print("MATCH" if code == 0 else "MISMATCH")
            _exit(out, a.mode, code)
            return code
        if not a.dry_run:
            problems = prereg_problems()
            if problems or not a.source_commit or len(a.source_commit) != 40 or \
                    platform.machine() not in ("x86_64", "AMD64") or a.train_worlds or a.valid_worlds or \
                    a.horizon != HORIZON or a.epochs != FIT["epochs"]:
                raise ValueError("a real run needs v1 pinned and equal to the code, a 40-hex --source-commit, an x86 "
                                 f"host and no filter ({problems})")
        valid = entries_of(Path(a.valid))
        if not a.dry_run and json.loads(Path(a.valid).read_text()).get("dry_run"):
            raise ValueError(f"{a.valid} is a dry run's V list")
        if a.valid_worlds:
            valid = valid[:a.valid_worlds]
        train = train_list()  # ruling 33: T and the T-hard extension
        per = None
        if a.train_worlds:
            per = {int(s): int(n) for n, s in (x.split(":") for x in a.train_worlds.split(","))}
            train = [e for e in train if e.size in per]
        if a.mode == "run":
            reps42: Sequence[int] = PLAN_MONITOR_REPS_42  # ruling 27: 42 is the second mode
            pins: dict[str, Any] = {"prereg_sha256": PREREG_SHA256, "source_commit": a.source_commit,
                                    "valid_sha256": hashlib.sha256(Path(a.valid).read_bytes()).hexdigest(),
                                    "host_arch": platform.machine()}
            if not a.dry_run:
                if not a.sizes:
                    raise ValueError("a real run needs --sizes (the sizes.json of --mode size)")
                sz = json.loads(Path(a.sizes).read_text())
                again = size_plan(sz["timing"], sz["counts"], sz["billed_vcpu_h"], sz["max_vcpu"],
                                  allowance=sz["allowance_vcpu_h"])
                if not sz.get("run") or sz.get("prereg_sha256") != PREREG_SHA256 or \
                        {k: again[k] for k in again} != {k: sz.get(k) for k in again}:
                    raise ValueError(f"{a.sizes}: not a sizes.json that says run under this pre-registration, or the "
                                     "size rule does not reproduce its plan")
                if counts_of(jobs(train, valid, a.horizon), a.horizon) != sz["counts"]:
                    raise ValueError(f"{a.sizes}: its job counts are not this run's")
                from ..eval.plan_ceiling_read import _cpu_model, host_facts

                if _cpu_model() != sz["timing"]["host"]["cpu"]:
                    raise ValueError(f"this host's CPU ({_cpu_model()}) is not the timing host's "
                                     f"({sz['timing']['host']['cpu']})")
                import os

                if (os.cpu_count() or 0) < sz["workers"]:
                    raise ValueError(f"sizes.json chose {sz['type']} ({sz['workers']} workers); this host has "
                                     f"{os.cpu_count()} vCPU")
                a.workers = int(sz["workers"])
                per = {42: int(sz["train_worlds_42"])}
                reps42 = sz["monitor_reps_42"]
                pins["sizes_sha256"] = hashlib.sha256(Path(a.sizes).read_bytes()).hexdigest()
                pins["allowance_vcpu_h"] = sz["allowance_vcpu_h"]
                pins["host_facts"] = host_facts() | {"timing_host": sz["timing"]["host"]}
            code = run(out, train, valid, horizon=a.horizon, workers=a.workers, epochs=a.epochs, dry_run=a.dry_run,
                       train_per_size=per, monitor_reps_42=reps42, pins=pins)
            _exit(out, a.mode, code)
            return code
        if a.mode == "timing":  # ruling 20: one job per class, under the run's load (`timing_run`)
            import os

            if a.workers > (os.cpu_count() or 1):
                raise ValueError(f"--workers {a.workers} > this host's {os.cpu_count()} vCPU")
            out.mkdir(parents=True, exist_ok=True)
            if _read(out / "monitor_rows.jsonl") or (out / "local" / "rec").exists():
                raise ValueError(f"{out} already holds rows: the timing writes its plan rows there first")
            doc = timing_run(train, valid, a.horizon, a.workers, out) | {"prereg_sha256": PREREG_SHA256,
                                                                        "source_commit": a.source_commit}
            (out / "timing.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
            print(json.dumps({"price_s": doc["price_s"], "rss_mb": doc["rss_mb"], "fit_s_per_decision_epoch":
                              doc["fit_s_per_decision_epoch"], "load_s_per_decision": doc["load_s_per_decision"],
                              "memory": doc["memory"]}))
            _exit(out, a.mode, 0)
            return 0
        if a.mode == "size":
            timing = json.loads((out / "timing.json").read_text())
            max_vcpu = None
            if not a.dry_run:
                if not timing.get("load_measured"):
                    raise ValueError("a real size needs a timing measured under load (load_measured: false)")
                if not str((timing.get("host") or {}).get("server_type") or "").startswith("ccx"):
                    raise ValueError(f"the timing host is not a dedicated ccx: {timing.get('host')}")
                max_vcpu = int(timing["load_workers"])
            cnt = counts_of(jobs(train, valid, a.horizon), a.horizon)
            plan = size_plan(timing, cnt, a.billed_vcpu_h, max_vcpu, allowance=a.allowance_vcpu_h)
            (out / "sizes.json").write_text(json.dumps(plan | {"counts": cnt, "timing": timing,
                                                               "billed_vcpu_h": a.billed_vcpu_h}, indent=1,
                                                       sort_keys=True) + "\n")
            print(json.dumps(plan))
            code = 0 if plan["run"] else 3
            _exit(out, a.mode, code)
            return code
        if a.mode in ("size42", "monitor42"):
            code = monitor42(out, valid, horizon=a.horizon, workers=a.workers, billed=a.billed_vcpu_h,
                             size_only=a.mode == "size42", dry_run=a.dry_run, allowance=a.allowance_vcpu_h)
            _exit(out, a.mode, code)
            return code
        raise ValueError(f"unknown mode {a.mode}")
    except ValueError as exc:
        print(f"[rb_imitation] refused: {exc}", file=sys.stderr)
        _exit(out, a.mode, 2, str(exc))
        return 2
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        _exit(out, a.mode, 1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
