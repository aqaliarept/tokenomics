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
TEACHER_PRODUCER = "entity_planner_buyahead_k5_rf5_ex"  # `k5_rf5x` (ruling 18)
SPLIT, WHOLE = "split", "whole"
STACKS = {"rb_imit_split": ("makeable_split", SPLIT), "rb_imit_whole": ("mww_keyed", WHOLE)}
DEF = "_def"
REPLICATES = (0, 1)
HORIZON = 100
FIT = {"epochs": 20, "batch": 64, "lr": 3e-3, "seed": 0, "clip": 1.0, "norm_decisions": 50_000}
FLOOR_SE = 3.0
FAITHFUL, NOT_FAITHFUL = "faithful", "not_faithful"
SIZES = (12, 42)
STAGE_SHARE = 15.0
STOP_FACTOR = 1.5
SHARD_DECISIONS = 50_000  # the fit holds one shard of consecutive record jobs at a time (the superviser, 2026-12-02)
SETUP_S = 145
PREREG = Path(__file__).resolve().parent / "registry" / "rb_prereg_imitation_v1.json"
PREREG_SHA256 = "072742c99143e9d70c88453893f956287446ce4f8ff849d3c29546390504d9da"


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
                out["orderer"] = out["orderer"] - (torch.from_numpy(y) * torch.log_softmax(lg, 0)).sum()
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
            out["orderer"] = -(yt * logp * keep).sum()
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


Shard = Any  # a zero-argument callable returning one shard's samples {"producer": [...], "orderer": [...], "accept": [...]}


def fit_shards(shards: Sequence[Shard], counts: Sequence[Mapping[str, int]], epochs: int = FIT["epochs"],
               seed: int = FIT["seed"], lr: float = FIT["lr"], batch: int = FIT["batch"]
               ) -> tuple[rn.RbProducerNet, rn.RbOrdererNet, dict]:
    """Adam over shuffled minibatches (each kind in proportion), gradient-norm clip, the normalisers fitted first on a
    fixed stride of the samples (every `n // norm_decisions`-th decision of each kind in job order, the same choice as
    holding them all); deterministic under its seed. Streamed (the superviser's option (a), 2026-12-02): `shards` are
    loaded one at a time, so the parent holds one shard; each epoch visits the shards in a seeded order and each
    shard's decisions in a seeded order, one batched forward per minibatch and kind (`losses_batched`)."""
    torch.manual_seed(seed)
    pm, om = rn.RbProducerNet(), rn.RbOrdererNet()
    pm.add_turn_heads()
    tot_k = {k: sum(c[k] for c in counts) for k in ("producer", "orderer")}
    stride = {k: max(1, tot_k[k] // FIT["norm_decisions"]) for k in tot_k}
    picked: dict[str, list] = {"producer": [], "orderer": []}
    seen = {k: 0 for k in tot_k}
    for load in shards:  # one pass for the normalisers
        sm = load()
        for k in picked:
            picked[k] += [sm[k][i][0] for i in range(len(sm[k])) if (seen[k] + i) % stride[k] == 0]
            seen[k] += len(sm[k])
        del sm
    pm.norm.fit(picked["producer"])
    om.norm.fit(picked["orderer"])
    del picked
    params = list(pm.parameters()) + list(om.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    rng = np.random.default_rng(seed)
    curve, steps_total = [], 0
    for _ in range(epochs):
        tot: dict[str, float] = {}
        n_steps = 0
        for si in rng.permutation(len(shards)):
            sm = shards[int(si)]()
            n = max(len(v) for v in sm.values())
            steps = max(1, n // batch)
            idx = {k: rng.permutation(len(v)) for k, v in sm.items()}
            for st in range(steps):
                b = {k: [sm[k][i] for i in idx[k][st * len(idx[k]) // steps:(st + 1) * len(idx[k]) // steps]]
                     for k in sm}
                ls = losses_batched(pm, om, b)
                loss = sum(ls.values())
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, FIT["clip"])
                opt.step()
                for k, v in ls.items():
                    tot[k] = tot.get(k, 0.0) + float(v.detach())
                n_steps += 1
            del sm
        curve.append({k: v / max(1, n_steps) for k, v in tot.items()})
        steps_total = n_steps
    return pm, om, {"curve": curve, "steps_per_epoch": steps_total, "shards": len(shards)}


def _fit_stack(task: tuple[str, list[str], list[dict[str, int]], int, str]) -> dict[str, Any]:
    """One stack's fit in its own process (the superviser's lever 1): single-threaded torch and the same seeds, so it
    gives what a serial fit gives; the checkpoint goes to `<path>.tmp` (moved into place by the parent)."""
    stack, paths, cnt, epochs, mpath = task
    torch.set_num_threads(1)
    groups = shard_plan(cnt)
    pm, om, info = fit_shards([_loader([Path(paths[i]) for i in g]) for g in groups],
                              [{k: sum(cnt[i][k] for i in g) for k in cnt[0]} for g in groups], epochs=epochs)
    return info | {"models_sha256": save_models(Path(mpath), pm, om, publish=False)}


def fit_stacks(tasks: Sequence[tuple[str, list[str], list[dict[str, int]], int, str]], workers: int
               ) -> dict[str, dict[str, Any]]:
    """Each stack's fit, in parallel processes when `workers` > 1 (one per stack), else serially in this process."""
    if workers <= 1 or len(tasks) <= 1:
        return {t[0]: _fit_stack(t) for t in tasks}
    with ProcessPoolExecutor(min(workers, len(tasks)), mp_context=get_context("spawn")) as ex:
        return dict(zip([t[0] for t in tasks], ex.map(_fit_stack, tasks)))


def fit(samples: Mapping[str, list], epochs: int = FIT["epochs"], seed: int = FIT["seed"],
        lr: float = FIT["lr"], batch: int = FIT["batch"]) -> tuple[rn.RbProducerNet, rn.RbOrdererNet, dict]:
    """`fit_shards` on samples held in memory (one shard)."""
    return fit_shards([lambda: samples], [{k: len(v) for k, v in samples.items()}], epochs, seed, lr, batch)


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
        out["stacks"][stack] = res
    return out


# --- pre-registration ---


def code_fingerprints() -> dict[str, str]:
    def src(fns: Sequence[Any]) -> str:
        return hashlib.sha256("".join(inspect.getsource(f) for f in fns).encode()).hexdigest()

    return {"networks": hashlib.sha256(Path(rn.__file__).read_bytes()).hexdigest(),
            "recording": src([make_env, _turn_view, _features, _orderer_features, _split_labels, record_job]),
            "policies": src([policies, play_job]), "fit": src([_pair_loss, losses, losses_batched, fit_shards, fit, shard_plan, _loader, _fit_stack, fit_stacks]),
            "reading": src([_share, reading]), "size_rule": src([size_plan, kind_of, counts_of]),
            "timing": src([timing_run, _reset_peak, _measured, _measured_record, _measured_play]),
            "runner": src([run, _run_pool, _rec_path, _save_rec, _rec_counts, _heal, _write_atomic, _append_row, _read])}


# Freezes, all before any reading: 8a02987e687b (first); f5d98ab592c8 (ruling 20's rules applied to stage 1);
# 0b3bed276778 (1.3's review fixes). Frozen a fourth time after EXP-0158's timing (the superviser's option (a),
# 2026-12-02): the fit's forward runs once per minibatch and kind (`losses_batched`, `rb_nets`' batched forwards: the
# per-sample loop's losses and gradients up to the order of float sums; initial weights and minibatch draws from the
# same seeds), streamed from `local/rec/` one shard of consecutive record jobs at a time (SHARD_DECISIONS), the size
# rule priced on the timing's measured compute and load per decision and one shard per fit process, and a type that
# holds none of it is `run: false` (exit 3). With the superviser's two method-neutral levers: the stacks' fits run in
# parallel processes, one per stack (same seeds, single-threaded: the serial fit's checkpoints), and the records carry
# their edges as index arrays beside the lists (`rb_nets.index_arrays` / `orderer_arrays`; the lists unchanged).
REFROZEN = {"previous_sha256": "0b3bed276778aeb541772ecd911308f06c232a9e5281b254abeba8adc2507ab7",
            "first_sha256": "8a02987e687b57ba260f2dfd024101157f94908cdc29ffef82dfe417730f240d",
            "reason": "the batched, streamed fit after EXP-0158's timing (one forward per minibatch and kind; only the "
                      "order of float sums differs from the per-sample loop, same seeds; shards of consecutive record "
                      "jobs; the size rule on measured compute, load and one shard per fit process), the stacks' fits "
                      "in parallel processes, edge index arrays in the records; no reading"}


def document() -> dict[str, Any]:
    return {"format": "rb-prereg-imitation-v1", "driver": DRIVER, "teacher_producer": TEACHER_PRODUCER,
            "stacks": {k: list(v) for k, v in STACKS.items()}, "def_suffix": DEF, "replicates": list(REPLICATES),
            "horizon": HORIZON, "fit": FIT, "floor_se": FLOOR_SE, "sizes": list(SIZES),
            "stage_share_vcpu_h": STAGE_SHARE, "stop_factor": STOP_FACTOR, "shard_decisions": SHARD_DECISIONS, "features": g.FEATURES_V5,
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
    return {"jobs": dict(sorted(jobs_n.items())), "42_worlds": len({j["world"] for j in js["record"] if j["size"] == 42})}


def size_plan(timing: Mapping[str, Any], counts: Mapping[str, Any], billed: float, max_vcpu: int | None = None,
              train_cut: Sequence[int] = (36, 24, 12)) -> dict[str, Any]:
    """Arithmetic only (ruling 20's rules for stage 1): each job priced by its class (`timing["price_s"]`, its wall
    seconds measured under the timing's full load); `run` records each stack on the pool, fits it in the parent while
    the pool idles, then plays the monitor on the pool, so wall = sum over stacks of max(record / W, longest record) +
    fit + max(monitor / W, longest monitor) + setup, on each dedicated type with W its workers: its vCPU, capped so that
    W x the largest job's peak memory fits RAM_MARGIN of its RAM, and a type is skipped when the parent's peak does
    not (base + decisions of one stack x the larger of the fit's MB per decision and the held samples' plus their
    pickle's at assembly, all measured by the timing; review fix 3), billed = wall x vCPU; the fit's seconds = its
    measured seconds per decision x the decisions, each record class giving the timing's measured decisions per job
    (review fix 4); the type with the least billed vCPU-h is chosen, within `max_vcpu` (a real size: the timing's load
    width). Runs if 1.5 x estimate fits stage 1's share less what is billed. Cuts, in order
    (notes/1.2.md): the 42-producer training share (36 -> 24 -> 12 worlds), then the 42 monitor's second replicate;
    12 producers are never cut."""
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
    n42_all = max(1, counts["42_worlds"])

    def decisions(n42: int) -> float:
        return sum(per_job[k] * n * (n42 / n42_all if k.split("/")[1] == "42" else 1.0)
                   for k, n in counts["jobs"].items() if k.startswith("record/"))

    def best(n42: int, mon42: float) -> tuple[str, float, float, int, float]:
        rec = sum(price[k] * n * (n42 / n42_all if k.split("/")[1] == "42" else 1.0)
                  for k, n in counts["jobs"].items() if k.startswith("record/"))
        mon = sum(price[k] * n * (mon42 if k.split("/")[1] == "42" else 1.0)
                  for k, n in counts["jobs"].items() if k.startswith("monitor/"))
        # the fit: per decision, every epoch's compute and load plus the normalisers' load pass; one shard held
        fit_s = decisions(n42) * (FIT["epochs"] * (timing["fit_s_per_decision_epoch"] + timing["load_s_per_decision"])
                                  + timing["load_s_per_decision"])
        one = mem["base_mb"] + mb_per * min(SHARD_DECISIONS, decisions(n42) / len(STACKS))  # one fit process
        lrec = max((price[k] for k, n in counts["jobs"].items() if n and k.startswith("record/")), default=0.0)
        lmon = max((price[k] for k, n in counts["jobs"].items() if n and k.startswith("monitor/")), default=0.0)
        peak = max((rss[k] for k, n in counts["jobs"].items() if n and k in rss), default=0.0)
        out = []
        for t, v in CCX_TYPES.items():
            if max_vcpu is not None and v > max_vcpu:
                continue
            ram = CCX_RAM_GB[t] * 1024 * RAM_MARGIN
            par = min(len(STACKS), v)  # the stacks' fits in parallel processes, one per stack (lever 1)
            parent = mem["base_mb"] + par * one
            if parent > ram:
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

    cuts, n42, mon42 = [], counts["42_worlds"], 1.0
    t, e, wall, w, cpu = best(n42, mon42)
    for c in train_cut:
        if STOP_FACTOR * e <= STAGE_SHARE - billed or c >= n42:
            continue
        n42 = c
        cuts.append(f"train@42:{c}")
        t, e, wall, w, cpu = best(n42, mon42)
    if STOP_FACTOR * e > STAGE_SHARE - billed and any(k.startswith("monitor/42/") for k in counts["jobs"]):
        mon42 = 0.5
        cuts.append("monitor@42:replicate1")
        t, e, wall, w, cpu = best(n42, mon42)
    from ..eval.plan_ceiling_read import CCX_TYPES as _T

    held = t is not None
    return {"train_worlds_42": n42, "monitor_reps_42": [0] if mon42 < 1 else list(REPLICATES), "cuts": cuts,
            "decisions": round(decisions(n42)),
            "fit_process_mb": round(mem["base_mb"] + mb_per * min(SHARD_DECISIONS, decisions(n42) / len(STACKS)), 1),
            "fit_s": round(decisions(n42) * (
                FIT["epochs"] * (timing["fit_s_per_decision_epoch"] + timing["load_s_per_decision"])
                + timing["load_s_per_decision"]), 1),
            "cpu_s": cpu, "type": t, "vcpu": _T[t] if held else None, "workers": w, "max_vcpu": max_vcpu,
            "wall_s": round(wall, 1) if held else None, "estimate_vcpu_h": e if held else None,
            "stop_vcpu_h": STOP_FACTOR * e if held else None, "stop_s": round(STOP_FACTOR * wall) if held else None,
            "run": held and STOP_FACTOR * e <= STAGE_SHARE - billed,
            "reason": None if held else "no dedicated type within the width holds the largest job and the parent",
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


def _rec_path(out: Path, job: Mapping[str, Any]) -> Path:
    return out / "local" / "rec" / job["stack"] / f"{hashlib.sha256(job['job_id'].encode()).hexdigest()[:24]}.pkl"


def _save_rec(out: Path, job: Mapping[str, Any], rec: Mapping[str, Any]) -> None:
    """The job's samples, then their counts beside them (`<hash>.n.json`); both written atomically, the counts last."""
    p = _rec_path(out, job)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps({k: rec[k] for k in ("job", "producer", "orderer", "accept")}))
    tmp.replace(p)
    _write_atomic(p.with_suffix(".n.json"), json.dumps({k: len(rec[k]) for k in ("producer", "orderer", "accept")})
                  .encode())


def _rec_counts(p: Path) -> dict[str, int]:
    n = p.with_suffix(".n.json")
    if n.exists():
        return json.loads(n.read_text())
    rec = pickle.loads(p.read_bytes())
    return {k: len(rec[k]) for k in ("producer", "orderer", "accept")}


def shard_plan(counts: Sequence[Mapping[str, int]], cap: int = SHARD_DECISIONS) -> list[list[int]]:
    """Consecutive record jobs (job order) grouped while a group stays within `cap` decisions; a job above it alone."""
    out: list[list[int]] = []
    size = 0
    for i, c in enumerate(counts):
        n = sum(c.values())
        if out and size + n <= cap:
            out[-1].append(i)
            size += n
        else:
            out.append([i])
            size = n
    return out


def _loader(paths: Sequence[Path]) -> Shard:
    def load() -> dict[str, list]:
        sm: dict[str, list] = {"producer": [], "orderer": [], "accept": []}
        for p in paths:
            rec = pickle.loads(p.read_bytes())
            for k in sm:
                sm[k] += rec[k]
        return sm
    return load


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
    for j, res in loaded(_measured_record, rec_jobs, rfill, same_record):  # saved, never held (streamed fit)
        kind = kind_of(j, "record")
        note(kind, res["measure"])
        _save_rec(out, j, res["result"])
        per_job[kind] = max(per_job.get(kind, 0), sum(len(res["result"][k]) for k in ("producer", "orderer", "accept")))
        del res
    fit_s, load_s, dec, tmodels, largest = 0.0, 0.0, 0, {}, 0
    warm = min((_rec_path(out, j) for j in rec_jobs), key=lambda p: p.stat().st_size)  # torch's lazy setup, untimed
    fit_shards([_loader([warm])], [_rec_counts(warm)], epochs=1)
    _reset_peak()
    base_rss = _Meter._status("VmRSS:") / 1024
    m = _Meter()
    for stack in STACKS:
        paths = [_rec_path(out, j) for j in rec_jobs if j["stack"] == stack]
        cnt = [_rec_counts(p) for p in paths]
        groups = shard_plan(cnt)
        t1 = time.perf_counter()
        for p in paths:  # the load alone, once
            pickle.loads(p.read_bytes())
        load_s += time.perf_counter() - t1
        t1 = time.perf_counter()
        pm, om, _ = fit_shards([_loader([paths[i] for i in g]) for g in groups],
                               [{k: sum(cnt[i][k] for i in g) for k in cnt[0]} for g in groups], epochs=1)
        fit_s += time.perf_counter() - t1
        n = sum(sum(c.values()) for c in cnt)
        dec += n
        largest = max([largest] + [sum(sum(cnt[i].values()) for i in g) for g in groups])
        mp = out / "local" / f"timing_models_{stack}.pt"
        mp.parent.mkdir(parents=True, exist_ok=True)
        save_models(mp, pm, om)
        tmodels[stack] = str(mp)
    fit_rss = m.done()["peak_rss_mb"]
    n_t = max(1, dec)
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
            # the streamed, batched fit (the superviser's option (a)): one epoch over the timing's records loads every
            # shard twice (the normalisers' pass and the epoch), so compute per decision-epoch = (fit - 2 x load) / n
            "load_s_per_decision": load_s / n_t,
            "fit_s_per_decision_epoch": max(0.0, fit_s - 2 * load_s) / n_t,
            "decisions_per_job": dict(sorted(per_job.items())), "timing_decisions": n_t,
            "memory": {"base_mb": round(base_rss, 1), "largest_shard_decisions": largest,
                       "mb_per_decision": max(0.0, fit_rss - base_rss) / max(1, largest),
                       "shard_decisions": SHARD_DECISIONS},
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
    models: dict[str, str] = {}
    fitj = out / "fit.json"
    tasks, meta = [], {}
    for stack in STACKS:
        mpath = out / f"models_{stack}.pt"
        models[stack] = str(mpath)
        if mpath.exists():
            continue
        # each record job saved as it completes (ruling 20); the fit streams them in job order, one shard at a time
        mine = [j for j in js["record"] if j["stack"] == stack]
        todo = [j for j in mine if not _rec_path(out, j).exists()]
        _run_pool(record_job, todo, workers, lambda j, r: _save_rec(out, j, r))
        paths = [_rec_path(out, j) for j in mine]
        cnt = [_rec_counts(p) for p in paths]
        digest = hashlib.sha256("".join(hashlib.sha256(p.read_bytes()).hexdigest() for p in paths).encode()).hexdigest()
        doc_rj = json.loads(rj.read_text())
        doc_rj.setdefault("samples", {})[stack] = digest
        _write_atomic(rj, (json.dumps(doc_rj, indent=1, sort_keys=True) + "\n").encode())
        decisions = {k: sum(c[k] for c in cnt) for k in ("producer", "orderer", "accept")}
        log(f"[rb_imitation] {stack}: {decisions['producer']} producer, {decisions['orderer']} orderer, "
            f"{decisions['accept']} accept decisions in {len(shard_plan(cnt))} shards")
        tasks.append((stack, [str(p) for p in paths], cnt, epochs, str(mpath)))
        meta[stack] = {"decisions": decisions, "samples_sha256": digest}
    for stack, info in fit_stacks(tasks, workers).items():  # the stacks' fits in parallel (lever 1)
        mpath = Path(models[stack])
        fit_info = json.loads(fitj.read_text()) if fitj.exists() else {}
        fit_info[stack] = info | meta[stack]
        # merged as each stack finishes; the checkpoint moves into place only after fit.json names it
        _write_atomic(fitj, (json.dumps(fit_info, indent=1, sort_keys=True) + "\n").encode())
        mpath.with_name(mpath.name + ".tmp").replace(mpath)
    rows_path = out / "monitor_rows.jsonl"
    done = {r["job_id"] for r in _read(rows_path)}
    todo = [j | {"models": models[j["stack"]]} for j in js["monitor"] if j["job_id"] not in done]
    _run_pool(play_job, todo, workers, lambda j, r: _append_row(rows_path, r | {"job_id": j["job_id"]}))
    rows = sorted(_read(rows_path), key=lambda r: r["job_id"])  # review fix 6: completion order never reaches it
    doc = reading(rows, sorted({int(r["size"]) for r in rows})) | ({"note_dry": "dry run: not a reading"}
                                                                   if dry_run else {})
    (out / "reading.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    result = out / "RESULT.md"
    if not result.exists():
        result.write_text(result_skeleton(doc, pins))
    log(json.dumps({s: v["reading"] for s, v in doc["stacks"].items()}))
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
    ap.add_argument("--mode", choices=("timing", "size", "run", "recompute", "freeze"), required=True)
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
    ap.add_argument("--sizes", help="run: the sizes.json of --mode size (required for a real run)")
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    out = Path(a.out_dir) if a.out_dir else None
    try:
        if out is None:
            raise ValueError("--out-dir is required")
        if a.mode == "recompute":
            old = json.loads((out / "reading.json").read_text())
            rows = sorted(_read(out / "monitor_rows.jsonl"), key=lambda r: r["job_id"])
            new = reading(rows, sorted({int(r["size"]) for r in rows})) | (
                {"note_dry": old["note_dry"]} if "note_dry" in old else {})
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
        from . import rb_worlds as rw

        valid = entries_of(Path(a.valid))
        if not a.dry_run and json.loads(Path(a.valid).read_text()).get("dry_run"):
            raise ValueError(f"{a.valid} is a dry run's V list")
        if a.valid_worlds:
            valid = valid[:a.valid_worlds]
        train = rw.train_list()
        per = None
        if a.train_worlds:
            per = {int(s): int(n) for n, s in (x.split(":") for x in a.train_worlds.split(","))}
            train = [e for e in train if e.size in per]
        if a.mode == "run":
            reps42: Sequence[int] = REPLICATES
            pins: dict[str, Any] = {"prereg_sha256": PREREG_SHA256, "source_commit": a.source_commit,
                                    "valid_sha256": hashlib.sha256(Path(a.valid).read_bytes()).hexdigest(),
                                    "host_arch": platform.machine()}
            if not a.dry_run:
                if not a.sizes:
                    raise ValueError("a real run needs --sizes (the sizes.json of --mode size)")
                sz = json.loads(Path(a.sizes).read_text())
                again = size_plan(sz["timing"], sz["counts"], sz["billed_vcpu_h"], sz["max_vcpu"])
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
            plan = size_plan(timing, cnt, a.billed_vcpu_h, max_vcpu)
            (out / "sizes.json").write_text(json.dumps(plan | {"counts": cnt, "timing": timing,
                                                               "billed_vcpu_h": a.billed_vcpu_h}, indent=1,
                                                       sort_keys=True) + "\n")
            print(json.dumps(plan))
            code = 0 if plan["run"] else 3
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
