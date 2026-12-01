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
SETUP_S = 145
PREREG = Path(__file__).resolve().parent / "registry" / "rb_prereg_imitation_v1.json"
PREREG_SHA256 = "8a02987e687b57ba260f2dfd024101157f94908cdc29ffef82dfe417730f240d"  # rb_prereg_imitation_v1.json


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
        prod.append((f, producer_label(e, pid, a, f["inputs"])))
        return a

    def o(e: Any, agent: str) -> np.ndarray:
        a = base_o(e, agent)
        slots, f = _orderer_features(e, agent)
        if f is not None:
            ys = _split_labels(e, slots, f, a) if decode == SPLIT else orderer_labels(e, slots, f)
            if any(len(y) > 1 for y in ys):
                orde.append((f, ys))
        return a

    def accept(e: Any, agent: str) -> np.ndarray:
        pid = e._role[agent][1]
        pa = e.system.producing_agents[pid]
        d = pa.default_turn_decision()
        lists = pa.turn_lists()
        if lists.bids or lists.reservations or lists.pending:
            view = _turn_view(e, pid)
            t = g.accept_features(pa, lists, view)
            acc.append((_features(e, pid, view), t, {"acc": np.asarray(d.accept, np.float32),
                                                     "y_bid": np.asarray(d.bid_priority, np.float32),
                                                     "y_claim": np.asarray(d.reservation_priority + d.pending_priority,
                                                                           np.float32)}))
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


def fit(samples: Mapping[str, list], epochs: int = FIT["epochs"], seed: int = FIT["seed"],
        lr: float = FIT["lr"], batch: int = FIT["batch"]) -> tuple[rn.RbProducerNet, rn.RbOrdererNet, dict]:
    """Adam over shuffled minibatches (each kind in proportion), gradient-norm clip, the normalisers fitted first on a
    fixed stride of the samples; deterministic under its seed."""
    torch.manual_seed(seed)
    pm, om = rn.RbProducerNet(), rn.RbOrdererNet()
    pm.add_turn_heads()
    stride = max(1, len(samples["producer"]) // FIT["norm_decisions"])
    pm.norm.fit([f for f, _ in samples["producer"][::stride]])
    om.norm.fit([f for f, _ in samples["orderer"][::max(1, len(samples["orderer"]) // FIT["norm_decisions"])]])
    opt = torch.optim.Adam(list(pm.parameters()) + list(om.parameters()), lr=lr)
    rng = np.random.default_rng(seed)
    curve = []
    n = max(len(v) for v in samples.values())
    steps = max(1, n // batch)
    for _ in range(epochs):
        idx = {k: rng.permutation(len(v)) for k, v in samples.items()}
        tot: dict[str, float] = {}
        for s in range(steps):
            b = {k: [samples[k][i] for i in idx[k][s * len(idx[k]) // steps:(s + 1) * len(idx[k]) // steps]]
                 for k in samples}
            ls = losses(pm, om, b)
            loss = sum(ls.values())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(pm.parameters()) + list(om.parameters()), FIT["clip"])
            opt.step()
            for k, v in ls.items():
                tot[k] = tot.get(k, 0.0) + float(v.detach()) / steps
        curve.append(tot)
    return pm, om, {"curve": curve, "steps_per_epoch": steps}


def save_models(path: Path, pm: rn.RbProducerNet, om: rn.RbOrdererNet) -> str:
    torch.save({"producer": pm.state_dict(), "orderer": om.state_dict()}, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
            "policies": src([policies, play_job]), "fit": src([_pair_loss, losses, fit]),
            "reading": src([_share, reading]), "size_rule": src([size_plan])}


def document() -> dict[str, Any]:
    return {"format": "rb-prereg-imitation-v1", "driver": DRIVER, "teacher_producer": TEACHER_PRODUCER,
            "stacks": {k: list(v) for k, v in STACKS.items()}, "def_suffix": DEF, "replicates": list(REPLICATES),
            "horizon": HORIZON, "fit": FIT, "floor_se": FLOOR_SE, "sizes": list(SIZES),
            "stage_share_vcpu_h": STAGE_SHARE, "stop_factor": STOP_FACTOR, "features": g.FEATURES_V5,
            "rules": ["spend_cutoff", "by_part", "ttl 2", "producer_turns", "market_view"], "x86": True,
            "code_fingerprints": code_fingerprints()}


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


def size_plan(timing: Mapping[str, Any], counts: Mapping[str, Mapping[str, int]], billed: float, workers: int,
              train_cut: Sequence[int] = (36, 24, 12)) -> dict[str, Any]:
    """Arithmetic only: CPU-s per size and phase (record / fit / monitor) at the timed seconds; wall = max(CPU-s /
    workers, the longest job) + setup; runs if 1.5 x estimate fits stage 1's share less what is billed. Cuts, in order
    (notes/1.2.md): the 42-producer training share (36 -> 24 -> 12 worlds), then the 42 monitor's second replicate;
    12 producers are never cut; below the floor (12 whole, 12 training worlds at 42, one 42 monitor replicate) the run
    does not start (`run: false`)."""
    mon42 = [1.0]

    def est(n42: int) -> tuple[float, float]:
        """`run` records a stack on the pool, fits it in the parent while the pool idles, then the next stack; then
        the monitor on the pool: wall = record / W + fit (serial, both stacks) + monitor / W + setup."""
        scale = n42 / max(1, counts["record"].get("42_worlds", n42))
        rec = (timing["record_s"]["12"] * counts["record"].get("12", 0)
               + timing["record_s"]["42"] * counts["record"].get("42", 0) * scale)
        fit_s = timing["fit_s_per_decision"] * (counts["decisions"]["12"] + counts["decisions"]["42"] * scale)
        mon = (timing["monitor_s"]["12"] * counts["monitor"].get("12", 0)
               + timing["monitor_s"]["42"] * counts["monitor"].get("42", 0) * mon42[0])
        per_stack = len(STACKS)
        wall = (sum(max(rec / per_stack / workers, timing["longest_s"]) for _ in range(per_stack)) + fit_s
                + max(mon / workers, timing["longest_s"]) + SETUP_S)
        return rec + fit_s + mon, wall * workers / 3600
    cuts, n42 = [], counts["record"].get("42_worlds", 0)
    cpu, e = est(n42)
    for c in train_cut:
        if STOP_FACTOR * e <= STAGE_SHARE - billed or c >= n42:
            continue
        n42 = c
        cuts.append(f"train@42:{c}")
        cpu, e = est(n42)
    if STOP_FACTOR * e > STAGE_SHARE - billed and counts["monitor"].get("42", 0):
        mon42[0] = 0.5
        cuts.append("monitor@42:replicate1")
        cpu, e = est(n42)
    return {"train_worlds_42": n42, "monitor_reps_42": [0] if mon42[0] < 1 else list(REPLICATES), "cuts": cuts,
            "cpu_s": cpu, "estimate_vcpu_h": e, "stop_vcpu_h": STOP_FACTOR * e,
            "run": STOP_FACTOR * e <= STAGE_SHARE - billed, "workers": workers, "prereg_sha256": PREREG_SHA256}


def _pool(fn: Any, js: list[dict], workers: int) -> list[Any]:
    if workers <= 1:
        return [fn(j) for j in js]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        return list(ex.map(fn, js))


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
        rj.write_text(json.dumps({"format": FORMAT, "pins": pins}, indent=1, sort_keys=True) + "\n")
    js = jobs(train, valid, horizon, train_per_size=train_per_size, monitor_reps_42=monitor_reps_42)
    models: dict[str, str] = {}
    fitj = out / "fit.json"
    for stack in STACKS:
        mpath = out / f"models_{stack}.pt"
        if not mpath.exists():
            spath = out / "local" / f"samples_{stack}.pkl"
            spath.parent.mkdir(parents=True, exist_ok=True)
            recorded = json.loads(rj.read_text()).get("samples", {})
            if spath.exists():
                raw = spath.read_bytes()
                if hashlib.sha256(raw).hexdigest() != recorded.get(stack):
                    raise ValueError(f"{spath}: not the samples run.json records for {stack}; refusing to resume")
                samples = pickle.loads(raw)
            else:
                recs = _pool(record_job, [j for j in js["record"] if j["stack"] == stack], workers)
                samples = {k: [s for r in recs for s in r[k]] for k in ("producer", "orderer", "accept")}
                raw = pickle.dumps(samples)
                spath.write_bytes(raw)
                doc_rj = json.loads(rj.read_text())
                doc_rj.setdefault("samples", {})[stack] = hashlib.sha256(raw).hexdigest()
                rj.write_text(json.dumps(doc_rj, indent=1, sort_keys=True) + "\n")
            log(f"[rb_imitation] {stack}: {len(samples['producer'])} producer, {len(samples['orderer'])} orderer, "
                f"{len(samples['accept'])} accept decisions")
            pm, om, info = fit(samples, epochs=epochs)
            fit_info = json.loads(fitj.read_text()) if fitj.exists() else {}
            fit_info[stack] = info | {"decisions": {k: len(v) for k, v in samples.items()},
                                      "samples_sha256": hashlib.sha256(raw).hexdigest(),
                                      "models_sha256": save_models(mpath, pm, om)}
            fitj.write_text(json.dumps(fit_info, indent=1, sort_keys=True) + "\n")  # merged as each stack finishes
        models[stack] = str(mpath)
    rows_path = out / "monitor_rows.jsonl"
    done = {r["job_id"] for r in _read(rows_path)}
    todo = [j | {"models": models[j["stack"]]} for j in js["monitor"] if j["job_id"] not in done]
    for r, j in zip(_pool(play_job, todo, workers), todo):
        with rows_path.open("a") as fh:
            fh.write(json.dumps(r | {"job_id": j["job_id"]}, sort_keys=True) + "\n")
    rows = _read(rows_path)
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
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()] if path.exists() else []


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
            rows = _read(out / "monitor_rows.jsonl")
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
                again = size_plan(sz["timing"], sz["counts"], sz["billed_vcpu_h"], sz["workers"])
                if not sz.get("run") or sz.get("prereg_sha256") != PREREG_SHA256 or \
                        {k: again[k] for k in again} != {k: sz.get(k) for k in again}:
                    raise ValueError(f"{a.sizes}: not a sizes.json that says run under this pre-registration, or the "
                                     "size rule does not reproduce its plan")
                per = {42: int(sz["train_worlds_42"])}
                reps42 = sz["monitor_reps_42"]
                pins["sizes_sha256"] = hashlib.sha256(Path(a.sizes).read_bytes()).hexdigest()
            code = run(out, train, valid, horizon=a.horizon, workers=a.workers, epochs=a.epochs, dry_run=a.dry_run,
                       train_per_size=per, monitor_reps_42=reps42, pins=pins)
            _exit(out, a.mode, code)
            return code
        if a.mode == "timing":  # per size one T world (both stacks' teachers), one fit epoch, one V world-episode
            t0 = {}
            firstT = {s: next(e for e in train if e.size == s) for s in sorted({e.size for e in train})}
            firstV = {s: next(e for e in valid if e.size == s) for s in sorted({e.size for e in valid})}
            rec_s, mon_s, longest, dec = {}, {}, 0.0, 0
            fit_s = 0.0
            for s, e in firstT.items():
                js = jobs([e], [], a.horizon)["record"][:1]
                t0[s] = time.perf_counter()
                r = record_job(js[0])
                rec_s[str(s)] = time.perf_counter() - t0[s]
                longest = max(longest, rec_s[str(s)])
                samples = {k: r[k] for k in ("producer", "orderer", "accept")}
                n = sum(len(v) for v in samples.values())
                t1 = time.perf_counter()
                fit(samples, epochs=1)
                fit_s += time.perf_counter() - t1
                dec += n
            for s, e in firstV.items():
                j = jobs([], [e], a.horizon)["monitor"][0]
                t1 = time.perf_counter()
                play_job(j)
                mon_s[str(s)] = time.perf_counter() - t1
                longest = max(longest, mon_s[str(s)])
            doc = {"record_s": rec_s, "monitor_s": mon_s, "fit_s_per_decision": fit_s / max(1, dec) * FIT["epochs"],
                   "longest_s": longest, "horizon": a.horizon, "host": platform.machine()}
            (out / "timing.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
            _exit(out, a.mode, 0)
            return 0
        if a.mode == "size":
            timing = json.loads((out / "timing.json").read_text())
            js = jobs(train, valid, a.horizon)
            cnt = {"record": {}, "monitor": {}, "decisions": {}}
            for kind in ("record", "monitor"):
                for j in js[kind]:
                    cnt[kind][str(j["size"])] = cnt[kind].get(str(j["size"]), 0) + 1
            cnt["record"]["42_worlds"] = len({j["world"] for j in js["record"] if j["size"] == 42})
            for s in ("12", "42"):  # decisions per record job: producers x cycles x 3 kinds (an upper count)
                cnt["decisions"][s] = cnt["record"].get(s, 0) * int(s) * a.horizon * 3
            plan = size_plan(timing, cnt, a.billed_vcpu_h, a.workers)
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
