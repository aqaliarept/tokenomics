"""Stage 1 fork audit of F40 + v15 (add-rl-fork-audit design D4-D10, sizing.md; pre-registration v23).

Why: EXP-0130 read F40's gate gradient `absent` (DIAGNOSTICS 39). "Flat" can mean saturation, exhausted
advantage or cancellation; only changing single decisions and replaying the episode tells them apart (D1).

Fork semantics (D4): the base episode is the deployed composite, greedy, through `m6_onpolicy.deployed_policies`
(DIAGNOSTICS 37; a start without turn heads plays the default turns, ADR-0062). A fork deep-copies the live
episode at one decision, plays that one changed decision, and continues with the deployed policy to the end of
the episode. The orderer's draws are keyed by (world, episode, replicate, agent, cycle, slot) (`DrawKey`), so
the unchanged branch is the base episode itself and each fork costs one partial episode. Δ = changed − base in
consumer units (primary), in the training reward (EXP-0130's Φ, full λ) and in the side effects.

Validity (D10): before each copy the potential tracker's two instance hooks (`env.reset`,
`system.complete_cycle`) are detached, every other instance-level function on the env, its system or its
agents is refused by name (a deep copy would share its closure with the live episode, DIAGNOSTICS 22), the
copy must pass `bounded_rollout_orderer.assert_forkable`, and the tracker is re-installed on both. Null forks
must reproduce the base exactly; one that does not makes the run `invalid` (exit 2).

A changed decision whose decoded command equals the base's (decode owns the domain's gating, ADR-0026; an
accept-turn decision during an outage is ignored, ADR-0062 §3) is `infeasible`: the census marks it, the
sampler never draws it, and a fork asked for it records it and is excluded from every statistic.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import math
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Any, NoReturn

import numpy as np

from ..env.spaces import ACTION_LOGIT_BOUND

B = float(ACTION_LOGIT_BOUND)
TAG = "add-rl-fork-audit"
PREREG_V23_PATH = Path(__file__).resolve().parent / "registry" / "m6_prereg_v23.json"
_PREREG_V23_REGISTRY = PREREG_V23_PATH  # the packaged file (compared with the code; tests patch PREREG_V23_PATH)
PREREG_V23_SHA256: str | None = "87553a6830516fb2a7ecee22295d1d720784dd452493d2865d8cba31bb192258"  # v23, task 6.6, frozen before any audit data
PREREG_FORMAT = "m6-prereg-v23"
TURN_MODELS_SHA256 = "c62a3ce88befa54754cfe7407aebd0c2b3b12209ec7208d33fa9cf2674cbb2d8"  # EXP-0126 models.pt
START_MODELS_SHA256 = "697d94c08321fffe08cb6a44bfeaba14988da21821cbed502ec78d54fb528d2c"  # EXP-0110 start_models.pt

GATE_CLASSES = ("restore", "upgrade", "expand")
CLASSES = (*GATE_CLASSES, "accept_bit", "priority_swap", "fund_order", "replenish", "routing")
READING_GROUPS: dict[str, tuple[str, ...]] = {"gates": GATE_CLASSES, "accept_turn": ("accept_bit", "priority_swap"),
                                              "routing": ("routing",)}
READINGS = ("exhausted", "hidden_headroom", "global_only", "unstable", "inconclusive")
ROLE_KEY = {"prod": "producing", "order": "ordering", "fund": "fund", "acc": "accept"}
ROLE_CLASSES = {"prod": (*GATE_CLASSES, "replenish"), "fund": ("fund_order",), "acc": ("accept_bit", "priority_swap"),
                "order": ("routing",)}
DELTA_KEYS = ("units", "reward", "r_end", "holding", "starve", "dead")
LOCAL_DIM = 128 + 7 + 8
TIMING_KEYS = ("timing",)


class ForkRefused(ValueError):
    """A fork the audit must not take (a shared instance hook)."""


def _refuse(msg: str) -> NoReturn:
    """Every refusal exits with status 2, as stages 0a and 0b (review ruling 4, 2026-11-26)."""
    print(f"[fork_audit] refused: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(2)


# --- the registered configuration (sizing.md defaults; v23 freezes it, sizes.json cuts it) ---


@dataclass
class AuditConfig:
    """Every number a reading or a size depends on. Defaults = sizing.md "Default audit sizes" and design D8."""

    seeds_12: int = 24  # EXP-0130's world-episodes (m6_stage0.stage0_seeds)
    worlds_12: list[list[Any]] = field(default_factory=list)  # explicit [world, episode] (6.5 / v23); empty = seeds_12
    worlds_42: list[list[Any]] = field(default_factory=list)
    base_replicate: int = 100  # m6_stage0.STAGE0_REPLICATE_BASE: EXP-0130 sibling 0's DrawKey replicate
    quotas: dict[str, int] = field(default_factory=lambda: {
        "restore": 22, "upgrade": 22, "expand": 22, "accept_bit": 30, "priority_swap": 14, "routing": 30,
        "fund_order": 5, "replenish": 5})
    null_per_episode: int = 3  # 2% of 150 single forks per episode (72 in all)
    null_per_episode_other: int = 1  # control and 42-producer arms: at least one null fork per episode
    coord_per_episode: int = 15  # half held gates (ceil), half product-wide flips
    coord_hold_cycles: int = 5
    coord_min_effective: int = 2  # a move with one effective flip is a single change
    sf_share: float = 0.4  # of each sf class's singles over all main episodes; drawn from accepted worlds only
    sf_excluded_12: list[list[Any]] | None = None  # main world-episodes without a second future (6.5; v23 pins it)
    sf_classes: list[str] = field(default_factory=lambda: [c for g in READING_GROUPS.values() for c in g])
    coord_sf_share: float = 0.4
    train_share: float = 0.03
    train_draws: int = 2
    replenish_delta: float = 0.10
    control_seeds: int = 12  # every other main seed
    control_quotas: dict[str, int] = field(default_factory=lambda: {"restore": 22, "upgrade": 22, "expand": 22})
    p42_episodes: int = 3
    p42_quotas: dict[str, int] = field(default_factory=lambda: {"restore": 7, "upgrade": 7, "expand": 6,
                                                                "routing": 20})
    sample_seed: int = 2026112611
    segments: int = 6
    # D8
    f_ref: float = 83.7
    sign_agreement: float = 0.7
    probe_se: float = 2.0
    probe_share: float = 0.25
    nonzero: float = 1.0
    probe_min_nonzero: int = 30
    ridge_alphas: list[float] = field(default_factory=lambda: [1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 1e5])
    knn_ks: list[int] = field(default_factory=lambda: [5, 10, 20, 40])
    # sizing.md's size rule
    tranche_vcpu_h: float = 25.0  # 2026-11-27: 10 -> 13.5 (user, after EXP-0133's timing) -> 15.5 (user, after 8.1's
    # first setup-only abort) -> 25 (supervisor under the user's compute authority, after the second); rulings 11-13
    stop_factor: float = 1.5
    sf_floor: int = 250
    coord_min: int = 8
    pod_workers: int = 16
    setup_seconds: float = 240.0

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "AuditConfig":
        known = {f for f in cls.__dataclass_fields__}
        extra = sorted(set(d) - known)
        if extra:
            raise ValueError(f"unknown audit config keys {extra}")
        return cls(**{k: copy.deepcopy(v) for k, v in d.items()})


def config_hash(cfg: AuditConfig) -> str:
    return hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()


def _int_digest(*parts: Any) -> int:
    return int.from_bytes(hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()[:8], "big")


# --- policies (the deployed path only) ---


def audit_policies(model: Any, om: Any) -> dict[str, Callable[[Any, str], np.ndarray]]:
    """`m6_onpolicy.deployed_policies` for a model with turn heads (F40 + v15); a start without turn heads
    (EXP-0100, the control) plays its greedy gates, its own replenish and the default turns (ADR-0062), as
    `OnPolicy` does with `explore_turns=False`. A fresh dict per branch: the turn heads' trunk cache is keyed
    on the env's id and cycle and must never serve two branches."""
    from . import m6_onpolicy as op

    if model.pm.turn is not None:
        return op.deployed_policies(model, om)
    from ..env.producer_turns import default_accept_policy, default_fund_policy
    from . import m6_gnn as g

    return {"producing": op.greedy_producing_policy(model), "ordering": g.gnn_ordering_policy(om),
            "fund": default_fund_policy, "accept": default_accept_policy}


def training_policies(model: Any, om: Any, rng: np.random.Generator) -> dict[str, Callable]:
    """EXP-0130's tempered training policy (gates only): the investment gates Bernoulli(σ(logit / T)) at v9's
    temperatures, replenish and the turns greedy, the orderer's keyed draw (`m6_onpolicy.OnPolicy`)."""
    from . import m6_onpolicy as op

    pol = op.OnPolicy(model, model, om, rng, op.Temps(replenish_sigma=0.0, explore_turns=False))
    return {"producing": pol.producing, "ordering": pol.ordering, "fund": pol.fund, "accept": pol.accept}


# --- environments, hooks and independent copies ---


def make_env(job: Mapping[str, Any]) -> tuple[Any, Any]:
    """The M6 turn env (`m6_turn_imitation._turn_env`, keyed draws) with EXP-0130's potential tracker."""
    from ..env.potential import PotentialTracker, PotentialWeights
    from . import m6_onpolicy as op

    env = op.turn_env(dict(job))
    tr = PotentialTracker(PotentialWeights(**job["weights"]))
    tr.attach(env)
    return env, tr


def reset(env: Any, job: Mapping[str, Any]) -> None:
    """As `eval.runner.run_episode`: reset on the episode seed, action spaces seeded with it."""
    env.reset(seed=int(job["episode"]))
    for a in env.possible_agents:
        env.action_space(a).seed(int(job["episode"]))


def instance_hooks(env: Any) -> dict[str, Callable]:
    """Every function stored on an instance (not its class) of the env, its system, producing / ordering
    agents and consumers: a deep copy shares such a closure with the live object (DIAGNOSTICS 22)."""
    out: dict[str, Callable] = {}

    def scan(obj: Any, name: str) -> None:
        for k, v in vars(obj).items():
            if inspect.isfunction(v) or inspect.ismethod(v):
                out[f"{name}.{k}"] = v

    scan(env, "env")
    s = env.system
    scan(s, "system")
    for kind in ("producing_agents", "ordering_agents", "consumers"):
        for i, a in sorted(getattr(s, kind, {}).items(), key=lambda kv: str(kv[0])):
            if hasattr(a, "__dict__"):
                scan(a, f"system.{kind}[{i}]")
    return out


def _cells(fn: Callable) -> dict[str, Any]:
    code = getattr(fn, "__code__", None)
    if code is None or fn.__closure__ is None:
        return {}
    return {n: c.cell_contents for n, c in zip(code.co_freevars, fn.__closure__)}


def _is_tracker_hook(name: str, fn: Callable, env: Any, tracker: Any) -> bool:
    """The tracker's own wrapper over the class method (never a wrapper over another hook)."""
    cells = _cells(fn)
    if cells.get("self") is not tracker:
        return False
    if name == "env.reset":
        inner = cells.get("original_reset")
        return getattr(inner, "__self__", None) is env and getattr(inner, "__func__", None) is type(env).reset
    if name == "system.complete_cycle":
        inner = cells.get("original")
        return (getattr(inner, "__self__", None) is env.system
                and getattr(inner, "__func__", None) is type(env.system).complete_cycle)
    return False


_OWNERS = {"env.reset": (lambda e: e, "reset"), "system.complete_cycle": (lambda e: e.system, "complete_cycle")}


def tracker_hooks(env: Any, tracker: Any) -> dict[str, Callable]:
    """The tracker's hooks; any other instance hook refuses the fork, naming it."""
    hooks = instance_hooks(env)
    ours = {n: f for n, f in hooks.items() if n in _OWNERS and _is_tracker_hook(n, f, env, tracker)}
    foreign = sorted(set(hooks) - set(ours))
    if foreign:
        raise ForkRefused(f"refusing to fork: {', '.join(foreign)} is an instance hook a deep copy would share "
                          "with the live episode (DIAGNOSTICS 22)")
    return ours


def install_tracker(tracker: Any, env: Any) -> None:
    """The tracker's end-of-cycle hook on `env` without restarting its terms (`PotentialTracker._start` minus
    the reset): a fork continues the episode's Φ from the copy point."""
    system = env.system
    original = system.complete_cycle

    def complete_cycle() -> Any:
        placed = env._units_placed_for(system.cycle_counter)
        result = original()
        tracker._observe(placed, result, system.is_dead())
        return result

    system.complete_cycle = complete_cycle


def fork_copy(env: Any, tracker: Any) -> tuple[Any, Any, float]:
    """An independent copy of the live episode and its tracker (D10): detach, deep copy, re-attach,
    `assert_forkable` on both sides. Returns (env copy, tracker copy, seconds)."""
    from ..env.potential import PotentialTracker
    from ..eval.bounded_rollout_orderer import assert_forkable

    t0 = time.perf_counter()
    hooks = tracker_hooks(env, tracker)
    for n in hooks:
        own, attr = _OWNERS[n]
        delattr(own(env), attr)
    try:
        left = instance_hooks(env)
        if left:
            raise ForkRefused(f"refusing to fork: {', '.join(sorted(left))} is still attached after detaching")
        assert_forkable(env)
        clone = copy.deepcopy(env)
    finally:
        for n, fn in hooks.items():
            own, attr = _OWNERS[n]
            setattr(own(env), attr, fn)
    assert_forkable(clone)
    tr2 = PotentialTracker(tracker.weights, terms=list(tracker.terms), _ordered=dict(tracker._ordered),
                           _fulfilled=dict(tracker._fulfilled))
    install_tracker(tr2, clone)
    return clone, tr2, time.perf_counter() - t0


# --- outcomes and differences ---


def outcome(env: Any, tracker: Any, unit_scale: float, y: float) -> dict[str, Any]:
    st = env.episode_stats
    rw = [float(x) for x in tracker.rewards(unit_scale)]
    ordered = tracker._ordered
    n_cons = sum(1 for q in ordered.values() if q > 0)
    starving = sum(1 for c, q in ordered.items() if q > 0 and tracker._fulfilled.get(c, 0) / q < y)
    return {"units": float(tracker.totals()["units"]), "reward": float(sum(rw)), "rewards": rw,
            "r_end": float(st.get("r_end") or 0.0), "holding": float(st.get("holding_units_per_cycle") or 0.0),
            "dead": bool(st.get("dead")), "starve": starving / n_cons if n_cons else 0.0,
            "cycles": int(st.get("cycles", 0)), "demand_digest": st.get("demand_digest"),
            "env_units": float(st.get("consumer_completed_units", 0))}


def delta(a: Mapping[str, Any], b: Mapping[str, Any], cycle: int) -> dict[str, Any]:
    """a − b; `reward_trace` = the per-cycle Φ difference from the fork cycle on (a death pads with 0)."""
    d = {k: float(a[k]) - float(b[k]) for k in DELTA_KEYS}
    ra, rb = list(a["rewards"]), list(b["rewards"])
    n = max(len(ra), len(rb))
    ra, rb = ra + [0.0] * (n - len(ra)), rb + [0.0] * (n - len(rb))
    d["reward_trace"] = [x - y for x, y in zip(ra[cycle:], rb[cycle:])]
    return d


BASE_EQUAL_KEYS = ("units", "reward", "rewards", "r_end", "holding", "dead", "starve", "cycles", "demand_digest")


def base_signature(o: Mapping[str, Any]) -> dict[str, Any]:
    return {k: o[k] for k in BASE_EQUAL_KEYS}


# --- decisions: the census, the alternatives, feasibility ---


@dataclass(frozen=True)
class Decision:
    cycle: int
    agent: str
    cls: str
    item: int
    taken: int
    feasible: bool

    def key(self) -> str:
        return f"{self.cycle}|{self.agent}|{self.cls}|{self.item}"


def _pid(env: Any, agent: str) -> str:
    return str(env._role[agent][1])


def _outage(env: Any, pid: str) -> bool:
    return pid in env.system._outages_by_cycle.get(env.system.cycle_counter, set())


def _effective_claims(env: Any, pid: str, decision: Any) -> list[tuple[int, int]]:
    """The claims of an accept-turn decision in the domain's execution order (ADR-0062: carried reservations,
    pending claims and accepted bids by descending priority; ties carried, pending, new, then price)."""
    from ..domain.producing_agent import HELD, NEW, PENDING

    lists = env.system.producer_turn_lists(pid)
    items = ([(HELD, i, decision.reservation_priority[i], r.bid.capacity_unit_price())
              for i, r in enumerate(lists.reservations)]
             + [(PENDING, i, decision.pending_priority[i], r.bid.capacity_unit_price())
                for i, r in enumerate(lists.pending)]
             + [(NEW, i, decision.bid_priority[i], b.capacity_unit_price())
                for i, b in enumerate(lists.bids) if decision.accept[i]])
    items.sort(key=lambda t: (-t[2], t[0], -t[3]))
    return [(k, i) for k, i, _p, _c in items]


def _accept_items(env: Any, pid: str) -> list[tuple[str, int, int]]:
    """(kind, index, action slot) of the accept turn's scored items in slots, in the pass's input order
    [reservations, pending, bids] (m6_onpolicy's [claims, bids])."""
    from ..domain.producing_agent import K_BID, K_PEND, K_RES

    lists = env.system.producer_turn_lists(pid)
    out = [("res", i, 2 * K_BID + i) for i in range(min(len(lists.reservations), K_RES))]
    out += [("pend", i, 2 * K_BID + K_RES + i) for i in range(min(len(lists.pending), K_PEND))]
    out += [("bid", i, K_BID + i) for i in range(min(len(lists.bids), K_BID))]
    return out


def _scored_pairs(values: Sequence[float]) -> list[tuple[int, int]]:
    """Adjacent pairs of the scored order (descending, exact ties in input order: `m6_onpolicy.greedy_order`)."""
    order = [int(i) for i in np.argsort(-np.asarray(values, np.float64), kind="stable")]
    return list(zip(order[:-1], order[1:]))


def _routing(env: Any, agent: str, om: Any) -> list[dict[str, Any]]:
    """Per routed slot with ≥ 2 eligible producers: the orderer's logit per eligible producer (decode order)."""
    import torch

    from ..eval.rotation_routers import _slots
    from . import m6_gnn as g

    aid = env._role[agent][1]
    slots = _slots(env, agent)
    if not slots:
        return []
    f = g.orderer_features(env.system.product_stream_view(aid), slots, env.spec_.producer_ids)
    with torch.no_grad():
        logits = om(f)
    col = {p: i for i, p in enumerate(env.spec_.producer_ids)}
    out = []
    for (k, _oid, q, el), lg, cols in zip(slots, logits, f["elig"]):
        if len(el) < 2 or len(cols) != len(el):
            continue
        by_pos = np.full(len(el), -np.inf)
        for c, v in zip(cols, lg.numpy()):
            by_pos[el.index(col[f["pids"][c]])] = float(v)
        out.append({"slot": k, "q": int(q), "el": list(el), "logit": by_pos, "order": np.asarray(f["order"][k])})
    return out


def alternative(env: Any, agent: str, cls: str, item: int, a: np.ndarray, om: Any,
                replenish_delta: float) -> tuple[np.ndarray | None, dict[str, Any]]:
    """The class's changed action (D5) for decision `item` of `agent` at this step, or None when the domain
    refuses it (its decoded command equals the base's). `info` carries the taken action and the decision's
    scalar descriptors (features)."""
    from ..env.decode import decode_ordering, decode_producing
    from ..env.producer_turns import decode_accept, decode_fund, fund_slots

    sp = env.spec_
    role = env._role[agent][0]
    a = np.asarray(a, np.float32)
    a2 = a.copy()
    if role == "prod":
        pid = _pid(env, agent)
        view = env.system.producing_agents[pid].view()
        base = decode_producing(sp, a, view)
        if cls in GATE_CLASSES:
            j = sp.num_inputs + GATE_CLASSES.index(cls)
            taken = int(a[j] > 0)
            a2[j] = -B if taken else B
            info = {"taken": taken, "x": [float(taken)]}
        elif cls == "replenish":
            inputs = [gp for gp in sp.producer_inputs[pid] if gp in sp.input_index]
            gp, sign = inputs[item // 2], (1.0 if item % 2 == 0 else -1.0)
            j = sp.input_index[gp]
            frac = float(np.clip(a[j] / B, 0.0, 1.0))
            a2[j] = float(np.clip(frac + sign * replenish_delta, 0.0, 1.0)) * B
            info = {"taken": 0, "x": [frac, sign]}
        else:
            raise ValueError(f"{cls} is not a producing-turn class")
        return (a2 if decode_producing(sp, a2, view) != base else None), info
    if role == "fund":
        pid = _pid(env, agent)
        n = len(env.system.funding_requests(pid))
        k = min(n, fund_slots(sp))
        pairs = _scored_pairs(a[:k])
        i, j = pairs[item]
        a2[i], a2[j] = a[j], a[i]
        order = lambda v: list(np.argsort(-np.asarray(decode_fund(v, n)), kind="stable"))  # noqa: E731
        info = {"taken": 0, "x": [float(a[i]), float(a[j]), float(n)]}
        return (a2 if order(a2) != order(a) else None), info
    if role == "acc":
        pid = _pid(env, agent)
        lists = env.system.producer_turn_lists(pid)
        if cls == "accept_bit":
            from ..domain.producing_agent import K_BID

            taken = int(a[item] > 0)
            a2[item] = -1.0 if taken else 1.0
            info = {"taken": taken, "x": [float(taken), float(a[K_BID + item]), float(len(lists.bids))]}
            return (None if _outage(env, pid) else a2), info
        if cls == "priority_swap":
            items = _accept_items(env, pid)
            pairs = _scored_pairs([a[s] for _k, _i, s in items])
            p, q = pairs[item]
            sp_, sq = items[p][2], items[q][2]
            a2[sp_], a2[sq] = a[sq], a[sp_]
            info = {"taken": 0, "x": [float(a[sp_]), float(a[sq]), float(len(items))]}
            if _outage(env, pid):
                return None, info
            d1, _ = decode_accept(a, lists)
            d2, _ = decode_accept(a2, lists)
            return (a2 if _effective_claims(env, pid, d2) != _effective_claims(env, pid, d1) else None), info
        raise ValueError(f"{cls} is not an accept-turn class")
    if role == "order":
        from ..eval.rotation_routers import _whole

        slot = next(s for s in _routing(env, agent, om) if s["slot"] == item)
        nprod = sp.num_producers
        mat = a.reshape(-1, nprod)
        el = slot["el"]
        chosen = int(np.argmax(mat[item, el]))
        rank = [int(i) for i in np.argsort(-slot["logit"], kind="stable")]
        alt = next(i for i in rank if i != chosen)
        m2 = mat.copy()
        m2[item, :] = 0.0
        m2[item, el] = _whole(el, alt, slot["q"])
        a2 = np.clip(m2, -B, B).astype(np.float32).flatten()
        lg = slot["logit"]
        p = np.exp(lg - lg.max())
        p = p / p.sum()
        info = {"taken": int(chosen == rank[0]),
                "x": [float(lg[chosen]), float(lg[alt]), float(lg.max() - lg[chosen]), float(p[chosen]),
                      float(p[alt]), float(len(el)), math.log1p(slot["q"]), *[float(v) for v in slot["order"][:1]]],
                "order": [float(v) for v in slot["order"]]}
        view = env.system.ordering_agents[env._role[agent][1]].view(env.system.producer_infos)
        same = _cmd_equal(decode_ordering(sp, a2, view), decode_ordering(sp, a, view))
        return (None if same else a2), info
    raise ValueError(f"unknown role {role}")


def _cmd_equal(x: Any, y: Any) -> bool:
    return repr(x) == repr(y)


def step_decisions(env: Any, agent: str, a: np.ndarray, om: Any, replenish_delta: float) -> list[Decision]:
    """Every decision of this step with its class, item, taken action and feasibility (the census)."""
    sp = env.spec_
    role = env._role[agent][0]
    cyc = int(env.current_cycle)
    out: list[Decision] = []

    def add(cls: str, item: int) -> None:
        alt, info = alternative(env, agent, cls, item, a, om, replenish_delta)
        out.append(Decision(cyc, agent, cls, item, int(info["taken"]), alt is not None))

    if role == "prod":
        pid = _pid(env, agent)
        for c in GATE_CLASSES:
            add(c, 0)
        n_in = len([gp for gp in sp.producer_inputs[pid] if gp in sp.input_index])
        for i in range(2 * n_in):
            add("replenish", i)
    elif role == "fund":
        from ..env.producer_turns import fund_slots

        k = min(len(env.system.funding_requests(_pid(env, agent))), fund_slots(sp))
        for i in range(max(0, k - 1)):
            add("fund_order", i)
    elif role == "acc":
        from ..domain.producing_agent import K_BID

        pid = _pid(env, agent)
        nb = len(env.system.producer_turn_lists(pid).bids)
        for j in range(min(nb, K_BID)):
            add("accept_bit", j)
        for i in range(max(0, len(_accept_items(env, pid)) - 1)):
            add("priority_swap", i)
    elif role == "order":
        for s in _routing(env, agent, om):
            add("routing", s["slot"])
    return out


def set_gate(a: np.ndarray, env: Any, gate: int, bit: int) -> np.ndarray:
    a2 = np.asarray(a, np.float32).copy()
    a2[env.spec_.num_inputs + gate] = B if bit else -B
    return a2


# --- playing branches ---


Override = Callable[[Any, str, np.ndarray], np.ndarray]


def play(env: Any, pols: Mapping[str, Callable], first: np.ndarray | None = None,
         overrides: Mapping[tuple[int, str], Override] | None = None,
         log: list[tuple[tuple[int, str], np.ndarray]] | None = None) -> None:
    """Play `env` from its current agent to the end: `first` replaces the policy's action at the first step,
    `overrides[(cycle, agent)]` transforms the policy's action at later steps."""
    first_step = True
    max_iter = env.horizon * len(env.possible_agents) * 3 + 100
    for agent in env.agent_iter(max_iter=max_iter):
        _, _, term, trunc, _ = env.last()
        if term or trunc:
            env.step(None)
            continue
        key = (int(env.current_cycle), agent)
        if first_step and first is not None:
            a = np.asarray(first, np.float32)
        else:
            a = np.asarray(pols[ROLE_KEY[env._role[agent][0]]](env, agent), np.float32)
            if overrides and key in overrides and not first_step:
                a = overrides[key](env, agent, a)
        first_step = False
        if log is not None:
            log.append((key, a.copy()))
        env.step(a)


def _resample_seed(fork_id: str, world: str, episode: int) -> np.random.Generator:
    from ..env.future_fork import continuation_seed

    return np.random.default_rng(continuation_seed(f"{world}|{episode}", _int_digest(fork_id), 0, experiment=TAG))


def _pattern_refusal(config: Any) -> str | None:
    from ..env.future_fork import REFUSED_PATTERNS

    p = config.demand_pattern
    if p is not None and p.kind in REFUSED_PATTERNS:
        return f"pattern:{p.kind}"
    return None


def second_future_refusal(env: Any) -> str | None:
    """Why `env/future_fork.py` cannot fork this world's future (moving hit, regime switch), or None."""
    return _pattern_refusal(env.config)


SCRIPTED = "scripted_demand"


def job_sf_exclusion(job: Mapping[str, Any]) -> str | None:
    """Why a world-episode gets no second-future forks, from its world configuration alone (no reset, no
    step): the fork rule refuses its pattern (D6), or it has no randomized consumer, so a resample changes
    nothing and both futures are identical (`scripted_demand`; supervisor ruling 2026-11-26: such pairs would
    agree in sign trivially). `audit_jobs` records it as `sf_excluded`."""
    if "sf_excluded" in job:
        return job["sf_excluded"]
    from ..eval.routing_audit import job_config

    cfg = job_config(dict(job))
    why = _pattern_refusal(cfg)
    if why is None and not any(c.is_randomized for c in cfg.consumers):
        why = SCRIPTED
    return why


@dataclass
class Ctx:
    """What a fork needs besides the live episode."""

    job: dict[str, Any]
    model: Any
    om: Any
    cfg: AuditConfig
    unit_scale: float
    y: float
    log_actions: bool = False


def _branch(env: Any, tr: Any, ctx: Ctx, first: np.ndarray, overrides: Mapping | None = None,
            resample: np.random.Generator | None = None, train_rng: np.random.Generator | None = None,
            log: list | None = None) -> tuple[dict[str, Any], float, float]:
    clone, tr2, secs_copy = fork_copy(env, tr)
    t0 = time.perf_counter()
    changed = None
    if resample is not None:
        from ..env.future_fork import resample_future_demand

        before = demand_tail(clone)
        resample_future_demand(clone, resample)
        changed = demand_tail(clone) != before
    pols = (training_policies(ctx.model, ctx.om, train_rng) if train_rng is not None
            else audit_policies(ctx.model, ctx.om))
    play(clone, pols, first=first, overrides=overrides, log=log)
    out = outcome(clone, tr2, ctx.unit_scale, ctx.y)
    if changed is not None:
        out["demand_resampled"] = changed
    return out, secs_copy, time.perf_counter() - t0


def demand_tail(env: Any) -> list[tuple[str, list[Any]]]:
    """Every scheduled consumer's unconsumed demand (the part `future_fork` redraws)."""
    return [(str(cid), [repr(x) for x in c._schedule[c._cycle:]])
            for cid, c in sorted(env.system.consumers.items(), key=lambda kv: str(kv[0])) if hasattr(c, "_schedule")]


def _gate_override(gate: int, target: int, stats: dict[str, int]) -> Override:
    from ..env.decode import decode_producing

    def fn(env: Any, agent: str, a: np.ndarray) -> np.ndarray:
        a2 = set_gate(a, env, gate, target)
        view = env.system.producing_agents[_pid(env, agent)].view()
        stats["effective"] += int(decode_producing(env.spec_, a2, view) != decode_producing(env.spec_, a, view))
        return a2

    return fn


def features(env: Any, agent: str, model: Any, info: Mapping[str, Any], cyc: int, item: int) -> dict[str, list]:
    """Probe inputs (D8, DIAGNOSTICS 12). local = the acting producer's embedding (its own view; zeros for the
    orderer) ⊕ the decision's descriptors ⊕ the orderer slot's features; global = local ⊕ mean / max pool of
    every producer's embedding at this step."""
    import torch

    from . import m6_gnn as g

    s = env.system
    embs = {}
    with torch.no_grad():
        for pid in sorted(s.producing_agents):
            f = g.producer_features(g._turn_view(env, pid), g.producer_context(env, pid), model.features)
            embs[pid] = model.embed(f).numpy().astype(np.float64).reshape(-1)
    role = env._role[agent][0]
    own = embs[_pid(env, agent)] if role != "order" else np.zeros(128)
    x = list(info.get("x", []))[:4]
    desc = [cyc / max(1, env.horizon), float(info["taken"]), float(item), *x, *[0.0] * (4 - len(x))]
    order = list(info.get("order", []))[:8]
    local = np.concatenate([own[:128], np.asarray(desc[:7], np.float64), np.asarray(order + [0.0] * (8 - len(order)))])
    allm = np.stack(list(embs.values()))
    glob = np.concatenate([local, allm.mean(0)[:128], allm.max(0)[:128]])
    return {"local": [float(v) for v in local], "global": [float(v) for v in glob]}


def run_fork(env: Any, tr: Any, spec: Mapping[str, Any], a: np.ndarray, ctx: Ctx) -> dict[str, Any]:
    """One planned fork at the live step (`a` = the deployed action there). Never advances `env`."""
    job, cfg = ctx.job, ctx.cfg
    agent, cyc, kind = spec["agent"], int(spec["cycle"]), spec["kind"]
    row: dict[str, Any] = {k: spec[k] for k in ("fork_id", "kind", "cls", "cycle", "agent", "item", "taken",
                                                "stratum", "pop", "nsamp", "move", "coord_type", "sf", "train")
                           if k in spec}
    row.update({"arm": job["arm"], "size": int(job["size"]), "world": job["world"], "episode": int(job["episode"]),
                "regime": job.get("regime", ""), "status": "ok", "timing": {}})
    if job.get("sf_excluded") == SCRIPTED:
        row["scripted_demand"] = True
    first: np.ndarray
    overrides: dict[tuple[int, str], Override] | None = None
    stats = {"effective": 0}
    if kind == "null":
        first = np.asarray(a, np.float32)
    elif kind in ("single", "coord_single"):
        alt, info = alternative(env, agent, spec["cls"], int(spec["item"]), a, ctx.om, cfg.replenish_delta)
        if alt is None:
            row.update({"status": "infeasible", "reason": "the decoded command equals the base's"})
            return row
        first = alt
        if kind == "single":
            row["features"] = features(env, agent, ctx.model, info, cyc, int(spec["item"]))
    elif kind == "coord":
        from ..env.decode import decode_producing

        ovs = spec["overrides"]
        c0, ag0, g0, t0 = ovs[0]
        first = set_gate(a, env, int(g0), int(t0))
        view = env.system.producing_agents[_pid(env, agent)].view()
        stats["effective"] += int(decode_producing(env.spec_, first, view) != decode_producing(env.spec_, a, view))
        overrides = {(int(c), str(ag)): _gate_override(int(g), int(t), stats) for c, ag, g, t in ovs[1:]}
    else:
        raise ValueError(f"unknown fork kind {kind}")
    log = [] if ctx.log_actions else None
    out, sc, sp_ = _branch(env, tr, ctx, first, overrides, log=log)
    row["out"] = out
    row["timing"] = {"copy": sc, "play": sp_}
    if log is not None:
        row["actions"] = [(k, v.tolist()) for k, v in log]
    if kind == "coord":
        row["effective"] = stats["effective"]
        if stats["effective"] < 1:
            row.update({"status": "infeasible", "reason": "no override changed a decoded command"})
            row.pop("out")
            return row
    if spec.get("sf"):
        why = second_future_refusal(env)
        if why is None:
            try:
                rs_a = _resample_seed(spec["fork_id"], job["world"], job["episode"])
                rs_b = _resample_seed(spec["fork_id"], job["world"], job["episode"])
                ov2 = ({k: _gate_override(int(o[2]), int(o[3]), {"effective": 0})
                        for k, o in zip(overrides, spec["overrides"][1:])} if overrides else None)
                oa, ca, pa = _branch(env, tr, ctx, np.asarray(a, np.float32), None, resample=rs_a)
                ob, cb, pb = _branch(env, tr, ctx, first, ov2, resample=rs_b)
                row["sf_out"] = {"a": oa, "b": ob}
                row["sf_changed_demand"] = bool(oa.get("demand_resampled"))
                row["timing"]["sf"] = ca + pa + cb + pb
                row["sf_status"] = "ok"
            except ValueError as exc:  # e.g. a drift fork before any order was placed
                row["sf_status"] = f"refused:{exc}"
        else:
            row["sf_status"] = f"refused:{why}"
    if spec.get("train"):
        draws = []
        t1 = time.perf_counter()
        for r in range(cfg.train_draws):
            seed = [cfg.sample_seed, 4501, _int_digest(spec["fork_id"]), r]
            oa, _, _ = _branch(env, tr, ctx, np.asarray(a, np.float32), None, train_rng=np.random.default_rng(seed))
            ob, _, _ = _branch(env, tr, ctx, first, None, train_rng=np.random.default_rng(seed))
            draws.append({"a": oa, "b": ob})
        row["train_out"] = draws
        row["timing"]["train"] = time.perf_counter() - t1
    return row


def finish_row(row: dict[str, Any], base: Mapping[str, Any]) -> dict[str, Any]:
    """Differences against the base (first future), the paired branches (second future, training draws)."""
    if row["status"] != "ok":
        return row
    cyc = int(row["cycle"])
    out = row.pop("out")
    row["d"] = delta(out, base, cyc)
    row["dead_fork"], row["dead_base"] = bool(out["dead"]), bool(base["dead"])
    sf = row.pop("sf_out", None)
    if sf is not None:
        row["d2"] = delta(sf["b"], sf["a"], cyc)
        row["dead_fork2"], row["dead_base2"] = bool(sf["b"]["dead"]), bool(sf["a"]["dead"])
    tr = row.pop("train_out", None)
    if tr is not None:
        row["train_d"] = [{k: v for k, v in delta(x["b"], x["a"], cyc).items() if k != "reward_trace"} for x in tr]
    return row


def run_episode_audit(job: Mapping[str, Any], model: Any, om: Any, specs: Sequence[Mapping[str, Any]],
                      cfg: AuditConfig, census: bool = False, log_actions: bool = False,
                      copy_probe: int = 0) -> dict[str, Any]:
    """Play the base episode once; take every planned fork at its step (never advancing the base); with
    `census`, record every decision of the episode. Returns the base outcome, the finished fork rows and the
    census."""
    job = dict(job)
    env, tr = make_env(job)
    reset(env, job)
    pols = audit_policies(model, om)
    ctx = Ctx(job, model, om, cfg, float(job["unit_scale"]), float(job["weights"]["y"]), log_actions)
    by_step: dict[tuple[int, str], list[Mapping[str, Any]]] = {}
    for s in specs:
        by_step.setdefault((int(s["cycle"]), str(s["agent"])), []).append(s)
    rows: list[dict[str, Any]] = []
    decisions: list[Decision] = []
    gates: dict[str, dict[int, list[int]]] = {}
    actions: list[tuple[tuple[int, str], list[float]]] = []
    copy_secs: list[float] = []
    steps = 0
    t0 = time.perf_counter()
    max_iter = env.horizon * len(env.possible_agents) * 3 + 100
    for agent in env.agent_iter(max_iter=max_iter):
        _, _, term, trunc, _ = env.last()
        if term or trunc:
            env.step(None)
            continue
        role = env._role[agent][0]
        a = np.asarray(pols[ROLE_KEY[role]](env, agent), np.float32)
        cyc = int(env.current_cycle)
        if census:
            ds = step_decisions(env, agent, a, om, cfg.replenish_delta)
            decisions += ds
            if role == "prod":
                gates.setdefault(agent, {})[cyc] = [d.taken + 2 * int(d.feasible) for d in ds
                                                    if d.cls in GATE_CLASSES]
        if log_actions:
            actions.append(((cyc, agent), a.tolist()))
        if copy_probe and steps == env.horizon * len(env.possible_agents) // 2 // 3:
            for _ in range(copy_probe):
                copy_secs.append(fork_copy(env, tr)[2])
        for s in by_step.get((cyc, agent), ()):
            rows.append(run_fork(env, tr, s, a, ctx))
        env.step(a)
        steps += 1
    secs = time.perf_counter() - t0
    base = outcome(env, tr, ctx.unit_scale, ctx.y)
    rows = [finish_row(r, base) for r in rows]
    doc: dict[str, Any] = {"base": base, "rows": rows, "seconds": secs}
    if census:
        s = env.system
        declarers: dict[str, list[str]] = {}
        for pid, p in sorted(s.producing_agents.items()):
            for prod in sorted(p.produces):
                declarers.setdefault(str(prod), []).append(f"prod_{pid}")
        doc["census"] = {"decisions": [[d.cycle, d.agent, d.cls, d.item, d.taken, int(d.feasible)]
                                       for d in decisions],
                         "gates": gates, "declarers": {k: v for k, v in declarers.items() if len(v) >= 2},
                         "horizon": int(env.horizon), "producers": len(s.producing_agents)}
    if log_actions:
        doc["actions"] = actions
    if copy_probe:
        doc["copy_seconds"] = copy_secs
    return doc


# --- sampling (deterministic, stratified) ---


def _tercile(cycle: int, horizon: int) -> int:
    return min(2, cycle * 3 // max(1, horizon))


def stratified_sample(decs: Sequence[Sequence[Any]], quota: int, horizon: int, rng: np.random.Generator
                      ) -> list[tuple[list[Any], int, int, str]]:
    """`quota` feasible decisions of one class: equal allocation over the non-empty (taken, cycle tercile)
    strata (leftovers to strata with room, in stratum order), uniform over agents inside a stratum (an agent
    first, then one of its decisions), without replacement. Returns (decision, stratum size N, stratum draws n,
    stratum) — the Hájek weight is N / n."""
    strata: dict[str, list[list[Any]]] = {}
    for d in decs:
        strata.setdefault(f"t{int(d[4])}c{_tercile(int(d[0]), horizon)}", []).append(list(d))
    keys = sorted(strata)
    alloc = dict.fromkeys(keys, 0)
    left = min(quota, sum(len(v) for v in strata.values()))
    while left > 0:
        room = [k for k in keys if alloc[k] < len(strata[k])]
        share = max(1, left // len(room))
        for k in room:
            take = min(share, len(strata[k]) - alloc[k], left)
            alloc[k] += take
            left -= take
            if left == 0:
                break
    out = []
    for k in keys:
        by_agent: dict[str, list[list[Any]]] = {}
        for d in sorted(strata[k], key=lambda d: (d[1], d[0], d[3])):
            by_agent.setdefault(d[1], []).append(d)
        picked = 0
        while picked < alloc[k]:
            agents = sorted(a for a, v in by_agent.items() if v)
            ag = agents[int(rng.integers(len(agents)))]
            pool = by_agent[ag]
            out.append((pool.pop(int(rng.integers(len(pool)))), len(strata[k]), alloc[k], k))
            picked += 1
    return out


def _fork_id(arm: str, world: str, episode: int, kind: str, cycle: int, agent: str, cls: str, item: Any) -> str:
    return f"{arm}|{world}|{episode}|{kind}|{cycle}|{agent}|{cls}|{item}"


def plan_episode(job: Mapping[str, Any], census: Mapping[str, Any], quotas: Mapping[str, int], n_null: int,
                 n_coord: int, cfg: AuditConfig) -> list[dict[str, Any]]:
    """The episode's forks: stratified singles per class, null forks (uniform over feasible decisions),
    coordinated moves with their matching single flips. Deterministic from the pinned seed and the job."""
    arm, world, ep = job["arm"], str(job["world"]), int(job["episode"])
    h = int(census["horizon"])
    rng = np.random.default_rng([cfg.sample_seed, _int_digest(arm, world, ep)])
    feas = [d for d in census["decisions"] if int(d[5])]
    specs: list[dict[str, Any]] = []
    for cls in CLASSES:
        q = int(quotas.get(cls, 0))
        if q <= 0:
            continue
        for d, n_pop, n_s, st in stratified_sample([d for d in feas if d[2] == cls], q, h, rng):
            specs.append({"fork_id": _fork_id(arm, world, ep, "single", d[0], d[1], cls, d[3]), "kind": "single",
                          "cls": cls, "cycle": int(d[0]), "agent": d[1], "item": int(d[3]), "taken": int(d[4]),
                          "stratum": st, "pop": n_pop, "nsamp": n_s, "sf": False, "train": False})
    for i in rng.choice(len(feas), size=min(n_null, len(feas)), replace=False) if feas else []:
        d = feas[int(i)]
        specs.append({"fork_id": _fork_id(arm, world, ep, "null", d[0], d[1], "", ""), "kind": "null", "cls": "",
                      "cycle": int(d[0]), "agent": d[1], "item": -1, "taken": 0, "sf": False, "train": False})
    specs += plan_coordinated(job, census, n_coord, cfg, rng)
    # one fork per id (two null forks drawn at the same step, or a move's single drawn twice, collapse)
    seen: dict[str, dict[str, Any]] = {}
    for s in specs:
        seen.setdefault(s["fork_id"], s)
    return list(seen.values())


def plan_coordinated(job: Mapping[str, Any], census: Mapping[str, Any], n: int, cfg: AuditConfig,
                     rng: np.random.Generator) -> list[dict[str, Any]]:
    """D5's coordinated moves: (a) `hold` = one gate of one producer flipped for `coord_hold_cycles`
    consecutive cycles; (b) `product` = one gate flipped in one cycle on every producer declaring one product.
    Each flip sets the gate to the opposite of the base episode's bit at that step, so a move is exactly the
    union of its matching single flips, which are planned with it (`coord_single`)."""
    arm, world, ep = job["arm"], str(job["world"]), int(job["episode"])
    h = int(census["horizon"])
    gates = {ag: {int(c): v for c, v in cyc.items()} for ag, cyc in census["gates"].items()}
    agents = sorted(gates)
    out: list[dict[str, Any]] = []
    n_hold, n_prod = (n + 1) // 2, n // 2
    hc = cfg.coord_hold_cycles

    def move(mtype: str, steps: list[tuple[int, str]], gate: int, tag: str) -> list[dict[str, Any]] | None:
        ovs = []
        for c, ag in steps:
            v = gates.get(ag, {}).get(c)
            if v is None:
                continue
            bit, feasible = v[gate] % 2, v[gate] // 2
            if feasible:
                ovs.append([c, ag, gate, 1 - bit])
        if len(ovs) < cfg.coord_min_effective:
            return None
        mid = f"{arm}|{world}|{ep}|{mtype}|{tag}|{GATE_CLASSES[gate]}"
        first = ovs[0]
        specs = [{"fork_id": _fork_id(arm, world, ep, "coord", first[0], first[1], GATE_CLASSES[gate], mid),
                  "kind": "coord", "cls": GATE_CLASSES[gate], "cycle": first[0], "agent": first[1], "item": gate,
                  "taken": 1 - first[3], "move": mid, "coord_type": mtype, "overrides": ovs, "sf": False,
                  "train": False}]
        for c, ag, g_, t in ovs:
            specs.append({"fork_id": _fork_id(arm, world, ep, "coord_single", c, ag, GATE_CLASSES[g_], mid),
                          "kind": "coord_single", "cls": GATE_CLASSES[g_], "cycle": c, "agent": ag, "item": 0,
                          "taken": 1 - t, "move": mid, "coord_type": mtype, "sf": False, "train": False})
        return specs

    tries = 0
    made = 0
    while made < n_hold and agents and tries < 50 * max(1, n_hold):
        tries += 1
        ag = agents[int(rng.integers(len(agents)))]
        gate = int(rng.integers(3))
        t = int(rng.integers(max(1, h - hc + 1)))
        m = move("hold", [(t + j, ag) for j in range(hc) if t + j < h], gate, f"{ag}@{t}")
        if m and not any(x["fork_id"] == m[0]["fork_id"] for x in out):
            out += m
            made += 1
    prods = sorted(census["declarers"])
    tries = made = 0
    while made < n_prod and prods and tries < 50 * max(1, n_prod):
        tries += 1
        pr = prods[int(rng.integers(len(prods)))]
        gate = int(rng.integers(3))
        t = int(rng.integers(h))
        m = move("product", [(t, ag) for ag in census["declarers"][pr]], gate, f"{pr}@{t}")
        if m and not any(x["fork_id"] == m[0]["fork_id"] for x in out):
            out += m
            made += 1
    return out


def _rank(fork_id: str, seed: int, tag: str) -> int:
    return _int_digest(seed, tag, fork_id)


def _we(fork_id: str) -> str:
    """`world|episode` of a fork id (`arm|world|episode|...`)."""
    return "|".join(fork_id.split("|")[1:3])


def select_subsamples(specs: list[dict[str, Any]], cfg: AuditConfig, sf_excluded: set[str] | frozenset = frozenset()
                      ) -> None:
    """In place: the second-future subsample and the training-policy subsample (share of all singles), by a
    seeded hash rank. Second future: share × each sf class's singles (and the coordinated moves) over the whole
    arm, drawn only from world-episodes whose future can be forked: the fork rule accepts the pattern (D6:
    refused worlds are left out and counted) and a resample changes demand (scripted-only world-episodes are
    left out, supervisor ruling 2026-11-26). The registered counts (sizing.md: 634 / 422 / 288) hold while
    ≥ that many forkable singles exist."""
    def pick(pool: list[dict[str, Any]], share: float, tag: str, flag: str, eligible: Callable[[dict], bool]
             ) -> None:
        n = int(round(share * len(pool)))
        cand = [s for s in pool if eligible(s)]
        for s in sorted(cand, key=lambda s: _rank(s["fork_id"], cfg.sample_seed, tag))[:n]:
            s[flag] = True

    def ok(s: dict) -> bool:
        return _we(s["fork_id"]) not in sf_excluded

    singles = [s for s in specs if s["kind"] == "single"]
    for cls in cfg.sf_classes:
        pick([s for s in singles if s["cls"] == cls], cfg.sf_share, "sf", "sf", ok)
    pick([s for s in specs if s["kind"] == "coord"], cfg.coord_sf_share, "sf-coord", "sf", ok)
    pick(singles, cfg.train_share, "train", "train", lambda s: True)


def fork_cost(spec: Mapping[str, Any], horizon: int, train_draws: int) -> float:
    rest = max(1, horizon - int(spec["cycle"]))
    return rest * (1 + 2 * bool(spec.get("sf")) + 2 * train_draws * bool(spec.get("train")))


def assign_segments(specs: Sequence[dict[str, Any]], n_seg: int, horizon: int, train_draws: int) -> list[list[dict]]:
    """Longest-processing-time assignment of an episode's forks to `n_seg` segments (each replays the base)."""
    segs: list[list[dict[str, Any]]] = [[] for _ in range(max(1, n_seg))]
    load = [0.0] * len(segs)
    for s in sorted(specs, key=lambda s: (-fork_cost(s, horizon, train_draws), s["fork_id"])):
        k = int(np.argmin(load))
        segs[k].append(s)
        load[k] += fork_cost(s, horizon, train_draws)
    return [sorted(s, key=lambda x: x["fork_id"]) for s in segs if s]


# --- jobs ---


def job_key(job: Mapping[str, Any]) -> str:
    return f"{job['arm']}|{job['world']}|{job['episode']}"


def _safe(key: str) -> str:
    return key.replace("|", "__").replace("/", "_")


def audit_jobs(training_dir: str, atlas: Mapping[str, Any], exp0110: str, cfg: AuditConfig,
               horizon: int | None = None) -> list[dict[str, Any]]:
    """main = F40 + v15 at 12 on EXP-0130's world-episodes; control = EXP-0100's start on every other one;
    p42 = F40 + v15 on train-split 42-producer world-episodes (D7). Training reward = EXP-0130's (full λ)."""
    from . import m6_imitation as im
    from . import m6_stage0 as s0

    cal = json.loads((Path(exp0110) / "calibration.json").read_text())
    _ts, j12, j42 = s0.world_episodes(training_dir, atlas)
    seeds = s0.stage0_seeds(j12, j42)
    s12 = [x for x in seeds if x["size"] == 12]
    s42 = [x for x in seeds if x["size"] == 42]
    if cfg.worlds_12:
        want = [(str(w), int(e)) for w, e in cfg.worlds_12]
        by = {(x["world"], int(x["episode"])): x for x in j12}
        missing = [w for w in want if w not in by]
        if missing:
            raise ValueError(f"world-episodes not in the training set: {missing}")
        s12 = [by[w] for w in want]
    else:
        s12 = s12[:cfg.seeds_12]
    if cfg.worlds_42:
        want = [(str(w), int(e)) for w, e in cfg.worlds_42]
        by = {(x["world"], int(x["episode"])): x for x in j42}
        s42 = [by[w] for w in want]
    else:
        s42 = s42[:cfg.p42_episodes]
    jobs = []

    def mk(x: Mapping[str, Any], arm: str) -> dict[str, Any]:
        size = int(x["size"])
        h = int(horizon or x["horizon"])
        c = cal["per_size"][str(size)]
        bar = cal["bar"].get(f"{x['world']}|{x['episode']}")
        job = {**x, "arm": arm, "size": size, "horizon": h, "replicate": cfg.base_replicate,
               "weights": {"lam": c["lambda"], "mu": c["mu"], "x": cal["x"], "y": cal["y"], "nu": float(h)},
               "unit_scale": h / bar if bar else 1.0, "unit_scale_from_bar": bar is not None}
        job["sf_excluded"] = job_sf_exclusion({k: v for k, v in job.items() if k != "sf_excluded"})
        return job

    jobs += [mk(x, "main") for x in s12]
    jobs += [mk(x, "control") for x in s12[::2][:cfg.control_seeds]]
    jobs += [mk(x, "p42") for x in s42]
    _ = im  # the training split is m6_imitation._training's (s0.world_episodes)
    return jobs


def arm_quotas(arm: str, cfg: AuditConfig) -> tuple[dict[str, int], int, int]:
    if arm == "main":
        return dict(cfg.quotas), cfg.null_per_episode, cfg.coord_per_episode
    if arm == "control":
        return dict(cfg.control_quotas), cfg.null_per_episode_other, 0
    return dict(cfg.p42_quotas), cfg.null_per_episode_other, 0


def plan_run(jobs: Sequence[Mapping[str, Any]], censuses: Mapping[str, Mapping[str, Any]], cfg: AuditConfig
             ) -> dict[str, list[dict[str, Any]]]:
    plan: dict[str, list[dict[str, Any]]] = {}
    for j in jobs:
        q, nn, nc = arm_quotas(j["arm"], cfg)
        plan[job_key(j)] = plan_episode(j, censuses[job_key(j)], q, nn, nc, cfg)
    main_jobs = [j for j in jobs if j["arm"] == "main"]
    excluded = {f"{j['world']}|{int(j['episode'])}" for j in main_jobs if job_sf_exclusion(j)}
    if cfg.sf_excluded_12 is not None:  # the registered pre-flight list (v23) must agree with the configs
        reg = {f"{w}|{int(e)}" for w, e in cfg.sf_excluded_12}
        here = {f"{j['world']}|{int(j['episode'])}" for j in main_jobs}
        if excluded != reg & here:
            raise ValueError(f"second-future exclusions {sorted(excluded)} differ from the registered "
                             f"{sorted(reg & here)}")
    main = [s for j in main_jobs for s in plan[job_key(j)]]
    select_subsamples(main, cfg, excluded)
    return plan


# --- refusals ---


def prereg_problems(path: Path | None = None, pinned: str | None = None) -> list[str]:
    """A real run needs the pinned v23 (task 6.6): file present, SHA-256 equal to the pin, format v23."""
    from ..eval.provenance import sha256_file

    path = PREREG_V23_PATH if path is None else Path(path)
    pinned = PREREG_V23_SHA256 if pinned is None else pinned
    if pinned is None:
        return ["no pinned m6_prereg_v23.json (task 6.6)"]
    if not path.exists() or sha256_file(str(path)) != pinned:
        return [f"{path.name} does not match its pinned SHA-256"]
    doc = json.loads(path.read_text())
    if doc.get("format") != PREREG_FORMAT:
        return [f"{path.name} is not a {PREREG_FORMAT} document"]
    if "config" not in doc:
        return [f"{path.name} has no registered audit config"]
    if path == _PREREG_V23_REGISTRY and doc != json.loads(json.dumps(registered_prereg_v23())):
        return ["the v23 pre-registration differs from the code"]
    return []


def split_problems(jobs: Sequence[Mapping[str, Any]], train_12: set[tuple[str, int]],
                   views: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Train-split world-episodes only (spec "Audit worlds are training worlds"): a 12-producer one must be
    in the training set's train list, a 42-producer world in the atlas's train split."""
    out = []
    for j in jobs:
        w, e = str(j["world"]), int(j["episode"])
        if int(j["size"]) == 12:
            if (w, e) not in train_12:
                out.append(f"{w}|{e} is not a train-split world-episode")
        elif (views.get(w) or {}).get("split") != "train":
            out.append(f"{w} is not a train-split world (split {(views.get(w) or {}).get('split')})")
    return out


def real_run_problems(*, prereg: list[str], turn_models: str, start_models: str, source_commit: str,
                      jobs: Sequence[Mapping[str, Any]], train_12: set[tuple[str, int]],
                      views: Mapping[str, Mapping[str, Any]], atlas_hash: str | None) -> list[str]:
    from ..eval.provenance import sha256_file
    from . import m6_imitation as im

    p = list(prereg)
    if sha256_file(turn_models) != TURN_MODELS_SHA256:
        p.append("--turn-models is not EXP-0126's models.pt")
    if sha256_file(start_models) != START_MODELS_SHA256:
        p.append("--start-models is not EXP-0110's start_models.pt")
    if not (len(source_commit) == 40 and all(c in "0123456789abcdef" for c in source_commit)):
        p.append("--source-commit is not a 40-hex commit")
    if atlas_hash != im.REGISTERED_ATLAS_HASH:
        p.append("not the registered atlas v2")
    p += split_problems(jobs, train_12, views)
    return p


# --- per-segment saves, resume, the pool ---


def _write_atomic(path: Path, doc: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, default=float) + "\n")
    os.replace(tmp, path)


_MODELS: dict[tuple[str, str], tuple[Any, Any]] = {}


def _models(paths: Sequence[str]) -> tuple[Any, Any]:
    from . import m6_onpolicy as op

    key = (str(paths[0]), str(paths[1]))
    if key not in _MODELS:
        _MODELS[key] = op.load_start(*key)
    return _MODELS[key]


def census_task(task: Mapping[str, Any]) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    model, om = _models(task["models"])
    cfg = AuditConfig.from_dict(task["cfg"])
    doc = run_episode_audit(task["job"], model, om, [], cfg, census=True, copy_probe=int(task.get("copy_probe", 0)))
    doc["job"] = task["job"]
    _write_atomic(Path(task["path"]), doc)
    return {"path": task["path"], "seconds": doc["seconds"]}


def segment_task(task: Mapping[str, Any]) -> dict[str, Any]:
    import torch

    torch.set_num_threads(1)
    model, om = _models(task["models"])
    cfg = AuditConfig.from_dict(task["cfg"])
    t0 = time.perf_counter()
    doc = run_episode_audit(task["job"], model, om, task["specs"], cfg)
    doc.update({"job": job_key(task["job"]), "segment": task["segment"], "wall": time.perf_counter() - t0,
                "planned": [s["fork_id"] for s in task["specs"]]})
    _write_atomic(Path(task["path"]), doc)
    return {"path": task["path"], "seconds": doc["wall"]}


def _pool(fn: Callable[[Mapping[str, Any]], dict], tasks: Sequence[Mapping[str, Any]], workers: int) -> list[dict]:
    if workers <= 1 or len(tasks) <= 1:
        return [fn(t) for t in tasks]
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    from .producer_es import _init_worker

    out = []
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_init_worker) as ex:
        for fut in as_completed([ex.submit(fn, t) for t in tasks]):
            out.append(fut.result())
            print(f"[fork_audit] done {out[-1]}", flush=True)
    return out


def model_paths(arm: str, turn_models: str, start_models: str) -> list[str]:
    """F40 + v15 = (EXP-0126 models.pt, EXP-0110 start_models.pt); the control = EXP-0110's start for both
    (EXP-0129's variant)."""
    return [start_models, start_models] if arm == "control" else [turn_models, start_models]


def run_audit(jobs: Sequence[dict[str, Any]], cfg: AuditConfig, out: Path, turn_models: str, start_models: str,
              workers: int) -> dict[str, Any]:
    """Census → plan → segments, each phase resuming from the files already written."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "census").mkdir(exist_ok=True)
    (out / "segments").mkdir(exist_ok=True)
    ctasks = [{"job": j, "models": model_paths(j["arm"], turn_models, start_models), "cfg": asdict(cfg),
               "path": str(out / "census" / f"{_safe(job_key(j))}.json")} for j in jobs]
    _pool(census_task, [t for t in ctasks if not Path(t["path"]).exists()], workers)
    censuses = {job_key(j): json.loads(Path(t["path"]).read_text())["census"] for j, t in zip(jobs, ctasks)}
    plan = plan_run(jobs, censuses, cfg)
    pdoc = {"config_sha256": config_hash(cfg), "plan": plan}
    ppath = out / "plan.json"
    if ppath.exists():
        old = json.loads(ppath.read_text())
        if old != json.loads(json.dumps(pdoc, default=float)):
            raise ValueError("plan.json differs from the plan this run would draw: refusing to resume")
    else:
        _write_atomic(ppath, pdoc)
    stasks = []
    for j in jobs:
        h = int(censuses[job_key(j)]["horizon"])
        for k, seg in enumerate(assign_segments(plan[job_key(j)], cfg.segments, h, cfg.train_draws)):
            stasks.append({"job": j, "models": model_paths(j["arm"], turn_models, start_models), "cfg": asdict(cfg),
                           "specs": seg, "segment": k,
                           "path": str(out / "segments" / f"{_safe(job_key(j))}__s{k}.json")})
    todo = [t for t in stasks if not Path(t["path"]).exists()]
    todo.sort(key=lambda t: -sum(fork_cost(s, int(censuses[job_key(t["job"])]["horizon"]), cfg.train_draws)
                                 for s in t["specs"]))
    _pool(segment_task, todo, workers)
    return {"plan": plan, "segments": [t["path"] for t in stasks], "census": [t["path"] for t in ctasks]}


def collect(out: Path) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    """(finished rows, per-job census summary, validity problems) from the run directory: a missing segment or
    row, a base that differs from its census base, or a null fork that is not exact makes the run invalid."""
    pdoc = json.loads((out / "plan.json").read_text())
    plan = pdoc["plan"]
    problems: list[str] = []
    summary: dict[str, Any] = {}
    cbase: dict[str, Any] = {}
    for p in sorted((out / "census").glob("*.json")):
        d = json.loads(p.read_text())
        k = job_key(d["job"])
        cbase[k] = base_signature(d["base"])
        cnt: dict[str, int] = {}
        inf: dict[str, int] = {}
        strata: dict[str, dict[str, int]] = {}
        h = int(d["census"]["horizon"])
        for c, _ag, cls, _i, taken, feas in d["census"]["decisions"]:
            if feas:
                cnt[cls] = cnt.get(cls, 0) + 1
                st = f"t{int(taken)}c{_tercile(int(c), h)}"
                strata.setdefault(cls, {})[st] = strata.setdefault(cls, {}).get(st, 0) + 1
            else:
                inf[cls] = inf.get(cls, 0) + 1
        summary[k] = {"arm": d["job"]["arm"], "size": int(d["job"]["size"]), "world": d["job"]["world"],
                      "episode": int(d["job"]["episode"]), "regime": d["job"].get("regime", ""),
                      "sf_excluded": d["job"].get("sf_excluded"),
                      "decisions": cnt, "infeasible": inf, "strata": strata, "horizon": h,
                      "producers": int(d["census"]["producers"]), "products_multi": len(d["census"]["declarers"]),
                      "base": {k2: d["base"][k2] for k2 in ("units", "reward", "dead", "r_end")}}
    rows: list[dict[str, Any]] = []
    got: set[str] = set()
    for p in sorted((out / "segments").glob("*.json")):
        d = json.loads(p.read_text())
        if base_signature(d["base"]) != cbase.get(d["job"]):
            problems.append(f"{p.name}: the base episode differs from its census run")
        for r in d["rows"]:
            rows.append(r)
            got.add(r["fork_id"])
    want = {s["fork_id"] for v in plan.values() for s in v}
    missing = sorted(want - got)
    if missing:
        problems.append(f"{len(missing)} planned forks have no row (first: {missing[0]})")
    missing_jobs = sorted(set(plan) - set(summary))
    if missing_jobs:
        problems.append(f"census missing for {missing_jobs}")
    bad_null = [r["fork_id"] for r in rows if r["kind"] == "null"
                and (r["status"] != "ok" or r["d"]["units"] != 0.0 or r["d"]["reward"] != 0.0)]
    if bad_null:
        problems.append(f"{len(bad_null)} null forks are not exact (first: {bad_null[0]})")
    rows.sort(key=lambda r: r["fork_id"])
    return rows, summary, problems


# --- analysis (D8 readings, D9 reported statistics) ---


def _wmean(x: np.ndarray, w: np.ndarray) -> float:
    return float((w * x).sum() / w.sum()) if len(x) and w.sum() > 0 else 0.0


def _wse(x: np.ndarray, w: np.ndarray) -> float:
    """SE of the Hájek mean Σ w x / Σ w (linearised)."""
    if len(x) < 2 or w.sum() <= 0:
        return math.inf
    m = _wmean(x, w)
    return float(math.sqrt((w ** 2 * (x - m) ** 2).sum()) / w.sum())


def _wse_clustered(x: np.ndarray, w: np.ndarray, clusters: np.ndarray) -> float:
    """SE of the Hájek mean clustered by world-episode (supervisor ruling 4, v23): the linearised residuals
    w (x − m) are summed per cluster, Var = G / (G − 1) · Σ_g Z_g² / (Σ w)². Forks of one world-episode share
    its trajectory and the probe is leave-one-world-out, so a per-fork SE overstates the evidence."""
    if len(x) < 2 or w.sum() <= 0:
        return math.inf
    groups = sorted(set(clusters.tolist()))
    g = len(groups)
    if g < 2:
        return math.inf
    m = _wmean(x, w)
    z = w * (x - m)
    tot = np.array([z[clusters == k].sum() for k in groups])
    return float(math.sqrt(g / (g - 1) * (tot ** 2).sum()) / w.sum())


def _weight(r: Mapping[str, Any]) -> float:
    return float(r.get("pop", 1)) / max(1.0, float(r.get("nsamp", 1)))


def _flagged(r: Mapping[str, Any]) -> bool:
    """A fork either of whose branches ends in system death, in either future (D5: reported with and without;
    the deciding reading is without, so no class is carried by catastrophes caused or avoided)."""
    return any(bool(r.get(k)) for k in ("dead_fork", "dead_base", "dead_fork2", "dead_base2"))


def class_d(summary: Mapping[str, Any], arm: str, size: int) -> dict[str, float]:
    """Feasible decisions per episode, per class (the census mean)."""
    eps = [s for s in summary.values() if s["arm"] == arm and s["size"] == size]
    return {c: fmean(s["decisions"].get(c, 0) for s in eps) if eps else 0.0 for c in CLASSES}


def headroom(rows: Sequence[Mapping[str, Any]], d_per_ep: Mapping[str, float], classes: Sequence[str],
             future: str = "second") -> float:
    """H1 (`second`): Σ over classes of [Hájek mean over second-future forks of Δ2 · 1[Δ1 > 0]] × the class's
    decisions per episode. `clairvoyant`: the same quantity on the realised future alone (Δ1 · 1[Δ1 > 0]),
    reported only, never in a reading."""
    total = 0.0
    for c in classes:
        rs = [r for r in rows if r["cls"] == c and "d2" in r] if future == "second" else \
             [r for r in rows if r["cls"] == c]
        if not rs:
            continue
        w = np.array([_weight(r) for r in rs])
        d1 = np.array([r["d"]["units"] for r in rs])
        x = np.array([r["d2"]["units"] for r in rs]) * (d1 > 0) if future == "second" else d1 * (d1 > 0)
        total += _wmean(x, w) * d_per_ep.get(c, 0.0)
    return float(total)


def sign_agreement(rows: Sequence[Mapping[str, Any]], nonzero: float) -> tuple[float | None, int]:
    rs = [r for r in rows if "d2" in r and abs(r["d"]["units"]) >= nonzero and abs(r["d2"]["units"]) >= nonzero]
    if not rs:
        return None, 0
    w = np.array([_weight(r) for r in rs])
    same = np.array([float(np.sign(r["d"]["units"]) == np.sign(r["d2"]["units"])) for r in rs])
    return _wmean(same, w), len(rs)


def _standardise(xtr: np.ndarray, xte: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu, sd = xtr.mean(0), xtr.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return (xtr - mu) / sd, (xte - mu) / sd


def _ridge_fit_predict(xtr: np.ndarray, ytr: np.ndarray, xte: np.ndarray, alphas: Sequence[float]) -> np.ndarray:
    """Predictions for every alpha (columns), standardised inputs, intercept = the training mean (kernel form:
    one eigendecomposition of the n × n Gram matrix serves every alpha)."""
    a, b = _standardise(xtr, xte)
    ym = ytr.mean()
    lam, u = np.linalg.eigh(a @ a.T)
    lam = np.clip(lam, 0.0, None)
    uty = u.T @ (ytr - ym)
    bu = (b @ a.T) @ u
    return np.stack([bu @ (uty / (lam + al)) + ym for al in alphas], 1)


def _knn_predict(xtr: np.ndarray, ytr: np.ndarray, xte: np.ndarray, ks: Sequence[int]) -> np.ndarray:
    a, b = _standardise(xtr, xte)
    d = (b ** 2).sum(1)[:, None] + (a ** 2).sum(1)[None, :] - 2.0 * (b @ a.T)
    idx = np.argsort(d, 1, kind="stable")
    return np.stack([ytr[idx[:, :min(k, len(ytr))]].mean(1) for k in ks], 1)


def _inner_choice(x: np.ndarray, y: np.ndarray, groups: np.ndarray, model: str, grid: Sequence[Any]) -> int:
    """The grid index with the smallest grouped CV squared error inside the training worlds (≤ 5 folds)."""
    ug = sorted(set(groups.tolist()))
    if len(ug) < 2:
        return 0
    folds = [ug[i::min(5, len(ug))] for i in range(min(5, len(ug)))]
    sse = np.zeros(len(grid))
    for f in folds:
        te = np.isin(groups, f)
        if te.all() or not te.any():
            continue
        fn = _ridge_fit_predict if model == "ridge" else _knn_predict
        p = fn(x[~te], y[~te], x[te], grid)
        sse += ((p - y[te][:, None]) ** 2).sum(0)
    return int(np.argmin(sse))


def probe(x: np.ndarray, y: np.ndarray, groups: np.ndarray, model: str, cfg: AuditConfig) -> np.ndarray:
    """Leave-one-world-out predictions of Δ1 (ridge or kNN; hyper-parameters by grouped CV on the training
    worlds of each fold)."""
    grid = cfg.ridge_alphas if model == "ridge" else cfg.knn_ks
    pred = np.zeros(len(y))
    for gname in sorted(set(groups.tolist())):
        te = groups == gname
        if te.all():
            continue
        k = _inner_choice(x[~te], y[~te], groups[~te], model, grid)
        fn = _ridge_fit_predict if model == "ridge" else _knn_predict
        pred[te] = fn(x[~te], y[~te], x[te], [grid[k]])[:, 0]
    return pred


def probe_result(rows: Sequence[Mapping[str, Any]], feats: Mapping[str, Mapping[str, list]], scope: str,
                 model: str, d_per_ep: Mapping[str, float], h1: float, cfg: AuditConfig) -> dict[str, Any]:
    """D8's probe: the rule "change when the predicted Δ is positive", scored on the held-out world's realised
    Δ1. Passes if its Hájek mean realised Δ > probe_se × SE and its per-episode gain ≥ probe_share × H1. SE =
    clustered by world-episode (supervisor ruling 4, v23); the per-fork SE is reported beside it."""
    rs = [r for r in rows if r["fork_id"] in feats]
    nz = sum(abs(r["d"]["units"]) >= cfg.nonzero for r in rs)
    worlds = sorted({r["world"] for r in rs})
    if nz < cfg.probe_min_nonzero or len(worlds) < 2:
        return {"testable": False, "passes": False, "n": len(rs), "nonzero": nz, "worlds": len(worlds)}
    classes = sorted({r["cls"] for r in rs})
    onehot = [[float(r["cls"] == c) for c in classes] for r in rs]
    x = np.array([feats[r["fork_id"]][scope] + oh for r, oh in zip(rs, onehot)], np.float64)
    y = np.array([r["d"]["units"] for r in rs], np.float64)
    grp = np.array([r["world"] for r in rs])
    w = np.array([_weight(r) for r in rs])
    pred = probe(x, y, grp, model, cfg)
    real = y * (pred > 0)
    clus = np.array([f"{r['world']}|{r['episode']}" for r in rs])
    mean, se, se_fork = _wmean(real, w), _wse_clustered(real, w, clus), _wse(real, w)
    gain = sum(_wmean(real[np.array([r["cls"] == c for r in rs])], w[np.array([r["cls"] == c for r in rs])])
               * d_per_ep.get(c, 0.0) for c in classes)
    passes = bool(mean > cfg.probe_se * se and gain >= cfg.probe_share * h1)
    return {"testable": True, "passes": passes, "n": len(rs), "nonzero": nz, "worlds": len(worlds),
            "mean_realised": mean, "se": se, "se_kind": "clustered by world-episode", "se_per_fork": se_fork,
            "clusters": len(set(clus.tolist())), "gain_per_episode": gain,
            "changed_share": float((pred > 0).mean())}


def reading_rule(h1: float, sa: float | None, local_pass: bool, global_pass: bool, testable: bool,
                 cfg: AuditConfig) -> str:
    """D8's table, first match. A probe that cannot be fitted (too few non-zero forks) never reads as failing:
    `exhausted` and the probe clause of `unstable` need testable probes."""
    any_pass = local_pass or global_pass
    if h1 <= cfg.f_ref / 2 and testable and not any_pass:
        return "exhausted"
    if h1 > cfg.f_ref and sa is not None and sa >= cfg.sign_agreement and local_pass:
        return "hidden_headroom"
    if h1 > cfg.f_ref and sa is not None and sa >= cfg.sign_agreement and global_pass and not local_pass:
        return "global_only"
    if h1 > cfg.f_ref and ((sa is not None and sa < cfg.sign_agreement) or (testable and not any_pass)):
        return "unstable"
    return "inconclusive"


def group_reading(rows: Sequence[Mapping[str, Any]], feats: Mapping[str, Mapping[str, list]],
                  d_per_ep: Mapping[str, float], classes: Sequence[str], cfg: AuditConfig) -> dict[str, Any]:
    """H1, sign agreement and the probes on forks of world-episodes with stochastic demand only: a
    `scripted_demand` fork's two futures are identical (supervisor ruling 2026-11-26); it is reported only."""
    rs = [r for r in rows if r["cls"] in classes and not r.get("scripted_demand")]
    h1 = headroom(rs, d_per_ep, classes)
    sa, n_sa = sign_agreement(rs, cfg.nonzero)
    probes = {f"{scope}_{m}": probe_result(rs, feats, scope, m, d_per_ep, h1, cfg)
              for scope in ("local", "global") for m in ("ridge", "knn")}
    local_pass = probes["local_ridge"]["passes"] or probes["local_knn"]["passes"]
    global_pass = probes["global_ridge"]["passes"] or probes["global_knn"]["passes"]
    testable = all(p["testable"] for p in probes.values())
    return {"reading": reading_rule(h1, sa, local_pass, global_pass, testable, cfg), "H1": h1,
            "sign_agreement": sa, "sign_n": n_sa, "probes": probes, "local_pass": local_pass,
            "global_pass": global_pass, "probes_testable": testable, "forks": len(rs),
            "scripted_demand_forks": sum(1 for r in rows if r["cls"] in classes and r.get("scripted_demand")),
            "second_future_forks": sum("d2" in r for r in rs)}


HEADROOM_READINGS = ("hidden_headroom", "global_only", "unstable")


def calm_check(clean: Sequence[Mapping[str, Any]], d_per_ep: Mapping[str, float], classes: Sequence[str],
               cfg: AuditConfig) -> dict[str, Any]:
    """Review ruling 6 (2026-11-26): the calm subset's H1 on its qualifying forks (second-future forks of
    calm, non-scripted world-episodes without a death flag) and how many of them are non-zero (|Δ1| ≥
    nonzero). Calm shows no headroom only when ≥ probe_min_nonzero of them are non-zero and calm H1 ≤ F_ref / 2."""
    rs = [r for r in clean if r["cls"] in classes and r.get("regime") == "calm" and not r.get("scripted_demand")
          and "d2" in r]
    nz = sum(abs(r["d"]["units"]) >= cfg.nonzero for r in rs)
    h1 = headroom(rs, d_per_ep, classes)
    powered = nz >= cfg.probe_min_nonzero
    return {"calm_H1": h1, "calm_nonzero_forks": nz, "calm_forks": len(rs), "calm_powered": powered,
            "calm_no_headroom": bool(powered and h1 <= cfg.f_ref / 2)}


def deciding_reading(rows: Sequence[Mapping[str, Any]], feats: Mapping[str, Mapping[str, list]],
                     d_per_ep: Mapping[str, float], classes: Sequence[str], cfg: AuditConfig,
                     floor: int | None = None) -> dict[str, Any]:
    """The group's reading on forks without death flags (deciding), with them, and on calm / shocked worlds.
    Design Risks (the second future keeps the true shock schedule), as ruled on review: a headroom-type reading
    becomes `inconclusive` only when the calm subset shows no headroom (`calm_check`); a calm subset too small
    to tell keeps the pooled reading, flagged `calm_underpowered`. With `floor` (the reading groups), fewer
    realised second-future forks than the floor reads `inconclusive`, flagged `below_floor` (review ruling 2)."""
    keep = ("reading", "H1", "sign_agreement", "forks")
    clean = [r for r in rows if not _flagged(r)]
    out = group_reading(clean, feats, d_per_ep, classes, cfg)
    ids = {r["fork_id"] for r in clean if r["cls"] in classes}

    def sub_reading(rr: list[Mapping[str, Any]]) -> dict[str, Any]:  # an identical subset reads the same
        same = {r["fork_id"] for r in rr if r["cls"] in classes} == ids
        return {k: v for k, v in (out if same else group_reading(rr, feats, d_per_ep, classes, cfg)).items()
                if k in keep}

    out["with_flagged"] = sub_reading(list(rows))
    out["flagged_forks"] = len(rows) - len(clean)
    sub = {reg: sub_reading([r for r in clean if r.get("regime") == reg]) for reg in ("calm", "shocked")}
    out["by_regime"] = sub
    out["calm_check"] = calm = calm_check(clean, d_per_ep, classes, cfg)
    out["calm_underpowered"] = False
    if out["reading"] in HEADROOM_READINGS:
        if calm["calm_no_headroom"]:
            out["reading_before_regime_check"] = out["reading"]
            out["reading"] = "inconclusive"
        elif not calm["calm_powered"]:
            out["calm_underpowered"] = True
    # realised second-future forks after the death and scripted exclusions (group_reading's rows)
    out["second_future_forks_realised"] = out["second_future_forks"]
    out["below_floor"] = bool(floor is not None and out["second_future_forks"] < floor)
    if out["below_floor"]:
        out["reading_before_floor"] = out["reading"]
        out["reading"] = "inconclusive"
    out["clairvoyant_bound"] = headroom(clean, d_per_ep, classes, "clairvoyant")
    return out


def coordinated_reading(rows: Sequence[Mapping[str, Any]], summary: Mapping[str, Any], cfg: AuditConfig
                        ) -> dict[str, Any]:
    """The coordinated moves' H1 (uniform weights; moves per episode = n_producers × 3 × ⌊H / hold⌋ disjoint
    held moves and products-with-≥2-declarers × 3 × H product-wide moves), sign agreement, and each move
    against the sum of its matching single flips."""
    eps = [s for s in summary.values() if s["arm"] == "main" and s["size"] == 12]
    d_type = {"hold": fmean(s["producers"] * 3 * (s["horizon"] // cfg.coord_hold_cycles) for s in eps) if eps else 0,
              "product": fmean(s["products_multi"] * 3 * s["horizon"] for s in eps) if eps else 0}
    moves = [r for r in rows if r["kind"] == "coord" and r["status"] == "ok" and not _flagged(r)
             and not r.get("scripted_demand")]
    singles: dict[str, list[float]] = {}
    for r in rows:
        if r["kind"] == "coord_single" and r["status"] == "ok":
            singles.setdefault(r["move"], []).append(r["d"]["units"])
    h1 = 0.0
    for t, dt in d_type.items():
        rs = [r for r in moves if r["coord_type"] == t and "d2" in r]
        if rs:
            x = np.array([r["d2"]["units"] * (r["d"]["units"] > 0) for r in rs])
            h1 += float(x.mean()) * dt
    sa, n_sa = sign_agreement([{**r, "pop": 1, "nsamp": 1} for r in moves], cfg.nonzero)
    nonadd = [r["d"]["units"] - sum(singles.get(r["move"], [])) for r in moves if r["move"] in singles]
    return {"H1": h1, "sign_agreement": sa, "sign_n": n_sa, "moves": len(moves), "moves_per_episode": d_type,
            "nonadditivity_mean": fmean(nonadd) if nonadd else None,
            "move_mean_delta": fmean(r["d"]["units"] for r in moves) if moves else None,
            "singles_sum_mean": fmean(sum(singles.get(r["move"], [])) for r in moves) if moves else None,
            "clairvoyant_bound": sum(float(np.mean([max(r["d"]["units"], 0) for r in moves
                                                    if r["coord_type"] == t] or [0])) * dt
                                     for t, dt in d_type.items())}


def reported(rows: Sequence[Mapping[str, Any]], summary: Mapping[str, Any], cfg: AuditConfig,
             moments: Mapping[str, Any] | None, timing: Mapping[str, Any] | None) -> dict[str, Any]:
    """D9: reported, never deciding."""
    ok = [r for r in rows if r["status"] == "ok" and r["kind"] == "single"]

    def rms(rs: Sequence[Mapping[str, Any]]) -> float | None:
        if not rs:
            return None
        w = np.array([_weight(r) for r in rs])
        return math.sqrt(_wmean(np.array([r["d"]["units"] ** 2 for r in rs]), w))

    main_g = [r for r in ok if r["arm"] == "main" and r["cls"] in GATE_CLASSES]
    ctrl = [r for r in ok if r["arm"] == "control" and r["cls"] in GATE_CLASSES]
    cworlds = {(r["world"], r["episode"]) for r in ctrl}
    main_same = [r for r in main_g if (r["world"], r["episode"]) in cworlds]
    r_main, r_same, r_ctrl = rms(main_g), rms(main_same), rms(ctrl)
    per_class = {}
    for arm in ("main", "control", "p42"):
        for c in CLASSES:
            rs = [r for r in ok if r["arm"] == arm and r["cls"] == c]
            if not rs:
                continue
            ab = sorted((abs(r["d"]["units"]) for r in rs), reverse=True)
            tot = sum(ab)
            top = ab[:max(1, math.ceil(0.05 * len(ab)))]
            worlds: dict[str, list[float]] = {}
            for r in rs:
                worlds.setdefault(r["world"], []).append(r["d"]["units"])
            wm = {w: fmean(v) for w, v in worlds.items()}
            signs = [np.sign(v) for v in wm.values() if v != 0]
            maj = max(sum(s > 0 for s in signs), sum(s < 0 for s in signs)) if signs else 0
            per_class[f"{arm}/{c}"] = {
                "forks": len(rs), "zero_share": sum(r["d"]["units"] == 0 for r in rs) / len(rs),
                "top5_share_abs": (sum(top) / tot) if tot else None,
                "mean_delta": {k: fmean(r["d"][k] for r in rs) for k in DELTA_KEYS},
                "deaths_flagged": sum(_flagged(r) for r in rs),
                "world_mean": wm, "world_sign_consistency": (maj / len(signs)) if signs else None}
    train = [r for r in ok if r.get("train_d")]
    wf = [((t[0]["reward"] - t[1]["reward"]) ** 2) / 2 for r in train for t in [r["train_d"]] if len(t) >= 2]
    allv = [x["reward"] for r in train for x in r["train_d"]]
    fork_secs = [r["timing"].get("copy", 0) + r["timing"].get("play", 0) for r in ok if r["arm"] == "main"]
    e_a2 = None
    if moments:
        e_a2 = ((moments.get("exp0130") or {}).get("E3") or {}).get("E_A2")
    c_scored = float((timing or {}).get("scored_episode_seconds", 10.2))
    c_fork = fmean(fork_secs) if fork_secs else None
    m_dec = float((timing or {}).get("e3_decisions_per_episode", 1200))
    k = (c_scored / c_fork) if c_fork else None
    line = (e_a2 * k / m_dec) if (e_a2 is not None and k) else None
    forks_vs_e3 = {
        "E_A2_E3_exp0130": e_a2, "var_delta_train_within_fork": fmean(wf) if wf else None,
        "var_delta_train": float(np.var(allv)) if len(allv) > 1 else None, "train_forks": len(train),
        "seconds_per_fork": c_fork, "seconds_per_scored_episode": c_scored, "e3_decisions_per_episode": m_dec,
        "forks_per_scored_episode": k, "break_even_var_delta": line,
        "derivation": ("At equal compute one E3 scored sibling episode (c_scored s) gives m advantage labels of "
                       "second moment E[A²] (Φ units, EXP-0130's reward); the same compute buys k = c_scored / "
                       "c_fork full-horizon forks (copy included), each one Δ label of variance Var(Δ). Equal "
                       "information per second: k / Var(Δ) = m / E[A²], so forks win when Var(Δ) < E[A²] · k / m. "
                       "Var(Δ) = the training-policy forks' within-fork variance (2 paired draws). The user's "
                       "E[A²] / 15 line was for 20-cycle forks; this is the full-horizon line.")}
    return {"rms_gates": {"main": r_main, "main_on_control_seeds": r_same, "control": r_ctrl,
                          "ratio_main_to_control": (r_same / r_ctrl) if (r_same is not None and r_ctrl) else None,
                          "lines": "≤ 0.5 matches EXP-0130's flat reading; ≥ 0.7 says it was estimation noise"},
            "per_class": per_class, "forks_vs_e3": forks_vs_e3,
            "infeasible": {k2: {c: v["infeasible"].get(c, 0) for c in CLASSES} for k2, v in summary.items()},
            "infeasible_forks": sum(r["status"] == "infeasible" for r in rows),
            "second_future_unchanged_demand": sum(r.get("sf_changed_demand") is False for r in rows),
            "second_future_unchanged_demand_worlds": sorted({r["world"] for r in rows
                                                              if r.get("sf_changed_demand") is False}),
            "second_future_refused": sum(str(r.get("sf_status", "")).startswith("refused") for r in rows),
            "second_future_refused_worlds": sorted({r["world"] for r in rows
                                                    if str(r.get("sf_status", "")).startswith("refused")}),
            "second_future_excluded_episodes": {k2: v["sf_excluded"] for k2, v in summary.items()
                                               if v.get("sf_excluded")},
            "scripted_demand_forks": sum(1 for r in ok if r.get("scripted_demand")),
            "second_future_excluded_episode_singles": sum(
                1 for r in ok if r["arm"] == "main" and (summary.get(f"main|{r['world']}|{r['episode']}") or {})
                .get("sf_excluded"))}


def load_features(out: Path) -> dict[str, dict[str, list]]:
    feats: dict[str, dict[str, list]] = {}
    for p in sorted((out / "segments").glob("*.json")):
        for r in json.loads(p.read_text())["rows"]:
            if "features" in r:
                feats[r["fork_id"]] = r["features"]
    return feats


def analyse(rows: Sequence[Mapping[str, Any]], summary: Mapping[str, Any], feats: Mapping[str, Mapping[str, list]],
            cfg: AuditConfig, problems: Sequence[str], dry_run: bool, moments: Mapping[str, Any] | None = None,
            timing: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """reading.json: per reading group one registered reading (or the run is `invalid`), `coordinated_only`,
    and D9's reported statistics. The clairvoyant bound is listed under each group and never read."""
    rows = [{k: v for k, v in r.items() if k != "features"} for r in rows]
    if problems:
        return {"status": "invalid", "problems": list(problems), "readings": None}
    deciding = [r for r in rows if r["status"] == "ok" and r["kind"] == "single" and r["arm"] == "main"
                and int(r["size"]) == 12]
    dpe = class_d(summary, "main", 12)
    groups = {g: deciding_reading(deciding, feats, dpe, cls, cfg, cfg.sf_floor) for g, cls in READING_GROUPS.items()}
    # review ruling 7: decisions per episode over the forkable main episodes, beside the registered census mean
    fork_sum = {k: v for k, v in summary.items() if not v.get("sf_excluded")}
    dpe_f = class_d(fork_sum, "main", 12)
    n_fork = sum(1 for v in fork_sum.values() if v["arm"] == "main" and v["size"] == 12)
    for g, cls in READING_GROUPS.items():
        dec_rows = [r for r in deciding if r["cls"] in cls and not _flagged(r) and not r.get("scripted_demand")]
        groups[g]["H1_forkable_d"] = headroom(dec_rows, dpe_f, cls)
    for c in GATE_CLASSES:
        groups[f"gates/{c}"] = {k: v for k, v in deciding_reading(deciding, feats, dpe, (c,), cfg).items()
                                if k != "probes"}
    coord = coordinated_reading(rows, summary, cfg)
    all_exh = all(groups[g]["reading"] == "exhausted" for g in READING_GROUPS)
    coord_only = bool(all_exh and coord["H1"] > cfg.f_ref and coord["sign_agreement"] is not None
                      and coord["sign_agreement"] >= cfg.sign_agreement)
    doc = {"status": "not a reading" if dry_run else "reading",
           "readings": {g: groups[g]["reading"] for g in READING_GROUPS},
           "coordinated_only": coord_only, "groups": groups, "coordinated": coord,
           "decisions_per_episode": dpe, "decisions_per_episode_forkable": dpe_f, "forkable_episodes": n_fork,
           "second_future_forks_realised": {g: groups[g]["second_future_forks_realised"] for g in READING_GROUPS},
           "below_floor": {g: groups[g]["below_floor"] for g in READING_GROUPS},
           "thresholds": {k: getattr(cfg, k) for k in (
               "f_ref", "sign_agreement", "probe_se", "probe_share", "nonzero", "probe_min_nonzero", "sf_floor")},
           "reported": reported(rows, summary, cfg, moments, timing)}
    if dry_run:
        doc["reading"] = "not a reading"
    return doc


def result_md(doc: Mapping[str, Any], spec: Mapping[str, Any]) -> str:
    lines = ["# Fork audit of F40 + v15 (add-rl-fork-audit, stage 1)", "",
             f"Status: **{doc['status']}**" + (" (dry run: not a reading)" if spec.get("dry_run") else ""), "",
             "## Plain-language summary", "", "_To be written: per reading class, the reading, H1, sign agreement "
             "and the probes; then the reported statistics of D9 with the forks-against-E3 derivation._", ""]
    if doc.get("readings"):
        lines += ["## Readings (deciding: forks without death flags, 12 producers, F40 + v15)", "",
                  "| class | reading | H1 | sign agreement | local probe | global probe | clairvoyant bound (never read) |",
                  "|---|---|---|---|---|---|---|"]
        for g in READING_GROUPS:
            x = doc["groups"][g]
            sa = "n/a" if x["sign_agreement"] is None else f"{x['sign_agreement']:.3f}"
            lines.append(f"| {g} | {x['reading']} | {x['H1']:.1f} | {sa} | {x['local_pass']} | {x['global_pass']} "
                         f"| {x['clairvoyant_bound']:.1f} |")
        lines += ["", f"coordinated_only: {doc['coordinated_only']} (coordinated H1 {doc['coordinated']['H1']:.1f})", ""]
    else:
        lines += ["## Invalid", "", *[f"- {p}" for p in doc.get("problems", [])], ""]
    lines += ["## Conclusions", "", "_To be written._", ""]
    return "\n".join(lines)


def finalize(out: Path, cfg: AuditConfig, spec: dict[str, Any], dry_run: bool,
             moments: Mapping[str, Any] | None, timing: Mapping[str, Any] | None) -> int:
    rows, summary, problems = collect(out)
    feats = load_features(out)
    doc = analyse(rows, summary, feats, cfg, problems, dry_run, moments, timing)
    with (out / "fork_rows.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps({k: v for k, v in r.items() if k != "features"}, default=float) + "\n")
    (out / "census_summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    _write_atomic(out / "reading.json", doc)
    spec = {**spec, "status": doc["status"], "rows": len(rows)}
    (out / "spec.json").write_text(json.dumps(spec, indent=1, default=float) + "\n")
    (out / "RESULT.md").write_text(result_md(doc, spec))
    print(f"[fork_audit] {doc['status']} readings {doc.get('readings')}", flush=True)
    return 2 if doc["status"] == "invalid" else 0


def recompute(out: Path) -> int:
    """Rebuild reading.json from the run directory's rows, census and plan; MATCH (0) or MISMATCH (2)."""
    spec = json.loads((out / "spec.json").read_text())
    cfg = AuditConfig.from_dict(spec["config"])
    rows, summary, problems = collect(out)
    feats = load_features(out)
    moments = spec.get("advantage_moments_doc")
    timing = spec.get("timing_inputs")
    doc = json.loads(json.dumps(analyse(rows, summary, feats, cfg, problems, bool(spec.get("dry_run")), moments,
                                        timing), default=float))
    old = json.loads((out / "reading.json").read_text())
    same = doc == old
    print(f"[fork_audit] recompute {'MATCH' if same else 'MISMATCH'}", flush=True)
    return 0 if same else 2


# --- timing and the size rule (sizing.md) ---


def timing_specs(job: Mapping[str, Any], census: Mapping[str, Any], cfg: AuditConfig, classes: Sequence[str],
                 per_class: int) -> list[dict[str, Any]]:
    """A small timing sample: `per_class` singles per class over the cycle terciles, 2 null forks, one held and
    one product-wide move with their singles (main arm), one second-future and one training-policy fork."""
    q = dict.fromkeys(classes, per_class)
    nc = 2 if job["arm"] == "main" else 0
    specs = plan_episode(job, census, q, 2, nc, cfg)
    singles = [s for s in specs if s["kind"] == "single"]
    if singles and job["arm"] == "main":
        gate = [s for s in singles if s["cls"] in GATE_CLASSES] or singles
        gate[0]["sf"] = True
        singles[-1]["train"] = True
    return specs


def timing_job(task: Mapping[str, Any]) -> dict[str, Any]:
    """One arm's timing on one world-episode: the base (census run), the deep copy, per-class fork costs, the
    null forks (must be exact), a second-future pair, a training-policy pair, a coordinated move."""
    import torch

    torch.set_num_threads(1)
    model, om = _models(task["models"])
    cfg = AuditConfig.from_dict(task["cfg"])
    job = task["job"]
    t0 = time.perf_counter()
    cen = run_episode_audit(job, model, om, [], cfg, census=True, copy_probe=20)
    base_secs = time.perf_counter() - t0
    t1 = time.perf_counter()
    run_episode_audit(job, model, om, [], cfg)  # an unscored base without the census (the segments' replay)
    replay_secs = time.perf_counter() - t1
    specs = timing_specs(job, cen["census"], cfg, task["classes"], int(task.get("per_class", 3)))
    doc = run_episode_audit(job, model, om, specs, cfg)
    rows = doc["rows"]
    null_exact = all(r["status"] == "ok" and r["d"]["units"] == 0.0 and r["d"]["reward"] == 0.0
                     for r in rows if r["kind"] == "null")
    by_cls: dict[str, list[float]] = {}
    for r in rows:
        if r["kind"] in ("single", "coord_single") and r["status"] == "ok":
            by_cls.setdefault(r["cls"], []).append(r["timing"]["play"])
    coord = [r["timing"]["play"] for r in rows if r["kind"] == "coord" and r["status"] == "ok"]
    singles_per_move = [sum(1 for s in specs if s.get("move") == m["move"] and s["kind"] == "coord_single")
                        for m in specs if m["kind"] == "coord"]
    sf = [r["timing"]["sf"] for r in rows if "sf" in r.get("timing", {})]
    tr = [r["timing"]["train"] for r in rows if "train" in r.get("timing", {})]
    plays = [r["timing"]["play"] for r in rows if r["status"] == "ok" and "play" in r["timing"]]
    copies = cen.get("copy_seconds", [])
    return {"arm": job["arm"], "size": int(job["size"]), "world": job["world"], "episode": int(job["episode"]),
            **dict(task.get("pick") or {"scale": 1.0}),
            "horizon": int(cen["census"]["horizon"]), "census_base_seconds": base_secs,
            "base_seconds": replay_secs, "copy_seconds": float(np.median(copies)) if copies else None,
            "copy_seconds_all": copies, "fork_seconds": {c: fmean(v) for c, v in by_cls.items()},
            "fork_seconds_mean": fmean(plays) if plays else None,
            "coord_move_seconds": fmean(coord) if coord else None,
            "coord_singles_per_move": fmean(singles_per_move) if singles_per_move else None,
            "sf_pair_seconds": fmean(sf) if sf else None, "train_seconds_per_fork": fmean(tr) if tr else None,
            "null_forks": sum(r["kind"] == "null" for r in rows), "null_exact": null_exact,
            "infeasible": sum(r["status"] == "infeasible" for r in rows),
            "census_feasible": {c: sum(1 for d in cen["census"]["decisions"] if d[2] == c and d[5]) for c in CLASSES}}


EXP0130_EPISODE_ROWS = "experiments/EXP-0130-m6-power-f40-gates/artifacts/episode_rows.jsonl"
EXP0130_EPISODE_ROWS_SHA256 = "b43152139839a5ba1b5757d7f5b4b2e8893e08ec10192b92675676edf97f51b8"
# per world-episode: the mean of its 4 siblings' recorded `seconds` (F40, gates-only exploring policy, pod)
EXP0130_EPISODE_SECONDS: dict[str, float] = {
    "ws-atlas-v1-12-0005|78907865": 18.771553294500336,
    "ws-atlas-v1-12-0094|329380138": 15.205172565496468,
    "ws-atlas-v1-12-0139|1722148477": 14.685238713740546,
    "ws-atlas-v1-12-0176|434046227": 17.909983562240086,
    "ws-atlas-v1-12-0302|1504978459": 30.111537952747312,
    "ws-atlas-v1-12-0321|1658267042": 19.71421223150537,
    "ws-atlas-v1-12-0344|1362234023": 27.379386513748614,
    "ws-atlas-v1-12-0365|35744542": 22.977028042500024,
    "ws-atlas-v1-12-0392|1170551273": 29.45606025775487,
    "ws-atlas-v1-12-0436|1177397051": 24.151421001493873,
    "ws-m4-es-train-v1-12-0000|1901237609": 24.90987966600369,
    "ws-m4-es-train-v1-12-0004|1697262129": 29.51135375774902,
    "ws-m4-es-train-v1-12-0006|884936205": 25.811021701505524,
    "ws-m4-es-train-v1-12-0008|764830141": 23.17520605350728,
    "ws-m4-es-train-v1-12-0011|1606396417": 20.076960028498434,
    "ws-m4-es-train-v1-12-0014|226572137": 19.569460754508327,
    "ws-m4-es-train-v1-12-0017|541812697": 23.800589414495334,
    "ws-m4-es-train-v1-12-0021|987311617": 30.04226633700455,
    "ws-m4-es-train-v1-12-0023|2093456601": 16.526900414995907,
    "ws-m4-es-train-v1-12-0025|2859859": 30.381893277757626,
    "ws-m4-es-train-v1-12-0030|13822738": 22.890740180497232,
    "ws-m4-es-train-v1-12-0033|680765608": 29.712057025746617,
    "ws-m4-es-train-v1-12-0036|1529919415": 18.55574517025525,
    "ws-m4-es-train-v1-12-0040|1096523584": 32.091520604000834,
}
TIMING_SECONDS_KEYS = ("census_base_seconds", "base_seconds", "copy_seconds", "fork_seconds_mean",
                       "coord_move_seconds", "sf_pair_seconds", "train_seconds_per_fork")


def timing_worlds(timing: Mapping[str, Any]) -> dict[str, list[list[Any]]]:
    """The world-episodes a timing.json was measured on, per arm (in pick order)."""
    out = {}
    for arm, e in timing.get("arms", {}).items():
        vs = e.get("variants") or [e]
        order = {"median": 0, "slowest": 1, "first": 0}
        vs = sorted(vs, key=lambda v: order.get(str(v.get("pick")), 0))
        out[arm] = [[v.get("world"), int(v["episode"]) if v.get("episode") is not None else None] for v in vs]
    return out


def recorded_episode_seconds(path: str | Path) -> dict[str, float]:
    """`world|episode` → the mean of its siblings' recorded `seconds` in an EXP-0130-style episode_rows.jsonl."""
    by: dict[str, list[float]] = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        if "seed" in r and "seconds" in r:
            by.setdefault(str(r["seed"]), []).append(float(r["seconds"]))
    return {k: fmean(v) for k, v in sorted(by.items())}


def timing_picks(jobs: Sequence[Mapping[str, Any]], recorded: Mapping[str, float]
                 ) -> dict[str, list[dict[str, Any]]]:
    """Review ruling 1 (2026-11-26): each 12-producer arm is timed on two forkable world-episodes of its own
    sample, the median-cost one (index n // 2 of the forkable ones sorted by recorded time) and the slowest,
    by EXP-0130's recorded per-episode time; each measured cost is scaled by (the arm sample's recorded mean /
    that world's recorded time). An arm without recorded times (42 producers) keeps its first world, scale 1."""
    arms: dict[str, list[Mapping[str, Any]]] = {}
    for j in jobs:
        arms.setdefault(str(j["arm"]), []).append(j)
    out: dict[str, list[dict[str, Any]]] = {}
    for arm, js in arms.items():
        keys = [f"{j['world']}|{int(j['episode'])}" for j in js]
        fork = [(recorded[k], k, j) for k, j in zip(keys, js) if k in recorded and not job_sf_exclusion(j)]
        if int(js[0]["size"]) != 12 or not fork or any(k not in recorded for k in keys):
            out[arm] = [{"job": js[0], "scale": 1.0, "recorded_seconds": None, "arm_recorded_mean": None,
                         "pick": "first"}]
            continue
        mean = fmean(recorded[k] for k in keys)
        fork.sort(key=lambda x: (x[0], x[1]))
        picks = [("median", fork[len(fork) // 2]), ("slowest", fork[-1])]
        seen: set[str] = set()
        out[arm] = []
        for name, (sec, k, j) in picks:
            if k in seen:
                continue
            seen.add(k)
            out[arm].append({"job": j, "scale": mean / sec, "recorded_seconds": sec, "arm_recorded_mean": mean,
                             "pick": name})
    return out


def run_timing(jobs: Sequence[Mapping[str, Any]], cfg: AuditConfig, out: Path, turn_models: str,
               start_models: str, workers: int, per_class: int = 3,
               recorded: Mapping[str, float] | None = None) -> dict[str, Any]:
    """`--mode timing`: per 12-producer arm the median-cost and slowest forkable world-episode (scaled to the arm
    sample's recorded mean), the 42-producer arm on one world (`timing_picks`)."""
    recorded = dict(EXP0130_EPISODE_SECONDS if recorded is None else recorded)
    picks = timing_picks(jobs, recorded)
    tasks = []
    for arm, ps in picks.items():
        q, _nn, _nc = arm_quotas(arm, cfg)
        classes = [c for c in CLASSES if c in q]
        for pk in ps:
            tasks.append({"job": pk["job"], "models": model_paths(arm, turn_models, start_models), "cfg": asdict(cfg),
                          "classes": classes, "per_class": per_class,
                          "pick": {k: v for k, v in pk.items() if k != "job"}})
    res = _pool(timing_job, tasks, workers)
    arms: dict[str, dict[str, Any]] = {}
    for arm in picks:
        vs = sorted((r for r in res if r["arm"] == arm), key=lambda r: (r["world"], r["episode"]))
        arms[arm] = {"variants": vs}
    doc = {"arms": arms, "null_exact": all(r["null_exact"] for r in res),
           "scored_episode_seconds": 10.2, "e3_decisions_per_episode": 1200,
           "recorded_inputs": {"source": EXP0130_EPISODE_ROWS, "sha256": EXP0130_EPISODE_ROWS_SHA256,
                               "statistic": "per world-episode, the mean of its 4 siblings' recorded seconds",
                               "seconds": recorded},
           "scaling": "each variant's measured seconds × scale = arm sample's recorded mean / the world's recorded "
                      "time; per arm the estimate takes the larger of its variants' scaled costs",
           "note": "scored_episode_seconds / e3_decisions_per_episode: EXP-0130 (10.2 s; 12 producers × 100 cycles)"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "timing.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
    return doc


def _arm_cost(t: Mapping[str, Any], quotas: Mapping[str, int], n_ep: int, n_null: int, cfg: AuditConfig) -> float:
    copy_s = float(t.get("copy_seconds") or 0.0)
    fs = t.get("fork_seconds") or {}
    mean_f = float(t.get("fork_seconds_mean") or (fmean(fs.values()) if fs else 0.0))
    f = lambda c: float(fs.get(c, mean_f)) + copy_s  # noqa: E731
    base = n_ep * (float(t["census_base_seconds"]) + cfg.segments * float(t["base_seconds"]))
    singles = n_ep * sum(q * f(c) for c, q in quotas.items())
    return base + singles + n_ep * n_null * (mean_f + copy_s)


def scaled_variants(entry: Mapping[str, Any]) -> list[dict[str, Any]]:
    """An arm's timing variants with every measured seconds field multiplied by its `scale` (review ruling 1);
    a plain entry (no `variants`) is one variant at scale 1."""
    out = []
    for v in (entry.get("variants") or [entry]):
        k = float(v.get("scale") or 1.0)
        w = dict(v)
        for key in TIMING_SECONDS_KEYS:
            if w.get(key) is not None:
                w[key] = float(w[key]) * k
        if w.get("fork_seconds"):
            w["fork_seconds"] = {c: float(x) * k for c, x in w["fork_seconds"].items()}
        w["scale_applied"], w["scale"] = k, 1.0  # never scaled twice
        out.append(w)
    return out


def estimate(timing: Mapping[str, Any], cfg: AuditConfig) -> dict[str, Any]:
    """CPU-seconds per part at `cfg`'s sizes from the timing seed, and the billed vCPU-h on `pod_workers`
    workers with `setup_seconds` of setup (sizing.md: billed = (CPU-s / workers + setup) × workers). Per arm the
    larger of its scaled variants' costs (review ruling 1)."""
    arms = timing["arms"]
    mains = [_main_parts(v, cfg) for v in scaled_variants(arms["main"])]
    parts = dict(max(mains, key=lambda x: sum(x.values())))
    n12 = len(cfg.worlds_12) or cfg.seeds_12
    n_ok = n12 - len(cfg.sf_excluded_12 or [])  # forkable world-episodes hold the whole second future
    if "control" in arms and cfg.control_seeds:
        parts["control"] = max(_arm_cost(v, cfg.control_quotas, cfg.control_seeds, cfg.null_per_episode_other, cfg)
                               for v in scaled_variants(arms["control"]))
    n42 = len(cfg.worlds_42) or cfg.p42_episodes
    if "p42" in arms and n42 and sum(cfg.p42_quotas.values()):
        parts["p42"] = max(_arm_cost(v, cfg.p42_quotas, n42, cfg.null_per_episode_other, cfg)
                           for v in scaled_variants(arms["p42"]))
    missing = [arm for arm, need in (("control", cfg.control_seeds and sum(cfg.control_quotas.values())),
                                      ("p42", n42 and sum(cfg.p42_quotas.values()))) if need and arm not in arms]
    cpu = sum(parts.values())
    billed = (cpu / cfg.pod_workers + cfg.setup_seconds) * cfg.pod_workers / 3600.0
    sf = {g: min(int(round(cfg.sf_share * n12 * sum(cfg.quotas.get(c, 0) for c in cls))),
                 n_ok * sum(cfg.quotas.get(c, 0) for c in cls))
          for g, cls in READING_GROUPS.items()}
    return {"cpu_seconds": parts, "cpu_seconds_total": cpu, "billed_vcpu_h": billed, "sf_forks": sf,
            "missing_timing_arms": missing}


def _main_parts(tm: Mapping[str, Any], cfg: AuditConfig) -> dict[str, float]:
    """The main arm's parts (its singles, the coordinated moves, the second future, the training subsample)."""
    n12 = len(cfg.worlds_12) or cfg.seeds_12
    copy_s = float(tm.get("copy_seconds") or 0.0)
    fs = tm.get("fork_seconds") or {}
    mean_f = float(tm.get("fork_seconds_mean") or 0.0)
    f = lambda c: float(fs.get(c, mean_f)) + copy_s  # noqa: E731
    parts = {"main": _arm_cost(tm, cfg.quotas, n12, cfg.null_per_episode, cfg)}
    coord_move = float(tm.get("coord_move_seconds") or mean_f) + copy_s
    per_move = coord_move + float(tm.get("coord_singles_per_move") or 0.0) * f("restore")
    parts["coordinated"] = n12 * cfg.coord_per_episode * per_move
    sf_classes = [c for c in cfg.sf_classes if c in cfg.quotas]
    n_ok = n12 - len(cfg.sf_excluded_12 or [])  # forkable world-episodes hold the whole second future
    cap = min(1.0, n_ok / (cfg.sf_share * n12)) if cfg.sf_share > 0 and n12 else 1.0
    cap_c = min(1.0, n_ok / (cfg.coord_sf_share * n12)) if cfg.coord_sf_share > 0 and n12 else 1.0
    parts["second_future"] = (cap * cfg.sf_share * n12 * sum(cfg.quotas[c] * 2 * f(c) for c in sf_classes)
                              + cap_c * cfg.coord_sf_share * n12 * cfg.coord_per_episode * 2 * coord_move)
    n_singles = n12 * sum(cfg.quotas.values())
    train_per = float(tm.get("train_seconds_per_fork") or (2 * cfg.train_draws * (mean_f + copy_s)))
    parts["training_policy"] = round(cfg.train_share * n_singles) * train_per
    return parts


def size_rule(timing: Mapping[str, Any], cfg: AuditConfig, billed_so_far: float) -> dict[str, Any]:
    """sizing.md's rule: the audit may spend (tranche − billed so far); its estimate must be ≤ that / 1.5; cut
    in the registered order until it fits (training-policy subsample; fund-order and replenish forks; the 42
    sample; coordinated moves down to `coord_min` per episode; one common factor on the single forks and so
    their second-future share); never the null forks, the control or the second-future share. Each reading
    group keeps ≥ `sf_floor` second-future forks, else the audit must not run."""
    limit = (cfg.tranche_vcpu_h - billed_so_far) / cfg.stop_factor
    c = AuditConfig.from_dict(asdict(cfg))
    cuts: list[str] = []
    est = estimate(timing, c)
    default = est

    def fits(x: AuditConfig) -> bool:
        return estimate(timing, x)["billed_vcpu_h"] <= limit

    steps = [("training_policy", lambda x: setattr(x, "train_share", 0.0)),
             ("fund_order_replenish", lambda x: x.quotas.update({"fund_order": 0, "replenish": 0})),
             ("p42", lambda x: setattr(x, "p42_episodes", 0) or setattr(x, "worlds_42", []))]
    for name, fn in steps:
        if fits(c):
            break
        fn(c)
        cuts.append(name)
    if not fits(c):
        n = c.coord_per_episode
        while n > c.coord_min and not fits(AuditConfig.from_dict({**asdict(c), "coord_per_episode": n})):
            n -= 1
        cuts.append(f"coordinated:{c.coord_per_episode}->{n}")
        c.coord_per_episode = n
    factor = 1.0
    if not fits(c):
        base_q = dict(c.quotas)
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = (lo + hi) / 2
            trial = AuditConfig.from_dict({**asdict(c), "quotas": {k: int(math.floor(v * mid))
                                                                    for k, v in base_q.items()}})
            lo, hi = (mid, hi) if fits(trial) else (lo, mid)
        factor = lo
        c.quotas = {k: int(math.floor(v * factor)) for k, v in base_q.items()}
        cuts.append(f"single_factor:{factor:.4f}")
    est = estimate(timing, c)
    short = {g: n for g, n in est["sf_forks"].items() if n < c.sf_floor}
    run = est["billed_vcpu_h"] <= limit and not short and not est["missing_timing_arms"]
    return {"run": run, "limit_vcpu_h": limit, "billed_so_far": billed_so_far, "cuts": cuts, "factor": factor,
            "estimate": est, "default_estimate": default, "config": asdict(c), "timing": timing,
            "stop_vcpu_h": min(cfg.stop_factor * est["billed_vcpu_h"], cfg.tranche_vcpu_h - billed_so_far),
            "shortfall": short or None,
            "reason": None if run else (
                f"timing.json lacks the arms {est['missing_timing_arms']}" if est["missing_timing_arms"]
                else f"second-future forks below the floor {c.sf_floor}: {short}" if short
                else "the estimate does not fit the tranche")}


# --- CLI ---


def _inputs(a: argparse.Namespace) -> tuple[dict, set[tuple[str, int]], dict[str, dict]]:
    from ..eval.teacher_audit import load_atlas, world_view
    from . import m6_imitation as im

    atlas = load_atlas(a.atlas)
    _ts, train, _mon = im._training(a.training_dir)
    views = {world_view(e)["world"]: world_view(e) for e in atlas["worlds"]}
    return atlas, {(str(w), int(e)) for w, e in train}, views


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=("run", "timing", "size", "recompute", "freeze"), required=True)
    for x in ("--training-dir", "--atlas", "--turn-models", "--start-models", "--exp0110", "--out-dir",
              "--sizes", "--timing", "--advantage-moments"):
        ap.add_argument(x)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--billed-vcpu-h", type=float, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-worlds", type=int, default=None, help="dry run: world-episodes per arm")
    ap.add_argument("--arms", default="main,control,p42", help="dry run: arms to play")
    ap.add_argument("--horizon", type=int, default=None, help="dry run: horizon")
    ap.add_argument("--max-forks", type=int, default=None, help="dry run: single forks per class per episode")
    ap.add_argument("--worlds", default=None, help="dry run: world|episode,... to play (main arm order)")
    ap.add_argument("--max-coord", type=int, default=None, help="dry run: coordinated moves per episode")
    ap.add_argument("--sf-classes", default=None, help="dry run: second-future classes (comma list)")
    ap.add_argument("--sf-share", type=float, default=None, help="dry run: second-future share")
    ap.add_argument("--per-class", type=int, default=3, help="timing: forks per class")
    a = ap.parse_args(argv)
    out = Path(a.out_dir) if a.out_dir else None
    if a.mode == "freeze":
        print(freeze())
        return 0
    if a.mode == "recompute":
        return recompute(out)
    if a.mode == "size":
        timing = json.loads(Path(a.timing).read_text())
        cfg = registered_config(a.dry_run)
        if a.billed_vcpu_h is None:
            _refuse("--billed-vcpu-h (the tranche ledger's cumulative billed spend) is required")
        if timing.get("null_exact") is not True:  # review ruling 3
            _refuse("timing.json's null forks were not exact (or not recorded): no sizes from it")
        if not a.dry_run and timing_worlds(timing) != V23_TIMING_PICKS:
            _refuse(f"timing.json was not timed on the registered worlds {V23_TIMING_PICKS}")
        doc = size_rule(timing, cfg, a.billed_vcpu_h)
        doc.update({"prereg_sha256": PREREG_V23_SHA256, "dry_run": a.dry_run})
        out.mkdir(parents=True, exist_ok=True)
        (out / "sizes.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
        print(f"[fork_audit] sizes run={doc['run']} estimate {doc['estimate']['billed_vcpu_h']:.2f} vCPU-h "
              f"limit {doc['limit_vcpu_h']:.2f} cuts {doc['cuts']}", flush=True)
        return 0 if doc["run"] else 3
    atlas, train12, views = _inputs(a)
    cfg = registered_config(a.dry_run)
    if a.mode == "run" and not a.dry_run:
        sizes = json.loads(Path(a.sizes).read_text()) if a.sizes else None
        p = [] if sizes else ["--sizes (sizes.json from --mode size) is required"]
        if sizes:
            redo = size_rule(sizes["timing"], cfg, sizes["billed_so_far"])
            if json.loads(json.dumps(redo["config"])) != sizes["config"] or not sizes.get("run"):
                p.append("sizes.json is not the registered size rule's output, or says the audit must not run")
            elif sizes["timing"].get("null_exact") is not True or timing_worlds(sizes["timing"]) != V23_TIMING_PICKS:
                p.append("sizes.json's timing has inexact null forks or was not timed on the registered worlds")
            else:
                cfg = AuditConfig.from_dict(sizes["config"])
        if p:
            _refuse("not a valid real run (" + "; ".join(p) + ")")
    jobs = audit_jobs(a.training_dir, atlas, a.exp0110, cfg, a.horizon if a.dry_run else None)
    if not a.dry_run and any(x is not None for x in (a.worlds, a.max_coord, a.sf_classes, a.sf_share,
                                                       a.max_worlds, a.max_forks, a.horizon)):
        _refuse("--worlds / --max-coord / --sf-classes / --sf-share / --max-worlds / --max-forks / "
                         "--horizon are dry-run filters; pass --dry-run")
    if a.dry_run:
        arms = set(a.arms.split(","))
        want = set(a.worlds.split(",")) if a.worlds else None
        keep: dict[str, int] = {}
        sel = []
        for j in jobs:
            if want is not None and f"{j['world']}|{j['episode']}" not in want:
                continue
            if j["arm"] in arms and keep.get(j["arm"], 0) < (a.max_worlds or 10 ** 9):
                keep[j["arm"]] = keep.get(j["arm"], 0) + 1
                sel.append(j)
        jobs = sel
        if a.max_forks is not None:
            for qs in (cfg.quotas, cfg.control_quotas, cfg.p42_quotas):
                for k in qs:
                    qs[k] = min(qs[k], a.max_forks)
            cfg.coord_per_episode = min(cfg.coord_per_episode, a.max_forks)
            cfg.null_per_episode = min(cfg.null_per_episode, max(1, a.max_forks))
        if a.max_coord is not None:
            cfg.coord_per_episode = a.max_coord
        if a.sf_classes is not None:
            cfg.sf_classes = [c for c in a.sf_classes.split(",") if c]
        if a.sf_share is not None:
            cfg.sf_share = a.sf_share
    else:
        p = real_run_problems(prereg=prereg_problems(), turn_models=a.turn_models, start_models=a.start_models,
                              source_commit=a.source_commit, jobs=jobs, train_12=train12, views=views,
                              atlas_hash=atlas.get("content_hash"))
        if p:
            _refuse("not a valid real run (" + "; ".join(p) + "); pass --dry-run")
    if a.mode == "timing":
        if not a.dry_run:
            got = {arm: [[pk["job"]["world"], int(pk["job"]["episode"])] for pk in ps]
                   for arm, ps in timing_picks(jobs, EXP0130_EPISODE_SECONDS).items()}
            if got != V23_TIMING_PICKS:
                _refuse(f"timing worlds {got} differ from the registered {V23_TIMING_PICKS}")
        doc = run_timing(jobs, cfg, out, a.turn_models, a.start_models, a.workers, a.per_class)
        print(f"[fork_audit] timing null_exact={doc['null_exact']}", flush=True)
        return 0 if doc["null_exact"] else 2
    run_audit(jobs, cfg, out, a.turn_models, a.start_models, a.workers)
    from ..eval.provenance import sha256_file

    spec = {"prereg_sha256": PREREG_V23_SHA256, "config": asdict(cfg), "config_sha256": config_hash(cfg),
            "dry_run": a.dry_run, "source_commit": a.source_commit or None,
            "turn_models_sha256": sha256_file(a.turn_models), "start_models_sha256": sha256_file(a.start_models),
            "jobs": [job_key(j) for j in jobs], "advantage_moments": a.advantage_moments,
            "advantage_moments_doc": (json.loads(Path(a.advantage_moments).read_text())
                                      if a.advantage_moments else None),
            "timing_inputs": ({k: v for k, v in json.loads(Path(a.sizes).read_text())["timing"].items()
                               if k in ("scored_episode_seconds", "e3_decisions_per_episode")} if a.sizes else None)}
    return finalize(out, cfg, spec, a.dry_run, spec["advantage_moments_doc"], spec["timing_inputs"])


# --- pre-registration v23 (task 6.6; sample from task 6.5's pre-flight, notes/preflight.md) ---

# EXP-0130's 24 world-episodes (m6_stage0.stage0_seeds on EXP-0058 bar's train list), in its order
V23_WORLDS_12: tuple[tuple[str, int], ...] = (
    ("ws-atlas-v1-12-0005", 78907865), ("ws-atlas-v1-12-0094", 329380138), ("ws-atlas-v1-12-0139", 1722148477),
    ("ws-atlas-v1-12-0176", 434046227), ("ws-atlas-v1-12-0302", 1504978459), ("ws-atlas-v1-12-0321", 1658267042),
    ("ws-atlas-v1-12-0344", 1362234023), ("ws-atlas-v1-12-0365", 35744542), ("ws-atlas-v1-12-0392", 1170551273),
    ("ws-atlas-v1-12-0436", 1177397051), ("ws-m4-es-train-v1-12-0000", 1901237609),
    ("ws-m4-es-train-v1-12-0004", 1697262129), ("ws-m4-es-train-v1-12-0006", 884936205),
    ("ws-m4-es-train-v1-12-0008", 764830141), ("ws-m4-es-train-v1-12-0011", 1606396417),
    ("ws-m4-es-train-v1-12-0014", 226572137), ("ws-m4-es-train-v1-12-0017", 541812697),
    ("ws-m4-es-train-v1-12-0021", 987311617), ("ws-m4-es-train-v1-12-0023", 2093456601),
    ("ws-m4-es-train-v1-12-0025", 2859859), ("ws-m4-es-train-v1-12-0030", 13822738),
    ("ws-m4-es-train-v1-12-0033", 680765608), ("ws-m4-es-train-v1-12-0036", 1529919415),
    ("ws-m4-es-train-v1-12-0040", 1096523584))
# the first 3 of m6_stage0's 42-producer seeds (sizing.md: 3 world-episodes; supervisor ruling 3)
V23_WORLDS_42: tuple[tuple[str, int], ...] = (
    ("ws-atlas-v1-42-0000", 1568564090), ("ws-atlas-v1-42-0031", 95235004), ("ws-atlas-v1-42-0037", 659197871))
# the main world-episodes that get no second future
# (pattern refused by the fork rule: 5; scripted demand only, a resample changes nothing: 4)
V23_SF_EXCLUDED_12: tuple[tuple[str, int], ...] = (
    ("ws-atlas-v1-12-0321", 1658267042), ("ws-atlas-v1-12-0365", 35744542), ("ws-m4-es-train-v1-12-0014", 226572137),
    ("ws-m4-es-train-v1-12-0021", 987311617), ("ws-m4-es-train-v1-12-0033", 680765608),
    ("ws-atlas-v1-12-0005", 78907865), ("ws-atlas-v1-12-0094", 329380138), ("ws-atlas-v1-12-0176", 434046227),
    ("ws-m4-es-train-v1-12-0000", 1901237609))
# per main world-episode (pre-flight, config only): randomized consumers / consumers, pattern, drift j, shocked,
# fork rule accepts, a resample changes demand
V23_PREFLIGHT_12: dict[str, list[Any]] = {
    "ws-atlas-v1-12-0005|78907865": [0, 4, None, None, False, True, False],
    "ws-atlas-v1-12-0094|329380138": [0, 2, None, None, True, True, False],
    "ws-atlas-v1-12-0139|1722148477": [3, 3, "burst", None, False, True, True],
    "ws-atlas-v1-12-0176|434046227": [0, 3, None, None, False, True, False],
    "ws-atlas-v1-12-0302|1504978459": [19, 19, "burst", None, True, True, True],
    "ws-atlas-v1-12-0321|1658267042": [5, 5, "hit", None, False, False, False],
    "ws-atlas-v1-12-0344|1362234023": [19, 19, "burst", None, True, True, True],
    "ws-atlas-v1-12-0365|35744542": [5, 5, "switch", None, False, False, False],
    "ws-atlas-v1-12-0392|1170551273": [9, 9, None, 0.34, False, True, True],
    "ws-atlas-v1-12-0436|1177397051": [7, 7, None, 0.34, True, True, True],
    "ws-m4-es-train-v1-12-0000|1901237609": [0, 10, None, None, False, True, False],
    "ws-m4-es-train-v1-12-0004|1697262129": [12, 12, None, None, True, True, True],
    "ws-m4-es-train-v1-12-0006|884936205": [10, 10, None, 0.34, False, True, True],
    "ws-m4-es-train-v1-12-0008|764830141": [8, 8, "seasonal", None, True, True, True],
    "ws-m4-es-train-v1-12-0011|1606396417": [6, 6, "burst", None, False, True, True],
    "ws-m4-es-train-v1-12-0014|226572137": [9, 9, "switch", None, False, False, False],
    "ws-m4-es-train-v1-12-0017|541812697": [5, 5, None, None, True, True, True],
    "ws-m4-es-train-v1-12-0021|987311617": [13, 13, "hit", None, True, False, False],
    "ws-m4-es-train-v1-12-0023|2093456601": [3, 3, "burst", None, False, True, True],
    "ws-m4-es-train-v1-12-0025|2859859": [20, 20, None, None, True, True, True],
    "ws-m4-es-train-v1-12-0030|13822738": [9, 9, None, None, True, True, True],
    "ws-m4-es-train-v1-12-0033|680765608": [20, 20, "switch", None, False, False, False],
    "ws-m4-es-train-v1-12-0036|1529919415": [6, 6, "seasonal", None, True, True, True],
    "ws-m4-es-train-v1-12-0040|1096523584": [15, 15, "seasonal", None, True, True, True]}


# review ruling 1: the timing worlds (`timing_picks` on v23's jobs and EXP0130_EPISODE_SECONDS), frozen
V23_TIMING_PICKS: dict[str, list[list[Any]]] = {
    "main": [["ws-atlas-v1-12-0436", 1177397051], ["ws-m4-es-train-v1-12-0040", 1096523584]],
    "control": [["ws-m4-es-train-v1-12-0017", 541812697], ["ws-atlas-v1-12-0302", 1504978459]],
    "p42": [["ws-atlas-v1-42-0000", 1568564090]]}


def registered_audit_config() -> AuditConfig:
    """sizing.md's defaults and D8's thresholds with the pre-flight sample (v23's `config`)."""
    return AuditConfig(worlds_12=[list(x) for x in V23_WORLDS_12], worlds_42=[list(x) for x in V23_WORLDS_42],
                       sf_excluded_12=[list(x) for x in V23_SF_EXCLUDED_12])


SUPERVISOR_RULINGS_V23 = [
    "1. Routing alternative = the highest-ranked eligible producer other than the one the deployed orderer chose.",
    "2. Sizing charges the coordinated moves' matching single flips, their second future (share 0.4) and the "
    "census / per-segment base replays; the size rule then cuts mechanically.",
    "3. Where sizing.md and design.md conflict, sizing.md wins: training-policy subsample 3%; 42-producer sample "
    "3 world-episodes, quotas restore 7 / upgrade 7 / expand 6 + routing 20.",
    "4. Analysis: Hajek (stratum) weights; the probe is scored on the realised future (delta-1) of held-out "
    "worlds; >= 30 non-zero forks (and >= 2 worlds) to fit a probe, else the probe is untestable and the reading "
    "`inconclusive`; a headroom-type reading that holds on shocked worlds only is `inconclusive`; forks with a "
    "death in either branch (either future) are excluded from the deciding reading and reported with them "
    "included. The probe's 2 standard errors use the SE of the Hajek mean clustered by world-episode "
    "(G / (G - 1) small-sample factor); the per-fork SE is reported beside it.",
    "5. Infeasible = the decoded command equals the base's, or the decision falls in a producer outage.",
    "6. The pre-flight lists per world randomized consumers, pattern, drift, shocks, whether the fork rule "
    "accepts it and whether a resample changes demand (rows carry `sf_changed_demand`).",
    "7. (second ruling, on the 6.6 report) The second future keeps sizing.md's absolute counts (634 / 422 / 288) "
    "and the 250 floor, drawn only from the 15 world-episodes where the fork rule accepts the pattern AND a "
    "resample changes demand. The 4 scripted-only world-episodes get no second-future forks (identical futures "
    "agree in sign trivially); their single forks play the realised future, flagged `scripted_demand`, are "
    "reported (clairvoyant bound, D9) and never enter H1, sign agreement or the probes. Sizing.md's cost cuts "
    "follow mechanically from the measured timing; the hard stop is the experiment task's watchdog.",
    "8. (review rulings) Timing: each 12-producer arm on its median-cost and slowest forkable world-episode by "
    "EXP-0130's recorded per-episode time, costs scaled by (arm sample mean / world time), the larger estimate "
    "taken; the 42-producer arm keeps one world; the picks, scaling and recorded inputs are frozen here and "
    "written into timing.json.",
    "9. (review) Realised second-future forks per group are reported; below sf_floor a group reads inconclusive "
    "(below_floor). --mode size refuses a timing.json with inexact null forks. Every refusal exits 2.",
    "10. (review) The shocked-only guard turns a headroom reading inconclusive only when calm shows no headroom "
    "(calm H1 <= f_ref / 2 on >= 30 non-zero calm forks); fewer calm forks keep the pooled reading, flagged "
    "calm_underpowered. H1's decisions per episode over the 15 forkable episodes is reported beside the "
    "registered one. The probe's >= 2 worlds clause is approved.",
    "11. (user decision, 2026-11-27) The tranche is raised from 10 to 13.5 vCPU-h. Made after the timing seed "
    "(EXP-0133: a 12-producer fork costs about 3.3 s, about 1.6x sizing.md's assumed 2.0 s; at 10 vCPU-h every "
    "registered cut left the second future at 288 / 192 / 134, below the 250 floor, run false) and before any "
    "audit data. The user chose it from three options (raise the tranche / drop routing / stop). Nothing else "
    "changes: the floor, the cut order, the thresholds and the sample stay as registered.",
    "12. (user decision, 2026-11-27) The tranche is raised from 13.5 to 15.5 vCPU-h. Made after task 8.1's first "
    "launch aborted in setup (the env install printed nothing for 5 minutes and the watchdog killed it, billing "
    "1.56 vCPU-h with no job started; billed 2.47 in all), which left a retry outside the size rule (routing 202 "
    "< 250), and before any audit data. Nothing else changes; the rule applies mechanically from the new limit.",
    "13. (supervisor decision under the user's compute authority of 2026-11-27, 100 vCPU-h per day without "
    "confirmation) The tranche is raised from 15.5 to 25 vCPU-h, to cover a setup probe and a default-size audit. "
    "Made after two setup-only failures of task 8.1 (the env install on the cpu5c 16-vCPU pods: disk writes at "
    "about 2 MB/s, the torch unpack alone took more than 10 minutes; 5.35 vCPU-h billed in all, evidence in "
    "notes/tranche-ledger.md) and before any audit data. Nothing else changes; the size rule is re-run right "
    "before launch with the billed figure at that time."]


def registered_prereg_v23() -> dict[str, Any]:
    from . import m6_imitation as im

    return {
        "format": PREREG_FORMAT, "change": "add-rl-fork-audit", "task": "6.6 / 7.1 / 8.1 (stage 1, the fork audit)",
        "policy": "F40 + v15 turn heads through m6_onpolicy.deployed_policies, greedy; orderer EXP-0100's keyed draw "
                  "(DrawKey replicate 100 = EXP-0130 sibling 0)",
        "control": "EXP-0110 start_models.pt for both model files, default turns, gates only, every other main "
                   "world-episode (12)",
        "checkpoints_sha256": {"turn_models (EXP-0126 artifacts/models.pt)": TURN_MODELS_SHA256,
                               "start_models (EXP-0110 artifacts/start_models.pt)": START_MODELS_SHA256},
        "atlas_content_hash": im.REGISTERED_ATLAS_HASH,
        "training_dir": "EXP-0058-es-gradient-probe/bar (the 12-producer train list = m6_imitation._training)",
        "sample": {"worlds_12": [list(x) for x in V23_WORLDS_12], "worlds_42": [list(x) for x in V23_WORLDS_42],
                   "second_future_excluded_12": [list(x) for x in V23_SF_EXCLUDED_12],
                   "preflight_12_columns": ["randomized", "consumers", "pattern", "drift_j", "shocked",
                                            "fork_rule_accepts", "resample_changes_demand"],
                   "preflight_12": V23_PREFLIGHT_12,
                   "second_future_rule": "share x each sf class's singles over all 24 main world-episodes (sizing.md "
                                         "counts 634 / 422 / 288, floor 250), drawn by seeded hash rank only from "
                                         "the 15 world-episodes where the fork rule accepts the pattern and a "
                                         "resample changes demand; the 5 refused and 4 scripted-only ones get no "
                                         "second-future forks",
                   "scripted_demand": "single forks of the 4 scripted-only world-episodes play the realised future, "
                                      "flagged scripted_demand; reported (clairvoyant bound, D9) and never in H1, "
                                      "sign agreement or the probes",
                   "sampling": "stratified by class x (taken action, cycle tercile), equal allocation, uniform over "
                               "agents, without replacement; Hajek weight N / n; rng default_rng([sample_seed, "
                               "sha256(arm|world|episode)])"},
        "config": asdict(registered_audit_config()),
        "timing": {"rule": "each 12-producer arm (main, control) is timed on two forkable world-episodes of its own "
                           "sample: the median-cost one (index n // 2 of its forkable world-episodes sorted by "
                           "recorded time) and the slowest; the 42-producer arm on its first world-episode",
                   "scaling": "every measured seconds field x (the arm sample's recorded mean / that world's "
                              "recorded time); per arm the estimate takes the larger of its two scaled costs",
                   "recorded_source": EXP0130_EPISODE_ROWS, "recorded_sha256": EXP0130_EPISODE_ROWS_SHA256,
                   "recorded_statistic": "per world-episode, the mean of its 4 siblings' recorded seconds",
                   "recorded_seconds": EXP0130_EPISODE_SECONDS, "picks": V23_TIMING_PICKS,
                   "refusals": "--mode size refuses a timing.json whose null forks were not exact or that was not "
                               "timed on these picks (exit 2)"},
        "readings": {"nonzero": "|delta units| >= nonzero",
                     "H1": "sum over the group's classes of the Hajek mean over second-future forks of "
                           "delta2 * 1[delta1 > 0], times the class's feasible decisions per episode (census mean)",
                     "clairvoyant_bound": "the same with delta1 on the realised future; reported, never read",
                     "sign_agreement": "weighted share sign(delta1) = sign(delta2) among forks with |delta1|, "
                                       "|delta2| >= nonzero",
                     "probes": "local (own features) and global (+ mean / max pooled producer embeddings); ridge and "
                               "kNN, leave-one-world-out, hyper-parameters by grouped CV inside the training worlds; "
                               "rule change iff predicted delta > 0; passes iff Hajek mean realised delta1 > probe_se x "
                               "SE clustered by world-episode and per-episode gain >= probe_share x H1",
                     "table": {"exhausted": "H1 <= f_ref / 2, probes testable, no probe passes",
                               "hidden_headroom": "H1 > f_ref, sign agreement >= 0.7, the local probe passes",
                               "global_only": "H1 > f_ref, sign agreement >= 0.7, only the global probe passes",
                               "unstable": "H1 > f_ref, and sign agreement < 0.7 or (testable and no probe passes)",
                               "inconclusive": "anything else"},
                     "coordinated_only": "every group exhausted, coordinated H1 > f_ref, coordinated sign agreement "
                                         ">= 0.7",
                     "groups": {g: list(c) for g, c in READING_GROUPS.items()},
                     "deciding_rows": "main arm, 12 producers, single forks, status ok, no death flag, not "
                                      "scripted_demand",
                     "floor": "a group with fewer than sf_floor realised second-future forks (after the death and "
                              "scripted exclusions) reads inconclusive, flagged below_floor",
                     "regime_guard": "a headroom-type reading becomes inconclusive only when the calm subset shows "
                                     "no headroom: >= probe_min_nonzero non-zero (|delta1| >= nonzero) calm "
                                     "second-future forks and calm H1 <= f_ref / 2; fewer such forks keep the "
                                     "pooled reading, flagged calm_underpowered",
                     "reported": "H1 with decisions per episode over the 15 forkable main episodes beside the "
                                 "registered census mean over all 24; realised second-future forks per group"},
        "size_rule": {"steps": ["billed = (CPU-s / pod_workers + setup_seconds) x pod_workers / 3600 from the "
                                "timing seed at the default sizes",
                                "limit = (tranche - billed so far) / stop_factor",
                                "cut in order until it fits: training-policy subsample; fund-order + replenish "
                                "forks; the 42-producer sample; coordinated moves down to coord_min per episode; "
                                "one common factor on the single quotas (and so their second-future count)",
                                "never cut: null forks, control, second-future share",
                                "floor: each reading group >= sf_floor second-future forks, else the audit does "
                                "not run (exit 3) and the shortfall goes to the user",
                                "stop = min(stop_factor x estimate, tranche - billed so far)"]},
        "validity": ["null forks exact in units and reward (else invalid, exit 2)", "every planned fork has a row",
                     "every segment's base equals its census base", "train-split world-episodes only",
                     "the pinned pre-registration, the checkpoint SHA-256s, a 40-hex source commit"],
        "supervisor_rulings_2026_11_26": SUPERVISOR_RULINGS_V23,
    }


def freeze() -> str:
    from ..eval.provenance import sha256_file

    PREREG_V23_PATH.write_text(json.dumps(registered_prereg_v23(), indent=1, sort_keys=True) + "\n")
    return sha256_file(str(PREREG_V23_PATH))


def registered_config(dry_run: bool) -> AuditConfig:
    """The pinned v23's config for a real run; the defaults (sizing.md, D8) for a dry run."""
    if not dry_run:
        p = prereg_problems()
        if p:
            _refuse("not a valid real run (" + "; ".join(p) + "); pass --dry-run")
        return AuditConfig.from_dict(json.loads(PREREG_V23_PATH.read_text())["config"])
    return AuditConfig()


if __name__ == "__main__":
    sys.exit(main())
