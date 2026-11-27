"""The credit-horizon direction test (add-credit-horizon-test; design.md D1-D11).

Task 1.1 (this part): the gradient set (design.md D2). One job plays one world-episode's G = 4 siblings exploring
exactly as EXP-0130 (`m6_stage0c.rollout_job` with `heads="gates"`, λ full): F40 + v15 with only its trunk and
investment gates trainable, the gates Bernoulli(σ(logit / T)) at v9's temperatures, replenish and the turn heads
greedy and frozen, the orderer's keyed softmax draw, EXP-0110's Φ at full λ. Both roles' decisions are recorded in
the same rollouts: the gates by `m6_onpolicy.OnPolicy`, the orderer by `m6_mappo.RecordingPolicies.ordering` (the
same keyed draw as `m6_stage0b.ExplorePolicies.ordering`, which `OnPolicy` plays, plus the features and picks
`m6_mappo.orderer_logp` needs; tested to play identical episodes).

Per seed s, role and γ: g_s(γ) = (1 / G) Σ_siblings Σ_decisions A_t(γ) · ∇ log π(a) in the role's full parameter
space, A_t(γ) = E3's leave-one-out advantage on the γ-discounted return-to-go (`m6_stage0.advantages`), the
log-probability recomputed after the rollouts at the unstepped weights (`m6_onpolicy.decision_logp`,
`m6_mappo.orderer_logp`). The discounts share the rollouts and the per-cycle backward passes; only the advantage
weights differ.

Task 1.2: directions and matched steps (design.md D4, D5). Per role four unit directions: the mean of the per-seed
gradients at γ 0.5, 0.8 and 0.99, and one seeded random direction (`m6_power.direction`, as `m6_stage0c.perturbed`
draws it). A stepped model is θ0 + ε·d on the role's parameters (in memory only: an evaluation arm, never a
checkpoint, design.md D9). ε is found by `m6_stage0c.eps_for`'s bisection in log ε so that the mean per-decision
KL(π_θ0 ‖ π_θ0+ε·d) on a calibration set of the start's decisions equals the target (+0.1, +0.3, −0.3; the − side
is a bisection on −d), within 5%; a search that ends at its bound, or outside the tolerance, is void. Gates: the
KL of `m6_stage0c.mean_kl` (`m6_onpolicy.decision_kl` at EXP-0130's training temperatures); orderer: the KL of
the routing softmax of `m6_power.mean_kl`.

Task 1.3: the evaluation and job layer (design.md D6, D9; sizing.md). Two fresh world-episode lists on the training
set's 12-producer train worlds, each under a stage of its own (`world_space.episode_seeds` salts), checked against
each other and against every earlier stage's episodes as `m6_final_read.seed_problems` does. Every evaluation arm
plays `m6_onpolicy.deployed_policies` with the same `DrawKey` (base, the matched steps, one zero step per role that
must equal the base exactly; the tempered training policy on a paired subsample). Run phases on the pod: gradient
set → directions → step calibrations → evaluation arms, each task one file (resumable, pulled as it lands).
`--mode timing` times one of each piece with every vCPU busy; `--mode size` applies sizing.md's rule. The readings
and `--mode recompute` are task 1.4 (`collect` is the hook), the pre-registration 1.5.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from statistics import fmean
from typing import Any, NoReturn

import numpy as np
import torch

from . import m6_gnn as g
from . import m6_mappo as mp
from . import m6_onpolicy as op
from . import m6_power as pw
from . import m6_stage0 as s0

GAMMAS: tuple[float, ...] = (0.5, 0.8, 0.99)
ROLES: tuple[str, ...] = ("gates", "orderer")
SIBLINGS = s0.G_SIBLINGS
REPLICATE_BASE = s0.STAGE0_REPLICATE_BASE  # sibling i plays DrawKey replicate 100 + i, as EXP-0130
RNG_TAG = 24  # the exploration stream of this change (EXP-0130 used 44 under m6_stage0c)
NPZ_FORMAT = "m6-credit-horizon-grad-v1"

# EXP-0130's exploring policy (its calibration.json after `heads="gates"`): the gates at v9's temperatures
# (`m6_stage0b.TEMPS`), replenish greedy (σ_r = 0), the fund and accept turns greedy (`explore_turns=False`, so
# the turn temperatures are never read)
EXPLORE_TEMPS = op.Temps(replenish_sigma=0.0, explore_turns=False)

# design.md D4 / D5: the directions, the matched steps (sign, target mean per-decision KL) and the tolerance
DIRECTIONS: tuple[str, ...] = tuple(f"g{gm}" for gm in GAMMAS) + ("random",)
STEPS: tuple[tuple[int, float], ...] = ((+1, 0.1), (+1, 0.3), (-1, 0.3))
KL_TOLERANCE = 0.05  # |KL / target − 1| at the found ε
KL_DECISIONS = 600  # per role, as `m6_stage0c.KL_DECISIONS`
RANDOM_K = 0  # `m6_power.direction`'s index: for the gates, EXP-0130's direction k = 0
# the ε search (lo, hi, iterations) of `m6_stage0c.eps_for` (design.md D5), both roles
EPS_SEARCH: dict[str, tuple[float, float, int]] = {"gates": (1e-5, 1e3, 24), "orderer": (1e-5, 1e3, 24)}
_DIGEST_SKIP = frozenset({"logp", "old_lp"})  # the model's log-probabilities, not the decision

LogpFn = Callable[[Mapping[str, Any]], torch.Tensor]
KLFn = Callable[[float], float]


# --- models and parameters ---


def load_models(turn_models: str, replenish_models: str) -> tuple[op.F40Model, g.OrdererGNN]:
    """The F40 + v15 composite with only its trunk and investment gates trainable (EXP-0130's parameter set), and
    the orderer (all its parameters)."""
    model, om = op.load_start(turn_models, replenish_models)
    return model.gates_only(), om


def role_params(model: op.F40Model, om: g.OrdererGNN, role: str) -> list[torch.Tensor]:
    """The role's full parameter space: the gates' = the trainable parameters of the gates-only composite (F40's
    trunk and investment gates); the orderer's = every parameter of the orderer."""
    if role == "gates":
        return model.trainable()
    if role == "orderer":
        return list(om.parameters())
    raise ValueError(f"unknown role {role!r}")


def role_logp(model: op.F40Model, om: g.OrdererGNN, role: str, temps: op.Temps = EXPLORE_TEMPS) -> LogpFn:
    """The log-probability of one recorded decision of the role at the models' current weights."""
    if role == "gates":
        return lambda d: op.decision_logp(model, d, temps)[0]
    return lambda d: mp.orderer_logp(om, d["f"], d["picks"])[0]


# --- the exploring policy, both roles recorded ---


class GradientPolicy(op.OnPolicy):
    """`OnPolicy` (EXP-0130's tempered gates, greedy replenish and turns) whose routing is played by
    `m6_mappo.RecordingPolicies.ordering`: the same keyed softmax draw, recording each stream decision's
    features and picks. The keyed draw consumes no generator draw, so the producer's stream is unchanged."""

    def __init__(self, model: op.F40Model, om: g.OrdererGNN, rng: np.random.Generator,
                 temps: op.Temps = EXPLORE_TEMPS) -> None:
        super().__init__(model, model, om, rng, temps)
        self._orec = mp.RecordingPolicies(model.pm, om, mp.ActorExtras(s0.INIT_LOG_STD), rng)

    def ordering(self, env: Any, agent: str) -> np.ndarray:
        act = self._orec.ordering(env, agent)
        self._orec.cycle_inputs.clear()  # the critic's inputs: unused here
        return act

    @property
    def orderer_decisions(self) -> list[dict]:
        return self._orec.decisions


def _int_digest(*parts: Any) -> int:
    return int.from_bytes(hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()[:8], "big")


def sibling_rng(job: Mapping[str, Any], sibling: int) -> np.random.Generator:
    """The exploration draws of one sibling: keyed by the world as well as the episode seed."""
    return np.random.default_rng([s0.PROJ_SEED, RNG_TAG, _int_digest(job["world"]), int(job["episode"]) % (1 << 31),
                                  int(sibling)])


def _env_tracker(job: Mapping[str, Any]) -> tuple[Any, Any]:
    """The M6 turn env (keyed draws) with EXP-0130's potential tracker (`m6_stage0c._env_tracker`)."""
    from ..env.potential import PotentialTracker, PotentialWeights

    env = op.turn_env(dict(job))
    tr = PotentialTracker(PotentialWeights(**job["weights"]))
    tr.attach(env)
    return env, tr


def play_sibling(job: Mapping[str, Any], sibling: int, model: op.F40Model, om: g.OrdererGNN,
                 temps: op.Temps = EXPLORE_TEMPS) -> dict[str, Any]:
    """One sibling episode: per-cycle rewards (Φ, `unit_scale`), units, death, both roles' decisions."""
    from ..eval.runner import run_episode

    jj = {**job, "replicate": int(job.get("replicate_base", REPLICATE_BASE)) + sibling}
    env, tr = _env_tracker(jj)
    pol = GradientPolicy(model, om, sibling_rng(job, sibling), temps)
    t0 = time.perf_counter()
    run_episode(env, pol.producing, pol.ordering, seed=jj["episode"], action_seed=None,
                fund_policy=pol.fund, accept_policy=pol.accept)
    secs = time.perf_counter() - t0
    kinds = {d["kind"] for d in pol.decisions}
    if kinds - {"prod"}:
        raise RuntimeError(f"the turns explored ({sorted(kinds)}): not EXP-0130's gates-only policy")
    return {"sibling": sibling, "rewards": [float(x) for x in tr.rewards(float(job["unit_scale"]))],
            "units": float(tr.totals()["units"]), "dead": bool(env.episode_stats["dead"]), "seconds": secs,
            "decisions": {"gates": pol.decisions, "orderer": pol.orderer_decisions},
            "counts": pol.counts}


def play_seed(job: Mapping[str, Any], model: op.F40Model, om: g.OrdererGNN,
              temps: op.Temps = EXPLORE_TEMPS) -> list[dict[str, Any]]:
    """The G siblings of one world-episode, in sibling order."""
    return [play_sibling(job, i, model, om, temps) for i in range(SIBLINGS)]


# --- advantages and gradients ---


def seed_advantages(sibs: Sequence[Mapping[str, Any]], gammas: Sequence[float] = GAMMAS) -> list[list[np.ndarray]]:
    """[γ][sibling] the per-cycle E3 advantage A_t(γ) (`m6_stage0.advantages`; zero past the shortest sibling)."""
    seeds = {"s": [{"rewards": list(s["rewards"])} for s in sibs]}
    return [s0.advantages(seeds, "E3", float(gm))["s"] for gm in gammas]


def _flat(grads: Sequence[torch.Tensor | None], params: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1) for x, p in zip(grads, params)])


def weighted_score(decisions: Sequence[Mapping[str, Any]], logp: LogpFn, params: Sequence[torch.Tensor],
                   weights: np.ndarray) -> np.ndarray:
    """Σ_t weights[t, :] ⊗ ∇ Σ_{decisions d at cycle t} log π(a_d), shape (len(weights[0]), P), float64: one
    forward pass per decision and one backward pass per cycle, shared by every column of `weights` (one column
    per discount).
    Decisions at a cycle without a weight row (past the sibling's rewards) carry no weight, as `m6_stage0b._load`."""
    n_cycles, k = weights.shape
    out = np.zeros((k, sum(p.numel() for p in params)), np.float64)
    by: dict[int, list[Mapping[str, Any]]] = {}
    for d in decisions:
        c = int(d["cycle"])
        if 0 <= c < n_cycles:
            by.setdefault(c, []).append(d)
    for c in sorted(by):
        w = weights[c]
        if not np.any(w):
            continue
        lp = sum((logp(d) for d in by[c]), torch.zeros(()))
        if not lp.requires_grad:  # e.g. every stream decision of the cycle had one eligible producer
            continue
        v = _flat(torch.autograd.grad(lp, list(params), allow_unused=True), params).double().numpy()
        out += np.outer(w, v)
    return out


def seed_gradients(sibs: Sequence[Mapping[str, Any]], model: op.F40Model, om: g.OrdererGNN,
                   gammas: Sequence[float] = GAMMAS, temps: op.Temps = EXPLORE_TEMPS
                   ) -> dict[str, np.ndarray]:
    """Per role, (len(gammas), P): g_s(γ) = (1 / G) Σ_i Σ_t A_i,t(γ) ∇ log π (design.md D2) at the current
    (unstepped) weights."""
    if len(sibs) != SIBLINGS:
        raise ValueError(f"{len(sibs)} siblings, E3 needs {SIBLINGS}")
    adv = seed_advantages(sibs, gammas)
    out = {}
    for role in ROLES:
        params = role_params(model, om, role)
        logp = role_logp(model, om, role, temps)
        acc = np.zeros((len(gammas), sum(p.numel() for p in params)), np.float64)
        for i, s in enumerate(sibs):
            w = np.stack([adv[k][i] for k in range(len(gammas))], 1)  # (cycles, discounts)
            acc += weighted_score(s["decisions"][role], logp, params, w)
        out[role] = acc / SIBLINGS
    return out


# --- the job ---


_MODELS: dict[tuple[str, str], tuple[op.F40Model, g.OrdererGNN]] = {}


def _models(job: Mapping[str, Any]) -> tuple[op.F40Model, g.OrdererGNN]:
    key = (str(job["turn_models"]), str(job["replenish_models"]))
    if key not in _MODELS:
        _MODELS[key] = load_models(*key)
    return _MODELS[key]


def npz_path(job: Mapping[str, Any]) -> Path:
    return Path(job["npz_dir"]) / f"grad_{job['world']}_{job['episode']}.npz"


def save_npz(path: Path, job: Mapping[str, Any], sibs: Sequence[Mapping[str, Any]],
             grads: Mapping[str, np.ndarray], gammas: Sequence[float]) -> None:
    """One seed's gradients and every sibling's per-cycle rewards (layout in notes/1.1.md)."""
    t_max = max(len(s["rewards"]) for s in sibs)
    rewards = np.full((len(sibs), t_max), np.nan)
    for i, s in enumerate(sibs):
        rewards[i, :len(s["rewards"])] = s["rewards"]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, format=np.asarray(NPZ_FORMAT), world=np.asarray(str(job["world"])),
             episode=np.asarray(int(job["episode"])), gammas=np.asarray(gammas, np.float64),
             roles=np.asarray(ROLES), **{f"{r}_grad": grads[r] for r in ROLES},
             rewards=rewards, cycles=np.asarray([len(s["rewards"]) for s in sibs], np.int32),
             units=np.asarray([s["units"] for s in sibs], np.float64),
             dead=np.asarray([s["dead"] for s in sibs], bool),
             decisions=np.asarray([[len(s["decisions"][r]) for r in ROLES] for s in sibs], np.int32))


def load_npz(path: str | Path) -> dict[str, Any]:
    z = np.load(path)
    if str(z["format"]) != NPZ_FORMAT:
        raise ValueError(f"{path}: not an {NPZ_FORMAT} file")
    cyc = z["cycles"]
    return {"world": str(z["world"]), "episode": int(z["episode"]), "gammas": tuple(float(x) for x in z["gammas"]),
            "grads": {r: z[f"{r}_grad"] for r in ROLES},
            "rewards": [z["rewards"][i, :int(c)].tolist() for i, c in enumerate(cyc)],
            "units": z["units"].tolist(), "dead": z["dead"].tolist(), "decisions": z["decisions"]}


def gradient_job(job: Mapping[str, Any], gammas: Sequence[float] = GAMMAS) -> dict[str, Any]:
    """One seed of the gradient set: play its siblings, compute every role's gradient at every discount from
    those rollouts, write the npz, return the row. `job`: a turn-env world-episode job (`m6_turn_imitation._jobs`)
    plus `turn_models`, `replenish_models`, `weights` (`reward_weights`), `unit_scale`, `npz_dir`."""
    torch.set_num_threads(1)
    model, om = _models(job)
    t0 = time.perf_counter()
    sibs = play_seed(job, model, om)
    t_play = time.perf_counter() - t0
    t1 = time.perf_counter()
    grads = seed_gradients(sibs, model, om, gammas)
    t_grad = time.perf_counter() - t1
    path = npz_path(job)
    save_npz(path, job, sibs, grads, gammas)
    return {"seed": f"{job['world']}|{job['episode']}", "world": job["world"], "episode": int(job["episode"]),
            "gammas": list(gammas), "npz": str(path),
            "rewards": [s["rewards"] for s in sibs], "units": [s["units"] for s in sibs],
            "dead": [s["dead"] for s in sibs],
            "decisions": {r: [len(s["decisions"][r]) for s in sibs] for r in ROLES},
            "gate_flips": [sum(s["counts"]["gate_flips"][0] for s in sibs),
                           sum(s["counts"]["gate_flips"][1] for s in sibs)],
            "grad_norm": {r: [float(np.linalg.norm(x)) for x in grads[r]] for r in ROLES},
            "seconds": {"play": t_play, "gradients": t_grad, "per_sibling": [s["seconds"] for s in sibs]}}


def reward_weights(cal: Mapping[str, Any], horizon: int, size: int = 12) -> dict[str, float]:
    """EXP-0130's Φ weights: EXP-0110's calibration at full λ (`m6_stage0c.run` with `lambda_scale=1.0`)."""
    c = cal["per_size"][str(size)]
    return {"lam": float(c["lambda"]), "mu": float(c["mu"]), "x": float(cal["x"]), "y": float(cal["y"]),
            "nu": float(horizon)}


def unit_scale(cal: Mapping[str, Any], job: Mapping[str, Any]) -> float:
    """horizon / the world-episode's EXP-0110 bar (`m6_stage0c.run`)."""
    return float(job["horizon"]) / float(cal["bar"][f"{job['world']}|{job['episode']}"])


# --- directions (design.md D4) ---


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float64)
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n == 0.0:
        raise ValueError("a direction needs a finite, non-zero vector")
    return v / n


def mean_gradients(seeds: Sequence[Mapping[str, Any]], role: str) -> tuple[tuple[float, ...], np.ndarray]:
    """(the discounts, (len(gammas), P)): the mean over seeds of g_s(γ); `seeds` = `load_npz` dicts."""
    if not seeds:
        raise ValueError("no seeds")
    gammas = tuple(seeds[0]["gammas"])
    if any(tuple(s["gammas"]) != gammas for s in seeds):
        raise ValueError("the seeds' gradients were taken at different discounts")
    return gammas, np.mean([np.asarray(s["grads"][role], np.float64) for s in seeds], axis=0)


def random_direction(n: int, role: str, k: int = RANDOM_K) -> np.ndarray:
    """`m6_power.direction` (the gates under its "producer" seed, as `m6_stage0c.perturbed`), drawn in float32
    whatever the default dtype (a float64 default would draw other numbers), renormalised in float64."""
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        u = pw.direction(n, "producer" if role == "gates" else role, k)
    finally:
        torch.set_default_dtype(prev)
    return _unit(u.double().numpy())


def directions(seeds: Sequence[Mapping[str, Any]], model: op.F40Model, om: g.OrdererGNN, role: str,
               k: int = RANDOM_K) -> dict[str, np.ndarray]:
    """The role's four unit directions (float64, `role_params` order): `g<γ>` = the mean per-seed gradient at γ,
    `random` = `random_direction`."""
    n = sum(p.numel() for p in role_params(model, om, role))
    gammas, mean = mean_gradients(seeds, role)
    if tuple(gammas) != GAMMAS:
        raise ValueError(f"discounts {gammas}, the design reads {GAMMAS}")
    if mean.shape[1] != n:
        raise ValueError(f"{role}: gradients of {mean.shape[1]} parameters, the model has {n}")
    out = {f"g{gm}": _unit(mean[i]) for i, gm in enumerate(gammas)}
    out["random"] = random_direction(n, role, k)
    return out


# --- stepped models (design.md D5; evaluation arms, never saved, D9) ---


def step_tensors(params: Sequence[torch.Tensor], d: np.ndarray, eps: float) -> list[torch.Tensor]:
    """δ = ε·d per parameter, taken in float64 and rounded once to the parameter's dtype. Negation is exact in
    both steps, so δ(−ε) = −δ(ε) bit for bit."""
    n = sum(p.numel() for p in params)
    if d.shape != (n,):
        raise ValueError(f"direction of shape {d.shape}, the role has {n} parameters")
    out, i = [], 0
    for p in params:
        out.append(torch.from_numpy(eps * d[i:i + p.numel()]).to(p.dtype).view_as(p))
        i += p.numel()
    return out


def _set_step(dst: Sequence[torch.Tensor], src: Sequence[torch.Tensor], d: np.ndarray, eps: float) -> None:
    """dst = src + δ(ε) (dst = src exactly at ε = 0)."""
    with torch.no_grad():
        if eps == 0.0:
            for p, p0 in zip(dst, src):
                p.copy_(p0)
            return
        for p, p0, dp in zip(dst, src, step_tensors(src, d, eps)):
            p.copy_(p0 + dp)


def stepped(model: op.F40Model, om: g.OrdererGNN, role: str, d: np.ndarray, eps: float
            ) -> tuple[op.F40Model, g.OrdererGNN]:
    """(model, om) with the role's parameters moved to θ0 + ε·d (ε signed); the role's network is a copy, the other
    role's is the same object, unchanged. In memory only: never written where a run could load it (D9)."""
    if role == "gates":
        m1, o1 = copy.deepcopy(model), om
    elif role == "orderer":
        m1, o1 = model, copy.deepcopy(om)
    else:
        raise ValueError(f"unknown role {role!r}")
    _set_step(role_params(m1, o1, role), [p.detach() for p in role_params(model, om, role)], d, float(eps))
    return m1, o1


# --- the calibration set and the KL (design.md D5) ---


def calibration_set(decisions: Sequence[Mapping[str, Any]], n: int = KL_DECISIONS) -> list[Mapping[str, Any]]:
    """Every k-th decision, at most n (`m6_stage0c.start_decisions`'s rule)."""
    step = max(1, len(decisions) // n)
    return list(decisions[::step][:n])


def start_decisions(jobs: Sequence[Mapping[str, Any]], model: op.F40Model, om: g.OrdererGNN,
                    n: int = KL_DECISIONS, temps: op.Temps = EXPLORE_TEMPS) -> dict[str, list[Mapping[str, Any]]]:
    """Per role, the calibration set: the start's decisions on the jobs' sibling 0 (the gradient set's own
    exploring episode at the training temperatures), every k-th kept, at most n."""
    decs: dict[str, list[Mapping[str, Any]]] = {r: [] for r in ROLES}
    for j in jobs:
        sib = play_sibling(j, 0, model, om, temps)
        for r in ROLES:
            decs[r] += sib["decisions"][r]
    return {r: calibration_set(decs[r], n) for r in ROLES}


def _routing_kl(a: Sequence[torch.Tensor], b: Sequence[torch.Tensor]) -> float:
    """Σ over a stream decision's slots with >= 2 eligible of KL(softmax(a) ‖ softmax(b)) (`m6_power.mean_kl`)."""
    tot = 0.0
    for x, y in zip(a, b):
        if x.shape[0] > 1:
            lx, ly = torch.log_softmax(x, 0), torch.log_softmax(y, 0)
            tot += float((lx.exp() * (lx - ly)).sum())
    return tot


def _feed(h: Any, x: Any) -> None:
    """A canonical byte stream of a decision's contents (arrays by dtype, shape and bytes; mappings by sorted key)."""
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        h.update(f"a{x.dtype.str}{x.shape}".encode())
        h.update(np.ascontiguousarray(x).tobytes())
    elif isinstance(x, Mapping):
        h.update(b"{")
        for k in sorted(x, key=str):
            if k not in _DIGEST_SKIP:
                h.update(f"{k!s}:".encode())
                _feed(h, x[k])
        h.update(b"}")
    elif isinstance(x, (list, tuple)):
        h.update(b"[")
        for v in x:
            _feed(h, v)
        h.update(b"]")
    else:
        h.update(f"{type(x).__name__}={x!r};".encode())


def calibration_digest(role: str, decisions: Sequence[Mapping[str, Any]], temps: op.Temps = EXPLORE_TEMPS) -> str:
    """sha256 of the role, its KL temperatures (gates) and every calibration decision's contents (features, cycle,
    agent, sampled action; not the recorded log-probabilities). Steps of one role are matched only on one set
    (design.md D5): 1.3 / 1.4 refuse a role whose rows carry more than one digest."""
    h = hashlib.sha256(f"{role}|{len(decisions)}|".encode())
    if role == "gates":
        h.update(repr(temps).encode())
    for d in decisions:
        _feed(h, d)
    return h.hexdigest()


class KLProbe:
    """Mean per-decision KL(π_θ0 ‖ π_θ0+ε·d) of one role on a calibration set. The base outputs are computed once;
    one working copy of the role's network is reset to θ0 + δ(ε) per call (the values `stepped` builds). `digest`
    identifies the set (`calibration_digest`)."""

    def __init__(self, model: op.F40Model, om: g.OrdererGNN, role: str, decisions: Sequence[Mapping[str, Any]],
                 temps: op.Temps = EXPLORE_TEMPS) -> None:
        if not decisions:
            raise ValueError("an empty calibration set")
        self.role, self.decisions, self.temps = role, list(decisions), temps
        self.digest = calibration_digest(role, self.decisions, temps)
        self.params0 = [p.detach().clone() for p in role_params(model, om, role)]
        self.model, self.om = stepped(model, om, role, np.zeros(sum(p.numel() for p in self.params0)), 0.0)
        self.params = role_params(self.model, self.om, role)
        with torch.no_grad():
            self.base = [self._out(d) for d in self.decisions]
        self.calls = 0

    def _out(self, d: Mapping[str, Any]) -> Any:
        if self.role == "gates":
            return op.decision_logp(self.model, d, self.temps)[1]
        return self.om(d["f"])

    def __call__(self, d: np.ndarray, eps: float) -> float:
        self.calls += 1
        _set_step(self.params, self.params0, d, float(eps))
        kls = []
        with torch.no_grad():
            for dec, b in zip(self.decisions, self.base):
                out = self._out(dec)
                kls.append(float(op.decision_kl(b, out, dec, self.temps)) if self.role == "gates"
                           else _routing_kl(b, out))
        return float(np.mean(kls))


def bisect_eps(kl: KLFn, target: float, search: tuple[float, float, int],
               tolerance: float = KL_TOLERANCE) -> dict[str, Any]:
    """`m6_stage0c.eps_for`'s bisection in log ε for kl(ε) = target over [lo, hi], a fixed number of halvings.
    Void when the search ends at either bound (the target is not reached inside it) or |kl(ε) / target − 1| >
    tolerance (kl not monotone or not continuous there)."""
    lo0, hi0, iters = search
    lo, hi = lo0, hi0
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        if kl(mid) > target:
            hi = mid
        else:
            lo = mid
    eps = math.sqrt(lo * hi)
    k = kl(eps)
    reason = ("upper_bound" if hi >= hi0 else "lower_bound" if lo <= lo0
              else "tolerance" if abs(k / target - 1.0) > tolerance else None)
    return {"eps": eps, "kl": k, "target": target, "iterations": iters, "kl_evaluations": iters + 1,
            "at_bound": reason in ("upper_bound", "lower_bound"), "void": reason is not None, "void_reason": reason}


def eps_for(model: op.F40Model, om: g.OrdererGNN, role: str, d: np.ndarray, sign: int, target: float,
            decisions: Sequence[Mapping[str, Any]] | KLProbe, temps: op.Temps = EXPLORE_TEMPS) -> dict[str, Any]:
    """The matched step along sign·d (D5): ε > 0 with mean per-decision KL = target on the calibration set; the
    arm plays `stepped(model, om, role, d, sign * eps)`. Pass a `KLProbe` to share its base outputs across steps."""
    if sign not in (1, -1):
        raise ValueError(f"sign {sign}")
    probe = decisions if isinstance(decisions, KLProbe) else KLProbe(model, om, role, decisions, temps)
    if probe.role != role:
        raise ValueError(f"a {probe.role} probe for role {role}")
    t0 = time.perf_counter()
    out = bisect_eps(lambda e: probe(d, sign * e), float(target), EPS_SEARCH[role])
    return {"role": role, "sign": sign, **out, "step": sign * out["eps"], "calibration_digest": probe.digest,
            "calibration_decisions": len(probe.decisions), "seconds": time.perf_counter() - t0}


# === task 1.3: the evaluation and job layer (design.md D6, D9; sizing.md) ===

TAG = "add-credit-horizon-test"
GRAD_STAGE = "m6-credit-horizon-grad"  # episode-seed salt of the gradient set (D2)
EVAL_STAGE = "m6-credit-horizon-eval"  # of the evaluation set (D6)
TIMING_STAGE = "m6-credit-horizon-timing"  # of the timing seed (task 2.1)
DRY_SUFFIX = "-dry"  # a dry run plays its own salts: the registered stages stay unplayed until the real run
EARLIER_DEPTH = 64  # each earlier stage's first 64 episodes per world (every M6 stage used <= 8)
TEMPERED_RNG_TAG = 25  # the tempered subsample's exploration stream (the gradient set's is RNG_TAG)
TIMING_WORLD_EPISODES = 5  # one gradient seed + 4 evaluation episodes (tasks.md 2.1)
TIMING_DIRECTION = "g0.8"  # the timing seed's stepped arms and calibrations: + KL 0.3 along g0.8
PREREG_V24_PATH = Path(__file__).resolve().parent / "registry" / "m6_prereg_v24.json"
PREREG_V24_SHA256: str | None = None  # task 1.5 freezes v24 and pins it here
PREREG_FORMAT = "m6-prereg-v24"
CALIBRATION_SHA256 = "d253502e9db5aa9646a2b27c49b820ebe4b78a4ce98799b161599711ec867330"  # EXP-0110 calibration.json
TRAINING_WORLDS_HASH = "02abf7f7e247a4e68cc56460cd6ce9a0c335f2fd5af2454dcbfc0049295109d9"  # EXP-0058 bar content hash
ZERO_SIGNATURE = ("units", "env_units", "reward", "rewards_digest", "r_start", "r_end", "holding", "dead", "cycles",
                  "starve_share", "fill_digest", "demand_digest", "shock_digest", "params_digest", "actions_digest")
TURNS: tuple[str, ...] = ("fund", "accept")


class Refused(ValueError):
    """A run the layer must not start (D9)."""


def _refuse(msg: str) -> NoReturn:
    """Every refusal exits with status 2 (as m6_fork_audit)."""
    print(f"[credit_horizon] refused: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(2)


# --- the registered sizes (sizing.md defaults; v24 freezes them, sizes.json cuts them) ---


@dataclass
class CHConfig:
    """Every number the run's shape or its size depends on. Defaults = design.md D2 / D5 / D6, sizing.md."""

    grad_episodes: int = 48
    eval_episodes: int = 192
    zero_episodes: int = 8  # the first 8 evaluation episodes
    tempered_episodes: int = 48  # the first 48 evaluation episodes
    tempered: bool = True  # the reported subsample (sizing.md cut 1)
    minus_arms: bool = True  # the − 0.3 arms (cut 2)
    random_plus01: bool = True  # the random direction's + 0.1 arm (cut 3)
    roles: list[str] = field(default_factory=lambda: list(ROLES))
    directions: list[str] = field(default_factory=lambda: list(DIRECTIONS))
    steps: list[list[Any]] = field(default_factory=lambda: [list(s) for s in STEPS])
    tempered_target: float = 0.3
    zero_direction: str = "random"
    calibration_seeds: int = 2  # the calibration set: sibling 0 of the first 2 gradient seeds (notes/1.2.md)
    kl_decisions: int = KL_DECISIONS
    sample_seed: int = 2026112701  # the order of the worlds in each list
    horizon: int = 100
    eval_replicate: int = REPLICATE_BASE  # every arm's DrawKey replicate
    # sizing.md's rule
    tranche_vcpu_h: float = 30.0
    stop_factor: float = 1.5
    eval_floor: int = 128
    grad_floor: int = 48
    pod_workers: int = 32
    setup_seconds: float = 240.0

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "CHConfig":
        extra = sorted(set(d) - set(cls.__dataclass_fields__))
        if extra:
            raise ValueError(f"unknown config keys {extra}")
        return cls(**{k: copy.deepcopy(v) for k, v in d.items()})


def config_hash(cfg: CHConfig) -> str:
    return hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()


def _sign_str(sign: int) -> str:
    return "+" if sign > 0 else "-"


def arm_id(role: str, direction: str, sign: int, target: float) -> str:
    return f"{role}:{direction}:{_sign_str(sign)}{target:g}"


def calibrations(cfg: CHConfig) -> list[dict[str, Any]]:
    """The matched steps the run needs (D5): every played arm's, and + `tempered_target` of every direction when
    the tempered subsample runs."""
    out: dict[str, dict[str, Any]] = {}
    for a in stepped_arms(cfg):
        out[a["arm"]] = {k: a[k] for k in ("arm", "role", "direction", "sign", "target")}
    if cfg.tempered:
        for r in cfg.roles:
            for dn in cfg.directions:
                k = arm_id(r, dn, 1, cfg.tempered_target)
                out.setdefault(k, {"arm": k, "role": r, "direction": dn, "sign": 1, "target": cfg.tempered_target})
    return list(out.values())


def stepped_arms(cfg: CHConfig) -> list[dict[str, Any]]:
    """D6's stepped arms in the registered order (role, direction, step) after the size rule's cuts."""
    out = []
    for r in cfg.roles:
        for dn in cfg.directions:
            for sign, target in cfg.steps:
                sign, target = int(sign), float(target)
                if sign < 0 and not cfg.minus_arms:
                    continue
                if dn == "random" and sign > 0 and target == 0.1 and not cfg.random_plus01:
                    continue
                out.append({"arm": arm_id(r, dn, sign, target), "kind": "stepped", "role": r, "direction": dn,
                            "sign": sign, "target": target})
    return out


def episode_arms(cfg: CHConfig, index: int, steps: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Every arm the evaluation episode at `index` plays: the base, the non-void stepped arms, the zero steps
    (first `zero_episodes`), the tempered base and its + steps (first `tempered_episodes`). `steps` = the
    calibrated steps by arm id (steps.json)."""
    out: list[dict[str, Any]] = [{"arm": "base", "kind": "base", "role": None}]
    for a in stepped_arms(cfg):
        s = steps[a["arm"]]
        if not s["void"]:
            out.append({**a, "step": float(s["step"])})
    if index < cfg.zero_episodes:
        out += [{"arm": f"zero:{r}", "kind": "zero", "role": r, "direction": cfg.zero_direction, "step": 0.0}
                for r in cfg.roles]
    if cfg.tempered and index < cfg.tempered_episodes:
        out.append({"arm": "tempered:base", "kind": "tempered", "role": None})
        for r in cfg.roles:
            for dn in cfg.directions:
                k = arm_id(r, dn, 1, cfg.tempered_target)
                if not steps[k]["void"]:
                    out.append({"arm": f"tempered:{k}", "kind": "tempered", "role": r, "direction": dn, "sign": 1,
                                "target": cfg.tempered_target, "step": float(steps[k]["step"])})
    return out


# --- the fresh world-episode lists (D6) and their checks (D9) ---


def stage_names(dry_run: bool) -> dict[str, str]:
    s = DRY_SUFFIX if dry_run else ""
    return {"grad": GRAD_STAGE + s, "eval": EVAL_STAGE + s, "timing": TIMING_STAGE + s}


def earlier_stages() -> tuple[str, ...]:
    """Every episode-seed stage an earlier run played on a world (atlas screen "" and confirm, M4's training and
    validation salts, M5's held-out, every M6 stage); `m6-turn-imit-v15-closed-loop` was passed to
    `m6_turn_closed_loop --stage` (EXP-0126's spec.json) and lives in no constant."""
    from ..eval.atlas import CONFIRM_STAGE
    from . import m6_drain as dr
    from . import m6_f40_confirm as fc
    from . import m6_final_read as fr
    from . import m6_imitation as im
    from . import m6_turn_closed_loop as tc
    from . import m6_turn_imitation as ti
    from .order_es_validate import VALIDATION_STAGE
    from .order_es_worlds import TRAIN_STAGE
    from .producer_read import HELDOUT_STAGE

    names = ("", CONFIRM_STAGE, TRAIN_STAGE, VALIDATION_STAGE, HELDOUT_STAGE, im.COLLECT_42["stage"],
             im.CHECK_42["stage"], dr.DRAIN_STAGE, fc.STAGE, tc.STAGE, "m6-turn-imit-v15-closed-loop",
             ti.CFG["heldout"]["stage"], ti.CFG["r42"]["stage"], fr.FINAL_STAGE, fr.ABANDONED_STAGE,
             fr.TIMING_STAGE)
    return tuple(dict.fromkeys(names))


def _rank(seed: int, tag: str, world: str) -> str:
    return hashlib.sha256(f"{seed}|{tag}|{world}".encode()).hexdigest()


def round_robin(worlds: Sequence[str], stage: str, n: int, seed: int, tag: str) -> list[list[Any]]:
    """n world-episodes of `stage`: the worlds in a seeded order, episode j of every world before episode j + 1 of
    any, so any prefix spreads over the worlds (sizing.md's cut of the evaluation set keeps a prefix)."""
    from ..eval.world_space import episode_seeds

    if n <= 0:
        return []
    if not worlds:
        raise ValueError("no worlds")
    order = sorted(set(worlds), key=lambda w: (_rank(seed, tag, w), w))
    per = -(-n // len(order))
    seeds = {w: episode_seeds(w, per, stage) for w in order}
    return [[w, int(seeds[w][j])] for j in range(per) for w in order][:n]


def fresh_lists(worlds: Sequence[str], cfg: CHConfig, dry_run: bool = False) -> dict[str, list[list[Any]]]:
    """{"grad": the gradient set, "eval": the evaluation set}, each [world, episode] in play order."""
    st = stage_names(dry_run)
    return {"grad": round_robin(worlds, st["grad"], cfg.grad_episodes, cfg.sample_seed, "grad"),
            "eval": round_robin(worlds, st["eval"], cfg.eval_episodes, cfg.sample_seed, "eval")}


def timing_list(costs: Mapping[str, float], worlds: Sequence[str], dry_run: bool = False
                ) -> tuple[list[list[Any]], float]:
    """(the timing seed's 5 world-episodes, the cost scale): the worlds whose recorded cost (training_worlds.json
    `cost_s`) is nearest the train worlds' mean, one episode of the timing stage each; scale = that mean / the
    picks' mean (timing.json's seconds are multiplied by it)."""
    from ..eval.world_space import episode_seeds

    mean = fmean(float(costs[w]) for w in worlds)
    picks = sorted(set(worlds), key=lambda w: (abs(float(costs[w]) - mean), w))[:TIMING_WORLD_EPISODES]
    stage = stage_names(dry_run)["timing"]
    return ([[w, int(episode_seeds(w, 1, stage)[0])] for w in picks],
            mean / fmean(float(costs[w]) for w in picks))


def seed_problems(lists: Mapping[str, Sequence[Sequence[Any]]], earlier: Sequence[str],
                  depth: int = EARLIER_DEPTH) -> list[str]:
    """A duplicate inside a list, a world-episode in two lists, or one an earlier stage played (its first `depth`
    episodes per world, as `m6_final_read.seed_problems`) refuses the run, naming the episodes."""
    from ..eval.world_space import episode_seeds

    out = []
    sets = {name: [(str(w), int(e)) for w, e in xs] for name, xs in lists.items()}
    for name, xs in sets.items():
        dup = sorted({x for x in xs if xs.count(x) > 1})
        if dup:
            out.append(f"{name}: duplicate world-episodes {dup[:3]}")
    names = sorted(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = sorted(set(sets[a]) & set(sets[b]))
            if both:
                out.append(f"the {a} and {b} sets overlap on {len(both)} world-episodes (first: {both[0]})")
    prior: dict[str, dict[int, str]] = {}
    for name in names:
        for w, e in sets[name]:
            if w not in prior:
                prior[w] = {}
                for st in earlier:
                    for x in episode_seeds(w, depth, st):
                        prior[w].setdefault(int(x), st)
            if e in prior[w]:
                out.append(f"{name}: {w}|{e} was played by stage {prior[w][e]!r}")
    return out


def split_problems(lists: Mapping[str, Sequence[Sequence[Any]]], train_worlds: set[str],
                   views: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Train-split worlds only (D6): in the training set's 12-producer train list, and, if the atlas holds the
    world, in its train split."""
    out = []
    for name, xs in lists.items():
        for w, _e in xs:
            if w not in train_worlds:
                out.append(f"{name}: {w} is not a training world")
            elif w in views and (views[w] or {}).get("split") != "train":
                out.append(f"{name}: {w} is not a train-split world (split {views[w].get('split')})")
    return out


def world_bars(cal: Mapping[str, Any], world: str) -> list[float]:
    return [float(v) for k, v in cal["bar"].items() if k.rsplit("|", 1)[0] == world]


def bar_problems(lists: Mapping[str, Sequence[Sequence[Any]]], cal: Mapping[str, Any]) -> list[str]:
    """Supervisor decision (notes/supervisor-decisions.md): a real run refuses a world with no recorded bar."""
    bad = sorted({w for xs in lists.values() for w, _e in xs if not world_bars(cal, w)})
    return [f"no recorded EXP-0110 bar for {bad}"] if bad else []


def fresh_unit_scale(cal: Mapping[str, Any], world: str, horizon: int, allow_fallback: bool) -> tuple[float, bool]:
    """(horizon / the mean of the world's recorded bars, from a bar): the supervisor's rule for a fresh
    world-episode. Without a bar a dry run plays at scale 1.0 (flagged), a real run never gets here."""
    bars = world_bars(cal, world)
    if bars:
        return float(horizon) / fmean(bars), True
    if not allow_fallback:
        raise Refused(f"no recorded bar for {world}")
    return 1.0, False


# --- inputs and jobs ---


@dataclass
class Inputs:
    ts: Any
    train_worlds: list[str]
    views: dict[str, dict[str, Any]]
    atlas_hash: str | None
    cal: dict[str, Any]
    turn_models: str
    start_models: str
    calibration_path: str


def load_inputs(training_dir: str, atlas_path: str, exp0110: str, turn_models: str, start_models: str) -> Inputs:
    from ..eval.teacher_audit import load_atlas, world_view
    from . import m6_imitation as im

    atlas = load_atlas(atlas_path)
    ts, train, _mon = im._training(training_dir)
    views = {world_view(e)["world"]: world_view(e) for e in atlas["worlds"]}
    cpath = str(Path(exp0110) / "calibration.json")
    return Inputs(ts, sorted({str(w) for w, _e in train}), views, atlas.get("content_hash"),
                  json.loads(Path(cpath).read_text()), str(turn_models), str(start_models), cpath)


def world_job(inp: Inputs, world: str, episode: int, cfg: CHConfig, kind: str, dry_run: bool) -> dict[str, Any]:
    """A turn-env world-episode job (`producer_es.make_job` on the training set's world entry, any episode) with
    the models, EXP-0130's Φ weights and the fresh unit scale."""
    from . import m6_imitation as im
    from . import producer_es as pe

    job = pe.make_job(inp.ts, kind=kind, producing=im.BASE_PRODUCER, theta=None, generation=0, member=kind,
                      world=str(world), episode=int(episode), replicate=cfg.eval_replicate, horizon=cfg.horizon)
    scale, from_bar = fresh_unit_scale(inp.cal, str(world), cfg.horizon, dry_run)
    x, y = mp.side_effect_xy()
    job.update({"turn_models": inp.turn_models, "replenish_models": inp.start_models,
                "weights": reward_weights(inp.cal, cfg.horizon), "unit_scale": scale, "unit_scale_from_bar": from_bar,
                "x": x, "y": y})
    return job


def we_key(job: Mapping[str, Any]) -> str:
    return f"{job['world']}|{int(job['episode'])}"


def _safe(key: str) -> str:
    return key.replace("|", "__").replace("/", "_").replace(":", "_")


def _write_atomic(path: Path, doc: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, default=float, sort_keys=True) + "\n")
    os.replace(tmp, path)


# --- one evaluation arm (D6) ---


def turn_decision(env: Any, agent: str, turn: str, action: np.ndarray) -> Any:
    """What a turn action decides (ADR-0062), None when there is nothing to decide. Fund: the order in which the
    fund's stage 2 fills the producer's requests (>= 2 of them; `decode_fund`'s scores, descending, ties by
    position). Accept: the accept bits and the run order of the accepted bids, the carried reservations and the
    pending claims by priority (`decode_accept`; descending, ties by list position)."""
    from ..env.producer_turns import decode_accept, decode_fund

    s, pid = env.system, env._role[agent][1]
    if turn == "fund":
        n = len(s.funding_requests(pid))
        if n < 2:
            return None
        sc = decode_fund(action, n)
        return tuple(sorted(range(n), key=lambda i: (-sc[i], i)))
    lists = s.producer_turn_lists(pid)
    if not (lists.bids or lists.reservations or lists.pending):
        return None
    d, _beyond = decode_accept(action, lists)
    claims = ([("bid", i, p) for i, (ok, p) in enumerate(zip(d.accept, d.bid_priority)) if ok]
              + [("res", i, p) for i, p in enumerate(d.reservation_priority)]
              + [("pend", i, p) for i, p in enumerate(d.pending_priority)])
    return d.accept, tuple((k, i) for k, i, _p in sorted(claims, key=lambda c: -c[2]))


def _role_differ(pols: dict[str, Any], base: dict[str, Any], role: str, counts: list[int],
                 turn_counts: dict[str, list[int]] | None = None) -> dict[str, Any]:
    """The arm's own policies, with the role's decisions compared on the arm's states with the base's (same
    observation; the orderer under the same keyed draw): counts = [differing, decisions]. Gates: each of the 3
    investment gate bits of every producing decision; orderer: every routed slot with >= 2 eligible producers.
    `turn_counts` (fund, accept): the greedy turn decisions that differ from the base's, compared as decisions,
    not raw scores (`turn_decision`); a gates step moves F40's trunk, which the v15 turn heads share. Replenish
    comes from the frozen `rep`, outside both roles, so it cannot differ on the same observation. The base's calls are pure (no env state, no generator draw; its
    turn policies keep their own `TurnCache`); the zero-step arm checks it."""
    from ..eval.rotation_routers import _slots

    out = dict(pols)
    for t in TURNS if turn_counts is not None else ():
        arm_t, base_t, c = pols[t], base[t], turn_counts.setdefault(t, [0, 0])

        def turn(env: Any, agent: str, arm_t: Any = arm_t, base_t: Any = base_t, c: list[int] = c,
                 t: str = t) -> np.ndarray:
            a = arm_t(env, agent)
            a0 = base_t(env, agent)
            d = turn_decision(env, agent, t, a)
            if d is not None:
                c[1] += 1
                c[0] += int(d != turn_decision(env, agent, t, a0))
            return a

        out[t] = turn
    if role == "gates":
        arm_p, base_p = pols["producing"], base["producing"]

        def producing(env: Any, agent: str) -> np.ndarray:
            a = arm_p(env, agent)
            a0 = base_p(env, agent)
            k = env.spec_.num_inputs
            counts[0] += int(np.sum((a[k:k + 3] > 0) != (a0[k:k + 3] > 0)))
            counts[1] += 3
            return a

        out["producing"] = producing
    elif role == "orderer":
        arm_o, base_o = pols["ordering"], base["ordering"]

        def ordering(env: Any, agent: str) -> np.ndarray:
            a = arm_o(env, agent)
            a0 = base_o(env, agent)
            sp = env.spec_
            m, m0 = a.reshape(sp.k_stream, sp.num_producers), a0.reshape(sp.k_stream, sp.num_producers)
            for k, _oid, _q, el in _slots(env, agent):
                if len(el) >= 2:
                    counts[1] += 1
                    counts[0] += int(not np.array_equal(m[k], m0[k]))
            return a

        out["ordering"] = ordering
    return out


def _digest(x: Any) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=repr).encode()).hexdigest()


def params_digest(model: op.F40Model, om: g.OrdererGNN) -> str:
    """sha256 of every parameter and buffer the arm plays (F40's `pm`, `rep` and the orderer), by name, dtype,
    shape and bytes: a zero step must reproduce the base's bit for bit (D9), whether or not a decision flips."""
    h = hashlib.sha256()
    for name, m in (("pm", model.pm), ("rep", model.rep), ("om", om)):
        for k, v in sorted(m.state_dict().items()):
            t = v.detach().cpu().contiguous()
            h.update(f"{name}.{k}|{t.dtype}|{tuple(t.shape)}|".encode())
            h.update(t.numpy().tobytes())
    return h.hexdigest()


def _recording(pols: Mapping[str, Any], h: Any) -> dict[str, Any]:
    """The four policies, every action they return fed (policy, agent, cycle, bytes) into `h`."""
    out = {}
    for name, fn in pols.items():
        def rec(env: Any, agent: str, fn: Any = fn, name: str = name) -> np.ndarray:
            a = fn(env, agent)
            x = np.ascontiguousarray(np.asarray(a))
            h.update(f"{name}|{agent}|{env.system.cycle_counter}|{x.dtype.str}{x.shape}|".encode())
            h.update(x.tobytes())
            return a
        out[name] = rec
    return out


def tempered_rng(job: Mapping[str, Any]) -> np.random.Generator:
    """The tempered subsample's draws: one stream per world-episode, the same in every tempered arm (paired)."""
    return np.random.default_rng([s0.PROJ_SEED, TEMPERED_RNG_TAG, _int_digest(job["world"]),
                                  int(job["episode"]) % (1 << 31), 0])


def play_arm(job: Mapping[str, Any], arm: Mapping[str, Any], model: op.F40Model, om: g.OrdererGNN,
             dirs: Mapping[str, Mapping[str, np.ndarray]] | None) -> dict[str, Any]:
    """One arm on one evaluation world-episode → its row: consumer units, training reward (Φ at the job's unit
    scale), death, end capacity ratio, run-down (r_end < X r_start) and starvation (a consumer fill < Y) flags of
    side-effect parameters v2, and the share of the role's greedy decisions differing from the base."""
    from ..eval.runner import run_episode
    from . import m6_fork_audit as fa

    kind, role = arm["kind"], arm.get("role")
    if role is None:
        m1, o1 = model, om
    else:
        if dirs is None:
            raise ValueError(f"arm {arm['arm']} needs the directions")
        m1, o1 = stepped(model, om, role, dirs[role][arm["direction"]], float(arm["step"]))
    env, tr = _env_tracker(job)
    counts = [0, 0]
    turns: dict[str, list[int]] = {}
    observed = kind in ("stepped", "zero")
    if kind == "tempered":
        pol = op.OnPolicy(m1, m1, o1, tempered_rng(job), EXPLORE_TEMPS)
        pols = {"producing": pol.producing, "ordering": pol.ordering, "fund": pol.fund, "accept": pol.accept}
    else:
        pols = op.deployed_policies(m1, o1)
        if observed:
            pols = _role_differ(pols, op.deployed_policies(model, om), role, counts, turns)
    ha = hashlib.sha256()
    pols = _recording(pols, ha)
    t0 = time.perf_counter()
    run_episode(env, pols["producing"], pols["ordering"], seed=int(job["episode"]), action_seed=None,
                fund_policy=pols["fund"], accept_policy=pols["accept"])
    secs = time.perf_counter() - t0
    o = fa.outcome(env, tr, float(job["unit_scale"]), float(job["y"]))
    st = env.episode_stats
    r_start = st.get("r_start")
    fills = dict(st.get("consumer_fill_rate") or {})
    rewards = o.pop("rewards")
    o["starve_share"] = o.pop("starve")
    row = {"world": job["world"], "episode": int(job["episode"]), "arm": arm["arm"], "kind": kind, "role": role,
           "direction": arm.get("direction"), "sign": arm.get("sign"), "target": arm.get("target"),
           "step": arm.get("step"), **o,
           "r_start": None if r_start is None else float(r_start),
           "rundown": bool(r_start is not None and float(st["r_end"]) < float(job["x"]) * float(r_start)),
           "starved": any(v is not None and float(v) < float(job["y"]) for v in fills.values()),
           "rewards_digest": _digest(rewards), "fill_digest": _digest({str(k): v for k, v in fills.items()}),
           "shock_digest": st.get("shock_digest"), "unit_scale": float(job["unit_scale"]),
           "params_digest": params_digest(m1, o1), "actions_digest": ha.hexdigest(),
           "differ": counts if observed else None,
           "differ_share": (counts[0] / counts[1] if counts[1] else 0.0) if observed else None,
           "differ_turns": {t: turns.get(t, [0, 0]) for t in TURNS} if observed else None,
           "seconds": secs}
    return row


def signature(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: row.get(k) for k in ZERO_SIGNATURE}


# --- pool tasks (one file each: resumable and pulled as they land) ---


_DIRS: dict[tuple[str, str], dict[str, dict[str, np.ndarray]]] = {}
_CALSETS: dict[str, tuple[dict[str, list[Mapping[str, Any]]], float]] = {}
_PROBES: dict[tuple[str, str], KLProbe] = {}


def save_directions(path: Path, dirs: Mapping[str, Mapping[str, np.ndarray]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **{f"{r}__{dn}": v for r, ds in dirs.items() for dn, v in ds.items()})
    os.replace(tmp, path)


def load_directions(path: str | Path) -> dict[str, dict[str, np.ndarray]]:
    from ..eval.provenance import sha256_file

    key = (str(path), sha256_file(str(path)))
    if key not in _DIRS:
        z = np.load(path)
        out: dict[str, dict[str, np.ndarray]] = {}
        for k in z.files:
            r, dn = k.split("__", 1)
            out.setdefault(r, {})[dn] = np.asarray(z[k], np.float64)
        _DIRS[key] = out
    return _DIRS[key]


def gradient_task(task: Mapping[str, Any]) -> dict[str, Any]:
    row = gradient_job(task["job"])
    _write_atomic(Path(task["path"]), row)
    return {"path": task["path"], "seconds": row["seconds"]["play"] + row["seconds"]["gradients"]}


def _calibration_set(task: Mapping[str, Any], model: op.F40Model, om: g.OrdererGNN
                     ) -> tuple[dict[str, list[Mapping[str, Any]]], float]:
    """(the calibration set, the seconds its build took): built once per process; every task is charged the
    build (on the pod each calibration task runs in a process of its own)."""
    key = _digest([[we_key(j), j["horizon"]] for j in task["calibration_jobs"]] + [task["kl_decisions"]])
    if key not in _CALSETS:
        t0 = time.perf_counter()
        decs = start_decisions(task["calibration_jobs"], model, om, int(task["kl_decisions"]))
        _CALSETS[key] = (decs, time.perf_counter() - t0)
    return _CALSETS[key]


def calibration_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """One matched step (D5) on the calibration set (the start's decisions on the first gradient seeds' sibling 0;
    one probe per role and process)."""
    torch.set_num_threads(1)
    c = task["calibration"]
    model, om = _models(task["calibration_jobs"][0])
    decs, set_secs = _calibration_set(task, model, om)
    role = c["role"]
    pk = (role, _digest([[we_key(j), j["horizon"]] for j in task["calibration_jobs"]] + [task["kl_decisions"]]))
    if pk not in _PROBES:
        _PROBES[pk] = KLProbe(model, om, role, decs[role])
    d = load_directions(task["directions"])[role][c["direction"]]
    out = eps_for(model, om, role, d, int(c["sign"]), float(c["target"]), _PROBES[pk])
    doc = {**c, **out, "set_seconds": set_secs}
    _write_atomic(Path(task["path"]), doc)
    return {"path": task["path"], "seconds": out["seconds"] + set_secs}


def eval_task(task: Mapping[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    model, om = _models(task["job"])
    needs = any(a.get("role") is not None for a in task["arms"])
    dirs = load_directions(task["directions"]) if needs else None
    t0 = time.perf_counter()
    rows = [play_arm(task["job"], a, model, om, dirs) for a in task["arms"]]
    doc = {"job": we_key(task["job"]), "tag": task["tag"], "arms": [a["arm"] for a in task["arms"]], "rows": rows,
           "wall": time.perf_counter() - t0}
    _write_atomic(Path(task["path"]), doc)
    return {"path": task["path"], "seconds": doc["wall"]}


def _pool(fn: Callable[[Mapping[str, Any]], dict], tasks: Sequence[Mapping[str, Any]], workers: int,
          label: str) -> list[dict]:
    """Tasks whose file is missing, one process per task (BLAS at 1 thread; `producer_es._init_worker`)."""
    todo = [t for t in tasks if not Path(t["path"]).exists()]
    print(f"[credit_horizon] {label}: {len(todo)} of {len(tasks)} tasks to run", flush=True)
    if workers <= 1 or len(todo) <= 1:
        out = []
        for t in todo:
            out.append(fn(t))
            print(f"[credit_horizon] {label} done {out[-1]}", flush=True)
        return out
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    from .producer_es import _init_worker

    out = []
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_init_worker) as ex:
        for fut in as_completed([ex.submit(fn, t) for t in todo]):
            out.append(fut.result())
            print(f"[credit_horizon] {label} done {out[-1]}", flush=True)
    return out


# --- the run: gradient set → directions → step calibrations → evaluation arms ---


def _grad_tasks(inp: Inputs, cfg: CHConfig, grad: Sequence[Sequence[Any]], out: Path, dry_run: bool
                ) -> list[dict[str, Any]]:
    tasks = []
    for w, e in grad:
        job = {**world_job(inp, w, e, cfg, "credit_horizon_grad", dry_run), "npz_dir": str(out / "grad")}
        tasks.append({"job": job, "path": str(out / "grad" / f"{_safe(we_key(job))}.json")})
    return tasks


def build_directions(out: Path, inp: Inputs, cfg: CHConfig, grad: Sequence[Sequence[Any]]
                     ) -> dict[str, dict[str, np.ndarray]]:
    """D4's directions from the gradient set's npz, in list order; a resumed run's directions.npz must equal
    them bit for bit."""
    model, om = _models({"turn_models": inp.turn_models, "replenish_models": inp.start_models})
    seeds = [load_npz(out / "grad" / f"grad_{w}_{int(e)}.npz") for w, e in grad]
    dirs = {r: directions(seeds, model, om, r) for r in ROLES}
    path = out / "directions.npz"
    if path.exists():
        old = load_directions(path)
        same = (set(old) == set(dirs) and all(set(old[r]) == set(dirs[r]) and all(
            np.array_equal(old[r][k], dirs[r][k]) for k in dirs[r]) for r in dirs))
        if not same:
            raise Refused("directions.npz differs from the gradient set's directions: refusing to resume")
    else:
        save_directions(path, dirs)
    return dirs


def _cal_tasks(inp: Inputs, cfg: CHConfig, grad: Sequence[Sequence[Any]], out: Path, dry_run: bool,
               cals: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    cjobs = [world_job(inp, w, e, cfg, "credit_horizon_grad", dry_run) for w, e in grad[:cfg.calibration_seeds]]
    return [{"calibration": dict(c), "calibration_jobs": cjobs, "kl_decisions": cfg.kl_decisions,
             "directions": str(out / "directions.npz"),
             "path": str(out / "calibration" / f"{_safe(c['arm'])}.json")} for c in cals]


def collect_steps(out: Path, cals: Sequence[Mapping[str, Any]]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """The calibrated steps by arm id, and the problems: a missing calibration, or a role matched on more than
    one calibration set (notes/1.2.md)."""
    steps, problems = {}, []
    for c in cals:
        p = out / "calibration" / f"{_safe(c['arm'])}.json"
        if not p.exists():
            problems.append(f"calibration {c['arm']} has no row")
            continue
        steps[c["arm"]] = json.loads(p.read_text())
    for r in ROLES:
        dg = {s["calibration_digest"] for s in steps.values() if s["role"] == r}
        if len(dg) > 1:
            problems.append(f"{r}: steps calibrated on {len(dg)} different calibration sets")
    return steps, problems


def eval_plan(cfg: CHConfig, ev: Sequence[Sequence[Any]], steps: Mapping[str, Mapping[str, Any]]
              ) -> list[list[Any]]:
    """[[world, episode, [arm ids]]] in list order."""
    return [[w, int(e), [a["arm"] for a in episode_arms(cfg, i, steps)]] for i, (w, e) in enumerate(ev)]


def run(inp: Inputs, cfg: CHConfig, lists: Mapping[str, Sequence[Sequence[Any]]], out: Path, workers: int,
        dry_run: bool) -> dict[str, Any]:
    """The four phases, each resuming from the files already written (D9). plan.json pins the config and the
    lists; eval_plan.json pins the arms after the calibrations."""
    out.mkdir(parents=True, exist_ok=True)
    pdoc = json.loads(json.dumps({"config": asdict(cfg), "config_sha256": config_hash(cfg), "dry_run": dry_run,
                                  "lists": {k: [list(x) for x in v] for k, v in lists.items()},
                                  "stages": stage_names(dry_run)}))
    ppath = out / "plan.json"
    if ppath.exists():
        if json.loads(ppath.read_text()) != pdoc:
            raise Refused("plan.json differs from this run's config or lists: refusing to resume")
    else:
        _write_atomic(ppath, pdoc)
    grad, ev = lists["grad"], lists["eval"]
    _pool(gradient_task, _grad_tasks(inp, cfg, grad, out, dry_run), workers, "gradient set")
    build_directions(out, inp, cfg, grad)
    cals = calibrations(cfg)
    _pool(calibration_task, _cal_tasks(inp, cfg, grad, out, dry_run, cals), workers, "calibrations")
    steps, problems = collect_steps(out, cals)
    if problems:
        raise Refused("; ".join(problems))
    _write_atomic(out / "steps.json", {"steps": steps})
    plan = eval_plan(cfg, ev, steps)
    epath = out / "eval_plan.json"
    if epath.exists():
        if json.loads(epath.read_text())["plan"] != json.loads(json.dumps(plan)):
            raise Refused("eval_plan.json differs from the arms this run would play: refusing to resume")
    else:
        _write_atomic(epath, {"plan": plan})
    tasks = []
    for i, (w, e) in enumerate(ev):
        job = world_job(inp, w, e, cfg, "credit_horizon_eval", dry_run)
        tasks.append({"job": job, "arms": episode_arms(cfg, i, steps), "tag": "all",
                      "directions": str(out / "directions.npz"),
                      "path": str(out / "segments" / f"{_safe(we_key(job))}__all.json")})
    tasks.sort(key=lambda t: -len(t["arms"]))  # the zero / tempered episodes first
    _pool(eval_task, tasks, workers, "evaluation arms")
    return {"plan": plan, "steps": steps}


def collect(out: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[str]]:
    """(evaluation rows, gradient rows, steps, validity problems) from a run directory: the hook for task 1.4's
    readings and `--mode recompute`. Invalid (D9): a planned row missing or twice, a zero-step arm that differs
    from its base, a gradient seed or a calibration missing, a role calibrated on two sets."""
    pdoc = json.loads((out / "plan.json").read_text())
    cfg = CHConfig.from_dict(pdoc["config"])
    problems: list[str] = []
    grows = []
    for w, e in pdoc["lists"]["grad"]:
        p = out / "grad" / f"{_safe(f'{w}|{int(e)}')}.json"
        if p.exists():
            grows.append(json.loads(p.read_text()))
        else:
            problems.append(f"gradient seed {w}|{e} has no row")
    steps, sp = collect_steps(out, calibrations(cfg))
    problems += sp
    epath = out / "eval_plan.json"
    plan = json.loads(epath.read_text())["plan"] if epath.exists() else []
    if not plan:
        problems.append("no eval_plan.json")
    rows: list[dict[str, Any]] = []
    for p in sorted((out / "segments").glob("*.json")) if (out / "segments").exists() else []:
        rows += json.loads(p.read_text())["rows"]
    got: dict[tuple[str, int, str], dict[str, Any]] = {}
    for r in rows:
        k = (str(r["world"]), int(r["episode"]), str(r["arm"]))
        if k in got:
            problems.append(f"row {k} appears twice")
        got[k] = r
    missing = [(w, int(e), a) for w, e, arms in plan for a in arms if (w, int(e), a) not in got]
    if missing:
        problems.append(f"{len(missing)} planned rows are missing (first: {missing[0]})")
    for w, e, arms in plan:
        base = got.get((w, int(e), "base"))
        for a in arms:
            r = got.get((w, int(e), a))
            if r is None or r["kind"] != "zero" or base is None:
                continue
            if (signature(r) != signature(base) or (r["differ"] or [0])[0] != 0
                    or any(c[0] for c in (r.get("differ_turns") or {}).values())):
                problems.append(f"zero-step arm {a} differs from the base on {w}|{e}")
    rows.sort(key=lambda r: (str(r["world"]), int(r["episode"]), str(r["arm"])))
    return rows, grows, steps, problems


def finalize(out: Path, spec: dict[str, Any]) -> int:
    """spec.json with the validity verdict; rows as JSON lines. Exit 2 when invalid. Task 1.4 adds the readings
    (reading.json, RESULT.md) on top of `collect`."""
    rows, grows, steps, problems = collect(out)
    spec = {**spec, "status": "invalid" if problems else "valid", "problems": problems,
            "eval_rows": len(rows), "gradient_rows": len(grows),
            "void_steps": sorted(k for k, s in steps.items() if s.get("void"))}
    if spec.get("dry_run"):
        spec["reading"] = "not a reading (dry run)"
    with open(out / "eval_rows.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True, default=float) + "\n")
    _write_atomic(out / "spec.json", spec)
    print(f"[credit_horizon] {spec['status']}: {len(rows)} evaluation rows, {len(grows)} gradient seeds"
          + (f"; problems {problems}" if problems else ""), flush=True)
    return 2 if problems else 0


# --- timing (task 2.1) and the size rule (sizing.md) ---


def run_timing(inp: Inputs, cfg: CHConfig, picks: Sequence[Sequence[Any]], scale: float, out: Path, workers: int,
               dry_run: bool) -> dict[str, Any]:
    """One gradient seed (4 siblings, both roles, three discounts), the base and one + KL 0.3 arm per role along
    g0.8 on 4 evaluation episodes, one calibration per role, the zero steps on the first episode; three waves
    (gradient seed + bases; calibrations + zero steps; stepped arms) so that every worker is busy when there are
    enough tasks. Every task times itself; timing.json records the per-item seconds."""
    work = out / "timing_work"
    grad, ev = [picks[0]], list(picks[1:])
    tcfg = replace(cfg, grad_episodes=1, calibration_seeds=1, tempered=False)
    gt = _grad_tasks(inp, tcfg, grad, work, dry_run)
    base_tasks = []
    jobs = [world_job(inp, w, e, tcfg, "credit_horizon_timing", dry_run) for w, e in ev]
    for j in jobs:
        base_tasks.append({"job": j, "arms": [{"arm": "base", "kind": "base", "role": None}], "tag": "base",
                           "directions": str(work / "directions.npz"),
                           "path": str(work / "segments" / f"{_safe(we_key(j))}__base.json")})
    _pool(_timing_task, [{**t, "fn": "grad"} for t in gt] + [{**t, "fn": "eval"} for t in base_tasks], workers,
          "timing wave 1")
    build_directions(work, inp, tcfg, grad)
    cals = [{"arm": arm_id(r, TIMING_DIRECTION, 1, 0.3), "role": r, "direction": TIMING_DIRECTION, "sign": 1,
             "target": 0.3} for r in tcfg.roles]
    ct = _cal_tasks(inp, tcfg, grad, work, dry_run, cals)
    zt = [{"job": jobs[0], "arms": [{"arm": f"zero:{r}", "kind": "zero", "role": r, "direction": tcfg.zero_direction,
                                     "step": 0.0}], "tag": f"zero_{r}", "directions": str(work / "directions.npz"),
           "path": str(work / "segments" / f"{_safe(we_key(jobs[0]))}__zero_{r}.json")} for r in tcfg.roles]
    _pool(_timing_task, [{**t, "fn": "cal"} for t in ct] + [{**t, "fn": "eval"} for t in zt], workers,
          "timing wave 2")
    steps, problems = collect_steps(work, cals)
    if problems:
        raise Refused("; ".join(problems))
    st = []
    for j in jobs:
        for c in cals:
            s = steps[c["arm"]]
            arm = {**c, "kind": "stepped", "step": 0.0 if s["void"] else float(s["step"])}
            st.append({"job": j, "arms": [arm], "tag": _safe(c["arm"]), "directions": str(work / "directions.npz"),
                       "path": str(work / "segments" / f"{_safe(we_key(j))}__{_safe(c['arm'])}.json")})
    _pool(_timing_task, [{**t, "fn": "eval"} for t in st], workers, "timing wave 3")
    grow = json.loads(Path(gt[0]["path"]).read_text())
    rows = [r for p in sorted((work / "segments").glob("*.json")) for r in json.loads(p.read_text())["rows"]]
    base = {(r["world"], r["episode"]): r for r in rows if r["kind"] == "base"}
    zero_exact = all(signature(r) == signature(base[(r["world"], r["episode"])]) and r["differ"][0] == 0
                     and not any(c[0] for c in r["differ_turns"].values()) for r in rows if r["kind"] == "zero")
    dep = {"base": fmean(r["seconds"] for r in rows if r["kind"] == "base")}
    for r0 in tcfg.roles:
        dep[r0] = fmean(r["seconds"] for r in rows if r["kind"] == "stepped" and r["role"] == r0)
    doc = {"format": "m6-credit-horizon-timing-v1", "dry_run": dry_run, "workers": workers,
           "nproc": os.cpu_count(), "loadavg_end": list(os.getloadavg()), "horizon": cfg.horizon,
           "picks": [list(x) for x in picks], "scale": scale,
           "scale_rule": "seconds x scale = the train worlds' mean recorded cost / the picks' mean (training_worlds.json "
                         "cost_s)",
           "gradient": {"seed_seconds": grow["seconds"]["play"] + grow["seconds"]["gradients"],
                        "play_seconds": grow["seconds"]["play"], "gradient_seconds": grow["seconds"]["gradients"],
                        "per_sibling_seconds": grow["seconds"]["per_sibling"]},
           "tempered_episode_seconds": fmean(grow["seconds"]["per_sibling"]),
           "deployed": dep,
           "calibration": {c["role"]: {"search_seconds": steps[c["arm"]]["seconds"],
                                       "set_seconds_per_seed": steps[c["arm"]]["set_seconds"]
                                       / tcfg.calibration_seeds,
                                       "kl_evaluations": steps[c["arm"]]["kl_evaluations"],
                                       "decisions": steps[c["arm"]]["calibration_decisions"],
                                       "void": steps[c["arm"]]["void"]} for c in cals},
           "zero_exact": zero_exact, "rows": rows,
           "note": "set_seconds = the calibration set's build in that process (charged to every calibration task); "
                   "tempered episodes are costed at the gradient set's per-sibling play seconds"}
    _write_atomic(out / "timing.json", doc)
    return doc


def _timing_task(task: Mapping[str, Any]) -> dict[str, Any]:
    fn = {"grad": gradient_task, "cal": calibration_task, "eval": eval_task}[task["fn"]]
    return fn(task)


def _rounds(n: int, workers: int) -> int:
    return -(-n // max(1, workers)) if n > 0 else 0


def estimate(timing: Mapping[str, Any], cfg: CHConfig) -> dict[str, Any]:
    """CPU-seconds per part and billed vCPU-h at `cfg`'s sizes from timing.json (seconds × its `scale`). The phases
    run one after another on `pod_workers` workers: the gradient set and the calibrations in rounds of equal
    tasks, the evaluation arms as max(CPU-s / workers, the longest episode task); billed = (Σ phase walls +
    setup) × workers."""
    k = float(timing.get("scale") or 1.0)
    w = cfg.pod_workers
    g_s = float(timing["gradient"]["seed_seconds"]) * k
    temp_s = float(timing["tempered_episode_seconds"]) * k
    dep = {r: float(timing["deployed"][r]) * k for r in ("base", *ROLES)}
    cal = {r: (float(timing["calibration"][r]["search_seconds"])
               + cfg.calibration_seeds * float(timing["calibration"][r]["set_seconds_per_seed"])) * k for r in ROLES}
    arms_ = stepped_arms(cfg)
    cals = calibrations(cfg)
    n = cfg.eval_episodes
    nz, nt = min(cfg.zero_episodes, n), (min(cfg.tempered_episodes, n) if cfg.tempered else 0)
    n_temp_arms = 1 + len(cfg.roles) * len(cfg.directions)
    per_ep = dep["base"] + sum(dep[a["role"]] for a in arms_)
    parts = {"gradient": cfg.grad_episodes * g_s, "calibration": sum(cal[c["role"]] for c in cals),
             "eval_base": n * dep["base"], "eval_arms": n * sum(dep[a["role"]] for a in arms_),
             "zero": nz * sum(dep[r] for r in cfg.roles), "tempered": nt * n_temp_arms * temp_s}
    eval_cpu = parts["eval_base"] + parts["eval_arms"] + parts["zero"] + parts["tempered"]
    longest = per_ep + (sum(dep[r] for r in cfg.roles) if nz else 0.0) + (n_temp_arms * temp_s if nt else 0.0)
    walls = {"gradient": _rounds(cfg.grad_episodes, w) * g_s,
             "calibration": _rounds(len(cals), w) * max([cal[c["role"]] for c in cals] or [0.0]),
             "eval": max(eval_cpu / w, longest if n else 0.0)}
    billed = (sum(walls.values()) + cfg.setup_seconds) * w / 3600.0
    return {"cpu_seconds": parts, "cpu_seconds_total": sum(parts.values()), "wall_seconds": walls,
            "billed_vcpu_h": billed, "episodes": {"gradient": cfg.grad_episodes * SIBLINGS, "eval_base": n,
                                                   "eval_arms": n * len(arms_), "zero": nz * len(cfg.roles),
                                                   "tempered": nt * n_temp_arms},
            "calibrations": len(cals)}


SIZE_CUTS: tuple[tuple[str, Callable[[CHConfig], None]], ...] = (
    ("tempered_subsample", lambda c: setattr(c, "tempered", False)),
    ("minus_arms", lambda c: setattr(c, "minus_arms", False)),
    ("random_plus_0.1", lambda c: setattr(c, "random_plus01", False)))


def size_rule(timing: Mapping[str, Any], cfg: CHConfig, billed_so_far: float) -> dict[str, Any]:
    """sizing.md: the test may plan (tranche − billed so far) / stop_factor; cut in order (the tempered subsample;
    the − arms; the random direction's + 0.1 arm; the evaluation set from its size down to `eval_floor`) until the
    estimate fits; never the base, the + arms of the gradient directions, the zero steps or the gradient set.
    Below the floors (eval_floor evaluation, grad_floor gradient world-episodes) the test does not run: the
    result names the shortfall and the default size's cost."""
    limit = (cfg.tranche_vcpu_h - billed_so_far) / cfg.stop_factor
    c = CHConfig.from_dict(asdict(cfg))
    default = estimate(timing, cfg)
    cuts: list[str] = []

    def fits(x: CHConfig) -> bool:
        return estimate(timing, x)["billed_vcpu_h"] <= limit

    for name, fn in SIZE_CUTS:
        if fits(c):
            break
        fn(c)
        cuts.append(name)
    if not fits(c) and c.eval_episodes > c.eval_floor:
        n = c.eval_episodes
        while n > c.eval_floor and not fits(replace(c, eval_episodes=n)):
            n -= 1
        cuts.append(f"eval_episodes:{c.eval_episodes}->{n}")
        c.eval_episodes = n
    est = estimate(timing, c)
    floors = c.eval_episodes >= c.eval_floor and c.grad_episodes >= c.grad_floor
    zero_ok = timing.get("zero_exact") is True
    run_ = est["billed_vcpu_h"] <= limit and floors and zero_ok
    reason = None
    if not zero_ok:
        reason = "timing.json's zero-step arms were not exact (or not recorded)"
    elif not floors:
        reason = f"below the floors (evaluation {c.eval_episodes} < {c.eval_floor} or gradient {c.grad_episodes} " \
                 f"< {c.grad_floor})"
    elif not run_:
        reason = "the estimate at the floors does not fit the tranche"
    return {"run": run_, "limit_vcpu_h": limit, "billed_so_far": billed_so_far, "cuts": cuts, "estimate": est,
            "default_estimate": default, "config": asdict(c), "timing": dict(timing),
            "stop_vcpu_h": min(cfg.stop_factor * est["billed_vcpu_h"], cfg.tranche_vcpu_h - billed_so_far),
            "shortfall": None if run_ else {"vcpu_h_over_limit": est["billed_vcpu_h"] - limit,
                                            "estimate_at_floor_vcpu_h": est["billed_vcpu_h"],
                                            "default_vcpu_h": default["billed_vcpu_h"], "limit_vcpu_h": limit},
            "reason": reason}


# --- refusals (D9) ---


def sizes_problems(sizes: Mapping[str, Any], cfg: CHConfig, pinned: str | None = None) -> list[str]:
    """A real run's sizes.json: from a real `--mode size` on a real timing seed whose zero steps were exact, under
    the pinned v24, and the registered rule must reproduce it, saying the test runs (review round 1)."""
    pinned = PREREG_V24_SHA256 if pinned is None else pinned
    t = sizes.get("timing") or {}
    p = []
    if sizes.get("dry_run") is not False:
        p.append("sizes.json comes from a dry --mode size")
    if t.get("dry_run") is not False:
        p.append("its timing.json comes from a dry run")
    if t.get("zero_exact") is not True:
        p.append("its timing.json's zero-step arms were not exact")
    if pinned is None or sizes.get("prereg_sha256") != pinned:
        p.append("it was not sized under the pinned v24")
    if not sizes.get("run"):
        p.append("it says the test must not run")
    try:
        redo = size_rule(t, cfg, float(sizes["billed_so_far"]))
    except (KeyError, TypeError, ValueError) as e:
        return p + [f"the size rule cannot be re-run on it ({e!r})"]
    if not redo["run"]:
        p.append("the registered rule on its timing says the test must not run")
    if json.loads(json.dumps(redo["config"])) != sizes.get("config"):
        p.append("its config is not the registered rule's output")
    return p


def prereg_problems(path: Path | None = None, pinned: str | None = None) -> list[str]:
    """A real run needs the pinned v24 (task 1.5): present, SHA-256 equal to the pin, format v24."""
    from ..eval.provenance import sha256_file

    path = PREREG_V24_PATH if path is None else Path(path)
    pinned = PREREG_V24_SHA256 if pinned is None else pinned
    if pinned is None:
        return ["no pinned m6_prereg_v24.json (task 1.5)"]
    if not path.exists() or sha256_file(str(path)) != pinned:
        return [f"{path.name} does not match its pinned SHA-256"]
    doc = json.loads(path.read_text())
    if doc.get("format") != PREREG_FORMAT or "config" not in doc:
        return [f"{path.name} is not a {PREREG_FORMAT} document with a config"]
    return []


def real_run_problems(*, prereg: Sequence[str], inp: Inputs, source_commit: str,
                      lists: Mapping[str, Sequence[Sequence[Any]]]) -> list[str]:
    """D9: the pin, the checkpoint and input SHA-256s, a 40-hex source commit, train-split worlds with a recorded
    bar, and no overlap between the lists or with an earlier stage (this change's own other stages included)."""
    from ..eval.provenance import sha256_file
    from . import m6_fork_audit as fa
    from . import m6_imitation as im

    p = list(prereg)
    if sha256_file(inp.turn_models) != fa.TURN_MODELS_SHA256:
        p.append("--turn-models is not EXP-0126's models.pt")
    if sha256_file(inp.start_models) != fa.START_MODELS_SHA256:
        p.append("--start-models is not EXP-0110's start_models.pt")
    if sha256_file(inp.calibration_path) != CALIBRATION_SHA256:
        p.append("--exp0110's calibration.json is not EXP-0110's")
    if inp.ts.training.get("content_hash") != TRAINING_WORLDS_HASH:
        p.append("--training-dir is not EXP-0058 bar's training set")
    if inp.atlas_hash != im.REGISTERED_ATLAS_HASH:
        p.append("not the registered atlas v2")
    if not (len(source_commit) == 40 and all(ch in "0123456789abcdef" for ch in source_commit)):
        p.append("--source-commit is not a 40-hex commit")
    return p + list_problems(inp, lists, dry_run=False)


def list_problems(inp: Inputs, lists: Mapping[str, Sequence[Sequence[Any]]], dry_run: bool) -> list[str]:
    """The checks every run makes on its lists (dry runs too: they play their own salts): train split, overlaps,
    earlier stages; a real run also needs every world's recorded bar."""
    own = [s for d in (False, True) for s in stage_names(d).values()]
    st = stage_names(dry_run)
    mine = {st[k] for k in lists if k in st}  # the stages of the lists checked here (pairwise below)
    p = split_problems(lists, set(inp.train_worlds), inp.views)
    p += seed_problems(lists, [*earlier_stages(), *[s for s in own if s not in mine]])
    if not dry_run:
        p += bar_problems(lists, inp.cal)
    return p


# --- pre-flight (the list of fresh world-episodes per training world; notes/preflight.md) ---


def preflight(inp: Inputs, cfg: CHConfig, capacity: int = 8) -> dict[str, Any]:
    """Per training world: recorded cost, recorded bars, atlas split, the episodes each list assigns it, and how
    many of each stage's first `capacity` episodes are fresh (no earlier stage, no other list)."""
    from ..eval.world_space import episode_seeds

    lists = fresh_lists(inp.train_worlds, cfg)
    picks, scale = timing_list(inp.ts.costs, inp.train_worlds)
    earlier = earlier_stages()
    problems = list_problems(inp, {**lists, "timing": picks}, dry_run=False)
    rows = []
    for w in inp.train_worlds:
        bars = world_bars(inp.cal, w)
        prior = {int(x) for st in earlier for x in episode_seeds(w, EARLIER_DEPTH, st)}
        fresh = {}
        for name, st in stage_names(False).items():
            seeds = episode_seeds(w, capacity, st)
            fresh[name] = sum(1 for x in seeds if int(x) not in prior)
        rows.append({"world": w, "source": "atlas" if w in inp.views else "fresh draw",
                     "split": (inp.views.get(w) or {}).get("split", "train (training set)"),
                     "cost_s": float(inp.ts.costs[w]), "bars": len(bars), "bar_mean": fmean(bars) if bars else None,
                     "grad": [e for x, e in lists["grad"] if x == w], "eval": [e for x, e in lists["eval"] if x == w],
                     "timing": [e for x, e in picks if x == w], "fresh_of_first": fresh})
    usable = sum(len(r["grad"]) + len(r["eval"]) for r in rows if r["bars"])
    return {"rows": rows, "lists": lists, "timing": picks, "timing_scale": scale, "problems": problems,
            "usable": usable, "capacity": capacity, "earlier_stages": list(earlier), "config": asdict(cfg)}


def preflight_md(doc: Mapping[str, Any]) -> str:
    cap = doc["capacity"]
    lines = ["# Pre-flight: fresh world-episodes per training world (task 1.3)", "",
             "Generated by `python -m tokenomics.train.m6_credit_horizon --mode preflight` (config only, no episode "
             "played). Training worlds = EXP-0058 bar's 12-producer train list (`m6_imitation._training`).", "",
             f"- Stages: gradient `{GRAD_STAGE}`, evaluation `{EVAL_STAGE}`, timing `{TIMING_STAGE}` "
             f"(dry runs: the same with `{DRY_SUFFIX}`).",
             f"- Checked against every earlier stage's first {EARLIER_DEPTH} episodes per world: "
             + ", ".join(f"`{s}`" if s else "`\"\"` (atlas screen)" for s in doc["earlier_stages"]) + ".",
             f"- Gradient set: {len(doc['lists']['grad'])} world-episodes (1 on each of 48 of the "
             f"{len(doc['rows'])} worlds, seeded order); evaluation set: {len(doc['lists']['eval'])} (3 per world, "
             "episode j of every world before episode j + 1, so the size rule's cut to 128 keeps 2 per world).",
             f"- Timing seed: {', '.join(f'{w}|{e}' for w, e in doc['timing'])} (nearest the mean recorded cost; "
             f"scale {doc['timing_scale']:.4f}).",
             f"- Problems (collisions, overlaps, split, bars): {doc['problems'] or 'none'}.",
             f"- **Usable fresh world-episodes: {doc['usable']}** (need 240 = 48 + 192)"
             + ("." if doc["usable"] >= 240 else f"; **shortfall {240 - doc['usable']}**."),
             f"- Capacity: of each stage's first {cap} episodes per world, the number that are fresh (no earlier "
             "stage) is shown per world; every world has a recorded bar or is named below.", "",
             "| world | source | cost s | bars (mean) | gradient | evaluation | timing | fresh of first "
             f"{cap} (grad / eval / timing) |", "|---|---|---:|---|---|---|---|---|"]
    for r in doc["rows"]:
        f = r["fresh_of_first"]
        lines.append(f"| {r['world']} | {r['source']} | {r['cost_s']:.2f} | {r['bars']} "
                     f"({r['bar_mean']:.1f}) | {', '.join(map(str, r['grad'])) or '-'} | "
                     f"{', '.join(map(str, r['eval']))} | {', '.join(map(str, r['timing'])) or '-'} | "
                     f"{f['grad']} / {f['eval']} / {f['timing']} |" if r["bars"] else
                     f"| {r['world']} | {r['source']} | {r['cost_s']:.2f} | none | - | - | - | - |")
    return "\n".join(lines) + "\n"


# --- CLI ---


DRY_FILTERS = ("horizon", "grad_episodes", "eval_episodes", "zero_episodes", "tempered_episodes", "roles",
               "directions", "steps", "kl_decisions", "calibration_seeds")


def registered_config(dry_run: bool) -> CHConfig:
    """The pinned v24's config for a real run; the defaults (design.md, sizing.md) for a dry run."""
    if not dry_run:
        p = prereg_problems()
        if p:
            _refuse("not a valid real run (" + "; ".join(p) + "); pass --dry-run")
        return CHConfig.from_dict(json.loads(PREREG_V24_PATH.read_text())["config"])
    return CHConfig()


def _apply_filters(cfg: CHConfig, a: argparse.Namespace) -> CHConfig:
    c = CHConfig.from_dict(asdict(cfg))
    for k in ("horizon", "grad_episodes", "eval_episodes", "zero_episodes", "tempered_episodes", "kl_decisions",
              "calibration_seeds"):
        if getattr(a, k) is not None:
            setattr(c, k, int(getattr(a, k)))
    if a.tempered_episodes == 0:
        c.tempered = False
    if a.roles is not None:
        c.roles = [r for r in ROLES if r in a.roles.split(",")]
    if a.directions is not None:
        bad = sorted(set(a.directions.split(",")) - set(DIRECTIONS))
        if bad:
            _refuse(f"unknown directions {bad}")
        c.directions = [d for d in DIRECTIONS if d in a.directions.split(",")]
    if a.steps is not None:
        c.steps = [[-1 if s.strip().startswith("-") else 1, abs(float(s))] for s in a.steps.split(",")]
    if c.calibration_seeds > c.grad_episodes:
        _refuse("--calibration-seeds exceeds --grad-episodes")
    return c


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=("run", "timing", "size", "preflight"), required=True)
    for x in ("--training-dir", "--atlas", "--exp0110", "--turn-models", "--start-models", "--out-dir", "--sizes",
              "--timing", "--out"):
        ap.add_argument(x)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--billed-vcpu-h", type=float, default=None)
    ap.add_argument("--dry-run", action="store_true")
    for x in ("--horizon", "--grad-episodes", "--eval-episodes", "--zero-episodes", "--tempered-episodes",
              "--kl-decisions", "--calibration-seeds"):
        ap.add_argument(x, type=int, default=None, help="dry run only")
    for x in ("--roles", "--directions", "--steps"):
        ap.add_argument(x, default=None, help="dry run only (comma lists; steps like +0.3,-0.3)")
    a = ap.parse_args(argv)
    out = Path(a.out_dir) if a.out_dir else None
    filters = [k for k in DRY_FILTERS if getattr(a, k) is not None]
    if filters and not a.dry_run:
        _refuse(f"{', '.join('--' + k.replace('_', '-') for k in filters)} are dry-run filters; pass --dry-run")
    if a.mode == "size":
        if a.billed_vcpu_h is None:
            _refuse("--billed-vcpu-h (the tranche ledger's cumulative billed spend) is required")
        timing = json.loads(Path(a.timing).read_text())
        if timing.get("zero_exact") is not True:
            _refuse("timing.json's zero-step arms were not exact (or not recorded): no sizes from it")
        if timing.get("dry_run") and not a.dry_run:
            _refuse("timing.json comes from a dry run")
        doc = size_rule(timing, registered_config(a.dry_run), a.billed_vcpu_h)
        doc.update({"prereg_sha256": PREREG_V24_SHA256, "dry_run": a.dry_run})
        out.mkdir(parents=True, exist_ok=True)
        (out / "sizes.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
        print(f"[credit_horizon] sizes run={doc['run']} estimate {doc['estimate']['billed_vcpu_h']:.2f} vCPU-h, limit "
              f"{doc['limit_vcpu_h']:.2f}, cuts {doc['cuts']}" + (f"; {doc['reason']}" if doc["reason"] else ""),
              flush=True)
        return 0 if doc["run"] else 3
    inp = load_inputs(a.training_dir, a.atlas, a.exp0110, a.turn_models, a.start_models)
    cfg = registered_config(a.dry_run or a.mode == "preflight")
    if a.mode == "preflight":
        doc = preflight(inp, cfg)
        Path(a.out).write_text(preflight_md(doc))
        print(f"[credit_horizon] preflight: {doc['usable']} usable fresh world-episodes, problems {doc['problems']}")
        return 0 if not doc["problems"] and doc["usable"] >= cfg.grad_episodes + cfg.eval_episodes else 2
    if a.dry_run:
        cfg = _apply_filters(cfg, a)
    elif a.mode == "run":
        sizes = json.loads(Path(a.sizes).read_text()) if a.sizes else None
        if sizes is None:
            _refuse("--sizes (sizes.json from --mode size) is required")
        p = sizes_problems(sizes, cfg)
        if p:
            _refuse("not a valid sizes.json (" + "; ".join(p) + ")")
        cfg = CHConfig.from_dict(sizes["config"])
    from ..eval.provenance import sha256_file

    if a.mode == "timing":
        picks, scale = timing_list(inp.ts.costs, inp.train_worlds, a.dry_run)
        lists = {"timing": picks}
    else:
        lists = fresh_lists(inp.train_worlds, cfg, a.dry_run)
    p = (list_problems(inp, lists, True) if a.dry_run
         else real_run_problems(prereg=prereg_problems(), inp=inp, source_commit=a.source_commit, lists=lists))
    if p:
        _refuse("not a valid run (" + "; ".join(p) + ")")
    spec = {"format": "m6-credit-horizon-run-v1", "change": TAG, "mode": a.mode, "dry_run": a.dry_run,
            "prereg_sha256": PREREG_V24_SHA256, "config": asdict(cfg), "config_sha256": config_hash(cfg),
            "source_commit": a.source_commit or None, "stages": stage_names(a.dry_run),
            "sizes": a.sizes, "sizes_sha256": sha256_file(a.sizes) if a.sizes else None,
            "inputs": {"turn_models_sha256": sha256_file(inp.turn_models),
                       "start_models_sha256": sha256_file(inp.start_models),
                       "calibration_sha256": sha256_file(inp.calibration_path),
                       "training_worlds_hash": inp.ts.training.get("content_hash"), "atlas_hash": inp.atlas_hash}}
    try:
        if a.mode == "timing":
            doc = run_timing(inp, cfg, lists["timing"], scale, out, a.workers, a.dry_run)
            _write_atomic(out / "timing_spec.json", spec)
            print(f"[credit_horizon] timing zero_exact={doc['zero_exact']}", flush=True)
            return 0 if doc["zero_exact"] else 2
        run(inp, cfg, lists, out, a.workers, a.dry_run)
    except Refused as e:
        _refuse(str(e))
    return finalize(out, spec)


if __name__ == "__main__":
    sys.exit(main())
