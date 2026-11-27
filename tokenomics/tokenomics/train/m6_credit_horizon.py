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
are task 1.4, the pre-registration 1.5.

Task 1.4: the readings (design.md D3, D7, D8) and `--mode recompute`. Part A per role and discount: the median
cosine between the mean gradients of two halves over 2,000 random equal splits of the gradient seeds against the
95th percentile of `m6_power.detection`'s zero-signal null at 24 seeds per half (`reproducible` /
`not_reproducible`). Part B per role: P per direction (Δ units averaged over the + 0.1 and + 0.3 arms inside each
episode, SE over episodes), each arm's mean Δ, the slope, the contrast P(short) − P(0.99) (`horizon_matters`), the
same on the training reward; the reading `aligned` / `myopic_trap` / `flat` with the side-effect clauses and the
underpowered flag. Part A never changes the reading. Writes reading.json and the RESULT.md skeleton;
`--mode recompute` rebuilds reading.json from the pulled files (MATCH 0, MISMATCH or invalid 2). Edge rules in
notes/1.4.md.

Task 1.5: the pre-registration v24 (`registry/m6_prereg_v24.json`, `--mode freeze` writes it from the code and the
registered inputs; its SHA-256 is pinned in `PREREG_V24_SHA256`). It freezes the lists, the discounts, the steps,
the size rule, the readings' thresholds and edge rules, the RNG keys, the hashes of every input and a fingerprint of
`m6_power`'s null. A real run (timing, run) refuses when v24 does not match its pin, when the document the code would
write on v24's lists differs from the file, when its rebuilt lists differ from the frozen ones, or when an input
hash differs. `--siblings` (dry runs only) plays fewer siblings per gradient seed.

Task 4.1: the random-direction check (design.md D12, pre-registration v25 `registry/m6_prereg_v25.json`, pinned in
`PREREG_V25_SHA256`). `--mode random-check --reference <EXP-0134 run dir>` plays 4 more random gates directions
(k = 1..4) at + KL 0.1 / 0.3 on EXP-0134's 192 evaluation world-episodes, re-plays the base (equal to EXP-0134's
row, else invalid) and one zero step, counts which way each changed gate decision went; reads R (the mean P over the
4 new random directions; deciding) and reports k = 0 and D = P(g0.5) − R (supervisor 4.1). `--mode random-check-size` sizes it from EXP-0134's timing.json;
`--mode recompute` dispatches on plan.json's `check`. v24's behaviour and rows are unchanged.

Task 5.1: the fresh contrast (design.md D13, pre-registration v26 `registry/m6_prereg_v26.json`, pinned in
`PREREG_V26_SHA256`). `--mode fresh-contrast --exp0134-run <dir> --exp0135-run <dir>` plays the base, γ 0.5 and the
5 random gates directions (k = 0..4) at + KL 0.1 / 0.3 with the references' unit directions and calibrated ε (byte
copies, nothing re-estimated or re-calibrated) on 192 fresh world-episodes (stage `m6-credit-horizon-contrast`) and
one zero step; reads D = P(g0.5) − R5 (`gradient_beats_random` / `gradient_equals_random` / `gradient_below_random`).
`--mode fresh-contrast-size` sizes it from the references' measured per-item costs, `--mode fresh-contrast-preflight`
counts the fresh world-episodes, `--mode recompute` reads a contrast directory. v24 / v25 behaviour is unchanged.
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
    """The G siblings of one world-episode, in sibling order (G = the job's `siblings`, default 4; another G only
    in a dry run, task 1.5)."""
    return [play_sibling(job, i, model, om, temps) for i in range(int(job.get("siblings", SIBLINGS)))]


# --- advantages and gradients ---


def seed_advantages(sibs: Sequence[Mapping[str, Any]], gammas: Sequence[float] = GAMMAS) -> list[list[np.ndarray]]:
    """[γ][sibling] the per-cycle E3 advantage A_t(γ) (`m6_stage0.advantages`; zero past the shortest sibling).
    With G != 4 siblings (a dry run only, task 1.5) the same leave-one-out formula over G − 1 siblings."""
    seeds = {"s": [{"rewards": list(s["rewards"])} for s in sibs]}
    if len(sibs) == s0.G_SIBLINGS:
        return [s0.advantages(seeds, "E3", float(gm))["s"] for gm in gammas]
    return [_e3_any_g([s["rewards"] for s in sibs], float(gm)) for gm in gammas]


def _e3_any_g(rewards: Sequence[Sequence[float]], gamma: float) -> list[np.ndarray]:
    """`m6_stage0.advantages`' E3 branch with G = len(rewards) >= 2 (dry runs with fewer siblings)."""
    g_ = len(rewards)
    if g_ < 2:
        raise ValueError("E3 needs at least 2 siblings")
    rtg = [s0._returns_to_go(list(r), gamma) for r in rewards]
    n = min(len(x) for x in rtg)
    m = np.stack([x[:n] for x in rtg])
    loo = (m.sum(0, keepdims=True) - m) / (g_ - 1)
    return [np.concatenate([m[i] - loo[i], np.zeros(len(rtg[i]) - n)]) for i in range(g_)]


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
                   gammas: Sequence[float] = GAMMAS, temps: op.Temps = EXPLORE_TEMPS, siblings: int = SIBLINGS
                   ) -> dict[str, np.ndarray]:
    """Per role, (len(gammas), P): g_s(γ) = (1 / G) Σ_i Σ_t A_i,t(γ) ∇ log π (design.md D2) at the current
    (unstepped) weights. G = `siblings` (4 registered; fewer only in a dry run)."""
    if len(sibs) != siblings or siblings < 2:
        raise ValueError(f"{len(sibs)} siblings, E3 needs {siblings} (>= 2)")
    adv = seed_advantages(sibs, gammas)
    out = {}
    for role in ROLES:
        params = role_params(model, om, role)
        logp = role_logp(model, om, role, temps)
        acc = np.zeros((len(gammas), sum(p.numel() for p in params)), np.float64)
        for i, s in enumerate(sibs):
            w = np.stack([adv[k][i] for k in range(len(gammas))], 1)  # (cycles, discounts)
            acc += weighted_score(s["decisions"][role], logp, params, w)
        out[role] = acc / siblings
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
    grads = seed_gradients(sibs, model, om, gammas, siblings=int(job.get("siblings", SIBLINGS)))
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
PREREG_V24_SHA256: str | None = "2320cfc53aee567c627b7a2cd27ea2b7d3c7293ebd52d7130a0c14c5761b0ddc"  # v24, task 1.5
PREREG_FORMAT = "m6-prereg-v24"
CALIBRATION_SHA256 = "d253502e9db5aa9646a2b27c49b820ebe4b78a4ce98799b161599711ec867330"  # EXP-0110 calibration.json
TRAINING_WORLDS_HASH = "02abf7f7e247a4e68cc56460cd6ce9a0c335f2fd5af2454dcbfc0049295109d9"  # EXP-0058 bar content hash
SCHEDULE_HASH = "122ebe64f117cc67892336f2e9da47819161b741ec4fd9a6ece143b67c72ca38"  # EXP-0058 bar schedule.json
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
    siblings: int = SIBLINGS  # per gradient seed (D2); another value only in a dry run (task 1.5)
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
                 turn_counts: dict[str, list[int]] | None = None,
                 flips: dict[str, list[int]] | None = None) -> dict[str, Any]:
    """The arm's own policies, with the role's decisions compared on the arm's states with the base's (same
    observation; the orderer under the same keyed draw): counts = [differing, decisions]. Gates: each of the 3
    investment gate bits of every producing decision; orderer: every routed slot with >= 2 eligible producers.
    `turn_counts` (fund, accept): the greedy turn decisions that differ from the base's, compared as decisions,
    not raw scores (`turn_decision`); a gates step moves F40's trunk, which the v15 turn heads share. Replenish
    comes from the frozen `rep`, outside both roles, so it cannot differ on the same observation. The base's calls are pure (no env state, no generator draw; its
    turn policies keep their own `TurnCache`); the zero-step arm checks it. `flips` (gates, design.md D12): per gate
    type (restore, upgrade, expand) the differing bits that turn an investment on (base off → arm on) and off."""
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
            on, on0 = a[k:k + 3] > 0, a0[k:k + 3] > 0
            counts[0] += int(np.sum(on != on0))
            counts[1] += 3
            if flips is not None:
                for j in range(3):
                    flips["on"][j] += int(bool(on[j]) and not bool(on0[j]))
                    flips["off"][j] += int(bool(on0[j]) and not bool(on[j]))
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
    fl = {"on": [0, 0, 0], "off": [0, 0, 0]} if arm.get("flips") and observed and role == "gates" else None
    if kind == "tempered":
        pol = op.OnPolicy(m1, m1, o1, tempered_rng(job), EXPLORE_TEMPS)
        pols = {"producing": pol.producing, "ordering": pol.ordering, "fund": pol.fund, "accept": pol.accept}
    else:
        pols = op.deployed_policies(m1, o1)
        if observed:
            pols = _role_differ(pols, op.deployed_policies(model, om), role, counts, turns, fl)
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
    if arm.get("flips"):  # D12's arms only: a v24 row keeps its columns
        row["flips"] = fl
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
        job = {**world_job(inp, w, e, cfg, "credit_horizon_grad", dry_run), "npz_dir": str(out / "grad"),
               "siblings": cfg.siblings}
        tasks.append({"job": job, "path": str(out / "grad" / f"{_safe(we_key(job))}.json")})
    return tasks


def build_directions(out: Path, inp: Inputs, cfg: CHConfig, grad: Sequence[Sequence[Any]]
                     ) -> dict[str, dict[str, np.ndarray]]:
    """D4's directions from the gradient set's npz, in list order; a resumed run's directions.npz must equal
    them bit for bit."""
    model, om = _models({"turn_models": inp.turn_models, "replenish_models": inp.start_models})
    seeds = [load_npz(out / "grad" / f"grad_{w}_{int(e)}.npz") for w, e in grad]
    dirs = {r: directions(seeds, model, om, r) for r in ROLES}
    _match_or_save_directions(out / "directions.npz", dirs, "the gradient set's directions")
    return dirs


def _match_or_save_directions(path: Path, dirs: Mapping[str, Mapping[str, np.ndarray]], what: str) -> None:
    """Write directions.npz, or, resuming, refuse unless the file holds exactly `dirs` bit for bit."""
    if path.exists():
        old = load_directions(path)
        same = (set(old) == set(dirs) and all(set(old[r]) == set(dirs[r]) and all(
            np.array_equal(old[r][k], dirs[r][k]) for k in dirs[r]) for r in dirs))
        if not same:
            raise Refused(f"directions.npz differs from {what}: refusing to resume")
    else:
        save_directions(path, dirs)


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
    """spec.json with the validity verdict, the rows as JSON lines, reading.json (task 1.4: D3, D7, D8) and the
    RESULT.md skeleton. Exit 2 when invalid."""
    doc, rows, grows, steps = readings_doc(out)
    problems = doc["problems"]
    spec = {**spec, "status": doc["status"], "problems": problems,
            "eval_rows": len(rows), "gradient_rows": len(grows),
            "void_steps": sorted(k for k, s in steps.items() if s.get("void")), "readings": doc["readings"]}
    if spec.get("dry_run"):
        spec["reading"] = "not a reading (dry run)"
    with open(out / "eval_rows.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True, default=float) + "\n")
    _write_atomic(out / "reading.json", doc)
    _write_atomic(out / "spec.json", spec)
    (out / "RESULT.md").write_text(result_md(doc, spec))
    print(f"[credit_horizon] {spec['status']}{' (dry run: not a reading)' if spec.get('dry_run') else ''}: "
          f"{len(rows)} evaluation rows, {len(grows)} gradient seeds, readings "
          f"{doc['readings']}, reproducibility {doc['reproducibility']}"
          + (f"; problems {problems}" if problems else ""), flush=True)
    return 2 if problems else 0


# --- the readings (task 1.4; design.md D3, D7, D8) ---

READING_FORMAT = "m6-credit-horizon-reading-v1"
PART_A_SPLITS = 2000  # D3: "over 2,000 random equal splits of the 48 seeds"
PART_A_SEED = 2026112704  # the splits' and the null's streams: [seed, role index, discount index, 0 | 1]
ALIGNED_SE = 3.0  # D8: `aligned` needs P >= 3 SE (and P > 0)
TRAP_SE = 3.0  # D8: `myopic_trap` needs P <= -3 SE for at least one short discount
HORIZON_SE = 2.0  # D7: `horizon_matters` when the contrast is >= 2 SE (and > 0)
UNDERPOWERED_SE = 8.0  # design.md Risks: a `flat` reading whose SE is above 8 units is underpowered
SHORT: tuple[str, ...] = ("g0.5", "g0.8")  # D8's two short discounts
LONG = "g0.99"  # the objective's own discount, the control (D2)
P_STEPS: tuple[tuple[int, float], ...] = ((1, 0.1), (1, 0.3))  # D7: P averages Δ at + 0.1 and + 0.3
SLOPE_STEPS: tuple[tuple[int, float], tuple[int, float]] = ((1, 0.3), (-1, 0.3))  # D7: [Δ(+0.3) − Δ(−0.3)] / 2
OUTCOMES: tuple[str, ...] = ("units", "reward")  # the deciding outcome, and the training reward (reported)


def thresholds() -> dict[str, Any]:
    """Every number the readings depend on; reading.json records it and v24 (task 1.5) freezes it."""
    return {"part_a_splits": PART_A_SPLITS, "part_a_seed": PART_A_SEED, "null_draws": pw.DRAWS,
            "null_quantile": 0.95, "aligned_se": ALIGNED_SE, "trap_se": TRAP_SE, "horizon_se": HORIZON_SE,
            "underpowered_se": UNDERPOWERED_SE, "short": list(SHORT), "long": LONG,
            "p_steps": [list(s) for s in P_STEPS], "slope_steps": [list(s) for s in SLOPE_STEPS]}


def _gkey(gamma: float) -> str:
    return f"g{gamma:g}"


def row_space_coords(x: np.ndarray) -> np.ndarray:
    """The seeds' gradients in coordinates of their own row space: x = c · Vᵀ with orthonormal rows Vᵀ (thin SVD),
    so every inner product between linear combinations of the seeds, centred ones included, is unchanged, and with
    it every cosine D3 reads. `m6_power.detection` then runs unchanged on (seeds × seeds) instead of (seeds × P):
    its (2,000 × P) temporaries would be ~0.44 GB each for the gates' 27,363 parameters."""
    x = np.asarray(x, np.float64)
    if x.shape[1] <= x.shape[0]:
        return x
    u, s, _vt = np.linalg.svd(x, full_matrices=False)
    return u * s


def split_half_cosines(x: np.ndarray, rng: np.random.Generator, splits: int = PART_A_SPLITS) -> np.ndarray:
    """D3: the cosine between the mean gradients of two halves of the seeds, one value per random equal split (a
    random permutation, first m // 2 against the next m // 2; an odd seed out)."""
    m = len(x)
    h = m // 2
    perm = np.argsort(rng.random((splits, m)), axis=1)
    w1 = np.zeros((splits, m))
    w2 = np.zeros((splits, m))
    rows = np.arange(splits)[:, None]
    w1[rows, perm[:, :h]] = 1.0 / h
    w2[rows, perm[:, h:2 * h]] = 1.0 / h
    return pw._cos_rows(w1 @ x, w2 @ x)


def part_a(seeds: Sequence[Mapping[str, Any]], roles: Sequence[str] = ROLES) -> dict[str, dict[str, Any]]:
    """D3, per role and discount: the median split-half cosine over `PART_A_SPLITS` random equal splits of the
    seeds, against the 95th percentile of `m6_power.detection`'s zero-signal null (μ = 0, each half `n` = m // 2
    seeds resampled from the centred per-seed gradients; 24 per half at 48 seeds). `reproducible` if the median
    exceeds it, else `not_reproducible`. `seeds` = `load_npz` dicts, in any order (sorted by world-episode here)."""
    out: dict[str, dict[str, Any]] = {}
    seeds = sorted(seeds, key=lambda s: (str(s["world"]), int(s["episode"])))
    gammas = tuple(seeds[0]["gammas"]) if seeds else GAMMAS
    if any(tuple(s["gammas"]) != gammas for s in seeds):
        raise ValueError("the seeds' gradients were taken at different discounts")
    for role in roles:
        ri = ROLES.index(role)
        out[role] = {}
        for gi, gm in enumerate(gammas):
            m = len(seeds)
            rec: dict[str, Any] = {"seeds": m, "per_half": m // 2, "splits": PART_A_SPLITS}
            if m < 2:
                out[role][_gkey(gm)] = {**rec, "median_cos": None, "null_q95": None, "reading": None,
                                        "reason": "fewer than 2 gradient seeds"}
                continue
            c = row_space_coords(np.stack([np.asarray(s["grads"][role][gi], np.float64) for s in seeds]))
            cos = split_half_cosines(c, np.random.default_rng([PART_A_SEED, ri, gi, 0]))
            _power, q95 = pw.detection(c, 0.0, m // 2, np.random.default_rng([PART_A_SEED, ri, gi, 1]))
            med = float(np.median(cos))
            out[role][_gkey(gm)] = {**rec, "median_cos": med, "null_q95": float(q95),
                                    "cos_q05": float(np.quantile(cos, 0.05)),
                                    "cos_q95": float(np.quantile(cos, 0.95)),
                                    "reading": "reproducible" if med > q95 else "not_reproducible"}
    return out


def _stat(v: Sequence[float]) -> dict[str, Any]:
    """Mean and standard error over episodes (ddof 1); undefined below 2 episodes."""
    n = len(v)
    if n == 0:
        return {"n": 0, "mean": None, "se": None}
    a = np.asarray(v, np.float64)
    return {"n": n, "mean": float(a.mean()), "se": float(a.std(ddof=1) / math.sqrt(n)) if n > 1 else None}


def _index(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, int], dict[str, Mapping[str, Any]]]:
    idx: dict[tuple[str, int], dict[str, Mapping[str, Any]]] = {}
    for r in rows:
        idx.setdefault((str(r["world"]), int(r["episode"])), {})[str(r["arm"])] = r
    return idx


def _share(rows: Sequence[Mapping[str, Any]], key: str) -> float | None:
    return float(np.mean([bool(r[key]) for r in rows])) if rows else None


def _paired(idx: Mapping[tuple[str, int], Mapping[str, Mapping[str, Any]]], arms: Sequence[str], base: str
            ) -> list[tuple[str, int]]:
    """The episodes on which the base and every arm in `arms` have a row, in sorted order."""
    return sorted(k for k, a in idx.items() if base in a and all(x in a for x in arms))


def step_status(cfg: CHConfig, steps: Mapping[str, Mapping[str, Any]], arm: str) -> str:
    """`played`, `void` (its calibration reached the search bound or missed the tolerance) or `cut` (sizing.md's
    rule, or a dry-run filter, left it out)."""
    if arm not in {a["arm"] for a in stepped_arms(cfg)}:
        return "cut"
    s = steps.get(arm)
    if s is None:
        return "missing"
    return "void" if s.get("void") else "played"


def arm_stats(idx: Mapping[tuple[str, int], Mapping[str, Mapping[str, Any]]], arm: str, base: str = "base"
              ) -> dict[str, Any]:
    """One arm against its base on the episodes both played: mean Δ of each outcome with its SE, deaths and the
    run-down and starvation shares of arm and base over those same episodes, and the differing decisions."""
    eps = _paired(idx, [arm], base)
    a = [idx[k][arm] for k in eps]
    b = [idx[k][base] for k in eps]
    out: dict[str, Any] = {"n": len(eps)}
    for o in OUTCOMES:
        out[f"d_{o}"] = _stat([float(x[o]) - float(y[o]) for x, y in zip(a, b)])
    out.update({"deaths": sum(bool(x["dead"]) for x in a), "base_deaths": sum(bool(y["dead"]) for y in b),
                "rundown_share": _share(a, "rundown"), "base_rundown_share": _share(b, "rundown"),
                "starved_share": _share(a, "starved"), "base_starved_share": _share(b, "starved")})
    diff = [x.get("differ") for x in a if x.get("differ") is not None]
    if diff:
        d, n = sum(int(x[0]) for x in diff), sum(int(x[1]) for x in diff)
        out["differ"] = [d, n]
        out["differ_share"] = d / n if n else 0.0
        out["differ_turns"] = {t: [sum(int((x.get("differ_turns") or {}).get(t, [0, 0])[0]) for x in a),
                                   sum(int((x.get("differ_turns") or {}).get(t, [0, 0])[1]) for x in a)]
                               for t in TURNS}
    return out


def direction_stats(idx: Mapping[tuple[str, int], Mapping[str, Mapping[str, Any]]], cfg: CHConfig,
                    steps: Mapping[str, Mapping[str, Any]], role: str, direction: str) -> dict[str, Any]:
    """D7 for one direction. P = the mean over episodes of the average of Δ at the + arms of `P_STEPS`; SE over
    episodes after averaging inside each episode. A void or cut + arm drops out of that average (P then rests on
    the other + arm, `p_arms` says which); both out → P undefined. The slope [Δ(+0.3) − Δ(−0.3)] / 2 is paired by
    episode and undefined when either arm is void or cut. Both on consumer units and on the training reward."""
    p_status = {arm_id(role, direction, s, t): step_status(cfg, steps, arm_id(role, direction, s, t))
                for s, t in P_STEPS}
    p_arms = [a for a, st in p_status.items() if st == "played"]
    out: dict[str, Any] = {"p_arms": p_arms, "p_status": p_status}
    eps = _paired(idx, p_arms, "base") if p_arms else []
    for o in OUTCOMES:
        out[f"p_{o}"] = _stat([fmean(float(idx[k][a][o]) - float(idx[k]["base"][o]) for a in p_arms)
                               for k in eps])
    hi, lo = (arm_id(role, direction, s, t) for s, t in SLOPE_STEPS)
    sl = {a: step_status(cfg, steps, a) for a in (hi, lo)}
    out["slope_status"] = sl
    eps = _paired(idx, [hi, lo], "base") if all(v == "played" for v in sl.values()) else []
    for o in OUTCOMES:
        out[f"slope_{o}"] = _stat([(float(idx[k][hi][o]) - float(idx[k][lo][o])) / 2.0 for k in eps])
    return out


def _avg_p(idx: Mapping[tuple[str, int], Mapping[str, Mapping[str, Any]]], k: tuple[str, int], arms: Sequence[str],
           o: str) -> float:
    return fmean(float(idx[k][a][o]) - float(idx[k]["base"][o]) for a in arms)


def contrast(idx: Mapping[tuple[str, int], Mapping[str, Mapping[str, Any]]], short: Mapping[str, Any],
             long: Mapping[str, Any]) -> dict[str, Any]:
    """D7: P(short) − P(0.99), paired by episode (each episode's + average of the one minus the other's), on units
    and on the training reward; `horizon_matters` when the units contrast is > 0 and >= `HORIZON_SE` SE."""
    sa, la = short["p_arms"], long["p_arms"]
    eps = _paired(idx, list(sa) + list(la), "base") if sa and la else []
    out: dict[str, Any] = {}
    for o in OUTCOMES:
        st = _stat([_avg_p(idx, k, sa, o) - _avg_p(idx, k, la, o) for k in eps])
        out[o] = {**st, "horizon_matters": bool(st["se"] is not None and st["mean"] > 0
                                                 and st["mean"] >= HORIZON_SE * st["se"])}
    out["horizon_matters"] = out["units"]["horizon_matters"]
    return out


def side_effect_failures(dstat: Mapping[str, Any], arms: Mapping[str, Mapping[str, Any]]
                         ) -> list[str]:
    """D8's clauses at `direction`'s + arms (those P rests on): deaths not above the base's and run-down share not
    above the base's, both counted over the episodes the arm and the base share. Returns the failed clauses."""
    out = []
    for a in dstat["p_arms"]:
        s = arms[a]
        if s["deaths"] > s["base_deaths"]:
            out.append(f"{a}: deaths {s['deaths']} > base {s['base_deaths']} (of {s['n']})")
        if s["rundown_share"] is not None and s["rundown_share"] > s["base_rundown_share"]:
            out.append(f"{a}: run-down share {s['rundown_share']:.4f} > base {s['base_rundown_share']:.4f}")
    return out


def role_reading(dirs: Mapping[str, Mapping[str, Any]], arms: Mapping[str, Mapping[str, Any]]
                 ) -> dict[str, Any]:
    """D8 from Part B's statistics only (Part A never enters). `aligned`: a short discount with P > 0 and
    P >= 3 SE whose + arms pass both side-effect clauses; `myopic_trap`: P < 0 for both short discounts and
    P <= −3 SE for at least one; `flat`: anything else, naming the failed side-effect clauses when a short
    discount met the P clause. A short discount whose P is undefined (both + arms void) meets neither clause, so
    it cannot make `aligned` and it blocks `myopic_trap`. A `flat` reading whose largest short-discount SE is
    above `UNDERPOWERED_SE` units is underpowered."""
    met, failed, notes = [], [], []
    ps = {d: dirs[d]["p_units"] for d in SHORT if d in dirs}
    for d in SHORT:
        p = ps.get(d)
        if p is None or p["se"] is None:
            notes.append(f"{d}: P undefined ({'not tested' if d not in dirs else 'no played + arm or < 2 episodes'})")
            continue
        if p["mean"] > 0 and p["mean"] >= ALIGNED_SE * p["se"]:
            f = side_effect_failures(dirs[d], arms)
            if f:
                failed += [f"{d} {x}" for x in f]
            else:
                met.append(d)
    defined = [p for p in ps.values() if p is not None and p["se"] is not None]
    if met:
        reading = "aligned"
    elif (len(defined) == len(SHORT) and all(p["mean"] < 0 for p in defined)
          and any(p["mean"] <= -TRAP_SE * p["se"] for p in defined)):
        reading = "myopic_trap"
    else:
        reading = "flat"
    ses = [p["se"] for p in defined]
    under = (bool(max(ses) > UNDERPOWERED_SE) if ses else None) if reading == "flat" else False
    return {"reading": reading, "deciding": met, "failed_clauses": failed if reading == "flat" else [],
            "underpowered": under, "max_short_se": max(ses) if ses else None, "notes": notes}


def part_b(rows: Sequence[Mapping[str, Any]], cfg: CHConfig, steps: Mapping[str, Mapping[str, Any]],
           role: str) -> dict[str, Any]:
    """One role's Part B: the base, every designed arm (played, void or cut), D7 per direction, the contrasts, the
    reading (D8), the tempered subsample and the zero steps. Reads the evaluation rows and the steps only."""
    idx = _index(rows)
    base_eps = sorted(k for k, a in idx.items() if "base" in a)
    brows = [idx[k]["base"] for k in base_eps]
    base = {"n": len(brows), "units": _stat([float(r["units"]) for r in brows]),
            "reward": _stat([float(r["reward"]) for r in brows]), "deaths": sum(bool(r["dead"]) for r in brows),
            "rundown_share": _share(brows, "rundown"), "starved_share": _share(brows, "starved")}
    arms: dict[str, dict[str, Any]] = {}
    for dn in DIRECTIONS:
        for s, t in STEPS:
            a = arm_id(role, dn, s, t)
            st = step_status(cfg, steps, a)
            rec: dict[str, Any] = {"direction": dn, "sign": s, "target": t, "status": st,
                                   "step": (steps.get(a) or {}).get("step"),
                                   "kl": (steps.get(a) or {}).get("kl")}
            if st == "played":
                rec.update(arm_stats(idx, a))
            arms[a] = rec
    dirs = {dn: direction_stats(idx, cfg, steps, role, dn) for dn in DIRECTIONS if dn in cfg.directions}
    contrasts = {d: contrast(idx, dirs[d], dirs[LONG]) for d in SHORT if d in dirs and LONG in dirs}
    reading = role_reading(dirs, arms)
    tempered = {}
    if cfg.tempered:
        for dn in cfg.directions:
            k = arm_id(role, dn, 1, cfg.tempered_target)
            st = "missing" if k not in steps else "void" if steps[k].get("void") else "played"
            tempered[f"tempered:{k}"] = {"status": st, **(arm_stats(idx, f"tempered:{k}", "tempered:base")
                                                          if st == "played" else {})}
    zero_eps = sorted(k for k, a in idx.items() if f"zero:{role}" in a)
    zero = {"n": len(zero_eps),
            "exact": all(signature(idx[k][f"zero:{role}"]) == signature(idx[k]["base"])
                         for k in zero_eps if "base" in idx[k])}
    return {"base": base, "arms": arms, "directions": dirs, "contrasts": contrasts,
            "horizon_matters": sorted(d for d, c in contrasts.items() if c["horizon_matters"]),
            **reading, "tempered": tempered if cfg.tempered else None, "zero": zero}


def interpretation(role: str, reading: str | None, repro: Mapping[str, Mapping[str, Any]] | None) -> str | None:
    """D8 "How Part A enters": it never changes the reading; it says what a reading means."""
    if reading is None:
        return None
    parts = []
    for d in SHORT:
        r = (repro or {}).get(d, {}).get("reading")
        if reading == "flat":
            parts.append(f"{d}: " + ("the gradient is real (reproducible) and does not convert at the tested steps"
                                      if r == "reproducible" else
                                      "the post-hoc finding did not replicate (not_reproducible)"
                                      if r == "not_reproducible" else "Part A undefined"))
        else:
            parts.append(f"{d}: Part A {r or 'undefined'}")
    return f"{role} {reading}; " + "; ".join(parts)


def analyse(rows: Sequence[Mapping[str, Any]], steps: Mapping[str, Mapping[str, Any]], cfg: CHConfig,
            seeds: Sequence[Mapping[str, Any]], problems: Sequence[str], dry_run: bool) -> dict[str, Any]:
    """reading.json: Part A per role and discount (D3), Part B per role (D7, D8), the interpretation that joins
    them. An invalid run (D9) keeps its statistics for diagnosis and gives no reading."""
    roles = [r for r in ROLES if r in cfg.roles]
    pa = part_a(seeds, roles) if seeds else {r: {} for r in roles}
    pb = {r: part_b(rows, cfg, steps, r) for r in roles}
    status = "invalid" if problems else "valid"
    readings = {r: (pb[r]["reading"] if status == "valid" else None) for r in roles}
    repro = {r: ({g: v["reading"] for g, v in pa[r].items()} if status == "valid" else None) for r in roles}
    doc = {"format": READING_FORMAT, "change": TAG, "status": status, "problems": list(problems),
           "dry_run": dry_run, "not_a_reading": dry_run,
           "note": "not a reading (dry run)" if dry_run else None,
           "thresholds": thresholds(), "config_sha256": config_hash(cfg), "gradient_seeds": len(seeds),
           "readings": readings, "reproducibility": repro,
           "underpowered": {r: pb[r]["underpowered"] for r in roles},
           "horizon_matters": {r: pb[r]["horizon_matters"] for r in roles},
           "interpretation": {r: interpretation(r, readings[r], pa[r]) for r in roles},
           "part_a": pa, "part_b": pb}
    return json.loads(json.dumps(doc, default=float, allow_nan=False))


def gradient_seeds(out: Path, pdoc: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """The gradient set's per-seed npz files (D2), as `load_npz` dicts, and a problem per missing file."""
    seeds, problems = [], []
    for w, e in pdoc["lists"]["grad"]:
        p = out / "grad" / f"grad_{w}_{int(e)}.npz"
        if p.exists():
            seeds.append(load_npz(p))
        else:
            problems.append(f"gradient seed {w}|{e} has no npz")
    return seeds, problems


def readings_doc(out: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """(reading.json's document, evaluation rows, gradient rows, steps) rebuilt from a run directory's files."""
    pdoc = json.loads((out / "plan.json").read_text())
    rows, grows, steps, problems = collect(out)
    seeds, sp = gradient_seeds(out, pdoc)
    doc = analyse(rows, steps, CHConfig.from_dict(pdoc["config"]), seeds, problems + sp, bool(pdoc["dry_run"]))
    return doc, rows, grows, steps


def _fmt(x: Any, nd: int = 1) -> str:
    return "—" if x is None else f"{x:+.{nd}f}" if isinstance(x, float) else str(x)


def _share_str(x: float | None) -> str:
    return "—" if x is None else f"{x:.3f}"


def _pse(s: Mapping[str, Any] | None, nd: int = 1) -> str:
    if not s or s.get("mean") is None:
        return "undefined"
    if s.get("se") is None:
        return f"{s['mean']:+.{nd}f} (n {s['n']})"
    return f"{s['mean']:+.{nd}f} ± {s['se']:.{nd}f} (n {s['n']})"


D11 = {
    "aligned": {"gates": "A step along the short-horizon gradient raised consumer units without more deaths or "
                         "run-down. This admits a proposal for a short-horizon E3 pilot of the gates (design.md D11), "
                         "best where RL has not run (42 producers, after a power check there). No training starts "
                         "without that proposal and a tranche.",
                "orderer": "A step along the short-horizon gradient raised consumer units without more deaths or "
                           "run-down: the first usable learning signal for the orderer. This admits a proposal to "
                           "train it (design.md D11); no training starts without that proposal and a tranche."},
    "myopic_trap": "Stepping toward short-horizon credit lost whole-episode units: short-horizon credit is closed for "
                   "this role, and DIAGNOSTICS 40 gains the mechanism with the measured loss (design.md D11).",
    "flat": "No step along the short-horizon gradient moved consumer units beyond the registered bound: RL of this "
            "role from this policy at 12 producers stays closed, now also at short horizons. The wording is \"does "
            "not convert at the tested steps\" (a line search along one fixed direction; design.md D11, Risks).",
}


def result_md(doc: Mapping[str, Any], spec: Mapping[str, Any]) -> str:
    """The RESULT.md skeleton (task 3.1 fills the prose): plain language first, then per role Part A, Part B with P
    and SE, the per-arm table, the controls and the contrast, the side effects, the tempered subsample, and the
    D11 paragraph keyed by the reading."""
    L: list[str] = ["# EXP-NNNN: the credit-horizon direction test (add-credit-horizon-test)", ""]
    if doc["dry_run"]:
        L += ["**Not a reading (dry run).** Nothing below decides anything.", ""]
    if doc["status"] != "valid":
        L += [f"**INVALID run (D9):** {'; '.join(doc['problems'])}. No reading is given.", ""]
    L += ["## In plain language", "",
          "_Fill in (task 3.1): the question (does a step along the gradient estimated at a short credit horizon "
          "improve whole episodes of the deployed policy?), what was measured, what the numbers mean, what "
          "changes because of them._", ""]
    L += ["Terms used below:", "",
          "- **P**: the mean change in consumer units over the evaluation episodes when the policy is stepped "
          "along a direction, averaged over the + 0.1 and + 0.3 steps; **SE**: its standard error over episodes. A "
          "step's size is matched by the policy change it causes (the mean per-decision KL divergence), not by its "
          "length.",
          f"- **Readings per role**: `aligned` = a step along a short-horizon gradient (γ 0.5 or 0.8) raised "
          f"consumer units by at least {ALIGNED_SE:g} SE without more deaths or more run-down than the unstepped "
          f"policy; `myopic_trap` = steps along both short-horizon gradients lost units, one by at least "
          f"{TRAP_SE:g} SE; `flat` = neither (no step moved units beyond the bound, or only a side-effect clause "
          "failed, which is then named).",
          f"- **`underpowered`**: a `flat` reading whose SE is above {UNDERPOWERED_SE:g} units, too noisy to rule "
          "out a gain of the expected size.",
          "- **Part A**, `reproducible` / `not_reproducible`: the gradient seeds are split at random into two equal "
          "halves 2,000 times; the median cosine between the two halves' mean gradients is `reproducible` if it "
          "exceeds the 95th percentile of the same cosine when there is no signal at all (the null, from "
          "`m6_power.detection`). It explains a reading, never changes it.",
          "- **slope**: half the difference between the + 0.3 and the − 0.3 step's change in units; "
          f"**contrast**: P along a short-horizon gradient minus P along the γ 0.99 gradient, paired by episode; "
          f"**`horizon_matters`**: that contrast is positive and at least {HORIZON_SE:g} SE.",
          "- **`void`**: the step size search could not reach the target KL, so that arm was not played; **`cut`**: "
          "the arm was dropped by the size rule to fit the compute budget.",
          "- **differing share**: the share of the role's decisions where the stepped policy chose differently "
          "from the unstepped one; **zero step**: a step of size 0 that must reproduce the unstepped episode "
          "exactly (a validity check); **tempered subsample**: the exploring training policy, stepped at + 0.3, on "
          "48 episodes (reported, never deciding).", ""]
    gloss = {"aligned": "aligned: a step raised consumer units", "myopic_trap": "myopic_trap: steps lost units",
             "flat": "flat: no step moved units beyond the bound"}
    for r, rd in (doc["readings"] or {}).items():
        under = " (underpowered: an SE above 8 units)" if doc["underpowered"].get(r) else ""
        L.append(f"- **{r}**: `{rd}` ({gloss.get(rd, 'no reading')}){under}. {doc['interpretation'][r] or ''}")
    L.append("")
    for r in doc["part_b"]:
        b = doc["part_b"][r]
        L += [f"## {r}", "", "### Part A: is the gradient the same on two halves of the seeds? (D3)", "",
              "| discount | median split-half cosine | null 95th pct | reading |", "|---|---:|---:|---|"]
        for g, v in doc["part_a"].get(r, {}).items():
            mc = "—" if v["median_cos"] is None else f"{v['median_cos']:.4f}"
            nq = "—" if v["null_q95"] is None else f"{v['null_q95']:.4f}"
            L.append(f"| {g} | {mc} | {nq} | {v['reading'] or '—'} |")
        L += ["", "### Part B: does a step change whole episodes? (D7, D8)", "",
              f"Reading: **{b['reading']}**" + (f" (deciding: {', '.join(b['deciding'])})" if b["deciding"] else "")
              + (f"; failed side-effect clauses: {'; '.join(b['failed_clauses'])}" if b["failed_clauses"] else "")
              + (f"; underpowered (largest short SE {b['max_short_se']:.1f})" if b["underpowered"] else "")
              + (f"; notes: {'; '.join(b['notes'])}" if b["notes"] else ""), "",
              "| direction | P units | P reward | slope units | P rests on | split-half cosine (Part A) |",
              "|---|---|---|---|---|---:|"]
        for dn, d in b["directions"].items():
            mc = doc["part_a"].get(r, {}).get(dn, {}).get("median_cos")
            L.append(f"| {dn} | {_pse(d['p_units'])} | {_pse(d['p_reward'], 3)} | {_pse(d['slope_units'])} | "
                     f"{', '.join(d['p_arms']) or 'nothing (void / cut)'} | {'—' if mc is None else f'{mc:.3f}'} |")
        L += ["", f"Base: {b['base']['n']} episodes, units {_pse(b['base']['units'])}, deaths {b['base']['deaths']}, "
              f"run-down share {b['base']['rundown_share']}, starved share {b['base']['starved_share']}.", "",
              "#### Per arm", "",
              "| arm | status | ε | Δ units | Δ reward | deaths (base) | run-down (base) | starved (base) | "
              "differing share |", "|---|---|---:|---|---|---|---|---|---:|"]
        for a, s in b["arms"].items():
            if s["status"] != "played":
                L.append(f"| {a} | {s['status']} | {_fmt(s['step'], 4)} | | | | | | |")
                continue
            L.append(f"| {a} | played | {_fmt(s['step'], 4)} | {_pse(s['d_units'])} | {_pse(s['d_reward'], 3)} | "
                     f"{s['deaths']} ({s['base_deaths']}) | {s['rundown_share']:.3f} ({s['base_rundown_share']:.3f}) "
                     f"| {s['starved_share']:.3f} ({s['base_starved_share']:.3f}) | "
                     f"{_share_str(s.get('differ_share'))} |")
        L += ["", "#### Controls and the contrast", "",
              f"The γ 0.99 direction and the random direction are the controls (rows above). Contrast P(short) − "
              f"P(0.99), paired by episode; `horizon_matters` when it is > 0 and ≥ {HORIZON_SE:g} SE:", ""]
        for d, c in b["contrasts"].items():
            L.append(f"- {d} − {LONG}: units {_pse(c['units'])} (horizon_matters {c['units']['horizon_matters']}), "
                     f"training reward {_pse(c['reward'], 3)}")
        L += ["", "#### Side effects", "", "_Deaths, run-down and starvation per arm are in the table; the reading's "
              "clauses compare each deciding direction's + arms with the base over the same episodes._", "",
              "#### Tempered subsample (reported, never deciding)", ""]
        if b["tempered"] is None:
            L.append("Not run (cut by the size rule or a dry-run filter).")
        else:
            for a, s in b["tempered"].items():
                L.append(f"- {a}: {s['status']}" + (f", Δ units {_pse(s['d_units'])}, Δ reward {_pse(s['d_reward'], 3)}"
                                                     if s["status"] == "played" else ""))
        L += ["", f"Zero steps: {b['zero']['n']} episodes, exact {b['zero']['exact']}.", "",
              "#### What it leads to (design.md D11)", ""]
        rd = (doc["readings"] or {}).get(r)
        txt = D11.get(rd) if rd else None
        L.append((txt[r] if isinstance(txt, dict) else txt) if txt else "No reading (invalid run).")
        L.append("")
    L += ["The independent read of F40 + v15 on fresh worlds at 12 and 42 producers remains open in every case; it "
          "is not part of this change.", ""]
    return "\n".join(L)


def _close(a: Any, b: Any) -> bool:
    """Same document: every non-float equal, every float within 1e-9 relative (a pod and a laptop's BLAS differ
    in the last bits of the split-half cosines)."""
    if isinstance(a, float) or isinstance(b, float):
        return (isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool)
                and not isinstance(b, bool) and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    return a == b


def recompute(out: Path) -> int:
    """Rebuild reading.json from the pulled rows, steps and npz; MATCH or MISMATCH. Exit 0 only on MATCH of a
    valid run; a MISMATCH, or an invalid run (D9), exits 2."""
    kind = json.loads((out / "plan.json").read_text()).get("check")
    if kind == CHECK:
        return recompute_check(out)
    if kind == CONTRAST:
        return recompute_contrast(out)
    doc, _rows, _grows, _steps = readings_doc(out)
    old = json.loads((out / "reading.json").read_text())
    same = _close(doc, old)
    print(f"[credit_horizon] recompute {'MATCH' if same else 'MISMATCH'} ({doc['status']})", flush=True)
    return 0 if same and doc["status"] == "valid" else 2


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
            "billed_vcpu_h": billed, "episodes": {"gradient": cfg.grad_episodes * cfg.siblings, "eval_base": n,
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
    """A real run needs the pinned v24 (task 1.5): present, SHA-256 equal to the pin, format v24, and every
    constant, threshold and rule the code would use equal to v24's (the document rebuilt from the code on v24's own
    lists must equal the file)."""
    from ..eval.provenance import sha256_file

    path = PREREG_V24_PATH if path is None else Path(path)
    pinned = PREREG_V24_SHA256 if pinned is None else pinned
    if pinned is None:
        return ["no pinned m6_prereg_v24.json (task 1.5)"]
    if not path.exists() or sha256_file(str(path)) != pinned:
        return [f"{path.name} does not match its pinned SHA-256"]
    doc = json.loads(path.read_text())
    if doc.get("format") != PREREG_FORMAT or "config" not in doc or "lists" not in doc:
        return [f"{path.name} is not a {PREREG_FORMAT} document with a config and lists"]
    code = json.loads(json.dumps(registered_prereg_v24(doc["lists"])))
    diff = sorted(k for k in set(doc) | set(code) if doc.get(k) != code.get(k))
    if diff:
        return [f"the v24 pre-registration differs from the code in {diff}"]
    return []


def input_problems(inp: Inputs) -> list[str]:
    """The checkpoint and input SHA-256s / content hashes v24 records (D9)."""
    from ..eval.provenance import sha256_file
    from . import m6_fork_audit as fa
    from . import m6_imitation as im

    p = []
    if sha256_file(inp.turn_models) != fa.TURN_MODELS_SHA256:
        p.append("--turn-models is not EXP-0126's models.pt")
    if sha256_file(inp.start_models) != fa.START_MODELS_SHA256:
        p.append("--start-models is not EXP-0110's start_models.pt")
    if sha256_file(inp.calibration_path) != CALIBRATION_SHA256:
        p.append("--exp0110's calibration.json is not EXP-0110's")
    if inp.ts.training.get("content_hash") != TRAINING_WORLDS_HASH:
        p.append("--training-dir is not EXP-0058 bar's training set")
    if inp.ts.schedule.get("content_hash") != SCHEDULE_HASH:
        p.append("--training-dir's schedule.json is not EXP-0058 bar's")
    if inp.atlas_hash != im.REGISTERED_ATLAS_HASH:
        p.append("not the registered atlas v2")
    return p


def frozen_list_problems(frozen: Mapping[str, Any], lists: Mapping[str, Sequence[Sequence[Any]]],
                         timing_scale: float | None = None) -> list[str]:
    """The lists a real run rebuilds must be v24's: the gradient set whole, the evaluation set a prefix of the
    frozen one (sizing.md's cut keeps a prefix, never below the floor), the timing seed and its scale exactly."""
    p = []
    for name, xs in lists.items():
        got = [[str(w), int(e)] for w, e in xs]
        ref = [[str(w), int(e)] for w, e in frozen.get(name) or []]
        if name == "eval":
            ok = len(got) <= len(ref) and got == ref[:len(got)]
        else:
            ok = got == ref
        if not ok:
            p.append(f"the {name} list differs from v24's frozen {name} list")
    if "timing" in lists and timing_scale is not None and float(timing_scale) != float(frozen.get("timing_scale")):
        p.append("the timing seed's cost scale differs from v24's")
    return p


def real_run_problems(*, prereg: Sequence[str], inp: Inputs, source_commit: str,
                      lists: Mapping[str, Sequence[Sequence[Any]]], timing_scale: float | None = None,
                      prereg_path: Path | None = None) -> list[str]:
    """D9 and task 1.5: the pin (and the code equal to v24), the checkpoint and input SHA-256s, a 40-hex source
    commit, the lists equal to v24's frozen lists, train-split worlds with a recorded bar, and no overlap between
    the lists or with an earlier stage (this change's own other stages included)."""
    p = list(prereg) + input_problems(inp)
    if not (len(source_commit) == 40 and all(ch in "0123456789abcdef" for ch in source_commit)):
        p.append("--source-commit is not a 40-hex commit")
    path = PREREG_V24_PATH if prereg_path is None else Path(prereg_path)
    if not prereg and path.exists():
        p += frozen_list_problems(json.loads(path.read_text())["lists"], lists, timing_scale)
    elif not prereg:
        p.append(f"no {path.name} to compare the lists with")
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


# --- the pre-registration v24 (task 1.5): frozen before any data, pinned above ---

LIST_KEYS: tuple[str, ...] = ("grad", "eval", "timing", "timing_scale")
SUPERVISOR_DECISIONS_V24: list[str] = [
    "2026-11-27, 1.1 -> 1.3 (reward scale on fresh world-episodes): unit_scale = horizon / the mean of the world's "
    "recorded bars in EXP-0110's calibration.json; a real run refuses a world with no recorded bar; a dry run plays "
    "scale 1.0, flagged unit_scale_from_bar false",
    "2026-11-27, 1.1 (exploration RNG stream): default_rng([PROJ_SEED, 24, sha256(world), episode, sibling]) "
    "instead of EXP-0130's [PROJ_SEED, 44, episode, sibling]",
    "2026-11-27, 1.3 (tempered subsample base): the tempered subsample gets its own tempered base arm on the same "
    "48 episodes with paired draws; its 48 episodes are in the estimate and are cut with the subsample",
    "2026-11-27, 1.4 (edge rules of the readings, before any data): as readings.part_b.edge_rules; Part A's null on "
    "SVD-reduced gradients (a change of form only: m6_power.detection's null depends on the data only through "
    "inner products)",
]


def power_fingerprint() -> str:
    """Content hash of what Part A's null and the random direction read from `m6_power`: the source of
    `_cos_rows`, `detection` (its 0.95 quantile and its draw count's default) and `direction`, plus `DRAWS` and
    `ROLES`. A fingerprint of these, not the whole file, so an unrelated edit of m6_power.py does not void v24."""
    import inspect

    src = "\n".join(inspect.getsource(f) for f in (pw._cos_rows, pw.detection, pw.direction))
    src += json.dumps({"DRAWS": pw.DRAWS, "ROLES": list(pw.ROLES)}, sort_keys=True)
    return hashlib.sha256(src.encode()).hexdigest()


def registered_lists(inp: Inputs) -> dict[str, Any]:
    """The lists the code builds from the registered inputs at the registered (uncut) config: the gradient and
    evaluation sets (D2, D6) and the timing seed with its cost scale (task 2.1)."""
    lists = fresh_lists(inp.train_worlds, CHConfig())
    picks, scale = timing_list(inp.ts.costs, inp.train_worlds)
    return {"grad": lists["grad"], "eval": lists["eval"], "timing": picks, "timing_scale": scale}


def registered_prereg_v24(lists: Mapping[str, Any]) -> dict[str, Any]:
    """The v24 document: the code's constants, thresholds and rules, with the given frozen lists."""
    from . import m6_fork_audit as fa
    from . import m6_imitation as im

    cfg = CHConfig()
    x, y = mp.side_effect_xy()
    frozen = {k: [[str(w), int(e)] for w, e in lists[k]] for k in ("grad", "eval", "timing")}
    frozen["timing_scale"] = float(lists["timing_scale"])
    return {
        "format": PREREG_FORMAT, "change": TAG,
        "task": "1.5 (frozen before any data; the timing seed 2.1 and the direction test 3.1 run under it)",
        "policy": "F40 + v15 turn heads (EXP-0126 models.pt; replenish and the turn heads greedy and frozen) with "
                  "EXP-0110's start_models.pt replenish and EXP-0100's orderer (inside models.pt); the deployed arms "
                  "through m6_onpolicy.deployed_policies, producer heads greedy, the orderer's keyed softmax draw",
        "roles": {"gates": "F40's trunk + investment gates (model.trainable()); a step also moves the greedy turn "
                           "heads' inputs through the shared trunk",
                  "orderer": "every parameter of EXP-0100's orderer"},
        "checkpoints_sha256": {"turn_models (EXP-0126 artifacts/models.pt)": fa.TURN_MODELS_SHA256,
                               "start_models (EXP-0110 artifacts/start_models.pt)": fa.START_MODELS_SHA256},
        "inputs_sha256": {"calibration.json (EXP-0110 artifacts), file SHA-256": CALIBRATION_SHA256,
                          "training_worlds.json (EXP-0058 bar), content hash": TRAINING_WORLDS_HASH,
                          "schedule.json (EXP-0058 bar), content hash": SCHEDULE_HASH,
                          "atlas_v2.json (EXP-0052 reclassified), content hash": im.REGISTERED_ATLAS_HASH},
        "config": asdict(cfg), "config_sha256": config_hash(cfg),
        "lists": frozen,
        "world_episodes": {
            "training_worlds": "EXP-0058 bar's 12-producer train list (m6_imitation._training: the training set's "
                               "world-episodes minus the monitor set); a world the atlas holds must be in its train "
                               "split",
            "stages": stage_names(False), "dry_run_stages": stage_names(True),
            "episode_seeds": "world_space.episode_seeds(world, n, stage) (prefix-stable)",
            "order": "worlds sorted by sha256(f'{sample_seed}|{grad or eval}|{world}'), episode j of every world "
                     "before episode j + 1 of any (round_robin); the gradient set 1 episode on each of the first 48 "
                     "worlds, the evaluation set 3 per world (192)",
            "subsets": "zero-step arms on the first zero_episodes (8), the tempered subsample on the first "
                       "tempered_episodes (48) evaluation episodes; the calibration set on the first "
                       "calibration_seeds (2) gradient seeds",
            "cut": "a cut of the evaluation set keeps a prefix of the frozen list (never below eval_floor)",
            "timing": "the 5 train worlds whose recorded cost (training_worlds.json cost_s, the max over its "
                      "entries) is nearest the train worlds' mean, one episode of the timing stage each; the first "
                      "is the gradient seed, the other 4 the evaluation episodes; scale = that mean / the picks' "
                      "mean, multiplied into every timed second",
            "earlier_stages": list(earlier_stages()), "earlier_depth": EARLIER_DEPTH,
            "collision_rule": "refused: a duplicate inside a list, a world-episode in two lists, any episode among "
                              "the first earlier_depth of an earlier stage on that world, or of this change's other "
                              "stages (timing, dry-run salts)"},
        "gradient": {
            "discounts": list(GAMMAS), "siblings": SIBLINGS,
            "estimator": "g_s(γ) = (1 / G) Σ_siblings Σ_decisions A_t(γ) ∇ log π(a), A_t(γ) = E3's per-cycle "
                         "leave-one-out advantage on the γ-discounted return-to-go (m6_stage0.advantages); the "
                         "log-probability recomputed at the unstepped weights (m6_onpolicy.decision_logp, "
                         "m6_mappo.orderer_logp); decisions past a sibling's rewards carry no weight",
            "exploration": "EXP-0130's: gates Bernoulli(σ(logit / T)) at v9's temperatures, replenish and the turn "
                           "heads greedy, the orderer's keyed softmax draw, EXP-0110's Φ at full λ",
            "explore_temps": asdict(EXPLORE_TEMPS),
            "exploration_rng": "numpy default_rng([PROJ_SEED, 24, int.from_bytes(sha256(world)[:8], 'big'), "
                               "episode % 2**31, sibling])",
            "proj_seed": s0.PROJ_SEED, "rng_tag": RNG_TAG,
            "draw_key": "sibling i plays DrawKey(world, episode, replicate_base + i)", "replicate_base": REPLICATE_BASE,
            "reward": "Φ (env.potential.PotentialTracker) with EXP-0110's calibration.json weights at full λ "
                      "(lam, mu from per_size['12'], x, y, nu = horizon), per-cycle rewards times unit_scale",
            "unit_scale_rule": "horizon / mean of the world's recorded bars (calibration.json 'bar', keys "
                               "'world|episode'); a real run refuses a world with none",
            "npz_format": NPZ_FORMAT},
        "directions": {
            "names": list(DIRECTIONS),
            "gradient_directions": "g<γ> = unit(mean over the gradient seeds of g_s(γ)), float64, role_params order",
            "random": "m6_power.direction(n, role', k), role' = 'producer' for the gates (as m6_stage0c.perturbed; "
                      "torch.Generator seed 7000 + 100 * m6_power.ROLES.index(role') + k), renormalised in float64",
            "random_k": {"gates": RANDOM_K, "orderer": RANDOM_K},
            "random_k_note": "the gates' k = 0 is EXP-0130's direction k = 0; the orderer's is EXP-0111's orderer "
                             "direction k = 0 in kind, on EXP-0100's orderer"},
        "steps": {
            "steps": [list(x) for x in STEPS], "kl_tolerance": KL_TOLERANCE, "tempered_target": cfg.tempered_target,
            "stepped_model": "θ0 + ε·d on the role's parameters (ε·d in float64, rounded once to float32); the "
                             "other role untouched; in memory only, never saved",
            "kl": {"gates": "mean over the calibration set of m6_onpolicy.decision_kl(θ0 parts, stepped parts) = "
                            "KL(π_θ0 ‖ π_θ0+εd) at explore_temps (Bernoulli KL of the tempered gates)",
                   "orderer": "mean over the calibration set's stream decisions of Σ over slots with >= 2 eligible "
                              "of KL(softmax(θ0 logits) ‖ softmax(stepped logits)), no temperature"},
            "calibration_set": "per role: the decisions of sibling 0 of the first calibration_seeds gradient seeds "
                               "(the start's exploring episode at explore_temps), concatenated in list order; every "
                               "k-th kept, k = max(1, len // kl_decisions), at most kl_decisions (600) per role; one "
                               "set per role (rows with two calibration digests make the run invalid)",
            "kl_decisions": KL_DECISIONS,
            "bisection": "m6_stage0c.eps_for's: geometric midpoint over [lo, hi] for a fixed number of halvings, "
                         "kl(mid) > target -> hi = mid else lo = mid; ε = sqrt(lo * hi), KL re-evaluated there",
            "eps_search": {r: list(v) for r, v in EPS_SEARCH.items()},
            "minus_side": "a bisection on −d: ε > 0 with KL(θ0 − ε·d) = target; the arm plays step = −ε",
            "void_rules": ["upper_bound: hi never moved (KL below the target up to the bound)",
                           "lower_bound: lo never moved (KL above the target already at the lower bound)",
                           "tolerance: |KL(ε) / target − 1| > kl_tolerance",
                           "a void step plays no arm; it is reported"]},
        "evaluation": {
            "arms": "base; per role x direction x step the stepped arm (+0.1, +0.3, −0.3; 24); zero:<role> = the "
                    "random direction at ε = 0 on the first zero_episodes; tempered:base and tempered:<role>:<d>:+0.3 "
                    "(8) on the first tempered_episodes, reusing the deployed arms' calibrated +0.3 ε",
            "draw_key": "DrawKey(world, episode, eval_replicate) in every arm", "eval_replicate": cfg.eval_replicate,
            "deployed": "m6_onpolicy.deployed_policies(stepped model, stepped orderer)",
            "tempered": "m6_onpolicy.OnPolicy(m, m, o, rng, explore_temps) with rng = default_rng([PROJ_SEED, 25, "
                        "int.from_bytes(sha256(world)[:8], 'big'), episode % 2**31, 0]), the same stream in every "
                        "tempered arm (paired); Δ against tempered:base (supervisor decision)",
            "tempered_rng_tag": TEMPERED_RNG_TAG,
            "rows": "units (Φ tracker), env units, training reward, death, r_start, r_end, run-down (r_end < X "
                    "r_start), starved (a consumer fill < Y), starve share, holding, cycles, digests, step, the "
                    "share of the role's greedy decisions differing from the base on the arm's own states, the "
                    "differing fund / accept turn decisions",
            "side_effect_xy": [x, y],
            "zero_signature": list(ZERO_SIGNATURE),
            "differ": "gates: each of the 3 investment gate bits per producing decision; orderer: every routed slot "
                      "with >= 2 eligible producers (keyed pick under stepped vs base logits, same key); turns: "
                      "fund fill order of >= 2 requests, accept bits and run order"},
        "size_rule": {
            "steps": ["billed = (Σ phase walls + setup_seconds) x pod_workers / 3600 from the timing seed (seconds x "
                      "its scale) at the default sizes; phase walls: the gradient set and the calibrations in rounds "
                      "of equal tasks, the evaluation as max(CPU-s / pod_workers, the longest episode task)",
                      "limit = (tranche_vcpu_h − billed so far) / stop_factor",
                      "cut in order until it fits: " + ", ".join(n for n, _f in SIZE_CUTS)
                      + ", then the evaluation set down to the largest size >= eval_floor that fits",
                      "never cut: the base, the + arms of g0.5 / g0.8 / g0.99, the zero-step arms, the gradient set",
                      "floor: eval_floor evaluation and grad_floor gradient world-episodes, else the test does not "
                      "run (exit 3) and the shortfall and the default size's cost go to the user",
                      "stop = min(stop_factor x estimate, tranche_vcpu_h − billed so far)",
                      "a timing seed whose zero-step arms were not exact sizes nothing"],
            "cuts": [n for n, _f in SIZE_CUTS] + ["eval_episodes"],
            "tranche_vcpu_h": cfg.tranche_vcpu_h, "stop_factor": cfg.stop_factor, "eval_floor": cfg.eval_floor,
            "grad_floor": cfg.grad_floor, "pod_workers": cfg.pod_workers, "setup_seconds": cfg.setup_seconds},
        "readings": {
            "format": READING_FORMAT, "thresholds": thresholds(),
            "part_a": {
                "rule": "per role and γ: the median over part_a_splits random equal splits of the gradient seeds "
                        "(first m // 2 vs next m // 2 of a permutation) of the cosine between the halves' mean "
                        "gradients; reproducible iff the median > the null's q95, else not_reproducible",
                "null": "m6_power.detection(c, 0.0, m // 2, rng)[1], unchanged (0.95 quantile, DRAWS draws)",
                "form": "c = U·S of the thin SVD of the (seeds x parameters) gradient matrix: every inner product, "
                        "so every cosine, is unchanged (supervisor decision 1.4)",
                "streams": "splits default_rng([part_a_seed, role index, γ index, 0]), null [..., 1]; role index "
                           "gates 0 / orderer 1, γ index into (0.5, 0.8, 0.99)",
                "power_fingerprint": power_fingerprint(),
                "power_fingerprint_rule": "sha256 of inspect.getsource of m6_power._cos_rows, detection, direction "
                                          "+ json {DRAWS, ROLES}",
                "enters_part_b": "never; it only changes the interpretation sentence"},
            "part_b": {
                "delta": "Δ_e = units(arm, e) − units(base, e) on the episodes both played; SE ddof 1 over episodes",
                "P": "mean over episodes of the average of Δ_e over the direction's played + arms (+0.1, +0.3); SE "
                     "over episodes after averaging inside each episode; the same on the training reward (reported)",
                "slope": "mean over episodes of [Δ_e(+0.3) − Δ_e(−0.3)] / 2, paired",
                "contrast": "P(short) − P(g0.99) paired by episode, for g0.5 and for g0.8",
                "aligned": "some short discount (g0.5 or g0.8) has P > 0 and P >= aligned_se x SE, and every played "
                           "+ arm of that direction has deaths <= the base's and run-down share <= the base's",
                "myopic_trap": "both short P defined and < 0, and at least one <= −trap_se x SE",
                "flat": "anything else; failed_clauses names each failed side-effect clause of a short discount "
                        "that met the P clause",
                "edge_rules": [
                    "a void + arm drops out of P (P rests on the other + arm); both + arms void -> P undefined: no "
                    "aligned for that direction, and it blocks myopic_trap; a void − arm makes the slope undefined",
                    "arms cut by the size rule are shown cut and never enter a reading",
                    "both short contrasts are reported; horizon_matters needs contrast > 0 and >= horizon_se x SE "
                    "(one-sided); reported, never deciding",
                    "aligned needs P > 0 as well as P >= aligned_se x SE; bounds inclusive (>= / <=)",
                    "deaths and run-down are counted as episodes, over the episodes the arm shares with the base, on "
                    "the + arms P uses; starvation is reported, not a clause",
                    "underpowered = a flat reading whose larger short-discount SE > underpowered_se units",
                    "an invalid run (D9) gives no reading; a dry run is marked not a reading"]}},
        "validity": ["the zero-step arms equal the base exactly (signature incl. parameter and action digests, no "
                     "differing decision or turn decision), else invalid, exit 2",
                     "every planned row present once; every gradient seed's row and npz; every calibration; one "
                     "calibration set per role",
                     "a real run refuses: v24 not matching its pin; the code's constants, thresholds or rules not "
                     "equal to v24's; lists not equal to v24's frozen lists (evaluation: a prefix); any checkpoint or "
                     "input hash not v24's; a source commit that is not 40-hex; a world outside the train split or "
                     "without a bar; an overlap; dry-run filters; a sizes.json the registered rule does not "
                     "reproduce", "no model is saved (D9)"],
        "supervisor_decisions_2026_11_27": SUPERVISOR_DECISIONS_V24,
    }


def freeze(inp: Inputs, path: Path | None = None) -> str:
    """Write v24 from the code and the registered inputs (refused on any input or list problem); returns its
    SHA-256, to pin in PREREG_V24_SHA256."""
    from ..eval.provenance import sha256_file

    lists = registered_lists(inp)
    p = input_problems(inp) + list_problems(inp, {k: lists[k] for k in ("grad", "eval", "timing")}, dry_run=False)
    if p:
        raise Refused("cannot freeze v24: " + "; ".join(p))
    path = PREREG_V24_PATH if path is None else Path(path)
    path.write_text(json.dumps(registered_prereg_v24(lists), indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return sha256_file(str(path))


# === task 4.1: the random-direction check (design.md D12; pre-registration v25) ===
#
# EXP-0134 read the gates `aligned` along γ 0.5, but its one random gates direction (k = 0) gained as many units.
# D12 asks whether a KL-matched random step of F40's gates gains units in general: 4 more random directions
# (k = 1..4, the same rule and seed formula as k = 0), each at + KL 0.1 and + 0.3 (v24's calibration), on EXP-0134's
# 192 evaluation world-episodes with its draw key, plus the base re-played on all of them (it must equal EXP-0134's
# base row exactly) and one zero step on 8. EXP-0134's rows (base, the gates' g0.5 / g0.8 / g0.99 / random arms)
# enter the analysis unchanged; its run directory is a pinned reference.

CHECK = "random"  # plan.json "check": a D12 directory (recompute dispatches on it)
CHECK_FORMAT = "m6-credit-horizon-random-check-v1"
CHECK_READING_FORMAT = "m6-credit-horizon-random-check-reading-v1"
CHECK_ROLE = "gates"
RANDOM_CHECK_K: tuple[int, ...] = (1, 2, 3, 4)
CHECK_DIRECTIONS: tuple[str, ...] = tuple(f"random{k}" for k in RANDOM_CHECK_K)
REF_RANDOM = "random"  # EXP-0134's gates random direction, k = RANDOM_K = 0
REF_GRADIENTS: tuple[str, ...] = tuple(_gkey(gm) for gm in GAMMAS)
RANDOM_SET: tuple[str, ...] = (REF_RANDOM, *CHECK_DIRECTIONS)  # the 5 random directions (reported: R5, spread)
DECIDING_RANDOM: tuple[str, ...] = CHECK_DIRECTIONS  # fresh only (supervisor 4.1, option b): R and the count
FLIP_DIRECTIONS: tuple[str, ...] = (*REF_GRADIENTS, *RANDOM_SET)  # the 8 gates directions of the flip table
CONTRAST_GRADIENT = "g0.5"  # EXP-0134's deciding direction
GAIN_SE = 3.0  # `perturbation_gain`: mean R >= 3 SE (and > 0)
MIN_POSITIVE = 3  # ... and at least 3 of the 4 new random directions with P > 0
CONTRAST_SE = 3.0  # reported only: D / SE against this bar is shown, never a label
SENSITIVITY_DROP: tuple[int, ...] = (1, 2)  # the top-|value| episodes dropped (EXP-0134's sensitivity)
GATE_TYPES: tuple[str, ...] = ("restore", "upgrade", "expand")  # the 3 investment gate bits, action order
REF_FILES: tuple[str, ...] = ("plan.json", "steps.json", "directions.npz", "eval_rows.jsonl")
REF_COPIED: tuple[str, ...] = ("plan.json", "steps.json", "eval_rows.jsonl")  # copied into the run directory
# EXP-0134 artifacts/run (task 3.1, commit d5a72de) and artifacts/timing/timing.json (task 2.1)
EXP0134_SHA256: dict[str, str] = {
    "plan.json": "75b7227af68bde2993038b73e5896c84251309d0ef91e5d3884ecd38fc0ae14a",
    "steps.json": "871f60a8aecdb1b7f823be42c4120f34b24e3e750ba34763670e7bc2a34fba6f",
    "directions.npz": "f1d6903468e3c46e8784e6ab4bf98d36d8a8865dc1616d244c360b499dc42283",
    "eval_rows.jsonl": "b2156ea42dc951c8682b17b97e68f4b880de45da01b8f0d9f0a6f831597ddd76"}
EXP0134_TIMING_SHA256 = "7690b8b1e9320ced7d92508f2574da92a5fd68e27f7ed7c0d76879139ad1dbea"
CHECK_BILLED_SO_FAR = 15.46  # the tranche ledger after task 3.1 (0.22 + 15.24)
CHECK_REF_KEYS: tuple[str, ...] = ("horizon", "eval_replicate", "calibration_seeds", "kl_decisions", "sample_seed")
# The reference guard (EXP-0134's base row, recorded on another machine): ZERO_SIGNATURE minus `actions_digest`,
# which hashes raw float32 action bytes and can differ across hosts / torch builds on an identical episode (review
# round 1 of task 4.1: EXP-0134's first evaluation base re-played locally matched every other field). The
# zero-step arm, compared on the same machine, keeps the full ZERO_SIGNATURE.
REF_SIGNATURE: tuple[str, ...] = tuple(k for k in ZERO_SIGNATURE if k != "actions_digest")
CHECK_DRY_FILTERS: tuple[str, ...] = ("eval_episodes", "zero_episodes", "directions", "steps")
PREREG_V25_PATH = Path(__file__).resolve().parent / "registry" / "m6_prereg_v25.json"
PREREG_V25_SHA256: str | None = "0f8e3865c8ae1d7a45df364c23e996ae53f27090fd3b12f9698cb245bbe08a57"  # v25, task 4.1
PREREG_V25_FORMAT = "m6-prereg-v25"
DECISIONS_V25: list[str] = [
    "user, 2026-11-27, after EXP-0134: run the random-direction check (4 more random gates directions) before any "
    "pilot, ~7-8 vCPU-h inside the change's tranche",
    "supervisor, 2026-11-27, task 4.1: D12 as written (gates only, k = 1..4 at + KL 0.1 / 0.3 on EXP-0134's 192 "
    "evaluation world-episodes, base re-played and equal to EXP-0134's, zero step on 8, flip direction per gate "
    "type, the reading R / D at 3 SE and >= 3 of 5); sized from EXP-0134's measured per-item costs, no new timing "
    "seed",
    "supervisor, 2026-11-27, task 4.1 (D12 vs the spec 'a post-hoc analysis motivates and never decides'; before "
    "any check data): option (b), the deciding reading on fresh data only: R over k = 1..4, >= 3 SE, R > 0 and >= 3 "
    "of those 4 with P > 0; k = 0 and the contrasts D = P(g0.5) − R and D5 = P(g0.5) − R5 are reported, never "
    "deciding; a pilot citing 'gradient beats random' needs that contrast on fresh evaluation episodes. Also "
    "approved: the R > 0 clause, no registered cut (exit 3), the check's own sizes.json, calibration costed at "
    "42.6 s, flips on the calibration set for all 8 directions plus deployed flips for the 4 new ones",
    "supervisor, 2026-11-27, task 4.1 review (D12 amendment, before any check data): the re-played base is compared "
    "with EXP-0134's rows on REF_SIGNATURE = ZERO_SIGNATURE without actions_digest (raw float32 action bytes differ "
    "across hosts / torch builds on an identical episode); params_digest, the rewards / fill / demand / shock "
    "digests and every outcome stay in; the zero-step arm keeps the full ZERO_SIGNATURE (same machine); a preflight "
    "plays the first evaluation episode's base beside the calibrations and refuses (exit 2) on a REF_SIGNATURE "
    "difference before any evaluation episode",
]
CHECK_LEADS: dict[str, str] = {
    "perturbation_gain": "Random KL-matched steps of F40's gates gain consumer units in general (4 fresh random "
                         "directions): the gates' unit gain is a property of perturbing F40's gates, not of a "
                         "gradient direction. No pilot. DIAGNOSTICS 40 gets the branch, and the flip-direction "
                         "evidence (which way the changed gate decisions went) names the next diagnostic.",
    "no_general_gain": "Random KL-matched steps of F40's gates do not gain units in general (4 fresh random "
                       "directions): EXP-0134's random gain was one draw.",
    "uncredited": "Either way the `aligned` reading's unit gain stays uncredited to the gradient: a pilot proposal "
                  "citing \"gradient beats random\" needs that contrast on fresh evaluation episodes (D here re-uses "
                  "EXP-0134's rows and is reported only).",
}


def check_config() -> CHConfig:
    """D12's shape in v24's terms: the gates only, the 4 new random directions at + 0.1 and + 0.3, no gradient set
    of its own, no − arms, no tempered subsample, the zero step on the first 8 of 192 evaluation episodes, no cut
    (eval_floor = the full set). The keys in `CHECK_REF_KEYS` must equal the reference run's."""
    return CHConfig(grad_episodes=0, eval_episodes=192, zero_episodes=8, tempered=False, minus_arms=False,
                    roles=[CHECK_ROLE], directions=list(CHECK_DIRECTIONS), steps=[list(s) for s in P_STEPS],
                    zero_direction=CHECK_DIRECTIONS[0], eval_floor=192, grad_floor=0)


def ref_signature(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: row.get(k) for k in REF_SIGNATURE}


def check_k(direction: str) -> int:
    """`random<k>` → k (`m6_power.direction`'s index)."""
    if direction == REF_RANDOM:
        return RANDOM_K
    if not direction.startswith(REF_RANDOM) or not direction[len(REF_RANDOM):].isdigit():
        raise ValueError(f"not a random direction: {direction!r}")
    return int(direction[len(REF_RANDOM):])


def check_thresholds() -> dict[str, Any]:
    return {"gain_se": GAIN_SE, "min_positive": MIN_POSITIVE, "deciding_random": list(DECIDING_RANDOM),
            "reported_random": list(RANDOM_SET), "contrast_se_reported": CONTRAST_SE,
            "contrast_gradient": CONTRAST_GRADIENT,
            "p_steps": [list(s) for s in P_STEPS], "sensitivity_drop": list(SENSITIVITY_DROP), "cluster": "world"}


# --- the reference (EXP-0134's run directory) ---


@dataclass
class Reference:
    plan: dict[str, Any]
    steps: dict[str, dict[str, Any]]
    rows: list[dict[str, Any]]
    sha256: dict[str, str]
    directions: dict[str, dict[str, np.ndarray]] | None


def load_reference(path: str | Path) -> Reference:
    """A pulled v24 run directory: plan.json, steps.json, eval_rows.jsonl (and directions.npz when present)."""
    from ..eval.provenance import sha256_file

    p = Path(path)
    sha = {f: sha256_file(str(p / f)) for f in REF_FILES if (p / f).exists()}
    with open(p / "eval_rows.jsonl") as fh:
        rows = [json.loads(x) for x in fh if x.strip()]
    return Reference(json.loads((p / "plan.json").read_text()), json.loads((p / "steps.json").read_text())["steps"],
                     rows, sha, load_directions(p / "directions.npz") if (p / "directions.npz").exists() else None)


def ref_arms() -> list[str]:
    """The reference's arms the check reads: the + arms of the gates' g0.5 / g0.8 / g0.99 and random directions."""
    return [arm_id(CHECK_ROLE, dn, s, t) for dn in (*REF_GRADIENTS, REF_RANDOM) for s, t in P_STEPS]


def check_lists(ref: Reference, ccfg: CHConfig) -> dict[str, list[list[Any]]]:
    """{"grad": the reference's gradient list (its first calibration_seeds give the calibration set), "eval": the
    first eval_episodes of its evaluation list}."""
    return {"grad": [[str(w), int(e)] for w, e in ref.plan["lists"]["grad"]],
            "eval": [[str(w), int(e)] for w, e in ref.plan["lists"]["eval"][:ccfg.eval_episodes]]}


def reference_problems(ref: Reference, ccfg: CHConfig, dry_run: bool) -> list[str]:
    """The reference must be EXP-0134's run (a real check: its files' SHA-256s, a real run), share the check's
    episode-shaping config, and hold a base row on every evaluation episode (and, real, every planned gates arm)."""
    p = []
    if not dry_run:
        for f in REF_FILES:
            if ref.sha256.get(f) != EXP0134_SHA256[f]:
                p.append(f"--reference {f} is not EXP-0134's (SHA-256)")
        if ref.plan.get("dry_run") is not False:
            p.append("the reference is a dry run")
    rc = ref.plan.get("config") or {}
    for k in CHECK_REF_KEYS:
        if rc.get(k) != getattr(ccfg, k):
            p.append(f"config {k}: the check has {getattr(ccfg, k)!r}, the reference {rc.get(k)!r}")
    ev = check_lists(ref, ccfg)["eval"]
    if len(ev) < ccfg.eval_episodes:
        p.append(f"the reference has {len(ev)} evaluation episodes, the check needs {ccfg.eval_episodes}")
    have = {(str(r["world"]), int(r["episode"]), str(r["arm"])) for r in ref.rows}
    need = ["base"] + ([] if dry_run else [a for a in ref_arms() if not (ref.steps.get(a) or {}).get("void", True)])
    if not dry_run and any(a not in ref.steps for a in ref_arms()):
        p.append(f"the reference has no step for {[a for a in ref_arms() if a not in ref.steps]}")
    miss = [(w, e, a) for w, e in ev for a in need if (w, e, a) not in have]
    if miss:
        p.append(f"the reference misses {len(miss)} rows (first: {miss[0]})")
    return p


def calibration_match_problems(steps: Mapping[str, Mapping[str, Any]], ref_steps: Mapping[str, Mapping[str, Any]]
                               ) -> list[str]:
    """D12: the new steps are matched on EXP-0134's gates calibration set (one digest across both)."""
    dg = {s["calibration_digest"] for s in ref_steps.values() if s["role"] == CHECK_ROLE}
    new = {s["calibration_digest"] for s in steps.values() if s["role"] == CHECK_ROLE}
    if len(dg) != 1:
        return [f"the reference's gates steps carry {len(dg)} calibration digests"]
    return [] if new <= dg else [f"the check's gates calibration set differs from the reference's ({sorted(new)} vs "
                                 f"{sorted(dg)})"]


def check_arms(ccfg: CHConfig, index: int, steps: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """`episode_arms` under the check's config (base, the non-void stepped arms, zero:gates on the first
    zero_episodes), the gates arms marked to count flip directions."""
    return [{**a, "flips": True} if a.get("role") == CHECK_ROLE else a for a in episode_arms(ccfg, index, steps)]


def static_flips(model: op.F40Model, om: g.OrdererGNN, decisions: Sequence[Mapping[str, Any]], d: np.ndarray,
                 step: float) -> dict[str, Any]:
    """Descriptive (D12): on the gates calibration set (the start's states, not the deployed path), per gate type
    the greedy gate bits (logit > 0) a step of `step` along `d` turns on and off."""
    m1, o1 = stepped(model, om, CHECK_ROLE, d, float(step))
    on, off, n = [0, 0, 0], [0, 0, 0], 0
    with torch.no_grad():
        for dec in decisions:
            if dec.get("kind") != "prod":
                continue
            b0 = (op.decision_logp(model, dec, EXPLORE_TEMPS)[1]["_tl"] > 0).reshape(-1).tolist()
            b1 = (op.decision_logp(m1, dec, EXPLORE_TEMPS)[1]["_tl"] > 0).reshape(-1).tolist()
            n += 1
            for j, (x0, x1) in enumerate(zip(b0, b1)):
                on[j % 3] += int(x1 and not x0)
                off[j % 3] += int(x0 and not x1)
    return {"on": on, "off": off, "decisions": n}


def static_flips_task(task: Mapping[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    model, om = _models(task["calibration_jobs"][0])
    decs, set_secs = _calibration_set(task, model, om)
    t0 = time.perf_counter()
    arms = {a["arm"]: {**static_flips(model, om, decs[CHECK_ROLE],
                                      load_directions(a["directions"])[CHECK_ROLE][a["direction"]], a["step"]),
                       "direction": a["direction"], "step": a["step"], "source": a["source"]} for a in task["arms"]}
    doc = {"arms": arms, "calibration_digest": calibration_digest(CHECK_ROLE, decs[CHECK_ROLE]),
           "seconds": time.perf_counter() - t0, "set_seconds": set_secs}
    _write_atomic(Path(task["path"]), doc)
    return {"path": task["path"], "seconds": doc["seconds"] + set_secs}


def _copy_reference(ref_dir: Path, out: Path, sha: Mapping[str, str]) -> None:
    """The reference's plan, steps and rows go into the run directory (recompute reads them there); a resumed run
    refuses a copy whose SHA-256 differs."""
    import shutil

    from ..eval.provenance import sha256_file

    rd = out / "reference"
    rd.mkdir(parents=True, exist_ok=True)
    for f in REF_COPIED:
        dst = rd / f
        if not dst.exists():
            tmp = dst.with_name(dst.name + ".tmp")
            shutil.copyfile(ref_dir / f, tmp)
            os.replace(tmp, dst)
        if sha256_file(str(dst)) != sha[f]:
            raise Refused(f"reference/{f} differs from the reference's: refusing to resume")


def run_check(inp: Inputs, ccfg: CHConfig, ref: Reference, ref_dir: Path, out: Path, workers: int,
              dry_run: bool) -> dict[str, Any]:
    """D12's phases, each resuming from its files: plan.json → reference/ → directions.npz → the calibrations (on
    the reference's calibration set, digest equal to its gates steps') → static_flips.json → eval_plan.json →
    segments/."""
    out.mkdir(parents=True, exist_ok=True)
    lists = check_lists(ref, ccfg)
    ev, cal = lists["eval"], lists["grad"][:ccfg.calibration_seeds]
    pdoc = json.loads(json.dumps({"check": CHECK, "format": CHECK_FORMAT, "config": asdict(ccfg),
                                  "config_sha256": config_hash(ccfg), "dry_run": dry_run,
                                  "lists": {"eval": ev, "calibration": cal}, "reference_sha256": ref.sha256,
                                  "stages": stage_names(dry_run)}))
    ppath = out / "plan.json"
    if ppath.exists():
        if json.loads(ppath.read_text()) != pdoc:
            raise Refused("plan.json differs from this check's config, lists or reference: refusing to resume")
    else:
        _write_atomic(ppath, pdoc)
    _copy_reference(ref_dir, out, ref.sha256)
    model, om = _models({"turn_models": inp.turn_models, "replenish_models": inp.start_models})
    n = sum(p.numel() for p in role_params(model, om, CHECK_ROLE))
    if ref.directions is not None and REF_RANDOM in ref.directions.get(CHECK_ROLE, {}):
        if not np.array_equal(ref.directions[CHECK_ROLE][REF_RANDOM], random_direction(n, CHECK_ROLE, RANDOM_K)):
            raise Refused("the reference's gates random direction is not random_direction(k = 0)")
    names = [d for d in CHECK_DIRECTIONS if d in ccfg.directions or d == ccfg.zero_direction]
    _match_or_save_directions(out / "directions.npz",
                              {CHECK_ROLE: {dn: random_direction(n, CHECK_ROLE, check_k(dn)) for dn in names}},
                              "the check's random directions")
    cals = calibrations(ccfg)
    ctasks = _cal_tasks(inp, ccfg, cal, out, dry_run, cals)
    w0, e0 = ev[0]
    pjob = world_job(inp, w0, e0, ccfg, "credit_horizon_eval", dry_run)
    pre = {"fn": "eval", "job": pjob, "arms": [{"arm": "base", "kind": "base", "role": None}], "tag": "preflight",
           "directions": str(out / "directions.npz"), "path": str(out / "preflight" / f"{_safe(we_key(pjob))}.json")}
    _pool(_check_task, [pre, *({"fn": "calibration", **t} for t in ctasks)], workers,
          "calibrations + preflight base")
    problems = preflight_problems(json.loads(Path(pre["path"]).read_text())["rows"][0], ref)
    if problems:
        raise Refused("; ".join(problems))
    steps, problems = collect_steps(out, cals)
    problems += calibration_match_problems(steps, ref.steps)
    if problems:
        raise Refused("; ".join(problems))
    _write_atomic(out / "steps.json", {"steps": steps})
    sf = [{"arm": a, "direction": a.split(":")[1], "step": float(ref.steps[a]["step"]), "source": "reference",
           "directions": str(ref_dir / "directions.npz")}
          for a in ref_arms() if a in ref.steps and not ref.steps[a]["void"] and ref.directions is not None
          and a.split(":")[1] in ref.directions.get(CHECK_ROLE, {})]
    sf += [{"arm": a, "direction": s["direction"], "step": float(s["step"]), "source": "check",
            "directions": str(out / "directions.npz")} for a, s in steps.items() if not s["void"]]
    static = {"fn": "static_flips", "calibration_jobs": ctasks[0]["calibration_jobs"],
              "kl_decisions": ccfg.kl_decisions, "arms": sf, "path": str(out / "static_flips.json")}
    plan = [[w, int(e), [a["arm"] for a in check_arms(ccfg, i, steps)]] for i, (w, e) in enumerate(ev)]
    epath = out / "eval_plan.json"
    if epath.exists():
        if json.loads(epath.read_text())["plan"] != json.loads(json.dumps(plan)):
            raise Refused("eval_plan.json differs from the arms this check would play: refusing to resume")
    else:
        _write_atomic(epath, {"plan": plan})
    tasks = []
    for i, (w, e) in enumerate(ev):
        job = world_job(inp, w, e, ccfg, "credit_horizon_eval", dry_run)
        tasks.append({"job": job, "arms": check_arms(ccfg, i, steps), "tag": "check",
                      "directions": str(out / "directions.npz"),
                      "path": str(out / "segments" / f"{_safe(we_key(job))}__check.json")})
    tasks.sort(key=lambda t: -len(t["arms"]))  # the zero-step episodes first
    _pool(_check_task, [static, *tasks], workers, "static flips + evaluation arms")
    return {"plan": plan, "steps": steps}


def _check_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """The check's pool tasks: the calibrations (with the preflight base beside them), the static flips (one task,
    beside the episodes) and the episodes."""
    fn = task.get("fn")
    return (static_flips_task(task) if fn == "static_flips" else calibration_task(task) if fn == "calibration"
            else eval_task(task))


def preflight_problems(row: Mapping[str, Any], ref: Reference) -> list[str]:
    """Refuse before any evaluation episode when the first episode's re-played base differs from the reference's
    on REF_SIGNATURE (a host or build that does not reproduce EXP-0134 costs the calibration wave, not the run)."""
    rb = next((r for r in ref.rows if r["arm"] == "base" and (str(r["world"]), int(r["episode"]))
               == (str(row["world"]), int(row["episode"]))), None)
    if rb is None:
        return [f"preflight: the reference has no base row on {row['world']}|{row['episode']}"]
    diff = sorted(k for k in REF_SIGNATURE if row.get(k) != rb.get(k))
    return [f"preflight: the re-played base differs from the reference's on {row['world']}|{row['episode']} in "
            f"{diff}"] if diff else []


def collect_check(out: Path) -> tuple[list[dict[str, Any]], Reference, dict[str, Any], list[str]]:
    """(the check's rows, the copied reference, its steps, validity problems). Invalid (D12): a copied reference
    file whose SHA-256 differs from the plan's, a missing or doubled row, a calibration missing or on another
    calibration set, a re-played base row whose signature differs from the reference's base row, a zero-step arm
    that differs from the base, a row whose flip counts do not sum to its differing gate bits."""
    from ..eval.provenance import sha256_file

    pdoc = json.loads((out / "plan.json").read_text())
    ccfg = CHConfig.from_dict(pdoc["config"])
    problems: list[str] = []
    rd = out / "reference"
    for f in REF_COPIED:
        if not (rd / f).exists() or sha256_file(str(rd / f)) != pdoc["reference_sha256"].get(f):
            problems.append(f"reference/{f} is missing or differs from the plan's SHA-256")
    ref = load_reference(rd) if all((rd / f).exists() for f in REF_COPIED) else Reference({}, {}, [], {}, None)
    steps, sp = collect_steps(out, calibrations(ccfg))
    problems += sp + (calibration_match_problems(steps, ref.steps) if ref.steps else [])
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
    ref_base = {(str(r["world"]), int(r["episode"])): r for r in ref.rows if r["arm"] == "base"}
    for w, e, arms in plan:
        base, rb = got.get((w, int(e), "base")), ref_base.get((w, int(e)))
        if rb is None:
            problems.append(f"the reference has no base row on {w}|{e}")
        elif base is not None and ref_signature(base) != ref_signature(rb):
            problems.append(f"the re-played base differs from the reference's on {w}|{e}")
        for a in arms:
            r = got.get((w, int(e), a))
            if r is None or r["kind"] == "base":
                continue
            if r.get("flips") is not None and sum(r["flips"]["on"]) + sum(r["flips"]["off"]) != r["differ"][0]:
                problems.append(f"{a} on {w}|{e}: flip counts do not sum to its differing gate bits")
            if r["kind"] == "zero" and base is not None and (
                    signature(r) != signature(base) or (r["differ"] or [0])[0] != 0
                    or any(c[0] for c in (r.get("differ_turns") or {}).values())):
                problems.append(f"zero-step arm {a} differs from the base on {w}|{e}")
    rows.sort(key=lambda r: (str(r["world"]), int(r["episode"]), str(r["arm"])))
    return rows, ref, steps, problems


# --- D12's statistics and reading ---


def clustered_se(vals: Mapping[tuple[str, int], float]) -> float | None:
    """The SE of the mean with episodes clustered by world (CR1 sandwich: sqrt(G / (G − 1) · Σ_g S_g²) / n, S_g =
    the world's sum of deviations from the mean); reported, never deciding."""
    keys = list(vals)
    n = len(keys)
    if n < 2:
        return None
    m = fmean(float(vals[k]) for k in keys)
    sg: dict[str, float] = {}
    for k in keys:
        sg[k[0]] = sg.get(k[0], 0.0) + float(vals[k]) - m
    if len(sg) < 2:
        return None
    return math.sqrt(len(sg) / (len(sg) - 1) * sum(v * v for v in sg.values())) / n


def _vstat(vals: Mapping[tuple[str, int], float]) -> dict[str, Any]:
    return {**_stat([float(vals[k]) for k in sorted(vals)]), "se_world": clustered_se(vals)}


def drop_top(vals: Mapping[tuple[str, int], float], k: int) -> dict[str, Any]:
    """EXP-0134's sensitivity: the statistic without the k episodes of largest |value|."""
    top = sorted(vals, key=lambda x: (-abs(float(vals[x])), x))[:k]
    st = _stat([float(vals[x]) for x in sorted(vals) if x not in top])
    return {**st, "dropped": [f"{w}|{e}" for w, e in top],
            "t": st["mean"] / st["se"] if st["se"] else None}


def check_index(rows: Sequence[Mapping[str, Any]], ref: Reference, ev: Sequence[Sequence[Any]]
                ) -> dict[tuple[str, int], dict[str, Mapping[str, Any]]]:
    """Per evaluation episode: the reference's base and gates + arms, and the check's arms (its re-played base,
    equal to the reference's when the run is valid, is left out: Δ is taken against the reference's base)."""
    keep = set(ref_arms()) | {"base"}
    want = {(str(w), int(e)) for w, e in ev}
    idx = {k: v for k, v in _index([r for r in ref.rows if str(r["arm"]) in keep]).items() if k in want}
    for r in rows:
        k = (str(r["world"]), int(r["episode"]))
        if r["arm"] != "base" and k in idx:
            idx[k][str(r["arm"])] = r
    return idx


def check_directions(idx: Mapping[tuple[str, int], Mapping[str, Mapping[str, Any]]],
                     steps_all: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per gates direction (3 gradient, 5 random): its played + arms (v24: a void + arm drops out), the per-episode
    P_e on units and training reward on the episodes holding the base and every one of them, and P's statistics."""
    out: dict[str, dict[str, Any]] = {}
    for dn in FLIP_DIRECTIONS:
        arms = [a for a in (arm_id(CHECK_ROLE, dn, s, t) for s, t in P_STEPS)
                if a in steps_all and not steps_all[a].get("void")]
        eps = _paired(idx, arms, "base") if arms else []
        per = {o: {k: _avg_p(idx, k, arms, o) for k in eps} for o in OUTCOMES}
        out[dn] = {"source": "check" if dn in CHECK_DIRECTIONS else "reference", "p_arms": arms,
                   "k": check_k(dn) if dn in RANDOM_SET else None, "per_episode": per,
                   "p_units": _vstat(per["units"]), "p_reward": _vstat(per["reward"])}
    return out


def r_values(dirs: Mapping[str, Mapping[str, Any]], o: str = "units", over: Sequence[str] = DECIDING_RANDOM
             ) -> tuple[dict[tuple[str, int], float], list[str]]:
    """(R_e = the mean over the defined directions of `over` of P_e, on the episodes every one of them holds; the
    defined directions). A direction is defined when its P has at least one episode. Deciding: the 4 fresh
    directions; `over=RANDOM_SET` gives the reported 5-direction mean (k = 0 included)."""
    defined = [dn for dn in over if dirs[dn]["per_episode"][o]]
    if not defined:
        return {}, []
    eps = set.intersection(*(set(dirs[dn]["per_episode"][o]) for dn in defined))
    return {k: fmean(dirs[dn]["per_episode"][o][k] for dn in defined) for k in sorted(eps)}, defined


def d_values(dirs: Mapping[str, Mapping[str, Any]], r: Mapping[tuple[str, int], float], o: str = "units"
             ) -> dict[tuple[str, int], float]:
    """D_e = P_e(g0.5) − R_e, paired by episode (reported only: g0.5's rows are EXP-0134's, already seen)."""
    pg = dirs[CONTRAST_GRADIENT]["per_episode"][o]
    return {k: pg[k] - r[k] for k in sorted(set(pg) & set(r))}


def check_reading(dirs: Mapping[str, Mapping[str, Any]], r_stat: Mapping[str, Any]) -> dict[str, Any]:
    """D12 (supervisor 4.1, option b: fresh data only). `perturbation_gain` if mean R (over the 4 new random
    directions) > 0 and >= 3 SE and at least 3 of those 4 have P > 0 (an undefined P is not > 0); else
    `no_general_gain`, naming each failed clause. k = 0 and every contrast are reported, never deciding."""
    failed = []
    if r_stat.get("se") is None:
        failed.append("R: undefined (no new random direction with a played + arm, or < 2 episodes)")
    elif not (r_stat["mean"] > 0 and r_stat["mean"] >= GAIN_SE * r_stat["se"]):
        failed.append(f"R: mean {r_stat['mean']:+.2f} is not > 0 and >= {GAIN_SE:g} SE ({r_stat['se']:.2f})")
    pos = [dn for dn in DECIDING_RANDOM
           if dirs[dn]["p_units"]["mean"] is not None and dirs[dn]["p_units"]["mean"] > 0]
    if len(pos) < MIN_POSITIVE:
        failed.append(f"positive new random directions: {len(pos)} of {len(DECIDING_RANDOM)} < {MIN_POSITIVE}")
    return {"gain": "no_general_gain" if failed else "perturbation_gain", "failed_clauses": failed, "positive": pos}


def check_leads(gain: str | None) -> str | None:
    """design.md D12, "What each reading leads to"."""
    return None if gain is None else f"{CHECK_LEADS[gain]} {CHECK_LEADS['uncredited']}"


def _contrast(vals: Mapping[tuple[str, int], float]) -> dict[str, Any]:
    """A reported contrast: its statistic and its t against the SE (never a label)."""
    st = _vstat(vals)
    return {**st, "t": st["mean"] / st["se"] if st["se"] else None,
            "sensitivity": {f"drop_{k}": drop_top(vals, k) for k in SENSITIVITY_DROP}}


def _flip_sum(xs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    on = [sum(int(x["on"][j]) for x in xs) for j in range(3)]
    off = [sum(int(x["off"][j]) for x in xs) for j in range(3)]
    tot = sum(on) + sum(off)
    return {"on": on, "off": off, "flipped": tot, "on_share": sum(on) / tot if tot else None,
            "on_share_by_type": {t: (on[j] / (on[j] + off[j]) if on[j] + off[j] else None)
                                 for j, t in enumerate(GATE_TYPES)}}


def flip_table(idx: Mapping[tuple[str, int], Mapping[str, Mapping[str, Any]]], dirs: Mapping[str, Mapping[str, Any]],
               static: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Descriptive (D12): per gates direction, the deployed flips (the check's rows; EXP-0134's carry none) and the
    static flips on the calibration set (all 8 directions), each summed over the direction's + arms, next to P."""
    out = {}
    for dn in FLIP_DIRECTIONS:
        arms = dirs[dn]["p_arms"]
        dep = [r["flips"] for k in idx for a in arms for r in [idx[k].get(a)] if r is not None and r.get("flips")]
        dec = sum(int(r["differ"][1]) for k in idx for a in arms for r in [idx[k].get(a)]
                  if r is not None and r.get("flips"))
        st = [static["arms"][a] for a in arms if static and a in static["arms"]]
        out[dn] = {"p_units": dirs[dn]["p_units"]["mean"],
                   "deployed": ({**_flip_sum(dep), "gate_bits": dec} if dep else None),
                   "static": ({**_flip_sum(st), "decisions": sum(int(x["decisions"]) for x in st)} if st else None)}
    return out


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) < 3 or float(np.std(xs)) == 0.0 or float(np.std(ys)) == 0.0:
        return None
    return float(np.corrcoef(xs, ys)[0, 1])


def analyse_check(rows: Sequence[Mapping[str, Any]], ref: Reference, steps: Mapping[str, Mapping[str, Any]],
                  ccfg: CHConfig, ev: Sequence[Sequence[Any]], static: Mapping[str, Any] | None,
                  problems: Sequence[str], dry_run: bool) -> dict[str, Any]:
    """reading.json of a D12 check. An invalid run keeps its statistics and gives no reading."""
    idx = check_index(rows, ref, ev)
    steps_all = {**{a: s for a, s in ref.steps.items() if a in ref_arms()}, **steps}
    dirs = check_directions(idx, steps_all)
    r, defined = r_values(dirs)
    r5, defined5 = r_values(dirs, over=RANDOM_SET)
    r_rw, _ = r_values(dirs, "reward")
    r_stat = _vstat(r)
    rd = check_reading(dirs, r_stat)
    status = "invalid" if problems else "valid"
    means = [dirs[dn]["p_units"]["mean"] for dn in RANDOM_SET if dirs[dn]["p_units"]["mean"] is not None]
    means4 = [dirs[dn]["p_units"]["mean"] for dn in DECIDING_RANDOM if dirs[dn]["p_units"]["mean"] is not None]
    flips = flip_table(idx, dirs, static)
    pts = [(f["static"]["on_share"], f["p_units"]) for f in flips.values()
           if f["static"] and f["static"]["on_share"] is not None and f["p_units"] is not None]
    arms = {}
    for a in [*ref_arms(), *(x["arm"] for x in stepped_arms(ccfg))]:
        if any(a in v for v in idx.values()):
            arms[a] = {"step": (steps_all.get(a) or {}).get("step"), **arm_stats(idx, a)}
    zero_eps = {(str(x["world"]), int(x["episode"])) for x in rows if x["arm"] == f"zero:{CHECK_ROLE}"}
    reading = {"gain": rd["gain"]} if status == "valid" else None
    doc = {"format": CHECK_READING_FORMAT, "change": TAG, "check": CHECK, "status": status, "problems": list(problems),
           "dry_run": dry_run, "not_a_reading": dry_run, "note": "not a reading (dry run)" if dry_run else None,
           "thresholds": check_thresholds(), "config_sha256": config_hash(ccfg), "episodes": len(idx),
           "reading": reading,
           "gain": {"reading": rd["gain"] if reading else None, "failed_clauses": rd["failed_clauses"],
                    "positive": rd["positive"], "defined": defined},
           "R": {"units": r_stat, "reward": _vstat(r_rw), "over": list(DECIDING_RANDOM),
                 "sensitivity": {f"drop_{k}": drop_top(r, k) for k in SENSITIVITY_DROP}},
           "reported": {
               "note": "never deciding: k = 0 and g0.5 are EXP-0134 rows the post-hoc comparison used; a pilot "
                       "citing 'gradient beats random' needs this contrast on fresh evaluation episodes",
               "k0": {k: v for k, v in dirs[REF_RANDOM].items() if k != "per_episode"},
               "R5": {**_vstat(r5), "over": defined5},
               "D": {"gradient": CONTRAST_GRADIENT, "against": "R (k = 1..4)", **_contrast(d_values(dirs, r))},
               "D5": {"gradient": CONTRAST_GRADIENT, "against": "R5 (k = 0..4)", **_contrast(d_values(dirs, r5))}},
           "directions": {dn: {k: v for k, v in x.items() if k != "per_episode"} for dn, x in dirs.items()},
           "random_spread": {"means": dict(zip([dn for dn in RANDOM_SET if dirs[dn]["p_units"]["mean"] is not None],
                                               means)),
                             "sd": float(np.std(means, ddof=1)) if len(means) > 1 else None,
                             "sd_new": float(np.std(means4, ddof=1)) if len(means4) > 1 else None},
           "arms": arms, "flips": flips,
           "flip_vs_p": {"static_on_share_r": _pearson([x for x, _ in pts], [y for _, y in pts]), "points": len(pts)},
           "zero": {"n": len(zero_eps)},
           "leads": check_leads(rd["gain"]) if reading else None}
    return json.loads(json.dumps(doc, default=float, allow_nan=False))


def check_doc(out: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pdoc = json.loads((out / "plan.json").read_text())
    rows, ref, steps, problems = collect_check(out)
    sp = out / "static_flips.json"
    static = json.loads(sp.read_text()) if sp.exists() else None
    if static is None:
        problems = [*problems, "no static_flips.json"]
    doc = analyse_check(rows, ref, steps, CHConfig.from_dict(pdoc["config"]), pdoc["lists"]["eval"], static,
                        problems, bool(pdoc["dry_run"]))
    return doc, rows


def _num(x: float | None, nd: int) -> str:
    return "—" if x is None else f"{x:.{nd}f}"


def result_md_check(doc: Mapping[str, Any], spec: Mapping[str, Any]) -> str:
    """The RESULT.md skeleton of a D12 check (task 4.2 fills the prose)."""
    L = ["# EXP-NNNN: the random-direction check (add-credit-horizon-test, design.md D12)", ""]
    if doc["dry_run"]:
        L += ["**Not a reading (dry run).** Nothing below decides anything.", ""]
    if doc["status"] != "valid":
        L += [f"**INVALID run:** {'; '.join(doc['problems'])}. No reading is given.", ""]
    L += ["## In plain language", "",
          "_Fill in (task 4.2): the question (does a random KL-matched step of F40's gates gain consumer units in "
          "general?), what was measured, what the numbers mean, what changes because of them. The reading rests on "
          "the 4 new random directions only; k = 0 and the γ 0.5 contrast are EXP-0134 rows already seen and are "
          "reported, never deciding._", "",
          "Terms: **P** = a direction's mean change in consumer units over the base, averaged over its + 0.1 and "
          "+ 0.3 steps inside each episode; **R** = per episode the mean P over the 4 new random directions "
          "(k = 1-4); **R5** = the same over all 5 (k = 0 from EXP-0134 included); **D** = P(γ 0.5) − R and "
          "**D5** = P(γ 0.5) − R5, paired by episode (reported only); SE over episodes; `se_world` = the SE with "
          "episodes clustered by world (reported only).", ""]
    rd = doc.get("reading") or {}
    rep = doc["reported"]
    L += [f"- Gain (deciding): **{rd.get('gain') or 'no reading'}**"
          + (f" (failed: {'; '.join(doc['gain']['failed_clauses'])})" if doc["gain"]["failed_clauses"] else ""),
          f"- What it leads to: {doc['leads'] or '—'}", "",
          "## R (deciding)", "",
          f"- R: {_pse(doc['R']['units'])}, world-clustered SE {_num(doc['R']['units']['se_world'], 2)}; training "
          f"reward {_pse(doc['R']['reward'], 3)}",
          f"- Spread of the random P (SD across directions): new 4 {_num(doc['random_spread']['sd_new'], 1)}, all 5 "
          f"{_num(doc['random_spread']['sd'], 1)}"]
    for k, v in doc["R"]["sensitivity"].items():
        L.append(f"- R {k.replace('_', ' ')}: {_pse(v)} (dropped {', '.join(v['dropped'])})")
    L += ["", "## Reported, never deciding (EXP-0134 rows already seen)", "",
          f"- k = 0 (EXP-0134's random): P {_pse(rep['k0']['p_units'])}",
          f"- R5: {_pse(rep['R5'])}, world-clustered SE {_num(rep['R5']['se_world'], 2)}"]
    for name in ("D", "D5"):
        c = rep[name]
        L.append(f"- {name} = P({CONTRAST_GRADIENT}) − {c['against']}: {_pse(c)}, t {_num(c['t'], 2)}, "
                 f"world-clustered SE {_num(c['se_world'], 2)}")
        for k, v in c["sensitivity"].items():
            L.append(f"  - {k.replace('_', ' ')}: {_pse(v)} (dropped {', '.join(v['dropped'])})")
    L.append("- A pilot citing \"gradient beats random\" needs this contrast on fresh evaluation episodes.")
    L += ["", "## Directions", "", "| direction | source | P units | world SE | P reward | static ON share | "
          "deployed ON share |", "|---|---|---|---:|---|---:|---:|"]
    for dn, x in doc["directions"].items():
        f = doc["flips"][dn]
        st = f["static"]["on_share"] if f["static"] else None
        dp = f["deployed"]["on_share"] if f["deployed"] else None
        L.append(f"| {dn} | {x['source']} | {_pse(x['p_units'])} | {_num(x['p_units']['se_world'], 1)} | "
                 f"{_pse(x['p_reward'], 3)} | {_share_str(st)} | {_share_str(dp)} |")
    L += ["", f"Static ON share vs P across directions: r = {_fmt(doc['flip_vs_p']['static_on_share_r'], 2)} "
          f"({doc['flip_vs_p']['points']} directions).", "", "## Per arm", "",
          "| arm | ε | Δ units | Δ reward | deaths (base) | run-down (base) | gate differ | fund differ | accept "
          "differ |", "|---|---:|---|---|---|---|---:|---:|---:|"]
    for a, s in doc["arms"].items():
        t = s.get("differ_turns") or {}
        ts = {k: (v[0] / v[1] if v and v[1] else None) for k, v in t.items()}
        L.append(f"| {a} | {_fmt(s['step'], 4)} | {_pse(s['d_units'])} | {_pse(s['d_reward'], 3)} | {s['deaths']} "
                 f"({s['base_deaths']}) | {_share_str(s['rundown_share'])} ({_share_str(s['base_rundown_share'])}) | "
                 f"{_share_str(s.get('differ_share'))} | {_share_str(ts.get('fund'))} | "
                 f"{_share_str(ts.get('accept'))} |")
    L += ["", f"Zero step: {doc['zero']['n']} episodes; the re-played base equals EXP-0134's on every episode unless "
          "the run is invalid above.", ""]
    return "\n".join(L)


def finalize_check(out: Path, spec: dict[str, Any]) -> int:
    doc, rows = check_doc(out)
    spec = {**spec, "status": doc["status"], "problems": doc["problems"], "eval_rows": len(rows),
            "reading": doc["reading"]}
    if spec.get("dry_run"):
        spec["reading"] = "not a reading (dry run)"
    with open(out / "eval_rows.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True, default=float) + "\n")
    _write_atomic(out / "reading.json", doc)
    _write_atomic(out / "spec.json", spec)
    (out / "RESULT.md").write_text(result_md_check(doc, spec))
    print(f"[credit_horizon] check {doc['status']}{' (dry run: not a reading)' if doc['dry_run'] else ''}: "
          f"{len(rows)} rows, reading {doc['reading']}, R {_pse(doc['R']['units'])}, D (reported) {_pse(doc['reported']['D'])}"
          + (f"; problems {doc['problems']}" if doc["problems"] else ""), flush=True)
    return 2 if doc["problems"] else 0


def recompute_check(out: Path) -> int:
    doc, _rows = check_doc(out)
    same = _close(doc, json.loads((out / "reading.json").read_text()))
    print(f"[credit_horizon] recompute check {'MATCH' if same else 'MISMATCH'} ({doc['status']})", flush=True)
    return 0 if same and doc["status"] == "valid" else 2


# --- D12's size rule: EXP-0134's measured costs, no cut ---


def check_size(timing: Mapping[str, Any], ccfg: CHConfig, billed_so_far: float) -> dict[str, Any]:
    """v24's estimate at the check's config (no gradient set; the 8 calibrations; base, 8 stepped arms and the zero
    step per episode) from a timing.json; limit = (tranche − billed so far) / stop_factor; no cut: an estimate
    above the limit, or a timing whose zero steps were not exact, says the check does not run."""
    limit = (ccfg.tranche_vcpu_h - billed_so_far) / ccfg.stop_factor
    est = estimate(timing, ccfg)
    zero_ok = timing.get("zero_exact") is True
    run_ = zero_ok and est["billed_vcpu_h"] <= limit
    reason = (None if run_ else "timing.json's zero-step arms were not exact (or not recorded)" if not zero_ok
              else "the estimate does not fit the tranche (no cut is registered)")
    return {"check": CHECK, "run": run_, "limit_vcpu_h": limit, "billed_so_far": billed_so_far, "estimate": est,
            "config": asdict(ccfg), "stop_vcpu_h": min(ccfg.stop_factor * est["billed_vcpu_h"],
                                                       ccfg.tranche_vcpu_h - billed_so_far),
            "reason": reason}


def check_sizes_problems(sizes: Mapping[str, Any], ccfg: CHConfig, pinned: str | None = None) -> list[str]:
    """A real check's sizes.json: from a real `--mode random-check-size` on EXP-0134's timing.json under the
    pinned v25, saying it runs, and reproduced by the rule."""
    pinned = PREREG_V25_SHA256 if pinned is None else pinned
    p = []
    if sizes.get("check") != CHECK:
        p.append("sizes.json is not a random-check sizes file")
    if sizes.get("dry_run") is not False:
        p.append("sizes.json comes from a dry --mode random-check-size")
    if sizes.get("timing_sha256") != EXP0134_TIMING_SHA256:
        p.append("it was not sized on EXP-0134's timing.json")
    if pinned is None or sizes.get("prereg_v25_sha256") != pinned:
        p.append("it was not sized under the pinned v25")
    if not sizes.get("run"):
        p.append("it says the check must not run")
    try:
        redo = check_size(sizes["timing"], ccfg, float(sizes["billed_so_far"]))
    except (KeyError, TypeError, ValueError) as e:
        return p + [f"the size rule cannot be re-run on it ({e!r})"]
    if not redo["run"] or json.loads(json.dumps(redo["config"])) != sizes.get("config"):
        p.append("the registered rule does not reproduce it")
    return p


# --- the pre-registration v25 (task 4.1): extends v24, frozen before the check's data ---


def registered_prereg_v25() -> dict[str, Any]:
    """The v25 document: D12's arms, reference, guard, reading and size rule; every v24 rule it does not replace
    applies unchanged."""
    ccfg = check_config()
    return {
        "format": PREREG_V25_FORMAT, "change": TAG, "design": "design.md D12",
        "task": "4.1 (frozen before the check's data; task 4.2 runs under it)",
        "extends": {"file": PREREG_V24_PATH.name, "sha256": PREREG_V24_SHA256,
                    "rule": "every v24 rule not replaced here applies unchanged: the policy, the checkpoints and "
                            "inputs, the deployed path, the draw key, the stepped model, the KL, the calibration set, "
                            "the bisection, the void rules, the row columns, the zero signature; a real check also "
                            "refuses unless v24 matches its pin"},
        "question": "does a KL-matched random step of F40's gates gain consumer units in general, and does "
                    "EXP-0134's γ 0.5 gradient beat the random average?",
        "reference": {
            "run": "EXP-0134 artifacts/run (task 3.1, commit d5a72de): plan.json, steps.json, directions.npz, "
                   "eval_rows.jsonl",
            "files_sha256": dict(EXP0134_SHA256), "arms_used": ["base", *ref_arms()],
            "equal_config_keys": list(CHECK_REF_KEYS),
            "disclosure": "g0.5's arms (and every reference arm) are EXP-0134 data already seen; only the 4 new "
                          "random directions are fresh"},
        "config": asdict(ccfg), "config_sha256": config_hash(ccfg),
        "directions": {"names": list(CHECK_DIRECTIONS), "k": list(RANDOM_CHECK_K), "role": CHECK_ROLE,
                       "rule": "random_direction(n, 'gates', k) = m6_power.direction(n, 'producer', k) drawn in "
                               "float32 (torch.Generator seed 7000 + 100 * m6_power.ROLES.index('producer') + k), "
                               "renormalised in float64: v24's random rule at k = 1..4",
                       "power_fingerprint": power_fingerprint(),
                       "reference_random": "EXP-0134's gates `random` = k = 0; a check refuses when its "
                                           "directions.npz holds another vector"},
        "steps": {"steps": [list(s) for s in P_STEPS],
                  "calibration": "v24's (KL at explore_temps, bisection, eps_search, kl_tolerance, void rules) on "
                                 "the calibration set of EXP-0134's first calibration_seeds gradient seeds; every "
                                 "new gates step's calibration digest must equal EXP-0134's gates steps' digest"},
        "evaluation": {
            "episodes": "EXP-0134's evaluation list (its plan.json lists.eval = v24 lists.eval), all 192, in order",
            "arms": "base (re-played) and per direction random1..random4 the + 0.1 and + 0.3 arms (8) on every "
                    "episode; zero:gates (random1 at ε = 0) on the first zero_episodes (8)",
            "draw_key": "DrawKey(world, episode, eval_replicate) in every arm, as EXP-0134",
            "flips": "on every gates row of the check (stepped and zero): per gate type (restore, upgrade, "
                     "expand) the differing gate bits that turn an investment on (base off -> arm on) and off "
                     "(on -> off); descriptive",
            "static_flips": "per gates + arm of all 8 directions (EXP-0134's g0.5 / g0.8 / g0.99 / random at "
                            "their recorded ε, the check's 8): the same counts of the greedy gate bit (logit > 0) on "
                            "the gates calibration set; descriptive",
            "gate_types": list(GATE_TYPES), "reference_signature": list(REF_SIGNATURE),
            "zero_signature": list(ZERO_SIGNATURE)},
        "validity": [
            "every re-played base row equals EXP-0134's base row on REF_SIGNATURE (ZERO_SIGNATURE without "
            "actions_digest, whose float32 action bytes can differ across hosts and torch builds on an identical "
            "episode), else invalid, exit 2",
            "preflight: the first evaluation episode's base is re-played beside the calibrations; a REF_SIGNATURE "
            "difference refuses the check (exit 2) before any evaluation episode",
            "the zero-step arm equals the re-played base on the full ZERO_SIGNATURE (same machine; no differing "
            "gate bit, no differing turn decision), "
            "else invalid, exit 2",
            "every planned row present once; every calibration; one gates calibration digest, EXP-0134's",
            "the copied reference files keep the SHA-256s plan.json records; flip counts sum to the differing bits",
            "a real check refuses: v24 or v25 not matching its pin or the code; a reference file not EXP-0134's; "
            "lists not v24's; an input or checkpoint hash not v24's; a source commit that is not 40-hex; a "
            "sizes.json the rule does not reproduce; dry-run filters",
            "no model is saved"],
        "readings": {
            "format": CHECK_READING_FORMAT, "thresholds": check_thresholds(),
            "P": "v24's P per direction (mean over episodes of the average Δ units over its played + arms, Δ "
                 "against EXP-0134's base row; SE ddof 1 over episodes)",
            "R": "per episode the mean over the 4 new random directions (k = 1..4) of that direction's (Δ+0.1 + "
                 "Δ+0.3) / 2; SE over the episodes",
            "gain": {"perturbation_gain": "mean R > 0 and >= gain_se x SE, and at least min_positive of the 4 new "
                                          "random directions with P > 0",
                     "no_general_gain": "otherwise; the failed clauses are named"},
            "fresh_only": "the deciding reading reads only the check's own rows (the 4 new directions) against "
                          "EXP-0134's base row (re-played and equal); EXP-0134's k = 0 and g0.5 rows never decide",
            "reported": ["k = 0's P ± SE; R5 = the same mean over all 5 random directions (k = 0 included)",
                         "D = P(g0.5) − R and D5 = P(g0.5) − R5, paired by episode, with SE, t and the "
                         "world-clustered SE; no label: a pilot citing 'gradient beats random' needs that contrast "
                         "on fresh evaluation episodes",
                         "each random direction's P ± SE; the SD of the random P across the 4 new and across all 5",
                         "P and R with the SE clustered by world (CR1, 64 worlds x 3)",
                         "per direction the ON / OFF flip shares (deployed: the check's arms; static: all 8 gates "
                         "directions) against P, and their correlation across directions",
                         "R, D and D5 without the 1 and 2 episodes of largest |value| (EXP-0134's sensitivity)",
                         "per arm Δ units, Δ reward, deaths, run-down, starvation, gate and turn differ shares"],
            "edge_rules": [
                "a void + arm drops out of its direction's P (v24); both void -> that direction's P undefined",
                "an undefined new random direction counts as not P > 0 and is left out of R; R is taken on the "
                "episodes every defined new direction holds; no defined new direction -> R undefined -> "
                "no_general_gain",
                "bounds inclusive (>= / <=); P > 0 and R > 0 strict",
                "the reported numbers never decide; deaths and run-down are reported, not clauses",
                "an invalid run gives no reading; a dry run is marked not a reading"],
            "leads": dict(CHECK_LEADS),
            "lead_rule": "the gain's sentence, then the uncredited sentence"},
        "size_rule": {
            "timing": "EXP-0134 artifacts/timing/timing.json (task 2.1), SHA-256 below; no new timing seed",
            "timing_sha256": EXP0134_TIMING_SHA256,
            "estimate": "v24's estimate at this config: calibrations in rounds of pod_workers, the evaluation as "
                        "max(CPU-s / pod_workers, the longest episode task), billed = (Σ walls + setup_seconds) x "
                        "pod_workers / 3600, seconds x the timing's scale",
            "billed_so_far_vcpu_h": CHECK_BILLED_SO_FAR, "tranche_vcpu_h": ccfg.tranche_vcpu_h,
            "limit": "(tranche_vcpu_h − billed so far) / stop_factor",
            "stop": "min(stop_factor x estimate, tranche_vcpu_h − billed so far)",
            "cuts": "none: an estimate above the limit means the check does not run (exit 3), and it goes to the "
                    "supervisor"},
        "decisions_2026_11_27": DECISIONS_V25,
    }


def prereg_v25_problems(path: Path | None = None, pinned: str | None = None) -> list[str]:
    """A real check needs the pinned v25, equal to the document the code writes."""
    from ..eval.provenance import sha256_file

    path = PREREG_V25_PATH if path is None else Path(path)
    pinned = PREREG_V25_SHA256 if pinned is None else pinned
    if pinned is None:
        return ["no pinned m6_prereg_v25.json (task 4.1)"]
    if not path.exists() or sha256_file(str(path)) != pinned:
        return [f"{path.name} does not match its pinned SHA-256"]
    doc = json.loads(path.read_text())
    if doc.get("format") != PREREG_V25_FORMAT:
        return [f"{path.name} is not a {PREREG_V25_FORMAT} document"]
    code = json.loads(json.dumps(registered_prereg_v25()))
    diff = sorted(k for k in set(doc) | set(code) if doc.get(k) != code.get(k))
    return [f"the v25 pre-registration differs from the code in {diff}"] if diff else []


def freeze_v25(reference: str | Path, timing: str | Path, path: Path | None = None) -> str:
    """Write v25 from the code after checking that the pinned reference and timing files are the given ones;
    returns its SHA-256, to pin in PREREG_V25_SHA256."""
    from ..eval.provenance import sha256_file

    p = [f"{f} is not EXP-0134's" for f in REF_FILES
         if sha256_file(str(Path(reference) / f)) != EXP0134_SHA256[f]]
    if sha256_file(str(timing)) != EXP0134_TIMING_SHA256:
        p.append("--timing is not EXP-0134's timing.json")
    if PREREG_V24_SHA256 is None or prereg_problems():
        p.append("v24 does not match its pin")
    if p:
        raise Refused("cannot freeze v25: " + "; ".join(p))
    path = PREREG_V25_PATH if path is None else Path(path)
    path.write_text(json.dumps(registered_prereg_v25(), indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return sha256_file(str(path))


def check_registered_config(dry_run: bool) -> CHConfig:
    """The pinned v25's config for a real check (v24 pinned too); `check_config()` for a dry run."""
    if not dry_run:
        p = prereg_problems() + prereg_v25_problems()
        if p:
            _refuse("not a valid real check (" + "; ".join(p) + "); pass --dry-run")
        return CHConfig.from_dict(json.loads(PREREG_V25_PATH.read_text())["config"])
    return check_config()


def _apply_check_filters(ccfg: CHConfig, a: argparse.Namespace) -> CHConfig:
    c = CHConfig.from_dict(asdict(ccfg))
    for k in ("eval_episodes", "zero_episodes"):
        if getattr(a, k) is not None:
            setattr(c, k, int(getattr(a, k)))
    c.eval_floor = min(c.eval_floor, c.eval_episodes)
    if a.directions is not None:
        bad = sorted(set(a.directions.split(",")) - set(CHECK_DIRECTIONS))
        if bad:
            _refuse(f"unknown check directions {bad} (the check plays {list(CHECK_DIRECTIONS)})")
        c.directions = [d for d in CHECK_DIRECTIONS if d in a.directions.split(",")]
        c.zero_direction = c.directions[0]
    if a.steps is not None:
        c.steps = [[-1 if s.strip().startswith("-") else 1, abs(float(s))] for s in a.steps.split(",")]
        if any(s < 0 for s, _t in c.steps):
            _refuse("the check plays + steps only")
    return c


def check_main(a: argparse.Namespace) -> int:
    """--mode random-check-freeze / random-check-size / random-check (design.md D12)."""
    from ..eval.provenance import sha256_file

    out = Path(a.out_dir) if a.out_dir else None
    bad = [k for k in DRY_FILTERS if getattr(a, k) is not None and k not in CHECK_DRY_FILTERS]
    if bad:
        _refuse(f"{', '.join('--' + k.replace('_', '-') for k in bad)}: not a check filter (the check takes "
                "its horizon, calibration set and episodes from the reference)")
    if a.mode == "random-check-freeze":
        if not (a.reference and a.timing):
            _refuse("--reference (EXP-0134's run directory) and --timing (its timing.json) are required")
        try:
            print(freeze_v25(a.reference, a.timing))
        except Refused as e:
            _refuse(str(e))
        return 0
    if a.mode == "random-check-size":
        if a.billed_vcpu_h is None or not a.timing or out is None:
            _refuse("--timing, --billed-vcpu-h and --out-dir are required")
        timing = json.loads(Path(a.timing).read_text())
        if timing.get("zero_exact") is not True:
            _refuse("timing.json's zero-step arms were not exact (or not recorded): no sizes from it")
        if not a.dry_run and sha256_file(a.timing) != EXP0134_TIMING_SHA256:
            _refuse("--timing is not EXP-0134's timing.json")
        ccfg = check_registered_config(a.dry_run)
        if a.dry_run:
            ccfg = _apply_check_filters(ccfg, a)
        doc = check_size(timing, ccfg, a.billed_vcpu_h)
        doc.update({"prereg_v25_sha256": PREREG_V25_SHA256, "prereg_v24_sha256": PREREG_V24_SHA256,
                    "timing_sha256": sha256_file(a.timing), "timing": timing, "dry_run": a.dry_run})
        out.mkdir(parents=True, exist_ok=True)
        (out / "sizes.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
        print(f"[credit_horizon] check sizes run={doc['run']} estimate {doc['estimate']['billed_vcpu_h']:.2f} "
              f"vCPU-h, limit {doc['limit_vcpu_h']:.2f}, stop {doc['stop_vcpu_h']:.2f}"
              + (f"; {doc['reason']}" if doc["reason"] else ""), flush=True)
        return 0 if doc["run"] else 3
    if not a.reference or out is None:
        _refuse("--reference (EXP-0134's run directory) and --out-dir are required")
    ccfg = check_registered_config(a.dry_run)
    ref = load_reference(a.reference)
    if a.dry_run:
        ccfg = replace(_apply_check_filters(ccfg, a), **{k: (ref.plan.get("config") or {}).get(k, getattr(ccfg, k))
                                                          for k in CHECK_REF_KEYS})
    else:
        sizes = json.loads(Path(a.sizes).read_text()) if a.sizes else None
        if sizes is None:
            _refuse("--sizes (sizes.json from --mode random-check-size) is required")
        p = check_sizes_problems(sizes, ccfg)
        if p:
            _refuse("not a valid sizes.json (" + "; ".join(p) + ")")
        ccfg = CHConfig.from_dict(sizes["config"])
    inp = load_inputs(a.training_dir, a.atlas, a.exp0110, a.turn_models, a.start_models)
    lists = check_lists(ref, ccfg)
    p = reference_problems(ref, ccfg, a.dry_run)
    p += (list_problems(inp, lists, True) if a.dry_run
          else real_run_problems(prereg=prereg_problems() + prereg_v25_problems(), inp=inp,
                                 source_commit=a.source_commit, lists=lists))
    if p:
        _refuse("not a valid check (" + "; ".join(p) + ")")
    spec = {"format": CHECK_FORMAT, "change": TAG, "mode": a.mode, "dry_run": a.dry_run,
            "prereg_v24_sha256": PREREG_V24_SHA256, "prereg_v25_sha256": PREREG_V25_SHA256,
            "config": asdict(ccfg), "config_sha256": config_hash(ccfg), "source_commit": a.source_commit or None,
            "reference": str(a.reference), "reference_sha256": ref.sha256,
            "sizes": a.sizes, "sizes_sha256": sha256_file(a.sizes) if a.sizes else None,
            "inputs": {"turn_models_sha256": sha256_file(inp.turn_models),
                       "start_models_sha256": sha256_file(inp.start_models),
                       "calibration_sha256": sha256_file(inp.calibration_path),
                       "training_worlds_hash": inp.ts.training.get("content_hash"), "atlas_hash": inp.atlas_hash}}
    try:
        run_check(inp, ccfg, ref, Path(a.reference), out, a.workers, a.dry_run)
    except Refused as e:
        _refuse(str(e))
    return finalize_check(out, spec)


# === task 5.1: the fresh contrast (design.md D13; pre-registration v26) ===
#
# EXP-0135 read `no_general_gain` (R −2.1 ± 10.1 over 4 fresh random gates directions) and reported D = P(g0.5) − R
# +35.3 ± 8.3, but on EXP-0134's γ 0.5 rows, already seen. D13 measures that contrast on fresh evaluation episodes:
# the base, γ 0.5 and the 5 random gates directions (k = 0..4) at their recorded unit directions and calibrated ε
# (EXP-0134 / EXP-0135, pinned, never re-estimated or re-calibrated) at + KL 0.1 / 0.3 on 192 new world-episodes.

CONTRAST = "contrast"  # plan.json "check": a D13 directory (recompute dispatches on it)
CONTRAST_FORMAT = "m6-credit-horizon-fresh-contrast-v1"
CONTRAST_READING_FORMAT = "m6-credit-horizon-fresh-contrast-reading-v1"
CONTRAST_STAGE = "m6-credit-horizon-contrast"  # the fresh evaluation list's episode-seed salt (D13)
CONTRAST_TAG = "contrast"  # round_robin's world-order tag
CONTRAST_DIRECTIONS: tuple[str, ...] = (CONTRAST_GRADIENT, *RANDOM_SET)  # g0.5, random (k = 0), random1..random4
CONTRAST_SOURCE: dict[str, str] = {CONTRAST_GRADIENT: "exp0134", REF_RANDOM: "exp0134",
                                   **{d: "exp0135" for d in CHECK_DIRECTIONS}}
CONTRAST_REF_FILES: tuple[str, ...] = ("plan.json", "steps.json", "directions.npz")  # what the run reads
COST_FILE = "eval_rows.jsonl"  # what the size rule reads (measured per-item seconds)
# EXP-0135 artifacts/run (task 4.2, commit 476712b)
EXP0135_SHA256: dict[str, str] = {
    "plan.json": "f4411a3c858dfc467fcb08b7fa1e360f0ec901a8a06cf232cee08882beca7a90",
    "steps.json": "af1e6d27dc8943fd891bc905071990b09e9da340d8b0ed9a673803619e7af91d",
    "directions.npz": "72d73a24a3aca90161110b803802dec6bc72d5114becf20083da524d2f7a3c51",
    "eval_rows.jsonl": "d8d697be542fc761802763a1c0d0ba8cb668210c4a9309c9680ed1612d5c424d"}
CONTRAST_REF_SHA256: dict[str, dict[str, str]] = {"exp0134": EXP0134_SHA256, "exp0135": EXP0135_SHA256}
CONTRAST_REF_KEYS: tuple[str, ...] = ("horizon", "eval_replicate")  # equal in both references and the contrast
# a sanity check only (the run plays the references' bytes): a re-draw of a random direction on another host can
# differ in the last float64 bit of its renormalisation (EXP-0135's random1 re-drawn locally: 6.9e-18)
RANDOM_ATOL = 1e-12
BEATS_SE = 3.0  # `gradient_beats_random`: D > 0 and D >= 3 SE
BELOW_SE = 3.0  # `gradient_below_random`: D < 0 and D <= −3 SE
CONTRAST_BILLED_SO_FAR = 22.42  # the tranche ledger after task 4.2 (0.22 + 15.24 + 6.96)
CONTRAST_TRANCHE = 40.0  # raised from 30 by the supervisor (group 5), under the user's 100 vCPU-h/day authority
CONTRAST_DRY_FILTERS: tuple[str, ...] = ("eval_episodes", "zero_episodes", "directions", "steps")
PREREG_V26_PATH = Path(__file__).resolve().parent / "registry" / "m6_prereg_v26.json"
PREREG_V26_SHA256: str | None = "f3b9beab83a7fbd629b09eeaf2b7b05e8035252f6300a098994928434656ed25"  # v26, task 5.1
PREREG_V26_FORMAT = "m6-prereg-v26"
DECISIONS_V26: list[str] = [
    "user, 2026-11-27, after EXP-0135: run the fresh contrast, the γ 0.5 gates gradient against the random "
    "directions on fresh evaluation episodes, the contrast a pilot would need (D12)",
    "supervisor, 2026-11-27, group 5 (D13, before any data): gates only; arms base, g0.5 (EXP-0134's unit direction "
    "and calibrated ε, no re-estimation) and the 5 random directions k = 0..4 (EXP-0134 / EXP-0135 directions and "
    "calibrated ε) at + KL 0.1 and + 0.3, on 192 fresh evaluation world-episodes of train-split worlds under a new "
    "stage name, collision-checked against every earlier stage incl. this change's gradient, evaluation and timing "
    "lists; deciding reading D = P(g0.5) − R5 per episode, gradient_beats_random iff D > 0, D >= 3 SE, P(g0.5) above "
    "each of the 5 random P and at g0.5's + arms deaths and run-down not above the base's; gradient_below_random iff "
    "D <= −3 SE; else gradient_equals_random naming the failed clause",
    "supervisor, 2026-11-27, group 5 (tranche): raised from 30 to 40 vCPU-h under the user's 100 vCPU-h/day "
    "authority; the estimate from EXP-0134 / EXP-0135 measured costs, stop min(1.5 x estimate, tranche left)",
]
CONTRAST_LEADS: dict[str, str] = {
    "gradient_beats_random": "On fresh evaluation episodes the γ 0.5 gates gradient beats the average KL-matched "
                             "random step of F40's gates (and each of the 5 random directions) without more deaths or "
                             "run-down: a short-horizon gates pilot may be proposed (D11: at 42 producers, after a "
                             "power check there).",
    "gradient_equals_random": "On fresh evaluation episodes the γ 0.5 gates gradient has no unit edge over random "
                              "KL-matched steps at these step sizes; its run-down relief is recorded. No gates pilot "
                              "at 12 producers.",
    "gradient_below_random": "On fresh evaluation episodes the γ 0.5 gates gradient gains fewer units than random "
                             "KL-matched steps at these step sizes: no unit edge over random; its run-down relief is "
                             "recorded. No gates pilot at 12 producers.",
}


def contrast_stage(dry_run: bool) -> str:
    return CONTRAST_STAGE + (DRY_SUFFIX if dry_run else "")


def contrast_config() -> CHConfig:
    """D13's shape in v24's terms: the gates only, g0.5 and the 5 random directions at + 0.1 and + 0.3, no gradient
    set, no calibration, no − arms, no tempered subsample, the zero step (g0.5 at ε = 0) on the first 8 of 192 fresh
    evaluation episodes, no cut (eval_floor = the full set), the 40 vCPU-h tranche."""
    return CHConfig(grad_episodes=0, eval_episodes=192, zero_episodes=8, tempered=False, minus_arms=False,
                    roles=[CHECK_ROLE], directions=list(CONTRAST_DIRECTIONS), steps=[list(s) for s in P_STEPS],
                    zero_direction=CONTRAST_GRADIENT, eval_floor=192, grad_floor=0, tranche_vcpu_h=CONTRAST_TRANCHE)


def contrast_list(worlds: Sequence[str], ccfg: CHConfig, dry_run: bool = False) -> list[list[Any]]:
    """The fresh evaluation list: `round_robin` under the contrast stage (3 episodes per world at 64 worlds)."""
    return round_robin(worlds, contrast_stage(dry_run), ccfg.eval_episodes, ccfg.sample_seed, CONTRAST_TAG)


def contrast_earlier_stages(dry_run: bool) -> list[str]:
    """Every stage the fresh list must not touch: the earlier stages v24 checks, this change's gradient, evaluation
    (and so the D12 check's) and timing stages, real and dry, and the contrast's other salt."""
    own = [s for d in (False, True) for s in stage_names(d).values()]
    return [*earlier_stages(), *own, contrast_stage(not dry_run)]


def contrast_list_problems(inp: Inputs, ev: Sequence[Sequence[Any]], dry_run: bool,
                           v24_path: Path | None = None) -> list[str]:
    """Train split, duplicates, any episode among the first EARLIER_DEPTH of an earlier stage (this change's own
    included), and, explicitly, any world-episode of v24's frozen gradient, evaluation or timing list; a real run
    also needs every world's recorded bar."""
    lists = {CONTRAST: [[str(w), int(e)] for w, e in ev]}
    p = split_problems(lists, set(inp.train_worlds), inp.views)
    p += seed_problems(lists, contrast_earlier_stages(dry_run))
    path = PREREG_V24_PATH if v24_path is None else Path(v24_path)
    if path.exists():
        fz = json.loads(path.read_text())["lists"]
        mine = {(w, e) for w, e in lists[CONTRAST]}
        for k in ("grad", "eval", "timing"):
            both = sorted(mine & {(str(w), int(e)) for w, e in fz.get(k) or []})
            if both:
                p.append(f"the contrast list overlaps v24's {k} list on {len(both)} world-episodes (first: {both[0]})")
    else:
        p.append(f"no {path.name} to check the contrast list against")
    if not dry_run:
        p += bar_problems(lists, inp.cal)
    return p


def contrast_preflight(inp: Inputs, ccfg: CHConfig, capacity: int = 8) -> dict[str, Any]:
    """notes/preflight-5.md: per training world how many of the contrast stage's first `capacity` episodes are fresh
    (no earlier stage, none of this change's), the list's episodes, and the problems of the registered list."""
    from ..eval.world_space import episode_seeds

    ev = contrast_list(inp.train_worlds, ccfg)
    earlier = contrast_earlier_stages(False)
    rows = []
    for w in inp.train_worlds:
        prior = {int(x) for st in earlier for x in episode_seeds(w, EARLIER_DEPTH, st)}
        seeds = [int(x) for x in episode_seeds(w, capacity, CONTRAST_STAGE)]
        rows.append({"world": w, "bars": len(world_bars(inp.cal, w)), "fresh": sum(x not in prior for x in seeds),
                     "episodes": [e for x, e in ev if x == w]})
    usable = sum(r["fresh"] for r in rows if r["bars"])
    return {"rows": rows, "list": ev, "usable": usable, "capacity": capacity, "earlier_stages": earlier,
            "problems": contrast_list_problems(inp, ev, dry_run=False), "need": ccfg.eval_episodes}


def contrast_preflight_md(doc: Mapping[str, Any]) -> str:
    cap = doc["capacity"]
    L = ["# Pre-flight 5: fresh world-episodes for the fresh contrast (task 5.1, design.md D13)", "",
         "Generated by `python -m tokenomics.train.m6_credit_horizon --mode fresh-contrast-preflight` (config only, no "
         "episode played). Training worlds = EXP-0058 bar's 12-producer train list.", "",
         "- **What limited the 240 of notes/preflight.md:** nothing. 240 = 48 gradient + 192 evaluation was the "
         "design's need, and `preflight` counted the world-episodes the two lists assigned, not the capacity. Its "
         "capacity column already showed 8 of 8 fresh per world and stage (512 per stage). A new stage salt gives a "
         "new, independent sequence of episode seeds per world.",
         f"- Stage `{CONTRAST_STAGE}` (dry runs `{CONTRAST_STAGE}{DRY_SUFFIX}`), world order tag `{CONTRAST_TAG}`; 3 "
         "episodes per world (round robin, episode j of every world before j + 1).",
         f"- Checked against every earlier stage's first {EARLIER_DEPTH} episodes per world: "
         + ", ".join(f"`{s}`" if s else "`\"\"` (atlas screen)" for s in doc["earlier_stages"])
         + ", and explicitly against v24's frozen gradient, evaluation and timing lists.",
         f"- Problems (collisions, overlaps, split, bars) of the registered list: {doc['problems'] or 'none'}.",
         f"- **Usable fresh world-episodes: {doc['usable']}** (of the stage's first {cap} per world; need "
         f"{doc['need']})" + ("." if doc["usable"] >= doc["need"] else f"; **shortfall {doc['need'] - doc['usable']}**."),
         "", f"| world | bars | fresh of first {cap} | contrast episodes |", "|---|---:|---:|---|"]
    for r in doc["rows"]:
        L.append(f"| {r['world']} | {r['bars']} | {r['fresh']} | {', '.join(map(str, r['episodes'])) or '-'} |")
    return "\n".join(L) + "\n"


# --- the references (EXP-0134 and EXP-0135 run directories) ---


@dataclass
class ContrastRef:
    name: str
    plan: dict[str, Any]
    steps: dict[str, dict[str, Any]]
    directions: dict[str, dict[str, np.ndarray]]
    sha256: dict[str, str]
    rows: list[dict[str, Any]] | None = None


def load_contrast_ref(path: str | Path, name: str, rows: bool = False) -> ContrastRef:
    """A pulled run directory: plan.json, steps.json, directions.npz (and eval_rows.jsonl for the size rule)."""
    from ..eval.provenance import sha256_file

    p = Path(path)
    files = CONTRAST_REF_FILES + ((COST_FILE,) if rows else ())
    sha = {f: sha256_file(str(p / f)) for f in files if (p / f).exists()}
    rr = None
    if rows:
        with open(p / COST_FILE) as fh:
            rr = [json.loads(x) for x in fh if x.strip()]
    return ContrastRef(name, json.loads((p / "plan.json").read_text()),
                       json.loads((p / "steps.json").read_text())["steps"], load_directions(p / "directions.npz"),
                       sha, rr)


def contrast_ref_problems(refs: Mapping[str, ContrastRef], ccfg: CHConfig, dry_run: bool) -> list[str]:
    """Real: EXP-0134's and EXP-0135's files (SHA-256), real runs, EXP-0135 a D12 check. Always: the episode-shaping
    keys equal to the contrast's, every arm's step in its source's steps.json, every direction in its source's
    directions.npz, the random ones equal to `random_direction(k)` (v24's rule) within RANDOM_ATOL, one gates calibration digest across
    the arms the contrast plays (the ε were matched on one calibration set)."""
    p = []
    for name in ("exp0134", "exp0135"):
        if name not in refs:
            return [f"no {name} reference"]
        r = refs[name]
        if not dry_run:
            for f in CONTRAST_REF_FILES + ((COST_FILE,) if r.rows is not None else ()):
                if r.sha256.get(f) != CONTRAST_REF_SHA256[name][f]:
                    p.append(f"{name} {f} is not {name.upper().replace('EXP', 'EXP-')}'s (SHA-256)")
            if r.plan.get("dry_run") is not False:
                p.append(f"the {name} reference is a dry run")
        if (r.plan.get("check") == CHECK) != (name == "exp0135"):
            p.append(f"the {name} reference is not {'a D12 check' if name == 'exp0135' else 'a v24 run'}")
        rc = r.plan.get("config") or {}
        for k in CONTRAST_REF_KEYS:
            if rc.get(k) != getattr(ccfg, k):
                p.append(f"config {k}: the contrast has {getattr(ccfg, k)!r}, {name} {rc.get(k)!r}")
    if p:
        return p
    digests = set()
    for a in stepped_arms(ccfg):
        r = refs[CONTRAST_SOURCE[a["direction"]]]
        s = r.steps.get(a["arm"])
        if s is None:
            p.append(f"{r.name} has no step for {a['arm']}")
        else:
            digests.add(s.get("calibration_digest"))
    for dn in ccfg.directions:
        r = refs[CONTRAST_SOURCE[dn]]
        v = (r.directions.get(CHECK_ROLE) or {}).get(dn)
        if v is None:
            p.append(f"{r.name}'s directions.npz has no gates {dn}")
        elif dn in RANDOM_SET and not np.allclose(v, random_direction(len(v), CHECK_ROLE, check_k(dn)),
                                                  rtol=0.0, atol=RANDOM_ATOL):
            p.append(f"{r.name}'s gates {dn} is not random_direction(k = {check_k(dn)})")
    if len(digests) > 1:
        p.append(f"the contrast's steps were calibrated on {len(digests)} calibration sets")
    return p


def contrast_directions_npz(refs: Mapping[str, ContrastRef], ccfg: CHConfig) -> dict[str, dict[str, np.ndarray]]:
    """The contrast's directions: byte copies of the references' unit directions (no re-estimation)."""
    return {CHECK_ROLE: {dn: refs[CONTRAST_SOURCE[dn]].directions[CHECK_ROLE][dn] for dn in ccfg.directions}}


def contrast_steps(refs: Mapping[str, ContrastRef], ccfg: CHConfig) -> dict[str, dict[str, Any]]:
    """The contrast's steps: the references' calibrated rows of every arm it plays (no re-calibration), tagged with
    their source."""
    return {a["arm"]: {**refs[CONTRAST_SOURCE[a["direction"]]].steps[a["arm"]],
                       "source": CONTRAST_SOURCE[a["direction"]]} for a in stepped_arms(ccfg)}


STEP_FREEZE_KEYS: tuple[str, ...] = ("step", "void", "kl", "calibration_digest")


def frozen_steps(steps: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    return {a: {k: s.get(k) for k in (*STEP_FREEZE_KEYS, "source")} for a, s in sorted(steps.items())}


def contrast_arms(ccfg: CHConfig, index: int, steps: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """`episode_arms` under the contrast's config (base, the non-void stepped arms, zero:gates on the first
    zero_episodes), every gates arm marked to count flip directions (as the D12 check)."""
    return [{**a, "flips": True} if a.get("role") == CHECK_ROLE else a for a in episode_arms(ccfg, index, steps)]


def _match_or_write(path: Path, doc: Any, what: str) -> None:
    """Write a JSON file, or, resuming, refuse unless it holds exactly `doc`."""
    doc = json.loads(json.dumps(doc, default=float))
    if path.exists():
        if json.loads(path.read_text()) != doc:
            raise Refused(f"{path.name} differs from {what}: refusing to resume")
    else:
        _write_atomic(path, doc)


def run_contrast(inp: Inputs, ccfg: CHConfig, refs: Mapping[str, ContrastRef], ev: Sequence[Sequence[Any]],
                 out: Path, workers: int, dry_run: bool) -> dict[str, Any]:
    """D13's phases, each resuming from its files: plan.json → directions.npz (the references' bytes) → steps.json
    (the references' ε) → eval_plan.json → segments/. Nothing is estimated or calibrated."""
    out.mkdir(parents=True, exist_ok=True)
    ev = [[str(w), int(e)] for w, e in ev]
    pdoc = {"check": CONTRAST, "format": CONTRAST_FORMAT, "config": asdict(ccfg), "config_sha256": config_hash(ccfg),
            "dry_run": dry_run, "lists": {"eval": ev}, "stage": contrast_stage(dry_run),
            "reference_sha256": {n: dict(r.sha256) for n, r in sorted(refs.items())}}
    _match_or_write(out / "plan.json", pdoc, "this contrast's config, list or references")
    model, om = _models({"turn_models": inp.turn_models, "replenish_models": inp.start_models})
    n = sum(p.numel() for p in role_params(model, om, CHECK_ROLE))
    dirs = contrast_directions_npz(refs, ccfg)
    bad = sorted(dn for dn, v in dirs[CHECK_ROLE].items() if v.shape != (n,))
    if bad:
        raise Refused(f"directions {bad} do not have the gates' {n} parameters")
    _match_or_save_directions(out / "directions.npz", dirs, "the references' directions")
    steps = contrast_steps(refs, ccfg)
    _match_or_write(out / "steps.json", {"steps": steps}, "the references' steps")
    plan = [[w, e, [a["arm"] for a in contrast_arms(ccfg, i, steps)]] for i, (w, e) in enumerate(ev)]
    _match_or_write(out / "eval_plan.json", {"plan": plan}, "the arms this contrast would play")
    tasks = []
    for i, (w, e) in enumerate(ev):
        job = world_job(inp, w, e, ccfg, "credit_horizon_eval", dry_run)
        tasks.append({"job": job, "arms": contrast_arms(ccfg, i, steps), "tag": CONTRAST,
                      "directions": str(out / "directions.npz"),
                      "path": str(out / "segments" / f"{_safe(we_key(job))}__{CONTRAST}.json")})
    tasks.sort(key=lambda t: -len(t["arms"]))  # the zero-step episodes first
    _pool(eval_task, tasks, workers, "fresh contrast arms")
    return {"plan": plan, "steps": steps}


def collect_contrast(out: Path) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    """(the contrast's rows, its steps, validity problems). Invalid (D13, D9): no steps.json or eval_plan.json, a
    missing or doubled row, a zero-step arm that differs from the base (full ZERO_SIGNATURE, a differing gate bit or
    turn decision), a row whose flip counts do not sum to its differing gate bits."""
    problems: list[str] = []
    sp = out / "steps.json"
    steps = json.loads(sp.read_text())["steps"] if sp.exists() else {}
    if not steps:
        problems.append("no steps.json")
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
            if r is None or r["kind"] == "base":
                continue
            if r.get("flips") is not None and sum(r["flips"]["on"]) + sum(r["flips"]["off"]) != r["differ"][0]:
                problems.append(f"{a} on {w}|{e}: flip counts do not sum to its differing gate bits")
            if r["kind"] == "zero" and base is not None and (
                    signature(r) != signature(base) or (r["differ"] or [0])[0] != 0
                    or any(c[0] for c in (r.get("differ_turns") or {}).values())):
                problems.append(f"zero-step arm {a} differs from the base on {w}|{e}")
    rows.sort(key=lambda r: (str(r["world"]), int(r["episode"]), str(r["arm"])))
    return rows, steps, problems


# --- D13's statistics and reading ---


def contrast_directions(idx: Mapping[tuple[str, int], Mapping[str, Mapping[str, Any]]], ccfg: CHConfig,
                        steps: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per direction of D13 (g0.5 and the 5 random ones): its played + arms (a void, cut or unplayed + arm drops out;
    none played → P undefined), the per-episode P_e on units and training reward against the base, and P's
    statistics (SE over episodes, world-clustered SE)."""
    played = {a["arm"] for a in stepped_arms(ccfg)}
    out: dict[str, dict[str, Any]] = {}
    for dn in CONTRAST_DIRECTIONS:
        arms = [a for a in (arm_id(CHECK_ROLE, dn, s, t) for s, t in P_STEPS)
                if a in played and a in steps and not steps[a].get("void")]
        eps = _paired(idx, arms, "base") if arms else []
        per = {o: {k: _avg_p(idx, k, arms, o) for k in eps} for o in OUTCOMES}
        out[dn] = {"source": CONTRAST_SOURCE[dn], "k": check_k(dn) if dn in RANDOM_SET else None, "p_arms": arms,
                   "per_episode": per, "p_units": _vstat(per["units"]), "p_reward": _vstat(per["reward"])}
    return out


def contrast_reading(dirs: Mapping[str, Mapping[str, Any]], d_stat: Mapping[str, Any], side: Sequence[str]
                     ) -> dict[str, Any]:
    """D13. `gradient_below_random` iff D < 0 and D <= −3 SE. `gradient_beats_random` iff D > 0 and D >= 3 SE, and
    P(g0.5) exceeds every defined random direction's P (the rank clause), and g0.5's + arms have deaths and run-down
    not above the base's. Else `gradient_equals_random`, naming each failed clause. D undefined (no g0.5 + arm, no
    random direction, < 2 episodes) → equals."""
    failed: list[str] = []
    m, se = d_stat.get("mean"), d_stat.get("se")
    pg = dirs[CONTRAST_GRADIENT]["p_units"]["mean"]
    defined = [dn for dn in RANDOM_SET if dirs[dn]["p_units"]["mean"] is not None]
    if m is None or se is None:
        failed.append("D: undefined (no played g0.5 or random + arm, or < 2 episodes)")
        return {"contrast": "gradient_equals_random", "failed_clauses": failed, "random_defined": defined}
    if m < 0 and m <= -BELOW_SE * se:
        return {"contrast": "gradient_below_random", "failed_clauses": [], "random_defined": defined}
    if not (m > 0 and m >= BEATS_SE * se):
        failed.append(f"D: mean {m:+.2f} is not > 0 and >= {BEATS_SE:g} SE ({se:.2f})")
    above = [dn for dn in defined if pg is None or not pg > dirs[dn]["p_units"]["mean"]]
    if above:
        failed.append("rank: P(g0.5) " + ("undefined" if pg is None else f"{pg:+.2f}") + " does not exceed "
                      + ", ".join(f"{dn} ({dirs[dn]['p_units']['mean']:+.2f})" for dn in above))
    failed += [f"side effect: {x}" for x in side]
    return {"contrast": "gradient_equals_random" if failed else "gradient_beats_random", "failed_clauses": failed,
            "random_defined": defined}


def _deployed_flips(idx: Mapping[tuple[str, int], Mapping[str, Mapping[str, Any]]], arms: Sequence[str]
                    ) -> dict[str, Any] | None:
    rs = [r for k in idx for a in arms for r in [idx[k].get(a)] if r is not None and r.get("flips")]
    if not rs:
        return None
    return {**_flip_sum([r["flips"] for r in rs]), "gate_bits": sum(int(r["differ"][1]) for r in rs)}


def _with_drops(vals: Mapping[tuple[str, int], float]) -> dict[str, Any]:
    return {**_vstat(vals), "sensitivity": {f"drop_{k}": drop_top(vals, k) for k in SENSITIVITY_DROP}}


def analyse_contrast(rows: Sequence[Mapping[str, Any]], steps: Mapping[str, Mapping[str, Any]], ccfg: CHConfig,
                     problems: Sequence[str], dry_run: bool) -> dict[str, Any]:
    """reading.json of a D13 contrast. Every row is the contrast's own (fresh episodes). An invalid run keeps its
    statistics and gives no reading."""
    idx = _index(rows)
    dirs = contrast_directions(idx, ccfg, steps)
    r5, defined5 = r_values(dirs, over=RANDOM_SET)
    r5_rw, _ = r_values(dirs, "reward", over=RANDOM_SET)
    d = d_values(dirs, r5)
    d_rw = d_values(dirs, r5_rw, "reward")
    d_stat = _contrast(d)
    arms = {a["arm"]: {"step": (steps.get(a["arm"]) or {}).get("step"),
                       "source": (steps.get(a["arm"]) or {}).get("source"), **arm_stats(idx, a["arm"])}
            for a in stepped_arms(ccfg)}
    side = side_effect_failures(dirs[CONTRAST_GRADIENT], arms)
    rd = contrast_reading(dirs, d_stat, side)
    status = "invalid" if problems else "valid"
    reading = {"contrast": rd["contrast"]} if status == "valid" else None
    means = {dn: dirs[dn]["p_units"]["mean"] for dn in RANDOM_SET if dirs[dn]["p_units"]["mean"] is not None}
    zero_eps = {(str(x["world"]), int(x["episode"])) for x in rows if x["arm"] == f"zero:{CHECK_ROLE}"}
    base_rows = [idx[k]["base"] for k in sorted(idx) if "base" in idx[k]]
    doc = {"format": CONTRAST_READING_FORMAT, "change": TAG, "check": CONTRAST, "status": status,
           "problems": list(problems), "dry_run": dry_run, "not_a_reading": dry_run,
           "note": "not a reading (dry run)" if dry_run else None, "thresholds": contrast_thresholds(),
           "config_sha256": config_hash(ccfg), "episodes": len(idx), "reading": reading,
           "contrast": {"reading": rd["contrast"] if reading else None, "failed_clauses": rd["failed_clauses"],
                        "random_defined": rd["random_defined"], "side_effect_failures": side},
           "D": {"gradient": CONTRAST_GRADIENT, "against": "R5 (k = 0..4)", **d_stat},
           "reported": {
               "P_g0.5": {k: v for k, v in dirs[CONTRAST_GRADIENT].items() if k != "per_episode"}
               | {"sensitivity": {f"drop_{k}": drop_top(dirs[CONTRAST_GRADIENT]["per_episode"]["units"], k)
                                  for k in SENSITIVITY_DROP}},
               "R5": {**_with_drops(r5), "over": defined5},
               "R5_reward": _vstat(r5_rw), "D_reward": _vstat(d_rw),
               "random_spread": {"means": means,
                                 "sd": float(np.std(list(means.values()), ddof=1)) if len(means) > 1 else None},
               "base": {"n": len(base_rows), "units_mean": fmean(float(r["units"]) for r in base_rows)
                        if base_rows else None, "deaths": sum(bool(r["dead"]) for r in base_rows),
                        "rundown_share": _share(base_rows, "rundown"), "starved_share": _share(base_rows, "starved")}},
           "directions": {dn: {k: v for k, v in x.items() if k != "per_episode"} for dn, x in dirs.items()},
           "arms": arms,
           "flips": {dn: {"p_units": dirs[dn]["p_units"]["mean"], "deployed": _deployed_flips(idx, dirs[dn]["p_arms"])}
                     for dn in CONTRAST_DIRECTIONS},
           "zero": {"n": len(zero_eps)},
           "leads": CONTRAST_LEADS[rd["contrast"]] if reading else None}
    return json.loads(json.dumps(doc, default=float, allow_nan=False))


def contrast_thresholds() -> dict[str, Any]:
    return {"beats_se": BEATS_SE, "below_se": BELOW_SE, "gradient": CONTRAST_GRADIENT, "random": list(RANDOM_SET),
            "p_steps": [list(s) for s in P_STEPS], "sensitivity_drop": list(SENSITIVITY_DROP), "cluster": "world"}


def contrast_doc(out: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pdoc = json.loads((out / "plan.json").read_text())
    rows, steps, problems = collect_contrast(out)
    doc = analyse_contrast(rows, steps, CHConfig.from_dict(pdoc["config"]), problems, bool(pdoc["dry_run"]))
    return doc, rows


def result_md_contrast(doc: Mapping[str, Any], spec: Mapping[str, Any]) -> str:
    """The RESULT.md skeleton of a D13 contrast (task 5.2 fills the prose)."""
    L = ["# EXP-NNNN: the fresh contrast, γ 0.5 gates gradient vs random (add-credit-horizon-test, design.md D13)", ""]
    if doc["dry_run"]:
        L += ["**Not a reading (dry run).** Nothing below decides anything.", ""]
    if doc["status"] != "valid":
        L += [f"**INVALID run:** {'; '.join(doc['problems'])}. No reading is given.", ""]
    L += ["## In plain language", "",
          "_Fill in (task 5.2): the question (does the γ 0.5 gates gradient gain more consumer units than a KL-matched "
          "random step, on evaluation episodes no earlier run has seen?), what was measured, what the numbers mean, "
          "what changes because of them._", "",
          "Terms: **P** = a direction's mean change in consumer units over the base, averaged over its + 0.1 and "
          "+ 0.3 steps inside each episode; **R5** = per episode the mean P over the 5 random directions (k = 0-4); "
          "**D** = P(γ 0.5) − R5, paired by episode; SE over episodes; `se_world` = clustered by world (reported).", ""]
    rd = doc.get("reading") or {}
    rep = doc["reported"]
    L += [f"- Contrast (deciding): **{rd.get('contrast') or 'no reading'}**"
          + (f" (failed: {'; '.join(doc['contrast']['failed_clauses'])})" if doc["contrast"]["failed_clauses"]
             else ""),
          f"- What it leads to: {doc['leads'] or '—'}", "",
          "## D (deciding)", "",
          f"- D = P({CONTRAST_GRADIENT}) − R5: {_pse(doc['D'])}, t {_num(doc['D']['t'], 2)}, world-clustered SE "
          f"{_num(doc['D']['se_world'], 2)}"]
    for k, v in doc["D"]["sensitivity"].items():
        L.append(f"  - {k.replace('_', ' ')}: {_pse(v)} (dropped {', '.join(v['dropped'])})")
    L += [f"- D on the training reward (reported): {_pse(rep['D_reward'], 3)}", "", "## Reported", "",
          f"- P({CONTRAST_GRADIENT}): {_pse(rep['P_g0.5']['p_units'])}, world SE "
          f"{_num(rep['P_g0.5']['p_units']['se_world'], 2)}",
          f"- R5: {_pse(rep['R5'])}, world SE {_num(rep['R5']['se_world'], 2)}; SD of the random P "
          f"{_num(rep['random_spread']['sd'], 1)}",
          f"- Base: {rep['base']['n']} episodes, mean units {_fmt(rep['base']['units_mean'], 1)}, deaths "
          f"{rep['base']['deaths']}, run-down {_share_str(rep['base']['rundown_share'])}, starved "
          f"{_share_str(rep['base']['starved_share'])}", "",
          "| direction | source | P units | world SE | P reward | deployed ON share |", "|---|---|---|---:|---|---:|"]
    for dn, x in doc["directions"].items():
        f = doc["flips"][dn]["deployed"]
        L.append(f"| {dn} | {x['source']} | {_pse(x['p_units'])} | {_num(x['p_units']['se_world'], 1)} | "
                 f"{_pse(x['p_reward'], 3)} | {_share_str(f['on_share'] if f else None)} |")
    L += ["", "## Per arm", "", "| arm | ε | Δ units | Δ reward | deaths (base) | run-down (base) | gate differ | fund "
          "differ | accept differ |", "|---|---:|---|---|---|---|---:|---:|---:|"]
    for a, s in doc["arms"].items():
        t = s.get("differ_turns") or {}
        ts = {k: (v[0] / v[1] if v and v[1] else None) for k, v in t.items()}
        L.append(f"| {a} | {_fmt(s['step'], 4)} | {_pse(s['d_units'])} | {_pse(s['d_reward'], 3)} | {s['deaths']} "
                 f"({s['base_deaths']}) | {_share_str(s['rundown_share'])} ({_share_str(s['base_rundown_share'])}) | "
                 f"{_share_str(s.get('differ_share'))} | {_share_str(ts.get('fund'))} | "
                 f"{_share_str(ts.get('accept'))} |")
    L += ["", f"Zero step: {doc['zero']['n']} episodes, equal to the base unless the run is invalid above.", ""]
    return "\n".join(L)


def finalize_contrast(out: Path, spec: dict[str, Any]) -> int:
    doc, rows = contrast_doc(out)
    spec = {**spec, "status": doc["status"], "problems": doc["problems"], "eval_rows": len(rows),
            "reading": doc["reading"]}
    if spec.get("dry_run"):
        spec["reading"] = "not a reading (dry run)"
    with open(out / "eval_rows.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True, default=float) + "\n")
    _write_atomic(out / "reading.json", doc)
    _write_atomic(out / "spec.json", spec)
    (out / "RESULT.md").write_text(result_md_contrast(doc, spec))
    print(f"[credit_horizon] contrast {doc['status']}{' (dry run: not a reading)' if doc['dry_run'] else ''}: "
          f"{len(rows)} rows, reading {doc['reading']}, D {_pse(doc['D'])}"
          + (f"; problems {doc['problems']}" if doc["problems"] else ""), flush=True)
    return 2 if doc["problems"] else 0


def recompute_contrast(out: Path) -> int:
    doc, _rows = contrast_doc(out)
    same = _close(doc, json.loads((out / "reading.json").read_text()))
    print(f"[credit_horizon] recompute contrast {'MATCH' if same else 'MISMATCH'} ({doc['status']})", flush=True)
    return 0 if same and doc["status"] == "valid" else 2


# --- D13's size rule: EXP-0134 / EXP-0135 measured per-item costs, no cut ---


def contrast_costs(refs: Mapping[str, ContrastRef]) -> dict[str, Any]:
    """Per item the slower of the two references' measured means (row `seconds`, both on 32-vCPU pods with 32
    workers): a base episode, and a gates stepped episode (every gates stepped row of the run); the zero step is
    costed as a stepped episode."""
    meas = {}
    for name in ("exp0134", "exp0135"):
        rows = refs[name].rows or []
        b = [float(r["seconds"]) for r in rows if r["kind"] == "base"]
        s = [float(r["seconds"]) for r in rows if r["kind"] == "stepped" and r.get("role") == CHECK_ROLE]
        if not b or not s:
            raise ValueError(f"{name}: no base or gates stepped rows to cost")
        meas[name] = {"base_seconds": fmean(b), "stepped_seconds": fmean(s), "base_rows": len(b),
                      "stepped_rows": len(s)}
    return {"base_seconds": max(m["base_seconds"] for m in meas.values()),
            "stepped_seconds": max(m["stepped_seconds"] for m in meas.values()), "measured": meas,
            "rule": "per item the larger of EXP-0134's and EXP-0135's mean row seconds (base rows; gates stepped "
                    "rows); the zero step costed as a stepped episode"}


def contrast_estimate(costs: Mapping[str, Any], ccfg: CHConfig) -> dict[str, Any]:
    """CPU-seconds and billed vCPU-h at `ccfg`: one evaluation phase on pod_workers workers, wall = max(CPU-s /
    workers, the longest episode task), billed = (wall + setup_seconds) × workers / 3600 (v24's form; no
    calibration, no gradient set)."""
    b, s, w = float(costs["base_seconds"]), float(costs["stepped_seconds"]), ccfg.pod_workers
    n, na = ccfg.eval_episodes, len(stepped_arms(ccfg))
    nz = min(ccfg.zero_episodes, n)
    parts = {"eval_base": n * b, "eval_arms": n * na * s, "zero": nz * s}
    cpu = sum(parts.values())
    longest = (b + na * s + (s if nz else 0.0)) if n else 0.0
    wall = max(cpu / w, longest)
    return {"cpu_seconds": parts, "cpu_seconds_total": cpu, "wall_seconds": {"eval": wall},
            "billed_vcpu_h": (wall + ccfg.setup_seconds) * w / 3600.0,
            "episodes": {"eval_base": n, "eval_arms": n * na, "zero": nz}}


def contrast_size(costs: Mapping[str, Any], ccfg: CHConfig, billed_so_far: float) -> dict[str, Any]:
    """limit = (tranche − billed so far) / stop_factor; no cut: an estimate above it says the contrast does not
    run; stop = min(stop_factor × estimate, tranche − billed so far)."""
    limit = (ccfg.tranche_vcpu_h - billed_so_far) / ccfg.stop_factor
    est = contrast_estimate(costs, ccfg)
    run_ = est["billed_vcpu_h"] <= limit
    return {"check": CONTRAST, "run": run_, "limit_vcpu_h": limit, "billed_so_far": billed_so_far, "estimate": est,
            "config": asdict(ccfg), "costs": dict(costs),
            "stop_vcpu_h": min(ccfg.stop_factor * est["billed_vcpu_h"], ccfg.tranche_vcpu_h - billed_so_far),
            "reason": None if run_ else "the estimate does not fit the tranche (no cut is registered)"}


def contrast_sizes_problems(sizes: Mapping[str, Any], ccfg: CHConfig, frozen_costs: Mapping[str, Any] | None,
                            pinned: str | None = None) -> list[str]:
    """A real contrast's sizes.json: from a real `--mode fresh-contrast-size` under the pinned v26, on v26's frozen
    costs, saying it runs, and reproduced by the rule."""
    pinned = PREREG_V26_SHA256 if pinned is None else pinned
    p = []
    if sizes.get("check") != CONTRAST:
        p.append("sizes.json is not a fresh-contrast sizes file")
    if sizes.get("dry_run") is not False:
        p.append("sizes.json comes from a dry --mode fresh-contrast-size")
    if pinned is None or sizes.get("prereg_v26_sha256") != pinned:
        p.append("it was not sized under the pinned v26")
    if frozen_costs is None or json.loads(json.dumps(sizes.get("costs"))) != json.loads(json.dumps(frozen_costs)):
        p.append("its costs are not v26's frozen costs")
    if not sizes.get("run"):
        p.append("it says the contrast must not run")
    try:
        redo = contrast_size(sizes["costs"], ccfg, float(sizes["billed_so_far"]))
    except (KeyError, TypeError, ValueError) as e:
        return p + [f"the size rule cannot be re-run on it ({e!r})"]
    if not redo["run"] or json.loads(json.dumps(redo["config"])) != sizes.get("config"):
        p.append("the registered rule does not reproduce it")
    return p


# --- the pre-registration v26 (task 5.1): extends v24 and v25, frozen before the contrast's data ---


def registered_frozen_v26(inp: Inputs, refs: Mapping[str, ContrastRef]) -> dict[str, Any]:
    """What v26 freezes from the inputs: the fresh list, the references' steps of the 12 arms, the measured costs."""
    ccfg = contrast_config()
    return {"eval": contrast_list(inp.train_worlds, ccfg), "steps": frozen_steps(contrast_steps(refs, ccfg)),
            "costs": contrast_costs(refs)}


def registered_prereg_v26(frozen: Mapping[str, Any]) -> dict[str, Any]:
    """The v26 document: D13's arms, references, list, guard, reading and size rule, with the given frozen list,
    steps and costs; every v24 rule it does not replace applies unchanged."""
    ccfg = contrast_config()
    fz = json.loads(json.dumps(frozen, default=float))
    est = contrast_size(fz["costs"], ccfg, CONTRAST_BILLED_SO_FAR)
    return {
        "format": PREREG_V26_FORMAT, "change": TAG, "design": "design.md D13",
        "task": "5.1 (frozen before the contrast's data; task 5.2 runs under it)",
        "extends": {"v24": {"file": PREREG_V24_PATH.name, "sha256": PREREG_V24_SHA256},
                    "v25": {"file": PREREG_V25_PATH.name, "sha256": PREREG_V25_SHA256},
                    "rule": "every v24 rule not replaced here applies unchanged: the policy, the checkpoints and "
                            "inputs, the deployed path, the draw key, the stepped model, the row columns, the zero "
                            "signature, the void rule of P; v25's flip columns; a real contrast also refuses unless "
                            "v24 and v25 match their pins"},
        "question": "on evaluation episodes no earlier run has seen, does the γ 0.5 gates gradient gain more consumer "
                    "units than KL-matched random steps of F40's gates?",
        "references": {
            "exp0134": {"run": "EXP-0134 artifacts/run (task 3.1, commit d5a72de)",
                        "files_sha256": dict(EXP0134_SHA256), "directions": [CONTRAST_GRADIENT, REF_RANDOM]},
            "exp0135": {"run": "EXP-0135 artifacts/run (task 4.2, commit 476712b)",
                        "files_sha256": dict(EXP0135_SHA256), "directions": list(CHECK_DIRECTIONS)},
            "equal_config_keys": list(CONTRAST_REF_KEYS),
            "rule": "the run reads plan.json, steps.json and directions.npz of both (SHA-256 above); the size rule "
                    "reads eval_rows.jsonl; no reference row enters the reading"},
        "config": asdict(ccfg), "config_sha256": config_hash(ccfg),
        "world_episodes": {
            "stage": CONTRAST_STAGE, "dry_run_stage": contrast_stage(True), "order_tag": CONTRAST_TAG,
            "sample_seed": ccfg.sample_seed,
            "rule": "round_robin(train worlds, stage, 192, sample_seed, order_tag): worlds sorted by "
                    "sha256(f'{sample_seed}|contrast|{world}'), episode j of every world before j + 1 (3 per world)",
            "earlier_stages": contrast_earlier_stages(False), "earlier_depth": EARLIER_DEPTH,
            "collision_rule": "refused: a duplicate, any episode among the first earlier_depth of an earlier stage "
                              "on that world (this change's gradient, evaluation, timing and dry-run stages included), "
                              "any world-episode of v24's frozen gradient, evaluation or timing list, a world outside "
                              "the train split or without a recorded bar",
            "list": fz["eval"]},
        "directions": {"names": list(CONTRAST_DIRECTIONS), "source": dict(CONTRAST_SOURCE),
                       "rule": "byte copies of the references' unit directions (gates); no re-estimation; the "
                               "random ones must equal random_direction(n, 'gates', k), k = 0..4, within "
                               "random_atol (a sanity check: a re-draw's float64 renormalisation can differ in the "
                               "last bit across hosts; the run plays the references' bytes)",
                       "random_atol": RANDOM_ATOL},
        "steps": {"steps": [list(s) for s in P_STEPS],
                  "rule": "the references' calibrated ε of each arm (steps.json), no re-calibration; every arm on one "
                          "gates calibration digest (EXP-0134's set); the stepped parameters therefore equal those "
                          "EXP-0134 / EXP-0135 played, bit for bit (params_digest)",
                  "frozen": fz["steps"]},
        "evaluation": {
            "arms": "base; per direction (g0.5, random, random1..random4) the + 0.1 and + 0.3 arms (12); zero:gates "
                    "(g0.5 at ε = 0) on the first zero_episodes (8)",
            "draw_key": "DrawKey(world, episode, eval_replicate) in every arm, as v24",
            "deployed": "m6_onpolicy.deployed_policies(stepped model, orderer)",
            "flips": "on every gates row (stepped and zero): per gate type (restore, upgrade, expand) the differing "
                     "gate bits that turn an investment on and off (v25's columns); descriptive",
            "zero_signature": list(ZERO_SIGNATURE)},
        "validity": [
            "the zero-step arm equals the base on the full ZERO_SIGNATURE (no differing gate bit, no differing turn "
            "decision), else invalid, exit 2",
            "every planned row present once; flip counts sum to the differing bits",
            "a real contrast refuses: v24, v25 or v26 not matching its pin or the code; a reference file not "
            "EXP-0134's / EXP-0135's; the rebuilt list or the references' steps not v26's frozen ones; an input or "
            "checkpoint hash not v24's; a world-episode colliding as above; a source commit that is not 40-hex; a "
            "sizes.json the rule does not reproduce or not on v26's costs; dry-run filters",
            "no model is saved"],
        "readings": {
            "format": CONTRAST_READING_FORMAT, "thresholds": contrast_thresholds(),
            "P": "v24's P per direction: mean over episodes of the average Δ units over its played + arms, Δ against "
                 "the contrast's own base row; SE ddof 1 over episodes",
            "R5": "per episode the mean P_e over the defined random directions k = 0..4",
            "D": "D_e = P_e(g0.5) − R5_e on the episodes both hold; SE over episodes",
            "contrast": {
                "gradient_beats_random": "D > 0 and D >= beats_se x SE, and P(g0.5) > P of each defined random "
                                         "direction (rank clause), and at g0.5's + arms deaths <= the base's and the "
                                         "run-down share <= the base's",
                "gradient_below_random": "D < 0 and D <= −below_se x SE",
                "gradient_equals_random": "otherwise; the failed clauses are named (D, rank, side effect)"},
            "edge_rules": [
                "a void + arm drops out of its direction's P; both void -> P undefined (none is void in the "
                "references)",
                "an undefined random direction is left out of R5 and of the rank clause; D undefined (no g0.5 or no "
                "random + arm, < 2 episodes) -> gradient_equals_random",
                "below is checked first; bounds inclusive (>= / <=); D > 0, D < 0 and the rank are strict",
                "deaths and run-down are counted as episodes over the episodes the arm shares with the base, on "
                "g0.5's + arms; starvation is reported, not a clause",
                "an invalid run gives no reading; a dry run is marked not a reading"],
            "reported": ["P(g0.5) and each random direction's P against the base, with the world-clustered SE",
                         "R5 and the SD of the random P across the 5 directions",
                         "D, R5 and P(g0.5) without the 1 and 2 episodes of largest |value|",
                         "D and R5 on the training reward",
                         "per arm Δ units, Δ reward, deaths, run-down, starvation, gate and turn differ shares",
                         "per direction the deployed ON / OFF flip shares"],
            "leads": dict(CONTRAST_LEADS)},
        "size_rule": {
            "costs": "per item the larger of EXP-0134's and EXP-0135's measured mean row seconds (eval_rows.jsonl, "
                     "SHA-256 above): a base episode, a gates stepped episode; the zero step as a stepped episode; no "
                     "new timing seed",
            "frozen_costs": fz["costs"],
            "estimate": "CPU-s = n (base + 12 stepped) + zero_episodes x stepped; wall = max(CPU-s / pod_workers, the "
                        "longest episode task); billed = (wall + setup_seconds) x pod_workers / 3600",
            "billed_so_far_vcpu_h": CONTRAST_BILLED_SO_FAR, "tranche_vcpu_h": ccfg.tranche_vcpu_h,
            "limit": "(tranche_vcpu_h − billed so far) / stop_factor",
            "stop": "min(stop_factor x estimate, tranche_vcpu_h − billed so far)",
            "cuts": "none: an estimate above the limit means the contrast does not run (exit 3), and it goes to the "
                    "supervisor",
            "at_registration": {"estimate_vcpu_h": est["estimate"]["billed_vcpu_h"], "limit_vcpu_h": est["limit_vcpu_h"],
                                "stop_vcpu_h": est["stop_vcpu_h"], "run": est["run"]}},
        "decisions_2026_11_27": DECISIONS_V26,
    }


def prereg_v26_problems(path: Path | None = None, pinned: str | None = None) -> list[str]:
    """A real contrast needs the pinned v26, equal to the document the code writes on v26's own frozen values."""
    from ..eval.provenance import sha256_file

    path = PREREG_V26_PATH if path is None else Path(path)
    pinned = PREREG_V26_SHA256 if pinned is None else pinned
    if pinned is None:
        return ["no pinned m6_prereg_v26.json (task 5.1)"]
    if not path.exists() or sha256_file(str(path)) != pinned:
        return [f"{path.name} does not match its pinned SHA-256"]
    doc = json.loads(path.read_text())
    if doc.get("format") != PREREG_V26_FORMAT:
        return [f"{path.name} is not a {PREREG_V26_FORMAT} document"]
    try:
        code = json.loads(json.dumps(registered_prereg_v26(v26_frozen(doc))))
    except (KeyError, TypeError, ValueError) as e:
        return [f"{path.name} cannot be rebuilt ({e!r})"]
    diff = sorted(k for k in set(doc) | set(code) if doc.get(k) != code.get(k))
    return [f"the v26 pre-registration differs from the code in {diff}"] if diff else []


def v26_frozen(doc: Mapping[str, Any]) -> dict[str, Any]:
    """The frozen values a v26 document holds (list, steps, costs)."""
    return {"eval": doc["world_episodes"]["list"], "steps": doc["steps"]["frozen"],
            "costs": doc["size_rule"]["frozen_costs"]}


def freeze_v26(inp: Inputs, exp0134: str | Path, exp0135: str | Path, path: Path | None = None) -> str:
    """Write v26 from the code, the registered inputs and the pinned references (refused on any reference, input
    or list problem, or v24 / v25 off their pins); returns its SHA-256, to pin in PREREG_V26_SHA256."""
    from ..eval.provenance import sha256_file

    refs = {"exp0134": load_contrast_ref(exp0134, "exp0134", rows=True),
            "exp0135": load_contrast_ref(exp0135, "exp0135", rows=True)}
    ccfg = contrast_config()
    p = contrast_ref_problems(refs, ccfg, dry_run=False) + input_problems(inp)
    if PREREG_V24_SHA256 is None or prereg_problems():
        p.append("v24 does not match its pin")
    if PREREG_V25_SHA256 is None or prereg_v25_problems():
        p.append("v25 does not match its pin")
    frozen = registered_frozen_v26(inp, refs) if not p else None
    if frozen is not None:
        p += contrast_list_problems(inp, frozen["eval"], dry_run=False)
    if p:
        raise Refused("cannot freeze v26: " + "; ".join(p))
    path = PREREG_V26_PATH if path is None else Path(path)
    path.write_text(json.dumps(registered_prereg_v26(frozen), indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return sha256_file(str(path))


def contrast_real_problems(inp: Inputs, refs: Mapping[str, ContrastRef], ccfg: CHConfig,
                           ev: Sequence[Sequence[Any]], source_commit: str) -> list[str]:
    """D13 / D9 for a real contrast: the three pins (and the code equal to them), the inputs, a 40-hex source
    commit, the references, the rebuilt list and the references' steps equal to v26's frozen ones, the list's
    collision checks."""
    p = prereg_problems() + prereg_v25_problems() + prereg_v26_problems() + input_problems(inp)
    if not (len(source_commit) == 40 and all(ch in "0123456789abcdef" for ch in source_commit)):
        p.append("--source-commit is not a 40-hex commit")
    p += contrast_ref_problems(refs, ccfg, dry_run=False)
    if PREREG_V26_PATH.exists() and not prereg_v26_problems():
        fz = v26_frozen(json.loads(PREREG_V26_PATH.read_text()))
        if [[str(w), int(e)] for w, e in ev] != fz["eval"]:
            p.append("the contrast list differs from v26's frozen list")
        if not p and frozen_steps(contrast_steps(refs, ccfg)) != fz["steps"]:
            p.append("the references' steps differ from v26's frozen steps")
    return p + contrast_list_problems(inp, ev, dry_run=False)


def contrast_registered_config(dry_run: bool) -> CHConfig:
    """The pinned v26's config for a real contrast (v24 and v25 pinned too); `contrast_config()` for a dry run."""
    if not dry_run:
        p = prereg_problems() + prereg_v25_problems() + prereg_v26_problems()
        if p:
            _refuse("not a valid real contrast (" + "; ".join(p) + "); pass --dry-run")
        return CHConfig.from_dict(json.loads(PREREG_V26_PATH.read_text())["config"])
    return contrast_config()


def _apply_contrast_filters(ccfg: CHConfig, a: argparse.Namespace, refs: Mapping[str, ContrastRef]) -> CHConfig:
    """Dry run: the filters, the references' horizon and draw replicate (which must agree), and only the arms the
    references hold (a tiny dry reference holds a few): the directions with a direction vector and an arm, then the
    steps every one of them holds."""
    c = CHConfig.from_dict(asdict(ccfg))
    for k in ("eval_episodes", "zero_episodes"):
        if getattr(a, k) is not None:
            setattr(c, k, int(getattr(a, k)))
    c.eval_floor = min(c.eval_floor, c.eval_episodes)
    if a.directions is not None:
        bad = sorted(set(a.directions.split(",")) - set(CONTRAST_DIRECTIONS))
        if bad:
            _refuse(f"unknown contrast directions {bad} (the contrast plays {list(CONTRAST_DIRECTIONS)})")
        c.directions = [d for d in CONTRAST_DIRECTIONS if d in a.directions.split(",")]
    if a.steps is not None:
        c.steps = [[-1 if s.strip().startswith("-") else 1, abs(float(s))] for s in a.steps.split(",")]
        if any(s < 0 for s, _t in c.steps):
            _refuse("the contrast plays + steps only")
    for k in CONTRAST_REF_KEYS:
        vals = {json.dumps((r.plan.get("config") or {}).get(k)) for r in refs.values()}
        if len(vals) != 1:
            _refuse(f"the references disagree on {k}")
        setattr(c, k, (refs["exp0134"].plan.get("config") or {}).get(k))

    def holds(dn: str, s: Sequence[Any]) -> bool:
        return arm_id(CHECK_ROLE, dn, int(s[0]), float(s[1])) in refs[CONTRAST_SOURCE[dn]].steps

    c.directions = [d for d in c.directions if d in (refs[CONTRAST_SOURCE[d]].directions.get(CHECK_ROLE) or {})
                    and any(holds(d, s) for s in c.steps)]
    c.steps = [s for s in c.steps if all(holds(d, s) for d in c.directions)]
    if not c.directions or not c.steps:
        _refuse("the references hold no arm of the selected directions and steps")
    c.zero_direction = c.directions[0]
    return c


def contrast_main(a: argparse.Namespace) -> int:
    """--mode fresh-contrast-freeze / fresh-contrast-size / fresh-contrast-preflight / fresh-contrast (design.md
    D13)."""
    from ..eval.provenance import sha256_file

    out = Path(a.out_dir) if a.out_dir else None
    bad = [k for k in DRY_FILTERS if getattr(a, k) is not None and k not in CONTRAST_DRY_FILTERS]
    if bad:
        _refuse(f"{', '.join('--' + k.replace('_', '-') for k in bad)}: not a contrast filter (the contrast takes "
                "its horizon and draw replicate from the references)")
    if a.mode == "fresh-contrast-size":
        if a.billed_vcpu_h is None or out is None or not (a.exp0134_run and a.exp0135_run):
            _refuse("--exp0134-run, --exp0135-run, --billed-vcpu-h and --out-dir are required")
        refs = {"exp0134": load_contrast_ref(a.exp0134_run, "exp0134", rows=True),
                "exp0135": load_contrast_ref(a.exp0135_run, "exp0135", rows=True)}
        ccfg = contrast_registered_config(a.dry_run)
        if a.dry_run:
            ccfg = _apply_contrast_filters(ccfg, a, refs)
        p = contrast_ref_problems(refs, ccfg, a.dry_run)
        if p:
            _refuse("not valid references (" + "; ".join(p) + ")")
        costs = contrast_costs(refs)
        if not a.dry_run:
            fz = v26_frozen(json.loads(PREREG_V26_PATH.read_text()))
            if json.loads(json.dumps(costs)) != fz["costs"]:
                _refuse("the references' measured costs differ from v26's frozen costs")
        doc = contrast_size(costs, ccfg, a.billed_vcpu_h)
        doc.update({"prereg_v26_sha256": PREREG_V26_SHA256, "prereg_v25_sha256": PREREG_V25_SHA256,
                    "prereg_v24_sha256": PREREG_V24_SHA256, "dry_run": a.dry_run,
                    "costs_sha256": {n: r.sha256.get(COST_FILE) for n, r in refs.items()}})
        out.mkdir(parents=True, exist_ok=True)
        (out / "sizes.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
        print(f"[credit_horizon] contrast sizes run={doc['run']} estimate {doc['estimate']['billed_vcpu_h']:.2f} "
              f"vCPU-h, limit {doc['limit_vcpu_h']:.2f}, stop {doc['stop_vcpu_h']:.2f}"
              + (f"; {doc['reason']}" if doc["reason"] else ""), flush=True)
        return 0 if doc["run"] else 3
    inp = load_inputs(a.training_dir, a.atlas, a.exp0110, a.turn_models, a.start_models)
    if a.mode == "fresh-contrast-preflight":
        if not a.out:
            _refuse("--out (notes/preflight-5.md) is required")
        doc = contrast_preflight(inp, contrast_config())
        Path(a.out).write_text(contrast_preflight_md(doc))
        print(f"[credit_horizon] contrast preflight: {doc['usable']} usable fresh world-episodes, problems "
              f"{doc['problems']}", flush=True)
        return 0 if not doc["problems"] and doc["usable"] >= doc["need"] else 2
    if not (a.exp0134_run and a.exp0135_run):
        _refuse("--exp0134-run and --exp0135-run (the references' run directories) are required")
    if a.mode == "fresh-contrast-freeze":
        try:
            print(freeze_v26(inp, a.exp0134_run, a.exp0135_run))
        except Refused as e:
            _refuse(str(e))
        return 0
    if out is None:
        _refuse("--out-dir is required")
    refs = {"exp0134": load_contrast_ref(a.exp0134_run, "exp0134"),
            "exp0135": load_contrast_ref(a.exp0135_run, "exp0135")}
    ccfg = contrast_registered_config(a.dry_run)
    if a.dry_run:
        ccfg = _apply_contrast_filters(ccfg, a, refs)
    else:
        sizes = json.loads(Path(a.sizes).read_text()) if a.sizes else None
        if sizes is None:
            _refuse("--sizes (sizes.json from --mode fresh-contrast-size) is required")
        fz = v26_frozen(json.loads(PREREG_V26_PATH.read_text()))
        p = contrast_sizes_problems(sizes, ccfg, fz["costs"])
        if p:
            _refuse("not a valid sizes.json (" + "; ".join(p) + ")")
        ccfg = CHConfig.from_dict(sizes["config"])
    ev = contrast_list(inp.train_worlds, ccfg, a.dry_run)
    p = (contrast_ref_problems(refs, ccfg, True) + contrast_list_problems(inp, ev, True) if a.dry_run
         else contrast_real_problems(inp, refs, ccfg, ev, a.source_commit))
    if p:
        _refuse("not a valid contrast (" + "; ".join(p) + ")")
    spec = {"format": CONTRAST_FORMAT, "change": TAG, "mode": a.mode, "dry_run": a.dry_run,
            "prereg_v24_sha256": PREREG_V24_SHA256, "prereg_v25_sha256": PREREG_V25_SHA256,
            "prereg_v26_sha256": PREREG_V26_SHA256, "config": asdict(ccfg), "config_sha256": config_hash(ccfg),
            "source_commit": a.source_commit or None, "stage": contrast_stage(a.dry_run),
            "references": {"exp0134": str(a.exp0134_run), "exp0135": str(a.exp0135_run)},
            "reference_sha256": {n: r.sha256 for n, r in refs.items()},
            "sizes": a.sizes, "sizes_sha256": sha256_file(a.sizes) if a.sizes else None,
            "inputs": {"turn_models_sha256": sha256_file(inp.turn_models),
                       "start_models_sha256": sha256_file(inp.start_models),
                       "calibration_sha256": sha256_file(inp.calibration_path),
                       "training_worlds_hash": inp.ts.training.get("content_hash"), "atlas_hash": inp.atlas_hash}}
    try:
        run_contrast(inp, ccfg, refs, ev, out, a.workers, a.dry_run)
    except Refused as e:
        _refuse(str(e))
    return finalize_contrast(out, spec)


# --- CLI ---


DRY_FILTERS = ("horizon", "grad_episodes", "siblings", "eval_episodes", "zero_episodes", "tempered_episodes",
               "roles", "directions", "steps", "kl_decisions", "calibration_seeds")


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
    for k in ("horizon", "grad_episodes", "siblings", "eval_episodes", "zero_episodes", "tempered_episodes",
              "kl_decisions", "calibration_seeds"):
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
    if c.siblings < 2:
        _refuse("--siblings must be >= 2 (E3 leaves one out)")
    return c


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=("run", "timing", "size", "preflight", "recompute", "freeze", "random-check",
                                       "random-check-size", "random-check-freeze", "fresh-contrast",
                                       "fresh-contrast-size", "fresh-contrast-freeze", "fresh-contrast-preflight"),
                    required=True)
    for x in ("--training-dir", "--atlas", "--exp0110", "--turn-models", "--start-models", "--out-dir", "--sizes",
              "--timing", "--out", "--reference", "--exp0134-run", "--exp0135-run"):
        ap.add_argument(x)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--billed-vcpu-h", type=float, default=None)
    ap.add_argument("--dry-run", action="store_true")
    for x in ("--horizon", "--grad-episodes", "--siblings", "--eval-episodes", "--zero-episodes",
              "--tempered-episodes", "--kl-decisions", "--calibration-seeds"):
        ap.add_argument(x, type=int, default=None, help="dry run only")
    for x in ("--roles", "--directions", "--steps"):
        ap.add_argument(x, default=None, help="dry run only (comma lists; steps like +0.3,-0.3)")
    a = ap.parse_args(argv)
    out = Path(a.out_dir) if a.out_dir else None
    if a.mode == "recompute":
        if out is None:
            _refuse("--out-dir (the pulled run directory) is required")
        return recompute(out)
    filters = [k for k in DRY_FILTERS if getattr(a, k) is not None]
    if filters and not a.dry_run:
        _refuse(f"{', '.join('--' + k.replace('_', '-') for k in filters)} are dry-run filters; pass --dry-run")
    if a.mode.startswith("random-check"):
        return check_main(a)
    if a.mode.startswith("fresh-contrast"):
        return contrast_main(a)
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
    if a.mode == "freeze":
        try:
            print(freeze(inp))
        except Refused as e:
            _refuse(str(e))
        return 0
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

    scale = None
    if a.mode == "timing":
        picks, scale = timing_list(inp.ts.costs, inp.train_worlds, a.dry_run)
        lists = {"timing": picks}
    else:
        lists = fresh_lists(inp.train_worlds, cfg, a.dry_run)
    p = (list_problems(inp, lists, True) if a.dry_run
         else real_run_problems(prereg=prereg_problems(), inp=inp, source_commit=a.source_commit, lists=lists,
                                timing_scale=scale))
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
