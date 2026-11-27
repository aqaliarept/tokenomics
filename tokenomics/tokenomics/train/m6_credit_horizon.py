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
weights differ. Later tasks add the directions and matched steps (1.2), the evaluation and job layer (1.3), the
readings (1.4) and the pre-registration (1.5).
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import m6_gnn as g
from . import m6_mappo as mp
from . import m6_onpolicy as op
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

LogpFn = Callable[[Mapping[str, Any]], torch.Tensor]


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
