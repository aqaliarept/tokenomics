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
the routing softmax of `m6_power.mean_kl`. Later tasks add the evaluation and job layer (1.3), the readings (1.4)
and the pre-registration (1.5).
"""

from __future__ import annotations

import copy
import hashlib
import math
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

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
