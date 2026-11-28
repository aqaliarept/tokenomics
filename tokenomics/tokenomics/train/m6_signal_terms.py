"""The signal-by-term diagnostic (add-signal-by-term; design.md D1 to D8, sizing.md). Task 1.2: the two rollout sets
and the job layer. Task 1.3: the offline readings (D3 to D6) and `--mode recompute`. The pre-registration v28 (task
1.4) plugs in at the hooks named below.

Readings (task 1.3; edge rules in the change's notes/1.3.md): per head family (gates from set G, input buying from set
R), term (units, run-down, starving, Φ), credit rule (team, own, k1 deciding; k1i reported) and discount (0.5, 0.8,
0.95, 0.99), the per-seed E3 estimates with a per-agent reward stream (`m6_stage0.advantages`' E3 generalised;
equal to `m6_power.per_seed_estimates` under team credit and Φ), EXP-0134's split-half reading against
`m6_power.detection`'s null (95th; reading 1: 99th), seeds needed (`m6_power.n80`, debiased mean norm), the
bootstrap intervals, each term's share of Φ's gradient, `units_signal` / `terms_relation` / `local_credit` with the
failed conditions named, reading.json and a RESULT.md skeleton. `--mode recompute --out-dir D` rebuilds reading.json
from the rows, plan.json and score files: MATCH 0, MISMATCH or invalid 2.

Two rollout sets, one head family exploring in each (D1), on the SAME fresh world-episodes x G = 4 siblings at 12
producers (train-split worlds of EXP-0058 `bar`, EXP-0110's Φ at full λ, as EXP-0134):
- **set G:** EXP-0130 / EXP-0134's exploration exactly: F40 + v15 with only its trunk and investment gates trainable
  (`m6_credit_horizon.load_models`), `m6_onpolicy.OnPolicy.producing` with the gates Bernoulli(σ(logit / T)) at v9's
  temperatures, replenish greedy (σ_r = 0) and the fund / accept turns greedy (`explore_turns=False`);
- **set R:** input buying explores, frac = σ(z + σ_r ε), σ_r = EXP-0127's offline calibration (`m6_onpolicy.calibrate`,
  mean |Δ bought fraction| 0.02 on EXP-0105's recorded start decisions; `EXP0127_REPLENISH_SIGMA`), the gates greedy
  (logit > 0, as `m6_onpolicy.greedy_producing_policy`) and the turns greedy; only the replenish head
  (`rep.replenish.*`) is trainable, so the projected score is input buying's alone.

Per decision (D2): cycle, agent and the 256-direction projected score of the exploring family
(`OnPolicy(score=True)`; the orderer is not scored: its keyed draw consumes no generator draw, so the played episode
is unchanged). Per sibling and cycle: Φ's four raw terms (`env.potential.PotentialTracker.terms`) and per producer its
run-down term and completed consumer units (task 1.1's fields). Per world: both neighbour sets (`k1` recipe, deciding;
`k1i` recipe + investment, reported; `env.potential.neighbour_sets`). Every producer decision is also compared with the
deployed action (`m6_onpolicy.greedy_producing_policy` on the same state): in set R no gate bit may differ, in set G no
decoded input purchase; a difference makes the run invalid.

Lists (D1, D8): `STAGE` salts the read list (both sets play it), `TIMING_STAGE` the timing seed's episode on the world
the read list ranks next after its last entry. Both are checked against each other, every earlier stage's first
`m6_credit_horizon.EARLIER_DEPTH` episodes per world and the reserved seeds (`order_es_worlds.reserved_seeds`, which
holds EXP-0137's set as `m6_indep`). One task = one (set, world-episode, sibling): a segment JSON row plus a score npz
under `local/`; a rerun on the same `--out-dir` plays only the missing tasks. `--mode timing` plays the timing seed's 4
siblings in each set; `--mode size` applies sizing.md's rule (96 -> 72 -> 48, floor 48); `--mode run` plays the sets.
`invalid` (exit 2): a missing or doubled row, a cycle whose per-producer terms do not sum to the team terms (D8;
run-down by `env.potential.fold_sum`), a deployed-action difference, or a non-exploring family with a score.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from statistics import fmean
from typing import Any, NoReturn

import numpy as np
import torch

from . import m6_credit_horizon as ch
from . import m6_gnn as g
from . import m6_onpolicy as op
from . import m6_power as pw
from . import m6_stage0 as s0
from . import m6_stage0b as sb

TAG = "add-signal-by-term"
STAGE = "m6-signal-terms"  # episode-seed salt of the read list: sets G and R play the same world-episodes (D1)
TIMING_STAGE = "m6-signal-terms-timing"  # of the timing seed (task 2.1)
DRY_SUFFIX = "-dry"  # a dry run plays its own salts: the registered stages stay unplayed until the real run
LIST_TAG = "read"  # `m6_credit_horizon.round_robin`'s world-order tag
SETS: tuple[str, ...] = ("G", "R")
EXPLORING: dict[str, str] = {"G": "gates", "R": "replenish"}  # the family each set scores (`m6_onpolicy.FAMILIES`)
SIBLINGS = s0.G_SIBLINGS
REPLICATE_BASE = s0.STAGE0_REPLICATE_BASE  # sibling i plays DrawKey replicate 100 + i, as EXP-0130 / EXP-0134
RNG_TAG = 28  # this change's exploration streams: [PROJ_SEED, 28, set index, world digest, episode, sibling]
SCORE_FORMAT = "m6-signal-terms-scores-v1"
ROW_FORMAT = "m6-signal-terms-row-v2"  # v2 (task 1.3): + `weights`, the Φ weights the terms are read with
TERMS: tuple[str, ...] = ("units", "rundown", "starving", "death")  # `PotentialTerms`' raw fields

# EXP-0127's replenish calibration (m6_stage0c.run -> m6_onpolicy.calibrate on EXP-0105's monitor samples, 1,350
# replenish rows of the same F40 + v15 start, achieved mean |Δfrac| 0.0200000000001); its calibration.json SHA-256
EXP0127_REPLENISH_SIGMA = 0.42329326889848934
EXP0127_TARGET_DFRAC = 0.02
EXP0127_CALIBRATION_SHA256 = "a6411a35dceeb4c611595e83a0d9fd30f9761166689f2c3e09c08320e57a83bf"

# task 1.4: the pre-registration v28 (the freeze writes it; its SHA-256 is pinned here)
PREREG_V28_PATH = Path(__file__).resolve().parent / "registry" / "m6_prereg_v28.json"
PREREG_V28_SHA256: str | None = None

INVALID_EXIT = 2
NOT_RUN_EXIT = 3


class Refused(ValueError):
    """A run the layer must not start (D8)."""


def _refuse(msg: str) -> NoReturn:
    print(f"[signal_terms] refused: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(INVALID_EXIT)


# --- the registered sizes (sizing.md; v28 freezes them, sizes.json cuts them) ---


@dataclass
class STConfig:
    """Every number the run's shape or size depends on. Defaults = design.md D1, sizing.md."""

    world_episodes: int = 96  # per set; both sets play the same list
    siblings: int = SIBLINGS
    sets: list[str] = field(default_factory=lambda: list(SETS))
    horizon: int = 100
    replenish_sigma: float = EXP0127_REPLENISH_SIGMA
    sample_seed: int = 2026112801  # the order of the worlds in the read list
    # sizing.md's rule
    tranche_vcpu_h: float = 8.0
    stop_factor: float = 1.5
    size_steps: list[int] = field(default_factory=lambda: [96, 72, 48])  # cut both sets together; the last = floor
    pod_workers: int = 16
    setup_seconds: float = 180.0  # sizing.md: ~10 min + setup = 3.3 vCPU-h on 16 workers
    readings_cpu_seconds: float = 600.0  # sizing.md: offline readings at 96 world-episodes (scaled by size)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "STConfig":
        extra = sorted(set(d) - set(cls.__dataclass_fields__))
        if extra:
            raise ValueError(f"unknown config keys {extra}")
        return cls(**{k: copy.deepcopy(v) for k, v in d.items()})


def config_hash(cfg: STConfig) -> str:
    return hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()


def explore_temps(set_name: str, sigma: float = EXP0127_REPLENISH_SIGMA) -> op.Temps:
    """Set G: EXP-0130's temperatures (`m6_credit_horizon.EXPLORE_TEMPS`); set R: σ_r on input buying, turns greedy
    (the gates' temperatures are never read: set R plays them greedily)."""
    if set_name == "G":
        return ch.EXPLORE_TEMPS
    if set_name == "R":
        return op.Temps(replenish_sigma=float(sigma), explore_turns=False)
    raise ValueError(f"unknown set {set_name!r}")


# --- models ---


def replenish_only(model: op.F40Model) -> op.F40Model:
    """Only `rep.replenish.*` trainable: input buying's own parameters (the gates, trunk and turn heads frozen), so
    `OnPolicy`'s score holds input buying's part alone."""
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.rep.replenish.parameters():
        p.requires_grad_(True)
    return model


def load_set_models(turn_models: str, start_models: str, set_name: str) -> tuple[op.F40Model, g.OrdererGNN]:
    if set_name == "G":
        return ch.load_models(turn_models, start_models)  # EXP-0130's gates-only composite
    model, om = op.load_start(turn_models, start_models)
    return replenish_only(model), om


_MODELS: dict[tuple[str, str, str], tuple[op.F40Model, g.OrdererGNN, Any]] = {}


def _models(job: Mapping[str, Any], set_name: str) -> tuple[op.F40Model, g.OrdererGNN, Any]:
    """(the set's model, the orderer, the deployed producing policy of an untouched start) per process."""
    key = (str(job["turn_models"]), str(job["replenish_models"]), set_name)
    if key not in _MODELS:
        model, om = load_set_models(key[0], key[1], set_name)
        dep, _ = op.load_start(key[0], key[1])
        _MODELS[key] = (model, om, op.greedy_producing_policy(dep))
    return _MODELS[key]


# --- the exploring policy ---


class SignalPolicy(op.OnPolicy):
    """`OnPolicy(score=True)` for one set. Set G plays `OnPolicy.producing` unchanged (EXP-0130's gates); set R plays
    the gates greedily and input buying with Gaussian noise on its logit. Both compare every producer action with
    the deployed one (`deployed`, an independent `greedy_producing_policy` on the same state): `check` counts gate
    bits (raw action sign) that differ (must be 0 in set R) and decisions whose decoded input purchase
    (`decode_producing(...).replenishments`) differs (must be 0 in set G). `OnPolicy` maps σ in float64, the deployed
    policy in torch float32, so the raw input entries of set G may differ by one float32 ulp (`input_raw_max_abs`,
    reported); the purchase the env makes is what is compared."""

    def __init__(self, model: op.F40Model, om: g.OrdererGNN, rng: np.random.Generator, set_name: str,
                 temps: op.Temps, deployed: Callable[[Any, str], np.ndarray]) -> None:
        super().__init__(model, model, om, rng, temps, score=True)
        self._explore.score = False  # the orderer is not scored (D2); its keyed draw is unchanged
        self.set, self.deployed = set_name, deployed
        self.check = {"decisions": 0, "gate_differs": 0, "input_differs": 0, "input_raw_max_abs": 0.0}
        self.dfrac = [0.0, 0]  # set R: Σ |σ(y) − σ(z)| over replenish rows, rows (`m6_onpolicy.calibrate`'s frac)
        self._z = np.zeros(0)

    def producing(self, env: Any, agent: str) -> np.ndarray:
        dep = self.deployed(env, agent)
        act = super().producing(env, agent) if self.set == "G" else self._producing_r(env, agent)
        if self.set == "R" and self._z.size:
            y = self.decisions[-1]["y"].astype(np.float64)
            self.dfrac[0] += float(np.abs(op._sigmoid(y) - op._sigmoid(self._z)).sum())
            self.dfrac[1] += int(self._z.size)
        from ..env.decode import decode_producing

        sp = env.spec_
        ni = sp.num_inputs
        view = env.system.producing_agents[env._role[agent][1]].view()
        raw = np.abs(act[:ni].astype(np.float64) - dep[:ni].astype(np.float64))
        self.check["decisions"] += 1
        self.check["gate_differs"] += int(((act[ni:ni + 3] > 0) != (dep[ni:ni + 3] > 0)).sum())
        self.check["input_differs"] += int(decode_producing(sp, act, view).replenishments
                                           != decode_producing(sp, dep, view).replenishments)
        self.check["input_raw_max_abs"] = max(self.check["input_raw_max_abs"], float(raw.max(initial=0.0)))
        return act

    def _producing_r(self, env: Any, agent: str) -> np.ndarray:
        """`OnPolicy.producing` with greedy gates (no generator draw for them) and noise on input buying only."""
        pid = env._role[agent][1]
        f = g.producer_features(env.system.producer_entity_view(pid), g.producer_context(env, pid), self.pm.features)
        with torch.no_grad():
            gates, z = self.pm.heads(f)
        self._z = z.numpy().astype(np.float64)
        bits = (gates.numpy() > 0).astype(np.float32)
        self.counts["gate_flips"][1] += 3
        for k in sb.GATES:
            self.counts[f"flip_{k}"][1] += 1
        zn = z.numpy()
        y = zn + self.temps.replenish_sigma * self.rng.standard_normal(zn.shape) if zn.size else zn
        self._record(env, {"kind": "prod", "f": f, "bits": bits, "y": y.astype(np.float32), "pid": pid})
        sp = env.spec_
        act = np.zeros(sp.producing_action_dim, dtype=np.float32)
        for gp, v in zip(f["inputs"], y):
            if gp in sp.input_index:
                act[sp.input_index[gp]] = float(op._sigmoid(v)) * op.B
        act[sp.num_inputs:sp.num_inputs + 3] = np.where(bits > 0, op.B, -op.B)
        return act


def sibling_rng(set_name: str, world: str, episode: int, sibling: int) -> np.random.Generator:
    return np.random.default_rng([s0.PROJ_SEED, RNG_TAG, SETS.index(set_name), ch._int_digest(world),
                                  int(episode) % (1 << 31), int(sibling)])


# --- one task: one (set, world-episode, sibling) ---


def score_path(out: Path, set_name: str, world: str, episode: int, sibling: int) -> Path:
    return out / "local" / "scores" / set_name / f"{ch._safe(f'{world}|{int(episode)}')}__s{int(sibling)}.npz"


def row_path(out: Path, set_name: str, world: str, episode: int, sibling: int) -> Path:
    return out / "segments" / set_name / f"{ch._safe(f'{world}|{int(episode)}')}__s{int(sibling)}.json"


def _sha256(path: Path) -> str:
    from ..eval.provenance import sha256_file

    return sha256_file(str(path))


def play_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """Play one sibling of one set, write its score npz and its row (atomically, the row last), return the row."""
    from ..eval.runner import run_episode

    torch.set_num_threads(1)
    job, set_name, sib = task["job"], str(task["set"]), int(task["sibling"])
    out = Path(task["out"])
    model, om, deployed = _models(job, set_name)
    temps = explore_temps(set_name, float(task["sigma"]))
    jj = {**job, "replicate": REPLICATE_BASE + sib}
    env, tr = ch._env_tracker(jj)
    pol = SignalPolicy(model, om, sibling_rng(set_name, str(job["world"]), int(job["episode"]), sib), set_name,
                       temps, deployed)
    t0 = time.perf_counter()
    run_episode(env, pol.producing, pol.ordering, seed=jj["episode"], action_seed=None,
                fund_policy=pol.fund, accept_policy=pol.accept)
    secs = time.perf_counter() - t0
    kinds = {d["kind"] for d in pol.decisions}
    if kinds - {"prod"}:
        raise RuntimeError(f"the turns explored ({sorted(kinds)}): not the registered sets")
    rec = pol.rec["producer"]
    spath = score_path(out, set_name, str(job["world"]), int(job["episode"]), sib)
    spath.parent.mkdir(parents=True, exist_ok=True)
    tmp = spath.with_name(spath.stem + ".tmp.npz")
    np.savez(tmp, format=np.asarray(SCORE_FORMAT), cycle=np.asarray(rec["cycle"], np.int32),
             agent=np.asarray(rec["agent"], dtype=str),
             score=np.stack(rec["score"]) if rec["score"] else np.zeros((0, s0.PROJ_K), np.float32))
    os.replace(tmp, spath)
    producers = list(tr.producer_rundown[0]) if tr.producer_rundown else []
    if any(list(d) != producers for d in [*tr.producer_rundown, *tr.producer_units]):
        raise RuntimeError("the per-producer terms changed producer order within an episode")
    fam = np.asarray(rec["family_sq"], np.float64).reshape(-1, len(op.FAMILIES)).sum(0)
    row = {"format": ROW_FORMAT, "set": set_name, "exploring": EXPLORING[set_name], "world": str(job["world"]),
           "episode": int(job["episode"]), "sibling": sib, "replicate": int(jj["replicate"]),
           "unit_scale": float(job["unit_scale"]), "unit_scale_from_bar": bool(job["unit_scale_from_bar"]),
           "weights": {k: float(v) for k, v in job["weights"].items()},
           "horizon": int(job["horizon"]), "cycles": len(tr.terms), "dead": bool(env.episode_stats["dead"]),
           "rewards": [float(x) for x in tr.rewards(float(job["unit_scale"]))],
           "terms": {k: [getattr(t, k) for t in tr.terms] for k in TERMS},
           "producers": producers,
           "producer_rundown": [[float(d[p]) for p in producers] for d in tr.producer_rundown],
           "producer_units": [[int(d[p]) for p in producers] for d in tr.producer_units],
           "decisions": len(rec["cycle"]), "family_sq": dict(zip(op.FAMILIES, fam.tolist())),
           "counts": pol.counts, "dfrac": list(pol.dfrac), "deployed_check": dict(pol.check),
           "scores": str(spath.relative_to(out)), "scores_sha256": _sha256(spath),
           "timing": {"seconds": secs}}
    ch._write_atomic(row_path(out, set_name, str(job["world"]), int(job["episode"]), sib), row)
    return row


# --- the fresh lists and their checks (D1, D8) ---


def stage_names(dry_run: bool) -> dict[str, str]:
    s = DRY_SUFFIX if dry_run else ""
    return {"read": STAGE + s, "timing": TIMING_STAGE + s}


def earlier_stages() -> list[str]:
    """Every episode-seed stage an earlier run played, real and dry: `m6_indep_read.earlier_stages` (M4, M5, every M6
    stage, the credit-horizon stages incl. the contrast's) plus EXP-0137's own (reading, screening, timing)."""
    from . import m6_indep_read as ir

    own = [s for st in (ir.STAGE, ir.SCREEN_STAGE, ir.TIMING_STAGE) for s in (st, st + ir.DRY_SUFFIX)]
    return list(dict.fromkeys([*ir.earlier_stages(), *own]))


def read_list(worlds: Sequence[str], cfg: STConfig, dry_run: bool = False, n: int | None = None) -> list[list[Any]]:
    """The read list: `n` (default `world_episodes`) world-episodes of the read stage, the worlds in a seeded order,
    episode j of every world before episode j + 1 of any (a cut keeps a prefix)."""
    return ch.round_robin(worlds, stage_names(dry_run)["read"], cfg.world_episodes if n is None else n,
                          cfg.sample_seed, LIST_TAG)


def timing_list(worlds: Sequence[str], cfg: STConfig, dry_run: bool = False) -> list[list[Any]]:
    """The timing seed (task 2.1): the world the read list ranks next after its registered last entry (rank
    `size_steps[0]`, whatever the size rule cuts), with one episode of the timing stage (never a listed world-episode:
    its own salt, checked)."""
    from ..eval.world_space import episode_seeds

    n = cfg.size_steps[0]
    nxt = ch.round_robin(worlds, stage_names(dry_run)["read"], n + 1, cfg.sample_seed, LIST_TAG)[-1]
    w = str(nxt[0])
    return [[w, int(episode_seeds(w, 1, stage_names(dry_run)["timing"])[0])]]


def fresh_lists(worlds: Sequence[str], cfg: STConfig, dry_run: bool = False) -> dict[str, list[list[Any]]]:
    return {"read": read_list(worlds, cfg, dry_run), "timing": timing_list(worlds, cfg, dry_run)}


# sources whose seeds a training world of EXP-0058 `bar` may hold by construction: the atlas v1 sample's worlds (its
# train split IS part of the training set). Exempt only for an atlas world of the train split (`exempt_worlds`).
WORLD_SEED_EXEMPT = frozenset({"atlas_world"})


def reserved_sources() -> dict[str, frozenset[int]]:
    """`order_es_worlds.reserved_seeds` (atlas sample worlds and their screen / confirm episodes, EXP-0050, the gate
    registries v1 / v2, and EXP-0137's confirmation set as `m6_indep`)."""
    from .order_es_worlds import reserved_seeds

    return {k: frozenset(int(x) for x in v) for k, v in reserved_seeds().items()}


def reserved_problems(lists: Mapping[str, Sequence[Sequence[Any]]], world_seeds: Mapping[str, int],
                      sources: Mapping[str, frozenset[int]], exempt_worlds: frozenset[str] = frozenset()
                      ) -> list[str]:
    """A world whose world seed a reserved source holds, or an episode seed any source holds, refuses the run, naming
    the source. `WORLD_SEED_EXEMPT` sources are skipped for the worlds in `exempt_worlds` only (the atlas worlds of
    the train split)."""
    out = []
    for name, xs in lists.items():
        for w, e in xs:
            ws = world_seeds.get(str(w))
            for src in sorted(sources):
                skip = src in WORLD_SEED_EXEMPT and str(w) in exempt_worlds
                if ws is not None and not skip and int(ws) in sources[src]:
                    out.append(f"{name}: world {w} (seed {ws}) is reserved by {src!r}")
                if int(e) in sources[src]:
                    out.append(f"{name}: episode {w}|{e} is reserved by {src!r}")
    return list(dict.fromkeys(out))


def list_problems(inp: ch.Inputs, lists: Mapping[str, Sequence[Sequence[Any]]], dry_run: bool,
                  sources: Mapping[str, frozenset[int]] | None = None) -> list[str]:
    """Every run's list checks (dry runs too, on their own salts): train split; a duplicate, an overlap between the
    lists, or an episode an earlier stage (or this change's other salt) played; a reserved world or episode; a real
    run also needs every world's recorded bar (`m6_credit_horizon.bar_problems`)."""
    other = list(stage_names(not dry_run).values())
    p = ch.split_problems(lists, set(inp.train_worlds), inp.views)
    p += ch.seed_problems(lists, [*earlier_stages(), *other])
    seeds = {w: int(e.world_seed) for w, e in inp.ts.entries.items()}
    atlas_train = frozenset(w for w, v in inp.views.items() if (v or {}).get("split") == "train")
    p += reserved_problems(lists, seeds, reserved_sources() if sources is None else sources, atlas_train)
    if not dry_run:
        p += ch.bar_problems(lists, inp.cal)
    return p


# --- jobs ---


def world_job(inp: ch.Inputs, world: str, episode: int, cfg: STConfig, dry_run: bool) -> dict[str, Any]:
    """A turn-env world-episode job (`producer_es.make_job`), EXP-0134's Φ weights (EXP-0110 at full λ) and the fresh
    unit scale (horizon / the world's recorded bars; a dry run without a bar plays at 1.0, flagged)."""
    from . import m6_imitation as im
    from . import m6_mappo as mp
    from . import producer_es as pe

    job = pe.make_job(inp.ts, kind="signal_terms", producing=im.BASE_PRODUCER, theta=None, generation=0,
                      member="signal_terms", world=str(world), episode=int(episode), replicate=REPLICATE_BASE,
                      horizon=cfg.horizon)
    scale, from_bar = ch.fresh_unit_scale(inp.cal, str(world), cfg.horizon, dry_run)
    x, y = mp.side_effect_xy()
    job.update({"turn_models": inp.turn_models, "replenish_models": inp.start_models,
                "weights": ch.reward_weights(inp.cal, cfg.horizon), "unit_scale": scale,
                "unit_scale_from_bar": from_bar, "x": x, "y": y})
    return job


def world_neighbours(job: Mapping[str, Any]) -> dict[str, Any]:
    """Both neighbour sets of the job's world (D2), from its configuration."""
    from ..env.potential import neighbour_sets
    from ..eval.routing_audit import job_config

    cfg = job_config(dict(job))
    sets = neighbour_sets(cfg)  # type: ignore[arg-type]
    return {"producers": [pc.id for pc in cfg.producer_configs],  # type: ignore[attr-defined]
            **{k: {p: list(v) for p, v in n.items()} for k, n in sets.items()}}


def tasks_for(inp: ch.Inputs, cfg: STConfig, lst: Sequence[Sequence[Any]], out: Path, dry_run: bool
              ) -> list[dict[str, Any]]:
    out_ = []
    for w, e in lst:
        job = world_job(inp, str(w), int(e), cfg, dry_run)
        for s in cfg.sets:
            for i in range(cfg.siblings):
                out_.append({"job": job, "set": s, "sibling": i, "sigma": cfg.replenish_sigma, "out": str(out),
                             "path": str(row_path(out, s, str(w), int(e), i))})
    return out_


def _pool(tasks: Sequence[Mapping[str, Any]], workers: int, label: str) -> list[dict[str, Any]]:
    """The tasks whose row is missing, one process per task (`m6_credit_horizon._pool`: spawn, BLAS at 1 thread)."""
    return ch._pool(play_task, tasks, workers, f"signal_terms {label}")


# --- the run and its validity (D8) ---


def plan_doc(cfg: STConfig, lists: Mapping[str, Sequence[Sequence[Any]]], dry_run: bool,
             worlds: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps({
        "format": "m6-signal-terms-plan-v1", "config": asdict(cfg), "config_sha256": config_hash(cfg),
        "dry_run": dry_run, "lists": {k: [list(x) for x in v] for k, v in lists.items()},
        "stages": stage_names(dry_run), "sets": {s: {"exploring": EXPLORING[s], "temps": asdict(explore_temps(
            s, cfg.replenish_sigma))} for s in cfg.sets}, "worlds": worlds}))


def _plan(out: Path, pdoc: Mapping[str, Any]) -> None:
    ppath = out / "plan.json"
    if ppath.exists():
        if json.loads(ppath.read_text()) != pdoc:
            raise Refused("plan.json differs from this run's config or lists: refusing to resume")
    else:
        ch._write_atomic(ppath, pdoc)


def run_sets(inp: ch.Inputs, cfg: STConfig, lst: Sequence[Sequence[Any]], out: Path, workers: int, dry_run: bool,
             list_name: str = "read") -> dict[str, Any]:
    """plan.json pins the config, the list and every world's neighbours; then every missing task is played
    (resumable on the same `--out-dir`)."""
    out.mkdir(parents=True, exist_ok=True)
    tasks = tasks_for(inp, cfg, lst, out, dry_run)
    worlds = {}
    for t in tasks:
        w = str(t["job"]["world"])
        if w not in worlds:
            worlds[w] = world_neighbours(t["job"])
    pdoc = plan_doc(cfg, {list_name: lst}, dry_run, worlds)
    _plan(out, pdoc)
    tasks = sorted(tasks, key=lambda t: (t["set"] != "G", t["sibling"]))  # interleave worlds across workers
    _pool(tasks, workers, list_name)
    return pdoc


def row_problems(r: Mapping[str, Any]) -> list[str]:
    """D8 on one row: every cycle's per-producer run-down folds (producer order, `fold_sum`) to the team's exactly and
    its units sum to `units_t`; the set's deployed check; no score outside the exploring family."""
    from ..env.potential import fold_sum

    k = f"{r['set']}:{r['world']}|{r['episode']}:s{r['sibling']}"
    p = []
    n = int(r["cycles"])
    w = r.get("weights")
    if not isinstance(w, Mapping) or any(k not in w for k in ("lam", "mu", "nu")):
        p.append(f"{k}: no Φ weights recorded (row format before {ROW_FORMAT})")
        return p
    if not (len(r["producer_rundown"]) == len(r["producer_units"]) == n
            and all(len(r["terms"][t]) == n for t in TERMS) and len(r["rewards"]) == n):
        p.append(f"{k}: per-cycle records of unequal length")
        return p
    bad = [t for t in range(n) if fold_sum(r["producer_rundown"][t]) != r["terms"]["rundown"][t]
           or sum(r["producer_units"][t]) != r["terms"]["units"][t]]
    if bad:
        p.append(f"{k}: the per-producer terms do not sum to the team terms on {len(bad)} cycles (first {bad[0]})")
    us, tm = float(r["unit_scale"]), r["terms"]
    # D3's decomposition: Φ_t = s·units − λ·rundown − μ·starving − ν·death, in `PotentialTerms.phi`'s order (exact)
    off = [t for t in range(n) if us * tm["units"][t] - w["lam"] * tm["rundown"][t] - w["mu"] * tm["starving"][t]
           - w["nu"] * tm["death"][t] != r["rewards"][t]]
    if off:
        p.append(f"{k}: the recorded Φ is not s·units − λ·rundown − μ·starving − ν·death on {len(off)} cycles "
                 f"(first {off[0]})")
    c = r["deployed_check"]
    if r["set"] == "R" and c["gate_differs"]:
        p.append(f"{k}: {c['gate_differs']} gate bits differ from the deployed (greedy) gates in set R")
    if r["set"] == "G" and c["input_differs"]:
        p.append(f"{k}: {c['input_differs']} decisions buy other inputs than the deployed policy in set G "
                 f"(raw max {c['input_raw_max_abs']:.3g})")
    other = [f for f, v in r["family_sq"].items() if f != r["exploring"] and v != 0.0]
    if other:
        p.append(f"{k}: families {other} carry a score (only {r['exploring']} explores)")
    return p


def collect(out: Path, verify_scores: bool = True) -> tuple[list[dict[str, Any]], list[str]]:
    """(rows in plan order, validity problems): the hook for task 1.3's readings and `--mode recompute`. Invalid: a
    planned row missing or twice, an unplanned row, a row's D8 problem, a score file missing or with another hash."""
    pdoc = json.loads((out / "plan.json").read_text())
    cfg = STConfig.from_dict(pdoc["config"])
    (name, lst), = pdoc["lists"].items()
    del name
    got: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    problems: list[str] = []
    for p in sorted((out / "segments").glob("*/*.json")) if (out / "segments").exists() else []:
        r = json.loads(p.read_text())
        key = (str(r["set"]), str(r["world"]), int(r["episode"]), int(r["sibling"]))
        if key in got:
            problems.append(f"row {key} appears twice")
        got[key] = r
    planned = [(s, str(w), int(e), i) for w, e in lst for s in cfg.sets for i in range(cfg.siblings)]
    missing = [k for k in planned if k not in got]
    if missing:
        problems.append(f"{len(missing)} planned rows are missing (first: {missing[0]})")
    extra = sorted(set(got) - set(planned))
    if extra:
        problems.append(f"{len(extra)} rows are not in the plan (first: {extra[0]})")
    rows = [got[k] for k in planned if k in got]
    for r in rows:
        problems += row_problems(r)
        if verify_scores:
            sp = out / r["scores"]
            if not sp.exists():
                problems.append(f"{r['set']}:{r['world']}|{r['episode']}:s{r['sibling']}: score file missing")
            elif _sha256(sp) != r["scores_sha256"]:
                problems.append(f"{r['set']}:{r['world']}|{r['episode']}:s{r['sibling']}: score file hash differs")
    return rows, problems


def row_signature(r: Mapping[str, Any]) -> dict[str, Any]:
    """Everything a row records except its wall-clock timing (a resumed run must reproduce it exactly)."""
    return {k: v for k, v in r.items() if k != "timing"}


def set_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per set: deaths, rows, the realised mean |Δ bought fraction|, gate flip rate, deployed checks, seconds."""
    out = {}
    for s in SETS:
        rs = [r for r in rows if r["set"] == s]
        if not rs:
            continue
        df = [sum(r["dfrac"][0] for r in rs), sum(r["dfrac"][1] for r in rs)]
        fl = [sum(r["counts"]["gate_flips"][0] for r in rs), sum(r["counts"]["gate_flips"][1] for r in rs)]
        out[s] = {"rows": len(rs), "deaths": sum(bool(r["dead"]) for r in rs),
                  "realised_mean_abs_dfrac": df[0] / df[1] if df[1] else None, "replenish_rows": df[1],
                  "gate_flip_rate": fl[0] / fl[1] if fl[1] else None,
                  "gate_differs": sum(r["deployed_check"]["gate_differs"] for r in rs),
                  "input_differs": sum(r["deployed_check"]["input_differs"] for r in rs),
                  "input_raw_max_abs": max(r["deployed_check"]["input_raw_max_abs"] for r in rs),
                  "decisions": sum(int(r["decisions"]) for r in rs),
                  "seconds_per_episode": fmean(float(r["timing"]["seconds"]) for r in rs),
                  "units_mean": fmean(float(sum(r["terms"]["units"])) for r in rs)}
    return out


def finalize(out: Path, spec: dict[str, Any]) -> int:
    """spec.json with the validity verdict, the rows as JSON lines (rows.jsonl, without timing), reading.json (D6;
    `--mode recompute` rebuilds it) and a RESULT.md skeleton (written only when none exists). Exit 2 when invalid."""
    rows, problems = collect(out)
    status = "invalid" if problems else "valid"
    spec = {**spec, "status": status, "problems": problems, "rows": len(rows), "sets": set_summary(rows)}
    if spec.get("dry_run"):
        spec["reading"] = "not a reading (dry run)"
    with open(out / "rows.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(row_signature(r), sort_keys=True, default=float) + "\n")
    ch._write_atomic(out / "spec.json", spec)
    rdoc = reading_doc(out, (rows, problems))
    ch._write_atomic(out / "reading.json", json.loads(json.dumps(rdoc, default=float)))
    if not (out / "RESULT.md").exists():
        (out / "RESULT.md").write_text(result_skeleton(rdoc))
    print(f"[signal_terms] {status}{' (dry run: not a reading)' if spec.get('dry_run') else ''}: {len(rows)} rows, "
          f"sets {json.dumps(spec['sets'], default=float)}" + (f"; problems {problems}" if problems else ""),
          flush=True)
    return INVALID_EXIT if problems else 0


# --- the offline readings (task 1.3; design.md D3 to D6) ---

READING_FORMAT = "m6-signal-terms-reading-v1"
FAMILIES: dict[str, str] = {"gates": "G", "replenish": "R"}  # head family -> the set it explores in (D1, D6)
GAMMAS: tuple[float, ...] = (0.5, 0.8, 0.95, 0.99)  # D5, shortest first
SIGNAL_GAMMAS: tuple[float, ...] = (0.5, 0.8, 0.95)  # D6 reading 1's three discounts
READ_TERMS: tuple[str, ...] = ("units", "rundown", "starving", "phi")  # D3; deaths: a count, no gradient
LOCAL_TERMS: tuple[str, ...] = ("units", "rundown")  # the terms with a per-producer part (D4)
RULES: tuple[str, ...] = ("team", "own", "k1", "k1i")  # D4; `k1i` reported only
LOCAL_RULES: tuple[str, ...] = ("own", "k1")  # D6 reading 3's deciding local rules
REPORTED_RULES: tuple[str, ...] = ("k1i",)  # computed in every cell, never read by a reading (director)
SPLITS = ch.PART_A_SPLITS  # D6: 2,000 random equal splits (EXP-0134's rule)
REPRO_Q = 0.95  # D6: `reproducible` = median split-half cosine > the null's 95th percentile
SIGNAL_Q = 0.99  # D6 reading 1: the 99th percentile (three discounts x three rules)
BOOT_DRAWS = 2000  # the 95% bootstrap intervals over seeds (notes/1.3.md)
BOOT_CI = 0.95
BOOT_QUANTILES: tuple[float, float] = (0.025, 0.975)  # the 95% interval, exact (not (1 − 0.95) / 2 in floats)
SEEDS_RATIO = 0.5  # D6 reading 3: local seeds needed <= half of team's
READING_SEED = 2026112803  # every stream: [seed, family, term, rule, discount, purpose]
PURPOSE = {"splits": 0, "null": 1, "n80": 2, "boot": 3}


def reading_rules() -> dict[str, Any]:
    """Every number and rule the readings depend on; reading.json records it and v28 (task 1.4) freezes it."""
    return {"gammas": list(GAMMAS), "signal_gammas": list(SIGNAL_GAMMAS), "terms": list(READ_TERMS),
            "local_terms": list(LOCAL_TERMS), "rules": list(RULES), "local_rules": list(LOCAL_RULES),
            "reported_rules": list(REPORTED_RULES), "splits": SPLITS, "null_draws": pw.DRAWS,
            "reproducible_quantile": REPRO_Q, "units_signal_quantile": SIGNAL_Q, "boot_draws": BOOT_DRAWS,
            "boot_ci": BOOT_CI, "boot_quantiles": list(BOOT_QUANTILES), "seeds_grid_per_half": list(pw.NS), "power": 0.8, "seeds_ratio": SEEDS_RATIO,
            "reading_seed": READING_SEED, "purposes": dict(PURPOSE),
            "advantage": "E3: per agent, the γ-discounted return-to-go of its reward stream minus the mean of the "
                         "other siblings' at the same cycle (cycles below the siblings' shortest episode; 0 after)",
            "streams": "team: the economy's term (every agent); own: the producer's own part; k1 / k1i: own plus "
                       "the recipe / recipe + investment neighbours' parts (plan.json worlds)",
            "null": "m6_power.detection's zero-signal null (its draws, unchanged) at m // 2 seeds per half, on the "
                    "row-space coordinates of the per-seed estimates (m6_credit_horizon.row_space_coords)",
            "seeds_needed": "m6_power.n80 on the per-seed estimates, μ = the debiased mean norm "
                            "sqrt(max(0, |x̄|² − Σ|x − x̄|² / (m (m − 1))))"}


def cell_key(term: str, rule: str, gamma: float) -> str:
    return f"{term}|{rule}|{ch._gkey(gamma)}"


def cells() -> list[tuple[str, str]]:
    """(term, rule): units and run-down under every rule; starving (a consumer property) and Φ under `team` (D4)."""
    return [(t, r) for t in READ_TERMS for r in (RULES if t in LOCAL_TERMS else ("team",))]


def credit_matrix(producers: Sequence[str], neighbours: Mapping[str, Sequence[str]] | None) -> np.ndarray:
    """M[q, p] = 1 when producer q's part is in producer p's credit: q = p, or q a neighbour of p (`None` = own)."""
    idx = {p: i for i, p in enumerate(producers)}
    m = np.eye(len(producers))
    for p, ns in (neighbours or {}).items():
        for q in ns:
            m[idx[q], idx[p]] = 1.0
    return m


def reward_streams(row: Mapping[str, Any], world: Mapping[str, Any]) -> np.ndarray:
    """(cells, cycles, producers): each (term, rule)'s per-agent reward stream (D3, D4). units = s · units, run-down
    = −λ · rundown, starving = −μ · starving, Φ = the recorded reward; `team` is the economy's term for every agent,
    `own` the producer's part (task 1.1's `producer_units` / `producer_rundown`), `k1` / `k1i` own plus the
    neighbours' parts. Producers in the row's order."""
    prods = list(row["producers"])
    w, us = row["weights"], float(row["unit_scale"])
    tm = row["terms"]
    team = {"units": us * np.asarray(tm["units"], np.float64),
            "rundown": -w["lam"] * np.asarray(tm["rundown"], np.float64),
            "starving": -w["mu"] * np.asarray(tm["starving"], np.float64),
            "phi": np.asarray(row["rewards"], np.float64)}
    part = {"units": us * np.asarray(row["producer_units"], np.float64).reshape(-1, len(prods)),
            "rundown": -w["lam"] * np.asarray(row["producer_rundown"], np.float64).reshape(-1, len(prods))}
    mats = {"own": credit_matrix(prods, None),
            **{r: credit_matrix(prods, {p: world[r][p] for p in prods}) for r in ("k1", "k1i")}}
    out = []
    for t, r in cells():
        if r == "team":
            out.append(np.repeat(team[t][:, None], len(prods), 1))
        else:
            out.append(part[t] @ mats[r])
    return np.stack(out) if out else np.zeros((0, len(row["rewards"]), len(prods)))


def returns_to_go(z: np.ndarray, gamma: float) -> np.ndarray:
    """`m6_stage0._returns_to_go` along axis -2 (cycles) of a (..., cycles, agents) array."""
    out = np.zeros_like(z)
    acc = np.zeros(z.shape[:-2] + z.shape[-1:])
    for t in reversed(range(z.shape[-2])):
        acc = z[..., t, :] + gamma * acc
        out[..., t, :] = acc
    return out


def e3_advantages(streams: Sequence[np.ndarray], gammas: Sequence[float] = GAMMAS) -> list[np.ndarray]:
    """E3 generalised to per-agent streams and G siblings (`m6_stage0.advantages`' E3): per sibling, (gammas, cells,
    cycles, agents) = the return-to-go minus the mean of the other G − 1 siblings' at the same cycle, for cycles below
    the shortest sibling's length, 0 after."""
    g_ = len(streams)
    rtg = [np.stack([returns_to_go(z, gm) for gm in gammas]) for z in streams]
    n = min(x.shape[-2] for x in rtg)
    m = np.stack([x[..., :n, :] for x in rtg])
    loo = (m.sum(0, keepdims=True) - m) / (g_ - 1)
    out = []
    for i, x in enumerate(rtg):
        a = np.zeros_like(x)
        a[..., :n, :] = m[i] - loo[i]
        out.append(a)
    return out


ScoreLoader = Callable[[Mapping[str, Any]], tuple[np.ndarray, np.ndarray, np.ndarray]]


def npz_scores(out: Path) -> ScoreLoader:
    """A row's (cycle, agent, score) from its score npz under `out`."""
    def load(r: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z = np.load(out / r["scores"])
        return np.asarray(z["cycle"]), np.asarray(z["agent"]), np.asarray(z["score"], np.float64)
    return load


def seed_estimate(sibs: Sequence[Mapping[str, Any]], scores: ScoreLoader, world: Mapping[str, Any],
                  gammas: Sequence[float] = GAMMAS) -> np.ndarray:
    """One seed's (gammas, cells, K) estimates: (1 / G) Σ_i Σ_d A_i[c_d, agent_d] · s_d over the siblings' recorded
    decisions (EXP-0134's per-seed E3, `m6_power.per_seed_estimates`, with a per-agent advantage)."""
    if any(list(r["producers"]) != list(sibs[0]["producers"]) for r in sibs):
        raise ValueError(f"{sibs[0]['world']}|{sibs[0]['episode']}: siblings list their producers in different orders "
                         "(the E3 baseline subtracts by position)")
    adv = e3_advantages([reward_streams(r, world) for r in sibs], gammas)
    est = None
    for r, a in zip(sibs, adv):
        cyc, agent, s = scores(r)
        idx = {p: i for i, p in enumerate(r["producers"])}
        unknown = sorted({str(x) for x in agent} - set(idx))
        if unknown:
            raise ValueError(f"{r['world']}|{r['episode']}:s{r['sibling']}: decisions of unknown agents {unknown}")
        k = s.shape[1] if s.ndim == 2 else s0.PROJ_K
        if est is None:
            est = np.zeros((len(gammas), a.shape[1], k))
        cyc = np.asarray(cyc, np.int64)
        ok = cyc < a.shape[-2]
        ai = np.asarray([idx[str(x)] for x in agent], np.int64)
        wts = a[:, :, cyc[ok], ai[ok]]  # (gammas, cells, decisions)
        est += wts @ s[ok]
    assert est is not None
    return est / len(sibs)


def family_estimates(rows: Sequence[Mapping[str, Any]], scores: ScoreLoader, worlds: Mapping[str, Any],
                     set_name: str, gammas: Sequence[float] = GAMMAS) -> tuple[list[str], dict[str, np.ndarray]]:
    """Per (term, rule, discount) cell, the (seeds, K) per-seed estimates of one set's exploring family; seeds =
    world-episodes in (world, episode) order, each with every sibling."""
    by: dict[tuple[str, int], list[Mapping[str, Any]]] = {}
    for r in rows:
        if r["set"] == set_name:
            by.setdefault((str(r["world"]), int(r["episode"])), []).append(r)
    keys = sorted(by)
    sizes = {len(v) for v in by.values()}
    if len(sizes) > 1 or (sizes and min(sizes) < 2):
        raise ValueError(f"set {set_name}: seeds with unequal or fewer than 2 siblings ({sorted(sizes)})")
    per = [seed_estimate(sorted(by[k], key=lambda r: int(r["sibling"])), scores, worlds[k[0]], gammas) for k in keys]
    out: dict[str, np.ndarray] = {}
    for ci, (t, ru) in enumerate(cells()):
        for gi, gm in enumerate(gammas):
            out[cell_key(t, ru, gm)] = np.stack([e[gi, ci] for e in per]) if per else np.zeros((0, s0.PROJ_K))
    return [f"{w}|{e}" for w, e in keys], out


def null_draws(x: np.ndarray, n: int, rng: np.random.Generator, draws: int = pw.DRAWS) -> np.ndarray:
    """`m6_power.detection`'s zero-signal null itself (its first `halves(0)`, the same draws in the same order), so
    that its 99th percentile can be read too; its 95th equals `detection(x, 0.0, n, rng)[1]` (tested)."""
    res = x - x.mean(0, keepdims=True)
    m = len(res)
    c1 = rng.multinomial(n, [1.0 / m] * m, size=draws) / n
    c2 = rng.multinomial(n, [1.0 / m] * m, size=draws) / n
    return pw._cos_rows(c1 @ res, c2 @ res)


def debiased_mean_norm(x: np.ndarray) -> float:
    """|μ| estimated without the noise's share: sqrt(max(0, |x̄|² − Σ|x − x̄|² / (m (m − 1))))."""
    m = len(x)
    mu = x.mean(0)
    res = x - mu
    return math.sqrt(max(0.0, float(mu @ mu) - float((res ** 2).sum()) / (m * (m - 1))))


def _rng(fi: int, term: str, rule: str, gamma: float, purpose: str) -> np.random.Generator:
    return np.random.default_rng([READING_SEED, fi, READ_TERMS.index(term), RULES.index(rule),
                                  GAMMAS.index(gamma), PURPOSE[purpose]])


def cell_stats(x: np.ndarray, fi: int, term: str, rule: str, gamma: float) -> dict[str, Any]:
    """D6 per cell: the median split-half cosine over `SPLITS` equal splits against the null's 95th / 99th
    percentiles at m // 2 per half; the noise RMS, mean norm (raw and debiased) and seeds needed (per half)."""
    x = np.asarray(x, np.float64)
    m = len(x)
    rec: dict[str, Any] = {"term": term, "rule": rule, "gamma": gamma, "deciding": rule not in REPORTED_RULES,
                           "seeds": m, "per_half": m // 2}
    if m < 4:
        return {**rec, "median_cos": None, "null_q95": None, "null_q99": None, "reproducible": False,
                "passes_q99": False, "noise_rms": None, "mean_norm": None, "mean_norm_debiased": None,
                "seeds_needed_per_half": None, "power": {}, "reason": "fewer than 4 seeds (2 per half)"}
    rec.update({"noise_rms": pw.noise_rms(x), "mean_norm": float(np.linalg.norm(x.mean(0))),
                "mean_norm_debiased": debiased_mean_norm(x)})
    if not np.any(x):
        return {**rec, "median_cos": None, "null_q95": None, "null_q99": None, "reproducible": False,
                "passes_q99": False, "seeds_needed_per_half": None, "power": {},
                "reason": "zero gradient (every per-seed estimate is 0)"}
    c = ch.row_space_coords(x)
    cos = ch.split_half_cosines(c, _rng(fi, term, rule, gamma, "splits"), SPLITS)
    null = null_draws(c, m // 2, _rng(fi, term, rule, gamma, "null"))
    med = float(np.median(cos))
    q95, q99 = float(np.quantile(null, REPRO_Q)), float(np.quantile(null, SIGNAL_Q))
    mu = rec["mean_norm_debiased"]
    if mu > 0:
        n, powers = pw.n80(x, mu, _rng(fi, term, rule, gamma, "n80"))
    else:
        n, powers = None, {}
    return {**rec, "median_cos": med, "cos_q05": float(np.quantile(cos, 0.05)),
            "cos_q95": float(np.quantile(cos, 0.95)), "null_q95": q95, "null_q99": q99,
            "reproducible": med > q95, "passes_q99": med > q99, "seeds_needed_per_half": n, "power": powers,
            **({} if mu > 0 else {"reason_seeds": "debiased mean norm 0: no seed count detects it"})}


def boot_cos(xa: np.ndarray, xb: np.ndarray, rng: np.random.Generator, draws: int = BOOT_DRAWS
             ) -> dict[str, Any]:
    """The cosine of two cells' mean gradients and its percentile bootstrap interval over seeds (paired resampling:
    one draw resamples the same seeds for both)."""
    xa, xb = np.asarray(xa, np.float64), np.asarray(xb, np.float64)
    m = len(xa)
    point = pw._cos_rows(xa.mean(0)[None], xb.mean(0)[None])[0]
    if m < 2:
        return {"cos": float(point), "lo": None, "hi": None, "draws": 0}
    w = rng.multinomial(m, [1.0 / m] * m, size=draws) / m
    bc = pw._cos_rows(w @ xa, w @ xb)
    lo, hi = np.quantile(bc, list(BOOT_QUANTILES))
    return {"cos": float(point), "lo": float(lo), "hi": float(hi), "draws": draws}


def _seeds_ok(local: int | None, team: int | None) -> bool:
    """D6: local seeds needed <= half of team's. A count above the grid is None: a team count above the grid means
    half of it is above grid[-1] / 2, so a local count <= grid[-1] / 2 passes; a local count above the grid fails."""
    if local is None:
        return False
    if team is None:
        return local <= SEEDS_RATIO * pw.NS[-1]
    return local <= SEEDS_RATIO * team


def units_signal(st: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """D6 reading 1 (99th percentile): `team` if units under team passes at γ 0.5, 0.8 or 0.95; `local_only` if not,
    but under `own` or `k1`; `none` otherwise. `k1i` never enters."""
    def passing(rules: Sequence[str]) -> list[str]:
        return [cell_key("units", r, g) for r in rules for g in SIGNAL_GAMMAS if st[cell_key("units", r, g)]["passes_q99"]]

    team, local = passing(("team",)), passing(LOCAL_RULES)
    reading = "team" if team else "local_only" if local else "none"
    return {"reading": reading, "team_passing": team, "local_passing": local,
            "rule": "units under team > null q99 at γ 0.5 / 0.8 / 0.95 -> team; else under own or k1 -> local_only; "
                    "else none",
            "team_seeds_needed_per_half": {ch._gkey(g): st[cell_key("units", "team", g)]["seeds_needed_per_half"]
                                           for g in SIGNAL_GAMMAS},
            "team_noise_rms": {ch._gkey(g): st[cell_key("units", "team", g)]["noise_rms"] for g in SIGNAL_GAMMAS}}


def relation_gamma(st: Mapping[str, Mapping[str, Any]]) -> float | None:
    """D6 reading 2's discount: the shortest where units and run-down are both reproducible under team."""
    return next((g for g in GAMMAS if st[cell_key("units", "team", g)]["reproducible"]
                 and st[cell_key("rundown", "team", g)]["reproducible"]), None)


def terms_relation(st: Mapping[str, Mapping[str, Any]], x: Mapping[str, np.ndarray], fi: int) -> dict[str, Any]:
    """D6 reading 2: at `relation_gamma`, the cosine of the units and run-down gradients (team) with its 95% bootstrap
    interval: `aligned` (above 0), `opposed` (below 0), `unrelated` (holds 0); `undefined` when one is never
    reproducible (`case: never_reproducible`) or when no discount has both (`case: no_common_discount`, director
    2026-11-28). In the second case only, the cosine of the two gradients each at its own shortest reproducible
    discount, with its bootstrap interval, is reported (`reported_cross_discount`, never deciding)."""
    g = relation_gamma(st)
    rep = {t: [ch._gkey(gm) for gm in GAMMAS if st[cell_key(t, "team", gm)]["reproducible"]]
           for t in LOCAL_TERMS}
    if g is None:
        never = [t for t in LOCAL_TERMS if not rep[t]]
        if never:
            return {"reading": "undefined", "case": "never_reproducible", "gamma": None,
                    "reason": f"{' and '.join(never)} never reproducible under team", "reproducible_at": rep}
        gu, gr = (next(gm for gm in GAMMAS if st[cell_key(t, "team", gm)]["reproducible"]) for t in LOCAL_TERMS)
        b = boot_cos(x[cell_key("units", "team", gu)], x[cell_key("rundown", "team", gr)],
                     _rng(fi, "units", "team", gu, "boot"))
        return {"reading": "undefined", "case": "no_common_discount", "gamma": None,
                "reason": "units and run-down are each reproducible, but at no common discount",
                "reproducible_at": rep,
                "reported_cross_discount": {"deciding": False, "units_gamma": gu, "rundown_gamma": gr, **b}}
    b = boot_cos(x[cell_key("units", "team", g)], x[cell_key("rundown", "team", g)],
                 _rng(fi, "units", "team", g, "boot"))
    rd = "aligned" if b["lo"] > 0 else "opposed" if b["hi"] < 0 else "unrelated"
    return {"reading": rd, "case": None, "gamma": g, **b, "reproducible_at": rep}


def local_gamma(st: Mapping[str, Mapping[str, Any]], term: str, rel: Mapping[str, Any]) -> float | None:
    """D6 reading 3's discount: reading 2's, else the shortest where `term` is reproducible under team; None when
    neither exists (notes/1.3.md: then no local rule can help)."""
    if rel.get("gamma") is not None:
        return float(rel["gamma"])
    return next((g for g in GAMMAS if st[cell_key(term, "team", g)]["reproducible"]), None)


def local_verdict(st: Mapping[str, Mapping[str, Any]], x: Mapping[str, np.ndarray], fi: int, term: str, rule: str,
                  g: float | None) -> dict[str, Any]:
    """D6 reading 3 for one term and rule: `helps` iff reproducible, cosine with team's 95% interval above 0 and seeds
    needed <= half of team's; else `no_help` with every failed condition named."""
    if g is None:
        return {"reading": "no_help", "gamma": None, "failed": ["no_discount"],
                "reason": f"{term} under team is never reproducible and reading 2 has no discount"}
    loc, team = st[cell_key(term, rule, g)], st[cell_key(term, "team", g)]
    b = boot_cos(x[cell_key(term, rule, g)], x[cell_key(term, "team", g)], _rng(fi, term, rule, g, "boot"))
    failed = []
    if not loc["reproducible"]:
        failed.append("not_reproducible")
    if b["lo"] is None or not b["lo"] > 0:
        failed.append("cosine_with_team_not_above_zero")
    if not _seeds_ok(loc["seeds_needed_per_half"], team["seeds_needed_per_half"]):
        failed.append("seeds_needed_not_half_of_team")
    return {"reading": "no_help" if failed else "helps", "gamma": g, "failed": failed, "cos_with_team": b,
            "seeds_needed_per_half": loc["seeds_needed_per_half"],
            "team_seeds_needed_per_half": team["seeds_needed_per_half"], "median_cos": loc["median_cos"],
            "null_q95": loc["null_q95"]}


def term_shares(x: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Reported: per discount, each term's share of Φ's mean gradient (team): the projection ⟨g_term, g_Φ⟩ / |g_Φ|²
    (the terms' shares sum to 1 less the death term's and rounding) and the norm ratio |g_term| / |g_Φ|."""
    out: dict[str, Any] = {}
    for g in GAMMAS:
        gp = x[cell_key("phi", "team", g)].mean(0) if len(x[cell_key("phi", "team", g)]) else None
        rec: dict[str, Any] = {}
        n2 = float(gp @ gp) if gp is not None else 0.0
        for t in ("units", "rundown", "starving"):
            gt = x[cell_key(t, "team", g)].mean(0) if gp is not None else None
            rec[t] = ({"projection_share": float(gt @ gp) / n2, "norm_ratio": math.sqrt(float(gt @ gt) / n2)}
                      if n2 > 0 and gt is not None else {"projection_share": None, "norm_ratio": None})
        shares = [rec[t]["projection_share"] for t in ("units", "rundown", "starving")]
        rec["residual"] = None if None in shares else 1.0 - sum(shares)  # type: ignore[arg-type]
        out[ch._gkey(g)] = rec
    return out


def family_reading(fi: int, x: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Every cell's statistics and the three readings of one head family (D6); `k1i` cells reported beside."""
    st = {cell_key(t, r, g): cell_stats(x[cell_key(t, r, g)], fi, t, r, g) for t, r in cells() for g in GAMMAS}
    m = len(next(iter(x.values()))) if x else 0
    if m < 4:
        return {"seeds": m, "cells": st, "units_signal": None, "terms_relation": None, "local_credit": None,
                "local_credit_k1i_reported": None, "term_shares": None, "phi_reproducible": None,
                "reason": "fewer than 4 seeds: no reading"}
    rel = terms_relation(st, x, fi)
    lc: dict[str, Any] = {}
    k1i: dict[str, Any] = {}
    for t in LOCAL_TERMS:
        g = local_gamma(st, t, rel)
        lc[t] = {r: local_verdict(st, x, fi, t, r, g) for r in LOCAL_RULES}
        k1i[t] = {r: local_verdict(st, x, fi, t, r, g) for r in REPORTED_RULES}
    return {"seeds": m, "cells": st, "units_signal": units_signal(st), "terms_relation": rel, "local_credit": lc,
            "local_credit_k1i_reported": k1i, "term_shares": term_shares(x),
            "phi_reproducible": {ch._gkey(g): st[cell_key("phi", "team", g)]["reproducible"] for g in GAMMAS}}


def _realised(rows: Sequence[Mapping[str, Any]], set_name: str) -> dict[str, Any]:
    """Deaths and the exploration as realised (`set_summary` without wall-clock seconds)."""
    s = set_summary([{**r, "timing": {"seconds": 0.0}} for r in rows]).get(set_name, {})
    return {k: v for k, v in s.items() if k != "seconds_per_episode"}


def readings(rows: Sequence[Mapping[str, Any]], scores: ScoreLoader, worlds: Mapping[str, Any]) -> dict[str, Any]:
    """Per head family, the D6 readings from the rows (each family from the set it explores in)."""
    fams: dict[str, Any] = {}
    sets = {str(r["set"]) for r in rows}
    for fi, (fam, set_name) in enumerate(FAMILIES.items()):
        if set_name not in sets:
            continue
        keys, x = family_estimates(rows, scores, worlds, set_name)
        fams[fam] = {"set": set_name, "seed_keys": keys, **family_reading(fi, x),
                     "realised": _realised(rows, set_name)}
    return {"families": fams, "phi_consistency": phi_consistency((fams.get("gates") or {}).get("phi_reproducible"))}


def phi_consistency(gp: Mapping[str, bool] | None) -> dict[str, Any] | None:
    """D6's consistency check: the gates' Φ under team is reproducible at γ 0.5 and 0.8, as in EXP-0134."""
    return None if not gp else {"rule": "gates, phi under team, reproducible at γ 0.5 and 0.8 (EXP-0134)",
                                "holds": bool(gp["g0.5"] and gp["g0.8"]), "phi_reproducible": dict(gp)}


def reading_doc(out: Path, collected: tuple[list[dict[str, Any]], list[str]] | None = None) -> dict[str, Any]:
    """reading.json from the pulled rows, plan.json and score files (the `--mode recompute` input; `collected` =
    `collect(out)` when the caller has it). An invalid run (D8) gets no reading."""
    pdoc = json.loads((out / "plan.json").read_text())
    rows, problems = collect(out) if collected is None else collected
    doc: dict[str, Any] = {"format": READING_FORMAT, "change": TAG, "dry_run": bool(pdoc["dry_run"]),
                           "config_sha256": pdoc["config_sha256"], "rules": reading_rules(),
                           "status": "invalid" if problems else "valid", "problems": problems, "rows": len(rows)}
    if pdoc["dry_run"]:
        doc["note"] = "not a reading (dry run)"
    if problems:
        return {**doc, "families": None, "phi_consistency": None, "reason": "invalid run: no reading (D8)"}
    return {**doc, **readings(rows, npz_scores(out), pdoc["worlds"])}


def recompute(out: Path) -> int:
    """`--mode recompute`: rebuild reading.json and compare (`m6_credit_horizon._close`: non-floats equal, floats
    within 1e-9 relative). MATCH of a valid run exits 0; a MISMATCH or an invalid run exits 2."""
    if not (out / "reading.json").exists() or not (out / "plan.json").exists():
        print(f"[signal_terms] recompute refused: no reading.json / plan.json in {out}", file=sys.stderr, flush=True)
        return INVALID_EXIT
    doc = reading_doc(out)
    old = json.loads((out / "reading.json").read_text())
    same = ch._close(json.loads(json.dumps(doc, default=float)), old)
    print(f"[signal_terms] recompute {'MATCH' if same else 'MISMATCH'} ({doc['status']})", flush=True)
    return 0 if same and doc["status"] == "valid" else INVALID_EXIT


# --- RESULT.md skeleton (D7) ---


def leads_to(doc: Mapping[str, Any]) -> list[str]:
    """design.md D7: which consequences the readings select (not tasked; the director and the user decide)."""
    f = doc.get("families") or {}
    if not f:
        return ["No reading (invalid run, or too few seeds): nothing follows."]
    c = doc.get("phi_consistency")
    if c is not None and not c["holds"]:
        return ["The consistency check failed (the gates' whole-reward gradient is not reproducible at γ 0.5 and "
                "0.8 as in EXP-0134), so the readings are not interpreted."]
    us = {k: (v.get("units_signal") or {}).get("reading") for k, v in f.items()}
    rel = {k: (v.get("terms_relation") or {}).get("reading") for k, v in f.items()}
    out = []
    if us.get("replenish") in ("team", "local_only"):
        out.append("Input buying reads a consumer-units signal: the first learnable signal for the decision behind "
                   "most of the remaining loss. A direction test of the input-buying head follows (EXP-0136's "
                   "design, several random controls, fresh episodes), as its own proposal.")
    if us.get("gates") in ("team", "local_only") and rel.get("gates") == "aligned":
        out.append("The gates read a consumer-units signal aligned with the penalty gradient: the gradient RL "
                   "followed also serves deliveries; nothing new to test at 12 producers.")
    if us.get("gates") in ("team", "local_only") and rel.get("gates") == "opposed":
        out.append("The gates read a consumer-units signal opposed to the penalty gradient: deliveries and capacity "
                   "health pull apart. A consumer-units-weighted pilot would give back run-down relief; that trade "
                   "goes to the user.")
    if us and all(v == "none" for v in us.values()) and set(us) == set(FAMILIES):
        out.append("Neither head has a short-horizon signal for deliveries: RL for consumer units from this policy "
                   "is closed at 12 producers with that reason; what remains is world design (the TTL), which is "
                   "the user's decision.")
    helps = [f"{fam} / {t} / {r}" for fam, v in f.items() for t, rr in (v.get("local_credit") or {}).items()
             for r, x in rr.items() if x["reading"] == "helps"]
    if helps:
        out.append(f"Local credit helps ({', '.join(helps)}): any later direction test or pilot uses that rule for "
                   "its gradient.")
    return out or ["No D7 branch applies to these readings; the next step is the director's call."]


def _fmt(v: Any) -> str:
    return "—" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)


def result_skeleton(doc: Mapping[str, Any]) -> str:
    """RESULT.md: plain language first, numbers from reading.json, the Conclusions left to task 3.1."""
    L = ["# EXP-NNNN: signal by reward term (add-signal-by-term)", ""]
    if doc.get("note"):
        L += [f"**{doc['note']}.**", ""]
    L += ["## What was asked", "",
          "Does the training reward's gradient for the investment gates and for input buying contain a reproducible "
          "signal for consumer units alone (not only for the penalty terms), does it point with or against the "
          "run-down penalty, and does crediting each producer only its own (or its recipe neighbours') part give "
          "the same direction with less noise? Nothing was trained; the gradients were only estimated.", "",
          "A gradient is called *reproducible* when two random halves of the world-episodes point the same way "
          "more often than pure noise would (median cosine over 2,000 splits above the noise's 95th percentile). "
          "*Seeds needed* is how many world-episodes per half would detect the gradient 80% of the time.", "",
          f"Status: **{doc['status']}**" + (f" ({'; '.join(doc['problems'])})" if doc.get("problems") else ""), ""]
    c = doc.get("phi_consistency")
    if c is not None:
        L += [f"Consistency check (gates, whole reward, γ 0.5 and 0.8 reproducible as in EXP-0134): "
              f"**{'holds' if c['holds'] else 'failed'}**.", ""]
    for fam, v in (doc.get("families") or {}).items():
        L += [f"## {fam} (set {v['set']}, {v['seeds']} world-episodes)", ""]
        us, rel = v.get("units_signal"), v.get("terms_relation")
        if us is None:
            L += [v.get("reason", "no reading"), ""]
            continue
        L += [f"- units_signal: **{us['reading']}** (passing: {', '.join(us['team_passing'] + us['local_passing']) or 'none'})",
              f"- terms_relation: **{rel['reading']}**" + (f" at γ {rel['gamma']:g}, cosine {_fmt(rel['cos'])} "
                                                         f"[{_fmt(rel['lo'])}, {_fmt(rel['hi'])}]"
                                                         if rel.get("gamma") is not None else f" ({rel['reason']})")
              + (f"; reported only: cosine at γ {rel['reported_cross_discount']['units_gamma']:g} / "
                 f"{rel['reported_cross_discount']['rundown_gamma']:g} "
                 f"{_fmt(rel['reported_cross_discount']['cos'])} [{_fmt(rel['reported_cross_discount']['lo'])}, "
                 f"{_fmt(rel['reported_cross_discount']['hi'])}]" if rel.get("reported_cross_discount") else "")]
        for t, rr in v["local_credit"].items():
            for r, x in rr.items():
                L.append(f"- local_credit {t} / {r}: **{x['reading']}**" + (f" (failed: {', '.join(x['failed'])})"
                                                                         if x["failed"] else ""))
        L += ["", "| term | rule | γ | median cos | null q95 | null q99 | reproducible | noise RMS | mean norm "
                  "(debiased) | seeds needed / half |", "|---|---|---|---|---|---|---|---|---|---|"]
        for k, s in v["cells"].items():
            L.append(f"| {s['term']} | {s['rule']}{'' if s['deciding'] else ' (reported)'} | {s['gamma']:g} | "
                     f"{_fmt(s['median_cos'])} | {_fmt(s['null_q95'])} | {_fmt(s['null_q99'])} | "
                     f"{s['reproducible']} | {_fmt(s['noise_rms'])} | {_fmt(s['mean_norm_debiased'])} | "
                     f"{_fmt(s['seeds_needed_per_half'])} |")
        L += ["", "Share of the whole reward's gradient (projection) by term: " + "; ".join(
            f"γ {g[1:]}: " + ", ".join(f"{t} {_fmt(v['term_shares'][g][t]['projection_share'])}"
                                      for t in ("units", "rundown", "starving")) for g in v["term_shares"]), "",
              f"Realised: {json.dumps(v['realised'], default=float)}", ""]
    L += ["## What it leads to (design.md D7)", "", *[f"- {x}" for x in leads_to(doc)], "",
          "## Conclusions", "", "(task 3.1)", ""]
    return "\n".join(L)


# --- timing and the size rule (sizing.md) ---


def timing_scale(inp: ch.Inputs, cfg: STConfig, timing: Sequence[Sequence[Any]], dry_run: bool = False) -> float:
    """The read list's mean recorded cost (`TrainingSet.costs`, training_worlds.json `cost_s`) / the timing
    world's: the timing seed's seconds are multiplied by it (as `m6_credit_horizon.timing_list`'s scale)."""
    c = inp.ts.costs
    lst = read_list(inp.train_worlds, cfg, dry_run, n=cfg.size_steps[0])
    return fmean(float(c[str(w)]) for w, _e in lst) / fmean(float(c[str(w)]) for w, _e in timing)


def run_timing(inp: ch.Inputs, cfg: STConfig, timing: Sequence[Sequence[Any]], out: Path, workers: int,
               dry_run: bool) -> dict[str, Any]:
    """The timing seed: its siblings in every set, one task each, every worker busy; timing.json records the
    per-set seconds per episode (× the cost scale), set R's realised mean |Δ bought fraction| and the deaths."""
    work = out / "timing_work"
    run_sets(inp, cfg, timing, work, workers, dry_run, list_name="timing")
    rows, problems = collect(work)
    scale = timing_scale(inp, cfg, timing, dry_run)
    summ = set_summary(rows)
    doc = {"format": "m6-signal-terms-timing-v1", "dry_run": dry_run, "workers": workers, "nproc": os.cpu_count(),
           "loadavg_end": list(os.getloadavg()), "horizon": cfg.horizon, "picks": [list(x) for x in timing],
           "scale": scale, "scale_rule": "seconds x scale = the read list's mean recorded cost / the timing world's "
                                         "(TrainingSet.costs from training_worlds.json cost_s)",
           "episode_seconds": {s: summ[s]["seconds_per_episode"] * scale for s in summ},
           "episode_seconds_raw": {s: summ[s]["seconds_per_episode"] for s in summ},
           "sets": summ, "replenish_sigma": cfg.replenish_sigma, "target_dfrac": EXP0127_TARGET_DFRAC,
           "valid": not problems, "problems": problems, "prereg_sha256": PREREG_V28_SHA256}
    ch._write_atomic(out / "timing.json", doc)
    return doc


def estimate(timing: Mapping[str, Any], cfg: STConfig, n: int | None = None) -> dict[str, Any]:
    """CPU-seconds and billed vCPU-h for `n` world-episodes per set: the rollout wall = max(the tasks' CPU-seconds
    (sets × n × siblings episodes at each set's cost) / `pod_workers`, rounds of `pod_workers` tasks at the faster
    set's cost (a lower bound for small runs)), plus the readings (sizing.md's CPU-seconds, scaled by n / 96, spread
    over the workers), plus setup; billed = wall × workers."""
    n = cfg.world_episodes if n is None else int(n)
    w = cfg.pod_workers
    sec = {s: float(timing["episode_seconds"][s]) for s in cfg.sets}
    eps = {s: n * cfg.siblings for s in cfg.sets}
    cpu = {s: eps[s] * sec[s] for s in cfg.sets}
    readings = cfg.readings_cpu_seconds * n / 96.0
    tasks = sum(eps.values())
    wall_roll = max(sum(cpu.values()) / w, ch._rounds(tasks, w) * min(sec.values()) if tasks else 0.0)
    wall = wall_roll + readings / w + cfg.setup_seconds
    return {"world_episodes": n, "episodes": eps, "cpu_seconds": {**cpu, "readings": readings},
            "cpu_seconds_total": sum(cpu.values()) + readings, "wall_seconds": wall,
            "billed_vcpu_h": wall * w / 3600.0}


def size_rule(timing: Mapping[str, Any], cfg: STConfig, billed_so_far: float) -> dict[str, Any]:
    """sizing.md: plan at most (tranche − billed so far) / stop_factor; cut both sets together through `size_steps`
    (96, 72, 48); below the last (the floor) the run does not start, naming the shortfall and the default's cost."""
    limit = (cfg.tranche_vcpu_h - billed_so_far) / cfg.stop_factor
    default = estimate(timing, cfg, cfg.size_steps[0])
    valid = timing.get("valid") is True
    chosen = next((n for n in cfg.size_steps if estimate(timing, cfg, n)["billed_vcpu_h"] <= limit), None)
    run_ = chosen is not None and valid
    c = replace(cfg, world_episodes=chosen if chosen is not None else cfg.size_steps[-1])
    est = estimate(timing, c)
    cuts = [] if chosen == cfg.size_steps[0] else [f"world_episodes:{cfg.size_steps[0]}->{chosen}"]
    reason = None
    if not valid:
        reason = "timing.json is not valid (or not recorded as valid)"
    elif chosen is None:
        reason = f"the estimate at the floor ({cfg.size_steps[-1]} world-episodes per set) does not fit the tranche"
    return {"run": run_, "limit_vcpu_h": limit, "billed_so_far": billed_so_far,
            "world_episodes": chosen, "cuts": cuts,
            "estimate": est, "default_estimate": default, "config": asdict(c), "timing": dict(timing),
            "stop_vcpu_h": min(cfg.stop_factor * est["billed_vcpu_h"], cfg.tranche_vcpu_h - billed_so_far),
            "shortfall": None if run_ else {"vcpu_h_over_limit": est["billed_vcpu_h"] - limit,
                                            "estimate_at_floor_vcpu_h": est["billed_vcpu_h"],
                                            "default_vcpu_h": default["billed_vcpu_h"], "limit_vcpu_h": limit},
            "reason": reason}


# --- refusals (D8) ---


def prereg_problems(path: Path | None = None, pinned: str | None = None) -> list[str]:
    """Task 1.4's hook: a real run needs the pinned v28 whose content the code would write."""
    from ..eval.provenance import sha256_file

    path = PREREG_V28_PATH if path is None else Path(path)
    pinned = PREREG_V28_SHA256 if pinned is None else pinned
    if pinned is None:
        return ["no pinned m6_prereg_v28.json (task 1.4)"]
    if not path.exists() or sha256_file(str(path)) != pinned:
        return [f"{path.name} does not match its pinned SHA-256"]
    check = REGISTERED_PREREG_CHECK
    return [] if check is None else list(check(json.loads(path.read_text())))


REGISTERED_PREREG_CHECK: Callable[[Mapping[str, Any]], Sequence[str]] | None = None  # task 1.4 sets it


def input_problems(inp: ch.Inputs) -> list[str]:
    """The checkpoint SHA-256s and input hashes (`m6_credit_horizon.input_problems`: EXP-0126 models.pt, EXP-0110
    start_models.pt and calibration.json, EXP-0058 `bar`, atlas v2)."""
    return ch.input_problems(inp)


def sizes_problems(sizes: Mapping[str, Any], cfg: STConfig, pinned: str | None = None) -> list[str]:
    """A real run's sizes.json: a real size on a real, valid timing seed, under the pinned v28, saying the run runs,
    and reproduced by the registered rule."""
    pinned = PREREG_V28_SHA256 if pinned is None else pinned
    t = sizes.get("timing") or {}
    p = []
    if sizes.get("dry_run") is not False:
        p.append("sizes.json comes from a dry --mode size")
    if t.get("dry_run") is not False:
        p.append("its timing.json comes from a dry run")
    if pinned is None or sizes.get("prereg_sha256") != pinned or t.get("prereg_sha256") != pinned:
        p.append("it was not sized (and timed) under the pinned v28")
    if not sizes.get("run"):
        p.append("it says the run must not start")
    try:
        redo = size_rule(t, cfg, float(sizes["billed_so_far"]))
    except (KeyError, TypeError, ValueError) as e:
        return p + [f"the size rule cannot be re-run on it ({e!r})"]
    if not redo["run"] or json.loads(json.dumps(redo["config"])) != sizes.get("config"):
        p.append("its config is not the registered rule's output")
    return p


_HEX40 = re.compile(r"[0-9a-f]{40}")


def real_run_problems(*, inp: ch.Inputs, source_commit: str, lists: Mapping[str, Sequence[Sequence[Any]]],
                      prereg: Sequence[str] | None = None,
                      sources: Mapping[str, frozenset[int]] | None = None) -> list[str]:
    """D8: the pin, the checkpoint SHA-256s, a 40-hex source commit, and the list checks (train split, earlier stages,
    reserved worlds and episodes, recorded bars)."""
    p = list(prereg_problems() if prereg is None else prereg) + input_problems(inp)
    if not _HEX40.fullmatch(source_commit or ""):
        p.append("--source-commit is not a 40-hex commit")
    return p + list_problems(inp, lists, dry_run=False, sources=sources)


# --- the CLI ---

DRY_FILTERS: tuple[str, ...] = ("horizon", "world_episodes", "siblings", "sets")


def registered_config(dry_run: bool) -> STConfig:
    del dry_run
    return STConfig()


def _apply_filters(cfg: STConfig, a: argparse.Namespace) -> STConfig:
    used = [f for f in DRY_FILTERS if getattr(a, f) is not None]
    if used and not a.dry_run:
        _refuse(f"{['--' + f.replace('_', '-') for f in used]} need --dry-run")
    c = STConfig.from_dict(asdict(cfg))
    if a.horizon is not None:
        c.horizon = int(a.horizon)
    if a.world_episodes is not None:
        c.world_episodes = int(a.world_episodes)
    if a.siblings is not None:
        c.siblings = int(a.siblings)
    if a.sets is not None:
        c.sets = [s for s in a.sets.split(",") if s]
        if not c.sets or set(c.sets) - set(SETS):
            _refuse(f"--sets takes {','.join(SETS)}")
    if c.siblings < 2:
        _refuse("E3 needs at least 2 siblings")
    return c


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=("timing", "size", "run", "recompute"), required=True)
    ap.add_argument("--training-dir")
    ap.add_argument("--atlas")
    ap.add_argument("--exp0110", help="EXP-0110 artifacts (calibration.json)")
    ap.add_argument("--turn-models", help="EXP-0126 models.pt")
    ap.add_argument("--start-models", help="EXP-0110 start_models.pt")
    ap.add_argument("--timing", help="timing.json (--mode size)")
    ap.add_argument("--sizes", help="sizes.json (--mode run)")
    ap.add_argument("--billed-vcpu-h", type=float, help="the tranche billed so far (--mode size)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int)
    ap.add_argument("--world-episodes", type=int)
    ap.add_argument("--siblings", type=int)
    ap.add_argument("--sets")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    if a.mode == "recompute":
        return recompute(out)
    cfg = _apply_filters(registered_config(a.dry_run), a)
    if a.mode == "size":
        if a.timing is None or a.billed_vcpu_h is None:
            _refuse("--mode size needs --timing and --billed-vcpu-h")
        timing = json.loads(Path(a.timing).read_text())
        if not a.dry_run:
            pp = prereg_problems()
            if timing.get("dry_run") is not False:
                pp.append("a real size needs a real timing.json")
            if pp:
                _refuse("; ".join(pp))
        sizes = {**size_rule(timing, cfg, float(a.billed_vcpu_h)), "dry_run": bool(a.dry_run),
                 "prereg_sha256": PREREG_V28_SHA256}
        out.mkdir(parents=True, exist_ok=True)
        ch._write_atomic(out / "sizes.json", sizes)
        print(f"[signal_terms] size: run {sizes['run']} world_episodes {sizes['world_episodes']} estimate "
              f"{sizes['estimate']['billed_vcpu_h']:.2f} vCPU-h (limit {sizes['limit_vcpu_h']:.2f}, stop "
              f"{sizes['stop_vcpu_h']:.2f}){'; ' + sizes['reason'] if sizes['reason'] else ''}", flush=True)
        return 0 if sizes["run"] else NOT_RUN_EXIT
    need = [k for k in ("training_dir", "atlas", "exp0110", "turn_models", "start_models") if getattr(a, k) is None]
    if need:
        _refuse(f"missing {['--' + k.replace('_', '-') for k in need]}")
    from . import m6_imitation as im

    inp = ch.load_inputs(a.training_dir, a.atlas, a.exp0110, a.turn_models, a.start_models)
    if a.mode == "run" and not a.dry_run:
        if a.sizes is None:
            _refuse("a real run needs --sizes")
        sizes = json.loads(Path(a.sizes).read_text())
        sp = sizes_problems(sizes, cfg)
        if sp:
            _refuse("; ".join(sp))
        cfg = STConfig.from_dict(sizes["config"])
    lists = fresh_lists(inp.train_worlds, cfg, a.dry_run)
    if a.dry_run:
        pr = list_problems(inp, lists, dry_run=True)
    else:
        pr = real_run_problems(inp=inp, source_commit=a.source_commit, lists=lists)
    if pr:
        _refuse("; ".join(pr))
    im.SOURCE_COMMIT = a.source_commit
    spec = {"format": "m6-signal-terms-spec-v1", "change": TAG, "mode": a.mode, "dry_run": bool(a.dry_run),
            "source_commit": a.source_commit, "prereg_sha256": PREREG_V28_SHA256, "config": asdict(cfg),
            "turn_models_sha256": _sha256(Path(inp.turn_models)),
            "start_models_sha256": _sha256(Path(inp.start_models)),
            "replenish_sigma_source": {"exp": "EXP-0127", "calibration_sha256": EXP0127_CALIBRATION_SHA256,
                                       "target_mean_abs_dfrac": EXP0127_TARGET_DFRAC}}
    try:
        if a.mode == "timing":
            doc = run_timing(inp, cfg, lists["timing"], out, a.workers, a.dry_run)
            print(f"[signal_terms] timing {json.dumps({k: doc[k] for k in ('episode_seconds', 'scale', 'valid')})} "
                  f"sets {json.dumps(doc['sets'], default=float)}", flush=True)
            return 0 if doc["valid"] else INVALID_EXIT
        t0 = time.time()
        run_sets(inp, cfg, lists["read"], out, a.workers, a.dry_run)
        spec["run_seconds"] = time.time() - t0
        spec["lists"] = {k: [list(x) for x in v] for k, v in lists.items()}
        return finalize(out, spec)
    except Refused as e:
        _refuse(str(e))


if __name__ == "__main__":
    sys.exit(main())
