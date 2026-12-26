"""add-champion-iteration-2 D3, task 2.1: search space v1 on `s7` and stage 0, the signal check (driver for 2.2).

**Search space v1 (D3 as accepted, ecb06121).** θ, 26 numbers on top of `s7` (`train/rb_s7.py`), every other weight
frozen. At θ = 0 nothing is patched: the play is `s7`'s code path bit for bit (a test). A producer's tier is the rule
`s7`'s floor was taught by (`eval/buffer_check.Floors`): `final` declares a product consumers order, `mid` another
composite, `raw` a primal producer. Each number is an offset from `s7`'s value:
- **A, the stock floor** (6): `floor_{g,k,c}_{final,mid}` on `rb_s7.heads_batch`'s floor `d = g relu(k z + c - y)`,
  per input row by its producer's tier (start EXP-0194's g 0.99935, k 2.00060, c -1.07e-5; g >= 0);
- **B, the expansion press** (3): `tog_{g,w,b}`, shared (start 0.26805, 1.38573, -1.08923; g >= 0, w >= 1e-3); it reads
  the tiered floors (`binds`, `load`);
- **C, the level head** (4): `lev_{a,s}_{final,mid}`: raw' = (1 + a) raw + s on the head's form-A output, before the
  floor (start 0; the raw tier has no input row, left out);
- **D, the toggles** (9): `gate_{restore,upgrade,expand}_{raw,mid,final}`, a shift of the gate logit after the press,
  before `ToggleDecode("acc:exp")` (start 0);
- **E, the accept head** (4): `acc_{logit,stock}_{final,mid}` by the accepting producer's tier, on
  `rb_accept_head.StudentAccept`'s default-accepted composite bids: the stock margin input + δ before the head, the
  decline logit + δ (start 0; raw suppliers' bids are never composite, left out). It never accepts what the default
  rejects.
The orderer is not searched.

**The step sizes (D3).** σ_i = the smallest |δ| at which ±δ on θ_i alone changes `CAL_TARGET` (2%) of the decisions it
acts on, by bisection, capped at `CAPS`; under 1% at the cap: dropped, named. A decision changes when its decoded
action differs (an asked input unit, a toggle bit, an accept bit). A-C on `s7`'s heads over EXP-0194's recorded
producer states (the arm `buf:peak` on the stage-0 worlds; they hold the composite producers' decisions only, with the
features the floor and the level read); D and E on the gate logits and accept inputs logged live in this run's base
plays (every producer's decision; the expansion accumulator replayed in play order).

**The objective (D3).** Per world-episode, paired against `s7` (θ = 0) on the same one: J_w = fill after W under θ -
fill under `s7` - P_w, P_w = 1 for a death where `s7` survived + max(0, 0.98 - working_end_θ / working_end_s7) +
max(0, (worst_s7 - 0.01) - worst_θ) (λ = 1; the worst-served consumer's fill after W, `gate.worst_fill_statistic`).
J = the equal-weight mean of J_w over the batch.

**Stage 0 (D3 as changed for power).** EXP-0194's 128 training worlds (`rb_s7_run.draws`), split by stratum (family x
size x regime) by sha256(`SPLIT_SALT` | world id) into A 32, B 32, H 64; a fixed batch of 16 per half, stratified (3 a
cell at 12, 1 at 42). 24 antithetic pairs ε_p ~ N(0, I) (seeded) play θ = ±σ⊙ε_p on both halves' batches (1,536 plays).
- d_ph = J(+) - J(-) on half h. **The statistic:** the correlation over the 24 pairs of d_pA with d_pB; **the null:**
  2,000 permutations of the pairs (`NULL_SEED`), its 95th percentile. Reported beside: the cosine of the two per-half
  estimates g_h = Σ_p w(rank d_ph) ε_p.
- **The direction** from all 48 differences: u = g / |g|, g = Σ_ph w(rank d_ph) ε_p (centred ranks), zero on every
  dropped parameter. **The steps:** θ = c √k σ⊙u over the k kept parameters, c in `STEPS` (0.5, 1, 2: a step of length
  c times a typical perturbation's), each on the 64 H worlds; a step gains when its J over H is above 3 SE (SE over
  worlds). A half missing a play is a problem, never a 0.
- **The reading:** `signal` (correlation above the null's 95th percentile and a step gains), `direction_only` (the
  correlation holds, no step gains), `no_signal`.
- **Events:** recorded on a seeded `RECORD_SHARE` of the perturbed plays and on every step play.

**Size:** the base plays (`s7` on every split world, 96, unrecorded but for their accept inputs) are the timing: every
later play is priced at its world's base seconds; wall = the base phase's own wall + max(CPU-s / workers, the longest
play) x 1.2 + setup + tail. An estimate over `LINE` (25 vCPU-h) stops the run (exit 3, `sizes.json`); the stop is 1.5 x
the estimate.

    python -m tokenomics.train.champion2_search --mode run|recompute --out-dir D [...]"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import platform
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable

import numpy as np

DRIVER = "tokenomics.train.champion2_search"
FORMAT = "champion2-signal-v1"
REPO = Path(__file__).resolve().parents[3]
DATASET = "EXP-0199-champion2-signal"
RECORDS = Path("/srv/research/event-data/EXP-0194-rb-s7-round/run/bf/records")  # EXP-0194's records (outside git)
EXP0194_ROWS = REPO / "experiments/EXP-0194-rb-s7-round/artifacts/rows.jsonl"  # episode id -> world of each record file
EXP0194_ROUND = REPO / "experiments/EXP-0194-rb-s7-round/artifacts/round.json"  # each record file's sha256
TIERS = ("raw", "mid", "final")
COMPOSITE = ("final", "mid")
TOGGLES = ("restore", "upgrade", "expand")
PARAMS: tuple[str, ...] = (
    *(f"floor_{x}_{t}" for t in COMPOSITE for x in ("g", "k", "c")),
    "tog_g", "tog_w", "tog_b",
    *(f"lev_{x}_{t}" for t in COMPOSITE for x in ("a", "s")),
    *(f"gate_{k}_{t}" for k in TOGGLES for t in TIERS),
    *(f"acc_{x}_{t}" for t in COMPOSITE for x in ("logit", "stock")),
)
GROUP = {p: ("A" if p.startswith("floor_") else "B" if p.startswith("tog_") else "C" if p.startswith("lev_")
             else "D" if p.startswith("gate_") else "E") for p in PARAMS}
CAPS = {p: (1.0 if p.split("_")[1] in ("g", "k", "w", "a") else 4.0) for p in PARAMS}  # scales / gains ±100%, else 4
CAL_TARGET, CAL_LOW, CAL_HIGH = 0.02, 0.01, 0.03
CAL_ITERS = 14
CAL_S = 900.0  # the calibration's own wall (one process, after the base), in the price
CLOSE_S = 0.35  # the parent's merge per recorded episode (EXP-0196: 0.353 s)
CAL_FILES = 16  # EXP-0194 record files the calibration reads (seeded, stratified by family x size)
SPLIT_SALT, BATCH_SALT, EPS_SEED, NULL_SEED, RECORD_SALT = ("champion2-signal-split", "champion2-signal-batch", 20261226,
                                                            20261227, "champion2-signal-record")
N_PAIRS, N_NULL, STEPS, GAIN_SE = 24, 2000, (0.5, 1.0, 2.0), 3.0
RECORD_SHARE = 0.10
WORKING_LINE, WORST_MARGIN, LAMBDA = 0.98, 0.01, 1.0
HORIZON, WARMUP = 100, 30
LINE, STOP_FACTOR, MARGIN = 25.0, 1.5, 1.2
SETUP_S, TAIL_S = 420.0, 1200.0
VCPU = {"ccx23": 4, "ccx33": 8, "ccx43": 16, "ccx53": 32}
ROWS = "plays.jsonl"
FAILURES = "failures.jsonl"


# --- the tiers and the wiring ---

_TIER_CACHE: dict[int, tuple[Any, dict[str, str]]] = {}


def tiers_of(config: Any) -> dict[str, str]:
    """pid -> `raw` / `mid` / `final` (`buffer_check.Floors`' rule, the one `s7`'s floor was taught by). The cache
    entry keeps its configuration, so a reused id never serves another world's tiers."""
    hit = _TIER_CACHE.get(id(config))
    if hit is None or hit[0] is not config:
        from ..eval.buffer_check import Floors

        fl = Floors(config, (), False)
        hit = (config, {str(p.id): fl.tier.get(str(p.id), "raw") for p in config.producer_configs})
        _TIER_CACHE[id(config)] = hit
    return hit[1]


def zero(theta: Mapping[str, float] | None) -> bool:
    return not theta or all(float(v) == 0.0 for v in theta.values())


def _vals(theta: Mapping[str, float], name: str, tiers: Sequence[str]) -> np.ndarray:
    return np.asarray([float(theta.get(f"{name}_{t}", 0.0)) for t in tiers], np.float32)


def transform(net: Any, fs: Sequence[Mapping[str, Any]], gates: Any, raw: Any, p: Any, m: Any,
              theta: Mapping[str, float]) -> tuple[Any, Any]:
    """`rb_s7.heads_batch`'s units on `s6`'s outputs (`R42.heads_batch`'s gates and raw level), with θ's A-D numbers:
    the level head's scale and shift per row tier, the floor per row tier, the press on the tiered floors, the toggle
    shifts per decision tier. With every offset 0 it equals `rb_s7.heads_batch` exactly (a test)."""
    import torch

    from . import rb_dagger_level_amend2 as A2
    from . import rb_s7 as S7

    dec_tier = [str(f.get("c2_tier", "raw")) for f in fs]
    gates2 = gates.clone()
    if raw.shape[0]:
        counts = [len(f["inputs"]) for f in fs]
        row_tier = list(np.repeat(dec_tier, counts))
        a, s = _vals(theta, "lev_a", row_tier), _vals(theta, "lev_s", row_tier)
        if a.any() or s.any():
            raw = raw * torch.from_numpy(1.0 + a) + torch.from_numpy(s)
        y = net.level_over_m(raw)
        z = torch.from_numpy(S7._z(fs, m).astype(np.float32))
        g = torch.clamp(net.floor_g + torch.from_numpy(_vals(theta, "floor_g", row_tier)), min=0.0)
        k = net.floor_k + torch.from_numpy(_vals(theta, "floor_k", row_tier))
        c = net.floor_c + torch.from_numpy(_vals(theta, "floor_c", row_tier))
        floor = k * z + c
        d = g * torch.relu(floor - y)
        raw2 = torch.where(d > 0, torch.log1p(y + d), raw)
        seg = torch.from_numpy(np.repeat(np.arange(len(fs)), counts).astype(np.int64))
        with torch.no_grad():
            yd, fd = y.detach().double(), floor.detach().double()
            binds = torch.zeros(len(fs), dtype=torch.float64).index_add_(0, seg, (fd > yd).double()).clamp(max=1.0)
            tot = torch.zeros(len(fs), dtype=torch.float64).index_add_(
                0, seg, torch.maximum(yd, fd) * torch.from_numpy(np.asarray(m, np.float64)))
            gl = np.stack([np.asarray(f["global"], np.float64)[0] for f in fs])
            lim = torch.from_numpy(np.round(np.expm1(gl[:, A2.COL_LIMIT])))
            load = torch.where(lim > 0, tot / lim.clamp(min=1.0), torch.zeros_like(tot))
        tg = torch.clamp(net.tog_g + float(theta.get("tog_g", 0.0)), min=0.0)
        tw = torch.clamp(net.tog_w + float(theta.get("tog_w", 0.0)), min=S7.W_MIN)
        tb = net.tog_b + float(theta.get("tog_b", 0.0))
        press = tg * torch.relu(S7.TOG_SCALE * (tw * (binds * load).float() + tb))
        gates2[:, S7.EXPANSION] = gates[:, S7.EXPANSION] + press
    else:
        raw2 = raw
    for j, tog in enumerate(TOGGLES):
        sh = _vals(theta, f"gate_{tog}", dec_tier)
        if sh.any():
            gates2[:, j] = gates2[:, j] + torch.from_numpy(sh)
    return gates2, raw2


def tiered_heads(theta: Mapping[str, float]) -> Callable[[Any, Sequence[Mapping[str, Any]]], tuple[Any, Any, Any, Any]]:
    """`rb_s7.heads_batch` with θ's A-D numbers (`transform` on `R42.heads_batch`'s outputs)."""
    from . import rb_dagger_42d as R42

    def heads(net: Any, fs: Sequence[Mapping[str, Any]]) -> tuple[Any, Any, Any, Any]:
        gates, raw, p, m = R42.heads_batch(net, fs)
        if not getattr(net, "s7", False):
            return gates, raw, p, m
        g2, r2 = transform(net, fs, gates, raw, p, m, theta)
        return g2, r2, p, m

    return heads


def shifted_accept(theta: Mapping[str, float], sink: list | None = None) -> type:
    """`rb_accept_head.StudentAccept` with θ's E numbers by the accepting producer's tier; `sink` collects each turn's
    (tier, inputs) of the default-accepted composites (the calibration's E states)."""
    from . import rb_accept_head as H

    class ShiftedAccept(H.StudentAccept):
        def __call__(self, env: Any, agent: str) -> np.ndarray:
            import torch

            from ..domain.producing_agent import TurnDecision
            from ..env.producer_turns import accept_slots, encode_accept_action

            pid = env._role[agent][1]
            pa = env.system.producing_agents[pid]
            d = pa.default_turn_decision()
            slots, x = H.bid_inputs(pa)
            tier = tiers_of(env.config).get(pid, "raw")
            if sink is not None and len(x):
                sink.append(("acc", tier, x.copy()))
            x2 = x.copy()
            if len(x2):
                x2[:, 1] += float(theta.get(f"acc_stock_{tier}", 0.0))
                with torch.no_grad():
                    lo = self.head(torch.from_numpy(x2)).numpy() + float(theta.get(f"acc_logit_{tier}", 0.0))
                dec = lo > 0.0
            else:
                dec = np.zeros(0, bool)
            accept = list(d.accept)
            for j, no in zip(slots, dec):
                if no:
                    accept[j] = False
            self.rows.append({"cycle": int(env.system.cycle_counter), "producer": pid, "composites": len(slots),
                              "declined": int(dec.sum())})
            return encode_accept_action(TurnDecision(tuple(accept), d.bid_priority, d.reservation_priority,
                                                     d.pending_priority), accept_slots(env.spec_))

    return ShiftedAccept


@contextlib.contextmanager
def applied(theta: Mapping[str, float] | None, sink: list | None = None, force: bool = False) -> Iterator[None]:
    """θ applied to `s7`'s play (module attributes, restored after). θ = 0 and no sink: nothing is patched. A sink (the
    base plays) collects each turn's accept inputs (`("acc", tier, x)`) and each producing decision's gate logits
    (`("gate", pid, cycle, tier, logits)`), the calibration's live states; collecting changes no decision."""
    from . import rb_accept_head as H
    from . import rb_s7 as S7
    from . import rb_student_v2 as v2

    th = dict(theta or {})
    if zero(th) and sink is None and not force:
        yield
        return
    saved = (S7.heads_batch, v2.producer_features, H.StudentAccept)
    orig = v2.producer_features
    inner = tiered_heads(th) if (force or not zero(th)) else S7.heads_batch

    def features(env: Any, pid: str, view: Any, *a: Any, **k: Any) -> Any:
        return orig(env, pid, view, *a, **k) | {"c2_tier": tiers_of(env.config).get(pid, "raw"), "c2_pid": pid,
                                                 "c2_cycle": int(env.system.cycle_counter)}

    def heads(net: Any, fs: Sequence[Mapping[str, Any]]) -> tuple[Any, Any, Any, Any]:
        out = inner(net, fs)
        if sink is not None and getattr(net, "s7", False):
            for f, lg in zip(fs, out[0].detach().numpy()):
                if "c2_pid" in f:
                    sink.append(("gate", f["c2_pid"], f["c2_cycle"], f["c2_tier"], np.asarray(lg, np.float64)))
        return out

    try:
        S7.heads_batch = heads  # type: ignore[assignment]
        v2.producer_features = features  # type: ignore[assignment]
        H.StudentAccept = shifted_accept(th, sink)  # type: ignore[assignment, misc]
        yield
    finally:
        S7.heads_batch, v2.producer_features, H.StudentAccept = saved  # type: ignore[assignment, misc]


# --- the objective ---


def summary(row: Mapping[str, Any]) -> dict[str, Any]:
    """The cells the objective reads from a gate row (after W)."""
    from ..eval import gate as G

    r = G.row_from_dict(row)
    a = G.after_warmup(r, int(r.warmup_cycles))
    fill = float(r.aw_units) / float(r.aw_ordered_units) if r.aw_ordered_units else None
    return {"fill": fill, "dead": bool(r.dead), "working_end": r.working_end,
            "worst": G.worst_fill_statistic([a]), "aw_units": float(r.aw_units)}


def j_world(s: Mapping[str, Any], base: Mapping[str, Any]) -> dict[str, float]:
    """J_w and its penalty terms, paired against `s7`'s play of the same world-episode (λ = 1)."""
    death = 1.0 if (s["dead"] and not base["dead"]) else 0.0
    wb, wt = base["working_end"], s["working_end"]
    work = max(0.0, WORKING_LINE - float(wt) / float(wb)) if wb else 0.0
    worst = max(0.0, (float(base["worst"]) - WORST_MARGIN) - float(s["worst"])) \
        if base["worst"] is not None and s["worst"] is not None else 0.0
    gain = (s["fill"] or 0.0) - (base["fill"] or 0.0)
    pen = LAMBDA * (death + work + worst)
    return {"J": gain - pen, "gain": gain, "death": death, "working": work, "worst": worst}


# --- the worlds and the plan ---


def worlds(filters: Mapping[str, Any] | None = None) -> list[Any]:
    from . import rb_s7_run as R

    return R.draws(filters)


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def calibration_files(n_files: int = CAL_FILES) -> list[str]:
    """The record files the calibration reads (episode ids), as `calibration_states` picks them."""
    rows = [json.loads(x) for x in EXP0194_ROWS.read_text().splitlines()]
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        cells[(r["family"], int(r["size"]))].append(r)
    per = max(1, n_files // max(1, len(cells)))
    return [str(r["es_episode_id"]) for k in sorted(cells)
            for r in sorted(cells[k], key=lambda r: _h("champion2-cal", r["world"]))[:per]]


def _h(salt: str, wid: str) -> str:
    return hashlib.sha256(f"{salt}|{wid}".encode()).hexdigest()


def split(draws: Sequence[Any], held_share: float = 0.5) -> dict[str, list[str]]:
    """A / B / H by stratum (family x size x regime), each stratum's draws in sha256 order: a quarter to A, a quarter to
    B, the rest to H."""
    cells: dict[tuple, list[Any]] = defaultdict(list)
    for d in draws:
        cells[(d.family, d.size, d.regime)].append(d)
    out: dict[str, list[str]] = {"A": [], "B": [], "H": []}
    for k in sorted(cells):
        ws = sorted((d.world_id for d in cells[k]), key=lambda w: _h(SPLIT_SALT, w))
        q = max(1, int(round(len(ws) * (1 - held_share) / 2)))
        out["A"] += ws[:q]
        out["B"] += ws[q:2 * q]
        out["H"] += ws[2 * q:]
    return out


def batch(draws: Sequence[Any], half: Sequence[str], share: float = 0.5) -> list[str]:
    """A half's fixed batch: per stratum `share` of its worlds in the half, by sha256 order (16 of 32)."""
    by = {d.world_id: d for d in draws}
    cells: dict[tuple, list[str]] = defaultdict(list)
    for w in half:
        d = by[w]
        cells[(d.family, d.size, d.regime)].append(w)
    out = []
    for k in sorted(cells):
        ws = sorted(cells[k], key=lambda w: _h(BATCH_SALT, w))
        out += ws[:max(1, int(round(len(ws) * share)))]
    return out


def epsilons(n: int = N_PAIRS, seed: int = EPS_SEED) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n, len(PARAMS)))


def theta_of(sigma: Mapping[str, float], vec: np.ndarray) -> dict[str, float]:
    """θ = σ ⊙ vec over the searched parameters (a dropped one, σ = 0, stays 0)."""
    return {p: float(sigma.get(p, 0.0)) * float(v) for p, v in zip(PARAMS, vec) if float(sigma.get(p, 0.0)) != 0.0}


def job_of(d: Any, theta: Mapping[str, float], tag: str, record: bool, horizon: int, collect: bool = False,
           warmup: int | None = None) -> dict:
    from ..eval import buffer_check as B
    from ..eval import gate_cli as g
    from ..eval import gate_rebuilt as grb
    from ..eval.gate import CANDIDATE
    from ..eval.roster import Roster, RosterMember
    from . import rb_s7_run as R

    one = Roster(name="c2", replicates=1, members=(RosterMember("entity_planner", "makeable_split", "joint_stack",
                                                                 False),))
    (j,) = [x for x in g.build_jobs([R.entry(d)], one, grb.SUBJECT) if x["subject"] == CANDIDATE]
    from ..eval.champion2_map import S7_PT

    job = dict(j) | {"arm": B.S7_ARM, "kind": "arm", "family": d.family, "twin": False, "s7_models": str(S7_PT),
                     "theta": dict(theta), "tag": tag, "record": record, "collect": collect}
    if warmup is not None:  # a dry run's shorter warm-up (horizon-12 smokes)
        job["warmup_cycles"] = int(warmup)
    key = B.key_of(job)
    return job | {"key": f"{key}|{tag}"}


def record_pick(key: str) -> bool:
    return int(_h(RECORD_SALT, key)[:8], 16) / 16 ** 8 < RECORD_SHARE


# --- plays (in workers) ---


def _init(horizon: int, pair: tuple[str, str]) -> None:
    from ..eval import buffer_check as B

    B._init(horizon, pair)


def play(args: tuple[dict, str, str]) -> dict[str, Any]:
    from ..eval import buffer_check as B
    from ..eval import gate_cli as g

    job, out, dataset = args
    t0 = time.perf_counter()
    sink: list | None = [] if job.get("collect") else None
    base = {"key": job["key"], "world": job["world"], "size": int(job["size"]), "episode": int(job["episode"]),
            "tag": job["tag"], "arm": job["tag"], "theta": job["theta"]}
    try:
        with applied(job["theta"], sink):
            if job.get("record"):
                r = B.play((job | {"key": job["key"]}, out, dataset))
                if "failure" in r:
                    return base | {"failure": r["failure"], "check": r.get("check"), "message": r.get("message")}
                row, eid = r["row"], r["es_episode_id"]
            else:
                gj = {k: v for k, v in job.items() if k not in ("theta", "tag", "record", "collect")}
                row = g.run_job(gj)
                if "check" in row:
                    return base | {"failure": row.get("error_type"), "check": row["check"],
                                   "message": str(row.get("message", ""))[:2000]}
                row, eid = {k: v for k, v in row.items() if not k.startswith("__")}, None
    except Exception as exc:  # noqa: BLE001 - every play failure is a row
        return base | {"failure": type(exc).__name__, "check": "exception", "message": str(exc)[:2000]}
    if sink is not None:
        live = Path(out) / "live"
        live.mkdir(parents=True, exist_ok=True)
        acc = [r for r in sink if r[0] == "acc"]
        gat = [r for r in sink if r[0] == "gate"]
        np.savez_compressed(live / f"{_h('live', job['key'])[:16]}.npz",
                            acc_tiers=np.asarray([r[1] for r in acc for _ in range(len(r[2]))]),
                            acc_x=np.concatenate([r[2] for r in acc]) if acc else np.zeros((0, 4), np.float32),
                            gate_pid=np.asarray([r[1] for r in gat]), gate_cycle=np.asarray([r[2] for r in gat]),
                            gate_tier=np.asarray([r[3] for r in gat]),
                            gate_logits=np.stack([r[4] for r in gat]) if gat else np.zeros((0, 3)))
    return base | {"summary": summary(row), "row_sha256": hashlib.sha256(json.dumps(row, sort_keys=True, default=str)
                                                                         .encode()).hexdigest(),
                   "es_episode_id": eid, "seconds": round(time.perf_counter() - t0, 3)} | \
        ({"row": row} if eid is not None else {})


def _lines(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def _append(p: Path, d: Mapping[str, Any]) -> None:
    with p.open("a") as fh:
        fh.write(json.dumps(d, sort_keys=True, default=str) + "\n")


def _write(p: Path, doc: Mapping[str, Any]) -> None:
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True, default=str) + "\n")
    tmp.replace(p)


def play_all(out: Path, jobs: Sequence[dict], dataset: str, workers: int, horizon: int, con: Any,
             log: Callable[[str], None]) -> None:
    from ..eval import gate_v4_labeller as LB
    from ..eval.champion2_map import HEAD, S6

    have = {r["key"] for r in _lines(out / ROWS)} | {f["key"] for f in _lines(out / FAILURES)}
    todo = [j for j in jobs if j["key"] not in have]
    if not todo:
        return
    eids: list[str] = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=_init,
                             initargs=(horizon, (str(S6), str(HEAD)))) as pool:
        for f in as_completed([pool.submit(play, (j, str(out), dataset)) for j in todo]):
            r = f.result()
            if "failure" in r:
                _append(out / FAILURES, r)
                log(f"[c2] FAILURE {r['key']}: {r['check']} {str(r['message'])[:200]}")
                continue
            _append(out / ROWS, r)
            if r.get("es_episode_id"):
                eids.append(r["es_episode_id"])
                if len(eids) >= 16:
                    LB._close(out, con, eids, log)
                    eids = []
    if eids:
        LB._close(out, con, eids, log)


# --- the step calibration ---


def calibration_states(n_files: int = CAL_FILES) -> list[tuple[list, list]]:
    """EXP-0194's recorded producer states (already in the heads' format), `n_files` record files chosen per stratum
    (family x size) by sha256 order; each a list of (features with `c2_tier`, label) in record order."""
    from . import rb_dagger as dg
    from . import rb_s7_run as R

    rows = [json.loads(x) for x in EXP0194_ROWS.read_text().splitlines()]
    shas = json.loads(EXP0194_ROUND.read_text())["records_sha256"]
    by_world = {d.world_id: d for d in R.draws()}
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        cells[(r["family"], int(r["size"]))].append(r)
    picks: list[dict] = []
    per = max(1, n_files // max(1, len(cells)))
    for k in sorted(cells):
        picks += sorted(cells[k], key=lambda r: _h("champion2-cal", r["world"]))[:per]
    out = []
    for r in picks:
        tiers = tiers_of(R.entry(by_world[r["world"]]).config())
        path = RECORDS / f"{r['es_episode_id']}.pkl.gz"
        if _sha(path) != shas[str(r["es_episode_id"])]:
            raise ValueError(f"{path} does not hash to EXP-0194's round.json records_sha256")
        recs = dg.load_records(path)["producer"]
        out.append(([f | {"c2_tier": tiers.get(str(y["pid"]), "raw")} for f, y in recs], [y for _, y in recs]))
    return out


def trunk_cache(net: Any, states: Sequence[tuple[list, list]], chunk: int = 512) -> list[list[tuple]]:
    """`s6`'s outputs on the states, once (θ never touches them)."""
    import torch

    from . import rb_dagger_42d as R42

    out = []
    with torch.no_grad():
        for fs, _ys in states:
            out.append([(fs[i:i + chunk], *R42.heads_batch(net, fs[i:i + chunk])) for i in range(0, len(fs), chunk)])
    return out


def actions(net: Any, states: Sequence[tuple[list, list]], cache: Sequence[Sequence[tuple]],
            theta: Mapping[str, float]) -> list[dict[str, np.ndarray]]:
    """Per state set the decoded A-D actions under θ: the asked units per input row (round(max(0, L-hat - position))),
    the three toggle bits (`ToggleDecode("acc:exp")`, its accumulator replayed in record order), and each row's and
    decision's tier."""
    import torch

    from . import rb_dagger_level as L
    from . import rb_dagger_level_amend as A

    out = []
    for (fs_all, ys), chunks in zip(states, cache):
        dec = A.ToggleDecode("acc:exp")
        asks, bits, rt, dt = [], [], [], []
        i = 0
        with torch.no_grad():
            for fs, gates, raw, p, m in chunks:
                g2, r2 = transform(net, fs, gates, raw, p, m, theta)
                if r2.shape[0]:  # the asks as the decode caps them (`ACT_TOP` x m under the headroom bound)
                    lev = net.level_over_m(r2).double().numpy() * m
                    asks.append(np.round(np.minimum(np.maximum(0.0, lev - p), L.ACT_TOP * m)))
                    rt += list(np.repeat([str(f.get("c2_tier", "raw")) for f in fs], [len(f["inputs"]) for f in fs]))
                for f, y, lg in zip(fs, ys[i:i + len(fs)], g2.numpy()):
                    b, _p = dec.bits(str(y["pid"]), int(y["cycle"]), lg)
                    bits.append(b)
                    dt.append(str(f.get("c2_tier", "raw")))
                i += len(fs)
        out.append({"asks": np.concatenate(asks) if asks else np.zeros(0), "bits": np.asarray(bits, bool),
                    "row_tier": np.asarray(rt), "dec_tier": np.asarray(dt)})
    return out


def change_rate(base: Sequence[Mapping[str, np.ndarray]], now: Sequence[Mapping[str, np.ndarray]], p: str) -> float:
    """The share of the decisions `p` acts on whose decoded action differs: A / C its tier's input rows; B the
    composite decisions' expansion bits; D its toggle's bits on its tier's decisions."""
    g, n, ch = GROUP[p], 0, 0
    tier = p.rsplit("_", 1)[1]
    for b0, b1 in zip(base, now):
        if g in ("A", "C"):
            sel = b0["row_tier"] == tier
            n += int(sel.sum())
            ch += int((b0["asks"][sel] != b1["asks"][sel]).sum())
        else:
            k = 2 if g == "B" else TOGGLES.index(p.split("_")[1])
            sel = np.isin(b0["dec_tier"], COMPOSITE) if g == "B" else b0["dec_tier"] == tier
            n += int(sel.sum())
            ch += int((b0["bits"][sel, k] != b1["bits"][sel, k]).sum())
    return ch / n if n else 0.0


def _accept_change(head: Any, x: np.ndarray, p: str, delta: float) -> float:
    import torch

    if not len(x):
        return 0.0
    with torch.no_grad():
        lo0 = head(torch.from_numpy(x)).numpy()
        if p.startswith("acc_stock"):
            x2 = x.copy()
            x2[:, 1] += delta
            lo1 = head(torch.from_numpy(x2)).numpy()
        else:
            lo1 = lo0 + delta
    return float(((lo0 > 0) != (lo1 > 0)).mean())


def gate_change(live: Sequence[Mapping[str, np.ndarray]], p: str, delta: float) -> float:
    """D on the base plays' logged gate logits: the toggle's bit on its tier's decisions, decoded by
    `ToggleDecode("acc:exp")` in play order with and without the shift."""
    from . import rb_dagger_level_amend as A

    k, tier = TOGGLES.index(p.split("_")[1]), p.rsplit("_", 1)[1]
    n = ch = 0
    for z in live:
        if not len(z["gate_pid"]):
            continue
        d0, d1 = A.ToggleDecode("acc:exp"), A.ToggleDecode("acc:exp")
        for pid, c, t, lg in zip(z["gate_pid"], z["gate_cycle"], z["gate_tier"], z["gate_logits"]):
            b0, _ = d0.bits(str(pid), int(c), lg)
            lg1 = np.array(lg, np.float64)
            if str(t) == tier:
                lg1[k] += delta
            b1, _ = d1.bits(str(pid), int(c), lg1)
            if str(t) == tier:
                n += 1
                ch += int(b0[k] != b1[k])
    return ch / n if n else 0.0


def calibrate(states: Sequence[tuple[list, list]], accept_x: Mapping[str, np.ndarray],
              params: Sequence[str] = PARAMS, iters: int = CAL_ITERS,
              live: Sequence[Mapping[str, np.ndarray]] = ()) -> dict[str, Any]:
    """σ per parameter by bisection on |δ| for a change rate of `CAL_TARGET` (the mean of +δ and -δ alone); dropped when
    the rate at the cap is under `CAL_LOW`."""
    from ..eval.champion2_map import HEAD, S7_PT
    from . import rb_accept_head as H
    from . import rb_dagger_level as L
    from . import rb_s7 as S7

    head = H.load_head(str(HEAD))
    with S7.s7_heads(), L._Patched():
        net, _so = S7.load_s7(str(S7_PT))
        net.eval()
        cache = trunk_cache(net, states) if any(GROUP[p] in "ABC" for p in params) else []
        base = actions(net, states, cache, {}) if cache else []

        def rate(p: str, delta: float) -> float:
            if GROUP[p] == "E":
                x = accept_x.get(p.rsplit("_", 1)[1], np.zeros((0, 4), np.float32))
                return 0.5 * (_accept_change(head, x, p, delta) + _accept_change(head, x, p, -delta))
            if GROUP[p] == "D":
                return 0.5 * (gate_change(live, p, delta) + gate_change(live, p, -delta))
            return 0.5 * sum(change_rate(base, actions(net, states, cache, {p: sg * delta}), p) for sg in (1.0, -1.0))

        out: dict[str, Any] = {}
        for p in params:
            cap = CAPS[p]
            at_cap = rate(p, cap)
            if at_cap < CAL_LOW:
                out[p] = {"sigma": 0.0, "rate": at_cap, "dropped": True,
                          "why": f"rate {at_cap:.4f} under {CAL_LOW} at the cap {cap}"}
                continue
            lo, hi = 0.0, cap
            for _ in range(iters):
                mid = 0.5 * (lo + hi)
                if rate(p, mid) < CAL_TARGET:
                    lo = mid
                else:
                    hi = mid
            r = rate(p, hi)
            out[p] = {"sigma": hi, "rate": r, "dropped": False, "capped": r < CAL_TARGET, "high": r > CAL_HIGH}
    return out


# --- the reading ---


def _centred_ranks(x: np.ndarray) -> np.ndarray:
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r / max(1, len(x) - 1) - 0.5


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na and nb else 0.0


def half_j(plays: Mapping[tuple[str, str], Mapping[str, Any]], base: Mapping[str, Mapping[str, Any]],
           ws: Sequence[str], tag: str) -> float | None:
    js = [j_world(plays[(w, tag)]["summary"], base[w]["summary"])["J"] for w in ws if (w, tag) in plays]
    return statistics.fmean(js) if len(js) == len(ws) and js else None


def signal_reading(plays: Mapping[tuple[str, str], Mapping[str, Any]], base: Mapping[str, Mapping[str, Any]],
                   batches: Mapping[str, Sequence[str]], eps: np.ndarray,
                   sigma: Mapping[str, float] | None = None) -> dict[str, Any]:
    """The pairs' differences per half, the correlation and its null, the per-half cosine, the direction (zero on a
    dropped parameter). A half missing a play is a problem, never a 0."""
    missing = [f"{h} p{p}{sg}" for h in "AB" for p in range(len(eps)) for sg in "+-"
               if half_j(plays, base, batches[h], f"p{p}{sg}") is None]
    if missing:
        return {"problems": [f"half-J missing: {m}" for m in missing][:50]}
    d = {h: np.asarray([half_j(plays, base, batches[h], f"p{p}+") - half_j(plays, base, batches[h], f"p{p}-")
                        for p in range(len(eps))]) for h in "AB"}
    corr = _corr(d["A"], d["B"])
    rng = np.random.default_rng(NULL_SEED)
    null = np.asarray([_corr(d["A"], d["B"][rng.permutation(len(eps))]) for _ in range(N_NULL)])
    q95 = float(np.quantile(null, 0.95))
    gh = {h: _centred_ranks(d[h]) @ eps for h in "AB"}
    w = _centred_ranks(np.concatenate([d["A"], d["B"]]))
    g = w @ np.concatenate([eps, eps])
    if sigma is not None:
        g = np.where(kept(sigma), g, 0.0)
    u = g / np.linalg.norm(g) if np.linalg.norm(g) else g
    return {"d": {h: d[h].tolist() for h in d}, "corr": corr, "null_q95": q95, "corr_holds": corr > q95,
            "cosine_halves": _cos(gh["A"], gh["B"]), "direction": u.tolist()}


def kept(sigma: Mapping[str, float]) -> np.ndarray:
    return np.asarray([float(sigma.get(p, 0.0)) != 0.0 for p in PARAMS])


def step_theta(sigma: Mapping[str, float], u: Sequence[float], c: float) -> dict[str, float]:
    """θ = c √k σ⊙u over the k kept parameters (u unit on them): a step 1 has a typical perturbation's norm."""
    return theta_of(sigma, np.asarray(u) * c * math.sqrt(int(kept(sigma).sum())))


def step_reading(plays: Mapping[tuple[str, str], Mapping[str, Any]], base: Mapping[str, Mapping[str, Any]],
                 held: Sequence[str]) -> dict[str, Any]:
    out = {}
    for c in STEPS:
        tag = f"step{c}"
        js = [j_world(plays[(w, tag)]["summary"], base[w]["summary"]) for w in held if (w, tag) in plays]
        vals = [x["J"] for x in js]
        mean = statistics.fmean(vals) if vals else None
        se = statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else None
        out[str(c)] = {"J": mean, "se": se, "worlds": len(vals), "gains": bool(mean is not None and se is not None
                                                                                   and mean > GAIN_SE * se),
                       "gain_mean": statistics.fmean(x["gain"] for x in js) if js else None,
                       "penalised": sum(1 for x in js if x["death"] or x["working"] or x["worst"])}
    return out


# --- the run ---


def run(out: Path, *, workers: int, type_: str, source_commit: str, dataset: str, dry_run: bool = False,
        horizon: int = HORIZON, filters: Mapping[str, Any] | None = None, pairs: int = N_PAIRS,
        cal_files: int = CAL_FILES, cal_iters: int = CAL_ITERS, warmup: int | None = None,
        log: Callable[[str], None] = print) -> int:
    from ..eval import buffer_check as B
    from ..eval.events import store

    f = dict(filters or {})
    if not dry_run and (f or horizon != HORIZON or pairs != N_PAIRS or cal_files != CAL_FILES or
                        cal_iters != CAL_ITERS or warmup is not None):
        raise ValueError("filters, another horizon, warm-up, pair count or calibration sample need --dry-run")
    if not dry_run and (len(source_commit) != 40 or any(c not in "0123456789abcdef" for c in source_commit)):
        raise ValueError("a real run needs a full 40-hex --source-commit")
    if not dry_run and platform.machine() not in ("x86_64", "AMD64"):
        raise ValueError(f"a real run needs an x86 host, got {platform.machine()}")
    draws = worlds({k: v for k, v in f.items() if k in ("per_cell", "sizes", "families", "regimes")})
    by = {d.world_id: d for d in draws}
    sp_ = split(draws)
    batches = {h: batch(draws, sp_[h]) for h in "AB"}
    held = sp_["H"]
    if "held" in f:
        held = held[: int(f["held"])]
    if "batch" in f:
        batches = {h: b[: int(f["batch"])] for h, b in batches.items()}
    eps = epsilons(pairs)
    out.mkdir(parents=True, exist_ok=True)
    pins = {"format": FORMAT, "driver": DRIVER, "dataset": dataset, "horizon": horizon, "dry_run": dry_run,
            "filters": f, "pairs": pairs, "cal_files": cal_files, "source_commit": source_commit, "split": sp_,
            "batches": batches, "held": held, "params": list(PARAMS), "steps": list(STEPS), "line": LINE,
            "seeds": {"eps": EPS_SEED, "null": NULL_SEED}, "record_share": RECORD_SHARE, "cal_iters": cal_iters,
            "warmup": warmup}
    plan_p = out / "plan.json"
    if plan_p.exists() and json.loads(plan_p.read_text())["pins"] != pins:
        raise ValueError(f"{out} holds a run with other pins; refusing to resume")
    if not plan_p.exists():
        _write(plan_p, {"pins": pins, "host": {"machine": platform.machine(), "node": platform.node()}})
    con = store.connect(memory="2GB")
    t0 = time.time()
    # 1. the base: `s7` on every planned world (its accept inputs collected), the timing
    planned = sorted(set(batches["A"]) | set(batches["B"]) | set(held))
    play_all(out, [job_of(by[w], {}, "base", False, horizon, collect=True, warmup=warmup) for w in planned], dataset, workers,
             horizon, con, log)
    if _lines(out / FAILURES):
        return finalise(out, dataset, source_commit, con, log)
    base = {r["world"]: r for r in _lines(out / ROWS) if r["tag"] == "base"}
    sizes_p = out / "sizes.json"
    if not sizes_p.exists():
        w = VCPU[type_]
        secs = {k: float(v["seconds"]) for k, v in base.items()}
        cpu = 2 * pairs * sum(secs[x] for x in (*batches["A"], *batches["B"])) + len(STEPS) * sum(secs[x] for x in held)
        longest = max(secs.values())
        n_rec = sum(record_pick(job_of(by[x], {}, f"p{p}{sg}", False, horizon)["key"]) for p in range(pairs)
                    for sg in "+-" for x in (*batches["A"], *batches["B"])) + len(STEPS) * len(held)
        merge = n_rec * CLOSE_S  # the recorded plays' serial merge in the parent
        wall = (time.time() - t0) + CAL_S + max(cpu / w, longest) * MARGIN + merge + SETUP_S + TAIL_S
        est = wall * w / 3600
        sz = {"type": type_, "workers": w, "cpu_s": round(cpu, 1), "longest_s": round(longest, 1),
              "recorded_plays": n_rec, "merge_s": round(merge, 1),
              "base_wall_s": round(time.time() - t0, 1), "wall_s": round(wall, 1), "estimate_vcpu_h": round(est, 3),
              "stop_vcpu_h": round(STOP_FACTOR * est, 3), "tail_s": TAIL_S, "line": LINE,
              "run": est <= LINE or dry_run}
        _write(sizes_p, sz)
    sz = json.loads(sizes_p.read_text())
    if not sz["run"]:
        log(f"[c2] no run: estimate {sz['estimate_vcpu_h']} over {LINE}")
        return 3
    log(f"[c2] estimate {sz['estimate_vcpu_h']} vCPU-h, stop {sz['stop_vcpu_h']}")
    # 2. the step sizes
    steps_p = out / "steps.json"
    if not steps_p.exists():
        acc: dict[str, list] = defaultdict(list)
        live = []
        for p in sorted((out / "live").glob("*.npz")) if (out / "live").is_dir() else []:
            z = dict(np.load(p))
            live.append(z)
            for t in COMPOSITE:
                acc[t].append(z["acc_x"][z["acc_tiers"] == t])
        accept_x = {t: np.concatenate(v) if v else np.zeros((0, 4), np.float32) for t, v in acc.items()}
        cal = calibrate(calibration_states(cal_files), accept_x, live=live, iters=cal_iters)
        _write(steps_p, {"calibration": cal, "sigma": {p: v["sigma"] for p, v in cal.items()},
                         "dropped": sorted(p for p, v in cal.items() if v["dropped"]),
                         "high": sorted(p for p, v in cal.items() if v.get("high")),
                         "accept_rows": {t: int(len(v)) for t, v in accept_x.items()},
                         "inputs": calibration_inputs(out, cal_files)})
    sigma = json.loads(steps_p.read_text())["sigma"]
    # 3. the pairs on both halves' batches
    jobs = []
    for p, e in enumerate(eps):
        for s, sign in (("+", 1.0), ("-", -1.0)):
            th = theta_of(sigma, sign * e)
            for w in (*batches["A"], *batches["B"]):
                j = job_of(by[w], th, f"p{p}{s}", False, horizon, warmup=warmup)
                jobs.append(j | {"record": record_pick(j["key"])})
    play_all(out, sorted(jobs, key=lambda j: -float(base[j["world"]]["seconds"])), dataset, workers, horizon, con, log)
    if _lines(out / FAILURES):
        return finalise(out, dataset, source_commit, con, log)
    # 4. the direction and the steps on H
    plays = {(r["world"], r["tag"]): r for r in _lines(out / ROWS)}
    sig = signal_reading(plays, base, batches, eps, sigma)
    if "problems" in sig:
        return finalise(out, dataset, source_commit, con, log)
    step_jobs = [job_of(by[w], step_theta(sigma, sig["direction"], c), f"step{c}", True, horizon, warmup=warmup)
                 for c in STEPS for w in held]
    play_all(out, step_jobs, dataset, workers, horizon, con, log)
    return finalise(out, dataset, source_commit, con, log)


def calibration_inputs(out: Path, cal_files: int) -> dict[str, Any]:
    """The calibration's inputs by sha256: EXP-0194's record files it reads and the base plays' live logs."""
    return {"records": {e: _sha(RECORDS / f"{e}.pkl.gz") for e in calibration_files(cal_files)},
            "live": {p.name: _sha(p) for p in sorted((out / "live").glob("*.npz"))} if (out / "live").is_dir() else {}}


def planned_keys(pins: Mapping[str, Any]) -> dict[str, list[str]]:
    """Every play the plan names, by tag, rebuilt from the pins (the base, the pairs, the steps)."""
    draws = {d.world_id: d for d in worlds({k: v for k, v in pins["filters"].items()
                                            if k in ("per_cell", "sizes", "families", "regimes")})}
    h, wu = int(pins["horizon"]), pins.get("warmup")
    out: dict[str, list[str]] = defaultdict(list)
    for w in sorted(set(pins["batches"]["A"]) | set(pins["batches"]["B"]) | set(pins["held"])):
        out["base"].append(job_of(draws[w], {}, "base", False, h, warmup=wu)["key"])
    for p in range(int(pins["pairs"])):
        for sg in "+-":
            for w in (*pins["batches"]["A"], *pins["batches"]["B"]):
                out["pairs"].append(job_of(draws[w], {}, f"p{p}{sg}", False, h, warmup=wu)["key"])
    for c in STEPS:
        for w in pins["held"]:
            out["steps"].append(job_of(draws[w], {}, f"step{c}", True, h, warmup=wu)["key"])
    return out


def _read(out: Path) -> dict[str, Any]:
    pins = json.loads((out / "plan.json").read_text())["pins"]
    rows = _lines(out / ROWS)
    fails = _lines(out / FAILURES)
    base = {r["world"]: r for r in rows if r["tag"] == "base"}
    plays = {(r["world"], r["tag"]): r for r in rows}
    doc: dict[str, Any] = {"format": f"{FORMAT}-reading", "dry_run": pins["dry_run"],
                           "status": "invalid" if fails else "valid",
                           "problems": [f"play failed: {x['key']} {x.get('check')}" for x in fails][:50]}
    if fails or not (out / "steps.json").exists():
        return doc
    steps = json.loads((out / "steps.json").read_text())
    eps = epsilons(int(pins["pairs"]))
    sig = signal_reading(plays, base, pins["batches"], eps, steps["sigma"])
    if "problems" in sig:
        return doc | {"status": "invalid", "problems": sig["problems"]}
    st = step_reading(plays, base, pins["held"])
    have = {r["key"] for r in rows}
    planned = planned_keys(pins)
    problems = [f"planned play missing: {k}" for ks in planned.values() for k in ks if k not in have][:50]
    for c in STEPS:  # each step play's θ = the step the direction and σ give
        want = step_theta(steps["sigma"], sig["direction"], c)
        problems += [f"step{c} {w}: θ differs from step_theta" for w in pins["held"]
                     if (w, f"step{c}") in plays and json.dumps(plays[(w, f"step{c}")]["theta"], sort_keys=True)
                     != json.dumps(want, sort_keys=True)][:10]
    gains = any(v["gains"] for v in st.values())
    label = "signal" if sig["corr_holds"] and gains else "direction_only" if sig["corr_holds"] else "no_signal"
    return doc | {"status": "invalid" if problems else "valid", "problems": problems[:50],
                  "reading": label, "signal": sig, "steps": st, "sigma": steps["sigma"], "dropped": steps["dropped"],
                  "high": steps.get("high", []), "kept": int(kept(steps["sigma"]).sum()),
                  "base_fill_mean": statistics.fmean(b["summary"]["fill"] or 0.0 for b in base.values()) if base
                  else None}


def finalise(out: Path, dataset: str, source_commit: str, con: Any, log: Callable[[str], None] = print) -> int:
    from ..eval import buffer_check as B

    if any(r.get("es_episode_id") for r in _lines(out / ROWS)):
        B.finish_events(out, con, source_commit, dataset)
    doc = _read(out) | {"source_commit": source_commit, "time": datetime.now(timezone.utc).isoformat()}
    _write(out / "reading.json", doc)
    log(f"[c2] {doc['status']}: {doc.get('reading')} corr {doc.get('signal', {}).get('corr')}")
    return 0 if doc["status"] == "valid" else 2


READ_KEYS = ("status", "reading", "signal", "steps", "sigma", "dropped", "high", "kept", "problems")


def recompute(out: Path, calibrate_again: bool = True) -> list[str]:
    """The reading rebuilt equal from the plays and steps.json (the step θs, every planned play); the calibration's
    inputs re-hashed and `calibrate` re-run on them, equal to steps.json; the dataset verified, its episodes exactly the
    recorded plays', their units equal to the event query; two recorded episodes replayed exactly. Empty: MATCH."""
    from ..eval import buffer_check as B
    from ..eval import gate_events as ge
    from ..eval.events import store

    pins = json.loads((out / "plan.json").read_text())["pins"]
    old = json.loads((out / "reading.json").read_text())
    doc = _read(out)
    problems = [f"reading.json differs in {k}" for k in READ_KEYS
                if json.dumps(doc.get(k), sort_keys=True, default=str) != json.dumps(old.get(k), sort_keys=True,
                                                                                    default=str)]
    if doc["status"] != "valid":
        problems.append(f"the run is {doc['status']}: {doc.get('problems', [])[:2]}")
    steps = json.loads((out / "steps.json").read_text())
    if calibration_inputs(out, int(pins["cal_files"])) != steps["inputs"]:
        problems.append("the calibration's inputs differ from their recorded sha256")
    elif calibrate_again:
        acc: dict[str, list] = defaultdict(list)
        live = []
        for p in sorted((out / "live").glob("*.npz")):
            z = dict(np.load(p))
            live.append(z)
            for t in COMPOSITE:
                acc[t].append(z["acc_x"][z["acc_tiers"] == t])
        ax = {t: np.concatenate(v) if v else np.zeros((0, 4), np.float32) for t, v in acc.items()}
        cal = calibrate(calibration_states(int(pins["cal_files"])), ax, live=live, iters=int(pins["cal_iters"]))
        if json.loads(json.dumps(cal)) != steps["calibration"]:
            problems.append("the calibration re-run differs from steps.json")
    rows = _lines(out / ROWS)
    rec = [r for r in rows if r.get("es_episode_id")]
    con = store.connect(memory="2GB")
    if rec:
        problems += ge.verify(out, con)
        have = ge.episode_ids(out, con)
        want = {int(r["es_episode_id"]) for r in rec}
        problems += [f"recorded play without an episode: {e}" for e in sorted(want - have)[:10]]
        problems += [f"episode without a recorded play: {e}" for e in sorted(have - want)[:10]]
        problems += B.unit_problems(out, con, rec)
        for r in rec[:2]:
            if not problems:
                problems += [f"replay {r['key']}: {p}" for p in ge.replay_problems(out, con, int(r["es_episode_id"]))]
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    from ..eval import buffer_check as B

    ap = argparse.ArgumentParser(prog=DRIVER, allow_abbrev=False)
    ap.add_argument("--mode", choices=("run", "recompute"), required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--type", default="ccx33", choices=sorted(VCPU))
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--per-cell", type=int, help="dry run: the first n kept draws per cell")
    ap.add_argument("--batch", type=int, help="dry run: the first n worlds of each half's batch")
    ap.add_argument("--held", type=int, help="dry run: the first n held worlds")
    ap.add_argument("--pairs", type=int, default=N_PAIRS)
    ap.add_argument("--cal-files", type=int, default=CAL_FILES)
    ap.add_argument("--cal-iters", type=int, default=CAL_ITERS)
    ap.add_argument("--warmup", type=int, help="dry run: another warm-up")
    ap.add_argument("--sizes", help="dry run: sizes, `12`")
    ap.add_argument("--families", help="dry run: families")
    ap.add_argument("--regimes", help="dry run: regimes")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    (out / f"{a.mode}.exit").unlink(missing_ok=True)
    filters: dict[str, Any] = {k: getattr(a, k) for k in ("per_cell", "batch", "held") if getattr(a, k) is not None}
    for k in ("sizes", "families", "regimes"):
        if getattr(a, k):
            filters[k] = [int(x) if k == "sizes" else x for x in getattr(a, k).split(",")]
    try:
        if a.mode == "recompute":
            problems = recompute(out)
            print("[c2] recompute " + ("MATCH" if not problems else f"MISMATCH {problems[:5]}"))
            code = 0 if not problems else 2
        else:
            code = run(out, workers=a.workers, type_=a.type, source_commit=a.source_commit, dataset=a.dataset,
                       dry_run=a.dry_run, horizon=a.horizon, filters=filters, pairs=a.pairs, cal_files=a.cal_files,
                       cal_iters=a.cal_iters, warmup=a.warmup)
    except ValueError as exc:
        print(f"[c2] refused: {exc}", file=sys.stderr)
        B._exit_marker(out, a.mode, 2, str(exc))
        return 2
    except Exception as exc:  # noqa: BLE001 - the marker names the error, then it re-raises
        B._exit_marker(out, a.mode, 1, repr(exc))
        raise
    B._exit_marker(out, a.mode, code)
    return code


if __name__ == "__main__":
    sys.exit(main())
