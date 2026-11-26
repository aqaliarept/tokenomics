"""Stage 0b of add-rl-fork-audit: estimator E5, E3 plus a cross-fitted within-seed state control variate (design.md D3).

E3 (M6's estimator) gives sibling i's decisions at cycle t the advantage y = G_t^i − mean_{j≠i} G_t^j over 4 same-seed
siblings. E5 subtracts the part of y that the siblings' *states* explain:

    A5 = y − (V̂(x^i) − mean_{j≠i} V̂(x^j)),

x^j being the matching decision (same cycle, same agent) of sibling j. V̂ = w · φ(x) with a fixed feature map φ, so the
centred control variate is w · z with z = φ(x^i) − mean_{j≠i} φ(x^j), and V̂ regresses the within-seed-centred
return-to-go on within-seed-centred inputs. Two models: ridge (φ = standardised x) and one non-linear model (φ =
standardised x plus 512 fixed random ReLU features). Both are cross-fitted by seed halves: the model applied to a seed
was fitted only on the other half's seeds, and its ridge strength was chosen by grouped (by seed) cross-validation
inside the fitting half only. With V̂ = 0, E5 is exactly E3.

**Inputs are pre-action (D3 requirement, checked in the recording code).** The recorded `producer_emb` of a decision
is written by `m6_onpolicy.OnPolicy._score` as `self.pm0.embed(d["f"])` (`train/m6_onpolicy.py`, `_score`), where
`d["f"]` is the feature dict that `OnPolicy.producing` builds from `env.system.producer_entity_view(pid)` and
`producer_context(env, pid)` *before* it samples the gate bits (`bits = self.rng.random(3) < ...` follows the
`self.pm.heads(f)` call), and `pm0` is the frozen start model (`m6_stage0c.rollout_job` passes `m0`). So a decision's
own embedding is a function of its pre-action observation; under gates-only (EXP-0129 / EXP-0130) the producer
records hold only `producing` decisions, one per agent per cycle (`explore_turns` is False, so `fund` / `accept`
record nothing). `producer_score` is a function of the sampled action and is never an input. Registered inputs: the
acting agent's own embedding, the mean- and max-pooled producer embeddings of cycle t − 1 (all recorded before any
decision of cycle t), and t / H. Every input is also checked behaviourally (`assert_pre_action`): its value for a
decision must not change when that decision's score and everything recorded after it are replaced.

Order of work in a real run (pre-registration v22, frozen before the read): verify the input hashes; per experiment,
re-run `m6_stage0b.analyse` on the recorded rows and require E3's n80 (384 for EXP-0130, 96 for EXP-0129) and |∇J|²
to reproduce (else `invalid`, exit 2, no E5); then E5 for both models: n80 at the measured |∇J| (`m6_power.n80`),
held-out explained variance, per-seed noise RMS of E3 and E5, the E3-E5 cosine, the planted-signal sweep, the
advantage second moments. Reading on EXP-0130 (deciding): `helps` if min over the two models of E5's n80 ≤ 96,
`no_help` if both ≥ 192 (or not reached by 384), `partial` otherwise. EXP-0129 is the positive control, reported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

PREREG_V22_PATH = Path(__file__).resolve().parent / "registry" / "m6_prereg_v22.json"
PREREG_V22_SHA256: str | None = "bbb004500aeee596abefa67cd04c86de6161f396003d9b28f90e0940e79ab84d"  # stage 0b (task 5.1), frozen before the read

ROLE = "producer"
G = 4  # siblings per seed (m6_stage0.G_SIBLINGS)
INPUTS = ("own_emb", "pool_prev_mean", "pool_prev_max", "t_over_h")
MODELS = ("ridge", "nonlinear")
RIDGE_ALPHAS = tuple(float(10.0 ** k) for k in range(-2, 6))
INNER_FOLDS = 4
RF_DIM = 512
RF_SEED = 2026112601
CROSSFIT_SEED = 2026112602
N80_SEED = 2026112603
HELPS_N80 = 96
NO_HELP_N80 = 192
PRE_ACTION_PROBES = 6
_HEX40 = re.compile(r"^[0-9a-f]{40}$")

# Recorded inputs (SHA-256 of the files in each experiment's artifacts/) and the E3 values to reproduce.
EXPERIMENTS: dict[str, dict[str, Any]] = {
    "exp0130": {"dir": "EXP-0130-m6-power-f40-gates", "role": "deciding", "start": "F40 + v15 (gates only)",
                "n80_E3": 384, "grad_norm_sq": 39904.08384558472, "params": 27363,
                "npz_list_sha256": "6991e5aa930741d0b93afde31cf33297ef53645aef8c8fbe7a5317cf06bffd43",
                "episode_rows_sha256": "b43152139839a5ba1b5757d7f5b4b2e8893e08ec10192b92675676edf97f51b8",
                "reading_sha256": "f56a49b3d1be15eb0b76ef3a4c23da0e22c36ccb29ff6ed05fc5ddb895da7365"},
    "exp0129": {"dir": "EXP-0129-m6-power-start", "role": "positive_control", "start": "EXP-0100 (gates only)",
                "n80_E3": 96, "grad_norm_sq": 208774.70290166748, "params": 27363,
                "npz_list_sha256": "c1c42ba155a7f115edac4c039abf0e670f8ecb1713be03f94aba9c03b23b8a18",
                "episode_rows_sha256": "afb71bf4a66cc23a96a8c88bda672a776856042222bc4195cf1922616145de2a",
                "reading_sha256": "87328ddda4544fcc70912e48acabe610b5200185c5b78461fa94db26fa84b351"},
}

Arrays = Mapping[str, np.ndarray]  # one sibling's role arrays: cycle (N,), agent (N,), emb (N, E), score (N, K)
InputFn = Callable[[Arrays, int], np.ndarray]


# --------------------------------------------------------------------------------------------- inputs


def _own_emb(a: Arrays, horizon: int) -> np.ndarray:
    return np.asarray(a["emb"], np.float64)


def _pool_prev(a: Arrays, how: str) -> np.ndarray:
    cyc = np.asarray(a["cycle"])
    emb = np.asarray(a["emb"], np.float64)
    out = np.zeros_like(emb)
    if not len(cyc):
        return out
    pooled: dict[int, np.ndarray] = {}
    for c in np.unique(cyc):
        rows = emb[cyc == c]
        pooled[int(c)] = rows.mean(0) if how == "mean" else rows.max(0)
    for i, c in enumerate(cyc):
        p = pooled.get(int(c) - 1)
        if p is not None:
            out[i] = p
    return out


def _pool_cur_mean(a: Arrays, horizon: int) -> np.ndarray:
    """Not registered: cycle t's pool includes decisions recorded after (and possibly caused by) the decision's own
    action. Kept so the pre-action check has something to reject."""
    cyc = np.asarray(a["cycle"])
    emb = np.asarray(a["emb"], np.float64)
    out = np.zeros_like(emb)
    for c in np.unique(cyc):
        out[cyc == c] = emb[cyc == c].mean(0)
    return out


INPUT_FNS: dict[str, InputFn] = {
    "own_emb": _own_emb,
    "pool_prev_mean": lambda a, h: _pool_prev(a, "mean"),
    "pool_prev_max": lambda a, h: _pool_prev(a, "max"),
    "t_over_h": lambda a, h: (np.asarray(a["cycle"], np.float64) / float(h))[:, None],
    "pool_cur_mean": _pool_cur_mean,
}


def _probe_arrays(seed: int = 0) -> dict[str, np.ndarray]:
    """A small synthetic sibling (4 cycles x 3 agents) for checking inputs before any data is touched."""
    rng = np.random.default_rng(seed)
    n_c, n_a = 4, 3
    return {"cycle": np.repeat(np.arange(n_c), n_a).astype(np.int32),
            "agent": np.tile(np.array([f"p{i}" for i in range(n_a)]), n_c),
            "emb": rng.normal(size=(n_c * n_a, 5)).astype(np.float32),
            "score": rng.normal(size=(n_c * n_a, 7)).astype(np.float32)}


def assert_pre_action(name: str, fn: InputFn, arrays: Arrays, horizon: int, probes: Sequence[int] | None = None,
                      seed: int = 0) -> None:
    """Reject an input whose value for decision d changes when d's own score (a function of its sampled action) and
    every record after d are replaced. Records are in decision order, so anything at index > d may depend on d's
    action; d's own embedding is pre-action by construction (see the module docstring)."""
    n = len(arrays["cycle"])
    if n == 0:
        return
    base = np.asarray(fn(arrays, horizon), np.float64)
    if probes is None:
        cyc = np.asarray(arrays["cycle"])
        firsts = [int(np.flatnonzero(cyc == c)[0]) for c in np.unique(cyc)]  # first decision of each cycle
        probes = firsts[:: max(1, len(firsts) // PRE_ACTION_PROBES)][:PRE_ACTION_PROBES]
    rng = np.random.default_rng(seed)
    for d in probes:
        pert = {k: np.array(v, copy=True) for k, v in arrays.items()}
        pert["score"] = rng.normal(size=pert["score"].shape).astype(pert["score"].dtype)
        if d + 1 < n:
            pert["emb"][d + 1:] = rng.normal(size=pert["emb"][d + 1:].shape) * 10.0
        got = np.asarray(fn(pert, horizon), np.float64)
        if not np.array_equal(got[d], base[d]):
            raise ValueError(f"input {name!r} changes with decision {d}'s own action (score or later records): "
                             f"rejected; E5 inputs must be fixed before the decision's action")


def resolve_inputs(names: Sequence[str]) -> list[tuple[str, InputFn]]:
    out = []
    for name in names:
        if name not in INPUT_FNS:
            raise ValueError(f"unknown E5 input {name!r}")
        fn = INPUT_FNS[name]
        assert_pre_action(name, fn, _probe_arrays(), horizon=4)
        out.append((name, fn))
    return out


def build_x(arrays: Arrays, horizon: int, inputs: Sequence[tuple[str, InputFn]]) -> np.ndarray:
    return np.concatenate([np.asarray(fn(arrays, horizon), np.float64).reshape(len(arrays["cycle"]), -1)
                           for _n, fn in inputs], 1)


# --------------------------------------------------------------------------------------------- data


def seed_blocks(seeds: Mapping[str, Sequence[Mapping]], gamma: float, inputs: Sequence[tuple[str, InputFn]],
                role: str = ROLE) -> dict[str, dict]:
    """Per seed: per sibling the raw inputs x, the E3 target y per decision (its cycle's leave-one-out advantage),
    the decision scores, the validity mask (cycle inside E3's common length) and the match index into the other
    siblings (same cycle, same agent, same occurrence; -1 = missing)."""
    from . import m6_stage0 as s0

    adv = s0.advantages(seeds, "E3", gamma)
    out: dict[str, dict] = {}
    for k in sorted(seeds):
        sibs = list(seeds[k])
        n_common = min(len(r["rewards"]) for r in sibs)
        xs, ys, ss, valid, keys = [], [], [], [], []
        for i, r in enumerate(sibs):
            d = r["dec"][role]
            cyc = np.asarray(d["cycle"])
            arrays = {"cycle": cyc, "agent": np.asarray(d.get("agent", np.zeros(len(cyc), dtype="<U1"))),
                      "emb": np.asarray(d["emb"]), "score": np.asarray(d["score"])}
            xs.append(build_x(arrays, int(r["horizon"]), inputs) if len(cyc) else np.zeros((0, 1)))
            ok = cyc < n_common
            a = np.asarray(adv[k][i])
            ys.append(np.where(ok, a[np.minimum(cyc, len(a) - 1)] if len(a) else 0.0, 0.0))
            ss.append(np.asarray(d["score"], np.float64))
            valid.append(ok)
            occ: dict[tuple, int] = {}
            kk = []
            for c, ag in zip(cyc.tolist(), arrays["agent"].tolist()):
                o = occ.get((c, ag), 0)
                occ[(c, ag)] = o + 1
                kk.append((c, ag, o))
            keys.append(kk)
        lookup = [{key: idx for idx, key in enumerate(kk)} for kk in keys]
        match = []
        for i in range(len(sibs)):
            m = np.full((len(keys[i]), len(sibs)), -1, np.int64)
            for j in range(len(sibs)):
                if j == i:
                    continue
                for idx, key in enumerate(keys[i]):
                    m[idx, j] = lookup[j].get(key, -1)
            match.append(m)
        for i in range(len(sibs)):
            others = (match[i] >= 0).sum(1) > 0
            valid[i] = valid[i] & others
        out[k] = {"x": xs, "y": ys, "score": ss, "valid": valid, "match": match}
    return out


# --------------------------------------------------------------------------------------------- models


class FeatureMap:
    """φ fixed before the fit: standardisation from the fitting half's raw inputs, plus (non-linear) fixed random
    ReLU features of the standardised inputs."""

    def __init__(self, kind: str, mu: np.ndarray, sd: np.ndarray, seed: int = RF_SEED, dim: int = RF_DIM) -> None:
        if kind not in MODELS:
            raise ValueError(f"unknown model {kind!r}")
        self.kind, self.mu, self.sd = kind, mu, sd
        if kind == "nonlinear":
            rng = np.random.default_rng(seed)
            self.w = rng.normal(size=(len(mu), dim)) / np.sqrt(max(len(mu), 1))
            self.b = rng.normal(size=dim)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.mu) / self.sd
        if self.kind == "ridge":
            return z
        return np.concatenate([z, np.maximum(z @ self.w + self.b, 0.0)], 1)


def centred(phi: Sequence[np.ndarray], match: Sequence[np.ndarray]) -> list[np.ndarray]:
    """z = φ(x^i) − mean over matched siblings j ≠ i of φ(x^j); zero where no sibling matches."""
    out = []
    for i, p in enumerate(phi):
        acc = np.zeros_like(p)
        cnt = np.zeros(len(p))
        for j, q in enumerate(phi):
            if j == i:
                continue
            idx = match[i][:, j]
            ok = idx >= 0
            acc[ok] += q[idx[ok]]
            cnt[ok] += 1
        mean = np.divide(acc, cnt[:, None], out=np.zeros_like(acc), where=cnt[:, None] > 0)
        out.append(np.where(cnt[:, None] > 0, p - mean, 0.0))
    return out


def _seed_z(block: Mapping, fmap: FeatureMap) -> list[np.ndarray]:
    return centred([fmap(x) for x in block["x"]], block["match"])


def _gram(blocks: Mapping[str, Mapping], keys: Sequence[str], fmap: FeatureMap) -> dict[str, tuple]:
    out = {}
    for k in keys:
        b = blocks[k]
        zs = _seed_z(b, fmap)
        dim = zs[0].shape[1] if zs else 0
        gm, bv, yy, n = np.zeros((dim, dim)), np.zeros(dim), 0.0, 0
        for z, y, v in zip(zs, b["y"], b["valid"]):
            z, y = z[v], y[v]
            gm += z.T @ z
            bv += z.T @ y
            yy += float(y @ y)
            n += len(y)
        out[k] = (gm, bv, yy, n)
    return out


def _solve(gm: np.ndarray, bv: np.ndarray, alpha: float) -> np.ndarray:
    return np.linalg.solve(gm + alpha * np.eye(len(bv)), bv)


def fit_half(blocks: Mapping[str, Mapping], fit_keys: Sequence[str], kind: str, rng: np.random.Generator,
             alphas: Sequence[float] = RIDGE_ALPHAS, folds: int = INNER_FOLDS) -> dict:
    """Fit one model on the fitting half: φ's standardisation from these seeds' raw inputs, the ridge strength by
    grouped (seed) K-fold CV inside these seeds, then the refit on all of them."""
    xs = [x[v] for k in fit_keys for x, v in zip(blocks[k]["x"], blocks[k]["valid"])]
    xa = np.concatenate(xs) if xs else np.zeros((0, 1))
    mu = xa.mean(0) if len(xa) else np.zeros(xa.shape[1])
    sd = xa.std(0) if len(xa) else np.ones(xa.shape[1])
    sd = np.where(sd > 0, sd, 1.0)
    fmap = FeatureMap(kind, mu, sd)
    grams = _gram(blocks, fit_keys, fmap)
    order = list(rng.permutation(sorted(fit_keys)))
    nf = min(folds, len(order))
    fold_of = {k: i % nf for i, k in enumerate(order)} if nf >= 2 else {}
    cv: dict[str, float | None] = {}
    if nf >= 2:
        for a in alphas:
            sse = 0.0
            for f in range(nf):
                tr = [k for k in fit_keys if fold_of[k] != f]
                te = [k for k in fit_keys if fold_of[k] == f]
                gm = sum(grams[k][0] for k in tr)
                bv = sum(grams[k][1] for k in tr)
                w = _solve(gm, bv, a)
                for k in te:  # Σ (y − z w)² = yy − 2 w·b + w G w
                    g_, b_, yy, _n = grams[k]
                    sse += yy - 2 * float(w @ b_) + float(w @ g_ @ w)
            cv[repr(a)] = sse
        alpha = min(alphas, key=lambda a: cv[repr(a)])
    else:
        alpha = float(alphas[len(alphas) // 2])
    gm = sum(g[0] for g in grams.values())
    bv = sum(g[1] for g in grams.values())
    return {"fmap": fmap, "w": _solve(gm, bv, alpha), "alpha": alpha, "cv_sse": cv, "fit_keys": sorted(fit_keys)}


def crossfit_halves(keys: Sequence[str], seed: int = CROSSFIT_SEED) -> tuple[list[str], list[str]]:
    perm = list(np.random.default_rng(seed).permutation(sorted(keys)))
    return sorted(perm[0::2]), sorted(perm[1::2])


def crossfit(blocks: Mapping[str, Mapping], kind: str, *, seed: int = CROSSFIT_SEED,
             in_sample: bool = False) -> dict:
    """Per seed and sibling the control variate c = z · w of the model fitted on the *other* half. `in_sample` (dry
    run with one seed only) fits and applies on the same seed and is never a reading."""
    keys = sorted(blocks)
    rng = np.random.default_rng([seed, MODELS.index(kind)])
    if in_sample:
        plan = [(keys, keys)]
    else:
        h0, h1 = crossfit_halves(keys, seed)
        if not h0 or not h1:
            raise ValueError("cross-fitting needs at least two seeds")
        plan = [(h1, h0), (h0, h1)]
    c: dict[str, list[np.ndarray]] = {}
    fitted_on: dict[str, list[str]] = {}
    halves = []
    for fit_keys, use_keys in plan:
        m = fit_half(blocks, fit_keys, kind, rng)
        yt, yh = [], []
        for k in use_keys:
            zs = _seed_z(blocks[k], m["fmap"])
            c[k] = [np.where(v, z @ m["w"], 0.0) for z, v in zip(zs, blocks[k]["valid"])]
            fitted_on[k] = m["fit_keys"]
            for cc, y, v in zip(c[k], blocks[k]["y"], blocks[k]["valid"]):
                yt.append(y[v])
                yh.append(cc[v])
        y, p = (np.concatenate(yt), np.concatenate(yh)) if yt else (np.zeros(0), np.zeros(0))
        halves.append({"fit_seeds": m["fit_keys"], "applied_seeds": sorted(use_keys), "alpha": m["alpha"],
                       "cv_sse": m["cv_sse"], "explained_variance": _ev(y, p), "decisions": int(len(y))})
    yt = [y[v] for k in keys for y, v in zip(blocks[k]["y"], blocks[k]["valid"])]
    yh = [cc[v] for k in keys for cc, v in zip(c[k], blocks[k]["valid"])]
    pooled = _ev(np.concatenate(yt), np.concatenate(yh)) if yt else None
    return {"c": c, "fitted_on": fitted_on, "halves": halves, "explained_variance_heldout": pooled,
            "in_sample": in_sample}


def _ev(y: np.ndarray, p: np.ndarray) -> float | None:
    """Explained variance of the within-seed-centred return-to-go (1 − SSE / Σ (y − ȳ)²)."""
    if len(y) < 2:
        return None
    den = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float(((y - p) ** 2).sum()) / den if den > 0 else None


# --------------------------------------------------------------------------------------------- estimators


def correction(blocks: Mapping[str, Mapping], c: Mapping[str, Sequence[np.ndarray]]) -> dict[str, np.ndarray]:
    """Per seed: (1 / G) Σ_i Σ_d c_d s_d, the part E5 removes from E3's per-seed estimate."""
    out = {}
    for k, b in blocks.items():
        acc = None
        for cc, s in zip(c[k], b["score"]):
            v = cc @ s if len(cc) else np.zeros(s.shape[1] if s.ndim == 2 else 0)
            acc = v if acc is None else acc + v
        out[k] = acc / G
    return out


def e3_from_blocks(blocks: Mapping[str, Mapping]) -> dict[str, np.ndarray]:
    """E3's per-seed estimate rebuilt per decision (Σ_d y_d s_d / G): an alignment check against `m6_power`."""
    return correction(blocks, {k: [np.where(v, y, 0.0) for y, v in zip(b["y"], b["valid"])]
                               for k, b in blocks.items()})


def e5_per_seed(x3: np.ndarray, keys: Sequence[str], corr: Mapping[str, np.ndarray]) -> np.ndarray:
    """E5 = E3 − correction, per seed (rows in `keys` order, as `m6_power.per_seed_estimates`)."""
    return np.stack([x3[i] - corr[k] for i, k in enumerate(keys)])


def advantage_moments(blocks: Mapping[str, Mapping], c: Mapping[str, Sequence[np.ndarray]] | None) -> dict:
    """E[A²] and E[A² |s|²] over valid decisions (D9's forks-against-E3 derivation needs E[A²])."""
    a2, a2s2, n = 0.0, 0.0, 0
    for k, b in blocks.items():
        for i, (y, s, v) in enumerate(zip(b["y"], b["score"], b["valid"])):
            a = y - (c[k][i] if c is not None else 0.0)
            a, ss = a[v], (s[v] ** 2).sum(1) if len(s) else np.zeros(0)
            a2 += float((a ** 2).sum())
            a2s2 += float((a ** 2 * ss).sum())
            n += int(v.sum())
    return {"E_A2": a2 / n if n else None, "E_A2_score_sq": a2s2 / n if n else None, "decisions": n}


def reading(n80: Mapping[str, int | None]) -> str:
    """D3 on the deciding experiment: min over the two models of E5's n80 (None = not reached by 384)."""
    vals = [v for v in n80.values() if v is not None]
    best = min(vals) if vals else None
    if best is not None and best <= HELPS_N80:
        return "helps"
    if best is None or best >= NO_HELP_N80:
        return "no_help"
    return "partial"


# --------------------------------------------------------------------------------------------- per experiment


def load_rows(exp_dir: Path, npz_dir: Path, seed_keys: Sequence[str] | None = None) -> tuple[list[dict], list[dict]]:
    """The recorded rollout rows (`meta`, file order) with npz paths mapped to `npz_dir`, and the perturbation rows."""
    rows = [json.loads(line) for line in (exp_dir / "episode_rows.jsonl").read_text().splitlines() if line.strip()]
    meta = [{**r, "npz": str(npz_dir / Path(r["npz"]).name)} for r in rows if r.get("type") != "perturb"]
    prows = [r for r in rows if r.get("type") == "perturb" and not r.get("norep")]
    if seed_keys is not None:
        meta = [r for r in meta if r["seed"] in seed_keys]
        prows = [r for r in prows if f"{r['world']}|{r['episode']}" in seed_keys]
    return meta, prows


def reproduction(rec: Mapping[str, Any], reg: Mapping[str, Any]) -> dict:
    """E3's n80 and |∇J|² from the re-run `m6_stage0b.analyse` against the recorded values (n80 exact, |∇J|² to a
    relative 1e-6)."""
    e3 = rec.get("seeds_needed", {}).get(f"12/{ROLE}", {}).get("E3", {})
    gr = rec.get("gradient", {}).get(f"12/{ROLE}", {})
    g2 = gr.get("grad_norm_sq")
    ok = (e3.get("n80") == reg["n80_E3"] and g2 is not None and bool(np.isfinite(g2))
          and abs(g2 - reg["grad_norm_sq"]) <= 1e-6 * max(1.0, abs(reg["grad_norm_sq"])))
    return {"n80_E3": e3.get("n80"), "registered_n80_E3": reg["n80_E3"], "grad_norm_sq": g2,
            "registered_grad_norm_sq": reg["grad_norm_sq"], "e3_noise_rms": e3.get("noise_rms"), "match": ok}


def analyse_experiment(name: str, meta: Sequence[dict], prows: Sequence[dict], *, dry_run: bool = False) -> dict:
    """E3's reproduction, then (only if it holds) E5 on one experiment."""
    doc, grad_norm = reproduce_experiment(name, meta, prows, dry_run=dry_run)
    if doc.get("status") == "invalid":
        return doc
    return e5_experiment(name, meta, doc, grad_norm, dry_run=dry_run)


def reproduce_experiment(name: str, meta: Sequence[dict], prows: Sequence[dict], *, dry_run: bool = False
                         ) -> tuple[dict, float]:
    """Phase 1: E3's recorded n80 and |∇J| re-run on the recorded rows (status `invalid` on a mismatch). The
    driver runs it for every experiment before any E5 (review ruling 5, 2026-11-26)."""
    from . import m6_stage0b as sb

    reg = EXPERIMENTS[name]
    n_params = {"producer": int(reg["params"]), "orderer": 0}
    doc: dict[str, Any] = {"experiment": reg["dir"], "role": reg["role"]}
    # 1. E3's recorded reading, re-run on the recorded rows (the noise model and |∇J| are the recorded ones)
    try:
        rec = sb.analyse(meta, prows, n_params)
    except Exception as exc:  # a one-seed dry run can starve parts of the recorded analysis
        if not dry_run:
            raise
        rec = None
        doc["e3_analysis_error"] = repr(exc)
    grad_norm = None
    if rec is not None:
        doc["reproduction"] = reproduction(rec, reg)
        if not dry_run and not doc["reproduction"]["match"]:
            doc["status"] = "invalid"
            return doc, float("nan")
        grad_norm = rec["gradient"].get(f"12/{ROLE}", {}).get("grad_norm")
    if grad_norm is None or not np.isfinite(grad_norm):
        if not dry_run:
            raise ValueError("no measured |grad J| for 12/producer")
        grad_norm = float(np.sqrt(reg["grad_norm_sq"]))  # dry run: one seed cannot measure it
        doc["grad_norm_source"] = "registered (dry run)"
    return doc, float(grad_norm)


def e5_experiment(name: str, meta: Sequence[dict], doc: dict, grad_norm: float, *, dry_run: bool = False) -> dict:
    """Phase 2: E5 (after every experiment's reproduction held)."""
    from . import m6_power as pw
    from . import m6_stage0 as s0
    from . import m6_stage0b as sb

    doc = dict(doc)
    rows = sb._load(meta)
    rs = [r for r in rows.values() if r["size"] == 12]
    seeds = s0._by_seed(rs)
    gamma = s0.gamma_from(s0.drift_horizon(rs)["t_star"])
    keys = sorted(seeds)
    inputs = resolve_inputs(INPUTS)
    first = seeds[keys[0]][0]["dec"][ROLE]
    for nm, fn in inputs:  # behavioural pre-action check on real recorded arrays too
        assert_pre_action(nm, fn, {"cycle": np.asarray(first["cycle"]), "emb": np.asarray(first["emb"]),
                                   "score": np.asarray(first["score"]),
                                   "agent": np.zeros(len(first["cycle"]), dtype="<U1")},
                          int(seeds[keys[0]][0]["horizon"]))
    # attach the agent column (sb._load keeps cycle / emb / score only)
    for k in keys:
        for r in seeds[k]:
            z = np.load(r["npz"])
            r["dec"][ROLE]["agent"] = z[f"{ROLE}_agent"]
    blocks = seed_blocks(seeds, gamma, inputs)
    x3 = pw.per_seed_estimates(seeds, "E3", gamma)[ROLE]
    x3b = np.stack([v for _k, v in sorted(e3_from_blocks(blocks).items())])
    align = float(np.max(np.abs(x3 - x3b)) / max(1e-12, float(np.max(np.abs(x3)))))
    if align > 1e-5:
        raise ValueError(f"per-decision E3 does not match m6_power's per-seed E3 (rel {align:.2e}): alignment bug")
    rng = np.random.default_rng(N80_SEED)
    e3_fresh, e3_powers = pw.n80(x3, grad_norm, rng) if len(x3) >= 2 else (None, {})
    doc.update({"gamma": gamma, "seeds": len(keys), "decisions_valid": int(sum(v.sum() for b in blocks.values()
                                                                               for v in b["valid"])),
                "inputs": list(INPUTS), "grad_norm": grad_norm, "e3_alignment_rel": align,
                "E3": {"n80_fresh_rng": e3_fresh, "power": e3_powers, "noise_rms": pw.noise_rms(x3)},
                "moments": {"E3": advantage_moments(blocks, None)}, "E5": {}})
    total3 = x3.sum(0)
    for kind in MODELS:
        cf = crossfit(blocks, kind, in_sample=dry_run and len(keys) < 2)
        x5 = e5_per_seed(x3, keys, correction(blocks, cf["c"]))
        n, powers = pw.n80(x5, grad_norm, rng) if len(x5) >= 2 else (None, {})
        total5 = x5.sum(0)
        den = float(np.linalg.norm(total3) * np.linalg.norm(total5))
        doc["E5"][kind] = {
            "n80": n, "power": powers, "noise_rms": pw.noise_rms(x5),
            "noise_rms_ratio_vs_E3": pw.noise_rms(x5) / pw.noise_rms(x3) if pw.noise_rms(x3) > 0 else None,
            "cosine_E3_E5": float(total3 @ total5) / den if den > 0 else None,
            "explained_variance_heldout": cf["explained_variance_heldout"], "halves": cf["halves"],
            "in_sample": cf["in_sample"],
            "planted": pw.planted_sweep(x5, rng) if len(x5) >= 2 else None}
        doc["moments"][f"E5_{kind}"] = advantage_moments(blocks, cf["c"])
    doc["n80_E5"] = {k: v["n80"] for k, v in doc["E5"].items()}
    doc["status"] = "not a reading" if dry_run else "ok"
    return doc


# --------------------------------------------------------------------------------------------- pre-registration


def registered_prereg_v22() -> dict:
    return {
        "format": "m6-prereg-v22", "change": "add-rl-fork-audit", "task": "4.2 / 5.1 (stage 0b)",
        "stage": "E5 = E3 plus a cross-fitted within-seed state control variate on the recorded EXP-0129 / EXP-0130 "
                 "score files (design.md D3)",
        "definition": "A5 = (G_t^i - mean_{j!=i} G_t^j) - (V(x^i) - mean_{j!=i} V(x^j)), x^j = the matching decision "
                      "(same cycle, agent, occurrence) of sibling j; V = w . phi(x); role producer (the gates)",
        "inputs": {"names": list(INPUTS),
                   "pre_action": "own embedding = pm0.embed(f) with f built before the gate draw "
                                 "(m6_onpolicy.OnPolicy.producing / _score); pools over cycle t-1; t / H; each input "
                                 "also checked behaviourally (invariant to its decision's score and later records)"},
        "models": {"ridge": "phi = x standardised on the fitting half",
                   "nonlinear": f"phi = [standardised x, relu(z W / sqrt(d) + b)], {RF_DIM} features, W, b ~ N(0, 1), "
                                f"seed {RF_SEED}",
                   "fit": "ridge without intercept of the centred return-to-go on z = phi(x^i) - mean_j phi(x^j)",
                   "alphas": list(RIDGE_ALPHAS),
                   "alpha_choice": f"grouped (by seed) {INNER_FOLDS}-fold CV SSE inside the fitting half only"},
        "crossfit": {"seed": CROSSFIT_SEED, "halves": "numpy default_rng(seed).permutation(sorted seeds), even / odd "
                                                       "positions; each half's value applied only to the other half"},
        "n80": {"rng_seed": N80_SEED, "grid": [12, 24, 48, 96, 192, 384], "machinery": "m6_power.n80 at the "
                "reproduced |grad J| of m6_stage0b.analyse (12/producer)"},
        "reproduction": {k: {"n80_E3": v["n80_E3"], "grad_norm_sq": v["grad_norm_sq"]} for k, v in EXPERIMENTS.items()},
        "inputs_sha256": {k: {f: v[f] for f in ("npz_list_sha256", "episode_rows_sha256", "reading_sha256")}
                          for k, v in EXPERIMENTS.items()},
        "npz": "each main score npz (not _norep: identical under gates only) must hash to its line in the "
               "experiment's artifacts/npz_sha256.txt",
        "rule": {"deciding": "exp0130 (F40's start)", "positive_control": "exp0129 (reported)",
                 "statistic": "min over the two models of E5's n80 (None = not reached by 384)",
                 "helps": f"<= {HELPS_N80}", "no_help": f">= {NO_HELP_N80} or None", "partial": "between, no licence"},
        "reported": ["held-out explained variance of both models", "per-seed noise RMS of E3 and E5",
                     "cosine of the pooled E3 and E5 gradients", "m6_power planted-signal sweep for E5",
                     "advantage second moments E[A^2] (E3, E5 per model)", "E3's n80 under the fresh rng"],
        "on_reproduction_mismatch": "invalid, exit 2, no E5",
    }


def freeze() -> str:
    from ..eval.provenance import sha256_file

    PREREG_V22_PATH.write_text(json.dumps(registered_prereg_v22(), indent=1, sort_keys=True) + "\n")
    return sha256_file(str(PREREG_V22_PATH))


def prereg_problems() -> list[str]:
    from ..eval.provenance import sha256_file

    if PREREG_V22_SHA256 is None:
        return ["no pinned m6_prereg_v22.json (`--mode freeze`)"]
    if not PREREG_V22_PATH.exists() or sha256_file(str(PREREG_V22_PATH)) != PREREG_V22_SHA256:
        return ["m6_prereg_v22.json does not match its pinned SHA-256"]
    if json.loads(PREREG_V22_PATH.read_text()) != registered_prereg_v22():
        return ["the v22 pre-registration differs from the code"]
    return []


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def input_problems(name: str, exp_dir: Path, npz_dir: Path, meta: Sequence[dict]) -> list[str]:
    reg = EXPERIMENTS[name]
    problems = []
    files = {"npz_list_sha256": exp_dir / "npz_sha256.txt", "episode_rows_sha256": exp_dir / "episode_rows.jsonl",
             "reading_sha256": exp_dir / "reading.json"}
    for key, path in files.items():
        if not path.exists():
            problems.append(f"{name}: {path} missing")
        elif _sha(path) != reg[key]:
            problems.append(f"{name}: {path.name} SHA-256 differs from the registered {reg[key][:12]}…")
    if problems:
        return problems
    listed = {}
    for line in files["npz_list_sha256"].read_text().splitlines():
        if line.strip():
            sha, fname = line.split()
            listed[fname] = sha
    missing = []
    for r in meta:
        p = Path(r["npz"])
        if p.name not in listed:
            problems.append(f"{name}: {p.name} not in npz_sha256.txt")
        elif not p.exists():
            missing.append(p.name)
        elif _sha(p) != listed[p.name]:
            problems.append(f"{name}: {p.name} hash mismatch")
    if missing:
        problems.append(f"{name}: {len(missing)} npz missing under {Path(meta[0]['npz']).parent} (e.g. {missing[0]})")
    return problems


# --------------------------------------------------------------------------------------------- driver


def run(dirs: Mapping[str, str], npz_dirs: Mapping[str, str], out_dir: str, *, dry_run: bool, source_commit: str,
        dry_seed: str | None = None) -> int:
    out = Path(out_dir)
    problems: list[str] = []
    loaded = {}
    for name, d in dirs.items():
        if name not in EXPERIMENTS:
            raise ValueError(f"unknown experiment {name}")
        exp_dir = Path(d)
        npz_dir = Path(npz_dirs.get(name) or exp_dir / "local" / "npz")
        meta, prows = load_rows(exp_dir, npz_dir)
        if dry_run:
            key = dry_seed or sorted({r["seed"] for r in meta})[0]
            meta, prows = load_rows(exp_dir, npz_dir, [key])
        else:
            problems += input_problems(name, exp_dir, npz_dir, meta)
        loaded[name] = (meta, prows)
    if not dry_run:
        problems = prereg_problems() + problems
        if set(dirs) != set(EXPERIMENTS):
            problems.append(f"a real run reads both experiments {sorted(EXPERIMENTS)}")
        if not _HEX40.match(source_commit or ""):
            problems.append("a real run needs a 40-hex --source-commit")
    if problems:
        for p in problems:
            print(f"[e5] refused: {p}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    order = [n for n in ("exp0130", "exp0129") if n in loaded]
    # phase 1: every experiment's E3 reproduction before any E5 number exists (review ruling 5)
    repro = {name: reproduce_experiment(name, *loaded[name], dry_run=dry_run) for name in order}
    bad = [n for n, (d, _g) in repro.items() if d.get("status") == "invalid"]
    if bad:
        doc = {"status": "invalid", "reading": None, "prereg_sha256": PREREG_V22_SHA256,
               "experiments": {n: d for n, (d, _g) in repro.items()}, "failed_reproduction": bad}
        (out / "reading.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
        print(f"[e5] INVALID: E3 n80 / |grad J| did not reproduce for {bad}; no E5 computed", file=sys.stderr)
        return 2
    docs = {name: e5_experiment(name, loaded[name][0], *repro[name], dry_run=dry_run) for name in order}
    doc: dict[str, Any] = {"format": "m6-e5", "prereg": "m6_prereg_v22", "prereg_sha256": PREREG_V22_SHA256,
                           "source_commit": source_commit or None, "dry_run": dry_run,
                           "status": "not a reading" if dry_run else "reading", "experiments": docs}
    if dry_run:
        doc["reading"] = "not a reading"
    else:
        dec = docs["exp0130"]
        doc["reading"] = reading(dec["n80_E5"])
        doc["deciding_n80_E5"] = dec["n80_E5"]
        doc["rule"] = registered_prereg_v22()["rule"]
    moments = {n: d.get("moments") for n, d in docs.items()}
    (out / "reading.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
    (out / "advantage_moments.json").write_text(json.dumps({"status": doc["status"], **moments}, indent=1,
                                                           default=float) + "\n")
    (out / "spec.json").write_text(json.dumps({"prereg_sha256": PREREG_V22_SHA256, "dirs": dict(dirs),
                                               "npz_dirs": dict(npz_dirs), "dry_run": dry_run,
                                               "dry_seed": dry_seed, "source_commit": source_commit or None,
                                               "status": doc["status"]}, indent=1) + "\n")
    print(f"[e5] {'DRY RUN (not a reading)' if dry_run else doc['reading']}: "
          f"{ {n: d.get('n80_E5') for n, d in docs.items()} }")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 0b: estimator E5 on recorded score files (design.md D3)")
    ap.add_argument("--mode", choices=("run", "freeze"), default="run")
    ap.add_argument("--exp0130", help="EXP-0130 artifacts dir (episode_rows.jsonl, reading.json, npz_sha256.txt)")
    ap.add_argument("--exp0129", help="EXP-0129 artifacts dir")
    ap.add_argument("--npz-0130", help="EXP-0130 npz dir (default <artifacts>/local/npz)")
    ap.add_argument("--npz-0129", help="EXP-0129 npz dir (default <artifacts>/local/npz)")
    ap.add_argument("--out-dir")
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dry-seed", default=None, help="dry run: the seed key (world|episode); default the first")
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    dirs = {k: v for k, v in (("exp0130", a.exp0130), ("exp0129", a.exp0129)) if v}
    if not dirs or not a.out_dir:
        ap.error("--out-dir and at least one experiment dir are required")
    npz = {k: v for k, v in (("exp0130", a.npz_0130), ("exp0129", a.npz_0129)) if v}
    return run(dirs, npz, a.out_dir, dry_run=a.dry_run, source_commit=a.source_commit, dry_seed=a.dry_seed)


if __name__ == "__main__":
    raise SystemExit(main())
