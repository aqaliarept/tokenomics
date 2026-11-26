"""Stage 0a of add-rl-fork-audit: re-read EXP-0040's continuation labels by cross-half regret (design.md D2).

EXP-0040 gated its averaged label on the *same winner* in both continuation halves (`SEARCH_ONLY`). A winner that
flips between near-equal candidates fails that gate while costing nothing, so this re-read asks the question a
regression target needs: does a choice made on one half of the continuations hold on the other half?

Artifact-only: reads `continuation_labels.csv` (36,828 rows, SHA-256 pinned in `m6_prereg_v21.json`), no simulator.
Order of work in a real run (pre-registration v21, frozen before the read):

1. **Parity.** Recompute EXP-0040's registered per-task / per-seed `ensemble_regret`, `actor_regret`,
   `random_regret` and `regret_reduction_vs_actor` with the archive analyzer's definitions (branch `archive-1`,
   `eval/rollout_target_stability.py`: `_decision_summary` / `_aggregate_scope`; all 32 continuations, signal
   decisions, winner sets with tolerance 1e-9, decision-weighted per task) and require |diff| <= 1e-6 against the
   recorded `metrics_by_task.csv` / `metrics_by_seed.csv`. A mismatch makes the run `invalid` (exit 2) before the
   new metric is computed.
2. **Cross-half regret.** 100 deterministic balanced splits of ids 0-31 into halves A / B (16 each), per decision;
   the winner set of A's candidate means is scored on B as EXP-0040 scores regret (each continuation's own best
   minus the mean of the selected set, averaged over B); the actor's choice and a uniform random choice are scored
   on the same B.
3. **Rule (D2):** `usable` iff on all 3 tasks the cross-half regret is >= 25% below the actor's on B, and >= 10% below
   on every trajectory seed; else `not_usable`.
4. **Descriptive only:** regret against B's best mean candidate; Pearson of the (decision-centred) candidate means
   between halves; Jensen-Shannon divergence (log base 2) of softmax(mean / tau), tau = 1, 2, 4 units; winner overlap
   on decisions whose full-ensemble top-two margin exceeds twice its paired standard error; the K curve (cross-half
   regret at 2, 4, 8, 16 continuations per half).

`--dry-run` reads only the first `--max-rows` rows, keeps the decisions they cover completely and writes its output
marked "not a reading" (no parity, no rule outcome).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

PREREG_V21_PATH = Path(__file__).resolve().parent.parent / "train" / "registry" / "m6_prereg_v21.json"
PREREG_V21_SHA256: str | None = "90f2f7dcd48fe852fb3fadec54b297020d1028e05b9d68d8ea992c56c178dfb7"  # stage 0a (task 3.1), frozen before the read

INPUT_SHA256 = "20aa37136dd8933cac96228540dfa60bafc13dcdc8a30847060231c956c30c9e"
INPUT_ROWS = 36828
CONTINUATIONS = 32
HALF = 16
SPLIT_REPEATS = 100
SPLIT_SEED = "add-rl-fork-audit|m6_prereg_v21|cross-half"
K_CURVE = (2, 4, 8, 16)
TAUS = (1.0, 2.0, 4.0)
FLAT_TOL = 1e-9  # the archive analyzer's winner-set tolerance
PARITY_TOL = 1e-6
TASK_REDUCTION = 0.25
SEED_REDUCTION = 0.10
_PREFIX = "mine-build_scale_config-capacity_scale0.6-depth3-"
REGISTERED_SEEDS: dict[str, tuple[int, ...]] = {
    _PREFIX + "primal_capacity_scale0.22-producers_per_layer3-quantity_max14-s45": (45, 46, 47),
    _PREFIX + "primal_capacity_scale0.22-producers_per_layer3-quantity_max14-s77": (77, 78, 79),
    _PREFIX + "primal_capacity_scale0.3-producers_per_layer2-quantity_max14-s29": (29, 30, 31),
}
REGISTERED_SIGNAL = 325
# EXP-0040's recorded metrics_by_task.csv (SHA-256 cc8751b3...) and metrics_by_seed.csv, copied at full precision:
# (task suffix, seed or None, n_decisions, ensemble_regret, actor_regret, random_regret, regret_reduction_vs_actor).
PARITY_REFERENCE: tuple[tuple[str, int | None, int, float, float, float, float], ...] = (
    ("s45", None, 85, 2.3099264705882354, 3.7819852941176473, 4.176838235294118, 0.38922912413726063),
    ("s77", None, 120, 2.91953125, 5.271614583333333, 5.186458333333333, 0.4461789260485106),
    ("s29", None, 120, 2.0927083333333334, 3.4518229166666665, 4.094661458333333, 0.3937382119954734),
    ("s45", 45, 5, 0.4375, 0.71875, 3.45625, 0.391304347826087),
    ("s45", 46, 40, 2.82734375, 4.01328125, 4.666927083333333, 0.2955032119914348),
    ("s45", 47, 40, 2.0265625, 3.93359375, 3.7768229166666667, 0.4848063555114201),
    ("s77", 77, 40, 2.81328125, 4.6875, 4.811458333333333, 0.3998333333333333),
    ("s77", 78, 40, 3.3234375, 6.0109375, 5.835677083333334, 0.4471016376397193),
    ("s77", 79, 40, 2.621875, 5.11640625, 4.912239583333333, 0.48755535196213157),
    ("s29", 29, 40, 2.12265625, 3.16328125, 4.4375, 0.32897011607804394),
    ("s29", 30, 40, 2.35390625, 3.82109375, 3.994921875, 0.3839705581680638),
    ("s29", 31, 40, 1.8015625, 3.37109375, 3.8515625, 0.46558516801854),
)
_HEX40 = re.compile(r"^[0-9a-f]{40}$")


@dataclass
class Decision:
    """One signal decision: candidate labels per continuation (rows = continuation ids 0..K-1)."""

    digest: int
    task_id: str
    seed: int
    cycle: int
    order_id: str
    sample_class: str
    actor: str
    producers: list[str]
    values: np.ndarray  # (K, P) raw labels
    original: dict[str, float]

    @property
    def actor_index(self) -> int:
        return self.producers.index(self.actor)


# --------------------------------------------------------------------------------------------- loading


def load_rows(path: str, max_rows: int | None = None) -> list[dict[str, str]]:
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        rows: list[dict[str, str]] = []
        for row in reader:
            if max_rows is not None and len(rows) >= max_rows:
                break
            rows.append(row)
    return rows


def build_decisions(rows: Sequence[Mapping[str, str]], *, strict: bool = True) -> tuple[list[Decision], dict]:
    """Group raw rows into decisions (the archive's `_raw_cube` checks). `strict=False` (dry run) drops decisions
    the row subset covers incompletely instead of raising."""
    by_dec: dict[int, dict] = {}
    seen: set[tuple[int, int, str]] = set()
    for row in rows:
        digest = int(row["decision_digest"])
        cid = int(row["continuation_id"])
        producer = row["producer_id"]
        key = (digest, cid, producer)
        if key in seen:
            raise ValueError(f"duplicate raw label row {key}")
        seen.add(key)
        d = by_dec.setdefault(digest, {
            "task_id": row["task_id"], "seed": int(row["seed"]), "cycle": int(row["cycle"]),
            "order_id": row["order_id"], "sample_class": row["sample_class"],
            "actor": row["actor_best_producer"], "original": {}, "cont": {}})
        if (d["task_id"], d["seed"], d["cycle"], d["order_id"]) != (
                row["task_id"], int(row["seed"]), int(row["cycle"]), row["order_id"]):
            raise ValueError(f"decision digest collision/drift {digest}")
        value = float(row["label"])
        if not math.isfinite(value):
            raise ValueError(f"non-finite label at {key}")
        if cid == -1:
            d["original"][producer] = value
        elif cid >= 0:
            d["cont"].setdefault(cid, {})[producer] = value
        else:
            raise ValueError(f"invalid continuation_id {cid}")
    all_ids = sorted({cid for d in by_dec.values() for cid in d["cont"]})
    if all_ids != list(range(len(all_ids))):
        raise ValueError(f"continuation ids must be a contiguous 0..K-1 block, got {all_ids}")
    out: list[Decision] = []
    dropped = 0
    for digest, d in sorted(by_dec.items()):
        producers = sorted(d["original"])
        problem = None
        if len(producers) < 2:
            problem = "fewer than two candidates"
        elif d["actor"] not in producers:
            problem = "actor pick is not an eligible producer"
        elif set(d["cont"]) != set(all_ids):
            problem = "continuation coverage mismatch"
        elif any(set(d["cont"][cid]) != set(producers) for cid in all_ids):
            problem = "candidate coverage mismatch"
        if problem is not None:
            if strict:
                raise ValueError(f"{digest}: {problem}")
            dropped += 1
            continue
        values = np.array([[d["cont"][cid][p] for p in producers] for cid in all_ids], dtype=np.float64)
        out.append(Decision(digest, d["task_id"], d["seed"], d["cycle"], d["order_id"], d["sample_class"],
                            d["actor"], producers, values, dict(d["original"])))
    return out, {"continuations": len(all_ids), "decisions": len(out), "dropped_incomplete": dropped}


def check_registered_scope(signal: Sequence[Decision], k: int) -> list[str]:
    problems: list[str] = []
    if k != CONTINUATIONS:
        problems.append(f"{k} continuations, registered {CONTINUATIONS}")
    actual = {t: tuple(sorted({d.seed for d in signal if d.task_id == t})) for t in {d.task_id for d in signal}}
    if actual != REGISTERED_SEEDS:
        problems.append(f"task/seed scope {actual} != registered {REGISTERED_SEEDS}")
    if len(signal) != REGISTERED_SIGNAL:
        problems.append(f"{len(signal)} signal decisions, registered {REGISTERED_SIGNAL}")
    return problems


# --------------------------------------------------------------------------------------------- shared pieces


def winner_mask(means: np.ndarray, tol: float = FLAT_TOL) -> np.ndarray:
    """Tie-aware winner set (the archive's `_winner_set`): every candidate within `tol` of the best."""
    return (means.max() - means) <= tol


def selector_regret(values: np.ndarray, mask: np.ndarray) -> float:
    """EXP-0040's scenario regret of a selected set on continuations `values` (C, P): each continuation's own best
    minus the mean of the selected candidates, averaged over continuations."""
    return float(np.mean(values.max(axis=1) - values[:, mask].mean(axis=1)))


def balanced_splits(d: Decision, size: int, *, repeats: int = SPLIT_REPEATS,
                    split_seed: str = SPLIT_SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic balanced splits (the archive's `_balanced_splits` scheme, seeded from the registered split seed
    and the decision key): A = the first `size` ids of a permutation, B = the next `size`."""
    k = d.values.shape[0]
    if 2 * size > k:
        raise ValueError(f"split of {size}+{size} needs >= {2 * size} continuations, have {k}")
    blob = f"{split_seed}|{d.task_id}|{d.seed}|{d.cycle}|{d.order_id}|{size}"
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(blob.encode()).digest(), "big"))
    out = []
    for _ in range(repeats):
        p = rng.permutation(k)
        out.append((p[:size], p[size:2 * size]))
    return out


# --------------------------------------------------------------------------------------------- parity


def parity_metrics(signal: Sequence[Decision]) -> list[dict]:
    """EXP-0040's registered regret metrics per task and per seed (archive `_decision_summary` / `_aggregate_scope`,
    computed with `statistics.mean` as there)."""

    def per_decision(d: Decision) -> tuple[float, float, float]:
        mask = winner_mask(d.values.mean(axis=0))
        a = d.actor_index
        ens, act, rnd = [], [], []
        for row in d.values:
            oracle = float(row.max())
            ens.append(oracle - statistics.mean(float(v) for v in row[mask]))
            act.append(oracle - float(row[a]))
            rnd.append(oracle - statistics.mean(float(v) for v in row))
        return statistics.mean(ens), statistics.mean(act), statistics.mean(rnd)

    cache = {d.digest: per_decision(d) for d in signal}

    def scope(ds: Sequence[Decision], task: str, seed: int | None) -> dict:
        e = statistics.mean(cache[d.digest][0] for d in ds)
        a = statistics.mean(cache[d.digest][1] for d in ds)
        r = statistics.mean(cache[d.digest][2] for d in ds)
        return {"task_id": task, "seed": seed, "n_decisions": len(ds), "ensemble_regret": e, "actor_regret": a,
                "random_regret": r, "regret_reduction_vs_actor": (a - e) / a if a > 0 else 0.0}

    rows: list[dict] = []
    for task in sorted({d.task_id for d in signal}):
        td = [d for d in signal if d.task_id == task]
        rows.append(scope(td, task, None))
        for seed in sorted({d.seed for d in td}):
            rows.append(scope([d for d in td if d.seed == seed], task, seed))
    return rows


def parity_check(rows: Sequence[dict], reference: Sequence[tuple] = PARITY_REFERENCE,
                 tol: float = PARITY_TOL) -> dict:
    got = {(r["task_id"][-3:], r["seed"]): r for r in rows}
    mismatches: list[dict] = []
    max_abs = 0.0
    for suffix, seed, n, ens, act, rnd, red in reference:
        r = got.get((suffix, seed))
        if r is None:
            mismatches.append({"scope": [suffix, seed], "problem": "missing"})
            continue
        if r["n_decisions"] != n:
            mismatches.append({"scope": [suffix, seed], "problem": f"n_decisions {r['n_decisions']} != {n}"})
        for name, ref in (("ensemble_regret", ens), ("actor_regret", act), ("random_regret", rnd),
                          ("regret_reduction_vs_actor", red)):
            diff = abs(r[name] - ref)
            max_abs = max(max_abs, diff)
            if diff > tol:
                mismatches.append({"scope": [suffix, seed], "metric": name, "got": r[name], "ref": ref})
    if len(got) != len(reference):
        mismatches.append({"problem": f"{len(got)} scopes, reference {len(reference)}"})
    return {"match": not mismatches, "tolerance": tol, "max_abs_diff": max_abs, "mismatches": mismatches}


# --------------------------------------------------------------------------------------------- cross-half


def _softmax(x: np.ndarray, tau: float) -> np.ndarray:
    z = (x - x.max()) / tau
    e = np.exp(z)
    return e / e.sum()


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence, log base 2 (bounded in [0, 1])."""
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / b[nz])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    a, b = a - a.mean(), b - b.mean()
    den = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
    return None if den == 0.0 else float(np.dot(a, b)) / den


def confident(d: Decision) -> bool:
    """Full-ensemble top-two margin > 2 x its paired standard error (std of v_top1 - v_top2 over continuations,
    ddof 1, / sqrt(K)). A tied top is never confident."""
    means = d.values.mean(axis=0)
    order = np.argsort(-means, kind="mergesort")
    margin = float(means[order[0]] - means[order[1]])
    if margin <= FLAT_TOL:
        return False
    diff = d.values[:, order[0]] - d.values[:, order[1]]
    se = float(np.std(diff, ddof=1)) / math.sqrt(len(diff)) if len(diff) > 1 else 0.0
    return margin > 2.0 * se


def decision_cross_half(d: Decision, size: int, *, repeats: int = SPLIT_REPEATS, split_seed: str = SPLIT_SEED,
                        descriptive: bool = True) -> dict:
    """Per-decision means over the splits: cross-half regret of A's winner set on B, actor and random regret on the
    same B, and (if `descriptive`) the descriptive metrics."""
    a_idx = d.actor_index
    cross, actor, rand, vs_best, overlaps = [], [], [], [], []
    pearsons: list[float] = []
    jsd: dict[float, list[float]] = {t: [] for t in TAUS}
    for a_ids, b_ids in balanced_splits(d, size, repeats=repeats, split_seed=split_seed):
        va, vb = d.values[a_ids], d.values[b_ids]
        ma, mb = va.mean(axis=0), vb.mean(axis=0)
        wa = winner_mask(ma)
        oracle_b = vb.max(axis=1)
        cross.append(float(np.mean(oracle_b - vb[:, wa].mean(axis=1))))
        actor.append(float(np.mean(oracle_b - vb[:, a_idx])))
        rand.append(float(np.mean(oracle_b - vb.mean(axis=1))))
        if descriptive:
            vs_best.append(float(mb.max() - mb[wa].mean()))
            p = _pearson(ma, mb)
            if p is not None:
                pearsons.append(p)
            for t in TAUS:
                jsd[t].append(js_divergence(_softmax(ma, t), _softmax(mb, t)))
            wb = winner_mask(mb)
            overlaps.append(float(np.sum(wa & wb)) / float(np.sum(wa | wb)))
    out = {"cross_half_regret": float(np.mean(cross)), "actor_regret_b": float(np.mean(actor)),
           "random_regret_b": float(np.mean(rand))}
    if descriptive:
        out.update({
            "regret_vs_b_best_mean": float(np.mean(vs_best)),
            "pearson_centred_means": float(np.mean(pearsons)) if pearsons else None,
            "pearson_undefined_splits": repeats - len(pearsons),
            **{f"jsd_tau{int(t)}": float(np.mean(jsd[t])) for t in TAUS},
            "winner_overlap": float(np.mean(overlaps)), "confident": confident(d)})
    return out


def _aggregate(rows: Sequence[dict], scope: dict) -> dict:
    cross = statistics.mean(r["cross_half_regret"] for r in rows)
    actor = statistics.mean(r["actor_regret_b"] for r in rows)
    out = {**scope, "n_decisions": len(rows), "cross_half_regret": cross, "actor_regret_b": actor,
           "random_regret_b": statistics.mean(r["random_regret_b"] for r in rows),
           "reduction_vs_actor": (actor - cross) / actor if actor > 0 else 0.0}
    if "regret_vs_b_best_mean" in rows[0]:
        ps = [r["pearson_centred_means"] for r in rows if r["pearson_centred_means"] is not None]
        conf = [r for r in rows if r["confident"]]
        out.update({
            "regret_vs_b_best_mean": statistics.mean(r["regret_vs_b_best_mean"] for r in rows),
            "pearson_centred_means": statistics.mean(ps) if ps else None,
            "pearson_undefined_decisions": len(rows) - len(ps),
            **{f"jsd_tau{int(t)}": statistics.mean(r[f"jsd_tau{int(t)}"] for r in rows) for t in TAUS},
            "n_confident": len(conf),
            "winner_overlap_confident": statistics.mean(r["winner_overlap"] for r in conf) if conf else None,
            "winner_overlap_all": statistics.mean(r["winner_overlap"] for r in rows)})
    return out


def cross_half_tables(signal: Sequence[Decision], *, size: int = HALF, repeats: int = SPLIT_REPEATS,
                      split_seed: str = SPLIT_SEED) -> tuple[list[dict], list[dict]]:
    per = {d.digest: decision_cross_half(d, size, repeats=repeats, split_seed=split_seed) for d in signal}
    tasks, seeds = [], []
    for task in sorted({d.task_id for d in signal}):
        td = [d for d in signal if d.task_id == task]
        tasks.append(_aggregate([per[d.digest] for d in td], {"task_id": task, "half": size}))
        for seed in sorted({d.seed for d in td}):
            sd = [per[d.digest] for d in td if d.seed == seed]
            seeds.append(_aggregate(sd, {"task_id": task, "seed": seed, "half": size}))
    return tasks, seeds


def k_curve(signal: Sequence[Decision], *, repeats: int = SPLIT_REPEATS, split_seed: str = SPLIT_SEED) -> list[dict]:
    k = signal[0].values.shape[0] if signal else 0
    rows: list[dict] = []
    for size in K_CURVE:
        if 2 * size > k:
            continue
        per = {d.digest: decision_cross_half(d, size, repeats=repeats, split_seed=split_seed, descriptive=False)
               for d in signal}
        for task in sorted({d.task_id for d in signal}):
            rows.append(_aggregate([per[d.digest] for d in signal if d.task_id == task],
                                   {"task_id": task, "half": size}))
    return rows


def apply_rule(task_rows: Sequence[dict], seed_rows: Sequence[dict], *, n_tasks: int = len(REGISTERED_SEEDS)) -> dict:
    """D2: `usable` iff every task's reduction >= 25% and every trajectory seed's >= 10% (and all registered tasks
    are present)."""
    task_ok = {r["task_id"]: r["reduction_vs_actor"] >= TASK_REDUCTION for r in task_rows}
    seed_ok = {f"{r['task_id']}|{r['seed']}": r["reduction_vs_actor"] >= SEED_REDUCTION for r in seed_rows}
    usable = len(task_rows) == n_tasks and all(task_ok.values()) and bool(seed_ok) and all(seed_ok.values())
    return {"reading": "usable" if usable else "not_usable", "task_pass": task_ok, "seed_pass": seed_ok}


# --------------------------------------------------------------------------------------------- pre-registration


def registered_prereg_v21() -> dict:
    return {
        "format": "m6-prereg-v21", "change": "add-rl-fork-audit", "task": "2.2 / 3.1 (stage 0a)",
        "stage": "artifact-only re-read of EXP-0040's continuation labels by cross-half regret (design.md D2)",
        "input": {"file": "EXP-0040 artifacts/continuation_labels.csv", "sha256": INPUT_SHA256, "rows": INPUT_ROWS,
                  "continuations": CONTINUATIONS, "control": "continuation_id -1 = original suffix, not used"},
        "scope": {"sample_class": "signal", "decisions": REGISTERED_SIGNAL,
                  "tasks": {t: list(s) for t, s in REGISTERED_SEEDS.items()}},
        "parity": {"definition": "archive-1 eval/rollout_target_stability.py _decision_summary / _aggregate_scope: "
                                 "all 32 continuations, winner sets of the full means (tol 1e-9), per continuation "
                                 "oracle minus selected mean, decision-weighted per task / seed",
                   "tolerance": PARITY_TOL, "reference": [list(r) for r in PARITY_REFERENCE],
                   "on_mismatch": "invalid, exit 2, no new metric"},
        "splits": {"repeats": SPLIT_REPEATS, "half": HALF, "seed": SPLIT_SEED,
                   "derivation": "per decision: numpy default_rng(int(sha256('<seed>|task|seed|cycle|order|half'))), "
                                 "A = permutation[:half], B = permutation[half:2 half]"},
        "metric": "cross-half regret: winner set (tol 1e-9) of A's candidate means scored on B as EXP-0040 regret "
                  "(each continuation's own best minus the selected mean, averaged over B); actor and uniform random "
                  "scored on the same B; per decision mean over splits; decision-weighted per task / seed",
        "rule": {"usable": "on all 3 tasks (actor_regret_b - cross_half_regret) / actor_regret_b >= 0.25, and >= "
                           "0.10 on every trajectory seed (9)",
                 "not_usable": "otherwise", "task_reduction": TASK_REDUCTION, "seed_reduction": SEED_REDUCTION},
        "descriptive": {"regret_vs_b_best_mean": True, "pearson_centred_means": True,
                        "jsd_softmax_taus": list(TAUS), "jsd_log_base": 2,
                        "winner_overlap_confident": "top-two margin of the full means > 2 x paired SE (ddof 1)",
                        "k_curve_halves": list(K_CURVE)},
        "consequence": "usable admits the averaged expected outcome as a target form (D12 branch 2A), sized by the "
                       "K curve; it reopens nothing and EXP-0040's registered SEARCH_ONLY stands",
    }


def freeze() -> str:
    from .provenance import sha256_file

    PREREG_V21_PATH.write_text(json.dumps(registered_prereg_v21(), indent=1, sort_keys=True) + "\n")
    return sha256_file(str(PREREG_V21_PATH))


def prereg_problems() -> list[str]:
    from .provenance import sha256_file

    if PREREG_V21_SHA256 is None:
        return ["no pinned m6_prereg_v21.json (`--mode freeze`)"]
    if not PREREG_V21_PATH.exists() or sha256_file(str(PREREG_V21_PATH)) != PREREG_V21_SHA256:
        return ["m6_prereg_v21.json does not match its pinned SHA-256"]
    if json.loads(PREREG_V21_PATH.read_text()) != registered_prereg_v21():
        return ["the v21 pre-registration differs from the code"]
    return []


def real_run_problems(labels: str, source_commit: str, max_rows: int | None) -> list[str]:
    from .provenance import sha256_file

    problems = prereg_problems()
    if max_rows is not None:
        problems.append("--max-rows needs --dry-run")
    if not _HEX40.match(source_commit or ""):
        problems.append("a real run needs a 40-hex --source-commit")
    if not Path(labels).exists():
        problems.append(f"labels file {labels} missing")
    elif sha256_file(labels) != INPUT_SHA256:
        problems.append(f"labels SHA-256 {sha256_file(labels)} != registered {INPUT_SHA256}")
    return problems


# --------------------------------------------------------------------------------------------- driver


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        path.write_text("")
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def run(labels: str, out_dir: str, *, dry_run: bool, max_rows: int | None, source_commit: str,
        repeats: int = SPLIT_REPEATS) -> int:
    from .provenance import sha256_file

    if not dry_run:
        problems = real_run_problems(labels, source_commit, max_rows)
        if problems:
            for p in problems:
                print(f"[reread] refused: {p}", file=sys.stderr)
            return 2
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(labels, max_rows if dry_run else None)
    decisions, load_info = build_decisions(rows, strict=not dry_run)
    signal = [d for d in decisions if d.sample_class == "signal"]
    if not signal:
        raise ValueError("no complete signal decisions in the rows read")
    k = signal[0].values.shape[0]
    spec = {"format": "rollout-target-reread", "prereg": "m6_prereg_v21", "prereg_sha256": PREREG_V21_SHA256,
            "labels": {"path": str(Path(labels).resolve()), "rows_read": len(rows),
                       "sha256": None if dry_run else sha256_file(labels)},
            "load": load_info, "signal_decisions": len(signal), "source_commit": source_commit or None,
            "dry_run": dry_run, "status": "not a reading" if dry_run else "reading"}
    if not dry_run:
        scope = check_registered_scope(signal, k)
        if scope:
            raise ValueError(f"registered scope mismatch: {scope}")
    # 1. parity (real run only; a dry-run subset cannot reproduce the full-file metrics)
    parity_rows = parity_metrics(signal)
    _write_csv(out / "parity_by_scope.csv", parity_rows)
    parity = None
    if not dry_run:
        parity = parity_check(parity_rows)
        if not parity["match"]:
            doc = {**spec, "status": "invalid", "reading": None, "parity": parity}
            (out / "reading.json").write_text(json.dumps(doc, indent=1) + "\n")
            print("[reread] INVALID: parity with EXP-0040's metrics failed", file=sys.stderr)
            return 2
    # 2. cross-half regret, descriptive metrics, K curve
    half = min(HALF, k // 2)
    task_rows, seed_rows = cross_half_tables(signal, size=half, repeats=repeats)
    curve = k_curve(signal, repeats=repeats)
    _write_csv(out / "crosshalf_by_task.csv", task_rows)
    _write_csv(out / "crosshalf_by_seed.csv", seed_rows)
    _write_csv(out / "k_curve.csv", curve)
    doc = {**spec, "parity": parity, "half": half, "repeats": repeats, "per_task": task_rows,
           "per_seed": seed_rows, "k_curve": curve}
    if dry_run:
        doc["reading"] = "not a reading"
    else:
        doc.update(apply_rule(task_rows, seed_rows))
    (out / "reading.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
    (out / "spec.json").write_text(json.dumps(spec, indent=1) + "\n")
    print(f"[reread] {'DRY RUN (not a reading)' if dry_run else doc['reading']}: {len(signal)} signal decisions, "
          f"K={k}, half={half}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=("run", "freeze"), default="run")
    ap.add_argument("--labels", help="EXP-0040 continuation_labels.csv")
    ap.add_argument("--out-dir")
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-rows", type=int, default=None, help="dry run only: read the first N rows")
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    if not a.labels or not a.out_dir:
        ap.error("--labels and --out-dir are required")
    return run(a.labels, a.out_dir, dry_run=a.dry_run, max_rows=a.max_rows, source_commit=a.source_commit)


if __name__ == "__main__":
    raise SystemExit(main())
