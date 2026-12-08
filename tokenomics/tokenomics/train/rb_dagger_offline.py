"""EXP-0164's offline measurement (rebuild ruling 59 as amended): why the DAgger student's replenish head is flat where
the student goes. Nothing pinned is edited: EXP-0164's own code (`rb_dagger`, pre-registration `eba4e311`) is run by
import.

1. **Regenerate rounds 0, 1 and 2 exactly**: `rb_dagger.train_jobs` with EXP-0164's teacher (`present`), its betas and
   its students (round 1 driven by s0, round 2 by s1, read from EXP-0164's `models/` and checked against the fit
   records' `models_sha256`); the draws are pinned (`rb_dagger.mix_draw`). Each decision's `max_replenish` is kept on
   the side (a wrapper on `rb_student.replenish_label`, the records themselves unchanged) so asks can be read in units.
2. **Checks before anything is read (a miss stops the run, exit 4):** (a) every rollout row equals EXP-0164's
   `rollout_rows.jsonl` (the multiset of rows, units and record counts included); (b) the aggregate counts per fit
   (train / held / sampled per kind) equal `fits/s<k>.json` `counts`; (c) a refit of s0 from the regenerated round-0
   records (`rb_dagger.new_student` + `fit_student`, one epoch) reproduces s0's normaliser record and its first
   epoch's training and held-out losses (`curve[0]`, `heldout_curve[0]`, relative 1e-6).
3. **The measurement** on s2's trunk, frozen (the trunk as the run left it): the replenish head **as run** (s2's), **M1**
   (Poisson deviance on y = q / `max_replenish` with a log link: a linear head predicts log E[y]) and **M2** (a hurdle:
   ask-or-not by cross-entropy, the size given an ask by M1's loss on the positives; played as probability x size),
   M1 / M2 fitted on s2's training sample (`rb_dagger.aggregate`'s, as the run drew it). Evaluated, never trained on:
   the held-out training records by **family x driver** (`base` = round 0 beta 0, `teacher` = round 0 beta 1, `r1` =
   s0 with the teacher at beta 0.5, `r2` = s1) and **V**: the swap's three V-12 calm world-episodes driven by s2,
   labelled by the teacher (`rb_dagger.record_job`, beta 0). Per model and cell: the loss against the best constant's
   on the cell (each model's own loss), asked over the labels' total, the binned response (the model's mean u per
   quartile of the teacher's positive u), R^2 in units, the AUC of ask-or-not.
4. **The verdict (pre-stated):** the head **tracks** a cell when its loss is at least `LINE` (30%) below the constant's,
   else it is **flat**; every cell reports the loss ratio and its count of ask decisions, and a cell with fewer than
   `THIN` (1,000) ask decisions is **thin** and decides no branch. `family` when the as-run head is flat on `ws_loaded` held-out under the base stack's and the
   teacher's own driving (then inputs or loss: M1 / M2 decide); `driver` when it tracks there but is flat on
   `ws_loaded` under the students' driving (`r1`, `r2`) or on V (the student's states are missing from the records);
   `split` when it tracks on every held-out `ws_loaded` cell but is flat on V; `none` when it tracks everywhere.
5. **The records are kept** (outside git and git-lfs): the run directory is pulled to `/srv/research/dagger-records/
   EXP-0164/`; a manifest of every records file's SHA-256 is written (`records_manifest.json`) and committed in
   EXP-0164's directory.
6. **Events are recorded** on every regenerated rollout and V state (the director's standing rule; `eval/events/
   rb_record.py`): dataset `EXP-0164-regen` under the run directory (moved to `/srv/research/event-data/` after the
   pull; its `manifest.json` committed). Check (a) doubles as the recording's neutrality (every recorded row equals
   EXP-0164's unrecorded row); one episode per driver is replayed from the dataset and must be exact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import rb_dagger as dg

DRIVER = "tokenomics.train.rb_dagger_offline"
FORMAT = "rb-dagger-offline-v1"
REPO = dg.REPO
EXP = REPO / "experiments" / "EXP-0164-rb-dagger" / "artifacts" / "run"
TEACHER = "present"  # EXP-0164's run.json
ROUNDS = ((0, 0.0, None, "base"), (0, 1.0, None, "teacher"), (1, 0.5, "s0", "r1"), (2, 0.0, "s1", "r2"))
FIT_OF_ROUND = {0: "s0", 1: "s1", 2: "s2"}  # the files a fit saw: round 0 (both drivers), + round 1, + round 2
LINE = 0.30  # the head tracks a cell when its loss is at least 30% below the best constant's on the cell (confirmed)
THIN = 1000  # a cell with fewer ask decisions (input rows the env indexes) is `thin` and decides no branch
REL = 1e-6
DATASET = "EXP-0164-regen"
SEGMENT_ROLLOUTS = 32  # rollouts merged per Parquet segment
RECORD_S = 1.65  # recording's cost per rollout at horizon 100, measured locally (play +0.4 to 0.6 s, tables 1.1 to 1.2 s)
SETUP_S = 145
STOP_FACTOR = 1.5
TYPES = {"ccx13": 2, "ccx23": 4, "ccx33": 8}
AMENDMENT = {
    "n": 1, "of": "f1ad922e85eabdc94c200fe5a22703bffde07b5deb0374156efeccb2372a361a",
    "reason": "the run of f1ad922e (ccx23 179536998) was killed with rc 137 in the checks phase, 143 s after its "
              "regeneration ended: check_counts_and_refit held s0's aggregate and every round-0 record at once (VM "
              "measurement: 18.3 KB per producer record, 7.7 KB per orderer record, the refit's temporaries 6.1 KB per "
              "record: about 17.9 GB against a ccx23's 16 GB)",
    "changes": ["check_counts_and_refit: round 0 -> new_student -> freed, then the aggregates (EXP-0164's _fit_round "
                "order), memory freed and gc between steps; nothing read, no line, threshold or selection changed",
                "the checks phase writes its peak resident memory per step (offline.json checks.peak_rss_bytes)",
                "--resume: the killed run's dataset verified against its manifest, the records against "
                "records_manifest.json, every rollout kept and none played again"],
    "builds_on": {"rollouts_jsonl_sha256": "5ea113b4b43393cbf25a900824046bc176d9699f3a61d5a56bd63867491e8317",
                  "records_manifest_sha256": "72f73944fc3ee6318c631894b5d65a5ddc34913d0d5ee3c8e72f4e6026b988d3",
                  "dataset_manifest_sha256": "e937119221157869dbf959bce9bfbca180e4b3473742886dcdec719865d63242",
                  "where": "/srv/research/dagger-records/EXP-0164/run/off (335 rollouts, 670 records files, dataset "
                           "EXP-0164-regen, verify MATCH)"}}
ALLOWANCE = 6.1  # ruling 59 as amended: the director's 6 from stage 3 on a ccx23; +0.1 under ruling 36's rule (a size
# within 20%: the recording's measured overhead put the guard at 6.0017 after the superviser approved GUARD 6 on 5.66)
PREREG = Path(__file__).resolve().parent / "registry" / "rb_prereg_dagger_offline_v1.json"
PREREG_SHA256 = "d1c57f5f4f74a5893c98ba5b3fde46f9c30511729d8f76109c22a2b9ff5774e5"  # amendment 1 of f1ad922e (the killed run's load order; rebuild ruling 59 as amended)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def models_path(tag: str) -> Path:
    return EXP / "models" / f"{tag}.pt"


def model_problems() -> list[str]:
    out = []
    for k in ("s0", "s1", "s2"):
        want = json.loads((EXP / "fits" / f"{k}.json").read_text())["models_sha256"]
        if _sha(models_path(k)) != want:
            out.append(f"models/{k}.pt is not the fit record's ({want[:12]})")
    return out


# --- 1. regeneration ---


def regen_jobs(n: int | None = None, horizon: int = dg.HORIZON) -> list[dict]:
    from ..eval import rb_teacher_read as tr

    combo = tr.combination()
    out = []
    for r, beta, m, drv in ROUNDS:
        for j in dg.train_jobs(r, beta, TEACHER, combo, str(models_path(m)) if m else None, n, horizon):
            out.append(j | {"driver": drv})
    return out


def v_jobs(horizon: int = dg.HORIZON) -> list[dict]:
    """The swap's three V-12 calm world-episodes, s2 driving, the teacher labelling (beta 0)."""
    from ..eval import rb_teacher_read as tr

    combo = tr.combination()
    ms = [j for j in dg.monitor_jobs(None, None, horizon) if int(j["size"]) == 12 and j["part"] == "V"][:3]
    return [j | {"round": "v", "beta": 0.0, "teacher": TEACHER, "combo": combo, "models": str(models_path("s2")),
                 "driver": "v_s2", "job_id": f"dagger:v|{j['world']}|{j['episode']}"} for j in ms]


def rec_path(rdir: Path, job: Mapping[str, Any]) -> Path:
    safe = job["job_id"].replace("|", "_").replace(":", "_")
    return rdir / f"r{job['round']}" / f"{safe}.pkl.gz"


def record_one(args: tuple[dict, str]) -> dict[str, Any]:
    """`rb_dagger.record_job` with each decision's `max_replenish` kept on the side and the event record on; records,
    side and event tables saved by the worker; the row (EXP-0164's form) travels back."""
    import torch

    from ..eval.events import rb_record as rr
    from ..eval.events import record as erec
    from . import rb_student as st

    job, rdir = args
    torch.set_num_threads(1)
    side: list[float] = []
    orig = st.replenish_label

    def label(env: Any, pid: str, action: Any, inputs: Any) -> Any:
        side.append(float(env.spec_.max_replenish[pid]))
        return orig(env, pid, action, inputs)

    st.replenish_label = label  # type: ignore[assignment]
    envs: list[Any] = []
    t0 = time.perf_counter()
    try:
        with rr.recorded(envs):
            rec = dg.record_job(job)
    finally:
        st.replenish_label = orig  # type: ignore[assignment]
    secs = time.perf_counter() - t0
    p = rec_path(Path(rdir), job)
    dg.save_records(p, rec)
    np.save(p.with_suffix("").with_suffix(".maxr.npy"), np.asarray(side, np.float32))
    if len(envs) != 1:
        raise RuntimeError(f"{job['job_id']}: {len(envs)} envs recorded, not 1")
    eid = erec.episode_id(DATASET, job["job_id"])
    work = Path(rdir).parent / "event_work" / str(eid)
    n = rr.write_job(work, eid, rr.job_tables(envs[0], dataset=DATASET, job_key=job["job_id"],
                                              arm=f"dagger:{job['driver']}", world=job["world"],
                                              world_seed=int(job["entry"]["world_seed"]), seed=int(job["episode"]),
                                              horizon=int(job["horizon"]), seconds=secs))
    row = rec["row"] | {"records": {"producer": len(rec["producer"]), "orderer": len(rec["orderer"])}}
    return {"row": row, "job_id": job["job_id"], "driver": job["driver"], "world": job["world"],
            "seconds": round(secs, 3), "es_episode_id": str(eid), "es_work": str(work), "es_rows": n}


def regenerate(js: Sequence[dict], rdir: Path, workers: int, log: Path, segs: Any) -> tuple[list[dict], int]:
    """Every rollout (resumable: a job with a row and its records file is not played again); the event work
    directories merged into a Parquet segment every `SEGMENT_ROLLOUTS` rollouts (`rb_record.Segments`)."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    done = {json.loads(x)["job_id"]: json.loads(x) for x in log.read_text().splitlines()} if log.exists() else {}
    todo = [j for j in js if j["job_id"] not in done or not rec_path(rdir, j).exists()]
    pending = [(int(r["es_episode_id"]), Path(r["es_work"])) for r in done.values() if Path(r["es_work"]).exists()]

    def take(r: dict, fh: Any) -> None:
        fh.write(json.dumps(r, sort_keys=True, default=str) + "\n")
        fh.flush()
        done[r["job_id"]] = r
        pending.append((int(r["es_episode_id"]), Path(r["es_work"])))
        if len(pending) >= SEGMENT_ROLLOUTS:
            segs.close(list(pending))
            pending.clear()

    with log.open("a") as fh:
        if workers <= 1:
            for j in todo:
                take(record_one((j, str(rdir))), fh)
        else:
            with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
                for f in as_completed([ex.submit(record_one, (j, str(rdir))) for j in todo]):
                    take(f.result(), fh)
    if pending:
        segs.close(list(pending))
    return [done[j["job_id"]] for j in js], len(todo)


def replay_checks(out: Path, got: Sequence[Mapping[str, Any]]) -> tuple[list[str], list[dict]]:
    """One episode per driver replayed from the dataset (`eval/events/replay`): tables and episode row exact."""
    from ..eval.events import replay, store

    con = store.connect()
    store.attach_views(con, str(out / "dataset"))
    problems, detail, seen = [], [], set()
    for r in got:
        if r["driver"] in seen:
            continue
        seen.add(r["driver"])
        eid = int(r["es_episode_id"])
        tables = replay.load_tables(con, eid)
        replayed, row = replay.replay_episode(tables)
        bad = replay.compare_rows({t: store.read_table(con, t, eid) for t in replay.ev.TABLES}, replayed)
        diff = replay.compare_episode_row(tables["episodes"][0]["row"], row)
        detail.append({"job_id": r["job_id"], "exact": not bad and not diff})
        if bad or diff:
            problems.append(f"replay of {r['job_id']} differs: {dict(list(bad.items())[:2])} {diff}")
    return problems, detail


# --- 2. the checks ---


def check_rows(got: Sequence[Mapping[str, Any]]) -> list[str]:
    """(a) the multiset of rollout rows equals EXP-0164's."""
    want = sorted(json.dumps(json.loads(x), sort_keys=True) for x in (EXP / "rollout_rows.jsonl").read_text().splitlines())
    have = sorted(json.dumps(json.loads(json.dumps(r["row"], default=str)), sort_keys=True) for r in got)
    if want == have:
        return []
    miss = len(set(want) - set(have))
    return [f"rollout rows differ from EXP-0164's: {miss} of {len(want)} recorded rows not reproduced"]


def files_of(js: Sequence[Mapping[str, Any]], rdir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Per fit, the record files in the order EXP-0164's `run` aggregated them (round 0 beta 0, beta 1, then rounds)."""
    by = {d: [(j["world"], rec_path(rdir, j)) for j in js if j["driver"] == d] for d in ("base", "teacher", "r1", "r2")}
    return {"s0": by["base"] + by["teacher"], "s1": by["base"] + by["teacher"] + by["r1"],
            "s2": by["base"] + by["teacher"] + by["r1"] + by["r2"]}


def peak_rss() -> int:
    """The process's peak resident memory so far, bytes (`resource.getrusage`; Linux reports KiB)."""
    import resource

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= REL * max(1.0, abs(b))


def counts_from_rows(files: Sequence[tuple[str, Path]], n_of: Mapping[str, Mapping[str, int]]) -> dict[str, Any]:
    """`rb_dagger.aggregate`'s counts from each rollout's own record counts (no file loaded): train / held per kind by
    the held-out worlds, sampled = min(train, SAMPLE) (its stride keeps all below the sample)."""
    held = dg.heldout_worlds([{"world": w} for w, _ in files])
    c = {"train": {"producer": 0, "orderer": 0}, "held": {"producer": 0, "orderer": 0}}
    for w, p in files:
        for k in ("producer", "orderer"):
            c["held" if w in held else "train"][k] += int(n_of[str(p)][k])
    c["sampled"] = {k: min(c["train"][k], dg.SAMPLE[k]) for k in dg.SAMPLE}
    return c


def check_counts_and_refit(files: Mapping[str, list[tuple[str, Path]]], n_of: Mapping[str, Mapping[str, int]],
                           refit: bool = True) -> tuple[list[str], dict]:
    """(b) the counts per fit equal the fit records' (from the rollouts' record counts; s0's and s2's also from their
    aggregation); (c) s0 refitted for one epoch reproduces its normaliser record and first epoch. Returns the problems
    and s2's (train, held) for the measurement."""
    import gc

    problems: list[str] = []
    out: dict[str, Any] = {}
    sp = so = norm = None
    if refit:  # EXP-0164's `_fit_round` order: round 0 -> `new_student` -> freed, then the aggregate (memory)
        r0d = {"base": {"producer": [], "orderer": []}, "teacher": {"producer": [], "orderer": []}}
        for w, p in files["s0"]:
            d = "teacher" if "b1.0" in p.name else "base"
            rec = dg.load_records(p)
            for kk in ("producer", "orderer"):
                r0d[d][kk] += rec[kk]
        sp, so, norm = dg.new_student(r0d)
        del r0d, rec
        gc.collect()
        out.setdefault("memory", {})["round0_and_normaliser"] = peak_rss()
    for k in ("s0", "s1", "s2"):
        fit = json.loads((EXP / "fits" / f"{k}.json").read_text())
        if counts_from_rows(files[k], n_of) != fit["counts"]:
            problems.append(f"{k}: counts {counts_from_rows(files[k], n_of)} != recorded {fit['counts']}")
        if k == "s1":
            continue
        held = dg.heldout_worlds([{"world": w} for w, _ in files[k]])
        train, hold, counts = dg.aggregate(files[k], held)
        if json.loads(json.dumps(counts)) != fit["counts"]:
            problems.append(f"{k}: aggregate counts {counts} != recorded {fit['counts']}")
        if k == "s0" and refit:
            if abs(norm["head_bias"] - fit["normaliser"]["head_bias"]) > REL or \
                    json.loads(json.dumps(norm["producer"]["fit"]["restarted"])) != fit["normaliser"]["producer"]["fit"]["restarted"]:
                problems.append("s0: the normaliser record differs from the recorded one")
            saved = dict(dg.EPOCHS)
            dg.EPOCHS["first"] = 1  # one epoch; the schedule's max (8) unchanged, so epoch 1's rate is the run's
            try:
                fr = dg.fit_student(sp, so, train, hold)
            finally:
                dg.EPOCHS.clear()
                dg.EPOCHS.update(saved)
            got = {"curve0": fr["curve"][0], "held0": fr["heldout_curve"][0]}
            want = {"curve0": fit["curve"][0], "held0": fit["heldout_curve"][0]}
            out["refit"] = {"got": got, "recorded": want}
            for part in got:
                for head, v in want[part].items():
                    if head not in got[part]:  # a dry run's tiny sample can lack a head (all its worlds held out)
                        problems.append(f"s0 refit {part}: no {head} loss")
                    elif not _close(float(got[part][head]), float(v)):
                        problems.append(f"s0 refit {part} {head}: {got[part][head]} != recorded {v}")
        out.setdefault("memory", {})[f"{k}_aggregate" + ("_and_refit" if k == "s0" and refit else "")] = peak_rss()
        if k == "s2":
            out["train"], out["held"] = train, hold
        else:
            del train, hold
            sp = so = None
            gc.collect()
    return problems, out


# --- 3. the measurement ---


def embed(sp: Any, records: Sequence[tuple[Any, Any]], maxr: Sequence[float], batch: int = 512) -> dict[str, np.ndarray]:
    """s2's frozen trunk over producer records: the replenish head's input per masked input row, the as-run head's u,
    the label y = expm1(u), the row's `max_replenish`."""
    import torch

    from . import rb_student as st

    xs, us, ys, ms = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(records), batch):
            chunk = records[i:i + batch]
            h, pooled, seg, _ = st.student_trunk_batch(sp, [f for f, _ in chunk])
            if not h["input"].shape[0]:
                continue
            x = torch.cat([h["input"], pooled[seg["input"]]], 1)
            u = sp.replenish_log(x).squeeze(-1)
            mask = np.concatenate([y["mask"] for _, y in chunk]) > 0
            lab = np.concatenate([y["replenish_u"] for _, y in chunk])
            mr = np.concatenate([[maxr[i + j]] * len(y["mask"]) for j, (_, y) in enumerate(chunk)])
            xs.append(x.numpy()[mask])
            us.append(u.numpy()[mask])
            ys.append(np.expm1(lab[mask]))
            ms.append(mr[mask])
    cat = (lambda v: np.concatenate(v) if v else np.zeros(0, np.float32))
    return {"x": np.concatenate(xs) if xs else np.zeros((0, 1), np.float32), "u_run": cat(us), "y": cat(ys),
            "maxr": cat(ms)}


def fit_m1(x: np.ndarray, y: np.ndarray, iters: int = 200) -> tuple[np.ndarray, float]:
    """M1: eta = x w + b, loss mean(exp(eta) - y eta) (the Poisson deviance up to a constant), from w = 0, b = log mean y."""
    import torch

    X, Y = torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.float32))
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.tensor(float(np.log(max(y.mean(), 1e-6))), requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=iters, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        eta = (X @ w + b).clamp(-20, 8)
        loss = (torch.exp(eta) - Y * eta).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), float(b.detach())


def fit_logit(x: np.ndarray, z: np.ndarray, iters: int = 200) -> tuple[np.ndarray, float]:
    import torch

    X, Z = torch.from_numpy(x.astype(np.float32)), torch.from_numpy(z.astype(np.float32))
    w = torch.zeros(X.shape[1], requires_grad=True)
    p0 = min(max(float(z.mean()), 1e-4), 1 - 1e-4)
    b = torch.tensor(float(np.log(p0 / (1 - p0))), requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=iters, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, Z)
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), float(b.detach())


def _huber(e: np.ndarray, d: float) -> np.ndarray:
    a = np.abs(e)
    return np.where(a <= d, 0.5 * a * a, d * (a - 0.5 * d))


def _auc(score: np.ndarray, pos: np.ndarray) -> float | None:
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if not n1 or not n0:
        return None
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    s = score[order]
    i = 0
    while i < len(s):  # average ranks over ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def cell_stats(e: Mapping[str, np.ndarray], models: Mapping[str, Any]) -> dict[str, Any]:
    """Every statistic for every model on one cell (module docstring 3)."""
    from . import rb_student as st

    y, x, mr = e["y"], e["x"], e["maxr"]
    if not len(y):
        return {"rows": 0}
    u_lab = np.log1p(y)
    pos = y > 0
    qs = np.quantile(u_lab[pos], [0, .25, .5, .75, 1.0]) if pos.any() else []
    thin = len(y) < THIN
    out: dict[str, Any] = {"rows": int(len(y)), "ask_decisions": int(len(y)), "thin": bool(thin),
                           "zero_share": float(1 - pos.mean()),
                           "label_total_units": float((y * mr).sum()), "label_mean_y": float(y.mean())}
    w1, b1 = models["m1"]
    wl, bl = models["m2_logit"]
    ws, bs = models["m2_size"]
    eta1 = np.clip(x @ w1 + b1, -20, 8)
    logit = x @ wl + bl
    p = 1 / (1 + np.exp(-np.clip(logit, -40, 40)))
    eta2 = np.clip(x @ ws + bs, -20, 8)
    u_run = e["u_run"]
    preds = {"as_run": np.expm1(np.clip(u_run, 0, st.U_MAX)), "m1": np.exp(eta1), "m2": p * np.exp(eta2)}
    scores = {"as_run": u_run, "m1": eta1, "m2": logit}
    c_med, c_mean = float(np.median(u_lab)), float(u_lab.mean())
    ym = float(y.mean())
    pm = float(pos.mean())
    ypos = float(y[pos].mean()) if pos.any() else 0.0
    losses = {
        "as_run": (float(_huber(u_run - u_lab, st.HUBER_DELTA).mean()),
                   min(float(_huber(c_med - u_lab, st.HUBER_DELTA).mean()), float(_huber(c_mean - u_lab, st.HUBER_DELTA).mean())),
                   "Huber 0.1 on u; constant = the better of the label's median and mean"),
        "m1": (float((np.exp(eta1) - y * eta1).mean()),
               float((ym - y * np.log(max(ym, 1e-12))).mean()), "Poisson deviance (up to a constant); constant = mean"),
        "m2": (float(np.mean(np.logaddexp(0, -logit) * pos + np.logaddexp(0, logit) * (~pos)))
               + (float(((np.exp(eta2) - y * eta2) * pos).sum() / max(1, pos.sum())) if pos.any() else 0.0),
               float(-(pm * np.log(max(pm, 1e-12)) + (1 - pm) * np.log(max(1 - pm, 1e-12))))
               + (float((ypos - y[pos] * np.log(max(ypos, 1e-12))).mean()) if pos.any() else 0.0),
               "cross-entropy on ask-or-not + Poisson deviance on the positives; constant = the share and the mean size"),
    }
    sst = float(((y * mr - (y * mr).mean()) ** 2).sum())
    for name, q in preds.items():
        loss, const, form = losses[name]
        bins = []
        for lo, hi in zip(qs[:-1], qs[1:]):
            m = pos & (u_lab > lo) & (u_lab <= hi) if lo != qs[0] else pos & (u_lab >= lo) & (u_lab <= hi)
            if m.any():
                bins.append({"teacher_u": float(u_lab[m].mean()), "model_u": float(np.log1p(q[m]).mean()),
                             "rows": int(m.sum())})
        out[name] = {"loss": loss, "constant_loss": const, "loss_ratio": loss / const if const > 0 else None,
                     "below_constant": 1 - loss / const if const > 0 else None,
                     "tracks": None if thin else bool(const > 0 and loss <= (1 - LINE) * const), "loss_form": form,
                     "asked_over_labels": float((q * mr).sum() / max(1e-9, (y * mr).sum())),
                     "r2_units": 1 - float(((q * mr - y * mr) ** 2).sum()) / sst if sst > 0 else None,
                     "auc_ask": _auc(scores[name], pos), "binned": bins}
    return out


def family_of(world: str) -> str:
    return "ws_loaded" if "ws_loaded" in world else "sparse_wide" if "sparse_wide" in world else "other"


def verdict(table: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Module docstring 4, on the as-run head."""
    def tracks(cell: str) -> bool | None:  # None: the cell is missing or thin (it decides no branch)
        c = table.get(cell, {}).get("as_run")
        return None if not c or c["tracks"] is None else bool(c["tracks"])

    own = [tracks(f"ws_loaded/{d}") for d in ("base", "teacher")]
    stud = [tracks(f"ws_loaded/{d}") for d in ("r1", "r2")]
    v = tracks("V/v_s2")
    if any(t is False for t in own):
        name = "family"
    elif any(t is False for t in stud):
        name = "driver"
    elif None in own + stud + [v]:
        name = "undefined"
    elif v is False:
        name = "split"
    else:
        name = "none"
    return {"verdict": name, "tracks": {"ws_loaded/base": own[0], "ws_loaded/teacher": own[1], "ws_loaded/r1": stud[0],
                                        "ws_loaded/r2": stud[1], "V/v_s2": v}, "line": LINE,
            "then": {"family": "inputs or loss: M1 / M2's rows on the loaded cells decide the loss form",
                     "driver": "the student's states are missing from the records: more student-driven data on loaded "
                               "worlds or more rounds; M1 / M2 reported, the loss form unchanged",
                     "split": "it does not carry across worlds", "none": "the head tracks everywhere it is read"}[name]
            if name in ("family", "driver", "split", "none") else None}


def measure(js: Sequence[Mapping[str, Any]], vjs: Sequence[Mapping[str, Any]], rdir: Path, train: Sequence[Any],
            train_maxr: Sequence[float]) -> dict[str, Any]:
    sp, _ = dg.load_student(str(models_path("s2")))
    sp.eval()
    tr_e = embed(sp, train, train_maxr)
    w1, b1 = fit_m1(tr_e["x"], tr_e["y"])
    pos = tr_e["y"] > 0
    wl, bl = fit_logit(tr_e["x"], pos.astype(np.float32))
    ws, bs = fit_m1(tr_e["x"][pos], tr_e["y"][pos])
    models = {"m1": (w1, b1), "m2_logit": (wl, bl), "m2_size": (ws, bs)}
    held = dg.heldout_worlds([{"world": j["world"]} for j in js])
    table: dict[str, Any] = {"train": cell_stats(tr_e, models)}
    del tr_e
    cells: dict[str, tuple[list, list]] = {}
    for j in list(js) + list(vjs):
        if j["driver"] != "v_s2" and j["world"] not in held:
            continue
        p = rec_path(rdir, j)
        rec = dg.load_records(p)
        mr = np.load(p.with_suffix("").with_suffix(".maxr.npy")).tolist()
        key = "V/v_s2" if j["driver"] == "v_s2" else f"{family_of(j['world'])}/{j['driver']}"
        c = cells.setdefault(key, ([], []))
        c[0].extend(rec["producer"])
        c[1].extend(mr)
    for key, (recs, mr) in sorted(cells.items()):
        table[key] = cell_stats(embed(sp, recs, mr), models)
    return {"table": table, "verdict": verdict(table),
            "models": {"m1_bias": b1, "m2_logit_bias": bl, "m2_size_bias": bs}}


# --- the run, size, pre-registration ---


def train_maxr(files: Sequence[tuple[str, Path]], n_records: int) -> list[float]:
    """The side `max_replenish` of s2's training sample, in `rb_dagger.aggregate`'s order (the same stride)."""
    per = []
    for w, p in files:
        per.append((w, np.load(p.with_suffix("").with_suffix(".maxr.npy"))))
    held = dg.heldout_worlds([{"world": w} for w, _ in files])
    tot = sum(len(m) for w, m in per if w not in held)
    pick = set(dg.stride(tot, dg.SAMPLE["producer"]))
    out, at = [], 0
    for w, m in per:
        if w in held:
            continue
        for v in m.tolist():
            if at in pick:
                out.append(v)
            at += 1
    counts = len(out)
    if counts != n_records:
        raise ValueError(f"side max_replenish {counts} != training sample {n_records}")
    return out


def manifest(rdir: Path) -> dict[str, Any]:
    files = sorted(p for p in rdir.rglob("*") if p.is_file())
    return {"format": FORMAT + "-records-manifest", "root": "the run's records/ (pulled to /srv/research/dagger-records/"
            "EXP-0164/records)", "files": {str(p.relative_to(rdir)): {"sha256": _sha(p), "bytes": p.stat().st_size}
                                          for p in files}}


def resume_problems(out: Path, rdir: Path, n_jobs: int) -> list[str]:
    """A resume's inputs (amendment 1): the event dataset against its manifest (`store.verify`), the records against
    `records_manifest.json`, and every rollout kept (`n_jobs` rows, each with its records file)."""
    from ..eval.events import store

    problems = []
    man = json.loads((out / "manifest.json").read_text())
    problems += [f"dataset: {x}" for x in store.verify(store.connect(), out / "dataset", man)]
    want = json.loads((out / "records_manifest.json").read_text())["files"]
    have = manifest(rdir)["files"]
    if have != want:
        problems.append(f"records differ from records_manifest.json ({len(set(have) ^ set(want))} files differ or "
                        "are missing)")
    rows = [json.loads(x) for x in (out / "rollouts.jsonl").read_text().splitlines() if x.strip()]
    if len({r["job_id"] for r in rows}) != n_jobs:
        problems.append(f"{len({r['job_id'] for r in rows})} rollouts kept, not {n_jobs}")
    return problems


def run(out: Path, workers: int, n: int | None, horizon: int, dry: bool, source_commit: str = "0" * 40,
        resume: bool = False) -> int:
    from ..eval.events import rb_record as rr

    out.mkdir(parents=True, exist_ok=True)
    rdir = out / "records"
    js, vjs = regen_jobs(n, horizon), v_jobs(horizon)
    stamps = {"start": time.time()}
    if resume:  # amendment 1: the regenerated data of the killed run, verified before anything is read from it
        bad = resume_problems(out, rdir, len(js) + len(vjs))
        if bad:
            doc = {"format": FORMAT, "status": "stopped", "checks": {"problems": bad}, "resume": True}
            (out / "offline.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
            print(json.dumps({"status": "stopped", "problems": bad[:5]}))
            return 4
    segs = rr.Segments(out, DATASET)
    got, played = regenerate(js + vjs, rdir, workers, out / "rollouts.jsonl", segs)
    if resume and played:
        print(json.dumps({"status": "stopped", "problems": [f"the resume played {played} rollouts, not 0"]}))
        return 4
    if played or not (out / "manifest.json").exists():  # a resume with nothing played keeps the finished dataset
        segs.finish(source_commit)
    stamps["regenerated"] = time.time()
    if not resume:
        (out / "records_manifest.json").write_text(json.dumps(manifest(rdir), indent=1, sort_keys=True) + "\n")
    problems = [] if dry else model_problems() + check_rows([g for g in got if g["driver"] != "v_s2"])
    rp, replays = replay_checks(out, got)
    problems += rp
    files = files_of(js, rdir)
    n_of = {str(rec_path(rdir, j)): g["row"]["records"] for j, g in zip(js + vjs, got)}
    p2, keep = check_counts_and_refit(files, n_of, refit=True)
    if not dry:
        problems += p2
    stamps["checked"] = time.time()
    doc: dict[str, Any] = {"format": FORMAT, "checks": {"problems": problems, "refit": keep.get("refit"),
                                                       "replays": replays, "peak_rss_bytes": keep.get("memory")},
                           "dry_run": dry, "dataset": DATASET, "resume": {"resumed": resume, "played": played}}
    print(json.dumps({"peak_rss_bytes": keep.get("memory")}), flush=True)
    if problems:
        doc["status"] = "stopped"
        (out / "offline.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
        print(json.dumps({"status": "stopped", "problems": problems[:5]}))
        return 4
    mr = train_maxr(files["s2"], len(keep["train"]["producer"]))
    res = measure(js, vjs, rdir, keep["train"]["producer"], mr)
    stamps["measured"] = time.time()
    doc["checks"]["peak_rss_bytes"] = (keep.get("memory") or {}) | {"measurement": peak_rss()}
    doc |= {"status": "valid", **res, "seconds": {k: round(v - stamps["start"], 1) for k, v in stamps.items()}}
    (out / "offline.json").write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps({"status": "valid", "verdict": res["verdict"]["verdict"]}))
    return 0


def size_plan(js: Sequence[Mapping[str, Any]], type_: str = "ccx23", serial_s: float = 0.0) -> dict[str, Any]:
    """Each rollout at EXP-0164's timed class price x 1.5 (its timing.json; the rollouts carry no seconds of their own:
    `record/student` for every student- or base-driven rollout, `record/teacher` for beta 1), the serial phase (the
    checks' aggregation and refit, the measurement) at its measured seconds x 1.5."""
    t = json.loads((EXP / "timing.json").read_text())["price_s"]
    w = TYPES[type_]
    cost = [STOP_FACTOR * (float(t["record/teacher" if float(j["beta"]) == 1.0 else "record/student"]) + RECORD_S)
            for j in js]
    work = max(sum(cost) / w, max(cost)) + STOP_FACTOR * serial_s
    est = (work + SETUP_S) * w / 3600
    ok = STOP_FACTOR * est <= ALLOWANCE
    return {"run": ok, "type": type_, "workers": w, "jobs": len(js), "rollout_cpu_s": round(sum(cost)),
            "serial_s": round(STOP_FACTOR * serial_s), "work_s": round(work), "estimate_vcpu_h": round(est, 3),
            "guard_vcpu_h": round(STOP_FACTOR * est, 2), "stop_s": int(STOP_FACTOR * work), "allowance": ALLOWANCE}


def document() -> dict[str, Any]:
    """The pre-registration: the method, the line, the verdict rule, the inputs by hash, this file's source."""
    inputs = {n: _sha(EXP / n) for n in ("rollout_rows.jsonl", "timing.json", "fits/s0.json", "fits/s1.json",
                                         "fits/s2.json", "models/s0.pt", "models/s1.pt", "models/s2.pt")}
    src = Path(__file__).read_text().splitlines()
    body = "\n".join(x for x in src if not x.startswith("PREREG_SHA256 = "))
    return {"format": "rb-prereg-dagger-offline-v1", "driver": DRIVER,
            "ruling": "rebuild ruling 59 as amended (the director, c730c02b; allowance from stage 3)",
            "rounds": [list(r) for r in ROUNDS], "teacher": TEACHER, "line": LINE, "thin": THIN, "rel": REL,
            "dataset": DATASET, "record_s": RECORD_S,
            "verdict_rule": verdict.__doc__, "method": __doc__, "inputs": inputs,
            "exp0164_prereg": dg.PREREG_SHA256, "allowance_vcpu_h": ALLOWANCE, "setup_s": SETUP_S,
            "stop_factor": STOP_FACTOR, "x86": True,
            "source_sha256": hashlib.sha256(body.encode()).hexdigest(), "amendment": AMENDMENT}


def prereg_problems() -> list[str]:
    if not PREREG_SHA256 or not PREREG.exists():
        return [f"{PREREG.name} is not pinned"]
    raw = PREREG.read_bytes()
    out = [] if hashlib.sha256(raw).hexdigest() == PREREG_SHA256 else [f"{PREREG.name}: not the pinned sha256"]
    doc, want = json.loads(raw), document()
    return out + [f"{PREREG.name}: {k} differs" for k in sorted(set(doc) | set(want)) if doc.get(k) != want.get(k)]


def freeze() -> str:
    text = json.dumps(document(), indent=1, sort_keys=True) + "\n"
    PREREG.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("size", "run", "freeze"), required=True)
    ap.add_argument("--out-dir", default="/var/tmp/rb-dagger-offline")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--type", default="ccx23", choices=tuple(TYPES))
    ap.add_argument("--serial-s", type=float, default=0.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worlds", type=int, help="dry run: the first n training worlds")
    ap.add_argument("--horizon", type=int, default=dg.HORIZON)
    ap.add_argument("--source-commit", default="0" * 40)
    ap.add_argument("--resume", action="store_true", help="amendment 1: the killed run's regenerated data, verified; "
                                                          "no rollout played again")
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def exit_(code: int, err: str = "") -> int:
        tmp = out / f"{a.mode}.exit.tmp"
        tmp.write_text(json.dumps({"format": FORMAT + "-exit", "exit_code": code, "error": err, "host": platform.node(),
                                   "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        tmp.replace(out / f"{a.mode}.exit")
        return code

    try:
        if not a.dry_run and (a.worlds is not None or a.horizon != dg.HORIZON):
            raise ValueError("a filter needs --dry-run")
        if not a.dry_run and platform.machine() not in ("x86_64", "AMD64"):
            raise ValueError("a real run needs an x86 host")
        if not a.dry_run and (prereg_problems() + model_problems()):
            raise ValueError("; ".join(prereg_problems() + model_problems()))
        js = regen_jobs(a.worlds, a.horizon) + v_jobs(a.horizon)
        if a.mode == "size":
            plan = size_plan(js, a.type, a.serial_s)
            (out / "sizes.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
            print(json.dumps(plan))
            return exit_(0 if plan["run"] else 3)
        if not a.dry_run and len(a.source_commit) != 40:
            raise ValueError("a real run needs a 40-hex --source-commit")
        return exit_(run(out, a.workers, a.worlds, a.horizon, a.dry_run, a.source_commit, a.resume))
    except ValueError as exc:
        print(f"[rb_dagger_offline] refused: {exc}", file=sys.stderr)
        return exit_(2, str(exc))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        exit_(1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
