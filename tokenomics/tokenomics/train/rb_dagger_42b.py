"""EXP-0173: DAgger at 42 producers, round B (rebuild ruling 74): the 16 world-episodes of round A (EXP-0172) driven by
`s3`, beta 0, labels on every cycle up to cycle 16 and every eighth cycle after; the next student `s4` fitted warm from
`s3` on rounds 0-2 at 12 and rounds A and B at 42; the gate against `s3`'s recorded units; the reads on V at 42 and 12.

**Worlds and jobs:** EXP-0172's (`rb_dagger_42.worlds`): round A's 16 world-episodes in their interleaved cut order, one
rollout each, driven by `s3` as it is (`acc:exp`, own-state heads); accept slots 1,024 / 128 / 96 (ruling 47).

**Labels** (ruling 73): every cycle 1 .. `DENSE_TO` (16) solved and labelled, then the cycles c with c mod 8 = the
episode's offset (sha256 of the job key); on every other cycle the labeller records the demand history without a solve.
Each rollout's row carries every solve's cycle and seconds (`solves`), and is appended as its job ends (ruling 74), so a
stop inside the round loses at most the rollouts still running.

**The fit:** warm from `s3` as it is (no copy re-choice: amendment 2's second round did not re-choose either); rounds
0-2 at 12 (EXP-0169's kept records, counts checked against `s2`'s fit) and rounds A (EXP-0172's 32 files, by digest) and
B at 42; held out: `s2`'s 12-producer worlds and every 10th round-A world by id. Round A and B's training records are
kept whole; the 12-producer records thinned to `rb_dagger.SAMPLE` less them. Memory (not measured ahead; peak RSS
recorded in the fit): with round B the 42-producer records are about 11% of the producer and 56% of the orderer sample
(round A alone 4.9% / 21.9%), 2.2 x / 3.1 x the rows per record of 12's; the in-memory sample about doubles against
`s3`'s fit; a ccx23 holds 16 GB.

**The gate:** `s4`'s units summed over EXP-0172's 4 held-out world-episodes exceed `s3`'s recorded 48,734 (EXP-0172's
gate rows, the demand digests checked equal), else stop (exit 3) and to the director.

**The reading:** V at 42 (EXP-0170's nine) **`holds_at_42`** when no `s4` play dies and it reaches 0.95 of R on at least
7 of the 9, else `not_yet_at_42` (`rb_dagger_42.v42_reading`); V at 12 **no regression** against `s2`
(`rb_dagger_42.v12_reading`). Reported: paired against R, the labeller, the base stack, `s2` and `s3` (EXP-0172's rows),
the guards, orders delivered in full.

**Size (DIAGNOSTICS 61, round A's measured prices):** per world family x regime the largest seconds per solve and the
largest play time without the solves among round A's rollouts of the driver `PRICE_DRIVER` (EXP-0172's
`round_a_rows.jsonl`, pinned). **Pricing assumption (the superviser, 2026-12-09; not measured): `s3`-driven states solve
like the reactive driver's states** (both expand the inventory limit: `s3` 232-1,066 expansions a play); the `s2`-driven
states of round A solved up to 3x slower on `ws_wide` calm. Each rollout = that play + its labelled cycles x that solve
+ the recording at 42; the aggregate's record loads at round A's measured seconds per file and pass; the fit at round
A's measured 404 s scaled by the rows per record of the 42-producer share; `s4`'s plays at `s3`'s measured largest
(EXP-0172); each class x 1.5; guard = 1.5 x estimate inside `ALLOWANCE` (7.7: ruling 74's 7.5 raised under ruling 36).
**Cut order** (pre-registered, ruling 74): 16 -> 14 -> 12 world-episodes from the end of the interleaved list; under 12
the size says `run: false` (exit 3) and the step goes to the director. The run's stop is the backstop: rows are appended
as each rollout ends, so a stop keeps every finished row; the measured per-solve seconds (`solves`) price any later
step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import rb_dagger as dg
from . import rb_dagger_42 as D
from . import rb_dagger_level as L
from . import rb_dagger_level_amend as A
from . import rb_dagger_level_amend2 as A2

DRIVER = "tokenomics.train.rb_dagger_42b"
FORMAT = "rb-dagger-42b-v1"
DATASET = "EXP-0173-dagger42b"
REPO = L.REPO
DECODE = D.DECODE
SPACING = D.SPACING
DENSE_TO = 16  # ruling 73
ROUND_CUTS = (16, 14, 12)
EXP0172 = "experiments/EXP-0172-rb-dagger42/artifacts/resume/read"
S3 = f"{EXP0172}/models/s3.pt"
S3_ROWS = {"gate": f"{EXP0172}/gate_rows.jsonl", "v42": f"{EXP0172}/v42_rows.jsonl", "v12": f"{EXP0172}/v12_rows.jsonl"}
ROUND_A_ROWS = f"{EXP0172}/round_a_rows.jsonl"
S3_FIT = f"{EXP0172}/fits/s3.json"
RECORDS_A = "/srv/research/event-data/EXP-0172-rb-dagger42/resume/read/records/rA"  # outside git, by digest
S3_GATE_SUM = 48734.0
PRICE_DRIVER = "reactive"  # the superviser, 2026-12-09: s3's states priced like the reactive driver's (not measured)
FIT_S_MEASURED = 404.0  # EXP-0172's fit of s3 (fits/s3.json "seconds")
LOAD_PASS_S = 0.27  # EXP-0172: seconds per record file and pass, measured (aggregate and copies)
ALLOWANCE = 7.7  # rebuild ruling 74's 7.5 raised by the superviser under ruling 36 (stage 3 room 7.99)
SETUP_S = D.SETUP_S
STOP_FACTOR = D.STOP_FACTOR
TYPES = D.TYPES
PREREG = Path(__file__).resolve().parent / "registry" / "rb_prereg_dagger_42b_v1.json"
PREREG_SHA256 = "7b1c9b096ca75dac2117b9c51711ab5c8e572a4bb8196184765ef8b3764ab1ef"


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _peak_rss_mb() -> float:
    import resource

    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def labelled_cycles(job_key: str, horizon: int) -> list[int]:
    """Every cycle up to `DENSE_TO`, then c mod `SPACING` = the episode's offset (the cycle counter runs 1 ..
    horizon)."""
    o = D.offset(job_key, SPACING)
    return [c for c in range(1, horizon + 1) if c <= DENSE_TO or c % SPACING == o]


def round_jobs(entries: Sequence[Any], horizon: int = L.HORIZON) -> list[dict]:
    out = []
    for e in entries:
        j = D._job(e, horizon, "round_b")
        out.append(j | {"driver": "s3", "round": "B", "beta": 0.0, "job_id": f"roundB:s3|{e.id}|{j['episode']}"})
    return out


def _rec_path(out: Path, job: Mapping[str, Any]) -> Path:
    safe = job["job_id"].replace("|", "_").replace(":", "_")
    return Path(out) / "records" / "rB" / f"{safe}.pkl.gz"


# --- the rollout ---


def record_b(args: tuple[dict, str]) -> dict[str, Any]:
    """`rb_dagger_42.record_sparse` (copied: that module is frozen by EXP-0172) for round B: `s3` drives (no reactive
    bit), the labelled cycles of `labelled_cycles`, every solve's cycle and seconds in the row."""
    import torch

    from ..env.producer_turns import default_fund_policy
    from ..eval import rb_teacher_grid as gr
    from ..eval import rb_teacher_read as tr
    from ..eval.events import rb_record as rr
    from ..eval.events import record as erec
    from ..eval.runner import run_episode
    from . import rb_imitation as ri
    from . import rb_nets as rn
    from . import rb_student as st

    job, out = args
    torch.set_num_threads(1)
    lab = set(labelled_cycles(job["job_id"], int(job["horizon"])))
    envs: list[Any] = []
    intent: list[dict[str, Any]] = []
    prod_recs: list[Any] = []
    orde_recs: list[Any] = []
    labels: list[dict[str, Any]] = []
    solve_wall: dict[int, float] = {}
    n_dec = [0]
    with A2.own_state_heads(), L._Patched(), rr.recorded(envs):
        A.DATASET = DATASET
        env = L.env_for(job)
        teacher = L.make_labeller(job["combo"])
        sp, so = A2.load_level(str(REPO / S3))
        prod, order, accept = A.decode_policies(A.ToggleDecode(DECODE), intent)(sp, so)
        first: list[int | None] = [None]

        def p(e: Any, agent: str) -> Any:
            pid = e._role[agent][1]
            c = int(e.system.cycle_counter)
            if first[0] != c:
                first[0] = c
                if c not in lab:
                    teacher._record(e.system)  # the demand history, every cycle (a solve records it itself)
            t_act = None
            if c in lab:
                t0 = time.perf_counter()
                t_act = np.asarray(teacher.producing(e, agent))
                solve_wall[c] = solve_wall.get(c, 0.0) + time.perf_counter() - t0
            act = np.asarray(prod(e, agent), dtype=np.float32).copy()
            g_n = e.spec_.num_inputs
            n_dec[0] += 1
            seq = n_dec[0] - 1
            intent[-1]["seq"] = seq
            if t_act is not None:
                f = st.producer_features(e, pid, e.system.producer_entity_view(pid))
                s = e.spec_
                mr = float(max(1, s.max_replenish[pid]))
                lev, mask, levels = [], [], {}
                for gp in f["inputs"]:
                    if gp in s.input_index:
                        lv = L.level_of(teacher, e, pid, gp)
                        lv = float(math.ceil(lv - L.CEIL_TOL)) if lv > L.CEIL_TOL else 0.0
                        lev.append(lv / mr)
                        mask.append(1.0)
                        levels[str(int(gp))] = lv
                    else:
                        lev.append(0.0)
                        mask.append(0.0)
                tog = (t_act[g_n:g_n + 3] > 0).astype(np.float32)
                prod_recs.append((rn.index_arrays(f, rn.PRODUCER_EDGES),
                                  {"toggles": tog, "level": np.asarray(lev, np.float32),
                                   "mask": np.asarray(mask, np.float32), "pid": pid, "cycle": c}))
                labels.append({"cycle": c, "seq": seq, "agent": pid, "role": "producer", "acted_by": "student",
                               "driver_action": json.dumps({"toggles": [bool(x > 0) for x in act[g_n:g_n + 3]],
                                                            "asks": json.loads(intent[-1]["intent"])["wanted"]},
                                                           sort_keys=True),
                               "label_action": json.dumps({"toggles": [bool(x) for x in tog], "level": levels},
                                                          sort_keys=True)})
            return act

        def o(e: Any, agent: str) -> Any:
            if int(e.system.cycle_counter) in lab:
                t_act = teacher.ordering(e, agent)
                slots, f = st.orderer_features(e, agent)
                if f is not None:
                    ys = ri._split_labels(e, slots, f, t_act)
                    if any(len(y) > 1 for y in ys):
                        orde_recs.append((rn.orderer_arrays(f), ys))
            return order(e, agent)

        probe, capacity = tr.Probe(), gr.CapacityProbe()
        capacity.attach(env)
        t0 = time.perf_counter()
        run_episode(env, probe.producing(p), probe.ordering(o), seed=int(job["episode"]), action_seed=None,
                    fund_policy=default_fund_policy, accept_policy=accept)
        stats = env.episode_stats
        u = stats["consumer_fulfilled_units"]
        arm = "roundB:s3"
        row = tr._row(job | {"arm": arm}, stats, float(sum(u.values()) if isinstance(u, dict) else u),
                      time.perf_counter() - t0, probe, capacity)
    dg.save_records(_rec_path(Path(out), job), {"producer": prod_recs, "orderer": orde_recs})
    eid = erec.episode_id(DATASET, job["job_id"])
    work = Path(out) / "event_work" / str(eid)
    rr.write_job(work, eid, rr.job_tables(envs[-1], dataset=DATASET, job_key=job["job_id"], arm=arm,
                                          world=job["world"], world_seed=int(job["entry"]["world_seed"]),
                                          seed=int(job["episode"]), horizon=int(job["horizon"]),
                                          seconds=float(row.get("seconds") or 0.0)),
                 {"label_decision": labels, "decision_intent": intent})
    solves = [{"cycle": int(x["cycle"]), "seconds": round(float(x["seconds"]), 3)} for x in teacher.solves]
    return dict(row) | {"job_id": job["job_id"], "driver": "s3", "labelled_cycles": len(lab),
                        "offset": D.offset(job["job_id"], SPACING),
                        "records": {"producer": len(prod_recs), "orderer": len(orde_recs)},
                        "labeller": {"solves": len(solves), "solve_s": round(sum(solve_wall.values()), 3)},
                        "solves": solves, "es_episode_id": str(eid), "es_work": str(work)}


# --- plays ---


def play(args: tuple[dict, str, str, str]) -> dict[str, Any]:
    """A student play with `acc:exp`, recorded with its intent (amendment 1's labelled play, labels off)."""
    job, models, out, group = args
    with A2.own_state_heads():
        A.DATASET = DATASET
        row = A.play_labelled((job, models, DECODE, out, group, False))
    return row | {"group": group, "models": Path(models).stem}


def pool_append(fn: Any, items: Sequence[Any], workers: int, path: Path, on_row: Any) -> None:
    """`rb_dagger._pool` with each row appended (and handed to `on_row`) as its job ends (ruling 74); when a job raises,
    the jobs not yet started are cancelled, the running ones finish and are appended, then the error is raised."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    if not items:
        return
    if workers <= 1:
        for x in items:
            r = fn(x)
            dg._append(path, [r])
            on_row(r)
        return
    from concurrent.futures import CancelledError

    errors: list[BaseException] = []
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        futs = [ex.submit(fn, x) for x in items]
        for fut in as_completed(futs):
            try:
                r = fut.result()
            except CancelledError:
                continue
            except Exception as exc:  # noqa: BLE001 - re-raised below once the running jobs are kept
                errors.append(exc)
                for f in futs:  # the jobs not yet started are dropped; the running ones finish and are kept
                    f.cancel()
                continue
            dg._append(path, [r])
            on_row(r)
    if errors:
        raise errors[0]


# --- readings ---


def gate_reading(new: Mapping[str, Mapping[str, Any]], s3: Mapping[str, Mapping[str, Any]], n: int = 4
                 ) -> dict[str, Any]:
    """`s4`'s units over the gate world-episodes against `s3`'s recorded (their demand digests equal)."""
    keys = sorted(set(new) & set(s3))
    a, b = sum(float(new[k]["units"]) for k in keys), sum(float(s3[k]["units"]) for k in keys)
    digests = [k for k in keys if new[k].get("demand_digest") != s3[k].get("demand_digest")]
    return {"new_units": a, "s3_units": b, "world_episodes": len(keys), "digest_differs": digests,
            "continue": len(keys) == n and a > b and not digests,
            "per_world_episode": {k: {"new": new[k]["units"], "s3": s3[k]["units"], "new_dead": bool(new[k]["dead"])}
                                  for k in keys}}


def s3_rows(name: str) -> dict[str, Mapping[str, Any]]:
    return {L._key(r): r for r in dg._read(REPO / S3_ROWS[name]) if r.get("models", "s3") == "s3"}


def full_share(rows: Mapping[str, Mapping[str, Any]]) -> dict[str, float | None]:
    from ..eval import rb_teacher_read as tr

    return {k: tr._full_share(r) for k, r in sorted(rows.items())}


# --- size ---


def prices() -> dict[str, dict[str, float]]:
    """Per family x regime, round A's (EXP-0172) largest seconds per solve and largest play without its solves, among
    the rollouts of `PRICE_DRIVER`."""
    out: dict[str, dict[str, float]] = {}
    for r in dg._read(REPO / ROUND_A_ROWS):
        if r.get("kind") != "rollout" or r["driver"] != PRICE_DRIVER:
            continue
        w = r["world"]
        c = f"{'ws_wide' if 'ws_wide' in w else 'ws_loaded'}|{'shocked' if 'shocked' in w else 'calm'}"
        lab = r["labeller"]
        p = out.setdefault(c, {"solve_s": 0.0, "play_s": 0.0})
        p["solve_s"] = max(p["solve_s"], lab["solve_s"] / max(1, lab["solves"]))
        p["play_s"] = max(p["play_s"], float(r["seconds"]) - lab["solve_s"])
    return out


def size_plan(type_: str = "ccx23") -> dict[str, Any]:
    from ..eval import rb_transfer42_read as T

    w = TYPES[type_]
    f = STOP_FACTOR
    pr = prices()
    n_lab = max(len(labelled_cycles(j["job_id"], L.HORIZON)) for j in round_jobs(D.worlds()["round"]))
    s3p = {k: max(float(r["seconds"]) for r in s3_rows(k).values()) for k in S3_ROWS}
    p42 = f * (max(s3p["gate"], s3p["v42"]) + T.RECORD_42_S)
    plays = [p42] * (4 + 9) + [f * s3p["v12"] + L.RECORD_S] * 28
    a_rec = {"producer": 16842, "orderer": 76768}  # round A's records (EXP-0172)
    tried = []
    for n in ROUND_CUTS:
        es = D.worlds()["round"][:n]
        roll = [f * (pr[D._cls(e)]["play_s"] + len(labelled_cycles(j["job_id"], L.HORIZON)) * pr[D._cls(e)]["solve_s"]
                     + T.RECORD_42_S) for e, j in zip(es, round_jobs(es))]
        n_files = D.N12_FILES + 32 + n
        agg = f * 2 * n_files * LOAD_PASS_S
        b_rec = {"producer": 42 * n_lab * n, "orderer": D.ORDERER_RECORDS_42 * n_lab * n}
        share = {k: min(1.0, (a_rec[k] + b_rec[k]) / dg.SAMPLE[k]) for k in a_rec}
        share_a = {k: min(1.0, a_rec[k] / dg.SAMPLE[k]) for k in a_rec}
        factor = max(1 + share[k] * (D.ROW_RATIO[k] - 1) for k in share) / \
            max(1 + share_a[k] * (D.ROW_RATIO[k] - 1) for k in share_a)
        fit = f * FIT_S_MEASURED * factor
        work = max(sum(roll) / w, max(roll)) + agg + fit + max(sum(plays) / w, max(plays))
        est = (work + SETUP_S) * w / 3600
        guard = f * est
        tried.append({"round_worlds": n, "estimate_vcpu_h": round(est, 3), "guard_vcpu_h": round(guard, 3),
                      "work_s": round(work), "stop_s": int(f * work), "fit_s": round(fit)})
        if guard <= ALLOWANCE:
            break
    ok = guard <= ALLOWANCE
    return {"run": ok, "round_worlds": n if ok else None, "tried": tried, "type": type_, "workers": w,
            "labelled_cycles": n_lab, "prices": pr, "price_driver": PRICE_DRIVER, "s3_play_s": s3p,
            "estimate_vcpu_h": round(est, 3), "guard_vcpu_h": round(guard, 3), "stop_s": int(f * work),
            "allowance": ALLOWANCE}


# --- run ---


def run(out: Path, records_r0: Path, records_r12: Path, records_a: Path, sizes: Mapping[str, Any], workers: int,
        source_commit: str, dry: bool, horizon: int = L.HORIZON, filt: Mapping[str, int | None] | None = None) -> int:
    import gc

    from ..eval import rb_transfer42_read as T
    from ..eval.events import rb_record as rr

    filt = dict(filt or {})
    out.mkdir(parents=True, exist_ok=True)
    stamps = {"start": time.time()}
    segs = rr.Segments(out / "events", DATASET)
    doc: dict[str, Any] = {"format": FORMAT, "dry_run": dry, "source_commit": source_commit, "sizes": dict(sizes),
                           "prereg_sha256": PREREG_SHA256}

    def write(d: Mapping[str, Any]) -> None:
        from ..eval.events import store

        sweep()
        man = segs.finish(source_commit)
        con = store.connect()
        ver = store.verify(con, out / "events" / "dataset", man)
        store.attach_views(con, str(out / "events" / "dataset"))
        have = {int(x[0]) for x in con.execute("SELECT episode_id FROM episodes").fetchall()}
        ver = list(ver or []) + [f"row {r.get('job_id') or r.get('play_key')}: episode not in the dataset"
                                 for f in row_files for r in dg._read(out / f) if int(r["es_episode_id"]) not in have]
        d = dict(d) | {"events": {"manifest_sha256": store.manifest_sha256(man), "verify": ver or "MATCH"}}
        if ver:
            d |= {"status": "invalid", "invalid": list(d.get("invalid") or []) + [f"dataset: {x}" for x in ver]}
        (out / "reading.json").write_text(json.dumps(d | {"seconds": {k: round(v - stamps["start"], 1)
                                                                       for k, v in stamps.items()}},
                                                     indent=1, sort_keys=True, default=str) + "\n")

    def close(r: Mapping[str, Any]) -> None:
        segs.close([(int(r["es_episode_id"]), Path(r["es_work"]))])

    row_files = ("round_b_rows.jsonl", "gate_rows.jsonl", "v42_rows.jsonl", "v12_rows.jsonl")

    def sweep() -> None:
        """Close every row whose work directory still exists (a stop between a row's append and its close)."""
        pend = [(int(r["es_episode_id"]), Path(r["es_work"])) for f in row_files for r in dg._read(out / f)
                if Path(r.get("es_work", "")).exists()]
        if pend:
            segs.close(pend)

    def pooled(fn: Any, items: Sequence[Any], key_of: Any, path: Path, row_key: str) -> list[dict]:
        done = {r[row_key] for r in dg._read(path)}
        pool_append(fn, [x for x in items if key_of(x) not in done], workers, path, close)
        return dg._read(path)

    sweep()  # a resume first closes what a stop left open
    # round B
    ws = D.worlds()
    n = filt.get("worlds") or int(sizes.get("round_worlds") or 0)
    if n < ROUND_CUTS[-1] and not dry:
        raise ValueError(f"sizes.json gives {n} round-B world-episodes, under {ROUND_CUTS[-1]}")
    rj = round_jobs(ws["round"][:n], horizon)
    rows_b = pooled(record_b, [(j, str(out)) for j in rj], lambda x: x[0]["job_id"], out / "round_b_rows.jsonl",
                    "job_id")
    doc["round_b"] = {"rollouts": len(rows_b), "world_episodes": n, "dense_to": DENSE_TO, "spacing": SPACING,
                      "labeller": {"solves": sum(r["labeller"]["solves"] for r in rows_b),
                                   "solve_s": round(sum(r["labeller"]["solve_s"] for r in rows_b), 1)},
                      "records": {k: sum(r["records"][k] for r in rows_b) for k in ("producer", "orderer")},
                      "deaths": sorted(r["job_id"] for r in rows_b if r["dead"])}
    stamps["round_b"] = time.time()
    # the fit
    f12 = D.files12(records_r0, records_r12)
    fa = sorted(records_a.glob("*.pkl.gz"))
    a_jobs = D.round_jobs(ws["round"][:n] if filt.get("worlds") else ws["round"], SPACING, horizon)
    f42 = [(j["world"], records_a / D._rec_path(Path("."), j).name) for j in a_jobs if
           (records_a / D._rec_path(Path("."), j).name).exists()] + [(j["world"], _rec_path(out, j)) for j in rj]
    if filt.get("worlds"):
        keep = sorted({w for w, _p, _d in f12})[:2]
        f12 = [x for x in f12 if x[0] in keep]
    elif len(fa) != 32:
        raise ValueError(f"round A's records: {len(fa)} files, not 32")
    held = dg.heldout_worlds([{"world": w} for w, _p, _d in f12]) | \
        dg.heldout_worlds([{"world": str(e.id)} for e in ws["round"]])
    mp = out / "models" / "s4.pt"
    fits = out / "fits"
    if not mp.exists():
        fits.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with A2.own_state_heads():
            sp, so = A2.load_level(str(REPO / S3))
            train, hold, counts = D.aggregate([(w, p) for w, p, _d in f12], f42, held)
            fr = L.fit_level(sp, so, train, hold) | {"counts": counts, "warm": S3, "wall_s": round(time.time() - t0, 1),
                                                     "peak_rss_mb": _peak_rss_mb()}
            fr["models_sha256"] = A2.save_level(mp, sp, so)
        (fits / "s4.json").write_text(json.dumps(fr, indent=1, sort_keys=True, default=str) + "\n")
        del train, hold
        gc.collect()
    fr = json.loads((fits / "s4.json").read_text())
    doc["fit"] = fr
    doc["counts_12"] = {k: fr["counts"][k] for k in ("train", "held")}
    bad = D.counts_problems(fr["counts"])
    if not dry and bad:
        write(doc | {"status": "invalid", "invalid": bad})
        return 2
    stamps["fit"] = time.time()
    if fr["diverged"]:
        write(doc | {"status": "stopped", "stop": "s4 diverged"})
        return 3
    # the gate
    gj = [D._job(e, horizon, "gate") for e in ws["gate"]][:filt.get("gate") or 4]
    items = [(j, str(mp), str(out), "gate_s4") for j in gj]
    rows_g = pooled(play, items, lambda x: D.play_key(x[3], x[1], x[0]), out / "gate_rows.jsonl", "play_key")
    g = gate_reading({L._key(r): r for r in rows_g}, s3_rows("gate"), len(gj))
    doc["gate"] = g
    stamps["gate"] = time.time()
    if not g["continue"] and not dry:
        write(doc | {"status": "stopped", "stop": "no_convergence"})
        return 3
    # the V reads
    v42 = [j for j in T.jobs(horizon) if j["stack"] == "s2"][:filt.get("v42") or 9]
    rows_42 = {L._key(r): r for r in pooled(play, [(j, str(mp), str(out), "v42") for j in v42],
                                            lambda x: D.play_key(x[3], x[1], x[0]), out / "v42_rows.jsonl",
                                            "play_key")}
    v12 = L.v12_jobs(filt.get("v12"), horizon)
    rows_12 = {L._key(r): r for r in pooled(play, [(j, str(mp), str(out), "v12") for j in v12],
                                            lambda x: D.play_key(x[3], x[1], x[0]), out / "v12_rows.jsonl",
                                            "play_key")}
    refs = D.v42_refs() | {"s3": s3_rows("v42")}
    s2_12 = {L._key(r): r for r in dg._read(REPO / D.S2_V12)}
    doc |= {"status": "valid", "v42": D.v42_reading(rows_42, refs, len(v42)),
            "v12": D.v12_reading(rows_12, s2_12),
            "v12_against_s3": D.v12_reading(rows_12, s3_rows("v12")),
            "full_orders_42": {"s4": full_share(rows_42), "s3": full_share(s3_rows("v42"))}}
    stamps["end"] = time.time()
    write(doc)
    return 0


def recompute(out: Path) -> int:
    old = json.loads((out / "reading.json").read_text())
    new: dict[str, Any] = {}
    if "gate" in old:
        rows_g = {L._key(r): r for r in dg._read(out / "gate_rows.jsonl")}
        new["gate"] = gate_reading(rows_g, s3_rows("gate"), old["gate"]["world_episodes"] if old.get("dry_run") else 4)
    if "v42" in old:
        rows = {L._key(r): r for r in dg._read(out / "v42_rows.jsonl")}
        new["v42"] = D.v42_reading(rows, D.v42_refs() | {"s3": s3_rows("v42")}, len(rows) if old.get("dry_run") else 9)
    if "v12" in old:
        rows = {L._key(r): r for r in dg._read(out / "v12_rows.jsonl")}
        new["v12"] = D.v12_reading(rows, {L._key(r): r for r in dg._read(REPO / D.S2_V12)})
        new["v12_against_s3"] = D.v12_reading(rows, s3_rows("v12"))
    diff = [k for k in new if json.dumps(new[k], sort_keys=True, default=str) !=
            json.dumps(old.get(k), sort_keys=True, default=str)]
    print("MATCH" if not diff else f"MISMATCH {diff}")
    return 0 if not diff else 2


# --- pre-registration ---


def document() -> dict[str, Any]:
    src = Path(__file__).read_text().splitlines()
    body = "\n".join(x for x in src if not x.startswith("PREREG_SHA256 = "))
    ws = D.worlds()
    return json.loads(json.dumps({
        "format": "rb-prereg-dagger-42b-v1", "driver": DRIVER, "ruling": "rebuild ruling 74 (d1804953; the director)",
        "method": __doc__, "round_worlds": [str(e.id) for e in ws["round"]],
        "gate_worlds": [str(e.id) for e in ws["gate"]], "dense_to": DENSE_TO, "spacing": SPACING,
        "round_cuts": list(ROUND_CUTS), "decode": DECODE, "s3_gate_sum": S3_GATE_SUM, "price_driver": PRICE_DRIVER,
        "fit_s_measured": FIT_S_MEASURED, "load_pass_s": LOAD_PASS_S, "allowance_vcpu_h": ALLOWANCE,
        "setup_s": SETUP_S, "stop_factor": STOP_FACTOR, "dataset": DATASET, "sample": dict(dg.SAMPLE),
        "line_42": D.LINE_42, "min_42": D.MIN_42,
        "inputs": {p: _sha(REPO / p) for p in (S3, S3_FIT, ROUND_A_ROWS, *S3_ROWS.values(), D.S2_V12,
                                                 D.EXP0170_ROWS)},
        "records": {"round_a": dict(D.RESUME_RECORDS), "round0_digest": A.pinned_records_digest(),
                    "rounds12_digest": D.R12_DIGEST, "s2_fit_counts": D.s2_fit_counts()},
        "pins": {"dagger42_v2": D.PREREG_SHA256, "amend2": A2.PREREG_SHA256, "amend1": A.PREREG_SHA256,
                 "v1": L.PREREG_SHA256},
        "x86": True, "source_sha256": hashlib.sha256(body.encode()).hexdigest()}))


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
    ap.add_argument("--mode", choices=("size", "run", "recompute", "freeze"), required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--records-r0", help="EXP-0169's round-0 records (outside git)")
    ap.add_argument("--records-r12", default=D.RECORDS_R12, help="EXP-0169 amendment 2's records dir (r1, r2)")
    ap.add_argument("--records-a", default=RECORDS_A, help="EXP-0172's round-A records (outside git)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--type", default="ccx23", choices=tuple(TYPES))
    ap.add_argument("--source-commit", default="0" * 40)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=L.HORIZON)
    ap.add_argument("--worlds", type=int, help="dry run: the first n round-B world-episodes (and 2 worlds at 12)")
    ap.add_argument("--gate", type=int, help="dry run: the first n gate world-episodes")
    ap.add_argument("--v42", type=int, help="dry run: the first n V-42 world-episodes")
    ap.add_argument("--v12", type=int, help="dry run: the first n V-12 world-episodes")
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    if not a.out_dir:
        print("[dagger42b] refused: --out-dir is required", file=sys.stderr)
        return 2
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stale = out / f"{a.mode}.exit"
    if stale.exists():
        stale.unlink()

    def exit_(code: int, err: str = "") -> int:
        tmp = out / f"{a.mode}.exit.tmp"
        tmp.write_text(json.dumps({"format": FORMAT + "-exit", "exit_code": code, "error": err, "host": platform.node(),
                                   "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        tmp.replace(out / f"{a.mode}.exit")
        return code

    filt = {"worlds": a.worlds, "gate": a.gate, "v42": a.v42, "v12": a.v12}
    try:
        if a.mode == "recompute":
            return exit_(recompute(out))
        if not a.dry_run:
            problems = prereg_problems() + D.prereg_problems() + A2.prereg_problems() + A.prereg_problems() + \
                L.prereg_problems() + L.copied_problems()
            if any(v is not None for v in filt.values()) or a.horizon != L.HORIZON:
                problems.append("a filter needs --dry-run")
            if sum(float(r["units"]) for r in s3_rows("gate").values()) != S3_GATE_SUM or len(s3_rows("gate")) != 4:
                problems.append("s3's pinned gate rows do not sum to S3_GATE_SUM")
            if a.mode == "run" and len(a.source_commit) != 40:
                problems.append("a real run needs a 40-hex --source-commit")
            if platform.machine() not in ("x86_64", "AMD64"):
                problems.append(f"a real run needs an x86 host, got {platform.machine()}")
            if problems:
                raise ValueError("; ".join(problems))
        if a.mode == "size":
            plan = size_plan(a.type) | {"prereg_sha256": PREREG_SHA256, "dry_run": a.dry_run}
            (out / "sizes.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
            print(json.dumps(plan))
            return exit_(0 if plan["run"] else 3)
        sizes = json.loads((out / "sizes.json").read_text()) if (out / "sizes.json").exists() else {}
        if not a.dry_run:
            if sizes.get("prereg_sha256") != PREREG_SHA256 or sizes.get("dry_run"):
                raise ValueError("no real sizes.json under the pinned pre-registration")
            if not sizes.get("run"):
                return exit_(3, "sizes.json says run: false")
        if not a.records_r0:
            raise ValueError("--records-r0 is required")
        r0, r12, ra = Path(a.records_r0), Path(a.records_r12), Path(a.records_a)
        if not a.dry_run:
            f12 = D.files12(r0, r12)
            d0 = A.records_digest([x for x in f12 if x[2] in ("base", "teacher")])
            d12 = A.records_digest([x for x in f12 if x[2] in ("r1", "r2")])
            da = A.records_digest([(None, p, None) for p in sorted(ra.glob("*.pkl.gz"))])
            if d0 != A.pinned_records_digest() or d12 != D.R12_DIGEST or da != D.RESUME_RECORDS["digest"]:
                raise ValueError(f"the kept records differ from their pinned digests ({d0[:12]}, {d12[:12]}, "
                                 f"{da[:12]})")
        return exit_(run(out, r0, r12, ra, sizes, a.workers, a.source_commit, a.dry_run, a.horizon, filt))
    except ValueError as exc:
        print(f"[dagger42b] refused: {exc}", file=sys.stderr)
        return exit_(2, str(exc))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        exit_(1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
