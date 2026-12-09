"""EXP-0172: DAgger at 42 producers (rebuild ruling 72, option (a) as appended): round A on 42-producer training worlds
with sparse labels, its fit, a convergence gate, and the reads on V at 42 and at 12. Labeller, level head, decode and
students as EXP-0169's (amendment 2's own-state heads, `acc:exp`); warm from `s2`; the 12-producer records stay in the
fit.

**Worlds** (`worlds()`): T's 42-producer `ws_loaded` and `ws_wide` worlds (24 in `rb_imitation.train_list()`, disjoint
from V, the gate registries v1-v3 and every reserved seed: `rb_worlds.train_list` refuses a reserved seed), episode 0,
accept slots 1,024 / 128 / 96 (ruling 47). Calm and shocked sorted by id apart: **held out for the gate** the calm at
positions 0, 5, 10 and the first shocked (3 + 1); **round A** the next 11 calm and the next 5 shocked; the remaining 2
calm and 2 shocked unused. Round A's list is the 11 calm then the 5 shocked, each by id (the cut order below).

**Sparse labels** (ruling 72): a rollout is labelled on the cycles c with c mod `spacing` = the episode's offset (sha256
of the job key mod `spacing`): every producer and orderer decision of such a cycle from one solve. On every unlabelled
cycle the labeller records the cycle's consumer orders without solving (`_record`, read at the cycle's first producer
turn as a solve would: the demand history its trailing-mean forecast reads, exact). Its trailing utilisation (stage B's
terminal value) is the mean of the plan's own utilisation over the solved cycles among the last 14, so it rests on about
2 solves at spacing 8 instead of 14: an approximation, measured first.

**The approximation check (a measurement, not a branch; ruling 72 as settled at eb5b99e4):** on round A's first world
(`ws_loaded` calm) `s2` drives one more rollout, a job of round A's pool beside the rollouts; a dense labeller solves
every cycle and a sparse one only the labelled cycles at spacing 8, on the same states. Reported with the reading: each
toggle's share of labelled producer decisions on which the two agree, and the share of input rows whose integer levels
are within one unit, with the level totals and the toggles per labelled cycle. Read (ruling 73): agreement row by row
is not the measure at 42 (about 12 like producers a product; the program's choice between them is arbitrary, DIAGNOSTICS
67); the totals and the first labelled cycles' toggles are. A round B labels every eighth cycle with every cycle solved
up to cycle 16 (`ROUND_B`).

**Round A** (beta 0, two drivers on each world-episode): `s2` as it is, and `s2` with its expansion bit set by "the
producer's own wanted asks were cut by its headroom in the previous cycle" (`reactive`, EXP-0171's arm; a driver of
states only, it enters no student). Records (the labelled decisions), `label_decision` and `decision_intent` recorded.

**The fit:** the copies' two triggers run again on `s2` (`rb_dagger_level_amend.rechoose_copies`, the widened net built
with the own-state head: scale on every non-held record file of the fit, clip on round A's records, all student-acted at
beta 0; new columns at zero weight, `s2`'s copies kept), its start reported against `s2` on held-out records; then the
fit warm from it on rounds 0-2 at 12 (EXP-0169's kept records, their counts checked against `s2`'s fit) plus round A.
Held out: `s2`'s held 12-producer worlds and every 10th round-A world by id (`rb_dagger.heldout_worlds` on each size
apart). **Round A's training records are kept whole; the 12-producer records are thinned to `rb_dagger.SAMPLE` less
round A's** (the sample's size unchanged), so the 42-producer decisions are not thinned away by the larger 12-producer
set.

**The gate (convergence):** the new student's units summed over the 4 held-out world-episodes exceed `s2`'s there (both
played here), else stop (exit 3) and to the director.

**The reading:** on V at 42 (EXP-0170's nine world-episodes) **`holds_at_42`** when no candidate play dies and the new
student reaches at least 0.95 of R on at least 7 of the 9, else `not_yet_at_42`; on V at 12 (28 world-episodes) **no
regression** when the new student is not `short` against `s2` (amendment 2's recorded rows) by the 3 SE floor in either
cell. Reported: per world-episode and paired against R, the labeller, the base stack (EXP-0170) and `s2`, the guards,
expansions. **Round B is sized apart**, from round A's measured labeller seconds, and ordered only if the gate passes
and the student does not yet hold at 42.

**Size (DIAGNOSTICS 61, measured prices):** the timing step measures, per world family and regime, one labelled cycle's
solve on a student-driven state (`s2` played to cycle `TIMING_CYCLE`, the history recorded every cycle). Each rollout =
the student's play at 42 (EXP-0170's `s2` seconds, the family's largest) + its labelled cycles x its class's solve + the
recording at 42; the check = that play + 100 dense and the sparse solves at `ws_loaded` calm's price; the copies' and
aggregate's record loads; one fit, scaled by the rows per record of round A's share of the sample (42-producer records
hold 2.2 x the producer and 3.1 x the orderer rows of 12's, `ROW_RATIO`, measured on a dry run's records; their memory
about 0.5 GB more than the 12-producer records they replace); the gate's 8 plays, V at 42 (9) and at 12 (28); each class
x 1.5; the timing step's measured wall counted as spent; guard = 1.5 x estimate inside `ALLOWANCE` (12.5). **The cut
order** (pre-registered): when the guard passes 12.5 round A drops world-episodes from the end of its list, to 14 and
then 12; under 12 the size says `run: false` (exit 3) and the step goes to the director.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import math
import platform
import sys
import time
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from . import rb_dagger as dg
from . import rb_dagger_level as L
from . import rb_dagger_level_amend as A
from . import rb_dagger_level_amend2 as A2

DRIVER = "tokenomics.train.rb_dagger_42"
FORMAT = "rb-dagger-42-v1"
DATASET = "EXP-0172-dagger42"
REPO = L.REPO
DECODE = "acc:exp"
SLOTS_42 = [1024, 128, 96]  # ruling 47
SPACING = 8
ROUND_CUTS = (16, 14, 12)  # round A world-episodes, cut from the end of its list
CHECK = {"toggle_agree": 0.95, "level_within": 1, "level_share": 0.95}
LINE_42 = 0.95
MIN_42 = 7
DRIVERS = ("s2", "reactive")
TIMING_CYCLE = 40
S2 = "experiments/EXP-0169-rb-dagger-level/artifacts/amend2/read/models/s2.pt"
S2_FIT = "experiments/EXP-0169-rb-dagger-level/artifacts/amend2/read/fits/s2.json"
S2_V12 = "experiments/EXP-0169-rb-dagger-level/artifacts/amend2/read/plays/v12_s2.jsonl"
EXP0170_ROWS = "experiments/EXP-0170-rb-transfer42/artifacts/run/read/rows.jsonl"
RECORDS_R12 = "/srv/research/dagger-records/EXP-0169/amend2/read/records"  # rounds 1 and 2 (outside git)
ROW_RATIO = {"producer": 66.0 / 30.0, "orderer": 58.5 / 18.6}  # rows per record, 42 over 12 (measured, dry run)
ORDERER_RECORDS_42 = 210  # orderer records per labelled cycle at 42 (measured on ws_loaded calm-002; 12: 15 / cycle)
N12_FILES = 332  # round 0 (166 files), rounds 1 and 2 (83 each)
R12_DIGEST = "25cace43262a8d91eba92eecd36074ad22dd9d13826943567a02875db0052d71"  # their 166 files in job order
ALLOWANCE = 12.5  # rebuild ruling 72 as settled at eb5b99e4: stage 3 (room 12.778)
SETUP_S = 214
STOP_FACTOR = 1.5
TYPES = {"ccx23": 4, "ccx33": 8}
PREREG = Path(__file__).resolve().parent / "registry" / "rb_prereg_dagger_42_v2.json"
PREREG_SHA256 = "0126de3ebdd84ee5a057a33f4b894925cf2645bd898968a16fbde9b9c826e114"
# v2 (the superviser's go, 2026-12-09): v1's run (ea7763ed, run commit 4489c59f) refused after its fit on a bug in the
# 12-producer counts check (`counts_problems`: round A subtracted twice); v2 fixes it and resumes on v1's kept files,
# each checked by hash: round A's rows and records, the check, the fit (s3.pt), the copies, v1's timing and size.
V1 = {"name": "rb_prereg_dagger_42_v1", "sha256": "ea7763ed027974d44294b1eb940509c7e16d9efcb85cea275b3c995308beacf4"}
RESUME_PINS = {
    "timing.json": "d22e0cd58175ea15f8598b24d263d33573441b7198692fec35caa0da082d53e5",
    "sizes.json": "37cc5d92b6ad8deff0775b5a291dc8e3033a6b34d1d69ee50b2068cd8d2e62b1",
    "round_a_rows.jsonl": "c8e81dcf4768e6d95cb46cfeb08c97adf85c18c71f2edc695e7e96451361c5b2",
    "check_rows.jsonl": "9e1cb272bc6dc499237d71fde7f046e0ca72e2dae0f7e5b191dc9cde76179a80",
    "models/s3.pt": "4b8de211d613d5a42ae0237d77d5a6a050bd9348c7dc19f543172673c40e15b4",
    "models/s2_widened.pt": "6ed8735c255cd431e2a97ff4d0896beb0e26c213def86911d7b58a41d17f2a7e",
    "fits/s3.json": "a3a7d618cdbc4f6e6588aee1cc29b356846516395fbfe75b193a052235a16516",
    "fits/copies.json": "bf2e860f40ff491eabfddf33fcf68eafb542bf0a94ce7f8708a76cc421286a27",
    "fits/start_check.json": "1203ba58ddc018d9ae06194861d6cb843bee195bebc4611f1daaa62293a5e02b",
}
RESUME_RECORDS = {"files": 32,  # records/rA
                  "digest": "f2a7b31a078bc22e9dcd06923806f2d9a7dcbc042fdb8a2de246ab0835f7e4a2"}
RESUME_ALLOWANCE = 4.245  # stage 3's room after v1's worker life (8.533)
ROUND_B = {"spacing": SPACING, "dense_to_cycle": 16}  # ruling 73: every cycle solved up to cycle 16, then every 8th


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# --- worlds and jobs ---


def worlds() -> dict[str, list[Any]]:
    """{"gate": 4, "round": 16, "unused": 4} T entries at 42 (module docstring)."""
    return {k: list(v) for k, v in _worlds().items()}


@functools.lru_cache(maxsize=1)
def _worlds() -> dict[str, tuple[Any, ...]]:
    from . import rb_imitation as ri

    es = [e for e in ri.train_list() if "-42-" in str(e.id) and e.family in ("ws_loaded", "ws_wide")]
    calm = sorted([e for e in es if "shocked" not in str(e.id)], key=lambda e: str(e.id))
    shocked = sorted([e for e in es if "shocked" in str(e.id)], key=lambda e: str(e.id))
    gate_calm = [calm[i] for i in (0, 5, 10)]
    rest_calm = [e for i, e in enumerate(calm) if i not in (0, 5, 10)]
    return {"gate": tuple(gate_calm + shocked[:1]), "round": tuple(interleave(rest_calm[:11] + shocked[1:6])),
            "unused": tuple(rest_calm[11:] + shocked[6:])}


CLASSES = ("ws_loaded|calm", "ws_wide|calm", "ws_loaded|shocked", "ws_wide|shocked")


def interleave(es: Sequence[Any]) -> list[Any]:
    """Round A's list in its cut order: each family x regime class's members (by id) at their fractional positions
    (i + 0.5) / n, the larger class later on a tie; a cut from the end then keeps the classes in proportion."""
    by: dict[str, list[Any]] = {}
    for e in sorted(es, key=lambda x: str(x.id)):
        by.setdefault(_cls(e), []).append(e)
    keyed = [((i + 0.5) / len(v), len(v), CLASSES.index(c), e) for c, v in by.items() for i, e in enumerate(v)]
    return [x[-1] for x in sorted(keyed, key=lambda x: x[:3])]


def _job(e: Any, horizon: int, kind: str) -> dict[str, Any]:
    from ..eval import rb_teacher_grid as gr
    from ..eval import rb_teacher_read as tr

    j = gr._job(e, horizon, kind, tr.combination(), gr.HEADROOM)
    return j | {"slots": list(SLOTS_42), "size": 42, "part": "T", "family": e.family, "kind": kind,
                "regime": "shocked" if "shocked" in str(e.id) else "calm"}


def round_jobs(entries: Sequence[Any], spacing: int, horizon: int = L.HORIZON) -> list[dict]:
    out = []
    for e in entries:
        j = _job(e, horizon, "round_a")
        for d in DRIVERS:
            out.append(j | {"driver": d, "spacing": spacing, "round": "A", "beta": 0.0,
                            "job_id": f"roundA:{d}|{e.id}|{j['episode']}"})
    return out


def offset(job_key: str, spacing: int) -> int:
    return int(hashlib.sha256(f"rb-dagger42-label|{job_key}".encode()).hexdigest(), 16) % spacing


def labelled_cycles(job_key: str, spacing: int, horizon: int) -> list[int]:
    o = offset(job_key, spacing)
    return [c for c in range(1, horizon + 1) if c % spacing == o]  # the cycle counter runs 1 .. horizon


def _rec_path(out: Path, job: Mapping[str, Any]) -> Path:
    safe = job["job_id"].replace("|", "_").replace(":", "_")
    return Path(out) / "records" / "rA" / f"{safe}.pkl.gz"


def files12(records_r0: Path, records_r12: Path) -> list[tuple[str, Path, str]]:
    """EXP-0169's kept 12-producer record files in `s2`'s fit order: round 0 (`rb_dagger_level_amend.record_files`),
    then amendment 2's rounds 1 and 2 (`rb_dagger_level.train_jobs` at their betas)."""
    from ..eval import rb_teacher_read as tr

    out = list(A.record_files(records_r0))
    for r in (1, 2):
        for j in L.train_jobs(r, dg.BETAS[r], None, tr.combination()):
            out.append((j["world"], records_r12 / f"r{r}" / L._rec_path(Path("."), j).name, f"r{r}"))
    return out


def s2_fit_counts() -> dict[str, Any]:
    c = json.loads((REPO / S2_FIT).read_text())["counts"]
    return {"train": c["train"], "held": c["held"]}


# --- the sparse rollout ---


def record_sparse(args: tuple[dict, str]) -> dict[str, Any]:
    """One round-A rollout at beta 0 (the driver acts), labelled on its labelled cycles only (module docstring); records
    saved, tables written with `label_decision` and `decision_intent`."""
    import torch

    from ..env.decode import decode_producing
    from ..env.producer_turns import default_fund_policy
    from ..env.spaces import ACTION_LOGIT_BOUND as B
    from ..eval import rb_teacher_grid as gr
    from ..eval import rb_teacher_read as tr
    from ..eval.events import rb_record as rr
    from ..eval.events import record as erec
    from ..eval.runner import run_episode
    from . import rb_imitation as ri
    from . import rb_level_probe as P
    from . import rb_nets as rn
    from . import rb_student as st

    job, out = args
    torch.set_num_threads(1)
    spacing = int(job["spacing"])
    lab = set(labelled_cycles(job["job_id"], spacing, int(job["horizon"])))
    envs: list[Any] = []
    intent: list[dict[str, Any]] = []
    prod_recs: list[Any] = []
    orde_recs: list[Any] = []
    labels: list[dict[str, Any]] = []
    solve_s = [0.0]
    counts = {"reactive_on": 0, "student_on": 0, "decisions": 0}
    with A2.own_state_heads(), L._Patched(), rr.recorded(envs):
        A.DATASET = DATASET
        env = L.env_for(job)
        teacher = L.make_labeller(job["combo"])
        sp, so = A2.load_level(str(REPO / S2))
        prod, order, accept = A.decode_policies(A.ToggleDecode(DECODE), intent)(sp, so)
        cut: dict[str, bool] = {}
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
                solve_s[0] += time.perf_counter() - t0
            act = np.asarray(prod(e, agent), dtype=np.float32).copy()
            g_n = e.spec_.num_inputs
            counts["student_on"] += int(act[g_n + 2] > 0)
            if job["driver"] == "reactive":
                act[g_n + 2] = B if cut.get(pid, False) else -B
            counts["reactive_on"] += int(act[g_n + 2] > 0)
            counts["decisions"] += 1
            view = e.system.producing_agents[pid].view()
            wide = decode_producing(e.spec_, np.asarray(act), P._wide(view))
            cut[pid] = sum(wide.replenishments.values()) > max(0, int(view.headroom))
            seq = counts["decisions"] - 1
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
        arm = f"roundA:{job['driver']}"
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
    return dict(row) | {"job_id": job["job_id"], "driver": job["driver"], "spacing": spacing,
                        "offset": offset(job["job_id"], spacing), "labelled_cycles": len(lab),
                        "records": {"producer": len(prod_recs), "orderer": len(orde_recs)},
                        "labeller": {"solves": len(teacher.solves), "solve_s": round(solve_s[0], 3)},
                        "expansion_bits": counts, "es_episode_id": str(eid), "es_work": str(work)}


# --- the timing step: the approximation check and one solve per family ---


def check_job(job: dict, out: str) -> dict[str, Any]:
    """`s2` drives one rollout (recorded); a dense labeller (every cycle) and a sparse one (spacing `SPACING`, the
    history recorded on the other cycles) label the same states; at the labelled cycles their toggles and integer
    levels are compared, one row per producer decision in `check_rows.jsonl`."""
    import torch

    from ..env.producer_turns import default_fund_policy
    from ..eval.events import rb_record as rr
    from ..eval.events import record as erec
    from ..eval.runner import run_episode

    torch.set_num_threads(1)
    lab = set(labelled_cycles(job["job_id"], SPACING, int(job["horizon"])))
    rows: list[dict[str, Any]] = []
    envs: list[Any] = []
    intent: list[dict[str, Any]] = []
    dense_s = [0.0]
    with A2.own_state_heads(), L._Patched(), rr.recorded(envs):
        env = L.env_for(job)
        dense, sparse = L.make_labeller(job["combo"]), L.make_labeller(job["combo"])
        sp, so = A2.load_level(str(REPO / S2))
        prod, order, accept = A.decode_policies(A.ToggleDecode(DECODE), intent)(sp, so)
        first: list[int | None] = [None]
        seq = [0]

        def lv(t: Any, e: Any, pid: str, gp: Any) -> int:
            x = L.level_of(t, e, pid, gp)
            return int(math.ceil(x - L.CEIL_TOL)) if x > L.CEIL_TOL else 0

        def p(e: Any, agent: str) -> Any:
            pid = e._role[agent][1]
            c = int(e.system.cycle_counter)
            if first[0] != c:
                first[0] = c
                if c not in lab:
                    sparse._record(e.system)
            t0 = time.perf_counter()
            d_act = np.asarray(dense.producing(e, agent))
            dense_s[0] += time.perf_counter() - t0
            if c in lab:
                s_act = np.asarray(sparse.producing(e, agent))
                g_n = e.spec_.num_inputs
                ins = list(e.spec_.producer_inputs[pid])
                rows.append({"cycle": c, "agent": pid,
                             "dense": {"toggles": [bool(x > 0) for x in d_act[g_n:g_n + 3]],
                                       "level": [lv(dense, e, pid, gp) for gp in ins]},
                             "sparse": {"toggles": [bool(x > 0) for x in s_act[g_n:g_n + 3]],
                                        "level": [lv(sparse, e, pid, gp) for gp in ins]}})
            a_ = prod(e, agent)
            intent[-1]["seq"] = seq[0]
            seq[0] += 1
            return a_

        t0 = time.perf_counter()
        run_episode(env, p, order, seed=int(job["episode"]), action_seed=None, fund_policy=default_fund_policy,
                    accept_policy=accept)
        secs = time.perf_counter() - t0
    eid = erec.episode_id(DATASET, job["job_id"])
    work = Path(out) / "event_work" / str(eid)
    rr.write_job(work, eid, rr.job_tables(envs[-1], dataset=DATASET, job_key=job["job_id"], arm="check:s2",
                                          world=job["world"], world_seed=int(job["entry"]["world_seed"]),
                                          seed=int(job["episode"]), horizon=int(job["horizon"]), seconds=secs),
                 {"decision_intent": intent})
    (Path(out) / "check_rows.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    return check_summary(rows) | {"world": job["world"], "job_id": job["job_id"],
                                  "offset": offset(job["job_id"], SPACING), "dense_solves": len(dense.solves),
                                  "sparse_solves": len(sparse.solves), "dense_solve_s": round(dense_s[0], 1),
                                  "dense_solve_mean_s": round(dense_s[0] / max(1, len(dense.solves)), 3),
                                  "seconds": round(secs, 1), "es_episode_id": str(eid), "es_work": str(work)}


def check_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per toggle the share of labelled producer decisions where the two labellers agree; the share of input rows whose
    integer levels are within `CHECK["level_within"]`; `at_line` when all four reach 0.95; the level totals (sparse
    over dense), the levels' correlation and each labelled cycle's toggles on (dense / sparse): what ruling 73 reads."""
    n = len(rows)
    agree = [sum(r["dense"]["toggles"][i] == r["sparse"]["toggles"][i] for r in rows) / n if n else 0.0
             for i in range(3)]
    pos = [[r for r in rows if r["dense"]["toggles"][i]] for i in range(3)]
    agree_pos = [round(sum(r["sparse"]["toggles"][i] for r in pos[i]) / len(pos[i]), 4) if pos[i] else None
                 for i in range(3)]
    pairs = [(a, b) for r in rows for a, b in zip(r["dense"]["level"], r["sparse"]["level"])]
    within = sum(abs(a - b) <= CHECK["level_within"] for a, b in pairs) / len(pairs) if pairs else 0.0
    keep = bool(n) and all(x >= CHECK["toggle_agree"] for x in agree) and within >= CHECK["level_share"]
    return {"decisions": n, "level_rows": len(pairs), "toggle_agree": [round(x, 4) for x in agree],
            "level_within_share": round(within, 4), "at_line": keep, "round_b": ROUND_B,
            "toggle_agree_dense_on": agree_pos, "dense_on": [len(x) for x in pos],
            "level_total_ratio": round(sum(b for _a, b in pairs) / sum(a for a, _b in pairs), 4)
            if pairs and sum(a for a, _b in pairs) else None,
            "level_corr": round(float(np.corrcoef([a for a, _b in pairs], [b for _a, b in pairs])[0, 1]), 4)
            if len(pairs) > 1 and len({a for a, _b in pairs}) > 1 and len({b for _a, b in pairs}) > 1 else None,
            "toggles_by_cycle": {str(c): {"dense": [sum(r["dense"]["toggles"][i] for r in rows if r["cycle"] == c)
                                                    for i in range(3)],
                                          "sparse": [sum(r["sparse"]["toggles"][i] for r in rows if r["cycle"] == c)
                                                     for i in range(3)]}
                                 for c in sorted({int(r["cycle"]) for r in rows})}}


def timing_job(job: dict) -> dict[str, Any]:
    """`s2` played to `TIMING_CYCLE` (the demand history recorded every cycle), then one labelled cycle's solve timed;
    not recorded (a price, no reading rests on it)."""
    import torch

    from ..env.producer_turns import default_fund_policy
    from ..eval.runner import run_episode

    torch.set_num_threads(1)
    cyc = min(TIMING_CYCLE, int(job["horizon"]) - 1)
    res: dict[str, Any] = {"world": job["world"], "family": job["family"], "class": job["class"], "cycle": cyc}
    with A2.own_state_heads(), L._Patched():
        env = L.env_for(job | {"horizon": cyc + 1})
        teacher = L.make_labeller(job["combo"])
        sp, so = A2.load_level(str(REPO / S2))
        prod, order, accept = A.decode_policies(A.ToggleDecode(DECODE))(sp, so)
        first: list[int | None] = [None]

        def p(e: Any, agent: str) -> Any:
            c = int(e.system.cycle_counter)
            if first[0] != c:
                first[0] = c
                if c == cyc:
                    t0 = time.perf_counter()
                    teacher.producing(e, agent)
                    res["solve_s"] = round(time.perf_counter() - t0, 3)
                else:
                    teacher._record(e.system)
            return prod(e, agent)

        t0 = time.perf_counter()
        run_episode(env, p, order, seed=int(job["episode"]), action_seed=None, fund_policy=default_fund_policy,
                    accept_policy=accept)
        res["seconds"] = round(time.perf_counter() - t0, 3)
    return res


def _cls(e: Any) -> str:
    return f"{e.family}|{'shocked' if 'shocked' in str(e.id) else 'calm'}"


def timing_jobs(horizon: int = L.HORIZON) -> list[dict]:
    """One per world family and regime (the first of round A's): `ws_wide` shocked solves slowest (EXP-0166)."""
    pick: dict[str, Any] = {}
    for e in worlds()["round"]:
        pick.setdefault(_cls(e), e)
    return [_job(e, horizon, "timing") | {"job_id": f"timing|{e.id}", "class": c} for c, e in pick.items()]


def check_job_spec(horizon: int = L.HORIZON) -> dict[str, Any]:
    e = worlds()["round"][0]  # ws_loaded calm: it stays under every cut
    return _job(e, horizon, "check") | {"job_id": f"check|{e.id}"}


def _round_item(args: tuple[str, dict, str]) -> dict[str, Any]:
    """Round A's pool: a rollout, or the approximation check (one more job beside them)."""
    kind, job, out = args
    if kind == "check":
        return check_job(job, out) | {"kind": "check"}
    return record_sparse((job, out)) | {"kind": "rollout"}


# --- plays (gate, V) ---


def play(args: tuple[dict, str, str, str]) -> dict[str, Any]:
    """A student play with `acc:exp`, recorded with its intent (amendment 1's labelled play, labels off)."""
    job, models, out, group = args
    with A2.own_state_heads():
        A.DATASET = DATASET
        row = A.play_labelled((job, models, DECODE, out, group, False))
    return row | {"group": group, "models": Path(models).stem}


def play_key(group: str, models: str, job: Mapping[str, Any]) -> str:
    return f"{group}:{Path(models).stem}:{DECODE}|{L._key(job)}"


# --- the fit ---


def orderer_clip_shares(norm: Any, files: Sequence[tuple[str, Path, str]], names: set[str]
                        ) -> tuple[dict[str, np.ndarray], int]:
    """Per orderer block and column the share of round A's orderer records (`names`: their file names; all student-acted
    at beta 0) beyond the normaliser's clip (`rb_student.ClipCount`'s test), streamed file by file; and their number."""
    import torch

    hit: dict[str, np.ndarray] = {}
    rows: dict[str, int] = {}
    n = 0
    for _w, p, _d in files:
        if Path(p).name not in names:
            continue
        for f, _y in dg.load_records(p)["orderer"]:
            n += 1
            for k in norm.blocks:
                x = f.get(k)
                if not isinstance(x, np.ndarray) or x.ndim != 2 or not x.shape[0]:
                    continue
                z = ((torch.from_numpy(norm.transform(k, x.astype(np.float32))) - getattr(norm, f"c_{k}")) /
                     getattr(norm, f"s_{k}")).numpy()
                hit[k] = hit.get(k, 0) + (np.abs(z) > norm.clip).sum(0)
                rows[k] = rows.get(k, 0) + int(x.shape[0])
    return {k: hit[k] / max(1, rows[k]) for k in hit}, n


def clip_columns(shares: Mapping[str, np.ndarray]) -> dict[str, list[int]]:
    """The clip trigger's columns: beyond the clip on more than `CLIP_LINE` of the records (ruling 68)."""
    cols = {k: [int(c) for c in np.flatnonzero(v > A.CLIP_LINE)] for k, v in shares.items()}
    return {k: v for k, v in cols.items() if v}


def rechoose_copies_42(model: str, files: Sequence[tuple[str, Path, str]], dest: Path,
                       round_a_jobs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """`rb_dagger_level_amend.rechoose_copies` (copied: that function is pinned by amendment 1) for this step: the scale
    trigger on `files`, the clip trigger on round A's producer records **and its orderer records** (ruling 72: the
    orderer's `eligible_producer_count`, global column 8, sits beyond the clip at 42); new columns at zero weight, the
    model's copies kept; the widened producer built with the own-state head (`gates_own` kept). Saves it at `dest`."""
    from . import rb_dagger_offline2 as o2
    from . import rb_imitation as ri
    from . import rb_student as st
    from . import rb_student_v2 as v2

    pm, om = ri.load_models(str(dg.base_models_path()))
    sp1, so1 = st.from_base(pm, om)
    sp, so = A2.load_level(model)
    pshares, n_p = A.clip_shares(sp1.norm, files, round_a_jobs)
    oshares, n_o = orderer_clip_shares(so1.norm, files, set(round_a_jobs))
    tagged = [(w, p, "teacher") for w, p, _d in files]
    pb, ob = o2.round0_blocks(tagged, list(sp1.norm.blocks), list(so1.norm.blocks))
    rec: dict[str, Any] = {"clip_trigger": {"line": A.CLIP_LINE, "student_acted_records": {"producer": n_p,
                                                                                           "orderer": n_o}}}

    def clip_stats(norm: Any, blocks: Mapping[str, np.ndarray], shares: Mapping[str, np.ndarray], kind: str
                   ) -> tuple[dict[str, list[int]], dict[str, Any]]:
        """Before `copies_by_block`, which frees each block as it reads it."""
        cols = clip_columns(shares)
        rec["clip_trigger"][kind] = {"columns": cols,
                                     "shares": {k: [round(float(x), 4) for x in v] for k, v in shares.items()}}
        out = {}
        for k, cs in cols.items():
            c, sc = st.robust_scale(norm.transform(k, blocks[k].astype(np.float64))[:, cs])
            out[k] = {"centre": [float(x) for x in c], "scale": [float(x) for x in sc]}
        return cols, out

    def merge(chosen: dict[str, list[int]], stats: dict[str, Any], cols: Mapping[str, list[int]],
              cstats: Mapping[str, Any]) -> None:
        for k, cs in cols.items():  # the clip trigger's columns beside the scale trigger's
            new = [x for x in cs if x not in chosen.get(k, [])]
            if new:
                chosen[k] = list(chosen.get(k, [])) + new
                stats[k] = {n: list(stats.get(k, {}).get(n, [])) + [cstats[k][n][cs.index(x)] for x in new]
                            for n in ("centre", "scale")}

    pcols, pcs = clip_stats(sp1.norm, pb, pshares, "producer")
    ocols, ocs = clip_stats(so1.norm, ob, oshares, "orderer")
    pc, pstats = o2.copies_by_block(sp1.norm, pb)
    oc, ostats = o2.copies_by_block(so1.norm, ob)
    pc, oc = {k: list(v) for k, v in pc.items()}, {k: list(v) for k, v in oc.items()}
    rec["scale_trigger"] = {"producer": {k: list(v) for k, v in pc.items()},
                            "orderer": {k: list(v) for k, v in oc.items()}}
    merge(pc, pstats, pcols, pcs)
    merge(oc, ostats, ocols, ocs)

    def widen(net: Any, chosen: Mapping[str, list[int]], stats: Mapping[str, Any], kind: str) -> tuple[dict, dict]:
        add = {k: [c for c in cols if c not in (net.copies.get(k) or [])] for k, cols in chosen.items()}
        add = {k: v for k, v in add.items() if v}
        st_ = {k: {n: [stats[k][n][chosen[k].index(c)] for c in add[k]] for n in ("centre", "scale")} for k in add}
        state = v2._state_with_copies(net, add, st_)
        union = {k: list(net.copies.get(k) or []) + add.get(k, []) for k in set(net.copies) | set(add)}
        rec[kind] = {"kept": {k: list(v) for k, v in net.copies.items()}, "added": add, "chosen": dict(chosen)}
        return state, union

    ps, pu = widen(sp, pc, pstats, "producer")
    os_, ou = widen(so, oc, ostats, "orderer")
    nsp = A2._os_class()(copies=pu, form=sp.form, b0=float(sp.b0))
    if sp.turn is not None:
        nsp.add_turn_heads(**sp.turn.config())
    nsp.load_state_dict(ps)
    nso = v2.StudentV2Orderer(copies=ou)
    nso.load_state_dict(os_)
    rec["models_sha256"] = A2.save_level(dest, nsp, nso)
    del pb, ob
    return rec


def aggregate(f12: Sequence[tuple[str, Path]], f42: Sequence[tuple[str, Path]], held: set[str]
              ) -> tuple[dict[str, list], dict[str, list], dict[str, Any]]:
    """Round A's training records whole; the 12-producer records thinned (`rb_dagger.aggregate`) to `rb_dagger.SAMPLE`
    less round A's training records, so the sample keeps its size."""
    train42: dict[str, list] = {"producer": [], "orderer": []}
    hold42: dict[str, list] = {"producer": [], "orderer": []}
    for w, p in f42:
        r = dg.load_records(p)
        for k in train42:
            (hold42 if w in held else train42)[k] += r[k]
    saved = dict(dg.SAMPLE)
    dg.SAMPLE.update({k: max(0, saved[k] - len(train42[k])) for k in saved})
    try:
        train, hold, counts = dg.aggregate(list(f12), held)
    finally:
        dg.SAMPLE.update(saved)
    for k in train:
        train[k] += train42[k]
        hold[k] += hold42[k]
    counts["round_a"] = {"train": {k: len(v) for k, v in train42.items()},
                         "held": {k: len(v) for k, v in hold42.items()}}
    counts["share_42_in_training"] = {k: round(len(train42[k]) / max(1, len(train[k])), 4) for k in train}
    return train, hold, counts


# --- readings ---


def counts_problems(counts: Mapping[str, Any]) -> list[str]:
    """The fit's 12-producer record counts against `s2`'s fit: `rb_dagger.aggregate`'s `train` / `held` count the
    12-producer files only (round A is counted apart, under `round_a`), so they must equal `s2`'s as they are."""
    c12 = {k: dict(counts[k]) for k in ("train", "held")}
    want = s2_fit_counts()
    return [] if c12 == want else [f"12-producer record counts {c12} differ from s2's fit {want}"]


def resume_problems(out: Path) -> list[str]:
    """v1's kept files, each by its pinned hash (v2 resumes on them byte for byte)."""
    from . import rb_dagger_level_amend as A_

    bad = [f"{n}: {'missing' if not (out / n).exists() else 'not the pinned sha256'}"
           for n, h in RESUME_PINS.items() if not (out / n).exists() or _sha(out / n) != h]
    recs = [(None, p, None) for p in sorted((out / "records" / "rA").glob("*.pkl.gz"))]
    if len(recs) != RESUME_RECORDS["files"] or A_.records_digest(recs) != RESUME_RECORDS["digest"]:
        bad.append("records/rA: not the pinned files")
    return bad


def resume_size(timing: Mapping[str, Any], type_: str = "ccx23") -> dict[str, Any]:
    """The resume's size (DIAGNOSTICS 61, measured prices): the gate's 8 plays and V at 42 (9) at EXP-0170's largest
    `s2` play at 42 + the recording, V at 12 (28) at the student's V-12 price; each x 1.5; the guard inside
    `RESUME_ALLOWANCE` (round A and the fit are kept)."""
    from ..eval import rb_transfer42_read as T

    w = TYPES[type_]
    f = STOP_FACTOR
    s70 = [r for r in T.tr._read(REPO / EXP0170_ROWS) if r["stack"] == "s2"]
    p42 = f * (max(float(r["seconds"]) for r in s70) + T.RECORD_42_S)
    plays = [p42] * (8 + 9) + [f * L.PRICE["student_v12"] + L.RECORD_S] * 28
    work = max(sum(plays) / w, max(plays))
    est = (work + SETUP_S) * w / 3600
    guard = f * est
    return {"run": guard <= RESUME_ALLOWANCE, "type": type_, "workers": w, "plays": len(plays),
            "work_s": round(work), "estimate_vcpu_h": round(est, 3), "guard_vcpu_h": round(guard, 3),
            "stop_s": int(f * work), "allowance": RESUME_ALLOWANCE, "timing_sha256": RESUME_PINS["timing.json"]}


def gate_reading(new: Mapping[str, Mapping[str, Any]], old: Mapping[str, Mapping[str, Any]], n: int = 4
                 ) -> dict[str, Any]:
    keys = sorted(set(new) & set(old))
    a, b = sum(float(new[k]["units"]) for k in keys), sum(float(old[k]["units"]) for k in keys)
    return {"new_units": a, "s2_units": b, "world_episodes": len(keys), "continue": len(keys) == n and a > b,
            "per_world_episode": {k: {"new": new[k]["units"], "s2": old[k]["units"], "new_dead": bool(new[k]["dead"])}
                                  for k in keys}}


def v42_reading(rows: Mapping[str, Mapping[str, Any]], refs: Mapping[str, Mapping[str, Mapping[str, Any]]],
                n: int = 9) -> dict[str, Any]:
    """`holds_at_42`: no play of the new student dies and it reaches `LINE_42` of R on at least `MIN_42` of the nine."""
    per = {}
    for k, r in sorted(rows.items()):
        u = float(r["units"])
        per[k] = {"units": u, "dead": bool(r["dead"]),
                  **{f"of_{name}": (u / float(refs[name][k]["units"]) if k in refs[name] and
                                    float(refs[name][k]["units"]) else None) for name in refs},
                  "expansions": (r.get("expansion") or {}).get("student_fired")}
    at = sum((v["of_R"] or 0.0) >= LINE_42 for v in per.values())
    deaths = sorted(k for k, v in per.items() if v["dead"])
    keys = sorted(rows)
    return {"reading": "holds_at_42" if len(per) == n and at >= MIN_42 and not deaths else "not_yet_at_42",
            "at_line": at, "line": LINE_42, "needed": MIN_42, "deaths": deaths, "per_world_episode": per,
            "paired": {name: dg.paired(rows, ref, keys) for name, ref in refs.items()}}


def v42_refs() -> dict[str, dict[str, Mapping[str, Any]]]:
    from ..eval import rb_transfer42_read as T

    refs = T.references()
    r70 = T.tr._read(REPO / EXP0170_ROWS)
    return {"R": refs["R"], "labeller": refs["labeller"],
            "base": {T.rv._key(r): r for r in r70 if r["stack"] == "base"},
            "s2": {T.rv._key(r): r for r in r70 if r["stack"] == "s2"}}


def v12_reading(rows: Mapping[str, Mapping[str, Any]], s2: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """No regression at 12: the new student is not `short` against `s2` by the 3 SE floor in any cell."""
    cells = {c: dg.paired(rows, s2, [k for k in ks if k in rows]) for c, ks in L.cells_of(s2).items()}
    short = sorted(c for c, x in cells.items() if x["label"] == "short")
    return {"reading": "no_regression" if cells and not short else "regression", "short_cells": short, "cells": cells}


# --- size ---


def size_plan(timing: Mapping[str, Any], type_: str = "ccx23") -> dict[str, Any]:
    """DIAGNOSTICS 61 on the timing step's measured prices; round A cut by `ROUND_CUTS` (module docstring)."""
    from ..eval import rb_transfer42_read as T

    w = TYPES[type_]
    f = STOP_FACTOR
    s70 = [r for r in T.tr._read(REPO / EXP0170_ROWS) if r["stack"] == "s2"]
    play_s = {fam: max(float(r["seconds"]) for r in s70 if r["family"] == fam) for fam in ("ws_loaded", "ws_wide")}
    solve = {t["class"]: float(t["solve_s"]) for t in timing["jobs"]}
    n_lab = math.ceil(L.HORIZON / SPACING)
    check = f * (play_s["ws_loaded"] + (L.HORIZON + n_lab) * solve["ws_loaded|calm"] + T.RECORD_42_S)
    fit0 = L.FIT_S["s2"] * L.FIT_RATIO * A2.OWN_STATE_FIT_RATIO
    p42 = f * (max(play_s.values()) + T.RECORD_42_S)
    plays = [p42] * (8 + 9) + [f * L.PRICE["student_v12"] + L.RECORD_S] * 28
    spent = float(timing["wall_s"])
    tried = []
    for n in ROUND_CUTS:
        roll = [f * (play_s[e.family] + n_lab * solve[_cls(e)] + T.RECORD_42_S) for e in worlds()["round"][:n]
                for _d in DRIVERS]
        pool = roll + [check]
        n42 = {"producer": 42 * n_lab * len(roll), "orderer": ORDERER_RECORDS_42 * n_lab * len(roll)}
        share = {k: min(1.0, n42[k] / dg.SAMPLE[k]) for k in n42}
        fit_factor = max(1.0 + share[k] * (ROW_RATIO[k] - 1.0) for k in share)  # rows per record scale the fit
        fit = fit0 * fit_factor
        n_files = N12_FILES + len(roll)
        loads = (A.COPY_LOADS * n_files + 2 * n_files) * L.LOAD_S
        work = max(sum(pool) / w, max(pool)) + loads + fit + max(sum(plays) / w, max(plays))
        est = (spent + work + SETUP_S) * w / 3600
        guard = f * est
        tried.append({"round_worlds": n, "estimate_vcpu_h": round(est, 3), "guard_vcpu_h": round(guard, 3),
                      "fit_factor": round(fit_factor, 3), "share_42": {k: round(v, 3) for k, v in share.items()}})
        if guard <= ALLOWANCE:
            break
    ok = guard <= ALLOWANCE
    return {"run": ok, "round_worlds": n if ok else None, "tried": tried, "type": type_, "workers": w,
            "rollouts": len(roll), "record_files": n_files, "labelled_cycles": n_lab, "solve_s": solve,
            "fit_s": round(fit),
            "play_s": play_s, "check_s": round(check), "spent_s": round(spent), "work_s": round(work),
            "estimate_vcpu_h": round(est, 3), "guard_vcpu_h": round(guard, 3), "stop_s": int(f * work),
            "allowance": ALLOWANCE}


# --- run ---


def run(out: Path, records_r0: Path, records_r12: Path, sizes: Mapping[str, Any], workers: int, source_commit: str,
        dry: bool, horizon: int = L.HORIZON, filt: Mapping[str, int | None] | None = None) -> int:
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

        man = segs.finish(source_commit)
        ver = store.verify(store.connect(), out / "events" / "dataset", man)
        d = dict(d) | {"events": {"manifest_sha256": store.manifest_sha256(man), "verify": ver or "MATCH"}}
        if ver:
            d |= {"status": "invalid", "invalid": list(d.get("invalid") or []) + [f"dataset: {x}" for x in ver]}
        (out / "reading.json").write_text(json.dumps(d | {"seconds": {k: round(v - stamps["start"], 1)
                                                                       for k, v in stamps.items()}},
                                                     indent=1, sort_keys=True, default=str) + "\n")

    def pooled(fn: Any, items: Sequence[Any], key_of: Any, path: Path, row_key: str) -> list[dict]:
        done = {r[row_key] for r in dg._read(path)}
        rows = dg._pool(fn, [x for x in items if key_of(x) not in done], workers)
        dg._append(path, rows)
        if rows:
            segs.close([(int(r["es_episode_id"]), Path(r["es_work"])) for r in rows])
        return dg._read(path)

    # round A
    ws = worlds()
    n = filt.get("worlds") or int(sizes.get("round_worlds") or 0)
    if n < ROUND_CUTS[-1] and not dry:
        raise ValueError(f"sizes.json gives {n} round-A world-episodes, under {ROUND_CUTS[-1]}")
    rj = round_jobs(ws["round"][:n], SPACING, horizon)
    items = [("check", check_job_spec(horizon) | {"job_id": f"check|{ws['round'][0].id}"}, str(out))] + \
        [("rollout", j, str(out)) for j in rj]  # the check first: the longest job
    rows = pooled(_round_item, items, lambda x: x[1]["job_id"], out / "round_a_rows.jsonl", "job_id")
    rows_a = [r for r in rows if r["kind"] == "rollout"]
    doc["check"] = [r for r in rows if r["kind"] == "check"][0] | check_summary(dg._read(out / "check_rows.jsonl"))
    doc["round_a"] = {"rollouts": len(rows_a), "world_episodes": n, "spacing": SPACING,
                      "labeller": {"solves": sum(r["labeller"]["solves"] for r in rows_a),
                                   "solve_s": round(sum(r["labeller"]["solve_s"] for r in rows_a), 1)},
                      "records": {k: sum(r["records"][k] for r in rows_a) for k in ("producer", "orderer")},
                      "deaths": sorted(r["job_id"] for r in rows_a if r["dead"])}
    stamps["round_a"] = time.time()
    # the fit
    f12 = files12(records_r0, records_r12)
    if filt.get("worlds"):
        keep = sorted({w for w, _p, _d in f12})[:2]
        f12 = [x for x in f12 if x[0] in keep]
    f42 = [(j["world"], _rec_path(out, j), "rA") for j in rj]
    held = dg.heldout_worlds([{"world": w} for w, _p, _d in f12]) | \
        dg.heldout_worlds([{"world": w} for w, _p, _d in f42])
    mp = out / "models" / "s3.pt"
    fits = out / "fits"
    if not mp.exists():
        fits.mkdir(parents=True, exist_ok=True)
        wid = out / "models" / "s2_widened.pt"
        if not wid.exists():
            with A2.own_state_heads():
                cp = rechoose_copies_42(str(REPO / S2), [x for x in f12 + f42 if x[0] not in held], wid,
                                        {_rec_path(out, j).name: j for j in rj})
            (fits / "copies.json").write_text(json.dumps(cp, indent=1, sort_keys=True, default=str) + "\n")
        with A2.own_state_heads():
            sp, so = A2.load_level(str(wid))
            train, hold, counts = aggregate([(w, p) for w, p, _d in f12], [(w, p) for w, p, _d in f42], held)
            s2p, _s2o = A2.load_level(str(REPO / S2))
            start = A2.start_check(s2p, sp, hold)
            (fits / "start_check.json").write_text(json.dumps(start, indent=1, sort_keys=True) + "\n")
            fr = L.fit_level(sp, so, train, hold) | {"counts": counts, "warm": str(wid)}
            fr["models_sha256"] = A2.save_level(mp, sp, so)
        (fits / "s3.json").write_text(json.dumps(fr, indent=1, sort_keys=True, default=str) + "\n")
        del train, hold
        gc.collect()
    fr = json.loads((fits / "s3.json").read_text())
    doc["fit"] = fr
    doc["copies"] = json.loads((fits / "copies.json").read_text())
    doc["start_check"] = json.loads((fits / "start_check.json").read_text())
    doc["counts_12"] = {k: fr["counts"][k] for k in ("train", "held")}
    bad = counts_problems(fr["counts"])
    if not dry and bad:
        write(doc | {"status": "invalid", "invalid": bad})
        return 2
    stamps["fit"] = time.time()
    if not doc["start_check"]["equal"] and not dry:
        write(doc | {"status": "stopped", "stop": "start check: the widened net differs from s2"})
        return 3
    if fr["diverged"]:
        write(doc | {"status": "stopped", "stop": "s3 diverged"})
        return 3
    # the gate
    gj = [_job(e, horizon, "gate") for e in ws["gate"]][:filt.get("gate") or 4]
    items = [(j, m, str(out), f"gate_{Path(m).stem}") for j in gj for m in (str(mp), str(REPO / S2))]
    rows_g = pooled(play, items, lambda x: play_key(x[3], x[1], x[0]), out / "gate_rows.jsonl", "play_key")
    g = gate_reading({L._key(r): r for r in rows_g if r["models"] == "s3"},
                     {L._key(r): r for r in rows_g if r["models"] == "s2"}, len(gj))
    doc["gate"] = g
    if not doc["check"].get("at_line"):  # ruling 73: one named limitation beside the gate
        doc["limitations"] = ["s3's early-cycle investment labels at 42 are too few: the sparse labeller's first "
                              "labelled cycles fire fewer restorations and upgrades than a dense solve of the same "
                              "states (ruling 73; check.toggles_by_cycle); its levels are unbiased "
                              "(check.level_total_ratio), their row-by-row difference being the plan's arbitrary "
                              "choice between like producers (DIAGNOSTICS 67)"]
    stamps["gate"] = time.time()
    if not g["continue"] and not dry:
        write(doc | {"status": "stopped", "stop": "no_convergence"})
        return 3
    # the V reads
    v42 = [j for j in T.jobs(horizon) if j["stack"] == "s2"][:filt.get("v42") or 9]
    rows_42 = pooled(play, [(j, str(mp), str(out), "v42") for j in v42], lambda x: play_key(x[3], x[1], x[0]),
                     out / "v42_rows.jsonl", "play_key")
    v12 = L.v12_jobs(filt.get("v12"), horizon)
    rows_12 = pooled(play, [(j, str(mp), str(out), "v12") for j in v12], lambda x: play_key(x[3], x[1], x[0]),
                     out / "v12_rows.jsonl", "play_key")
    s2_12 = {L._key(r): r for r in dg._read(REPO / S2_V12)}
    doc |= {"status": "valid", "v42": v42_reading({L._key(r): r for r in rows_42}, v42_refs(), len(v42)),
            "v12": v12_reading({L._key(r): r for r in rows_12}, s2_12),
            "round_b": "sized apart: ordered only if the gate passed and the student does not hold at 42"}
    stamps["end"] = time.time()
    write(doc)
    return 0


def recompute(out: Path) -> int:
    old = json.loads((out / "reading.json").read_text())
    new: dict[str, Any] = {"check": old["check"] | check_summary(dg._read(out / "check_rows.jsonl"))} \
        if "check" in old else {}
    if "gate" in old:
        rows_g = dg._read(out / "gate_rows.jsonl")
        new["gate"] = gate_reading({L._key(r): r for r in rows_g if r["models"] == "s3"},
                                   {L._key(r): r for r in rows_g if r["models"] == "s2"},
                                   old["gate"]["world_episodes"] if old.get("dry_run") else 4)
    if "v42" in old:
        rows = {L._key(r): r for r in dg._read(out / "v42_rows.jsonl")}
        new["v42"] = v42_reading(rows, v42_refs(), len(rows) if old.get("dry_run") else 9)
    if "v12" in old:
        new["v12"] = v12_reading({L._key(r): r for r in dg._read(out / "v12_rows.jsonl")},
                                 {L._key(r): r for r in dg._read(REPO / S2_V12)})
    diff = [k for k in new if json.dumps(new[k], sort_keys=True, default=str) !=
            json.dumps(old.get(k), sort_keys=True, default=str)]
    print("MATCH" if not diff else f"MISMATCH {diff}")
    return 0 if not diff else 2


# --- pre-registration ---


def document() -> dict[str, Any]:
    from ..eval import rb_transfer42_read as T

    src = Path(__file__).read_text().splitlines()
    body = "\n".join(x for x in src if not x.startswith("PREREG_SHA256 = "))
    ws = worlds()
    return json.loads(json.dumps({
        "format": "rb-prereg-dagger-42-v1", "driver": DRIVER,
        "ruling": "rebuild ruling 72 with option (a) appended (f1cbd40c) and the size settled (eb5b99e4; the director)",
        "method": __doc__,
        "worlds": {k: [str(e.id) for e in v] for k, v in ws.items()},
        "spacing": SPACING, "round_cuts": list(ROUND_CUTS), "check_job": str(ws["round"][0].id),
        "check": CHECK, "line_42": LINE_42, "min_42": MIN_42, "drivers": list(DRIVERS), "decode": DECODE,
        "slots_42": SLOTS_42, "timing_cycle": TIMING_CYCLE, "allowance_vcpu_h": ALLOWANCE, "setup_s": SETUP_S,
        "stop_factor": STOP_FACTOR, "dataset": DATASET, "sample": dict(dg.SAMPLE), "heldout_every": dg.HELDOUT_EVERY,
        "inputs": {p: _sha(REPO / p) for p in (S2, S2_FIT, S2_V12, EXP0170_ROWS)},
        "records": {"round0_digest": A.pinned_records_digest(), "rounds12_digest": R12_DIGEST,
                    "s2_fit_counts": s2_fit_counts()},
        "pins": {"amend2": A2.PREREG_SHA256, "amend1": A.PREREG_SHA256, "v1": L.PREREG_SHA256,
                 "transfer42": T.PREREG_SHA256},
        "x86": True, "source_sha256": hashlib.sha256(body.encode()).hexdigest(),
        "predecessor": V1, "resume": {"pins": RESUME_PINS, "records": RESUME_RECORDS,
                                      "allowance_vcpu_h": RESUME_ALLOWANCE}}))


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
    ap.add_argument("--mode", choices=("timing", "size", "size-resume", "run", "recompute", "freeze"), required=True)
    ap.add_argument("--out-dir")
    ap.add_argument("--records-r0", help="EXP-0169's round-0 records (outside git)")
    ap.add_argument("--records-r12", default=RECORDS_R12, help="EXP-0169 amendment 2's records dir (r1, r2)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--type", default="ccx23", choices=tuple(TYPES))
    ap.add_argument("--source-commit", default="0" * 40)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=L.HORIZON)
    ap.add_argument("--worlds", type=int, help="dry run: the first n round-A worlds (and 2 worlds' records at 12)")
    ap.add_argument("--gate", type=int, help="dry run: the first n gate world-episodes")
    ap.add_argument("--v42", type=int, help="dry run: the first n V-42 world-episodes")
    ap.add_argument("--v12", type=int, help="dry run: the first n V-12 world-episodes")
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    if not a.out_dir:
        print("[dagger42] refused: --out-dir is required", file=sys.stderr)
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
            from ..eval import rb_transfer42_read as T

            problems = prereg_problems() + A2.prereg_problems() + A.prereg_problems() + L.prereg_problems() + \
                L.copied_problems() + T.prereg_problems()
            if any(v is not None for v in filt.values()) or a.horizon != L.HORIZON:
                problems.append("a filter needs --dry-run")
            if a.mode in ("timing", "run") and len(a.source_commit) != 40:
                problems.append("a real run needs a 40-hex --source-commit")
            if platform.machine() not in ("x86_64", "AMD64"):
                problems.append(f"a real run needs an x86 host, got {platform.machine()}")
            if problems:
                raise ValueError("; ".join(problems))
        if a.mode == "timing":
            t0 = time.time()
            res = dg._pool(timing_job, timing_jobs(a.horizon), a.workers)
            doc = {"format": FORMAT + "-timing", "jobs": res, "wall_s": round(time.time() - t0, 1),
                   "prereg_sha256": PREREG_SHA256, "dry_run": a.dry_run, "host": platform.node(),
                   "machine": platform.machine()}
            (out / "timing.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
            print(json.dumps({"solves": {r["class"]: r["solve_s"] for r in res}}))
            return exit_(0)
        if a.mode == "size-resume":
            if not a.dry_run and resume_problems(out):
                raise ValueError("v1's kept files: " + "; ".join(resume_problems(out)))
            plan = resume_size(json.loads((out / "timing.json").read_text()), a.type) | {
                "prereg_sha256": PREREG_SHA256, "dry_run": a.dry_run}
            (out / "resume_sizes.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
            print(json.dumps(plan))
            return exit_(0 if plan["run"] else 3)
        if a.mode == "size":
            timing = json.loads((out / "timing.json").read_text())
            if not a.dry_run and (timing.get("dry_run") or timing.get("prereg_sha256") != PREREG_SHA256):
                raise ValueError("the timing step was not run under the pinned pre-registration")
            plan = size_plan(timing, a.type) | {"prereg_sha256": PREREG_SHA256, "dry_run": a.dry_run,
                                                "timing_sha256": _sha(out / "timing.json")}
            (out / "sizes.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
            print(json.dumps(plan))
            return exit_(0 if plan["run"] else 3)
        sizes = json.loads((out / "sizes.json").read_text()) if (out / "sizes.json").exists() else {}
        if not a.dry_run:
            v1_kept = sizes.get("prereg_sha256") == V1["sha256"] and _sha(out / "sizes.json") == \
                RESUME_PINS["sizes.json"]
            if (sizes.get("prereg_sha256") != PREREG_SHA256 and not v1_kept) or sizes.get("dry_run"):
                raise ValueError("no real sizes.json under the pinned pre-registration (or v1's kept one)")
            if v1_kept and resume_problems(out):
                raise ValueError("v1's kept files: " + "; ".join(resume_problems(out)))
            if not sizes.get("run"):
                return exit_(3, "sizes.json says run: false")
            if sizes.get("timing_sha256") != _sha(out / "timing.json"):
                raise ValueError("timing.json is not the one sizes.json was sized on")
        if not a.records_r0:
            raise ValueError("--records-r0 is required")
        r0, r12 = Path(a.records_r0), Path(a.records_r12)
        if not a.dry_run:
            f12 = files12(r0, r12)
            d0 = A.records_digest([x for x in f12 if x[2] in ("base", "teacher")])
            d12 = A.records_digest([x for x in f12 if x[2] in ("r1", "r2")])
            if d0 != A.pinned_records_digest() or d12 != R12_DIGEST:
                raise ValueError(f"the 12-producer records differ from their pinned digests ({d0[:12]}, {d12[:12]})")
        return exit_(run(out, r0, r12, sizes, a.workers, a.source_commit, a.dry_run, a.horizon, filt))
    except ValueError as exc:
        print(f"[dagger42] refused: {exc}", file=sys.stderr)
        return exit_(2, str(exc))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        exit_(1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
