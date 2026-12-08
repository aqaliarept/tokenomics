"""EXP-0172: DAgger at 42 producers (rebuild ruling 72, option (a) as appended): round A on 42-producer training worlds
with sparse labels, its fit, a convergence gate, and the reads on V at 42 and at 12. Labeller, level head, decode and
students as EXP-0169's (amendment 2's own-state heads, `acc:exp`); warm from `s2`; the 12-producer records stay in the
fit.

**Worlds** (`worlds()`): T's 42-producer `ws_loaded` and `ws_wide` worlds (24 in `rb_imitation.train_list()`, disjoint
from V, the gate registries v1-v3 and every reserved seed: `rb_worlds.train_list` refuses a reserved seed), episode 0,
accept slots 1,024 / 128 / 96 (ruling 47). Calm and shocked sorted by id apart: **held out for the gate** the calm at
positions 0, 5, 10 and the first shocked (3 + 1); **round A** the next 11 calm and the next 5 shocked; the remaining 2
calm and 2 shocked unused. The fallback's 8 world-episodes are round A's first 5 calm and first 3 shocked.

**Sparse labels** (ruling 72): a rollout is labelled on the cycles c with c mod `spacing` = the episode's offset (sha256
of the job key mod `spacing`): every producer and orderer decision of such a cycle from one solve. On every unlabelled
cycle the labeller records the cycle's consumer orders without solving (`_record`, read at the cycle's first producer
turn as a solve would: the demand history its trailing-mean forecast reads, exact). Its trailing utilisation (stage B's
terminal value) is the mean of the plan's own utilisation over the solved cycles among the last 14, so it rests on about
2 solves at spacing 8 instead of 14: an approximation, measured first.

**The approximation check (in the timing step, on the worker; it decides without a round with the director):** on round
A's first `ws_loaded` calm world `s2` drives one rollout; a dense labeller solves every cycle and a sparse one only the
labelled cycles at spacing 8, on the same states. Spacing 8 is kept when each of the three toggles agrees on at least
0.95 of the labelled producer decisions and the integer level labels are within one unit on at least 0.95 of the input
rows; else the **fallback**: spacing 4 on the 8 world-episodes above, both drivers, inside the same allowance by the
size rule; if the chosen branch does not fit, the size says `run: false` (exit 3) and the run stops before round A.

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

**Size (DIAGNOSTICS 61, measured prices):** the timing step first measures, per world family and regime, one labelled
cycle's solve on a student-driven state (`s2` played to cycle `TIMING_CYCLE`, the history recorded every cycle) beside
the check (100 dense solves). A class's solve price = the larger of its timed solve and the check's mean dense solve.
Each rollout = the student's play at 42 (EXP-0170's `s2` seconds, the family's largest) + its labelled cycles x the
solve price + the recording at 42; the copies' and aggregate's record loads; one fit; the gate's 8 plays, V at 42 (9)
and at 12 (28); each class x 1.5; the timing step's measured wall counted as spent; guard = 1.5 x estimate inside
`ALLOWANCE`.
"""

from __future__ import annotations

import argparse
import contextlib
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
FALLBACK = {"spacing": 4, "calm": 5, "shocked": 3}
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
N12_FILES = 332  # round 0 (166 files), rounds 1 and 2 (83 each)
R12_DIGEST = "25cace43262a8d91eba92eecd36074ad22dd9d13826943567a02875db0052d71"  # their 166 files in job order
ALLOWANCE = 9.0  # rebuild ruling 72 (option (a)): stage 3 (room 9.16)
SETUP_S = 214
STOP_FACTOR = 1.5
TYPES = {"ccx23": 4, "ccx33": 8}
PREREG = Path(__file__).resolve().parent / "registry" / "rb_prereg_dagger_42_v1.json"
PREREG_SHA256 = ""


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# --- worlds and jobs ---


def worlds() -> dict[str, list[Any]]:
    """{"gate": 4, "round": 16, "unused": 4} T entries at 42 (module docstring)."""
    from . import rb_imitation as ri

    es = [e for e in ri.train_list() if "-42-" in str(e.id) and e.family in ("ws_loaded", "ws_wide")]
    calm = sorted([e for e in es if "shocked" not in str(e.id)], key=lambda e: str(e.id))
    shocked = sorted([e for e in es if "shocked" in str(e.id)], key=lambda e: str(e.id))
    gate_calm = [calm[i] for i in (0, 5, 10)]
    rest_calm = [e for i, e in enumerate(calm) if i not in (0, 5, 10)]
    return {"gate": gate_calm + shocked[:1], "round": rest_calm[:11] + shocked[1:6],
            "unused": rest_calm[11:] + shocked[6:]}


def fallback_worlds() -> list[Any]:
    r = worlds()["round"]
    return [e for e in r if "shocked" not in str(e.id)][:FALLBACK["calm"]] + \
        [e for e in r if "shocked" in str(e.id)][:FALLBACK["shocked"]]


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
    integer levels are within `CHECK["level_within"]`; `keep_spacing_8` on both lines."""
    n = len(rows)
    agree = [sum(r["dense"]["toggles"][i] == r["sparse"]["toggles"][i] for r in rows) / n if n else 0.0
             for i in range(3)]
    pairs = [(a, b) for r in rows for a, b in zip(r["dense"]["level"], r["sparse"]["level"])]
    within = sum(abs(a - b) <= CHECK["level_within"] for a, b in pairs) / len(pairs) if pairs else 0.0
    keep = bool(n) and all(x >= CHECK["toggle_agree"] for x in agree) and within >= CHECK["level_share"]
    return {"decisions": n, "level_rows": len(pairs), "toggle_agree": [round(x, 4) for x in agree],
            "level_within_share": round(within, 4), "keep_spacing_8": keep}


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
    e = [x for x in worlds()["round"] if x.family == "ws_loaded" and "shocked" not in str(x.id)][0]
    return _job(e, horizon, "check") | {"job_id": f"check|{e.id}"}


def _timing_item(args: tuple[str, dict, str]) -> dict[str, Any]:
    kind, job, out = args
    return {"kind": kind} | (check_job(job, out) if kind == "check" else timing_job(job))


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


@contextlib.contextmanager
def _os_widening() -> Iterator[None]:
    """`rb_dagger_level._level_class` answering the own-state class while `rechoose_copies` builds the widened net."""
    cls = A2._os_class()
    saved = L._level_class
    L._level_class = lambda: cls  # type: ignore[assignment]
    try:
        yield
    finally:
        L._level_class = saved  # type: ignore[assignment]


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


def branch(check: Mapping[str, Any]) -> dict[str, Any]:
    keep = bool(check["keep_spacing_8"])
    return {"keep_spacing_8": keep, "spacing": SPACING if keep else FALLBACK["spacing"],
            "worlds": "round" if keep else "fallback"}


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
    """DIAGNOSTICS 61 on the timing step's measured prices; the branch from its check (module docstring)."""
    from ..eval import rb_transfer42_read as T

    w = TYPES[type_]
    f = STOP_FACTOR
    chk = timing["check"]
    br = branch(chk)
    s70 = [r for r in T.tr._read(REPO / EXP0170_ROWS) if r["stack"] == "s2"]
    play_s = {fam: max(float(r["seconds"]) for r in s70 if r["family"] == fam) for fam in ("ws_loaded", "ws_wide")}
    solve = {t["class"]: max(float(t["solve_s"]), float(chk["dense_solve_mean_s"])) for t in timing["jobs"]}
    es = worlds()["round"] if br["worlds"] == "round" else fallback_worlds()
    n_lab = math.ceil(L.HORIZON / br["spacing"])
    roll = [f * (play_s[e.family] + n_lab * solve[_cls(e)] + T.RECORD_42_S) for e in es for _d in DRIVERS]
    n_files = N12_FILES + len(roll)
    loads = (A.COPY_LOADS * n_files + 2 * n_files) * L.LOAD_S
    fit = L.FIT_S["s2"] * L.FIT_RATIO * A2.OWN_STATE_FIT_RATIO
    p42 = f * (max(play_s.values()) + T.RECORD_42_S)
    plays = [p42] * (8 + 9) + [f * L.PRICE["student_v12"] + L.RECORD_S] * 28
    work = max(sum(roll) / w, max(roll)) + loads + fit + max(sum(plays) / w, max(plays))
    spent = float(timing["wall_s"])
    est = (spent + work + SETUP_S) * w / 3600
    guard = f * est
    return {"run": guard <= ALLOWANCE, "type": type_, "workers": w, "branch": br, "rollouts": len(roll),
            "record_files": n_files, "labelled_cycles": n_lab, "solve_s": solve, "play_s": play_s,
            "spent_s": round(spent), "work_s": round(work), "estimate_vcpu_h": round(est, 3),
            "guard_vcpu_h": round(guard, 3), "stop_s": int(f * work), "allowance": ALLOWANCE}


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
    timing = json.loads((out / "timing.json").read_text())
    br = branch(timing["check"])
    doc: dict[str, Any] = {"format": FORMAT, "dry_run": dry, "source_commit": source_commit, "sizes": dict(sizes),
                           "check": timing["check"], "branch": br, "prereg_sha256": PREREG_SHA256}
    chk_work = Path(timing["check"]["es_work"])
    if chk_work.exists() and not (out / "check.closed").exists():
        segs.close([(int(timing["check"]["es_episode_id"]), chk_work)])
        (out / "check.closed").write_text("1\n")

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
    entries = ws["round"] if br["worlds"] == "round" else fallback_worlds()
    entries = entries[:filt["worlds"]] if filt.get("worlds") else entries
    rj = round_jobs(entries, br["spacing"], horizon)
    rows_a = pooled(record_sparse, [(j, str(out)) for j in rj], lambda x: x[0]["job_id"],
                    out / "round_a_rows.jsonl", "job_id")
    doc["round_a"] = {"rollouts": len(rows_a), "spacing": br["spacing"],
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
            with A2.own_state_heads(), _os_widening():
                cp = A.rechoose_copies(str(REPO / S2), [x for x in f12 + f42 if x[0] not in held], wid,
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
    c12 = {k: {kk: fr["counts"][k][kk] - fr["counts"]["round_a"][k][kk] for kk in fr["counts"][k]}
           for k in ("train", "held")}
    doc["counts_12"] = c12
    if not dry and c12 != s2_fit_counts():
        write(doc | {"status": "invalid", "invalid": [f"12-producer record counts {c12} differ from s2's fit"]})
        return 2
    stamps["fit"] = time.time()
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
    new: dict[str, Any] = {"check": old["check"] | check_summary(dg._read(out / "check_rows.jsonl"))}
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
        "ruling": "rebuild ruling 72 with option (a) appended (f1cbd40c; the director)", "method": __doc__,
        "worlds": {k: [str(e.id) for e in v] for k, v in ws.items()},
        "fallback_worlds": [str(e.id) for e in fallback_worlds()], "spacing": SPACING, "fallback": FALLBACK,
        "check": CHECK, "line_42": LINE_42, "min_42": MIN_42, "drivers": list(DRIVERS), "decode": DECODE,
        "slots_42": SLOTS_42, "timing_cycle": TIMING_CYCLE, "allowance_vcpu_h": ALLOWANCE, "setup_s": SETUP_S,
        "stop_factor": STOP_FACTOR, "dataset": DATASET, "sample": dict(dg.SAMPLE), "heldout_every": dg.HELDOUT_EVERY,
        "inputs": {p: _sha(REPO / p) for p in (S2, S2_FIT, S2_V12, EXP0170_ROWS)},
        "records": {"round0_digest": A.pinned_records_digest(), "rounds12_digest": R12_DIGEST,
                    "s2_fit_counts": s2_fit_counts()},
        "pins": {"amend2": A2.PREREG_SHA256, "amend1": A.PREREG_SHA256, "v1": L.PREREG_SHA256,
                 "transfer42": T.PREREG_SHA256},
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
    ap.add_argument("--mode", choices=("timing", "size", "run", "recompute", "freeze"), required=True)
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
            items = [("check", check_job_spec(a.horizon), str(out))] + \
                [("timing", j, str(out)) for j in timing_jobs(a.horizon)]
            res = dg._pool(_timing_item, items, a.workers)
            chk = [r for r in res if r["kind"] == "check"][0]
            doc = {"format": FORMAT + "-timing", "jobs": [r for r in res if r["kind"] == "timing"], "check": chk,
                   "branch": branch(chk), "wall_s": round(time.time() - t0, 1), "prereg_sha256": PREREG_SHA256,
                   "dry_run": a.dry_run, "host": platform.node(), "machine": platform.machine()}
            (out / "timing.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
            print(json.dumps({"check": {k: chk[k] for k in ("toggle_agree", "level_within_share", "keep_spacing_8")},
                              "solves": {r["class"]: r["solve_s"] for r in doc["jobs"]}}))
            return exit_(0)
        if a.mode == "size":
            timing = json.loads((out / "timing.json").read_text())
            if not a.dry_run and (timing.get("dry_run") or timing.get("prereg_sha256") != PREREG_SHA256):
                raise ValueError("the timing step was not run under the pinned pre-registration")
            plan = size_plan(timing, a.type) | {"prereg_sha256": PREREG_SHA256, "dry_run": a.dry_run}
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
