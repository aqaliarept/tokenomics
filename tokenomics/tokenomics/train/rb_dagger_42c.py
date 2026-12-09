"""EXP-0176: DAgger at 42 producers, round C (rebuild ruling 77, items 4-6, with the superviser's settlements (1a)-(1c),
(2), (3)): the students learn the accept turn from the stock-net rule, and the round is labelled on states that the
rule's acceptance has made healthy.

**Round C (item 4):** round A's 16 world-episodes (`rb_dagger_42.worlds`), one rollout each, **driven by `s3` with the
stock-net rule as the driver's acceptance** (EXP-0174's `stocknet`, `eval/stock_net_accept.py`; a driver of states, as
the reactive bit was), beta 0, accept slots 1,024 / 128 / 96. The labeller labels the level, the toggles and the routing
on every cycle up to `DENSE_TO` (16) and every eighth after (round B's `labelled_cycles`); **accept labels on every
cycle**: per default-accepted composite bid the rule's decline (`rb_accept_head.rule_labels`) with the head's inputs
(`rb_accept_head.bid_inputs`). Recorded per accept turn: the rule's declines (`accept_rule`), the head's parallel
stock input against the rule (`accept_parallel`, the superviser's (1a): above 0.05 of default-accepted composites in
any tier goes to the superviser) and, on labelled cycles, **the off-plan share** (`accept_offplan`: the bids beyond
the units the labeller's routing would send the producer, `rb_teacher_offplan`'s test).
**Accept labels at 12:** `s2` with the rule on the 83 world-episodes of EXP-0169's 12-producer round 2
(`rb_dagger_level.train_jobs`), no solve, on amendment 2's play path (EXP-0175's), recorded.

**The fit (item 5):** two parts, the level model untouched by the accept head.
- **Level and routing** (`s5`), warm from `s3` (no copy re-choice), on rounds 0-2 at 12 (EXP-0169's kept records) and
  rounds A, B and C at 42; held out: `s2`'s 12-producer worlds and every 10th round world by id (`rb_dagger.
  heldout_worlds`). **Thinning (the superviser's (2)):** the 42-producer orderer training records capped at
  `ORDERER_CAP_42` (round B's share) of the orderer sample, by a fixed stride over their job-order index across rounds
  A, B and C; the 42-producer producer records whole; the 12-producer records thinned to the sample less the 42 ones
  (`rb_dagger.aggregate`); the held records whole. **The epoch is chosen on the held 42-producer records**
  (`rb_imitation.played_epoch` on their curve; the schedule's extension read on the same curve); every epoch saved.
- **The accept head** (`rb_accept_head`; (1b): priorities stay the default's, only the accept bit is fitted, as a
  correction; (1c): it declines only default-accepted composites, everything else stays default by construction):
  on round C's accept rows of the training worlds and the 12-producer rows of the worlds not held at 12; the epoch
  chosen on round C's held-world rows; every epoch saved. Its rows are compact (4 numbers a bid, about 2 MB a
  42-producer rollout, about 60 MB in all) and kept whole: no thinning (the superviser's ruling). Its optimiser
  settings: start bias -2 (any negative bias with zero weights declines nothing) and lr 1e-2, measured on a 400 k-row
  threshold task at 0.999 held agreement (start bias -12 and lr 1e-3 reached 0.93).

**Gate and reading (item 6), as before:** `s5` with its accept head (`StudentAccept`) plays EXP-0172's 4 held-out
42-producer world-episodes; its units summed must exceed `s3`'s recorded 48,734 (demand digests equal), else stop
(exit 3) and to the director. Then V at 42 (EXP-0170's nine; **`holds_at_42`** when no play dies and it reaches
0.95 of R on at least 7 of the 9, `rb_dagger_42.v42_reading`) and V at 12 (no regression against `s2`,
`rb_dagger_42.v12_reading`). **Prediction to be read against the result** (ruling 77): round C's `ws_wide`
intermediate labels average above 5.50 (`label_levels_by_tier.sql`'s `level_mean`, as round B's 5.50). Reported, never
deciding: the off-plan share per tier, the parallel input's disagreement per tier, the accept head's held agreement
with the rule and its declines in the reads (`accept_head`), against R, the labeller, `s2`, `s3`, orders in full.

**The dataset's `arm`:** the rollouts' episodes are named by their driver (`roundC:s3rule`, `acc12:s2rule` is written
as amendment 1's `s2:acc:exp`), the plays by the student (`s5:acc:exp`); split by `episodes.job_key` or episode id.

**Size (DIAGNOSTICS 61, measured):** round C's rollouts at round B's measured seconds on the same world-episodes
(EXP-0173's `round_b_rows.jsonl`) x the rule's measured overhead (EXP-0174) + the recording; the 12-producer accept
rollouts at EXP-0175's largest measured `stocknet` play; the record loads at round A's measured seconds per file and
pass; the level fit at round B's measured wall (its composition kept by the cap); the accept fit at the dry run's
measured seconds per row and epoch; the plays at `s3`'s and `s2`'s measured largest x the head's overhead (the rule's);
each class x 1.5; guard = 1.5 x estimate inside `ALLOWANCE`.

**Resume and a killed fit (the superviser's ruling):** a rerun of `--mode run` on the same out-dir skips every rollout
and play whose row is kept and every fit whose model is saved, so a fit killed after the rollouts reruns only the fits
from the saved records. The driver writes the phase it is in (`phase.json`: rollouts, level_fit, accept_fit, gate,
reads) before each; the job script names a kill (rc 137) inside a fit `fit_killed` (exit 11), apart from the run's
stop; the superviser then decides on a ccx33 fit-only resume from the pulled out-dir. The fits' peak RSS is in
`reading.json` (`fit.peak_rss_mb`, `accept_fit.peak_rss_mb`). **Memory, estimated before the run**
(`memory_estimate`): round B's measured 11.7 GB scaled by the records the level fit holds, each weighted by its rows
(round C's records per rollout taken equal to round B's on the same world-episodes; the 42-producer producer records
whole, the orderer ones capped, the held ones whole over three rounds); above `MEMORY_LINE_MB` (13.5 GB) the size says
`run: false` and the step goes back to the superviser. **The reads' accept head:** its declines per play are recorded
in `accept_head` and checked against the rows by `accept_head_by_episode.sql` (a difference = `invalid`). **The
head against the rule** (reported, never deciding; the superviser): the played head's agreement with the rule's labels
and both decline rates, overall and per supplier tier, on the held 42-producer rows (`accept_fit.held42_against_rule`)
and the held 12-producer rows (`accept_fit.held12`).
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

from . import rb_accept_head as H
from . import rb_dagger as dg
from . import rb_dagger_42 as D
from . import rb_dagger_42b as B
from . import rb_dagger_level as L
from . import rb_dagger_level_amend as A
from . import rb_dagger_level_amend2 as A2

DRIVER = "tokenomics.train.rb_dagger_42c"
FORMAT = "rb-dagger-42c-v1"
DATASET = "EXP-0176-dagger42c"
REPO = L.REPO
DECODE = D.DECODE
SPACING = D.SPACING
DENSE_TO = B.DENSE_TO
S3 = B.S3
S2 = D.S2
RECORDS_A = B.RECORDS_A
RECORDS_B = "/srv/research/event-data/EXP-0173-rb-dagger42b/run/read/records/rB"  # outside git, by digest
RECORDS_B_PIN = {"files": 16, "digest": "c72fc9be99d5476175cfef385f8f8af1357b9faa2db172747c293af248f04f1d"}
ROUND_B_ROWS = "experiments/EXP-0173-rb-dagger42b/artifacts/run/read/round_b_rows.jsonl"
ROUND_B_FIT = "experiments/EXP-0173-rb-dagger42b/artifacts/run/read/fits/s4.json"
EXP0175_ROWS = "experiments/EXP-0175-rb-accept12/artifacts/run/read/rows.jsonl"
ORDERER_CAP_42 = 0.46  # the superviser's (2): round B's 45.6% share of the orderer sample
PARALLEL_LINE = 0.05  # the superviser's (1a)
MEMORY_LINE_MB = 13500  # the superviser: a level-fit peak estimated above it -> run: false, back to the superviser
PREDICTION = {"family": "ws_wide", "tier": "intermediate", "above": 5.50}  # ruling 77
RULE_OVERHEAD = 9.8 / 9.1  # EXP-0174's measured stocknet / own at 42
ACCEPT_FIT_S_PER_ROW_EPOCH = 7.0e-7  # measured: 400 k rows x 8 epochs in 2.2 s on the research VM (one thread)
# EXP-0174: 26k-129k default-accepted composites a 42-producer rollout (16 x mean 67k); EXP-0175: ~10.6k a 12 one (x 83)
ACCEPT_ROWS_EST = 2_000_000
LOAD_PASS_S = B.LOAD_PASS_S
ALLOWANCE = 9.708  # ruling 77's step (10.0) less EXP-0175's 0.292 (the superviser)
SETUP_S = D.SETUP_S
STOP_FACTOR = D.STOP_FACTOR
TYPES = D.TYPES
PREREG = Path(__file__).resolve().parent / "registry" / "rb_prereg_dagger_42c_v1.json"
PREREG_SHA256 = "616d7b7dd51ceb93d4c611480ab0cf7b3ca1e5d6b55d97bc313d9e32693c51f0"


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _tier_of(env: Any) -> dict[str, str]:
    from ..eval.fund_trace import producer_roles

    return {str(k): v for k, v in producer_roles(env.system).items()}


# --- jobs ---


def round_jobs(entries: Sequence[Any], horizon: int = L.HORIZON) -> list[dict]:
    out = []
    for e in entries:
        j = D._job(e, horizon, "round_c")
        out.append(j | {"driver": "s3rule", "round": "C", "beta": 0.0,
                        "job_id": f"roundC:s3rule|{e.id}|{j['episode']}"})
    return out


def jobs12(n: int | None = None, horizon: int = L.HORIZON) -> list[dict]:
    """EXP-0169's 12-producer round 2 world-episodes (83), played by `s2` with the rule."""
    from ..eval import rb_teacher_read as tr

    js = [j | {"job_id": f"acc12:s2rule|{j['world']}|{j['episode']}", "kind": "acc12", "size": 12, "part": "T",
               "regime": "shocked" if "shocked" in j["world"] else "calm",
               "family": next((f for f in ("ws_wide", "ws_loaded", "sparse_wide") if f in j["world"]), "ws_loaded")}
          for j in L.train_jobs(2, dg.BETAS[2], None, tr.combination(), None, horizon)]
    return js[:n] if n else js


def _rec_path(out: Path, job: Mapping[str, Any], sub: str = "rC") -> Path:
    safe = job["job_id"].replace("|", "_").replace(":", "_")
    return Path(out) / "records" / sub / f"{safe}.pkl.gz"


def save_accept(path: Path, acc: Mapping[str, np.ndarray]) -> None:
    """A rollout's accept rows in a file of their own (`rb_dagger.save_records` keeps the producer and orderer kinds
    only)."""
    import gzip
    import pickle

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wb") as fh:
        pickle.dump({"format": "rb-accept-rows-v1", "x": acc["x"], "y": acc["y"], "tier": acc["tier"]}, fh,
                    protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def load_accept(path: Path) -> dict[str, np.ndarray]:
    import gzip
    import pickle

    with gzip.open(path, "rb") as fh:
        d = pickle.load(fh)
    if d.get("format") != "rb-accept-rows-v1":
        raise ValueError(f"{path}: not an accept-rows file")
    return d


# --- accept recorders ---


class RuleWithLabels:
    """The stock-net rule as the accept turn (EXP-0175's `MeasuredStockNet`: `accept_rule` and `accept_parallel` rows)
    plus, per accept turn, the head's inputs and the rule's labels on the default-accepted composites, and on the
    labelled cycles (`lab`, with the labeller `teacher` beside) the off-plan counts."""

    def __init__(self, teacher: Any = None, lab: set[int] | None = None) -> None:
        from ..eval.rb_accept12_probe import MeasuredStockNet

        self.rule = MeasuredStockNet()
        self.teacher, self.lab = teacher, lab or set()
        self.x: list[np.ndarray] = []
        self.y: list[np.ndarray] = []
        self.pid: list[str] = []
        self.offplan: list[dict[str, Any]] = []

    def __call__(self, env: Any, agent: str) -> np.ndarray:
        from ..eval.rb_teacher_offplan import TOL

        pid = env._role[agent][1]
        pa = env.system.producing_agents[pid]
        slots, x = H.bid_inputs(pa)
        self.x.append(x)
        self.y.append(H.rule_labels(pa, slots))
        self.pid += [pid] * len(slots)
        c = int(env.system.cycle_counter)
        if self.teacher is not None and c in self.lab:
            routed_map = getattr(self.teacher, "routed", {})
            n = {"bids": 0, "routed": 0, "off_plan": 0, "off_plan_composite": 0, "unrouted": 0}
            for b in pa.turn_lists().bids:
                n["bids"] += 1
                o = env.system.orders.get(b.order_id)
                routed = routed_map.get((c, o.id)) if o is not None else None
                if routed is None:
                    n["unrouted"] += 1
                    continue
                n["routed"] += 1
                if b.quantity > routed.get(pid, 0) + TOL:
                    n["off_plan"] += 1
                    n["off_plan_composite"] += int(b.is_composite())
            self.offplan.append({"cycle": c, "producer": pid} | n)
        return self.rule(env, agent)

    def accept_rows(self, tiers: Mapping[str, str]) -> dict[str, Any]:
        x = np.concatenate(self.x, 0) if self.x else np.zeros((0, H.N_IN), np.float32)
        y = np.concatenate(self.y, 0) if self.y else np.zeros(0, np.float32)
        return {"x": x.astype(np.float32), "y": y.astype(np.float32),
                "tier": np.asarray([tiers.get(p, "unknown") for p in self.pid])}

    def tables(self) -> dict[str, list[dict[str, Any]]]:
        out = {"accept_rule": [dict(r, seq=i) for i, r in enumerate(self.rule.rows)],
               "accept_parallel": [dict(r, seq=i) for i, r in enumerate(self.rule.parallel)]}
        if self.offplan:
            out["accept_offplan"] = [dict(r, seq=i) for i, r in enumerate(self.offplan)]
        return {k: v for k, v in out.items() if v}


def _by_tier(rows: Sequence[Mapping[str, Any]], tiers: Mapping[str, str], keys: Sequence[str]
             ) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        t = out.setdefault(tiers.get(r["producer"], "unknown"), {k: 0 for k in keys})
        for k in keys:
            t[k] += int(r[k])
    return out


# --- the rollouts ---


def record_c(args: tuple[dict, str]) -> dict[str, Any]:
    """`rb_dagger_42b.record_b` (copied: that module is frozen by EXP-0173) for round C: `s3` drives with the stock-net
    rule as its acceptance (`RuleWithLabels`), the labelled cycles of round B; accept rows on every cycle."""
    import math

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
    lab = set(B.labelled_cycles(job["job_id"], int(job["horizon"])))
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
        prod, order, _default = A.decode_policies(A.ToggleDecode(DECODE), intent)(sp, so)
        accept = RuleWithLabels(teacher, lab)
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
        arm = "roundC:s3rule"
        row = tr._row(job | {"arm": arm}, stats, float(sum(u.values()) if isinstance(u, dict) else u),
                      time.perf_counter() - t0, probe, capacity)
        tiers = _tier_of(env)
    acc = accept.accept_rows(tiers)
    dg.save_records(_rec_path(Path(out), job), {"producer": prod_recs, "orderer": orde_recs})
    save_accept(_rec_path(Path(out), job, "rC_accept"), acc)
    eid = erec.episode_id(DATASET, job["job_id"])
    work = Path(out) / "event_work" / str(eid)
    rr.write_job(work, eid, rr.job_tables(envs[-1], dataset=DATASET, job_key=job["job_id"], arm=arm,
                                          world=job["world"], world_seed=int(job["entry"]["world_seed"]),
                                          seed=int(job["episode"]), horizon=int(job["horizon"]),
                                          seconds=float(row.get("seconds") or 0.0)),
                 {"label_decision": labels, "decision_intent": intent} | accept.tables())
    solves = [{"cycle": int(x["cycle"]), "seconds": round(float(x["seconds"]), 3)} for x in teacher.solves]
    return dict(row) | {"job_id": job["job_id"], "driver": "s3rule", "labelled_cycles": len(lab),
                        "offset": D.offset(job["job_id"], SPACING),
                        "records": {"producer": len(prod_recs), "orderer": len(orde_recs),
                                    "accept": int(len(acc["y"]))},
                        "accept_declines": int(acc["y"].sum()),
                        "parallel_by_tier": _by_tier(accept.rule.parallel, tiers,
                                                     ("composites", "rule", "parallel", "differ")),
                        "offplan_by_tier": _by_tier(accept.offplan, tiers,
                                                    ("bids", "routed", "off_plan", "off_plan_composite", "unrouted")),
                        "labeller": {"solves": len(solves), "solve_s": round(sum(solve_wall.values()), 3)},
                        "solves": solves, "es_episode_id": str(eid), "es_work": str(work)}


def record_12(args: tuple[dict, str]) -> dict[str, Any]:
    """`s2` with the rule on a 12-producer training world-episode, on amendment 2's play path (EXP-0175's, labels off):
    accept rows on every cycle, saved as a record file; the rule's tables in the job's work directory."""
    from ..eval.events import driver_tables, store
    from ..eval.rb_accept12_probe import _accept_replaced

    job, out = args
    rec = RuleWithLabels()
    with A2.own_state_heads(), _accept_replaced(rec):
        A.DATASET = DATASET
        row = A.play_labelled((job, str(REPO / S2), DECODE, out, "acc12", False))
    tiers = _tier_of(rec.rule.env)
    acc = rec.accept_rows(tiers)
    save_accept(_rec_path(Path(out), job, "r12_accept"), acc)
    w = store.SegmentWriter(Path(row["es_work"]))
    driver_tables.write(w, int(row["es_episode_id"]), rec.tables())
    w.close()
    return dict(row) | {"job_id": job["job_id"], "records": {"accept": int(len(acc["y"]))},
                        "accept_declines": int(acc["y"].sum()),
                        "parallel_by_tier": _by_tier(rec.rule.parallel, tiers,
                                                     ("composites", "rule", "parallel", "differ"))}


# --- plays ---


def play5(args: tuple[dict, str, str, str, str]) -> dict[str, Any]:
    """A student play with `acc:exp` and its accept head (`StudentAccept`); the head's declines in `accept_head`."""
    from ..eval.events import driver_tables, store
    from ..eval.rb_accept12_probe import _accept_replaced

    job, models, head_path, out, group = args
    pol = H.StudentAccept(H.load_head(head_path))
    with A2.own_state_heads(), _accept_replaced(pol):
        A.DATASET = DATASET
        row = A.play_labelled((job, models, DECODE, out, group, False))
    if pol.rows:
        w = store.SegmentWriter(Path(row["es_work"]))
        driver_tables.write(w, int(row["es_episode_id"]), {"accept_head": [dict(r, seq=i)
                                                                           for i, r in enumerate(pol.rows)]})
        w.close()
    return row | {"group": group, "models": Path(models).stem,
                  "head_declines": int(sum(r["declined"] for r in pol.rows)),
                  "head_composites": int(sum(r["composites"] for r in pol.rows))}


# --- the fit ---


def aggregate_c(f12: Sequence[tuple[str, Path]], f42: Sequence[tuple[str, Path]], held: set[str]
                ) -> tuple[dict[str, list], dict[str, list], dict[str, list], dict[str, Any]]:
    """(train, held, held42, counts): the 42-producer orderer training records capped at `ORDERER_CAP_42` of the
    orderer sample by a fixed stride over their job-order index (two passes: counts, then the kept records); the
    42-producer producer records whole; the 12-producer records thinned to the sample less the 42 ones."""
    n_or = 0
    for w, p in f42:  # first pass: the 42-producer orderer training records, in job order
        if w not in held:
            n_or += len(dg.load_records(p)["orderer"])
    cap = int(ORDERER_CAP_42 * dg.SAMPLE["orderer"])
    keep = set(dg.stride(n_or, cap))
    train42: dict[str, list] = {"producer": [], "orderer": []}
    hold42: dict[str, list] = {"producer": [], "orderer": []}
    i = 0
    for w, p in f42:
        r = dg.load_records(p)
        if w in held:
            for k in hold42:
                hold42[k] += r[k]
            continue
        train42["producer"] += r["producer"]
        for x in r["orderer"]:
            if i in keep:
                train42["orderer"].append(x)
            i += 1
        del r
    saved = dict(dg.SAMPLE)
    dg.SAMPLE.update({k: max(0, saved[k] - len(train42[k])) for k in saved})
    try:
        train, hold, counts = dg.aggregate(list(f12), held)
    finally:
        dg.SAMPLE.update(saved)
    for k in train:
        train[k] += train42[k]
        hold[k] += hold42[k]
    counts["rounds_42"] = {"train": {k: len(v) for k, v in train42.items()},
                           "held": {k: len(v) for k, v in hold42.items()},
                           "orderer_before_cap": n_or, "orderer_cap": cap}
    counts["share_42_in_training"] = {k: round(len(train42[k]) / max(1, len(train[k])), 4) for k in train}
    return train, hold, hold42, counts


def fit_level_c(sp: Any, so: Any, train: Mapping[str, list], held: Mapping[str, list], held42: Mapping[str, list],
                epochs_dir: Path, seed: int = 0) -> dict:
    """`rb_dagger_level.fit_level` (copied: that module is frozen) with the epoch chosen on the held 42-producer
    records (and the schedule's extension read there), every epoch's models saved under `epochs_dir`; the pooled
    held curve reported."""
    import torch

    from . import rb_dagger_offline2 as o2
    from . import rb_imitation as ri

    def losses(b: Mapping[str, list]) -> dict[str, Any]:
        return L.level_losses(sp, so, b)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    params = list(sp.parameters()) + list(so.parameters())
    opt = torch.optim.Adam(params, lr=ri.FIT["lr"])
    batch = ri.FIT["batch"]
    kinds = ("producer", "orderer")
    n = max(len(train[k]) for k in kinds)
    steps = max(1, n // batch)

    def evaluate(h: Mapping[str, list]) -> dict[str, float]:
        tot: dict[str, float] = {}
        m = max(len(h[k]) for k in kinds)
        hs = max(1, m // batch)
        with torch.no_grad():
            for s_ in range(hs):
                b = {k: h[k][s_ * len(h[k]) // hs:(s_ + 1) * len(h[k]) // hs] for k in kinds}
                for k, v in losses(b).items():
                    tot[k] = tot.get(k, 0.0) + float(v) / hs
        return tot

    def score(h: Sequence[Mapping[str, float]], e: int) -> float:
        return sum(h[e][k] / h[0][k] if h[0][k] > 0 else 1.0 for k in h[0]) / len(h[0])

    curve, heldc, held42c, offsets, states, lrs, saved = [], [], [], [], [], [], []
    stop, ep, planned = None, 0, dg.EPOCHS["first"]
    probe_fs = [f for f, _ in (held["producer"] or train["producer"])[:dg.TRUNK_PROBE]]
    h0 = o2.e_trunk_max(sp, probe_fs)
    trunk = [h0]
    t0 = time.perf_counter()
    epochs_dir.mkdir(parents=True, exist_ok=True)
    while ep < planned:
        lrs.append(ri.epoch_lr(ep, dg.EPOCHS["max"]))
        for grp in opt.param_groups:
            grp["lr"] = lrs[-1]
        idx = {k: rng.permutation(len(train[k])) for k in kinds}
        tot: dict[str, float] = {}
        probe: list = []
        for s_ in range(steps):
            b = {k: [train[k][int(i)] for i in idx[k][s_ * len(idx[k]) // steps:(s_ + 1) * len(idx[k]) // steps]]
                 for k in kinds}
            ri._SLOT_PROBE = probe
            try:
                ls = losses(b)
            finally:
                ri._SLOT_PROBE = None
            loss = sum(ls.values())
            if not getattr(loss, "requires_grad", False):
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, ri.FIT["clip"])
            opt.step()
            for k, v in ls.items():
                tot[k] = tot.get(k, 0.0) + float(v.detach()) / steps
        curve.append(tot)
        offsets.append(ri.slot_stats(probe)[0])
        states.append({"producer": {k: v.detach().clone() for k, v in sp.state_dict().items()},
                       "orderer": {k: v.detach().clone() for k, v in so.state_dict().items()}})
        saved.append(A2.save_level(epochs_dir / f"s5_e{len(states)}.pt", sp, so))
        stop = ri.diverged(curve, offsets)
        trunk.append(o2.e_trunk_max(sp, probe_fs))
        if stop is None and h0 > 0 and trunk[-1] > dg.TRUNK_STOP * h0:
            stop = {"epoch": len(curve), "trunk": True, "max_h": trunk[-1], "max_h_start": h0}
        if stop is not None:
            break
        heldc.append(evaluate(held))
        held42c.append(evaluate(held42))
        ep += 1
        if ep == planned and planned < dg.EPOCHS["max"] and len(held42c) >= 2 and \
                score(held42c, -2) - score(held42c, -1) > dg.EPOCHS["fall"] * score(held42c, -2):
            planned = min(dg.EPOCHS["max"], planned + dg.EPOCHS["more"])
    pick = ri.played_epoch(held42c) if held42c and stop is None else len(states) - 1
    sp.load_state_dict(states[pick]["producer"])
    so.load_state_dict(states[pick]["orderer"])
    return {"epochs": len(curve), "played_epoch": pick + 1, "chosen_on": "held 42-producer records", "curve": curve,
            "heldout_curve": heldc, "heldout42_curve": held42c, "epoch_lr": lrs, "epoch_sha256": saved,
            "slot_offset_median": offsets, "diverged": stop, "trunk_max_h": trunk, "steps_per_epoch": steps,
            "decisions": {k: len(train[k]) for k in kinds}, "heldout_decisions": {k: len(held[k]) for k in kinds},
            "heldout42_decisions": {k: len(held42[k]) for k in kinds}, "seconds": round(time.perf_counter() - t0, 1)}


def accept_sets(files_c: Sequence[tuple[str, Path]], files_12: Sequence[tuple[str, Path]], held42: set[str],
                held12: set[str]) -> dict[str, Any]:
    """(train, held 42, held 12) accept rows: round C's training worlds and the 12-producer worlds not held at 12 train;
    round C's held worlds choose the epoch; the held 12-producer worlds reported."""
    tr_, h42, h12 = [], [], []
    for w, p in files_c:
        (h42 if w in held42 else tr_).append(load_accept(p))
    for w, p in files_12:
        (h12 if w in held12 else tr_).append(load_accept(p))
    def tiers(parts: Sequence[Mapping[str, np.ndarray]]) -> np.ndarray:
        ts = [p["tier"] for p in parts if len(p["tier"])]
        return np.concatenate(ts, 0) if ts else np.zeros(0, dtype=str)

    return {"train": H.stack_rows(tr_), "held42": H.stack_rows(h42), "held12": H.stack_rows(h12),
            "held42_tier": tiers(h42), "held12_tier": tiers(h12)}


def head_against_rule(head: Any, x: np.ndarray, y: np.ndarray, tier: np.ndarray) -> dict[str, Any]:
    """The played head's agreement with the rule's labels and both decline rates, overall and per supplier tier
    (reported, never deciding; the superviser)."""
    if not len(x):
        return {"rows": 0}
    d = H.head_declines(head, x)
    lab = y > 0.5

    def cell(m: np.ndarray) -> dict[str, Any]:
        return {"rows": int(m.sum()), "agree": float((d[m] == lab[m]).mean()), "rule_decline": float(lab[m].mean()),
                "head_decline": float(d[m].mean())}

    return cell(np.ones(len(d), bool)) | {"by_tier": {str(t): cell(tier == t) for t in sorted(set(tier.tolist()))}}


# --- readings ---


def _query(con: Any, name: str) -> list[dict[str, Any]]:
    from ..eval.events import store

    sql = (Path(store.__file__).parent / "analyses" / name).read_text().rstrip().rstrip(";")
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def _sum_by_tier(rows: Sequence[Mapping[str, Any]], keys: Sequence[str], pick: Any = None) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        if pick is not None and not pick(r):
            continue
        t = out.setdefault(str(r["tier"]), {k: 0 for k in keys})
        for k in keys:
            t[k] += int(r[k] or 0)
    return out


def event_readings(con: Any, rollout_ids: set[int], rows_c: Sequence[Mapping[str, Any]]) -> tuple[dict, list[str]]:
    """From the dataset (the events-first rule): the prediction (round C's `ws_wide` intermediate `level_mean`), the
    parallel input's disagreement and the off-plan share per tier over round C's rollouts, each checked against the
    rows' own counts (a difference = `invalid`)."""
    problems: list[str] = []
    lev = [r for r in _query(con, "label_levels_by_tier.sql") if str(r["arm"]).startswith("roundC")]
    cell = [r for r in lev if r["family"] == PREDICTION["family"] and r["tier"] == PREDICTION["tier"]]
    mean = float(cell[0]["level_mean"]) if cell else None
    pred = {"cell": f"{PREDICTION['family']} {PREDICTION['tier']}", "level_mean": mean, "above": PREDICTION["above"],
            "holds": None if mean is None else mean > PREDICTION["above"],
            "by_cell": {f"{r['family']}|{r['tier']}": {"level_mean": r["level_mean"], "labels": r["labels"],
                                                      "positive_mean": r["positive_mean"]} for r in lev}}
    in_c = (lambda r: int(r["episode_id"]) in rollout_ids)
    par = _sum_by_tier(_query(con, "accept_parallel_by_tier.sql"), ("composites", "rule", "parallel", "differ"), in_c)
    off = _sum_by_tier(_query(con, "accept_offplan_by_tier.sql"),
                       ("bids", "routed", "off_plan", "off_plan_composite", "unrouted"), in_c)
    for name, q, key in (("accept_parallel", par, "parallel_by_tier"), ("accept_offplan", off, "offplan_by_tier")):
        py: dict[str, dict[str, int]] = {}
        for r in rows_c:
            for t, v in (r.get(key) or {}).items():
                c = py.setdefault(t, {k: 0 for k in v})
                for k in v:
                    c[k] += int(v[k])
        if json.dumps(py, sort_keys=True) != json.dumps(q, sort_keys=True):
            problems.append(f"{name}: the query differs from the rows")
    share = {t: (v["differ"] / v["composites"] if v["composites"] else None) for t, v in par.items()}
    offs = {t: (v["off_plan"] / v["routed"] if v["routed"] else None) for t, v in off.items()}
    return {"prediction": pred,
            "parallel": {"by_tier": par, "differ_share": share, "line": PARALLEL_LINE,
                         "above_line": sorted(t for t, s in share.items() if s is not None and s > PARALLEL_LINE)},
            "offplan": {"by_tier": off, "share_of_routed": offs}}, problems


def head_check(con: Any, plays: Sequence[Mapping[str, Any]]) -> list[str]:
    """`accept_head_by_episode.sql` against each play's `head_composites` / `head_declines`, keyed by episode id."""
    q = {int(r["episode_id"]): r for r in _query(con, "accept_head_by_episode.sql")}
    out = []
    for r in plays:
        e = int(r["es_episode_id"])
        got = q.get(e)
        want = (int(r.get("head_composites", 0)), int(r.get("head_declines", 0)))
        have = (int(got["composites"]), int(got["declined"])) if got else (0, 0)
        if want != have:
            out.append(f"accept_head {r.get('play_key')}: query {have} != row {want}")
    return out + [f"accept_head on an episode with no play row: {e}" for e in sorted(set(q) - {int(r["es_episode_id"])
                                                                                                 for r in plays})]


# --- size ---


def memory_estimate(pr: Mapping[str, Any]) -> dict[str, Any]:
    """Round C's level-fit peak from round B's measured 11.7 GB scaled by the records the fit holds, each weighted by its
    rows (a 42-producer record holds `rb_dagger_42.ROW_RATIO` x a 12-producer one's): round B's training and held counts
    (`fits/s4.json`), round C's records per rollout taken equal to round B's on the same world-episodes (its rows), the
    42-producer producer training records whole, the orderer ones capped, the held ones whole over three rounds."""
    fb = json.loads((REPO / ROUND_B_FIT).read_text())
    c42 = fb["counts"]["round_a"]  # rounds A and B at 42 (the key keeps EXP-0172's name)
    held42 = dg.heldout_worlds([{"world": str(e.id)} for e in D.worlds()["round"]])
    add = {"train": {"producer": 0, "orderer": 0}, "held": {"producer": 0, "orderer": 0}}
    for r in dg._read(REPO / ROUND_B_ROWS):
        part = "held" if r["world"] in held42 else "train"
        for k in ("producer", "orderer"):
            add[part][k] += int(r["records"][k])
    rr = D.ROW_RATIO

    def units(n_train: Mapping[str, int], n42_train: Mapping[str, int], n_held: Mapping[str, int],
              n42_held: Mapping[str, int]) -> float:
        return sum((n_train[k] - n42_train[k]) + rr[k] * n42_train[k] + (n_held[k] - n42_held[k]) + rr[k] * n42_held[k]
                   for k in ("producer", "orderer"))

    b = units(fb["decisions"], c42["train"], fb["heldout_decisions"], c42["held"])
    tr42 = {"producer": c42["train"]["producer"] + add["train"]["producer"],
            "orderer": min(int(ORDERER_CAP_42 * dg.SAMPLE["orderer"]),
                           c42["train"]["orderer"] + add["train"]["orderer"])}
    h42 = {k: c42["held"][k] + add["held"][k] for k in ("producer", "orderer")}
    held_all = {k: fb["heldout_decisions"][k] + add["held"][k] for k in ("producer", "orderer")}
    c = units(dict(dg.SAMPLE), tr42, held_all, h42)
    peak = pr["level_fit_peak_mb"] * c / b
    return {"peak_mb": round(peak), "round_b_mb": pr["level_fit_peak_mb"], "ratio": round(c / b, 4),
            "line_mb": MEMORY_LINE_MB, "under_line": peak <= MEMORY_LINE_MB,
            "records_42": {"train": tr42, "held": h42}, "round_b_42": c42,
            "fallback": "a fit killed by memory: fit_killed (exit 11), the superviser's ccx33 fit-only resume"}



def prices() -> dict[str, Any]:
    rb = {r["job_id"].split("|", 1)[1]: float(r["seconds"]) for r in dg._read(REPO / ROUND_B_ROWS)}
    s175 = [float(r["seconds"]) for r in dg._read(REPO / EXP0175_ROWS) if r["arm"] == "stocknet"]
    fit_b = json.loads((REPO / ROUND_B_FIT).read_text())
    return {"round_b_s": rb, "stocknet12_max_s": max(s175), "level_fit_wall_s": float(fit_b["wall_s"]),
            "level_fit_peak_mb": float(fit_b["peak_rss_mb"]),
            "s3_play_s": {k: max(float(r["seconds"]) for r in B.s3_rows(k).values()) for k in ("gate", "v42", "v12")}}


def size_plan(type_: str = "ccx23", accept_rows: int = ACCEPT_ROWS_EST) -> dict[str, Any]:
    from ..eval import rb_transfer42_read as T

    w = TYPES[type_]
    f = STOP_FACTOR
    pr = prices()
    rj = round_jobs(D.worlds()["round"])
    missing = [j["job_id"] for j in rj if j["job_id"].split("|", 1)[1] not in pr["round_b_s"]]
    if missing:
        raise ValueError(f"no round-B seconds for {missing}")
    roll = [f * (pr["round_b_s"][j["job_id"].split("|", 1)[1]] * RULE_OVERHEAD + T.RECORD_42_S) for j in rj]
    r12 = [f * (pr["stocknet12_max_s"] + L.RECORD_S)] * len(jobs12())
    n_files = D.N12_FILES + 32 + 16 + 16
    loads = f * 2 * n_files * LOAD_PASS_S
    fit = f * pr["level_fit_wall_s"]
    afit = f * ACCEPT_FIT_S_PER_ROW_EPOCH * accept_rows * H.FIT["epochs"]
    p42 = f * (max(pr["s3_play_s"]["gate"], pr["s3_play_s"]["v42"]) * RULE_OVERHEAD + T.RECORD_42_S)
    p12 = f * (pr["stocknet12_max_s"] + L.RECORD_S)
    plays = [p42] * (4 + 9) + [p12] * 28
    work = (max((sum(roll) + sum(r12)) / w, max(roll)) + loads + fit + afit + max(sum(plays) / w, max(plays)))
    est = (work + SETUP_S) * w / 3600
    guard = f * est
    mem = memory_estimate(pr)
    return {"run": guard <= ALLOWANCE and mem["under_line"], "type": type_, "workers": w,
            "estimate_vcpu_h": round(est, 3),
            "guard_vcpu_h": round(guard, 3), "work_s": round(work), "stop_s": int(f * work), "allowance": ALLOWANCE,
            "parts_s": {"rollouts_42": round(sum(roll)), "longest_42": round(max(roll)), "rollouts_12": round(sum(r12)),
                        "loads": round(loads), "level_fit": round(fit), "accept_fit": round(afit),
                        "plays": round(sum(plays))},
            "accept_rows": accept_rows, "accept_fit_s_per_row_epoch": ACCEPT_FIT_S_PER_ROW_EPOCH,
            "memory": mem,
            "rule": "DIAGNOSTICS 61: each class at its measured seconds x 1.5; guard = 1.5 x estimate"}


# --- run ---


def _phase(out: Path, name: str) -> None:
    """The phase the run is in, for the job script (a kill inside a fit is named `fit_killed`)."""
    tmp = out / "phase.json.tmp"
    tmp.write_text(json.dumps({"phase": name, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
    tmp.replace(out / "phase.json")



def run(out: Path, records_r0: Path, records_r12: Path, records_a: Path, records_b: Path, sizes: Mapping[str, Any],
        workers: int, source_commit: str, dry: bool, horizon: int = L.HORIZON,
        filt: Mapping[str, int | None] | None = None) -> int:
    import gc

    from ..eval import rb_transfer42_read as T
    from ..eval.events import driver_tables, store
    from ..eval.events import rb_record as rr

    filt = dict(filt or {})
    out.mkdir(parents=True, exist_ok=True)
    stamps = {"start": time.time()}
    segs = rr.Segments(out / "events", DATASET)
    doc: dict[str, Any] = {"format": FORMAT, "dry_run": dry, "source_commit": source_commit, "sizes": dict(sizes),
                           "prereg_sha256": PREREG_SHA256}
    row_files = ("round_c_rows.jsonl", "acc12_rows.jsonl", "gate_rows.jsonl", "v42_rows.jsonl", "v12_rows.jsonl")

    def sweep() -> None:
        pend = [(int(r["es_episode_id"]), Path(r["es_work"])) for f in row_files for r in dg._read(out / f)
                if Path(r.get("es_work", "")).exists()]
        if pend:
            segs.close(pend)

    def write(d: Mapping[str, Any]) -> None:
        sweep()
        man = segs.finish(source_commit)
        con = store.connect()
        ver = list(store.verify(con, out / "events" / "dataset", man) or [])
        store.attach_views(con, str(out / "events" / "dataset"))
        have = {int(x[0]) for x in con.execute("SELECT episode_id FROM episodes").fetchall()}
        ver += [f"row {r.get('job_id') or r.get('play_key')}: episode not in the dataset"
                for f in row_files for r in dg._read(out / f) if int(r["es_episode_id"]) not in have]
        d = dict(d)
        rows_c = dg._read(out / "round_c_rows.jsonl")
        if rows_c:
            driver_tables.attach_views(con, str(out / "events" / "dataset"))
            ev, bad = event_readings(con, {int(r["es_episode_id"]) for r in rows_c}, rows_c)
            d["round_c_events"] = ev
            ver += bad
        plays = [r for f in row_files[2:] for r in dg._read(out / f)]
        if plays:
            driver_tables.attach_views(con, str(out / "events" / "dataset"))
            ver += head_check(con, plays)
        d["events"] = {"manifest_sha256": store.manifest_sha256(man), "verify": ver or "MATCH"}
        if ver:
            d |= {"status": "invalid", "invalid": list(d.get("invalid") or []) + [f"dataset: {x}" for x in ver]}
        (out / "reading.json").write_text(json.dumps(d | {"seconds": {k: round(v - stamps["start"], 1)
                                                                       for k, v in stamps.items()}},
                                                     indent=1, sort_keys=True, default=str) + "\n")

    def close(r: Mapping[str, Any]) -> None:
        segs.close([(int(r["es_episode_id"]), Path(r["es_work"]))])

    def pooled(fn: Any, items: Sequence[Any], key_of: Any, path: Path, row_key: str) -> list[dict]:
        done = {r[row_key] for r in dg._read(path)}
        B.pool_append(fn, [x for x in items if key_of(x) not in done], workers, path, close)
        return dg._read(path)

    sweep()
    _phase(out, "rollouts")
    # round C and the 12-producer accept rollouts (one pool each; round C first, the longest)
    ws = D.worlds()
    n = filt.get("worlds") or 16
    rj = round_jobs(ws["round"][:n], horizon)
    rows_c = pooled(record_c, [(j, str(out)) for j in rj], lambda x: x[0]["job_id"], out / "round_c_rows.jsonl",
                    "job_id")
    j12 = jobs12(filt.get("acc12"), horizon)
    rows_12 = pooled(record_12, [(j, str(out)) for j in j12], lambda x: x[0]["job_id"], out / "acc12_rows.jsonl",
                     "job_id")
    doc["round_c"] = {"rollouts": len(rows_c), "deaths": sorted(r["job_id"] for r in rows_c if r["dead"]),
                      "labeller": {"solves": sum(r["labeller"]["solves"] for r in rows_c),
                                   "solve_s": round(sum(r["labeller"]["solve_s"] for r in rows_c), 1)},
                      "records": {k: sum(r["records"][k] for r in rows_c) for k in ("producer", "orderer", "accept")},
                      "accept_declines": sum(r["accept_declines"] for r in rows_c)}
    doc["acc12"] = {"rollouts": len(rows_12), "deaths": sorted(r["job_id"] for r in rows_12 if r["dead"]),
                    "accept_rows": sum(r["records"]["accept"] for r in rows_12),
                    "accept_declines": sum(r["accept_declines"] for r in rows_12)}
    stamps["rollouts"] = time.time()
    _phase(out, "level_fit")
    # the fits
    f12 = D.files12(records_r0, records_r12)
    a_jobs = D.round_jobs(ws["round"][:n] if filt.get("worlds") else ws["round"], SPACING, horizon)
    b_jobs = B.round_jobs(ws["round"][:n] if filt.get("worlds") else ws["round"], horizon)
    f42 = [(j["world"], records_a / D._rec_path(Path("."), j).name) for j in a_jobs
           if (records_a / D._rec_path(Path("."), j).name).exists()] + \
        [(j["world"], records_b / B._rec_path(Path("."), j).name) for j in b_jobs
         if (records_b / B._rec_path(Path("."), j).name).exists()] + \
        [(j["world"], _rec_path(out, j)) for j in rj]
    if filt.get("worlds"):
        keep = sorted({w for w, _p, _d in f12})[:2]
        f12 = [x for x in f12 if x[0] in keep]
    held42 = dg.heldout_worlds([{"world": str(e.id)} for e in ws["round"]])
    held12 = dg.heldout_worlds([{"world": w} for w, _p, _d in f12])
    held = held12 | held42
    mp, hp = out / "models" / "s5.pt", out / "models" / "s5_accept.pt"
    fits = out / "fits"
    fits.mkdir(parents=True, exist_ok=True)
    if not mp.exists():
        t0 = time.time()
        with A2.own_state_heads():
            sp, so = A2.load_level(str(REPO / S3))
            train, hold, hold42, counts = aggregate_c([(w, p) for w, p, _d in f12], f42, held)
            fr = fit_level_c(sp, so, train, hold, hold42, out / "models" / "epochs") | {
                "counts": counts, "warm": S3, "wall_s": round(time.time() - t0, 1), "peak_rss_mb": B._peak_rss_mb()}
            fr["models_sha256"] = A2.save_level(mp, sp, so)
        (fits / "s5.json").write_text(json.dumps(fr, indent=1, sort_keys=True, default=str) + "\n")
        del train, hold, hold42
        gc.collect()
    fr = json.loads((fits / "s5.json").read_text())
    doc["fit"] = fr
    stamps["level_fit"] = time.time()
    _phase(out, "accept_fit")
    if not hp.exists():
        sets = accept_sets([(j["world"], _rec_path(out, j, "rC_accept")) for j in rj],
                           [(j["world"], _rec_path(out, j, "r12_accept")) for j in j12], held42, held12)
        head = H.make_head()
        fa = H.fit_accept(head, sets["train"], sets["held42"], out / "models" / "accept_epochs")
        fa["held42_against_rule"] = head_against_rule(head, *sets["held42"], sets["held42_tier"])
        fa["held12"] = head_against_rule(head, *sets["held12"], sets["held12_tier"])
        fa["peak_rss_mb"] = B._peak_rss_mb()
        fa["sha256"] = H.save_head(hp, head)
        (fits / "s5_accept.json").write_text(json.dumps(fa, indent=1, sort_keys=True, default=str) + "\n")
    doc["accept_fit"] = json.loads((fits / "s5_accept.json").read_text())
    stamps["accept_fit"] = time.time()
    if fr["diverged"]:
        write(doc | {"status": "stopped", "stop": "s5 diverged"})
        return 3
    # the gate
    _phase(out, "gate")
    gj = [D._job(e, horizon, "gate") for e in ws["gate"]][:filt.get("gate") or 4]
    items = [(j, str(mp), str(hp), str(out), "gate_s5") for j in gj]
    rows_g = pooled(play5, items, lambda x: D.play_key(x[4], x[1], x[0]), out / "gate_rows.jsonl", "play_key")
    g = B.gate_reading({L._key(r): r for r in rows_g}, B.s3_rows("gate"), len(gj))
    doc["gate"] = g
    stamps["gate"] = time.time()
    if not g["continue"] and not dry:
        write(doc | {"status": "stopped", "stop": "no_convergence"})
        return 3
    # the V reads
    _phase(out, "reads")
    v42 = [j for j in T.jobs(horizon) if j["stack"] == "s2"][:filt.get("v42") or 9]
    rows_42 = {L._key(r): r for r in pooled(play5, [(j, str(mp), str(hp), str(out), "v42") for j in v42],
                                            lambda x: D.play_key(x[4], x[1], x[0]), out / "v42_rows.jsonl",
                                            "play_key")}
    v12 = L.v12_jobs(filt.get("v12"), horizon)
    rows_12v = {L._key(r): r for r in pooled(play5, [(j, str(mp), str(hp), str(out), "v12") for j in v12],
                                             lambda x: D.play_key(x[4], x[1], x[0]), out / "v12_rows.jsonl",
                                             "play_key")}
    s2_12 = {L._key(r): r for r in dg._read(REPO / D.S2_V12)}
    doc |= {"status": "valid", "v42": D.v42_reading(rows_42, D.v42_refs() | {"s3": B.s3_rows("v42")}, len(v42)),
            "v12": D.v12_reading(rows_12v, s2_12), "v12_against_s3": D.v12_reading(rows_12v, B.s3_rows("v12")),
            "full_orders_42": {"s5": B.full_share(rows_42), "s3": B.full_share(B.s3_rows("v42"))},
            "head_in_reads": {k: {"composites": sum(r["head_composites"] for r in rs.values()),
                                  "declined": sum(r["head_declines"] for r in rs.values())}
                              for k, rs in (("v42", rows_42), ("v12", rows_12v))}}
    stamps["end"] = time.time()
    write(doc)
    return 0 if doc["status"] == "valid" else 2


def recompute(out: Path) -> int:
    """The gate and the reads rebuilt from the rows; the event readings re-run over the dataset: MATCH 0 / MISMATCH
    2."""
    from ..eval.events import driver_tables, store

    old = json.loads((out / "reading.json").read_text())
    new: dict[str, Any] = {}
    if "gate" in old:
        rows_g = {L._key(r): r for r in dg._read(out / "gate_rows.jsonl")}
        new["gate"] = B.gate_reading(rows_g, B.s3_rows("gate"), old["gate"]["world_episodes"] if old.get("dry_run")
                                     else 4)
    if "v42" in old:
        rows = {L._key(r): r for r in dg._read(out / "v42_rows.jsonl")}
        new["v42"] = D.v42_reading(rows, D.v42_refs() | {"s3": B.s3_rows("v42")}, len(rows) if old.get("dry_run")
                                   else 9)
    if "v12" in old:
        rows = {L._key(r): r for r in dg._read(out / "v12_rows.jsonl")}
        new["v12"] = D.v12_reading(rows, {L._key(r): r for r in dg._read(REPO / D.S2_V12)})
    if "round_c_events" in old:
        con = store.connect()
        store.attach_views(con, str(out / "events" / "dataset"))
        driver_tables.attach_views(con, str(out / "events" / "dataset"))
        rows_c = dg._read(out / "round_c_rows.jsonl")
        new["round_c_events"], _bad = event_readings(con, {int(r["es_episode_id"]) for r in rows_c}, rows_c)
    diff = [k for k in new if json.dumps(new[k], sort_keys=True, default=str) !=
            json.dumps(old.get(k), sort_keys=True, default=str)]
    print("MATCH" if not diff else f"MISMATCH {diff}")
    return 0 if not diff else 2


# --- pre-registration ---


def document() -> dict[str, Any]:
    from ..eval import rb_accept12_probe as P
    from ..eval import stock_net_accept, stock_net_parallel
    from ..eval.events import driver_tables

    src = Path(__file__).read_text().splitlines()
    body = "\n".join(x for x in src if not x.startswith("PREREG_SHA256 = "))
    ws = D.worlds()
    an = Path(driver_tables.__file__).parent / "analyses"
    return json.loads(json.dumps({
        "format": "rb-prereg-dagger-42c-v1", "driver": DRIVER, "ruling": "rebuild ruling 77 items 4-6 (the director; "
                                                                         "the superviser's (1a)-(1c), (2), (3))",
        "method": __doc__, "round_worlds": [str(e.id) for e in ws["round"]],
        "gate_worlds": [str(e.id) for e in ws["gate"]],
        "dense_to": DENSE_TO, "spacing": SPACING, "decode": DECODE, "s3_gate_sum": B.S3_GATE_SUM,
        "orderer_cap_42": ORDERER_CAP_42, "parallel_line": PARALLEL_LINE, "prediction": PREDICTION,
        "rule_overhead": RULE_OVERHEAD, "memory_line_mb": MEMORY_LINE_MB, "accept_fit_s_per_row_epoch": ACCEPT_FIT_S_PER_ROW_EPOCH,
        "accept_head": {"n_in": H.N_IN, "hidden": H.HIDDEN, "start_bias": H.START_BIAS, "clip": H.CLIP, "fit": H.FIT},
        "allowance_vcpu_h": ALLOWANCE, "setup_s": SETUP_S, "stop_factor": STOP_FACTOR, "dataset": DATASET,
        "sample": dict(dg.SAMPLE), "line_42": D.LINE_42, "min_42": D.MIN_42, "jobs12": len(jobs12()),
        "inputs": {p: _sha(REPO / p) for p in (S3, S2, ROUND_B_ROWS, ROUND_B_FIT, EXP0175_ROWS, *B.S3_ROWS.values(),
                                                 D.S2_V12, D.EXP0170_ROWS)},
        "records": {"round_a": dict(D.RESUME_RECORDS), "round_b": dict(RECORDS_B_PIN),
                    "round0_digest": A.pinned_records_digest(), "rounds12_digest": D.R12_DIGEST},
        "pins": {"dagger42b": B.PREREG_SHA256, "dagger42_v2": D.PREREG_SHA256, "amend2": A2.PREREG_SHA256,
                 "amend1": A.PREREG_SHA256, "v1": L.PREREG_SHA256, "accept12": P.PREREG_SHA256},
        "module_sha256": {"rb_accept_head": _sha(Path(H.__file__)), "stock_net_accept": _sha(Path(
            stock_net_accept.__file__)), "stock_net_parallel": _sha(Path(stock_net_parallel.__file__)),
            "rb_accept12_probe": _sha(Path(P.__file__)),
            "driver_schema_v5": _sha(Path(driver_tables.__file__).parent / "driver_schema_v5.sql"),
            **{q: _sha(an / q) for q in ("label_levels_by_tier.sql", "accept_parallel_by_tier.sql",
                                         "accept_offplan_by_tier.sql", "accept_head_by_episode.sql")}},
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
    ap.add_argument("--records-b", default=RECORDS_B, help="EXP-0173's round-B records (outside git)")
    ap.add_argument("--accept-rows", type=int, default=ACCEPT_ROWS_EST, help="size: the accept rows the fit holds")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--type", default="ccx23", choices=tuple(TYPES))
    ap.add_argument("--source-commit", default="0" * 40)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=L.HORIZON)
    ap.add_argument("--worlds", type=int, help="dry run: the first n round world-episodes (and 2 worlds at 12)")
    ap.add_argument("--acc12", type=int, help="dry run: the first n 12-producer accept rollouts")
    ap.add_argument("--gate", type=int, help="dry run: the first n gate world-episodes")
    ap.add_argument("--v42", type=int, help="dry run: the first n V-42 world-episodes")
    ap.add_argument("--v12", type=int, help="dry run: the first n V-12 world-episodes")
    a = ap.parse_args(argv)
    if a.mode == "freeze":
        print(freeze())
        return 0
    if not a.out_dir:
        print("[dagger42c] refused: --out-dir is required", file=sys.stderr)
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

    filt = {"worlds": a.worlds, "acc12": a.acc12, "gate": a.gate, "v42": a.v42, "v12": a.v12}
    try:
        if a.mode == "recompute":
            return exit_(recompute(out))
        if not a.dry_run:
            problems = prereg_problems() + B.prereg_problems() + D.prereg_problems() + A2.prereg_problems() + \
                A.prereg_problems() + L.prereg_problems() + L.copied_problems()
            if any(v is not None for v in filt.values()) or a.horizon != L.HORIZON:
                problems.append("a filter needs --dry-run")
            if ACCEPT_FIT_S_PER_ROW_EPOCH <= 0:
                problems.append("the accept fit's measured seconds per row and epoch are not set")
            if a.mode == "run" and len(a.source_commit) != 40:
                problems.append("a real run needs a 40-hex --source-commit")
            if platform.machine() not in ("x86_64", "AMD64"):
                problems.append(f"a real run needs an x86 host, got {platform.machine()}")
            if problems:
                raise ValueError("; ".join(problems))
        if a.mode == "size":
            plan = size_plan(a.type, a.accept_rows) | {"prereg_sha256": PREREG_SHA256, "dry_run": a.dry_run}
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
        r0, r12, ra, rb = Path(a.records_r0), Path(a.records_r12), Path(a.records_a), Path(a.records_b)
        if not a.dry_run:
            f12 = D.files12(r0, r12)
            d0 = A.records_digest([x for x in f12 if x[2] in ("base", "teacher")])
            d12 = A.records_digest([x for x in f12 if x[2] in ("r1", "r2")])
            da = A.records_digest([(None, p, None) for p in sorted(ra.glob("*.pkl.gz"))])
            db = A.records_digest([(None, p, None) for p in sorted(rb.glob("*.pkl.gz"))])
            if d0 != A.pinned_records_digest() or d12 != D.R12_DIGEST or da != D.RESUME_RECORDS["digest"] or \
                    db != RECORDS_B_PIN["digest"]:
                raise ValueError(f"the kept records differ from their pinned digests ({d0[:12]}, {d12[:12]}, "
                                 f"{da[:12]}, {db[:12]})")
        return exit_(run(out, r0, r12, ra, rb, sizes, a.workers, a.source_commit, a.dry_run, a.horizon, filt))
    except ValueError as exc:
        print(f"[dagger42c] refused: {exc}", file=sys.stderr)
        return exit_(2, str(exc))
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        exit_(1, traceback.format_exc()[-2000:])
        raise


if __name__ == "__main__":
    sys.exit(main())
