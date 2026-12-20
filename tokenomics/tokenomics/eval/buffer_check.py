"""rebuild-learned-stack ruling 87, tasks 5.3 / 5.4: the buffer check (EXP-0192, play only, 12 producers): does a
floored input stock cure the cause EXP-0190 names (add-gate-v4 ruling 23, DIAGNOSTICS 72: a thin stock that follows
demand loses the orders of a rising product)?

**The arms.** `s6` on set v4's development worlds at 12 producers through the gate's job runner (`gate_cli.run_job`,
subject `candidate`, the job's config, draw key and pair as EXP-0190's), every play recorded:
- `own`: `s6` unchanged (`gate_rebuilt.play`, the original); its rows must equal EXP-0190's candidate rows;
- `buf:peak`: both composite tiers floored, F_i = `PEAK` x the largest need_i over the window;
- `buf:peak:final`, `buf:peak:mid`: the same floor on one tier;
- `buf:even`: both tiers, F_i = max(`buf:peak`'s, the shelf: sum over the declared products q of content(q, i) x S,
  S = the largest sub-order quantity routed to the producer, any product, over the window).
Plus the labeller on the shocked guard worlds, first three episodes (reported).

**The floor** (notes/5.3.md, frozen): `s6`'s decode asks max(0, L-hat_i - p_i) per input; a floored arm asks with
T_i = max(L-hat_i, F_i) in place of L-hat_i on the producers of its named tiers, nothing else changed. need_i(t) = the
input units of every bid routed to the producer in cycle t (`bid.inputs`), read at its accept turn (its own routed
sub-orders); the window at a decision of cycle t is cycles t - 14 .. t - 1 (`WINDOW`; only cycles before t: no
same-cycle need), a cycle with no routed bid counting 0; no window yet, F_i = 0. Tiers by the world's chain: `final`
= a composite producer declaring a product a consumer orders, `mid` = a composite producer declaring none; primal
producers are never floored. When the sum of T_i over a floored producer's inputs exceeds `EXPAND_AT` x its inventory
limit (limit > 0), the arm sets the expansion toggle on for that decision (the decode's accumulator unchanged; the
domain refuses as usual when no expansion is available or one runs); a decision whose sum of asks exceeds the
inventory headroom counts as cut. The floor's working (mean F_i, T_i, the share where the floor bound, expansions
pressed, cut decisions, per tier) is the driver's own (`buf_*` cells), a stopgap: EXP-0192's plays did not attach
`decision_intent` (the driver table of schema version 2, rebuild ruling 68); from EXP-0193 on every floored decision
writes its intent there with the floor and the target (`floored_policies(sink=...)`, rebuild ruling 88).

**The reading** (ruling 87, stated before the play; `reading`): the ratios are the report's own, `gate.compute_report`
on the arm's rows with EXP-0190's member rows of the same world-episodes (units after W over the hindsight baseline).
An arm clears when the shocked guard cell reads >= 0.98 and its worst-fill ratio >= 0.95. `buffer` when `buf:peak` or
`buf:even` clears; `buffer_partial` when neither clears and the better reaches 0.970; else `not_buffer`. The flag
`costs_hard_worlds` when a clearing arm falls more than 0.02 below `own` in either `ws_heavy` cell, or the calm guard
cell falls below 0.98. The tier read: `final` / `mid` / `both_needed` (only `buf:peak` clears) / `none`.

**The development read by reuse** (`--mode read`, rebuild ruling 88, EXP-0193, task 5.7; notes/5.7.md): the arm
`buf:peak` and its shock-free twins on every development world-episode of set v4 at 12 and 42, recorded with
`decision_intent`, EXP-0192's rows reused by hash, the verdict by `gate.compute_report` against EXP-0190's member rows,
admissible under three seeded checks (members with their baseline setters, `s6`, the reused rows replayed equal).
`target_clears` when the verdict has no failing clause."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from . import gate_v4_labeller as LB

DRIVER = "tokenomics.eval.buffer_check"
FORMAT = "rb-buffer-check-v1"
REPO = LB.REPO
EXP0190_EPISODES = REPO / "experiments/EXP-0190-gate-v4-report/artifacts/report/episodes.csv"
EXP0190_EPISODES_SHA256 = "8acabee34f67bb0f0b3e7eedaea002a0da7f1fa6efa4520d8cf19405fee02000"  # the reference, pinned
ARMS = ("own", "buf:peak", "buf:peak:final", "buf:peak:mid", "buf:even", "buf:peak1")
REPORTED_ONLY = ("buf:peak1",)  # ruling 87 as settled (7c401a31): the dose arm, never deciding the label
FLOORED = {"buf:peak": ("final", "mid"), "buf:peak:final": ("final",), "buf:peak:mid": ("mid",),
           "buf:even": ("final", "mid"), "buf:peak1": ("final", "mid"),
           "_copy": ()}  # test-only: the copied play with no tier floored, which must equal `own` (never a real arm)
SHELF = ("buf:even",)
WINDOW, PEAK, EXPAND_AT = 14, 2.0, 0.8
PEAK_OF = {"buf:peak1": 1.0}  # the floor's factor per arm (default `PEAK`)
CLEAR, CLEAR_FILL, PARTIAL, HARD_DROP = 0.98, 0.95, 0.970, 0.02
NAMED_WORLDS = ("dev-ws_heavy-12-calm-01", "dev-ws_heavy-12-shocked-02")
LABELLER_EPISODES = 3
LINE, STOP_FACTOR, MARGIN, SETUP_S, TAIL_S, LONGEST = 8.0, 1.5, 1.2, 240.0, 600.0, 1.8
VCPU = {"ccx23": 4, "ccx33": 8, "ccx43": 16, "ccx53": 32}
ROWS, FAILURES, CHECKS = "rows.jsonl", "failures.jsonl", "checks.jsonl"
CHECK_KINDS = ("check_member", "check_s6", "check_reuse", "check_s7")  # the reads' checks (rebuild ruling 88)
MEMBER_KIND, MEMBERS = "member", "members.jsonl"  # a sealed read's member plays (add-sealed-read-v4 D2), unrecorded
UNRECORDED_KINDS = CHECK_KINDS + (MEMBER_KIND,)
CLOSE_BATCH = 16  # finished plays merged into one event segment at a time (the parent converts serially)
SIZE = 12
LAST_STATS: dict[str, Any] = {}  # the floored play's working, read by `play` in the same worker process
LAST_INTENT: list[dict[str, Any]] = []  # the floored play's `decision_intent` rows (rebuild ruling 88), read by `play`
LAST_RECORDS: list[Any] = []  # the floored play's training records when its job asks for them (`s7`'s round)


# --- the floors ---


class Floors:
    """need_i per producer and cycle (recorded at the accept turn), the floors F_i at a decision, and the working."""

    def __init__(self, config: Any, tiers: Sequence[str], shelf: bool, peak: float = PEAK) -> None:
        sheets = {int(s.product): {int(k): int(v) for k, v in s.inputs.items()} for s in config.process_sheets}
        wanted = set()
        for c in config.consumers:
            wanted |= {int(c.product)} | {int(p) for p in c.products} | {int(p) for p, _ in c.schedule}
        self.tier: dict[str, str] = {}
        self.produces: dict[str, list[int]] = {}
        for p in config.producer_configs:
            prods = sorted(int(x) for x in p.produces)
            self.produces[str(p.id)] = prods
            if not any(sheets.get(q) for q in prods):
                continue  # primal: never floored
            self.tier[str(p.id)] = "final" if set(prods) & wanted else "mid"
        self.sheets, self.named, self.shelf, self.peak = sheets, tuple(tiers), shelf, float(peak)
        self.need: dict[str, dict[int, dict[int, int]]] = defaultdict(dict)
        self.size: dict[str, dict[int, int]] = defaultdict(dict)
        self.stats: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    def floored(self, pid: str) -> bool:
        return self.tier.get(pid) in self.named

    def record(self, pid: str, cycle: int, bids: Sequence[Any]) -> None:
        """The bids routed to `pid` in `cycle` (its accept turn): their input units and the largest quantity."""
        need: dict[int, int] = defaultdict(int)
        for b in bids:
            for i, u in b.inputs.items():
                need[int(i)] += int(u)
        self.need[pid][int(cycle)] = dict(need)
        self.size[pid][int(cycle)] = max((int(b.quantity) for b in bids), default=0)

    def window(self, cycle: int) -> range:
        return range(max(1, cycle - WINDOW), cycle)  # only cycles before `cycle`

    def floor(self, pid: str, cycle: int, i: int) -> float:
        cycles = self.window(cycle)
        peak = max((self.need[pid].get(c, {}).get(i, 0) for c in cycles), default=0)
        f = self.peak * peak
        if self.shelf:
            s = max((self.size[pid].get(c, 0) for c in cycles), default=0)
            f = max(f, float(sum(self.sheets.get(q, {}).get(i, 0) for q in self.produces[pid]) * s))
        return float(f)


def presses(binds: bool, total_target: float, limit: int) -> bool:
    """Ruling 87's 0.8 rule as settled (7c401a31): the expansion toggle is pressed only in a decision where a floor
    binds (some F_i above the head's L-hat_i), when the sum of T_i over all the producer's inputs passes 0.8 of its
    inventory limit (a limit of 0 means none)."""
    return bool(binds) and limit > 0 and total_target > EXPAND_AT * limit


def floored_policies(decode: Any, floors: Floors, accept_policy: Any, sink: list | None = None,
                     records: list | None = None) -> Any:
    """`rb_dagger_level_amend.decode_policies` (copied; the original's source pinned by a test) with the floor on the
    level target of the floored producers, the 0.8 expansion rule, and the accept turn (`accept_policy`, the student
    accept head `s6` plays with, as `rb_accept12_probe._accept_replaced` gives the original) wrapped to record
    need_i. When `sink` is a list each floored producer's decision appends its `decision_intent` row there (rebuild
    ruling 88: the driver table of schema version 2, ruling 68; the intent's keys as the original's `wanted` /
    `level_hat` / `fired`, plus `floor`, `target`, `binds` and `pressed` for the 0.8 rule); the actions are
    unchanged. When `records` is a list each floored producer's decision appends its training record there (rebuild
    ruling 88, `s7`'s round: the features with `peak14`, labels = what the arm played: the level T_i / m on each input
    row, the toggles as decoded with the 0.8 rule's press)."""

    def policies(sp: Any, so: Any, edge: Any = None, clip: Any = None) -> tuple[Any, Any, Any]:
        import torch

        from ..env.spaces import ACTION_LOGIT_BOUND as B
        from ..train import rb_dagger_level as L
        from ..train import rb_student_v2 as v2

        _p, order, _a = v2.policies(sp, so, None, clip)
        sp.eval()

        def prod(env: Any, agent: str) -> np.ndarray:
            pid = env._role[agent][1]
            f = v2.producer_features(env, pid, env.system.producer_entity_view(pid), sp)
            if clip is not None:
                clip.add("producer", sp.norm, f)
            with torch.no_grad():
                gates, raw, p, m = L.heads_batch(sp, [L._strip_copies(f, sp.copies)])
                lev = sp.level_over_m(raw).numpy().astype(np.float64) * m if raw.shape[0] else np.zeros(0)
            s = env.spec_
            top = L.ACT_TOP if s.replenish_bound == "headroom" else 1.0
            mr = float(max(1, s.max_replenish[pid]))
            act = np.zeros(s.producing_action_dim, dtype=np.float32)
            c = int(env.system.cycle_counter)
            fl = floors.floored(pid)
            tot_t = tot_ask = 0.0
            binds = False
            st = floors.stats[floors.tier.get(pid, "raw")]
            wanted: dict[str, int] = {}
            lab_level: list[float] = []
            lab_mask: list[float] = []
            levels: dict[str, float] = {}
            floor_of: dict[str, float] = {}
            target_of: dict[str, float] = {}
            for gp, lv, pos in zip(f["inputs"], lev, p):
                if gp in s.input_index:
                    target = float(lv)
                    if fl:
                        fi = floors.floor(pid, c, int(gp))
                        st["inputs"] += 1
                        st["sum_f"] += fi
                        st["sum_lhat"] += target
                        st["bound"] += int(fi > target)
                        binds = binds or fi > target
                        target = max(target, fi)
                        st["sum_t"] += target
                    tot_t += target
                    ask = max(0.0, target - float(pos))
                    frac = ask / mr
                    tot_ask += min(top, frac) * mr if ask > 0 else 0.0  # the asked units as acted
                    if edge is not None:
                        edge.n += 1
                        edge.edge += int(frac >= top)
                    act[s.input_index[gp]] = min(top, frac) * B if ask > 0 else -B
                    if sink is not None and fl:
                        g = str(int(gp))
                        wanted[g] = int(round(min(top, frac) * mr)) if ask > 0 else 0
                        levels[g], target_of[g] = round(float(lv), 4), round(target, 4)
                        floor_of[g] = round(floors.floor(pid, c, int(gp)), 4)
                    if records is not None and fl:
                        lab_level.append(target / float(m[0]) if len(m) else 0.0)
                        lab_mask.append(1.0)
                elif records is not None and fl:
                    lab_level.append(0.0)
                    lab_mask.append(0.0)
            fired, _prob = decode.bits(pid, c, gates.numpy()[0])
            fired = list(fired)
            pressed = False
            if fl:
                view = env.system.producer_entity_view(pid).globals
                st["decisions"] += 1
                st["binding"] += int(binds)
                # ruling 87 (a) as settled: only where a floor binds; otherwise the arm is `s6` unchanged
                if presses(binds, tot_t, view.inventory_limit) and not fired[2]:
                    fired[2] = True
                    pressed = True
                    st["expansions_pressed"] += 1
                st["cut"] += int(view.inventory_limit > 0 and tot_ask > view.inventory_headroom)
            g_n = s.num_inputs
            act[g_n:g_n + 3] = np.where(np.asarray(fired), B, -B)
            if records is not None and fl:
                from ..train import rb_nets as rn
                from ..train import rb_need_tracker as NT

                peaks = np.asarray([floors.floor(pid, c, int(gp)) / floors.peak if floors.peak else 0.0
                                    for gp in f["inputs"]], np.float32)
                records.append((rn.index_arrays(L._strip_copies(f, sp.copies) | {"peak14": peaks}, rn.PRODUCER_EDGES), {
                    "toggles": np.asarray(fired, np.float32), "level": np.asarray(lab_level, np.float32),
                    "mask": np.asarray(lab_mask, np.float32), "pid": pid, "cycle": c,
                    "pressed": bool(pressed), "binds": bool(binds)}))
                _ = NT  # the tracker's arithmetic is `Floors`' (a test holds them equal)
            if sink is not None and fl:
                sink.append({"cycle": c, "seq": len(sink), "agent": pid, "role": "producer", "intent": json.dumps(
                    {"wanted": wanted, "level_hat": levels, "floor": floor_of, "target": target_of,
                     "fired": [bool(x) for x in fired], "pressed": pressed, "binds": bool(binds)}, sort_keys=True)})
            return act

        def accept(env: Any, agent: str) -> np.ndarray:
            pid = env._role[agent][1]
            floors.record(pid, int(env.system.cycle_counter), env.system.producing_agents[pid].bids)
            return accept_policy(env, agent)

        return prod, order, accept

    return policies


def arm_play(job: Mapping[str, Any], env: Any, monitor: Any, pair: tuple[str, str]) -> None:
    """`own`: `gate_rebuilt.play` unchanged. A floored arm: its copy (the original's source pinned by a test) with
    `floored_policies` in place of `decode_policies`; the floor's working left in `LAST_STATS`."""
    import torch

    from ..env.producer_turns import default_fund_policy
    from ..train import rb_accept_head as H
    from ..train import rb_dagger_42d as R42
    from ..train import rb_dagger_level as L
    from ..train import rb_dagger_level_amend as A
    from ..train import rb_student as st
    from .contract import ContractViolation
    from .gate_rebuilt import DECODE
    from .rb_accept12_probe import _accept_replaced
    from .routing_audit import config_digest
    from .runner import run_episode

    want = job.get("config_digest")
    if want is not None and config_digest(env.config) != want:
        raise ContractViolation("config_digest", f"{job['world']}/{job['episode']} {job.get('arm')}: the world "
                                                 f"hashes {config_digest(env.config)[:12]}, the gate job's {want[:12]}")
    LAST_STATS.clear()
    LAST_INTENT.clear()
    LAST_RECORDS.clear()
    arm = str(job.get("arm"))
    if arm == S7_ARM:  # rebuild ruling 88: `s7` (its checkpoint in the job), its intent in LAST_INTENT
        from ..train import rb_s7 as S7

        S7.s7_play(job, env, monitor, (str(job["s7_models"]), pair[1]), sink=LAST_INTENT)
        return
    if arm == "own":
        ref = Floors(env.config, (), False)
        with _observed_cuts(ref):
            _ORIGINAL_PLAY[0](job, env, monitor, pair)
        LAST_STATS.update(stats_cells(ref))
        return
    floors = Floors(env.config, FLOORED[arm], arm in SHELF, PEAK_OF.get(arm, PEAK))
    models, head = pair
    torch.set_num_threads(1)
    pol = H.StudentAccept(H.load_head(str(head)))
    with R42.routed_need_heads(), _accept_replaced(pol), L._Patched():
        sp, so = L.load_level(str(models))
        prod, order, accept = floored_policies(A.ToggleDecode(DECODE), floors, pol, LAST_INTENT,
                                               LAST_RECORDS if job.get("records") else None)(
            sp, so, st.EdgeCount(), st.ClipCount())
        run_episode(env, prod, order, seed=int(job["episode"]), action_seed=None, monitor=monitor,
                    fund_policy=default_fund_policy, accept_policy=accept)
    LAST_STATS.update(stats_cells(floors))


_ORIGINAL_PLAY: list[Any] = []


class _observed_cuts:
    """For `own` (ruling 87 as settled: `buf_cut_cycles` counted for the reference too): a read-only wrapper on the
    producing policy `run_episode` is given, counting per composite tier the decisions whose acted asks exceed the
    producer's inventory headroom; the action is returned unchanged (`own`'s rows are checked equal to EXP-0190's)."""

    def __init__(self, floors: Floors) -> None:
        self.floors = floors

    def __enter__(self) -> None:
        from . import runner

        self.orig = runner.run_episode
        floors = self.floors

        def run_episode(env: Any, prod: Any, *a: Any, **k: Any) -> Any:
            from ..env.spaces import ACTION_LOGIT_BOUND as B
            from ..train import rb_dagger_level as L

            def observed(env_: Any, agent: str) -> Any:
                act = prod(env_, agent)
                pid = env_._role[agent][1]
                tier = floors.tier.get(pid)
                if tier is not None:
                    s = env_.spec_
                    top = L.ACT_TOP if s.replenish_bound == "headroom" else 1.0
                    mr = float(max(1, s.max_replenish[pid]))
                    asked = sum(min(top, float(act[j]) / B) * mr for j in s.input_index.values() if act[j] > -B)
                    view = env_.system.producer_entity_view(pid).globals
                    st = floors.stats[tier]
                    st["decisions"] += 1
                    st["cut"] += int(view.inventory_limit > 0 and asked > view.inventory_headroom)
                return act

            return self.orig(env, observed, *a, **k)

        runner.run_episode = run_episode  # type: ignore[assignment]

    def __exit__(self, *exc: Any) -> None:
        from . import runner

        runner.run_episode = self.orig  # type: ignore[assignment]


def stats_cells(floors: Floors) -> dict[str, float]:
    out: dict[str, float] = {}
    for tier in ("final", "mid"):
        s = floors.stats.get(tier, {})
        n = s.get("inputs", 0.0)
        out |= {f"buf_{tier}_mean_f": round(s.get("sum_f", 0.0) / n, 4) if n else 0.0,
                f"buf_{tier}_mean_lhat": round(s.get("sum_lhat", 0.0) / n, 4) if n else 0.0,
                f"buf_{tier}_mean_t": round(s.get("sum_t", 0.0) / n, 4) if n else 0.0,
                f"buf_{tier}_bound_share": round(s.get("bound", 0.0) / n, 4) if n else 0.0,
                f"buf_{tier}_decisions": int(s.get("decisions", 0)),
                f"buf_{tier}_binding_decisions": int(s.get("binding", 0)),
                f"buf_{tier}_expansions_pressed": int(s.get("expansions_pressed", 0)),
                f"buf_{tier}_cut_cycles": int(s.get("cut", 0))}
    return out


def _init(horizon: int, pair: tuple[str, str]) -> None:
    from . import gate_cli as g
    from . import gate_rebuilt as grb

    g._init_worker(horizon, None, None, pair)
    if not _ORIGINAL_PLAY:
        _ORIGINAL_PLAY.append(grb.play)
    grb.play = arm_play  # type: ignore[assignment]  # this worker's process only


# --- jobs ---


def registry() -> Any:
    from .registry import REGISTRY_V4, load_registry

    return load_registry(REGISTRY_V4)


def worlds(reg: Any, filters: Mapping[str, Any] | None = None) -> list[tuple[Any, tuple[int, ...]]]:
    """Ruling 87's world-episodes: the shocked `sparse_wide` guards all episodes, the calm guards and the `ws_heavy`
    gate worlds the first three, at 12 producers (development)."""
    from .registry import DEVELOPMENT, GATE, GUARD

    f = filters or {}
    out = []
    for e in sorted(reg.entries, key=lambda e: e.id):
        if e.split != DEVELOPMENT or e.size != SIZE or e.status not in (GATE, GUARD):
            continue
        if f.get("families") and e.family not in f["families"] or f.get("regimes") and e.regime not in f["regimes"]:
            continue
        eps = tuple(e.episode_seeds) if (e.status == GUARD and e.regime == "shocked") else tuple(e.episode_seeds[:3])
        if f.get("episodes_per_world"):
            eps = eps[: f["episodes_per_world"]]
        out.append((e, eps))
    if f.get("max_worlds"):
        out = out[: f["max_worlds"]]
    return out


def key_of(job: Mapping[str, Any]) -> str:
    from .gate_events import job_key_text

    twin = ":twin" if job.get("twin") else ""  # EXP-0193's shock-free twins (rebuild ruling 88); none before
    return job_key_text({"world": job["world"], "episode": job["episode"], "subject": f"buffer:{job['arm']}{twin}",
                         "replicate": job["replicate"]})


def plan(reg: Any, horizon: int, arms: Sequence[str] = ARMS, filters: Mapping[str, Any] | None = None,
         labeller: bool = True) -> list[dict]:
    from dataclasses import replace

    from . import gate_cli as g
    from . import gate_rebuilt as grb
    from . import reference_v4 as RV
    from .roster import Roster, RosterMember

    one = Roster(name="buffer", replicates=1, members=(
        RosterMember("entity_planner_buyahead_k5_rf5_ex", "makeable_split", "joint_stack", False),))
    jobs = []
    for e, eps in worlds(reg, filters):
        for ep in eps:
            ee = replace(e, episode_seeds=(int(ep),))
            (cand,) = [j for j in g.build_jobs([ee], one, grb.SUBJECT) if j["subject"] == g.CANDIDATE]
            for arm in arms:
                job = dict(cand) | {"arm": arm, "config_digest": LB.gate_config_digest(e), "kind": "arm",
                                    "family": e.family}
                jobs.append(job | {"key": key_of(job)})
        if labeller and e.family == "sparse_wide" and e.regime == "shocked":
            for ep in eps[:LABELLER_EPISODES]:
                job = RV.job_of(e, int(ep), horizon)
                jobs.append(job | {"kind": "labeller"})
    return jobs


def play(args: tuple[dict, str, str]) -> dict[str, Any]:
    """One job, recorded; its failure as a row (never fatal)."""
    from . import gate_cli as g
    from . import reference_v4 as RV
    from .events import record as erec

    job, out, dataset = args
    t0 = time.perf_counter()
    try:
        if job["kind"] == "labeller":
            r = RV.play_reference(job, out, dataset)
            return r | {"arm": "labeller"}
        if job["kind"] in UNRECORDED_KINDS:  # checks (ruling 88) and a sealed read's members: unrecorded
            row = g.run_job(job)
            if "check" in row:
                return {"kind": job["kind"], "key": job["key"], "failure": row.get("error_type"),
                        "check": row["check"], "message": str(row.get("message", ""))[:2000]}
            return {"kind": job["kind"], "key": job["key"], "world": job["world"], "episode": int(job["episode"]),
                    "size": int(job["size"]), "regime": job["regime"], "family": job.get("family"),
                    "subject": job["subject"], "replicate": int(job["replicate"]),
                    "arm": job.get("arm"), "ref_key": job.get("ref_key"), "setter": job.get("setter"),
                    "row": {k: v for k, v in row.items() if not k.startswith("__")},
                    "seconds": round(time.perf_counter() - t0, 3)}
        eid = erec.episode_id(dataset, job["key"])
        work = Path(out) / "events" / LB.STAGING / str(eid)
        row = g.run_job(job | {"es_dataset": dataset, "es_episode_id": eid, "es_work": str(work)})
        if "check" not in row and LAST_INTENT:  # rebuild ruling 88: the floored decisions' intent, a driver table
            from .events import driver_tables, store

            w = store.SegmentWriter(work)
            driver_tables.write(w, eid, {"decision_intent": list(LAST_INTENT)})
            w.close()
        if "check" not in row and job.get("records"):  # `s7`'s round (ruling 88): the arm's training records
            from ..train import rb_dagger as dg

            dg.save_records(Path(out) / "records" / f"{eid}.pkl.gz", {"producer": list(LAST_RECORDS), "orderer": []})
    except Exception as exc:  # noqa: BLE001 - every job failure is recorded
        return {"kind": job["kind"], "key": job["key"], "failure": type(exc).__name__, "check": "exception",
                "message": str(exc)[:2000]}
    if "check" in row:
        return {"kind": "arm", "key": job["key"], "failure": row.get("error_type"), "check": row["check"],
                "message": str(row.get("message", ""))[:2000]}
    return {"kind": "arm", "key": job["key"], "arm": job["arm"], "world": job["world"],
            "episode": int(job["episode"]), "size": int(job["size"]), "regime": job["regime"],
            "family": job.get("family"), "row": {k: v for k, v in row.items() if not k.startswith("__")},
            "buf": dict(LAST_STATS), "seconds": round(time.perf_counter() - t0, 3), "es_episode_id": str(eid),
            "twin": bool(job.get("twin")), "intent_rows": len(LAST_INTENT),
            "records": len(LAST_RECORDS) if job.get("records") else None}


# --- checks and the reading ---


TIMING_FIELDS: tuple[str, ...] = ()


def own_problems(rows: Sequence[Mapping[str, Any]], reference: Path = EXP0190_EPISODES) -> list[str]:
    """Every `own` row equal to its EXP-0190 candidate row on every field the reference holds (the subject the same,
    `candidate`)."""
    ref: dict[tuple[str, int], dict[str, str]] = {}
    with reference.open(newline="") as fh:
        for d in csv.DictReader(fh):
            if d["subject"] == "candidate" and d["size"] == str(SIZE):
                ref[(d["world"], int(d["episode"]))] = d
    bad = []
    for r in rows:
        if r.get("arm") != "own":
            continue
        want = ref.get((r["world"], int(r["episode"])))
        if want is None:
            bad.append(f"own {r['world']}/{r['episode']}: no EXP-0190 candidate row")
            continue
        diff = sorted(k for k, v in want.items() if k not in TIMING_FIELDS and str(r["row"].get(k, "")) != v)
        if diff:
            bad.append(f"own {r['world']}/{r['episode']}: differs from EXP-0190 in {diff[:6]}")
    return bad


def unit_problems(out: Path, con: Any, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """`gate_events.unit_problems` keyed by each row's own episode id (an arm records under `buffer:<arm>`, the
    labeller under its job key, so the gate's key would miss them): every recorded row's delivered units against
    `fill_by_placement_v2.sql`, the whole episode, after and before W, and by block. Empty: MATCH. A shock-free twin's
    row is not checked, as in the gate's: the query leaves twins out (`arm NOT LIKE 'twin%'`)."""
    from ..train import m6_event_slice as es
    from . import gate as G
    from . import gate_events as ge
    from .events import store
    from .warmup import BLOCKS

    store.attach_views(con, out / ge.EVENTS_DIR / es.DATASET_DIR)
    q = (Path(__file__).parent / "events" / "analyses" / ge.UNITS_QUERY).read_text()
    got: dict[int, list[tuple[int, float, float]]] = defaultdict(list)
    for eid, placed, ordered, units in con.execute(f"SELECT episode_id, placed, ordered, units FROM ({q})").fetchall():
        got[int(eid)].append((int(placed), float(ordered), float(units)))
    bad = []
    for d in rows:
        if not d.get("es_episode_id") or d.get("twin"):
            continue
        r, mine = G.row_from_dict(d["row"]), got.get(int(d["es_episode_id"]), [])
        where = f"{d.get('arm')} {d['world']}/{d['episode']}"
        if r.fulfilled_units is not None and abs(sum(u for _, _, u in mine) - r.fulfilled_units) > 1e-9:
            bad.append(f"{where}: {sum(u for _, _, u in mine):g} units by the event query, the row "
                       f"{r.fulfilled_units:g}")
        if G.has_after_warmup(r):
            w = int(r.warmup_cycles)
            after, start = sum(u for c, _, u in mine if c > w), sum(u for c, _, u in mine if c <= w)
            if abs(after - r.aw_units) > 1e-9 or abs(start - r.start_units) > 1e-9:
                bad.append(f"{where}: after / before W {after:g} / {start:g} by the event query, the row "
                           f"{r.aw_units} / {r.start_units}")
        if G.has_blocks(r):
            for lo, hi in BLOCKS:
                qu = sum(u for c, _, u in mine if lo <= c <= hi)
                qo = sum(o for c, o, _ in mine if lo <= c <= hi)
                if abs(qu - getattr(r, f"b{lo}_{hi}_units")) > 1e-9 or abs(qo - getattr(r, f"b{lo}_{hi}_ordered")) > 1e-9:
                    bad.append(f"{where}: block {lo}-{hi} {qo:g} ordered / {qu:g} units by the event query, the row "
                               f"{getattr(r, f'b{lo}_{hi}_ordered')} / {getattr(r, f'b{lo}_{hi}_units')}")
    return bad


def arm_report(rows: Sequence[Mapping[str, Any]], arm: str, reference: Path = EXP0190_EPISODES,
               refs: Sequence[Mapping[str, Any]] = ()) -> Any:
    """`gate.compute_report` on the arm's rows (as the candidate) with EXP-0190's member rows of the same
    world-episodes: the report's own ratios."""
    from . import gate as G
    from . import gate_cli as g
    from .gate import PARAMS_V4, load_side_effect_params
    from .roster import ROSTER_V4, load_roster

    mine = [G.row_from_dict(r["row"]) for r in rows if r.get("arm") == arm]
    eps = {(x.world, x.episode) for x in mine}
    mine += [G.row_from_dict(r["row"]) for r in refs]  # reference rows: listed apart, outside the verdict
    members = [x for x in g.read_rows(reference) if (x.world, x.episode) in eps and x.subject != G.CANDIDATE
               and not G.is_twin(x.subject) and not G.is_reference(x.subject)]
    reg = registry()
    fam = {e.id: e.family for e in reg.entries}
    guards = {e.id for e in reg.entries if e.status == "guard"}
    return G.compute_report(members + mine, load_roster(ROSTER_V4), load_side_effect_params(PARAMS_V4), reg.version,
                            gate_sizes=(SIZE,), world_family={w: fam[w] for w, _ in eps}, guard_worlds=guards)


def cells(report: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for c in report.regimes:
        out[f"gate_{c.regime}"] = {"ratio": c.mean_ratio, "worst_fill": c.worst_fill_ratio}
    for c in report.guards:
        out[f"guard_{c.regime}"] = {"ratio": c.mean_ratio, "worst_fill": c.worst_fill_ratio}
    out["worlds"] = {w.world: w.ratio for w in report.worlds if w.world in NAMED_WORLDS}
    return out


def labeller_section(rows: Sequence[Mapping[str, Any]]) -> Any:
    """The labeller beside the reading (reported only): `gate.reference_section` through the report of `own` (equal
    to EXP-0190's candidate rows) with the labeller's rows as reference rows, on the world-episodes it played: its
    units over EXP-0190's hindsight baseline and `own` over it, per world and cell."""
    refs = [r for r in rows if r.get("arm") == "labeller"]
    if not refs or not any(r.get("arm") == "own" for r in rows):
        return None
    return json.loads(json.dumps(arm_report(rows, "own", refs=refs).reference))


def reading(per_arm: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    def clears(a: str) -> bool:
        g = per_arm.get(a, {}).get("guard_shocked")
        return bool(g) and g["ratio"] >= CLEAR and g["worst_fill"] >= CLEAR_FILL

    def ratio(a: str, cell: str) -> float | None:
        c = per_arm.get(a, {}).get(cell)
        return None if c is None else c["ratio"]

    if clears("buf:peak") or clears("buf:even"):
        label = "buffer"
    else:
        better = max((ratio(a, "guard_shocked") or 0.0) for a in ("buf:peak", "buf:even"))
        label = "buffer_partial" if better >= PARTIAL else "not_buffer"
    flag = False
    for a in ARMS[1:]:
        if a in REPORTED_ONLY or not clears(a):
            continue
        for cell in ("gate_calm", "gate_shocked"):
            mine, own = ratio(a, cell), ratio("own", cell)
            if mine is not None and own is not None and mine < own - HARD_DROP:
                flag = True
        calm = ratio(a, "guard_calm")
        if calm is not None and calm < CLEAR:
            flag = True
    fin, mid = clears("buf:peak:final"), clears("buf:peak:mid")
    tier = "final" if fin and not mid else "mid" if mid and not fin else (
        "both_needed" if not fin and not mid and clears("buf:peak") else "either" if fin and mid else "none")
    return {"reading": label, "costs_hard_worlds": flag, "tier": tier,
            "clears": {a: clears(a) for a in ARMS[1:]}}


# --- timing, price, run ---


def timing_jobs(jobs: Sequence[dict]) -> list[dict]:
    """The first world-episode of each family x regime, every arm (and the first labeller job)."""
    seen: dict[tuple[str, str], tuple[str, int]] = {}
    for j in jobs:
        if j["kind"] == "arm":
            seen.setdefault((j["family"], j["regime"]), (j["world"], int(j["episode"])))
    picks = set(seen.values())
    out = [j for j in jobs if j["kind"] == "arm" and (j["world"], int(j["episode"])) in picks]
    lab = [j for j in jobs if j["kind"] == "labeller"][:1]
    return out + lab


def price(jobs: Sequence[dict], secs: Mapping[tuple[str, str, str], float], type_: str, done_cpu: float,
          done_keys: Sequence[str], close_s: float = 0.0) -> dict[str, Any]:
    """The estimate: the plays over the workers (or the longest), with the margin, plus the parent's serial event
    merge of every play still to come at the timing step's measured seconds an episode (`close_s`, counted as if it
    never overlapped the plays), the setup and the tail."""
    w = VCPU[type_]
    cpu, longest, missing = done_cpu, 0.0, []
    todo = 0
    for j in jobs:
        k = (j.get("family") or "sparse_wide", j["regime"], j.get("arm", "labeller") if j["kind"] == "arm" else "labeller")
        s = secs.get(k)
        if s is None:
            missing.append("|".join(k))
            continue
        longest = max(longest, s * LONGEST)
        if j["key"] not in done_keys:
            cpu += s
            todo += 1
    merge = close_s * todo * MARGIN
    wall = max(cpu / w, longest) * MARGIN + merge + SETUP_S + TAIL_S
    est = wall * w / 3600
    return {"type": type_, "workers": w, "cpu_s": round(cpu, 1), "longest_s": round(longest, 1), "margin": MARGIN,
            "close_s_per_episode": round(close_s, 4), "merge_s": round(merge, 1),
            "wall_s": round(wall, 1), "estimate_vcpu_h": round(est, 3), "stop_vcpu_h": round(STOP_FACTOR * est, 3),
            "tail_s": TAIL_S, "line": LINE, "run": est <= LINE and not missing, "missing": sorted(set(missing))}


def _write(path: Path, doc: Mapping) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def _play_all(out: Path, jobs: Sequence[dict], dataset: str, workers: int, horizon: int, pair: tuple[str, str],
              con: Any, log: Callable[[str], None]) -> tuple[int, float, int]:
    """Plays the jobs; the finished ones are merged into event segments `CLOSE_BATCH` at a time (a row is on disk
    before its episode is merged, so a crash between leaves the staged episode for the resume's first close).
    Returns the failures, the parent's seconds spent merging and the episodes merged."""
    bad, close_s, closed = 0, 0.0, 0
    pending: list[str] = []

    def close() -> None:
        nonlocal close_s, closed
        if pending:
            t0 = time.perf_counter()
            LB._close(out, con, list(pending), log)
            convert_driver(out, con)
            close_s += time.perf_counter() - t0
            closed += len(pending)
            pending.clear()

    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"), initializer=_init,
                             initargs=(horizon, pair)) as pool:
        futs = [pool.submit(play, (j, str(out), dataset)) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            if "failure" in r:
                LB._append(out / FAILURES, r)
                log(f"[buffer] FAILURE {r['key']}: {r['check']} {r['message'][:200]}")
                bad += 1
                continue
            if r["kind"] == MEMBER_KIND:
                LB._append(out / MEMBERS, r)
                continue
            if r["kind"] in CHECK_KINDS:
                LB._append(out / CHECKS, r)
                log(f"[buffer] {r['kind']} {r['world']} {r['episode']} {r['subject']} {r['seconds']:.0f}s")
                continue
            LB._append(out / ROWS, r)
            pending.append(r["es_episode_id"])
            if len(pending) >= CLOSE_BATCH:
                close()
            log(f"[buffer] {r['arm']} {r['world']} {r['episode']} {r['seconds']:.0f}s")
        close()
    return bad, close_s, closed


def convert_driver(out: Path, con: Any) -> int:
    """The driver tables (`decision_intent`) of every closed JSON segment not yet converted, to Parquet beside the
    episode tables (`events.driver_tables.convert`, as `events.rb_record.Segments` does; the gate's merge converts the
    episode tables only). Returns the segments converted."""
    from ..train import m6_event_slice as es
    from .events import driver_tables

    base = out / "events"
    n = 0
    for seg in sorted((base / es.JSON_DIR).glob("seg_*")) if (base / es.JSON_DIR).is_dir() else []:
        k = int(seg.name.split("_")[1])
        if driver_tables.in_segment(seg) and not (base / es.DATASET_DIR / "decision_intent" /
                                                  f"seg_{k:04d}.parquet").exists():
            driver_tables.convert(seg, base / es.DATASET_DIR, con, k)
            n += 1
    return n


def finish_events(out: Path, con: Any, source_commit: str, dataset: str) -> None:
    """`gate_events.finish`, then, with driver tables present, the manifest rebuilt to list them too
    (`driver_tables.build_manifest`, written atomically), so `store.verify` covers every file."""
    from ..train import m6_event_slice as es
    from ..train import m6_indep_read as ir
    from . import gate_events as ge
    from .events import driver_tables, store

    convert_driver(out, con)
    ge.finish(out, con, source_commit, dataset)
    base = out / "events"
    if (base / es.DATASET_DIR / "decision_intent").is_dir():
        man = driver_tables.build_manifest(con, base / es.DATASET_DIR, source_commit=source_commit, name=dataset)
        ir._write_atomic(base / es.MANIFEST_FILE, store.manifest_text(man))


def _seconds(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str, str], float]:
    per: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for r in rows:
        fam = r.get("family") or ("sparse_wide" if "sparse_wide" in r["world"] else "ws_heavy")
        per[(fam, r["regime"], r.get("arm", "labeller"))].append(float(r["seconds"]))
    return {k: statistics.fmean(v) for k, v in per.items()}


def run(out: Path, *, workers: int, type_: str, source_commit: str, models: str, head: str,
        dataset: str | None = None, dry_run: bool = False, horizon: int = 100,
        filters: Mapping[str, Any] | None = None, log: Callable[[str], None] = print) -> int:
    import shutil

    from .events import store
    from .gate_rebuilt import checkpoint_problems

    filters = dict(filters or {})
    if not dry_run and (filters or horizon != 100):
        raise ValueError("filters or another horizon need --dry-run")
    if not dry_run and (len(source_commit) != 40 or any(c not in "0123456789abcdef" for c in source_commit)):
        raise ValueError("a real run needs a full 40-hex --source-commit")
    pair = (str(models), str(head))
    bad = checkpoint_problems({"rebuilt_models": pair[0], "rebuilt_head": pair[1]},
                              {"rebuilt_models": LB._sha(Path(models)), "rebuilt_head": LB._sha(Path(head))})
    if bad:
        raise ValueError(f"the checkpoint pair is not s6's: {bad}")
    if not dry_run and LB._sha(EXP0190_EPISODES) != EXP0190_EPISODES_SHA256:
        raise ValueError(f"{EXP0190_EPISODES} does not hash to the pinned EXP-0190 reference "
                         f"{EXP0190_EPISODES_SHA256[:12]} (an LFS pointer?)")
    reg = registry()
    arms = tuple(filters.get("arms") or ARMS)
    if not dry_run and arms != ARMS:
        raise ValueError("another arm set needs --dry-run")
    jobs = plan(reg, horizon, arms, filters)
    dataset = dataset or out.name
    out.mkdir(parents=True, exist_ok=True)
    pins = {"format": FORMAT, "driver": DRIVER, "dataset": dataset, "horizon": horizon, "dry_run": dry_run,
            "filters": filters, "registry_version": reg.version, "arms": list(ARMS), "window": WINDOW, "peak": PEAK, "peak_of": dict(PEAK_OF), "close_batch": CLOSE_BATCH,
            "expand_at": EXPAND_AT, "line": LINE, "source_commit": source_commit,
            "reference_sha256": LB._sha(EXP0190_EPISODES), "jobs": [j["key"] for j in jobs]}
    plan_p = out / "plan.json"
    if plan_p.exists() and json.loads(plan_p.read_text())["pins"] != pins:
        raise ValueError(f"{out} holds a buffer run with other pins; refusing to resume")
    if not plan_p.exists():
        _write(plan_p, {"pins": pins, "host": {"machine": platform.machine(), "node": platform.node()}})
    con = store.connect(memory="2GB")
    done = LB._rows(out)
    LB._close(out, con, [r["es_episode_id"] for r in done if "es_episode_id" in r], log)
    staged = out / "events" / LB.STAGING
    if staged.is_dir():
        shutil.rmtree(staged)
    tj = timing_jobs(jobs)
    t_todo = [j for j in tj if j["key"] not in {r["key"] for r in done}]
    timing_p = out / "timing_close.json"
    if t_todo:
        log(f"[buffer] timing: {len(t_todo)} plays")
        failed, close_s, closed = _play_all(out, t_todo, dataset, workers, horizon, pair, con, log)
        _write(timing_p, {"close_s": round(close_s, 4), "episodes": closed})
        if failed:
            return 2
    done = LB._rows(out)
    sizes_p = out / "sizes.json"
    if not sizes_p.exists():
        tkeys = [j["key"] for j in tj]
        secs = _seconds([r for r in done if r["key"] in tkeys])
        tc = json.loads(timing_p.read_text()) if timing_p.exists() else {}
        per = tc["close_s"] / tc["episodes"] if tc.get("episodes") else None
        sp = price(jobs, secs, type_, sum(float(r["seconds"]) for r in done if r["key"] in tkeys), tkeys,
                   per or 0.0)
        if per is None and not dry_run:
            sp["run"], sp["missing"] = False, sorted(set(sp["missing"]) | {"close_s"})
        if dry_run:
            sp["run"] = True
        _write(sizes_p, sp | {"seconds": {"|".join(k): round(v, 3) for k, v in secs.items()}})
    sp = json.loads(sizes_p.read_text())
    if not sp["run"]:
        log(f"[buffer] no run: estimate {sp['estimate_vcpu_h']} over {LINE} ({sp.get('missing', [])[:3]})")
        return 3
    log(f"[buffer] estimate {sp['estimate_vcpu_h']} vCPU-h, stop {sp['stop_vcpu_h']}")
    rest = [j for j in jobs if j["key"] not in {r["key"] for r in LB._rows(out)}]
    if _play_all(out, rest, dataset, workers, horizon, pair, con, log)[0]:
        return 2
    return finalise(out, dataset, source_commit, con, dry_run, log)


def finalise(out: Path, dataset: str, source_commit: str, con: Any, dry_run: bool,
             log: Callable[[str], None] = print) -> int:
    """Manifest, verify, episodes against rows, `own` against EXP-0190, the per-arm reports, the reading."""
    from . import gate_events as ge

    rows = LB._rows(out)
    planned = json.loads((out / "plan.json").read_text())["pins"]["jobs"]
    finish_events(out, con, source_commit, dataset)
    bad = ge.verify(out, con)
    have = ge.episode_ids(out, con)
    want = {int(r["es_episode_id"]) for r in rows}
    bad += [f"row without an episode: {e}" for e in sorted(want - have)[:20]]
    bad += [f"episode without a row: {e}" for e in sorted(have - want)[:20]]
    bad += [f"unplayed: {k}" for k in sorted(set(planned) - {r["key"] for r in rows})[:20]]
    full = json.loads((out / "plan.json").read_text())["pins"]["horizon"] == 100
    bad += unit_problems(out, con, rows)
    if full:  # EXP-0190's rows are horizon 100: off it (a dry run) there is no reference to equal or compare with
        bad += own_problems(rows)
    per_arm = {}
    if full and not bad:
        for arm in ARMS:
            if any(r.get("arm") == arm for r in rows):
                per_arm[arm] = cells(arm_report(rows, arm))
    doc = {"format": FORMAT, "status": "valid" if not bad else "invalid", "problems": bad[:50], "arms": per_arm,
           "labeller": labeller_section(rows) if full and not bad else None,
           "stock": stock_by_arm(out, con, rows), "working": working(rows),
           "time": datetime.now(timezone.utc).isoformat()}
    if full and not bad:
        doc |= reading(per_arm)
    _write(out / "reading.json", doc)
    log(f"[buffer] {doc['status']}: {doc.get('reading')} {doc.get('tier')} costs_hard_worlds={doc.get('costs_hard_worlds')}")
    return 0 if not bad else 2


def recompute(out: Path) -> list[str]:
    """The run's checks again from its rows and dataset (verify, episodes = rows, the plan played, `own` against
    EXP-0190), `reading.json` rebuilt equal but for its time, and two recorded episodes replayed exactly (an `own` and
    a floored one). Empty: MATCH."""
    from . import gate_events as ge
    from .events import store

    pins = json.loads((out / "plan.json").read_text())["pins"]
    rows = LB._rows(out)
    if not rows:
        return ["no rows"]
    con = store.connect(memory="2GB")
    problems = ge.verify(out, con)
    have = ge.episode_ids(out, con)
    want = {int(r["es_episode_id"]) for r in rows}
    problems += [f"episodes differ from the rows: {len(want ^ have)}"] if want != have else []
    problems += [f"unplayed: {k}" for k in sorted(set(pins["jobs"]) - {r["key"] for r in rows})[:20]]
    full = pins["horizon"] == 100
    problems += unit_problems(out, con, rows)
    if full:
        problems += own_problems(rows)
    old = json.loads((out / "reading.json").read_text())
    ok = full and not problems
    per_arm = {a: cells(arm_report(rows, a)) for a in ARMS if ok and any(r.get("arm") == a for r in rows)}
    new = {"arms": per_arm, "labeller": labeller_section(rows) if ok else None,
           "stock": stock_by_arm(out, con, rows), "working": working(rows)}
    if full and not problems:
        new |= reading(per_arm)
    for k, v in new.items():
        if json.loads(json.dumps(v)) != old.get(k):
            problems.append(f"reading.json differs in {k}")
    picks = {"own": next((r for r in rows if r.get("arm") == "own"), None),
             "floored": next((r for r in rows if r.get("arm") in FLOORED and r.get("arm") != "_copy"), None)}
    for name, r in picks.items():
        if r is None:
            problems.append(f"replay: no recorded {name} episode to replay")
        elif not problems:
            problems += [f"replay {r['arm']}: {p}" for p in ge.replay_problems(out, con, int(r["es_episode_id"]))]
    return problems


def stock_by_arm(out: Path, con: Any, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """From the events (ruling 23's measure): per arm, family and regime the final tier's makeable input stock over
    the units routed to it (`thin_stock_match.sql`, consumer orders, cycles 31-100), with the declined share and the
    tier-short / misplaced split; the arm of each episode from the rows (every arm records as `candidate`)."""
    from ..train import m6_event_slice as es
    from . import thin_stock as T
    from .events import store

    store.attach_views(con, out / "events" / es.DATASET_DIR)
    con.execute("DROP TABLE IF EXISTS eparm")
    con.execute("CREATE TEMP TABLE eparm (episode_id UBIGINT, arm VARCHAR)")
    con.executemany("INSERT INTO eparm VALUES (?, ?)", [(int(r["es_episode_id"]), str(r["arm"])) for r in rows
                                                         if r.get("es_episode_id")])
    con.execute("DROP TABLE IF EXISTS ep")
    con.execute("CREATE TEMP TABLE ep AS SELECT e.episode_id, m.arm, e.world, e.episode_seed FROM episodes e "
                "JOIN eparm m ON CAST(e.episode_id AS UBIGINT) = m.episode_id")
    con.execute("DROP TABLE IF EXISTS match_kind")
    con.execute("CREATE TEMP TABLE match_kind AS SELECT 'consumer' AS kind")
    cur = con.execute(T.QUERIES["match"].read_text())
    cols = [d[0] for d in cur.description]
    out_rows = []
    for r in cur.fetchall():
        d = dict(zip(cols, r))
        routed = float(d["routed"] or 0) or 1.0
        out_rows.append({"arm": d["arm"], "family": d["fam"], "regime": d["regime"],
                         "stock_over_routed": round(float(d["makeable"] or 0) / routed, 4),
                         "declined": round(float(d["declined"] or 0) / routed, 4),
                         "tier_short": float(d["tier_short"] or 0), "misplaced": float(d["misplaced"] or 0)})
    return out_rows


def working(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """The floor's working per arm and tier, pooled over the arm's world-episodes (the rows' `buf_*` cells)."""
    out: dict[str, dict[str, float]] = {}
    for arm in sorted({str(r.get("arm")) for r in rows if r.get("buf")}):
        mine = [r["buf"] for r in rows if r.get("arm") == arm and r.get("buf")]
        out[arm] = {k: round(statistics.fmean(float(b.get(k, 0.0)) for b in mine), 4) for k in mine[0]}
    return out


# --- the development read by reuse (rebuild ruling 88, ce10bf17; EXP-0193, task 5.7) ---
#
# The arm `buf:peak` on every development world-episode of set v4 at 12 and 42, with its shock-free twins on the
# shocked worlds, every play recorded (`decision_intent` attached). The verdict is `gate.compute_report` against
# EXP-0190's member rows (`episodes.csv` pinned); the read is admissible under three checks at its run commit: a seeded
# sample of member world-episodes (the baseline setter of each among them, both sizes) replayed equal to EXP-0190's
# rows, `s6` replayed equal on a seeded sample, no contract failure. EXP-0192's 100 `buf:peak` rows at 12 are reused by
# hash where the job key, the arm's pins and the world's hash are equal, and a seeded sample of them is replayed equal.

READ_FORMAT = "rb-buffer-read-v1"
READ_KIND = "development read by reuse"
READ_ARM = "buf:peak"
S7_ARM = "s7"  # rebuild ruling 88 (3c208570): `s7`'s development read by reuse, its fidelity to the arm per cell
FIDELITY_UNITS, FIDELITY_FILL = 0.99, 0.01  # s7's cell ratio over the arm's at least 0.99; worst fill within 0.01
EXP0193_READING = REPO / "experiments/EXP-0193-rb-buffer-read/artifacts/reading.json"  # the arm's cells
EXP0193_READING_SHA256: str | None = "873bead532f217bce41ea3a15f9362cb9f04a71d480bc6a1d14b06f1d3b750bf"  # EXP-0193's
FIDELITY_REF = "fidelity_ref.json"  # the arm's reading copied into an s7 read's directory (pinned by sha256)
S7_ROUNDS = (1, 2)  # ruling 88: the first read, and the read after the one further round
READ_LINE = 12.0  # the superviser's allowance (ruling 88): an estimate above it is no run (exit 3)
READ_SIZES = (12, 42)
EXP0192_ART = REPO / "experiments/EXP-0192-rb-buffer-check/artifacts"
EXP0192_ROWS = EXP0192_ART / "rows.jsonl"
EXP0192_ROWS_SHA256 = "9457fee4d5e1b823fb70d1e40b751da83af2da9bb523ace44df3a5e67323acaa"
EXP0192_PLAN = EXP0192_ART / "plan.json"
EXP0192_PLAN_SHA256 = "8d622865279916712e9728bab317ef5eae149a1ccf1aebbd84056e3a4a40f577"
EXP0192_DIGESTS = EXP0192_ART / "config_digests.json"  # its episodes' world hashes, from its dataset by a query
EXP0192_DIGESTS_SHA256 = "27e3cf3d0aae9d9ddfb437df1517a9922af7829801ffe39e5319aaa3a789fbf3"
EXP0190_VERDICT = REPO / "experiments/EXP-0190-gate-v4-report/artifacts/report/verdict.json"
EXP0190_VERDICT_SHA256 = "609f5c78114d1816c67e3bec4782c94b60c62161b3b12650a57f6b24ba48351a"
CHECK_SALT = "rb-buffer-read-checks-v1"
MEMBER_CHECKS = {12: 12, 42: 6}  # world-episodes; each plays its baseline setter and one seeded other member
S6_CHECKS = {12: 4, 42: 2}
REUSE_CHECKS = 4
ARM_PINS = ("window", "peak", "peak_of", "expand_at", "horizon", "dry_run", "registry_version")
VERDICT_FILE, RESILIENCE_FILE = "verdict.json", "resilience.csv"
DIGESTS_QUERY = Path(__file__).resolve().parent / "events" / "analyses" / "buffer_config_digests.sql"  # named literally


def config_digests(dataset: Path, rows: Path = EXP0192_ROWS, manifest: Path = EXP0192_ART / "manifest.json") -> str:
    """`config_digests.json` rebuilt from a dataset (EXP-0192's) by `buffer_config_digests.sql`: per reused-arm row's
    key its episode's world hash; the text the read pins."""
    from .events import store

    con = store.connect()
    con.execute("SET threads = 1")
    con.execute("SET memory_limit = '400MB'")
    store.attach_views(con, Path(dataset))
    dig = {int(e): c for e, c in con.execute(DIGESTS_QUERY.read_text()).fetchall()}
    out = {}
    for r in (json.loads(x) for x in Path(rows).read_text().splitlines()):
        if r.get("arm") == READ_ARM:
            out[r["key"]] = dig[int(r["es_episode_id"])]
    return json.dumps({"format": "rb-buffer-config-digests-v2", "arm": READ_ARM, "query": DIGESTS_QUERY.name,
                       "query_sha256": LB._sha(DIGESTS_QUERY), "dataset_manifest_sha256": LB._sha(Path(manifest)),
                       "rows_sha256": LB._sha(Path(rows)), "digests": dict(sorted(out.items()))},
                      indent=1, sort_keys=True) + "\n"


def _rank(*parts: object) -> str:
    return hashlib.sha256("|".join([CHECK_SALT, *map(str, parts)]).encode()).hexdigest()


def read_worlds(reg: Any, filters: Mapping[str, Any] | None = None) -> list[tuple[Any, tuple[int, ...]]]:
    """Every development gate and guard world of the set at 12 and 42 with every episode (EXP-0190's world-episodes);
    dry runs filter by size, family, regime, worlds per size and episodes per world."""
    from .registry import DEVELOPMENT, GATE, GUARD

    f = filters or {}
    sizes = tuple(int(x) for x in f.get("sizes") or READ_SIZES)
    out, per = [], defaultdict(int)
    for e in sorted(reg.entries, key=lambda e: e.id):
        if e.split != DEVELOPMENT or e.size not in sizes or e.status not in (GATE, GUARD):
            continue
        if f.get("families") and e.family not in f["families"] or f.get("regimes") and e.regime not in f["regimes"]:
            continue
        if f.get("max_worlds") and per[e.size] >= f["max_worlds"]:
            continue
        per[e.size] += 1
        eps = tuple(e.episode_seeds)[: f["episodes_per_world"]] if f.get("episodes_per_world") else tuple(e.episode_seeds)
        out.append((e, eps))
    return out


def read_plan(reg: Any, horizon: int, filters: Mapping[str, Any] | None = None, arm: str = READ_ARM) -> list[dict]:
    """The arm's candidate job of every world-episode and, on a shocked world, its twin (`gate_cli.build_jobs`), each
    with the gate job's world hash (the twin's: the shock-free twin's)."""
    from dataclasses import replace

    from . import gate_cli as g
    from . import gate_rebuilt as grb
    from .events.world import config_digest as world_digest
    from .gate import CANDIDATE, TWIN
    from .resilience import shock_free_twin
    from .roster import Roster, RosterMember
    from .routing_audit import config_digest

    one = Roster(name="buffer", replicates=1, members=(
        RosterMember("entity_planner_buyahead_k5_rf5_ex", "makeable_split", "joint_stack", False),))
    jobs = []
    for e, eps in read_worlds(reg, filters):
        cfg = e.config()
        twin_cfg = shock_free_twin(cfg) if e.regime == "shocked" else None
        for ep in eps:
            ee = replace(e, episode_seeds=(int(ep),))
            for j in g.build_jobs([ee], one, grb.SUBJECT, twin_worlds={e.id} if twin_cfg is not None else ()):
                if j["subject"] not in (CANDIDATE, TWIN):
                    continue
                twin = j["subject"] == TWIN
                job = dict(j) | {"arm": arm, "kind": "arm", "family": e.family, "twin": twin,
                                 "config_digest": config_digest(twin_cfg if twin else cfg),
                                 "world_digest": world_digest(twin_cfg if twin else cfg)}
                jobs.append(job | {"key": key_of(job)})
    return jobs


def reuse_rows(jobs: Sequence[Mapping[str, Any]], horizon: int, reg: Any) -> tuple[list[dict], list[str]]:
    """EXP-0192's `buf:peak` rows reused for the read's candidate jobs at 12 whose key, arm pins and world hash are
    equal (each checked per row); returns the reused rows (marked) and why none was reused, if so."""
    why: list[str] = []
    for p, want in ((EXP0192_ROWS, EXP0192_ROWS_SHA256), (EXP0192_PLAN, EXP0192_PLAN_SHA256),
                    (EXP0192_DIGESTS, EXP0192_DIGESTS_SHA256)):
        if not p.is_file() or LB._sha(p) != want:
            why.append(f"{p.name} does not hash to its pin")
    if why:
        return [], why
    pins = json.loads(EXP0192_PLAN.read_text())["pins"]
    now = {"window": WINDOW, "peak": PEAK, "peak_of": dict(PEAK_OF), "expand_at": EXPAND_AT, "horizon": horizon,
           "dry_run": False, "registry_version": reg.version}
    diff = [k for k in ARM_PINS if pins.get(k) != now[k]]
    if diff:
        return [], [f"EXP-0192's pins differ in {diff}"]
    digests = json.loads(EXP0192_DIGESTS.read_text())["digests"]
    old = {r["key"]: r for r in (json.loads(x) for x in EXP0192_ROWS.read_text().splitlines())
           if r.get("arm") == READ_ARM}
    out = []
    for j in jobs:
        r = old.get(j["key"])
        if r is None or j["twin"] or int(j["size"]) != SIZE:
            continue
        if digests.get(j["key"]) != j["world_digest"]:
            why.append(f"{j['key']}: the world hash differs from EXP-0192's")
            continue
        out.append(dict(r) | {"reused": "EXP-0192", "twin": False})
    return out, why


def member_setters(reference: Path = EXP0190_EPISODES) -> dict[tuple[str, int], tuple[str, list[str]]]:
    """Per EXP-0190 world-episode its baseline-setting member (the largest replicate-mean units after W; ties by
    name) and its members, from EXP-0190's rows."""
    from . import gate as G
    from . import gate_cli as g

    by: dict[tuple[str, int], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for x in g.read_rows(reference):
        if x.subject == G.CANDIDATE or G.is_twin(x.subject) or G.is_reference(x.subject):
            continue
        w = G.after_warmup(x, int(x.warmup_cycles)) if G.has_after_warmup(x) else x
        by[(x.world, int(x.episode))][x.subject].append(float(w.units))
    out = {}
    for k, m in by.items():
        means = {s: statistics.fmean(v) for s, v in m.items()}
        best = max(sorted(means), key=lambda s: means[s])
        out[k] = (best, sorted(means))
    return out


def check_jobs(reg: Any, jobs: Sequence[Mapping[str, Any]], reused: Sequence[Mapping[str, Any]],
               filters: Mapping[str, Any] | None = None) -> list[dict]:
    """The three checks' plays, seeded (`CHECK_SALT`): per size `MEMBER_CHECKS` world-episodes, spread over the
    family x regime cells in seeded order, each its baseline setter and one seeded other member (replicate 0);
    `S6_CHECKS` world-episodes of `s6` (`own`), half per family; `REUSE_CHECKS` reused rows replayed."""
    from dataclasses import replace

    from . import gate_cli as g
    from . import gate_rebuilt as grb
    from .gate_events import job_key_text
    from .roster import ROSTER_V4, load_roster

    f = filters or {}
    roster = load_roster(ROSTER_V4)
    entries = {e.id: e for e in reg.entries}
    cand = {(j["world"], int(j["episode"])): j for j in jobs if not j["twin"]}
    setters = member_setters()
    out = []

    def cells(size: int) -> list[list[tuple[str, int]]]:
        by: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
        for (w, ep), j in cand.items():
            if int(j["size"]) == size:
                by[(j["family"], j["regime"])].append((w, ep))
        return [sorted(v, key=lambda k: _rank("we", *k)) for _c, v in sorted(by.items())]

    def take(size: int, n: int, tag: str) -> list[tuple[str, int]]:
        cs, picked, i = cells(size), [], 0
        while len(picked) < n and any(cs):
            c = cs[i % len(cs)]
            if c:
                picked.append(c.pop(0))
            i += 1
        return picked

    for size in sorted({int(j["size"]) for j in cand.values()}):
        n_m = f.get("member_checks", MEMBER_CHECKS.get(size, 0))
        for w, ep in take(size, n_m, "member"):
            if (w, ep) not in setters:
                raise ValueError(f"{w}/{ep}: a sampled world-episode without an EXP-0190 member row")
            best, members = setters[(w, ep)]
            other = sorted((m for m in members if m != best), key=lambda m: _rank("other", w, ep, m))[0]
            ee = replace(entries[w], episode_seeds=(int(ep),))
            for m in (best, other):
                (mj,) = [x for x in g.build_jobs([ee], roster, grb.SUBJECT) if x["subject"] == m and x["replicate"] == 0]
                out.append(dict(mj) | {"kind": "check_member", "family": entries[w].family, "setter": m == best,
                                       "key": job_key_text(mj | {"subject": f"check:{m}"})})
        n_s = f.get("s6_checks", S6_CHECKS.get(size, 0))
        fams = sorted({k[0] for k in [(j["family"],) for j in cand.values() if int(j["size"]) == size]})
        per_fam = {fam: sorted([k for k, j in cand.items() if int(j["size"]) == size and j["family"] == fam],
                               key=lambda k: _rank("s6", *k)) for fam in fams}
        picks: list[tuple[str, int]] = []
        while len(picks) < n_s and any(per_fam.values()):
            for fam in fams:
                if per_fam[fam] and len(picks) < n_s:
                    picks.append(per_fam[fam].pop(0))
        for k in picks:
            j = dict(cand[k]) | {"arm": "own", "kind": "check_s6"}
            out.append(j | {"key": job_key_text(j | {"subject": "check:s6"})})
    n_r = f.get("reuse_checks", REUSE_CHECKS)
    for r in sorted(reused, key=lambda r: _rank("reuse", r["key"]))[:n_r]:
        j = dict(cand[(r["world"], int(r["episode"]))]) | {"kind": "check_reuse", "ref_key": r["key"]}
        out.append(j | {"key": job_key_text(j | {"subject": "check:reuse"})})
    return out


def _row_diff(got: Mapping[str, Any], want: Mapping[str, Any]) -> list[str]:
    return sorted(k for k, v in want.items() if str(got.get(k, "")) != str(v))


def check_problems(checks: Sequence[Mapping[str, Any]], planned: Sequence[str], full: bool,
                   reference: Path = EXP0190_EPISODES) -> tuple[list[str], dict[str, Any]]:
    """The checks' rows against their references: a member and `s6` against EXP-0190's row of the same world,
    episode, subject and replicate on every field it holds; a reused row's replay against EXP-0192's row. Every planned
    check must be there. Off horizon 100 (a dry run) the plays are made and the comparisons skipped."""
    have = {c["key"] for c in checks}
    bad = [f"check not played: {k}" for k in sorted(set(planned) - have)[:20]]
    summary: dict[str, Any] = {"members": 0, "setters": 0, "s6": 0, "reuse": 0, "compared": full}
    if any(c["kind"] == "check_s7" for c in checks):  # only where it plays: EXP-0193 / EXP-0195's checks hold no `s7`
        summary["s7"] = 0
    ref: dict[tuple[str, int, str, int], dict[str, str]] = {}
    if full:
        with reference.open(newline="") as fh:
            for d in csv.DictReader(fh):
                ref[(d["world"], int(d["episode"]), d["subject"], int(d["replicate"]))] = d
        old = {r["key"]: r for r in (json.loads(x) for x in EXP0192_ROWS.read_text().splitlines())}
        s7_ref = {(r["world"], int(r["episode"])): r["row"] for r in (json.loads(x) for x in
                  (EXP0193_READING.parents[2] / "EXP-0195-rb-s7-read/artifacts/rows.jsonl").read_text().splitlines())
                  if not r.get("twin")} if any(c["kind"] == "check_s7" for c in checks) else {}
    for c in checks:
        k = c["kind"].split("_")[1]
        summary[{"member": "members", "s6": "s6", "reuse": "reuse", "s7": "s7"}[k]] += 1
        summary["setters"] += int(bool(c.get("setter")))
        if not full:
            continue
        if c["kind"] == "check_reuse":
            want = old[c["ref_key"]]["row"]
        elif c["kind"] == "check_s7":  # add-sealed-read-v4 D2: `s7` against EXP-0195's development rows
            want = s7_ref.get((c["world"], int(c["episode"])))
            if want is None:
                bad.append(f"check_s7 {c['world']}/{c['episode']}: no EXP-0195 row")
                continue
        else:
            want = ref.get((c["world"], int(c["episode"]), c["subject"], int(c["replicate"])))
            if want is None:
                bad.append(f"{c['kind']} {c['world']}/{c['episode']} {c['subject']}: no EXP-0190 row")
                continue
        diff = _row_diff(c["row"], want)
        if diff:
            bad.append(f"{c['kind']} {c['world']}/{c['episode']} {c['subject']}: differs in {diff[:6]}")
    return bad, summary


def read_report(rows: Sequence[Mapping[str, Any]], sizes: Sequence[int], reference: Path = EXP0190_EPISODES,
                params: Path | None = None) -> Any:
    """`gate.compute_report` on the arm's candidate and twin rows (EXP-0192's reused rows among them) with EXP-0190's
    member rows of the same world-episodes, every clause, at the read's sizes."""
    from . import gate as G
    from . import gate_cli as g
    from .gate import PARAMS_V4, load_side_effect_params
    from .roster import ROSTER_V4, load_roster

    mine = [G.row_from_dict(r["row"]) for r in rows]
    eps = {(x.world, x.episode) for x in mine}
    members = [x for x in g.read_rows(reference) if (x.world, x.episode) in eps and x.subject != G.CANDIDATE
               and not G.is_twin(x.subject) and not G.is_reference(x.subject)]
    reg = registry()
    fam = {e.id: e.family for e in reg.entries}
    guards = {e.id for e in reg.entries if e.status == "guard"}
    return G.compute_report(members + mine, load_roster(ROSTER_V4), load_side_effect_params(params or PARAMS_V4),
                            reg.version, gate_sizes=tuple(sizes), world_family={w: fam[w] for w, _ in eps},
                            guard_worlds=guards)


def machinery_problems(reference: Path = EXP0190_EPISODES) -> list[str]:
    """The read's verdict code on EXP-0190's own candidate rows gives EXP-0190's verdict (overall and failing
    clauses): the machinery that reads the arm, checked on the report it reuses."""
    from . import gate as G
    from . import gate_cli as g

    if not EXP0190_VERDICT.is_file() or LB._sha(EXP0190_VERDICT) != EXP0190_VERDICT_SHA256:
        return [f"{EXP0190_VERDICT.name} does not hash to its pin"]
    cand = [{"row": G.row_to_dict(x)} for x in g.read_rows(reference) if x.subject in (G.CANDIDATE, G.TWIN)]
    rep = read_report(cand, READ_SIZES, reference)
    want = {k: v for k, v in json.loads(EXP0190_VERDICT.read_text()).items() if k != "reference"}
    got = {k: v for k, v in json.loads(rep.to_json()).items() if k != "reference"}  # the merge (EXP-0191) added it
    return [f"EXP-0190's rows through the read's verdict code differ in {k}"
            for k in sorted(set(want) | set(got)) if want.get(k) != got.get(k)]


def read_cells(report: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for c in report.regimes:
        out[f"gate_{c.size}_{c.regime}"] = {"ratio": c.mean_ratio, "worst_fill": c.worst_fill_ratio}
    for c in report.guards or ():
        out[f"guard_{c.size}_{c.regime}"] = {"ratio": c.mean_ratio, "worst_fill": c.worst_fill_ratio}
    out["losing_worlds"] = sorted(w.world for w in report.worlds if w.gating and w.ratio is not None and w.ratio < 1.0)
    return out


def read_reading(report: Any) -> dict[str, Any]:
    """Ruling 88's pre-stated reading: `target_clears` when the verdict has no failing clause, else the failing
    clauses named (the director reads the arm's events at 42 before any fit)."""
    failing = list(report.failing_clauses)
    return {"reading": "target_clears" if not failing else "target_fails", "failing_clauses": failing,
            "overall": report.overall}


def failing_cells(report: Any) -> list[str]:
    """The cells (`gate_<size>_<regime>` / `guard_<size>_<regime>`, as `read_cells`) of every failing clause: a
    clause scoped by size and regime is a guard cell's when its detail names the guard worlds, else the gate cell's;
    a clause scoped by world is its world's cell."""
    reg = registry()
    ent = {e.id: e for e in reg.entries}
    out = set()
    for c in report.clauses:
        if c.passed:
            continue
        for f in c.failures:
            if f.world is not None and f.world in ent:
                e = ent[f.world]
                out.add(f"{'guard' if e.status == 'guard' else 'gate'}_{e.size}_{e.regime}")
            elif f.size is not None and f.regime is not None:
                out.add(f"{'guard' if str(f.detail).startswith('guard worlds') else 'gate'}_{f.size}_{f.regime}")
    return sorted(out)


def thin_cells(report: Any, arm_reading: Mapping[str, Any], fid: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Rebuild ruling 89 (420ccf21): per gate and guard cell the break-even fidelity, the cell's margin (a gate cell's
    units margin, a guard cell's no-regression margin) over the arm's ratio
    (`s7` clears the margin only at that share of the arm or better), beside `s7`'s ratio over the arm's to three
    decimals; thinnest first (`ws_heavy` 42 shocked: 1.10 / 1.116 = 0.986). Reported, never deciding."""
    out = []
    for kind, cells in (("gate", report.regimes), ("guard", report.guards or ())):
        for c in cells:
            k = f"{kind}_{c.size}_{c.regime}"
            arm = (arm_reading.get("cells") or {}).get(k, {}).get("ratio")
            if not arm or c.margin is None:
                continue
            out.append({"cell": k, "margin": c.margin, "arm_ratio": round(arm, 3),
                        "break_even": round(c.margin / arm, 3),
                        "s7_over_arm": round(fid[k]["units"], 3) if k in fid else None})
    return sorted(out, key=lambda r: -r["break_even"])


def fidelity_reading(doc: Mapping[str, Any], arm_reading: Mapping[str, Any], failing: Sequence[str] = (),
                     s7_round: int = 1) -> dict[str, Any]:
    """Rebuild ruling 88 (3c208570, question 7): `s7`'s fidelity to the arm per cell (size, regime, gate or guard; the
    gate cells are `ws_heavy`'s, the guard cells `sparse_wide`'s): its cell ratio over the arm's (EXP-0193's
    `reading.json` cells) at least `FIDELITY_UNITS` and its worst fill no more than `FIDELITY_FILL` below the arm's.
    `leads_to` (3c208570, the review of 5.6): a clear verdict ends the refit (fidelity reported); a failing clause
    whose own cell has fidelity short is one further round on `s7`'s own states and the read again, once (`s7_round`
    1; the read after it, round 2, never asks for another); with fidelity held in the failing cells the target fails
    there and goes back to the director. A cell missing from either reading, or without a ratio, is a problem (the
    read is invalid), never held."""
    cells, ref = doc.get("cells") or {}, arm_reading.get("cells") or {}
    fid, problems = {}, []
    for k in sorted(set(cells) | set(ref)):
        v, w = cells.get(k), ref.get(k)
        if k == "losing_worlds":
            continue
        if not isinstance(v, dict) or not isinstance(w, dict) or v.get("ratio") is None or not w.get("ratio") \
                or v.get("worst_fill") is None or w.get("worst_fill") is None:
            problems.append(f"fidelity: cell {k} undefined in s7's or the arm's reading")
            continue
        units = v["ratio"] / w["ratio"]
        fill = v["worst_fill"] - w["worst_fill"]
        fid[k] = {"units": units, "worst_fill_diff": fill,
                  "held": bool(units >= FIDELITY_UNITS and fill >= -FIDELITY_FILL)}
    short = sorted(k for k, v in fid.items() if not v["held"])
    bad_cells = [k for k in failing if k not in fid]
    problems += [f"fidelity: the failing cell {k} has no fidelity" for k in bad_cells]
    if not doc.get("failing_clauses"):
        leads = "refit_done"
    elif s7_round >= 2:
        leads = "back_to_director"
    else:
        leads = "further_round" if any(k in short for k in failing) else "back_to_director"
    return {"fidelity": fid, "fidelity_short": short, "failing_cells": list(failing), "s7_round": s7_round,
            "fidelity_problems": problems, "leads_to": leads}


def episode_references(rs: Sequence[Any], roster: Any) -> tuple[dict[str, float | None], int]:
    """One world-episode's run-down references (`run_down_by_reference`): the working capacity at the end of the
    harness's member, of ADR-0079's member, and the least, the median and the most among the tied members that are
    measurable (None for the three when none is: those episodes are left out of the three columns); and the tied
    count."""
    from . import gate as G

    def stat(mid: str) -> float | None:
        ok, v = G.run_down_statistic(sorted((r for r in rs if r.subject == mid), key=lambda r: r.replicate),
                                     G.WORKING_CAPACITY)
        return v if ok else None

    tied = G.tied_members(rs, roster)
    we = sorted(v for v in (stat(m) for m in tied) if v is not None)
    return ({"harness": stat(G.reference_member(rs, roster)),
             "least_tied": stat(G.run_down_reference_member(rs, roster, G.WORKING_CAPACITY, G.LEAST_TIED)),
             "least": we[0] if we else None, "median": statistics.median(we) if we else None,
             "most": we[-1] if we else None}, len(tied))


def run_down_by_reference(rows: Sequence[Mapping[str, Any]], reference: Path = EXP0190_EPISODES) -> dict[str, Any]:
    """Rebuild ruling 90 (2d28724e) and add-run-down-tie-reference D2 / the spec's "alternatives are reported",
    reported, never deciding: the paired run-down guard per guard cell under each choice of the member that sets
    the baseline, by the gate's own functions on EXP-0190's member rows after the warm-up: `harness` = against
    `reference_member` (the smallest id among the tied), `least_tied` = against `run_down_reference_member(...,
    least_tied)` (ADR-0079's rule), and the `least`, `median` and `most` working capacity at the end among the tied
    members (`tied_members`, `run_down_statistic`); per world-episode min(1, c / v) (1 when v is 0), world = mean over
    its episodes, cell = mean over its worlds; also the tied share of the roster."""
    from . import gate as G
    from . import gate_cli as g
    from .roster import ROSTER_V4, load_roster

    roster = load_roster(ROSTER_V4)
    by: dict[tuple[str, int], list[Any]] = defaultdict(list)
    for x in g.read_rows(reference):
        if x.subject == G.CANDIDATE or G.is_twin(x.subject) or G.is_reference(x.subject):
            continue
        by[(x.world, int(x.episode))].append(G.after_warmup(x, int(x.warmup_cycles)) if G.has_after_warmup(x)
                                              else x)
    ent = {e.id: e for e in registry().entries}
    per: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    tied_share: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for r in rows:
        if r.get("twin") or ent[r["world"]].status != "guard":
            continue
        refs, n_tied = episode_references(by[(r["world"], int(r["episode"]))], roster)
        c = float(r["row"]["working_end"])
        cell = f"guard_{ent[r['world']].size}_{ent[r['world']].regime}"
        for name, v in refs.items():
            if v is None and name in ("least", "median", "most"):
                continue  # no measurable tied member on this episode: out of the three columns
            per[cell][name][r["world"]].append(G.capped_ratio(c, v))
        tied_share[cell][r["world"]].append(n_tied / len(roster.member_ids))
    out = {}
    for cell in sorted(per):
        out[cell] = {name: (round(statistics.fmean(statistics.fmean(v) for v in ws.values()), 6) if ws else None)
                     for name, ws in ((n, per[cell].get(n, {})) for n in ("harness", "least_tied", "least",
                                                                           "median", "most"))}
        out[cell]["tied_share"] = round(statistics.fmean(statistics.fmean(v) for v in tied_share[cell].values()), 4)
        out[cell]["worlds"] = len(per[cell]["harness"])
    return out


def read_timing_jobs(jobs: Sequence[dict]) -> list[dict]:
    """The first world-episode of each size x family x regime: its candidate and, on a shocked world, its twin."""
    seen: dict[tuple[int, str, str], tuple[str, int]] = {}
    for j in jobs:
        seen.setdefault((int(j["size"]), j["family"], j["regime"]), (j["world"], int(j["episode"])))
    picks = set(seen.values())
    return [j for j in jobs if (j["world"], int(j["episode"])) in picks]


def _read_key(j: Mapping[str, Any]) -> tuple[int, str, str]:
    return (int(j["size"]), j.get("family") or ("ws_heavy" if "ws_heavy" in j["world"] else "sparse_wide"), j["regime"])


def read_price(jobs: Sequence[dict], secs: Mapping[tuple[int, str, str], float], type_: str, done_cpu: float,
               done_keys: Sequence[str], close_s: float = 0.0) -> dict[str, Any]:
    """`price` by size x family x regime: every play still to come (a check at its cell's candidate seconds, an upper
    bound: a member plays faster), the serial merge of the recorded ones, the setup and the tail; the line 12."""
    w = VCPU[type_]
    cpu, longest, missing, todo = done_cpu, 0.0, [], 0
    for j in jobs:
        s = secs.get(_read_key(j))
        if s is None:
            missing.append("|".join(map(str, _read_key(j))))
            continue
        longest = max(longest, s * LONGEST)
        if j["key"] not in done_keys:
            cpu += s
            todo += int(j["kind"] == "arm")
    merge = close_s * todo * MARGIN
    wall = max(cpu / w, longest) * MARGIN + merge + SETUP_S + TAIL_S
    est = wall * w / 3600
    return {"type": type_, "workers": w, "cpu_s": round(cpu, 1), "longest_s": round(longest, 1), "margin": MARGIN,
            "close_s_per_episode": round(close_s, 4), "merge_s": round(merge, 1), "wall_s": round(wall, 1),
            "estimate_vcpu_h": round(est, 3), "stop_vcpu_h": round(STOP_FACTOR * est, 3), "tail_s": TAIL_S,
            "line": READ_LINE, "run": est <= READ_LINE and not missing, "missing": sorted(set(missing))}


def run_read(out: Path, *, workers: int, type_: str, source_commit: str, models: str, head: str, dataset: str | None,
             dry_run: bool = False, horizon: int = 100, filters: Mapping[str, Any] | None = None,
             log: Callable[[str], None] = print, arm: str = READ_ARM, s7_models: str | None = None,
             fidelity: str | None = None, s7_round: int = 1) -> int:
    """EXP-0193 (rebuild ruling 88): the plan, EXP-0192's rows reused, the timing step and the price (the line 12),
    the plays and the checks, then `finalise_read`."""
    import shutil

    from .events import store
    from .gate_rebuilt import checkpoint_problems

    filters = dict(filters or {})
    if not dry_run and (filters or horizon != 100):
        raise ValueError("filters or another horizon need --dry-run")
    if not dry_run and (len(source_commit) != 40 or any(c not in "0123456789abcdef" for c in source_commit)):
        raise ValueError("a real read needs a full 40-hex --source-commit")
    if not dry_run and LB._sha(EXP0190_EPISODES) != EXP0190_EPISODES_SHA256:
        raise ValueError(f"{EXP0190_EPISODES} does not hash to the pinned EXP-0190 reference")
    pair = (str(models), str(head))
    bad = checkpoint_problems({"rebuilt_models": pair[0], "rebuilt_head": pair[1]},
                              {"rebuilt_models": LB._sha(Path(models)), "rebuilt_head": LB._sha(Path(head))})
    if bad:
        raise ValueError(f"the checkpoint pair is not s6's: {bad}")
    if arm not in (READ_ARM, S7_ARM):
        raise ValueError(f"a read is of {READ_ARM} or {S7_ARM}, not {arm!r}")
    if arm == S7_ARM and (not s7_models or not Path(s7_models).is_file()):
        raise ValueError("an s7 read needs --s7-models (its checkpoint)")
    if arm == S7_ARM and s7_round not in S7_ROUNDS:
        raise ValueError(f"an s7 read is round {S7_ROUNDS}, not {s7_round}")
    if arm == S7_ARM and not dry_run:  # the arm's cells: EXP-0193's reading.json, pinned
        if fidelity is not None and Path(fidelity).resolve() != EXP0193_READING.resolve():
            raise ValueError("a real s7 read reads EXP-0193's reading.json, no other")
        fidelity = str(EXP0193_READING)
        if EXP0193_READING_SHA256 is None or not EXP0193_READING.is_file() or \
                LB._sha(EXP0193_READING) != EXP0193_READING_SHA256:
            raise ValueError("EXP-0193's reading.json is not pinned or does not hash to its pin")
    reg = registry()
    jobs = read_plan(reg, horizon, filters, arm)
    if arm == S7_ARM:
        jobs = [j | {"s7_models": str(s7_models)} for j in jobs]
        reused, why = [], []
    else:
        reused, why = reuse_rows(jobs, horizon, reg)
    if not dry_run and arm == READ_ARM and (why or len(reused) != 100):
        raise ValueError(f"EXP-0192's rows are not reusable as planned (100): {len(reused)} reused, {why[:3]}")
    checks = check_jobs(reg, jobs, reused, filters)
    reused_keys = {r["key"] for r in reused}
    dataset = dataset or out.name
    out.mkdir(parents=True, exist_ok=True)
    pins = {"format": READ_FORMAT, "kind": READ_KIND, "driver": DRIVER, "dataset": dataset, "horizon": horizon,
            "dry_run": dry_run, "filters": filters, "registry_version": reg.version, "arm": arm,
            "window": WINDOW, "peak": PEAK, "peak_of": dict(PEAK_OF), "expand_at": EXPAND_AT,
            "close_batch": CLOSE_BATCH, "line": READ_LINE, "source_commit": source_commit,
            "reference_sha256": LB._sha(EXP0190_EPISODES), "exp0192_rows_sha256": LB._sha(EXP0192_ROWS),
            "sizes": sorted({int(j["size"]) for j in jobs}), "jobs": [j["key"] for j in jobs],
            "reused": sorted(reused_keys), "checks": [c["key"] for c in checks]}
    if arm == S7_ARM:  # the s7 read's own pins (absent from the arm's, so EXP-0193's plan is unchanged)
        pins |= {"s7_sha256": LB._sha(Path(s7_models)), "s7_round": s7_round,  # type: ignore[arg-type]
                 "fidelity_sha256": LB._sha(Path(fidelity)) if fidelity else None}
    plan_p = out / "plan.json"
    if plan_p.exists() and json.loads(plan_p.read_text())["pins"] != pins:
        raise ValueError(f"{out} holds a read with other pins; refusing to resume")
    if not plan_p.exists():
        _write(plan_p, {"pins": pins, "host": {"machine": platform.machine(), "node": platform.node()}})
    if arm == S7_ARM and fidelity and not (out / FIDELITY_REF).exists():  # the reference travels with the read
        (out / FIDELITY_REF).write_bytes(Path(fidelity).read_bytes())
    con = store.connect(memory="2GB")
    done = LB._rows(out)
    if not any(r.get("reused") for r in done):
        for r in reused:
            LB._append(out / ROWS, r)
        done = LB._rows(out)
    LB._close(out, con, [r["es_episode_id"] for r in done if r.get("es_episode_id") and not r.get("reused")], log)
    convert_driver(out, con)
    staged = out / "events" / LB.STAGING
    if staged.is_dir():
        shutil.rmtree(staged)
    play_jobs = [j for j in jobs if j["key"] not in reused_keys]
    tj = read_timing_jobs(play_jobs)
    tkeys = [j["key"] for j in tj]
    t_todo = [j for j in tj if j["key"] not in {r["key"] for r in done}]
    timing_p = out / "timing_close.json"
    if t_todo:
        log(f"[buffer] read timing: {len(t_todo)} plays")
        failed, close_s, closed = _play_all(out, t_todo, dataset, workers, horizon, pair, con, log)
        _write(timing_p, {"close_s": round(close_s, 4), "episodes": closed})
        if failed:
            return 2
    done = LB._rows(out)
    sizes_p = out / "sizes.json"
    if not sizes_p.exists():
        per: dict[tuple[int, str, str], list[float]] = defaultdict(list)
        for r in done:
            if r["key"] in tkeys and not r.get("reused"):
                per[_read_key(r)].append(float(r["seconds"]))
        secs = {k: statistics.fmean(v) for k, v in per.items()}
        old: dict[tuple[int, str, str], list[float]] = defaultdict(list)
        for r in done:  # a cell with nothing to play but checks: EXP-0192's measured seconds (a ccx33)
            if r.get("reused"):
                old[_read_key(r)].append(float(r["seconds"]))
        secs |= {k: statistics.fmean(v) for k, v in old.items() if k not in secs}
        tc = json.loads(timing_p.read_text()) if timing_p.exists() else {}
        close = tc["close_s"] / tc["episodes"] if tc.get("episodes") else None
        sp = read_price(play_jobs + checks, secs, type_, sum(float(r["seconds"]) for r in done if r["key"] in tkeys
                                                             and not r.get("reused")), tkeys, close or 0.0)
        if close is None and not dry_run:
            sp["run"], sp["missing"] = False, sorted(set(sp["missing"]) | {"close_s"})
        if dry_run:
            sp["run"] = True
        _write(sizes_p, sp | {"seconds": {"|".join(map(str, k)): round(v, 3) for k, v in secs.items()}})
    sp = json.loads(sizes_p.read_text())
    if not sp["run"]:
        log(f"[buffer] no read: estimate {sp['estimate_vcpu_h']} over {READ_LINE} ({sp.get('missing', [])[:3]})")
        return 3
    log(f"[buffer] read estimate {sp['estimate_vcpu_h']} vCPU-h, stop {sp['stop_vcpu_h']}")
    have = {r["key"] for r in LB._rows(out)} | {c["key"] for c in _lines(out / CHECKS)}
    rest = [j for j in play_jobs + checks if j["key"] not in have]
    _play_all(out, rest, dataset, workers, horizon, pair, con, log)  # a failed play is a contract failure row
    return finalise_read(out, dataset, source_commit, con, log)


def _lines(path: Path) -> list[dict]:
    """A JSON-lines file's rows (none when absent; a torn last line is left out)."""
    if not path.exists():
        return []
    text = path.read_text()
    return [json.loads(x) for x in text[: text.rfind("\n") + 1].splitlines() if x.strip()]


def verdict_text(report: Any) -> str:
    """`verdict.json`: the report's verdict marked as a development read by reuse (ruling 88)."""
    return json.dumps(report.to_dict() | {"kind": READ_KIND}, indent=2, sort_keys=True) + "\n"


def resilience_text(rows: Sequence[Mapping[str, Any]]) -> str:
    """`resilience.csv` (reported only, as the report writes it): each candidate row on a shocked world against its
    twin (`gate.resilience_table`), the worlds' resilience window and tolerance from `gate_cli.job_grid`."""
    from . import gate as G
    from . import gate_cli as g

    reg = registry()
    worlds = sorted({r["world"] for r in rows})
    entries = [e for e in reg.entries if e.id in worlds]
    params = g.grid_resilience(g.job_grid(entries, None, twins=True, families=True))
    return G.resilience_to_csv(G.resilience_table([G.row_from_dict(r["row"]) for r in rows], params))


def _read_state(out: Path, con: Any) -> tuple[dict, list[dict], list[dict], list[str], dict[str, Any]]:
    """The read's pins, rows and checks, and its problems from the rows and the dataset (no verdict)."""
    from . import gate_events as ge

    pins = json.loads((out / "plan.json").read_text())["pins"]
    rows, checks = LB._rows(out), _lines(out / CHECKS)
    recorded = [r for r in rows if not r.get("reused")]
    bad = ge.verify(out, con)
    have = ge.episode_ids(out, con)
    want = {int(r["es_episode_id"]) for r in recorded}
    bad += [f"row without an episode: {e}" for e in sorted(want - have)[:20]]
    bad += [f"episode without a row: {e}" for e in sorted(have - want)[:20]]
    bad += [f"unplayed: {k}" for k in sorted(set(pins["jobs"]) - {r["key"] for r in rows})[:20]]
    bad += [f"reused row missing: {k}" for k in sorted(set(pins["reused"]) - {r["key"] for r in rows
                                                                              if r.get("reused")})[:20]]
    ok_keys = {r["key"] for r in rows} | {c["key"] for c in checks}
    fails = [f for f in _lines(out / FAILURES) if f["key"] not in ok_keys]  # a later success supersedes a failure
    bad += [f"contract failure: {f['key']} {f.get('check')}" for f in fails[:20]]
    bad += unit_problems(out, con, recorded)
    no_intent = [r["key"] for r in recorded if not r.get("intent_rows")]
    bad += [f"no decision_intent rows: {k}" for k in no_intent[:20]]
    full = pins["horizon"] == 100
    cbad, csum = check_problems(checks, pins["checks"], full)
    return pins, rows, checks, bad + cbad + ([] if not full else machinery_problems()), csum


def finalise_read(out: Path, dataset: str, source_commit: str, con: Any, log: Callable[[str], None] = print) -> int:
    """The dataset finished (with its driver tables), the checks, the verdict and the reading."""
    finish_events(out, con, source_commit, dataset)
    pins, rows, checks, bad, csum = _read_state(out, con)
    doc: dict[str, Any] = {"format": READ_FORMAT, "kind": READ_KIND, "status": "valid" if not bad else "invalid",
                           "problems": bad[:50], "checks": csum, "reused": sum(1 for r in rows if r.get("reused")),
                           "played": sum(1 for r in rows if not r.get("reused")),
                           "intent_rows": sum(int(r.get("intent_rows") or 0) for r in rows if not r.get("reused")),
                           "time": datetime.now(timezone.utc).isoformat()}
    if pins["horizon"] == 100 and not bad:
        report = read_report(rows, pins["sizes"])
        (out / VERDICT_FILE).write_text(verdict_text(report))
        doc |= {"cells": read_cells(report)} | read_reading(report)
        doc["run_down_by_reference"] = run_down_by_reference(rows)  # ruling 90: reported, never deciding
        if pins["arm"] == S7_ARM and pins.get("fidelity_sha256"):
            ref = out / FIDELITY_REF
            if LB._sha(ref) != pins["fidelity_sha256"]:
                bad.append("fidelity_ref.json does not hash to its pin")
            else:
                arm_reading = json.loads(ref.read_text())
                doc |= fidelity_reading(doc, arm_reading, failing_cells(report), pins["s7_round"])
                doc["thin_cells"] = thin_cells(report, arm_reading, doc["fidelity"])
                bad += doc["fidelity_problems"]
            doc["status"], doc["problems"] = ("valid" if not bad else "invalid"), bad[:50]
    _write(out / "reading.json", doc)
    if not bad:
        (out / RESILIENCE_FILE).write_text(resilience_text(rows))
    log(f"[buffer] read {doc['status']}: {doc.get('reading')} {doc.get('failing_clauses')}")
    return 0 if not bad else 2


def recompute_read(out: Path) -> list[str]:
    """The read's checks again from its rows, checks and dataset, the verdict and `reading.json` rebuilt equal (but
    for its time), and three recorded episodes replayed exactly (the arm at each size, a twin). Empty: MATCH."""
    from . import gate_events as ge
    from .events import store

    con = store.connect(memory="2GB")
    pins, rows, _checks, problems, csum = _read_state(out, con)
    old = json.loads((out / "reading.json").read_text())
    new: dict[str, Any] = {"status": "valid" if not problems else "invalid", "checks": csum}
    if pins["horizon"] == 100 and not problems:
        report = read_report(rows, pins["sizes"])
        if verdict_text(report) != (out / VERDICT_FILE).read_text():
            problems.append("verdict.json differs")
        new |= {"cells": json.loads(json.dumps(read_cells(report)))} | read_reading(report)
        if "run_down_by_reference" in old:  # reported only; EXP-0193 / EXP-0195's readings predate it (ruling 90)
            new["run_down_by_reference"] = run_down_by_reference(rows)
        if pins["arm"] == S7_ARM and pins.get("fidelity_sha256"):
            arm_reading = json.loads((out / FIDELITY_REF).read_text())
            new |= fidelity_reading(new, arm_reading, failing_cells(report), pins["s7_round"])
            new["thin_cells"] = thin_cells(report, arm_reading, new["fidelity"])
    for k, v in new.items():
        if json.loads(json.dumps(v)) != old.get(k):
            problems.append(f"reading.json differs in {k}")
    if not problems and resilience_text(rows) != (out / RESILIENCE_FILE).read_text():
        problems.append("resilience.csv differs")
    recorded = [r for r in rows if not r.get("reused")]
    picks = {f"arm@{z}": next((r for r in recorded if int(r["size"]) == z and not r.get("twin")), None)
             for z in pins["sizes"]}
    picks["twin"] = next((r for r in recorded if r.get("twin")), None)
    for name, r in picks.items():
        if r is None:
            problems.append(f"replay: no recorded {name} episode to replay")
        elif not problems:
            problems += [f"replay {name}: {p}" for p in ge.replay_problems(out, con, int(r["es_episode_id"]))]
    return problems


def _exit_marker(out: Path, mode: str, code: int, error: str = "") -> None:
    out.mkdir(parents=True, exist_ok=True)
    _write(out / f"{mode}.exit", {"format": "rb-buffer-check-exit-v1", "exit_code": code, "error": error[:2000],
                                  "host": platform.node(), "time": datetime.now(timezone.utc).isoformat()})


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=DRIVER, allow_abbrev=False)
    ap.add_argument("--mode", choices=("run", "read", "recompute", "digests"), default="run")
    ap.add_argument("--exp0192-dataset", help="digests: EXP-0192's dataset directory (outside git)")
    ap.add_argument("--check", action="store_true", help="digests: compare with the committed config_digests.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--type", default="ccx33", choices=sorted(VCPU))
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dataset")
    ap.add_argument("--rebuilt-models")
    ap.add_argument("--rebuilt-head")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--families")
    ap.add_argument("--regimes")
    ap.add_argument("--episodes-per-world", type=int)
    ap.add_argument("--max-worlds", type=int)
    ap.add_argument("--arms", help="dry runs: a comma-separated arm set (`_copy` = the copy with no floor)")
    ap.add_argument("--sizes", help="read dry runs: a comma-separated size set")
    ap.add_argument("--member-checks", type=int, help="read dry runs: member world-episodes per size")
    ap.add_argument("--s6-checks", type=int, help="read dry runs: s6 world-episodes per size")
    ap.add_argument("--reuse-checks", type=int, help="read dry runs: reused rows replayed")
    ap.add_argument("--read-arm", default=READ_ARM, choices=(READ_ARM, S7_ARM), help="read: the arm or s7")
    ap.add_argument("--s7-models", help="an s7 read: s7's checkpoint (`train/rb_s7_run.py --mode fit`)")
    ap.add_argument("--fidelity", help="an s7 dry run: an arm reading.json (a real s7 read reads EXP-0193's, pinned)")
    ap.add_argument("--s7-round", type=int, default=1, help="an s7 read: 1, or 2 after the one further round")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    if args.mode == "digests":  # config_digests.json from EXP-0192's dataset: written to --out-dir, or compared
        text = config_digests(Path(args.exp0192_dataset))
        if args.check:
            same = text == EXP0192_DIGESTS.read_text()
            print("[buffer] config_digests " + ("MATCH" if same else "MISMATCH"))
            return 0 if same else 2
        out.mkdir(parents=True, exist_ok=True)
        (out / EXP0192_DIGESTS.name).write_text(text)
        print(f"[buffer] config_digests -> {out / EXP0192_DIGESTS.name} ({LB._sha(out / EXP0192_DIGESTS.name)[:12]})")
        return 0
    (out / f"{args.mode}.exit").unlink(missing_ok=True)
    filters: dict[str, Any] = {}
    for k in ("families", "regimes", "arms"):
        if getattr(args, k):
            filters[k] = getattr(args, k).split(",")
    for k in ("episodes_per_world", "max_worlds"):
        if getattr(args, k):
            filters[k] = getattr(args, k)
    if args.sizes:
        filters["sizes"] = [int(x) for x in args.sizes.split(",")]
    for k in ("member_checks", "s6_checks", "reuse_checks"):
        if getattr(args, k) is not None:
            filters[k] = getattr(args, k)
    if args.mode == "recompute":
        try:
            fmt = json.loads((out / "plan.json").read_text())["pins"].get("format")
            problems = recompute_read(out) if fmt == READ_FORMAT else recompute(out)
        except Exception as exc:  # noqa: BLE001 - the marker is always written, then the error re-raises
            _exit_marker(out, args.mode, 1, repr(exc))
            raise
        print("[buffer] recompute " + ("MATCH" if not problems else f"MISMATCH {problems[:5]}"))
        code = 0 if not problems else 2
        _exit_marker(out, args.mode, code)
        return code
    try:
        if not args.rebuilt_models or not args.rebuilt_head:
            raise ValueError("a run needs --rebuilt-models and --rebuilt-head")
        if args.mode == "read":
            code = run_read(out, workers=args.workers, type_=args.type, source_commit=args.source_commit,
                            models=args.rebuilt_models, head=args.rebuilt_head, dataset=args.dataset,
                            dry_run=args.dry_run, horizon=args.horizon, filters=filters, arm=args.read_arm,
                            s7_models=args.s7_models, fidelity=args.fidelity, s7_round=args.s7_round)
        else:
            code = run(out, workers=args.workers, type_=args.type, source_commit=args.source_commit,
                       models=args.rebuilt_models, head=args.rebuilt_head, dataset=args.dataset, dry_run=args.dry_run,
                       horizon=args.horizon, filters=filters)
    except ValueError as exc:
        print(f"[buffer] refused: {exc}", file=sys.stderr)
        _exit_marker(out, args.mode, 2, str(exc))
        return 2
    except Exception as exc:  # noqa: BLE001 - the marker names the error, then it re-raises
        _exit_marker(out, args.mode, 1, repr(exc))
        raise
    _exit_marker(out, args.mode, code)
    return code


if __name__ == "__main__":
    sys.exit(main())
