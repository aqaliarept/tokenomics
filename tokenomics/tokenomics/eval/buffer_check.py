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
pressed, cut decisions, per tier) is the driver's own (`buf_*` cells): a stopgap, the decode's intent is not in the
event record (the enrichment is a task of the change).

**The reading** (ruling 87, stated before the play; `reading`): the ratios are the report's own, `gate.compute_report`
on the arm's rows with EXP-0190's member rows of the same world-episodes (units after W over the hindsight baseline).
An arm clears when the shocked guard cell reads >= 0.98 and its worst-fill ratio >= 0.95. `buffer` when `buf:peak` or
`buf:even` clears; `buffer_partial` when neither clears and the better reaches 0.970; else `not_buffer`. The flag
`costs_hard_worlds` when a clearing arm falls more than 0.02 below `own` in either `ws_heavy` cell, or the calm guard
cell falls below 0.98. The tier read: `final` / `mid` / `both_needed` (only `buf:peak` clears) / `none`."""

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
VCPU = {"ccx23": 4, "ccx33": 8, "ccx43": 16}
ROWS, FAILURES = "rows.jsonl", "failures.jsonl"
CLOSE_BATCH = 16  # finished plays merged into one event segment at a time (the parent converts serially)
SIZE = 12
LAST_STATS: dict[str, Any] = {}  # the floored play's working, read by `play` in the same worker process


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


def floored_policies(decode: Any, floors: Floors, accept_policy: Any) -> Any:
    """`rb_dagger_level_amend.decode_policies` (copied; the original's source pinned by a test) with the floor on the
    level target of the floored producers, the 0.8 expansion rule, and the accept turn (`accept_policy`, the student
    accept head `s6` plays with, as `rb_accept12_probe._accept_replaced` gives the original) wrapped to record
    need_i."""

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
            fired, _prob = decode.bits(pid, c, gates.numpy()[0])
            fired = list(fired)
            if fl:
                view = env.system.producer_entity_view(pid).globals
                st["decisions"] += 1
                st["binding"] += int(binds)
                # ruling 87 (a) as settled: only where a floor binds; otherwise the arm is `s6` unchanged
                if presses(binds, tot_t, view.inventory_limit) and not fired[2]:
                    fired[2] = True
                    st["expansions_pressed"] += 1
                st["cut"] += int(view.inventory_limit > 0 and tot_ask > view.inventory_headroom)
            g_n = s.num_inputs
            act[g_n:g_n + 3] = np.where(np.asarray(fired), B, -B)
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
    arm = str(job.get("arm"))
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
        prod, order, accept = floored_policies(A.ToggleDecode(DECODE), floors, pol)(sp, so, st.EdgeCount(),
                                                                                   st.ClipCount())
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

    return job_key_text({"world": job["world"], "episode": job["episode"], "subject": f"buffer:{job['arm']}",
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
        eid = erec.episode_id(dataset, job["key"])
        row = g.run_job(job | {"es_dataset": dataset, "es_episode_id": eid,
                               "es_work": str(Path(out) / "events" / LB.STAGING / str(eid))})
    except Exception as exc:  # noqa: BLE001 - every job failure is recorded
        return {"kind": job["kind"], "key": job["key"], "failure": type(exc).__name__, "check": "exception",
                "message": str(exc)[:2000]}
    if "check" in row:
        return {"kind": "arm", "key": job["key"], "failure": row.get("error_type"), "check": row["check"],
                "message": str(row.get("message", ""))[:2000]}
    return {"kind": "arm", "key": job["key"], "arm": job["arm"], "world": job["world"],
            "episode": int(job["episode"]), "size": int(job["size"]), "regime": job["regime"],
            "family": job.get("family"), "row": {k: v for k, v in row.items() if not k.startswith("__")},
            "buf": dict(LAST_STATS), "seconds": round(time.perf_counter() - t0, 3), "es_episode_id": str(eid)}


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
    `fill_by_placement_v2.sql`, the whole episode, after and before W, and by block. Empty: MATCH."""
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
        if not d.get("es_episode_id"):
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
            LB._append(out / ROWS, r)
            pending.append(r["es_episode_id"])
            if len(pending) >= CLOSE_BATCH:
                close()
            log(f"[buffer] {r['arm']} {r['world']} {r['episode']} {r['seconds']:.0f}s")
        close()
    return bad, close_s, closed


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
    ge.finish(out, con, source_commit, dataset)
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


def _exit_marker(out: Path, mode: str, code: int, error: str = "") -> None:
    out.mkdir(parents=True, exist_ok=True)
    _write(out / f"{mode}.exit", {"format": "rb-buffer-check-exit-v1", "exit_code": code, "error": error[:2000],
                                  "host": platform.node(), "time": datetime.now(timezone.utc).isoformat()})


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=DRIVER, allow_abbrev=False)
    ap.add_argument("--mode", choices=("run", "recompute"), default="run")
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
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    (out / f"{args.mode}.exit").unlink(missing_ok=True)
    filters: dict[str, Any] = {}
    for k in ("families", "regimes", "arms"):
        if getattr(args, k):
            filters[k] = getattr(args, k).split(",")
    for k in ("episodes_per_world", "max_worlds"):
        if getattr(args, k):
            filters[k] = getattr(args, k)
    if args.mode == "recompute":
        try:
            problems = recompute(out)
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
