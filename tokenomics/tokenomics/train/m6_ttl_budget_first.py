"""The order lifetime under the budget-first fund (add-ttl-under-budget-first, task 1.1; design.md D1 to D6).

Under ADR-0068's `spend_cutoff` the largest remaining loss of the hand-written stack (`k5_rf5` + MWWk) is consumer
orders that expire (EXP-0145: 1,632 units per episode at 12 producers). This read plays both stacks, neither rebuilt,
under `spend_cutoff` at `order_ttl` 2, 3 and 4 on EXP-0139's locked selection (the worlds of EXP-0143 to EXP-0145):
what a longer lifetime adds over TTL 2 under the same fund rule, with the guards, and whether the learned stack's
edge holds. 12 producers decide, 42 are reported.

Everything is reused by import, nothing pinned is edited: the jobs and the play of EXP-0144 (`m6_fund_budget_first`:
`read_jobs`, `play_budget_job` with its mechanism swap, unrecorded twin and recording; that driver's own modes are
retired, its helpers run here under this pre-registration's fingerprints), `m6_ttl_read.play_ttl_job` (the world
rebuilt at the job's lifetime), `m6_fund_rule`'s paired difference, guard rule and labels, `m6_indep_read`'s edge rule,
the event store and its mechanism identities. TTL 2 is played here too, so the three lifetimes share one code path;
its rows are compared with EXP-0145's (the hand-written stack) and EXP-0144's (the learned stack) and every
difference is reported with its fields (D1).

DIAGNOSTIC ONLY (D6): neither stack was built for a longer lifetime, the learned stack was trained under another fund
rule, and the worlds were read by seven experiments. No lifetime is adopted here.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import socket
import sys
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn

from . import m6_fund_budget_first as bf
from . import m6_fund_rule as fr
from . import m6_indep_read as ir
from . import m6_slack_read as sr
from . import m6_ttl_read as tr

CHANGE = "add-ttl-under-budget-first"
TASK = "1.1 (design.md D1 to D6)"
TTL_FIELD, MECH_FIELD, KIND_FIELD = bf.TTL_FIELD, bf.MECH_FIELD, bf.KIND_FIELD
READ_KIND = bf.READ_KIND
MECHANISM = bf.SPEND_CUTOFF  # ADR-0068: the rule of new world sets, in every job
TTLS = (2, 3, 4)
BASE_TTL, DECIDING_TTL, LONGER_TTLS = 2, 3, (3, 4)
K5, V15 = bf.K5, bf.V15  # the hand-written stack; the learned stack (F40 + v15 turn heads)
ARMS = (K5, V15)
SIZES, DECIDING_SIZE, REPORTED_SIZE = bf.SIZES, 12, 42
KEPT, HORIZONS, REPLICATES_AT = dict(bf.KEPT), dict(bf.HORIZONS), dict(bf.REPLICATES_AT)
TWIN_WORLDS, TWIN_REPLICATE = 4, 0  # D1: unrecorded twins on replicate 0 of the first 4 kept worlds per size
TTL_IN_FORCE = "bf_ttl_in_force"  # bf_: never compared (bf.comparable); the row's lifetime, every reset of the job
# Ruling 4 (design.md, director 2026-11-30): no recording cut. A difference of an unrecorded twin from its recorded
# play, a recording failure or a mechanism identity miss makes the run invalid; the jobs with an unrecorded twin play
# first and the run stops at the first difference, its evidence saved in `stopped.json`.
STOPPED_FILE = "stopped.json"
EXP0144_ROWS_SHA256 = "4ac034ba28f7c91277dfe9287b1e87b75dcb658c726ff8cfb03925aa01738cc9"
EXP0145_ROWS_SHA256 = "cb5c3f091e56b53b96bc3442ce962e8c7fc3b4d5fb32f6621d0239ca18364ba9"
SELECTION_FILE, LOCK_FILE, ROWS = bf.SELECTION_FILE, bf.LOCK_FILE, "episode_rows.jsonl"
RUN_FILE, ROWS_FILE, LIVE_FILE, READING_FILE = ir.RUN_FILE, ir.ROWS_FILE, ir.LIVE_FILE, ir.READING_FILE
MANIFEST_FILE, DATASET_DIR = bf.MANIFEST_FILE, bf.DATASET_DIR
EVENT_SEGMENT, PLAIN_SEGMENT = bf.EVENT_SEGMENT, bf.PLAIN_SEGMENT
DELIVERY_SQL = bf.ANALYSES / "ttl_delivery.sql"
RUN_FORMAT, READING_FORMAT, EXIT_FORMAT = ("m6-ttl-budget-first-run-v1", "m6-ttl-budget-first-reading-v1",
                                           "m6-ttl-budget-first-exit-v1")
INVALID, INVALID_EXIT, ERROR_EXIT = ir.INVALID, ir.INVALID_EXIT, 1
UNDEFINED, NOT_PLAYED = ir.UNDEFINED, ir.NOT_PLAYED
PREREG_V37_PATH = Path(__file__).resolve().parent / "registry" / "m6_prereg_v37.json"
PREREG_V37_SHA256: str | None = "dabd93b1a97e0b1618fe9a52e39e259b84ce656dd91f8b24c5d27f172e51a9d7"
PREREG_FORMAT = "m6-prereg-v37"
GAINS, LEVEL, LOSES = fr.GAINS, fr.LEVEL, fr.LOSES
LEVER, MINOR, NONE_READING, HARMFUL = fr.LEVER, fr.MINOR, fr.NONE_READING, fr.HARMFUL
# D3.4: the reading at TTL 3 from the two stacks' labels
LEVER_BOTH, LEVER_HAND_WRITTEN_ONLY, LEVER_LEARNED_ONLY, NO_LEVER = (
    "lever_both", "lever_hand_written_only", "lever_learned_only", "no_lever")  # ruling 3: no bare "bar"
READINGS = (HARMFUL, LEVER_BOTH, LEVER_HAND_WRITTEN_ONLY, LEVER_LEARNED_ONLY, NO_LEVER, UNDEFINED)
# D5: what each reading leads to (a proposal; adopting a lifetime is the user's decision)
PROPOSE_TTL, TO_USER, TTL2_DIAGNOSE_EXPIRED, TTL2_DIAGNOSE_SIDE_EFFECT, NO_BRANCH = (
    "propose_ttl", "to_user_both_tables", "ttl2_stays_diagnose_expired", "ttl2_stays_diagnose_side_effect",
    "no_branch")
LEADS = {
    PROPOSE_TTL: "lever_both at 12 producers and at 42 (reported): the director proposes TTL 3, or TTL 4 when the "
                 "difference TTL 4 − TTL 3 also gains, to the user as part of the gate's new world set, before that "
                 "set is screened. "
                 "The user decides; it is a world rule.",
    TO_USER: "Only one stack reads lever (or both at 12 but not at 42): to the user with both tables; no proposal "
             "without the user.",
    TTL2_DIAGNOSE_EXPIRED: "no_lever: TTL 2 stays; the expired units are diagnosed from the events (waiting for inputs "
                           "or not, at which recipe level) before any other lever is proposed.",
    TTL2_DIAGNOSE_SIDE_EFFECT: "harmful: TTL 2 stays; the side effect is diagnosed first.",
    NO_BRANCH: "undefined: no branch.",
}
STOP_VCPU_H, ESTIMATE_VCPU_H = 16.0, 11.0  # sizing.md: estimate ≈ 11, stop 16 billed from the run's start

Key = tuple[str, ...]


class Stopped(Exception):
    """Ruling 4: the first difference of an unrecorded twin, or a recording failure; the run stops."""

    def __init__(self, reasons: Sequence[str]) -> None:
        super().__init__("; ".join(reasons[:2]))
        self.reasons = list(reasons)
JobFn = Callable[[Mapping[str, Any]], dict[str, str]]

DIAGNOSTIC = ("Diagnostic only (design.md D6): the worlds were read by EXP-0139 to EXP-0145; neither stack was built "
              "for a longer lifetime and the learned stack was trained under another fund rule. No lifetime is "
              "adopted here.")
READING_RULE = (
    "design.md D3, 12 producers, per arm and lifetime T = 3, 4, under spend_cutoff; EXP-0143's rules unchanged "
    "(m6_fund_rule.paired_units / guard_check; paired per world, noise floor 3 SE over worlds): (1) price of the "
    "lifetime p(T) = units at T - units at TTL 2 -> gains / level / loses, relative to the mean at TTL 2; (2) guards "
    "against the same arm at TTL 2: run-down and starvation share by the paired noise floor, deaths by that floor or a "
    "death-share rise above 0.01; (3) label lever (gains, relative >= 0.05, no guard worse) / minor (failing condition "
    "named) / none / harmful; (4) the reading is the hand-written stack's label at T = 3 with the learned stack's "
    "beside it: undefined when either label is undefined or not played (ruling 5), else harmful when either reads "
    "harmful, else lever_both / lever_hand_written_only / lever_learned_only / no_lever. T = 4 is reported with the "
    "difference TTL 4 − TTL 3 (paired, same noise floor).")
D6 = ("Neither stack was built for a longer lifetime, and the learned stack was trained at TTL 2 under another fund "
      "rule (outside its training range twice over); it is reported beside the hand-written stack and never decides "
      "alone.",
      "The worlds were read by seven experiments (EXP-0139 to EXP-0145): the reading is diagnostic.",
      "A longer lifetime changes the task for the hand-written stack and for a candidate alike; it is not an "
      "improvement of an agent.")


# --- the jobs (D1) ---


def key(r: Mapping[str, Any]) -> Key:
    return bf.key(r)  # (world, episode, replicate, arm, order_ttl, mechanism)


def read_jobs(doc: Mapping[str, Any], selection_path: str | Path, horizons: Mapping[int, int], turn_models: str,
              start_models: str, *, record: bool = True, worlds: Mapping[int, int] | None = None,
              episodes: int | None = None, replicates: Sequence[int] | None = None, arms: Sequence[str] | None = None,
              ttls: Sequence[int] | None = None) -> list[dict[str, Any]]:
    """EXP-0144's jobs under `spend_cutoff` (`m6_fund_budget_first.read_jobs`: EXP-0139's world-episodes, replicates
    and draw keys), once per lifetime; unrecorded twins on replicate 0 of the first 4 kept worlds per size, every
    arm and lifetime. `record` False only for a test that plays a job unrecorded (no run does: ruling 4)."""
    base = bf.read_jobs(doc, selection_path, horizons, turn_models, start_models, record=record, worlds=worlds,
                        episodes=episodes, replicates=replicates, arms=arms, mechanisms=[MECHANISM])
    index = {str(e["id"]): i for s in SIZES for i, e in enumerate(ir.kept_entries(doc, s))}
    out = []
    for t in (ttls if ttls is not None else TTLS):
        for j in base:
            twin = bool(record and index[str(j["world"])] < TWIN_WORLDS and int(j["replicate"]) == TWIN_REPLICATE)
            out.append({**j, TTL_FIELD: int(t), "bf_twin": twin})
    return out


@contextlib.contextmanager
def _ttl_read(seen: list[str]) -> Iterator[None]:
    """D2: every env either job path builds records, right after each reset, the order lifetime its fresh system carries
    (`System.order_ttl`). Nested around `play_budget_job`, so a job with an unrecorded twin reports both plays."""
    from . import m6_imitation as im
    from . import m6_onpolicy as op

    turn_env, episode_env = op.turn_env, im._episode_env

    def wrap(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def build(job: Any) -> Any:
            env = fn(job)
            original_reset = env.reset

            def reset(*args: Any, **kwargs: Any) -> Any:
                out = original_reset(*args, **kwargs)
                seen.append(str(getattr(env.system, "order_ttl", "")))
                return out

            env.reset = reset
            return env

        return build

    op.turn_env, im._episode_env = wrap(turn_env), wrap(episode_env)
    try:
        yield
    finally:
        op.turn_env, im._episode_env = turn_env, episode_env


def play_job(job: Mapping[str, Any]) -> dict[str, str]:
    """One job: `m6_fund_budget_first.play_budget_job` (the mechanism swap, the unrecorded twin and the recording) on
    the world rebuilt at the job's lifetime (`m6_ttl_read.play_ttl_job` checks the configuration carries it), the
    lifetime in force read at every reset."""
    seen: list[str] = []
    with _ttl_read(seen):
        row = bf.play_budget_job(job)
    return {**row, TTL_IN_FORCE: fr.seen_text(seen)}


# --- inputs ---


def input_problems(exp0144: str | Path, exp0145: str | Path) -> list[str]:
    d, e = Path(exp0144), Path(exp0145)
    want = ((d / SELECTION_FILE, sr.SELECTION_SHA256), (d / LOCK_FILE, sr.LOCK_SHA256),
            (d / ROWS, EXP0144_ROWS_SHA256), (e / ROWS, EXP0145_ROWS_SHA256))
    return [f"{p}: SHA-256 {sr._sha(p)} differs from the registered {h[:12]}…" for p, h in want if sr._sha(p) != h]


def load_ttl2_references(exp0144: str | Path, exp0145: str | Path, keys: set[Key]) -> dict[Key, dict[str, Any]]:
    """D1's comparison rows at TTL 2 under `spend_cutoff`: EXP-0145's for the hand-written stack (the uncapped planner,
    what this code plays), EXP-0144's for the learned stack (no planner cap on its path); full rows, by hash."""
    out: dict[Key, dict[str, Any]] = {}
    for path, sha, arm in ((Path(exp0145) / ROWS, EXP0145_ROWS_SHA256, K5), (Path(exp0144) / ROWS,
                                                                            EXP0144_ROWS_SHA256, V15)):
        if sr._sha(path) != sha:
            raise ValueError(f"{path}: SHA-256 differs from the registered {sha[:12]}…")
        with path.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get(KIND_FIELD) != READ_KIND or r.get("arm") != arm or r.get(MECH_FIELD) != MECHANISM:
                    continue
                k = key(r)
                if k in keys:
                    out[k] = r
    return out


# --- validity (D2), streamed ---


class Reducer:
    def __init__(self, jobs: Sequence[Mapping[str, Any]], ttl2_refs: Mapping[Key, Mapping[str, Any]] | None) -> None:
        self.jobs = {key(j): j for j in jobs}
        self.ttl2_refs = ttl2_refs
        self.seen: set[Key] = set()
        self.problems_: dict[str, list[str]] = {n: [] for n in (
            "failed jobs", "duplicate rows", "rows that are not jobs of this read", "rows of another horizon",
            "plays under another mechanism than spend_cutoff", "plays under another lifetime than their job",
            "unrecorded twins that differ from their recorded play")}
        self.lacking: set[str] = set()
        self.digests: dict[tuple[str, str], set[tuple[str, str]]] = {}
        self.rows: list[dict[str, Any]] = []
        self.ttl2: dict[str, Any] = {"compared": 0, "equal": 0, "missing": 0, "differ": [], "fields": {}}

    def _p(self, name: str, text: str) -> None:
        self.problems_[name].append(text)

    def add(self, r: Mapping[str, Any]) -> None:
        k = key(r)
        if k in self.seen:
            return self._p("duplicate rows", str(k))
        self.seen.add(k)
        job = self.jobs.get(k)
        if job is None:
            return self._p("rows that are not jobs of this read", str(k))
        if ir.is_failure(r):
            return self._p("failed jobs", f"{k}: {r.get('check')} ({r.get('error_type')}) {str(r.get('message'))[:160]}")
        if str(r.get("horizon")) != str(job["horizon"]):
            self._p("rows of another horizon", str(k))
        need = (*tr.ROW_FIELDS, *(tr.LEARNED_ROW_FIELDS if r.get("arm") == V15 else ()))
        self.lacking.update(f for f in need if r.get(f) in (None, ""))
        if r.get(bf.MECH_IN_FORCE) != MECHANISM or (job["bf_twin"] and r.get(bf.TWIN_MECH_IN_FORCE) != MECHANISM):
            self._p("plays under another mechanism than spend_cutoff",
                    f"{k}: {r.get(bf.MECH_IN_FORCE)!r} / unrecorded twin {r.get(bf.TWIN_MECH_IN_FORCE)!r}")
        if r.get(TTL_IN_FORCE) != str(job[TTL_FIELD]):
            self._p("plays under another lifetime than their job", f"{k}: {r.get(TTL_IN_FORCE)!r}")
        if job["bf_twin"]:
            for p in bf.twin_problems(r):
                self._p("unrecorded twins that differ from their recorded play", p)
        self.digests.setdefault((str(r["world"]), str(r["episode"])), set()).add(
            (str(r.get("demand_digest")), str(r.get("shock_digest"))))
        if self.ttl2_refs is not None and str(r.get(TTL_FIELD)) == str(BASE_TTL):
            ref = self.ttl2_refs.get(k)
            if ref is None:
                self.ttl2["missing"] += 1
            else:
                self.ttl2["compared"] += 1
                d = bf.row_diff(r, ref)
                if d:
                    self.ttl2["differ"].append({"key": list(k), "fields": d[:10]})
                    for f in d:
                        self.ttl2["fields"][f] = self.ttl2["fields"].get(f, 0) + 1
                else:
                    self.ttl2["equal"] += 1
        self.rows.append(bf.slim(r))

    def problems(self) -> list[str]:
        p = [f"{len(v)} {n}, e.g. {v[:2]}" for n, v in self.problems_.items() if v]
        missing = sorted(set(self.jobs) - self.seen)
        if missing:
            p.append(f"{len(missing)} jobs have no row, e.g. {missing[:2]}")
        if self.lacking:
            p.append(f"rows lack registered fields {sorted(self.lacking)[:5]}")
        bad = sorted(k for k, v in self.digests.items() if len(v) > 1)
        if bad:
            p.append(f"{len(bad)} world-episodes played different demand or shock schedules across arms, lifetimes "
                     f"or replicates, e.g. {bad[:2]}")
        return p


def reduce_rows(rows: Iterator[Mapping[str, Any]] | Sequence[Mapping[str, Any]], jobs: Sequence[Mapping[str, Any]],
                ttl2_refs: Mapping[Key, Mapping[str, Any]] | None = None) -> Reducer:
    red = Reducer(jobs, ttl2_refs)
    for r in rows:
        red.add(r)
    return red


def delivery_checks(con: Any, recorded: Mapping[int, Mapping[str, Any]]
                    ) -> tuple[list[str], dict[int, dict[str, Any]]]:
    """D2 (the dataset side): every order an episode placed carries its job's lifetime; D4: the input-order delivery
    counts per episode. Run on a connection `m6_fund_budget_first.dataset_checks` has attached the dataset to."""
    cur = con.execute(DELIVERY_SQL.read_text())
    cols = [d[0] for d in cur.description]
    eps = {int(v[0]): dict(zip(cols, v)) for v in cur.fetchall()}
    wrong = [e for e, j in recorded.items() if e in eps
             and (int(eps[e]["ttl_min"]), int(eps[e]["ttl_max"])) != (int(j[TTL_FIELD]), int(j[TTL_FIELD]))]
    absent = sorted(e for e in recorded if e not in eps)
    p = ([f"{len(wrong)} episodes' orders carry another lifetime than their job, e.g. {wrong[:2]}"] if wrong else [])
    if absent:
        p.append(f"{len(absent)} recorded episodes placed no order in the dataset, e.g. {absent[:2]}")
    return p, eps


# --- readings (D3), D5 ---


def label(prize: Mapping[str, Any], guards: Mapping[str, Any]) -> dict[str, Any]:
    """D3.3, EXP-0143's rule (`m6_fund_rule.spill_reading`) with its guards stated against TTL 2."""
    lab = prize["reading"]
    if lab == UNDEFINED:
        return {"reading": UNDEFINED, "failing": ["fewer than 2 worlds"]}
    if lab == LOSES:
        return {"reading": HARMFUL, "failing": []}
    if lab == LEVEL:
        return {"reading": NONE_READING, "failing": []}
    failing = []
    if prize["relative"] is None or prize["relative"] < fr.LEVER_LINE:
        failing.append(f"relative price {prize['relative']} < {fr.LEVER_LINE}")
    failing += [f"guard {g} worse than at TTL 2 ({'; '.join(guards.get('why', {}).get(g, []))})"
                for g in guards["worse"]]
    return {"reading": MINOR if failing else LEVER, "failing": failing}


def _rows(rows: Sequence[Mapping[str, Any]], size_of: Mapping[str, int], size: int, arm: str, ttl: int
          ) -> list[Mapping[str, Any]]:
    return [r for r in rows if size_of.get(str(r["world"])) == size and r.get("arm") == arm
            and str(r.get(TTL_FIELD)) == str(ttl)]


def arm_cell(rows: Sequence[Mapping[str, Any]], size_of: Mapping[str, int], size: int, arm: str) -> dict[str, Any]:
    """D3 for one arm at one size: per T = 3, 4 the price, guards and label; the difference TTL 4 − TTL 3."""
    base = _rows(rows, size_of, size, arm, BASE_TTL)
    if not base:
        return {"status": NOT_PLAYED}
    out: dict[str, Any] = {"status": "read", "by_ttl": {}}
    for t in LONGER_TTLS:
        rt = _rows(rows, size_of, size, arm, t)
        if not rt:
            out["by_ttl"][str(t)] = {"reading": NOT_PLAYED}
            continue
        p = fr.paired_units(base, rt)
        g = fr.guard_check(rt, base, arm)
        out["by_ttl"][str(t)] = {"price": bf._prize(p), "guards": g, **label(p, g)}
    r3, r4 = _rows(rows, size_of, size, arm, 3), _rows(rows, size_of, size, arm, 4)
    out["ttl4_minus_ttl3"] = ({**bf._prize(fr.paired_units(r3, r4)), "difference": "units at TTL 4 - units at TTL 3"}
                          if r3 and r4 else {"reading": NOT_PLAYED})
    return out


def combine(hand_written: str, learned: str) -> str:
    """D3.4 from the two labels at T = 3 (ruling 5: a missing label gives no "only" reading)."""
    if {hand_written, learned} & {UNDEFINED, NOT_PLAYED}:  # ruling 5: before every other value
        return UNDEFINED
    if HARMFUL in (hand_written, learned):
        return HARMFUL
    if hand_written == LEVER and learned == LEVER:
        return LEVER_BOTH
    if hand_written == LEVER:
        return LEVER_HAND_WRITTEN_ONLY
    if learned == LEVER:
        return LEVER_LEARNED_ONLY
    return NO_LEVER


def _t3(cell: Mapping[str, Any]) -> str:
    if cell.get("status") != "read":
        return NOT_PLAYED
    return str(cell["by_ttl"][str(DECIDING_TTL)].get("reading", NOT_PLAYED))


def size_reading(rows: Sequence[Mapping[str, Any]], size_of: Mapping[str, int], size: int) -> dict[str, Any]:
    cells = {a: arm_cell(rows, size_of, size, a) for a in ARMS}
    return {"arms": cells, "reading": combine(_t3(cells[K5]), _t3(cells[V15])),
            "labels_at_ttl3": {a: _t3(cells[a]) for a in ARMS}}


def ttl4_gains_over_ttl3_both(cells: Mapping[str, Mapping[str, Any]]) -> bool:
    return all(cells[a].get("ttl4_minus_ttl3", {}).get("reading") == GAINS for a in ARMS)


def d5_branch(per_size: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """D5 by precedence on the reading at 12 producers; `lever_both` proposes only when 42 (reported) reads
    `lever_both` too; the proposed lifetime is 4 when the difference TTL 4 − TTL 3 gains for both stacks at 12,
    else 3."""
    r12 = per_size[str(DECIDING_SIZE)]["reading"]
    r42 = per_size.get(str(REPORTED_SIZE), {}).get("reading", NOT_PLAYED)
    out: dict[str, Any] = {"reading_12": r12, "reading_42": r42}
    if r12 == HARMFUL:
        b = TTL2_DIAGNOSE_SIDE_EFFECT
    elif r12 == UNDEFINED:
        b = NO_BRANCH
    elif r12 == NO_LEVER:
        b = TTL2_DIAGNOSE_EXPIRED
    elif r12 == LEVER_BOTH and r42 == LEVER_BOTH:
        b = PROPOSE_TTL
        out["proposed_ttl"] = 4 if ttl4_gains_over_ttl3_both(per_size[str(DECIDING_SIZE)]["arms"]) else 3
    else:
        b = TO_USER
    return {**out, "branch": b, "leads_to": LEADS[b], "proposal_only": True}


def build_readings(rows: Sequence[Mapping[str, Any]], size_of: Mapping[str, int]) -> dict[str, Any]:
    per = {str(s): size_reading(rows, size_of, s) for s in SIZES}
    per[str(REPORTED_SIZE)]["reported_only"] = True
    branch = d5_branch(per)
    return {"reading": per[str(DECIDING_SIZE)]["reading"], "per_size": per, "d5": branch}


def delivery_table(eps: Mapping[int, Mapping[str, Any]], ids: Sequence[int]) -> dict[str, Any]:
    keys = ("input_orders", "delivered", "not_delivered", "open_at_end", "delay_sum", "delay_0", "delay_1", "delay_2",
            "delay_3_plus")
    tot = {k: sum(int(eps[e][k]) for e in ids if e in eps) for k in keys}
    n = sum(1 for e in ids if e in eps)
    if not n:
        return {"episodes": 0}
    placed = tot["input_orders"]
    return {"episodes": n, "per_episode": {k: tot[k] / n for k in keys if k != "delay_sum"},
            "mean_delay_cycles": tot["delay_sum"] / tot["delivered"] if tot["delivered"] else None,
            "share_delivered_late": ((tot["delay_1"] + tot["delay_2"] + tot["delay_3_plus"]) / tot["delivered"]
                                     if tot["delivered"] else None),
            "share_never_delivered": (tot["not_delivered"] / placed) if placed else None,
            "share_open_at_end": (tot["open_at_end"] / placed) if placed else None}


def reported_tables(rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Mapping[str, Any]],
                    eps: Mapping[int, Mapping[str, Any]] | None, tables: Mapping[int, Any] | None,
                    events_note: str | None) -> dict[str, Any]:
    """D4, never deciding: the edge per lifetime by EXP-0139's rule, lost units (expired waiting for inputs or not,
    dearer bids, capacity), held stock, input-order delivery, budget tables, by regime / ρ tercile, per world, 42."""
    from .producer_read import _flags

    size_of = {w: int(m["size"]) for w, m in meta.items()}
    out: dict[str, Any] = {}
    for s in SIZES:
        worlds = sorted({str(r["world"]) for r in rows if size_of.get(str(r["world"])) == s})
        if not worlds:
            continue
        ws = set(worlds)
        rho = {w: float(meta[w]["rho"]) for w in worlds}
        terc, bounds = ir.rho_terciles(rho)
        regime = {w: str(meta[w]["regime"]) for w in worlds}
        t: dict[str, Any] = {"rho_tercile_upper": bounds, "edge": {}, "cells": {}, "per_world": {}}
        units: dict[int, dict[str, dict[str, float]]] = {}
        for ttl in TTLS:
            by_t = [r for r in rows if str(r.get(TTL_FIELD)) == str(ttl) and str(r["world"]) in ws]
            if not by_t:
                continue
            units[ttl] = ir.world_means(by_t, worlds)
            flags = {a: _flags(by_t, a, ws) for a in ARMS}
            if all(any(r["arm"] == a for r in by_t) for a in ARMS):
                gaps = ir.paired_gaps(units[ttl], V15, K5)
                t["edge"][str(ttl)] = {**ir.arm_reading(ir.gap_stats(gaps), flags[V15], flags[K5]),
                                       "difference": f"{V15} - {K5}"}
            for a in ARMS:
                ra = [r for r in by_t if r["arm"] == a]
                if not ra:
                    continue
                cell: dict[str, Any] = {"lost_units": tr.loss_classes(ra), "fill": tr.fill_rate(ra),
                                        "flags": {k: v for k, v in flags[a].items() if k != "loss_classes"}}
                ids = [int(x["es_episode_id"]) for x in ra if x.get("es_episode_id") not in (None, "")]
                cell["input_delivery"] = (delivery_table(eps, ids) if eps is not None
                                          else {"dropped": events_note or "no dataset"})
                cell["budget_tables"] = (bf.event_tables(tables, ids) if tables is not None
                                         else {"dropped": events_note or "no dataset"})
                t["cells"][f"{a}:ttl{ttl}"] = cell
        for a in ARMS:
            for ttl in LONGER_TTLS:
                if BASE_TTL in units and ttl in units:
                    diffs = {w: units[ttl][w][a] - units[BASE_TTL][w][a] for w in worlds
                             if a in units[BASE_TTL].get(w, {}) and a in units[ttl].get(w, {})}
                    t["cells"].setdefault(f"{a}:ttl{ttl}", {})["price_by_axis"] = {
                        "regime": fr.axis_cells(diffs, regime), "rho_tercile": fr.axis_cells(diffs, terc)}
        t["per_world"] = {w: {"rho": rho[w], "regime": regime[w], "rho_tercile": terc.get(w),
                              "units": {a: {str(ttl): units[ttl].get(w, {}).get(a) for ttl in units} for a in ARMS}}
                          for w in worlds}
        out[str(s)] = t
    return out


def reading_doc(pins: Mapping[str, Any], problems: Sequence[str], red: Reducer | None,
                meta: Mapping[str, Mapping[str, Any]], eps: Mapping[int, Any] | None, tables: Mapping[int, Any] | None,
                store_doc: Mapping[str, Any]) -> dict[str, Any]:
    rows = red.rows if red is not None else []
    doc: dict[str, Any] = {
        "format": READING_FORMAT, "change": CHANGE, "task": TASK, "dry_run": bool(pins.get("dry_run")),
        "note": "dry run: not a reading" if pins.get("dry_run") else None, "diagnostic": True,
        "diagnostic_note": DIAGNOSTIC, "mechanism": MECHANISM, "ttls": list(TTLS),
        "recording": "every job recorded; no recording cut (ruling 4)",
        "deciding": {"size": DECIDING_SIZE, "ttl": DECIDING_TTL, "arms": list(ARMS)}, "rule": READING_RULE,
        "cautions": list(D6), "rows": len(rows), "invalid": list(problems), "dataset": pins.get("dataset"),
        "manifest_sha256": store_doc.get("manifest_sha256")}
    ttl2 = red.ttl2 if red is not None and red.ttl2_refs is not None else None
    doc["ttl2_against_exp0144_exp0145"] = (
        {"reported": True, "references": {K5: "EXP-0145 (uncapped planner)", V15: "EXP-0144"},
         "compared": ttl2["compared"], "equal": ttl2["equal"], "missing": ttl2["missing"],
         "differing_rows": len(ttl2["differ"]), "fields": dict(sorted(ttl2["fields"].items())),
         "examples": ttl2["differ"][:5]} if ttl2 is not None
        else {"reported": True, "skipped": "off the registered horizon (dry run): no reference row"})
    if problems:
        return {**doc, "status": INVALID, "reading": INVALID}
    size_of = {w: int(m["size"]) for w, m in meta.items()}
    return {**doc, "status": "valid", **build_readings(rows, size_of),
            "reported": reported_tables(rows, meta, eps, tables, None),
            "store": {k: v for k, v in store_doc.items() if k != "manifest_sha256"}}


RESULT_MARKER = ("<!-- m6_ttl_budget_first skeleton: the driver rewrites this file while this line is here; delete "
                 "the line once you edit it -->")


def result_skeleton(reading: Mapping[str, Any]) -> str:
    L = [RESULT_MARKER, "# EXP-NNNN: the order lifetime under the budget-first fund (add-ttl-under-budget-first)", ""]
    if reading.get("dry_run"):
        L += ["**Dry run: not a reading.**", ""]
    L += ["## Question", "", "Under ADR-0068's `spend_cutoff`, what does a longer order lifetime (TTL 3, 4) add over "
          "TTL 2 for the hand-written stack and the learned stack, neither rebuilt, and does the learned stack's edge "
          "hold?", "", "## Cautions (design.md D6)", "", *[f"- {c}" for c in D6], "", "## Result (plain English)", "",
          "TODO (task 2.1).", ""]
    if reading.get("status") == INVALID:
        return "\n".join(L + ["## Reading", "", "**invalid**: no reading.", "",
                              *[f"- {p}" for p in reading["invalid"]], ""])
    d5 = reading["d5"]
    L += ["## Reading (12 producers, TTL 3)", "", f"**`{reading['reading']}`**; D5 branch `{d5['branch']}`: "
          f"{d5['leads_to']}", "", reading["rule"], "",
          "| size | stack | TTL | price (mean, noise floor, relative) | guards worse | label |",
          "|---:|---|---:|---|---|---|"]
    for s in SIZES:
        ps = reading["per_size"][str(s)]
        for a in ARMS:
            c = ps["arms"][a]
            if c.get("status") != "read":
                L.append(f"| {s} | {a} | – | {c.get('status')} | – | – |")
                continue
            for t in LONGER_TTLS:
                x = c["by_ttl"][str(t)]
                if "price" not in x:
                    L.append(f"| {s} | {a} | {t} | {x.get('reading')} | – | – |")
                    continue
                p = x["price"]
                L.append(f"| {s} | {a} | {t} | {p.get('reading')} ({ir._fmt(p.get('mean'), 1)}, "
                         f"{ir._fmt(p.get('floor'), 1)}, {ir._fmt(p.get('relative'), 3)}) | "
                         f"{', '.join(x['guards']['worse']) or 'none'} | `{x['reading']}` |")
    t2 = reading["ttl2_against_exp0144_exp0145"]
    L += ["", "## TTL 2 against EXP-0144 / EXP-0145 (reported)", "", json.dumps(t2, sort_keys=True)[:600], "",
          "## Conclusions", "", "TODO (task 2.1).", ""]
    return "\n".join(L)


def _write_result(out: Path, doc: Mapping[str, Any]) -> None:
    path = out / "RESULT.md"
    if not path.exists() or RESULT_MARKER in path.read_text().splitlines()[:1]:
        ir._write_atomic(path, result_skeleton(doc))


# --- refusals, pins ---


def prereg_problems() -> list[str]:
    if not PREREG_V37_SHA256:
        return ["no pinned m6_prereg_v37.json (task 1.1: freeze and pin it)"]
    if sr._sha(PREREG_V37_PATH) != PREREG_V37_SHA256:
        return ["m6_prereg_v37.json does not match its pinned SHA-256"]
    doc = json.loads(PREREG_V37_PATH.read_text())
    if doc.get("format") != PREREG_FORMAT:
        return [f"m6_prereg_v37.json is not a {PREREG_FORMAT} document"]
    diff = ir.prereg_diff(doc, json.loads(json.dumps(registered_prereg_v37())))
    return [f"the v37 pre-registration differs from the code in {diff}"] if diff else []


def earlier_pin_problems() -> list[str]:
    """The pre-registrations whose code runs here by import: v27 (the job path), v29 (the lifetime's job path), v32 /
    v33 (the fund rule's readings and guards), v34 (the recording wrapper). v35 is retired (ADR-0068): its helpers run
    here under v37's own fingerprints."""
    from . import m6_fund_confirm as fc

    return ([f"v27: {x}" for x in ir.prereg_problems()] + bf.earlier_pin_problems()
            + [f"v34: {x}" for x in fc.prereg_problems()])


def real_problems(exp0144: str | Path, exp0145: str | Path, turn_models: str, start_models: str,
                  source_commit: str, filters: Mapping[str, Any], dataset: str | None, need_dataset: bool
                  ) -> list[str]:
    p = (prereg_problems() + earlier_pin_problems() + input_problems(exp0144, exp0145)
         + tr.checkpoint_problems(turn_models, start_models) + ir.commit_problems(source_commit) + fr.arch_problems()
         + bf.engine_problems())
    set_ = sorted(k for k, v in filters.items() if v is not None)
    if set_:
        p.append(f"a filter is set ({set_})")
    if need_dataset and not dataset:
        p.append("a real run needs --dataset (its name keys the episode ids)")
    return p


def job_fingerprint() -> str:
    return ir._sources([read_jobs, _ttl_read, play_job]) + ":" + bf.job_fingerprint()


def common_pins(dry_run: bool, source_commit: str, job_fn: JobFn, turn_models: str, start_models: str,
                filters: Mapping[str, Any], references: str) -> dict[str, Any]:
    return {"dry_run": dry_run, "source_commit": source_commit, "prereg": PREREG_V37_SHA256,
            "job_fingerprint": job_fingerprint() if job_fn is play_job else f"injected:{job_fn.__name__}",
            "host_arch": sr.host_arch(), "turn_models": turn_models, "start_models": start_models,
            "references": references,
            "inputs_sha256": {"EXP-0144 " + ROWS: EXP0144_ROWS_SHA256, "EXP-0145 " + ROWS: EXP0145_ROWS_SHA256,
                              SELECTION_FILE: sr.SELECTION_SHA256, LOCK_FILE: sr.LOCK_SHA256},
            "filters": dict(filters)}


def _filters(**kw: Any) -> dict[str, Any]:
    return bf._filters(**kw)


def _plan(exp0144: str | Path, worlds: Mapping[int, int] | None, horizon: int | None
          ) -> tuple[dict[str, Any], dict[int, int], str]:
    doc = sr.load_selection(Path(exp0144) / SELECTION_FILE)
    horizons = {s: horizon for s in SIZES} if horizon is not None else dict(HORIZONS)
    played = tuple(sorted(worlds)) if worlds is not None else SIZES
    refs = "none" if any(horizons[s] != HORIZONS[s] for s in played) else "exp0144_exp0145"
    return doc, horizons, refs


def run(out_dir: str | Path, *, exp0144: str | Path, exp0145: str | Path, turn_models: str, start_models: str,
        workers: int = 1, source_commit: str = "", dry_run: bool = False, dataset: str | None = None,
        upload: str | None = None, worlds: Mapping[int, int] | None = None, horizon: int | None = None,
        episodes: int | None = None, replicates: Sequence[int] | None = None, arms: Sequence[str] | None = None,
        ttls: Sequence[int] | None = None, job_fn: JobFn = play_job,
        segment_rows: int = 0, log: Callable[[str], None] = print) -> int:
    """The read end to end, resumable blind on the same `--out-dir`: the jobs with an unrecorded twin first, a stop at
    the first difference (ruling 4), the rest, the dataset and its manifest, validity, readings. Exit 0 valid, 2
    invalid (a stopped run too)."""
    filters = _filters(worlds=worlds, horizon=horizon, episodes=episodes, replicates=replicates, arms=arms, ttls=ttls)
    out = Path(out_dir)
    if not dry_run:
        ir.refuse(real_problems(exp0144, exp0145, turn_models, start_models, source_commit, filters, dataset, True))
    elif input_problems(exp0144, exp0145):
        raise ValueError("; ".join(input_problems(exp0144, exp0145)))
    doc, horizons, refs = _plan(exp0144, worlds, horizon)
    dataset = dataset or out.name
    up = bf.resolve_upload(upload, dry_run)
    workers = bf.usable_workers(workers)
    pins = json.loads(json.dumps({**common_pins(dry_run, source_commit, job_fn, turn_models, start_models, filters,
                                                refs), "format": RUN_FORMAT, "dataset": dataset, "upload": up}))
    run_path = out / RUN_FILE
    if run_path.exists():
        bad = ir.resume_problems({k: v for k, v in json.loads(run_path.read_text()).items()
                                  if k not in ("workers", "started")}, pins)
        if bad:
            raise ValueError("; ".join(bad))
        log(f"[ttl_budget_first] resume in {out}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        ir._write_atomic(run_path, json.dumps({**pins, "started": time.time(), "workers": workers}, indent=1,
                                              sort_keys=True) + "\n")
    for name in (SELECTION_FILE, LOCK_FILE):
        (out / name).write_bytes((Path(exp0144) / name).read_bytes())
    kw = dict(worlds=worlds, episodes=episodes, replicates=replicates, arms=arms, ttls=ttls)

    def jobs_now() -> list[dict[str, Any]]:
        return bf.with_ids(read_jobs(doc, out / SELECTION_FILE, horizons, turn_models, start_models, **kw), out,
                           dataset)

    from ..eval.events import store

    con = store.connect()
    upload_root = None
    if up == "bucket":
        upload_root = f"{store.create_secret(con, store.read_env())}/{dataset}"
    elif up is not None:
        upload_root = up if up.startswith("/") else f"{store.create_secret(con, store.read_env())}/{up}"
    orphan = bf.orphan_rows(out)
    if orphan:
        from . import m6_event_slice as es

        es.close_segment(out, orphan, con, upload_root, log)

    def on_rows(rs: list[dict[str, str]]) -> None:
        """Save, then stop at the first difference (ruling 4): an unrecorded twin unequal to its recorded play or a
        recording failure raises `Stopped` once the segment holding it is saved."""
        ir.save_segment(out, PLAIN_SEGMENT, [r for r in rs if r.get("bf_record") != "true"])
        recd = [r for r in rs if r.get("bf_record") == "true"]
        ir.save_segment(out, EVENT_SEGMENT, recd)
        good = [r for r in recd if not ir.is_failure(r)]
        if good:
            from . import m6_event_slice as es

            es.close_segment(out, good, con, upload_root, log)
        reasons = bf.cut_reason(rs)
        if reasons:
            raise Stopped(reasons)

    jobs = jobs_now()
    if not (out / STOPPED_FILE).exists():
        saved = bf._saved_rows(out)
        keys = [key(r) for r in saved]
        if len(set(keys)) != len(keys) or set(keys) - {key(j) for j in jobs}:
            raise ValueError("resume: saved rows are doubled or not jobs of this read")
        done = set(keys)
        first = [j for j in jobs if j["bf_twin"] and key(j) not in done]
        rest = [j for j in jobs if not j["bf_twin"] and key(j) not in done]
        try:
            with ir.WorkerPool(job_fn, workers, out / LIVE_FILE) as pool:
                log(f"[ttl_budget_first] jobs with an unrecorded twin: {len(first)} to play ({len(done)} saved)")
                pool.stream(first, on_rows, segment_rows or max(1, workers), stamp=True)
                log(f"[ttl_budget_first] the rest: {len(rest)} to play")
                pool.stream(rest, on_rows, segment_rows or max(8, 4 * max(1, workers)), stamp=True)
        except Stopped as exc:
            ir._write_atomic(out / STOPPED_FILE, json.dumps({"reasons": exc.reasons, "at": time.time()}, indent=1,
                                                            sort_keys=True) + "\n")
            log(f"[ttl_budget_first] stopped at the first difference (ruling 4): {exc.reasons[:2]}")
    ir._write_atomic(out / ROWS_FILE, ir._jsonl(sorted(bf._saved_rows(out), key=key)))
    if not (out / STOPPED_FILE).exists():
        from . import m6_event_slice as es

        es.finish_dataset(out, con, source_commit, upload_root, dataset)
    return _finish(out, jobs, exp0144, exp0145, log)


def evaluate(out: Path, jobs: Sequence[Mapping[str, Any]], exp0144: str | Path, exp0145: str | Path,
             dataset_dir: Path | str | None) -> tuple[list[str], Reducer, dict[int, Any] | None, dict[int, Any] | None,
                                                       dict[str, Any]]:
    from ..eval.events import store

    pins = json.loads((out / RUN_FILE).read_text())
    refs = None
    if pins.get("references") != "none":
        refs = load_ttl2_references(exp0144, exp0145, {key(j) for j in jobs if int(j[TTL_FIELD]) == BASE_TTL})
    red = reduce_rows(bf.iter_rows(out / ROWS_FILE), jobs, refs)
    problems = red.problems()
    if (out / STOPPED_FILE).exists():
        stopped = json.loads((out / STOPPED_FILE).read_text())
        problems.append(f"the run stopped at the first difference (ruling 4): {list(stopped['reasons'])[:2]}")
    tables: dict[int, Any] | None = None
    eps: dict[int, Any] | None = None
    store_doc: dict[str, Any] = {}
    recorded = {int(j["es_episode_id"]): j for j in jobs if j["bf_record"]}
    if recorded and not (out / STOPPED_FILE).exists():
        if not (out / MANIFEST_FILE).exists():
            problems.append("no manifest.json: the dataset was not finished")
        else:
            manifest = json.loads((out / MANIFEST_FILE).read_text())
            con = store.connect()
            try:
                dp, tables = bf.dataset_checks(con, dataset_dir or out / DATASET_DIR, manifest, recorded)
                if tables or not dp:
                    lp, eps = delivery_checks(con, recorded)
                    dp += lp
            except Exception as exc:  # noqa: BLE001 - an unreadable dataset is a problem of the run
                dp, tables, eps = [f"dataset checks failed: {type(exc).__name__}: {str(exc)[:200]}"], None, None
            problems += dp
            store_doc = {**bf.store_report(red.rows, manifest), "manifest_sha256": store.manifest_sha256(manifest)}
    else:
        store_doc = bf.store_report(red.rows, None)
    return problems, red, eps, tables, store_doc


def _finish(out: Path, jobs: Sequence[Mapping[str, Any]], exp0144: str | Path, exp0145: str | Path,
            log: Callable[[str], None], dataset_dir: Path | str | None = None) -> int:
    pins = json.loads((out / RUN_FILE).read_text())
    problems, red, eps, tables, store_doc = evaluate(out, jobs, exp0144, exp0145, dataset_dir)
    meta = sr.world_meta(sr.load_selection(out / SELECTION_FILE))
    rd = ir._canon_json(reading_doc(pins, problems, red, meta, eps, tables, store_doc))
    ir._write_atomic(out / READING_FILE, json.dumps(rd, indent=1, sort_keys=True) + "\n")
    _write_result(out, rd)
    if problems:
        log(f"[ttl_budget_first] invalid: {list(problems)[:3]}")
        return INVALID_EXIT
    log(f"[ttl_budget_first] valid: {len(red.rows)} rows, reading {rd['reading']}, D5 {rd['d5']['branch']}")
    return 0


def recompute(out_dir: str | Path, *, exp0144: str | Path, exp0145: str | Path,
              dataset_dir: str | Path | None = None, log: Callable[[str], None] = print) -> int:
    """`reading.json` rebuilt from `episode_rows.jsonl` (streamed), the reference rows and the dataset (verified
    against its manifest, every query re-run); MATCH 0, MISMATCH or invalid 2. No replay."""
    out = Path(out_dir)
    recorded = json.loads((out / READING_FILE).read_text())
    pins = json.loads((out / RUN_FILE).read_text())
    red: Reducer | None = None
    try:
        if not pins.get("dry_run"):
            bad = input_problems(exp0144, exp0145)
            if bad:
                raise ValueError("; ".join(bad))
        doc = sr.load_selection(out / SELECTION_FILE)
        f = dict(pins.get("filters") or {})
        horizons = {s: int(f["horizon"]) for s in SIZES} if f.get("horizon") else dict(HORIZONS)
        reads = read_jobs(doc, out / SELECTION_FILE, horizons, pins["turn_models"], pins["start_models"],
                          worlds={int(s): int(n) for s, n in f["worlds"]} if f.get("worlds") else None,
                          episodes=f.get("episodes"), replicates=f.get("replicates"), arms=f.get("arms"),
                          ttls=f.get("ttls"))
        jobs = bf.with_ids(reads, out, str(pins["dataset"]))
        problems, red, eps, tables, store_doc = evaluate(out, jobs, exp0144, exp0145, dataset_dir)
        meta = sr.world_meta(doc)
    except (ValueError, OSError, KeyError) as exc:
        problems, eps, tables, store_doc, meta = [f"recompute: {exc}"], None, None, {}, {}
    rebuilt = ir._canon_json(reading_doc(pins, problems, red, meta, eps, tables, store_doc))
    if recorded.get("status") == INVALID or rebuilt.get("status") == INVALID:
        log(f"[ttl_budget_first] recompute: invalid (recorded {recorded.get('invalid')}, rebuilt "
            f"{rebuilt.get('invalid')})")
        return INVALID_EXIT
    diff = sorted(k for k in set(rebuilt) | set(recorded) if rebuilt.get(k) != recorded.get(k))
    if diff:
        log(f"[ttl_budget_first] recompute: MISMATCH in {diff}")
        return INVALID_EXIT
    log(f"[ttl_budget_first] recompute: MATCH (reading {rebuilt['reading']})")
    return 0


# --- the pre-registration (v37) ---


def driver_fingerprint() -> str:
    lines = [x for x in Path(__file__).read_text().splitlines() if not x.startswith("PREREG_V37_SHA256")]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def planner_fingerprint() -> str:
    """The hand-written stack's planner code (ADR-0068: no planner cap) and `domain/producer_planner.py` whole."""
    from ..domain import producer_planner as pp
    from ..eval import baselines as bl

    return ir._sources([bl.planner_funding_budget, bl.producing_entity_planner_buyahead_rf, bl.plan_reservations_first,
                        bl.blocked_shortfall, bl.over_sustainable_max, bl.over_sustainable_max_exact,
                        bl.buyahead_view, bl._with_inbound, bl._action_from_producing_command]) + ":" + bf._files(
                            Path(pp.__file__))


def code_fingerprints() -> dict[str, str]:
    from ..domain import events as dev
    from ..domain import recording as drec
    from ..eval.events import record as erec
    from ..eval.events import store

    src = ir._sources
    ev = Path(store.__file__).parent
    from . import m6_event_slice as es

    return {"driver": driver_fingerprint(), "jobs": job_fingerprint(),
            "v35_driver": bf.driver_fingerprint(),  # the retired driver whose helpers run here, whole but its pin line
            "store_segments": src([es.close_segment, es.finish_dataset, fr.seen_text]),
            "mechanism": bf.mechanism_fingerprint(), "planner": planner_fingerprint(),
            "validity": src([Reducer, reduce_rows, delivery_checks, input_problems, load_ttl2_references,
                             real_problems, prereg_problems, earlier_pin_problems, run, evaluate, recompute,
                             bf.dataset_checks, bf.twin_problems, bf.cut_reason, bf.row_diff, bf.comparable]),
            "readings": src([label, arm_cell, combine, _t3, size_reading, ttl4_gains_over_ttl3_both, d5_branch,
                             build_readings,
                             fr.paired_units, fr.guard_check, fr.prize_label]),
            "reported": src([delivery_table, reported_tables, reading_doc, result_skeleton, ir.arm_reading,
                             ir.paired_gaps, ir.gap_stats, tr.loss_classes, tr.fill_rate]),
            "recording": bf._files(Path(drec.__file__), Path(dev.__file__), Path(erec.__file__), Path(store.__file__),
                                   ev / "schema.sql", ev / "views.sql"),
            "analyses": bf._files(bf.IDENTITY_SQL, bf.TABLES_SQL, DELIVERY_SQL)}


def registered_prereg_v37() -> dict[str, Any]:
    from . import m6_fund_confirm as fc

    return {
        "format": PREREG_FORMAT, "change": CHANGE, "task": "1.1 (frozen before any data; task 2.1 runs under it)",
        "diagnostic": DIAGNOSTIC,
        "question": "design.md: what a longer order lifetime adds over TTL 2 under spend_cutoff (ADR-0068) for the "
                    "hand-written stack and the learned stack, neither rebuilt, and whether the learned stack's edge "
                    "holds",
        "inputs_sha256": {"EXP-0144 artifacts/run/" + ROWS: EXP0144_ROWS_SHA256,
                          "EXP-0145 artifacts/run/" + ROWS: EXP0145_ROWS_SHA256,
                          "EXP-0139 " + SELECTION_FILE: sr.SELECTION_SHA256, "EXP-0139 " + LOCK_FILE: sr.LOCK_SHA256},
        "checkpoints_sha256": {"turn_models": tr.TURN_MODELS_SHA256, "start_models": tr.START_MODELS_SHA256},
        "sample": {"arms": list(ARMS), "kept": {str(s): n for s, n in KEPT.items()}, "deciding_size": DECIDING_SIZE,
                   "reported_size": REPORTED_SIZE,
                   "replicates": {str(s): list(v) for s, v in REPLICATES_AT.items()},
                   "horizons": {str(s): h for s, h in HORIZONS.items()}, "ttls": list(TTLS),
                   "mechanism": MECHANISM,
                   "jobs": "EXP-0144's jobs (m6_fund_budget_first.read_jobs) under spend_cutoff, once per lifetime: "
                           "the same world-episodes, replicates and draw keys; no seed drawn"},
        "unrecorded_twins": {"worlds_per_size": TWIN_WORLDS, "replicate": TWIN_REPLICATE, "played_first": True,
                  "every_arm_and_lifetime": True,
                  "recording_cut": False,
                  "on_difference": "ruling 4: no recording cut; a difference of an unrecorded twin, a recording "
                                   "failure or a mechanism identity miss makes the run invalid; the jobs with an "
                                   "unrecorded twin play first and the run stops at the first difference (the "
                                   "segment holding it saved), the evidence in " + STOPPED_FILE},
        "validity": ["demand and shock digests equal across arms, lifetimes and replicates of a world-episode",
                     "mechanism in force spend_cutoff at reset (row and unrecorded twin)",
                     "lifetime in force = the job's at reset (row) and on every order the episode placed (dataset)",
                     "unrecorded twins equal their recorded play",
                     "the mechanism identities hold (budget_first_identities.sql)",
                     "no failed, missing, doubled or foreign row; the dataset equals its manifest"],
        "identities": list(bf.IDENTITIES),
        "ttl2_comparison": {"reported": True, K5: "EXP-0145's rows (uncapped planner)", V15: "EXP-0144's rows",
                            "rule": "m6_fund_budget_first.row_diff (timing, stage and the drivers' own fields aside)"},
        "reading": {"rule": READING_RULE, "floor_se": fr.FLOOR_SE, "lever_line": fr.LEVER_LINE,
                    "death_share_rise": fr.DEATH_SHARE_RISE, "guards": list(fr.GUARDS), "deciding_ttl": DECIDING_TTL,
                    "readings": list(READINGS), "d5": dict(LEADS),
                    "d5_rule": "harmful -> ttl2_stays_diagnose_side_effect; undefined -> no_branch; no_lever -> "
                               "ttl2_stays_diagnose_expired; lever_both at 12 and lever_both at 42 -> propose_ttl "
                               "(TTL 4 when the difference TTL 4 − TTL 3 gains for both stacks at 12, else TTL 3); "
                               "any other "
                               "-> to_user_both_tables"},
        "cautions": list(D6),
        "stop": {"estimate_vcpu_h": ESTIMATE_VCPU_H, "stop_billed_vcpu_h": STOP_VCPU_H,
                 "rule": "sizing.md: stop counted from the run's start, enforced by the watchdog"},
        "host": {"arch": list(sr.X86), "engine": "duckdb 1.5.6"},
        "earlier_pins": {"v27": ir.PREREG_V27_SHA256, "v29": tr.PREREG_V29_SHA256, "v32": fr.st.PREREG_V32_SHA256,
                         "v33": fr.PREREG_V33_SHA256, "v34": fc.PREREG_V34_SHA256,
                         "retired": "v35 / v36 (ADR-0068; train/registry/retired.json)"},
        "code_fingerprints": code_fingerprints(),
    }


def freeze(path: Path | None = None) -> str:
    target = PREREG_V37_PATH if path is None else Path(path)
    target.write_text(json.dumps(registered_prereg_v37(), indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return str(sr._sha(target))


# --- exit marker, CLI ---


def write_exit_marker(out_dir: str | Path, mode: str, code: int, error: str | None = None) -> Path:
    path = Path(out_dir) / f"{mode}.exit"
    path.parent.mkdir(parents=True, exist_ok=True)
    ir._write_atomic(path, json.dumps({"format": EXIT_FORMAT, "mode": mode, "exit_code": int(code), "error": error,
                                       "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                       "unix": time.time(), "host": socket.gethostname(), "pid": os.getpid()},
                                      sort_keys=True) + "\n")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    args = list(sys.argv[1:] if argv is None else argv)
    pre_mode, pre_out = bf._prescan(args)
    marked = pre_mode in ("run", "recompute") and bool(pre_out)
    if marked:
        (Path(str(pre_out)) / f"{pre_mode}.exit").unlink(missing_ok=True)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("freeze", "run", "recompute"), required=True)
    ap.add_argument("--exp0144", help="EXP-0144's artifacts/run directory (EXP-0139's selection, the learned rows)")
    ap.add_argument("--exp0145", help="EXP-0145's artifacts/run directory (the hand-written stack's TTL-2 rows)")
    ap.add_argument("--turn-models", default="")
    ap.add_argument("--start-models", default="")
    ap.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=0, help="0 = every usable vCPU (never pinned)")
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dataset")
    ap.add_argument("--upload")
    ap.add_argument("--dataset-dir")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worlds")
    ap.add_argument("--horizon", type=int)
    ap.add_argument("--episodes", type=int)
    ap.add_argument("--replicates")
    ap.add_argument("--arms")
    ap.add_argument("--ttls")
    ap.add_argument("--segment-rows", type=int, default=0)

    def fail(msg: str) -> NoReturn:
        if marked:
            write_exit_marker(str(pre_out), str(pre_mode), INVALID_EXIT, f"argument error: {msg}")
        ap.error(msg)

    try:
        a = ap.parse_args(args)
    except SystemExit:
        if marked:
            write_exit_marker(str(pre_out), str(pre_mode), INVALID_EXIT, "argument error")
        raise
    if a.mode != "freeze":
        if not a.out_dir:
            fail(f"--mode {a.mode} needs --out-dir")
        if not a.exp0144 or not a.exp0145:
            fail("--exp0144 and --exp0145 are needed")
    try:
        worlds = ir._sizes_arg(a.worlds)
    except ValueError as exc:
        fail(f"--worlds: {exc}")
    arms = [x for x in a.arms.split(",") if x] if a.arms else None
    if arms and set(arms) - set(ARMS):
        fail(f"--arms: unknown {sorted(set(arms) - set(ARMS))}")
    ttls = [int(x) for x in a.ttls.split(",") if x] if a.ttls else None
    if ttls and (set(ttls) - set(TTLS) or BASE_TTL not in ttls):
        fail(f"--ttls: a subset of {list(TTLS)} holding {BASE_TTL}")
    reps = [int(x) for x in a.replicates.split(",")] if a.replicates else None
    code, error = ERROR_EXIT, None
    try:
        if a.mode == "freeze":
            if a.dry_run:
                raise ValueError("--mode freeze writes the registered v37; it has no dry run")
            sha = freeze()
            print(f"[ttl_budget_first] froze {PREREG_V37_PATH.name}: sha256 {sha} (pin it in PREREG_V37_SHA256)")
            code = 0
        elif a.mode == "recompute":
            code = recompute(a.out_dir, exp0144=a.exp0144, exp0145=a.exp0145, dataset_dir=a.dataset_dir)
        else:
            code = run(a.out_dir, exp0144=a.exp0144, exp0145=a.exp0145, turn_models=a.turn_models,
                       start_models=a.start_models, workers=a.workers, source_commit=a.source_commit,
                       dry_run=a.dry_run, dataset=a.dataset, upload=a.upload, worlds=worlds, horizon=a.horizon,
                       episodes=a.episodes, replicates=reps, arms=arms, ttls=ttls,
                       segment_rows=a.segment_rows)
    except ValueError as exc:
        print(f"[ttl_budget_first] refused: {exc}", file=sys.stderr)
        code, error = INVALID_EXIT, f"refused: {exc}"
    except BaseException as exc:  # noqa: BLE001 - the marker must still appear; re-raised below
        error = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:]
        if a.out_dir and a.mode != "freeze":
            write_exit_marker(a.out_dir, a.mode, ERROR_EXIT if not isinstance(exc, SystemExit) else
                              int(exc.code or 0), error)
        raise
    if a.out_dir and a.mode != "freeze":
        write_exit_marker(a.out_dir, a.mode, code, error)
    return code


if __name__ == "__main__":
    sys.exit(main())
