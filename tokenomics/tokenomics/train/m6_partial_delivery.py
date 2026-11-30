"""What partial delivery is worth with the ordering policies that exist (add-partial-delivery task 1.3; design.md D5,
D6; ADR-0069).

Under the world rule `partial_delivery = by_part` a completed sub-order counts whatever happens to the order's other
parts, so splitting an order no longer risks the parts already made. This read plays the hand-written producer
`k5_rf5` with three ordering policies, each under all-or-nothing and under `by_part`, the same draw keys, every job
under ADR-0068's `spend_cutoff` at TTL 2 on EXP-0139's locked selection (the worlds of EXP-0143 to EXP-0146):
- `mww_keyed` (MWWk, whole orders: the hand-written stack), replicates 0 and 1 at 12 producers, 0 at 42;
- `even_split` and `proportional`, the roster v2 orderers that split an order over the eligible producers, replicate 0.
12 producers decide, 42 are reported. Neutrality: every MWWk row under both rules equals its EXP-0146 TTL-2 row of
the hand-written stack, and 8 learned-stack world-episodes under `by_part` equal their EXP-0146 rows.

Everything runs by import, nothing pinned is edited: EXP-0144's jobs and draw keys (`m6_fund_budget_first.read_jobs`),
the mechanism swap, the unrecorded twin and the recording of its play (`m6_fund_budget_first`, its helpers run here under
v38's fingerprints), `m6_ttl_read.play_ttl_job`, `m6_fund_rule`'s paired difference, noise floor and guard rule, the
event store and the mechanism identities. The ordering policy of the hand-written stack's job path is swapped per job
(`m6_imitation.BASE_ORDERER`, read at call time), the world's rule through `routing_audit.job_config` as the fund
settings are; the rule in force is read from each fresh system at reset (ruling 2c) and the order counts of D3 come
from `eval/partial_trace.py`.

DIAGNOSTIC ONLY (D7): the splitting orderers were written for all-or-nothing and for another producer, the worlds have
been read by eight experiments, and no learned policy splits. No orderer is written or tuned here.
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
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

from . import m6_fund_budget_first as bf
from . import m6_fund_rule as fr
from . import m6_indep_read as ir
from . import m6_slack_read as sr
from . import m6_ttl_budget_first as tb
from . import m6_ttl_read as tr

CHANGE = "add-partial-delivery"
TASK = "1.3 (design.md D5, D6)"
TTL_FIELD, MECH_FIELD, KIND_FIELD = bf.TTL_FIELD, bf.MECH_FIELD, bf.KIND_FIELD
READ_KIND, MECHANISM = bf.READ_KIND, bf.SPEND_CUTOFF
K5, V15 = bf.K5, bf.V15
BY_PART, ALL_OR_NOTHING = "by_part", "all_or_nothing"
RULES = (ALL_OR_NOTHING, BY_PART)
MWWK, EVEN, PROP, LEARNED = "mww_keyed", "even_split", "proportional", "learned"
SPLITTERS = (EVEN, PROP)
ORDERERS = (MWWK, *SPLITTERS)
SIZES, DECIDING_SIZE, REPORTED_SIZE = bf.SIZES, 12, 42
KEPT, HORIZONS, REPLICATES_AT = dict(bf.KEPT), dict(bf.HORIZONS), dict(bf.REPLICATES_AT)
SPLIT_REPLICATES = (0,)
LEARNED_WORLDS, LEARNED_SIZE = 4, 12  # D5: 8 learned world-episodes (4 worlds x 2 episodes, replicate 0) under by_part
TWIN_WORLDS = bf.TWIN_WORLDS
# this read's own fields (pd_): never compared with a reference row or a twin
ORDERER_FIELD, RULE_FIELD = "pd_orderer", "pd_rule"
RULE_IN_FORCE, TWIN_RULE_IN_FORCE = "pd_rule_in_force", "pd_twin_rule_in_force"
OWN_PREFIX = "pd_"
EXP0146_ROWS_SHA256 = "31f3475cedb83ad353bda7a0ddd66b965e6cfb8fa1b7522dcf255545e739a5e8"
SELECTION_FILE, LOCK_FILE, ROWS = bf.SELECTION_FILE, bf.LOCK_FILE, "episode_rows.jsonl"
RUN_FILE, ROWS_FILE, LIVE_FILE, READING_FILE = ir.RUN_FILE, ir.ROWS_FILE, ir.LIVE_FILE, ir.READING_FILE
TIMING_FILE, SIZES_FILE, STOPPED_FILE = "timing.json", "sizes.json", tb.STOPPED_FILE
MANIFEST_FILE, DATASET_DIR = bf.MANIFEST_FILE, bf.DATASET_DIR
EVENT_SEGMENT, PLAIN_SEGMENT = bf.EVENT_SEGMENT, bf.PLAIN_SEGMENT
EXPIRED_SQL = bf.ANALYSES / "expired_by_size.sql"
RUN_FORMAT, READING_FORMAT, EXIT_FORMAT = ("m6-partial-delivery-run-v1", "m6-partial-delivery-reading-v1",
                                           "m6-partial-delivery-exit-v1")
TIMING_FORMAT, SIZES_FORMAT = "m6-partial-delivery-timing-v1", "m6-partial-delivery-sizes-v1"
INVALID, INVALID_EXIT, NO_RUN_EXIT, ERROR_EXIT = ir.INVALID, ir.INVALID_EXIT, 3, 1
UNDEFINED, NOT_PLAYED = ir.UNDEFINED, ir.NOT_PLAYED
PREREG_V38_PATH = Path(__file__).resolve().parent / "registry" / "m6_prereg_v38.json"
PREREG_V38_SHA256: str | None = "c5eeb4a46d2f968115deceb6224ab5f191c7c6722a47960d3c50646cbda7584f"
PREREG_FORMAT = "m6-prereg-v38"
GAINS, LEVEL, LOSES = fr.GAINS, fr.LEVEL, fr.LOSES
SPLIT_BEATS_WHOLE, SPLIT_MATCHES_WHOLE, WHOLE_STAYS_AHEAD = ("split_beats_whole", "split_matches_whole",
                                                            "whole_stays_ahead")
AGAINST_WHOLE = {GAINS: SPLIT_BEATS_WHOLE, LEVEL: SPLIT_MATCHES_WHOLE, LOSES: WHOLE_STAYS_AHEAD}
# D6: what the reading leads to (by precedence)
DIAGNOSE_LOSS, SPLIT_REFERENCE, WHOLE_STAYS, NO_BRANCH = ("diagnose_loss", "split_reference", "whole_stays",
                                                          "no_branch")
LEADS = {
    DIAGNOSE_LOSS: "The rule's worth reads loses for an arm: diagnosed before anything else.",
    SPLIT_REFERENCE: "A splitting orderer reads split_beats_whole with no guard worse than the hand-written stack's: "
                     "k5_rf5 with that orderer is the strongest hand-written stack under the rule; the director records "
                     "it as the reference for later reads, checks that add-gate-v3's roster draft holds it, and the "
                     "ordering agent's split is reopened in the rebuild proposal.",
    WHOLE_STAYS: "No splitting orderer beats the hand-written stack under the rule: the rule stays (the user's "
                 "decision); the hand-written stack stays MWWk with whole orders; splitting is left to the learned "
                 "orderer of the rebuild.",
    NO_BRANCH: "A deciding label is undefined: no branch.",
}
# sizing.md: tranche 15 vCPU-h; stop = 1.5 x estimate counted from the run's start; cuts in order, 12 never cut
TRANCHE_VCPU_H, STOP_FACTOR, SETUP_S, DEFAULT_WORKERS = 15.0, 1.5, 145.0, 32
CUTS = ("42:proportional", "42:whole")
Key = tuple[str, ...]
JobFn = Callable[[Mapping[str, Any]], dict[str, str]]

DIAGNOSTIC = ("Diagnostic only (design.md D7): the splitting orderers were written for all-or-nothing and for another "
              "producer; the worlds were read by EXP-0139 to EXP-0146; no learned policy splits, so the read does not "
              "measure what a learned split would deliver. No orderer is written or tuned here.")
READING_RULE = (
    "design.md D5, 12 producers decide, delivered units decide; EXP-0143's paired difference, 3 SE noise floor and "
    "guard rule (m6_fund_rule.paired_units / guard_check), per splitting orderer s (even_split, proportional), every "
    "job under spend_cutoff at TTL 2: (1) worth of the rule = units(s, by_part) - units(s, all_or_nothing) -> gains / "
    "level / loses, with the guards against s under all-or-nothing; (2) against the hand-written stack = units(s, "
    "by_part) - units(MWWk, by_part) -> split_beats_whole (above the noise floor) / split_matches_whole (inside it) / "
    "whole_stays_ahead (below it), with the guards against MWWk named. D6 by precedence: loses on any arm -> "
    "diagnose_loss; a split_beats_whole with no guard worse -> split_reference; an undefined label -> no_branch; else "
    "whole_stays.")
D7 = ("The splitting orderers were written for the all-or-nothing rule and for another producer (entity_planner); "
      "no orderer is written or tuned here.",
      "The worlds were read by eight experiments (EXP-0139 to EXP-0146): the reading is diagnostic.",
      "No learned policy splits today, so the read does not measure what a learned split would deliver.",
      "Under by_part the potential Φ undercounts split deliveries (DIAGNOSTICS 46, ruling 1); Φ is not a measure here.",
      "Under by_part the routing tracer's wasted_* columns count the delivered parts of partly delivered orders (the "
      "tracer is pinned by v32 / v33); the read's waste is pd_wasted_units_*, zero under the rule.",
      "A partly delivered order's ConsumerOrderOutcome has completed = False (the pinned meaning), so readers of "
      "`completed` count it as rejected: the inversion counts (inversion_*) in the episode rows do. The guards are "
      "unaffected (starvation reads the fill rate, which counts delivered parts); no reported table here reads "
      "`completed`.")


# --- the jobs (D5) ---


def key(r: Mapping[str, Any]) -> Key:
    """(world, episode, replicate, arm, order_ttl, mechanism, orderer, rule)."""
    return (*bf.key(r), str(r.get(ORDERER_FIELD)), str(r.get(RULE_FIELD)))


def arm_label(j: Mapping[str, Any]) -> str:
    return f"{j['arm']}+{j[ORDERER_FIELD]}"


def read_jobs(doc: Mapping[str, Any], selection_path: str | Path, horizons: Mapping[int, int], turn_models: str,
              start_models: str, *, worlds: Mapping[int, int] | None = None, episodes: int | None = None,
              replicates: Sequence[int] | None = None, orderers: Sequence[str] | None = None,
              rules: Sequence[str] | None = None, learned: bool = True, cuts: Sequence[str] = ()
              ) -> list[dict[str, Any]]:
    """EXP-0144's jobs under spend_cutoff at TTL 2 (EXP-0139's world-episodes, replicates and draw keys), the hand-
    written producer's per orderer and rule (MWWk at every registered replicate, the splitting orderers at replicate 0),
    the learned stack's 8 neutrality jobs under by_part (12 producers, the first 4 kept worlds, replicate 0); unrecorded
    twins on replicate 0 of the first 4 kept worlds per size. Every job records. `cuts` = sizes.json's (sizing.md)."""
    base = bf.read_jobs(doc, selection_path, horizons, turn_models, start_models, record=True, worlds=worlds,
                        episodes=episodes, replicates=replicates, arms=[K5, V15], mechanisms=[MECHANISM])
    index = {str(e["id"]): i for s in SIZES for i, e in enumerate(ir.kept_entries(doc, s))}
    out: list[dict[str, Any]] = []
    for j in base:
        s, rep = int(j["size"]), int(j["replicate"])
        if "42:whole" in cuts and s == REPORTED_SIZE:
            continue
        if j["arm"] == V15:
            if learned and s == LEARNED_SIZE and index[str(j["world"])] < LEARNED_WORLDS and rep == 0 and (
                    rules is None or BY_PART in rules):
                out.append({**j, ORDERER_FIELD: LEARNED, RULE_FIELD: BY_PART})
            continue
        for o in ORDERERS:
            if (orderers is not None and o not in orderers) or (o != MWWK and rep not in SPLIT_REPLICATES):
                continue
            if f"{s}:{o}" in cuts:
                continue
            for rule in RULES:
                if rules is None or rule in rules:
                    out.append({**j, ORDERER_FIELD: o, RULE_FIELD: rule})
    return out


def _order(j: Mapping[str, Any], i: int) -> tuple[bool, int, bool, bool, int]:
    """Twins first (ruling 4: a difference stops the run early), then longest first: 42 before 12, the learned stack,
    then the splitting orderers, then MWWk."""
    return (not j.get("bf_twin"), -int(j["size"]), j["arm"] != V15, j.get(ORDERER_FIELD) == MWWK, i)


def with_ids(jobs: list[dict[str, Any]], out: Path, dataset: str) -> list[dict[str, Any]]:
    from ..eval.events.record import episode_id

    jobs = [j for _, j in sorted(((_order(j, i), j) for i, j in enumerate(jobs)), key=lambda x: x[0])]
    for i, j in enumerate(jobs):
        j["es_episode_id"] = episode_id(dataset, json.dumps(list(key(j))))
        j["es_dataset"] = dataset
        j["es_work"] = str(out / "work" / f"e{i:06d}")
    return jobs


# --- one job: the orderer, the rule, the record, the twin ---


@contextlib.contextmanager
def _orderer(name: str) -> Iterator[None]:
    """The hand-written stack's job path with another ordering policy: `m6_imitation.BASE_ORDERER` (read at call time
    by `side_effect_job`) swapped for the job's; MWWk and the learned stack leave it as it is. Restored after."""
    from . import m6_imitation as im

    if name in (MWWK, LEARNED):
        yield
        return
    if name not in SPLITTERS:
        raise ValueError(f"unknown orderer {name!r}")
    original = im.BASE_ORDERER
    im.BASE_ORDERER = name
    try:
        yield
    finally:
        im.BASE_ORDERER = original


@contextlib.contextmanager
def _delivering(rule: str) -> Iterator[None]:
    """The job's world under its partial-delivery rule: `routing_audit.job_config` swapped (as the fund settings are);
    all-or-nothing leaves it as it is. The env applies the rule at reset (`domain.partial_delivery.apply`)."""
    from ..domain.config import validate_partial_delivery
    from ..eval import routing_audit as ra

    if rule == ALL_OR_NOTHING:
        yield
        return
    if rule != BY_PART:
        raise ValueError(f"unknown rule {rule!r}")
    original = ra.job_config

    def job_config(job: Any) -> object:
        cfg = replace(original(job), partial_delivery=rule)  # type: ignore[type-var]
        validate_partial_delivery(cfg)
        return cfg

    ra.job_config = job_config
    try:
        yield
    finally:
        ra.job_config = original


@contextlib.contextmanager
def _observed(seen: list[str], observers: list[Any]) -> Iterator[None]:
    """Ruling 2c: every env either job path builds records, right after each reset, the partial-delivery rule its fresh
    system plays; and carries a `PartialObserver` (design D3's order counts)."""
    from ..eval.partial_trace import PartialObserver
    from . import m6_imitation as im
    from . import m6_onpolicy as op

    turn_env, episode_env = op.turn_env, im._episode_env

    def wrap(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def build(job: Any) -> Any:
            env = fn(job)
            obs = PartialObserver()
            obs.attach(env)
            observers.append(obs)
            original_reset = env.reset

            def reset(*args: Any, **kwargs: Any) -> Any:
                out = original_reset(*args, **kwargs)
                rule = env.system.partial_delivery
                seen.append(ALL_OR_NOTHING if rule is None else str(rule))
                return out

            env.reset = reset
            return env

        return build

    op.turn_env, im._episode_env = wrap(turn_env), wrap(episode_env)
    try:
        yield
    finally:
        op.turn_env, im._episode_env = turn_env, episode_env


def _base(job: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in bf._base(job).items() if not k.startswith(OWN_PREFIX)}


def _stamp(job: Mapping[str, Any]) -> dict[str, str]:
    return {**bf._stamp(job), ORDERER_FIELD: str(job[ORDERER_FIELD]), RULE_FIELD: str(job[RULE_FIELD])}


def play_job(job: Mapping[str, Any]) -> dict[str, str]:
    """One job, as `m6_fund_budget_first.play_budget_job` plays a reading job (the mechanism swap, a twin job first
    unrecorded, then recorded with its tables written to its work directory), with the job's orderer and rule, the
    rule in force read at every reset and D3's order counts; the dataset's arm is `arm+orderer`, its job key this
    read's key."""
    from ..eval.contract import job_failure
    from . import m6_fund_confirm as fc

    base, m, stamp = _base(job), str(job[MECH_FIELD]), _stamp(job)
    twin: dict[str, str] | None = None
    twin_s = 0.0
    twin_seen: list[str] = []
    twin_rule: list[str] = []
    seen: list[str] = []
    rule_seen: list[str] = []
    observers: list[Any] = []
    envs: list[Any] = []
    with _orderer(str(job[ORDERER_FIELD])), _delivering(str(job[RULE_FIELD])), bf._mechanised(m):
        if job["bf_twin"]:
            t0 = time.perf_counter()
            with bf._mechanism_read(twin_seen), _observed(twin_rule, []):
                twin = tr._stamped(tr.play_ttl_job, base)
            twin_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        with fc._recording(envs), bf._mechanism_read(seen), _observed(rule_seen, observers):
            row = tr._stamped(tr.play_ttl_job, base)
        played = time.perf_counter() - t0
    out = {**row, **stamp, bf.MECH_IN_FORCE: fr.seen_text(seen), RULE_IN_FORCE: fr.seen_text(rule_seen),
           "es_seconds": repr(played)}
    if observers and not ir.is_failure(row):
        out.update(observers[-1].cells())
    if twin is not None:
        bad = ir.is_failure(twin)
        out.update({"es_plain_seconds": repr(twin_s), bf.TWIN_MECH_IN_FORCE: fr.seen_text(twin_seen),
                    TWIN_RULE_IN_FORCE: fr.seen_text(twin_rule),
                    "bf_twin_sha256": "" if bad else comparable_sha(twin),
                    "bf_twin_diff": json.dumps(["(the unrecorded play failed)"] if bad
                                               else ["(the recorded play failed)"] if ir.is_failure(row)
                                               else row_diff(row, twin))})
        if ir.is_failure(row) and not bad:
            out["bf_recording_failed"] = "true"
    if ir.is_failure(row):
        return out
    try:
        from ..eval.events import record, store

        if len(envs) != 1:
            raise RuntimeError(f"{len(envs)} envs built, not 1")
        env = envs[0]
        tables = record.episode_tables(
            env.config, record.Played(env.episode_stats, env, played), arm=arm_label(job), world=str(job["world"]),
            world_seed=int(job["world_seed"]), seed=int(job["episode"]), horizon=int(job["horizon"]),
            producer_turns=bool(env.producer_turns), job_key=json.dumps(list(key(job))),
            dataset=str(job["es_dataset"]))
        work = Path(str(job["es_work"]))
        for p in work.glob("*"):  # a replay after a crash: the writer appends
            p.unlink()
        writer = store.SegmentWriter(work)
        record.write_episode(writer, int(job["es_episode_id"]), tables)
        writer.close()
    except Exception as exc:  # noqa: BLE001 - the job's failure row (a recording failure)
        fail = {**job_failure(base, exc).to_dict(), TTL_FIELD: str(job[TTL_FIELD]), **stamp,
                "bf_recording_failed": "true"}
        return {**fail, **{k: v for k, v in out.items() if k.startswith(("bf_twin", "es_plain"))
                           or k in (bf.TWIN_MECH_IN_FORCE, TWIN_RULE_IN_FORCE)}}
    out.update({"es_events": str(sum(len(c) for c in env.event_log)),
                "es_rows": json.dumps({t: len(r) for t, r in tables.items()}, sort_keys=True)})
    return out


# --- inputs, references ---


def input_problems(exp0144: str | Path, exp0146: str | Path) -> list[str]:
    d, e = Path(exp0144), Path(exp0146)
    want = ((d / SELECTION_FILE, sr.SELECTION_SHA256), (d / LOCK_FILE, sr.LOCK_SHA256),
            (e / ROWS, EXP0146_ROWS_SHA256))
    return [f"{p}: SHA-256 {sr._sha(p)} differs from the registered {h[:12]}…" for p, h in want if sr._sha(p) != h]


def ref_key(r: Mapping[str, Any]) -> Key:
    return bf.key(r)  # (world, episode, replicate, arm, order_ttl, mechanism)


def load_references(exp0146: str | Path, keys: set[Key]) -> dict[Key, dict[str, Any]]:
    """EXP-0146's TTL-2 rows under spend_cutoff (both stacks), by hash, only the keys this read compares."""
    path = Path(exp0146) / ROWS
    if sr._sha(path) != EXP0146_ROWS_SHA256:
        raise ValueError(f"{path}: SHA-256 differs from the registered {EXP0146_ROWS_SHA256[:12]}…")
    out: dict[Key, dict[str, Any]] = {}
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if str(r.get(TTL_FIELD)) != "2" or r.get(MECH_FIELD) != MECHANISM:
                continue
            k = ref_key(r)
            if k in keys:
                out[k] = r
    return out


def comparable(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in bf.comparable(row).items() if not k.startswith(OWN_PREFIX)}


def row_diff(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """The fields two rows differ in: timing, the drivers' own fields (bf_, es_, pd_) and EXP-0143's aside."""
    x, y = comparable(a), comparable(b)
    return sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))


def comparable_sha(row: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(comparable(row), sort_keys=True).encode()).hexdigest()


def twin_problems(r: Mapping[str, Any]) -> list[str]:
    """`m6_fund_budget_first.twin_problems` over this read's comparable fields (its pd_ cells aside)."""
    if r.get("bf_recording_failed") == "true":
        return [f"{key(r)}: recording failed where the unrecorded play ran"]
    if r.get("bf_twin") != "true":
        return []
    d = list(json.loads(r.get("bf_twin_diff") or '["(no twin)"]'))
    if not d and not ir.is_failure(r) and r.get("bf_twin_sha256") != comparable_sha(r):
        d = ["(the twin's hash differs from the stored row)"]
    return [f"{key(r)}: differs from its twin in {d[:5]}"] if d else []


# --- validity, streamed ---


class Reducer:
    def __init__(self, jobs: Sequence[Mapping[str, Any]], refs: Mapping[Key, Mapping[str, Any]] | None) -> None:
        self.jobs = {key(j): j for j in jobs}
        self.refs = refs
        self.seen: set[Key] = set()
        self.problems_: dict[str, list[str]] = {n: [] for n in (
            "failed jobs", "duplicate rows", "rows that are not jobs of this read", "rows of another horizon",
            "plays under another mechanism than spend_cutoff", "plays under another rule than their job (ruling 2c)",
            "unrecorded twins that differ from their recorded play", "rows that differ from their EXP-0146 row",
            "MWWk rows that differ between the two rules", "reference rows missing")}
        self.lacking: set[str] = set()
        self.digests: dict[tuple[str, str], set[tuple[str, str]]] = {}
        self.mww: dict[Key, dict[str, dict[str, Any]]] = {}
        self.neutral = {"compared": 0, "equal": 0, "mww_pairs": 0}
        self.rows: list[dict[str, Any]] = []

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
                    f"{k}: {r.get(bf.MECH_IN_FORCE)!r} / twin {r.get(bf.TWIN_MECH_IN_FORCE)!r}")
        want = str(job[RULE_FIELD])
        if r.get(RULE_IN_FORCE) != want or (job["bf_twin"] and r.get(TWIN_RULE_IN_FORCE) != want):
            self._p("plays under another rule than their job (ruling 2c)",
                    f"{k}: {r.get(RULE_IN_FORCE)!r} / twin {r.get(TWIN_RULE_IN_FORCE)!r}, job {want!r}")
        if job["bf_twin"]:
            for p in twin_problems(r):
                self._p("unrecorded twins that differ from their recorded play", p)
        self.digests.setdefault((str(r["world"]), str(r["episode"])), set()).add(
            (str(r.get("demand_digest")), str(r.get("shock_digest"))))
        if job[ORDERER_FIELD] in (MWWK, LEARNED):
            if self.refs is not None:
                ref = self.refs.get(ref_key(r))
                if ref is None:
                    self._p("reference rows missing", str(k))
                else:
                    self.neutral["compared"] += 1
                    d = row_diff(r, ref)
                    if d:
                        self._p("rows that differ from their EXP-0146 row", f"{k}: {d[:6]}")
                    else:
                        self.neutral["equal"] += 1
            if job[ORDERER_FIELD] == MWWK:
                pair = self.mww.setdefault(ref_key(r), {})
                pair[str(job[RULE_FIELD])] = comparable(r)
                if len(pair) == 2:
                    self.neutral["mww_pairs"] += 1
                    if pair[ALL_OR_NOTHING] != pair[BY_PART]:
                        d = sorted(f for f in set(pair[ALL_OR_NOTHING]) | set(pair[BY_PART])
                                   if pair[ALL_OR_NOTHING].get(f) != pair[BY_PART].get(f))
                        self._p("MWWk rows that differ between the two rules", f"{ref_key(r)}: {d[:6]}")
                    del self.mww[ref_key(r)]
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
            p.append(f"{len(bad)} world-episodes played different demand or shock schedules across arms, orderers, "
                     f"rules or replicates, e.g. {bad[:2]}")
        return p


def reduce_rows(rows: Iterator[Mapping[str, Any]] | Sequence[Mapping[str, Any]], jobs: Sequence[Mapping[str, Any]],
                refs: Mapping[Key, Mapping[str, Any]] | None = None) -> Reducer:
    red = Reducer(jobs, refs)
    for r in rows:
        red.add(r)
    return red


def rule_checks(con: Any, recorded: Mapping[int, Mapping[str, Any]]) -> list[str]:
    """Ruling 2c on the dataset: every recorded episode's stored world carries its job's rule."""
    cur = con.execute("SELECT e.episode_id, json_extract_string(w.config, '$.partialDelivery') "
                      "FROM episodes e JOIN world_config w USING (config_digest)")
    got = {int(e): (r or ALL_OR_NOTHING) for e, r in cur.fetchall()}
    wrong = [e for e, j in recorded.items() if got.get(e) != str(j[RULE_FIELD])]
    return [f"{len(wrong)} recorded episodes' worlds carry another rule than their job, e.g. {wrong[:2]}"] if wrong else []


def expired_tables(con: Any) -> dict[int, list[dict[str, Any]]]:
    cur = con.execute(EXPIRED_SQL.read_text())
    out: dict[int, list[dict[str, Any]]] = {}
    for e, b, acc, exp in cur.fetchall():
        out.setdefault(int(e), []).append({"size_bin": str(b), "accepted": int(acc), "expired": int(exp)})
    return out


# --- readings (D5), D6 ---


def _rows(rows: Sequence[Mapping[str, Any]], size_of: Mapping[str, int], size: int, orderer: str, rule: str
          ) -> list[Mapping[str, Any]]:
    return [r for r in rows if size_of.get(str(r["world"])) == size and r.get("arm") == K5
            and r.get(ORDERER_FIELD) == orderer and r.get(RULE_FIELD) == rule]


def worth(rows: Sequence[Mapping[str, Any]], size_of: Mapping[str, int], size: int, orderer: str) -> dict[str, Any]:
    """D5 (1): what the rule is worth for one orderer: by_part against all-or-nothing, the same orderer."""
    a, b = _rows(rows, size_of, size, orderer, ALL_OR_NOTHING), _rows(rows, size_of, size, orderer, BY_PART)
    if not a or not b:
        return {"reading": NOT_PLAYED}
    p = fr.paired_units(a, b)
    g = fr.guard_check(b, a, K5)
    return {"prize": bf._prize(p), "reading": p["reading"], "guards": g, "guards_worse_named": list(g["worse"])}


def against_whole(rows: Sequence[Mapping[str, Any]], size_of: Mapping[str, int], size: int, orderer: str
                  ) -> dict[str, Any]:
    """D5 (2): a splitting orderer under by_part against the hand-written stack (MWWk) under by_part."""
    a, b = _rows(rows, size_of, size, MWWK, BY_PART), _rows(rows, size_of, size, orderer, BY_PART)
    if not a or not b:
        return {"reading": NOT_PLAYED}
    p = fr.paired_units(a, b)
    g = fr.guard_check(b, a, K5)
    lab = AGAINST_WHOLE.get(str(p["reading"]), UNDEFINED)
    return {"difference": units_text(orderer), "prize": bf._prize(p), "reading": lab, "guards": g,
            "guards_worse_named": list(g["worse"])}


def units_text(orderer: str) -> str:
    return f"units({orderer}, by_part) - units({MWWK}, by_part)"


def size_reading(rows: Sequence[Mapping[str, Any]], size_of: Mapping[str, int], size: int) -> dict[str, Any]:
    if not any(size_of.get(str(r["world"])) == size for r in rows):
        return {"status": NOT_PLAYED}
    return {"status": "read",
            "worth": {o: worth(rows, size_of, size, o) for o in ORDERERS},
            "against_whole": {o: against_whole(rows, size_of, size, o) for o in SPLITTERS}}


def d6_branch(cell: Mapping[str, Any]) -> dict[str, Any]:
    """D6 by precedence on 12 producers."""
    if cell.get("status") != "read":
        return {"branch": NO_BRANCH, "leads_to": LEADS[NO_BRANCH]}
    worths = {o: str(w.get("reading")) for o, w in cell["worth"].items()}
    vs = cell["against_whole"]
    if LOSES in worths.values():
        b, named = DIAGNOSE_LOSS, sorted(o for o, w in worths.items() if w == LOSES)
    else:
        winners = [o for o, x in vs.items() if x.get("reading") == SPLIT_BEATS_WHOLE and not x.get("guards_worse_named")]
        deciding = [str(w) for o, w in worths.items() if o in SPLITTERS] + [str(x.get("reading")) for x in vs.values()]
        if winners:
            b = SPLIT_REFERENCE
            named = sorted(winners, key=lambda o: -float(vs[o]["prize"].get("mean") or 0.0))
        elif any(r in (UNDEFINED, NOT_PLAYED) for r in deciding):
            b, named = NO_BRANCH, []
        else:
            b, named = WHOLE_STAYS, []
    return {"branch": b, "named": named, "leads_to": LEADS[b]}


def build_readings(rows: Sequence[Mapping[str, Any]], size_of: Mapping[str, int]) -> dict[str, Any]:
    per = {str(s): size_reading(rows, size_of, s) for s in SIZES}
    per[str(REPORTED_SIZE)]["reported_only"] = True
    d12 = per[str(DECIDING_SIZE)]
    labels = ({o: d12["against_whole"][o].get("reading") for o in SPLITTERS} if d12.get("status") == "read" else {})
    return {"reading": labels or UNDEFINED, "per_size": per, "d6": d6_branch(d12)}


def _num(r: Mapping[str, Any], k: str) -> float:
    v = r.get(k)
    return 0.0 if v in (None, "", "None") else float(v)


def reported_tables(rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Mapping[str, Any]],
                    eps: Mapping[int, Mapping[str, Any]] | None, expired: Mapping[int, Sequence[Mapping[str, Any]]] | None,
                    note: str | None) -> dict[str, Any]:
    """D5, never deciding: orders in full and partly delivered beside units, the units wasted under all-or-nothing,
    the expired share by bid size (DIAGNOSTICS 45), lost units by reason, held stock, fill, input orders by lag, per
    world, by regime / ρ tercile, everything at 42."""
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
        t: dict[str, Any] = {"rho_tercile_upper": bounds, "cells": {}, "per_world": {}}
        for o in (*ORDERERS, LEARNED):
            for rule in RULES:
                rc = [r for r in rows if str(r["world"]) in ws and r.get(ORDERER_FIELD) == o and r.get(RULE_FIELD) == rule]
                if not rc:
                    continue
                n = len(rc)
                arm = V15 if o == LEARNED else K5
                cell: dict[str, Any] = {
                    "episodes": n, "units_mean": sum(_num(r, "units") for r in rc) / n,
                    "fill": tr.fill_rate(rc), "lost_units": tr.loss_classes(rc),
                    "flags": {k: v for k, v in _flags(rc, arm, ws).items() if k != "loss_classes"},
                    "holding_units_per_cycle": sum(_num(r, "holding_units_per_cycle") for r in rc) / n,
                    "split_share_consumer": sum(_num(r, "trace_split_share_consumer") for r in rc) / n,
                    "per_episode": {f: sum(_num(r, f) for r in rc) / n for f in _pd_cells()}}
                ids = [int(x["es_episode_id"]) for x in rc if x.get("es_episode_id") not in (None, "")]
                cell["input_delivery"] = (tb.delivery_table(eps, ids) if eps is not None else {"dropped": note or "no dataset"})
                cell["expired_by_bid_size"] = (_expired(expired, ids) if expired is not None
                                               else {"dropped": note or "no dataset"})
                t["cells"][f"{o}:{rule}"] = cell
        units: dict[str, dict[str, list[float]]] = {}
        for r in rows:
            w = str(r["world"])
            if w in ws:
                units.setdefault(w, {}).setdefault(f"{r.get(ORDERER_FIELD)}:{r.get(RULE_FIELD)}", []).append(
                    _num(r, "units"))
        t["per_world"] = {w: {"rho": rho[w], "regime": regime[w], "rho_tercile": terc.get(w),
                              "units": {c: sum(v) / len(v) for c, v in sorted(units.get(w, {}).items())}}
                          for w in worlds}
        for o in SPLITTERS:
            diffs = {}
            for w in worlds:
                u = t["per_world"][w]["units"]
                if f"{o}:{BY_PART}" in u and f"{MWWK}:{BY_PART}" in u:
                    diffs[w] = u[f"{o}:{BY_PART}"] - u[f"{MWWK}:{BY_PART}"]
            t["cells"].setdefault(f"{o}:{BY_PART}", {})["against_whole_by_axis"] = {
                "regime": fr.axis_cells(diffs, regime), "rho_tercile": fr.axis_cells(diffs, terc)}
        out[str(s)] = t
    return out


def _pd_cells() -> tuple[str, ...]:
    from ..eval.partial_trace import cell_names

    return cell_names()


def _expired(expired: Mapping[int, Sequence[Mapping[str, Any]]], ids: Sequence[int]) -> dict[str, Any]:
    acc: dict[str, int] = {}
    exp: dict[str, int] = {}
    for e in ids:
        for x in expired.get(e, ()):
            acc[x["size_bin"]] = acc.get(x["size_bin"], 0) + int(x["accepted"])
            exp[x["size_bin"]] = exp.get(x["size_bin"], 0) + int(x["expired"])
    return {b: {"accepted": acc[b], "expired": exp.get(b, 0), "expired_share": exp.get(b, 0) / acc[b] if acc[b] else None}
            for b in sorted(acc)}


def reading_doc(pins: Mapping[str, Any], problems: Sequence[str], red: Reducer | None,
                meta: Mapping[str, Mapping[str, Any]], eps: Mapping[int, Any] | None, expired: Mapping[int, Any] | None,
                tables: Mapping[int, Any] | None, store_doc: Mapping[str, Any]) -> dict[str, Any]:
    rows = red.rows if red is not None else []
    doc: dict[str, Any] = {
        "format": READING_FORMAT, "change": CHANGE, "task": TASK, "dry_run": bool(pins.get("dry_run")),
        "note": "dry run: not a reading" if pins.get("dry_run") else None, "diagnostic": True,
        "diagnostic_note": DIAGNOSTIC, "mechanism": MECHANISM, "ttl": 2, "rules": list(RULES),
        "orderers": list(ORDERERS), "deciding": {"size": DECIDING_SIZE, "measure": "delivered units"},
        "rule": READING_RULE, "cautions": list(D7), "rows": len(rows), "invalid": list(problems),
        "dataset": pins.get("dataset"), "manifest_sha256": store_doc.get("manifest_sha256"),
        "cuts": list(pins.get("cuts") or [])}
    doc["neutrality"] = ({**red.neutral, "references": "EXP-0146 TTL-2 rows under spend_cutoff"
                         if red.refs is not None else "none (off the registered horizon: dry run)"}
                        if red is not None else {})
    if problems:
        return {**doc, "status": INVALID, "reading": INVALID}
    size_of = {w: int(m["size"]) for w, m in meta.items()}
    return {**doc, "status": "valid", **build_readings(rows, size_of),
            "reported": reported_tables(rows, meta, eps, expired, None),
            "budget_tables": ({str(o): bf.event_tables(tables, [int(r["es_episode_id"]) for r in rows
                                                                 if r.get(ORDERER_FIELD) == o])
                               for o in (*ORDERERS, LEARNED)} if tables is not None else {"dropped": "no dataset"}),
            "store": {k: v for k, v in store_doc.items() if k != "manifest_sha256"}}


RESULT_MARKER = ("<!-- m6_partial_delivery skeleton: the driver rewrites this file while this line is here; delete the "
                 "line once you edit it -->")


def result_skeleton(reading: Mapping[str, Any]) -> str:
    L = [RESULT_MARKER, "# EXP-NNNN: what partial delivery is worth with the existing orderers (add-partial-delivery)", ""]
    if reading.get("dry_run"):
        L += ["**Dry run: not a reading.**", ""]
    L += ["## Question", "", "Under ADR-0069's partial delivery by part (`by_part`), with every job under `spend_cutoff` at "
          "TTL 2: what is the rule worth for the hand-written producer `k5_rf5` with the orderers that split "
          "(`even_split`, `proportional`), and does a splitting orderer beat the hand-written stack (`k5_rf5` + MWWk, "
          "whole orders)?", "", "## Cautions (design.md D7)", "", *[f"- {c}" for c in D7], "",
          "## Result (plain English)", "", "TODO (task 2.1).", ""]
    if reading.get("status") == INVALID:
        return "\n".join(L + ["## Reading", "", "**invalid**: no reading.", "", *[f"- {p}" for p in reading["invalid"]],
                              ""])
    d6 = reading["d6"]
    L += ["## Reading (12 producers, delivered units)", "", f"D6 branch **`{d6['branch']}`** {d6.get('named') or ''}: "
          f"{d6['leads_to']}", "", reading["rule"], "",
          "| size | orderer | worth of the rule (mean, noise floor, relative) | against MWWk (mean, noise floor) | "
          "guards worse |", "|---:|---|---|---|---|"]
    for s in SIZES:
        ps = reading["per_size"][str(s)]
        if ps.get("status") != "read":
            L.append(f"| {s} | – | {ps.get('status')} | – | – |")
            continue
        for o in ORDERERS:
            w = ps["worth"][o]
            wp = w.get("prize", {})
            vs = ps["against_whole"].get(o, {"reading": "–"})
            vp = vs.get("prize", {})
            L.append(f"| {s} | {o} | {w.get('reading')} ({ir._fmt(wp.get('mean'), 1)}, {ir._fmt(wp.get('floor'), 1)}, "
                     f"{ir._fmt(wp.get('relative'), 3)}) | {vs.get('reading')} ({ir._fmt(vp.get('mean'), 1)}, "
                     f"{ir._fmt(vp.get('floor'), 1)}) | {', '.join(vs.get('guards_worse_named') or []) or 'none'} |")
    L += ["", "## Neutrality", "", json.dumps(reading.get("neutrality"), sort_keys=True), "", "## Conclusions", "",
          "TODO (task 2.1).", ""]
    return "\n".join(L)


def _write_result(out: Path, doc: Mapping[str, Any]) -> None:
    path = out / "RESULT.md"
    if not path.exists() or RESULT_MARKER in path.read_text().splitlines()[:1]:
        ir._write_atomic(path, result_skeleton(doc))


# --- refusals, pins ---


def prereg_problems() -> list[str]:
    if not PREREG_V38_SHA256:
        return ["no pinned m6_prereg_v38.json (task 1.3: freeze and pin it)"]
    if sr._sha(PREREG_V38_PATH) != PREREG_V38_SHA256:
        return ["m6_prereg_v38.json does not match its pinned SHA-256"]
    doc = json.loads(PREREG_V38_PATH.read_text())
    if doc.get("format") != PREREG_FORMAT:
        return [f"m6_prereg_v38.json is not a {PREREG_FORMAT} document"]
    diff = ir.prereg_diff(doc, json.loads(json.dumps(registered_prereg_v38())))
    return [f"the v38 pre-registration differs from the code in {diff}"] if diff else []


def earlier_pin_problems() -> list[str]:
    """The pre-registrations whose code runs here by import: v27, v29, v32 / v33, v34 (through v37's list) and v37
    (its delivery table)."""
    return tb.earlier_pin_problems() + [f"v37: {x}" for x in tb.prereg_problems()]


def real_problems(exp0144: str | Path, exp0146: str | Path, turn_models: str, start_models: str, source_commit: str,
                  filters: Mapping[str, Any], dataset: str | None, need_dataset: bool) -> list[str]:
    p = (prereg_problems() + earlier_pin_problems() + input_problems(exp0144, exp0146)
         + tr.checkpoint_problems(turn_models, start_models) + ir.commit_problems(source_commit) + fr.arch_problems()
         + bf.engine_problems())
    set_ = sorted(k for k, v in filters.items() if v is not None)
    if set_:
        p.append(f"a filter is set ({set_})")
    if need_dataset and not dataset:
        p.append("a real run needs --dataset (its name keys the episode ids)")
    return p


def job_fingerprint() -> str:
    return ir._sources([read_jobs, _order, with_ids, _orderer, _delivering, _observed, _base, _stamp, play_job,
                        arm_label, key]) + ":" + bf.job_fingerprint()


def _filters(**kw: Any) -> dict[str, Any]:
    return bf._filters(**kw)


def common_pins(dry_run: bool, source_commit: str, job_fn: JobFn, turn_models: str, start_models: str,
                filters: Mapping[str, Any], references: str, cuts: Sequence[str]) -> dict[str, Any]:
    return {"dry_run": dry_run, "source_commit": source_commit, "prereg": PREREG_V38_SHA256,
            "job_fingerprint": job_fingerprint() if job_fn is play_job else f"injected:{job_fn.__name__}",
            "host_arch": sr.host_arch(), "turn_models": turn_models, "start_models": start_models,
            "references": references, "cuts": list(cuts),
            "inputs_sha256": {"EXP-0146 " + ROWS: EXP0146_ROWS_SHA256, SELECTION_FILE: sr.SELECTION_SHA256,
                              LOCK_FILE: sr.LOCK_SHA256},
            "filters": dict(filters)}


def _horizons(horizon: int | None, worlds: Mapping[int, int] | None) -> tuple[dict[int, int], str]:
    horizons = {s: horizon for s in SIZES} if horizon is not None else dict(HORIZONS)
    played = tuple(sorted(worlds)) if worlds is not None else SIZES
    return horizons, ("none" if any(horizons[s] != HORIZONS[s] for s in played) else "exp0146")


def _jobs_kw(f: Mapping[str, Any]) -> dict[str, Any]:
    return dict(worlds={int(s): int(n) for s, n in f["worlds"]} if f.get("worlds") else None,
                episodes=f.get("episodes"), replicates=f.get("replicates"), orderers=f.get("orderers"),
                rules=f.get("rules"), learned=not f.get("no_learned"))


# --- --mode timing / size (sizing.md) ---


def timing(out_dir: str | Path, *, exp0144: str | Path, exp0146: str | Path, turn_models: str, start_models: str,
           workers: int = 1, source_commit: str = "", dry_run: bool = False, horizon: int | None = None,
           sizes: Sequence[int] | None = None, job_fn: JobFn = play_job, log: Callable[[str], None] = print) -> int:
    """Per size the first kept world's first episode, replicate 0, every cell the read plays (MWWk and both splitting
    orderers under both rules; the learned stack under by_part at 12), each recorded with its unrecorded twin:
    `timing.json` with the recorded and plain seconds per cell. Exit 0, 2 on a failed or differing play."""
    out = Path(out_dir)
    if not dry_run:
        ir.refuse(real_problems(exp0144, exp0146, turn_models, start_models, source_commit,
                                _filters(horizon=horizon, sizes=sizes), "timing", False))
    elif input_problems(exp0144, exp0146):
        raise ValueError("; ".join(input_problems(exp0144, exp0146)))
    doc = sr.load_selection(Path(exp0144) / SELECTION_FILE)
    horizons, _ = _horizons(horizon, None)
    played = list(sizes) if sizes is not None else list(SIZES)
    jobs = read_jobs(doc, Path(exp0144) / SELECTION_FILE, horizons, turn_models, start_models,
                     worlds={s: 1 for s in played}, episodes=1, replicates=[0])
    out.mkdir(parents=True, exist_ok=True)
    jobs = with_ids(jobs, out / "timing_work", "timing")
    rows: list[dict[str, str]] = []
    with ir.WorkerPool(job_fn, bf.usable_workers(workers), out / "timing.live.jsonl") as pool:
        pool.stream(jobs, rows.extend, max(1, len(jobs)), stamp=True)
    problems = [p for r in rows for p in twin_problems(r)] + [
        f"{key(r)}: failed" for r in rows if ir.is_failure(r)]
    cells: dict[str, dict[str, float]] = {}
    for r in rows:
        if ir.is_failure(r):
            continue
        c = cell_name(int(r["size"]), str(r[ORDERER_FIELD]), str(r[RULE_FIELD]))
        cells[c] = {"recorded_s": float(r.get("es_seconds") or 0.0), "plain_s": float(r.get("es_plain_seconds") or 0.0)}
    doc_t = {"format": TIMING_FORMAT, "dry_run": dry_run, "prereg": PREREG_V38_SHA256, "host_arch": sr.host_arch(),
             "horizons": {str(s): horizons[s] for s in played}, "cells": dict(sorted(cells.items())),
             "problems": problems, "source_commit": source_commit}
    ir._write_atomic(out / TIMING_FILE, json.dumps(doc_t, indent=1, sort_keys=True) + "\n")
    log(f"[partial_delivery] timing: {len(cells)} cells, {len(problems)} problems")
    return INVALID_EXIT if problems or len(cells) != len(jobs) else 0


def cell_name(size: int, orderer: str, rule: str) -> str:
    return f"{size}:{orderer}:{rule}"


def size_plan(timing_doc: Mapping[str, Any], billed_vcpu_h: float, workers: int, jobs_for: Callable[[Sequence[str]],
              Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """sizing.md's rule, arithmetic only: each planned job at its cell's recorded seconds plus its twin's plain seconds;
    wall = max(CPU-s / workers, longest job) + setup; billed = workers x wall / 3600; the run fits when stop = 1.5 x
    billed <= tranche - billed so far. Cuts in order (CUTS); 12 producers is never cut. A missing cell -> run false."""
    cells = timing_doc["cells"]
    tried = []
    for n in range(len(CUTS) + 1):
        cuts = list(CUTS[:n])
        jobs = jobs_for(cuts)
        cost, missing = [], set()
        for j in jobs:
            c = cell_name(int(j["size"]), str(j[ORDERER_FIELD]), str(j[RULE_FIELD]))
            if c not in cells:
                missing.add(c)
                continue
            cost.append(cells[c]["recorded_s"] + (cells[c]["plain_s"] if j["bf_twin"] else 0.0))
        if missing:
            return {"run": False, "why": f"no timing for cells {sorted(missing)}", "tried": tried}
        cpu = sum(cost)
        wall = max(cpu / workers, max(cost) if cost else 0.0) + SETUP_S
        billed = workers * wall / 3600
        stop = STOP_FACTOR * billed
        row = {"cuts": cuts, "jobs": len(jobs), "cpu_s": cpu, "wall_s": wall, "estimate_vcpu_h": billed,
               "stop_vcpu_h": stop, "fits": stop <= TRANCHE_VCPU_H - billed_vcpu_h}
        tried.append(row)
        if row["fits"]:
            return {"run": True, **row, "tried": tried, "workers": workers}
    return {"run": False, "why": "even with every cut the stop passes the tranche", "tried": tried}


def size(out_dir: str | Path, *, timing_path: str | Path, billed_vcpu_h: float, exp0144: str | Path,
         workers: int = DEFAULT_WORKERS, log: Callable[[str], None] = print) -> int:
    out = Path(out_dir)
    t = json.loads(Path(timing_path).read_text())
    if not t.get("dry_run") and t.get("prereg") != PREREG_V38_SHA256:
        raise ValueError("the timing was not taken under the pinned v38")
    if t.get("problems"):
        raise ValueError(f"the timing has problems: {t['problems'][:2]}")
    doc = sr.load_selection(Path(exp0144) / SELECTION_FILE)

    def jobs_for(cuts: Sequence[str]) -> list[dict[str, Any]]:
        return read_jobs(doc, Path(exp0144) / SELECTION_FILE, dict(HORIZONS), "", "", cuts=cuts)

    plan = size_plan(t, billed_vcpu_h, workers, jobs_for)
    body = {"format": SIZES_FORMAT, "prereg": PREREG_V38_SHA256, "dry_run": bool(t.get("dry_run")),
            "billed_so_far_vcpu_h": billed_vcpu_h, "tranche_vcpu_h": TRANCHE_VCPU_H, "plan": plan, "timing": t,
            "timing_sha256": hashlib.sha256(json.dumps(t, sort_keys=True).encode()).hexdigest()}
    out.mkdir(parents=True, exist_ok=True)
    ir._write_atomic(out / SIZES_FILE, json.dumps(body, indent=1, sort_keys=True) + "\n")
    log(f"[partial_delivery] size: run {plan['run']} {plan.get('cuts')} estimate {plan.get('estimate_vcpu_h')} "
        f"stop {plan.get('stop_vcpu_h')}")
    return 0 if plan["run"] else NO_RUN_EXIT


def sizes_problems(sizes_path: str | Path | None, exp0144: str | Path) -> tuple[list[str], list[str]]:
    """A real run needs a real sizes.json under the pinned v38 that says run and whose plan the size rule reproduces on
    its embedded timing; returns (problems, cuts)."""
    if sizes_path is None:
        return ["a real run needs --sizes"], []
    s = json.loads(Path(sizes_path).read_text())
    p = []
    if s.get("dry_run") or s.get("prereg") != PREREG_V38_SHA256:
        p.append("sizes.json is a dry run's or was not sized under the pinned v38")
    if hashlib.sha256(json.dumps(s.get("timing"), sort_keys=True).encode()).hexdigest() != s.get("timing_sha256"):
        p.append("sizes.json's embedded timing does not hash to its timing_sha256")
    plan = s.get("plan") or {}
    if not plan.get("run"):
        p.append("sizes.json says run: false")
    doc = sr.load_selection(Path(exp0144) / SELECTION_FILE)
    again = size_plan(s["timing"], float(s["billed_so_far_vcpu_h"]), int(plan.get("workers") or DEFAULT_WORKERS),
                      lambda cuts: read_jobs(doc, Path(exp0144) / SELECTION_FILE, dict(HORIZONS), "", "", cuts=cuts))
    if json.loads(json.dumps(again)) != json.loads(json.dumps(plan)):
        p.append("the size rule does not reproduce sizes.json's plan")
    return p, list(plan.get("cuts") or [])


# --- --mode run ---


def run(out_dir: str | Path, *, exp0144: str | Path, exp0146: str | Path, turn_models: str, start_models: str,
        workers: int = 1, source_commit: str = "", dry_run: bool = False, dataset: str | None = None,
        upload: str | None = None, sizes_path: str | Path | None = None, worlds: Mapping[int, int] | None = None,
        horizon: int | None = None, episodes: int | None = None, replicates: Sequence[int] | None = None,
        orderers: Sequence[str] | None = None, rules: Sequence[str] | None = None, no_learned: bool | None = None,
        job_fn: JobFn = play_job, segment_rows: int = 0, log: Callable[[str], None] = print) -> int:
    """The read end to end, resumable blind on the same `--out-dir`: the jobs with an unrecorded twin first, a stop at
    the first difference (ruling 4), the rest, the dataset and its manifest, validity, readings. Exit 0 valid, 2
    invalid (a stopped run too)."""
    filters = _filters(worlds=worlds, horizon=horizon, episodes=episodes, replicates=replicates, orderers=orderers,
                       rules=rules, no_learned=no_learned)
    out = Path(out_dir)
    cuts: list[str] = []
    if not dry_run:
        bad, cuts = sizes_problems(sizes_path, exp0144)
        ir.refuse(real_problems(exp0144, exp0146, turn_models, start_models, source_commit, filters, dataset, True)
                  + bad)
    elif input_problems(exp0144, exp0146):
        raise ValueError("; ".join(input_problems(exp0144, exp0146)))
    doc = sr.load_selection(Path(exp0144) / SELECTION_FILE)
    horizons, refs = _horizons(horizon, worlds)
    dataset = dataset or out.name
    up = bf.resolve_upload(upload, dry_run)
    workers = bf.usable_workers(workers)
    pins = json.loads(json.dumps({**common_pins(dry_run, source_commit, job_fn, turn_models, start_models, filters,
                                                refs, cuts), "format": RUN_FORMAT, "dataset": dataset, "upload": up}))
    run_path = out / RUN_FILE
    if run_path.exists():
        bad = ir.resume_problems({k: v for k, v in json.loads(run_path.read_text()).items()
                                  if k not in ("workers", "started")}, pins)
        if bad:
            raise ValueError("; ".join(bad))
        log(f"[partial_delivery] resume in {out}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        ir._write_atomic(run_path, json.dumps({**pins, "started": time.time(), "workers": workers}, indent=1,
                                              sort_keys=True) + "\n")
    for name in (SELECTION_FILE, LOCK_FILE):
        (out / name).write_bytes((Path(exp0144) / name).read_bytes())
    jobs = with_ids(read_jobs(doc, out / SELECTION_FILE, horizons, turn_models, start_models, cuts=cuts,
                              **_jobs_kw(filters)), out, dataset)

    from ..eval.events import store

    con = store.connect()
    upload_root = None
    if up == "bucket":
        upload_root = f"{store.create_secret(con, store.read_env())}/{dataset}"
    elif up is not None:
        upload_root = up if up.startswith("/") else f"{store.create_secret(con, store.read_env())}/{up}"
    from . import m6_event_slice as es

    orphan = bf.orphan_rows(out)
    if orphan:
        es.close_segment(out, orphan, con, upload_root, log)

    def on_rows(rs: list[dict[str, str]]) -> None:
        ir.save_segment(out, PLAIN_SEGMENT, [r for r in rs if r.get("bf_record") != "true"])
        recd = [r for r in rs if r.get("bf_record") == "true"]
        ir.save_segment(out, EVENT_SEGMENT, recd)
        good = [r for r in recd if not ir.is_failure(r)]
        if good:
            es.close_segment(out, good, con, upload_root, log)
        reasons = [p for r in rs for p in twin_problems(r)]
        if reasons:
            raise tb.Stopped(reasons)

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
                log(f"[partial_delivery] jobs with an unrecorded twin: {len(first)} to play ({len(done)} saved)")
                pool.stream(first, on_rows, segment_rows or max(1, workers), stamp=True)
                log(f"[partial_delivery] the rest: {len(rest)} to play")
                pool.stream(rest, on_rows, segment_rows or max(8, 4 * max(1, workers)), stamp=True)
        except tb.Stopped as exc:
            ir._write_atomic(out / STOPPED_FILE, json.dumps({"reasons": exc.reasons, "at": time.time()}, indent=1,
                                                            sort_keys=True) + "\n")
            log(f"[partial_delivery] stopped at the first difference (ruling 4): {exc.reasons[:2]}")
    ir._write_atomic(out / ROWS_FILE, ir._jsonl(sorted(bf._saved_rows(out), key=key)))
    if not (out / STOPPED_FILE).exists():
        es.finish_dataset(out, con, source_commit, upload_root, dataset)
    return _finish(out, jobs, exp0146, log)


def evaluate(out: Path, jobs: Sequence[Mapping[str, Any]], exp0146: str | Path, dataset_dir: Path | str | None
             ) -> tuple[list[str], Reducer, dict[int, Any] | None, dict[int, Any] | None, dict[int, Any] | None,
                        dict[str, Any]]:
    from ..eval.events import store

    pins = json.loads((out / RUN_FILE).read_text())
    refs = None
    if pins.get("references") != "none":
        refs = load_references(exp0146, {ref_key(j) for j in jobs if j[ORDERER_FIELD] in (MWWK, LEARNED)})
    red = reduce_rows(bf.iter_rows(out / ROWS_FILE), jobs, refs)
    problems = red.problems()
    if (out / STOPPED_FILE).exists():
        stopped = json.loads((out / STOPPED_FILE).read_text())
        problems.append(f"the run stopped at the first difference (ruling 4): {list(stopped['reasons'])[:2]}")
    tables = eps = expired = None
    store_doc: dict[str, Any] = {}
    recorded = {int(j["es_episode_id"]): j for j in jobs}
    if recorded and not (out / STOPPED_FILE).exists():
        if not (out / MANIFEST_FILE).exists():
            problems.append("no manifest.json: the dataset was not finished")
        else:
            manifest = json.loads((out / MANIFEST_FILE).read_text())
            con = store.connect()
            try:
                dp, tables = bf.dataset_checks(con, dataset_dir or out / DATASET_DIR, manifest, recorded)
                if tables or not dp:
                    dp += rule_checks(con, recorded)
                    cur = con.execute(tb.DELIVERY_SQL.read_text())
                    cols = [d[0] for d in cur.description]
                    eps = {int(v[0]): dict(zip(cols, v)) for v in cur.fetchall()}
                    expired = expired_tables(con)
            except Exception as exc:  # noqa: BLE001 - an unreadable dataset is a problem of the run
                dp, tables, eps, expired = [f"dataset checks failed: {type(exc).__name__}: {str(exc)[:200]}"], None, None, None
            problems += dp
            store_doc = {**bf.store_report(red.rows, manifest), "manifest_sha256": store.manifest_sha256(manifest)}
    else:
        store_doc = bf.store_report(red.rows, None)
    return problems, red, eps, expired, tables, store_doc


def _finish(out: Path, jobs: Sequence[Mapping[str, Any]], exp0146: str | Path, log: Callable[[str], None],
            dataset_dir: Path | str | None = None) -> int:
    pins = json.loads((out / RUN_FILE).read_text())
    problems, red, eps, expired, tables, store_doc = evaluate(out, jobs, exp0146, dataset_dir)
    meta = sr.world_meta(sr.load_selection(out / SELECTION_FILE))
    rd = ir._canon_json(reading_doc(pins, problems, red, meta, eps, expired, tables, store_doc))
    ir._write_atomic(out / READING_FILE, json.dumps(rd, indent=1, sort_keys=True) + "\n")
    _write_result(out, rd)
    if problems:
        log(f"[partial_delivery] invalid: {list(problems)[:3]}")
        return INVALID_EXIT
    log(f"[partial_delivery] valid: {len(red.rows)} rows, reading {rd['reading']}, D6 {rd['d6']['branch']}")
    return 0


def recompute(out_dir: str | Path, *, exp0144: str | Path, exp0146: str | Path, dataset_dir: str | Path | None = None,
              log: Callable[[str], None] = print) -> int:
    """`reading.json` rebuilt from `episode_rows.jsonl` (streamed), the reference rows and the dataset (verified against
    its manifest, every query re-run); MATCH 0, MISMATCH or invalid 2. No replay."""
    out = Path(out_dir)
    recorded = json.loads((out / READING_FILE).read_text())
    pins = json.loads((out / RUN_FILE).read_text())
    red: Reducer | None = None
    try:
        if not pins.get("dry_run"):
            bad = input_problems(exp0144, exp0146)
            if bad:
                raise ValueError("; ".join(bad))
        doc = sr.load_selection(out / SELECTION_FILE)
        f = dict(pins.get("filters") or {})
        horizons = {s: int(f["horizon"]) for s in SIZES} if f.get("horizon") else dict(HORIZONS)
        jobs = with_ids(read_jobs(doc, out / SELECTION_FILE, horizons, pins["turn_models"], pins["start_models"],
                                  cuts=list(pins.get("cuts") or []), **_jobs_kw(f)), out, str(pins["dataset"]))
        problems, red, eps, expired, tables, store_doc = evaluate(out, jobs, exp0146, dataset_dir)
        meta = sr.world_meta(doc)
    except (ValueError, OSError, KeyError) as exc:
        problems, eps, expired, tables, store_doc, meta = [f"recompute: {exc}"], None, None, None, {}, {}
    rebuilt = ir._canon_json(reading_doc(pins, problems, red, meta, eps, expired, tables, store_doc))
    if recorded.get("status") == INVALID or rebuilt.get("status") == INVALID:
        log(f"[partial_delivery] recompute: invalid (recorded {recorded.get('invalid')}, rebuilt {rebuilt.get('invalid')})")
        return INVALID_EXIT
    diff = sorted(k for k in set(rebuilt) | set(recorded) if rebuilt.get(k) != recorded.get(k))
    if diff:
        log(f"[partial_delivery] recompute: MISMATCH in {diff}")
        return INVALID_EXIT
    log(f"[partial_delivery] recompute: MATCH (D6 {rebuilt['d6']['branch']})")
    return 0


# --- the pre-registration (v38) ---


def driver_fingerprint() -> str:
    lines = [x for x in Path(__file__).read_text().splitlines() if not x.startswith("PREREG_V38_SHA256")]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def rule_fingerprint() -> str:
    """The rule's code (ADR-0069): `domain/partial_delivery.py`, `domain/order.py` (what `resolve` calls and reads),
    `eval/partial_trace.py` and `eval/events/world.py` (it writes the `partialDelivery` ruling 2c checks) whole, the
    system's completion step and part delivery, the buyer's bookkeeping, the setting's validation and constants, the
    env's application and statistics, the market view's fold, the two splitting orderers and their lookup, and the
    recording seam `play_job` uses (review fix 1)."""
    from ..domain import config as dc
    from ..domain import market_view as mv
    from ..domain import order as dor
    from ..domain import partial_delivery as pdm
    from ..domain import producing_agent as pa
    from ..domain import system as ds
    from ..env import aec_env as ae
    from ..eval import baselines as bl
    from ..eval import partial_trace as pt
    from ..eval import routing_audit as ra
    from ..eval.events import world as ew
    from . import m6_fund_confirm as fc

    code = ir._sources([ds.System.complete_cycle, ds.System._deliver_part, ds.System._check_shock_schedule,
                        pa.ProducingAgent.receive_part, pa.ProducingAgent.release_inbound,
                        pa.ProducingAgent._release_inbound, dc.validate_partial_delivery, ae.TokenomicsAECEnv.reset,
                        ae.TokenomicsAECEnv._accumulate_consumer_units, ae.TokenomicsAECEnv._orders_placed_for,
                        mv.MarketStatistics.fold, bl.ordering_even_split, bl.ordering_proportional,
                        ra.ordering_policy, fc._recording])
    consts = json.dumps({"PARTIAL_DELIVERY_RULES": list(dc.PARTIAL_DELIVERY_RULES),
                         "PARTIAL_STATS": list(ae.PARTIAL_STATS)})
    files = bf._files(Path(pdm.__file__), Path(dor.__file__), Path(pt.__file__), Path(ew.__file__))
    return hashlib.sha256(f"{files}:{code}:{consts}".encode()).hexdigest()


def code_fingerprints() -> dict[str, str]:
    from ..domain import events as dev
    from ..domain import recording as drec
    from ..eval.events import record as erec
    from ..eval.events import store
    from . import m6_event_slice as es

    src = ir._sources
    ev = Path(store.__file__).parent
    return {"driver": driver_fingerprint(), "jobs": job_fingerprint(), "rule": rule_fingerprint(),
            "v35_driver": bf.driver_fingerprint(), "mechanism": bf.mechanism_fingerprint(),
            "planner": tb.planner_fingerprint(),
            "store_segments": src([es.close_segment, es.finish_dataset, fr.seen_text]),
            "validity": src([Reducer, reduce_rows, rule_checks, input_problems, load_references, comparable, row_diff,
                             real_problems, prereg_problems, earlier_pin_problems, sizes_problems, run, evaluate,
                             recompute, comparable_sha, twin_problems, bf.dataset_checks, bf.comparable]),
            "size_rule": src([timing, cell_name, size_plan, size]),
            "readings": src([_rows, worth, against_whole, units_text, size_reading, d6_branch, build_readings,
                             fr.paired_units, fr.guard_check, fr.prize_label]),
            "reported": src([reported_tables, _expired, _num, reading_doc, result_skeleton, expired_tables,
                             tb.delivery_table, tr.loss_classes, tr.fill_rate]),
            "recording": bf._files(Path(drec.__file__), Path(dev.__file__), Path(erec.__file__), Path(store.__file__),
                                   ev / "schema.sql", ev / "views.sql"),
            "analyses": bf._files(bf.IDENTITY_SQL, bf.TABLES_SQL, tb.DELIVERY_SQL, EXPIRED_SQL)}


def registered_prereg_v38() -> dict[str, Any]:
    from . import m6_fund_confirm as fc

    return {
        "format": PREREG_FORMAT, "change": CHANGE, "task": "1.3 (frozen before any data; task 2.1 runs under it)",
        "diagnostic": DIAGNOSTIC,
        "question": "design.md D5: what partial delivery by part (ADR-0069) is worth for the hand-written producer with "
                    "the existing splitting orderers, and whether one beats the hand-written stack (MWWk, whole orders), "
                    "every job under spend_cutoff at TTL 2",
        "inputs_sha256": {"EXP-0146 artifacts/run/" + ROWS: EXP0146_ROWS_SHA256,
                          "EXP-0139 " + SELECTION_FILE: sr.SELECTION_SHA256, "EXP-0139 " + LOCK_FILE: sr.LOCK_SHA256},
        "checkpoints_sha256": {"turn_models": tr.TURN_MODELS_SHA256, "start_models": tr.START_MODELS_SHA256},
        "sample": {"producer": "k5_rf5 (entity_planner_buyahead_k5_rf5)", "orderers": list(ORDERERS),
                   "rules": list(RULES), "kept": {str(s): n for s, n in KEPT.items()}, "deciding_size": DECIDING_SIZE,
                   "reported_size": REPORTED_SIZE,
                   "replicates": {MWWK: {str(s): list(v) for s, v in REPLICATES_AT.items()},
                                  "splitting": list(SPLIT_REPLICATES)},
                   "horizons": {str(s): h for s, h in HORIZONS.items()}, "ttl": 2, "mechanism": MECHANISM,
                   "learned_neutrality": {"arm": V15, "size": LEARNED_SIZE, "worlds": LEARNED_WORLDS,
                                          "episodes": "every registered (2)", "replicate": 0, "rule": BY_PART},
                   "jobs": "EXP-0144's jobs (m6_fund_budget_first.read_jobs) under spend_cutoff at TTL 2: the same "
                           "world-episodes, replicates and draw keys under both rules; no seed drawn",
                   "splitting_check": "both even_split and proportional split every consumer order with k5_rf5 "
                                      "(task 1.3 probe: split share 1.0, about 3.8 producers per order)"},
        "unrecorded_twins": {"worlds_per_size": TWIN_WORLDS, "replicate": 0, "played_first": True,
                             "every_orderer_and_rule": True, "recording_cut": False,
                             "on_difference": "the run stops at the first difference (ruling 4, as v37), invalid"},
        "validity": ["demand and shock digests equal across orderers, rules and replicates of a world-episode",
                     "mechanism in force spend_cutoff at reset (row and unrecorded twin)",
                     "rule in force = the job's at reset (row and unrecorded twin; ruling 2c) and in every recorded "
                     "episode's stored world",
                     "every MWWk row under both rules and every learned row equals its EXP-0146 TTL-2 row (timing and "
                     "the drivers' own fields aside); MWWk's rows under the two rules equal each other",
                     "unrecorded twins equal their recorded play",
                     "the mechanism identities hold (budget_first_identities.sql)",
                     "no failed, missing, doubled or foreign row; the dataset equals its manifest"],
        "identities": list(bf.IDENTITIES),
        "reading": {"rule": READING_RULE, "floor_se": fr.FLOOR_SE, "guards": list(fr.GUARDS),
                    "death_share_rise": fr.DEATH_SHARE_RISE, "labels": dict(AGAINST_WHOLE), "d6": dict(LEADS),
                    "deciding_measure": "delivered units (parts included); orders in full reported beside them"},
        "reported": ["orders delivered in full and partly delivered and their units (pd_*)",
                     "units wasted under all-or-nothing (pd_wasted_units_*)", "expired share by bid size",
                     "lost units by reason", "held stock", "fill", "input orders by lag", "per world, by regime and "
                     "rho tercile", "budget tables", "everything at 42 producers"],
        "cautions": list(D7),
        "size_rule": {"tranche_vcpu_h": TRANCHE_VCPU_H, "stop_factor": STOP_FACTOR, "setup_s": SETUP_S,
                      "cuts": list(CUTS), "floor": "12 producers whole",
                      "rule": "each planned job at its cell's recorded seconds plus its twin's plain seconds; wall = "
                              "max(CPU-s / workers, longest job) + setup; billed = workers x wall / 3600; stop = 1.5 x "
                              "billed <= tranche - billed so far"},
        "host": {"arch": list(sr.X86), "engine": "duckdb 1.5.6"},
        "earlier_pins": {"v27": ir.PREREG_V27_SHA256, "v29": tr.PREREG_V29_SHA256, "v32": fr.st.PREREG_V32_SHA256,
                         "v33": fr.PREREG_V33_SHA256, "v34": fc.PREREG_V34_SHA256, "v37": tb.PREREG_V37_SHA256,
                         "retired": "v35 / v36 (ADR-0068; train/registry/retired.json)"},
        "code_fingerprints": code_fingerprints(),
    }


def freeze(path: Path | None = None) -> str:
    target = PREREG_V38_PATH if path is None else Path(path)
    target.write_text(json.dumps(registered_prereg_v38(), indent=1, sort_keys=True, ensure_ascii=False) + "\n")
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


MODES = ("freeze", "timing", "size", "run", "recompute")


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    args = list(sys.argv[1:] if argv is None else argv)
    pre_mode, pre_out = bf._prescan(args)
    marked = pre_mode in MODES[1:] and bool(pre_out)
    if marked:
        (Path(str(pre_out)) / f"{pre_mode}.exit").unlink(missing_ok=True)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--exp0144", help="EXP-0144's artifacts/run directory (EXP-0139's selection and lock)")
    ap.add_argument("--exp0146", help="EXP-0146's artifacts/run directory (the TTL-2 neutrality rows)")
    ap.add_argument("--turn-models", default="")
    ap.add_argument("--start-models", default="")
    ap.add_argument("--out-dir")
    ap.add_argument("--workers", type=int, default=0, help="0 = every usable vCPU (never pinned)")
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dataset")
    ap.add_argument("--upload")
    ap.add_argument("--dataset-dir")
    ap.add_argument("--sizes")
    ap.add_argument("--timing")
    ap.add_argument("--billed-vcpu-h", type=float, default=0.0)
    ap.add_argument("--size-workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worlds")
    ap.add_argument("--horizon", type=int)
    ap.add_argument("--episodes", type=int)
    ap.add_argument("--replicates")
    ap.add_argument("--orderers")
    ap.add_argument("--rules")
    ap.add_argument("--no-learned", action="store_true")
    ap.add_argument("--sizes-timed")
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
        if not a.exp0144 or (a.mode != "size" and not a.exp0146):
            fail("--exp0144 (and --exp0146 but for --mode size) are needed")
    if a.mode == "size" and not a.timing:
        fail("--mode size needs --timing")
    try:
        worlds = ir._sizes_arg(a.worlds)
    except ValueError as exc:
        fail(f"--worlds: {exc}")
    orderers = [x for x in a.orderers.split(",") if x] if a.orderers else None
    if orderers and set(orderers) - set(ORDERERS):
        fail(f"--orderers: unknown {sorted(set(orderers) - set(ORDERERS))}")
    rules = [x for x in a.rules.split(",") if x] if a.rules else None
    if rules and set(rules) - set(RULES):
        fail(f"--rules: unknown {sorted(set(rules) - set(RULES))}")
    reps = [int(x) for x in a.replicates.split(",")] if a.replicates else None
    timed = [int(x) for x in a.sizes_timed.split(",")] if a.sizes_timed else None
    code, error = ERROR_EXIT, None
    try:
        if a.mode == "freeze":
            if a.dry_run:
                raise ValueError("--mode freeze writes the registered v38; it has no dry run")
            sha = freeze()
            print(f"[partial_delivery] froze {PREREG_V38_PATH.name}: sha256 {sha} (pin it in PREREG_V38_SHA256)")
            code = 0
        elif a.mode == "timing":
            code = timing(a.out_dir, exp0144=a.exp0144, exp0146=a.exp0146, turn_models=a.turn_models,
                          start_models=a.start_models, workers=a.workers, source_commit=a.source_commit,
                          dry_run=a.dry_run, horizon=a.horizon, sizes=timed)
        elif a.mode == "size":
            code = size(a.out_dir, timing_path=a.timing, billed_vcpu_h=a.billed_vcpu_h, exp0144=a.exp0144,
                        workers=a.size_workers)
        elif a.mode == "recompute":
            code = recompute(a.out_dir, exp0144=a.exp0144, exp0146=a.exp0146, dataset_dir=a.dataset_dir)
        else:
            code = run(a.out_dir, exp0144=a.exp0144, exp0146=a.exp0146, turn_models=a.turn_models,
                       start_models=a.start_models, workers=a.workers, source_commit=a.source_commit,
                       dry_run=a.dry_run, dataset=a.dataset, upload=a.upload, sizes_path=a.sizes, worlds=worlds,
                       horizon=a.horizon, episodes=a.episodes, replicates=reps, orderers=orderers, rules=rules,
                       no_learned=True if a.no_learned else None, segment_rows=a.segment_rows)
    except ValueError as exc:
        print(f"[partial_delivery] refused: {exc}", file=sys.stderr)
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
