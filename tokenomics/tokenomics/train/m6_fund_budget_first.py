"""RETIRED (v35, ADR-0068, adopt-budget-first-fund D1.2): the planner cap this driver pins was removed;
real runs and recomputes refuse at HEAD (`train/retired.py`). EXP-0144 reproduces at its run commit 7a0874a6.

The budget-first fund diagnostic (add-budget-first-fund-diagnostic, task 1.2): EXP-0143's world-episodes at TTL 2
replayed under the two budget-first mechanisms of ADR-0066 (`spend_cutoff`, the original requirement restored, decides;
`spend_receipts` is reported beside it), against EXP-0143's recorded rows under today's rule (`cutoff`) and the spill
rule (`cutoff_spill`), with the event store recording every job (design.md D1-D8).

Sample (D2): EXP-0139's locked selection by hash (the copy in EXP-0143's run directory, same SHA-256): 48 worlds at 12
producers, 2 episodes x replicates 0 / 1, horizon 100 (deciding); 24 worlds at 42 producers, 2 episodes x replicate 0,
horizon 200 (reported). Arms `k5_rf5` (the bar, + MWWk; decides) and `f40_v15` (reported: it meets prices outside its
training range), neither rebuilt, each on its EXP-0139 job path (`m6_ttl_read.play_ttl_job` unchanged). Both mechanisms
with the same draw keys. The mechanism reaches the world through `_mechanised`, which swaps
`eval.routing_audit.job_config` for the job (as `m6_fund_rule._ruled` does for a fund rule); no pinned function is
edited. References: EXP-0143's `episode_rows.jsonl` by hash (streamed, never loaded whole; its observer cells dropped),
and 8 of its jobs (one per size, arm and reference rule) replayed here and compared with their recorded rows.

Recording (D3): every reading job plays as a recording system (`m6_fund_confirm._recording`); the parent converts the
job's tables per segment (`m6_event_slice.close_segment`, `finish_dataset`). The twins (replicate 0 of the first 8 kept
worlds per size, both arms and mechanisms, each first played unrecorded) are played first, with the reference replays;
on a twin difference or a recording failure the driver cuts recording for the whole run, replays every recorded job
unrecorded and names it in the result; checks 3 and 5 of D4 are then dropped.

Validity (D4; any miss = invalid, exit 2): (1) the reference replays equal EXP-0143's rows; (2) demand and shock digests
of every row equal its two reference rows'; (3) every twin equals its recorded play; (4) every play ran under its job's
mechanism (a reference replay under its rule, no mechanism), read at reset, and the dataset's world carries it; (5) the
mechanism identities hold on every cycle (`eval/events/analyses/budget_first_identities.sql`); (6) no failed job,
missing, doubled or foreign row, and the dataset equals its manifest. Readings (D5, the bar at 12 producers; by
EXP-0143's rules, `m6_fund_rule.paired_units` / `guard_check` / `spill_reading`): against today's rule
(`lever` / `minor` / `none` / `harmful`) and against the spill rule (`above_patch` / `matches_patch` / `below_patch`);
the mechanisms' difference; the learned stack's tables marked outside its training range. D6's tables are reported,
never deciding; D7's branch is a proposal.

DIAGNOSTIC ONLY: nothing here feeds a policy, an observation, a gate world, a registry, a roster or a champion.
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
from statistics import fmean
from typing import Any, NoReturn

from ..domain.config import FUND_MECHANISMS
from . import m6_fund_rule as fr
from . import retired as rt
from . import m6_indep_read as ir
from . import m6_slack_read as sr
from . import m6_supply_ttl as st
from . import m6_ttl_read as tr

CHANGE = "add-budget-first-fund-diagnostic"
TTL_FIELD = tr.TTL_FIELD
MECH_FIELD, KIND_FIELD, RULE_FIELD = "bf_mechanism", "bf_kind", "bf_rule"
READ_KIND, REF_KIND = "read", "reference"
TTL = 2
SPEND_CUTOFF, SPEND_RECEIPTS = FUND_MECHANISMS
MECHANISMS = (SPEND_CUTOFF, SPEND_RECEIPTS)
DECIDING_MECHANISM = SPEND_CUTOFF  # the user's choice of 2026-11-30 (restore the original mechanism)
CUTOFF, SPILL = fr.CUTOFF, fr.SPILL
REF_RULES = (CUTOFF, SPILL)
REF_PREFIX = "ref:"  # MECH_FIELD of a reference replay: "ref:cutoff" / "ref:cutoff_spill"
EXP0143_REFS, LOCAL_REFS = "exp0143", "local"  # where the references come from (local: a dry run off the horizon)
SIZES = (12, 42)
DECIDING_SIZE = 12
K5, V15 = fr.K5, fr.V15
ARMS = (K5, V15)
DECIDING_ARM = K5  # D5: a rule-based stack reads prices it was not trained on without harm (spec world-rule-read)
KEPT = dict(sr.KEPT)  # {12: 48, 42: 24}
HORIZONS = dict(fr.HORIZONS)  # 100 / 200
REPLICATES_AT = {s: tuple(v) for s, v in fr.REPLICATES_AT.items()}  # 12: (0, 1), 42: (0,)
TWIN_WORLDS, TWIN_REPLICATE = 8, 0  # D3: replicate 0 of the first 8 kept worlds per size
REF_SALT = "m6-fund-budget-first-reference-v1"  # D2: the replayed reference sample, one per (size, arm, rule)
SELECTION_FILE, LOCK_FILE, REFERENCE_FILE = sr.SELECTION_FILE, sr.LOCK_FILE, "episode_rows.jsonl"
EXP0143_ROWS_SHA256 = "406724cb10edea8d748820a56af724255696189dcac640938524ce4f42eb68b8"
TIMING_FIELDS = ("seconds", ir.FINISHED_AT)
OWN_PREFIXES = ("bf_", "es_")  # this driver's job fields and cells
REF_OWN_PREFIXES = ("st_", "ct_", "ft_", "fr_", "fd_")  # EXP-0143's observer cells and own fields
REF_KEEP = ("fr_fund",)  # EXP-0143 cells kept for the reported tables (the asks under cutoff_spill)
MECH_IN_FORCE, TWIN_MECH_IN_FORCE, RULE_IN_FORCE = ("bf_mechanism_in_force", "bf_twin_mechanism_in_force",
                                                    "bf_rule_in_force")
UNSET = fr.UNSET
X86 = sr.X86
SLIM_DROP = fr.SLIM_DROP
EVENT_SEGMENT, PLAIN_SEGMENT = "event", "plain"  # `event` keeps m6_event_slice's dataset-segment numbering
RUN_FILE, ROWS_FILE, LIVE_FILE, READING_FILE = ir.RUN_FILE, ir.ROWS_FILE, ir.LIVE_FILE, ir.READING_FILE
CUT_FILE, MANIFEST_FILE, DATASET_DIR, STATS_FILE = ("recording_cut.json", "manifest.json", "dataset",
                                                    "segment_stats.jsonl")
RUN_FORMAT, READING_FORMAT, EXIT_FORMAT = ("m6-fund-budget-first-run-v1", "m6-fund-budget-first-reading-v1",
                                           "m6-fund-budget-first-exit-v1")
INVALID, INVALID_EXIT = ir.INVALID, ir.INVALID_EXIT
ERROR_EXIT = 1
UNDEFINED, NOT_PLAYED = ir.UNDEFINED, ir.NOT_PLAYED
PREREG_V35_PATH = Path(__file__).resolve().parent / "registry" / "m6_prereg_v35.json"
PREREG_V35_SHA256: str | None = "f69557c2075b7d4df862aff2bf89e8f5eed91825f7bea86b15241dce18b54afd"  # task 1.3, frozen before any data
PREREG_FORMAT = "m6-prereg-v35"
STOP_BILLED_VCPU_H = 14.0  # sizing.md: 1.5 x the estimate, counted from job start, enforced by the watchdog
ESTIMATE_VCPU_H = 9.0
ANALYSES = Path(__file__).resolve().parent.parent / "eval" / "events" / "analyses"
IDENTITY_SQL, TABLES_SQL = ANALYSES / "budget_first_identities.sql", ANALYSES / "budget_first_tables.sql"
IDENTITIES = ("budget_rows", "budgets_not_fund", "no_budget", "over_budget", "not_whole", "asks_mismatch",
              "split_mismatch", "share_miss", "funds_miss", "cutoff_miss")
EXP0143_SHARES = {"final": 0.86, "intermediate": 0.09, "raw": 0.05}  # design.md D6: stage-1 budgets in EXP-0143
BLOCK = 10  # D6: budget shares by chain level in blocks of 10 cycles

# D5 labels (m6_fund_rule's for today's rule; this read's for the spill rule)
GAINS, LEVEL, LOSES = fr.GAINS, fr.LEVEL, fr.LOSES
LEVER, MINOR, NONE_READING, HARMFUL = fr.LEVER, fr.MINOR, fr.NONE_READING, fr.HARMFUL
ABOVE_PATCH, MATCHES_PATCH, BELOW_PATCH = "above_patch", "matches_patch", "below_patch"
PATCH_LABELS = {GAINS: ABOVE_PATCH, LEVEL: MATCHES_PATCH, LOSES: BELOW_PATCH}
FLOOR_SE, LEVER_LINE, DEATH_SHARE_RISE = fr.FLOOR_SE, fr.LEVER_LINE, fr.DEATH_SHARE_RISE
# D7
ADOPT, BELOW, STOP, NOT_NAMED, NO_BRANCH = "adoption_proposal", "below_patch", "stop", "not_named", "no_branch"

Key = tuple[str, str, str, str, str, str]  # (world, episode, replicate, arm, order_ttl, mechanism or ref:rule)
JobFn = Callable[[Mapping[str, Any]], dict[str, str]]

DIAGNOSTIC = ("Diagnostic only: EXP-0139 to EXP-0143 read these worlds before, so no mechanism is adopted, or proposed "
              "for adoption as measured, from this read; adoption needs a decision record, the gate's reference "
              "re-screened under the rule and the stacks rebuilt (design.md D7, spec world-rule-read).")
OUTSIDE_RANGE = ("f40_v15 was trained under today's fund: under a mechanism the tokens on producers' orders, and so "
                 "the prices it observes, leave its training range. Its fund turn reads System.funding_budget(pid) by "
                 "today's formula, unchanged, and its scores are inert: the mechanism spreads the budget by cost "
                 "(ruling 5). Its tables are reported and decide nothing (spec world-rule-read).")
D8 = ("A mechanical allocation says nothing of what a learned one reaches.",
      "The stacks were built under today's rule; the learned stack is outside its training range here.",
      "spend_receipts' two constants (average 0.5, floor 0.10 of the fund) are untuned; a poor result may be theirs.",
      "The worlds were read before (EXP-0139 to EXP-0143): every reading is diagnostic.")
READING_RULE = (
    "design.md D5, the bar (k5_rf5) at 12 producers decides; spend_cutoff decides, spend_receipts is reported; by "
    "EXP-0143's rules (m6_fund_rule.paired_units / guard_check / spill_reading, unchanged). Per world the mean over "
    "its episodes x replicates of the paired difference in delivered units (same episode, replicate and draw keys), the "
    "mean over worlds, floor 3 standard errors over worlds; fewer than 2 worlds: undefined. Guards from each row's "
    "flags (order_es_validate.row_flags), paired per world: run-down and starvation share worse when the mean "
    "difference is above its 3 SE floor; deaths when that fires or the death share rises by more than 0.01. (1) "
    "Against today's rule (mechanism - EXP-0143's cutoff rows): lever if it gains, its relative prize (over cutoff's mean) >= "
    "0.05 and no guard is worse than under cutoff; minor if it gains otherwise (the failing condition named); none if "
    "level; harmful if it loses. (2) Against the spill rule (mechanism - EXP-0143's cutoff_spill rows): above_patch if "
    "it gains, matches_patch if level, below_patch if it loses; the guards against cutoff_spill are named when worse. "
    "(3) spend_receipts - spend_cutoff, paired, with its floor (reported). The learned stack gets the same tables, "
    "marked outside its training range, and decides nothing; 42 producers are reported.")
D7_RULE = (
    "design.md D7 on the bar's spend_cutoff at 12 producers, by precedence (director's rulings 1 and 2 before the "
    "v35 freeze): (1) harmful against today's rule, or a guard worse than under today's rule (cutoff, the guards D5.1 "
    "uses for lever) -> stop (the side effect is diagnosed from the events first); a guard worse than under "
    "cutoff_spill is named and carried into whichever branch applies, it never stops; (2) below_patch, a lever below "
    "the patch included -> the restored mechanism loses units the spill rule keeps (the share signal is the suspect "
    "when spend_receipts is not below_patch); the user decides between a learned allocation and the spill rule; (3) "
    "lever and matches_patch or above_patch -> the director writes the adoption record for the user and revises "
    "add-fund-rule-confirmation; (4) minor or none, not below the patch -> not_named (the director reads the tables "
    "and brings it to the user); (5) an undefined or unplayed label -> no branch.")
D7_TEXT = {
    STOP: "stop: the side effect is diagnosed from the events first",
    BELOW: "the restored mechanism loses units the spill rule keeps; the events say which orders lost their place; "
           "the user decides between betting on a learned allocation and adopting the spill rule",
    ADOPT: "the director writes the adoption record for the user (the restored mechanism as the rule of new world "
           "sets) and revises add-fund-rule-confirmation to confirm it on the never-played fresh worlds; the full "
           "redesign (budget observed, allocation as an agent's decision, stacks rebuilt, gate re-screened) goes to "
           "the user",
    NOT_NAMED: "no branch D7 names (minor or none against today's rule, not below the spill rule): to the director",
    NO_BRANCH: "undefined or not played: no branch",
}
REPORTED = (
    "Reported, never deciding (design.md D6): from the event store per arm, size and mechanism, budget shares by chain "
    "level in blocks of 10 cycles (against EXP-0143's stage-1 86 / 9 / 5), tokens received and mean accepted price by "
    "level, tokens asked and granted by level and order kind beside the asks under cutoff_spill (EXP-0143's fr_fund), "
    "budget left unspent for want of orders, producers at the floor and for how long, at each supplier the displaced "
    "bids by order kind and buyer level, restoration bids lost to a dearer bid; from the rows: run-down, starvation, "
    "deaths, held stock, investment rejection, lost units by the routing tracer's reasons, prizes by regime and rho "
    "tercile, per world, everything at 42 producers.")
CHECKS = ("D4.1 reference replays equal EXP-0143's rows", "D4.2 digests equal the reference rows'",
          "D4.3 twins equal their recorded play", "D4.4 mechanism / rule in force", "D4.5 mechanism identities",
          "D4.6 rows, failures, dataset = manifest")
DROPPED_WITHOUT_EVENTS = ("D4.3 twins equal their recorded play", "D4.5 mechanism identities")


# --- inputs ---


def input_problems(exp0143: str | Path) -> list[str]:
    """EXP-0143's run directory: the selection and lock (EXP-0139's, by their registered SHA-256s) and the rows."""
    d = Path(exp0143)
    p = [f"{name}: SHA-256 {sr._sha(d / name)} differs from the registered {want[:12]}…"
         for name, want in ((SELECTION_FILE, sr.SELECTION_SHA256), (LOCK_FILE, sr.LOCK_SHA256),
                            (REFERENCE_FILE, EXP0143_ROWS_SHA256)) if sr._sha(d / name) != want]
    if not p and json.loads((d / LOCK_FILE).read_text()).get("selection_sha256") != sr.SELECTION_SHA256:
        p.append("the lock does not name the registered selection")
    return p


def ref_slim(r: Mapping[str, Any]) -> dict[str, Any]:
    """An EXP-0143 row without its observer cells (the bulk), keeping `fr_fund` for the reported tables."""
    return {k: v for k, v in r.items() if k in REF_KEEP or not k.startswith(REF_OWN_PREFIXES) or k == "fd_rule"}


def load_references(path: str | Path, keys: set[tuple[str, ...]] | None = None, sha256: str | None = EXP0143_ROWS_SHA256
                    ) -> dict[tuple[str, ...], dict[str, Any]]:
    """EXP-0143's rows under cutoff and cutoff_spill by `m6_fund_rule.key` (world, episode, replicate, arm, TTL, rule),
    streamed one line at a time, slimmed; only `keys` when given. The file by hash."""
    p = Path(path)
    if sha256 is not None and sr._sha(p) != sha256:
        raise ValueError(f"{p}: SHA-256 differs from the registered {sha256[:12]}…")
    out: dict[tuple[str, ...], dict[str, Any]] = {}
    with p.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if str(r.get("fd_rule")) not in REF_RULES:
                continue
            k = fr.key(r)
            if keys is None or k in keys:
                out[k] = ref_slim(r)
    return out


def key(r: Mapping[str, Any]) -> Key:
    return (*tr.key(r), str(r.get(MECH_FIELD)))


def ref_key(r: Mapping[str, Any], rule: str) -> tuple[str, ...]:
    """The EXP-0143 row of a job's world-episode, arm and TTL under `rule`."""
    return (*tr.key(r), rule)


# --- the jobs (D2, D3) ---


def _order(j: Mapping[str, Any], i: int) -> tuple[bool, int, bool, int]:
    """Twins and reference replays first (D3), then longest first: 42 before 12, the learned arm before the bar."""
    return (not (j.get("bf_twin") or j[KIND_FIELD] == REF_KIND), -int(j["size"]), j["arm"] == K5, i)


def read_jobs(doc: Mapping[str, Any], selection_path: str | Path, horizons: Mapping[int, int], turn_models: str,
              start_models: str, *, record: bool = True, worlds: Mapping[int, int] | None = None,
              episodes: int | None = None, replicates: Sequence[int] | None = None, arms: Sequence[str] | None = None,
              mechanisms: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Every reading job: EXP-0139's jobs and draw keys at TTL 2 (`m6_indep_read.learned_jobs`), once per mechanism.
    `record` False = the recording cut (no twin). Dry-run filters: `worlds` (per size, the first n kept; its keys =
    the sizes played), `episodes`, `replicates`, `arms`, `mechanisms`."""
    sel = tr.load_selection(selection_path, sr.SELECTION_SHA256)
    stage = str(sel["inputs"]["stage"])
    counts = dict(KEPT) if worlds is None else {int(s): int(n) for s, n in worlds.items()}
    out = []
    for s in SIZES:
        if s not in counts:
            continue
        for index, entry in enumerate(ir.kept_entries(doc, s)[:counts[s]]):
            eps = list(entry["episode_seeds"])[:episodes] if episodes is not None else list(entry["episode_seeds"])
            for j in ir.learned_jobs(entry, list(ARMS), horizons[s], turn_models, start_models, stage):
                rep = int(j["replicate"])
                if int(j["episode"]) not in eps or rep not in REPLICATES_AT[s]:
                    continue
                if (replicates is not None and rep not in replicates) or (arms is not None and j["arm"] not in arms):
                    continue
                for m in MECHANISMS:
                    if mechanisms is not None and m not in mechanisms:
                        continue
                    out.append({**j, TTL_FIELD: TTL, MECH_FIELD: m, KIND_FIELD: READ_KIND,
                                "bf_twin": bool(record and index < TWIN_WORLDS and rep == TWIN_REPLICATE),
                                "bf_record": bool(record)})
    return out


def reference_jobs(read: Sequence[Mapping[str, Any]], local: bool = False) -> list[dict[str, Any]]:
    """D2's replay sample: per size, arm and reference rule the first reading world-episode in sha256(salt | rule |
    key) order (8 jobs at full size), played unrecorded under the rule. `local` (a dry run off the registered horizon,
    where EXP-0143 has no rows): every reading world-episode and arm under both rules, the references themselves."""
    base = {tr.key(j): j for j in read}
    out = []
    for s in SIZES:
        for a in ARMS:
            cand = sorted((k for k, j in base.items() if int(j["size"]) == s and j["arm"] == a))
            for rule in REF_RULES:
                if not cand:
                    continue
                picks = cand if local else [
                    min(cand, key=lambda k: hashlib.sha256("|".join([REF_SALT, rule, *k]).encode()).hexdigest())]
                for k0 in picks:
                    j = {x: v for x, v in base[k0].items() if not x.startswith(OWN_PREFIXES)}
                    out.append({**j, MECH_FIELD: REF_PREFIX + rule, KIND_FIELD: REF_KIND, RULE_FIELD: rule,
                                "bf_twin": False, "bf_record": False})
    return out


def with_ids(jobs: list[dict[str, Any]], out: Path, dataset: str) -> list[dict[str, Any]]:
    """Longest first (twins and references first); each recorded job's episode id (a 64-bit hash of the dataset name
    and the job key), work directory and dataset name."""
    from ..eval.events.record import episode_id

    jobs = [j for _, j in sorted(((_order(j, i), j) for i, j in enumerate(jobs)), key=lambda x: x[0])]
    for i, j in enumerate(jobs):
        if j["bf_record"]:
            j["es_episode_id"] = episode_id(dataset, json.dumps(list(key(j))))
            j["es_dataset"] = dataset
            j["es_work"] = str(out / "work" / f"e{i:06d}")
    return jobs


# --- one job: the mechanism, the record, the twin ---


@contextlib.contextmanager
def _mechanised(mechanism: str) -> Iterator[None]:
    """The job's world under `mechanism`: `eval.routing_audit.job_config` (a module attribute both job paths import at
    call time) swapped for a wrapper returning `replace(cfg, fund_mechanism=mechanism)`, validated; restored after.
    Workers run one job at a time."""
    from dataclasses import replace

    from ..domain.config import validate_fund_mechanism
    from ..eval import routing_audit as ra

    if mechanism not in MECHANISMS:
        raise ValueError(f"unknown fund mechanism {mechanism!r}")
    original = ra.job_config

    def job_config(job: Any) -> object:
        cfg = replace(original(job), fund_mechanism=mechanism)  # type: ignore[type-var]
        cfg.validate()
        validate_fund_mechanism(cfg)
        return cfg

    ra.job_config = job_config
    try:
        yield
    finally:
        ra.job_config = original


def mechanism_in_force(system: Any) -> str:
    v = getattr(system, "fund_mechanism", None)
    return UNSET if v is None else str(v)


@contextlib.contextmanager
def _mechanism_read(seen: list[str]) -> Iterator[None]:
    """D4.4: every env either path builds records, right after each reset, the mechanism its fresh system carries."""
    from . import m6_imitation as im
    from . import m6_onpolicy as op

    turn_env, episode_env = op.turn_env, im._episode_env

    def wrap(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def build(job: Any) -> Any:
            env = fn(job)
            original_reset = env.reset

            def reset(*args: Any, **kwargs: Any) -> Any:
                out = original_reset(*args, **kwargs)
                seen.append(mechanism_in_force(env.system))
                return out

            env.reset = reset
            return env

        return build

    op.turn_env, im._episode_env = wrap(turn_env), wrap(episode_env)
    try:
        yield
    finally:
        op.turn_env, im._episode_env = turn_env, episode_env


def _own(k: str) -> bool:
    return k.startswith(OWN_PREFIXES)


def comparable(row: Mapping[str, Any]) -> dict[str, Any]:
    """The stage is stamped by the worker pool on a stored row, never on a twin (as m6_fund_confirm)."""
    return {k: v for k, v in row.items()
            if k not in TIMING_FIELDS and k != ir.STAGE_FIELD and not _own(k) and not k.startswith(REF_OWN_PREFIXES)}


def row_diff(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """The fields two rows differ in: timing, this read's and EXP-0143's own fields aside (D4.1, D4.3)."""
    x, y = comparable(a), comparable(b)
    return sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))


def comparable_sha(row: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(comparable(row), sort_keys=True).encode()).hexdigest()


JOB_EXTRA = (MECH_FIELD, KIND_FIELD, RULE_FIELD, "bf_twin", "bf_record", "es_episode_id", "es_dataset", "es_work")


def _base(job: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in job.items() if k not in JOB_EXTRA}


def _stamp(job: Mapping[str, Any]) -> dict[str, str]:
    return {MECH_FIELD: str(job[MECH_FIELD]), KIND_FIELD: str(job[KIND_FIELD]),
            "bf_record": str(bool(job["bf_record"])).lower(), "bf_twin": str(bool(job["bf_twin"])).lower(),
            **({RULE_FIELD: str(job[RULE_FIELD])} if RULE_FIELD in job else {}),
            **({"es_episode_id": str(job["es_episode_id"]), "es_work": str(job["es_work"])}
               if job.get("bf_record") else {})}


def play_reference_job(job: Mapping[str, Any]) -> dict[str, str]:
    """D2: an EXP-0143 job replayed unrecorded under its rule (`m6_fund_rule._ruled`), no observer; the rule and the
    mechanism its system ran under, read at reset."""
    rule = str(job[RULE_FIELD])
    seen_rule: list[str] = []
    seen_mech: list[str] = []
    t0 = time.perf_counter()
    with fr._ruled(rule), fr._rule_read(seen_rule), _mechanism_read(seen_mech):
        row = tr._stamped(tr.play_ttl_job, _base(job))
    return {**row, **_stamp(job), RULE_IN_FORCE: fr.seen_text(seen_rule), MECH_IN_FORCE: fr.seen_text(seen_mech),
            "bf_play_seconds": repr(time.perf_counter() - t0)}


def play_budget_job(job: Mapping[str, Any]) -> dict[str, str]:
    """One job. A reference job goes to `play_reference_job`. A reading job plays under its mechanism: a twin job first
    unrecorded (its row is the neutrality reference, D4.3), then recorded (`bf_record`), the episode's tables written to
    its work directory. Every row, failure rows too, carries `order_ttl`, the mechanism and the mechanism in force."""
    from ..eval.contract import job_failure
    from . import m6_fund_confirm as fc

    if job[KIND_FIELD] == REF_KIND:
        return play_reference_job(job)
    base, m, stamp = _base(job), str(job[MECH_FIELD]), _stamp(job)
    twin: dict[str, str] | None = None
    twin_s = 0.0
    twin_seen: list[str] = []
    seen: list[str] = []
    envs: list[Any] = []
    with _mechanised(m):
        if job["bf_twin"]:
            t0 = time.perf_counter()
            with _mechanism_read(twin_seen):
                twin = tr._stamped(tr.play_ttl_job, base)
            twin_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        with (fc._recording(envs) if job["bf_record"] else contextlib.nullcontext()), _mechanism_read(seen):
            row = tr._stamped(tr.play_ttl_job, base)
        played = time.perf_counter() - t0
    out = {**row, **stamp, MECH_IN_FORCE: fr.seen_text(seen), "es_seconds": repr(played)}
    if twin is not None:
        bad = ir.is_failure(twin)
        out.update({"es_plain_seconds": repr(twin_s), TWIN_MECH_IN_FORCE: fr.seen_text(twin_seen),
                    "bf_twin_sha256": "" if bad else comparable_sha(twin),
                    "bf_twin_diff": json.dumps(["(the unrecorded play failed)"] if bad
                                               else ["(the recorded play failed)"] if ir.is_failure(row)
                                               else row_diff(row, twin))})
        if ir.is_failure(row) and not bad and job["bf_record"]:
            out["bf_recording_failed"] = "true"
    if ir.is_failure(row) or not job["bf_record"]:
        return out
    try:
        from ..eval.events import record, store

        if len(envs) != 1:
            raise RuntimeError(f"{len(envs)} envs built, not 1")
        env = envs[0]
        tables = record.episode_tables(
            env.config, record.Played(env.episode_stats, env, played), arm=str(job["arm"]), world=str(job["world"]),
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
                           or k == TWIN_MECH_IN_FORCE}}
    out.update({"es_events": str(sum(len(c) for c in env.event_log)),
                "es_rows": json.dumps({t: len(r) for t, r in tables.items()}, sort_keys=True)})
    return out


# --- the recording cut (D3) ---


def twin_problems(r: Mapping[str, Any]) -> list[str]:
    """A twin job's own D3 problems: its twin differs from (or its hash from) the recorded row, or recording failed
    where the plain play ran."""
    if r.get("bf_recording_failed") == "true":
        return [f"{key(r)}: recording failed where the unrecorded play ran"]
    if r.get("bf_twin") != "true":
        return []
    d = list(json.loads(r.get("bf_twin_diff") or '["(no twin)"]'))
    if not d and not ir.is_failure(r) and r.get("bf_twin_sha256") != comparable_sha(r):
        d = ["(the twin's hash differs from the stored row)"]
    return [f"{key(r)}: differs from its twin in {d[:5]}"] if d else []


def cut_reason(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """D3: the recording problems of the twin phase (empty = recording stays on)."""
    return [p for r in rows if r.get(KIND_FIELD) == READ_KIND for p in twin_problems(r)]


# --- validity (D4), streamed one row at a time ---


def iter_rows(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open() as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def slim(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k not in SLIM_DROP}


class Reducer:
    """D4.1-D4.4 and D4.6 (rows) over a run's rows, one row at a time; keeps each reading row's slim copy."""

    def __init__(self, jobs: Sequence[Mapping[str, Any]], references: Mapping[tuple[str, ...], Mapping[str, Any]],
                 events: bool, local: bool = False) -> None:
        self.jobs = {key(j): j for j in jobs}
        self.references = references
        self.events = events
        self.local = local  # the references are this run's own replays (a dry run off the registered horizon)
        self.seen: set[Key] = set()
        self.dups: list[Key] = []
        self.foreign: list[Key] = []
        self.failures: list[str] = []
        self.horizon: list[Key] = []
        self.lacking: set[str] = set()
        self.ref_diff: dict[Key, list[str]] = {}
        self.digest: list[str] = []
        self.twins: list[str] = []
        self.in_force: list[str] = []
        self.rows: list[dict[str, Any]] = []
        self.ref_rows: list[dict[str, Any]] = []

    def add(self, r: Mapping[str, Any]) -> None:
        k = key(r)
        if k in self.seen:
            self.dups.append(k)
            return
        self.seen.add(k)
        job = self.jobs.get(k)
        if job is None:
            self.foreign.append(k)
            return
        if ir.is_failure(r):
            self.failures.append(f"{k}: {r.get('check')} ({r.get('error_type')}) {str(r.get('message', ''))[:160]}")
            return
        if str(r.get("horizon")) != str(job["horizon"]):
            self.horizon.append(k)
        need = (*tr.ROW_FIELDS, *(tr.LEARNED_ROW_FIELDS if r.get("arm") == V15 else ()))
        self.lacking.update(f for f in need if r.get(f) in (None, ""))
        if job[KIND_FIELD] == REF_KIND:
            self._reference(k, r, job)
            self.ref_rows.append(slim(r))
            return
        want = str(job[MECH_FIELD])
        if r.get(MECH_IN_FORCE) != want:
            self.in_force.append(f"{k}: ran under {r.get(MECH_IN_FORCE)!r}, its job {want!r}")
        if job["bf_twin"] and r.get(TWIN_MECH_IN_FORCE) != want:
            self.in_force.append(f"{k}: its twin ran under {r.get(TWIN_MECH_IN_FORCE)!r}, the job {want!r}")
        for rule in REF_RULES:
            ref = self.references.get(ref_key(r, rule))
            if ref is None:
                self.digest.append(f"{k}: no EXP-0143 {rule} row")
            elif (ref.get("demand_digest"), ref.get("shock_digest")) != (r.get("demand_digest"), r.get("shock_digest")):
                self.digest.append(f"{k}: digests differ from EXP-0143's {rule} row")
        if self.events and job["bf_twin"]:
            self.twins += twin_problems(r)
        self.rows.append(slim(r))

    def _reference(self, k: Key, r: Mapping[str, Any], job: Mapping[str, Any]) -> None:
        rule = str(job[RULE_FIELD])
        if r.get(RULE_IN_FORCE) != fr.expected_in_force(rule) or r.get(MECH_IN_FORCE) != UNSET:
            self.in_force.append(f"{k}: the reference replay ran under rule {r.get(RULE_IN_FORCE)!r} / mechanism "
                                 f"{r.get(MECH_IN_FORCE)!r}, its job {fr.expected_in_force(rule)!r} / unset")
        if self.local:
            return  # the replay is the reference (no EXP-0143 row at this horizon)
        ref = self.references.get(ref_key(r, rule))
        d = [f"(no EXP-0143 {rule} row)"] if ref is None else row_diff(r, ref)
        if d:
            self.ref_diff[k] = d

    def problems(self) -> list[str]:
        p: list[str] = []
        for name, items in (("failed jobs", self.failures), ("duplicate rows", self.dups),
                            ("rows that are not jobs of this read", self.foreign),
                            ("rows of another horizon", self.horizon),
                            ("rows whose digests differ from their reference rows (D4.2)", self.digest),
                            ("twins that differ from their recorded play (D4.3)", self.twins),
                            ("plays under another mechanism or rule than their job (D4.4)", self.in_force)):
            if items:
                p.append(f"{len(items)} {name}, e.g. {list(items)[:2]}")
        missing = sorted(set(self.jobs) - self.seen)
        if missing:
            p.append(f"{len(missing)} jobs have no row, e.g. {missing[:2]}")
        if self.lacking:
            p.append(f"rows lack registered fields {sorted(self.lacking)[:5]}")
        if self.ref_diff:
            k0 = sorted(self.ref_diff)[0]
            p.append(f"{len(self.ref_diff)} reference replays differ from EXP-0143's rows (D4.1), e.g. {k0} in "
                     f"{self.ref_diff[k0][:5]}")
        return p


def reduce_rows(rows: Iterator[Mapping[str, Any]] | Sequence[Mapping[str, Any]], jobs: Sequence[Mapping[str, Any]],
                references: Mapping[tuple[str, ...], Mapping[str, Any]], events: bool, local: bool = False
                ) -> Reducer:
    red = Reducer(jobs, references, events, local)
    for r in rows:
        red.add(r)
    return red


def identity_misses(row: Mapping[str, Any]) -> list[str]:
    """D4.5 on one episode's counts (`budget_first_identities.sql`): every count 0."""
    return [f"{n} {row[n]}" for n in IDENTITIES if int(row[n] or 0) != 0]


def dataset_checks(con: Any, dataset: str | Path, manifest: Mapping[str, Any],
                   recorded: Mapping[int, Mapping[str, Any]]) -> tuple[list[str], dict[int, list[dict[str, Any]]]]:
    """D4.6 (files = the manifest; one episode per recorded job, none foreign), D4.4 (the world's mechanism = the
    job's) and D4.5 (the identities, by query); returns (problems, {episode id: the D6 table rows})."""
    from ..eval.events import store

    bad = store.verify(con, dataset, manifest)
    if bad:
        return [f"manifest: {b}" for b in bad[:5]] + ["mechanism identities not checked: the dataset does not match "
                                                       "its manifest"], {}
    store.attach_views(con, dataset)
    p: list[str] = []
    cur = con.execute(IDENTITY_SQL.read_text())
    cols = [d[0] for d in cur.description]
    eps: dict[int, dict[str, Any]] = {int(v[0]): dict(zip(cols, v)) for v in cur.fetchall()}
    missing, foreign = sorted(set(recorded) - set(eps)), sorted(set(eps) - set(recorded))
    if missing:
        p.append(f"{len(missing)} recorded jobs have no episode in the dataset, e.g. {missing[:2]}")
    if foreign:
        p.append(f"{len(foreign)} episodes of the dataset are no job of this read, e.g. {foreign[:2]}")
    wrong = [e for e, j in recorded.items() if e in eps and eps[e]["mechanism"] != str(j[MECH_FIELD])]
    if wrong:
        p.append(f"{len(wrong)} episodes' worlds carry another mechanism than their job (D4.4), e.g. {wrong[:2]}")
    miss = [f"{recorded.get(e, {}).get('world', e)} ({r['mechanism']}): {identity_misses(r)[:3]}"
            for e, r in sorted(eps.items()) if identity_misses(r)]
    if miss:
        p.append(f"{len(miss)} episodes miss a mechanism identity (D4.5), e.g. {miss[:2]}")
    if any(int(r["fund_cycles"] or 0) == 0 for r in eps.values()):
        p.append("an episode has no fund cycle recorded")
    cur = con.execute(TABLES_SQL.read_text())
    cols = [d[0] for d in cur.description]
    tables: dict[int, list[dict[str, Any]]] = {}
    for vals in cur.fetchall():
        r = dict(zip(cols, vals))
        tables.setdefault(int(r["episode_id"]), []).append(
            {"metric": str(r["metric"]), "role": str(r["role"]), "part": str(r["part"]), "value": float(r["value"])})
    return p, tables


# --- the readings (D5) ---


def _cell(rows: Sequence[Mapping[str, Any]], size_of: Mapping[str, int], size: int, arm: str, field: str,
          value: str) -> list[Mapping[str, Any]]:
    return [r for r in rows if size_of.get(str(r["world"])) == size and r.get("arm") == arm
            and str(r.get(field)) == value]


def _prize(p: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in p.items() if k != "diffs"}


def patch_reading(prize: Mapping[str, Any]) -> str:
    """D5.2: the mechanism against the spill rule."""
    return PATCH_LABELS.get(str(prize["reading"]), UNDEFINED)


def mechanism_reading(rows: Sequence[Mapping[str, Any]], cutoff: Sequence[Mapping[str, Any]],
                      spill: Sequence[Mapping[str, Any]], arm: str) -> dict[str, Any]:
    """D5.1 and D5.2 for one mechanism's rows of one arm and size."""
    if not rows:
        return {"status": NOT_PLAYED}
    out: dict[str, Any] = {"status": "read"}
    if cutoff:
        p = fr.paired_units(cutoff, rows)
        g = fr.guard_check(rows, cutoff, arm)
        out["against_today"] = {"prize": _prize(p), "guards": g, **fr.spill_reading(p, g)}
    else:
        out["against_today"] = {"reading": NOT_PLAYED}
    if spill:
        p = fr.paired_units(spill, rows)
        g = fr.guard_check(rows, spill, arm)
        out["against_patch"] = {"prize": _prize(p), "guards": g, "reading": patch_reading(p),
                                "guards_worse_named": list(g["worse"])}
    else:
        out["against_patch"] = {"reading": NOT_PLAYED}
    return out


def arm_reading(rows: Sequence[Mapping[str, Any]], refs: Sequence[Mapping[str, Any]], size_of: Mapping[str, int],
                size: int, arm: str) -> dict[str, Any]:
    """D5 for one arm at one size: both mechanisms against both references and the mechanisms' difference."""
    by = {m: _cell(rows, size_of, size, arm, MECH_FIELD, m) for m in MECHANISMS}
    ref = {rule: _cell(refs, size_of, size, arm, "fd_rule", rule) for rule in REF_RULES}
    if not any(by.values()):
        return {"status": NOT_PLAYED}
    out: dict[str, Any] = {
        "status": "read", "diagnostic": True,
        "decides": arm == DECIDING_ARM and size == DECIDING_SIZE,
        "outside_training_range": arm == V15, **({"outside_training_range_note": OUTSIDE_RANGE} if arm == V15 else {}),
        "mechanisms": {m: {**mechanism_reading(by[m], ref[CUTOFF], ref[SPILL], arm),
                           "decides": m == DECIDING_MECHANISM and arm == DECIDING_ARM and size == DECIDING_SIZE}
                       for m in MECHANISMS}}
    if by[SPEND_CUTOFF] and by[SPEND_RECEIPTS]:
        out["mechanism_difference"] = {**_prize(fr.paired_units(by[SPEND_CUTOFF], by[SPEND_RECEIPTS])),
                                       "difference": f"{SPEND_RECEIPTS} - {SPEND_CUTOFF}", "deciding": False}
    else:
        out["mechanism_difference"] = {"reading": NOT_PLAYED}
    return out


def d7_branch(r: Mapping[str, Any]) -> dict[str, Any]:
    """D7 on one arm's readings (the bar at 12 decides), total by precedence (`D7_RULE`)."""
    if r.get("status") != "read":
        return {"branch": NO_BRANCH, "text": D7_TEXT[NO_BRANCH], "why": "not read"}
    mc = r["mechanisms"][SPEND_CUTOFF]
    if mc.get("status") != "read":
        return {"branch": NO_BRANCH, "text": D7_TEXT[NO_BRANCH], "why": "spend_cutoff not played"}
    today, patch = mc["against_today"]["reading"], mc["against_patch"]["reading"]
    worse = sorted(mc["against_today"].get("guards", {}).get("worse", []))  # ruling 1: only these stop
    named = sorted(mc["against_patch"].get("guards", {}).get("worse", []))  # named, carried, never stop
    receipts = r["mechanisms"][SPEND_RECEIPTS]
    rec_patch = receipts.get("against_patch", {}).get("reading") if receipts.get("status") == "read" else NOT_PLAYED
    if {today, patch} & {UNDEFINED, NOT_PLAYED}:
        b = NO_BRANCH
    elif today == HARMFUL or worse:
        b = STOP
    elif patch == BELOW_PATCH:
        b = BELOW
    elif today == LEVER and patch in (MATCHES_PATCH, ABOVE_PATCH):
        b = ADOPT
    else:
        b = NOT_NAMED
    out = {"branch": b, "text": D7_TEXT[b], "against_today": today, "against_patch": patch, "guards_worse": worse,
           "guards_worse_than_spill_named": named,
           "spend_receipts_against_patch": rec_patch, "proposal_only": True}
    if b == BELOW:
        out["share_signal_suspect"] = rec_patch in (MATCHES_PATCH, ABOVE_PATCH)
    return out


def build_readings(rows: Sequence[Mapping[str, Any]], refs: Sequence[Mapping[str, Any]],
                   size_of: Mapping[str, int]) -> dict[str, Any]:
    readings = {str(s): {a: arm_reading(rows, refs, size_of, s, a) for a in ARMS} for s in SIZES}
    deciding = readings[str(DECIDING_SIZE)][DECIDING_ARM]
    leads = {**d7_branch(deciding), "rule": D7_RULE,
             "learned_stack_reported": {k: v for k, v in d7_branch(readings[str(DECIDING_SIZE)][V15]).items()
                                        if k in ("branch", "against_today", "against_patch")},
             "learned_stack_note": OUTSIDE_RANGE}
    mc = deciding.get("mechanisms", {}).get(SPEND_CUTOFF, {}) if deciding.get("status") == "read" else {}
    summary = {"against_today": mc.get("against_today", {}).get("reading", NOT_PLAYED),
               "against_patch": mc.get("against_patch", {}).get("reading", NOT_PLAYED)}
    return {"reading": summary, "readings": readings, "leads_to": leads}


# --- reported tables (D6; never deciding) ---


def event_tables(tables: Mapping[int, Sequence[Mapping[str, Any]]], eids: Sequence[int]) -> dict[str, Any]:
    """D6's event-store tables over a cell's episodes: totals per metric, role and part (`*_longest`: the maximum),
    budget shares by level per block, mean accepted price, per-episode means."""
    acc: dict[tuple[str, str, str], float] = {}
    n = 0
    for e in eids:
        if e not in tables:
            continue
        n += 1
        for t in tables[e]:
            k = (t["metric"], t["role"], t["part"])
            longest = t["metric"].endswith("_longest")
            acc[k] = max(acc.get(k, 0.0), t["value"]) if longest else acc.get(k, 0.0) + t["value"]
    if not n:
        return {"episodes": 0}

    def by_role(metric: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for (m, r, _), v in acc.items():
            if m == metric:
                out[r] = out.get(r, 0.0) + v
        return out

    budget = by_role("budget")
    total = sum(budget.values())
    blocks: dict[str, dict[str, float]] = {}
    for (m, r, part), v in acc.items():
        if m == "budget":
            blocks.setdefault(part, {})[r] = v
    shares_by_block = {b: {r: v / sum(rv.values()) for r, v in sorted(rv.items())} if sum(rv.values()) else {}
                       for b, rv in sorted(blocks.items(), key=lambda x: int(x[0][1:]))}
    price: dict[str, dict[str, float | None]] = {}
    for (m, r, part), v in acc.items():
        if m == "accepted_bids":
            s = acc.get(("accepted_price", r, part), 0.0)
            price.setdefault(r, {})[part] = (s / v) if v else None
    per_ep = {m: {r: v / n for r, v in by_role(m).items()}
              for m in ("budget", "budget_unspent", "asked", "granted", "received", "restoration_displaced",
                        "floor_cycles", "floor_producers")}
    pc, over = by_role("producer_cycles"), by_role("over_budget_cycles")
    excess = by_role("over_budget_excess")
    asks_over_budget = {  # ruling 6: producer-cycles whose asks at cost exceed the budget, and by how much
        "share": {r: (over.get(r, 0.0) / v) if v else None for r, v in sorted(pc.items())},
        "share_all": (sum(over.values()) / sum(pc.values())) if sum(pc.values()) else None,
        "producer_cycles_over": sum(over.values()),
        "mean_excess_tokens": (sum(excess.values()) / sum(over.values())) if sum(over.values()) else None,
        "excess_tokens_per_episode": sum(excess.values()) / n}
    floor_share = {r: (by_role("floor_cycles").get(r, 0.0) / v) if v else None for r, v in sorted(pc.items())}
    counts = {"untargeted_asks": sum(by_role("untargeted_asks").values()),  # ruling 3: expected 0
              "all_priced_at_zero_cycles": acc.get(("all_priced_at_zero", "ALL", ""), 0.0)}  # ruling 4: expected 0
    kinds: dict[str, dict[str, dict[str, float]]] = {}
    for (m, r, part), v in acc.items():
        if m in ("asked", "granted", "accepted_bids", "displaced_bids"):
            kinds.setdefault(m, {}).setdefault(r, {})[part] = v / n
    return {"episodes": n, "budget_share": {r: v / total for r, v in sorted(budget.items())} if total else {},
            "budget_share_by_block": shares_by_block, "exp0143_stage1_share": dict(EXP0143_SHARES),
            "per_episode": per_ep, "by_kind_per_episode": kinds, "mean_accepted_price": price,
            "floor_longest": by_role("floor_longest"), "floor_share": floor_share, "asks_over_budget": asks_over_budget, "counts": counts}


def spill_asks(refs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The asks under cutoff_spill per episode and role (EXP-0143's `fr_fund.by_role`), beside the mechanism's."""
    acc: dict[str, dict[str, float]] = {}
    n = 0
    for r in refs:
        try:
            by = json.loads(r.get("fr_fund") or "{}").get("by_role") or {}
        except (TypeError, ValueError):
            continue
        n += 1
        for role, v in by.items():
            for f in ("asked", "granted", "input_asked", "investment_asked"):
                acc.setdefault(role, {})[f] = acc.get(role, {}).get(f, 0.0) + float(v.get(f) or 0.0)
    return {"episodes": n, "per_episode": {role: {f: v / n for f, v in fs.items()} for role, fs in sorted(acc.items())}
            if n else {}}


def reported_tables(rows: Sequence[Mapping[str, Any]], refs: Sequence[Mapping[str, Any]],
                    meta: Mapping[str, Mapping[str, Any]], tables: Mapping[int, Sequence[Mapping[str, Any]]] | None,
                    events_note: str | None) -> dict[str, Any]:
    from . import m6_fund_confirm as fc

    size_of = {w: int(m["size"]) for w, m in meta.items()}
    out: dict[str, Any] = {}
    for s in SIZES:
        if not any(size_of.get(str(r["world"])) == s for r in rows):
            continue
        rho = {w: float(m["rho"]) for w, m in meta.items() if int(m["size"]) == s}
        terc, bounds = ir.rho_terciles(rho)
        regime = {w: str(m["regime"]) for w, m in meta.items() if int(m["size"]) == s}
        t: dict[str, Any] = {"rho_tercile_upper": bounds, "cells": {}}
        for a in ARMS:
            refc = {rule: _cell(refs, size_of, s, a, "fd_rule", rule) for rule in REF_RULES}
            for rule in REF_RULES:
                if refc[rule]:
                    t["cells"][f"{a}:{rule} (EXP-0143)"] = {"side_effects": st.side_effects(refc[rule]),
                                                            "lost_units": fc.loss_reasons(refc[rule])}
            t["cells"][f"{a}:{SPILL} (EXP-0143)"] = {**t["cells"].get(f"{a}:{SPILL} (EXP-0143)", {}),
                                                     "asks": spill_asks(refc[SPILL])}
            for m in MECHANISMS:
                r = _cell(rows, size_of, s, a, MECH_FIELD, m)
                if not r:
                    continue
                cell: dict[str, Any] = {"side_effects": st.side_effects(r), "lost_units": fc.loss_reasons(r),
                                        "outside_training_range": a == V15}
                if tables is None:
                    cell["events"] = {"dropped": events_note or "no dataset"}
                else:
                    cell["events"] = event_tables(tables, [int(x["es_episode_id"]) for x in r
                                                           if x.get("es_episode_id") not in (None, "")])
                prizes = {rule: fr.paired_units(refc[rule], r)["diffs"] for rule in REF_RULES if refc[rule]}
                played = sorted({str(x["world"]) for x in r})
                units = ir.world_means(r, played)
                cell["per_world"] = {w: {"rho": rho.get(w), "regime": regime.get(w), "rho_tercile": terc.get(w),
                                         "units": units.get(w, {}).get(a),
                                         "prize": {f"against_{rule}": p.get(w) for rule, p in prizes.items()}}
                                     for w in played}
                cell["by_regime"] = {f"against_{rule}": fr.axis_cells(p, regime) for rule, p in prizes.items()}
                cell["by_rho_tercile"] = {f"against_{rule}": fr.axis_cells(p, terc) for rule, p in prizes.items()}
                t["cells"][f"{a}:{m}"] = cell
            t[f"{a}:readings"] = (arm_reading(rows, refs, size_of, s, a) if s != DECIDING_SIZE
                                  else {"see": "readings"})
        out[str(s)] = t
    return out


def store_report(rows: Sequence[Mapping[str, Any]], manifest: Mapping[str, Any] | None) -> dict[str, Any]:
    """The store at scale (reported): recording overhead from the twins, bytes and rows per episode and table."""
    over: dict[str, dict[str, float]] = {}
    for r in rows:
        if r.get("es_plain_seconds") not in (None, "") and r.get("es_seconds") not in (None, ""):
            o = over.setdefault(f"{r['size']}:{r['arm']}", {"plain_seconds": 0.0, "recorded_seconds": 0.0,
                                                            "episodes": 0})
            o["plain_seconds"] += float(r["es_plain_seconds"])
            o["recorded_seconds"] += float(r["es_seconds"])
            o["episodes"] += 1
    for o in over.values():
        o["overhead"] = o["recorded_seconds"] / o["plain_seconds"] - 1.0 if o["plain_seconds"] else None
    doc: dict[str, Any] = {"overhead": over}
    rec = [r for r in rows if r.get("bf_record") == "true"]
    if manifest is not None and rec:
        n = len(rec)
        by: dict[str, dict[str, int]] = {}
        for f in manifest["files"]:
            t = by.setdefault(f["path"].split("/")[0], {"bytes": 0, "rows": 0})
            t["bytes"] += int(f["bytes"])
            t["rows"] += int(f["rows"])
        doc.update({"episodes": n, "bytes_per_episode": {t: v["bytes"] / n for t, v in sorted(by.items())},
                    "bytes_total": sum(v["bytes"] for v in by.values()),
                    "events_per_episode": fmean(float(r.get("es_events") or 0) for r in rec)})
    return doc


def reading_doc(pins: Mapping[str, Any], cut: Mapping[str, Any] | None, problems: Sequence[str],
                rows: Sequence[Mapping[str, Any]], refs: Sequence[Mapping[str, Any]],
                meta: Mapping[str, Mapping[str, Any]], tables: Mapping[int, Any] | None,
                store_doc: Mapping[str, Any]) -> dict[str, Any]:
    events = cut is None
    note = None if events else f"recording cut (D3): {list(cut.get('reasons', []))[:3]}; checks D4.3 and D4.5 dropped"
    doc: dict[str, Any] = {
        "format": READING_FORMAT, "change": CHANGE, "dry_run": bool(pins.get("dry_run")),
        "note": "dry run: not a reading" if pins.get("dry_run") else None, "diagnostic": True,
        "diagnostic_note": DIAGNOSTIC, "events": events, "events_note": note, "checks": list(CHECKS),
        "checks_dropped": [] if events else list(DROPPED_WITHOUT_EVENTS),
        "deciding": {"arm": DECIDING_ARM, "mechanism": DECIDING_MECHANISM, "size": DECIDING_SIZE,
                     "references": list(REF_RULES)},
        "mechanisms": list(MECHANISMS), "rule": READING_RULE, "reported_note": REPORTED, "cautions": list(D8),
        "references": pins.get("references"), "rows": len(rows), "invalid": list(problems),
        "recording_cut": None if cut is None else {k: v for k, v in cut.items() if k != "at"},
        "dataset": pins.get("dataset"), "manifest_sha256": store_doc.get("manifest_sha256")}
    if problems:
        return {**doc, "status": INVALID, "reading": INVALID}
    size_of = {w: int(m["size"]) for w, m in meta.items()}
    return {**doc, "status": "valid", **build_readings(rows, refs, size_of),
            "reported": reported_tables(rows, refs, meta, tables, note),
            "store": {k: v for k, v in store_doc.items() if k != "manifest_sha256"}}


# --- RESULT.md skeleton ---

RESULT_MARKER = ("<!-- m6_fund_budget_first skeleton: the driver rewrites this file while this line is here; delete "
                 "the line once you edit it -->")
_fmt = ir._fmt


def result_skeleton(reading: Mapping[str, Any]) -> str:
    L = [RESULT_MARKER, "# EXP-NNNN: the budget-first fund, restored (add-budget-first-fund-diagnostic)", ""]
    if reading.get("dry_run"):
        L += ["**Dry run: not a reading.**", ""]
    L += ["## Question", "", "With every producer's budget set before it orders (by the previous round's cut-off "
          "price, spend_cutoff; or by its averaged receipts, spend_receipts) and spent whole over its asks, does the bar "
          "(k5_rf5) deliver more than under today's fund, and how does it stand against the spill rule? (design.md D5)",
          "", "## Cautions (design.md D8)", "", *[f"- {c}" for c in D8], f"- {OUTSIDE_RANGE}", "",
          "## Result (plain English)", "",
          "TODO (task 2.1).", ""]
    if reading.get("events_note"):
        L += [f"**{reading['events_note']}**", ""]
    if reading.get("status") == INVALID:
        return "\n".join(L + ["## Reading", "", "**invalid**: no reading.", "",
                              *[f"- {p}" for p in reading["invalid"]], ""])
    L += ["## Readings (deciding: the bar, spend_cutoff, 12 producers)", "", reading["rule"], "",
          "| size | arm | mechanism | vs cutoff (mean, floor, rel.) | label | vs cutoff_spill (mean, floor) | label | "
          "guards worse |", "|---:|---|---|---|---|---|---|---|"]
    for s in SIZES:
        for a in ARMS:
            x = reading["readings"][str(s)][a]
            if x.get("status") != "read":
                L.append(f"| {s} | {a} | – | {x.get('status')} | – | – | – | – |")
                continue
            for m in MECHANISMS:
                y = x["mechanisms"][m]
                if y.get("status") != "read":
                    L.append(f"| {s} | {a} | {m} | {y.get('status')} | – | – | – | – |")
                    continue
                t, p = y["against_today"], y["against_patch"]
                tp, pp = t.get("prize", {}), p.get("prize", {})
                worse = (f"cutoff: {', '.join(t.get('guards', {}).get('worse', [])) or 'none'}; spill (named): "
                         f"{', '.join(p.get('guards', {}).get('worse', [])) or 'none'}")
                L.append(f"| {s} | {a}{' (outside training range)' if a == V15 else ''} | {m} | "
                         f"{_fmt(tp.get('mean'), 1)}, {_fmt(tp.get('floor'), 1)}, {_fmt(tp.get('relative'), 3)} | "
                         f"{t.get('reading')} | {_fmt(pp.get('mean'), 1)}, {_fmt(pp.get('floor'), 1)} | "
                         f"{p.get('reading')} | {worse} |")
    lt = reading["leads_to"]
    L += ["", "## What it leads to (design.md D7; a proposal, nothing adopted)", "",
          f"**{lt['branch']}**: {lt['text']}", "", "## The fund under the mechanisms (reported)", "",
          "TODO (task 2.1): shares by chain level and where they settle, prices by level, what dearer orders displace (restoration first), run-down, held stock.", "",
          "## The store (reported)", "", "TODO (task 2.1).", "", "## Conclusions", "", "TODO (task 2.1).", ""]
    return "\n".join(L)


def _write_result(out: Path, doc: Mapping[str, Any]) -> None:
    path = out / "RESULT.md"
    if not path.exists() or RESULT_MARKER in path.read_text().splitlines()[:1]:
        ir._write_atomic(path, result_skeleton(doc))


# --- refusals ---


RETIRED_VERSION = "v35"  # ADR-0068 retired v35 (adopt-budget-first-fund D1.2); registry/retired.json


def prereg_problems() -> list[str]:
    """A real run needs the pinned v35 (task 1.3), equal to the code's document. v35 is retired (ADR-0068): its pin
    check passes only through its retirement record, and the real modes refuse (`retired_refusal`)."""
    retired = rt.pin_problems(RETIRED_VERSION, PREREG_V35_PATH, PREREG_V35_SHA256, __name__)
    if retired is not None:
        return retired
    if not PREREG_V35_SHA256:
        return ["no pinned m6_prereg_v35.json (task 1.3: freeze and pin it)"]
    if sr._sha(PREREG_V35_PATH) != PREREG_V35_SHA256:
        return ["m6_prereg_v35.json does not match its pinned SHA-256"]
    doc = json.loads(PREREG_V35_PATH.read_text())
    if doc.get("format") != PREREG_FORMAT:
        return [f"m6_prereg_v35.json is not a {PREREG_FORMAT} document"]
    diff = ir.prereg_diff(doc, json.loads(json.dumps(registered_prereg_v35())))
    return [f"the v35 pre-registration differs from the code in {diff}"] if diff else []


def retired_refusal(dry_run: bool) -> None:
    """A real `references` / `run` / `recompute` of a retired version refuses at HEAD; dry runs stay."""
    if not dry_run and rt.record(RETIRED_VERSION) is not None:
        raise ValueError(rt.refusal(RETIRED_VERSION))


def earlier_pin_problems() -> list[str]:
    """v33 (its rule switch, readings and guards run here by import) and v32 / v29 (their job path and observers, by
    import through v33) on their pins and equal to their code."""
    return ([f"v33: {x}" for x in fr.prereg_problems()] + fr.earlier_pin_problems()
            + [f"v29: {x}" for x in tr.prereg_problems()])


def engine_problems() -> list[str]:
    from . import m6_fund_confirm as fc

    return fc.engine_problems()


def real_problems(exp0143: str | Path, turn_models: str, start_models: str, source_commit: str,
                  filters: Mapping[str, Any]) -> list[str]:
    """Every real-run refusal: v35, v33 (and v32 / v29), the EXP-0143 input hashes, the checkpoints, the source commit,
    a host that is not x86, the engine version, a filter."""
    p = (prereg_problems() + earlier_pin_problems() + input_problems(exp0143)
         + tr.checkpoint_problems(turn_models, start_models) + ir.commit_problems(source_commit) + fr.arch_problems()
         + engine_problems())
    set_ = sorted(k for k, v in filters.items() if v is not None)
    return p + ([f"a filter is set ({set_})"] if set_ else [])


def _filters(**kw: Any) -> dict[str, Any]:
    return {k: (None if v is None else (sorted(v.items()) if isinstance(v, Mapping) else
                                       sorted(v) if isinstance(v, (list, tuple, set)) else v)) for k, v in kw.items()}


# --- --mode run ---


def job_fingerprint() -> str:
    """Job construction, the mechanism switch, the recording seam, the twin and the reference replay (with the TTL
    read's job fingerprint and the mechanism's domain code): a resume needs the same."""
    return ir._sources([read_jobs, reference_jobs, with_ids, _order, _mechanised, _mechanism_read, mechanism_in_force,
                        play_budget_job, play_reference_job, comparable, row_diff, comparable_sha, _base, _stamp,
                        fr._ruled, fr._rule_read]) + ":" + tr.job_fingerprint() + ":" + mechanism_fingerprint()


def mechanism_fingerprint() -> str:
    """The mechanism's code: `domain/budget_first.py` whole, the setting's validation and constants, the planner's
    budget, `build_system`."""
    from .. import domain as dm
    from ..domain import budget_first as bf
    from ..domain import config as dc
    from ..eval import baselines as bl

    code = ir._sources([dc.validate_fund_mechanism, bl.planner_funding_budget, dm.build_system])
    consts = json.dumps({"FUND_MECHANISMS": list(dc.FUND_MECHANISMS)})
    return hashlib.sha256(f"{hashlib.sha256(Path(bf.__file__).read_bytes()).hexdigest()}:{code}:{consts}".encode()
                          ).hexdigest()


def resolve_upload(upload: str | None, dry_run: bool) -> str | None:
    from . import m6_fund_confirm as fc

    return fc.resolve_upload(upload, dry_run)


def orphan_rows(out: Path) -> list[dict[str, str]]:
    """The last event row segment's recorded rows when their dataset segment never closed (a crash between the row
    segment and `close_segment`)."""
    paths = sorted((out / ir.SEGMENTS).glob(f"{EVENT_SEGMENT}_*.jsonl"))
    if not paths:
        return []
    rows = [json.loads(x) for x in paths[-1].read_text().splitlines() if x.strip()]
    good = [r for r in rows if not ir.is_failure(r) and r.get("bf_record") == "true"]
    stats = out / STATS_FILE
    closed = ({json.loads(x)["segment"] for x in stats.read_text().splitlines() if x.strip()} if stats.exists()
              else set())
    return [] if not good or len(paths) in closed else good


REFS_FILE, REFS_FORMAT = "references.json", "m6-fund-budget-first-references-v1"
REF_PIN_KEYS = ("dry_run", "source_commit", "prereg", "job_fingerprint", "host_arch", "references", "inputs_sha256",
                "turn_models", "start_models", "filters")


def usable_vcpu() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not Linux
        return os.cpu_count() or 1


def usable_workers(workers: int) -> int:
    """`--workers`: 0 = every usable vCPU (sizing.md: the machine type is chosen at launch, workers = its vCPU); more
    than the usable vCPU is refused. Never pinned: run.json records it beside the pins."""
    n = usable_vcpu()
    if workers <= 0:
        return n
    if workers > n:
        raise ValueError(f"--workers {workers} exceeds the {n} usable vCPU")
    return workers


def common_pins(dry_run: bool, source_commit: str, job_fn: JobFn, refs_from: str, turn_models: str,
                start_models: str, filters: Mapping[str, Any]) -> dict[str, Any]:
    """The pins `run` and `references` share (`REF_PIN_KEYS`): equal pins let a run reuse the replayed references."""
    return {"dry_run": dry_run, "source_commit": source_commit, "prereg": PREREG_V35_SHA256,
            "job_fingerprint": job_fingerprint() if job_fn is play_budget_job else f"injected:{job_fn.__name__}",
            "host_arch": sr.host_arch(), "references": refs_from,
            "inputs_sha256": {SELECTION_FILE: sr.SELECTION_SHA256, LOCK_FILE: sr.LOCK_SHA256,
                              REFERENCE_FILE: EXP0143_ROWS_SHA256},
            "turn_models": str(turn_models), "start_models": str(start_models), "filters": dict(filters)}


def _setup(out: Path, exp0143: str | Path, turn_models: str, start_models: str, source_commit: str, dry_run: bool,
           dataset: str | None, filters: Mapping[str, Any], *, need_dataset: bool) -> None:
    """The refusals of a real run (D8 of tasks 1.2), shared by `run` and `references`."""
    if not dry_run:
        p = real_problems(exp0143, turn_models, start_models, source_commit, filters)
        if need_dataset and not dataset:
            p.append("a real run needs --dataset (its name keys the episode ids; the EXP directory's name)")
        ir.refuse(p)
    elif input_problems(exp0143):
        raise ValueError("; ".join(input_problems(exp0143)))


def reference_results(rows: Sequence[Mapping[str, Any]], exp0143: str | Path, local: bool) -> list[dict[str, Any]]:
    """D4.1 per replayed reference job: its key, whether it failed, and the fields it differs in from its EXP-0143 row
    (none compared when the references are local, a dry run off the registered horizon)."""
    want = {ref_key(r, str(r[RULE_FIELD])) for r in rows if not ir.is_failure(r)}
    refs = {} if local else load_references(Path(exp0143) / REFERENCE_FILE, want, EXP0143_ROWS_SHA256)
    out = []
    for r in rows:
        if ir.is_failure(r):
            out.append({"key": list(key(r)), "failed": True, "diff": None})
            continue
        ref = refs.get(ref_key(r, str(r[RULE_FIELD])))
        d = [] if local else ([f"(no EXP-0143 {r[RULE_FIELD]} row)"] if ref is None else row_diff(r, ref))
        out.append({"key": list(key(r)), "failed": False, "diff": d})
    return out


def run_references(out_dir: str | Path, *, exp0143: str | Path, turn_models: str, start_models: str,
                   workers: int = 1, source_commit: str = "", dry_run: bool = False,
                   worlds: Mapping[int, int] | None = None, horizon: int | None = None, episodes: int | None = None,
                   replicates: Sequence[int] | None = None, arms: Sequence[str] | None = None,
                   mechanisms: Sequence[str] | None = None, events: bool | None = None,
                   job_fn: JobFn = play_budget_job, log: Callable[[str], None] = print) -> int:
    """`--mode references`: the D4.1 replay sample alone, played first on the run's machine (sizing.md: if it differs
    on another machine type the run moves to the reference rows' type). Writes `references.json` (rows, per-job result, the shared
    pins); exit 0 when every replay equals its EXP-0143 row, 2 otherwise. `--mode run` reuses the rows when its pins
    are equal. Takes the run's filters so the pins can match."""
    filters = _filters(worlds=worlds, horizon=horizon, episodes=episodes, replicates=replicates, arms=arms,
                       mechanisms=mechanisms, events=events)
    out, src = Path(out_dir), Path(exp0143)
    retired_refusal(dry_run)
    _setup(out, exp0143, turn_models, start_models, source_commit, dry_run, None, filters, need_dataset=False)
    workers = usable_workers(workers)
    doc = sr.load_selection(src / SELECTION_FILE)
    horizons = {s: horizon for s in SIZES} if horizon is not None else dict(HORIZONS)
    played = tuple(sorted(worlds)) if worlds is not None else SIZES
    refs_from = LOCAL_REFS if any(horizons[s] != HORIZONS[s] for s in played) else EXP0143_REFS
    pins = json.loads(json.dumps(common_pins(dry_run, source_commit, job_fn, refs_from, turn_models, start_models,
                                             filters)))
    read = read_jobs(doc, src / SELECTION_FILE, horizons, turn_models, start_models, worlds=worlds, episodes=episodes,
                     replicates=replicates, arms=arms, mechanisms=mechanisms)
    jobs = reference_jobs(read, refs_from == LOCAL_REFS)
    out.mkdir(parents=True, exist_ok=True)
    with ir.WorkerPool(job_fn, workers) as pool:
        rows = pool.stream(jobs, None, 0, stamp=True)
    results = reference_results(rows, exp0143, refs_from == LOCAL_REFS)
    equal = all(not x["failed"] and not x["diff"] for x in results)
    ir._write_atomic(out / REFS_FILE, json.dumps(
        {"format": REFS_FORMAT, "pins": pins, "workers": workers, "host": socket.gethostname(), "equal": equal,
         "results": results, "rows": sorted(rows, key=key)}, indent=1, sort_keys=True) + "\n")
    log(f"[budget_first] references: {len(rows)} replays, {'equal' if equal else 'DIFFERENT'} "
        f"{[x for x in results if x['failed'] or x['diff']][:2]}")
    return 0 if equal else INVALID_EXIT


def reuse_references(out: Path, pins: Mapping[str, Any], jobs: Sequence[Mapping[str, Any]]) -> int:
    """Save `references.json`'s rows as this run's reference rows when its pins equal the run's (`REF_PIN_KEYS`), it
    holds exactly the run's reference jobs and none is saved yet; else the run replays them itself. Returns the rows
    reused. D4.1 then checks them as any reference row."""
    path = out / REFS_FILE
    if not path.exists():
        return 0
    doc = json.loads(path.read_text())
    if doc.get("format") != REFS_FORMAT or any(doc["pins"].get(k) != pins.get(k) for k in REF_PIN_KEYS):
        return 0
    want = {key(j) for j in jobs if j[KIND_FIELD] == REF_KIND}
    rows = list(doc["rows"])
    if {key(r) for r in rows} != want or len(rows) != len(want):
        return 0
    if want & {key(r) for r in _saved_rows(out)}:
        return 0
    ir.save_segment(out, PLAIN_SEGMENT, rows)
    return len(rows)


def run(out_dir: str | Path, *, exp0143: str | Path, turn_models: str, start_models: str, workers: int = 1,
        source_commit: str = "", dry_run: bool = False, dataset: str | None = None, upload: str | None = None,
        worlds: Mapping[int, int] | None = None, horizon: int | None = None, episodes: int | None = None,
        replicates: Sequence[int] | None = None, arms: Sequence[str] | None = None,
        mechanisms: Sequence[str] | None = None, events: bool | None = None, job_fn: JobFn = play_budget_job,
        segment_rows: int = 0, log: Callable[[str], None] = print) -> int:
    """The read end to end, resumable blind on the same `out_dir`: the twins and reference replays first (D3), the
    recording cut if they show a problem, the rest longest first, in segments; the dataset and its manifest; validity
    (D4), readings (D5), reported tables (D6). Exit 0 valid, 2 invalid. Dry-run filters: `worlds`, `horizon`,
    `episodes`, `replicates`, `arms`, `mechanisms`, `events` (False = recording cut from the start)."""
    filters = _filters(worlds=worlds, horizon=horizon, episodes=episodes, replicates=replicates, arms=arms,
                       mechanisms=mechanisms, events=events)
    out, src = Path(out_dir), Path(exp0143)
    retired_refusal(dry_run)
    _setup(out, exp0143, turn_models, start_models, source_commit, dry_run, dataset, filters, need_dataset=True)
    doc = sr.load_selection(src / SELECTION_FILE)
    horizons = {s: horizon for s in SIZES} if horizon is not None else dict(HORIZONS)
    played = tuple(sorted(worlds)) if worlds is not None else SIZES
    refs_from = LOCAL_REFS if any(horizons[s] != HORIZONS[s] for s in played) else EXP0143_REFS
    dataset = dataset or out.name
    up = resolve_upload(upload, dry_run)
    workers = usable_workers(workers)
    pins = json.loads(json.dumps({**common_pins(dry_run, source_commit, job_fn, refs_from, turn_models, start_models,
                                                filters), "format": RUN_FORMAT, "dataset": dataset, "upload": up}))
    run_path = out / RUN_FILE
    if run_path.exists():  # the worker count is recorded, never pinned: a resume may use another machine size
        bad = ir.resume_problems({k: v for k, v in json.loads(run_path.read_text()).items() if k != "workers"}, pins)
        if bad:
            raise ValueError("; ".join(bad))
        log(f"[budget_first] resume in {out}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        ir._write_atomic(run_path, json.dumps({**pins, "started": time.time(), "workers": workers}, indent=1,
                                              sort_keys=True) + "\n")
    for name in (SELECTION_FILE, LOCK_FILE):
        (out / name).write_bytes((src / name).read_bytes())
    if events is False and not (out / CUT_FILE).exists():
        write_cut(out, ["dry run: --no-events"], None)
    kw = dict(worlds=worlds, episodes=episodes, replicates=replicates, arms=arms, mechanisms=mechanisms)

    def jobs_now() -> list[dict[str, Any]]:
        rec = not (out / CUT_FILE).exists()
        read = read_jobs(doc, out / SELECTION_FILE, horizons, turn_models, start_models, record=rec, **kw)
        return with_ids(read + reference_jobs(read, refs_from == LOCAL_REFS), out, dataset)

    con, upload_root = None, None
    if not (out / CUT_FILE).exists():
        from ..eval.events import store

        con = store.connect()
        if up == "bucket":
            upload_root = f"{store.create_secret(con, store.read_env())}/{dataset}"
        elif up is not None:
            upload_root = up if up.startswith("/") else f"{store.create_secret(con, store.read_env())}/{up}"
        orphan = orphan_rows(out)
        if orphan:
            from . import m6_event_slice as es

            log(f"[budget_first] resume: closing the last row segment's dataset segment ({len(orphan)} episodes)")
            es.close_segment(out, orphan, con, upload_root, log)

    reused = reuse_references(out, pins, jobs_now())
    if reused:
        log(f"[budget_first] reusing {reused} reference replays from {REFS_FILE} (pins equal)")

    def on_rows(rs: list[dict[str, str]]) -> None:
        plain = [r for r in rs if r.get("bf_record") != "true"]
        recd = [r for r in rs if r.get("bf_record") == "true"]
        ir.save_segment(out, PLAIN_SEGMENT, plain)
        ir.save_segment(out, EVENT_SEGMENT, recd)  # the rows first, then their dataset segment (as m6_fund_confirm)
        good = [r for r in recd if not ir.is_failure(r)]
        if good and con is not None:
            from . import m6_event_slice as es

            es.close_segment(out, good, con, upload_root, log)

    every = segment_rows or max(8, 4 * max(1, workers))
    with ir.WorkerPool(job_fn, workers, out / LIVE_FILE) as pool:
        phases = ["first", "rest"]
        i = 0
        while i < len(phases):
            phase = phases[i]
            i += 1
            jobs = jobs_now()
            saved = _saved_rows(out)
            keys = [key(r) for r in saved]
            if len(set(keys)) != len(keys) or set(keys) - {key(j) for j in jobs}:
                raise ValueError("resume: saved rows are doubled or not jobs of this read")
            done = set(keys)
            first = [j for j in jobs if (j["bf_twin"] or j[KIND_FIELD] == REF_KIND)]
            todo = [j for j in (first if phase == "first" else jobs) if key(j) not in done]
            log(f"[budget_first] {phase}: {len(jobs)} jobs ({sum(bool(j['bf_twin']) for j in jobs)} twins, recording "
                f"{'on' if not (out / CUT_FILE).exists() else 'cut'}); {len(done)} saved, {len(todo)} to play")
            pool.stream(todo, on_rows, every, stamp=True)
            # D3 after every phase, from the saved rows only (a resume reaches the same decision): a twin difference
            # or a recording failure cuts recording for the whole run; the recorded jobs then replay unrecorded
            if not (out / CUT_FILE).exists():
                reasons = cut_reason(_saved_rows(out))
                if reasons:
                    write_cut(out, reasons, upload_root)
                    con = None
                    log(f"[budget_first] recording cut (D3) after the {phase} phase: {reasons[:2]}")
                    if phase == "rest":
                        phases.append("rest")
    jobs = jobs_now()
    rows = sorted(_saved_rows(out), key=key)
    ir._write_atomic(out / ROWS_FILE, ir._jsonl(rows))
    del rows
    if con is not None and any(j["bf_record"] for j in jobs):
        from . import m6_event_slice as es

        es.finish_dataset(out, con, source_commit, upload_root, dataset)
    return _finish(out, jobs, src, log)


def write_cut(out: Path, reasons: Sequence[str], upload_root: str | None) -> dict[str, Any]:
    """`recording_cut.json`: why recording was cut, and the dataset files already written (and uploaded under the
    dataset's name, when a bucket is used) that no manifest will name (review item 7), each with its SHA-256."""
    orphans = [{"path": str(f.relative_to(out / DATASET_DIR)),
                "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
               for f in sorted((out / DATASET_DIR).rglob("*.parquet"))] if (out / DATASET_DIR).exists() else []
    doc = {"reasons": list(reasons)[:20], "count": len(reasons), "at": time.time(),
           "orphan_files": orphans, "orphan_root": upload_root if upload_root else str(out / DATASET_DIR)}
    ir._write_atomic(out / CUT_FILE, json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return doc


def _saved_rows(out: Path) -> list[dict[str, str]]:
    """The saved rows that count: the plain segments, plus the event segments unless recording was cut (then every
    recorded job has replayed, or will replay, unrecorded and its recorded row is superseded)."""
    rows = ir.load_segments(out, PLAIN_SEGMENT)
    if not (out / CUT_FILE).exists():
        rows += ir.load_segments(out, EVENT_SEGMENT)
    return rows


def evaluate(out: Path, jobs: Sequence[Mapping[str, Any]], exp0143: str | Path, dataset_dir: Path | str | None
             ) -> tuple[list[str], Reducer, list[dict[str, Any]], dict[int, Any] | None, dict[str, Any]]:
    """Validity, the reference rows and the dataset's tables, from `episode_rows.jsonl` (streamed), EXP-0143's rows
    (streamed, only the keys this read compares) and the dataset."""
    from ..eval.events import store

    events = not (out / CUT_FILE).exists()
    pins = json.loads((out / RUN_FILE).read_text())
    local = pins.get("references") == LOCAL_REFS
    read_refs = {ref_key(j, rule) for j in jobs if j[KIND_FIELD] == READ_KIND for rule in REF_RULES}
    if local:  # the run's own reference replays stand in for EXP-0143's rows
        references = {ref_key(r, str(r[RULE_FIELD])): {**slim(r), "fd_rule": str(r[RULE_FIELD])}
                      for r in iter_rows(out / ROWS_FILE) if r.get(KIND_FIELD) == REF_KIND and not ir.is_failure(r)}
    else:
        want = read_refs | {ref_key(j, str(j[RULE_FIELD])) for j in jobs if j[KIND_FIELD] == REF_KIND}
        references = load_references(Path(exp0143) / REFERENCE_FILE, want, EXP0143_ROWS_SHA256)
    red = reduce_rows(iter_rows(out / ROWS_FILE), jobs, references, events, local)
    problems = red.problems()
    refs = [r for k, r in references.items() if k in read_refs]
    tables: dict[int, Any] | None = None
    store_doc: dict[str, Any] = {}
    recorded = {int(j["es_episode_id"]): j for j in jobs if j["bf_record"] and j[KIND_FIELD] == READ_KIND}
    if events and recorded:
        if not (out / MANIFEST_FILE).exists():
            problems.append("no manifest.json: the dataset was not finished")
        else:
            manifest = json.loads((out / MANIFEST_FILE).read_text())
            con = store.connect()
            try:
                dp, tables = dataset_checks(con, dataset_dir or out / DATASET_DIR, manifest, recorded)
            except Exception as exc:  # noqa: BLE001 - an unreadable dataset is a problem of the run, not a crash
                dp, tables = [f"dataset checks failed: {type(exc).__name__}: {str(exc)[:200]}"], None
            problems += dp
            store_doc = {**store_report(red.rows, manifest), "manifest_sha256": store.manifest_sha256(manifest)}
    else:
        store_doc = store_report(red.rows, None)
    return problems, red, refs, tables, store_doc


def _finish(out: Path, jobs: Sequence[Mapping[str, Any]], exp0143: str | Path, log: Callable[[str], None],
            dataset_dir: Path | str | None = None) -> int:
    pins = json.loads((out / RUN_FILE).read_text())
    cut = json.loads((out / CUT_FILE).read_text()) if (out / CUT_FILE).exists() else None
    problems, red, refs, tables, store_doc = evaluate(out, jobs, exp0143, dataset_dir)
    meta = sr.world_meta(sr.load_selection(out / SELECTION_FILE))
    rd = ir._canon_json(reading_doc(pins, cut, problems, red.rows, refs, meta, tables, store_doc))
    ir._write_atomic(out / READING_FILE, json.dumps(rd, indent=1, sort_keys=True) + "\n")
    _write_result(out, rd)
    if problems:
        log(f"[budget_first] invalid: {list(problems)[:3]}")
        return INVALID_EXIT
    log(f"[budget_first] valid: {len(red.rows)} rows, reading {json.dumps(rd['reading'])}, D7 "
        f"{rd['leads_to']['branch']}")
    return 0


# --- --mode recompute (streaming) ---


def recompute(out_dir: str | Path, *, exp0143: str | Path, dataset_dir: str | Path | None = None,
              log: Callable[[str], None] = print) -> int:
    """Rebuild `reading.json` from `episode_rows.jsonl` (streamed), EXP-0143's rows (streamed) and the dataset (verified
    against the manifest, both queries re-run); MATCH 0, MISMATCH or invalid 2."""
    out = Path(out_dir)
    try:  # v35 is retired: refuse a real recompute before anything else is read (a missing file included)
        dry = bool(json.loads((out / RUN_FILE).read_text()).get("dry_run"))
    except (OSError, ValueError):
        dry = False
    retired_refusal(dry)
    recorded = json.loads((out / READING_FILE).read_text())
    pins = json.loads((out / RUN_FILE).read_text())
    cut = json.loads((out / CUT_FILE).read_text()) if (out / CUT_FILE).exists() else None
    try:
        if not pins.get("dry_run"):
            bad = input_problems(exp0143)
            if bad:
                raise ValueError("; ".join(bad))
        doc = sr.load_selection(out / SELECTION_FILE)
        f = dict(pins.get("filters") or {})
        horizons = {s: int(f["horizon"]) for s in SIZES} if f.get("horizon") else dict(HORIZONS)
        read = read_jobs(doc, out / SELECTION_FILE, horizons, pins["turn_models"], pins["start_models"],
                         record=cut is None, worlds={int(s): int(n) for s, n in f["worlds"]} if f.get("worlds")
                         else None, episodes=f.get("episodes"), replicates=f.get("replicates"), arms=f.get("arms"),
                         mechanisms=f.get("mechanisms"))
        jobs = with_ids(read + reference_jobs(read, pins.get("references") == LOCAL_REFS), out, str(pins["dataset"]))
        problems, red, refs, tables, store_doc = evaluate(out, jobs, exp0143, dataset_dir)
        rows, meta = red.rows, sr.world_meta(doc)
    except (ValueError, OSError, KeyError) as exc:
        problems, rows, refs, tables, store_doc, meta = [f"recompute: {exc}"], [], [], None, {}, {}
    rebuilt = ir._canon_json(reading_doc(pins, cut, problems, rows, refs, meta, tables, store_doc))
    if recorded.get("status") == INVALID or rebuilt.get("status") == INVALID:
        log(f"[budget_first] recompute: invalid (recorded {recorded.get('invalid')}, rebuilt {rebuilt.get('invalid')})")
        return INVALID_EXIT
    diff = sorted(k for k in set(rebuilt) | set(recorded) if rebuilt.get(k) != recorded.get(k))
    if diff:
        log(f"[budget_first] recompute: MISMATCH in {diff}")
        return INVALID_EXIT
    log(f"[budget_first] recompute: MATCH (reading {json.dumps(rebuilt['reading'])})")
    return 0


# --- the pre-registration (v35; task 1.3 freezes it) ---


def driver_fingerprint() -> str:
    """This file whole, the pin line aside (pinning v35 must not change v35)."""
    lines = [x for x in Path(__file__).read_text().splitlines() if not x.startswith("PREREG_V35_SHA256")]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def _files(*paths: Path) -> str:
    return hashlib.sha256(":".join(hashlib.sha256(p.read_bytes()).hexdigest() for p in paths).encode()).hexdigest()


def code_fingerprints() -> dict[str, str]:
    from ..domain import events as de
    from ..domain import recording as drec
    from ..eval.events import record, store
    from . import order_es_validate as oev
    from . import producer_read as pr

    src = ir._sources
    ev = Path(store.__file__).resolve().parent
    return {
        "driver": driver_fingerprint(),
        "jobs": job_fingerprint(),
        "mechanism": mechanism_fingerprint(),
        "validity": src([Reducer, reduce_rows, twin_problems, cut_reason, write_cut, identity_misses, dataset_checks,
                         input_problems, load_references, ref_slim, real_problems, prereg_problems,
                         earlier_pin_problems, _setup, common_pins, usable_workers, reference_results, run_references,
                         reuse_references, run, _saved_rows, evaluate, recompute]),
        "readings": src([_cell, patch_reading, mechanism_reading, arm_reading, d7_branch, build_readings,
                         fr.paired_units, fr.guard_check, fr.guard_flags, fr._flag_values, fr.spill_reading,
                         fr.prize_label, oev.row_flags, pr._flags, pr._guard_ok, ir.mean_se]),
        "reported": src([event_tables, spill_asks, reported_tables, store_report, result_skeleton]),
        "recording": _files(Path(drec.__file__), Path(de.__file__), Path(record.__file__), Path(store.__file__),
                            ev / "schema.sql", ev / "views.sql"),
        "analyses": _files(IDENTITY_SQL, TABLES_SQL),
    }


def registered_prereg_v35() -> dict[str, Any]:
    """The v35 document from the code (task 1.3 reviews it, freezes it and pins its SHA-256)."""
    from ..domain import budget_first as bf

    return {
        "format": PREREG_FORMAT, "change": CHANGE, "task": "1.3 (frozen before any data; the read 2.1 runs under it)",
        "diagnostic": DIAGNOSTIC,
        "inputs_sha256": {f"EXP-0143 artifacts/run/{SELECTION_FILE} (EXP-0139's)": sr.SELECTION_SHA256,
                          f"EXP-0143 artifacts/run/{LOCK_FILE} (EXP-0139's)": sr.LOCK_SHA256,
                          f"EXP-0143 artifacts/run/{REFERENCE_FILE}": EXP0143_ROWS_SHA256},
        "checkpoints_sha256": {"turn_models (EXP-0126 artifacts/models.pt)": tr.TURN_MODELS_SHA256,
                               "start_models (EXP-0110 artifacts/start_models.pt)": tr.START_MODELS_SHA256},
        "sample": {"kept": {str(s): n for s, n in KEPT.items()}, "deciding_size": DECIDING_SIZE, "ttl": TTL,
                   "replicates": {str(s): list(v) for s, v in REPLICATES_AT.items()},
                   "episodes_per_world": fr.EPISODES_PER_WORLD, "horizons": {str(s): h for s, h in HORIZONS.items()},
                   "jobs": "m6_indep_read.learned_jobs on EXP-0139's selection (its draw keys) at order_ttl 2, once "
                           "per mechanism, played by m6_ttl_read.play_ttl_job unchanged; no seed drawn"},
        "arms": {"values": list(ARMS), "deciding": DECIDING_ARM, "reported": V15,
                 "outside_training_range": OUTSIDE_RANGE},
        "mechanisms": {"values": list(MECHANISMS), "deciding": DECIDING_MECHANISM, "adr": "ADR-0066",
                       "receipts_alpha": str(bf.RECEIPTS_ALPHA), "receipts_floor": str(bf.RECEIPTS_FLOOR),
                       "switch": "_mechanised: routing_audit.job_config swapped for the job (restored in a finally); "
                                 "build_system builds BudgetFirstSystem / RecordingBudgetFirstSystem; checked per row "
                                 "(D4.4)"},
        "references": {"rules": list(REF_RULES), "rows": f"EXP-0143 {REFERENCE_FILE}",
                       "replay_sample": "per size, arm and rule the first reading world-episode in "
                                        f"sha256(salt|rule|key) order, salt {REF_SALT}: 8 jobs",
                       "own_fields_excluded": list(REF_OWN_PREFIXES)},
        "twins": {"worlds_per_size": TWIN_WORLDS, "replicate": TWIN_REPLICATE, "played_first": True,
                  "cut": "a twin difference or a recording failure cuts recording for the whole run; the recorded "
                         "jobs replay unrecorded; D4.3 and D4.5 dropped and named"},
        "checks": list(CHECKS), "identities": list(IDENTITIES),
        "reading": {"rule": READING_RULE, "floor_se": FLOOR_SE, "lever_line": LEVER_LINE,
                    "death_share_rise": DEATH_SHARE_RISE, "guards": list(fr.GUARDS),
                    "patch_labels": dict(PATCH_LABELS), "d7": D7_RULE, "reported": REPORTED},
        "cautions": list(D8),
        "stop": {"estimate_vcpu_h": ESTIMATE_VCPU_H, "stop_billed_vcpu_h": STOP_BILLED_VCPU_H,
                 "rule": "sizing.md: no timing or size step; stop counted from job start, enforced by the watchdog; "
                         "jobs longest first"},
        "host": {"arch": list(X86), "engine": "duckdb 1.5.6"},
        "earlier_pins": {"v29": tr.PREREG_V29_SHA256, "v33": fr.PREREG_V33_SHA256},
        "code_fingerprints": code_fingerprints(),
    }


def freeze(exp0143: str | Path, turn_models: str, start_models: str, path: Path | None = None) -> str:
    if rt.record(RETIRED_VERSION) is not None:
        raise ValueError(rt.refusal(RETIRED_VERSION) + " (a retired version is never re-frozen)")
    p = input_problems(exp0143) + tr.checkpoint_problems(turn_models, start_models)
    if p:
        raise ValueError("cannot freeze v35: " + "; ".join(p))
    target = PREREG_V35_PATH if path is None else Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(registered_prereg_v35(), indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return str(sr._sha(target))


# --- the exit marker ---


def marker_path(out_dir: str | Path, mode: str) -> Path:
    return Path(out_dir) / f"{mode}.exit"


def write_exit_marker(out_dir: str | Path, mode: str, code: int, error: str | None = None) -> Path:
    """`<out-dir>/<mode>.exit`, written atomically as the mode's very last act (as m6_fund_rule's)."""
    path = marker_path(out_dir, mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"format": EXIT_FORMAT, "mode": mode, "exit_code": int(code), "error": error,
           "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "unix": time.time(),
           "host": socket.gethostname(), "pid": os.getpid()}
    ir._write_atomic(path, json.dumps(doc, sort_keys=True) + "\n")
    return path


def _prescan(argv: Sequence[str]) -> tuple[str | None, str | None]:
    """`--mode` and `--out-dir` before argparse runs, so an argument error still writes the marker."""
    mode = out = None
    for i, a in enumerate(argv):
        for name in ("--mode", "--out-dir"):
            val = a.split("=", 1)[1] if a.startswith(name + "=") else (
                argv[i + 1] if a == name and i + 1 < len(argv) else None)
            if val is not None:
                mode, out = (val, out) if name == "--mode" else (mode, val)
    return mode, out


# --- CLI ---


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    args = list(sys.argv[1:] if argv is None else argv)
    pre_mode, pre_out = _prescan(args)
    if pre_mode in ("references", "run", "recompute") and pre_out:
        marker_path(pre_out, pre_mode).unlink(missing_ok=True)
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("freeze", "references", "run", "recompute"), required=True)
    ap.add_argument("--exp0143", help="EXP-0143's artifacts/run directory (selection, lock, episode rows)")
    ap.add_argument("--turn-models", default="", help="EXP-0126 models.pt")
    ap.add_argument("--start-models", default="", help="EXP-0110 start_models.pt")
    ap.add_argument("--out-dir", help="run / recompute")
    ap.add_argument("--workers", type=int, default=0, help="0 = every usable vCPU (never pinned)")
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dataset", help="run: the dataset name (the EXP directory's name; keys the episode ids)")
    ap.add_argument("--upload", help="run: a bucket dataset name, or an absolute local directory standing in for it")
    ap.add_argument("--dataset-dir", help="recompute: a pulled copy of the dataset (default <out-dir>/dataset)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worlds", help="dry run: the first n kept worlds per size, e.g. 12:2 (its keys = sizes played)")
    ap.add_argument("--horizon", type=int, help="dry run: one horizon")
    ap.add_argument("--episodes", type=int, help="dry run: episodes per world (1 or 2)")
    ap.add_argument("--replicates", help="dry run: e.g. 0")
    ap.add_argument("--arms", help="dry run: e.g. k5_rf5,f40_v15")
    ap.add_argument("--mechanisms", help="dry run: e.g. spend_cutoff")
    ap.add_argument("--no-events", action="store_true", help="dry run: the recording cut from the start")
    ap.add_argument("--segment-rows", type=int, default=0)

    def fail(msg: str) -> NoReturn:
        if pre_out and pre_mode in ("references", "run", "recompute"):
            write_exit_marker(pre_out, pre_mode, INVALID_EXIT, f"argument error: {msg}")
        ap.error(msg)

    try:
        a = ap.parse_args(args)
    except SystemExit as exc:
        if pre_out and pre_mode in ("references", "run", "recompute"):
            write_exit_marker(pre_out, pre_mode, INVALID_EXIT, "argument error")
        raise exc
    if a.mode != "freeze" and not a.out_dir:
        fail(f"--mode {a.mode} needs --out-dir")
    if not a.exp0143:
        fail(f"--mode {a.mode} needs --exp0143")
    try:
        worlds = ir._sizes_arg(a.worlds)
    except ValueError as exc:
        fail(f"--worlds: {exc}")
    arms = [x for x in a.arms.split(",") if x] if a.arms else None
    if arms and set(arms) - set(ARMS):
        fail(f"--arms: unknown {sorted(set(arms) - set(ARMS))}")
    mechs = [x for x in a.mechanisms.split(",") if x] if a.mechanisms else None
    if mechs and set(mechs) - set(MECHANISMS):
        fail(f"--mechanisms: unknown {sorted(set(mechs) - set(MECHANISMS))}")
    code, error = ERROR_EXIT, None
    try:
        if a.mode == "freeze":
            if a.dry_run:
                raise ValueError("--mode freeze writes the registered v35; it has no dry run")
            sha = freeze(a.exp0143, a.turn_models, a.start_models)
            print(f"[budget_first] froze {PREREG_V35_PATH.name}: sha256 {sha} (pin it in PREREG_V35_SHA256)")
            code = 0
        elif a.mode == "references":
            code = run_references(a.out_dir, exp0143=a.exp0143, turn_models=a.turn_models,
                                  start_models=a.start_models, workers=a.workers, source_commit=a.source_commit,
                                  dry_run=a.dry_run, worlds=worlds, horizon=a.horizon, episodes=a.episodes,
                                  replicates=[int(x) for x in a.replicates.split(",")] if a.replicates else None,
                                  arms=arms, mechanisms=mechs, events=False if a.no_events else None)
        elif a.mode == "recompute":
            code = recompute(a.out_dir, exp0143=a.exp0143, dataset_dir=a.dataset_dir)
        else:
            code = run(a.out_dir, exp0143=a.exp0143, turn_models=a.turn_models, start_models=a.start_models,
                       workers=a.workers, source_commit=a.source_commit, dry_run=a.dry_run, dataset=a.dataset,
                       upload=a.upload, worlds=worlds, horizon=a.horizon, episodes=a.episodes,
                       replicates=[int(x) for x in a.replicates.split(",")] if a.replicates else None, arms=arms,
                       mechanisms=mechs, events=False if a.no_events else None, segment_rows=a.segment_rows)
    except ValueError as exc:
        print(f"[budget_first] refused: {exc}", file=sys.stderr)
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
