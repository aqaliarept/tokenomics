"""The fund-rule read (add-fund-rule-diagnostic, task 1.2): EXP-0139's locked selection replayed at TTL 2 under three
fund rules (ADR-0064): `cutoff` (today's), `cutoff_spill` (the deciding variant: today's split, then the tokens nobody
was granted fill the asks still unmet) and `all_asks` (a ceiling: every ask granted; never a candidate rule), with
EXP-0142's observers attached, and the readings of what a rule's split is worth in delivered units (design.md D1-D7).

Sample (D2): EXP-0139's `selection.json` (`m6_slack_read.SELECTION_SHA256`) by hash; 48 worlds at 12 producers, 2
episodes x replicates 0 / 1, horizon 100 (deciding); 24 worlds at 42 producers, 2 episodes x replicate 0, horizon 200
(reported). Arms `k5_rf5` (the bar, + MWWk) and `f40_v15` (the deployed learned stack; it decides), neither rebuilt,
each on its EXP-0139 job path (`m6_ttl_read.play_ttl_job` unchanged). Every job is played under the three rules with
the same draw keys. The rule reaches the world configuration through `_ruled`, which swaps
`eval.routing_audit.job_config` (its module attribute; every builder on the job path imports it at call time) for a
wrapper returning `replace(cfg, fund_rule=rule)`, validated, for the job's duration; no pinned function is edited.

Observers (D2): `eval.chain_timing.ChainTimingObserver` (supply classes + chain timing) and
`eval.fund_rule_trace.RuleFundObserver` (EXP-0142's fund recorder by subclass + the D3.4 identities, the stage-3 /
ceiling accounting and the outbid table), attached through the env-builder seam of `m6_indep_read._reward_terms`.

Validity (D3; any miss = invalid, exit 2): every `cutoff` row equals its EXP-0139 TTL-2 row (timing and own fields
aside); every new-rule twin (replicate 0 at 12, the first 8 kept worlds at 42) equals its unobserved play; digests
equal across rules, arms and replicates of a world-episode; the fund identities hold on every cycle (`fr_identity`);
no failed job, missing, doubled or foreign row; in `--mode timing` every timing world-episode also played under
`cutoff` with the copy `System._start_ordering_by_rule` bound in place of `start_ordering` equals its EXP-0139 row
(D3.6); every row records the fund rule its system ran under, read at reset, equal to the job's (unset on a
`cutoff` job; D3.7). An observer's own consistency failure drops that cell's mechanism tables only. Readings (D4) use
delivered units only, at 12 producers per arm: the prize of each rule against `cutoff` (`gains` / `level` / `loses`,
floor 3 SE over worlds), the guards against `cutoff` (paired per-world difference above its 3 SE floor; deaths also
by a share rise > 0.01), `cutoff_spill`'s reading (`lever` / `minor` / `none` / `harmful`) and what binds
(`funding_not_the_limit` / `split_binds` / `size_binds` / `overfunding_hurts`); D6's branch by precedence. Every
reading is diagnostic: the worlds were read by EXP-0139 to EXP-0142.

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
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, NoReturn

from . import m6_indep_read as ir
from . import m6_slack_read as sr
from . import m6_supply_ttl as st
from . import m6_ttl_read as tr

CHANGE = "add-fund-rule-diagnostic"
TTL_FIELD = tr.TTL_FIELD
RULE_FIELD = "fd_rule"
TTL = 2  # D2: the read's only TTL (EXP-0139's TTL-2 rows are the reference)
CUTOFF, SPILL, ALL_ASKS = "cutoff", "cutoff_spill", "all_asks"
RULES = (CUTOFF, SPILL, ALL_ASKS)
NEW_RULES = (SPILL, ALL_ASKS)
DECIDING_RULE = SPILL
CEILING = ALL_ASKS  # D1: a ceiling, never a candidate rule; named so in every table
SIZES = (12, 42)
DECIDING_SIZE = 12
K5, V15 = ir.BAR, ir.DECIDING  # k5_rf5, f40_v15
ARMS = (K5, V15)
DECIDING_ARM = V15
KEPT = dict(sr.KEPT)  # {12: 48, 42: 24}
HORIZONS = dict(tr.HORIZONS)  # 100 / 200
EPISODES_PER_WORLD = tr.EPISODES_PER_WORLD
REPLICATES_AT = {12: (0, 1), 42: (0,)}  # D2
TWIN_REPLICATE_12 = 0  # D3.2
TWIN_WORLDS_42 = 8  # D3.2: the first 8 kept worlds at 42
PATHS = dict(st.PATHS)
SELECTION_FILE, LOCK_FILE, REFERENCE_FILE = sr.SELECTION_FILE, sr.LOCK_FILE, sr.REFERENCE_FILE
TIMING_FIELDS = ("seconds", ir.FINISHED_AT)
TWIN_EXCLUDE = (*TIMING_FIELDS, ir.STAGE_FIELD)
OWN_PREFIXES = ("st_", "ct_", "ft_", "fr_", "fd_")  # observers' cells (st_/ct_/ft_/fr_) and this read's (fd_)
X86 = sr.X86
EXP0139, TWIN, NONE = "exp0139", "twin", "none"
JOB_EXTRA = (RULE_FIELD, "fd_reference", "fd_history", "fd_copy")
RULE_IN_FORCE, TWIN_RULE_IN_FORCE = "fd_rule_in_force", "fd_twin_rule_in_force"  # D3.7: read from the system at reset
UNSET = "unset"  # D3.7: a cutoff job's system carries no fund rule
SLIM_DROP = ("st_producer_cycles", "st_producer_cycles_x", "trace_capacity_ratio_trace")  # never read; the bulk
RUN_FORMAT, TIMING_FORMAT, SIZES_FORMAT = "m6-fund-rule-run-v1", "m6-fund-rule-timing-v1", "m6-fund-rule-sizes-v1"
READING_FORMAT, EXIT_FORMAT = "m6-fund-rule-reading-v1", "m6-fund-rule-exit-v1"
RUN_FILE, ROWS_FILE, LIVE_FILE, READING_FILE = ir.RUN_FILE, ir.ROWS_FILE, ir.LIVE_FILE, ir.READING_FILE
READ_SEGMENT = ir.READ_SEGMENT
INVALID, INVALID_EXIT, SIZE_EXIT = ir.INVALID, ir.INVALID_EXIT, ir.SIZE_EXIT
ERROR_EXIT = 1
PREREG_V33_PATH = Path(__file__).resolve().parent / "registry" / "m6_prereg_v33.json"
PREREG_V33_SHA256 = "41449012793bf39f27767f096089d022d41a3aa928250dec8363843c461d15b8"  # task 1.3; re-frozen after review round 1 (task 1.4)
PREREG_FORMAT = "m6-prereg-v33"

# D4 (v33 freezes them)
GAINS, LEVEL, LOSES = "gains", "level", "loses"
LEVER, MINOR, NONE_READING, HARMFUL = "lever", "minor", "none", "harmful"
FUNDING_NOT_LIMIT, SPLIT_BINDS, SIZE_BINDS = "funding_not_the_limit", "split_binds", "size_binds"
OVERFUNDING_HURTS = "overfunding_hurts"  # all_asks gains over cutoff but loses to cutoff_spill (D4.4, ruling 2026-11-30)
BINDS_LABELS = (FUNDING_NOT_LIMIT, SPLIT_BINDS, SIZE_BINDS, OVERFUNDING_HURTS)  # total: every case but < 2 worlds
UNDEFINED, NOT_PLAYED, CUT = ir.UNDEFINED, ir.NOT_PLAYED, ir.CUT
FLOOR_SE = 3.0
LEVER_LINE = 0.05  # relative prize line for `lever` (director, user-decisions.md)
GUARDS = ("deaths", "rundown_share", "starvation_share")  # EXP-0139's flags (order_es_validate.row_flags)
DEATH_SHARE_RISE = 0.01  # D4.2: deaths are also worse when the death share rises by more than this (2 in 192)
GUARD_RULE_NOTE = (
    "Guard rule set by the director's ruling of 2026-11-30, before any full-horizon row and after the horizon-12 dry "
    "run had been seen. EXP-0139's rule (worse when strictly above) is reported beside it and never decides: it "
    "compared a candidate with the bar, and applied to one stack against itself at 192 episodes it turns on a single "
    "episode.")
# recompute (notes/1.2.md): replayed per (size, arm, rule) listed; the first n job keys in sha256(salt|key) order
RECOMPUTE_SAMPLE = {(12, CUTOFF): 1, (12, SPILL): 1, (12, ALL_ASKS): 1, (42, SPILL): 1}
RECOMPUTE_SALT = "m6-fund-rule-recompute-v1"

Key = tuple[str, str, str, str, str, str]  # (world, episode, replicate, arm, order_ttl, fund rule)
JobFn = Callable[[Mapping[str, Any]], dict[str, str]]

DIAGNOSTIC = ("Diagnostic only: EXP-0139 to EXP-0142 read these worlds before, so no rule is adopted, or proposed for "
              "adoption as measured, from this read; adoption would need rebuilt stacks, a pre-registered read on "
              "fresh worlds and the user's decision (spec world-rule-read).")
CEILING_NOTE = ("all_asks is a ceiling, not a rule: it grants every ask whatever the fund holds and creates tokens "
                "beyond the emission. Its gain over cutoff_spill is what no split of a fund this size can reach.")
OUTBID_NOTE = ("A topped-up or newly funded input order carries more tokens, so its bids price higher at the "
               "supplier's auction; part of a rule's prize may come from input bids outbidding consumer, input or "
               "investment bids there, not only from more orders being funded (the outbid table).")
NOT_REBUILT = (
    "Both stacks were built under today's rule. Neither trims its asks to its budget, so the prize measured is "
    "\"the same asks, more of them funded\"; asks change only through the state funding changes (stock, inbound, "
    "blocked reservations, cut-off prices). The learned heads were trained on episodes where a third of the raw "
    "orders went unfunded, so adapted stacks may gain more or less. A none does not show that funding is irrelevant "
    "to a rebuilt stack (design.md D7).")


def rule_label(rule: str) -> str:
    """A rule's name in every table: the ceiling is named so (spec: a ceiling arm is named as such in every table)."""
    return f"{rule} (ceiling)" if rule == CEILING else rule


# --- inputs ---


def arch_problems() -> list[str]:
    a = sr.host_arch()
    return [] if a in X86 else [f"host architecture {a!r} is not x86 (the EXP-0139 rows are x86)"]


def load_reference(path: str | Path, sha256: str | None = sr.REFERENCE_ROWS_SHA256) -> dict[tuple[str, ...], dict]:
    """EXP-0139's reading rows at TTL 2 by job key (world, episode, replicate, arm, order_ttl); the file by hash."""
    p = Path(path)
    if sha256 is not None and sr._sha(p) != sha256:
        raise ValueError(f"{p}: SHA-256 differs from the registered {sha256[:12]}…")
    out: dict[tuple[str, ...], dict] = {}
    with p.open() as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if str(r.get(TTL_FIELD)) == str(TTL):
                    out[tr.key(r)] = r
    return out


def key(r: Mapping[str, Any]) -> Key:
    return (*tr.key(r), str(r.get(RULE_FIELD)))


# --- the plan and the jobs (D2, D3.2, sizing.md) ---


@dataclass
class Plan:
    """What the read plays; sizing.md's cuts act on it: `42:twins` drops the twins at 42, `42:whole` the 42 part."""

    sizes: list[int] = field(default_factory=lambda: list(SIZES))
    twins_42: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {"sizes": sorted(int(s) for s in self.sizes), "twins_42": bool(self.twins_42)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Plan":
        return cls([int(s) for s in d["sizes"]], bool(d["twins_42"]))


SIZE_CUTS = ("42:twins", "42:whole")  # sizing.md, in order


def apply_cut(plan: Plan, name: str) -> Plan:
    d = plan.to_dict()
    if name == SIZE_CUTS[0]:
        d["twins_42"] = False
    elif name == SIZE_CUTS[1]:
        d["sizes"] = [s for s in d["sizes"] if s != 42]
        d["twins_42"] = False
    else:
        raise ValueError(name)
    return Plan.from_dict(d)


def floor_plan() -> Plan:
    """sizing.md's floor: 12 producers whole with its twins."""
    p = Plan()
    for c in SIZE_CUTS:
        p = apply_cut(p, c)
    return p


def plan_problems(plan: Plan) -> list[str]:
    ok, p = [Plan().to_dict()], Plan()
    for c in SIZE_CUTS:
        p = apply_cut(p, c)
        ok.append(p.to_dict())
    return [] if plan.to_dict() in ok else [f"the plan {plan.to_dict()} is not one the size rule gives"]


def planned(plan: Plan, size: int, index: int, rule: str, replicate: int) -> str | None:
    """The job's neutrality reference (`exp0139`, `twin`, `none`), or None if the plan does not play it (D2, D3)."""
    if size not in plan.sizes or replicate not in REPLICATES_AT[size]:
        return None
    if rule == CUTOFF:
        return EXP0139
    if size == DECIDING_SIZE:
        return TWIN if replicate == TWIN_REPLICATE_12 else NONE
    return TWIN if plan.twins_42 and index < TWIN_WORLDS_42 else NONE


def history_for(ttl: int) -> int:
    return st.history_for(ttl)


def _order(j: Mapping[str, Any], index: int) -> tuple[int, bool, bool, int]:
    """Longest first: 42 before 12, twins first, the learned arm before the bar."""
    return (-int(j["size"]), j["fd_reference"] != TWIN, j["arm"] == K5, index)


def read_jobs(doc: Mapping[str, Any], selection_path: str | Path, plan: Plan, horizons: Mapping[int, int],
              turn_models: str, start_models: str, *, worlds: Mapping[int, int] | None = None,
              episodes: int | None = None, replicates: Sequence[int] | None = None, arms: Sequence[str] | None = None,
              rules: Sequence[str] | None = None, all_twin: bool = False) -> list[dict[str, Any]]:
    """Every job of the plan on EXP-0139's selection (`m6_indep_read.learned_jobs`, EXP-0139's jobs and draw keys at
    TTL 2), once per rule, each with its neutrality reference. Dry-run filters: `worlds` (per size, the first n
    kept; its keys = the sizes played), `episodes`, `replicates`, `arms`, `rules`; `all_twin` (a dry run off the
    registered horizon) gives every job its unobserved twin."""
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
                if int(j["episode"]) not in eps or (replicates is not None and int(j["replicate"]) not in replicates):
                    continue
                if arms is not None and j["arm"] not in arms:
                    continue
                for rule in RULES:
                    if rules is not None and rule not in rules:
                        continue
                    ref = planned(plan, s, index, rule, int(j["replicate"]))
                    if ref is None:
                        continue
                    out.append({**j, TTL_FIELD: TTL, RULE_FIELD: rule, "fd_reference": TWIN if all_twin else ref,
                                "fd_history": history_for(TTL)})
    return [j for _, j in sorted(((_order(j, i), j) for i, j in enumerate(out)), key=lambda x: x[0])]


# --- one job: the rule, the observers, the twin ---


@contextlib.contextmanager
def _ruled(rule: str | None) -> Iterator[None]:
    """The job's world under `rule`: `eval.routing_audit.job_config` (a module attribute that `m6_ttl_read.play_ttl_job`,
    `m6_imitation._episode_env` and `m6_turn_imitation._turn_env` import at call time) is swapped for a wrapper that
    returns `replace(cfg, fund_rule=rule)`, validated; restored after. `cutoff` / unset leaves the original in place
    (today's configuration object, byte for byte). Workers run one job at a time."""
    from ..eval import routing_audit as ra

    if rule in (None, "", CUTOFF):
        yield
        return
    if rule not in RULES:
        raise ValueError(f"unknown fund rule {rule!r}")
    original = ra.job_config

    def job_config(job: Any) -> object:
        cfg = replace(original(job), fund_rule=rule)  # type: ignore[type-var]
        cfg.validate()
        return cfg

    ra.job_config = job_config
    try:
        yield
    finally:
        ra.job_config = original


@contextlib.contextmanager
def _copy_bound() -> Iterator[None]:
    """D3.6: the env either path builds runs `System._start_ordering_by_rule` (the rule path's copy of
    `start_ordering`) in place of the pinned method, on today's rule (the copy accepts an unset rule). Bound right
    after each reset, before anything else wraps the system; restored after."""
    from . import m6_imitation as im
    from . import m6_onpolicy as op

    turn_env, episode_env = op.turn_env, im._episode_env

    def wrap(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def build(job: Any) -> Any:
            env = fn(job)
            original_reset = env.reset

            def reset(*args: Any, **kwargs: Any) -> Any:
                out = original_reset(*args, **kwargs)
                env.system.start_ordering = env.system._start_ordering_by_rule
                return out

            env.reset = reset
            return env

        return build

    op.turn_env, im._episode_env = wrap(turn_env), wrap(episode_env)
    try:
        yield
    finally:
        op.turn_env, im._episode_env = turn_env, episode_env


@contextlib.contextmanager
def _observed(observers: list[Any], history: int, rule: str) -> Iterator[None]:
    """A fresh `ChainTimingObserver(history)` and a fresh `RuleFundObserver(rule)` on the env either path builds (the
    seam of `m6_indep_read._reward_terms`), one `m6_supply_ttl._Recorders` per env; both only read."""
    from ..eval.chain_timing import ChainTimingObserver
    from ..eval.fund_rule_trace import RuleFundObserver
    from . import m6_imitation as im
    from . import m6_onpolicy as op

    turn_env, episode_env = op.turn_env, im._episode_env

    def wrap(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def build(job: Any) -> Any:
            env = fn(job)
            o, f = ChainTimingObserver(history), RuleFundObserver(rule)
            o.attach(env)
            f.attach(env)
            observers.append(st._Recorders(o, f))
            return env

        return build

    op.turn_env, im._episode_env = wrap(turn_env), wrap(episode_env)
    try:
        yield
    finally:
        op.turn_env, im._episode_env = turn_env, episode_env


def in_force(system: Any) -> str:
    """The fund rule a system runs under, as recorded (D3.7): `unset` when it carries none."""
    v = getattr(system, "fund_rule", None)
    return UNSET if v is None else str(v)


def expected_in_force(rule: str) -> str:
    """D3.7: a `cutoff` job's system carries no rule (unset); a new-rule job's carries the job's."""
    return UNSET if rule == CUTOFF else str(rule)


@contextlib.contextmanager
def _rule_read(seen: list[str]) -> Iterator[None]:
    """D3.7: every env either path builds records, right after each reset, the fund rule its fresh system carries
    (`in_force`; the system is rebuilt at reset). Read-only; restored after."""
    from . import m6_imitation as im
    from . import m6_onpolicy as op

    turn_env, episode_env = op.turn_env, im._episode_env

    def wrap(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def build(job: Any) -> Any:
            env = fn(job)
            original_reset = env.reset

            def reset(*args: Any, **kwargs: Any) -> Any:
                out = original_reset(*args, **kwargs)
                seen.append(in_force(env.system))
                return out

            env.reset = reset
            return env

        return build

    op.turn_env, im._episode_env = wrap(turn_env), wrap(episode_env)
    try:
        yield
    finally:
        op.turn_env, im._episode_env = turn_env, episode_env


def seen_text(seen: Sequence[str]) -> str:
    """The recorded rule in force of one play: the one value seen at every reset, `""` if no reset was seen, else
    `mixed:[...]` (never equal to an expected value)."""
    vals = list(dict.fromkeys(seen))
    return "" if not vals else vals[0] if len(vals) == 1 else "mixed:" + json.dumps(vals)


def _own(k: str) -> bool:
    return k.startswith(OWN_PREFIXES)


def comparable(row: Mapping[str, Any], exclude: Sequence[str] = TIMING_FIELDS) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k not in exclude and not _own(k)}


def row_diff(a: Mapping[str, Any], b: Mapping[str, Any], exclude: Sequence[str] = TIMING_FIELDS) -> list[str]:
    """The fields two rows differ in, the excluded and own fields aside (D3.1 / D3.2)."""
    x, y = comparable(a, exclude), comparable(b, exclude)
    return sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))


def comparable_sha(row: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(comparable(row, TWIN_EXCLUDE), sort_keys=True).encode()).hexdigest()


def _stamp(row: Mapping[str, Any], job: Mapping[str, Any]) -> dict[str, str]:
    return {**row, TTL_FIELD: str(job[TTL_FIELD]), RULE_FIELD: str(job[RULE_FIELD])}


def play_rule_job(job: Mapping[str, Any]) -> dict[str, str]:
    """One replay under the job's rule: a `twin` job first plays without observers; then `m6_ttl_read.play_ttl_job` on
    the job as EXP-0139 built it (this read's fields stripped) with the observers, plus their cells. A copy job
    (`fd_copy`, timing only, D3.6) plays under `cutoff` with the copy bound, no observer (and, off the registered
    horizon, the pinned path first as its reference). Every row, failure rows too, carries `order_ttl` and `fd_rule`;
    every play records the fund rule its system ran under, read at reset (`fd_rule_in_force`, the twin's in
    `fd_twin_rule_in_force`; D3.7)."""
    from ..eval.contract import job_failure

    base = {k: v for k, v in job.items() if k not in JOB_EXTRA}
    rule, ref = str(job[RULE_FIELD]), str(job["fd_reference"])
    seen: list[str] = []
    if job.get("fd_copy"):
        plain = None
        if ref == TWIN:
            plain = tr._stamped(tr.play_ttl_job, base)
        t0 = time.perf_counter()
        with _copy_bound(), _rule_read(seen):
            row = tr._stamped(tr.play_ttl_job, base)
        out = {**_stamp(row, job), "fd_copy": "true", "fd_reference": ref,
               "fd_play_seconds": repr(time.perf_counter() - t0), RULE_IN_FORCE: seen_text(seen)}
        if plain is not None:
            out["fd_copy_diff"] = json.dumps(["(the pinned play failed)"] if ir.is_failure(plain)
                                             else row_diff(row, plain, TWIN_EXCLUDE))
        return out
    twin_seen: list[str] = []
    with _ruled(rule):
        twin, twin_s = None, 0.0
        if ref == TWIN:
            t0 = time.perf_counter()
            with _rule_read(twin_seen):
                twin = tr._stamped(tr.play_ttl_job, base)
            twin_s = time.perf_counter() - t0
        observers: list[Any] = []
        t0 = time.perf_counter()
        with _observed(observers, int(job["fd_history"]), rule), _rule_read(seen):
            row = tr._stamped(tr.play_ttl_job, base)
        played = time.perf_counter() - t0
    if ir.is_failure(row):
        return {**_stamp(row, job), RULE_IN_FORCE: seen_text(seen)}
    try:
        if len(observers) != 1:
            raise RuntimeError(f"{len(observers)} observers attached, not 1")
        cells = observers[0].cells()
    except Exception as exc:  # noqa: BLE001 - the job's failure row; the run is then invalid
        return _stamp(job_failure(base, exc).to_dict(), job)
    out = {**_stamp({**row, **cells}, job), "fd_reference": ref, "fd_history": str(job["fd_history"]),
           "fd_play_seconds": repr(played), RULE_IN_FORCE: seen_text(seen)}
    if twin is not None:
        bad = ir.is_failure(twin)
        out.update({"fd_twin_seconds": repr(twin_s), "fd_twin_sha256": "" if bad else comparable_sha(twin),
                    TWIN_RULE_IN_FORCE: seen_text(twin_seen),
                    "fd_twin_diff": json.dumps(["(the unobserved play failed)"] if bad
                                               else row_diff(out, twin, TWIN_EXCLUDE))})
    return out


# --- validity (D3), streamed one row at a time ---


def iter_rows(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open() as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def slim(row: Mapping[str, Any]) -> dict[str, Any]:
    """A row without the cells nothing downstream reads (the per-producer-cycle tables): what the readings and the
    reported tables keep in memory."""
    return {k: v for k, v in row.items() if k not in SLIM_DROP}


def _fail_text(r: Mapping[str, Any]) -> str:
    return f"{key(r)}: {r.get('check')} ({r.get('error_type')}) {str(r.get('message', ''))[:160]}"


TABLES = ("cause", "chain_timing", "fund_base", "fund_rule")  # the mechanism tables a cell can lose (D3, last para)


class Reducer:
    """D3 over the rows of a run, one row at a time (low memory: the local recompute streams `episode_rows.jsonl`);
    keeps each row's `slim` copy for the readings and the full rows of `keep` (the recompute's replay sample)."""

    def __init__(self, jobs: Sequence[Mapping[str, Any]], reference: Mapping[tuple[str, ...], Mapping[str, Any]] | None,
                 keep: set[Key] | None = None) -> None:
        self.jobs = {key(j): j for j in jobs}
        self.reference = reference
        self.keep = set(keep or ())
        self.kept: dict[Key, dict[str, Any]] = {}
        self.seen: set[Key] = set()
        self.dups: list[Key] = []
        self.foreign: list[Key] = []
        self.failures: list[str] = []
        self.horizon: list[Key] = []
        self.lacking: set[str] = set()
        self.neutral: dict[Key, list[str]] = {}
        self.ref_mismatch: list[str] = []
        self.identity: list[str] = []
        self.rule_force: list[str] = []
        self.digests: dict[tuple[str, str], set[tuple[str, str]]] = {}
        self.cells: dict[tuple[int, str, str], dict[str, list[str]]] = {}
        self.rows: list[dict[str, Any]] = []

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
            self.failures.append(_fail_text(r))
            return
        if str(r.get("horizon")) != str(job["horizon"]):
            self.horizon.append(k)
        self.rule_force += rule_force_problems(r, job)
        need = (*tr.ROW_FIELDS, *(tr.LEARNED_ROW_FIELDS if r.get("arm") == V15 else ()))
        self.lacking.update(f for f in need if r.get(f) in (None, ""))
        self.digests.setdefault((str(r["world"]), str(r["episode"])), set()).add(
            (str(r.get("demand_digest")), str(r.get("shock_digest"))))
        self._neutrality(k, r, str(job["fd_reference"]))
        from ..eval.fund_rule_trace import identity_problems

        self.identity += [f"{k}: {p}" for p in identity_problems(r)]
        self._cell_checks(int(job["size"]), r)
        if k in self.keep:
            self.kept[k] = dict(r)
        self.rows.append(slim(r))

    def _neutrality(self, k: Key, r: Mapping[str, Any], want: str) -> None:
        if r.get("fd_reference") != want:
            self.ref_mismatch.append(f"{k}: reference {r.get('fd_reference')!r}, its job {want!r}")
            return
        if want == EXP0139:
            ref = None if self.reference is None else self.reference.get(tr.key(r))
            d = [f"(no EXP-0139 row for {tr.key(r)})"] if ref is None else row_diff(r, ref)
        elif want == TWIN:
            d = list(json.loads(r.get("fd_twin_diff") or '["(no twin)"]'))
            if not d and r.get("fd_twin_sha256") != comparable_sha(r):
                d = ["(the twin's hash differs from the stored row)"]
        else:
            return
        if d:
            self.neutral[k] = d

    def _cell_checks(self, size: int, r: Mapping[str, Any]) -> None:
        from ..eval.chain_timing import timing_problems
        from ..eval.fund_rule_trace import recorder_problems
        from ..eval.fund_trace import fund_problems
        from ..eval.supply_trace import consistency

        c = self.cells.setdefault((size, str(r["arm"]), str(r[RULE_FIELD])), {t: [] for t in TABLES})
        where = str(key(r))
        c["cause"] += [f"{where}: {m}" for _, m in consistency([r])]
        c["chain_timing"] += [f"{where}: {m}" for m in timing_problems(r)]
        if str(r[RULE_FIELD]) == CUTOFF:
            c["fund_base"] += [f"{where}: {m}" for m in fund_problems(r)]
        c["fund_rule"] += [f"{where}: {m}" for m in recorder_problems(r)]

    def problems(self) -> list[str]:
        """Everything that makes the run invalid (D3.1-D3.5)."""
        p: list[str] = []
        if self.failures:
            p.append(f"{len(self.failures)} failed jobs, e.g. {self.failures[:2]}")
        if self.dups:
            p.append(f"{len(self.dups)} duplicate rows, e.g. {self.dups[:2]}")
        if self.foreign:
            p.append(f"{len(self.foreign)} rows are not jobs of this read, e.g. {self.foreign[:2]}")
        missing = sorted(set(self.jobs) - self.seen)
        if missing:
            p.append(f"{len(missing)} jobs have no row, e.g. {missing[:2]}")
        if self.horizon:
            p.append(f"{len(self.horizon)} rows of another horizon, e.g. {self.horizon[:2]}")
        if self.lacking:
            p.append(f"rows lack registered fields {sorted(self.lacking)[:5]}")
        if self.ref_mismatch:
            p.append(f"{len(self.ref_mismatch)} rows carry another reference than their job, e.g. "
                     f"{self.ref_mismatch[:2]}")
        if self.neutral:
            k = sorted(self.neutral)[0]
            kinds = {CUTOFF: 0, "twin": 0}
            for kk in self.neutral:
                kinds[CUTOFF if kk[5] == CUTOFF else "twin"] += 1
            p.append(f"{len(self.neutral)} rows differ from their reference ({kinds[CUTOFF]} cutoff rows vs EXP-0139, "
                     f"{kinds['twin']} new-rule rows vs their twin), e.g. {k} in {self.neutral[k][:5]}")
        bad = sorted(k for k, v in self.digests.items() if len(v) > 1)
        if bad:
            p.append(f"demand or shock digests differ across rules, arms or replicates on {len(bad)} world-episodes, "
                     f"e.g. {bad[:3]}")
        if self.identity:
            p.append(f"{len(self.identity)} rows miss a fund identity (D3.4), e.g. {self.identity[:2]}")
        if self.rule_force:
            p.append(f"{len(self.rule_force)} plays ran under another fund rule than their job (D3.7: a swap leaked), "
                     f"e.g. {self.rule_force[:2]}")
        return p

    def dropped(self) -> dict[str, dict[str, list[str]]]:
        """Per cell `size:arm:rule` the mechanism tables lost to an observer's own check (never validity or a
        reading); a new-rule cell's base fund tables are superseded (by design, D3)."""
        out: dict[str, dict[str, list[str]]] = {}
        for (s, a, rule), c in sorted(self.cells.items()):
            d = {t: [f"{len(v)} rows fail, e.g. {v[:2]}"] for t, v in c.items() if v}
            if d:
                out[cell_name(s, a, rule)] = d
        return out


def rule_force_problems(r: Mapping[str, Any], job: Mapping[str, Any]) -> list[str]:
    """D3.7 on one row: the rule its system ran under (read at reset) equals the job's, unset on a `cutoff` job; the
    twin's too when the job has one."""
    want = expected_in_force(str(job[RULE_FIELD]))
    p = []
    got = r.get(RULE_IN_FORCE)
    if got != want:
        p.append(f"{key(r)}: ran under {got!r}, its job {want!r}")
    if str(job.get("fd_reference")) == TWIN and not job.get("fd_copy"):
        tw = r.get(TWIN_RULE_IN_FORCE)
        if tw != want:
            p.append(f"{key(r)}: its twin ran under {tw!r}, the job {want!r}")
    return p


def cell_name(size: int, arm: str, rule: str) -> str:
    return f"{int(size)}:{arm}:{rule}"


def reduce_rows(rows: Iterator[Mapping[str, Any]] | Sequence[Mapping[str, Any]], jobs: Sequence[Mapping[str, Any]],
                reference: Mapping[tuple[str, ...], Mapping[str, Any]] | None, keep: set[Key] | None = None
                ) -> Reducer:
    red = Reducer(jobs, reference, keep)
    for r in rows:
        red.add(r)
    return red


# --- readings (D4) ---

READING_RULE = (
    "design.md D4, at 12 producers, per arm (f40_v15 decides; k5_rf5 is read by the same rules), from delivered units "
    "only. (1) Prize of a rule R against cutoff: per world the mean over its episodes x replicates of (units under R - "
    "units under cutoff), paired on the same (episode, replicate); the mean over worlds; floor = 3 standard errors over "
    "worlds (sample stdev / sqrt n): gains if the mean > floor, loses if < -floor, else level; fewer than 2 worlds: "
    "undefined. The relative prize = that mean / the mean over the same worlds of the world-mean units under cutoff. "
    "(2) Guards against the same stack under cutoff, from each row's flags (order_es_validate.row_flags: dead, run "
    "down, starved), paired per world as in (1): run-down share and starvation share are worse when the paired "
    "per-world difference (R - cutoff) is above its 3 SE floor over worlds (mean > 3 SE); deaths are worse when that "
    "paired difference is above its 3 SE floor, or when the death share (deaths / paired episodes) rises by more than "
    "0.01, whichever fires. EXP-0139's rule (worse when strictly above, producer_read._guard_ok) is reported beside it "
    "and never decides. (3) cutoff_spill: lever if it gains, its relative prize >= 0.05 and no guard is worse; minor "
    "if it gains otherwise (the failing condition named); none if level; harmful if it loses; undefined with fewer "
    "than 2 worlds. (4) What binds, from all_asks (a ceiling): funding_not_the_limit if all_asks is level or loses "
    "against cutoff; else, by all_asks - cutoff_spill (paired, same rule as (1)): split_binds if level (the spill "
    "reaches the ceiling), size_binds if it gains (asks exceed what the fund holds), overfunding_hurts if it loses "
    "(tokens beyond the fund lower deliveries); undefined only with fewer than 2 worlds. The four labels cover every "
    "case. (5) D6 by precedence, per arm (f40_v15 decides; the bar's branch beside it): harmful -> the rule stays, the "
    "side effect is diagnosed first; lever -> the fund-rule options to the user, what binds named beside it; minor or "
    "none -> by what binds: size_binds -> the emission's split and the cost of an input unit; split_binds, "
    "funding_not_the_limit or overfunding_hurts -> what producers ask for (input buying with demand visible upstream); "
    "undefined -> no branch. overfunding_hurts is also reported on its own under any reading. Every reading is "
    "diagnostic.")
REPORTED = (
    "Reported, never deciding (design.md D5): per rule, arm and size the fund tables (share spent, budgets and grants "
    "by role, asks unmet, stage-3 grants, cycles where the pool did not cover every unmet ask, tokens beyond the fund "
    "under all_asks, cut-off prices by role), EXP-0142's base fund tables on cutoff cells, raw-input orders never funded "
    "and the supplier's acceptance (chain timing by recipe level), the nine cause classes and b2 sub-causes, chain "
    "timing, the share of consumer orders completed in their placement cycle, held stock, investment rejection, the "
    "outbid table, the edge f40_v15 - k5_rf5 under each rule by EXP-0139's rule, EXP-0139's strict guard rule beside "
    "the deciding guards, overfunding_hurts on its own, "
    "per-world tables, prizes by regime and rho tercile, and everything at 42 producers.")


def _f(x: Any) -> float:
    return float(x) if x not in (None, "") else 0.0


def _rows(rows: Sequence[Mapping[str, Any]], size_of: Mapping[str, int], size: int, arm: str, rule: str
          ) -> list[Mapping[str, Any]]:
    return [r for r in rows if size_of.get(str(r["world"])) == size and r.get("arm") == arm
            and r.get(RULE_FIELD) == rule]


def prize_label(mean: float | None, se: float | None) -> str:
    if mean is None or se is None:
        return UNDEFINED
    floor = FLOOR_SE * se
    return GAINS if mean > floor else LOSES if mean < -floor else LEVEL


def paired_units(a_rows: Sequence[Mapping[str, Any]], b_rows: Sequence[Mapping[str, Any]],
                 value: Callable[[Mapping[str, Any]], float] = lambda r: _f(r.get("units"))) -> dict[str, Any]:
    """Per world the mean over its common (episode, replicate) keys of value(b) - value(a); mean and SE over worlds,
    floor 3 SE, the label; the per-world differences and the per-world mean of value(a) (the relative prize's base)."""
    a = {(str(r["world"]), str(r["episode"]), str(r["replicate"])): value(r) for r in a_rows}
    b = {(str(r["world"]), str(r["episode"]), str(r["replicate"])): value(r) for r in b_rows}
    per: dict[str, list[float]] = {}
    base: dict[str, list[float]] = {}
    for k in sorted(set(a) & set(b)):
        per.setdefault(k[0], []).append(b[k] - a[k])
        base.setdefault(k[0], []).append(a[k])
    diffs = {w: sum(v) / len(v) for w, v in sorted(per.items())}
    m, se = ir.mean_se(list(diffs.values()))
    bm = ir.mean_se([sum(v) / len(v) for _, v in sorted(base.items())])[0]
    return {"mean": m, "se": se, "floor": None if se is None else FLOOR_SE * se, "worlds": len(diffs),
            "base_mean": bm, "relative": None if m is None or not bm else m / bm, "reading": prize_label(m, se),
            "diffs": diffs}


def guard_flags(rows: Sequence[Mapping[str, Any]], arm: str) -> dict[str, Any]:
    """EXP-0139's flags of one arm's rows (`producer_read._flags`: deaths, run-down / starvation shares, holding)."""
    from .producer_read import _flags

    return _flags(list(rows), arm, {str(r["world"]) for r in rows})


def _flag_values(r: Mapping[str, Any]) -> dict[str, float]:
    """One row's guard flags by EXP-0139's definitions (`order_es_validate.row_flags`), as 0 / 1."""
    from .order_es_validate import row_flags

    d, ru, sv = row_flags(r)
    return {"deaths": float(d), "rundown_share": float(ru), "starvation_share": float(sv)}


def guard_check(rule_rows: Sequence[Mapping[str, Any]], cutoff_rows: Sequence[Mapping[str, Any]], arm: str
                ) -> dict[str, Any]:
    """D4.2 (director's ruling, 2026-11-30): per guard the paired per-world difference (R - cutoff) of the row flags
    with its 3 SE floor over worlds; run-down and starvation worse when the mean is above the floor; deaths worse when
    that fires or the death share rises by more than 0.01 (over the paired episodes), whichever fires. EXP-0139's rule
    (strictly above, `producer_read._guard_ok`) is reported beside it and never decides."""
    from .producer_read import _guard_ok

    paired: dict[str, dict[str, Any]] = {}
    for g in GUARDS:
        p = paired_units(cutoff_rows, rule_rows, lambda r, g=g: _flag_values(r)[g])
        fires = p["se"] is not None and p["mean"] is not None and p["mean"] > FLOOR_SE * p["se"]
        paired[g] = {**{k: v for k, v in p.items() if k not in ("diffs", "reading", "relative", "base_mean")},
                     "above_3se": fires}
    a = {(str(r["world"]), str(r["episode"]), str(r["replicate"])): r for r in cutoff_rows}
    b = {(str(r["world"]), str(r["episode"]), str(r["replicate"])): r for r in rule_rows}
    common = sorted(set(a) & set(b))
    n = len(common)
    share_c = sum(_flag_values(a[k])["deaths"] for k in common) / n if n else None
    share_r = sum(_flag_values(b[k])["deaths"] for k in common) / n if n else None
    rise = None if share_c is None or share_r is None else share_r - share_c
    share_fires = rise is not None and rise > DEATH_SHARE_RISE
    death = {"share_rule": share_r, "share_cutoff": share_c, "rise": rise, "episodes": n,
             "rise_line": DEATH_SHARE_RISE, "share_rise_fires": share_fires}
    why: dict[str, list[str]] = {}
    for g in GUARDS:
        if paired[g]["above_3se"]:
            why.setdefault(g, []).append("paired difference above its 3 SE floor")
    if share_fires:
        why.setdefault("deaths", []).append(f"death share rises by {rise:.4f} > {DEATH_SHARE_RISE}")
    worse = [g for g in GUARDS if g in why]
    fr_, fc = guard_flags(rule_rows, arm), guard_flags(cutoff_rows, arm)
    strict = [g for g in GUARDS if (fr_[g] or 0) > (fc[g] or 0)]
    if (not strict) != _guard_ok(fr_, fc):
        raise AssertionError("guard clauses disagree with producer_read._guard_ok")
    return {"worse": worse, "why": why, "paired_3se": paired, "deaths_share": death,
            "exp0139_rule_reported": {"worse": strict, "rule": {g: fr_[g] for g in GUARDS},
                                      "cutoff": {g: fc[g] for g in GUARDS}, "deciding": False},
            "note": GUARD_RULE_NOTE}


def spill_reading(prize: Mapping[str, Any], guards: Mapping[str, Any]) -> dict[str, Any]:
    """D4.3."""
    lab = prize["reading"]
    if lab == UNDEFINED:
        return {"reading": UNDEFINED, "failing": ["fewer than 2 worlds"]}
    if lab == LOSES:
        return {"reading": HARMFUL, "failing": []}
    if lab == LEVEL:
        return {"reading": NONE_READING, "failing": []}
    failing = []
    if prize["relative"] is None or prize["relative"] < LEVER_LINE:
        failing.append(f"relative prize {prize['relative']} < {LEVER_LINE}")
    failing += [f"guard {g} worse than under cutoff ({'; '.join(guards.get('why', {}).get(g, []))})"
                for g in guards["worse"]]
    return {"reading": MINOR if failing else LEVER, "failing": failing}


def binds_reading(all_prize: Mapping[str, Any], ceiling_gap: Mapping[str, Any]) -> dict[str, Any]:
    """D4.4."""
    if all_prize["reading"] == UNDEFINED:
        return {"reading": UNDEFINED, "note": "fewer than 2 worlds"}
    if all_prize["reading"] in (LEVEL, LOSES):
        return {"reading": FUNDING_NOT_LIMIT, "note": f"all_asks {all_prize['reading']} against cutoff"}
    g = ceiling_gap["reading"]
    if g == UNDEFINED:
        return {"reading": UNDEFINED, "note": "all_asks - cutoff_spill: fewer than 2 worlds"}
    if g == LEVEL:
        return {"reading": SPLIT_BINDS, "note": "the spill reaches the ceiling"}
    if g == GAINS:
        return {"reading": SIZE_BINDS, "note": "asks exceed what the fund holds"}
    return {"reading": OVERFUNDING_HURTS, "note": "all_asks gains over cutoff but loses to cutoff_spill: tokens beyond "
                                                  "the fund lower deliveries"}


def arm_readings(rows: Sequence[Mapping[str, Any]], size_of: Mapping[str, int], size: int, arm: str) -> dict[str, Any]:
    """D4's readings (at 12 deciding; at 42 the same quantities, reported) for one arm, from delivered units."""
    at = {r: _rows(rows, size_of, size, arm, r) for r in RULES}
    if not at[CUTOFF]:
        return {"status": NOT_PLAYED, "note": "cutoff not played"}
    out: dict[str, Any] = {"status": "read", "diagnostic": True, "prize": {}, "guards": {}}
    for r in NEW_RULES:
        if not at[r]:
            out["prize"][r] = {"reading": NOT_PLAYED}
            continue
        p = paired_units(at[CUTOFF], at[r])
        out["prize"][r] = {**{k: v for k, v in p.items() if k != "diffs"}, "rule": rule_label(r),
                           "ceiling": r == CEILING, "diagnostic": True}
        out["guards"][r] = {**guard_check(at[r], at[CUTOFF], arm), "rule": rule_label(r), "ceiling": r == CEILING}
    if at[SPILL]:
        out["cutoff_spill"] = {**spill_reading(out["prize"][SPILL], out["guards"][SPILL]), "diagnostic": True}
    else:
        out["cutoff_spill"] = {"reading": NOT_PLAYED}
    if at[SPILL] and at[ALL_ASKS]:
        gap = paired_units(at[SPILL], at[ALL_ASKS])
        out["ceiling_gap"] = {**{k: v for k, v in gap.items() if k != "diffs"},
                              "rules": f"{rule_label(ALL_ASKS)} - {SPILL}", "ceiling": True}
        out["binds"] = {**binds_reading(out["prize"][ALL_ASKS], gap), "diagnostic": True}
    else:
        out["binds"] = {"reading": NOT_PLAYED}
    return out


INPUT_BUYING, NO_BRANCH = "input_buying", "no_branch"
D6_BRANCHES = {
    HARMFUL: "the rule stays; the side effect is diagnosed first",
    LEVER: "the director brings the fund-rule options to the user (a fixed spill rule, an adaptive split, a fund agent) "
           "with an ADR, and names what binds beside it; adoption then needs rebuilt stacks, a read on fresh worlds and "
           "the user's decision on the gate's baseline",
    SIZE_BINDS: "the asks exceed the fund; the director brings the emission's split and the cost of an input unit to "
                "the user",
    INPUT_BUYING: "funding is not what limits these stacks; the located limit left is what producers ask for "
                  "(EXP-0142: the assembler's blocked inputs within budget and not ordered); the director brings input "
                  "buying with demand visible upstream to the user",
    NO_BRANCH: "undefined (fewer than 2 worlds): no branch",
}
D6_PRECEDENCE = (
    "1. cutoff_spill harmful -> harmful (diagnose the side effect first)",
    "2. cutoff_spill lever -> lever (fund-rule options to the user, what binds named beside it)",
    "3. cutoff_spill minor or none, by what binds: size_binds -> size_binds (the emission's split and input cost); "
    "split_binds, funding_not_the_limit or overfunding_hurts -> input_buying (what producers ask for)",
    "4. undefined (fewer than 2 worlds) -> no branch",
    "overfunding_hurts is also reported on its own under any reading, with the outbid and investment tables")
OVERFUNDING_NOTE = ("overfunding_hurts: tokens beyond the fund lower deliveries, so a larger fund would cost deliveries; "
                    "read it with the outbid and investment tables")


def d6_branch(r: Mapping[str, Any]) -> dict[str, Any]:
    """design.md D6 on one arm's readings, total by precedence (director's ruling, 2026-11-30)."""
    if r.get("status") != "read":
        return {"branch": None, "text": "not read"}
    sp, bi = r["cutoff_spill"]["reading"], r["binds"]["reading"]
    if NOT_PLAYED in (sp, bi):
        return {"branch": None, "text": f"not played (cutoff_spill {sp}, binds {bi}; a dry-run filter)"}
    if sp == HARMFUL:
        b = HARMFUL
    elif sp == LEVER:
        b = LEVER
    elif sp in (MINOR, NONE_READING) and bi == SIZE_BINDS:
        b = SIZE_BINDS
    elif sp in (MINOR, NONE_READING) and bi in (SPLIT_BINDS, FUNDING_NOT_LIMIT, OVERFUNDING_HURTS):
        b = INPUT_BUYING
    elif UNDEFINED in (sp, bi):
        b = NO_BRANCH
    else:  # unreachable: the labels are total
        raise AssertionError(f"D6 is total: cutoff_spill {sp!r}, binds {bi!r}")
    text = D6_BRANCHES[b] + (f" (what binds: {bi})" if b == LEVER else "")
    return {"branch": b, "text": text, "binds": bi, "candidate": b != NO_BRANCH,
            "overfunding_hurts": bi == OVERFUNDING_HURTS}


def leads_to(readings: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """D6 from f40_v15 (deciding), the bar's branch beside it and whether they disagree (D7 the first suspect);
    overfunding_hurts reported per arm on its own."""
    by = {a: d6_branch(readings[a]) if a in readings else {"branch": None, "text": "not played"} for a in ARMS}
    labels = {a: (readings.get(a, {}).get("cutoff_spill", {}).get("reading"),
                  readings.get(a, {}).get("binds", {}).get("reading")) for a in ARMS}
    disagree = labels[K5] != labels[V15] and all(readings.get(a, {}).get("status") == "read" for a in ARMS)
    over = [a for a in ARMS if labels[a][1] == OVERFUNDING_HURTS]
    return {"deciding": by[V15], "bar": by[K5], "disagree": disagree,
            "disagree_note": ("the bar and the learned stack disagree: reported as such; D7 (stacks built under "
                              "today's rule) is the first suspect") if disagree else None,
            "overfunding_hurts": over, "overfunding_note": OVERFUNDING_NOTE if over else None,
            "candidate_note": "a candidate for the director, never an adopted rule (diagnostic read)"}


# --- reported tables (D5; never deciding) ---


def chain_tables(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """`chain_timing.pool` plus the share of consumer orders completed in their placement cycle."""
    from ..eval.chain_timing import pool

    p = pool(rows)
    res = p["consumer_resolved"]
    completed = res.get("completed", {}) or {}
    lost = res.get("lost", {}) or {}
    total = sum(completed.values()) + sum(lost.values()) + float(res.get("open", 0) or 0)
    return {**p, "completed_in_placement_cycle_share": (float(completed.get("0", 0)) / total) if total else None}


def axis_cells(diffs: Mapping[str, float], cells: Mapping[str, str]) -> dict[str, Any]:
    groups: dict[str, list[float]] = {}
    for w, d in sorted(diffs.items()):
        groups.setdefault(cells[w], []).append(d)
    out = {}
    for c, v in sorted(groups.items()):
        m, se = ir.mean_se(v)
        out[c] = {"worlds": len(v), "mean": m, "se": se}
    return out


def reported_tables(rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Mapping[str, Any]],
                    dropped: Mapping[str, Mapping[str, Sequence[str]]]) -> dict[str, Any]:
    """Every reported table per size (nothing here enters `readings`). A cell whose observer check failed loses that
    observer's tables (named); a new-rule cell's base fund tables are superseded by the rule recorder's."""
    from ..eval.fund_rule_trace import fund_table, outbid_table, pool as fr_pool
    from ..eval.fund_trace import fund_tables

    size_of = {w: int(m["size"]) for w, m in meta.items()}
    out: dict[str, Any] = {}
    for s in SIZES:
        if not any(size_of.get(str(r["world"])) == s for r in rows):
            continue
        t: dict[str, Any] = {k: {} for k in ("cause", "side_effects", "chain_timing", "fund", "fund_base", "outbid",
                                              "readings", "edge", "per_world", "by_regime", "by_rho_tercile")}
        rho = {w: float(m["rho"]) for w, m in meta.items() if int(m["size"]) == s}
        terc, bounds = ir.rho_terciles(rho)
        regime = {w: str(m["regime"]) for w, m in meta.items() if int(m["size"]) == s}
        for a in ARMS:
            for k in t:
                if k != "edge":
                    t[k][a] = {}
            for rule in RULES:
                r = _rows(rows, size_of, s, a, rule)
                if not r:
                    continue
                lab = rule_label(rule)
                d = dropped.get(cell_name(s, a, rule), {})
                t["side_effects"][a][lab] = st.side_effects(r)
                t["cause"][a][lab] = ({"dropped": d["cause"]} if "cause" in d
                                      else st.cause_reading(r, f"{s}|{a}|{rule}"))
                t["chain_timing"][a][lab] = ({"dropped": d["chain_timing"]} if "chain_timing" in d
                                             else chain_tables(r))
                if rule != CUTOFF:
                    t["fund_base"][a][lab] = {"superseded": "EXP-0142's stage-1 identity does not hold under a new "
                                                            "rule by design (design.md D3); see fund"}
                elif "fund_base" in d:
                    t["fund_base"][a][lab] = {"dropped": d["fund_base"]}
                else:
                    t["fund_base"][a][lab] = fund_tables(r)
                if "fund_rule" in d:
                    t["fund"][a][lab] = {"dropped": d["fund_rule"]}
                    t["outbid"][a][lab] = {"dropped": d["fund_rule"]}
                else:
                    acc = fr_pool(r)
                    t["fund"][a][lab] = fund_table(acc, rule)
                    t["outbid"][a][lab] = outbid_table(acc, rule)
            rd = arm_readings(rows, size_of, s, a)
            t["readings"][a] = rd if s != DECIDING_SIZE else {"see": "readings (deciding)"}
            # per world and by axis (the prizes' per-world differences)
            at = {rule: _rows(rows, size_of, s, a, rule) for rule in RULES}
            played = sorted({str(x["world"]) for rule in RULES for x in at[rule]})
            units = {rule: ir.world_means(at[rule], played) for rule in RULES if at[rule]}
            prizes = {rule: paired_units(at[CUTOFF], at[rule])["diffs"] for rule in NEW_RULES
                      if at[rule] and at[CUTOFF]}
            t["per_world"][a] = {w: {"rho": rho[w], "regime": regime[w], "rho_tercile": terc[w],
                                     "units": {rule_label(rule): units[rule].get(w, {}).get(a) for rule in units},
                                     "prize": {rule_label(rule): p.get(w) for rule, p in prizes.items()}}
                                 for w in played}
            t["by_regime"][a] = {rule_label(rule): axis_cells(p, regime) for rule, p in prizes.items()}
            t["by_rho_tercile"][a] = {rule_label(rule): axis_cells(p, terc) for rule, p in prizes.items()}
        t["rho_tercile_upper"] = bounds
        for rule in RULES:  # the edge f40_v15 - k5_rf5 under each rule, by EXP-0139's rule
            r = [x for x in rows if size_of.get(str(x["world"])) == s and x.get(RULE_FIELD) == rule]
            if not any(x["arm"] == V15 for x in r) or not any(x["arm"] == K5 for x in r):
                continue
            wm = ir.world_means(r, sorted(rho))
            t["edge"][rule_label(rule)] = ir.arm_reading(ir.gap_stats(ir.paired_gaps(wm, V15, K5)),
                                                         guard_flags([x for x in r if x["arm"] == V15], V15),
                                                         guard_flags([x for x in r if x["arm"] == K5], K5))
        out[str(s)] = t
    return out


def build_reading(rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Mapping[str, Any]],
                  dropped: Mapping[str, Mapping[str, Sequence[str]]], arms: Sequence[str] | None = None
                  ) -> dict[str, Any]:
    size_of = {w: int(m["size"]) for w, m in meta.items()}
    readings: dict[str, Any] = {}
    for a in ARMS:
        if arms is not None and a not in arms:
            readings[a] = {"status": NOT_PLAYED}
        else:
            readings[a] = arm_readings(rows, size_of, DECIDING_SIZE, a)
    return {"readings": readings, "leads_to": leads_to(readings),
            "reported": reported_tables(rows, meta, dropped)}


def reading_doc(pins: Mapping[str, Any], problems: Sequence[str], dropped: Mapping[str, Any],
                rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Mapping[str, Any]] | None) -> dict[str, Any]:
    filt = dict(pins.get("filters") or {})
    doc: dict[str, Any] = {"format": READING_FORMAT, "dry_run": bool(pins.get("dry_run")),
                           "note": "dry run: not a reading" if pins.get("dry_run") else None,
                           "diagnostic": True, "diagnostic_note": DIAGNOSTIC, "ceiling": CEILING,
                           "ceiling_note": CEILING_NOTE, "outbid_note": OUTBID_NOTE, "not_rebuilt": NOT_REBUILT,
                           "plan": pins.get("plan"), "neutrality": pins.get("neutrality"), "paths": dict(PATHS),
                           "rules": [rule_label(r) for r in RULES], "deciding": {"arm": DECIDING_ARM,
                                                                                 "rule": DECIDING_RULE,
                                                                                 "size": DECIDING_SIZE},
                           "rule": READING_RULE, "reported_note": REPORTED, "rows": len(rows),
                           "dropped_tables": dict(dropped), "invalid": list(problems)}
    if problems or meta is None:
        return {**doc, "reading": INVALID}
    return {**doc, "reading": "valid", **build_reading(rows, meta, dropped, filt.get("arms"))}


# --- RESULT.md skeleton ---

RESULT_MARKER = ("<!-- m6_fund_rule skeleton: the driver rewrites this file while this line is here; delete the line "
                 "once you edit it -->")
_fmt = ir._fmt


def investment_landing(ob: Mapping[str, Any]) -> list[str]:
    """The supplier roles where investment bids actually land (accepted, displaced or no-fit there), in role order."""
    return [r for r in ("raw", "intermediate", "final")
            if any(float(ob[r]["investment"][k] or 0) > 0 for k in ("accepted_bids", "displaced_bids", "no_fit_bids"))]


def result_skeleton(reading: Mapping[str, Any]) -> str:
    L = [RESULT_MARKER, "# EXP-NNNN: what the fund's split is worth in delivered units (add-fund-rule-diagnostic)", ""]
    if reading.get("dry_run"):
        L += ["**Dry run: not a reading.**", ""]
    L += ["## Question", "",
          "On EXP-0139's worlds at TTL 2 and 12 producers, how many more consumer units does each stack deliver when "
          "the tokens nobody was granted fill the unmet asks (cutoff_spill), and does the split or the fund's size "
          "bind (all_asks, a ceiling)? (design.md D4)", "",
          "## Cautions", "", f"- {DIAGNOSTIC}", f"- {CEILING_NOTE}", f"- {OUTBID_NOTE}", f"- {NOT_REBUILT}", "",
          "## Result (plain English)", "", "TODO (task 2.1).", ""]
    if reading.get("reading") == INVALID:
        return "\n".join(L + ["## Reading", "", "**invalid**: no reading.", "",
                              *[f"- {p}" for p in reading["invalid"]], ""])
    L += ["## Readings (deciding: D4, 12 producers; diagnostic)", "", reading["rule"], "",
          "| arm | prize cutoff_spill (mean, floor, relative) | prize all_asks (ceiling) | guards worse (spill) | "
          "cutoff_spill | binds (from all_asks, a ceiling) |", "|---|---|---|---|---|---|"]
    for a in ARMS:
        x = reading["readings"].get(a, {})
        if x.get("status") != "read":
            L.append(f"| {a} | {x.get('status')} | – | – | – | – |")
            continue

        def pz(r: str) -> str:
            p = x["prize"].get(r, {})
            return (f"{p.get('reading')} ({_fmt(p.get('mean'), 1)}, {_fmt(p.get('floor'), 1)}, "
                    f"{_fmt(p.get('relative'), 3)})")

        sp = x["cutoff_spill"]
        L.append(f"| {a} | {pz(SPILL)} | {pz(ALL_ASKS)} | "
                 f"{', '.join(x['guards'].get(SPILL, {}).get('worse', [])) or 'none'} | {sp['reading']}"
                 + (f" ({'; '.join(sp.get('failing') or [])})" if sp.get("failing") else "")
                 + f" | {x['binds']['reading']} |")
    L += ["", GUARD_RULE_NOTE, ""]
    lt = reading["leads_to"]
    L += ["## What it leads to (design.md D6, by precedence; a candidate, never an adopted rule)", "",
          f"- f40_v15 (deciding): {lt['deciding'].get('branch')}: {lt['deciding']['text']}",
          f"- k5_rf5 (the bar): {lt['bar'].get('branch')}: {lt['bar']['text']}"]
    if lt.get("disagree"):
        L.append(f"- {lt['disagree_note']}")
    if lt.get("overfunding_hurts"):
        L.append(f"- overfunding_hurts for {', '.join(lt['overfunding_hurts'])}: {lt['overfunding_note']}")
    L += ["", "## Delivered units, guards and fund per rule (reported)", "",
          "| size | arm | rule | units / episode | fill | deaths | run-down | starvation | fund spent | unmet after "
          "rule | pool short | beyond fund |", "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s, t in sorted(reading["reported"].items(), key=lambda kv: int(kv[0])):
        for a in ARMS:
            for rule in RULES:
                lab = rule_label(rule)
                se_ = t["side_effects"].get(a, {}).get(lab)
                if not se_:
                    continue
                fu = t["fund"].get(a, {}).get(lab, {})
                fd, ak = fu.get("fund", {}), fu.get("asks", {})
                L.append(f"| {s} | {a} | {lab} | {_fmt(se_.get('units_per_episode'), 1)} | {_fmt(se_.get('fill'), 3)} | "
                         f"{_fmt(se_.get('deaths'), 3)} | {_fmt(se_.get('rundown'), 3)} | "
                         f"{_fmt(se_.get('starvation'), 3)} | {_fmt(fd.get('spent_share'), 3)} | "
                         f"{_fmt(ak.get('unmet_share_after'), 3)} | {_fmt(ak.get('pool_short_share'), 3)} | "
                         f"{_fmt(fd.get('beyond_fund'), 0)} |")
    L += ["", "## Outbidding at the supplier's auction (reported; investment displaced at the supplier role where "
          "investment bids actually land (raw if all go to raw), next to the run-down guard)", "",
          "| size | arm | rule | input accepted price | investment bids land at | investment displaced there (all "
          "roles) | of which below an input bid there (all roles) | run-down |",
          "|---:|---|---|---:|---|---:|---:|---:|"]
    for s, t in sorted(reading["reported"].items(), key=lambda kv: int(kv[0])):
        for a in ARMS:
            for rule in RULES:
                lab = rule_label(rule)
                ob = t["outbid"].get(a, {}).get(lab)
                if not ob or "dropped" in ob:
                    continue
                roles = ("raw", "intermediate", "final")
                land = investment_landing(ob)
                inp = [ob[r]["input"]["accepted_mean_price"] for r in roles]
                there_d = sum(ob[r]["investment"]["displaced_bids"] for r in land)
                there_b = sum(ob[r]["investment"]["displaced_below_input_bids"] for r in land)
                alld = sum(ob[r]["investment"]["displaced_bids"] for r in roles)
                allb = sum(ob[r]["investment"]["displaced_below_input_bids"] for r in roles)
                se_ = t["side_effects"].get(a, {}).get(lab, {})
                L.append(f"| {s} | {a} | {lab} | {' / '.join(_fmt(x, 2) for x in inp)} | "
                         f"{' + '.join(land) or 'no investment bid'} | {_fmt(there_d, 0)} ({_fmt(alld, 0)}) | "
                         f"{_fmt(there_b, 0)} ({_fmt(allb, 0)}) | {_fmt(se_.get('rundown'), 3)} |")
    L += ["", "(input accepted price: raw / intermediate / final suppliers)", "",
          "## Mechanism (reported)", "", "TODO (task 2.1): who gets the fund, raw orders never funded, supplier "
          "acceptance, causes, deliveries from stock, held stock, investment rejection; 42 producers.", ""]
    if reading.get("dropped_tables"):
        L += ["## Tables dropped by an observer's own check (never validity or a reading)", "",
              *[f"- {c}: {', '.join(sorted(d))}" for c, d in reading["dropped_tables"].items()], ""]
    L += ["## Conclusions", "", "TODO (task 2.1).", ""]
    return "\n".join(L)


def _finish(out: Path, problems: Sequence[str], dropped: Mapping[str, Any], rows: Sequence[Mapping[str, Any]],
            meta: Mapping[str, Mapping[str, Any]] | None, log: Callable[[str], None]) -> int:
    pins = json.loads((out / RUN_FILE).read_text())
    doc = ir._canon_json(reading_doc(pins, problems, dropped, rows, meta))
    ir._write_atomic(out / READING_FILE, json.dumps(doc, indent=1, sort_keys=True) + "\n")
    path = out / "RESULT.md"
    if not path.exists() or RESULT_MARKER in path.read_text().splitlines()[:1]:
        ir._write_atomic(path, result_skeleton(doc))
    if problems:
        log(f"[fund_rule] invalid: {list(problems)[:3]}")
        return INVALID_EXIT
    log(f"[fund_rule] done: {len(rows)} rows, readings "
        f"{json.dumps({a: (v.get('cutoff_spill', {}).get('reading'), v.get('binds', {}).get('reading')) for a, v in doc['readings'].items()})}")
    return 0


# --- refusals ---


def prereg_problems() -> list[str]:
    """A real timing, size or run needs the pinned v33 (task 1.3)."""
    if not PREREG_V33_SHA256:
        return ["no pinned m6_prereg_v33.json (task 1.3: freeze and pin it)"]
    if sr._sha(PREREG_V33_PATH) != PREREG_V33_SHA256:
        return ["m6_prereg_v33.json does not match its pinned SHA-256"]
    doc = json.loads(PREREG_V33_PATH.read_text())
    if doc.get("format") != PREREG_FORMAT:
        return [f"m6_prereg_v33.json is not a {PREREG_FORMAT} document"]
    diff = ir.prereg_diff(doc, json.loads(json.dumps(registered_prereg_v33())))
    return [f"the v33 pre-registration differs from the code in {diff}"] if diff else []


def real_problems(exp0139: str | Path, turn_models: str, start_models: str, source_commit: str,
                  filters: Mapping[str, Any]) -> list[str]:
    """Every real-run refusal: the pin, the EXP-0139 input hashes, the checkpoints, the source commit, a host that is
    not x86, a filter."""
    p = (prereg_problems() + earlier_pin_problems() + sr.input_problems(exp0139)
         + tr.checkpoint_problems(turn_models, start_models) + ir.commit_problems(source_commit) + arch_problems())
    set_ = sorted(k for k, v in filters.items() if v is not None)
    return p + ([f"a filter is set ({set_})"] if set_ else [])


def earlier_pin_problems() -> list[str]:
    """v32 (the observers this read runs on, by import) still on its pin and equal to its code."""
    return [f"v32: {x}" for x in st.prereg_problems()]


def _filters(**kw: Any) -> dict[str, Any]:
    return st._filters(**kw)


# --- --mode run ---


def job_fingerprint() -> str:
    """Job construction, the rule switch, the observer seam and the cells (with the TTL read's job fingerprint and
    EXP-0142's observer fingerprints): a resume needs the same."""
    return ir._sources([read_jobs, planned, _ruled, _copy_bound, _observed, play_rule_job, comparable, row_diff,
                        comparable_sha, _stamp]) + ":" + tr.job_fingerprint() + ":" + st.observer_fingerprint() + ":" \
        + st.chain_timing_fingerprint() + ":" + st.fund_trace_fingerprint() + ":" + rule_fingerprint()


def rule_fingerprint() -> str:
    """The rule path (domain/system.py's copy and stage 3, Order.top_up, the setting) and `eval/fund_rule_trace.py`
    whole."""
    from ..domain import config as dc
    from ..domain import order as do
    from ..domain import system as ds
    from ..eval import fund_rule_trace as frt

    code = ir._sources([ds.FundGrant, ds.distribute_by_fund_rule, ds._grant, ds.System._start_ordering_by_rule,
                        ds.System.__init__, do.Order.top_up, dc.Configuration.__post_init__,
                        dc.Configuration.validate])
    consts = json.dumps({"FUND_RULES": list(dc.FUND_RULES), "DEFAULT_FUND_RULE": dc.DEFAULT_FUND_RULE})
    return hashlib.sha256(f"{hashlib.sha256(Path(frt.__file__).read_bytes()).hexdigest()}:{code}:{consts}".encode()
                          ).hexdigest()


def run(out_dir: str | Path, *, exp0139: str | Path, turn_models: str, start_models: str, workers: int = 1,
        source_commit: str = "", dry_run: bool = False, sizes_path: str | Path | None = None,
        worlds: Mapping[int, int] | None = None, horizon: int | None = None, episodes: int | None = None,
        replicates: Sequence[int] | None = None, arms: Sequence[str] | None = None, rules: Sequence[str] | None = None,
        job_fn: JobFn = play_rule_job, segment_rows: int = 0, log: Callable[[str], None] = print) -> int:
    """The read end to end, resumable on the same `out_dir`: the replays in segments, then validity (D3, streamed from
    `episode_rows.jsonl`) and the readings (D4). Exit 0, 2 (invalid), 3 (sizes.json says no run)."""
    filters = _filters(worlds=worlds, horizon=horizon, episodes=episodes, replicates=replicates, arms=arms,
                       rules=rules)
    sizes_doc = json.loads(Path(sizes_path).read_text()) if sizes_path else None
    if not dry_run:
        p = real_problems(exp0139, turn_models, start_models, source_commit, filters)
        p += (["a real run needs --sizes (sizes.json from --mode size)"] if sizes_doc is None
              else sizes_problems(sizes_doc))
        ir.refuse(p)
    elif sr.input_problems(exp0139):
        raise ValueError("; ".join(sr.input_problems(exp0139)))
    if sizes_doc is not None and not sizes_doc.get("run"):
        log(f"[fund_rule] sizes.json says the read must not run: {sizes_doc.get('reason')}")
        return SIZE_EXIT
    out, src = Path(out_dir), Path(exp0139)
    doc = sr.load_selection(src / SELECTION_FILE)
    plan = Plan.from_dict(sizes_doc["plan"]) if sizes_doc is not None else Plan()
    sizes = tuple(sorted(worlds)) if worlds is not None else SIZES
    horizons = {s: horizon for s in SIZES} if horizon is not None else dict(HORIZONS)
    mode = TWIN if horizon is not None and any(horizon != HORIZONS[s] for s in sizes) else EXP0139
    pins = json.loads(json.dumps({
        "format": RUN_FORMAT, "dry_run": dry_run, "source_commit": source_commit, "prereg": PREREG_V33_SHA256,
        "job_fingerprint": job_fingerprint() if job_fn is play_rule_job else f"injected:{job_fn.__name__}",
        "plan": plan.to_dict(), "neutrality": mode, "host_arch": sr.host_arch(),
        "inputs_sha256": {SELECTION_FILE: sr.SELECTION_SHA256, LOCK_FILE: sr.LOCK_SHA256,
                          REFERENCE_FILE: sr.REFERENCE_ROWS_SHA256},
        "sizes_sha256": sr._sha(Path(sizes_path)) if sizes_path else None,
        "turn_models": str(turn_models), "start_models": str(start_models), "filters": filters}))
    run_path = out / RUN_FILE
    if run_path.exists():
        bad = ir.resume_problems(json.loads(run_path.read_text()), pins)
        if bad:
            raise ValueError("; ".join(bad))
        log(f"[fund_rule] resume in {out}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        ir._write_atomic(run_path, json.dumps({**pins, "started": time.time()}, indent=1, sort_keys=True) + "\n")
    for name in (SELECTION_FILE, LOCK_FILE):
        (out / name).write_bytes((src / name).read_bytes())
    jobs = read_jobs(doc, out / SELECTION_FILE, plan, horizons, turn_models, start_models, worlds=worlds,
                     episodes=episodes, replicates=replicates, arms=arms, rules=rules, all_twin=mode == TWIN)
    rows = ir.load_segments(out, READ_SEGMENT)
    keys = [key(r) for r in rows]
    if len(set(keys)) != len(keys) or set(keys) - {key(j) for j in jobs}:
        raise ValueError("resume: saved rows are doubled or not jobs of this read")
    done = set(keys)
    left = [j for j in jobs if key(j) not in done]
    log(f"[fund_rule] jobs: {len(jobs)} ({sum(j['fd_reference'] == TWIN for j in jobs)} with a twin; {len(done)} "
        f"saved, {len(left)} to play), neutrality {mode}")
    with ir.WorkerPool(job_fn, workers, out / LIVE_FILE) as wp:
        rows += wp.stream(left, lambda rs: ir.save_segment(out, READ_SEGMENT, rs),
                          segment_rows or max(8, 4 * max(1, workers)), stamp=True)
    rows = sorted(rows, key=key)
    ir._write_atomic(out / ROWS_FILE, ir._jsonl(rows))
    del rows
    reference = load_reference(src / REFERENCE_FILE) if mode == EXP0139 else None
    red = reduce_rows(iter_rows(out / ROWS_FILE), jobs, reference)
    return _finish(out, red.problems(), red.dropped(), red.rows, sr.world_meta(doc), log)


# --- --mode recompute (streaming) ---


def recompute_keys(jobs: Sequence[Mapping[str, Any]]) -> set[Key]:
    """The replay sample: per (size, rule) in RECOMPUTE_SAMPLE and arm, the first n job keys in sha256(salt|key)
    order (settled in notes/1.2.md)."""
    out: set[Key] = set()
    for (s, rule), n in RECOMPUTE_SAMPLE.items():
        for a in ARMS:
            cand = [key(j) for j in jobs if int(j["size"]) == s and j["arm"] == a and j[RULE_FIELD] == rule]
            cand.sort(key=lambda k: hashlib.sha256("|".join([RECOMPUTE_SALT, *k]).encode()).hexdigest())
            out.update(cand[:n])
    return out


def replay_problems(kept: Mapping[Key, Mapping[str, Any]], jobs: Sequence[Mapping[str, Any]], workers: int,
                    job_fn: JobFn) -> tuple[list[str], int]:
    by = {key(j): j for j in jobs}
    if not kept:
        return [], 0
    if sr.host_arch() not in X86:
        return [f"replay sample: host {sr.host_arch()!r} is not x86, the learned rows would differ"], 0
    with ir.WorkerPool(job_fn, workers) as wp:
        again = wp([by[k] for k in sorted(kept)])
    skip = (*TWIN_EXCLUDE, "fd_play_seconds", "fd_twin_seconds")
    p = []
    for a in again:
        r = kept.get(key(a))
        d = sorted(k for k in set(a) | set(r or {}) if k not in skip and (r or {}).get(k) != a.get(k))
        if r is None or d:
            p.append(f"replay {key(a)} differs in {d[:5]}")
    return p, len(again)


def recompute(out_dir: str | Path, *, exp0139: str | Path, turn_models: str = "", start_models: str = "",
              workers: int = 1, job_fn: JobFn = play_rule_job, log: Callable[[str], None] = print) -> int:
    """`--mode recompute`: rebuild `reading.json` from `episode_rows.jsonl`, streamed one row at a time (validity
    re-checked against EXP-0139's TTL-2 rows and the twins' hashes), and replay the registered sample. MATCH 0;
    MISMATCH or invalid 2."""
    out = Path(out_dir)
    recorded = json.loads((out / READING_FILE).read_text())
    pins = json.loads((out / RUN_FILE).read_text())
    problems: list[str] = []
    meta = None
    red: Reducer | None = None
    jobs: list[dict[str, Any]] = []
    try:
        doc = sr.load_selection(out / SELECTION_FILE)
        meta = sr.world_meta(doc)
        f = dict(pins.get("filters") or {})
        worlds = {int(s): int(n) for s, n in f["worlds"]} if f.get("worlds") else None
        horizons = {s: int(f["horizon"]) for s in SIZES} if f.get("horizon") else dict(HORIZONS)
        tm, sm = turn_models or pins["turn_models"], start_models or pins["start_models"]
        jobs = read_jobs(doc, out / SELECTION_FILE, Plan.from_dict(pins["plan"]), horizons, tm, sm, worlds=worlds,
                         episodes=f.get("episodes"), replicates=f.get("replicates"), arms=f.get("arms"),
                         rules=f.get("rules"), all_twin=pins["neutrality"] == TWIN)
        if not pins.get("dry_run"):
            problems += sr.input_problems(exp0139)
        reference = load_reference(Path(exp0139) / REFERENCE_FILE) if pins["neutrality"] == EXP0139 else None
        red = reduce_rows(iter_rows(out / ROWS_FILE), jobs, reference, recompute_keys(jobs))
        problems += red.problems()
    except (ValueError, OSError, KeyError) as exc:
        problems.append(f"recompute: {exc}")
    rebuilt = ir._canon_json(reading_doc(pins, problems, red.dropped() if red else {}, red.rows if red else [], meta))
    if recorded.get("reading") == INVALID or rebuilt.get("reading") == INVALID:
        log(f"[fund_rule] recompute: invalid (recorded {recorded.get('invalid')}, rebuilt {rebuilt.get('invalid')})")
        return INVALID_EXIT
    assert red is not None
    rp, n = replay_problems(red.kept, jobs, workers, job_fn)
    diff = sorted(k for k in set(rebuilt) | set(recorded) if rebuilt.get(k) != recorded.get(k))
    if diff or rp:
        log(f"[fund_rule] recompute: MISMATCH in {diff} {rp[:3]}")
        return INVALID_EXIT
    log(f"[fund_rule] recompute: MATCH ({n} jobs replayed)")
    return 0


# --- --mode timing ---


def timing_jobs(doc: Mapping[str, Any], selection_path: str | Path, horizons: Mapping[int, int], turn_models: str,
                start_models: str, sizes: Sequence[int] = SIZES, all_twin: bool = False) -> list[dict[str, Any]]:
    """sizing.md step 1: per size and arm the first kept world's first episode, replicate 0, under each rule (cutoff
    against EXP-0139, the new rules with their twins); plus D3.6: per size and arm that world-episode once more under
    cutoff with the copy bound (`fd_copy`)."""
    out = []
    for s in sizes:
        js = read_jobs(doc, selection_path, Plan(), horizons, turn_models, start_models, worlds={s: 1}, episodes=1,
                       replicates=[0], all_twin=all_twin)
        out += js
        out += [{**j, "fd_copy": True, "fd_reference": TWIN if all_twin else EXP0139} for j in js
                if j[RULE_FIELD] == CUTOFF]
    return out


def copy_problems(rows: Sequence[Mapping[str, Any]], reference: Mapping[tuple[str, ...], Mapping[str, Any]] | None
                  ) -> tuple[list[str], list[dict[str, Any]]]:
    """D3.6 on the copy rows: each equals its EXP-0139 TTL-2 row (or, off the registered horizon, its pinned play);
    returns (problems, the per-row record for timing.json)."""
    p, rec = [], []
    for r in rows:
        if ir.is_failure(r):
            p.append(f"copy check: {_fail_text(r)}")
            rec.append({"key": list(key(r)), "failed": True})
            continue
        if reference is not None:
            ref = reference.get(tr.key(r))
            d = [f"(no EXP-0139 row for {tr.key(r)})"] if ref is None else row_diff(r, ref)
        else:
            d = list(json.loads(r.get("fd_copy_diff") or '["(no pinned play)"]'))
        rec.append({"key": list(key(r)), "diff": d, "seconds": _f(r.get("fd_play_seconds")),
                    "units": r.get("units"), "against": EXP0139 if reference is not None else "pinned play",
                    RULE_IN_FORCE: r.get(RULE_IN_FORCE)})
        if d:
            p.append(f"copy check (D3.6): {key(r)} differs in {d[:5]}")
        if r.get(RULE_IN_FORCE) != UNSET:
            p.append(f"copy check (D3.7): {key(r)} ran under {r.get(RULE_IN_FORCE)!r}, not unset")
    return p, rec


def run_timing(out_dir: str | Path, *, exp0139: str | Path, turn_models: str, start_models: str, workers: int = 1,
               source_commit: str = "", dry_run: bool = False, horizon: int | None = None,
               sizes: Sequence[int] | None = None, job_fn: JobFn = play_rule_job,
               log: Callable[[str], None] = print) -> int:
    """`timing.json`: per size, arm and rule the observed and the plain seconds, the timed rows checked (D3.1, D3.2,
    D3.4), and D3.6's copy rows; any problem: exit 2 (no run follows)."""
    filters = _filters(horizon=horizon, sizes=sizes)
    if not dry_run:
        ir.refuse(real_problems(exp0139, turn_models, start_models, source_commit, filters))
    elif sr.input_problems(exp0139):
        raise ValueError("; ".join(sr.input_problems(exp0139)))
    out, src = Path(out_dir), Path(exp0139)
    out.mkdir(parents=True, exist_ok=True)
    doc = sr.load_selection(src / SELECTION_FILE)
    sz = tuple(sorted(sizes)) if sizes else SIZES
    horizons = {s: horizon for s in SIZES} if horizon is not None else dict(HORIZONS)
    off = horizon is not None and any(horizon != HORIZONS[s] for s in sz)
    jobs = timing_jobs(doc, src / SELECTION_FILE, horizons, turn_models, start_models, sz, all_twin=off)
    t0 = time.perf_counter()
    with ir.WorkerPool(job_fn, workers) as wp:
        rows = wp(jobs)
    wall = time.perf_counter() - t0
    reference = None if off else load_reference(src / REFERENCE_FILE)
    copies = [r for r in rows if r.get("fd_copy") == "true"]
    plays = [r for r in rows if r.get("fd_copy") != "true"]
    red = reduce_rows(plays, [j for j in jobs if not j.get("fd_copy")], reference)
    problems = red.problems()
    cp, crec = copy_problems(copies, reference)
    problems += cp
    meta = sr.world_meta(doc)
    seconds: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for r in plays:
        if ir.is_failure(r):
            continue
        seconds.setdefault(str(meta[str(r["world"])]["size"]), {}).setdefault(str(r["arm"]), {})[
            str(r[RULE_FIELD])] = {"observed": _f(r.get("fd_play_seconds")), "plain": _f(r.get("fd_twin_seconds"))}
    missing = [f"{j['size']}/{j['arm']}/{j[RULE_FIELD]}" for j in jobs if not j.get("fd_copy")
               and str(j[RULE_FIELD]) not in seconds.get(str(j["size"]), {}).get(str(j["arm"]), {})]
    if missing:
        problems.append(f"no timing for {missing}")
    tdoc = {"format": TIMING_FORMAT, "dry_run": dry_run, "source_commit": source_commit, "prereg": PREREG_V33_SHA256,
            "host_arch": sr.host_arch(), "workers": int(workers), "cpu_count": os.cpu_count(),
            "horizons": {str(s): int(horizons[s]) for s in sz}, "seconds": seconds, "wall_seconds": wall,
            "jobs": len(jobs), "copy_check": crec, "dropped_tables": red.dropped(),
            "beyond_k": {"/".join(key(r)[3:]): r.get("beyond_k") for r in plays if not ir.is_failure(r)},
            "invalid": problems}
    ir._write_atomic(out / "timing.json", tr.timing_text(tdoc))
    log(f"[fund_rule] timing {json.dumps(seconds)} copy {[c.get('diff') for c in crec]} {problems}")
    return INVALID_EXIT if problems else 0


# --- --mode size (sizing.md's rule) ---


@dataclass
class SizeConfig:
    """sizing.md's numbers (frozen into v33 by task 1.3)."""

    tranche_vcpu_h: float = 25.0
    stop_factor: float = 1.5
    workers: int = 8  # ccx33
    setup_seconds: float = 145.0  # the measured ccx33 worker life outside the job (v30-v32's value)


def estimate(timing: Mapping[str, Any], plan: Plan, cfg: SizeConfig) -> dict[str, Any]:
    """Every job of the plan at its measured cost (observed + the twin's plain seconds where it has one); wall =
    max(CPU-s / workers, the longest job); billed = (wall + setup) x workers / 3600."""
    cpu: dict[str, float] = {}
    count: dict[str, int] = {}
    longest = 0.0
    untimed = [s for s in plan.sizes if str(s) not in timing["seconds"]]
    if untimed and not timing.get("dry_run"):
        raise ValueError(f"timing.json has no seconds at {untimed} producers")
    for s in SIZES:
        if s in untimed:
            continue
        for i in range(KEPT[s]):
            for _ep in range(EPISODES_PER_WORLD):
                for rep in REPLICATES_AT[s]:
                    for a in ARMS:
                        for rule in RULES:
                            ref = planned(plan, s, i, rule, rep)
                            if ref is None:
                                continue
                            sec = timing["seconds"][str(s)][a][rule]
                            c = float(sec["observed"]) + (float(sec["plain"]) if ref == TWIN else 0.0)
                            k = f"{s}/{a}/{rule}"
                            cpu[k] = cpu.get(k, 0.0) + c
                            count[k] = count.get(k, 0) + 1 + (ref == TWIN)
                            longest = max(longest, c)
    w = max(1, cfg.workers)
    total = sum(cpu.values())
    wall = max(total / w, longest)
    return {"cpu_seconds": dict(sorted(cpu.items())), "episodes": dict(sorted(count.items())),
            "cpu_seconds_total": total, "wall_seconds": wall, "longest_job_seconds": longest,
            "billed_vcpu_h": (wall + cfg.setup_seconds) * w / 3600.0, "untimed_sizes": untimed}


def size_rule(timing: Mapping[str, Any], billed_so_far: float, cfg: SizeConfig | None = None) -> dict[str, Any]:
    """sizing.md: the run starts if 1.5 x estimate <= 25 - billed so far; cut `42:twins`, then `42:whole`; below the
    floor (12 producers whole with its twins), or an invalid timing: no run."""
    cfg = SizeConfig() if cfg is None else cfg
    limit = (cfg.tranche_vcpu_h - billed_so_far) / cfg.stop_factor
    plan = Plan()
    default = estimate(timing, plan, cfg)
    cuts: list[str] = []
    for name in SIZE_CUTS:
        if estimate(timing, plan, cfg)["billed_vcpu_h"] <= limit:
            break
        plan = apply_cut(plan, name)
        cuts.append(name)
    est = estimate(timing, plan, cfg)
    timing_ok = not timing.get("invalid")
    run_ = timing_ok and est["billed_vcpu_h"] <= limit
    reason = (None if run_ else "timing.json is invalid" if not timing_ok
              else f"the estimate at the floor ({est['billed_vcpu_h']:.2f} vCPU-h) does not fit the limit "
                   f"{limit:.2f} vCPU-h")
    return {"format": SIZES_FORMAT, "run": run_, "limit_vcpu_h": limit, "billed_so_far": billed_so_far,
            "cuts": cuts, "estimate": est, "default_estimate": default, "plan": plan.to_dict(),
            "floor": floor_plan().to_dict(), "config": json.loads(json.dumps(asdict(cfg))),
            "stop_vcpu_h": min(cfg.stop_factor * est["billed_vcpu_h"], cfg.tranche_vcpu_h - billed_so_far),
            "reason": reason}


def sizes_problems(sizes_doc: Mapping[str, Any]) -> list[str]:
    """A real sizes.json: real, sized under the pinned v33, its embedded timing real and under the pin and hashing to
    `timing_sha256`, and the rule re-run on it giving the same run and plan."""
    if sizes_doc.get("format") != SIZES_FORMAT or sizes_doc.get("dry_run") is not False:
        return ["--sizes is not a real sizes.json"]
    timing = sizes_doc.get("timing")
    if not isinstance(timing, Mapping) or "billed_so_far" not in sizes_doc:
        return ["--sizes embeds no timing (re-run --mode size)"]
    p = []
    if not PREREG_V33_SHA256 or sizes_doc.get("prereg") != PREREG_V33_SHA256:
        p.append("--sizes was not sized under the pinned v33")
    if timing.get("format") != TIMING_FORMAT or timing.get("dry_run") is not False:
        p.append("--sizes embeds a timing that is not a real timing.json")
    if not PREREG_V33_SHA256 or timing.get("prereg") != PREREG_V33_SHA256:
        p.append("--sizes embeds a timing not timed under the pinned v33")
    if sizes_doc.get("timing_sha256") != hashlib.sha256(tr.timing_text(timing).encode()).hexdigest():
        p.append("--sizes: the embedded timing's SHA-256 differs from the recorded timing_sha256")
    if p:
        return p
    try:
        again = size_rule(timing, float(sizes_doc["billed_so_far"]))
    except (ValueError, KeyError) as exc:
        return [f"--sizes: the size rule does not re-derive on its timing ({exc})"]
    diff = [k for k in ("run", "plan") if again[k] != sizes_doc.get(k)]
    p = [f"--sizes differs from the size rule re-derived on its timing in {diff}"] if diff else []
    return p + plan_problems(Plan.from_dict(sizes_doc["plan"]))


def run_size(timing_path: str | Path, billed_so_far: float, out_dir: str | Path, *, dry_run: bool = False,
             log: Callable[[str], None] = print) -> int:
    raw = Path(timing_path).read_bytes()
    timing = json.loads(raw)
    if timing.get("format") != TIMING_FORMAT:
        raise ValueError(f"{timing_path} is not a {TIMING_FORMAT} file")
    if not dry_run:
        ir.refuse(prereg_problems() + (["a real size needs a real timing.json (not a dry run)"]
                                       if timing.get("dry_run") is not False else [])
                  + ([] if PREREG_V33_SHA256 and timing.get("prereg") == PREREG_V33_SHA256
                     else ["timing.json was not timed under the pinned v33"]))
    doc = {**size_rule(timing, billed_so_far), "dry_run": dry_run, "prereg": PREREG_V33_SHA256,
           "timing_sha256": hashlib.sha256(raw).hexdigest(), "timing": timing}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    ir._write_atomic(Path(out_dir) / "sizes.json", json.dumps(doc, indent=1, sort_keys=True) + "\n")
    log(f"[fund_rule] size: run {doc['run']} cuts {doc['cuts']} estimate {doc['estimate']['billed_vcpu_h']:.2f} "
        f"vCPU-h limit {doc['limit_vcpu_h']:.2f} {doc['reason'] or ''}")
    return 0 if doc["run"] else SIZE_EXIT


# --- the pre-registration v33 (task 1.3 freezes it from this code and pins PREREG_V33_SHA256) ---

D3_RULES = (
    "D3.1 every cutoff row equals its EXP-0139 TTL-2 row on every field but seconds and finished_at and the own "
    "fields (st_, ct_, ft_, fr_, fd_)",
    "D3.2 every new-rule twin (cutoff_spill and all_asks; replicate 0 at 12 producers, the first 8 kept worlds at 42) "
    "equals its unobserved play (the same job inside the job, without observers), stage excluded too",
    "D3.3 demand and shock digests equal across rules, arms and replicates of a world-episode",
    "D3.4 the fund identities on every cycle, from System.last_fund_grants and the orders' tokens (fr_identity = 0): "
    "cutoff a producer's grants <= its stage-1 budget; cutoff_spill a producer's stage-2 grants <= its stage-1 budget, "
    "total grants <= the fund, no order above its target, a stage-3 grant only to an order stage 2 left below its "
    "target; all_asks every order with a target at its target; and the system's fund rule is the job's",
    "D3.5 a failed job, an observation or action outside its space, a missing, doubled or foreign row, a row of "
    "another horizon or lacking a registered field: invalid",
    "D3.6 in --mode timing each timing world-episode is also played under cutoff with System._start_ordering_by_rule "
    "bound in place of start_ordering (no observer); each such row equals its EXP-0139 TTL-2 row, else timing is "
    "invalid (exit 2) and no run follows",
    "D3.7 every play records the fund rule its system ran under, read from the system right after each reset "
    "(fd_rule_in_force; the twin's in fd_twin_rule_in_force; the D3.6 copy play's too): it must equal the job's rule, "
    "and be unset on a cutoff job (and on the copy play); a difference (a swap leaked into another job) makes the run "
    "invalid (exit 2), in --mode timing too",
    "an observer's own check failing on a cell (size, arm, rule) drops that observer's tables in that cell only: the "
    "supply observer's consistency -> the cause tables, the chain timing recorder's -> the chain timing tables, "
    "EXP-0142's fund recorder's (cutoff cells) -> its fund tables, the rule recorder's (records vs the orders' tokens, "
    "base checks other than the stage-1 budget one) -> the fund and outbid tables; validity and the readings stay",
    "on a new-rule cell EXP-0142's fund recorder flags grants above the stage-1 budget by design: its tables are "
    "superseded there by the rule recorder's",
    "real runs on x86 only (host_arch recorded and pinned for a resume)")
SETTLED_DETAILS = (  # notes/1.2.md
    "the rule reaches the world through _ruled: eval.routing_audit.job_config swapped for the job's duration by a "
    "wrapper returning replace(cfg, fund_rule=rule), validated; cutoff leaves the original in place; no pinned "
    "function is edited",
    "a row's key = (world, episode, replicate, arm, order_ttl, fd_rule); every row, failure rows too, carries fd_rule",
    "the twin plays inside the job, first plain then observed, under the same rule; fd_twin_diff must be empty and "
    "fd_twin_sha256 equal the stored row's comparable hash",
    "D3.6: one copy play per size and arm (the timing world-episode, replicate 0, under cutoff), against EXP-0139's row",
    "the guards' row flags are order_es_validate.row_flags (EXP-0139's definitions: dead, r_end < X r_start, a "
    "consumer fill below Y); the paired per-world difference is taken over the (episode, replicate) keys common to R "
    "and cutoff, as the prize; a guard's 3 SE clause fires when its mean > 3 SE (a standard error of 0 with a positive "
    "mean fires; fewer than 2 worlds never fires); the death share is deaths / paired episodes",
    "the relative prize's base: the mean over the paired worlds of the world-mean units under cutoff",
    "D6's branch is read from f40_v15; the bar's branch is reported beside it, with a disagreement flag; a dry-run "
    "filter that leaves cutoff_spill or all_asks unplayed reads 'not played', never a branch",
    "outbid: per supplier role and order kind, accepted and displaced bids with their mean capacity-unit price; a "
    "displaced bid is below an input bid when an input bid was accepted in the same auction at a strictly higher price, "
    "beside one when any input bid was accepted there; the RESULT skeleton shows investment displaced at the supplier "
    "role where investment bids actually land (raw if all go to raw), with the sum over roles",
    "D3.7's rule in force is read by a read-only reset wrapper on the env either path builds (_rule_read), on every "
    "play: the observed play, the twin and the D3.6 copy play",
    "real_problems also refuses when v32 misses its pin or differs from its code (the observers this read runs on)",
    "share of consumer orders completed in their placement cycle = completed at lag 0 / (completed + lost + open), "
    "from the chain timing recorder",
    "recompute streams episode_rows.jsonl (rows slimmed of st_producer_cycles, st_producer_cycles_x, "
    "trace_capacity_ratio_trace) and replays per arm one job of (12, cutoff), (12, cutoff_spill), (12, all_asks), "
    "(42, cutoff_spill) in sha256(salt|key) order",
    "size: wall = max(CPU-s / 8, longest job); billed = (wall + 145 s) x 8 / 3600 <= (25 - billed so far) / 1.5; cuts "
    "42:twins then 42:whole; floor 12 producers whole with its twins",
    "the exit marker <out-dir>/<mode>.exit is each mode's last act (0 valid / MATCH, 2 invalid / refused / MISMATCH, "
    "3 no run, 1 uncaught error)")


def code_fingerprints() -> dict[str, str]:
    from ..eval import fund_rule_trace as frt
    from ..eval import routing_audit as ra
    from . import m6_imitation as im
    from . import m6_onpolicy as op
    from . import order_es_validate as oev
    from . import producer_read as pr

    src = ir._sources
    return {
        "jobs": src([job_fingerprint, read_jobs, planned, history_for, timing_jobs, play_rule_job, _ruled,
                     _copy_bound, _observed, _rule_read, in_force, expected_in_force, seen_text, _stamp, op.turn_env,
                     im._episode_env, ra.job_config]) + ":" + tr.code_fingerprints()["jobs"],
        "observer": st.observer_fingerprint(),
        "chain_timing": st.chain_timing_fingerprint(),
        "fund_trace": st.fund_trace_fingerprint(),
        "fund_rule": rule_fingerprint(),
        "validity": src([load_reference, key, comparable, row_diff, comparable_sha, Reducer, reduce_rows, slim,
                         iter_rows, copy_problems, arch_problems, real_problems, prereg_problems, plan_problems,
                         sizes_problems, run, run_timing, run_size, _finish, recompute, recompute_keys,
                         replay_problems, sr.input_problems, sr.load_selection, tr.load_selection,
                         tr.checkpoint_problems, tr.timing_text, ir.commit_problems, ir.resume_problems,
                         ir.is_failure, ir.refuse, write_exit_marker, frt.identity_problems, frt.recorder_problems,
                         rule_force_problems, expected_in_force]),
        "size_rule": src([Plan, apply_cut, floor_plan, SizeConfig, estimate, size_rule]),
        "readings": src([_f, _rows, prize_label, paired_units, guard_flags, _flag_values, guard_check, spill_reading,
                         binds_reading, arm_readings, d6_branch, leads_to, build_reading, reading_doc, ir.mean_se,
                         oev.row_flags, pr._flags, pr._guard_ok]),
        "reported": src([chain_tables, axis_cells, reported_tables, investment_landing, result_skeleton,
                         frt.fund_table, frt.outbid_table, st.side_effects, st.cause_reading]),
    }


def registered_prereg_v33() -> dict[str, Any]:
    """The v33 document from the code (task 1.3 reviews it, freezes it and pins its SHA-256)."""
    from ..eval import fund_rule_trace as frt

    return {
        "format": PREREG_FORMAT, "change": CHANGE, "task": "1.3 (frozen before any data; the read 2.1 runs under it)",
        "diagnostic": DIAGNOSTIC,
        "inputs_sha256": {f"EXP-0139 artifacts/run/{SELECTION_FILE}": sr.SELECTION_SHA256,
                          f"EXP-0139 artifacts/run/{LOCK_FILE}": sr.LOCK_SHA256,
                          f"EXP-0139 artifacts/run/{REFERENCE_FILE}": sr.REFERENCE_ROWS_SHA256},
        "checkpoints_sha256": {"turn_models (EXP-0126 artifacts/models.pt)": tr.TURN_MODELS_SHA256,
                               "start_models (EXP-0110 artifacts/start_models.pt)": tr.START_MODELS_SHA256},
        "sample": {"kept": {str(s): n for s, n in KEPT.items()}, "deciding_size": DECIDING_SIZE, "ttl": TTL,
                   "arms": list(ARMS), "deciding_arm": DECIDING_ARM, "paths": dict(PATHS),
                   "replicates": {str(s): list(v) for s, v in REPLICATES_AT.items()},
                   "episodes_per_world": EPISODES_PER_WORLD, "horizons": {str(s): h for s, h in HORIZONS.items()},
                   "jobs": "m6_indep_read.learned_jobs on the EXP-0139 selection (EXP-0139's draw keys) at order_ttl "
                           "2, once per rule, played by m6_ttl_read.play_ttl_job unchanged; no seed drawn"},
        "rules": {"values": list(RULES), "reference": CUTOFF, "deciding": DECIDING_RULE, "ceiling": CEILING,
                  "ceiling_note": CEILING_NOTE, "adr": "ADR-0064",
                  "all_asks": "a ceiling, never a candidate rule: tokens beyond the emission are created",
                  "stage3_order": "cutoff_spill's stage 3: the pool (fund - every stage-2 grant) fills the asks still "
                                  "below their funding target, each up to its target, in one order over all "
                                  "producers: stage 2's priority class first (survival first), then creation order; "
                                  "fund-turn scores order stage 2 only; an order without a target takes no part; "
                                  "total grants <= the fund",
                  "switch": "_ruled: routing_audit.job_config swapped for the job (restored in a finally); System "
                            "binds _start_ordering_by_rule when a rule is set; checked per row by D3.7"},
        "twins": {"rules": list(NEW_RULES), "12": f"replicate {TWIN_REPLICATE_12}, every kept world",
                  "42": f"the first {TWIN_WORLDS_42} kept worlds, replicate 0"},
        "observers": {"supply": "eval.chain_timing.ChainTimingObserver", "fund": "eval.fund_rule_trace.RuleFundObserver "
                      "(subclass of eval.fund_trace.FundObserver)", "fr_columns": list(frt.FR_COLUMNS)},
        "neutrality": {"timing_fields": list(TIMING_FIELDS), "twin_exclude": list(TWIN_EXCLUDE),
                       "own_prefixes": list(OWN_PREFIXES), "hosts": list(X86)},
        "checks": list(D3_RULES),
        "reading": {"rule": READING_RULE, "reported": REPORTED, "floor_se": FLOOR_SE, "lever_line": LEVER_LINE,
                    "deciding_size": DECIDING_SIZE, "deciding_arm": DECIDING_ARM, "deciding_rule": DECIDING_RULE,
                    "guards": {"names": list(GUARDS), "row_flags": "order_es_validate.row_flags",
                               "rundown_share": "worse when the paired per-world difference (R - cutoff) is above its "
                                                "3 SE floor over worlds",
                               "starvation_share": "worse when the paired per-world difference (R - cutoff) is above "
                                                   "its 3 SE floor over worlds",
                               "deaths": "worse when the paired per-world difference (R - cutoff) is above its 3 SE "
                                         "floor over worlds, OR when the death share rises by more than "
                                         f"{DEATH_SHARE_RISE}, whichever fires",
                               "floor_se": FLOOR_SE, "death_share_rise": DEATH_SHARE_RISE,
                               "exp0139_rule": "worse when strictly above (producer_read._guard_ok): reported beside, "
                                               "never deciding",
                               "note": GUARD_RULE_NOTE},
                    "labels": {"prize": [GAINS, LEVEL, LOSES, UNDEFINED],
                               "cutoff_spill": [LEVER, MINOR, NONE_READING, HARMFUL, UNDEFINED],
                               "binds": [*BINDS_LABELS, UNDEFINED]},
                    "binds_total": "the four labels cover every case; undefined only with fewer than 2 worlds",
                    "d6": {"branches": dict(D6_BRANCHES), "precedence": list(D6_PRECEDENCE),
                           "overfunding_note": OVERFUNDING_NOTE},
                    "not_rebuilt": NOT_REBUILT, "outbid_note": OUTBID_NOTE},
        "size_rule": {"config": json.loads(json.dumps(asdict(SizeConfig()))), "cuts": list(SIZE_CUTS),
                      "default": Plan().to_dict(), "floor": floor_plan().to_dict(), "per_run_limit_vcpu_h": 40.0},
        "recompute": {"sample": {f"{s}:{r}": n for (s, r), n in RECOMPUTE_SAMPLE.items()}, "salt": RECOMPUTE_SALT},
        "settled_details": list(SETTLED_DETAILS),
        "exit_marker": {"file": "<out-dir>/<mode>.exit", "format": EXIT_FORMAT},
        "formats": {"run": RUN_FORMAT, "timing": TIMING_FORMAT, "sizes": SIZES_FORMAT, "reading": READING_FORMAT},
        "code_fingerprints": code_fingerprints(),
    }


def freeze(exp0139: str | Path, turn_models: str, start_models: str, path: Path | None = None) -> str:
    p = sr.input_problems(exp0139) + tr.checkpoint_problems(turn_models, start_models)
    if p:
        raise ValueError("cannot freeze v33: " + "; ".join(p))
    target = PREREG_V33_PATH if path is None else Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(registered_prereg_v33(), indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return str(sr._sha(target))


# --- the exit marker ---


def marker_path(out_dir: str | Path, mode: str) -> Path:
    return Path(out_dir) / f"{mode}.exit"


def write_exit_marker(out_dir: str | Path, mode: str, code: int, error: str | None = None) -> Path:
    """`<out-dir>/<mode>.exit`, written atomically as the mode's very last act (as m6_supply_ttl's)."""
    path = marker_path(out_dir, mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"format": EXIT_FORMAT, "mode": mode, "exit_code": int(code), "error": error,
           "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "unix": time.time(),
           "host": socket.gethostname(), "pid": os.getpid()}
    ir._write_atomic(path, json.dumps(doc, sort_keys=True) + "\n")
    return path


# --- CLI ---


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("freeze", "timing", "size", "run", "recompute"), required=True)
    ap.add_argument("--exp0139", help="EXP-0139's artifacts/run directory (selection, lock, rows)")
    ap.add_argument("--turn-models", default="", help="EXP-0126 models.pt")
    ap.add_argument("--start-models", default="", help="EXP-0110 start_models.pt")
    ap.add_argument("--out-dir", help="every mode but freeze")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--timing", help="size: timing.json")
    ap.add_argument("--billed-vcpu-h", type=float, default=0.0, help="size: the tranche billed so far")
    ap.add_argument("--sizes", help="run: sizes.json")
    ap.add_argument("--worlds", help="dry run: the first n kept worlds per size, e.g. 12:2 (its keys = sizes played)")
    ap.add_argument("--horizon", type=int, help="dry run: one horizon (off 100 / 200: every job gets its twin)")
    ap.add_argument("--episodes", type=int, help="dry run: episodes per world (1 or 2)")
    ap.add_argument("--replicates", help="dry run: e.g. 0")
    ap.add_argument("--arms", help="dry run: e.g. k5_rf5,f40_v15")
    ap.add_argument("--rules", help="dry run: e.g. cutoff,cutoff_spill")
    ap.add_argument("--segment-rows", type=int, default=0)
    a = ap.parse_args(argv)
    if a.mode != "freeze" and not a.out_dir:
        ap.error(f"--mode {a.mode} needs --out-dir")

    def arg_error(msg: str) -> NoReturn:
        if a.out_dir:
            write_exit_marker(a.out_dir, a.mode, INVALID_EXIT, f"argument error: {msg}")
        ap.error(msg)

    if a.mode in ("timing", "run", "recompute", "freeze") and not a.exp0139:
        arg_error(f"--mode {a.mode} needs --exp0139")
    try:
        worlds = ir._sizes_arg(a.worlds)
    except ValueError as exc:
        arg_error(f"--worlds: {exc}")
    arms = [x for x in a.arms.split(",") if x] if a.arms else None
    if arms and set(arms) - set(ARMS):
        arg_error(f"--arms: unknown {sorted(set(arms) - set(ARMS))}")
    rules = [x for x in a.rules.split(",") if x] if a.rules else None
    if rules and set(rules) - set(RULES):
        arg_error(f"--rules: unknown {sorted(set(rules) - set(RULES))}")
    if a.out_dir:
        marker_path(a.out_dir, a.mode).unlink(missing_ok=True)
    code, error = ERROR_EXIT, None
    try:
        if a.mode == "freeze":
            if a.dry_run:
                raise ValueError("--mode freeze writes the registered v33; it has no dry run")
            sha = freeze(a.exp0139, a.turn_models, a.start_models)
            print(f"[fund_rule] froze {PREREG_V33_PATH.name}: sha256 {sha} (pin it in PREREG_V33_SHA256)")
            code = 0
        elif a.mode == "recompute":
            code = recompute(a.out_dir, exp0139=a.exp0139, turn_models=a.turn_models, start_models=a.start_models,
                             workers=a.workers)
        elif a.mode == "size":
            code = run_size(a.timing, a.billed_vcpu_h, a.out_dir, dry_run=a.dry_run)
        elif a.mode == "timing":
            code = run_timing(a.out_dir, exp0139=a.exp0139, turn_models=a.turn_models, start_models=a.start_models,
                              workers=a.workers, source_commit=a.source_commit, dry_run=a.dry_run,
                              horizon=a.horizon, sizes=sorted(worlds) if worlds else None)
        else:
            code = run(a.out_dir, exp0139=a.exp0139, turn_models=a.turn_models, start_models=a.start_models,
                       workers=a.workers, source_commit=a.source_commit, dry_run=a.dry_run, sizes_path=a.sizes,
                       worlds=worlds, horizon=a.horizon, episodes=a.episodes,
                       replicates=[int(x) for x in a.replicates.split(",")] if a.replicates else None,
                       arms=arms, rules=rules, segment_rows=a.segment_rows)
    except ValueError as exc:
        print(f"[fund_rule] refused: {exc}", file=sys.stderr)
        code, error = INVALID_EXIT, f"refused: {exc}"
    except BaseException as exc:  # noqa: BLE001 - the marker must still appear; re-raised below
        error = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:]
        if a.out_dir:
            write_exit_marker(a.out_dir, a.mode, ERROR_EXIT if not isinstance(exc, SystemExit) else
                              int(exc.code or 0), error)
        raise
    if a.out_dir:
        write_exit_marker(a.out_dir, a.mode, code, error)
    return code


if __name__ == "__main__":
    sys.exit(main())
