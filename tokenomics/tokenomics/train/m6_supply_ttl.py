"""The supply cause read across TTL (add-supply-cause-by-ttl, task 1.3): EXP-0139's locked selection replayed at TTL 2,
3 and 4 (and 10, a reported limit case) with the supply observer and the chain timing recorder attached, and the
readings of what loses each stack's consumer units when the calendar allows the chain (design.md D1 to D4, D6, D7).

Sample (D1): EXP-0139's `selection.json` (SHA-256 `m6_slack_read.SELECTION_SHA256`), loaded by hash; 48 worlds at 12
producers, 2 episodes x replicates 0 / 1, horizon 100, EXP-0139's draw keys. Arms, each on its EXP-0139 job path
(`m6_ttl_read.play_ttl_job` unchanged; notes/1.1.md): `k5_rf5` (the bar, plain auction, required), `f40_def` (the learned
producer and orderer with the default turns, required), `f40_v15` (the deployed stack with learned turn heads, read
only if the observer is consistent on it). TTL 2 / 3 / 4 decide; TTL 10 is reported only, every arm. 42 producers are
reported only: replicate 0, TTL 2 / 3, `k5_rf5` and `f40_def`. No seed is drawn.

Observer (D2): `eval.chain_timing.ChainTimingObserver` (the supply observer's `st_*` cells unchanged plus the `ct_*`
timing cells), history `supply_trace.history_cycles_for(ttl)`, and the fund accounting recorder
`eval.fund_trace.FundObserver` (`ft_*` cells, task 1.4b, reported only), both attached through the env-builder seam of
`m6_indep_read._reward_terms` (`_observed`).

Checks (D3): neutrality (`k5_rf5` / `f40_v15` rows equal EXP-0139's at the same TTL; `f40_def` and every TTL-10 row
equal the same job played without the observer, in the job: the "twin"; a difference on any cell: `invalid`),
consistency (classes sum to the routing tracer per reason; the observer's check counters are zero; it decides on the
deciding cells, 12 producers at TTL 2 to 4: a required arm failing it there is `invalid`, `f40_v15` is not read; a
reported-only cell failing it loses its tables only), the recorder's own checks (a failure drops that arm's timing
tables only), the fund recorder's own checks (a failure drops that arm's fund tables only), a learned arm whose job fails at TTL 10 in both the observed and the unobserved play: not played there
(an observed-only failure is a neutrality difference; director rulings 2026-11-29). Readings (D4):
the cause at TTL 3 (`leading` /
`no_single_cause`, a bootstrap over worlds) and the change per class from TTL 2 to 3 and 3 to 4 (`falls` / `level` /
`rises`). Everything else is reported and never enters `readings`.

DIAGNOSTIC ONLY: the classes read hidden state; nothing here feeds a policy, an observation or a gate file.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import socket
import sys
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, NoReturn

from . import m6_indep_read as ir
from . import m6_slack_read as sr
from . import m6_ttl_read as tr

CHANGE = "add-supply-cause-by-ttl"
TTL_FIELD = tr.TTL_FIELD
SIZES = (12, 42)
DECIDING_SIZE = 12
K5, DEF, V15 = ir.BAR, ir.F40_DEF, ir.DECIDING  # k5_rf5, f40_def, f40_v15
ARMS = (K5, DEF, V15)
REQUIRED = (K5, DEF)  # D1 / D3
LEARNED = (DEF, V15)  # D1: a learned arm whose job fails at TTL 10 (twin too) is not played there
TTLS = (2, 3, 4)  # deciding values
LIMIT_TTL = 10  # D1: reported only
ALL_TTLS = (*TTLS, LIMIT_TTL)
READ_TTL = 3  # D4 item 1
CHANGE_PAIRS = ((2, 3), (3, 4))  # D4 item 2
LIMIT_PAIR = (4, LIMIT_TTL)  # reported
REPORTED_42 = {"arms": (K5, DEF), "ttls": (2, 3), "replicates": (0,)}  # D1
KEPT = dict(sr.KEPT)  # {12: 48, 42: 24}
HORIZONS = dict(tr.HORIZONS)  # 100 / 200
EPISODES_PER_WORLD = tr.EPISODES_PER_WORLD
REPLICATES = tr.REPLICATES
PATHS = {K5: "plain auction: m6_imitation._episode_env (side_effect_job, kind monitor_base), no turns",
         DEF: "default turns: m6_onpolicy.turn_env with the default fund / accept policies",
         V15: "learned turn heads: m6_onpolicy.turn_env with the v15 fund / accept heads"}  # notes/1.1.md
SELECTION_FILE, LOCK_FILE, REFERENCE_FILE = sr.SELECTION_FILE, sr.LOCK_FILE, sr.REFERENCE_FILE
TIMING_FIELDS = ("seconds", ir.FINISHED_AT)  # D3: the only reference fields a replay may differ in
TWIN_EXCLUDE = (*TIMING_FIELDS, ir.STAGE_FIELD)  # the in-job twin: the pool stamps neither row (same job, same stage)
OWN_PREFIXES = ("st_", "ct_", "ft_", "sc_")  # the observer's, the two recorders' and this read's own row fields
X86 = sr.X86
EXP0139, TWIN, NONE = "exp0139", "twin", "none"  # a job's neutrality reference
JOB_EXTRA = ("sc_reference", "sc_history")  # job fields this read adds (stripped before play)
# a twin job's failure row: whether the unobserved play failed too (`play_supply_job`, `arm_checks`)
TWIN_STATUS, TWIN_FAILED, TWIN_PLAYED = "sc_twin_status", "failed", "played"
RUN_FORMAT, TIMING_FORMAT, SIZES_FORMAT = "m6-supply-ttl-run-v1", "m6-supply-ttl-timing-v1", "m6-supply-ttl-sizes-v1"
READING_FORMAT, EXIT_FORMAT = "m6-supply-ttl-reading-v1", "m6-supply-ttl-exit-v1"
RUN_FILE, ROWS_FILE, LIVE_FILE, READING_FILE = ir.RUN_FILE, ir.ROWS_FILE, ir.LIVE_FILE, ir.READING_FILE
READ_SEGMENT = ir.READ_SEGMENT
INVALID, INVALID_EXIT, SIZE_EXIT = ir.INVALID, ir.INVALID_EXIT, ir.SIZE_EXIT
ERROR_EXIT = 1  # an uncaught error (the exit marker carries its traceback)
PREREG_V32_PATH = Path(__file__).resolve().parent / "registry" / "m6_prereg_v32.json"
PREREG_V32_SHA256 = "ce8e9bbf8d167c0c118ae091f10591536bfcb2589d7608517277243266d504b6"  # task 1.4b (fund recorder) (empty: every real mode refuses)
PREREG_FORMAT = "m6-prereg-v32"

# D4 (the defaults; v32 freezes them)
LEADING, NO_SINGLE_CAUSE = "leading", "no_single_cause"
FALLS, LEVEL, RISES = "falls", "level", "rises"
UNDEFINED, NOT_PLAYED, CUT = ir.UNDEFINED, ir.NOT_PLAYED, ir.CUT
READ, NOT_READ = "read", "not_read"
TOP_FREQUENCY = 0.90  # largest share in at least 90% of the bootstrap draws
LEAD_MARGIN = 0.10  # pooled share leads the runner-up's by at least 0.10
FLOOR_SE = 3.0  # the change's floor: 3 standard errors over worlds
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SALT = "m6-supply-ttl-bootstrap-v1"
# the top-level classes (supply_trace.GROUPS, D4's order) and b2's sub-causes (supply_trace.B2_SUBS); a test holds
# them equal to the observer's (literal here: supply_trace is imported lazily)
CLASS_ORDER = ("a_capacity", "b1_not_ordered", "b2_not_delivered", "b3_upstream_unable", "b4_contention", "c_outbid",
               "d_outage", "e_declined", "never_bid")
B2_SUB_ORDER = ("late", "short", "unfunded", "open", "lost_outage", "lost_no_fit", "lost_displaced", "lost_dropped",
                "lost_ttl", "lost_ttl_outage", "lost_declined")
# recompute (notes/1.3.md): per size and arm played, the first n rows in sha256(salt|key) order are replayed
RECOMPUTE_SAMPLE = {12: 2, 42: 1}
RECOMPUTE_SALT = "m6-supply-ttl-recompute-v1"

Key = tr.Key
JobFn = Callable[[Mapping[str, Any]], dict[str, str]]


# --- inputs (D1) ---


def arch_problems() -> list[str]:
    a = sr.host_arch()
    return [] if a in X86 else [f"host architecture {a!r} is not x86 (the EXP-0139 rows are x86; design.md D3)"]


def load_reference(path: str | Path, sha256: str | None = sr.REFERENCE_ROWS_SHA256) -> dict[Key, dict[str, str]]:
    """EXP-0139's reading rows at every TTL by job key (the neutrality reference of `k5_rf5` and `f40_v15`)."""
    p = Path(path)
    if sha256 is not None and sr._sha(p) != sha256:
        raise ValueError(f"{p}: SHA-256 differs from the registered {sha256[:12]}…")
    out: dict[Key, dict[str, str]] = {}
    with p.open() as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                out[tr.key(r)] = r
    return out


# --- the plan and the jobs (D1, sizing.md) ---


@dataclass
class Plan:
    """What the read plays (sizing.md's cuts act on it): the sizes (the 42 part whole), `f40_v15` at 12 (every TTL),
    the arms that play TTL 10 (a learned arm whose timing job failed there is dropped), the replicates at TTL 10 and
    those of `f40_def`'s unobserved twin at TTL 2 / 3 / 4."""

    sizes: list[int] = field(default_factory=lambda: list(SIZES))
    v15: bool = True
    ttl10_arms: list[str] = field(default_factory=lambda: list(ARMS))
    ttl10_replicates: list[int] = field(default_factory=lambda: list(REPLICATES))
    twin_replicates: list[int] = field(default_factory=lambda: list(REPLICATES))

    def to_dict(self) -> dict[str, Any]:
        return {"sizes": sorted(int(s) for s in self.sizes), "v15": bool(self.v15),
                "ttl10_arms": [a for a in ARMS if a in self.ttl10_arms],
                "ttl10_replicates": sorted(int(r) for r in self.ttl10_replicates),
                "twin_replicates": sorted(int(r) for r in self.twin_replicates)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Plan":
        return cls([int(s) for s in d["sizes"]], bool(d["v15"]), [str(a) for a in d["ttl10_arms"]],
                   [int(r) for r in d["ttl10_replicates"]], [int(r) for r in d["twin_replicates"]])


SIZE_CUTS = ("42:whole", "f40_v15@12", "ttl10:replicate1", "twin:replicate1")  # sizing.md, in order


def apply_cut(plan: Plan, name: str) -> Plan:
    d = plan.to_dict()
    if name == SIZE_CUTS[0]:
        d["sizes"] = [s for s in d["sizes"] if s != 42]
    elif name == SIZE_CUTS[1]:
        d["v15"] = False
    elif name == SIZE_CUTS[2]:
        d["ttl10_replicates"] = [0]
    elif name == SIZE_CUTS[3]:
        d["twin_replicates"] = [0]
    else:
        raise ValueError(name)
    return Plan.from_dict(d)


def floor_plan(base: Plan | None = None) -> Plan:
    """sizing.md's floor: every cut applied (`k5_rf5` and `f40_def` at 12, every world, both replicates, TTL 2 / 3 / 4;
    TTL 10 every world, replicate 0)."""
    p = Plan() if base is None else base
    for c in SIZE_CUTS:
        p = apply_cut(p, c)
    return p


def plan_problems(plan: Plan) -> list[str]:
    """A real plan is one the size rule gives: the default (with the timing's TTL-10 arms) after its first k cuts,
    and `k5_rf5` and `f40_def` play TTL 10 (`f40_def` only if it could)."""
    base = Plan(ttl10_arms=list(plan.ttl10_arms))
    ok = [base.to_dict()]
    for c in SIZE_CUTS:
        base = apply_cut(base, c)
        ok.append(base.to_dict())
    p = [] if plan.to_dict() in ok else [f"the plan {plan.to_dict()} is not one the size rule gives"]
    if K5 not in plan.ttl10_arms:
        p.append("k5_rf5 must play TTL 10 (design.md D1)")
    return p


def planned(plan: Plan, size: int, index: int, arm: str, ttl: int, replicate: int) -> str | None:
    """The job's neutrality reference (`exp0139`, `twin`, `none`) if the plan plays it, else None (D1, D3,
    sizing.md): at 42 `f40_def` has its twin on the first kept world only (both episodes, replicate 0, both TTLs)."""
    if size not in plan.sizes:
        return None
    if size == 42:
        if arm not in REPORTED_42["arms"] or ttl not in REPORTED_42["ttls"] or replicate not in REPORTED_42[
                "replicates"]:
            return None
        return EXP0139 if arm == K5 else TWIN if index == 0 else NONE
    if arm == V15 and not plan.v15:
        return None
    if ttl == LIMIT_TTL:
        return TWIN if arm in plan.ttl10_arms and replicate in plan.ttl10_replicates else None
    if ttl not in TTLS:
        return None
    if arm == DEF:
        return TWIN if replicate in plan.twin_replicates else NONE
    return EXP0139


def _order(j: Mapping[str, Any], index: int) -> tuple[int, int, int, int, int]:
    """Longest first: 42 before 12, twins first, TTL 10 first, learned before the bar."""
    return (-int(j["size"]), j["sc_reference"] != TWIN, int(j[TTL_FIELD]) != LIMIT_TTL, j["arm"] == K5, index)


def read_jobs(doc: Mapping[str, Any], selection_path: str | Path, plan: Plan, horizons: Mapping[int, int],
              turn_models: str, start_models: str, *, worlds: Mapping[int, int] | None = None,
              episodes: int | None = None, replicates: Sequence[int] | None = None, arms: Sequence[str] | None = None,
              ttls: Sequence[int] | None = None, all_twin: bool = False) -> list[dict[str, Any]]:
    """Every job of the plan on EXP-0139's selection: `m6_indep_read.learned_jobs` per kept world (EXP-0139's jobs
    but for `order_ttl`, `f40_def` at the same keys), each with its neutrality reference and observer history.
    Dry-run filters: `worlds` (per size, the first n kept; its keys = the sizes played), `episodes`, `replicates`,
    `arms`, `ttls`; `all_twin` (a dry run off the registered horizon) gives every job its unobserved twin."""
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
                for t in ALL_TTLS:
                    if ttls is not None and t not in ttls:
                        continue
                    ref = planned(plan, s, index, str(j["arm"]), t, int(j["replicate"]))
                    if ref is None:
                        continue
                    out.append({**j, TTL_FIELD: int(t), "sc_reference": TWIN if all_twin else ref,
                                "sc_history": history_for(t)})
    return [j for _, j in sorted(((_order(j, i), j) for i, j in enumerate(out)), key=lambda x: x[0])]


def history_for(ttl: int) -> int:
    from ..eval.supply_trace import history_cycles_for

    return history_cycles_for(int(ttl))


# --- one job: the observed replay (and its unobserved twin) ---


class _Recorders:
    """One env's recorders: the chain timing observer (the supply observer + `ct_*`) and the fund recorder (`ft_*`,
    task 1.4b); `cells()` = both, which share no column."""

    def __init__(self, chain: Any, fund: Any) -> None:
        self.chain, self.fund = chain, fund

    def cells(self) -> dict[str, str]:
        a, b = self.chain.cells(), self.fund.cells()
        if set(a) & set(b):
            raise RuntimeError(f"recorder columns overlap: {sorted(set(a) & set(b))}")
        return {**a, **b}


@contextlib.contextmanager
def _observed(observers: list[Any], history: int) -> Iterator[None]:
    """Attach a fresh `ChainTimingObserver(history)` and a fresh `FundObserver` to the env either path builds (the seam
    of `m6_indep_read._reward_terms`: the learned arms' turn env, the bar's `side_effect_job` env), restored after.
    Both only read; one `_Recorders` per env."""
    from ..eval.chain_timing import ChainTimingObserver
    from ..eval.fund_trace import FundObserver
    from . import m6_imitation as im
    from . import m6_onpolicy as op

    turn_env, episode_env = op.turn_env, im._episode_env

    def wrap(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def build(job: Any) -> Any:
            env = fn(job)
            o, f = ChainTimingObserver(history), FundObserver()
            o.attach(env)
            f.attach(env)
            observers.append(_Recorders(o, f))
            return env

        return build

    op.turn_env, im._episode_env = wrap(turn_env), wrap(episode_env)
    try:
        yield
    finally:
        op.turn_env, im._episode_env = turn_env, episode_env


def _own(k: str) -> bool:
    return k.startswith(OWN_PREFIXES)


def comparable(row: Mapping[str, Any], exclude: Sequence[str] = TIMING_FIELDS) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k not in exclude and not _own(k)}


def row_diff(a: Mapping[str, Any], b: Mapping[str, Any], exclude: Sequence[str] = TIMING_FIELDS) -> list[str]:
    """The fields two rows differ in, the excluded and own fields aside (D3)."""
    x, y = comparable(a, exclude), comparable(b, exclude)
    return sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))


def comparable_sha(row: Mapping[str, Any]) -> str:
    """SHA-256 of a row's fields the twin must equal (`TWIN_EXCLUDE` and own fields aside)."""
    return hashlib.sha256(json.dumps(comparable(row, TWIN_EXCLUDE), sort_keys=True).encode()).hexdigest()


def play_supply_job(job: Mapping[str, Any]) -> dict[str, str]:
    """One replay: a `twin` job first plays without the observer; then `m6_ttl_read.play_ttl_job` on the job as
    EXP-0139 built it (this read's fields stripped) with the observer, and its `st_*` / `ct_*` cells. A failed play
    is its failure row; an error after it the job's failure row (stamped with its TTL)."""
    from ..eval.contract import job_failure

    base = {k: v for k, v in job.items() if k not in JOB_EXTRA}
    ref = str(job["sc_reference"])
    twin, twin_s = None, 0.0
    if ref == TWIN:
        t0 = time.perf_counter()
        twin = tr._stamped(tr.play_ttl_job, base)
        twin_s = time.perf_counter() - t0
    observers: list[Any] = []
    t0 = time.perf_counter()
    with _observed(observers, int(job["sc_history"])):
        row = tr._stamped(tr.play_ttl_job, base)
    played = time.perf_counter() - t0

    def failed(fail: dict[str, str]) -> dict[str, str]:
        # the observed play failed: a twin job keeps whether its unobserved play failed too (D1 / D3:
        # only a failure the twin shows as well is "not played"; observed-only is a neutrality difference)
        if twin is None:
            return fail
        return {**fail, "sc_reference": ref, TWIN_STATUS: TWIN_FAILED if ir.is_failure(twin) else TWIN_PLAYED}

    if ir.is_failure(row):
        return failed(row)
    try:
        if len(observers) != 1:
            raise RuntimeError(f"{len(observers)} observers attached, not 1")
        cells = observers[0].cells()
    except Exception as exc:  # noqa: BLE001 - the job's failure row; the run is then invalid
        return failed({**job_failure(base, exc).to_dict(), TTL_FIELD: str(job[TTL_FIELD])})
    out = {**row, **cells, "sc_reference": ref, "sc_history": str(job["sc_history"]),
           "sc_play_seconds": repr(played)}
    if twin is not None:
        bad = ir.is_failure(twin)
        out.update({"sc_twin_seconds": repr(twin_s),
                    "sc_twin_sha256": "" if bad else comparable_sha(twin),
                    "sc_twin_diff": json.dumps(["(the unobserved play failed)"] if bad
                                               else row_diff(out, twin, TWIN_EXCLUDE))})
    return out


# --- validity (D3) ---


def _arm(r: Mapping[str, Any]) -> str:
    return tr.key(r)[3]


def _ttl(r: Mapping[str, Any]) -> int:
    return int(tr.key(r)[4])


def _fail_text(r: Mapping[str, Any]) -> str:
    return f"{tr.key(r)}: {r.get('check')} ({r.get('error_type')}) {str(r.get('message', ''))[:160]}"


def neutrality_problems(rows: Sequence[Mapping[str, Any]], expected: Mapping[Key, str],
                        reference: Mapping[Key, Mapping[str, Any]] | None) -> list[str]:
    """D3 on one arm's played rows: an `exp0139` row equals EXP-0139's row at the same TTL (timing and own fields
    aside), a `twin` row equals its unobserved play (an empty diff, and the twin's hash equals the stored row's), a
    row's reference is the one its job was built with; the demand and shock digests named apart."""
    p: list[str] = []
    diffs: dict[Key, list[str]] = {}
    digests: list[Key] = []
    for r in rows:
        k = tr.key(r)
        want = expected.get(k)
        if want is not None and r.get("sc_reference") != want:
            p.append(f"{k}: reference {r.get('sc_reference')!r}, its job {want!r}")
            continue
        if r.get("sc_reference") == EXP0139:
            ref = None if reference is None else reference.get(k)
            if ref is None:
                p.append(f"no EXP-0139 row for {k}")
                continue
            d = row_diff(r, ref)
        elif r.get("sc_reference") == TWIN:
            d = list(json.loads(r.get("sc_twin_diff") or '["(no twin)"]'))
            if not d and r.get("sc_twin_sha256") != comparable_sha(r):
                d = ["(the twin's hash differs from the stored row)"]
        else:
            continue
        if d:
            diffs[k] = d
            if {"demand_digest", "shock_digest"} & set(d):
                digests.append(k)
    if diffs:
        k = sorted(diffs)[0]
        p.append(f"{len(diffs)} rows differ from their reference, e.g. {k} in {diffs[k][:5]}")
    if digests:
        p.append(f"{len(digests)} rows' demand or shock digest differs from the reference, e.g. {sorted(digests)[:3]}")
    return p


def deciding_cell(size: int, ttl: int) -> bool:
    """D3 / D4: the cells that decide are 12 producers at TTL 2, 3 and 4; TTL 10 and 42 producers are reported only."""
    return int(size) == DECIDING_SIZE and int(ttl) in TTLS


def cell_name(size: int, ttl: int) -> str:
    return f"{int(size)}:ttl{int(ttl)}"


def consistency_problems(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """D3 consistency: per row and traced loss reason the classes sum to the routing tracer's lost consumer units,
    and the observer's check counters are zero (`supply_trace.consistency`). The recorder's own checks are not part
    of it (`recorder_problems`; director ruling 2026-11-29)."""
    from ..eval.supply_trace import consistency

    p = [msg for _, msg in consistency(rows)]
    return [f"{len(p)} rows fail a check, e.g. {p[:2]}"] if p else []


def recorder_problems(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """The chain timing recorder's own checks (`chain_timing.timing_problems`: its b2 units equal the observer's,
    placement equal to first seen). A failure drops the arm's timing tables only (D3)."""
    from ..eval.chain_timing import timing_problems

    p = [f"{tr.key(r)}: {bad}" for r in rows if (bad := timing_problems(r))]
    return [f"{len(p)} rows fail a recorder check, e.g. {p[:2]}"] if p else []


def fund_recorder_problems(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """The fund recorder's own checks (`fund_trace.fund_problems`: its check counter zero; task 1.4b). A failure drops
    the arm's fund tables only, never a reading or validity (as the timing recorder's)."""
    from ..eval.fund_trace import fund_problems

    p = [f"{tr.key(r)}: {bad}" for r in rows if (bad := fund_problems(r))]
    return [f"{len(p)} rows fail a fund recorder check, e.g. {p[:2]}"] if p else []


def ttl10_unplayable(r: Mapping[str, Any]) -> bool:
    """D1: a learned arm's failed TTL-10 job whose unobserved twin failed as well (the stack cannot play TTL 10: not
    played there). An observed-only failure is a neutrality difference (`arm_checks`); the bar never qualifies."""
    return (ir.is_failure(r) and _arm(r) in LEARNED and _ttl(r) == LIMIT_TTL
            and r.get(TWIN_STATUS) == TWIN_FAILED)


def arm_checks(rows: Sequence[Mapping[str, Any]], jobs: Sequence[Mapping[str, Any]],
               reference: Mapping[Key, Mapping[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Per arm in the jobs: failed jobs (a learned arm's at TTL 10 whose twin failed too apart: not played there, D1;
    an observed play that failed while its twin played is a neutrality difference), neutrality on every played row, consistency on its deciding cells (12 producers, TTL 2 to 4), every cell that fails consistency with
    its check (`cells`; a reported-only cell's tables are dropped), and the recorder's checks."""
    expected = {tr.key(j): str(j["sc_reference"]) for j in jobs}
    size_of = {tr.key(j): int(j["size"]) for j in jobs}
    out: dict[str, dict[str, Any]] = {}
    for arm in [a for a in ARMS if any(j["arm"] == a for j in jobs)]:
        fails = [r for r in rows if ir.is_failure(r) and _arm(r) == arm]
        t10 = [r for r in fails if ttl10_unplayable(r)]
        observed_only = [r for r in fails if r.get(TWIN_STATUS) == TWIN_PLAYED]
        played = [r for r in rows if not ir.is_failure(r) and _arm(r) == arm]
        cells: dict[tuple[int, int], list[Mapping[str, Any]]] = {}
        for r in played:
            cells.setdefault((int(size_of.get(tr.key(r), r.get("size") or DECIDING_SIZE)), _ttl(r)), []).append(r)
        bad_cells = {c: q for c, rs in sorted(cells.items()) if (q := consistency_problems(rs))}
        out[arm] = {"failures": [_fail_text(r) for r in fails if r not in t10 and r not in observed_only],
                    "ttl10_not_played": [_fail_text(r) for r in t10],
                    "ttl10_rows": sum(_ttl(r) == LIMIT_TTL for r in played),
                    "neutrality": neutrality_problems(played, expected, reference) + (
                        [f"{len(observed_only)} jobs' observed play failed while the unobserved twin played, e.g. "
                         f"{_fail_text(observed_only[0])}"] if observed_only else []),
                    "consistency": consistency_problems([r for c, rs in cells.items() if deciding_cell(*c)
                                                         for r in rs]),
                    "cells": {cell_name(*c): q for c, q in bad_cells.items()},
                    "recorder": recorder_problems(played),
                    "fund": fund_recorder_problems(played)}
    return out


def arm_outcome(checks: Mapping[str, Mapping[str, Any]]) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """D3's arm-level outcome (director rulings 2026-11-29): (problems that make the run invalid, per arm status).
    A neutrality difference on any cell of any arm: invalid. A required arm with a failed job or failing consistency
    on a deciding cell: invalid. `f40_v15` with a failed job: invalid; failing consistency on a deciding cell: not
    read, the run stays valid. A cell failing consistency has its tables dropped (`dropped_cells`, check named); on a
    reported-only cell that is all it does. A recorder check failing drops the arm's timing tables
    (`timing_tables`), a fund recorder check its fund tables (`fund_tables`), never the reading or validity."""
    invalid: list[str] = []
    status: dict[str, dict[str, Any]] = {}
    for arm, c in checks.items():
        bad = {k: list(c[k]) for k in ("failures", "neutrality", "consistency") if c[k]}
        if arm in REQUIRED and bad:
            invalid += [f"required arm {arm}: {k}: {v[:2]}" for k, v in bad.items()]
        elif arm == V15 and (bad.get("failures") or bad.get("neutrality")):
            invalid += [f"{arm}: {k}: {bad[k][:2]}" for k in ("failures", "neutrality") if k in bad]
        elif bad.get("neutrality"):  # not reached with today's arms; kept so no arm escapes the rule
            invalid += [f"{arm}: neutrality: {bad['neutrality'][:2]}"]
        st_ = READ if not bad else NOT_READ
        played10 = not c["ttl10_not_played"] and c.get("ttl10_rows", 0) > 0
        status[arm] = {"status": st_, "failing": bad, "ttl10": "played" if played10 else NOT_PLAYED,
                       "ttl10_failures": list(c["ttl10_not_played"]),
                       "dropped_cells": dict(c.get("cells") or {}),
                       "timing_tables": "dropped" if c.get("recorder") else "kept",
                       "timing_failing": list(c.get("recorder") or []),
                       "fund_tables": "dropped" if c.get("fund") else "kept",
                       "fund_failing": list(c.get("fund") or [])}
    return invalid, status


def read_problems(rows: Sequence[Mapping[str, Any]], jobs: Sequence[Mapping[str, Any]],
                  reference: Mapping[Key, Mapping[str, Any]] | None) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """The whole run (D3): a missing / doubled / foreign row, a row of another horizon or lacking a registered field,
    a digest that differs across arms, TTLs or replicates (`m6_ttl_read.rows_problems`), and the arm-level outcome. A
    learned arm's TTL-10 jobs failed in both plays are taken out (its TTL-10 keys may then miss). Returns (invalid problems,
    per-arm status)."""
    checks = arm_checks(rows, jobs, reference)
    skip = {a for a, c in checks.items() if c["ttl10_not_played"]}
    kept = [r for r in rows if not ttl10_unplayable(r)]
    have = {tr.key(r) for r in kept}
    expected = {tr.key(j): int(j["horizon"]) for j in jobs}
    expected = {k: h for k, h in expected.items() if not (k[3] in skip and k[4] == str(LIMIT_TTL) and k not in have)}
    # failed jobs are reported per arm by the outcome; rows_problems' own failure line would double them
    base = [x for x in tr.rows_problems(kept, expected) if "failed jobs" not in x]
    invalid, status = arm_outcome(checks)
    return base + invalid, status


# --- readings (D4) ---

READING_RULE = (
    "design.md D4, at 12 producers, per arm that is read (k5_rf5 and f40_def required; f40_v15 only if the observer is "
    "consistent on it): (1) the cause at TTL 3: shares of lost consumer units by top-level class (supply_trace.GROUPS: "
    "a, b1, b2, b3, b4, c, d, declined, never bid), pooled over the episodes (class units / all lost consumer units), "
    f"with a bootstrap over worlds ({BOOTSTRAP_DRAWS} draws, worlds resampled with replacement, the pooled shares per "
    "draw, seeded by sha256(salt|size|arm|TTL)); a class is leading if it has the strictly largest share in at least "
    "90% of the draws and its pooled share leads the runner-up's by at least 0.10; otherwise no_single_cause with the "
    "two largest classes named; within b2 the largest sub-cause is named by the same rule on shares of b2's units "
    "(reported). (2) per class, the paired change in lost units per episode from TTL 2 to 3 and from 3 to 4: per world "
    "the mean over its episodes x replicates of (units at the higher TTL - units at the lower), the mean over worlds, "
    "floor = 3 standard errors over worlds: rises if the mean > floor, falls if < -floor, else level. Fewer than 2 "
    "worlds, or no lost unit: undefined.")
REPORTED = (
    "Reported, never deciding: the cause shares at TTL 2, 4 and 10 and at 42 producers; the change per class from TTL "
    "4 to 10 and from 2 to 3 at 42 producers; the paired change in delivered units against TTL 2; deaths, run-down and "
    "starvation shares, held inventory and the investment rejection rate; the chain timing tables; bids and claims "
    "beyond the accept turn's slots; the fund accounting tables; delivered units and fill rates against EXP-0139's; "
    "f40_def against f40_v15 per TTL; the per-world tables.")
NOT_REBUILT = (
    "The stacks were built at TTL 2. Neither was rebuilt or re-tuned for TTL 3, 4 or 10, so a cause at a longer TTL "
    "may be a habit of a TTL-2 stack rather than a property of the world. No fix was tested: every cause named here "
    "points to a decision or rule as a candidate (design.md D5), never to a measured improvement.")
TIMING_CAVEATS = (  # notes/supervisor-decisions.md, 2026-11-29
    "A (b2) unit is timed against the observer's own link, the latest input order live in the reservation's window, "
    "so that the table agrees with the (b2) class; the earliest live order follows (`ordered_first`, `arrival_first`). "
    "A re-order placed later wins the latest link.",
    "\"Held\" counts a bid accepted, reserved or completed. Under learned turn heads (f40_v15) an accepted bid may wait "
    "as a pending claim that holds no capacity; it counts as held, because the cycle results cannot tell a claim from "
    "a reservation.",
    "Input orders never funded and never accepted are shown over all placed input orders; never accepted is also "
    "shown over funded orders. Orders still open at the episode's end count only in the placed total.")
FUND_CAUTION = (  # task 1.4b (director, 2026-11-29)
    "The fund tables describe today's stacks under today's fund rule (stage 1 split by cut-off price, no carry-over, "
    "ADR-0025). They test no alternative rule: a share of the blocked shortfall over budget while budget sat unspent "
    "elsewhere makes the fund's split a candidate cause (design.md D5), never a measured improvement.")
FUND_RECORDED = (  # task 1.4b: what the fund recorder reads (eval/fund_trace.py)
    "per producer and cycle, around System.start_ordering: the stage-1 budget (domain funding_budgets before the "
    "call), whether it had a cut-off price, the tokens its new orders asked for (funding targets; an unbounded target "
    "asks for what it was granted, counted apart) and were granted (Order.tokens of funded orders after the call), the "
    "blocked shortfall (eval/baselines.blocked_shortfall per input, inbound before the cycle's own orders) at its "
    "replenish cost; around each producer's produce: the cut-off price that sets the next stage-1 share, whether it is "
    "stale (no bid accepted in the cycle before the share), the order kind and product of the cheapest accepted bid "
    "that set it, and the volume-weighted mean capacity-unit price and count of the bids accepted")
FUNDING_LAG = (  # notes/supervisor-decisions.md, 2026-11-29 (director)
    "Funding lag is always 0 or never: a producer order is funded in its first cycle or it expires. That rules out "
    "funding delay as a slow step of the chain and leaves only \"never funded\".")


def _f(x: Any) -> float:
    return float(x) if x not in (None, "") else 0.0


def class_units(row: Mapping[str, Any]) -> dict[str, float]:
    """A row's lost consumer units per top-level class (`supply_trace.GROUPS`), its b2 sub-causes and the total."""
    from ..eval.supply_trace import GROUPS

    out = {g: sum(_f(row.get(f"st_{k}")) for k in GROUPS[g]) for g in CLASS_ORDER}
    out.update({f"b2:{s}": _f(row.get(f"st_b2_{s}")) for s in B2_SUB_ORDER})
    out["lost"] = _f(row.get("st_lost_consumer_total"))
    return out


def world_sums(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """{world: class units, b2 sub-causes, lost, units, episodes} summed over the world's rows."""
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        w = out.setdefault(str(r["world"]), {})
        for k, v in {**class_units(r), "units": _f(r.get("units"))}.items():
            w[k] = w.get(k, 0.0) + v
        w["episodes"] = w.get("episodes", 0.0) + 1
    return out


def _seed(key: str) -> int:
    return int(hashlib.sha256(f"{BOOTSTRAP_SALT}|{key}".encode()).hexdigest()[:16], 16)


def top_frequency(ws: Mapping[str, Mapping[str, float]], names: Sequence[str], denom: str, seed_key: str
                  ) -> dict[str, float]:
    """The share of bootstrap draws (worlds resampled with replacement) in which each name has the strictly largest
    pooled share (a draw with no unit or a tie counts for none)."""
    worlds = sorted(ws)
    rng = random.Random(_seed(seed_key))
    n = len(worlds)
    vals = [[ws[w].get(c, 0.0) for w in worlds] for c in names]
    den = [ws[w].get(denom, 0.0) for w in worlds]
    counts = [0] * len(names)
    for _ in range(BOOTSTRAP_DRAWS):
        mult = [0] * n
        for _i in range(n):
            mult[rng.randrange(n)] += 1
        if sum(m * d for m, d in zip(mult, den)) <= 0:
            continue
        tot = [sum(m * v for m, v in zip(mult, row)) for row in vals]
        top = max(tot)
        if top > 0 and tot.count(top) == 1:
            counts[tot.index(top)] += 1
    return {c: counts[i] / BOOTSTRAP_DRAWS for i, c in enumerate(names)}


def leading_rule(ws: Mapping[str, Mapping[str, float]], names: Sequence[str], denom: str, seed_key: str
                 ) -> dict[str, Any]:
    """D4 item 1 on per-world sums: pooled shares of `names` over `denom`, the bootstrap's top frequency, and the
    reading `leading` (with its class) or `no_single_cause` (with the two largest); `undefined` below 2 worlds or with
    no unit."""
    total = sum(w.get(denom, 0.0) for w in ws.values())
    base: dict[str, Any] = {"worlds": len(ws), "episodes": int(sum(w.get("episodes", 0) for w in ws.values())),
                            "units": total}
    if len(ws) < 2 or total <= 0:
        return {**base, "reading": UNDEFINED, "class": None, "top_two": None, "shares": None,
                "note": "fewer than 2 worlds" if len(ws) < 2 else "no lost unit"}
    shares = {c: sum(w.get(c, 0.0) for w in ws.values()) / total for c in names}
    order = sorted(names, key=lambda c: (-shares[c], names.index(c)))
    freq = top_frequency(ws, names, denom, seed_key)
    lead = shares[order[0]] - shares[order[1]]
    is_leading = freq[order[0]] >= TOP_FREQUENCY and lead >= LEAD_MARGIN - 1e-12
    return {**base, "reading": LEADING if is_leading else NO_SINGLE_CAUSE, "class": order[0] if is_leading else None,
            "top_two": order[:2], "shares": shares, "top_frequency": freq, "lead": lead}


def cause_reading(rows: Sequence[Mapping[str, Any]], seed_key: str) -> dict[str, Any]:
    """The cause table of one size, arm and TTL: the top-level reading and, within b2, the sub-cause by the same
    rule (reported)."""
    ws = world_sums(rows)
    top = leading_rule(ws, CLASS_ORDER, "lost", seed_key)
    b2 = leading_rule({w: {**{s: v[f"b2:{s}"] for s in B2_SUB_ORDER}, "b2": v["b2_not_delivered"],
                           "episodes": v["episodes"]} for w, v in ws.items()}, B2_SUB_ORDER, "b2", seed_key + "|b2")
    return {**top, "b2_sub_cause": b2}


def change_label(mean: float | None, se: float | None) -> str:
    if mean is None or se is None:
        return UNDEFINED
    floor = FLOOR_SE * se
    return RISES if mean > floor else FALLS if mean < -floor else LEVEL


def paired_change(a_rows: Sequence[Mapping[str, Any]], b_rows: Sequence[Mapping[str, Any]],
                  value: Callable[[Mapping[str, Any]], float]) -> dict[str, Any]:
    """Per world the mean over its common (episode, replicate) keys of value(b) - value(a); mean and SE over worlds,
    floor 3 SE, the label (`rises` / `falls` / `level`, `undefined` below 2 worlds)."""
    a = {(str(r["world"]), str(r["episode"]), str(r["replicate"])): value(r) for r in a_rows}
    b = {(str(r["world"]), str(r["episode"]), str(r["replicate"])): value(r) for r in b_rows}
    per: dict[str, list[float]] = {}
    for k in sorted(set(a) & set(b)):
        per.setdefault(k[0], []).append(b[k] - a[k])
    diffs = [sum(v) / len(v) for _, v in sorted(per.items())]
    m, se = ir.mean_se(diffs)
    return {"mean": m, "se": se, "floor": None if se is None else FLOOR_SE * se, "worlds": len(diffs),
            "reading": change_label(m, se)}


def class_changes(a_rows: Sequence[Mapping[str, Any]], b_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """D4 item 2 for every top-level class (and the lost total, reported)."""
    return {c: paired_change(a_rows, b_rows, lambda r, c=c: class_units(r)[c]) for c in (*CLASS_ORDER, "lost")}


def _rows(rows: Sequence[Mapping[str, Any]], size_of: Mapping[str, int], size: int, arm: str, ttl: int
          ) -> list[Mapping[str, Any]]:
    return [r for r in rows if not ir.is_failure(r) and size_of.get(str(r["world"])) == size and r.get("arm") == arm
            and str(r.get(TTL_FIELD)) == str(ttl)]


def deciding_reading(rows: Sequence[Mapping[str, Any]], size_of: Mapping[str, int], arm: str) -> dict[str, Any]:
    """D4's two readings for one read arm at 12 producers, from its `st_*` cells at TTL 2, 3 and 4 only."""
    at = {t: _rows(rows, size_of, DECIDING_SIZE, arm, t) for t in TTLS}
    out: dict[str, Any] = {}
    if at[READ_TTL]:
        c = cause_reading(at[READ_TTL], f"{DECIDING_SIZE}|{arm}|{READ_TTL}")
        out["cause_at_ttl3"] = {"reading": c["reading"], "class": c["class"], "top_two": c["top_two"]}
        out["cause_at_ttl3_detail"] = c
    else:
        out["cause_at_ttl3"] = {"reading": NOT_PLAYED}
    out["change"], out["change_detail"] = {}, {}
    for lo, hi in CHANGE_PAIRS:
        name = f"{lo}_{hi}"
        if at[lo] and at[hi]:
            d = class_changes(at[lo], at[hi])
            out["change"][name] = {c: d[c]["reading"] for c in CLASS_ORDER}
            out["change_detail"][name] = d
        else:
            out["change"][name] = NOT_PLAYED
    return out


def side_effects(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Reported per arm and TTL: deaths, run-down and starvation shares over rows, held inventory, the investment
    rejection rate, delivered units, the fill rate and the turn items beyond the accept turn's slots."""
    n = len(rows)
    if not n:
        return {"rows": 0}

    def share(f: str) -> float:
        return sum(str(r.get(f)).lower() == "true" for r in rows) / n

    inv = [float(r["investment_rejection_rate"]) for r in rows if r.get("investment_rejection_rate") not in (None, "")]
    bk = [_f(r.get("beyond_k")) for r in rows if r.get("beyond_k") not in (None, "")]
    ordered = sum(_f(r.get("ordered_units")) for r in rows)
    return {"rows": n, "deaths": share("flag_dead"), "rundown": share("flag_rundown"),
            "starvation": share("flag_starved"),
            "holding_units_per_cycle": sum(_f(r.get("holding_units_per_cycle")) for r in rows) / n,
            "investment_rejection_rate": (sum(inv) / len(inv)) if inv else None,
            "units_per_episode": sum(_f(r.get("units")) for r in rows) / n,
            "fill": (sum(_f(r.get("fulfilled_units")) for r in rows) / ordered) if ordered else None,
            "beyond_k": sum(bk) if bk else None, "rows_beyond_k": sum(v > 0 for v in bk) if bk else None}


def against_exp0139(rows: Sequence[Mapping[str, Any]], reference: Mapping[Key, Mapping[str, Any]] | None
                    ) -> dict[str, Any]:
    """Reported: delivered units per episode and the fill rate of these rows and of EXP-0139's rows at the same keys
    (equal by neutrality where EXP-0139 holds the arm)."""
    ours = side_effects(rows)
    refs = [reference[tr.key(r)] for r in rows if reference is not None and tr.key(r) in reference]
    return {"units_per_episode": ours.get("units_per_episode"), "fill": ours.get("fill"),
            "exp0139_rows": len(refs),
            "exp0139_units_per_episode": side_effects(refs).get("units_per_episode") if refs else None,
            "exp0139_fill": side_effects(refs).get("fill") if refs else None}


def per_world(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ws = world_sums(rows)
    return {w: {"lost": v["lost"], "units": v["units"], "episodes": v["episodes"],
                "shares": ({c: v[c] / v["lost"] for c in CLASS_ORDER} if v["lost"] > 0 else None)}
            for w, v in sorted(ws.items())}


def reported_tables(rows: Sequence[Mapping[str, Any]], size_of: Mapping[str, int], arms_played: Mapping[int, list[str]],
                    reference: Mapping[Key, Mapping[str, Any]] | None,
                    timing_dropped: Mapping[str, Sequence[str]] | None = None,
                    fund_dropped: Mapping[str, Sequence[str]] | None = None) -> dict[str, Any]:
    """Every reported table (never deciding; nothing here enters `readings`). An arm whose recorder checks failed
    gets no chain timing table, only the failing check (D3); likewise the fund tables (task 1.4b)."""
    from ..eval.chain_timing import pool
    from ..eval.fund_trace import fund_tables

    out: dict[str, Any] = {}
    for s, arms in sorted(arms_played.items()):
        ttls = ALL_TTLS if s == DECIDING_SIZE else REPORTED_42["ttls"]
        at = {(a, t): _rows(rows, size_of, s, a, t) for a in arms for t in ttls}
        t_ = {"cause": {}, "side_effects": {}, "chain_timing": {}, "fund": {}, "against_exp0139": {},
              "per_world": {}, "change": {}, "units_vs_ttl2": {}}
        for a in arms:
            for k in t_:
                t_[k][a] = {}
            for t in ttls:
                r = at[(a, t)]
                if not r:
                    continue
                if not (s == DECIDING_SIZE and t == READ_TTL):  # the TTL-3 cause at 12 is the deciding reading
                    t_["cause"][a][str(t)] = cause_reading(r, f"{s}|{a}|{t}")
                t_["side_effects"][a][str(t)] = side_effects(r)
                if a not in (timing_dropped or {}):
                    t_["chain_timing"][a][str(t)] = pool(r)
                if a not in (fund_dropped or {}):
                    t_["fund"][a][str(t)] = fund_tables(r)
                t_["against_exp0139"][a][str(t)] = against_exp0139(r, reference)
                t_["per_world"][a][str(t)] = per_world(r)
                if t != ttls[0] and at[(a, ttls[0])]:
                    t_["units_vs_ttl2"][a][str(t)] = paired_change(at[(a, ttls[0])], r, lambda x: _f(x.get("units")))
            if a in (timing_dropped or {}):
                t_["chain_timing"][a] = {"dropped": list(timing_dropped[a])}
            if a in (fund_dropped or {}):
                t_["fund"][a] = {"dropped": list(fund_dropped[a])}
            pairs = [LIMIT_PAIR] if s == DECIDING_SIZE else [tuple(REPORTED_42["ttls"])]
            for lo, hi in pairs:
                if at.get((a, lo)) and at.get((a, hi)):
                    t_["change"][a][f"{lo}_{hi}"] = class_changes(at[(a, lo)], at[(a, hi)])
        if DEF in arms and V15 in arms:
            t_["f40_def_minus_f40_v15"] = {
                str(t): {"units": paired_change(at[(V15, t)], at[(DEF, t)], lambda x: _f(x.get("units"))),
                         "lost": paired_change(at[(V15, t)], at[(DEF, t)], lambda x: class_units(x)["lost"])}
                for t in ttls if at[(DEF, t)] and at[(V15, t)]}
        out[str(s)] = t_
    return out


def build_reading(rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Mapping[str, Any]],
                  status: Mapping[str, Mapping[str, Any]], plan: Plan, reference: Mapping[Key, Mapping[str, Any]] | None,
                  arms: Sequence[str] | None = None) -> dict[str, Any]:
    """`readings` (deciding: per arm at 12 producers its status and, if read, D4's two readings) and `reported`
    (every other table). A TTL-10 arm not played there is left out of the reported tables at TTL 10; a cell that
    failed consistency (`dropped_cells`) is left out of every table; an arm whose recorder checks failed gets no
    chain timing table (D3, director rulings 2026-11-29), one whose fund recorder checks failed no fund table."""
    size_of = {w: int(m["size"]) for w, m in meta.items()}
    drop = {a for a, v in status.items() if v.get("ttl10_failures")}  # D1: not played at TTL 10
    cells = {(a, c) for a, v in status.items() for c in (v.get("dropped_cells") or {})}
    rows = [r for r in rows if not ir.is_failure(r)
            and not (r.get("arm") in drop and str(r.get(TTL_FIELD)) == str(LIMIT_TTL))
            and (r.get("arm"), cell_name(size_of.get(str(r["world"]), DECIDING_SIZE), int(r[TTL_FIELD]))) not in cells]
    timing_dropped = {a: list(v.get("timing_failing") or []) for a, v in status.items()
                      if v.get("timing_tables") == "dropped"}
    fund_dropped = {a: list(v.get("fund_failing") or []) for a, v in status.items()
                    if v.get("fund_tables") == "dropped"}
    readings: dict[str, Any] = {}
    detail: dict[str, Any] = {}
    for a in ARMS:
        if (arms is not None and a not in arms) or DECIDING_SIZE not in plan.sizes:
            readings[a] = {"status": NOT_PLAYED}
        elif a == V15 and not plan.v15:
            readings[a] = {"status": CUT}
        elif a not in status:
            readings[a] = {"status": NOT_PLAYED}
        elif status[a]["status"] != READ:
            readings[a] = {"status": NOT_READ, "failing": status[a]["failing"]}
        else:
            d = deciding_reading(rows, size_of, a)
            readings[a] = {"status": READ, "cause_at_ttl3": d["cause_at_ttl3"], "change": d["change"]}
            detail[a] = {k: v for k, v in d.items() if k.endswith("_detail")}
    arms_played: dict[int, list[str]] = {}
    for s in SIZES:
        have = [a for a in ARMS if any(size_of.get(str(r["world"])) == s and r.get("arm") == a for r in rows)]
        if have:
            arms_played[s] = have
    return {"readings": readings, "detail": detail,
            "reported": reported_tables(rows, size_of, arms_played, reference, timing_dropped, fund_dropped)}


def reading_doc(pins: Mapping[str, Any], problems: Sequence[str], status: Mapping[str, Any],
                rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Mapping[str, Any]] | None, plan: Plan,
                reference: Mapping[Key, Mapping[str, Any]] | None) -> dict[str, Any]:
    filt = dict(pins.get("filters") or {})
    doc: dict[str, Any] = {"format": READING_FORMAT, "dry_run": bool(pins.get("dry_run")),
                           "note": "dry run: not a reading" if pins.get("dry_run") else None, "plan": plan.to_dict(),
                           "neutrality": pins.get("neutrality"), "paths": dict(PATHS), "rule": READING_RULE,
                           "reported_note": REPORTED, "not_rebuilt": NOT_REBUILT, "timing_caveats": list(TIMING_CAVEATS),
                           "rows": len(rows), "arms": dict(status), "invalid": list(problems)}
    if problems or meta is None:
        return {**doc, "reading": INVALID}
    return {**doc, "reading": "valid", **build_reading(rows, meta, status, plan, reference, filt.get("arms"))}


# --- RESULT.md skeleton ---

RESULT_MARKER = ("<!-- m6_supply_ttl skeleton: the driver rewrites this file while this line is here; delete the line "
                 "once you edit it -->")
_fmt = ir._fmt


def result_skeleton(reading: Mapping[str, Any]) -> str:
    L = [RESULT_MARKER, "# EXP-NNNN: what loses the consumer units when the TTL grows (add-supply-cause-by-ttl)", ""]
    if reading.get("dry_run"):
        L += ["**Dry run: not a reading.**", ""]
    L += ["## Question", "", "On EXP-0139's worlds at 12 producers, which supply-side cause loses each stack's consumer "
          "units at TTL 3, when the calendar allows the raw -> intermediate -> final chain, and which causes fall or "
          "rise as the TTL grows from 2 to 3 to 4 (TTL 10 as a limit case)? (design.md D4)", "",
          "## Result (plain English)", "", NOT_REBUILT, "", "TODO (task 2.1).", "",
          "## Caveats of the chain timing tables", "", *[f"- {c}" for c in TIMING_CAVEATS], ""]
    if reading.get("reading") == INVALID:
        return "\n".join(L + ["## Reading", "", "**invalid**: no reading.", "",
                              *[f"- {p}" for p in reading["invalid"]], ""])
    L += ["## Arms", "", "| arm | path | checks | TTL 10 | cells dropped (consistency) | timing tables | fund tables |",
          "|---|---|---|---|---|---|---|"]
    for a in ARMS:
        st_ = reading["arms"].get(a)
        if st_ is None:
            L.append(f"| {a} | {PATHS[a]} | not played | – | – | – | – |")
            continue
        dropped = st_.get("dropped_cells") or {}
        L.append(f"| {a} | {PATHS[a]} | {st_['status']}"
                 + (f" ({'; '.join(st_['failing'])})" if st_['failing'] else "") + f" | {st_['ttl10']} | "
                 + (", ".join(sorted(dropped)) or "none") + " | "
                 + (f"dropped ({st_['timing_failing'][0][:120]})" if st_.get("timing_tables") == "dropped"
                    else "kept") + " | "
                 + (f"dropped ({st_['fund_failing'][0][:120]})" if st_.get("fund_tables") == "dropped"
                    else "kept") + " |")
    L += ["", "## Readings (deciding: D4, 12 producers)", "", reading["rule"], "",
          "| arm | status | cause at TTL 3 | class | two largest | change 2 -> 3 | change 3 -> 4 |",
          "|---|---|---|---|---|---|---|"]
    for a in ARMS:
        x = reading["readings"][a]
        if x["status"] != READ:
            L.append(f"| {a} | {x['status']} | – | – | – | – | – |")
            continue
        c = x["cause_at_ttl3"]

        def ch(v: Any) -> str:
            return v if isinstance(v, str) else ", ".join(f"{k} {r}" for k, r in v.items() if r != LEVEL) or "all level"

        L.append(f"| {a} | read | {c['reading']} | {c.get('class') or '–'} | "
                 f"{', '.join(c.get('top_two') or []) or '–'} | {ch(x['change']['2_3'])} | {ch(x['change']['3_4'])} |")
    rep = reading["reported"].get(str(DECIDING_SIZE), {})
    L += ["", "## Leading cause and deliveries per TTL (12 producers)", "",
          "The cause at TTL 3 is the deciding reading; the cause at TTL 2, 4 and 10, the delivered units per episode "
          "and the fill rate are reported only.", "",
          "| arm | TTL | cause | delivered units / episode | fill rate |", "|---|---:|---|---:|---:|"]
    for a in ARMS:
        for t in ALL_TTLS:
            c = (reading["detail"].get(a, {}).get("cause_at_ttl3_detail") if t == READ_TTL
                 else rep.get("cause", {}).get(a, {}).get(str(t)))
            se_ = rep.get("side_effects", {}).get(a, {}).get(str(t))
            if not c and not se_:
                continue
            cause = ("–" if not c else f"leading {c['class']}" if c.get("reading") == LEADING
                     else f"{c.get('reading')} ({', '.join(c.get('top_two') or [])})")
            L.append(f"| {a} | {t} | {cause} | {_fmt((se_ or {}).get('units_per_episode'), 1)} | "
                     f"{_fmt((se_ or {}).get('fill'), 3)} |")
    L += ["", "## Cause shares (12 producers; TTL 3 deciding, the rest reported)", "",
          "| arm | TTL | " + " | ".join(CLASS_ORDER) + " | lost | worlds |",
          "|---|---:|" + "---:|" * (len(CLASS_ORDER) + 2)]
    for a in ARMS:
        for t in ALL_TTLS:
            c = (reading["detail"].get(a, {}).get("cause_at_ttl3_detail") if t == READ_TTL
                 else rep.get("cause", {}).get(a, {}).get(str(t)))
            if not c:
                continue
            sh = c.get("shares") or {}
            L.append(f"| {a} | {t} | " + " | ".join(_fmt(sh.get(k), 3) for k in CLASS_ORDER)
                     + f" | {_fmt(c.get('units'), 0)} | {c.get('worlds')} |")
    L += ["", "## TTL 10, a limit case (reported, never deciding)", "",
          "| arm | units vs TTL 2 (mean, floor) | deaths | run-down | starvation | holding / cycle | investment "
          "rejection | beyond slots |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for a in ARMS:
        se_ = rep.get("side_effects", {}).get(a, {}).get(str(LIMIT_TTL))
        if not se_:
            continue
        u = rep.get("units_vs_ttl2", {}).get(a, {}).get(str(LIMIT_TTL)) or {}
        L.append(f"| {a} | {_fmt(u.get('mean'), 1)} ({_fmt(u.get('floor'), 1)}) | {_fmt(se_['deaths'], 3)} | "
                 f"{_fmt(se_['rundown'], 3)} | {_fmt(se_['starvation'], 3)} | {_fmt(se_['holding_units_per_cycle'], 2)}"
                 f" | {_fmt(se_['investment_rejection_rate'], 3)} | {_fmt(se_['beyond_k'], 0)} |")
    L += ["", "## Chain timing (reported)", "", FUNDING_LAG, "",
          "TODO (task 2.1): from `reported.<size>.chain_timing` in reading.json.", ""]
    L += fund_section(reading)
    L += [ "## What it leads to (design.md D5; a candidate, not a tested fix)", "", "TODO (task 2.1).", "",
          "## Conclusions", "", "TODO (task 2.1).", ""]
    return "\n".join(L)


def fund_section(reading: Mapping[str, Any]) -> list[str]:
    """RESULT.md's fund accounting paragraph and tables (task 1.4b; reported only, from `reported.<size>.fund`)."""
    L = ["## Fund accounting (reported, never deciding)", "",
         "What the tables show: per arm and TTL, how much of each cycle's investment fund the producers' orders "
         "actually received; the tokens asked for and not granted, against the budget left unspent at other "
         "producers in the same cycle (their overlap is the part of the unmet asks that unspent budget elsewhere "
         "could have covered); and the cost of the inputs the producers' waiting reservations still lacked (the "
         "blocked shortfall), split into the part beyond the producer's own stage-1 budget, the part within budget "
         "that was not ordered, ordered but not funded, and ordered and funded. By producer role (final, "
         "intermediate, raw): the fund share against the share of asked-for tokens and of blocked-shortfall cost, and "
         "the cut-off price that set each stage-1 share (its mean, how often it was stale, which order kind set it).",
         "", FUND_CAUTION, "", "TODO (task 2.1): read the tables below in plain English.", ""]
    rows, roles = [], []
    for s in SIZES:
        fund = reading.get("reported", {}).get(str(s), {}).get("fund", {})
        for a in ARMS:
            per = fund.get(a) or {}
            if "dropped" in per:
                rows.append(f"| {s} | {a} | dropped: {per['dropped'][0][:120]} |" + " – |" * 7)
                continue
            for t, x in sorted(per.items(), key=lambda kv: int(kv[0])):
                sh = x["shortfall"]["shares"]
                rows.append(f"| {s} | {a} | {t} | {_fmt(x['fund']['spent_share'], 3)} | "
                            f"{_fmt(x['asked']['unmet_share_of_asked'], 3)} | "
                            f"{_fmt(x['unspent_elsewhere']['overlap_share_of_unmet'], 3)} | "
                            + " | ".join(_fmt(sh.get(k), 3) for k in ("over_budget", "within_budget_not_ordered",
                                                                       "ordered_not_funded", "ordered_and_funded"))
                            + " |")
                for r, y in x["by_role"].items():
                    c = y["cutoff"]
                    top = max(c["set_by"].items(), key=lambda kv: kv[1] or 0.0)[0] if any(c["set_by"].values()) else "–"
                    roles.append(f"| {s} | {a} | {t} | {r} | {_fmt(y['shares']['fund'], 3)} | "
                                 f"{_fmt(y['shares']['asked'], 3)} | {_fmt(y['shares']['shortfall_cost'], 3)} | "
                                 f"{_fmt(c['mean'], 3)} | {_fmt(y['accepted']['mean_weighted_price'], 3)} | "
                                 f"{_fmt(c['stale_share'], 3)} | {top} |")
    if rows:
        L += ["| size | arm | TTL | fund spent | asked not granted / asked | overlap / not granted | shortfall over "
              "budget | within budget, not ordered | ordered, not funded | ordered and funded |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|", *rows, "",
              "| size | arm | TTL | role | fund share | asked share | shortfall cost share | mean cut-off | mean "
              "weighted price | stale | set mostly by |", "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
              *roles, ""]
    return L


def _finish(out: Path, problems: Sequence[str], status: Mapping[str, Any], rows: Sequence[Mapping[str, Any]],
            meta: Mapping[str, Mapping[str, Any]] | None, plan: Plan, reference: Mapping[Key, Mapping[str, Any]] | None,
            log: Callable[[str], None]) -> int:
    pins = json.loads((out / RUN_FILE).read_text())
    doc = ir._canon_json(reading_doc(pins, problems, status, rows, meta, plan, reference))
    ir._write_atomic(out / READING_FILE, json.dumps(doc, indent=1, sort_keys=True) + "\n")
    path = out / "RESULT.md"
    if not path.exists() or RESULT_MARKER in path.read_text().splitlines()[:1]:
        ir._write_atomic(path, result_skeleton(doc))
    if problems:
        log(f"[supply_ttl] invalid: {list(problems)[:3]}")
        return INVALID_EXIT
    log(f"[supply_ttl] done: {len(rows)} rows, readings {json.dumps(doc.get('readings'))[:600]}")
    return 0


# --- refusals ---


def prereg_problems() -> list[str]:
    """A real timing, size or run needs the pinned v32 (task 1.4): pinned, present, SHA-256 equal to the pin, its
    format, and the document rebuilt from the code equal to the file (the differing sections named)."""
    if not PREREG_V32_SHA256:
        return ["no pinned m6_prereg_v32.json (task 1.4: freeze and pin it)"]
    if sr._sha(PREREG_V32_PATH) != PREREG_V32_SHA256:
        return ["m6_prereg_v32.json does not match its pinned SHA-256"]
    doc = json.loads(PREREG_V32_PATH.read_text())
    if doc.get("format") != PREREG_FORMAT:
        return [f"m6_prereg_v32.json is not a {PREREG_FORMAT} document"]
    diff = ir.prereg_diff(doc, json.loads(json.dumps(registered_prereg_v32())))
    return [f"the v32 pre-registration differs from the code in {diff}"] if diff else []


def real_problems(exp0139: str | Path, turn_models: str, start_models: str, source_commit: str,
                  filters: Mapping[str, Any]) -> list[str]:
    """Every real-run refusal: the pin, the EXP-0139 input hashes, the checkpoints, the source commit, a host that
    is not x86, a filter."""
    p = (prereg_problems() + sr.input_problems(exp0139) + tr.checkpoint_problems(turn_models, start_models)
         + ir.commit_problems(source_commit) + arch_problems())
    set_ = sorted(k for k, v in filters.items() if v is not None)
    return p + ([f"a filter is set ({set_})"] if set_ else [])


# --- --mode run ---


def job_fingerprint() -> str:
    """Job construction, the observer seam and this read's cells (with the TTL read's job fingerprint): a resume
    needs the same."""
    from ..eval import chain_timing as ct
    from ..eval import supply_trace as st

    return ir._sources([read_jobs, planned, history_for, play_supply_job, _observed, _Recorders, comparable, row_diff,
                        comparable_sha, ct.ChainTimingObserver, st.SupplyObserver, st.history_cycles_for]) + ":" + \
        tr.job_fingerprint() + ":" + observer_fingerprint() + ":" + chain_timing_fingerprint() + ":" + \
        fund_trace_fingerprint()


def _filters(**kw: Any) -> dict[str, Any]:
    return {k: (None if v is None else (sorted(v.items()) if isinstance(v, Mapping) else
                                       sorted(v) if isinstance(v, (list, tuple, set)) else v)) for k, v in kw.items()}


def run(out_dir: str | Path, *, exp0139: str | Path, turn_models: str, start_models: str, workers: int = 1,
        source_commit: str = "", dry_run: bool = False, sizes_path: str | Path | None = None,
        worlds: Mapping[int, int] | None = None, horizon: int | None = None, episodes: int | None = None,
        replicates: Sequence[int] | None = None, arms: Sequence[str] | None = None, ttls: Sequence[int] | None = None,
        job_fn: JobFn = play_supply_job, segment_rows: int = 0, log: Callable[[str], None] = print) -> int:
    """The read end to end, resumable on the same `out_dir`: the replays in segments, then validity (D3) and the
    readings (D4). Exit 0, 2 (invalid), 3 (sizes.json says no run). Off the registered horizon a dry run's every job
    has its unobserved twin as the neutrality reference."""
    filters = _filters(worlds=worlds, horizon=horizon, episodes=episodes, replicates=replicates, arms=arms, ttls=ttls)
    sizes_doc = json.loads(Path(sizes_path).read_text()) if sizes_path else None
    if not dry_run:
        p = real_problems(exp0139, turn_models, start_models, source_commit, filters)
        p += (["a real run needs --sizes (sizes.json from --mode size)"] if sizes_doc is None
              else sizes_problems(sizes_doc))
        ir.refuse(p)
    elif sr.input_problems(exp0139):
        raise ValueError("; ".join(sr.input_problems(exp0139)))
    if sizes_doc is not None and not sizes_doc.get("run"):
        log(f"[supply_ttl] sizes.json says the read must not run: {sizes_doc.get('reason')}")
        return SIZE_EXIT
    out, src = Path(out_dir), Path(exp0139)
    doc = sr.load_selection(src / SELECTION_FILE)
    plan = Plan.from_dict(sizes_doc["plan"]) if sizes_doc is not None else Plan()
    sizes = tuple(sorted(worlds)) if worlds is not None else SIZES
    horizons = {s: horizon for s in SIZES} if horizon is not None else dict(HORIZONS)
    mode = TWIN if horizon is not None and any(horizon != HORIZONS[s] for s in sizes) else EXP0139
    pins = json.loads(json.dumps({
        "format": RUN_FORMAT, "dry_run": dry_run, "source_commit": source_commit, "prereg": PREREG_V32_SHA256,
        "job_fingerprint": job_fingerprint() if job_fn is play_supply_job else f"injected:{job_fn.__name__}",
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
        log(f"[supply_ttl] resume in {out}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        ir._write_atomic(run_path, json.dumps({**pins, "started": time.time()}, indent=1, sort_keys=True) + "\n")
    for name in (SELECTION_FILE, LOCK_FILE):  # the registered inputs travel with the result (recompute reads them)
        (out / name).write_bytes((src / name).read_bytes())
    jobs = read_jobs(doc, out / SELECTION_FILE, plan, horizons, turn_models, start_models, worlds=worlds,
                     episodes=episodes, replicates=replicates, arms=arms, ttls=ttls, all_twin=mode == TWIN)
    rows = ir.load_segments(out, READ_SEGMENT)
    bad = tr.resume_rows_problems(rows, jobs)
    if bad:
        raise ValueError("; ".join(bad))
    done = {tr.key(r) for r in rows}
    left = [j for j in jobs if tr.key(j) not in done]
    log(f"[supply_ttl] jobs: {len(jobs)} ({sum(j['sc_reference'] == TWIN for j in jobs)} with a twin; {len(done)} "
        f"saved, {len(left)} to play), neutrality {mode}")
    with ir.WorkerPool(job_fn, workers, out / LIVE_FILE) as wp:
        rows += wp.stream(left, lambda rs: ir.save_segment(out, READ_SEGMENT, rs),
                          segment_rows or max(8, 4 * max(1, workers)), stamp=True)
    rows = sorted(rows, key=tr.key)
    ir._write_atomic(out / ROWS_FILE, ir._jsonl(rows))
    reference = load_reference(src / REFERENCE_FILE)
    problems, status = read_problems(rows, jobs, reference if mode == EXP0139 else None)
    return _finish(out, problems, status, rows, sr.world_meta(doc), plan, reference, log)


# --- --mode recompute ---


def recompute_sample(rows: Sequence[Mapping[str, Any]], size_of: Mapping[str, int]) -> list[Mapping[str, Any]]:
    """Per size and arm played, the first `RECOMPUTE_SAMPLE[size]` rows in sha256(salt|world|episode|replicate|arm|
    ttl) order."""
    out = []
    for s in SIZES:
        for a in ARMS:
            cand = [r for r in rows if not ir.is_failure(r) and r.get("arm") == a and size_of.get(str(r["world"])) == s]
            cand.sort(key=lambda r: hashlib.sha256("|".join([RECOMPUTE_SALT, *tr.key(r)]).encode()).hexdigest())
            out += cand[:RECOMPUTE_SAMPLE[s]]
    return out


def replay_problems(rows: Sequence[Mapping[str, Any]], jobs: Sequence[Mapping[str, Any]], workers: int,
                    job_fn: JobFn) -> tuple[list[str], int]:
    """Replay the sample's jobs and compare every field but timing (incl. the `st_*` / `ct_*` cells and the twin's
    hash); (problems, replayed)."""
    by = {tr.key(j): j for j in jobs}
    size_of = {str(j["world"]): int(j["size"]) for j in jobs}
    sample = recompute_sample(rows, size_of)
    if not sample:
        return [], 0
    if sr.host_arch() not in X86:
        return [f"replay sample: host {sr.host_arch()!r} is not x86, the learned rows would differ"], 0
    with ir.WorkerPool(job_fn, workers) as wp:
        again = wp([by[tr.key(r)] for r in sample])
    want = {tr.key(r): r for r in sample}
    skip = (*TWIN_EXCLUDE, "sc_play_seconds", "sc_twin_seconds")
    p = []
    for a in again:
        r = want.get(tr.key(a))
        d = sorted(k for k in set(a) | set(r or {}) if k not in skip and (r or {}).get(k) != a.get(k))
        if r is None or d:
            p.append(f"replay {tr.key(a)} differs in {d[:5]}")
    return p, len(again)


def recompute(out_dir: str | Path, *, exp0139: str | Path, turn_models: str = "", start_models: str = "",
              workers: int = 1, job_fn: JobFn = play_supply_job, log: Callable[[str], None] = print) -> int:
    """`--mode recompute`: rebuild `reading.json` from `episode_rows.jsonl` (validity re-checked against EXP-0139's
    rows and the twins' hashes) and replay the registered sample (checkpoints from the flags, else the pinned paths).
    MATCH 0; MISMATCH or invalid (recorded or rebuilt) 2."""
    out = Path(out_dir)
    recorded = json.loads((out / READING_FILE).read_text())
    pins = json.loads((out / RUN_FILE).read_text())
    problems: list[str] = []
    status: dict[str, Any] = {}
    meta, reference = None, None
    rows: list[dict[str, Any]] = []
    jobs: list[dict[str, Any]] = []
    plan = Plan.from_dict(pins["plan"])
    try:
        doc = sr.load_selection(out / SELECTION_FILE)
        meta = sr.world_meta(doc)
        rows = [json.loads(x) for x in (out / ROWS_FILE).read_text().splitlines() if x.strip()]
        f = dict(pins.get("filters") or {})
        worlds = {int(s): int(n) for s, n in f["worlds"]} if f.get("worlds") else None
        horizons = {s: int(f["horizon"]) for s in SIZES} if f.get("horizon") else dict(HORIZONS)
        tm, sm = turn_models or pins["turn_models"], start_models or pins["start_models"]
        jobs = read_jobs(doc, out / SELECTION_FILE, plan, horizons, tm, sm, worlds=worlds, episodes=f.get("episodes"),
                         replicates=f.get("replicates"), arms=f.get("arms"), ttls=f.get("ttls"),
                         all_twin=pins["neutrality"] == TWIN)
        if not pins.get("dry_run"):
            problems += sr.input_problems(exp0139)
        reference = load_reference(Path(exp0139) / REFERENCE_FILE)
        bad, status = read_problems(rows, jobs, reference if pins["neutrality"] == EXP0139 else None)
        problems += bad
    except (ValueError, OSError, KeyError) as exc:
        problems.append(f"recompute: {exc}")
    rebuilt = ir._canon_json(reading_doc(pins, problems, status, rows, meta, plan, reference))
    if recorded.get("reading") == INVALID or rebuilt.get("reading") == INVALID:
        log(f"[supply_ttl] recompute: invalid (recorded {recorded.get('invalid')}, rebuilt {rebuilt.get('invalid')})")
        return INVALID_EXIT
    rp, n = replay_problems(rows, jobs, workers, job_fn)
    diff = sorted(k for k in set(rebuilt) | set(recorded) if rebuilt.get(k) != recorded.get(k))
    if diff or rp:
        log(f"[supply_ttl] recompute: MISMATCH in {diff} {rp[:3]}")
        return INVALID_EXIT
    log(f"[supply_ttl] recompute: MATCH ({json.dumps(rebuilt['readings'])[:400]}; {n} jobs replayed)")
    return 0


# --- --mode timing ---


def timing_jobs(doc: Mapping[str, Any], selection_path: str | Path, horizons: Mapping[int, int], turn_models: str,
                start_models: str, sizes: Sequence[int] = SIZES) -> list[dict[str, Any]]:
    """sizing.md step 1: per size the first kept world's first episode, replicate 0, every arm the size plays at TTL
    2 and 4 (and at 12 TTL 10), observer on, each with its twin (the plain seconds and neutrality)."""
    ttls = {12: (2, 4, LIMIT_TTL), 42: (2, 4)}
    full = Plan(twin_replicates=[0, 1])
    out = []
    for s in sizes:
        js = read_jobs(doc, selection_path, full, horizons, turn_models, start_models, worlds={s: 1}, episodes=1,
                       replicates=[0], all_twin=True)
        base = {(j["arm"]): j for j in js if int(j[TTL_FIELD]) == 2}
        arms = list(base) if s == 12 else [a for a in REPORTED_42["arms"] if a in base]
        out += [{**base[a], TTL_FIELD: t, "sc_history": history_for(t)} for a in arms for t in ttls[s]]
    return out


def run_timing(out_dir: str | Path, *, exp0139: str | Path, turn_models: str, start_models: str, workers: int = 1,
               source_commit: str = "", dry_run: bool = False, horizon: int | None = None,
               sizes: Sequence[int] | None = None, job_fn: JobFn = play_supply_job,
               log: Callable[[str], None] = print) -> int:
    """`timing.json`: per size, arm and TTL the observed and the plain seconds; the timed rows checked (twins, EXP-0139
    where it holds the key, consistency). A learned arm whose TTL-10 job fails in both the observed and the
    unobserved play is recorded as not playing TTL 10; an observed-only failure (a neutrality difference), any other
    failure, a missing cell or a check: exit 2."""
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
    jobs = timing_jobs(doc, src / SELECTION_FILE, horizons, turn_models, start_models, sz)
    t0 = time.perf_counter()
    with ir.WorkerPool(job_fn, workers) as wp:
        rows = wp(jobs)
    wall = time.perf_counter() - t0
    checks = arm_checks(rows, jobs, None)
    problems, status = arm_outcome(checks)  # D3's outcome: f40_v15 inconsistent is recorded, not a timing problem
    for a, c in checks.items():
        if a == K5 and c["ttl10_not_played"]:
            problems.append(f"k5_rf5 cannot play TTL 10 (design.md D1: to the director): {c['ttl10_not_played'][:1]}")
    if horizon is None:  # EXP-0139's rows at the same keys (k5_rf5 / f40_v15, TTL 2 and 4)
        reference = load_reference(src / REFERENCE_FILE)
        diff = [tr.key(r) for r in rows if not ir.is_failure(r) and tr.key(r) in reference
                and row_diff(r, reference[tr.key(r)])]
        if diff:
            problems.append(f"{len(diff)} timed rows differ from EXP-0139's, e.g. {diff[:2]}")
    size_of = {w: int(m["size"]) for w, m in sr.world_meta(doc).items()}
    seconds: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for r in rows:
        if ir.is_failure(r):
            continue
        seconds.setdefault(str(size_of[str(r["world"])]), {}).setdefault(str(r["arm"]), {})[str(r[TTL_FIELD])] = {
            "observed": _f(r["sc_play_seconds"]), "plain": _f(r.get("sc_twin_seconds"))}
    ttl10_arms = [a for a in ARMS if not checks.get(a, {}).get("ttl10_not_played")]
    missing = [f"{j['size']}/{j['arm']}/{j[TTL_FIELD]}" for j in jobs
               if str(j[TTL_FIELD]) not in seconds.get(str(j["size"]), {}).get(str(j["arm"]), {})
               and not (int(j[TTL_FIELD]) == LIMIT_TTL and j["arm"] not in ttl10_arms)]
    if missing:
        problems.append(f"no timing for {missing}")
    tdoc = {"format": TIMING_FORMAT, "dry_run": dry_run, "source_commit": source_commit, "prereg": PREREG_V32_SHA256,
            "host_arch": sr.host_arch(), "workers": int(workers), "cpu_count": os.cpu_count(),
            "horizons": {str(s): int(horizons[s]) for s in sz}, "seconds": seconds, "wall_seconds": wall,
            "jobs": len(jobs), "ttl10_arms": ttl10_arms,
            "ttl10_failures": {a: c["ttl10_not_played"] for a, c in checks.items() if c["ttl10_not_played"]},
            "arms": status,
            "beyond_k": {f"{tr.key(r)[3]}@{tr.key(r)[4]}": r.get("beyond_k") for r in rows if not ir.is_failure(r)},
            "invalid": problems}
    ir._write_atomic(out / "timing.json", tr.timing_text(tdoc))
    log(f"[supply_ttl] timing {json.dumps(seconds)} {problems}")
    return INVALID_EXIT if problems else 0


# --- --mode size (sizing.md's rule) ---


@dataclass
class SizeConfig:
    """sizing.md's numbers (frozen into v32 by task 1.4)."""

    tranche_vcpu_h: float = 30.0
    stop_factor: float = 1.5
    workers: int = 8  # ccx33
    # the measured ccx33 worker life outside the job (EXP-0139: 124 s creation -> launch, 21 s exit -> destroy), the
    # value v30 and v31 froze; worker life before the size step is in `billed_so_far`
    setup_seconds: float = 145.0


def job_seconds(timing: Mapping[str, Any], size: int, arm: str, ttl: int) -> tuple[float, float]:
    """(observed, plain) seconds of one job; TTL 3 priced as the mean of the timed TTL 2 and 4 (sizing.md)."""
    sec = timing["seconds"][str(size)][arm]
    if ttl == 3 and "3" not in sec:
        return ((float(sec["2"]["observed"]) + float(sec["4"]["observed"])) / 2,
                (float(sec["2"]["plain"]) + float(sec["4"]["plain"])) / 2)
    return float(sec[str(ttl)]["observed"]), float(sec[str(ttl)]["plain"])


def estimate(timing: Mapping[str, Any], plan: Plan, cfg: SizeConfig) -> dict[str, Any]:
    """Every job of the plan at its measured cost (observed + the twin's plain seconds where it has one); wall =
    max(CPU-s / workers, the longest job); billed = (wall + setup) x workers / 3600."""
    cpu: dict[str, float] = {}
    count: dict[str, int] = {}
    longest = 0.0
    for s in SIZES:
        for i in range(KEPT[s]):
            for _ep in range(EPISODES_PER_WORLD):
                for a in ARMS:
                    for t in ALL_TTLS:
                        for rep in REPLICATES:
                            ref = planned(plan, s, i, a, t, rep)
                            if ref is None:
                                continue
                            obs, plain = job_seconds(timing, s, a, t)
                            c = obs + (plain if ref == TWIN else 0.0)
                            k = f"{s}/{a}/{t}"
                            cpu[k] = cpu.get(k, 0.0) + c
                            count[k] = count.get(k, 0) + 1 + (ref == TWIN)
                            longest = max(longest, c)
    w = max(1, cfg.workers)
    total = sum(cpu.values())
    wall = max(total / w, longest)
    return {"cpu_seconds": dict(sorted(cpu.items())), "episodes": dict(sorted(count.items())),
            "cpu_seconds_total": total, "wall_seconds": wall, "longest_job_seconds": longest,
            "billed_vcpu_h": (wall + cfg.setup_seconds) * w / 3600.0}


def size_rule(timing: Mapping[str, Any], billed_so_far: float, cfg: SizeConfig | None = None) -> dict[str, Any]:
    """sizing.md: plan at most (tranche - billed so far) / stop factor; cut in SIZE_CUTS order until it fits; below
    the floor (every cut applied), or an invalid timing: no run."""
    cfg = SizeConfig() if cfg is None else cfg
    limit = (cfg.tranche_vcpu_h - billed_so_far) / cfg.stop_factor
    plan = Plan(ttl10_arms=[a for a in ARMS if a in timing.get("ttl10_arms", ARMS)])
    default = estimate(timing, plan, cfg)
    cuts: list[str] = []
    for name in SIZE_CUTS:
        if estimate(timing, plan, cfg)["billed_vcpu_h"] <= limit:
            break
        plan = apply_cut(plan, name)
        cuts.append(name)
    est = estimate(timing, plan, cfg)
    timing_ok = not timing.get("invalid") and K5 in plan.ttl10_arms
    run_ = timing_ok and est["billed_vcpu_h"] <= limit
    reason = (None if run_ else "timing.json is invalid" if not timing_ok
              else f"the estimate at the floor ({est['billed_vcpu_h']:.2f} vCPU-h) does not fit the limit "
                   f"{limit:.2f} vCPU-h")
    return {"format": SIZES_FORMAT, "run": run_, "limit_vcpu_h": limit, "billed_so_far": billed_so_far,
            "cuts": cuts, "estimate": est, "default_estimate": default, "plan": plan.to_dict(),
            "floor": floor_plan(Plan(ttl10_arms=list(plan.ttl10_arms))).to_dict(),
            "config": json.loads(json.dumps(asdict(cfg))),
            "stop_vcpu_h": min(cfg.stop_factor * est["billed_vcpu_h"], cfg.tranche_vcpu_h - billed_so_far),
            "shortfall": None if run_ else {"vcpu_h_over_limit": est["billed_vcpu_h"] - limit,
                                            "estimate_at_floor_vcpu_h": est["billed_vcpu_h"], "limit_vcpu_h": limit},
            "reason": reason}


def sizes_problems(sizes_doc: Mapping[str, Any]) -> list[str]:
    """A real sizes.json: real, sized under the pinned v32, its embedded timing real, under the pin and hashing to
    `timing_sha256`, and the rule re-run on it giving the same run and plan."""
    if sizes_doc.get("format") != SIZES_FORMAT or sizes_doc.get("dry_run") is not False:
        return ["--sizes is not a real sizes.json"]
    timing = sizes_doc.get("timing")
    if not isinstance(timing, Mapping) or "billed_so_far" not in sizes_doc:
        return ["--sizes embeds no timing (re-run --mode size)"]
    p = []
    if not PREREG_V32_SHA256 or sizes_doc.get("prereg") != PREREG_V32_SHA256:
        p.append("--sizes was not sized under the pinned v32")
    if timing.get("format") != TIMING_FORMAT or timing.get("dry_run") is not False:
        p.append("--sizes embeds a timing that is not a real timing.json")
    if not PREREG_V32_SHA256 or timing.get("prereg") != PREREG_V32_SHA256:
        p.append("--sizes embeds a timing not timed under the pinned v32")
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
    """sizes.json from a timing.json; exit 3 when the read must not run. A real size refuses a dry timing, one not
    timed under the pinned v32, and a v32 that misses its pin."""
    raw = Path(timing_path).read_bytes()
    timing = json.loads(raw)
    if timing.get("format") != TIMING_FORMAT:
        raise ValueError(f"{timing_path} is not a {TIMING_FORMAT} file")
    if not dry_run:
        ir.refuse(prereg_problems() + (["a real size needs a real timing.json (not a dry run)"]
                                       if timing.get("dry_run") is not False else [])
                  + ([] if PREREG_V32_SHA256 and timing.get("prereg") == PREREG_V32_SHA256
                     else ["timing.json was not timed under the pinned v32"]))
    doc = {**size_rule(timing, billed_so_far), "dry_run": dry_run, "prereg": PREREG_V32_SHA256,
           "timing_sha256": hashlib.sha256(raw).hexdigest(), "timing": timing}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    ir._write_atomic(Path(out_dir) / "sizes.json", json.dumps(doc, indent=1, sort_keys=True) + "\n")
    log(f"[supply_ttl] size: run {doc['run']} cuts {doc['cuts']} estimate {doc['estimate']['billed_vcpu_h']:.2f} "
        f"vCPU-h limit {doc['limit_vcpu_h']:.2f} {doc['reason'] or ''}")
    return 0 if doc["run"] else SIZE_EXIT


# --- the pre-registration v32 (task 1.4 freezes it from this code and pins PREREG_V32_SHA256) ---

STOP_RULE = ("stop = min(1.5 x the estimate from the first segments' measured rate, what is left of the 30 vCPU-h "
             "tranche), counted from worker creation; segments pulled every few minutes; the worker destroyed after "
             "the final pull by a research-VM watchdog on the run's exit marker (`run.exit`, notes/1.3.md); no local "
             "step while a worker lives apart from the pulls")
MACHINE = {"provider": "Hetzner x86 worker with dedicated vCPU (hworker): ccx33, 8 vCPU",
           "image": "plain ubuntu-24.04 with a one-off cloud-init as in EXP-0140; tailnet-only; no shared script, "
                    "snapshot or firewall changed",
           "architecture": "x86 only: arm64 changes the learned arms' rows (EXP-0139) and the read needs neutrality"}


NINTH_CLASS = ("never_bid (the observer's own class) is a ninth top-level class beside a, b1, b2, b3, b4, c, d and "
               "declined; it can lead, and the nine shares sum to one (director ruling 2026-11-29)")
TIE_RULE = ("a bootstrap draw in which two or more classes tie for the largest pooled share counts for none of them "
            "(director ruling 2026-11-29)")
D3_RULES = (
    "neutrality on every cell of every arm (TTL 10 and 42 producers included): any row differing from its reference "
    "(EXP-0139's row at the same TTL, or the same job played without the observer) makes the run invalid, exit 2",
    "consistency (per row and traced loss reason the classes sum to the routing tracer's lost consumer units; the "
    "observer's check counters zero) decides on the deciding cells only (12 producers, TTL 2 to 4)",
    "a required arm (k5_rf5, f40_def) failing consistency on a deciding cell, or with a failed job: invalid",
    "f40_v15 failing consistency on a deciding cell: not read, with the failing check; the run stays valid; f40_v15 "
    "with a failed job: invalid; f40_v15 is judged on the deciding cells only",
    "a cell failing consistency (size, arm, TTL) has its tables dropped with the failing check named; on a "
    "reported-only cell (TTL 10, 42 producers) of any arm that is all it does: validity and the 12-producer TTL 2-4 "
    "reading stay as they are",
    "the chain timing recorder's own checks (its b2 units equal to the observer's; placement equal to first seen) are "
    "not consistency: a failure drops that arm's timing tables, names the check, and leaves the reading and "
    "validity alone",
    "the fund recorder's own checks (its check counter: the cut-off stamp on the orders equals the producer's, the "
    "cut-off equals the price of the bid that set it, grants within target and budget, budgets within the fund, inbound "
    "covering the cycle's own orders) are not consistency: a failure drops that arm's fund tables, names the check, and "
    "leaves the reading and validity alone (task 1.4b)",
    "a learned arm's job at TTL 10 failing in both the observed and the unobserved (twin) play: not played at TTL 10, "
    "the run stays valid; failing in the observed play only while the twin played: a neutrality difference, invalid "
    "(timing too); k5_rf5's failure: invalid",
    "a failed job elsewhere, an observation or action outside its space, a missing, doubled or foreign row, a row of "
    "another horizon or lacking a registered field, a demand or shock digest differing across arms, TTLs or "
    "replicates: invalid",
    "real runs on x86 only (host_arch recorded and pinned for a resume)")
SETTLED_DETAILS = (  # notes/1.3.md and notes/1.4.md
    "the unobserved twin runs inside the job (first plain, then observed); the row keeps sc_twin_diff (must be empty) "
    "and sc_twin_sha256 (must equal the stored row's comparable hash, so recompute re-verifies it without replaying)",
    "fields left out of neutrality: seconds, finished_at; plus stage for the in-job twin; plus the own prefixes st_, "
    "ct_, sc_",
    "f40_def at 42 producers: its twin on the first kept world (both episodes, replicate 0, TTL 2 and 3: 4 jobs); its "
    "other 42-producer rows have reference none",
    "the size cuts in order: 42:whole, f40_v15@12 (every TTL), ttl10:replicate1 (every arm, twins included), "
    "twin:replicate1 (f40_def's replicate-1 rows at TTL 2-4 then have reference none); the floor = every cut applied; "
    "a real plan = the default after its first k cuts",
    "classes = supply_trace.GROUPS in D4's order with never_bid last; shares over st_lost_consumer_total",
    "bootstrap: worlds resampled with replacement, seed sha256(salt|size|arm|TTL), pooled shares per draw; a draw "
    "counts for a class only if it is strictly largest and the draw has a lost unit; leading needs top frequency >= "
    "0.90 and a pooled lead >= 0.10 (tolerance 1e-12)",
    "change per class: per world the mean over its (episode, replicate) keys present at both TTLs of (higher - lower); "
    "mean and SE (sample stdev / sqrt n) over worlds; rises if mean > 3 SE, falls if mean < -3 SE, else level; "
    "fewer than 2 worlds: undefined; a TTL not played: not_played",
    "b2 sub-cause: the same rule on shares of b2's units (seed key + |b2), reported",
    "timing step: per size the first kept world's first episode, replicate 0, every arm the size plays at TTL 2 and 4 "
    "(and 10 at 12), each with its twin; f40_v15 failing consistency there is recorded, not a timing problem",
    "size: TTL 3 priced as the mean of the timed TTL 2 and 4; wall = max(CPU-s / 8, longest job); billed = (wall + "
    "145 s) x 8 / 3600 <= (30 - billed so far) / 1.5; stop_vcpu_h = min(1.5 x estimate, 30 - billed so far)",
    "recompute: reading.json rebuilt from the rows, validity re-checked; per size and arm played the first {12: 2, "
    "42: 1} rows in sha256(salt|key) order replayed on x86 and equal on every field but seconds, finished_at, stage, "
    "sc_play_seconds, sc_twin_seconds",
    "a dry run off the registered horizon: every job's neutrality reference is its unobserved twin",
    "resume: blind on the same out dir when every run.json pin matches (commit, v32, job fingerprint, plan, "
    "neutrality mode, host architecture, inputs, sizes, checkpoint paths, filters)",
    "the exit marker <out-dir>/<mode>.exit is the mode's last act (exit 0 valid / MATCH, 2 invalid / refused / "
    "MISMATCH, 3 no run, 1 uncaught error); a research-VM watchdog pulls and destroys the worker on run.exit",
    "a not-read f40_v15 and any arm keep their consistent cells in the reported tables; a cell that failed "
    "consistency is left out of every table",
    # task 1.4b (notes/1.4b.md): the fund recorder
    "fund recorder: ft_ is an own prefix (left out of neutrality, kept in the recompute replay comparison); the "
    "chain timing observer and the fund recorder attach to the same env, one _Recorders per env",
    "fund recorder: an unbounded funding target asks for what it was granted (never asked-not-granted), counted apart",
    "fund recorder: the blocked shortfall's inbound is taken before the cycle's own replenishment orders; it is costed "
    "at the producer's replenish_cost_per_unit (uncosted units counted apart)",
    "fund recorder: the shortfall split, in tokens: ordered and funded first; of the rest the part beyond the "
    "producer's stage-1 budget is over budget (from the unordered part first, then the ordered unfunded); the rest is "
    "within budget, not ordered or ordered and not funded; the four sum to the shortfall cost; a producer with no order "
    "in the cycle is measured against the stage-1 budget it would have had, had it alone asked (funding_budgets with "
    "one synthetic order of it; never added to the system)",
    "fund recorder: budget unspent elsewhere = the other producers' stage-1 budget minus their grants in the same "
    "cycle; overlap per producer = min(its asked-not-granted, the others' unspent), scaled so a cycle's overlap never "
    "exceeds its unspent total; the rounding remainder of stage 1 (unallocated) is reported apart",
    "fund recorder: the cut-off is stale when no bid was accepted in the cycle before the share; the setting bid is "
    "the accepted bid at the lowest price (the last such on the plain auction, the first on the acceptance-rule and "
    "accept-turn paths, as the domain keeps it); role by the deepest recipe depth a producer declares (raw 0, final "
    "the world's deepest, intermediate between)")


def max_order_ttl() -> int:
    from ..domain.config import MAX_ORDER_TTL

    return int(MAX_ORDER_TTL)


def code_fingerprints() -> dict[str, str]:
    """sha256 of the sources every registered rule or recorded quantity depends on (an edit to one changes v32's
    document, naming the section)."""
    from ..eval import chain_timing as ct
    from ..eval import supply_trace as st
    from . import m6_imitation as im
    from . import m6_onpolicy as op

    src = ir._sources
    return {
        "jobs": src([job_fingerprint, read_jobs, planned, history_for, timing_jobs, play_supply_job, _observed,
                     _Recorders, op.turn_env, im._episode_env]) + ":" + tr.code_fingerprints()["jobs"],
        "observer": observer_fingerprint(),
        "chain_timing": chain_timing_fingerprint(),
        "fund_trace": fund_trace_fingerprint(),
        "validity": src([load_reference, comparable, row_diff, comparable_sha, neutrality_problems, deciding_cell,
                         cell_name, consistency_problems, recorder_problems, fund_recorder_problems, arm_checks, arm_outcome, read_problems, arch_problems, real_problems,
                         prereg_problems, plan_problems, sizes_problems, run, run_timing, run_size, _finish, recompute,
                         recompute_sample, replay_problems, sr.input_problems, sr.load_selection, tr.load_selection,
                         tr.rows_problems, tr.resume_rows_problems, tr.checkpoint_problems, tr.timing_text,
                         ir.commit_problems, ir.resume_problems, ir.is_failure, ir.refuse, write_exit_marker]),
        "size_rule": src([Plan, apply_cut, floor_plan, SizeConfig, job_seconds, estimate, size_rule]),
        "readings": src([_f, class_units, world_sums, _seed, top_frequency, leading_rule, cause_reading, change_label,
                         paired_change, class_changes, _rows, deciding_reading, build_reading, reading_doc,
                         sr.world_meta, ir.mean_se]),
        "reported": src([side_effects, against_exp0139, per_world, reported_tables, result_skeleton, fund_section]),
    }


def observer_fingerprint() -> str:
    """`eval/supply_trace.py`'s observer and classes as this read runs them: the observer, its helpers, the
    consistency check, the history rule, the routing tracer the classes sum to (with its module-level helpers), the
    domain functions both call (`makeable_qty_now` and what it runs, `order_kind`), and the class / counter / reason
    constants."""
    from ..domain import metrics as dm
    from ..domain import producing_agent as pa
    from ..domain import system as ds
    from ..eval import routing_trace as rt
    from ..eval import supply_trace as st

    consts = {"HISTORY_CYCLES": st.HISTORY_CYCLES, "B2_SUBS": list(st.B2_SUBS), "B2": list(st.B2),
              "CLASS_REASON": dict(st.CLASS_REASON), "GROUPS": {g: list(v) for g, v in st.GROUPS.items()},
              "NEVER_BID": st.NEVER_BID, "E_DECLINED": st.E_DECLINED, "CHECK_COUNTERS": list(st.CHECK_COUNTERS),
              "INFO_COUNTERS": list(st.INFO_COUNTERS), "PC_FIELDS": list(st.PC_FIELDS),
              "PCX_FIELDS": list(st.PCX_FIELDS), "ST_COLUMNS": list(st.ST_COLUMNS),
              "INV_KIND": {str(k): v for k, v in st._INV_KIND.items()}, "LOSS_REASONS": list(rt.LOSS_REASONS),
              "FAIL_TTL_OUTAGE": rt.FAIL_TTL_OUTAGE,
              # review round 1: the reason constants supply_trace imports from the domain, its own LATE_HB, and the
              # routing tracer's module constants
              "LATE_HB": st.LATE_HB,
              "DOMAIN_REASONS": {n: getattr(pa, n) for n in ("FAIL_DROPPED", "FAIL_TTL", "REJECT_DECLINED",
                                                              "REJECT_DISPLACED", "REJECT_NO_FIT", "REJECT_OUTAGE")},
              "ST_DOMAIN_REASONS": [st.FAIL_DROPPED, st.FAIL_TTL, st.REJECT_DECLINED, st.REJECT_DISPLACED,
                                    st.REJECT_NO_FIT, st.REJECT_OUTAGE],
              "RT": {"CONSUMER": rt.CONSUMER, "PRODUCER": rt.PRODUCER, "REJECT_REASONS": list(rt.REJECT_REASONS),
                     "FAIL_REASONS": list(rt.FAIL_REASONS), "INPUTS_SHORT": rt.INPUTS_SHORT,
                     "INPUTS_OK": rt.INPUTS_OK, "MIN_ROUTED_UNITS": rt.MIN_ROUTED_UNITS,
                     "ROUTED_KINDS": list(rt.ROUTED_KINDS), "COMPLETED": rt.COMPLETED, "FAIL_TTL": rt.FAIL_TTL}}
    code = ir._sources([st.SupplyObserver, st._fits, st.history_cycles_for, st.consistency, rt.RoutingTracer,
                        # review round 1: the code the observer and the tracer call outside their classes
                        dm.makeable_qty_now, dm.complete_qty_now, dm.capacity_makeable_qty, dm.input_makeable_qty,
                        dm._available_capacity, ds.order_kind,
                        rt._Counts, rt.order_class, rt.herfindahl, rt.lead_receiver, rt.concurrent_top_share,
                        rt.share_tv, rt._shares, rt._weighted_median, rt.history_dispersion])
    return hashlib.sha256(f"{code}:{json.dumps(consts, sort_keys=True)}".encode()).hexdigest()


def chain_timing_fingerprint() -> str:
    """`eval/chain_timing.py` whole (a module of this change; every line of it feeds the recorder's cells)."""
    from ..eval import chain_timing as ct

    return hashlib.sha256(Path(ct.__file__).read_bytes()).hexdigest()


def fund_trace_fingerprint() -> str:
    """The fund recorder (task 1.4b): `eval/fund_trace.py` whole, plus the domain and eval code whose behaviour it reads
    or mirrors (the fund's stage 1 and 2, `start_ordering`, the order's funding fields, the three production paths
    that set the cut-off price, `handle_cmd` adding inbound at placement, the bid's price, `blocked_shortfall`)."""
    from ..domain import order as do
    from ..domain import producing_agent as pa
    from ..domain import system as ds
    from ..eval import baselines as bl
    from ..eval import fund_trace as ft

    code = ir._sources([ds.funding_budgets, ds.funding_groups, ds._groups, ds._stage1, ds._order_priority,
                        ds.distribute_investment_fund, ds.System.start_ordering, ds.System._emit,
                        do.Order.funding_target, do.Order.cut_off_price, do.Order.fund, do.Order.requires_funding,
                        do.Order.producer_id, do.Order.new_replenishment_order, pa.ProducingAgent.produce,
                        pa.ProducingAgent._produce_scheduled, pa.ProducingAgent._produce_by_policy,
                        pa.ProducingAgent.handle_cmd, pa.Bid.capacity_unit_price, pa.Bid.total_capacity,
                        bl.blocked_shortfall])
    return hashlib.sha256(f"{hashlib.sha256(Path(ft.__file__).read_bytes()).hexdigest()}:{code}".encode()).hexdigest()


def registered_prereg_v32() -> dict[str, Any]:
    """The v32 document from the code (task 1.4 reviews it, freezes it and pins its SHA-256)."""
    from ..eval import chain_timing as ct
    from ..eval import fund_trace as ft
    from ..eval import supply_trace as st

    return {
        "format": PREREG_FORMAT, "change": CHANGE,
        "task": "1.4 (frozen before any data; the read 2.1 runs under it)",
        "inputs_sha256": {f"EXP-0139 artifacts/run/{SELECTION_FILE}": sr.SELECTION_SHA256,
                          f"EXP-0139 artifacts/run/{LOCK_FILE}": sr.LOCK_SHA256,
                          f"EXP-0139 artifacts/run/{REFERENCE_FILE}": sr.REFERENCE_ROWS_SHA256},
        "checkpoints_sha256": {"turn_models (EXP-0126 artifacts/models.pt)": tr.TURN_MODELS_SHA256,
                               "start_models (EXP-0110 artifacts/start_models.pt)": tr.START_MODELS_SHA256},
        "sample": {"kept": {str(s): n for s, n in KEPT.items()}, "deciding_size": DECIDING_SIZE,
                   "arms": list(ARMS), "required": list(REQUIRED), "paths": dict(PATHS),
                   "ttls": list(TTLS), "deciding_cells": "12 producers at TTL 2, 3 and 4",
                   "limit_ttl": {"ttl": LIMIT_TTL, "reported_only": True, "arms": list(ARMS), "must_play": K5,
                                 "learned_arms": list(LEARNED),
                                 "learned_arms_rule": "played unless their timing job fails there in both the observed "
                                                      "and the unobserved play (then planned without TTL 10); a "
                                                      "TTL-10 job of the run failing in both: not played there; an "
                                                      "observed play failing while its twin played: a neutrality "
                                                      "difference (invalid), in timing too; the bar failing: invalid"},
                   "reported_42": {k: list(v) for k, v in REPORTED_42.items()},
                   "episodes_per_world": EPISODES_PER_WORLD, "replicates": list(REPLICATES),
                   "horizons": {str(s): h for s, h in HORIZONS.items()},
                   "jobs": "m6_indep_read.learned_jobs on the EXP-0139 selection (stage m6-ttl-read, EXP-0139's draw "
                           "keys) with order_ttl set, played by m6_ttl_read.play_ttl_job unchanged; no seed drawn"},
        "domain": {"max_order_ttl": max_order_ttl(), "default_order_ttl": 2,
                   "note": "ADR of task 1.1: the cap raised from 4 to 10 for the reported limit case; no gate world "
                           "or registry sets a TTL above 4"},
        "observer": {"class": "eval.chain_timing.ChainTimingObserver (supply_trace.SupplyObserver + ct_* cells)",
                     "history": "supply_trace.history_cycles_for(ttl): 8 up to TTL 6, TTL + 2 above",
                     "classes": list(st.CLASSES), "groups": {g: list(v) for g, v in st.GROUPS.items()},
                     "check_counters": list(st.CHECK_COUNTERS), "recorder_checks": list(ct.CT_CHECK_COUNTERS),
                     "calendar_min": dict(ct.CALENDAR_MIN), "timing_caveats": list(TIMING_CAVEATS),
                     "fund_recorder": {"class": "eval.fund_trace.FundObserver (ft_* cells; task 1.4b, reported only)",
                                       "records": FUND_RECORDED, "columns": list(ft.FT_COLUMNS),
                                       "check_counters": list(ft.FT_CHECK_COUNTERS), "roles": list(ft.ROLES),
                                       "shortfall_split": list(ft.SHORTFALL_SPLIT),
                                       "setting_kinds": list(ft.SETTING_KINDS)}},
        "neutrality": {"timing_fields": list(TIMING_FIELDS), "twin_exclude": list(TWIN_EXCLUDE),
                       "own_prefixes": list(OWN_PREFIXES), "hosts": list(X86),
                       "reference": {"k5_rf5, f40_v15 at TTL 2 / 3 / 4": EXP0139,
                                     "f40_def at TTL 2 / 3 / 4, 12 producers": "twin (replicates per the plan; "
                                                                               "else none)",
                                     "every arm at TTL 10": TWIN,
                                     "f40_def at 42 producers": "twin on the first kept world (both episodes, "
                                                                "replicate 0, TTL 2 and 3); else none"}},
        "checks": list(D3_RULES),
        "reading": {"rule": READING_RULE, "reported": REPORTED, "classes": list(CLASS_ORDER),
                    "b2_sub_causes": list(B2_SUB_ORDER), "read_ttl": READ_TTL,
                    "change_pairs": [list(p) for p in CHANGE_PAIRS], "limit_pair": list(LIMIT_PAIR),
                    "top_frequency": TOP_FREQUENCY, "lead_margin": LEAD_MARGIN, "floor_se": FLOOR_SE,
                    "ninth_class": NINTH_CLASS, "tie_rule": TIE_RULE,
                    "bootstrap": {"draws": BOOTSTRAP_DRAWS, "salt": BOOTSTRAP_SALT,
                                  "resamples": "worlds, with replacement; pooled shares per draw; a draw with no unit "
                                               "or a tied top counts for none"},
                    "not_rebuilt": NOT_REBUILT},
        "size_rule": {"config": json.loads(json.dumps(asdict(SizeConfig()))), "cuts": list(SIZE_CUTS),
                      "default": Plan().to_dict(), "floor": floor_plan().to_dict(), "stop": STOP_RULE,
                      "ttl3_priced": "mean of the timed TTL 2 and 4", "per_run_limit_vcpu_h": 40.0,
                      "machine": dict(MACHINE)},
        "recompute": {"sample": {str(s): n for s, n in RECOMPUTE_SAMPLE.items()}, "salt": RECOMPUTE_SALT,
                      "checks": "reading.json rebuilt from the rows; neutrality against EXP-0139 and the twins' "
                                "hashes and consistency re-checked; the sample's jobs replayed on x86 and equal to "
                                "their rows on every field but timing; MATCH 0, MISMATCH or invalid 2"},
        "settled_details": list(SETTLED_DETAILS),
        "result_md": {"funding_lag": FUNDING_LAG, "timing_caveats": list(TIMING_CAVEATS), "fund_caution": FUND_CAUTION,
                      "units_and_fill_table": "next to the leading cause at each TTL: delivered units per episode and "
                                              "the fill rate per arm at TTL 2, 3, 4 and 10 (reported only)"},
        "exit_marker": {"file": "<out-dir>/<mode>.exit", "format": EXIT_FORMAT},
        "formats": {"run": RUN_FORMAT, "timing": TIMING_FORMAT, "sizes": SIZES_FORMAT, "reading": READING_FORMAT},
        "code_fingerprints": code_fingerprints(),
    }


def freeze(exp0139: str | Path, turn_models: str, start_models: str, path: Path | None = None) -> str:
    """`--mode freeze`: write v32 from the code, refused (nothing written) unless EXP-0139's inputs and both
    checkpoints hash to the registered values; returns its SHA-256, to pin in PREREG_V32_SHA256."""
    p = sr.input_problems(exp0139) + tr.checkpoint_problems(turn_models, start_models)
    if p:
        raise ValueError("cannot freeze v32: " + "; ".join(p))
    target = PREREG_V32_PATH if path is None else Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(registered_prereg_v32(), indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return str(sr._sha(target))


# --- the exit marker (a research-VM watchdog pulls and destroys the worker on it) ---


def marker_path(out_dir: str | Path, mode: str) -> Path:
    return Path(out_dir) / f"{mode}.exit"


def write_exit_marker(out_dir: str | Path, mode: str, code: int, error: str | None = None) -> Path:
    """`<out-dir>/<mode>.exit`, written atomically as the mode's very last act: JSON with the exit code (notes/1.3.md).
    A watchdog treats the file's presence as "finished" and reads `exit_code`."""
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
    ap.add_argument("--arms", help="dry run: e.g. k5_rf5,f40_def")
    ap.add_argument("--ttls", help="dry run: e.g. 2,3")
    ap.add_argument("--segment-rows", type=int, default=0)
    a = ap.parse_args(argv)
    if a.mode != "freeze" and not a.out_dir:
        ap.error(f"--mode {a.mode} needs --out-dir")

    def arg_error(msg: str) -> NoReturn:
        """An argument error once the mode and the out dir are known: the exit marker first (a watchdog waits on
        it; review round 1), then argparse's exit 2."""
        if a.out_dir:
            write_exit_marker(a.out_dir, a.mode, INVALID_EXIT, f"argument error: {msg}")
        ap.error(msg)

    if a.mode in ("timing", "run", "recompute", "freeze") and not a.exp0139:
        arg_error(f"--mode {a.mode} needs --exp0139")
    try:
        worlds = ir._sizes_arg(a.worlds)
        ttls = [int(x) for x in a.ttls.split(",") if x] if a.ttls else None
    except ValueError as exc:
        arg_error(f"--worlds / --ttls: {exc}")
    arms = [x for x in a.arms.split(",") if x] if a.arms else None
    if arms and set(arms) - set(ARMS):
        arg_error(f"--arms: unknown {sorted(set(arms) - set(ARMS))}")
    if a.out_dir:
        marker_path(a.out_dir, a.mode).unlink(missing_ok=True)  # a stale marker must not end a new session
    code, error = ERROR_EXIT, None
    try:
        if a.mode == "freeze":
            if a.dry_run:
                raise ValueError("--mode freeze writes the registered v32; it has no dry run")
            sha = freeze(a.exp0139, a.turn_models, a.start_models)
            print(f"[supply_ttl] froze {PREREG_V32_PATH.name}: sha256 {sha} (pin it in PREREG_V32_SHA256)")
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
                       arms=arms, ttls=ttls, segment_rows=a.segment_rows)
    except ValueError as exc:
        print(f"[supply_ttl] refused: {exc}", file=sys.stderr)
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
