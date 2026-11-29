"""The capacity slack read (add-capacity-slack-read): EXP-0139's locked selection replayed at TTL 2 with the slack
observer on both arms (the learned stack F40 + v15 turn heads, the bar k5_rf5 + MWWk), the four slack bounds on a
registered set of episodes, and the readings of where each stack's lost consumer units sit (design.md D1, D2, D5, D6,
D8 to D10; task 1.3).

Sample (D1): EXP-0139's `selection.json` (SHA-256 `SELECTION_SHA256`), loaded by hash; 48 worlds at 12 producers, 24 at
42; both arms, 2 episodes x replicates 0 / 1, horizons 100 / 200, TTL 2 only: 576 replays. No seed is drawn. Jobs are
`m6_ttl_read.read_jobs` at TTL 2, unchanged, so every tracker EXP-0139's job had (the routing tracer, the reward's
terms, the contract monitor) is kept; the observer attaches to either arm's env through the same seam as
`m6_indep_read._reward_terms` (`_observed`).

Neutrality (D2): every replayed row equals its EXP-0139 TTL-2 row (`episode_rows.jsonl`, SHA-256
`REFERENCE_ROWS_SHA256`) on every field except the timing fields (`TIMING_FIELDS`) and the read's own `slack_` fields.
Real runs are x86 only (the reference is x86; arm64 changes the learned stack's rows).

Per episode the trace is saved gzip-compressed under `traces/` with its SHA-256 in the row; D5's capacity accounting is
put in the row; the bounds (`eval.slack_trace.slack_bounds`) are solved in the job for the bound set (every episode at
12, replicate 0 at 42; sizing.md's addendum), which the size rule may cut in its registered order down to the floor.
Replays are never cut. Readings (D6) pool over the episodes that have bounds; `--mode recompute` rebuilds them from the
rows and re-solves the bounds of a registered, seeded sample of episodes from their traces (notes/1.3.md).
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import math
import os
import platform
import random
import shutil
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import m6_indep_read as ir
from . import m6_ttl_read as tr

CHANGE = "add-capacity-slack-read"
TTL = 2  # D1: the default rule only
TTL_FIELD = tr.TTL_FIELD
SIZES = tr.SIZES
ARMS = tr.ARMS  # (f40_v15, k5_rf5)
DECIDING, BAR = tr.DECIDING, tr.BAR
HORIZONS = dict(tr.HORIZONS)  # 100 / 200
EPISODES_PER_WORLD = tr.EPISODES_PER_WORLD
REPLICATES = tr.REPLICATES
KEPT = {12: 48, 42: 24}  # EXP-0139's kept worlds (D1)
SELECTION_FILE, LOCK_FILE, REFERENCE_FILE = "selection.json", "selection_lock.json", "episode_rows.jsonl"
SELECTION_SHA256 = "a898dd354ae8c69b715ede95d2d4db9df3f0e4960e67f6875954ae67b388eafe"
LOCK_SHA256 = "6ed85782b062c1046d3260a8d17d998ed6fd120aad36381f954f3391d52458b4"
REFERENCE_ROWS_SHA256 = "93413026657723cbc72d94ea7801b0bc9c7e095220ef022026ad561be08f9c2e"
TIMING_FIELDS = ("seconds", ir.FINISHED_AT)  # D2: the only reference fields a replay may differ in
SLACK = "slack_"  # this read's own row fields (never compared with the reference)
X86 = ("x86_64", "amd64")
TRACE_DIR = "traces"
RUN_FORMAT, TIMING_FORMAT, SIZES_FORMAT = "m6-slack-run-v1", "m6-slack-timing-v1", "m6-slack-sizes-v1"
READING_FORMAT = "m6-slack-reading-v1"
RUN_FILE, ROWS_FILE, LIVE_FILE, READING_FILE = ir.RUN_FILE, ir.ROWS_FILE, ir.LIVE_FILE, ir.READING_FILE
READ_SEGMENT = ir.READ_SEGMENT
INVALID, INVALID_EXIT, SIZE_EXIT = ir.INVALID, ir.INVALID_EXIT, ir.SIZE_EXIT
EXP0139, PLAIN = "exp0139", "plain"  # neutrality references: EXP-0139's rows; a dry run's unobserved replay
JOB_EXTRA = ("slack_bounds", "slack_trace_dir", "slack_plain")  # job fields this read adds (stripped before play)
PREREG_V30_PATH = Path(__file__).resolve().parent / "registry" / "m6_prereg_v30.json"
PREREG_V30_SHA256: str | None = "649098be312059a12c72a07d14f7ab9493f1e83dad650640b0e4514c9d5510da"  # task 1.4
PREREG_FORMAT = "m6-prereg-v30"

# D6 (the defaults; v30 freezes them)
COORDINATION_CLASSES, CAPACITY_CLASSES = ("A", "B", "C"), ("D", "E")
THRESHOLD = 0.60
LEAD_MARGIN = 0.10
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SALT = "m6-slack-read-bootstrap-v1"
INTERVAL = (0.025, 0.975)
COORDINATION, CAPACITY, MIXED, NONE = "coordination", "capacity", "mixed", "none"
UNDEFINED, NOT_PLAYED = ir.UNDEFINED, ir.NOT_PLAYED
PRIZE_BOUNDS = ("F_A", "F_B", "F_C")
# the recompute sample (notes/1.3.md): per size and arm, the first n bound-set episodes in sha256(salt|key) order
RESOLVE_SAMPLE = {12: 4, 42: 1}
RESOLVE_SALT = "m6-slack-read-resolve-v1"
RESOLVE_TOL = 1e-6  # relative to max(1, lost units), as slack_trace.NEST_TOL

Key = tr.Key
JobFn = Callable[[Mapping[str, Any]], dict[str, str]]


# --- inputs (D1) ---


def host_arch() -> str:
    return platform.machine().lower()


def arch_problems() -> list[str]:
    a = host_arch()
    return [] if a in X86 else [f"host architecture {a!r} is not x86 (the reference rows are x86; design.md D2)"]


def _sha(path: Path) -> str | None:
    from ..eval.provenance import sha256_file

    return sha256_file(str(path)) if path.exists() else None


def input_problems(exp0139: str | Path) -> list[str]:
    """EXP-0139's selection, lock and TTL-read rows, each by its registered SHA-256, and the lock naming the
    selection."""
    d = Path(exp0139)
    p = [f"{name}: SHA-256 {_sha(d / name)} differs from the registered {want[:12]}…"
         for name, want in ((SELECTION_FILE, SELECTION_SHA256), (LOCK_FILE, LOCK_SHA256),
                            (REFERENCE_FILE, REFERENCE_ROWS_SHA256)) if _sha(d / name) != want]
    if not p and json.loads((d / LOCK_FILE).read_text()).get("selection_sha256") != SELECTION_SHA256:
        p.append("the EXP-0139 lock does not name the registered selection")
    return p


def load_selection(path: str | Path) -> dict[str, Any]:
    """EXP-0139's selection, verified by its file SHA-256 and content hash, with the kept counts of D1."""
    doc = tr.load_selection(path, SELECTION_SHA256)
    if doc.get("exit_status") != 0:
        raise ValueError("the EXP-0139 selection did not end with exit 0")
    kept = {s: len(doc["sizes"][str(s)]["kept"]) for s in SIZES}
    if kept != KEPT:
        raise ValueError(f"the EXP-0139 selection keeps {kept}, not {KEPT}")
    return doc


def load_reference(path: str | Path, sha256: str | None = REFERENCE_ROWS_SHA256) -> dict[Key, dict[str, str]]:
    """EXP-0139's TTL-2 rows by job key (the neutrality reference)."""
    p = Path(path)
    if sha256 is not None and _sha(p) != sha256:
        raise ValueError(f"{p}: SHA-256 differs from the registered {sha256[:12]}…")
    out: dict[Key, dict[str, str]] = {}
    with p.open() as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                if str(r.get(TTL_FIELD)) == str(TTL):
                    out[tr.key(r)] = r
    return out


def world_meta(doc: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """{world: size, index in the selection, regime, rho} of every kept world."""
    out = {}
    for s in SIZES:
        ws = {w["world"]: w for w in doc["sizes"][str(s)]["worlds"]}
        for i, w in enumerate(doc["sizes"][str(s)]["kept"]):
            out[w] = {"size": s, "index": i, "regime": str(ws[w]["entry"]["regime"]), "rho": float(ws[w]["rho"])}
    return out


# --- the bound set and the jobs (D1, D9) ---


@dataclass
class BoundPlan:
    """Which episodes get bounds, per size: the first `worlds` kept worlds of the selection, at `replicates`, both
    episodes and both arms (sizing.md; the size rule cuts it, never a replay)."""

    worlds: dict[int, int]
    replicates: dict[int, list[int]]

    def to_dict(self) -> dict[str, Any]:
        return {"worlds": {str(s): int(n) for s, n in sorted(self.worlds.items())},
                "replicates": {str(s): sorted(int(r) for r in v) for s, v in sorted(self.replicates.items())}}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "BoundPlan":
        return cls({int(s): int(n) for s, n in d["worlds"].items()},
                   {int(s): [int(r) for r in v] for s, v in d["replicates"].items()})

    def has(self, size: int, index: int, replicate: int) -> bool:
        return index < self.worlds.get(size, 0) and replicate in self.replicates.get(size, [])


def default_plan() -> BoundPlan:
    """sizing.md's addendum: every episode at 12; replicate 0 at 42."""
    return BoundPlan(dict(KEPT), {12: [0, 1], 42: [0]})


def floor_plan() -> BoundPlan:
    """sizing.md item 5: every world at 12 and 16 worlds at 42, replicate 0, both arms."""
    return BoundPlan({12: KEPT[12], 42: 16}, {12: [0], 42: [0]})


SIZE_CUTS = ("bounds@42:first16", "bounds@12:replicate0")  # sizing.md item 3, in order


def apply_cut(plan: BoundPlan, name: str) -> BoundPlan:
    if name == SIZE_CUTS[0]:
        return BoundPlan({**plan.worlds, 42: min(plan.worlds[42], 16)}, dict(plan.replicates))
    if name == SIZE_CUTS[1]:
        return BoundPlan(dict(plan.worlds), {**plan.replicates, 12: [0]})
    raise ValueError(name)


def plan_problems(plan: BoundPlan) -> list[str]:
    """A real plan is one the size rule can give: the default, after the first cut, or after both."""
    ok = [default_plan(), apply_cut(default_plan(), SIZE_CUTS[0]), floor_plan()]
    return [] if plan.to_dict() in [p.to_dict() for p in ok] else [f"the bound plan {plan.to_dict()} is not one the "
                                                                   "size rule gives"]


def replay_jobs(doc: Mapping[str, Any], selection_path: str | Path, plan: BoundPlan, horizons: Mapping[int, int],
                turn_models: str, start_models: str, *, worlds: Mapping[int, int] | None = None,
                episodes: int | None = None, replicates: Sequence[int] | None = None) -> list[dict[str, Any]]:
    """`m6_ttl_read.read_jobs` at TTL 2 on EXP-0139's selection (the reference's jobs, unchanged), each flagged
    `slack_bounds` by the plan; longest first: 42 before 12, bound jobs first. Dry-run filters: `worlds` (per size, the
    first n kept; its keys = the sizes played), `episodes` (the first n of each world), `replicates`."""
    counts = dict(KEPT) if worlds is None else {int(s): int(n) for s, n in worlds.items()}
    jobs = tr.read_jobs(selection_path, SELECTION_SHA256, tr.Plan({s: [TTL] for s in counts}, counts),
                        horizons, turn_models, start_models)
    meta = world_meta(doc)
    seeds = {w["entry"]["id"]: w["entry"]["episode_seeds"] for s in SIZES for w in doc["sizes"][str(s)]["worlds"]
             if "entry" in w}
    out = []
    for i, j in enumerate(jobs):
        m = meta[j["world"]]
        if episodes is not None and j["episode"] not in seeds[j["world"]][:episodes]:
            continue
        if replicates is not None and j["replicate"] not in replicates:
            continue
        out.append((-m["size"], not plan.has(m["size"], m["index"], j["replicate"]), i,
                    {**j, "slack_bounds": plan.has(m["size"], m["index"], j["replicate"])}))
    return [j for *_, j in sorted(out, key=lambda x: x[:3])]


def bound_keys(rows_or_jobs: Sequence[Mapping[str, Any]]) -> set[Key]:
    return {tr.key(j) for j in rows_or_jobs if j.get("slack_bounds") in (True, "true")}


# --- one job: the replay with the observer, the trace, the bounds ---


@contextlib.contextmanager
def _observed(observers: list[Any]) -> Iterator[None]:
    """Attach a fresh `SlackObserver` to the env either arm's job builds (the seam of
    `m6_indep_read._reward_terms`: the learned arms' turn env, the bar's `side_effect_job` env), without copying a job
    function; `play_job`'s own tracker attaches inside it. Restored after the job."""
    from ..eval.slack_trace import SlackObserver
    from . import m6_imitation as im
    from . import m6_onpolicy as op

    turn_env, episode_env = op.turn_env, im._episode_env

    def wrap(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def build(job: Any) -> Any:
            env = fn(job)
            o = SlackObserver()
            o.attach(env)
            observers.append(o)
            return env

        return build

    op.turn_env, im._episode_env = wrap(turn_env), wrap(episode_env)
    try:
        yield
    finally:
        op.turn_env, im._episode_env = turn_env, episode_env


def trace_name(job: Mapping[str, Any]) -> str:
    return (f"{TRACE_DIR}/{int(job['size'])}/{job['world']}__{job['episode']}__r{job['replicate']}__{job['arm']}"
            ".json.gz")


def write_trace(root: Path, name: str, trace: Mapping[str, Any]) -> tuple[str, int]:
    """gzip (mtime 0) of the canonical JSON, written atomically; (SHA-256 of the file bytes, bytes)."""
    data = gzip.compress(json.dumps(trace, sort_keys=True, separators=(",", ":")).encode(), mtime=0)
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest(), len(data)


def read_trace(root: Path, row: Mapping[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """(trace, problem): the row's trace file, verified by the SHA-256 in the row."""
    path = root / str(row.get("slack_trace", ""))
    if not row.get("slack_trace") or not path.is_file():
        return None, f"no trace file for {tr.key(row)}"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row.get("slack_trace_sha256"):
        return None, f"trace {row['slack_trace']}: SHA-256 differs from its row"
    return json.loads(gzip.decompress(data)), None


def capacity_accounting(trace: Mapping[str, Any]) -> dict[str, Any]:
    """D5's sums over one episode (reported only): per scope (`all` cycles; `lost_cycles` = the cycles inside a lost
    order's window) and producer role (`final` declares a product consumers ordered in the episode, `upstream` none;
    `all`), the capacity at max, cap, worked by kind, held, free and degraded; and the capacity that worked for input
    units still in stock when the episode ended (end stock x the per-unit capacity of the product's sheet, the
    smallest over its declarers)."""
    from ..eval import slack_trace as stc

    c = {k: i for i, k in enumerate(stc.CAPACITY_COLUMNS)}
    final_products = {int(r[1]) for r in trace["demand"] if int(r[2]) > 0}
    role = {pid: ("final" if final_products & {int(x) for x in p["produces"]} else "upstream")
            for pid, p in trace["producers"].items()}
    lost_cycles = {t for b in stc.lost_buckets(trace) for t in range(b.first, b.last + 1)}
    fields_ = ("max", "cap", *(f"worked_{k}" for k in stc.WORK_KINDS), "held", "free", "degraded")
    acc = {sc: {ro: dict.fromkeys(fields_, 0) for ro in ("all", "final", "upstream")} for sc in ("all", "lost_cycles")}
    for r in trace["capacity"]:
        vals = {f: int(r[c[f]]) for f in fields_ if f != "degraded"}
        vals["degraded"] = stc.degraded(r)
        scopes = ("all", "lost_cycles") if int(r[c["cycle"]]) in lost_cycles else ("all",)
        for sc in scopes:
            for ro in ("all", role[str(r[c["producer"]])]):
                for f, v in vals.items():
                    acc[sc][ro][f] += v
    per_unit: dict[int, int] = {}
    for p in trace["producers"].values():
        for x, need, _inputs in p["sheets"]:
            if int(x) in {int(y) for y in p["produces"]}:
                u = sum(int(v) for v in need.values())
                per_unit[int(x)] = min(per_unit.get(int(x), u), u)
    stranded = [(int(n), per_unit.get(int(x), 0)) for _pid, x, n in trace["end_stock"]]
    return {"capacity": acc, "producers": {ro: sum(v == ro for v in role.values()) for ro in ("final", "upstream")},
            "stranded_input_units": sum(n for n, _ in stranded),
            "stranded_input_capacity": sum(n * u for n, u in stranded)}


def bound_cells(res: Any) -> dict[str, str]:
    """A solved episode's bound fields: values, statuses, problems, classes, program sizes and solve seconds."""
    out = {f"slack_{n}": ("" if b.value is None else repr(float(b.value))) for n, b in res.bounds.items()}
    out.update({f"slack_{n}_status": b.status for n, b in res.bounds.items()})
    out["slack_bound_problems"] = json.dumps(list(res.problems))
    for k in ("A", "B", "C", "D", "E"):
        out[f"slack_class_{k}"] = "" if res.classes is None else repr(float(res.classes[k]))
    out["slack_lp"] = json.dumps({n: [b.variables, b.rows, b.nonzeros, round(b.seconds, 4)]
                                  for n, b in res.bounds.items()}, sort_keys=True)
    out["slack_bounds_seconds"] = repr(sum(b.seconds for b in res.bounds.values()))
    return out


def slack_cells(job: Mapping[str, Any], row: Mapping[str, str], trace: Mapping[str, Any]) -> dict[str, str]:
    """Everything this read adds to a played row: the identities (D3) against the row's routing-trace cells, the
    trace file and its hash, D5's accounting, and the bounds when the job is in the bound set."""
    from ..eval import slack_trace as stc
    from ..eval.routing_audit import TRACE_PREFIX

    t0 = time.perf_counter()
    problems = stc.identity_problems(trace, stc.traced_lost_consumer_units(row, TRACE_PREFIX))
    delivered = sum(int(u) for _t, u in trace["delivered"])
    if float(delivered) != float(row["units"]):
        problems.append(f"delivered consumer units {delivered} != the row's units {row['units']}")
    li = {k: i for i, k in enumerate(stc.LOST_COLUMNS)}
    sha, size = write_trace(Path(job["slack_trace_dir"]), trace_name(job), trace)
    out = {"slack_trace": trace_name(job), "slack_trace_sha256": sha, "slack_trace_bytes": str(size),
           "slack_problems": json.dumps(problems), "slack_lost": str(stc.lost_units(trace)),
           "slack_partial_units": str(sum(int(r[li["quantity"]]) - int(r[li["lost_units"]]) for r in trace["lost"])),
           "slack_capacity": json.dumps(capacity_accounting(trace), sort_keys=True),
           "slack_bounds": "true" if job.get("slack_bounds") else "false"}
    out["slack_trace_seconds"] = repr(time.perf_counter() - t0)
    if job.get("slack_bounds"):
        out.update(bound_cells(stc.slack_bounds(trace)))
    return out


def _comparable(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k not in TIMING_FIELDS and not k.startswith(SLACK)}


def row_diff(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """The fields two rows differ in, timing and `slack_` fields aside (D2)."""
    x, y = _comparable(a), _comparable(b)
    return sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))


def play_slack_job(job: Mapping[str, Any]) -> dict[str, str]:
    """One replay: `m6_ttl_read.play_ttl_job` on the job as EXP-0139 built it (this read's fields stripped) with the
    observer attached, then `slack_cells`. A failed play is its failure row; an error after it the job's failure row
    (the run is then invalid). A dry `slack_plain` job is first played without the observer (`slack_plain_diff`)."""
    from ..eval.contract import job_failure

    base = {k: v for k, v in job.items() if k not in JOB_EXTRA}
    plain = tr._stamped(tr.play_ttl_job, base) if job.get("slack_plain") else None
    observers: list[Any] = []
    t0 = time.perf_counter()
    with _observed(observers):
        row = tr._stamped(tr.play_ttl_job, base)
    played = time.perf_counter() - t0
    if ir.is_failure(row):
        return row
    try:
        if len(observers) != 1:
            raise RuntimeError(f"{len(observers)} observers attached, not 1")
        cells = slack_cells(job, row, observers[0].trace())
    except Exception as exc:  # noqa: BLE001 - the job's failure row; the run is then invalid
        return {**job_failure(base, exc).to_dict(), TTL_FIELD: str(job[TTL_FIELD])}
    cells["slack_play_seconds"] = repr(played)
    if plain is not None:
        cells["slack_plain_diff"] = json.dumps(["(the unobserved play failed)"] if ir.is_failure(plain)
                                               else row_diff(row, plain))
    return {**row, **cells}


# --- validity (D2, D3, D8) ---


def neutrality_problems(rows: Sequence[Mapping[str, Any]], reference: Mapping[Key, Mapping[str, Any]] | None,
                        mode: str = EXP0139) -> list[str]:
    """D2: every played row equals its reference row (EXP-0139's TTL-2 row; a dry run off the registered horizon: its
    own unobserved play) on every field except timing; the demand and shock digests named apart (D8)."""
    played = [r for r in rows if not ir.is_failure(r)]
    if mode == PLAIN:
        bad = sorted(tr.key(r) for r in played if json.loads(r.get("slack_plain_diff") or '["(no plain play)"]'))
        return [f"{len(bad)} rows differ from their unobserved play, e.g. {bad[:3]}"] if bad else []
    assert reference is not None
    p, diffs, digests = [], {}, []
    for r in played:
        ref = reference.get(tr.key(r))
        if ref is None:
            p.append(f"no reference row for {tr.key(r)}")
            continue
        d = row_diff(r, ref)
        if d:
            diffs[tr.key(r)] = d
            if {"demand_digest", "shock_digest"} & set(d):
                digests.append(tr.key(r))
    if diffs:
        k = sorted(diffs)[0]
        p.append(f"{len(diffs)} rows differ from their EXP-0139 row, e.g. {k} in {diffs[k][:5]}")
    if digests:
        p.append(f"{len(digests)} rows' demand or shock digest differs from the reference, e.g. {sorted(digests)[:3]}")
    return p


def identity_row_problems(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """D3's identities as recorded in the rows (`slack_problems`)."""
    bad = {tr.key(r): json.loads(r.get("slack_problems") or '["no slack_problems field"]')
           for r in rows if not ir.is_failure(r)}
    bad = {k: v for k, v in bad.items() if v}
    if not bad:
        return []
    k = sorted(bad)[0]
    return [f"{len(bad)} rows miss an identity, e.g. {k}: {bad[k][:2]}"]


def bound_problems(rows: Sequence[Mapping[str, Any]], want: set[Key]) -> list[str]:
    """D4 / D8: every episode of the bound set has four optimal, nesting bounds and its classes; no other has
    bounds."""
    from ..eval.slack_trace import BOUNDS, OPTIMAL

    played = [r for r in rows if not ir.is_failure(r)]
    have = bound_keys(played)
    p = []
    if want - have:
        p.append(f"{len(want - have)} episodes of the bound set have no bounds, e.g. {sorted(want - have)[:3]}")
    if have - want:
        p.append(f"{len(have - want)} episodes outside the bound set have bounds, e.g. {sorted(have - want)[:3]}")
    bad = sorted(tr.key(r) for r in played if tr.key(r) in have and (
        any(r.get(f"slack_{n}_status") != OPTIMAL for n in BOUNDS) or json.loads(r.get("slack_bound_problems") or "[1]")
        or any(r.get(f"slack_class_{k}") in (None, "") for k in "ABCDE")))
    if bad:
        p.append(f"{len(bad)} episodes have a bound that is not optimal or a chain that does not nest, e.g. {bad[:3]}")
    return p


def trace_problems(root: Path, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Every played row's trace: present, its SHA-256 the row's, D3's identities re-checked on it, and D5's accounting
    re-derived from it equal to the row's."""
    from ..eval import slack_trace as stc
    from ..eval.routing_audit import TRACE_PREFIX

    p: list[str] = []
    for r in rows:
        if ir.is_failure(r):
            continue
        trace, bad = read_trace(root, r)
        if bad:
            p.append(bad)
            continue
        assert trace is not None
        miss = stc.capacity_problems(trace) + stc.lost_units_problems(
            trace, stc.traced_lost_consumer_units(r, TRACE_PREFIX))
        if miss:
            p.append(f"trace {r['slack_trace']}: {miss[:2]}")
        elif json.loads(r.get("slack_capacity") or "null") != json.loads(json.dumps(capacity_accounting(trace))):
            p.append(f"trace {r['slack_trace']}: D5's accounting differs from its row")
    return [f"{len(p)} trace problems, e.g. {p[:3]}"] if p else []


def read_problems(rows: Sequence[Mapping[str, Any]], jobs: Sequence[Mapping[str, Any]],
                  reference: Mapping[Key, Mapping[str, Any]] | None, root: Path, mode: str = EXP0139) -> list[str]:
    """D8 on the whole run: a failed job (incl. an observation or action outside its space), a missing / doubled /
    foreign row or one of another horizon (`m6_ttl_read.rows_problems`, with its digest check across arms and
    replicates), a neutrality difference, an identity miss, a bound not optimal or not nesting, a trace problem."""
    expected = {tr.key(j): int(j["horizon"]) for j in jobs}
    return (tr.rows_problems(rows, expected) + neutrality_problems(rows, reference, mode)
            + identity_row_problems(rows) + bound_problems(rows, bound_keys(jobs)) + trace_problems(root, rows))


# --- readings (D5, D6) ---

READING_RULE = ("design.md D6, per size and stack, pooled over the episodes that have bounds: a class's share = its "
                "units over all those episodes / all their lost units; coordination share = A + B + C, capacity share "
                "= D + E; coordination if the coordination share >= 0.60, capacity if the capacity share >= 0.60, "
                "else mixed; a 95% percentile interval of the deciding share from a bootstrap over worlds "
                f"({BOOTSTRAP_DRAWS} draws, seeded by sha256(salt|size|stack)); unstable if it crosses 0.60 (deciding "
                "share = the reading's own share; for mixed the larger of the two, unstable when its interval reaches "
                "0.60); leading class = the largest of the five if it leads the runner-up by >= 0.10, else none; the "
                "prize = F_A, F_B, F_C pooled / the delivered consumer units (the rows' units) of the same episodes; "
                "fewer than 2 worlds or no lost unit -> undefined.")
REPORTED = ("Reported, never deciding: per-world shares, shares by regime and rho tercile, D5's capacity shares, the "
            "paired difference between the stacks per class, the partly delivered units of rejected orders.")
NOT_A_CEILING = (
    "What the bounds relax: each one looks back over the whole episode with hindsight; it treats orders as divisible; "
    "its extra inputs need no funding and ignore the inventory limit; and any assembler may receive them. Within "
    "these relaxations it counts only units that could have been made in addition to everything actually produced: "
    "the realised production is held fixed, and nothing that ran loses its capacity or inputs. So classes A to D are "
    "upper bounds on what was recoverable, and class E is a lower bound on the loss that capacity alone explains. The "
    "bounds are not a ceiling on what a policy could deliver: a policy that produced different units with the same "
    "capacity is not measured, and a `coordination` reading says slack existed, not that a policy can reach it.")


def _f(x: Any) -> float:
    return float(x) if x not in (None, "") else 0.0


def _bounded(rows: Sequence[Mapping[str, Any]], size_of: Mapping[str, int], size: int, arm: str
             ) -> list[Mapping[str, Any]]:
    return [r for r in rows if not ir.is_failure(r) and r.get("slack_bounds") == "true" and r.get("arm") == arm
            and size_of.get(str(r["world"])) == size]


def world_sums(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """{world: class units A..E, lost, units, F_A..F_C, episodes}, summed over the world's bounded episodes."""
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        w = out.setdefault(str(r["world"]), dict.fromkeys(("A", "B", "C", "D", "E", "lost", "units", *PRIZE_BOUNDS,
                                                           "episodes"), 0.0))
        for k in "ABCDE":
            w[k] += _f(r[f"slack_class_{k}"])
        w["lost"] += _f(r["slack_lost"])
        w["units"] += _f(r["units"])
        for b in PRIZE_BOUNDS:
            w[b] += _f(r[f"slack_{b}"])
        w["episodes"] += 1
    return out


def shares(sums: Sequence[Mapping[str, float]]) -> dict[str, float] | None:
    lost = sum(s["lost"] for s in sums)
    return None if lost <= 0 else {k: sum(s[k] for s in sums) / lost for k in "ABCDE"}


def bootstrap_interval(ws: Mapping[str, Mapping[str, float]], seed_key: str) -> tuple[float, float] | None:
    """95% percentile interval of the pooled coordination share, resampling worlds with replacement."""
    names = sorted(ws)
    if len(names) < 2:
        return None
    rng = random.Random(int(hashlib.sha256(f"{BOOTSTRAP_SALT}|{seed_key}".encode()).hexdigest()[:16], 16))
    coord = [sum(ws[w][k] for k in COORDINATION_CLASSES) for w in names]
    lost = [ws[w]["lost"] for w in names]
    n, vals = len(names), []
    for _ in range(BOOTSTRAP_DRAWS):
        idx = [rng.randrange(n) for _ in range(n)]
        lo = sum(lost[i] for i in idx)
        vals.append(sum(coord[i] for i in idx) / lo if lo > 0 else 0.0)
    vals.sort()
    return (vals[int(math.floor(INTERVAL[0] * BOOTSTRAP_DRAWS))],
            vals[int(math.ceil(INTERVAL[1] * BOOTSTRAP_DRAWS)) - 1])


def stack_reading(ws: Mapping[str, Mapping[str, float]], seed_key: str) -> dict[str, Any]:
    """D6 items 1-3 on one size and stack from its per-world sums (nothing else enters)."""
    sh = shares(list(ws.values()))
    base: dict[str, Any] = {"worlds": len(ws), "episodes": int(sum(w["episodes"] for w in ws.values())),
                            "lost_units": sum(w["lost"] for w in ws.values()),
                            "delivered_units": sum(w["units"] for w in ws.values())}
    if sh is None or len(ws) < 2:
        return {**base, "reading": UNDEFINED, "unstable": None, "leading": None, "shares": sh,
                "note": "no lost unit" if sh is None else "fewer than 2 worlds"}
    c = sum(sh[k] for k in COORDINATION_CLASSES)
    cap = sum(sh[k] for k in CAPACITY_CLASSES)
    reading = COORDINATION if c >= THRESHOLD else CAPACITY if cap >= THRESHOLD else MIXED
    iv = bootstrap_interval(ws, seed_key)
    assert iv is not None
    civ, kiv = list(iv), [1.0 - iv[1], 1.0 - iv[0]]
    if reading == COORDINATION:
        deciding, div, unstable = c, civ, civ[0] < THRESHOLD
    elif reading == CAPACITY:
        deciding, div, unstable = cap, kiv, kiv[0] < THRESHOLD
    else:
        deciding, div = (c, civ) if c >= cap else (cap, kiv)
        unstable = div[1] >= THRESHOLD
    order = sorted("ABCDE", key=lambda k: (-sh[k], k))
    leading = order[0] if sh[order[0]] - sh[order[1]] >= LEAD_MARGIN - 1e-12 else NONE
    prize = {b: (sum(w[b] for w in ws.values()) / base["delivered_units"] if base["delivered_units"] > 0 else None)
             for b in PRIZE_BOUNDS}
    prize_units = {b: sum(w[b] for w in ws.values()) for b in PRIZE_BOUNDS}
    return {**base, "reading": reading, "unstable": bool(unstable), "leading": leading, "shares": sh,
            "coordination_share": c, "capacity_share": cap, "deciding_share": deciding, "interval": div,
            "coordination_interval": civ, "prize": prize, "prize_units": prize_units}


def capacity_shares(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """D5, pooled over every played episode: each field's share of max capacity per scope and role, plus the
    stranded input capacity as a share of max and of worked input capacity (reported)."""
    tot: dict[str, dict[str, dict[str, float]]] = {}
    stranded = [0.0, 0.0]
    for r in rows:
        acc = json.loads(r["slack_capacity"])
        for sc, roles in acc["capacity"].items():
            for ro, vals in roles.items():
                cell = tot.setdefault(sc, {}).setdefault(ro, {})
                for f, v in vals.items():
                    cell[f] = cell.get(f, 0.0) + float(v)
        stranded[0] += float(acc["stranded_input_capacity"])
        stranded[1] += float(acc["stranded_input_units"])
    out = {sc: {ro: {f: (v / vals["max"] if vals.get("max") else None) for f, v in vals.items() if f != "max"}
                for ro, vals in roles.items()} for sc, roles in tot.items()}
    m = tot.get("all", {}).get("all", {})
    return {"shares_of_max": out, "stranded_input_capacity": stranded[0], "stranded_input_units": stranded[1],
            "stranded_share_of_max": stranded[0] / m["max"] if m.get("max") else None,
            "stranded_share_of_worked_input": stranded[0] / m["worked_input"] if m.get("worked_input") else None}


def axis_shares(ws: Mapping[str, Mapping[str, float]], meta: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Pooled class shares by regime and by rho tercile (reported)."""
    terc, _ = ir.rho_terciles({w: float(meta[w]["rho"]) for w in ws}) if ws else ({}, [])
    cells: dict[str, dict[str, list[str]]] = {"regime": {}, "rho_tercile": {}}
    for w in sorted(ws):
        cells["regime"].setdefault(str(meta[w]["regime"]), []).append(w)
        cells["rho_tercile"].setdefault(terc[w], []).append(w)
    return {ax: {c: {"worlds": len(v), "shares": shares([ws[w] for w in v])} for c, v in sorted(cs.items())}
            for ax, cs in cells.items()}


def paired_differences(a: Mapping[str, Mapping[str, float]], b: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    """Per class and lost units: f40_v15 - bar, per world the mean per bounded episode, mean and SE over the worlds
    both stacks have (reported: where the learned stack's lead sits)."""
    common = sorted(set(a) & set(b))
    out: dict[str, Any] = {"worlds": len(common)}
    for k in (*"ABCDE", "lost", "units"):
        d = [a[w][k] / a[w]["episodes"] - b[w][k] / b[w]["episodes"] for w in common]
        m, se = ir.mean_se(d)
        out[k] = {"mean": m, "se": se}
    return out


def build_reading(rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Mapping[str, Any]],
                  sizes: Sequence[int] = SIZES) -> dict[str, Any]:
    """`readings` (deciding: per size and stack the reading, the unstable flag, the leading class) and `per_size`
    (every number, the reported tables included); the bound set actually read is stated per size."""
    size_of = {w: int(m["size"]) for w, m in meta.items()}
    readings: dict[str, Any] = {}
    per: dict[str, Any] = {}
    for s in SIZES:
        if s not in sizes:
            readings[str(s)] = {a: {"reading": NOT_PLAYED} for a in ARMS}
            continue
        sums = {a: world_sums(_bounded(rows, size_of, s, a)) for a in ARMS}
        st = {a: stack_reading(sums[a], f"{s}|{a}") for a in ARMS}
        readings[str(s)] = {a: {"reading": st[a]["reading"], "unstable": st[a]["unstable"],
                                "leading": st[a]["leading"]} for a in ARMS}
        played = [r for r in rows if not ir.is_failure(r) and size_of.get(str(r["world"])) == s]
        bounded = [r for r in played if r.get("slack_bounds") == "true"]
        per[str(s)] = {
            "stacks": st,
            "bound_set": {"episodes": len(bounded), "worlds": len({r["world"] for r in bounded}),
                          "replicates": sorted({int(r["replicate"]) for r in bounded}),
                          "episodes_played": len(played)},
            "per_world": {a: {w: {"shares": shares([v]), "lost": v["lost"], "units": v["units"]}
                              for w, v in sorted(sums[a].items())} for a in ARMS},
            "by_axis": {a: axis_shares(sums[a], meta) for a in ARMS},
            "capacity": {a: capacity_shares([r for r in played if r.get("arm") == a]) for a in ARMS},
            "paired_differences": paired_differences(sums[DECIDING], sums[BAR]),
            "partial_units": {a: sum(_f(r["slack_partial_units"]) for r in played if r.get("arm") == a)
                              for a in ARMS}}
    return {"readings": readings, "per_size": per}


def reading_doc(pins: Mapping[str, Any], problems: Sequence[str], rows: Sequence[Mapping[str, Any]],
                meta: Mapping[str, Mapping[str, Any]] | None, sizes: Sequence[int]) -> dict[str, Any]:
    doc: dict[str, Any] = {"format": READING_FORMAT, "dry_run": bool(pins.get("dry_run")),
                           "note": "dry run: not a reading" if pins.get("dry_run") else None,
                           "bound_plan": pins.get("bound_plan"), "neutrality": pins.get("neutrality"),
                           "rule": READING_RULE, "reported": REPORTED, "not_a_ceiling": NOT_A_CEILING,
                           "d5_note": D5_NOTE, "rows": len(rows), "invalid": list(problems)}
    if problems or meta is None:
        return {**doc, "reading": INVALID}
    return {**doc, "reading": "valid", **build_reading(rows, meta, sizes)}


# --- RESULT.md skeleton ---

D5_NOTE = ("A final producer declares a product with consumer demand in the episode; an upstream one declares none. "
           "The cycles with lost units are the cycles inside a lost order's window (placement .. placement + TTL). "
           "Stranded input capacity = end-stock units x the product's own per-unit capacity, the smallest over its "
           "declarers, one level only: the capacity spent on a composite input's own inputs is not counted, so it "
           "understates the work that fed no delivery.")
RESULT_MARKER = ("<!-- m6_slack_read skeleton: the driver rewrites this file while this line is here; delete the line "
                 "once you edit it -->")
_fmt = ir._fmt


def result_skeleton(reading: Mapping[str, Any]) -> str:
    L = [RESULT_MARKER, "# EXP-NNNN: where the lost consumer units sit, against unused capacity (add-capacity-slack-"
         "read)", ""]
    if reading.get("dry_run"):
        L += ["**Dry run: not a reading.**", ""]
    L += ["## Question", "", "On EXP-0139's worlds at TTL 2, how did each stack spend its installed capacity, and how "
          "many lost consumer units could have been made from what went unused (design.md D4 to D6)?", "",
          "## Result (plain English)", "", "TODO (task 3.1).", "", "## What the bounds can and cannot say", "",
          NOT_A_CEILING, ""]
    if reading.get("reading") == INVALID:
        return "\n".join(L + ["## Reading", "", "**invalid**: no reading.", "", *[f"- {p}" for p in reading["invalid"]],
                              ""])
    L += ["## Readings (deciding: D6)", "", reading["rule"], "",
          "| size | stack | reading | unstable | leading | coordination share | interval | capacity share | A | B | C "
          "| D | E | worlds | episodes |", "|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s, ps in sorted(reading["per_size"].items(), key=lambda kv: int(kv[0])):
        for a in ARMS:
            x = ps["stacks"][a]
            sh = x.get("shares") or {}
            iv = x.get("interval")
            L.append(f"| {s} | {a} | {x['reading']} | {x['unstable']} | {x['leading']} | "
                     f"{_fmt(x.get('coordination_share'), 3)} | "
                     f"{'–' if iv is None else f'{iv[0]:.3f} .. {iv[1]:.3f}'} | {_fmt(x.get('capacity_share'), 3)} | "
                     + " | ".join(_fmt(sh.get(k), 3) for k in "ABCDE") + f" | {x['worlds']} | {x['episodes']} |")
    L += ["", "## The prize (F_A, F_B, F_C as shares of delivered consumer units; with the reading)", "",
          "| size | stack | F_A | F_B | F_C | delivered | lost |", "|---|---|---:|---:|---:|---:|---:|"]
    for s, ps in sorted(reading["per_size"].items(), key=lambda kv: int(kv[0])):
        for a in ARMS:
            x = ps["stacks"][a]
            pz = x.get("prize") or {}
            L.append(f"| {s} | {a} | " + " | ".join(_fmt(pz.get(b), 4) for b in PRIZE_BOUNDS)
                     + f" | {_fmt(x['delivered_units'], 0)} | {_fmt(x['lost_units'], 0)} |")
    L += ["", "## Which episodes have bounds", ""]
    for s, ps in sorted(reading["per_size"].items(), key=lambda kv: int(kv[0])):
        b = ps["bound_set"]
        L.append(f"- {s} producers: {b['episodes']} of {b['episodes_played']} replayed episodes ({b['worlds']} worlds, "
                 f"replicates {b['replicates']}, both stacks); the readings pool over these.")
    L += ["", "## How the capacity was spent (D5; shares of max capacity, all cycles; reported)", "", D5_NOTE, "",
          "| size | stack | role | worked consumer | worked input | worked investment | held | free | degraded |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for s, ps in sorted(reading["per_size"].items(), key=lambda kv: int(kv[0])):
        for a in ARMS:
            for ro, v in sorted(ps["capacity"][a]["shares_of_max"].get("all", {}).items()):
                L.append(f"| {s} | {a} | {ro} | " + " | ".join(_fmt(v.get(f), 3) for f in (
                    "worked_consumer", "worked_input", "worked_investment", "held", "free", "degraded")) + " |")
    L += ["", "## Paired difference f40_v15 - bar per class (units per episode; reported)", "",
          "| size | worlds | A | B | C | D | E | lost | delivered |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s, ps in sorted(reading["per_size"].items(), key=lambda kv: int(kv[0])):
        d = ps["paired_differences"]
        L.append(f"| {s} | {d['worlds']} | " + " | ".join(_fmt(d[k]["mean"], 1) for k in (*"ABCDE", "lost", "units"))
                 + " |")
    L += ["", "## What it leads to (design.md D7)", "", "TODO (task 3.1).", "", "## Conclusions", "",
          "TODO (task 3.1).", ""]
    return "\n".join(L)


def _finish(out: Path, problems: Sequence[str], rows: Sequence[Mapping[str, Any]],
            meta: Mapping[str, Mapping[str, Any]] | None, sizes: Sequence[int], log: Callable[[str], None]) -> int:
    pins = json.loads((out / RUN_FILE).read_text())
    doc = ir._canon_json(reading_doc(pins, problems, rows, meta, sizes))
    ir._write_atomic(out / READING_FILE, json.dumps(doc, indent=1, sort_keys=True) + "\n")
    path = out / "RESULT.md"
    if not path.exists() or RESULT_MARKER in path.read_text().splitlines()[:1]:
        ir._write_atomic(path, result_skeleton(doc))
    if problems:
        log(f"[slack_read] invalid: {list(problems)[:3]}")
        return INVALID_EXIT
    log(f"[slack_read] done: {len(rows)} rows, readings {doc.get('readings')}")
    return 0


# --- refusals ---


def prereg_problems() -> list[str]:
    """A real timing, size or run needs the pinned v30 (task 1.4): present, SHA-256 equal to the pin, its format, and
    the document rebuilt from the code equal to the file (the differing sections named)."""
    if PREREG_V30_SHA256 is None:
        return ["no pinned m6_prereg_v30.json (task 1.4: freeze and pin it)"]
    if _sha(PREREG_V30_PATH) != PREREG_V30_SHA256:
        return ["m6_prereg_v30.json does not match its pinned SHA-256"]
    doc = json.loads(PREREG_V30_PATH.read_text())
    if doc.get("format") != PREREG_FORMAT:
        return [f"m6_prereg_v30.json is not a {PREREG_FORMAT} document"]
    diff = ir.prereg_diff(doc, json.loads(json.dumps(registered_prereg_v30())))
    return [f"the v30 pre-registration differs from the code in {diff}"] if diff else []


def real_problems(exp0139: str | Path, turn_models: str, start_models: str, source_commit: str,
                  filters: Mapping[str, Any]) -> list[str]:
    """Every real-run refusal of task 1.3: the pin, the input hashes, the checkpoints, the source commit, a host that
    is not x86, a filter."""
    p = (prereg_problems() + input_problems(exp0139) + tr.checkpoint_problems(turn_models, start_models)
         + ir.commit_problems(source_commit) + arch_problems())
    set_ = sorted(k for k, v in filters.items() if v is not None)
    return p + ([f"a filter is set ({set_})"] if set_ else [])


# --- --mode run ---


def job_fingerprint() -> str:
    """Job construction, the observer seam and the slack cells (with the TTL read's job fingerprint): a resume needs
    the same."""
    return ir._sources([replay_jobs, play_slack_job, _observed, slack_cells, capacity_accounting, bound_cells,
                        trace_name, write_trace]) + ":" + tr.job_fingerprint()


def run(out_dir: str | Path, *, exp0139: str | Path, turn_models: str, start_models: str, workers: int = 1,
        source_commit: str = "", dry_run: bool = False, sizes_path: str | Path | None = None,
        worlds: Mapping[int, int] | None = None, horizon: int | None = None, episodes: int | None = None,
        replicates: Sequence[int] | None = None, job_fn: JobFn = play_slack_job, segment_rows: int = 0,
        log: Callable[[str], None] = print) -> int:
    """The read end to end, resumable on the same `out_dir`: the replays with the observer (bounds in the job for the
    bound set) in segments, then validity (D8) and the readings (D6). Exit 0, 2 (invalid), 3 (sizes.json says no
    run). Dry-run filters: `worlds` (per size, the first n kept; its keys = the sizes played), `horizon`, `episodes`,
    `replicates`; off the registered horizon a dry run's neutrality reference is each job's own unobserved play."""
    filters = {"worlds": worlds, "horizon": horizon, "episodes": episodes, "replicates": replicates}
    sizes_doc = json.loads(Path(sizes_path).read_text()) if sizes_path else None
    if not dry_run:
        p = real_problems(exp0139, turn_models, start_models, source_commit, filters)
        if sizes_doc is None:
            p.append("a real run needs --sizes (sizes.json from --mode size)")
        else:
            p += sizes_problems(sizes_doc)
        ir.refuse(p)
    else:
        bad = input_problems(exp0139)
        if bad:
            raise ValueError("; ".join(bad))
    if sizes_doc is not None and not sizes_doc.get("run"):
        log(f"[slack_read] sizes.json says the read must not run: {sizes_doc.get('reason')}")
        return SIZE_EXIT
    out = Path(out_dir)
    src = Path(exp0139)
    doc = load_selection(src / SELECTION_FILE)
    plan = BoundPlan.from_dict(sizes_doc["plan"]) if sizes_doc is not None else default_plan()
    sizes = tuple(sorted(worlds)) if worlds is not None else SIZES
    horizons = {s: horizon for s in SIZES} if horizon is not None else dict(HORIZONS)
    mode = PLAIN if horizon is not None and any(horizon != HORIZONS[s] for s in sizes) else EXP0139
    pins = json.loads(json.dumps({
        "format": RUN_FORMAT, "dry_run": dry_run, "source_commit": source_commit, "prereg": PREREG_V30_SHA256,
        "job_fingerprint": job_fingerprint() if job_fn is play_slack_job else f"injected:{job_fn.__name__}",
        "bound_plan": plan.to_dict(), "neutrality": mode, "host_arch": host_arch(),
        "inputs_sha256": {SELECTION_FILE: SELECTION_SHA256, LOCK_FILE: LOCK_SHA256,
                          REFERENCE_FILE: REFERENCE_ROWS_SHA256},
        "sizes_sha256": _sha(Path(sizes_path)) if sizes_path else None,
        "turn_models": str(turn_models), "start_models": str(start_models),
        "filters": {k: (None if v is None else (sorted(v.items()) if isinstance(v, Mapping) else v))
                    for k, v in filters.items()}}))
    run_path = out / RUN_FILE
    if run_path.exists():
        bad = ir.resume_problems(json.loads(run_path.read_text()), pins)
        if bad:
            raise ValueError("; ".join(bad))
        log(f"[slack_read] resume in {out}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        ir._write_atomic(run_path, json.dumps({**pins, "started": time.time()}, indent=1, sort_keys=True) + "\n")
    for name in (SELECTION_FILE, LOCK_FILE):  # the registered inputs travel with the result (recompute reads them)
        shutil.copyfile(src / name, out / name)
    jobs = replay_jobs(doc, out / SELECTION_FILE, plan, horizons, turn_models, start_models, worlds=worlds,
                       episodes=episodes, replicates=replicates)
    root = str(out.resolve())
    jobs = [{**j, "slack_trace_dir": root, **({"slack_plain": True} if mode == PLAIN else {})} for j in jobs]
    rows = ir.load_segments(out, READ_SEGMENT)
    bad = tr.resume_rows_problems(rows, jobs)
    if bad:
        raise ValueError("; ".join(bad))
    done = {tr.key(r) for r in rows}
    left = [j for j in jobs if tr.key(j) not in done]
    log(f"[slack_read] replays: {len(jobs)} ({len(bound_keys(jobs))} with bounds; {len(done)} saved, {len(left)} to "
        f"play), neutrality {mode}")
    with ir.WorkerPool(job_fn, workers, out / LIVE_FILE) as pool:
        rows += pool.stream(left, lambda rs: ir.save_segment(out, READ_SEGMENT, rs),
                            segment_rows or max(8, 4 * max(1, workers)), stamp=True)
    rows = sorted(rows, key=tr.key)
    ir._write_atomic(out / ROWS_FILE, ir._jsonl(rows))
    reference = load_reference(src / REFERENCE_FILE) if mode == EXP0139 else None
    return _finish(out, read_problems(rows, jobs, reference, out, mode), rows, world_meta(doc), sizes, log)


# --- --mode recompute ---


def resolve_sample(rows: Sequence[Mapping[str, Any]], size_of: Mapping[str, int]) -> list[Mapping[str, Any]]:
    """The registered recompute sample: per size and arm, the first `RESOLVE_SAMPLE[size]` bound-set episodes in
    sha256(RESOLVE_SALT|world|episode|replicate|arm) order."""
    out = []
    for s in SIZES:
        for a in ARMS:
            cand = [r for r in rows if not ir.is_failure(r) and r.get("slack_bounds") == "true" and r.get("arm") == a
                    and size_of.get(str(r["world"])) == s]
            cand.sort(key=lambda r: hashlib.sha256("|".join([RESOLVE_SALT, *tr.key(r)[:4]]).encode()).hexdigest())
            out += cand[:RESOLVE_SAMPLE[s]]
    return out


def resolve_job(job: Mapping[str, Any]) -> dict[str, str]:
    """Re-solve one sampled episode's bounds from its trace (`--mode recompute`)."""
    from ..eval.slack_trace import slack_bounds

    trace, bad = read_trace(Path(job["root"]), job["row"])
    if bad:
        return {"key": json.dumps(tr.key(job["row"])), "problem": bad}
    return {"key": json.dumps(tr.key(job["row"])), **bound_cells(slack_bounds(trace))}


def resolve_problems(rows: Sequence[Mapping[str, Any]], again: Sequence[Mapping[str, str]]) -> list[str]:
    """The re-solved bounds and classes against the rows', within RESOLVE_TOL x max(1, lost units)."""
    from ..eval.slack_trace import BOUNDS, OPTIMAL

    by = {tr.key(r): r for r in rows if not ir.is_failure(r)}
    p = []
    for a in again:
        k = tuple(json.loads(a["key"]))
        r = by[k]  # type: ignore[index]
        if a.get("problem"):
            p.append(f"{k}: {a['problem']}")
            continue
        eps = RESOLVE_TOL * max(1.0, _f(r["slack_lost"]))
        if any(a[f"slack_{n}_status"] != OPTIMAL for n in BOUNDS):
            p.append(f"{k}: a re-solved bound is not optimal")
        far = [f for f in (*(f"slack_{n}" for n in BOUNDS), *(f"slack_class_{c}" for c in "ABCDE"))
               if a.get(f) in (None, "") or abs(_f(a[f]) - _f(r.get(f))) > eps]
        if far:
            p.append(f"{k}: re-solved {far} differ from the row beyond {eps}")
    return p


def recompute(out_dir: str | Path, *, exp0139: str | Path, workers: int = 1, log: Callable[[str], None] = print
              ) -> int:
    """`--mode recompute`: rebuild `reading.json` from `episode_rows.jsonl` (validity re-checked: the reference rows,
    every trace's hash, identities and D5's accounting) and re-solve the registered sample's bounds from their
    traces. MATCH 0; MISMATCH or invalid (recorded or rebuilt) 2."""
    out = Path(out_dir)
    recorded = json.loads((out / READING_FILE).read_text())
    pins = json.loads((out / RUN_FILE).read_text())
    problems: list[str] = []
    meta = None
    rows: list[dict[str, Any]] = []
    sizes: Sequence[int] = SIZES
    try:
        doc = load_selection(out / SELECTION_FILE)
        meta = world_meta(doc)
        rows = [json.loads(x) for x in (out / ROWS_FILE).read_text().splitlines() if x.strip()]
        f = dict(pins.get("filters") or {})
        worlds = dict(f["worlds"]) if f.get("worlds") else None
        sizes = tuple(sorted(int(s) for s in worlds)) if worlds else SIZES
        horizon = f.get("horizon")
        horizons = {s: int(horizon) for s in SIZES} if horizon else dict(HORIZONS)
        jobs = replay_jobs(doc, out / SELECTION_FILE, BoundPlan.from_dict(pins["bound_plan"]), horizons, "", "",
                           worlds={int(s): int(n) for s, n in worlds.items()} if worlds else None,
                           episodes=f.get("episodes"), replicates=f.get("replicates"))
        if not pins.get("dry_run"):
            problems += input_problems(exp0139)
        reference = load_reference(Path(exp0139) / REFERENCE_FILE) if pins["neutrality"] == EXP0139 else None
        problems += read_problems(rows, jobs, reference, out, pins["neutrality"])
    except (ValueError, OSError, KeyError) as exc:
        problems.append(f"recompute: {exc}")
    rebuilt = ir._canon_json(reading_doc(pins, problems, rows, meta, sizes))
    if recorded.get("reading") == INVALID or rebuilt.get("reading") == INVALID:
        log(f"[slack_read] recompute: invalid (recorded {recorded.get('invalid')}, rebuilt {rebuilt.get('invalid')})")
        return INVALID_EXIT
    sample = resolve_sample(rows, {w: int(m["size"]) for w, m in (meta or {}).items()})
    with ir.WorkerPool(resolve_job, workers) as pool:
        again = pool([{"root": str(out), "row": dict(r)} for r in sample])
    bad = resolve_problems(rows, again)
    diff = sorted(k for k in set(rebuilt) | set(recorded) if rebuilt.get(k) != recorded.get(k))
    if diff or bad:
        log(f"[slack_read] recompute: MISMATCH in {diff} {bad[:3]}")
        return INVALID_EXIT
    log(f"[slack_read] recompute: MATCH ({rebuilt['readings']}; {len(sample)} episodes re-solved)")
    return 0


# --- --mode timing (task 2.1) ---


def timing_jobs(doc: Mapping[str, Any], selection_path: str | Path, horizons: Mapping[int, int], turn_models: str,
                start_models: str, sizes: Sequence[int] = SIZES) -> list[dict[str, Any]]:
    """Per size the first kept world's first episode, both arms, replicates 0 and 1 (both in the reference: eight
    jobs, one per vCPU of a ccx33), every bound; 42 first."""
    allb = BoundPlan({s: 1 for s in sizes}, {s: list(REPLICATES) for s in sizes})
    return replay_jobs(doc, selection_path, allb, horizons, turn_models, start_models, worlds={s: 1 for s in sizes},
                       episodes=1)


def run_timing(out_dir: str | Path, *, exp0139: str | Path, turn_models: str, start_models: str, workers: int = 1,
               source_commit: str = "", dry_run: bool = False, horizon: int | None = None,
               sizes: Sequence[int] | None = None, job_fn: JobFn = play_slack_job,
               log: Callable[[str], None] = print) -> int:
    """`timing.json`: per size and arm the replay's seconds with the observer (play + trace + accounting) and each
    bound's seconds, with every worker busy; the timed rows checked against EXP-0139's (D2) and every bound optimal.
    Exit 2 on a failed job, a missing cell, a neutrality difference, an identity miss or a bound problem."""
    filters = {"horizon": horizon, "sizes": sizes}
    if not dry_run:
        ir.refuse(real_problems(exp0139, turn_models, start_models, source_commit, filters))
    elif input_problems(exp0139):
        raise ValueError("; ".join(input_problems(exp0139)))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(exp0139)
    doc = load_selection(src / SELECTION_FILE)
    sz = tuple(sorted(sizes)) if sizes else SIZES
    horizons = {s: horizon for s in SIZES} if horizon is not None else dict(HORIZONS)
    mode = PLAIN if horizon is not None and any(horizon != HORIZONS[s] for s in sz) else EXP0139
    root = str(out.resolve())
    jobs = [{**j, "slack_trace_dir": root, **({"slack_plain": True} if mode == PLAIN else {})}
            for j in timing_jobs(doc, src / SELECTION_FILE, horizons, turn_models, start_models, sz)]
    t0 = time.perf_counter()
    with ir.WorkerPool(job_fn, workers) as pool:
        rows = pool(jobs)
    wall = time.perf_counter() - t0
    reference = load_reference(src / REFERENCE_FILE) if mode == EXP0139 else None
    problems = read_problems(rows, jobs, reference, out, mode)
    size_of = {w: int(m["size"]) for w, m in world_meta(doc).items()}
    samples: dict[str, dict[str, dict[str, list[float]]]] = {}
    for r in rows:
        if ir.is_failure(r):
            continue
        cell = samples.setdefault(str(size_of[str(r["world"])]), {}).setdefault(str(r["arm"]), {})
        cell.setdefault("replay", []).append(_f(r["slack_play_seconds"]) + _f(r["slack_trace_seconds"]))
        cell.setdefault("row_seconds", []).append(_f(r["seconds"]))
        cell.setdefault("bounds", []).append(_f(r.get("slack_bounds_seconds")))
        for n, v in json.loads(r.get("slack_lp") or "{}").items():
            cell.setdefault(n, []).append(float(v[3]))
        if reference is not None and tr.key(r) in reference:
            cell.setdefault("reference_seconds", []).append(_f(reference[tr.key(r)]["seconds"]))
    seconds = {s: {a: {k: sum(v) / len(v) for k, v in sorted(c.items())} for a, c in sorted(av.items())}
               for s, av in sorted(samples.items())}
    missing = [f"{s}/{a}" for s in sz for a in ARMS if a not in seconds.get(str(s), {})]
    if missing:
        problems.append(f"no timing for {missing}")
    tdoc = {"format": TIMING_FORMAT, "dry_run": dry_run, "source_commit": source_commit, "prereg": PREREG_V30_SHA256,
            "host_arch": host_arch(), "workers": int(workers), "cpu_count": os.cpu_count(), "neutrality": mode,
            "horizons": {str(s): int(horizons[s]) for s in sz}, "seconds": seconds, "samples": samples,
            "wall_seconds": wall, "jobs": len(jobs),
            "lp": {tr.key(r)[3] + "@" + str(size_of[str(r["world"])]): json.loads(r["slack_lp"])
                   for r in rows if not ir.is_failure(r) and r.get("slack_lp")},
            "trace_bytes": {str(size_of[str(r["world"])]): int(r["slack_trace_bytes"]) for r in rows
                            if not ir.is_failure(r)},
            "invalid": problems}
    ir._write_atomic(out / "timing.json", tr.timing_text(tdoc))
    log(f"[slack_read] timing {json.dumps(seconds)} {problems}")
    return INVALID_EXIT if problems else 0


# --- --mode size (sizing.md's rule) ---


@dataclass
class SizeConfig:
    """sizing.md's numbers (frozen into v30 by task 1.4)."""

    tranche_vcpu_h: float = 36.0  # sizing.md (director, 2026-11-29)
    stop_factor: float = 1.5
    workers: int = 8  # ccx33
    # EXP-0139's measured ccx33 worker life outside the job (archived add-ttl-price-read notes/3.1.md, "Hetzner x86
    # finish"): 124 s creation -> job launch (cloud-init incl. Tailscale, uv, Python, torch; sync; install; dry run)
    # + 21 s exit -> destroy (final pull) = 8,521 s life - 8,376 s job (supervisor 2026-11-29: a deliberate value)
    setup_seconds: float = 145.0
    plan: dict[str, Any] = field(default_factory=lambda: default_plan().to_dict())


def estimate(timing: Mapping[str, Any], plan: BoundPlan, cfg: SizeConfig) -> dict[str, Any]:
    """Replays: every episode of the selection (KEPT worlds x episodes x replicates per arm) at its measured replay
    cost; bounds: the plan's episodes at their measured cost; wall = max(CPU-s / workers, the longest job); billed =
    (wall + setup) x workers / 3600."""
    sec = timing["seconds"]
    missing = [f"{s}/{a}" for s in SIZES for a in ARMS if a not in sec.get(str(s), {})]
    if missing:
        raise ValueError(f"timing.json has no seconds for {missing}: the size rule needs both sizes and arms")
    per = EPISODES_PER_WORLD * len(REPLICATES)
    replay = {s: KEPT[s] * per * sum(float(sec[str(s)][a]["replay"]) for a in ARMS) for s in SIZES}
    bounds = {s: plan.worlds[s] * EPISODES_PER_WORLD * len(plan.replicates[s])
              * sum(float(sec[str(s)][a]["bounds"]) for a in ARMS) for s in SIZES}
    longest = max(float(sec[str(s)][a]["replay"]) + float(sec[str(s)][a]["bounds"]) for s in SIZES for a in ARMS)
    w = max(1, cfg.workers)
    cpu = sum(replay.values()) + sum(bounds.values())
    wall = max(cpu / w, longest)
    return {"cpu_seconds": {"replay": {str(s): v for s, v in replay.items()},
                            "bounds": {str(s): v for s, v in bounds.items()}},
            "cpu_seconds_total": cpu, "wall_seconds": wall,
            "billed_vcpu_h": (wall + cfg.setup_seconds) * w / 3600.0,
            "episodes": {"replay": {str(s): KEPT[s] * per * len(ARMS) for s in SIZES},
                         "bounds": {str(s): plan.worlds[s] * EPISODES_PER_WORLD * len(plan.replicates[s]) * len(ARMS)
                                    for s in SIZES}}}


def size_rule(timing: Mapping[str, Any], billed_so_far: float, cfg: SizeConfig | None = None) -> dict[str, Any]:
    """sizing.md: plan at most (tranche - billed so far) / stop_factor; cut the bound set in SIZE_CUTS order until it
    fits; never a replay, an arm or a bound of the chain; not fitting at the floor, or an invalid timing: no run."""
    cfg = SizeConfig() if cfg is None else cfg
    limit = (cfg.tranche_vcpu_h - billed_so_far) / cfg.stop_factor
    plan = BoundPlan.from_dict(cfg.plan)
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
            "shortfall": None if run_ else {"vcpu_h_over_limit": est["billed_vcpu_h"] - limit,
                                            "estimate_at_floor_vcpu_h": est["billed_vcpu_h"],
                                            "default_vcpu_h": default["billed_vcpu_h"], "limit_vcpu_h": limit},
            "reason": reason}


def sizes_problems(sizes_doc: Mapping[str, Any]) -> list[str]:
    """A real sizes.json: real, sized under the pinned v30, its embedded timing real, under the pin and hashing to
    `timing_sha256`, and the rule re-run on it giving the same run and plan."""
    if sizes_doc.get("format") != SIZES_FORMAT or sizes_doc.get("dry_run") is not False:
        return ["--sizes is not a real sizes.json"]
    timing = sizes_doc.get("timing")
    if not isinstance(timing, Mapping) or "billed_so_far" not in sizes_doc:
        return ["--sizes embeds no timing (re-run --mode size)"]
    p = []
    if PREREG_V30_SHA256 is None or sizes_doc.get("prereg") != PREREG_V30_SHA256:
        p.append("--sizes was not sized under the pinned v30")
    if timing.get("format") != TIMING_FORMAT or timing.get("dry_run") is not False:
        p.append("--sizes embeds a timing that is not a real timing.json")
    if PREREG_V30_SHA256 is None or timing.get("prereg") != PREREG_V30_SHA256:
        p.append("--sizes embeds a timing not timed under the pinned v30")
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
    return p + plan_problems(BoundPlan.from_dict(sizes_doc["plan"]))


def run_size(timing_path: str | Path, billed_so_far: float, out_dir: str | Path, *, dry_run: bool = False,
             log: Callable[[str], None] = print) -> int:
    """sizes.json from a timing.json; exit 3 when the read must not run. A real size refuses a dry timing, one not
    timed under the pinned v30, and a v30 that misses its pin."""
    timing = json.loads(Path(timing_path).read_text())
    if timing.get("format") != TIMING_FORMAT:
        raise ValueError(f"{timing_path} is not a {TIMING_FORMAT} file")
    if not dry_run:
        ir.refuse(prereg_problems() + (["a real size needs a real timing.json (not a dry run)"]
                                       if timing.get("dry_run") is not False else [])
                  + ([] if PREREG_V30_SHA256 is not None and timing.get("prereg") == PREREG_V30_SHA256
                     else ["timing.json was not timed under the pinned v30"]))
    doc = {**size_rule(timing, billed_so_far), "dry_run": dry_run, "prereg": PREREG_V30_SHA256,
           "timing_sha256": hashlib.sha256(Path(timing_path).read_bytes()).hexdigest(), "timing": timing}
    ir._write_atomic(Path(out_dir) / "sizes.json", json.dumps(doc, indent=1, sort_keys=True) + "\n")
    log(f"[slack_read] size: run {doc['run']} cuts {doc['cuts']} estimate {doc['estimate']['billed_vcpu_h']:.2f} "
        f"vCPU-h limit {doc['limit_vcpu_h']:.2f} {doc['reason'] or ''}")
    return 0 if doc["run"] else SIZE_EXIT


# --- the pre-registration v30 (task 1.4; frozen before any data, pinned in PREREG_V30_SHA256) ---

# notes/user-decisions.md, "Planning assumptions the user has not been asked about", as written (the first is the
# planning estimate; the director's sizing decision below supersedes it)
PLANNING_ASSUMPTIONS = (
    "The estimate is about 9 vCPU-h, above \"a few\": the replays alone are about 6, and the cost of the bounds is "
    "unmeasured.",
    "The loss is divided by four slack bounds (a linear program per episode), not by per-order rules. The director "
    "told the user a plan to extend the existing cause classifier (`supply_trace`); the code map then showed it does "
    "not fit the learned stack's accept turn, so this change measures slack directly and leaves that classifier as it "
    "is. Reported to the user with the plan.",
    "The read replays EXP-0139's worlds at TTL 2; no new world is drawn.",
    "The bounds are upper bounds and hold the realised production fixed; they are not a ceiling for a policy.")
# the approved decisions before data (notes/user-decisions.md, notes/supervisor-decisions.md, sizing.md's addendum)
DECISIONS_V30 = {
    "user_2026-11-29_choice": "capacity-load accounting chosen after EXP-0139; no training; x86 only",
    "director_2026-11-29_tranche": "tranche 20 -> 36 vCPU-h of worker life for the whole change, setup included; plan "
                                   "limit (36 - billed so far) / 1.5; no single run plans above 40 vCPU-h; expected "
                                   "spend about 19.5 vCPU-h",
    "director_2026-11-29_bound_set": "bounds by default on every episode at 12 producers and on replicate 0 at 42 "
                                     "(both episodes of every world, both arms); every episode is replayed; the "
                                     "program is not reformulated unless the timing seed on the worker refuses the "
                                     "floor (that goes to the director first)",
    "supervisor_2026-11-29_unstable_mixed": "for a mixed reading the deciding share is the larger of the coordination "
                                            "and capacity shares, unstable when its 95% interval reaches 0.60",
    "supervisor_2026-11-29_prize": "the prize denominator is the rows' delivered consumer units (whole completed "
                                   "orders); the partly delivered units of rejected orders are reported apart",
    "supervisor_2026-11-29_setup": "the size rule's setup time is a deliberate frozen value: 145 s, EXP-0139's "
                                   "measured ccx33 worker life outside its job (124 s creation -> launch incl. the "
                                   "x86 env build, 21 s exit -> destroy; archived add-ttl-price-read notes/3.1.md)",
    "supervisor_2026-11-29_traces": "traces/ goes under git-lfs in the EXP directory",
    "supervisor_2026-11-29_recompute": "recompute (with its re-solve sample) runs on the worker before the final pull "
                                       "and again locally after the destroy, as the verification step",
    "supervisor_2026-11-29_recompute_cost": "task 1.4: the setup time is 145 s; the on-worker recompute (about "
                                            "1.1-1.3 vCPU-h, 10 re-solves incl. two at 42) is not in the size "
                                            "estimate; it fits inside the 1.5x stop margin and is billed in 3.1's "
                                            "ledger row",
    "supervisor_2026-11-29_d5": "D5 definitions as D5_NOTE (reported only)"}
# notes/1.2.md, "Details settled": the program as implemented in eval/slack_trace.py
BOUND_DETAILS = (
    "an extra consumer unit counts in the cycle it is made, against a bucket whose window holds that cycle",
    "an extra input made in cycle t is usable from t + 1 (the domain's rule for real deliveries)",
    "the stock row of cycle t is the inventory right after produce (after this cycle's consumption, before its "
    "deliveries); the counterfactual stock is never negative at any producer, product and later played cycle, so no "
    "realised assembly loses its inputs",
    "lost demand is bucketed by product x placement cycle (orders in a bucket interchangeable once divisible); a "
    "bucket's window is placement .. placement + TTL, clipped to the played cycles, not ending at the resolved cycle",
    "primal products need capacity only; the closure over inputs follows the sheets through any depth",
    "the objective counts undelivered units (quantity - completed quantity), as the routing tracer does",
    "tolerance 1e-6 x max(1, lost units): a later bound below an earlier one, or F_D above the lost units, by more "
    "is a chain that does not nest; on a nesting chain the classes are taken on the chain made monotone (running "
    "max, capped at the lost units), so they are >= 0 and sum to the lost units",
    "a solver status other than optimal or a chain that does not nest: no classes, the run invalid",
    "solver: HiGHS interior point with its default crossover (scipy linprog method highs-ipm, the lp extra)")
# sizing.md: the machine, the stops and the pulls
STOP_RULE = ("stop = min(1.5 x the estimate from the first segments' measured rate, what is left of the tranche), "
             "counted from worker creation; the timing seed (estimate 0.5 vCPU-h) stops at 1.5 vCPU-h; segments "
             "pulled every few minutes; the worker destroyed at once after the final pull; no local step while a "
             "worker lives apart from the pulls")
MACHINE = {"provider": "Hetzner x86 worker with dedicated vCPU (hworker): ccx33, 8 vCPU, or a larger dedicated x86 "
                       "type if the quota allows it at launch",
           "image": "plain ubuntu-24.04 with a one-off cloud-init as in EXP-0139: Tailscale, uv, Python 3.12, "
                    "torch==2.15.0+cpu, pip install -e .[train,lp], firewall worker-no-public; no shared script, "
                    "snapshot or firewall changed; the auth key not left in a file",
           "architecture": "x86 only: arm64 changes the learned stack's rows (EXP-0139) and the read needs neutrality"}


def code_fingerprints() -> dict[str, str]:
    """sha256 of the sources every registered rule or recorded quantity depends on (an edit to one changes v30's
    document, naming the section). `jobs` carries the TTL read's own job fingerprint (EXP-0139's job path: arm wiring,
    `routing_audit.job_config`, the stages) and the two env builders the observer seam wraps."""
    from ..eval import slack_trace as stc
    from . import m6_imitation as im
    from . import m6_onpolicy as op

    src = ir._sources
    return {
        "jobs": src([job_fingerprint, replay_jobs, timing_jobs, play_slack_job, _observed, slack_cells, bound_cells,
                     capacity_accounting, trace_name, write_trace, bound_keys, op.turn_env, im._episode_env])
                + ":" + tr.code_fingerprints()["jobs"],
        "observer": src([stc.SlackObserver, stc.production_path, stc._sheets, stc.capacity_problems,
                         stc.traced_lost_consumer_units, stc.lost_units_problems, stc.identity_problems,
                         stc.lost_units, stc.degraded]),
        "bounds": src([stc.LostBucket, stc.BoundResult, stc.SlackResult, stc._SlackLp, stc.lost_buckets,
                       stc.played_cycles, stc._offer, stc._program, stc.lp_size, stc.solve_bound,
                       stc.nesting_problems, stc.slack_classes, stc.slack_bounds]),
        "validity": src([input_problems, load_selection, load_reference, _comparable, row_diff, neutrality_problems,
                         identity_row_problems, bound_problems, trace_problems, read_trace, read_problems,
                         arch_problems, host_arch, real_problems, prereg_problems, plan_problems, sizes_problems,
                         run, run_timing, run_size, _finish, recompute, resolve_sample, resolve_job,
                         resolve_problems, tr.load_selection, tr.rows_problems, tr.resume_rows_problems,
                         tr.checkpoint_problems, tr.timing_text, ir.commit_problems, ir.resume_problems,
                         ir.is_failure, ir.refuse]),
        "size_rule": src([BoundPlan, default_plan, floor_plan, apply_cut, SizeConfig, estimate, size_rule]),
        "readings": src([_f, _bounded, world_sums, shares, bootstrap_interval, stack_reading, capacity_shares,
                         axis_shares, paired_differences, build_reading, reading_doc, world_meta, ir.rho_terciles,
                         ir.mean_se]),
    }


def registered_prereg_v30() -> dict[str, Any]:
    """The v30 document from the code."""
    from ..eval import slack_trace as stc

    return {
        "format": PREREG_FORMAT, "change": CHANGE,
        "task": "1.4 (frozen before any data; the timing seed 2.1 and the read 3.1 run under it)",
        "inputs_sha256": {f"EXP-0139 artifacts/run/{SELECTION_FILE}": SELECTION_SHA256,
                          f"EXP-0139 artifacts/run/{LOCK_FILE}": LOCK_SHA256,
                          f"EXP-0139 artifacts/run/{REFERENCE_FILE}": REFERENCE_ROWS_SHA256},
        "checkpoints_sha256": {"turn_models (EXP-0126 artifacts/models.pt)": tr.TURN_MODELS_SHA256,
                               "start_models (EXP-0110 artifacts/start_models.pt)": tr.START_MODELS_SHA256},
        "sample": {"kept": {str(s): n for s, n in KEPT.items()}, "arms": list(ARMS), "deciding": DECIDING, "bar": BAR,
                   "ttl": TTL, "episodes_per_world": EPISODES_PER_WORLD, "replicates": list(REPLICATES),
                   "horizons": {str(s): h for s, h in HORIZONS.items()},
                   "replays": sum(KEPT.values()) * EPISODES_PER_WORLD * len(REPLICATES) * len(ARMS),
                   "jobs": "m6_ttl_read.read_jobs at TTL 2 on the EXP-0139 selection, unchanged (stage m6-ttl-read, "
                           "EXP-0139's draw keys); no seed drawn; 42 producers first, bound jobs first"},
        "neutrality": {"timing_fields": list(TIMING_FIELDS), "own_prefix": SLACK, "hosts": list(X86),
                       "rule": "every replayed row equals its EXP-0139 TTL-2 row on every other field; a difference "
                               "in any row makes the run invalid; a real run on a host that is not x86 refuses"},
        "observer": {"trace_format": stc.TRACE_FORMAT, "work_kinds": list(stc.WORK_KINDS),
                     "kind_of_order": dict(stc.KIND_OF_ORDER),
                     "columns": {"capacity": list(stc.CAPACITY_COLUMNS),
                                 "producer_cycles": list(stc.PRODUCER_CYCLE_COLUMNS),
                                 "stock": list(stc.STOCK_COLUMNS), "completed": list(stc.COMPLETED_COLUMNS),
                                 "lost": list(stc.LOST_COLUMNS), "demand": list(stc.DEMAND_COLUMNS),
                                 "delivered": list(stc.DELIVERED_COLUMNS), "deliveries": list(stc.DELIVERIES_COLUMNS),
                                 "end_stock": list(stc.END_STOCK_COLUMNS)},
                     "identities": [
                         "worked + held + free = cap, free >= 0, for every producer, type and cycle, on both "
                         "production paths, each term against the system's records (eval/slack_trace.py)",
                         "a pending claim holds no capacity: neither worked nor held; capacity of failed or dropped "
                         "work is not worked",
                         "recorded lost units = the routing tracer's lost consumer units of the row",
                         "delivered consumer units = the row's units"],
                     "trace": "per episode gzip (mtime 0) of the canonical JSON under traces/<size>/, its SHA-256 and "
                              "bytes in the row"},
        "bounds": {"order": list(stc.BOUNDS), "offer": dict(stc.OFFER), "extra_inputs": dict(stc.EXTRA_INPUTS),
                   "classes": list(stc.CLASSES), "nest_tol": stc.NEST_TOL, "solver": stc.SOLVER,
                   "details": list(BOUND_DETAILS)},
        "bound_set": {"default": default_plan().to_dict(), "floor": floor_plan().to_dict(), "cuts": list(SIZE_CUTS),
                      "never_cut": "a replay, an arm, a bound of the chain"},
        "reading": {"rule": READING_RULE, "reported": REPORTED, "threshold": THRESHOLD, "lead_margin": LEAD_MARGIN,
                    "coordination": list(COORDINATION_CLASSES), "capacity": list(CAPACITY_CLASSES),
                    "bootstrap": {"draws": BOOTSTRAP_DRAWS, "salt": BOOTSTRAP_SALT, "interval": list(INTERVAL),
                                  "resamples": "worlds, with replacement; the pooled ratio"},
                    "prize_bounds": list(PRIZE_BOUNDS), "not_a_ceiling": NOT_A_CEILING,
                    "d5_note": D5_NOTE},
        "size_rule": {"config": json.loads(json.dumps(asdict(SizeConfig()))), "stop": STOP_RULE,
                      "per_run_limit_vcpu_h": 40.0, "machine": dict(MACHINE)},
        "recompute": {"sample": {str(s): n for s, n in RESOLVE_SAMPLE.items()}, "salt": RESOLVE_SALT,
                      "tolerance": RESOLVE_TOL,
                      "checks": "reading.json rebuilt from the rows; every trace's hash, D3's identities and D5's "
                                "accounting re-checked; neutrality against EXP-0139 re-checked; the sample's four "
                                "bounds re-solved from their traces: values and classes within the tolerance x "
                                "max(1, lost units), every status optimal; MATCH 0, MISMATCH or invalid 2"},
        "validity": ["a real timing, size or run refuses: v30 not matching its pin; the document rebuilt from the code "
                     "differing from v30 (the sections named); an input or checkpoint SHA-256 not v30's; a source "
                     "commit that is not 40-hex; a host that is not x86; a dry-run filter; a sizes.json that is not a "
                     "real one sized under the pinned v30 or that the size rule does not re-derive",
                     "invalid, exit 2, never read from partial rows (design.md D8): a neutrality difference; an "
                     "identity miss; a bound that is not optimal or a chain that does not nest; a failed job; an "
                     "observation or action outside its space; a missing, doubled or foreign row; a digest that "
                     "differs from the reference; a trace whose hash, identities or accounting differ from its row",
                     "segments saved as they finish; a resume needs the same pins (commit, v30, job fingerprint, "
                     "plan, host architecture, sizes)",
                     "no training, no re-tuning, no seed drawn; the roster, registry, champion and gate parameter "
                     "files are not written; domain/ and env/ untouched"],
        "planning_assumptions": list(PLANNING_ASSUMPTIONS),
        "decisions": dict(DECISIONS_V30),
        "formats": {"run": RUN_FORMAT, "timing": TIMING_FORMAT, "sizes": SIZES_FORMAT, "reading": READING_FORMAT},
        "code_fingerprints": code_fingerprints(),
    }


def write_prereg(path: Path) -> str:
    """Write the v30 document from the code to `path`; its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(registered_prereg_v30(), indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return str(_sha(path))


def freeze(exp0139: str | Path, turn_models: str, start_models: str, path: Path | None = None) -> str:
    """`--mode freeze`: write v30 from the code, refused (nothing written) unless EXP-0139's inputs and both
    checkpoints hash to the registered values; returns its SHA-256, to pin in PREREG_V30_SHA256."""
    p = input_problems(exp0139) + tr.checkpoint_problems(turn_models, start_models)
    if p:
        raise ValueError("cannot freeze v30: " + "; ".join(p))
    return write_prereg(PREREG_V30_PATH if path is None else Path(path))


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
    ap.add_argument("--worlds", help="dry run: the first n kept worlds per size, e.g. 12:1 (its keys = sizes played)")
    ap.add_argument("--horizon", type=int, help="dry run: one horizon (off 100 / 200: neutrality vs the unobserved play)")
    ap.add_argument("--episodes", type=int, help="dry run: episodes per world (1 or 2)")
    ap.add_argument("--replicates", help="dry run: e.g. 0")
    ap.add_argument("--segment-rows", type=int, default=0)
    a = ap.parse_args(argv)
    if a.mode != "freeze" and not a.out_dir:
        ap.error(f"--mode {a.mode} needs --out-dir")
    if a.mode in ("timing", "run", "recompute") and not a.exp0139:
        ap.error(f"--mode {a.mode} needs --exp0139")
    worlds = ir._sizes_arg(a.worlds)
    try:
        if a.mode == "freeze":
            if a.dry_run:
                raise ValueError("--mode freeze writes the registered v30; it has no dry run")
            if not a.exp0139:
                ap.error("--mode freeze needs --exp0139 (its inputs are verified by hash)")
            sha = freeze(a.exp0139, a.turn_models, a.start_models)
            print(f"[slack_read] froze {PREREG_V30_PATH.name}: sha256 {sha} (pin it in PREREG_V30_SHA256)")
            return 0
        if a.mode == "recompute":
            return recompute(a.out_dir, exp0139=a.exp0139, workers=a.workers)
        if a.mode == "size":
            return run_size(a.timing, a.billed_vcpu_h, a.out_dir, dry_run=a.dry_run)
        if a.mode == "timing":
            return run_timing(a.out_dir, exp0139=a.exp0139, turn_models=a.turn_models, start_models=a.start_models,
                              workers=a.workers, source_commit=a.source_commit, dry_run=a.dry_run,
                              horizon=a.horizon, sizes=sorted(worlds) if worlds else None)
        return run(a.out_dir, exp0139=a.exp0139, turn_models=a.turn_models, start_models=a.start_models,
                   workers=a.workers, source_commit=a.source_commit, dry_run=a.dry_run, sizes_path=a.sizes,
                   worlds=worlds, horizon=a.horizon, episodes=a.episodes,
                   replicates=[int(x) for x in a.replicates.split(",")] if a.replicates else None,
                   segment_rows=a.segment_rows)
    except ValueError as exc:
        print(f"[slack_read] refused: {exc}", file=sys.stderr)
        return INVALID_EXIT


if __name__ == "__main__":
    sys.exit(main())
