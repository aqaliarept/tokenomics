"""The input-timing read (add-input-timing-split, design.md D1, D3, D4, D6, D7; task 1.2): class B of EXP-0140's
slack read (input timing, F_B - F_A) divided by when the missing input would have had to be made, on EXP-0140's
saved traces. No episode is played and no seed is drawn.

Sample (D1): EXP-0140's `episode_rows.jsonl` (SHA-256 `EXP0140_ROWS_SHA256`) and its `selection.json` (for each
world's size index, regime and rho; EXP-0139's file, `SELECTION_SHA256`), each trace by the SHA-256 in its row. The
bound set is the rows that carry bounds (every episode at 12 producers, replicate 0 at 42: 384 + 96).

Per episode (`timing_job`): the trace verified by hash, the chain of `eval/slack_timing.py` solved
(`slack_timing.timing_bounds`, F_A and F_B compared with EXP-0140's values, nesting and the sum to the recorded
class B: D3), demand persistence from the trace's demand table, the demand by recipe depth from its process sheets,
and the reported-only `EXTRA_BOUNDS`. The driver takes the chain, its sub-classes and their groups from `slack_timing`
(`CHAIN`, `SUB_CLASSES`, `WITHIN_WINDOW`, `REACTIVE`, `ANTICIPATION`), so a change of the chain needs no edit here.
Readings (D4, the director's ruling after task 1.2) pool over the bounded episodes per size and stack and decide on
w = (B1 + B2 + B2x) / B; r = (B1 + B2) / B is reported only. Real modes run on x86 only, as v30. Pinned to
pre-registration v31 (task 1.3).
`eval/slack_trace.py` and `train/m6_slack_read.py` (pinned by v30) are imported, never edited. Settled details:
notes/1.2.md and notes/1.3.md of the change.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import shutil
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..eval import slack_timing as stm
from ..eval import slack_trace as stc
from . import m6_indep_read as ir
from . import m6_slack_read as sr

CHANGE = "add-input-timing-split"
SIZES = sr.SIZES  # (12, 42)
ARMS = sr.ARMS  # (f40_v15, k5_rf5)
DECIDING, BAR = sr.DECIDING, sr.BAR
KEPT = dict(sr.KEPT)  # EXP-0139's kept worlds: 48 / 24
ROWS_IN, SELECTION_FILE = "episode_rows.jsonl", sr.SELECTION_FILE
EXP0140_ROWS_SHA256 = "51765f86e5c8f9d26c318ca12466e7f4c1ab1eb24e96894d226e8dd46f0c20dc"
# the bound set's traces as EXP-0140's rows carry them: sha256 of the compact JSON of the sorted [trace, SHA-256]
# pairs (480; `bound_traces_digest`); every trace is also verified by its own SHA-256 when it is read
BOUND_TRACES = 480
BOUND_TRACES_SHA256 = "faa39ffdaf0b4b2240eb7d78a1b15e218a064c6fa48bd82b2d63a9edb8da985c"
SELECTION_SHA256 = sr.SELECTION_SHA256  # EXP-0140's copy of EXP-0139's selection (a898dd35…)
BOUND_SET = {12: 384, 42: 96}  # D1: EXP-0140's bound set, episodes over both arms
BOUND_REPLICATES = {12: [0, 1], 42: [0]}
TOL = stc.NEST_TOL  # D3: one tolerance, relative to max(1, lost units), for reproduction, nesting and the sum
P = "it_"  # this read's own row fields
RUN_FORMAT, TIMING_FORMAT, SIZES_FORMAT = "m6-input-timing-run-v1", "m6-input-timing-timing-v1", \
    "m6-input-timing-sizes-v1"
READING_FORMAT = "m6-input-timing-reading-v1"
RUN_FILE, ROWS_FILE, LIVE_FILE, READING_FILE = ir.RUN_FILE, ir.ROWS_FILE, ir.LIVE_FILE, ir.READING_FILE
READ_SEGMENT = ir.READ_SEGMENT
INVALID, INVALID_EXIT, SIZE_EXIT = ir.INVALID, ir.INVALID_EXIT, ir.SIZE_EXIT
UNDEFINED, NOT_PLAYED = ir.UNDEFINED, ir.NOT_PLAYED
PREREG_V31_PATH = Path(__file__).resolve().parent / "registry" / "m6_prereg_v31.json"
PREREG_V31_SHA256: str | None = "9ee29eedbb6148861748e66488962dcc0c821a0d8d07ac388775a92ff3063dcc"  # task 1.3, re-frozen after review round 1
PREREG_FORMAT = "m6-prereg-v31"

# D4 (director 2026-11-29 after task 1.2; v31 freezes them)
LINE = 0.5  # w = (B1 + B2 + B2x) / B, the deciding share, against its 95% interval
LEAD_MARGIN = 0.10
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SALT = "m6-input-timing-bootstrap-v1"
INTERVAL = (0.025, 0.975)
WITHIN_WINDOW_READING, MADE_AHEAD_READING, MIXED, NONE = "within_window", "made_ahead", "mixed", "none"
X86 = sr.X86  # real modes run on x86 only, as v30 (EXP-0140's F_A / F_B were solved on x86)
UNKNOWN_DEPTH = "unknown"  # a demanded product without a process sheet in the trace, or on a recipe cycle
PRIZE_BOUNDS = stm.CHAIN[1:-1]  # F_R1, F_R, F_RX, F_L: each bound - F_A over delivered units
# the recompute sample (notes/1.2.md): per size and arm, the first n bound-set episodes in sha256(salt|key) order
RESOLVE_SAMPLE = {12: 4, 42: 1}
RESOLVE_SALT = "m6-input-timing-resolve-v1"

# Reported-only extra bounds (none now): name -> a function of the trace returning a `BoundResult`. Solved per
# episode into `it_extra_<name>` cells and pooled into `per_size[..]["extra"]`; never in a reading, a validity check
# or the size rule's floor. Adding one here is the only edit it needs (its cost enters the timing by measurement).
EXTRA_BOUNDS: dict[str, Callable[[Mapping[str, Any]], stc.BoundResult]] = {}

Key = tuple[str, str, str, str]  # (world, episode, replicate, arm)
JobFn = Callable[[Mapping[str, Any]], dict[str, str]]
SRC_FIELDS = ("world", "episode", "replicate", "arm", "size", "regime", "units", "slack_lost", "slack_F_A",
              "slack_F_B", "slack_class_B", "slack_trace", "slack_trace_sha256")


def key(r: Mapping[str, Any]) -> Key:
    return str(r["world"]), str(r["episode"]), str(r["replicate"]), str(r["arm"])


def _f(x: Any) -> float:
    return float(x) if x not in (None, "") else 0.0


def _sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def host_arch() -> str:
    return platform.machine().lower()


def arch_problems() -> list[str]:
    """Real modes refuse a host that is not x86, as v30: EXP-0140's recorded F_A / F_B were solved on x86."""
    a = host_arch()
    return [] if a in X86 else [f"host architecture {a!r} is not x86 (EXP-0140's bounds were solved on x86)"]


def scipy_version() -> str | None:
    try:
        import scipy
    except ImportError:  # pragma: no cover - the lp extra is installed wherever bounds are solved
        return None
    return str(scipy.__version__)


# --- inputs (D1) ---


def input_problems(exp0140: str | Path) -> list[str]:
    """EXP-0140's rows and selection, each by its registered SHA-256."""
    d = Path(exp0140)
    return [f"{name}: SHA-256 {_sha(d / name)} differs from the registered {want[:12]}…"
            for name, want in ((ROWS_IN, EXP0140_ROWS_SHA256), (SELECTION_FILE, SELECTION_SHA256))
            if _sha(d / name) != want]


def load_source(exp0140: str | Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """(EXP-0140's rows, {world: size, index, regime, rho}); both files verified by hash first."""
    bad = input_problems(exp0140)
    if bad:
        raise ValueError("; ".join(bad))
    d = Path(exp0140)
    rows = [json.loads(x) for x in (d / ROWS_IN).read_text().splitlines() if x.strip()]
    return rows, sr.world_meta(json.loads((d / SELECTION_FILE).read_text()))


def bound_rows(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The bound set: EXP-0140's rows that carry bounds (D1)."""
    return [r for r in rows if not ir.is_failure(r) and r.get("slack_bounds") == "true"]


def bound_traces_digest(rows: Sequence[Mapping[str, Any]]) -> tuple[int, str]:
    """(count, sha256 of the compact JSON of the sorted [slack_trace, slack_trace_sha256] pairs) of the bound set."""
    pairs = sorted([str(r["slack_trace"]), str(r["slack_trace_sha256"])] for r in bound_rows(rows))
    return len(pairs), hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()


def source_problems(rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Mapping[str, Any]],
                    real: bool) -> list[str]:
    """The bound set as EXP-0140 recorded it: every bound row with optimal F_A and F_B, no recorded bound problem and
    a class B; a real run also needs the registered counts and replicates (D1)."""
    b = bound_rows(rows)
    p: list[str] = []
    bad = [key(r) for r in b if r.get("slack_F_A_status") != stc.OPTIMAL or r.get("slack_F_B_status") != stc.OPTIMAL
           or json.loads(r.get("slack_bound_problems") or "[1]") or r.get("slack_class_B") in (None, "")]
    if bad:
        p.append(f"{len(bad)} EXP-0140 bound rows lack optimal F_A / F_B or a class B, e.g. {bad[:3]}")
    foreign = sorted({str(r["world"]) for r in b if str(r["world"]) not in meta})
    if foreign:
        p.append(f"EXP-0140 bound rows of worlds outside the selection: {foreign[:3]}")
    dup = len(b) - len({key(r) for r in b})
    if dup:
        p.append(f"{dup} doubled EXP-0140 bound rows")
    if real and not p:
        count = {s: sum(int(meta[str(r["world"])]["size"]) == s for r in b) for s in SIZES}
        reps = {s: sorted({int(r["replicate"]) for r in b if int(meta[str(r["world"])]["size"]) == s}) for s in SIZES}
        if count != BOUND_SET or reps != BOUND_REPLICATES:
            p.append(f"the EXP-0140 bound set is {count} with replicates {reps}, not the registered {BOUND_SET} "
                     f"with {BOUND_REPLICATES}")
        elif bound_traces_digest(rows) != (BOUND_TRACES, BOUND_TRACES_SHA256):
            p.append("the bound set's trace hashes differ from the registered digest")
    return p


# --- the plan (which bound-set episodes are read; sizing.md's cut) ---


def default_plan() -> dict[str, int]:
    return {str(s): KEPT[s] for s in SIZES}


SIZE_CUTS = ("worlds@42:first16",)  # sizing.md: the 42-producer set to the first 16 worlds of the selection
FLOOR = {"12": KEPT[12], "42": 16}  # sizing.md: every world at 12 and 16 at 42


def apply_cut(plan: Mapping[str, int], name: str) -> dict[str, int]:
    if name == SIZE_CUTS[0]:
        return {**plan, "42": min(int(plan["42"]), 16)}
    raise ValueError(name)


def plan_problems(plan: Mapping[str, int]) -> list[str]:
    ok = [default_plan(), apply_cut(default_plan(), SIZE_CUTS[0])]
    return [] if dict(plan) in ok else [f"the plan {dict(plan)} is not one the size rule gives"]


def jobs_for(rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Mapping[str, Any]], exp0140: str | Path,
             plan: Mapping[str, int], *, worlds: Mapping[int, int] | None = None, episodes: int | None = None,
             replicates: Sequence[int] | None = None, arms: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """One job per bound-set episode in the plan (the first plan[size] kept worlds of the selection), longest first by
    EXP-0140's recorded F_A + F_B seconds. Dry-run filters: `worlds` (per size, the first n kept; its keys = sizes
    read), `episodes` (the first n of each world, in EXP-0140's row order), `replicates`, `arms`."""
    limit = {int(s): int(n) for s, n in plan.items()}
    if worlds is not None:
        limit = {int(s): min(limit.get(int(s), 0), int(n)) for s, n in worlds.items()}
    first: dict[str, list[str]] = {}
    for r in bound_rows(rows):
        first.setdefault(str(r["world"]), [])
        if str(r["episode"]) not in first[str(r["world"])]:
            first[str(r["world"])].append(str(r["episode"]))
    out = []
    for r in bound_rows(rows):
        m = meta[str(r["world"])]
        if m["index"] >= limit.get(int(m["size"]), 0):
            continue
        if episodes is not None and str(r["episode"]) not in first[str(r["world"])][:episodes]:
            continue
        if replicates is not None and int(r["replicate"]) not in replicates:
            continue
        if arms is not None and str(r["arm"]) not in arms:
            continue
        out.append({"root": str(Path(exp0140).resolve()), "src": {k: r.get(k) for k in SRC_FIELDS},
                    "size": int(m["size"]), "index": int(m["index"]), "recorded_seconds": recorded_seconds(r),
                    "tol": TOL})
    return sorted(out, key=lambda j: (-j["recorded_seconds"], key(j["src"])))


def sizes_read(jobs: Sequence[Mapping[str, Any]], dry_run: bool) -> tuple[int, ...]:
    """The sizes a reading covers: both in a real run; in a dry run the sizes its jobs hold (the rest `not_played`)."""
    return SIZES if not dry_run else tuple(sorted({int(j["size"]) for j in jobs}))


def recorded_seconds(r: Mapping[str, Any]) -> float:
    """EXP-0140's measured F_A + F_B solve seconds of the episode (its `slack_lp`; the size rule's scale)."""
    lp = json.loads(r.get("slack_lp") or "{}")
    return float(sum(lp[n][3] for n in (stc.F_A, stc.F_B) if n in lp))


# --- one episode ---


def demand_persistence(trace: Mapping[str, Any]) -> dict[str, float]:
    """D4 (reported): over consecutive played cycles t-1, t (t from the second) and every product, the consumer units
    of t that t-1's units of the same product already covered: covered = sum min(d[t-1], d[t]), demand = sum d[t]
    (the trace's demand table: consumer units placed per placement cycle and product)."""
    di = {k: i for i, k in enumerate(stc.DEMAND_COLUMNS)}
    d: dict[tuple[int, int], int] = {}
    for row in trace["demand"]:
        k = (int(row[di["placement_cycle"]]), int(row[di["product"]]))
        d[k] = d.get(k, 0) + int(row[di["units"]])
    cycles = stc.played_cycles(trace)
    products = {x for _, x in d}
    covered = demand = 0
    for prev, t in zip(cycles, cycles[1:]):
        for x in products:
            now = d.get((t, x), 0)
            covered += min(d.get((prev, x), 0), now)
            demand += now
    return {"covered": float(covered), "demand": float(demand)}


def recipe_depths(trace: Mapping[str, Any]) -> dict[int, int | None]:
    """D4 (reported): each product's recipe depth from the trace's process sheets (every producer's sheets; the
    sheets are exogenous): 1 for a primal product (no inputs), else 1 + the deepest input. None for a product on a
    recipe cycle. Several sheets of one product: the deepest."""
    inputs: dict[int, set[int]] = {}
    for v in trace["producers"].values():
        for x, _need, ins in v["sheets"]:
            inputs.setdefault(int(x), set()).update(int(i) for i, _ in ins)
    depth: dict[int, int | None] = {}

    def visit(x: int, path: frozenset[int]) -> int | None:
        if x in depth:
            return depth[x]
        if x in path or x not in inputs:
            return None
        sub = [visit(i, path | {x}) for i in sorted(inputs[x])]
        d = None if any(s is None for s in sub) else 1 + max((s for s in sub if s is not None), default=0)
        depth[x] = d
        return d

    for x in sorted(inputs):
        visit(x, frozenset())
    return depth


def demand_by_depth(trace: Mapping[str, Any]) -> dict[str, float]:
    """D4 (reported): the episode's consumer demand units (every row of the trace's demand table) per recipe depth of
    the demanded product; `unknown` for a product without a sheet or on a recipe cycle."""
    di = {k: i for i, k in enumerate(stc.DEMAND_COLUMNS)}
    depth = recipe_depths(trace)
    out: dict[str, float] = {}
    for row in trace["demand"]:
        d = depth.get(int(row[di["product"]]))
        k = UNKNOWN_DEPTH if d is None else str(d)
        out[k] = out.get(k, 0.0) + float(row[di["units"]])
    return dict(sorted(out.items()))


def chain_cells(res: stm.TimingResult) -> dict[str, str]:
    """An episode's chain fields: every bound's value and status, the sub-classes, class B, program sizes and solve
    seconds (generic over `slack_timing.CHAIN` / `SUB_CLASSES`)."""
    out = {f"{P}{n}": ("" if b.value is None else repr(float(b.value))) for n, b in res.bounds.items()}
    out.update({f"{P}{n}_status": b.status for n, b in res.bounds.items()})
    for c in stm.SUB_CLASSES:
        out[f"{P}sub_{c}"] = "" if res.sub_classes is None else repr(float(res.sub_classes[c]))
    out[f"{P}class_B"] = "" if res.class_b is None else repr(float(res.class_b))
    out[f"{P}lp"] = json.dumps({n: [b.variables, b.rows, b.nonzeros, round(b.seconds, 4)]
                                for n, b in res.bounds.items()}, sort_keys=True)
    out[f"{P}bounds_seconds"] = repr(sum(b.seconds for b in res.bounds.values()))
    out[f"{P}limit_excess"] = str(len(res.limit_excess))
    out[f"{P}limit_excess_examples"] = json.dumps(res.limit_excess[:3])
    return out


def extra_cells(trace: Mapping[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for name, fn in sorted(EXTRA_BOUNDS.items()):
        b = fn(trace)
        out[f"{P}extra_{name}"] = "" if b.value is None else repr(float(b.value))
        out[f"{P}extra_{name}_status"] = b.status
    return out


def recorded_of(src: Mapping[str, Any]) -> dict[str, float]:
    return {stc.F_A: _f(src["slack_F_A"]), stc.F_B: _f(src["slack_F_B"]), "B": _f(src["slack_class_B"])}


def timing_job(job: Mapping[str, Any]) -> dict[str, str]:
    """One episode: its trace verified by the SHA-256 in its EXP-0140 row (a mismatch refuses the trace), the chain
    solved with D3's checks against the recorded F_A, F_B and class B, the lost units against the row's, demand
    persistence and the extra bounds. Any D3 miss or error lands in `it_problems` (the run is then invalid)."""
    src = job["src"]
    base = {k: str(src[k]) for k in ("world", "episode", "replicate", "arm", "size", "regime")}
    base.update({"units": str(src["units"]), "lost": str(src["slack_lost"]),
                 **{f"{P}recorded_{k}": repr(v) for k, v in recorded_of(src).items()},
                 f"{P}trace": str(src["slack_trace"]), f"{P}trace_sha256": str(src["slack_trace_sha256"])})
    t0 = time.perf_counter()
    trace, bad = sr.read_trace(Path(job["root"]), src)
    if bad:
        return {**base, f"{P}problems": json.dumps([bad]), f"{P}seconds": repr(time.perf_counter() - t0)}
    assert trace is not None
    try:
        res = stm.timing_bounds(trace, recorded=recorded_of(src), tol=float(job.get("tol", TOL)))
        problems = list(res.problems)
        if res.lost != int(_f(src["slack_lost"])):
            problems.append(f"lost units {res.lost} != the row's {src['slack_lost']}")
        cells = {**chain_cells(res), **{f"{P}persistence_{k}": repr(v) for k, v in
                                        demand_persistence(trace).items()},
                 f"{P}demand_by_depth": json.dumps(demand_by_depth(trace), sort_keys=True), **extra_cells(trace)}
    except Exception as exc:  # noqa: BLE001 - the episode's problem; the run is then invalid
        problems, cells = [f"error: {type(exc).__name__}: {exc}"], {}
    return {**base, **cells, f"{P}problems": json.dumps(problems), f"{P}seconds": repr(time.perf_counter() - t0)}


# --- validity (D3) ---


def row_problems(rows: Sequence[Mapping[str, Any]], jobs: Sequence[Mapping[str, Any]],
                 src: Mapping[Key, Mapping[str, Any]]) -> list[str]:
    """D3 on the whole run: a missing, doubled or foreign row; any episode's recorded problem (trace hash, F_A / F_B not
    reproduced, a bound not optimal, a chain that does not nest, sub-classes off the recorded class B, an error); and,
    re-checked from the row's own values, the recorded inputs equal to EXP-0140's, every status optimal, the chain
    nesting and the sub-classes summing to the recorded class B."""
    want = {key(j["src"]) for j in jobs}
    have = [key(r) for r in rows]
    p: list[str] = []
    if want - set(have):
        p.append(f"{len(want - set(have))} episodes have no row, e.g. {sorted(want - set(have))[:3]}")
    if set(have) - want:
        p.append(f"{len(set(have) - want)} rows outside the plan, e.g. {sorted(set(have) - want)[:3]}")
    if len(have) != len(set(have)):
        p.append(f"{len(have) - len(set(have))} doubled rows")
    bad: dict[Key, list[str]] = {}
    for r in rows:
        k = key(r)
        miss = list(json.loads(r.get(f"{P}problems") or '["no it_problems field"]'))
        s = src.get(k)
        if s is not None and any(_f(r.get(f"{P}recorded_{n}")) != v for n, v in recorded_of(s).items()):
            miss.append("recorded F_A / F_B / class B differ from EXP-0140's row")
        if s is not None and r.get(f"{P}trace_sha256") != s.get("slack_trace_sha256"):
            miss.append("trace hash differs from EXP-0140's row")
        if not miss:
            miss += value_problems(r)
        if miss:
            bad[k] = miss
    if bad:
        k = sorted(bad)[0]
        p.append(f"{len(bad)} episodes fail D3, e.g. {k}: {bad[k][:2]}")
    return p


def value_problems(r: Mapping[str, Any]) -> list[str]:
    """D3 from a row's recorded values (no solve): every bound optimal, the chain nesting, F_A / F_B equal to the
    recorded values, the sub-classes non-negative and summing to the recorded class B."""
    lost = _f(r["lost"])
    eps = TOL * max(1.0, lost)
    if any(r.get(f"{P}{n}_status") != stc.OPTIMAL for n in stm.CHAIN):
        return ["a bound is not optimal"]
    vals = {n: _f(r.get(f"{P}{n}")) for n in stm.CHAIN}
    p = stm.chain_problems(vals, lost, TOL)
    for n in (stc.F_A, stc.F_B):
        if abs(vals[n] - _f(r.get(f"{P}recorded_{n}"))) > eps:
            p.append(f"{n} not reproduced")
    subs = [r.get(f"{P}sub_{c}") for c in stm.SUB_CLASSES]
    if any(x in (None, "") for x in subs):
        return p + ["no sub-classes"]
    if min(_f(x) for x in subs) < -eps or abs(sum(_f(x) for x in subs) - _f(r.get(f"{P}recorded_B"))) > eps:
        p.append("sub-classes off the recorded class B")
    return p


def trace_recheck_problems(root: Path, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Recompute: every row's trace present with the row's SHA-256, and its demand persistence and demand by recipe
    depth re-derived equal."""
    p = []
    for r in rows:
        trace, bad = sr.read_trace(root, {"slack_trace": r.get(f"{P}trace"),
                                          "slack_trace_sha256": r.get(f"{P}trace_sha256"),
                                          "world": r["world"], "episode": r["episode"], "replicate": r["replicate"],
                                          "arm": r["arm"]})
        if bad:
            p.append(bad)
            continue
        assert trace is not None
        dp = demand_persistence(trace)
        if any(_f(r.get(f"{P}persistence_{k}")) != v for k, v in dp.items()):
            p.append(f"trace {r[f'{P}trace']}: demand persistence differs from its row")
        if json.loads(r.get(f"{P}demand_by_depth") or "null") != demand_by_depth(trace):
            p.append(f"trace {r[f'{P}trace']}: demand by recipe depth differs from its row")
    return [f"{len(p)} trace problems, e.g. {p[:3]}"] if p else []


# --- readings (D4) ---

READING_RULE = (
    "design.md D4, per size and stack, pooled over the bounded episodes read: a sub-class's share = its units / all "
    f"class B units; the deciding share w = ({' + '.join(stm.WITHIN_WINDOW)}) / B (the missing inputs could all have "
    f"been made after the order appeared), with a 95% percentile interval from a bootstrap over worlds "
    f"({BOOTSTRAP_DRAWS} draws with replacement, the pooled ratio, seeded by sha256(salt|size|stack)); "
    f"{WITHIN_WINDOW_READING} if the interval's lower end is above {LINE}, {MADE_AHEAD_READING} if its upper end is "
    f"below {LINE}, else {MIXED}; fewer than 2 worlds or no class B unit -> undefined; leading sub-class = the largest "
    f"of {', '.join(stm.SUB_CLASSES)} if it leads the runner-up by >= {LEAD_MARGIN}, else {NONE}; prizes = "
    f"({', '.join(PRIZE_BOUNDS)}) - F_A, pooled, over the delivered consumer units (the rows' units) of the same "
    "episodes, on the chain made monotone (cumulative sub-classes).")
REPORTED = (f"Reported, never deciding: r = ({' + '.join(stm.REACTIVE)}) / B, the share reactive under today's "
            "observations, with the structural fact; per size the consumer demand units by recipe depth of the "
            "demanded product (the traces' process sheets); equal-weight shares (each world's share, averaged), the "
            "per-world table, shares by regime and rho tercile, the paired difference f40_v15 - bar per sub-class, "
            "demand persistence per world and its correlation with the world's made-ahead share "
            f"({' + '.join(stm.ANTICIPATION)}) / B, recorded stock over its limit, any extra bound.")
STRUCTURAL_FACT = (
    "Found before the freeze (task 1.2's early check, then on every world's recipes from the saved traces): in all 72 "
    "worlds every consumer product is a three-step chain (raw, intermediate, final; every unit of consumer demand at "
    "recipe depth 3: 302,097 units at 12 producers and 1,282,529 at 42 in the director's count, one episode per "
    "world, the first at replicate 0, of the bar; the table below counts every episode read). With TTL 2 and inputs "
    "usable one cycle after they are made, a final unit without stock needs the raw input made in the order's first "
    "cycle, the intermediate in its second and the assembly in its third, and only the assembler sees the demand in "
    "the first cycle. So r is near zero by the recipes and the TTL, whatever the policy: it is reported and cannot be "
    "the deciding line (design.md D4).")
SUB_CLASS_NEEDS = {
    "B1": ("bought after routing (F_R1 - F_A): a direct input of the lost product made in the order's second cycle, "
           "once the order was routed to the assembler. From its decision in that cycle the assembler sees the order "
           "as its reservations and the inputs they wait for (ProductRow.active_reservation_qty, "
           "InputRow.blocked_reservation_qty): today's reservation-driven buying."),
    "B2": ("bought when the order appeared (F_R - F_R1): a direct input made in the order's first cycle (or second), "
           "decided by the assembler from the open consumer demand it sees at its decision in the first cycle "
           "(ProductRow.open_demand_qty), before the order is routed."),
    "B2x": ("with demand visible upstream (F_RX - F_R): as B2, plus a deeper input (an input of an input) made in the "
            "order's first cycle by a producer that today does not see that demand: open demand shows only for the "
            "products a producer declares and, as pressure, for their direct inputs."),
    "B3": ("made ahead within the stock limit (F_L - F_RX): an input made before the order existed and held as stock "
           "within the recorded inventory limit: a buffer or a forecast of demand."),
    "B4": ("made ahead beyond the stock limit (F_B - F_L): the same, but the stock would not have fit the recorded "
           "inventory limit: more room for stock as well.")}
RELAXATIONS = (
    "What the bounds relax: each looks back over the whole episode with hindsight; orders are divisible; extra inputs "
    "need no funding (the traces do not record the fund); any declaring producer may assemble and any declaring "
    "producer may make the input, whoever the order or the purchase was really routed to; only free capacity is "
    "offered and the realised production is held fixed, so nothing that ran loses its capacity or inputs. So every "
    "sub-class is an upper bound on what a decision of that kind could have recovered, never units a policy has "
    "recovered or will recover. Two choices make the reactive side (B1 + B2) smaller than it could be: deeper inputs "
    "are excluded from it (they are B2x), and an extra input may not refill leftover stock that a later realised "
    "assembly needed, so 'use the stock now and buy its replacement' counts as made ahead (B3): the reactive side is "
    "undercounted. The inventory-limit row compares the stock after the cycle's deliveries plus the extra inputs "
    "held with the limit recorded in that cycle; that is looser than the domain's decision-time rule, which also "
    "counts inbound orders the trace does not hold.")


def world_sums(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """{world: sub-classes, B, lost, units, the chain, persistence, extras, episodes}, summed over its read episodes."""
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        w = out.setdefault(str(r["world"]), {})
        add = {**{c: _f(r[f"{P}sub_{c}"]) for c in stm.SUB_CLASSES}, "B": _f(r[f"{P}class_B"]), "lost": _f(r["lost"]),
               "units": _f(r["units"]), "episodes": 1.0,
               "persistence_covered": _f(r.get(f"{P}persistence_covered")),
               "persistence_demand": _f(r.get(f"{P}persistence_demand")),
               **{f"extra_{n}": _f(r.get(f"{P}extra_{n}")) for n in EXTRA_BOUNDS}}
        for k, v in add.items():
            w[k] = w.get(k, 0.0) + v
    return out


def shares(sums: Sequence[Mapping[str, float]]) -> dict[str, float] | None:
    b = sum(s["B"] for s in sums)
    return None if b <= 0 else {c: sum(s[c] for s in sums) / b for c in stm.SUB_CLASSES}


def within_window_share(s: Mapping[str, float]) -> float:
    """w, the deciding share (D4)."""
    return sum(s[c] for c in stm.WITHIN_WINDOW)


def reactive_share(s: Mapping[str, float]) -> float:
    """r, reported only (D4)."""
    return sum(s[c] for c in stm.REACTIVE)


def bootstrap_interval(ws: Mapping[str, Mapping[str, float]], seed_key: str) -> tuple[float, float] | None:
    """95% percentile interval of the pooled w, resampling worlds with replacement (a draw with no class B unit counts
    w = 0, as v30's bootstrap counts a draw with no lost unit)."""
    names = sorted(ws)
    if len(names) < 2:
        return None
    rng = random.Random(int(hashlib.sha256(f"{BOOTSTRAP_SALT}|{seed_key}".encode()).hexdigest()[:16], 16))
    num = [sum(ws[w][c] for c in stm.WITHIN_WINDOW) for w in names]
    den = [ws[w]["B"] for w in names]
    n, vals = len(names), []
    for _ in range(BOOTSTRAP_DRAWS):
        idx = [rng.randrange(n) for _ in range(n)]
        d = sum(den[i] for i in idx)
        vals.append(sum(num[i] for i in idx) / d if d > 0 else 0.0)
    vals.sort()
    return (vals[int(math.floor(INTERVAL[0] * BOOTSTRAP_DRAWS))],
            vals[int(math.ceil(INTERVAL[1] * BOOTSTRAP_DRAWS)) - 1])


def stack_reading(ws: Mapping[str, Mapping[str, float]], seed_key: str) -> dict[str, Any]:
    """D4 items 1-3 on one size and stack from its per-world sub-class sums (nothing else enters; r is not here)."""
    sh = shares(list(ws.values()))
    base: dict[str, Any] = {"worlds": len(ws), "episodes": int(sum(w["episodes"] for w in ws.values())),
                            "class_b_units": sum(w["B"] for w in ws.values()),
                            "lost_units": sum(w["lost"] for w in ws.values()),
                            "delivered_units": sum(w["units"] for w in ws.values()),
                            "sub_class_units": {c: sum(w[c] for w in ws.values()) for c in stm.SUB_CLASSES}}
    if sh is None or len(ws) < 2:
        return {**base, "reading": UNDEFINED, "leading": None, "shares": sh, "w": None if sh is None else
                within_window_share(sh), "interval": None,
                "note": "no class B unit" if sh is None else "fewer than 2 worlds"}
    w = within_window_share(sh)
    iv = bootstrap_interval(ws, seed_key)
    assert iv is not None
    reading = WITHIN_WINDOW_READING if iv[0] > LINE else MADE_AHEAD_READING if iv[1] < LINE else MIXED
    order = sorted(stm.SUB_CLASSES, key=lambda c: (-sh[c], c))
    leading = order[0] if sh[order[0]] - sh[order[1]] >= LEAD_MARGIN - 1e-12 else NONE
    cum, prize_units = 0.0, {}
    for n, c in zip(PRIZE_BOUNDS, stm.SUB_CLASSES):
        cum += base["sub_class_units"][c]
        prize_units[n] = cum
    d = base["delivered_units"]
    return {**base, "reading": reading, "leading": leading, "shares": sh, "w": w, "interval": list(iv),
            "prize": {n: (v / d if d > 0 else None) for n, v in prize_units.items()}, "prize_units": prize_units}


def reactive_table(ws: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    """r = (B1 + B2) / B pooled, and per world (reported only; next to the structural fact)."""
    sh = shares(list(ws.values()))
    return {"r": None if sh is None else reactive_share(sh),
            "per_world": {w: (None if (x := shares([v])) is None else reactive_share(x))
                          for w, v in sorted(ws.items())}}


def depth_table(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Consumer demand units by recipe depth over the rows' episodes (reported only), with each depth's share."""
    units: dict[str, float] = {}
    for r in rows:
        for d, u in json.loads(r.get(f"{P}demand_by_depth") or "{}").items():
            units[d] = units.get(d, 0.0) + float(u)
    tot = sum(units.values())
    return {"units": dict(sorted(units.items())), "total": tot,
            "share": {d: (u / tot if tot > 0 else None) for d, u in sorted(units.items())}, "episodes": len(rows)}


def equal_weight_shares(ws: Mapping[str, Mapping[str, float]]) -> dict[str, float] | None:
    per = [shares([w]) for w in ws.values()]
    per = [s for s in per if s is not None]
    return None if not per else {c: sum(s[c] for s in per) / len(per) for c in stm.SUB_CLASSES}


def persistence_table(ws: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    """Per world the demand persistence and the anticipation share; their Pearson correlation over worlds."""
    per = {}
    for w, v in sorted(ws.items()):
        p = v["persistence_covered"] / v["persistence_demand"] if v["persistence_demand"] > 0 else None
        a = sum(v[c] for c in stm.ANTICIPATION) / v["B"] if v["B"] > 0 else None
        per[w] = {"persistence": p, "anticipation_share": a}
    pairs = [(x["persistence"], x["anticipation_share"]) for x in per.values()
             if x["persistence"] is not None and x["anticipation_share"] is not None]
    return {"per_world": per, "correlation": pearson(pairs), "worlds": len(pairs),
            "pooled_persistence": (sum(v["persistence_covered"] for v in ws.values())
                                   / sum(v["persistence_demand"] for v in ws.values())
                                   if sum(v["persistence_demand"] for v in ws.values()) > 0 else None)}


def pearson(pairs: Sequence[tuple[float, float]]) -> float | None:
    if len(pairs) < 3:
        return None
    n = len(pairs)
    mx, my = sum(x for x, _ in pairs) / n, sum(y for _, y in pairs) / n
    sxx = sum((x - mx) ** 2 for x, _ in pairs)
    syy = sum((y - my) ** 2 for _, y in pairs)
    if sxx <= 0 or syy <= 0:
        return None
    return sum((x - mx) * (y - my) for x, y in pairs) / math.sqrt(sxx * syy)


def axis_shares(ws: Mapping[str, Mapping[str, float]], meta: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    terc, _ = ir.rho_terciles({w: float(meta[w]["rho"]) for w in ws}) if ws else ({}, [])
    cells: dict[str, dict[str, list[str]]] = {"regime": {}, "rho_tercile": {}}
    for w in sorted(ws):
        cells["regime"].setdefault(str(meta[w]["regime"]), []).append(w)
        cells["rho_tercile"].setdefault(terc[w], []).append(w)
    return {ax: {c: {"worlds": len(v), "shares": shares([ws[w] for w in v])} for c, v in sorted(cs.items())}
            for ax, cs in cells.items()}


def paired_differences(a: Mapping[str, Mapping[str, float]], b: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    """Per sub-class, B and lost units: f40_v15 - bar, per world the mean per episode; mean and SE over the worlds both
    stacks have."""
    common = sorted(set(a) & set(b))
    out: dict[str, Any] = {"worlds": len(common)}
    for k in (*stm.SUB_CLASSES, "B", "lost", "units"):
        m, se = ir.mean_se([a[w][k] / a[w]["episodes"] - b[w][k] / b[w]["episodes"] for w in common])
        out[k] = {"mean": m, "se": se}
    return out


def build_reading(rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Mapping[str, Any]],
                  sizes: Sequence[int] = SIZES) -> dict[str, Any]:
    """`readings` (deciding: per size and stack the reading, the leading sub-class, w and its interval, the prizes)
    and `per_size` (every number, the reported tables included: r with the structural fact, the recipe depth). The
    readings come from `stack_reading` on the sub-class sums only."""
    size_of = {w: int(m["size"]) for w, m in meta.items()}
    readings: dict[str, Any] = {}
    per: dict[str, Any] = {}
    for s in SIZES:
        if s not in sizes:
            readings[str(s)] = {a: {"reading": NOT_PLAYED} for a in ARMS}
            continue
        sums = {a: world_sums([r for r in rows if r.get("arm") == a and size_of.get(str(r["world"])) == s])
                for a in ARMS}
        st = {a: stack_reading(sums[a], f"{s}|{a}") for a in ARMS}
        readings[str(s)] = {a: {k: st[a].get(k) for k in ("reading", "leading", "w", "interval", "prize")}
                            for a in ARMS}
        read = [r for r in rows if size_of.get(str(r["world"])) == s]
        per[str(s)] = {
            "stacks": st,
            "reactive_under_today": {"fact": STRUCTURAL_FACT, **{a: reactive_table(sums[a]) for a in ARMS}},
            "recipe_depth": {a: depth_table([r for r in read if r.get("arm") == a]) for a in ARMS},
            "episodes_read": {"episodes": len(read), "worlds": len({r["world"] for r in read}),
                              "replicates": sorted({int(r["replicate"]) for r in read})},
            "equal_weight_shares": {a: equal_weight_shares(sums[a]) for a in ARMS},
            "per_world": {a: {w: {"shares": shares([v]), "B": v["B"], "lost": v["lost"], "units": v["units"]}
                              for w, v in sorted(sums[a].items())} for a in ARMS},
            "by_axis": {a: axis_shares(sums[a], meta) for a in ARMS},
            "paired_differences": paired_differences(sums[DECIDING], sums[BAR]),
            "demand_persistence": {a: persistence_table(sums[a]) for a in ARMS},
            "limit_excess_producer_cycles": {a: sum(int(_f(r.get(f"{P}limit_excess"))) for r in read
                                                    if r.get("arm") == a) for a in ARMS},
            "extra": {a: {n: {"units": sum(w[f"extra_{n}"] for w in sums[a].values())} for n in EXTRA_BOUNDS}
                      for a in ARMS}}
    return {"readings": readings, "per_size": per}


def reading_doc(pins: Mapping[str, Any], problems: Sequence[str], rows: Sequence[Mapping[str, Any]],
                meta: Mapping[str, Mapping[str, Any]] | None, sizes: Sequence[int]) -> dict[str, Any]:
    doc: dict[str, Any] = {"format": READING_FORMAT, "dry_run": bool(pins.get("dry_run")),
                           "note": "dry run: not a reading" if pins.get("dry_run") else None, "plan": pins.get("plan"),
                           "chain": list(stm.CHAIN), "sub_classes": list(stm.SUB_CLASSES),
                           "within_window": list(stm.WITHIN_WINDOW), "reactive": list(stm.REACTIVE),
                           "rule": READING_RULE, "reported": REPORTED, "structural_fact": STRUCTURAL_FACT,
                           "sub_class_needs": dict(SUB_CLASS_NEEDS), "relaxations": RELAXATIONS,
                           "rows": len(rows), "invalid": list(problems)}
    if problems or meta is None:
        return {**doc, "reading": INVALID}
    return {**doc, "reading": "valid", **build_reading(rows, meta, sizes)}


# --- RESULT.md skeleton ---

D5_BRANCHES = (
    ("within_window, B2x leading",
     "the inputs could have been made after the order appeared, but only if the whole chain started in the order's "
     "first cycle, and the upstream producers cannot see the demand then. Two candidates follow, and neither is a "
     "claim: (1) an observation change that passes open demand up the recipe (the demand each product inherits from "
     "the final products it goes into): an observation design decision with an ADR, the user's call, and the stacks "
     "would have to be rebuilt on it; (2) a read of why the chain does not run when the calendar allows it. Caution: "
     "at TTL 3 the same chain fits today's observations, and the unrebuilt stacks gained only about 2% (EXP-0139), so "
     "visibility alone may not convert into units."),
    ("within_window, B1 or B2 leading",
     "a reactive purchase on today's observations would have been enough. The lever is the learned input-buying head; "
     "F_R - F_A is its ceiling."),
    ("made_ahead, B3 leading",
     "stock ahead of demand. Demand persistence says how much a policy without hindsight could know. The next proposal "
     "is the planner with dual prices (/srv/research/tokenomics/docs/research/exo-mdp-literature-note.md)."),
    ("B4 leading", "the inventory limit binds; the expansion gate for stock is the lever."),
    ("mixed", "the shares and prizes are reported, and the larger prize is named as the first candidate."))
CAVEATS = (
    "No refill: using leftover stock now and buying its replacement counts as made ahead (B3), so the reactive and "
    "within-window side is undercounted.",
    "The inventory-limit row compares the stock after the cycle's deliveries plus the extra inputs held with the "
    "recorded limit; that is looser than the domain's decision-time rule, which also counts inbound orders the trace "
    "does not hold.",
    "Every prize is a hindsight upper bound. A reading says which kind of decision the loss sits behind, not that a "
    "policy will recover it.")


def d5_branch(reading: str | None, leading: str | None) -> str | None:
    """The design.md D5 branch a cell's reading and leading sub-class fall into (skeleton only; never in
    reading.json); None when D5 names no branch for the pair (task 2.1 then says so)."""
    if leading == "B4":
        return "B4 leading"
    if reading == MIXED:
        return "mixed"
    if reading == WITHIN_WINDOW_READING and leading == "B2x":
        return "within_window, B2x leading"
    if reading == WITHIN_WINDOW_READING and leading in ("B1", "B2"):
        return "within_window, B1 or B2 leading"
    if reading == MADE_AHEAD_READING and leading == "B3":
        return "made_ahead, B3 leading"
    return None


RESULT_MARKER = ("<!-- m6_input_timing skeleton: the driver rewrites this file while this line is here; delete the "
                 "line once you edit it -->")
_fmt = ir._fmt


def result_skeleton(reading: Mapping[str, Any]) -> str:
    L = [RESULT_MARKER, "# EXP-NNNN: when the missing inputs would have had to be made (add-input-timing-split)", ""]
    if reading.get("dry_run"):
        L += ["**Dry run: not a reading.**", ""]
    L += ["## Question", "", "EXP-0140 found that about half of all lost consumer units are class B (input timing): "
          "the assembler lacked inputs that idle capacity upstream could have made earlier. Which part of class B "
          "could a purchase made after the order appeared have recovered, which part needed a deeper input made by a "
          "producer that cannot see the demand, and which part needed stock made before the order existed, within or "
          "beyond the inventory limit (design.md D2, D4)?", "",
          "## Result (plain English)", "", "TODO (task 2.1).", "",
          "## What each sub-class would have needed", ""]
    L += [f"- **{c}**, {SUB_CLASS_NEEDS[c]}" for c in stm.SUB_CLASSES]
    L += ["", f"{', '.join(stm.WITHIN_WINDOW)} are inside the order's window: the missing inputs could all have been "
          f"made after the order appeared (the deciding share w). Of these, {' and '.join(stm.REACTIVE)} are reactive "
          f"under today's observations: the order exists and the buyer can see it when the purchase is decided (r, "
          f"reported only). {' and '.join(stm.ANTICIPATION)} needed stock made before the order existed.", "",
          "## What the bounds relax", "", RELAXATIONS, "", "Caveats:", "", *[f"- {c}" for c in CAVEATS], ""]
    if reading.get("reading") == INVALID:
        return "\n".join(L + ["## Reading", "", "**invalid**: no reading.", "",
                              *[f"- {p}" for p in reading["invalid"]], ""])
    subs = list(stm.SUB_CLASSES)
    L += ["## Readings (deciding: D4)", "", reading["rule"], "",
          "| size | stack | reading | leading | w | interval | " + " | ".join(subs) + " | worlds | episodes |",
          "|---|---|---|---|---:|---|" + "---:|" * len(subs) + "---:|---:|"]
    for s, ps in sorted(reading["per_size"].items(), key=lambda kv: int(kv[0])):
        for a in ARMS:
            x = ps["stacks"][a]
            sh = x.get("shares") or {}
            iv = x.get("interval")
            L.append(f"| {s} | {a} | {x['reading']} | {x['leading']} | {_fmt(x.get('w'), 3)} | "
                     f"{'–' if iv is None else f'{iv[0]:.3f} .. {iv[1]:.3f}'} | "
                     + " | ".join(_fmt(sh.get(c), 3) for c in subs) + f" | {x['worlds']} | {x['episodes']} |")
    L += ["", "## The prizes (each bound - F_A as a share of delivered consumer units; with the reading)", "",
          "| size | stack | " + " | ".join(f"{n} - F_A" for n in PRIZE_BOUNDS) + " | delivered | class B |",
          "|---|---|" + "---:|" * len(PRIZE_BOUNDS) + "---:|---:|"]
    for s, ps in sorted(reading["per_size"].items(), key=lambda kv: int(kv[0])):
        for a in ARMS:
            x = ps["stacks"][a]
            pz = x.get("prize") or {}
            L.append(f"| {s} | {a} | " + " | ".join(_fmt(pz.get(n), 4) for n in PRIZE_BOUNDS)
                     + f" | {_fmt(x['delivered_units'], 0)} | {_fmt(x['class_b_units'], 1)} |")
    L += ["", "## Reactive under today's observations, and the recipe depth (reported, never deciding)", "",
          reading["structural_fact"], "",
          f"r = ({' + '.join(stm.REACTIVE)}) / B, and the consumer demand units of the episodes read by the recipe "
          "depth of the demanded product (the traces' process sheets):", "",
          "| size | stack | r | demand units by depth | depth shares |", "|---|---|---:|---|---|"]
    for s, ps in sorted(reading["per_size"].items(), key=lambda kv: int(kv[0])):
        for a in ARMS:
            dt = ps["recipe_depth"][a]
            L.append(f"| {s} | {a} | {_fmt(ps['reactive_under_today'][a]['r'], 3)} | "
                     + ", ".join(f"{d}: {_fmt(u, 0)}" for d, u in dt["units"].items()) + " | "
                     + ", ".join(f"{d}: {_fmt(v, 3)}" for d, v in dt["share"].items()) + " |")
    L += ["", "## Demand persistence (reported)", "", "Per world: the share of a cycle's consumer demand that the "
          "previous cycle's demand for the same product already covered. Correlation over worlds with the world's "
          f"made-ahead share ({' + '.join(stm.ANTICIPATION)}) / B.", "",
          "| size | stack | pooled persistence | correlation | worlds |", "|---|---|---:|---:|---:|"]
    for s, ps in sorted(reading["per_size"].items(), key=lambda kv: int(kv[0])):
        for a in ARMS:
            d = ps["demand_persistence"][a]
            L.append(f"| {s} | {a} | {_fmt(d['pooled_persistence'], 3)} | {_fmt(d['correlation'], 3)} | "
                     f"{d['worlds']} |")
    L += ["", "## Paired difference f40_v15 - bar per sub-class (units per episode; reported)", "",
          "| size | worlds | " + " | ".join(subs) + " | B | lost |", "|---|---:|" + "---:|" * (len(subs) + 2)]
    for s, ps in sorted(reading["per_size"].items(), key=lambda kv: int(kv[0])):
        d = ps["paired_differences"]
        L.append(f"| {s} | {d['worlds']} | " + " | ".join(_fmt(d[k]["mean"], 1) for k in (*subs, "B", "lost")) + " |")
    L += ["", "## Which episodes were read", ""]
    for s, ps in sorted(reading["per_size"].items(), key=lambda kv: int(kv[0])):
        e = ps["episodes_read"]
        L.append(f"- {s} producers: {e['episodes']} episodes ({e['worlds']} worlds, replicates {e['replicates']}, "
                 "both stacks).")
    L += ["", "## What it leads to (design.md D5)", "",
          "The registered branches (not tasked; each prize is a hindsight upper bound):", ""]
    L += [f"- **{name}:** {text}" for name, text in D5_BRANCHES]
    L += ["", "| size | stack | reading | leading | D5 branch |", "|---|---|---|---|---|"]
    for s, ps in sorted(reading["per_size"].items(), key=lambda kv: int(kv[0])):
        for a in ARMS:
            x = ps["stacks"][a]
            L.append(f"| {s} | {a} | {x['reading']} | {x['leading']} | "
                     f"{d5_branch(x['reading'], x['leading']) or 'none named by D5 (task 2.1 says so)'} |")
    L += ["", "TODO (task 2.1): the plain-language reading of the branch per cell.", "", "## Conclusions", "",
          "TODO (task 2.1).", ""]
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
        log(f"[input_timing] invalid: {list(problems)[:3]}")
        return INVALID_EXIT
    log(f"[input_timing] done: {len(rows)} rows, readings {doc.get('readings')}")
    return 0


# --- refusals ---


def prereg_problems() -> list[str]:
    """A real timing, size or run needs the pinned v31 (task 1.3): present, SHA-256 equal to the pin, its format, and
    the document rebuilt from the code equal to the file (the differing sections named)."""
    if PREREG_V31_SHA256 is None:
        return ["no pinned m6_prereg_v31.json (task 1.3: freeze and pin it)"]
    if _sha(PREREG_V31_PATH) != PREREG_V31_SHA256:
        return ["m6_prereg_v31.json does not match its pinned SHA-256"]
    doc = json.loads(PREREG_V31_PATH.read_text())
    if doc.get("format") != PREREG_FORMAT:
        return [f"m6_prereg_v31.json is not a {PREREG_FORMAT} document"]
    diff = ir.prereg_diff(doc, json.loads(json.dumps(registered_prereg_v31())))
    return [f"the v31 pre-registration differs from the code in {diff}"] if diff else []


def real_problems(exp0140: str | Path, source_commit: str, filters: Mapping[str, Any]) -> list[str]:
    """Every real timing / run refusal: the pin, v30's pin (the slack_trace code the chain runs on; review round 1),
    the input hashes, the source commit, a host that is not x86 (as v30), a filter."""
    set_ = sorted(k for k, v in filters.items() if v is not None)
    return (prereg_problems() + sr.prereg_problems() + input_problems(exp0140) + ir.commit_problems(source_commit)
            + arch_problems()
            + ([f"a filter is set ({set_})"] if set_ else []))


def _filters_pin(filters: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps({k: (None if v is None else (sorted(v.items()) if isinstance(v, Mapping) else v))
                                  for k, v in filters.items()}))


# --- --mode run ---


def slack_trace_fingerprint() -> str:
    """The `eval/slack_trace.py` code and constants the six programs run on (review round 1): the buckets, played
    cycles, offer, lost units, the program record, the bound result, the extra-input switch, the trace columns, the
    tolerance and the solver. v30 pins most of them too (`sr.prereg_problems` is in `real_problems`); this keeps v31
    and a resume's job fingerprint from depending on that alone."""
    consts = {"EXTRA_INPUTS": stc.EXTRA_INPUTS, "OFFER": stc.OFFER, "WORK_KINDS": list(stc.WORK_KINDS),
              "CAPACITY_COLUMNS": list(stc.CAPACITY_COLUMNS), "PRODUCER_CYCLE_COLUMNS": list(stc.PRODUCER_CYCLE_COLUMNS),
              "STOCK_COLUMNS": list(stc.STOCK_COLUMNS), "LOST_COLUMNS": list(stc.LOST_COLUMNS),
              "DELIVERIES_COLUMNS": list(stc.DELIVERIES_COLUMNS), "NEST_TOL": stc.NEST_TOL, "SOLVER": stc.SOLVER,
              "OPTIMAL": stc.OPTIMAL, "UNSOLVED": stc.UNSOLVED}
    code = ir._sources([stc.lost_buckets, stc.played_cycles, stc._offer, stc.lost_units, stc.LostBucket,
                        stc._SlackLp, stc.BoundResult])
    return hashlib.sha256(f"{code}:{json.dumps(consts, sort_keys=True)}".encode()).hexdigest()


def job_fingerprint() -> str:
    """The job path and the chain it solves, with the slack_trace code under it: a resume needs the same."""
    return ir._sources([jobs_for, recorded_seconds, timing_job, chain_cells, extra_cells, recorded_of,
                        demand_persistence, recipe_depths, demand_by_depth, sr.read_trace, stm.timing_bounds,
                        stm.solve, stm.program, stm._tied_program, stm._aggregate_program,
                        stm._aggregate_limit_rows, stm.limit_room, stm.chain_problems, stm.sub_classes]) \
        + f":{list(stm.CHAIN)}:{sorted(EXTRA_BOUNDS)}:{slack_trace_fingerprint()}"


def run(out_dir: str | Path, *, exp0140: str | Path, workers: int = 1, source_commit: str = "",
        dry_run: bool = False, sizes_path: str | Path | None = None, worlds: Mapping[int, int] | None = None,
        episodes: int | None = None, replicates: Sequence[int] | None = None, arms: Sequence[str] | None = None,
        job_fn: JobFn = timing_job, segment_rows: int = 0, log: Callable[[str], None] = print) -> int:
    """The read end to end, resumable on the same `out_dir`: the chain per episode in segments, then D3 and the
    readings (D4). Exit 0, 2 (invalid), 3 (sizes.json says no run)."""
    filters = {"worlds": worlds, "episodes": episodes, "replicates": replicates, "arms": arms}
    sizes_doc = json.loads(Path(sizes_path).read_text()) if sizes_path else None
    if not dry_run:
        p = real_problems(exp0140, source_commit, filters)
        if sizes_doc is None:
            p.append("a real run needs --sizes (sizes.json from --mode size)")
        else:
            p += sizes_problems(sizes_doc)
        ir.refuse(p)
    if sizes_doc is not None and not sizes_doc.get("run"):
        log(f"[input_timing] sizes.json says the read must not run: {sizes_doc.get('reason')}")
        return SIZE_EXIT
    src_rows, meta = load_source(exp0140)
    out = Path(out_dir)
    plan = dict(sizes_doc["plan"]) if sizes_doc is not None else default_plan()
    pins = json.loads(json.dumps({
        "format": RUN_FORMAT, "dry_run": dry_run, "source_commit": source_commit, "prereg": PREREG_V31_SHA256,
        "job_fingerprint": job_fingerprint() if job_fn is timing_job else f"injected:{job_fn.__name__}",
        "plan": plan, "host_arch": host_arch(), "scipy": scipy_version(), "tolerance": TOL,
        "inputs_sha256": {ROWS_IN: EXP0140_ROWS_SHA256, SELECTION_FILE: SELECTION_SHA256},
        "sizes_sha256": _sha(Path(sizes_path)) if sizes_path else None, "filters": _filters_pin(filters)}))
    run_path = out / RUN_FILE
    if run_path.exists():
        bad = ir.resume_problems(json.loads(run_path.read_text()), pins)
        if bad:
            raise ValueError("; ".join(bad))
        log(f"[input_timing] resume in {out}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        ir._write_atomic(run_path, json.dumps({**pins, "started": time.time()}, indent=1, sort_keys=True) + "\n")
    shutil.copyfile(Path(exp0140) / SELECTION_FILE, out / SELECTION_FILE)  # the meta travels with the result
    problems = source_problems(src_rows, meta, real=not dry_run)
    jobs = jobs_for(src_rows, meta, exp0140, plan, worlds=worlds, episodes=episodes, replicates=replicates, arms=arms)
    sizes = sizes_read(jobs, dry_run)
    rows = ir.load_segments(out, READ_SEGMENT)
    want = {key(j["src"]) for j in jobs}
    done = [key(r) for r in rows]
    if set(done) - want or len(done) != len(set(done)):
        raise ValueError("resume: the saved segments hold rows outside the plan or doubled rows")
    left = [j for j in jobs if key(j["src"]) not in set(done)]
    log(f"[input_timing] episodes: {len(jobs)} ({len(done)} saved, {len(left)} to solve)")
    with ir.WorkerPool(job_fn, workers, out / LIVE_FILE) as pool:
        rows += pool.stream(left, lambda rs: ir.save_segment(out, READ_SEGMENT, rs),
                            segment_rows or max(8, 4 * max(1, workers)))
    rows = sorted(rows, key=key)
    ir._write_atomic(out / ROWS_FILE, ir._jsonl(rows))
    src = {key(r): r for r in bound_rows(src_rows)}
    problems += row_problems(rows, jobs, src)
    return _finish(out, problems, rows, meta, sizes, log)


# --- --mode recompute ---


def resolve_sample(rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Mapping[str, Any]]
                   ) -> list[Mapping[str, Any]]:
    """The registered recompute sample: per size and arm, the first `RESOLVE_SAMPLE[size]` rows in
    sha256(RESOLVE_SALT|world|episode|replicate|arm) order."""
    out = []
    for s in SIZES:
        for a in ARMS:
            cand = [r for r in rows if r.get("arm") == a and int(meta[str(r["world"])]["size"]) == s]
            cand.sort(key=lambda r: hashlib.sha256("|".join([RESOLVE_SALT, *key(r)]).encode()).hexdigest())
            out += cand[:RESOLVE_SAMPLE[s]]
    return out


def resolve_problems(rows: Sequence[Mapping[str, Any]], again: Sequence[Mapping[str, str]]) -> list[str]:
    """The re-solved chain and sub-classes against the rows', within TOL x max(1, lost units)."""
    by = {key(r): r for r in rows}
    p = []
    for a in again:
        k = key(a)
        r = by[k]
        miss = json.loads(a.get(f"{P}problems") or "[]")
        if miss:
            p.append(f"{k}: {miss[:2]}")
            continue
        eps = TOL * max(1.0, _f(r["lost"]))
        far = [f for f in (*(f"{P}{n}" for n in stm.CHAIN), *(f"{P}sub_{c}" for c in stm.SUB_CLASSES))
               if a.get(f) in (None, "") or abs(_f(a[f]) - _f(r.get(f))) > eps]
        if far:
            p.append(f"{k}: re-solved {far} differ from the row beyond {eps}")
    return p


def recompute(out_dir: str | Path, *, exp0140: str | Path, workers: int = 1, log: Callable[[str], None] = print
              ) -> int:
    """`--mode recompute`: D3 re-checked on every row (EXP-0140's rows by hash, the plan's rows complete, the recorded
    inputs, the chain values, every trace's hash and demand persistence), `reading.json` rebuilt and compared, and the
    registered sample's chain re-solved from its traces. MATCH 0; MISMATCH or invalid (recorded or rebuilt) 2."""
    out = Path(out_dir)
    recorded = json.loads((out / READING_FILE).read_text())
    pins = json.loads((out / RUN_FILE).read_text())
    problems: list[str] = []
    meta: dict[str, dict[str, Any]] | None = None
    rows: list[dict[str, Any]] = []
    sizes: Sequence[int] = SIZES
    try:
        src_rows, meta = load_source(exp0140)
        rows = [json.loads(x) for x in (out / ROWS_FILE).read_text().splitlines() if x.strip()]
        f = dict(pins.get("filters") or {})
        worlds = {int(s): int(n) for s, n in f["worlds"]} if f.get("worlds") else None
        jobs = jobs_for(src_rows, meta, exp0140, pins["plan"], worlds=worlds, episodes=f.get("episodes"),
                        replicates=f.get("replicates"), arms=f.get("arms"))
        sizes = sizes_read(jobs, bool(pins.get("dry_run")))
        problems += source_problems(src_rows, meta, real=not pins.get("dry_run"))
        problems += row_problems(rows, jobs, {key(r): r for r in bound_rows(src_rows)})
        problems += trace_recheck_problems(Path(exp0140), rows)
    except (ValueError, OSError, KeyError) as exc:
        problems.append(f"recompute: {exc}")
    rebuilt = ir._canon_json(reading_doc(pins, problems, rows, meta, sizes))
    if recorded.get("reading") == INVALID or rebuilt.get("reading") == INVALID:
        log(f"[input_timing] recompute: invalid (recorded {recorded.get('invalid')}, rebuilt {rebuilt.get('invalid')})")
        return INVALID_EXIT
    assert meta is not None
    sample = resolve_sample(rows, meta)
    src = {key(r): r for r in bound_rows(src_rows)}
    with ir.WorkerPool(timing_job, workers) as pool:
        again = pool([{"root": str(Path(exp0140).resolve()), "src": {k: src[key(r)].get(k) for k in SRC_FIELDS},
                       "tol": TOL} for r in sample])
    bad = resolve_problems(rows, again)
    diff = sorted(k for k in set(rebuilt) | set(recorded) if rebuilt.get(k) != recorded.get(k))
    if diff or bad:
        log(f"[input_timing] recompute: MISMATCH in {diff} {bad[:3]}")
        return INVALID_EXIT
    log(f"[input_timing] recompute: MATCH ({rebuilt['readings']}; {len(sample)} episodes re-solved)")
    return 0


# --- --mode timing ---


def timing_jobs(rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Mapping[str, Any]], exp0140: str | Path,
                sizes: Sequence[int] = SIZES) -> list[dict[str, Any]]:
    """sizing.md step 1: per size the first kept world's first episode (EXP-0140's row order), replicate 0, both
    arms."""
    return jobs_for(rows, meta, exp0140, {str(s): 1 for s in sizes}, episodes=1, replicates=[0])


def run_timing(out_dir: str | Path, *, exp0140: str | Path, workers: int = 1, source_commit: str = "",
               dry_run: bool = False, sizes: Sequence[int] | None = None, job_fn: JobFn = timing_job,
               log: Callable[[str], None] = print) -> int:
    """`timing.json`: per size and arm the episode's job seconds and each bound's seconds, the episode's recorded
    EXP-0140 F_A + F_B seconds and their ratio (the size rule's scale), and the recorded F_A + F_B seconds of every
    bound-set episode. Exit 2 on a D3 miss or a missing cell."""
    filters = {"sizes": sizes}
    if not dry_run:
        ir.refuse(real_problems(exp0140, source_commit, filters))
    src_rows, meta = load_source(exp0140)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sz = tuple(sorted(sizes)) if sizes else SIZES
    jobs = timing_jobs(src_rows, meta, exp0140, sz)
    t0 = time.perf_counter()
    with ir.WorkerPool(job_fn, workers) as pool:
        rows = pool(jobs)
    wall = time.perf_counter() - t0
    problems = source_problems(src_rows, meta, real=not dry_run)
    problems += row_problems(rows, jobs, {key(r): r for r in bound_rows(src_rows)})
    by = {key(j["src"]): j for j in jobs}
    seconds: dict[str, dict[str, dict[str, float]]] = {}
    for r in rows:
        j = by.get(key(r))
        if j is None:
            continue
        cell = {"job": _f(r.get(f"{P}seconds")), "recorded_f_a_f_b": float(j["recorded_seconds"])}
        cell.update({n: float(v[3]) for n, v in json.loads(r.get(f"{P}lp") or "{}").items()})
        cell["ratio"] = cell["job"] / max(cell["recorded_f_a_f_b"], 1e-3)
        seconds.setdefault(str(j["size"]), {})[str(r["arm"])] = cell
    missing = [f"{s}/{a}" for s in sz for a in ARMS if a not in seconds.get(str(s), {})]
    if missing:
        problems.append(f"no timing for {missing}")
    episodes = [[int(meta[str(r["world"])]["size"]), int(meta[str(r["world"])]["index"]), str(r["arm"]),
                 recorded_seconds(r)] for r in bound_rows(src_rows)]
    tdoc = {"format": TIMING_FORMAT, "dry_run": dry_run, "source_commit": source_commit, "prereg": PREREG_V31_SHA256,
            "host_arch": host_arch(), "scipy": scipy_version(), "workers": int(workers), "cpu_count": os.cpu_count(),
            "seconds": seconds, "wall_seconds": wall, "jobs": len(jobs), "episodes": sorted(episodes),
            "lp": {f"{r['size']}/{r['arm']}": json.loads(r.get(f"{P}lp") or "{}") for r in rows},
            "invalid": problems}
    ir._write_atomic(out / "timing.json", timing_text(tdoc))
    log(f"[input_timing] timing {json.dumps(seconds)} {problems}")
    return INVALID_EXIT if problems else 0


def timing_text(doc: Mapping[str, Any]) -> str:
    return json.dumps(doc, indent=1, sort_keys=True) + "\n"


# --- --mode size (sizing.md's rule) ---


@dataclass
class SizeConfig:
    """sizing.md's numbers (frozen into v31 by task 1.3)."""

    tranche_vcpu_h: float = 15.0  # sizing.md: the change's tranche of worker life, setup included
    stop_factor: float = 1.5
    workers: int = 8  # ccx33
    # the worker life outside the job: v30's measured ccx33 value (EXP-0139: 124 s creation -> launch incl. the x86
    # env build, 21 s exit -> destroy), kept as a deliberate frozen value (notes/1.2.md)
    setup_seconds: float = 145.0


def estimate(timing: Mapping[str, Any], plan: Mapping[str, int], cfg: SizeConfig) -> dict[str, Any]:
    """Per bound-set episode in the plan: EXP-0140's recorded F_A + F_B seconds x the timing episode's ratio (job
    seconds / its recorded F_A + F_B seconds) of its size and arm; wall = max(CPU-s / workers, the longest episode);
    billed = (wall + setup) x workers / 3600. The unscaled per-size mean (timing seconds x episodes) is reported."""
    sec = timing["seconds"]
    missing = [f"{s}/{a}" for s in SIZES for a in ARMS if a not in sec.get(str(s), {})]
    if missing:
        raise ValueError(f"timing.json has no seconds for {missing}: the size rule needs both sizes and arms")
    cpu = {str(s): 0.0 for s in SIZES}
    count = {str(s): 0 for s in SIZES}
    longest = 0.0
    for s, idx, arm, rec in timing["episodes"]:
        if int(idx) >= int(plan[str(s)]):
            continue
        e = float(rec) * float(sec[str(s)][arm]["ratio"])
        cpu[str(s)] += e
        count[str(s)] += 1
        longest = max(longest, e)
    w = max(1, cfg.workers)
    total = sum(cpu.values())
    wall = max(total / w, longest)
    flat = sum(count[str(s)] / len(ARMS) * sum(float(sec[str(s)][a]["job"]) for a in ARMS) for s in SIZES)
    return {"cpu_seconds": cpu, "cpu_seconds_total": total, "episodes": count, "longest_seconds": longest,
            "wall_seconds": wall, "billed_vcpu_h": (wall + cfg.setup_seconds) * w / 3600.0,
            "unscaled_cpu_seconds_total": flat}


def size_rule(timing: Mapping[str, Any], billed_so_far: float, cfg: SizeConfig | None = None) -> dict[str, Any]:
    """sizing.md: plan at most (tranche - billed so far) / stop_factor; cut the 42-producer set to its first 16 worlds
    if it does not fit; never a bound of the chain, an arm or the 12-producer set; not fitting at the floor, or an
    invalid timing: no run."""
    cfg = SizeConfig() if cfg is None else cfg
    limit = (cfg.tranche_vcpu_h - billed_so_far) / cfg.stop_factor
    plan = default_plan()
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
    return {"format": SIZES_FORMAT, "run": run_, "limit_vcpu_h": limit, "billed_so_far": billed_so_far, "cuts": cuts,
            "estimate": est, "default_estimate": default, "plan": plan, "floor": dict(FLOOR),
            "config": asdict(cfg), "stop_vcpu_h": min(cfg.stop_factor * est["billed_vcpu_h"],
                                                      cfg.tranche_vcpu_h - billed_so_far),
            "shortfall": None if run_ else {"vcpu_h_over_limit": est["billed_vcpu_h"] - limit,
                                            "estimate_at_floor_vcpu_h": est["billed_vcpu_h"], "limit_vcpu_h": limit},
            "reason": reason}


def sizes_problems(sizes_doc: Mapping[str, Any]) -> list[str]:
    """A real sizes.json: real, sized under the pinned v31, its embedded timing real, under the pin and hashing to
    `timing_sha256`, and the rule re-run on it giving the same run and plan."""
    if sizes_doc.get("format") != SIZES_FORMAT or sizes_doc.get("dry_run") is not False:
        return ["--sizes is not a real sizes.json"]
    timing = sizes_doc.get("timing")
    if not isinstance(timing, Mapping) or "billed_so_far" not in sizes_doc:
        return ["--sizes embeds no timing (re-run --mode size)"]
    p = []
    if PREREG_V31_SHA256 is None or sizes_doc.get("prereg") != PREREG_V31_SHA256:
        p.append("--sizes was not sized under the pinned v31")
    if timing.get("format") != TIMING_FORMAT or timing.get("dry_run") is not False:
        p.append("--sizes embeds a timing that is not a real timing.json")
    if PREREG_V31_SHA256 is None or timing.get("prereg") != PREREG_V31_SHA256:
        p.append("--sizes embeds a timing not timed under the pinned v31")
    if sizes_doc.get("timing_sha256") != hashlib.sha256(timing_text(timing).encode()).hexdigest():
        p.append("--sizes: the embedded timing's SHA-256 differs from the recorded timing_sha256")
    if p:
        return p
    try:
        again = size_rule(timing, float(sizes_doc["billed_so_far"]))
    except (ValueError, KeyError) as exc:
        return [f"--sizes: the size rule does not re-derive on its timing ({exc})"]
    diff = [k for k in ("run", "plan") if again[k] != sizes_doc.get(k)]
    p = [f"--sizes differs from the size rule re-derived on its timing in {diff}"] if diff else []
    return p + plan_problems(sizes_doc["plan"])


def run_size(timing_path: str | Path, billed_so_far: float, out_dir: str | Path, *, dry_run: bool = False,
             log: Callable[[str], None] = print) -> int:
    """sizes.json from a timing.json; exit 3 when the read must not run. A real size refuses a dry timing, one not
    timed under the pinned v31, and a v31 that misses its pin."""
    timing = json.loads(Path(timing_path).read_text())
    if timing.get("format") != TIMING_FORMAT:
        raise ValueError(f"{timing_path} is not a {TIMING_FORMAT} file")
    if not dry_run:
        ir.refuse(prereg_problems() + (["a real size needs a real timing.json (not a dry run)"]
                                       if timing.get("dry_run") is not False else [])
                  + ([] if PREREG_V31_SHA256 is not None and timing.get("prereg") == PREREG_V31_SHA256
                     else ["timing.json was not timed under the pinned v31"]))
    doc = {**size_rule(timing, billed_so_far), "dry_run": dry_run, "prereg": PREREG_V31_SHA256,
           "timing_sha256": hashlib.sha256(Path(timing_path).read_bytes()).hexdigest(), "timing": timing}
    ir._write_atomic(Path(out_dir) / "sizes.json", json.dumps(doc, indent=1, sort_keys=True) + "\n")
    log(f"[input_timing] size: run {doc['run']} cuts {doc['cuts']} estimate {doc['estimate']['billed_vcpu_h']:.2f} "
        f"vCPU-h limit {doc['limit_vcpu_h']:.2f} {doc['reason'] or ''}")
    return 0 if doc["run"] else SIZE_EXIT


# --- the pre-registration v31 (task 1.3 freezes it before any data and pins PREREG_V31_SHA256) ---

STOP_RULE = ("stop = min(1.5 x the estimate from the first segments' measured rate, what is left of the 15 vCPU-h "
             "tranche), counted from worker creation; segments pulled every few minutes; the worker destroyed after "
             "the final pull; no local step while a worker lives apart from the pulls")
MACHINE = {"provider": "Hetzner x86 worker with dedicated vCPU (hworker): ccx33, 8 vCPU",
           "image": "plain ubuntu-24.04 with a one-off cloud-init as in EXP-0140; the same package versions (scipy "
                    "for the F_A / F_B reproduction); no shared script, snapshot or firewall changed",
           "architecture": "x86 only, as EXP-0140 and v30: a real timing or run on another host refuses; host_arch "
                           "is recorded in timing.json and run.json and pinned for a resume",
           "hosts": list(X86)}


SETTLED = (
    "inputs (D1): --exp0140 is EXP-0140's artifacts/run; episode_rows.jsonl and selection.json by SHA-256; each trace "
    "by its row's slack_trace_sha256; a hash mismatch refuses a real and a dry run alike",
    "bound set: EXP-0140's rows with slack_bounds true, each with optimal recorded F_A / F_B, no recorded bound "
    "problem and a class B; a real run: 384 / 96 episodes, replicates {12: [0, 1], 42: [0]}, the trace digest",
    "per-episode it_ fields: the six bounds and statuses, the five sub-classes, class B, program sizes and seconds, "
    "stock over its limit, demand persistence, demand by recipe depth, extra bounds; the recorded F_A, F_B, class B "
    "copied in; the trace's lost units equal to the row's slack_lost",
    "one tolerance NEST_TOL = 1e-6 x max(1, lost units) for reproduction, nesting, the sum and recompute",
    "director 2026-11-29 (after 1.1): F_R direct inputs only; F_RX every level; B2x; no refill (the stock-and-replace "
    "swap is B3); the limit row on stock after the cycle's deliveries",
    "director 2026-11-29 (after 1.2): the deciding share w = (B1 + B2 + B2x) / B with labels within_window / "
    "made_ahead / mixed / undefined; r = (B1 + B2) / B reported with the structural fact; the recipe-depth table "
    "reported; demand persistence against (B3 + B4) / B",
    "labels by strict inequalities (lower end > 0.5; upper end < 0.5); the leading sub-class sorted by share then "
    "name, leading at >= 0.10 - 1e-12 (v30's float slack)",
    "bootstrap: 10,000 draws over worlds with replacement on the pooled ratio, seeded by "
    "sha256(m6-input-timing-bootstrap-v1|size|stack), the 2.5 / 97.5 percentile as v30 indexes it; a draw with no "
    "class B unit counts w = 0",
    "prizes F_R1, F_R, F_RX, F_L minus F_A from the cumulative sub-classes, over the rows' units (whole completed "
    "orders), as v30",
    "reported tables never enter a reading: stack_reading takes the per-world sub-class sums only",
    "EXTRA_BOUNDS (reported only) empty",
    "size rule: plan {12: 48, 42: 24} kept worlds; one cut worlds@42:first16; floor {12: 48, 42: 16}; limit = "
    "(15 - billed so far) / 1.5; per bound-set episode EXP-0140's recorded F_A + F_B seconds x the timing ratio of its "
    "size and arm; wall = max(CPU-s / 8, longest); billed = (wall + 145 s) x 8 / 3600",
    "timing: per size kept world 0, its first episode, replicate 0, both arms (4 jobs)",
    "recompute: sample {12: 4, 42: 1} per arm in sha256(m6-input-timing-resolve-v1|key) order re-solved; every row "
    "re-checked from its values against EXP-0140's rows; every trace's hash, persistence and depth re-checked; "
    "reading.json rebuilt and compared; MATCH 0, MISMATCH / invalid 2",
    "dry run: filters --worlds --episodes --replicates --arms; sizes outside the jobs not_played; output marked "
    "'dry run: not a reading'",
    "segments every --segment-rows rows (default max(8, 4 x workers)); a resume needs identical run.json pins "
    "(commit, v31, job fingerprint, plan, host_arch, scipy, tolerance, sizes, filters)",
    "real timing and run refuse a host that is not x86 (as v30); host_arch and the scipy version recorded in "
    "timing.json and run.json")


def code_fingerprints() -> dict[str, str]:
    """sha256 of the sources every registered rule or recorded quantity depends on (an edit to one changes v31's
    document, naming the section)."""
    src = ir._sources
    return {
        "chain": src([stm._declared_sheets, stm._stock, stm.limit_room, stm._col, stm._ub_row, stm._eq_row,
                      stm._aggregate_program, stm._aggregate_limit_rows, stm._closure, stm._tied_program,
                      stm.program, stm.solve, stm.chain_problems, stm.sub_classes, stm.timing_bounds])
                 + ":" + slack_trace_fingerprint(),
        "jobs": job_fingerprint(),
        "validity": src([input_problems, load_source, bound_rows, bound_traces_digest, source_problems, row_problems,
                         value_problems, trace_recheck_problems, prereg_problems, host_arch, arch_problems,
                         real_problems, sizes_problems, plan_problems, run,
                         run_timing, run_size, _finish, recompute, resolve_sample, resolve_problems, sr.read_trace,
                         ir.commit_problems, ir.resume_problems, ir.refuse]),
        "size_rule": src([default_plan, apply_cut, SizeConfig, estimate, size_rule, timing_jobs]),
        "readings": src([world_sums, shares, within_window_share, reactive_share, bootstrap_interval, stack_reading,
                         reactive_table, depth_table, equal_weight_shares, persistence_table, pearson, axis_shares,
                         paired_differences, build_reading, reading_doc,
                         sr.world_meta, ir.rho_terciles, ir.mean_se]),
    }


def registered_prereg_v31() -> dict[str, Any]:
    """The v31 document from the code."""
    return {
        "format": PREREG_FORMAT, "change": CHANGE,
        "task": "1.3 (frozen before any data; the timing, size and read of task 2.1 run under it)",
        "inputs_sha256": {f"EXP-0140 artifacts/run/{ROWS_IN}": EXP0140_ROWS_SHA256,
                          f"EXP-0140 artifacts/run/{SELECTION_FILE}": SELECTION_SHA256,
                          "traces": {"rule": "each by the slack_trace_sha256 of its EXP-0140 row, checked when read",
                                     "bound_set_traces": BOUND_TRACES,
                                     "bound_set_digest": BOUND_TRACES_SHA256,
                                     "digest_rule": "sha256 of the compact JSON of the sorted [slack_trace, "
                                                    "slack_trace_sha256] pairs of the bound set's rows"}},
        "bound_set": {"episodes": {str(s): n for s, n in BOUND_SET.items()},
                      "replicates": {str(s): v for s, v in BOUND_REPLICATES.items()},
                      "rule": "EXP-0140's rows with slack_bounds true; no episode played, no seed drawn"},
        "chain": {"order": list(stm.CHAIN), "sub_classes": list(stm.SUB_CLASSES),
                  "within_window": list(stm.WITHIN_WINDOW), "reactive": list(stm.REACTIVE),
                  "anticipation": list(stm.ANTICIPATION),
                  "definitions": {"F_A": "recorded (EXP-0140): leftover stock only, free capacity",
                                  "F_R1": "a direct input of the lost product made in cycle a + 1 only; deeper inputs "
                                          "from leftover stock; within the inventory limit; tied to its order",
                                  "F_R": "a direct input made in cycle a or a + 1; deeper inputs from leftover stock; "
                                         "within the limit; tied",
                                  "F_RX": "every recipe level made in cycle a or a + 1; within the limit; tied",
                                  "F_L": "F_B's program plus the inventory-limit rows",
                                  "F_B": "recorded (EXP-0140): inputs made in any earlier cycle, no stock limit",
                                  "nesting": "F_A <= F_R1 <= F_R <= F_RX <= F_L <= F_B <= lost, within the tolerance",
                                  "sub_classes": "B1 = F_R1 - F_A, B2 = F_R - F_R1, B2x = F_RX - F_R, "
                                                 "B3 = F_L - F_RX, B4 = F_B - F_L on the chain made monotone; they "
                                                 "sum to the recorded class B",
                                  "limit_row": "stock after the cycle's deliveries plus the extra inputs held <= the "
                                               "recorded limit; limit 0 = none; recorded stock over the limit leaves "
                                               "no room (reported)",
                                  "tie": "an extra input made for one order serves no order placed later than it was "
                                         "made, and never replaces leftover stock a later realised assembly needed "
                                         "(no refill)"},
                  "make_offset": dict(stm.MAKE_OFFSET), "levels": dict(stm.LEVELS), "limited": list(stm.LIMITED),
                  "tolerance": TOL, "solver": stc.SOLVER, "sub_class_needs": dict(SUB_CLASS_NEEDS),
                  "relaxations": RELAXATIONS},
        "reading": {"rule": READING_RULE, "reported": REPORTED, "line": LINE, "lead_margin": LEAD_MARGIN,
                    "deciding_share": f"w = ({' + '.join(stm.WITHIN_WINDOW)}) / B",
                    "labels": {WITHIN_WINDOW_READING: f"the interval's lower end > {LINE}",
                               MADE_AHEAD_READING: f"the interval's upper end < {LINE}", MIXED: "otherwise",
                               UNDEFINED: "fewer than 2 worlds or no class B unit"},
                    "leading": f"the largest of the five sub-classes if it leads the runner-up by >= {LEAD_MARGIN}, "
                               f"else {NONE}",
                    "reported_r": f"r = ({' + '.join(stm.REACTIVE)}) / B, never deciding",
                    "structural_fact": STRUCTURAL_FACT,
                    "recipe_depth": "per size and stack, the consumer demand units of the episodes read by the recipe "
                                    "depth of the demanded product: 1 for a primal product, else 1 + its deepest "
                                    "input, from every producer's process sheets in the trace; 'unknown' without a "
                                    "sheet or on a recipe cycle; reported only",
                    "demand_persistence": "per world, sum over consecutive played cycles and products of "
                                          "min(d[t - 1], d[t]) over sum d[t], pooled over the world's read episodes; "
                                          f"Pearson over worlds (>= 3) with the made-ahead share "
                                          f"({' + '.join(stm.ANTICIPATION)}) / B; reported only",
                    "leads_to": {name: text for name, text in D5_BRANCHES}, "caveats": list(CAVEATS),
                    "bootstrap": {"draws": BOOTSTRAP_DRAWS, "salt": BOOTSTRAP_SALT, "interval": list(INTERVAL),
                                  "resamples": "worlds, with replacement; the pooled ratio; a draw with no class B "
                                               "unit counts w = 0"},
                    "prize_bounds": list(PRIZE_BOUNDS), "extra_bounds": sorted(EXTRA_BOUNDS)},
        "size_rule": {"config": asdict(SizeConfig()), "default_plan": default_plan(), "floor": dict(FLOOR),
                      "cuts": list(SIZE_CUTS), "never_cut": "a bound of the chain, an arm, the 12-producer set",
                      "stop": STOP_RULE, "per_run_limit_vcpu_h": 40.0, "machine": dict(MACHINE)},
        "recompute": {"sample": {str(s): n for s, n in RESOLVE_SAMPLE.items()}, "salt": RESOLVE_SALT,
                      "tolerance": TOL,
                      "checks": "D3 re-checked on every row from its values; every trace's hash and demand "
                                "persistence re-checked; reading.json rebuilt and compared; the sample's chain "
                                "re-solved from its traces within the tolerance x max(1, lost units); MATCH 0, "
                                "MISMATCH or invalid 2"},
        "validity": ["a real timing, size or run refuses: v31 not matching its pin; the document rebuilt from the code "
                     "differing from v31 (the sections named); v30 not matching its pin or its code (timing, run: "
                     "the slack_trace code the chain runs on); an input SHA-256 not v31's; a source commit that is "
                     "not 40-hex; a host that is not x86 (timing, run; as v30); a dry-run filter; a sizes.json that "
                     "is not a real one sized under the pinned v31 or that the size rule does not re-derive",
                     "invalid, exit 2, never read from partial rows (design.md D3): a trace whose hash differs from "
                     "its row; F_A or F_B not reproduced; a bound not optimal; a chain that does not nest; sub-classes "
                     "off the recorded class B; a missing, doubled or foreign row; an EXP-0140 bound row without "
                     "optimal recorded bounds; the bound set not the registered one, or its trace hashes not the "
                     "registered digest",
                     "segments saved as they finish; a resume needs the same pins (commit, v31, job fingerprint, "
                     "plan, host architecture, scipy, sizes)"],
        "formats": {"run": RUN_FORMAT, "timing": TIMING_FORMAT, "sizes": SIZES_FORMAT, "reading": READING_FORMAT},
        "settled": list(SETTLED),
        "code_fingerprints": code_fingerprints(),
    }


def freeze(exp0140: str | Path, path: Path | None = None) -> str:
    """`--mode freeze`: write v31 from the code, refused unless EXP-0140's inputs hash to the registered values;
    returns its SHA-256, to pin in PREREG_V31_SHA256."""
    p = input_problems(exp0140)
    if p:
        raise ValueError("cannot freeze v31: " + "; ".join(p))
    target = PREREG_V31_PATH if path is None else Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(registered_prereg_v31(), indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return str(_sha(target))


# --- CLI ---


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("freeze", "timing", "size", "run", "recompute"), required=True)
    ap.add_argument("--exp0140", help="EXP-0140's artifacts/run directory (episode_rows.jsonl, selection.json, traces/)")
    ap.add_argument("--out-dir", help="every mode but freeze")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--timing", help="size: timing.json")
    ap.add_argument("--billed-vcpu-h", type=float, default=0.0, help="size: the tranche billed so far")
    ap.add_argument("--sizes", help="run: sizes.json")
    ap.add_argument("--worlds", help="dry run: the first n kept worlds per size, e.g. 12:1 (its keys = sizes read; "
                                     "timing: the sizes timed)")
    ap.add_argument("--episodes", type=int, help="dry run: episodes per world (1 or 2)")
    ap.add_argument("--replicates", help="dry run: e.g. 0")
    ap.add_argument("--arms", help="dry run: e.g. f40_v15")
    ap.add_argument("--segment-rows", type=int, default=0)
    a = ap.parse_args(argv)
    if a.mode != "freeze" and not a.out_dir:
        ap.error(f"--mode {a.mode} needs --out-dir")
    if a.mode in ("freeze", "timing", "run", "recompute") and not a.exp0140:
        ap.error(f"--mode {a.mode} needs --exp0140")
    worlds = ir._sizes_arg(a.worlds)
    try:
        if a.mode == "freeze":
            if a.dry_run:
                raise ValueError("--mode freeze writes the registered v31; it has no dry run")
            sha = freeze(a.exp0140)
            print(f"[input_timing] froze {PREREG_V31_PATH.name}: sha256 {sha} (pin it in PREREG_V31_SHA256)")
            return 0
        if a.mode == "recompute":
            return recompute(a.out_dir, exp0140=a.exp0140, workers=a.workers)
        if a.mode == "size":
            return run_size(a.timing, a.billed_vcpu_h, a.out_dir, dry_run=a.dry_run)
        if a.mode == "timing":
            return run_timing(a.out_dir, exp0140=a.exp0140, workers=a.workers, source_commit=a.source_commit,
                              dry_run=a.dry_run, sizes=sorted(worlds) if worlds else None)
        return run(a.out_dir, exp0140=a.exp0140, workers=a.workers, source_commit=a.source_commit, dry_run=a.dry_run,
                   sizes_path=a.sizes, worlds=worlds, episodes=a.episodes,
                   replicates=[int(x) for x in a.replicates.split(",")] if a.replicates else None,
                   arms=a.arms.split(",") if a.arms else None, segment_rows=a.segment_rows)
    except ValueError as exc:
        print(f"[input_timing] refused: {exc}", file=sys.stderr)
        return INVALID_EXIT


if __name__ == "__main__":
    sys.exit(main())
