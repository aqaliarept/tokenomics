"""The TTL price read (add-ttl-price-read): the learned stack (F40 + v15 turn heads) and the bar (k5_rf5 + MWWk) on the
same fresh world-episodes at order TTL 2, 3 and 4, at 12 and 42 producers. Task 1.1: the jobs on `m6_indep_read`'s
machinery (design.md D1 to D3); task 1.2: the readings (D4, D5; `build_reading`), `reading.json`, the `RESULT.md`
skeleton and `--mode recompute`; the reserved source and the pre-registration v29 are task 1.3 (`ttl_read_seeds`,
`PREREG_V29_SHA256`).

Worlds (D2): `m6_indep_read.draws` under the atlas name `ATLAS_NAME`, pools 192 / 96, targets 48 / 24, floors 36 / 16,
2 screening episodes (stage `SCREEN_STAGE`) and 2 reading episodes (stage `STAGE`) per world, the two stages sharing no
seed. Reserved (`reserved_seeds`): everything `order_es_worlds.reserved_seeds` lists (EXP-0137's worlds and stages
included, source `m6_indep`) except this set's own `RESERVED_SOURCE`, the `m4-es-train-v1` world seeds, and the first
`EARLIER_DEPTH` episodes of every stage played up to and since EXP-0137 (`earlier_stages`: v27's list, EXP-0137's own
three stages, `m6-signal-terms` and `m6-signal-terms-timing`, real and dry) on every world those runs used.

Selection (D2): at TTL 2 only, by the bar alone on the screening episodes, EXP-0137's three filters (`m6_indep_read.
screen` / `select` unchanged); every screening job carries `order_ttl` 2 and a screening row of another TTL makes the
run invalid. The selection file is content-hashed and its SHA-256 locked before any reading job is built.

Reading (D1, D2): both arms on the reading episodes at `order_ttl` 2, 3 and 4, replicates 0 and 1, the same
`DrawKey(world, episode, replicate)` at every TTL and in each arm (the key never holds the TTL). A job's world is
rebuilt with its `order_ttl` (`routing_audit.job_config`). Validity (D3): a failed job (incl. an observation or action
outside its space: the contract monitor), a missing / duplicate / foreign row, a row of another horizon, a row lacking
a registered field, a reading row on a screening episode or of another stage, a row stamped before the lock, or a
demand or shock digest that differs across the arms, TTLs or replicates of a world-episode -> `invalid`, exit 2.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from statistics import fmean
from typing import Any

from . import m6_indep_read as ir

ATLAS_NAME = "m6-ttl-v1"
STAGE = "m6-ttl-read"  # every reading row: both arms, every TTL
SCREEN_STAGE = "m6-ttl-screen"  # the bar's screening episodes at TTL 2; never a reading row
TIMING_ATLAS = "m6-ttl-v1-timing"  # supervisor decision 2026-11-28: the timing worlds' own atlas name
TIMING_STAGE = "m6-ttl-timing"
TIMING_POOL = 8  # the timing LHS per size; the first playable draw is the timing world
TIMING_EPISODES = 1  # tasks.md 2.1: one episode
DRY_SUFFIX = ir.DRY_SUFFIX
SIZES = ir.SIZES
POOL = dict(ir.POOL)  # 192 / 96
TARGET = dict(ir.TARGET)  # 48 / 24
FLOOR = dict(ir.FLOOR)  # 36 / 16
EPISODES_PER_WORLD = ir.EPISODES_PER_WORLD
REPLICATES = ir.REPLICATES
HORIZONS = dict(ir.HORIZONS)  # 100 / 200
TTLS = (2, 3, 4)  # D1
SCREEN_TTL = 2  # D2: the default rule; the selection reads nothing else
TIMED_TTLS = (2, 4)  # tasks.md 2.1; TTL 3 is priced as their mean (sizing.md)
DECIDING = ir.DECIDING  # f40_v15
BAR = ir.BAR  # k5_rf5
ARMS = (DECIDING, BAR)  # D1: no reference arms
RESERVED_SOURCE = "m6_ttl"  # task 1.3's `order_es_worlds.reserved_seeds` key for this set (excluded here)
SELECTION_FORMAT = "m6-ttl-selection-v1"
RUN_FORMAT = "m6-ttl-run-v1"
TIMING_FORMAT = "m6-ttl-timing-v1"
SIZES_FORMAT = "m6-ttl-sizes-v1"
TURN_MODELS_SHA256 = ir.TURN_MODELS_SHA256  # EXP-0126 models.pt
START_MODELS_SHA256 = ir.START_MODELS_SHA256  # EXP-0110 start_models.pt
PREREG_V29_PATH = Path(__file__).resolve().parent / "registry" / "m6_prereg_v29.json"
PREREG_V29_SHA256: str | None = None  # task 1.3 freezes v29 and pins it here
TTL_FIELD = "order_ttl"
SELECTION_FILE = ir.SELECTION_FILE
LOCK_FILE = ir.LOCK_FILE
RUN_FILE = ir.RUN_FILE
SCREEN_SEGMENT = ir.SCREEN_SEGMENT
READ_SEGMENT = ir.READ_SEGMENT
ROWS_FILE = ir.ROWS_FILE
SCREEN_ROWS_FILE = ir.SCREEN_ROWS_FILE
LIVE_FILE = ir.LIVE_FILE
READING_FILE = ir.READING_FILE
INVALID = ir.INVALID
INVALID_EXIT = ir.INVALID_EXIT
NO_ELIGIBLE_EXIT = ir.NO_ELIGIBLE_EXIT
SIZE_EXIT = ir.SIZE_EXIT

# The rows' registered fields (task 1.1): consumer units, ordered and fulfilled units, death, run-down and starvation
# flags, holding, the digests, and the routing tracer's lost-unit classes: order-level consumer losses by the last
# reason of each lost order (`lost_units_consumer_<reason>`, `routing_trace.LOSS_REASONS`) and the bid-level TTL
# failures split by input stock at routing (`ttl_lost_units_consumer_inputs_short` / `_inputs_ok`).
LOSS_REASONS = ("outage", "no_fit", "displaced", "declined", "dropped", "ttl", "ttl_outage", "never_bid")
LOSS_FIELDS = (*(f"trace_lost_units_consumer_{r}" for r in LOSS_REASONS),
               "trace_ttl_lost_units_consumer_inputs_short", "trace_ttl_lost_units_consumer_inputs_ok")
LEARNED_ROW_FIELDS = ("beyond_k",)  # turn items past the heads' capacity (declined unseen); learned rows only
ROW_FIELDS = ("world", "episode", "replicate", "arm", "horizon", TTL_FIELD, "units", "ordered_units",
              "fulfilled_units", "dead", "flag_dead", "flag_rundown", "flag_starved", "holding_units_per_cycle",
              "demand_digest", "shock_digest", "r_start", "r_end", "consumer_fill_rate", *LOSS_FIELDS)

Reserved = ir.Reserved
JobFn = ir.JobFn
Key = tuple[str, str, str, str, str]  # (world, episode, replicate, arm, order_ttl)


def stage_name(dry_run: bool) -> str:
    return STAGE + (DRY_SUFFIX if dry_run else "")


def screen_stage_name(dry_run: bool) -> str:
    return SCREEN_STAGE + (DRY_SUFFIX if dry_run else "")


def timing_stage(dry_run: bool) -> str:
    return TIMING_STAGE + (DRY_SUFFIX if dry_run else "")


# --- the reserved seeds (D2) ---


def earlier_stages() -> list[str]:
    """Every episode-seed stage played before this read, real and dry: `m6_signal_terms.earlier_stages` (v27's list,
    i.e. M4, M5, every M6 stage, the credit-horizon stages, plus EXP-0137's reading, screening and timing stages) and
    the signal diagnostic's own (`m6-signal-terms`, `m6-signal-terms-timing`; EXP-0138)."""
    from . import m6_signal_terms as st

    own = [s for d in (False, True) for s in st.stage_names(d).values()]
    return list(dict.fromkeys([*st.earlier_stages(), *own]))


@functools.lru_cache(maxsize=1)
def reserved_seeds() -> dict[str, frozenset[int]]:
    """{source: seeds} of D2 (module docstring). EXP-0137's worlds and its stages' seeds on them come with
    `order_es_worlds.reserved_seeds`' `m6_indep` source."""
    from ..eval.registry import M4_RESERVED_INDICES, M4_TRAIN_STREAM
    from ..eval.world_space import episode_seeds, world_seed
    from .m6_credit_horizon import EARLIER_DEPTH
    from .order_es_worlds import reserved_seeds as order_es_reserved

    out = {f"order_es:{k}": frozenset(v) for k, v in order_es_reserved().items() if k != RESERVED_SOURCE}
    out["m4_train_world"] = frozenset(world_seed(M4_TRAIN_STREAM, size, i) for size in SIZES
                                      for i in range(M4_RESERVED_INDICES))
    eps: set[int] = set()
    stages = earlier_stages()
    for w in ir.earlier_worlds():
        for s in stages:
            eps.update(episode_seeds(w, EARLIER_DEPTH, s))
    out["stage_episode"] = frozenset(eps)
    return out


def ttl_read_seeds() -> set[int]:
    """Every world and episode seed of this read (task 1.3's `order_es_worlds.reserved_seeds` source
    `RESERVED_SOURCE`): every pool draw at 12 and 42 with its screening and reading episodes, and the timing LHS with
    its timing episodes. Seeds only (no reserved set, no rho)."""
    from ..eval.world_space import episode_seeds, sample_worlds

    out: set[int] = set()
    timing = {s: TIMING_POOL for s in SIZES}
    for atlas, stages, pools, n in ((ATLAS_NAME, (STAGE, SCREEN_STAGE), POOL, EPISODES_PER_WORLD),
                                    (TIMING_ATLAS, (TIMING_STAGE,), timing, TIMING_EPISODES)):
        for size, k in pools.items():
            for p in sample_worlds(atlas, size, k):
                out.add(int(p.seed))
                for st in stages:
                    out.update(int(e) for e in episode_seeds(p.world_id, n, st))
    return out


# --- the pools and the screen at TTL 2 (D2) ---


def build_pools(*, dry_run: bool = False, pools: Mapping[int, int] | None = None, reserved: Reserved | None = None,
                shock_window: Sequence[int] | None = None, episodes: int = EPISODES_PER_WORLD
                ) -> dict[int, list[ir.Draw]]:
    """Both sizes' pools under `ATLAS_NAME`, 12 then 42, sharing the duplicate check (`m6_indep_read.draws`)."""
    pools = POOL if pools is None else pools
    reserved = reserved_seeds() if reserved is None else reserved
    seen: set[int] = set()
    return {s: ir.draws(s, pool=pools[s], reserved=reserved, seen=seen, dry_run=dry_run, shock_window=shock_window,
                        atlas=ATLAS_NAME, stage=stage_name(dry_run), episodes=episodes,
                        screen_stage=screen_stage_name(dry_run))
            for s in sorted(pools)}


def at_screen_ttl(play: ir.Player) -> ir.Player:
    """The screen's player: every screening job at `order_ttl` 2 (the default rule; D2)."""

    def run(jobs: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
        return play([{**j, TTL_FIELD: SCREEN_TTL} for j in jobs])

    return run


def screen_ttl_problems(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """The selection reads TTL-2 screening rows only: a screening row (failure rows too) of another TTL -> invalid."""
    bad = sorted(ir.job_key(r) for r in rows if str(r.get(TTL_FIELD)) != str(SCREEN_TTL))
    return [f"{len(bad)} screening rows are not at TTL {SCREEN_TTL}, e.g. {bad[:3]}"] if bad else []


def selection_inputs(*, dry_run: bool, pools: Mapping[int, int], horizons: Mapping[int, int],
                     targets: Mapping[int, int], floors: Mapping[int, int], reserved: Reserved,
                     shock_window: Sequence[int] | None, episodes: int) -> dict[str, Any]:
    from ..eval.atlas import SATURATION_FILL as ATLAS_SATURATION
    from ..eval.world_space import GENERATOR_VERSION

    if ATLAS_SATURATION != ir.SATURATION_FILL:
        raise ValueError(f"atlas saturation fill {ATLAS_SATURATION} != {ir.SATURATION_FILL}")
    return {"atlas_name": ATLAS_NAME, "generator_version": GENERATOR_VERSION, "stage": stage_name(dry_run),
            "screen_stage": screen_stage_name(dry_run), "screen_ttl": SCREEN_TTL, "ttls": list(TTLS),
            "dry_run": dry_run, "pool": {str(s): int(n) for s, n in pools.items()},
            "target": {str(s): int(n) for s, n in targets.items()},
            "floor": {str(s): int(n) for s, n in floors.items()},
            "horizon": {str(s): int(n) for s, n in horizons.items()},
            "episodes_per_world": int(episodes), "replicates": list(REPLICATES),
            "shock_window": None if shock_window is None else list(shock_window),
            "filters": [f"measured rho > {ir.RHO_LOADED} (offline)",
                        f"the bar alive on every screening episode at replicates 0 and 1, at TTL {SCREEN_TTL}",
                        f"the bar's fill on the screening episodes at TTL {SCREEN_TTL} < {ir.SATURATION_FILL}"],
            "selection_rows": f"the bar's screening episodes at TTL {SCREEN_TTL} only; never reading rows (D2)",
            "bar": "k5_rf5 + MWWk: m6_imitation.side_effect_job(kind='monitor_base'), EXP-0131's base path",
            "reserved": {"sources": {k: len(v) for k, v in sorted(reserved.items())},
                         "sha256": ir.reserved_digest(reserved)}}


def selection_doc(sels: Mapping[int, ir.Selection], pools: Mapping[int, Sequence[ir.Draw]],
                  rows: Sequence[Mapping[str, str]], inputs: Mapping[str, Any]) -> dict[str, Any]:
    """`m6_indep_read.selection_doc` under this read's format, content-hashed again."""
    doc = ir.selection_doc(sels, pools, rows, inputs)
    doc["format"] = SELECTION_FORMAT
    doc["content_hash"] = ir.content_hash(doc)
    return doc


def load_selection(path: str | Path, sha256: str | None = None) -> dict[str, Any]:
    """A selection file of this read whose content hash (and, given, file SHA-256) verifies; refuses otherwise."""
    p = Path(path)
    raw = p.read_bytes()
    if sha256 is not None and hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"{p}: file SHA-256 differs from the recorded {sha256}")
    doc = json.loads(raw)
    if doc.get("format") != SELECTION_FORMAT or doc.get("content_hash") != ir.content_hash(doc):
        raise ValueError(f"{p}: not a verified {SELECTION_FORMAT} file")
    return doc


def run_screen(out_dir: str | Path, play: ir.Player, *, dry_run: bool = False,
               pools: Mapping[int, int] | None = None, horizons: Mapping[int, int] | None = None,
               targets: Mapping[int, int] | None = None, floors: Mapping[int, int] | None = None,
               reserved: Reserved | None = None, shock_window: Sequence[int] | None = None,
               rows: Sequence[Mapping[str, str]] = (), wave_min: int = 0,
               on_wave: Callable[[list[dict[str, str]]], None] | None = None,
               episodes: int = EPISODES_PER_WORLD) -> tuple[dict[str, Any], str, list[dict[str, str]]]:
    """The bar screen at TTL 2 end to end: pools, waves (`m6_indep_read.screen`), `selection.json` -> (doc, file
    SHA-256, screening rows). A screening row of another TTL makes the doc's exit status invalid."""
    pools = POOL if pools is None else pools
    horizons = HORIZONS if horizons is None else horizons
    targets = TARGET if targets is None else targets
    floors = FLOOR if floors is None else floors
    reserved = reserved_seeds() if reserved is None else reserved
    pd = build_pools(dry_run=dry_run, pools=pools, reserved=reserved, shock_window=shock_window, episodes=episodes)
    sels, have = ir.screen(pd, at_screen_ttl(play), rows=rows, horizons=horizons, targets=targets, floors=floors,
                           wave_min=wave_min, on_wave=on_wave, stage=screen_stage_name(dry_run))
    bad = screen_ttl_problems(have)
    if bad:
        for sel in sels.values():
            sel.status, sel.reason = ir.INVALID, bad[0]
    inputs = selection_inputs(dry_run=dry_run, pools=pools, horizons=horizons, targets=targets, floors=floors,
                              reserved=reserved, shock_window=shock_window, episodes=episodes)
    doc = selection_doc(sels, pd, have, inputs)
    return doc, ir.write_selection(out_dir, doc), have


# --- the plan and the reading jobs (D1, D2) ---


@dataclass
class Plan:
    """What the read plays per size: the TTLs (TTL 3 at 42 may be cut) and how many kept worlds (the first in index
    order). Both arms always."""

    ttls: dict[int, list[int]]
    worlds: dict[int, int]

    def to_dict(self) -> dict[str, Any]:
        return {"ttls": {str(s): list(t) for s, t in sorted(self.ttls.items())},
                "worlds": {str(s): int(n) for s, n in sorted(self.worlds.items())}}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Plan":
        return cls({int(s): [int(x) for x in t] for s, t in d["ttls"].items()},
                   {int(s): int(n) for s, n in d["worlds"].items()})


def default_plan() -> Plan:
    return Plan({s: list(TTLS) for s in SIZES}, dict(TARGET))


def plan_problems(plan: Plan, sizes: Sequence[int] = SIZES, dry_run: bool = False) -> list[str]:
    """A real plan is one the size rule can give (sizing.md items 3-5): every TTL at 12, TTL 2 and 4 at 42 (only TTL 3
    at 42 may be cut), and FLOOR <= worlds <= TARGET at each size. A dry run may play a subset of the registered TTLs
    on any number of worlds."""
    p = []
    for s in sizes:
        t = plan.ttls.get(s, [])
        if not t or set(t) - set(TTLS) or len(set(t)) != len(t):
            p.append(f"the plan's TTLs at {s} are not distinct registered TTLs: {t}")
            continue
        if dry_run:
            continue
        need = set(TTLS) if s == 12 else {2, 4}  # SIZE_CUTS cuts TTL 3 at 42 only
        if not need <= set(t):
            p.append(f"the plan drops TTL {sorted(need - set(t))} at {s} (never cut)")
        n = plan.worlds.get(s)
        if n is None or not FLOOR[s] <= n <= TARGET[s]:
            p.append(f"the plan's worlds at {s} ({n}) are outside floor {FLOOR[s]} .. target {TARGET[s]}")
    return p


def sizes_problems(sizes_doc: Mapping[str, Any]) -> list[str]:
    """A real sizes.json must be what the size rule gives on the timing it embeds (as v28's run re-derives its sizes):
    the rule re-run on `timing` and `billed_so_far` must give the same `run` and `plan`."""
    timing = sizes_doc.get("timing")
    if not isinstance(timing, Mapping) or "billed_so_far" not in sizes_doc:
        return ["--sizes embeds no timing (re-run --mode size)"]
    p = []
    if timing.get("format") != TIMING_FORMAT or timing.get("dry_run") is not False:
        p.append("--sizes embeds a timing that is not a real timing.json (a dry run, or another format)")
    if PREREG_V29_SHA256 is None or timing.get("prereg") != PREREG_V29_SHA256:
        p.append("--sizes embeds a timing not timed under the pinned v29")
    if sizes_doc.get("timing_sha256") != hashlib.sha256(timing_text(timing).encode()).hexdigest():
        p.append("--sizes: the embedded timing's SHA-256 differs from the recorded timing_sha256")
    if p:
        return p
    try:
        again = size_rule(timing, float(sizes_doc["billed_so_far"]))
    except (ValueError, KeyError) as exc:
        return [f"--sizes: the size rule does not re-derive on its timing ({exc})"]
    diff = [k for k in ("run", "plan") if again[k] != sizes_doc.get(k)]
    return [f"--sizes differs from the size rule re-derived on its timing in {diff}"] if diff else []


def timing_text(doc: Mapping[str, Any]) -> str:
    """timing.json's bytes (run_timing writes them; `sizes_problems` re-hashes the embedded copy)."""
    return json.dumps(doc, indent=1, sort_keys=True) + "\n"


def key(r: Mapping[str, Any]) -> Key:
    """(world, episode, replicate, arm, order_ttl); a failure row carries the arm as its `subject`."""
    return (*ir.job_key(r), str(r.get(TTL_FIELD)))


def ttl_jobs(entry: Mapping[str, Any], ttls: Sequence[int], horizon: int, turn_models: str, start_models: str,
             stage: str) -> list[dict[str, Any]]:
    """The reading jobs on one kept world: per TTL, `m6_indep_read.learned_jobs` (both arms, every reading episode ×
    replicate, the same jobs but for `order_ttl`), longest TTL first."""
    base = ir.learned_jobs(entry, list(ARMS), horizon, turn_models, start_models, stage)
    return [{**j, TTL_FIELD: int(t)} for t in sorted(ttls, reverse=True) for j in base]


def read_entries(doc: Mapping[str, Any], plan: Plan) -> dict[int, list[dict[str, Any]]]:
    return {s: ir.kept_entries(doc, s)[:plan.worlds[s]] for s in plan.worlds}


def read_jobs(selection_path: str | Path, selection_sha256: str, plan: Plan, horizons: Mapping[int, int],
              turn_models: str, start_models: str) -> list[dict[str, Any]]:
    """Every reading job, built only from a selection file whose SHA-256 was recorded and whose screen ended with
    exit 0. Longest first (42, then 12)."""
    if not selection_sha256:
        raise ValueError("no recorded selection SHA-256: reading jobs are built only from the hashed selection")
    doc = load_selection(selection_path, selection_sha256)
    if doc.get("exit_status") != 0:
        raise ValueError(f"the selection ended with exit {doc.get('exit_status')}: no reading job")
    stage = str(doc["inputs"]["stage"])
    return [j for s, es in sorted(read_entries(doc, plan).items(), reverse=True) for e in es
            for j in ttl_jobs(e, plan.ttls[s], horizons[s], turn_models, start_models, stage)]


def expected_keys(doc: Mapping[str, Any], plan: Plan) -> dict[Key, int]:
    """{job key: horizon} of every reading row the read must hold (run and recompute alike)."""
    hz = {int(s): int(h) for s, h in doc["inputs"]["horizon"].items()}
    out: dict[Key, int] = {}
    for s, es in read_entries(doc, plan).items():
        for e in es:
            out.update({key(j): hz[s] for j in ttl_jobs(e, plan.ttls[s], hz[s], "", "", "")})
    return out


# --- one job ---


def play_ttl_job(job: Mapping[str, Any]) -> dict[str, str]:
    """`m6_indep_read.play_job` (EXP-0137's arms and rows) on the world rebuilt at `job["order_ttl"]`, after checking
    that the configuration the job path builds carries that TTL."""
    from ..eval.contract import job_failure
    from ..eval.routing_audit import job_config

    try:
        ttl = job_config(job).ttl
        if ttl != int(job[TTL_FIELD]):
            raise RuntimeError(f"the job's world has TTL {ttl}, the job {job[TTL_FIELD]}")
    except Exception as exc:  # noqa: BLE001 - the job's failure row; the run is then invalid
        return job_failure(job, exc).to_dict()
    return ir.play_job(job)


def _stamped(fn: JobFn, job: Mapping[str, Any]) -> dict[str, str]:
    """A job's row with its `order_ttl` (failure rows too), whatever `fn` returns."""
    return {**fn(job), TTL_FIELD: str(job[TTL_FIELD])}


# --- validity (D3) ---


def digest_problems(rows: Sequence[Mapping[str, str]]) -> list[str]:
    """Every arm, TTL and replicate of a world-episode played the same demand and shock schedule (D3)."""
    seen: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for r in rows:
        if not ir.is_failure(r):
            seen.setdefault((str(r["world"]), str(r["episode"])), set()).add(
                (str(r.get("demand_digest")), str(r.get("shock_digest"))))
    bad = sorted(k for k, v in seen.items() if len(v) > 1)
    return ([f"demand or shock digests differ across the arms, TTLs or replicates on {len(bad)} world-episodes, "
             f"e.g. {bad[:3]}"] if bad else [])


def rows_problems(rows: Sequence[Mapping[str, str]], expected: Mapping[Key, int]) -> list[str]:
    """A failed job, a duplicate / foreign / missing row, a row of another horizon or lacking a registered field, a
    digest difference: any makes the read `invalid` (exit 2)."""
    p: list[str] = []
    fails = sorted(key(r) for r in rows if ir.is_failure(r))
    if fails:
        p.append(f"{len(fails)} failed jobs, e.g. {fails[:3]}")
    keys = [key(r) for r in rows]
    if len(set(keys)) != len(keys):
        p.append(f"{len(keys) - len(set(keys))} duplicate rows")
    if set(keys) - set(expected):
        p.append(f"{len(set(keys) - set(expected))} rows are not jobs of this read, e.g. "
                 f"{sorted(set(keys) - set(expected))[:3]}")
    if set(expected) - set(keys):
        p.append(f"{len(set(expected) - set(keys))} jobs have no row, e.g. {sorted(set(expected) - set(keys))[:3]}")
    played = [r for r in rows if not ir.is_failure(r)]
    hz = [k for r in played if (k := key(r)) in expected and str(r.get("horizon")) != str(expected[k])]
    if hz:
        p.append(f"{len(hz)} rows of another horizon, e.g. {hz[:3]}")
    lacking = sorted({f for r in played for f in (*ROW_FIELDS, *(LEARNED_ROW_FIELDS if r.get("arm") == DECIDING
                                                                  else ())) if r.get(f) in (None, "")})
    if lacking:
        p.append(f"rows lack registered fields {lacking[:5]}")
    return p + digest_problems(rows)


def read_problems(rows: Sequence[Mapping[str, Any]], doc: Mapping[str, Any], plan: Plan,
                  lock: Mapping[str, Any]) -> list[str]:
    return (rows_problems(rows, expected_keys(doc, plan)) + ir.stage_problems(rows, doc)
            + ir.lock_order_problems(lock, rows))


# --- refusals ---


def prereg_problems() -> list[str]:
    """A real run needs the pinned v29 (task 1.3 freezes it and adds the rebuilt-document comparison)."""
    from ..eval.provenance import sha256_file

    if PREREG_V29_SHA256 is None:
        return ["no pinned m6_prereg_v29.json (task 1.3: freeze and pin it)"]
    if not PREREG_V29_PATH.exists() or sha256_file(str(PREREG_V29_PATH)) != PREREG_V29_SHA256:
        return ["m6_prereg_v29.json does not match its pinned SHA-256"]
    return []


def checkpoint_problems(turn_models: str | None, start_models: str | None) -> list[str]:
    from ..eval.provenance import sha256_file

    p = []
    for name, path, want in (("--turn-models", turn_models, TURN_MODELS_SHA256),
                             ("--start-models", start_models, START_MODELS_SHA256)):
        if not path or not Path(path).exists():
            p.append(f"{name} missing")
        elif sha256_file(str(path)) != want:
            p.append(f"{name} SHA-256 differs from the registered {want[:12]}…")
    return p


# --- the readings (task 1.2; design.md D4, D5) ---
#
# Everything deciding is in `readings` (per size: the price per stack and T, the edge per T and the edge reading);
# every other table (fills, side effects, lost-unit classes, holding, per-world tables, the gain by rho tercile and
# regime, the consistency note, D6's leads-to) is computed from the same rows and never enters a reading. Edge rules
# (notes/1.2.md): strict / inclusive bounds as EXP-0137 (`gains` p > floor, `level` |p| <= floor, `loses` p < -floor;
# the edge by `m6_indep_read.arm_reading`: better g > floor, parity g >= -floor, guards `<=` the bar's); fewer than 2
# worlds -> `undefined`; a T not in the plan -> `cut`; the edge reading with a T cut and no played T short ->
# `undetermined_ttl_cut` (D4 reads `holds` only "at both T"; director ruling 2026-11-28, notes/user-decisions.md).

GAINS, LEVEL, LOSES = "gains", "level", "loses"
HOLDS, ERODES = "holds", "erodes"
BETTER, PARITY, SHORT = ir.BETTER, ir.PARITY, ir.SHORT
CUT = ir.CUT  # a TTL the plan does not play at this size (the size rule's TTL-3 cut at 42, or a dry-run filter)
UNDEFINED = ir.UNDEFINED  # fewer than 2 worlds: no SE, no floor (impossible in a real run: floors 36 / 16)
NOT_PLAYED = ir.NOT_PLAYED  # a size a dry run did not play
UNDETERMINED_CUT = "undetermined_ttl_cut"  # no played T short, but a T cut: D4's "at both T" cannot be read
PRICE_TTLS = (3, 4)  # D4: p(T) and g(T) for T = 3 and 4 against / at TTL 2's companions
STACKS = ARMS  # D4 item 1: the price per stack, the bar's too
READ_AXES = ("rho_tercile", "regime")  # D4: the gain by rho tercile and regime (reported)
EXP0137_GAP = {12: {"g": 478.7, "bar_units": 3551.0, "relative": 0.135},  # EXP-0137 RESULT.md (D3's note)
               42: {"g": 2785.5, "bar_units": 31358.0, "relative": 0.089}}
ORDER_LOSS_FIELDS = {r: f"trace_lost_units_consumer_{r}" for r in LOSS_REASONS}  # order units by last reason
BID_TTL_FIELDS = {"inputs_short": "trace_ttl_lost_units_consumer_inputs_short",  # failed-bid units at TTL
                  "inputs_ok": "trace_ttl_lost_units_consumer_inputs_ok"}
D4_LOSS_CLASSES = {"expired_inputs_short": ("bid", "inputs_short"), "expired_inputs_ok": ("bid", "inputs_ok"),
                   "displaced": ("order", "displaced"), "no_fit": ("order", "no_fit")}
LOSS_NOTE = ("Two bases, never added: `order` = consumer order units lost, by the last reason of each lost order "
             "(routing_trace.LOSS_REASONS; `ttl` = order units whose last reason was the TTL); `bid` = failed-bid "
             "units at the TTL, split by input stock at routing (inputs short / ok). D4's four classes: expired with "
             "inputs short / ok = bid.inputs_short / bid.inputs_ok, displaced = order.displaced, no fit = "
             "order.no_fit.")
PRICE_RULE = ("design.md D4 item 1, per size, stack and T in (3, 4): p(T) = mean over worlds of (units at TTL T - "
              "units at TTL 2), each world = mean over its 2 episodes x 2 replicates; floor = 3 x SE of the per-world "
              "differences; gains p > floor, level |p| <= floor, loses p < -floor; share = p / (mean over worlds of "
              "TTL-2 units); fewer than 2 worlds -> undefined; a TTL not played -> cut.")
EDGE_RULE = ("design.md D4 item 2, per size and T in (3, 4): g(T) = mean over worlds of (f40_v15 - k5_rf5 + MWWk) "
             "units at TTL T, read by EXP-0137's rule (m6_indep_read.arm_reading: better g > floor and every guard, "
             "parity g >= -floor and every guard, short otherwise, failed clauses named; guards deaths, run-down "
             "share, starvation share not above the bar's at the same TTL). Per size: holds if g reads parity or "
             "better at both T; erodes if g reads short at a played T (the T, g, floor and failed clauses named); "
             "undefined below 2 worlds; undetermined_ttl_cut if a T was cut and no played T reads short.")
REPORTED = ("Reported, never deciding: g at TTL 2 and the consistency note against EXP-0137; side effects per stack "
            "and T against the same stack at TTL 2; fill rates; lost consumer units per class; holding; per-world "
            "tables; the gain by rho tercile and regime.")
NOT_REBUILT = ("Neither stack was rebuilt for TTL 3 or 4. The learned stack (F40 + v15 turn heads with EXP-0100's "
               "orderer) was trained at TTL 2 and reads each order's remaining lifetime and each reservation's "
               "remaining wait raw, so at TTL 3 and 4 it sees values it never saw in training; the bar (k5_rf5 + "
               "MWWk) keeps the buffer k = 5 chosen by a sweep at TTL 2. Each price is what the longer TTL gives "
               "these stacks without re-tuning or retraining, not the outcome of adopting the new value: a stack "
               "rebuilt for it could gain more or less (design.md D5). An `erodes` is not a failure of M6's result, "
               "which is confirmed at TTL 2 (EXP-0137); it says the stack would need retraining after a rule change.")
D6 = {"gains_holds": "The learned stack gains clearly and the edge holds: the TTL is the larger remaining lever. "
                     "Whether to change the world rule is the user's decision; adopting it would need an ADR, new "
                     "gate inputs, and imitation plus RL repeated at the new value.",
      "level": "The learned stack's price is level: today's stacks already recover what a longer TTL gave in "
               "EXP-0075. The remaining loss is lead time, and the open thread is input buying (the shift test "
               "proposed after EXP-0138).",
      "erodes": "The edge erodes: recorded as a property of the learned stack for any later rule change.",
      "undetermined_ttl_cut": "The edge reads undetermined_ttl_cut: the edge at this size is known at TTL 4 only. It "
                              "licenses nothing more than the TTL-4 reading does.",
      "side_effects": "More run-down or deaths at a longer TTL: reported next to the gain, as part of the price.",
      "uncovered": "D6 names no consequence for this outcome: reported to the director thread as it is."}


def ttl_rows(rows: Sequence[Mapping[str, str]], ttl: int) -> list[Mapping[str, str]]:
    return [r for r in rows if str(r.get(TTL_FIELD)) == str(ttl)]


def price_reading(stats: Mapping[str, Any]) -> str:
    """D4 item 1's bounds: strict for gains / loses, inclusive for level."""
    p, floor = stats["p"], stats["floor"]
    if floor is None or p is None:
        return UNDEFINED
    return GAINS if p > floor else LOSES if p < -floor else LEVEL


def price(units: Mapping[int, Mapping[str, Mapping[str, float]]], stack: str, t: int) -> dict[str, Any]:
    """p(T) for one stack: the world-paired mean of units at T minus units at TTL 2, floor, reading, share."""
    diffs = {w: units[t][w][stack] - units[2][w][stack] for w in units[2]
             if stack in units[2][w] and stack in units.get(t, {}).get(w, {})}
    st = ir.gap_stats(diffs)
    base = ir.mean_se([units[2][w][stack] for w in diffs])[0]
    out = {"p": st["g"], "se": st["se"], "floor": st["floor"], "worlds": st["worlds"], "ttl2_units": base,
           "share_of_ttl2": None if st["g"] is None or not base else st["g"] / base}
    return {**out, "reading": price_reading(out), "diffs": diffs}


def edge_reading(edges: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """Per size from the edge at T = 3, 4: erodes (a played T short) > undefined > undetermined_ttl_cut > holds."""
    short = [{"ttl": t, "g": e["g"], "floor": e["floor"], "clauses": list(e["failed"])}
             for t, e in sorted(edges.items()) if e["reading"] == SHORT]
    if short:
        return {"reading": ERODES, "failed": short}
    if any(e["reading"] == UNDEFINED for e in edges.values()):
        return {"reading": UNDEFINED, "failed": ["floor undefined: fewer than 2 worlds"]}
    cut = [t for t, e in sorted(edges.items()) if e["reading"] == CUT]
    if cut:
        return {"reading": UNDETERMINED_CUT, "failed": [],
                "note": f"TTL {cut} not played: D4 reads holds only at both T (director ruling, 2026-11-28)"}
    return {"reading": HOLDS, "failed": []}


def side_effects(flags: Mapping[int, Mapping[str, Any]], stack: str, t: int) -> dict[str, Any]:
    """D4 item 3 (reported): deaths, run-down share, starvation share and holding at T against TTL 2, same stack."""
    a, b = flags[t], flags[2]
    out: dict[str, Any] = {"ttl": t, "stack": stack}
    for c in ("deaths", "rundown_share", "starvation_share", "holding_units_per_cycle"):
        out[c], out[f"{c}_ttl2"] = a[c], b[c]
        out[f"{c}_delta"] = None if a[c] is None or b[c] is None else a[c] - b[c]
    out["above_ttl2"] = [c for c in ("deaths", "rundown_share", "starvation_share") if (a[c] or 0) > (b[c] or 0)]
    return out


def fill_rate(rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """Pooled over the rows: Σ fulfilled / Σ ordered consumer units (the gate's fill), with both sums."""
    o = sum(float(r["ordered_units"]) for r in rows)
    f = sum(float(r["fulfilled_units"]) for r in rows)
    return {"rows": len(rows), "ordered_units": o, "fulfilled_units": f, "fill": f / o if o else None}


def loss_classes(rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """Lost consumer units per class (reported), mean per episode row, the two bases apart (LOSS_NOTE)."""
    n = len(rows)

    def mean(f: str) -> float | None:
        return sum(float(r[f]) for r in rows) / n if n else None

    order = {k: mean(f) for k, f in ORDER_LOSS_FIELDS.items()}
    bid = {k: mean(f) for k, f in BID_TTL_FIELDS.items()}
    tot_o = sum(v for v in order.values() if v is not None) if n else None
    tot_b = sum(v for v in bid.values() if v is not None) if n else None
    return {"rows": n, "order": order, "order_total": tot_o, "bid_ttl": bid, "bid_ttl_total": tot_b,
            "order_share": {k: (v / tot_o if tot_o else None) for k, v in order.items()},
            "d4": {c: (bid if base == "bid" else order)[k] for c, (base, k) in D4_LOSS_CLASSES.items()}}


def size_reading(rows: Sequence[Mapping[str, str]], doc: Mapping[str, Any], plan: Plan, size: int
                 ) -> dict[str, Any]:
    """D4 at one size from the rows of its read worlds: the deciding readings and every reported table."""
    from .producer_read import _flags

    entries = read_entries(doc, plan)[size]
    worlds = [str(e["id"]) for e in entries]
    ws = set(worlds)
    rows = [r for r in rows if str(r["world"]) in ws]
    sdoc = doc["sizes"][str(size)]
    played = [t for t in TTLS if t in plan.ttls[size]]
    by_t = {t: ttl_rows(rows, t) for t in played}
    units = {t: ir.world_means(by_t[t], worlds) for t in played}
    flags = {t: {a: _flags(by_t[t], a, ws) for a in STACKS} for t in played}
    # 1. the price per stack and T (deciding)
    prices: dict[str, dict[str, Any]] = {}
    for a in STACKS:
        prices[a] = {}
        for t in PRICE_TTLS:
            if t in played and 2 in played:
                prices[a][str(t)] = price(units, a, t)
            else:
                prices[a][str(t)] = {"reading": CUT, "note": f"TTL {t if t not in played else 2} not in the plan"}
    # 2. the edge per T (T = 3, 4 deciding; TTL 2 reported) and per size
    edges: dict[int, dict[str, Any]] = {}
    gaps: dict[int, dict[str, float]] = {}
    for t in TTLS:
        if t not in played:
            edges[t] = {"reading": CUT, "failed": [], "note": f"TTL {t} not in the plan"}
            continue
        gaps[t] = ir.paired_gaps(units[t], DECIDING, BAR)
        edges[t] = ir.arm_reading(ir.gap_stats(gaps[t]), flags[t][DECIDING], flags[t][BAR])
    edge = edge_reading({t: edges[t] for t in PRICE_TTLS})
    # reported tables
    consistency: dict[str, Any] = {"note": "a note, not a gate: the worlds differ (design.md D3)",
                                   "exp0137": EXP0137_GAP[size]}
    if 2 in played:
        bar2 = ir.mean_se([units[2][w][BAR] for w in worlds if BAR in units[2][w]])[0]
        g2 = edges[2]["g"]
        consistency.update({"g_ttl2": g2, "bar_units_ttl2": bar2,
                            "relative_ttl2": None if g2 is None or not bar2 else g2 / bar2})
    rho = {w["world"]: float(w["rho"]) for w in sdoc["worlds"] if w["world"] in ws}
    terc, bounds = ir.rho_terciles(rho)
    axes = {str(e["id"]): {**ir.world_axes(e), "rho_tercile": terc[str(e["id"])]} for e in entries}
    gain_cells = {a: {t: {ax: c for ax, c in ir.axis_cells(p["diffs"], axes).items() if ax in READ_AXES}
                      for t, p in prices[a].items() if "diffs" in p} for a in STACKS}
    per_world = [{"world": w, "rho": rho[w], **{ax: axes[w][ax] for ax in READ_AXES},
                  "units": {a: {str(t): units[t][w].get(a) for t in played} for a in STACKS},
                  "price": {a: {t: p["diffs"].get(w) for t, p in prices[a].items() if "diffs" in p} for a in STACKS},
                  "edge": {str(t): gaps[t].get(w) for t in gaps},
                  "deaths": {a: {str(t): sum(r["dead"] in ("true", "True") for r in by_t[t]
                                             if r["arm"] == a and r["world"] == w) for t in played} for a in STACKS}}
                 for w in worlds]
    reduced = []
    target = int(doc["inputs"]["target"][str(size)])
    if plan.worlds[size] < target:
        reduced.append(f"the size rule plays {plan.worlds[size]} of the target {target}")
    if len(worlds) < plan.worlds[size]:
        reduced.append(f"the selection kept {len(worlds)} ({sdoc['status']}: {sdoc['reason']})")
    return {"worlds": worlds, "n_worlds": len(worlds), "target": target, "planned": plan.worlds[size],
            "ttls": played, "selection_status": sdoc["status"], "reduced": reduced,
            "price": {a: {t: {k: v for k, v in p.items() if k != "diffs"} for t, p in prices[a].items()}
                      for a in STACKS},
            "edge": {str(t): e for t, e in edges.items()}, "edge_reading": edge,
            "side_effects": {a: {str(t): side_effects({tt: flags[tt][a] for tt in played}, a, t)
                                 for t in PRICE_TTLS if t in played and 2 in played} for a in STACKS},
            "fill": {a: {str(t): fill_rate([r for r in by_t[t] if r["arm"] == a]) for t in played} for a in STACKS},
            "loss_classes": {a: {str(t): loss_classes([r for r in by_t[t] if r["arm"] == a]) for t in played}
                             for a in STACKS},
            "holding": {a: {str(t): flags[t][a]["holding_units_per_cycle"] for t in played} for a in STACKS},
            "flags": {a: {str(t): {k: v for k, v in flags[t][a].items() if k != "loss_classes"} for t in played}
                      for a in STACKS},
            "consistency": consistency,
            "gain_by_axis": {"rho_tercile_upper": bounds, "cells": gain_cells},
            "per_world": per_world}


def leads_to(per: Mapping[int, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """D6 (not tasked, never deciding): per size the consequences the readings point to."""
    out = []
    for s, ps in sorted(per.items()):
        e = ps["edge_reading"]["reading"]
        lp = {t: ps["price"][DECIDING][str(t)]["reading"] for t in PRICE_TTLS}
        cases = []
        if e == ERODES:
            cases.append("erodes")
        if e == UNDETERMINED_CUT:
            cases.append("undetermined_ttl_cut")
        if e == HOLDS and GAINS in lp.values():
            cases.append("gains_holds")
        if LEVEL in lp.values():
            cases.append("level")
        if any(se["above_ttl2"] for a in STACKS for se in ps["side_effects"][a].values()
               if set(se["above_ttl2"]) & {"deaths", "rundown_share"}):
            cases.append("side_effects")
        if not cases or LOSES in lp.values() or (GAINS in lp.values() and e not in (HOLDS, ERODES, UNDETERMINED_CUT)):
            cases.append("uncovered")
        out += [{"size": s, "case": c, "learned_price": {str(t): r for t, r in lp.items()}, "edge": e,
                 "text": D6[c]} for c in dict.fromkeys(cases)]
    return out


def build_reading(rows: Sequence[Mapping[str, str]], doc: Mapping[str, Any], plan: Plan) -> dict[str, Any]:
    """D4 per size (called only with complete, valid rows): `readings` holds every deciding reading; the rest is
    reported."""
    per = {s: size_reading(rows, doc, plan, s) for s in SIZES if s in plan.worlds}
    readings: dict[str, Any] = {}
    for s in SIZES:
        if s not in per:
            readings[str(s)] = {"price": {a: {str(t): NOT_PLAYED for t in PRICE_TTLS} for a in STACKS},
                                "edge": {str(t): NOT_PLAYED for t in PRICE_TTLS}, "edge_reading": NOT_PLAYED}
            continue
        ps = per[s]
        readings[str(s)] = {"price": {a: {str(t): ps["price"][a][str(t)]["reading"] for t in PRICE_TTLS}
                                      for a in STACKS},
                            "edge": {str(t): ps["edge"][str(t)]["reading"] for t in PRICE_TTLS},
                            "edge_reading": ps["edge_reading"]["reading"]}
    return {"rule": {"price": PRICE_RULE, "edge": EDGE_RULE, "reported": REPORTED}, "deciding_arm": DECIDING,
            "readings": readings,
            "edge_failed": {str(s): per[s]["edge_reading"]["failed"] for s in per},
            "not_rebuilt": NOT_REBUILT, "loss_note": LOSS_NOTE,
            "per_size": {str(s): v for s, v in per.items()}, "leads_to": leads_to(per)}


def reading_doc(run_pins: Mapping[str, Any], problems: Sequence[str], doc: Mapping[str, Any] | None, plan: Plan,
                rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    dry = bool(run_pins["dry_run"])
    base = {"dry_run": dry, "not_a_reading": dry, "note": "dry run: not a reading" if dry else None,
            "source_commit": run_pins["source_commit"], "prereg": run_pins["prereg"],
            "selection_content_hash": None if doc is None else doc.get("content_hash"),
            "plan": plan.to_dict(), "rows": len(rows)}
    if problems:
        return {**base, "reading": INVALID, "invalid": list(problems)}
    assert doc is not None
    return {**base, "invalid": [], **build_reading(rows, doc, plan)}


# --- RESULT.md skeleton ---

RESULT_MARKER = ("<!-- m6_ttl_read skeleton: the driver rewrites this file while this line is here; delete the line "
                 "once you edit it -->")
_fmt = ir._fmt


def _sized(d: Mapping[str, Any]) -> list[tuple[str, Any]]:
    return sorted(d.items(), key=lambda kv: int(kv[0]))


def result_skeleton(reading: Mapping[str, Any], doc: Mapping[str, Any] | None) -> str:
    """`RESULT.md`: the numbers task 3.1's plain-language write-up needs, TODO slots, and D5's statement (fixed)."""
    L = [RESULT_MARKER, "# EXP-NNNN: the TTL's price for the learned stack and the bar (add-ttl-price-read)", ""]
    if reading.get("dry_run"):
        L += ["**Dry run: not a reading.**", ""]
    L += ["## Question", "", "What does each stack (F40 + v15 turn heads; the bar k5_rf5 + MWWk) gain at order TTL 3 "
          "and 4 over TTL 2 on the same fresh worlds, and does the learned stack keep its edge over the bar "
          "(design.md D4)?", "", "## Result (plain English)", "", NOT_REBUILT, "", "TODO (task 3.1).", ""]
    if reading.get("reading") == INVALID:
        return "\n".join(L + ["## Reading", "", "**invalid**: no reading.", "",
                              *[f"- {p}" for p in reading["invalid"]], ""])
    per = reading["per_size"]
    L += ["## Price of the TTL (deciding: D4 item 1)", "",
          "| size | stack | T | reading | p(T) | SE | floor | share of TTL-2 units | worlds |",
          "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for s, ps in _sized(per):
        for a in STACKS:
            for t, p in _sized(ps["price"][a]):
                L.append(f"| {s} | {a} | {t} | {p['reading']} | {_fmt(p.get('p'))} | {_fmt(p.get('se'))} | "
                         f"{_fmt(p.get('floor'))} | {_fmt(p.get('share_of_ttl2'), 3)} | {p.get('worlds', '–')} |")
    L += ["", "`level` = no gain beyond the floor, not a gain of zero (the floor at 42 producers is wide: design.md "
          "Risks)."]
    L += ["", "## Edge under the rule (deciding: D4 item 2)", "",
          "| size | TTL | reading | g | SE | floor | deaths (bar) | run-down share (bar) | starvation share (bar) | "
          "failed |", "|---|---|---|---:|---:|---:|---|---|---|---|"]
    for s, ps in _sized(per):
        for t, e in _sized(ps["edge"]):
            if e["reading"] == CUT:
                L.append(f"| {s} | {t} | cut | | | | | | | |")
                continue
            L.append(f"| {s} | {t}{' (reported)' if t == '2' else ''} | {e['reading']} | {_fmt(e['g'])} | "
                     f"{_fmt(e['se'])} | {_fmt(e['floor'])} | {e['deaths']} ({e['bar_deaths']}) | "
                     f"{_fmt(e['rundown_share'], 3)} ({_fmt(e['bar_rundown_share'], 3)}) | "
                     f"{_fmt(e['starvation_share'], 3)} ({_fmt(e['bar_starvation_share'], 3)}) | "
                     f"{', '.join(e['failed']) or '–'} |")
    L.append("")
    for s, ps in _sized(per):
        er = ps["edge_reading"]
        named = [f"TTL {f['ttl']}: g {_fmt(f['g'])}, floor {_fmt(f['floor'])}, failed {', '.join(f['clauses'])}"
                 for f in er["failed"] if isinstance(f, Mapping)]
        L.append(f"- {s} producers: edge **{er['reading']}**" + (f" ({'; '.join(named)})" if named else "")
                 + (f" ({er['note']})" if er.get("note") else ""))
    L += ["", "## Side effects against the same stack at TTL 2 (reported)", "",
          "| size | stack | T | deaths (TTL 2) | run-down share (TTL 2) | starvation share (TTL 2) | holding (TTL 2) | "
          "above TTL 2 |", "|---|---|---|---|---|---|---|---|"]
    for s, ps in _sized(per):
        for a in STACKS:
            for t, se in _sized(ps["side_effects"][a]):
                L.append(f"| {s} | {a} | {t} | {se['deaths']} ({se['deaths_ttl2']}) | {_fmt(se['rundown_share'], 3)} "
                         f"({_fmt(se['rundown_share_ttl2'], 3)}) | {_fmt(se['starvation_share'], 3)} "
                         f"({_fmt(se['starvation_share_ttl2'], 3)}) | {_fmt(se['holding_units_per_cycle'])} "
                         f"({_fmt(se['holding_units_per_cycle_ttl2'])}) | {', '.join(se['above_ttl2']) or '–'} |")
    L += ["", "## Fill rates (pooled fulfilled / ordered consumer units; reported)", "",
          "| size | stack | TTL | fill | fulfilled | ordered |", "|---|---|---|---:|---:|---:|"]
    for s, ps in _sized(per):
        for a in STACKS:
            for t, f in _sized(ps["fill"][a]):
                L.append(f"| {s} | {a} | {t} | {_fmt(f['fill'], 3)} | {_fmt(f['fulfilled_units'], 0)} | "
                         f"{_fmt(f['ordered_units'], 0)} |")
    L += ["", "## Where the lost units go (mean per episode; reported)", "", reading["loss_note"], "",
          "| size | stack | TTL | expired, inputs short (bid) | expired, inputs ok (bid) | displaced (order) | "
          "no fit (order) | order-level total | " + " | ".join(f"order {r}" for r in LOSS_REASONS) + " |",
          "|---|---|---|" + "---:|" * (5 + len(LOSS_REASONS))]
    for s, ps in _sized(per):
        for a in STACKS:
            for t, lc in _sized(ps["loss_classes"][a]):
                d4 = lc["d4"]
                L.append(f"| {s} | {a} | {t} | {_fmt(d4['expired_inputs_short'], 1)} | "
                         f"{_fmt(d4['expired_inputs_ok'], 1)} | {_fmt(d4['displaced'], 1)} | {_fmt(d4['no_fit'], 1)} | "
                         f"{_fmt(lc['order_total'], 1)} | "
                         + " | ".join(_fmt(lc["order"][r], 1) for r in LOSS_REASONS) + " |")
    L += ["", "## Consistency with EXP-0137 at TTL 2 (a note, not a gate: the worlds differ)", ""]
    for s, ps in _sized(per):
        c = ps["consistency"]
        L.append(f"- {s}: g at TTL 2 {_fmt(c.get('g_ttl2'))} = {_fmt(c.get('relative_ttl2'), 3)} of the bar's "
                 f"{_fmt(c.get('bar_units_ttl2'))}; EXP-0137 {c['exp0137']['g']} = {c['exp0137']['relative']} of "
                 f"{c['exp0137']['bar_units']}.")
    L += ["", "## The gain by rho tercile and regime (p(T) per world; reported, never deciding)", "",
          "| size | stack | T | axis | cell | worlds | mean gain | SE | share negative |",
          "|---|---|---|---|---|---:|---:|---:|---:|"]
    for s, ps in _sized(per):
        for a in STACKS:
            for t, axs in _sized(ps["gain_by_axis"]["cells"][a]):
                for ax, cs in axs.items():
                    for c, cell in cs.items():
                        L.append(f"| {s} | {a} | {t} | {ax} | {c} | {cell['n']} | {_fmt(cell['mean_gap'])} | "
                                 f"{_fmt(cell['se'])} | {_fmt(cell['share_negative'])} |")
    if doc is not None:
        L += ["", "## Selection (dropped worlds)", "",
              f"Decided at TTL 2 by the bar on the screening episodes ({doc['inputs'].get('screen_stage')}) only; "
              f"both stacks at every TTL were read on other episodes ({doc['inputs'].get('stage')}).", ""]
        for s, sd in _sized(doc["sizes"]):
            L.append(f"- {s}: {sd['status']}; counts {json.dumps(sd['counts'], sort_keys=True)}")
    L += ["", "## What it leads to (design.md D6)", ""]
    L += [f"- {x['size']} producers ({x['case']}): {x['text']}" for x in reading["leads_to"]] or ["- –"]
    L += ["", "## Conclusions", "", "TODO (task 3.1).", ""]
    return "\n".join(L)


def write_result_skeleton(out: Path, reading: Mapping[str, Any], doc: Mapping[str, Any] | None) -> None:
    """Write `RESULT.md` unless someone has edited it (the marker line is gone)."""
    path = out / "RESULT.md"
    if path.exists() and RESULT_MARKER not in path.read_text().splitlines()[:1]:
        return
    ir._write_atomic(path, result_skeleton(reading, doc))


def _finish(out: Path, problems: Sequence[str], doc: Mapping[str, Any] | None, plan: Plan,
            log: Callable[[str], None], rows: Sequence[Mapping[str, str]] = ()) -> int:
    run_pins = json.loads((out / RUN_FILE).read_text())
    doc_out = ir._canon_json(reading_doc(run_pins, problems, doc, plan, rows))
    ir._write_atomic(out / READING_FILE, json.dumps(doc_out, indent=1, sort_keys=True) + "\n")
    write_result_skeleton(out, doc_out, doc)
    if problems:
        log(f"[ttl_read] invalid: {list(problems)[:3]}")
        return INVALID_EXIT
    log(f"[ttl_read] done: {len(rows)} rows, readings {doc_out.get('readings')}")
    return 0


def recompute(out_dir: str | Path, log: Callable[[str], None] = print) -> int:
    """`--mode recompute`: rebuild `reading.json` from the pulled `episode_rows.jsonl`, the selection file (verified
    against the lock) and `run.json`, then compare. MATCH 0; MISMATCH or invalid (recorded or rebuilt) 2."""
    out = Path(out_dir)
    recorded = json.loads((out / READING_FILE).read_text())
    run_pins = json.loads((out / RUN_FILE).read_text())
    plan = Plan.from_dict(run_pins["plan"])
    problems: list[str] = []
    doc: dict[str, Any] | None = None
    rows: list[dict[str, str]] = []
    lock_path = out / LOCK_FILE
    if not lock_path.exists():
        problems.append("no selection lock")
    else:
        lock = json.loads(lock_path.read_text())
        try:
            doc = load_selection(out / SELECTION_FILE, lock.get("selection_sha256"))
        except (ValueError, OSError) as exc:
            problems.append(f"selection: {exc}")
        if doc is not None and doc.get("exit_status") != 0:
            problems.append(f"the selection ended with exit {doc.get('exit_status')}")
        if not (out / ROWS_FILE).exists():
            problems.append(f"no {ROWS_FILE}")
        if doc is not None and not problems:
            rows = [json.loads(x) for x in (out / ROWS_FILE).read_text().splitlines() if x.strip()]
            problems += read_problems(rows, doc, plan, lock)
    rebuilt = ir._canon_json(reading_doc(run_pins, problems, doc, plan, rows))
    if recorded.get("reading") == INVALID or rebuilt.get("reading") == INVALID:
        log(f"[ttl_read] recompute: invalid (recorded {recorded.get('invalid')}, rebuilt {rebuilt.get('invalid')})")
        return INVALID_EXIT
    if rebuilt == recorded:
        log(f"[ttl_read] recompute: MATCH ({rebuilt['readings']})")
        return 0
    diff = sorted(k for k in set(rebuilt) | set(recorded) if rebuilt.get(k) != recorded.get(k))
    log(f"[ttl_read] recompute: MISMATCH in {diff}")
    return INVALID_EXIT


# --- the blind resume ---


def job_fingerprint() -> str:
    """Job construction, the TTL wiring and the stages (with `m6_indep_read`'s arm wiring): a resume needs the same."""
    import inspect

    parts = [inspect.getsource(f) for f in (at_screen_ttl, ttl_jobs, read_jobs, play_ttl_job, _stamped)]
    return hashlib.sha256("".join([*parts, ir.job_fingerprint(), STAGE, SCREEN_STAGE, json.dumps(ARMS),
                                   json.dumps(TTLS)]).encode()).hexdigest()


def resume_rows_problems(rows: Sequence[Mapping[str, str]], jobs: Sequence[Mapping[str, Any]]) -> list[str]:
    keys = [key(r) for r in rows]
    want = {key(j) for j in jobs}
    p = []
    if len(set(keys)) != len(keys):
        p.append(f"resume: {len(keys) - len(set(keys))} duplicate reading rows")
    if set(keys) - want:
        p.append(f"resume: {len(set(keys) - want)} saved reading rows are not jobs of this read")
    return p


# --- --mode run ---


def run(out_dir: str | Path, *, turn_models: str, start_models: str, workers: int = 1, source_commit: str = "",
        dry_run: bool = False, sizes_path: str | Path | None = None, pools: Mapping[int, int] | None = None,
        targets: Mapping[int, int] | None = None, floors: Mapping[int, int] | None = None,
        horizons: Mapping[int, int] | None = None, ttls: Sequence[int] | None = None,
        shock_window: Sequence[int] | None = None, episodes: int | None = None, reserved: Reserved | None = None,
        job_fn: JobFn = play_ttl_job, segment_rows: int = 0, log: Callable[[str], None] = print) -> int:
    """The read end to end, resumable on the same `out_dir`: the bar screen at TTL 2 in waves (each a segment), the
    selection file and its lock, then both arms at every TTL on the reading episodes in segments, then the rows'
    validity and the reading (1.2). Exit 0, 2 (invalid), 3 (below a floor, or sizes.json says no run). Dry-run
    filters: `pools` (its keys = the sizes played), `targets`, `floors`, `horizons`, `ttls`, `shock_window`,
    `episodes`."""
    from ..eval.provenance import sha256_file

    out = Path(out_dir)
    filters = {"pools": pools, "targets": targets, "floors": floors, "horizons": horizons, "ttls": ttls,
               "shock_window": shock_window, "episodes": None if episodes is None else [episodes]}
    sizes_doc = json.loads(Path(sizes_path).read_text()) if sizes_path else None
    reserved = reserved_seeds() if reserved is None else reserved
    if not dry_run:
        p = prereg_problems() + checkpoint_problems(turn_models, start_models) + ir.commit_problems(source_commit)
        if any(v is not None for v in filters.values()):
            p.append(f"a filter is set ({sorted(k for k, v in filters.items() if v is not None)})")
        if sizes_doc is None:
            p.append("a real run needs --sizes (sizes.json from --mode size)")
        elif sizes_doc.get("format") != SIZES_FORMAT or sizes_doc.get("dry_run") is not False:
            p.append("--sizes is not a real sizes.json")
        elif PREREG_V29_SHA256 is None or sizes_doc.get("prereg") != PREREG_V29_SHA256:
            p.append("--sizes was not sized under the pinned v29")
        else:
            p += sizes_problems(sizes_doc)
            if sizes_doc.get("plan") is not None:
                p += plan_problems(Plan.from_dict(sizes_doc["plan"]))
        ir.refuse(p)
    if sizes_doc is not None and not sizes_doc.get("run"):
        log(f"[ttl_read] sizes.json says the read must not run: {sizes_doc.get('reason')}")
        return SIZE_EXIT
    plan = Plan.from_dict(sizes_doc["plan"]) if sizes_doc is not None else default_plan()
    pools_ = POOL if pools is None else dict(pools)
    sizes = tuple(sorted(pools_))
    plan = Plan({s: [t for t in plan.ttls[s] if ttls is None or t in ttls] for s in sizes},
                {s: plan.worlds[s] for s in sizes})
    if plan_problems(plan, sizes, dry_run):
        raise ValueError("; ".join(plan_problems(plan, sizes, dry_run)))
    n_eps = EPISODES_PER_WORLD if episodes is None else int(episodes)
    horizons_ = HORIZONS if horizons is None else dict(horizons)
    targets_ = TARGET if targets is None else dict(targets)
    floors_ = FLOOR if floors is None else dict(floors)
    pins = {"format": RUN_FORMAT, "dry_run": dry_run, "source_commit": source_commit, "prereg": PREREG_V29_SHA256,
            "job_fingerprint": job_fingerprint() if job_fn is play_ttl_job else f"injected:{job_fn.__name__}",
            "reserved_sha256": ir.reserved_digest(reserved), "plan": plan.to_dict(),
            "sizes_sha256": sha256_file(str(sizes_path)) if sizes_path else None,
            "turn_models": str(turn_models), "start_models": str(start_models),
            "filters": {k: (None if v is None else (sorted(v.items()) if isinstance(v, Mapping) else list(v)))
                        for k, v in filters.items()}}
    pins = json.loads(json.dumps(pins))
    run_path = out / RUN_FILE
    if run_path.exists():
        bad = ir.resume_problems(json.loads(run_path.read_text()), pins)
        if bad:
            raise ValueError("; ".join(bad))
        log(f"[ttl_read] resume in {out}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        ir._write_atomic(run_path, json.dumps({**pins, "started": time.time()}, indent=1, sort_keys=True) + "\n")
    screen_rows = ir.load_segments(out, SCREEN_SEGMENT)
    read_rows = ir.load_segments(out, READ_SEGMENT)
    lock_path = out / LOCK_FILE
    if read_rows and not lock_path.exists():
        return _finish(out, ["reading rows exist without a selection lock"], None, plan, log)
    with ir.WorkerPool(functools.partial(_stamped, job_fn), workers, out / LIVE_FILE) as pool:
        screen_dir = out / "resume_screen" if lock_path.exists() else out  # never over the locked selection
        doc, sel_sha, have = run_screen(screen_dir, pool, dry_run=dry_run, pools=pools_, horizons=horizons_,
                                        targets=targets_, floors=floors_, reserved=reserved,
                                        shock_window=shock_window, rows=screen_rows, wave_min=max(0, workers),
                                        on_wave=lambda new: ir.save_segment(out, SCREEN_SEGMENT, new),
                                        episodes=n_eps)
        log(f"[ttl_read] selection {sel_sha[:12]} exit {doc['exit_status']} "
            f"kept {[len(doc['sizes'][str(s)]['kept']) for s in sizes]}")
        if lock_path.exists():
            lock = json.loads(lock_path.read_text())
            if lock.get("selection_sha256") != sel_sha:
                return _finish(out, [f"the resumed screen gives selection {sel_sha}, the lock holds "
                                     f"{lock.get('selection_sha256')}"], doc, plan, log)
        if doc["exit_status"] != 0:
            log(f"[ttl_read] the screen stops the read: {[doc['sizes'][str(s)]['reason'] for s in sizes]}")
            if doc["exit_status"] == INVALID_EXIT:
                return _finish(out, ["the bar screen is invalid"], doc, plan, log)
            return int(doc["exit_status"])
        entries = [e for es in read_entries(doc, plan).values() for e in es]
        coll = ir.collision_problems(entries, reserved)
        if coll:
            raise ValueError("a read world collides with a reserved seed: " + "; ".join(coll[:5]))
        if not lock_path.exists():  # recorded before any reading job is built
            ir._write_atomic(lock_path, json.dumps({"selection_sha256": sel_sha, "content_hash": doc["content_hash"],
                                                    "locked": time.time(), "reading_rows": 0}, indent=1) + "\n")
        jobs = read_jobs(out / SELECTION_FILE, json.loads(lock_path.read_text())["selection_sha256"], plan,
                         horizons_, turn_models, start_models)
        bad = resume_rows_problems(read_rows, jobs)
        if bad:
            raise ValueError("; ".join(bad))
        done = {key(r) for r in read_rows}
        left = [j for j in jobs if key(j) not in done]
        log(f"[ttl_read] reading jobs: {len(jobs)} ({len(done)} saved, {len(left)} to play)")
        seg = segment_rows or max(8, 4 * max(1, workers))
        read_rows += pool.stream(left, lambda rs: ir.save_segment(out, READ_SEGMENT, rs), seg, stamp=True)
    ir._write_atomic(out / SCREEN_ROWS_FILE, ir._jsonl(sorted(have, key=key)))
    rows = sorted(read_rows, key=key)
    ir._write_atomic(out / ROWS_FILE, ir._jsonl(rows))
    lock = json.loads(lock_path.read_text())
    return _finish(out, read_problems(rows, doc, plan, lock), doc, plan, log, rows)


# --- --mode timing (task 2.1) ---


def timing_draw(size: int, *, reserved: Reserved, pool_seeds: set[int], dry_run: bool = False,
                shock_window: Sequence[int] | None = None) -> ir.Draw:
    """The timing world at `size`: the first playable draw (not reserved, no seed of the pool, rho > 0.28) of the
    LHS under `TIMING_ATLAS` (never a pool world; supervisor decision 2026-11-28), with one timing-stage episode."""
    ds = ir.draws(size, pool=TIMING_POOL, reserved=reserved, seen=set(pool_seeds), dry_run=dry_run,
                  shock_window=shock_window, atlas=TIMING_ATLAS, stage=timing_stage(dry_run),
                  episodes=TIMING_EPISODES, screen_stage=None)
    for d in ds:
        if d.screened is None:
            return d
    raise ValueError(f"no playable timing draw at {size} in {TIMING_POOL}")


def timing_jobs(tdraws: Mapping[int, ir.Draw], horizons: Mapping[int, int], workers: int, turn_models: str,
                start_models: str, stage: str) -> list[dict[str, Any]]:
    """Per size: both arms at TTL 2 and 4 on the timing world's episode, copied over replicates 0.. so every worker is
    busy (ceil(workers / (arms × TTLs)) copies), 42 first."""
    copies = max(1, math.ceil(max(1, workers) / (len(ARMS) * len(TIMED_TTLS))))
    out = []
    for s in sorted(tdraws, reverse=True):
        ent = ir.entry_dict(tdraws[s])
        base = [j for j in ttl_jobs(ent, TIMED_TTLS, horizons[s], turn_models, start_models, stage)
                if j["replicate"] == 0]
        out += [{**j, "replicate": r} for r in range(copies) for j in base]
    return out


def run_timing(out_dir: str | Path, *, turn_models: str, start_models: str, workers: int = 1,
               source_commit: str = "", dry_run: bool = False, horizons: Mapping[int, int] | None = None,
               pools: Mapping[int, int] | None = None, shock_window: Sequence[int] | None = None,
               reserved: Reserved | None = None, job_fn: JobFn = play_ttl_job,
               log: Callable[[str], None] = print) -> int:
    """`timing.json`: each arm's seconds per episode per size at TTL 2 and 4 on the timing worlds with every worker
    busy, and the pool's offline load-filter counts. Exit 2 on a failed job, a missing cell or a digest difference
    across the arms or TTLs. A dry run's `pools` keys are the sizes timed."""
    from ..eval.provenance import sha256_file

    reserved = reserved_seeds() if reserved is None else reserved
    if not dry_run:
        ir.refuse(prereg_problems() + checkpoint_problems(turn_models, start_models)
                  + ir.commit_problems(source_commit)
                  + ([] if horizons is None and pools is None and shock_window is None else ["a filter is set"]))
    horizons_ = HORIZONS if horizons is None else dict(horizons)
    pools_ = POOL if pools is None else dict(pools)
    pd = build_pools(dry_run=dry_run, pools=pools_, reserved=reserved, shock_window=shock_window)
    seeds = ir.pool_seeds(pd)
    tdraws = {s: timing_draw(s, reserved=reserved, pool_seeds=seeds, dry_run=dry_run, shock_window=shock_window)
              for s in sorted(pools_)}
    jobs = timing_jobs(tdraws, horizons_, workers, turn_models, start_models, timing_stage(dry_run))
    t0 = time.perf_counter()
    with ir.WorkerPool(functools.partial(_stamped, job_fn), workers) as pool:
        rows = pool(jobs)
    wall = time.perf_counter() - t0
    fails = sorted(key(r) for r in rows if ir.is_failure(r))
    size_of = {d.world: s for s, d in tdraws.items()}
    samples: dict[str, dict[str, dict[str, list[float]]]] = {}
    for r in rows:
        if not ir.is_failure(r):
            samples.setdefault(str(size_of[str(r["world"])]), {}).setdefault(str(r[TTL_FIELD]), {}).setdefault(
                str(r["arm"]), []).append(float(r["seconds"]))
    seconds = {s: {t: {a: fmean(v) for a, v in sorted(av.items())} for t, av in sorted(tv.items())}
               for s, tv in sorted(samples.items())}
    beyond_k: dict[str, dict[str, int]] = {}  # the learned arm's max beyond_k per size and TTL (reported)
    for r in rows:
        if not ir.is_failure(r) and r.get("arm") == DECIDING and r.get("beyond_k") not in (None, ""):
            cell = beyond_k.setdefault(str(size_of[str(r["world"])]), {})
            cell[str(r[TTL_FIELD])] = max(cell.get(str(r[TTL_FIELD]), 0), int(r["beyond_k"]))
    problems = ([f"{len(fails)} failed timing jobs: {fails[:3]}"] if fails else []) + digest_problems(rows)
    missing = [f"{s}/{t}/{a}" for s in tdraws for t in TIMED_TTLS for a in ARMS
               if a not in seconds.get(str(s), {}).get(str(t), {})]
    if missing and not fails:
        problems.append(f"no timing for {missing}")
    doc = {"format": TIMING_FORMAT, "dry_run": dry_run, "source_commit": source_commit, "prereg": PREREG_V29_SHA256,
           "workers": int(workers), "cpu_count": os.cpu_count(),
           "affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
           "atlas": TIMING_ATLAS, "stage": timing_stage(dry_run), "ttls": list(TIMED_TTLS),
           "worlds": {str(s): {"world": d.world, "world_seed": int(d.point.seed), "episode": int(d.episodes[0]),
                               "rho": d.rho} for s, d in sorted(tdraws.items())},
           "horizons": {str(s): int(h) for s, h in sorted(horizons_.items())},
           "seconds": seconds, "samples": samples, "wall_seconds": wall, "jobs": len(jobs), "beyond_k": beyond_k,
           "load_filter": {str(s): ir.pool_summary(pd[s]) for s in sorted(pd)},
           "reserved_sha256": ir.reserved_digest(reserved),
           "turn_models_sha256": sha256_file(turn_models) if turn_models and Path(turn_models).exists() else None,
           "start_models_sha256": sha256_file(start_models) if start_models and Path(start_models).exists() else None,
           "invalid": problems}
    ir._write_atomic(Path(out_dir) / "timing.json", timing_text(doc))
    log(f"[ttl_read] timing {json.dumps(seconds)} load filter "
        f"{ {s: v['pass_rho'] for s, v in doc['load_filter'].items()} } {problems}")
    return INVALID_EXIT if problems else 0


# --- --mode size (sizing.md's rule) ---


@dataclass
class SizeConfig:
    """sizing.md's numbers (frozen into v29 by task 1.3)."""

    tranche_vcpu_h: float = 25.0  # sizing.md: 20 -> 25 (director, 2026-11-28, notes/user-decisions.md)
    stop_factor: float = 1.5
    pod_workers: int = 32  # cpu32 (sizing.md, task 3.1)
    setup_seconds: float = 240.0
    # the screen's upper bound: every draw that passes the load filter (timing.json's pass_rho), since the screen
    # stops only at the target or at pool exhaustion (as v27); None = take it from the timing
    screen_draws: dict[int, int] | None = None
    worlds: dict[int, int] = field(default_factory=lambda: dict(TARGET))
    floors: dict[int, int] = field(default_factory=lambda: dict(FLOOR))
    ttls: dict[int, list[int]] = field(default_factory=lambda: {s: list(TTLS) for s in SIZES})


SIZING_MD_SCREEN_DRAWS = {12: 80, 42: 40}  # sizing.md's "about 80 / 40 draws": reported beside the upper bound
SIZE_CUTS = ("worlds@42", "ttl3@42", "worlds@12")  # sizing.md's order; never an arm, TTL 2 or 4, the bar screen


def episode_seconds(timing: Mapping[str, Any], size: int, ttl: int, arm: str) -> float:
    """A timed episode's seconds; TTL 3 = the mean of TTL 2 and 4 (sizing.md step 1)."""
    sec = timing["seconds"][str(size)]
    if str(ttl) in sec:
        return float(sec[str(ttl)][arm])
    if ttl == 3:
        return (float(sec["2"][arm]) + float(sec["4"][arm])) / 2.0
    raise ValueError(f"timing.json has no TTL {ttl} at {size}")


def estimate(timing: Mapping[str, Any], cfg: SizeConfig) -> dict[str, Any]:
    """CPU-seconds and billed vCPU-h (sizing.md): the bar screen = screen_draws × episodes × replicates × the bar's
    TTL-2 seconds; the read = Σ over the plan's TTLs of worlds × episodes × replicates × (f40_v15 + bar seconds at
    that TTL); each phase's wall = max(CPU-s / workers, its longest episode); billed = (Σ walls + setup) × workers."""
    assert cfg.screen_draws is not None
    per = EPISODES_PER_WORLD * len(REPLICATES)
    w = max(1, cfg.pod_workers)
    screen = {s: cfg.screen_draws[s] * per * episode_seconds(timing, s, SCREEN_TTL, BAR) for s in SIZES}
    read = {s: {t: cfg.worlds[s] * per * sum(episode_seconds(timing, s, t, a) for a in ARMS) for t in cfg.ttls[s]}
            for s in SIZES}
    longest_read = max(episode_seconds(timing, s, t, a) for s in SIZES for t in cfg.ttls[s] for a in ARMS)
    walls = {"screen": max(sum(screen.values()) / w, max(episode_seconds(timing, s, SCREEN_TTL, BAR) for s in SIZES)),
             "read": max(sum(v for tv in read.values() for v in tv.values()) / w, longest_read)}
    billed = (sum(walls.values()) + cfg.setup_seconds) * w / 3600.0
    return {"cpu_seconds": {"screen": {str(s): v for s, v in screen.items()},
                            "read": {str(s): {str(t): v for t, v in tv.items()} for s, tv in read.items()}},
            "cpu_seconds_total": sum(screen.values()) + sum(v for tv in read.values() for v in tv.values()),
            "wall_seconds": walls, "billed_vcpu_h": billed,
            "episodes": {"screen": {str(s): cfg.screen_draws[s] * per for s in SIZES},
                         "read": {str(s): cfg.worlds[s] * per * len(ARMS) * len(cfg.ttls[s]) for s in SIZES}}}


def size_rule(timing: Mapping[str, Any], billed_so_far: float, cfg: SizeConfig | None = None) -> dict[str, Any]:
    """sizing.md: plan at most (tranche − billed so far) / stop_factor; cut in `SIZE_CUTS` order until the estimate
    fits (worlds one at a time down to the floor; a later cut never undoes an earlier one); not fitting after every
    cut, or an invalid timing: the read does not run, and the result names the shortfall and the default cost."""
    import copy

    base = copy.deepcopy(SizeConfig() if cfg is None else cfg)
    if base.screen_draws is None:
        lf = timing.get("load_filter") or {}
        if any(str(s) not in lf for s in SIZES):
            raise ValueError("timing.json has no load-filter counts: the screen's upper bound is unknown")
        base.screen_draws = {s: int(lf[str(s)]["pass_rho"]) for s in SIZES}
    c = copy.deepcopy(base)
    limit = (base.tranche_vcpu_h - billed_so_far) / base.stop_factor
    default = estimate(timing, base)
    cuts: list[str] = []

    def fits(x: SizeConfig) -> bool:
        return estimate(timing, x)["billed_vcpu_h"] <= limit

    for name in SIZE_CUTS:
        if fits(c):
            break
        what, _, size_ = name.partition("@")
        size = int(size_)
        if what == "worlds":
            n0 = n = c.worlds[size]
            while n > c.floors[size] and not fits(replace(c, worlds={**c.worlds, size: n})):
                n -= 1
            if n != n0:
                c.worlds[size] = n
                cuts.append(f"worlds@{size}:{n0}->{n}")
        else:
            c.ttls[size] = [t for t in c.ttls[size] if t != 3]
            cuts.append(name)
    est = estimate(timing, c)
    floors = all(c.worlds[s] >= c.floors[s] for s in SIZES) and all({2, 4} <= set(c.ttls[s]) for s in SIZES)
    timing_ok = not timing.get("invalid")
    run_ = timing_ok and floors and est["billed_vcpu_h"] <= limit
    reason = (None if run_ else "timing.json is invalid" if not timing_ok
              else f"below the floors {c.floors}" if not floors
              else f"the estimate at the floors ({est['billed_vcpu_h']:.2f} vCPU-h) does not fit the limit "
                   f"{limit:.2f} vCPU-h")
    return {"format": SIZES_FORMAT, "run": run_, "limit_vcpu_h": limit, "billed_so_far": billed_so_far,
            "cuts": cuts, "estimate": est, "default_estimate": default,
            "screen_draws_upper_bound": {str(k): v for k, v in base.screen_draws.items()},
            "estimate_sizing_md_screen": estimate(timing, replace(c, screen_draws=dict(SIZING_MD_SCREEN_DRAWS))),
            "plan": Plan(c.ttls, c.worlds).to_dict(), "config": json.loads(json.dumps(asdict(c))),
            "dry_run": bool(timing.get("dry_run")),
            "stop_vcpu_h": min(base.stop_factor * est["billed_vcpu_h"], base.tranche_vcpu_h - billed_so_far),
            "shortfall": None if run_ else {"vcpu_h_over_limit": est["billed_vcpu_h"] - limit,
                                            "estimate_after_cuts_vcpu_h": est["billed_vcpu_h"],
                                            "default_vcpu_h": default["billed_vcpu_h"], "limit_vcpu_h": limit},
            "reason": reason}


def run_size(timing_path: str | Path, billed_so_far: float, out_dir: str | Path, *, dry_run: bool = False,
             log: Callable[[str], None] = print) -> int:
    """sizes.json from a timing.json; exit 3 when the read must not run. A real size refuses a dry timing, one not
    timed under the pinned v29, and a v29 that misses its pin."""
    from ..eval.provenance import sha256_file

    timing = json.loads(Path(timing_path).read_text())
    if timing.get("format") != TIMING_FORMAT:
        raise ValueError(f"{timing_path} is not a {TIMING_FORMAT} file")
    if not dry_run and timing.get("dry_run") is not False:
        raise ValueError("a real size needs a real timing.json (not a dry run)")
    if not dry_run:
        ir.refuse(prereg_problems() + ([] if PREREG_V29_SHA256 is not None
                                       and timing.get("prereg") == PREREG_V29_SHA256
                                       else ["timing.json was not timed under the pinned v29"]))
    doc = {**size_rule(timing, billed_so_far), "dry_run": dry_run, "prereg": PREREG_V29_SHA256,
           "timing_sha256": sha256_file(str(timing_path)), "timing": timing}
    ir._write_atomic(Path(out_dir) / "sizes.json", json.dumps(doc, indent=1, sort_keys=True) + "\n")
    log(f"[ttl_read] size: run {doc['run']} cuts {doc['cuts']} estimate {doc['estimate']['billed_vcpu_h']:.2f} "
        f"vCPU-h limit {doc['limit_vcpu_h']:.2f} {doc['reason'] or ''}")
    return 0 if doc["run"] else SIZE_EXIT


# --- CLI ---


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("timing", "size", "run", "recompute"), required=True)
    ap.add_argument("--turn-models", default="", help="EXP-0126 models.pt")
    ap.add_argument("--start-models", default="", help="EXP-0110 start_models.pt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--timing", help="size: timing.json")
    ap.add_argument("--billed-vcpu-h", type=float, default=0.0, help="size: the tranche billed so far")
    ap.add_argument("--sizes", help="run: sizes.json")
    ap.add_argument("--pools", help="dry run: e.g. 12:4,42:3 (its keys = the sizes played)")
    ap.add_argument("--targets", help="dry run: e.g. 12:2,42:1")
    ap.add_argument("--floors", help="dry run: e.g. 12:1,42:1")
    ap.add_argument("--horizon", type=int, help="dry run: one horizon for both sizes")
    ap.add_argument("--ttls", help="dry run: TTLs played, e.g. 2,4")
    ap.add_argument("--episodes", type=int, help="dry run: episodes per world (1 or 2)")
    ap.add_argument("--shock-profile", choices=("shocks-i-smoke",), help="dry run: shock onsets at cycles 2-8")
    ap.add_argument("--segment-rows", type=int, default=0)
    a = ap.parse_args(argv)
    horizons = None if a.horizon is None else {s: a.horizon for s in SIZES}
    window = None
    if a.shock_profile:
        from ..eval.shock_profiles import SMOKE_START_WINDOW

        window = tuple(SMOKE_START_WINDOW)
    try:
        if a.mode == "recompute":
            return recompute(a.out_dir)
        if a.mode == "size":
            return run_size(a.timing, a.billed_vcpu_h, a.out_dir, dry_run=a.dry_run)
        if a.mode == "timing":
            return run_timing(a.out_dir, turn_models=a.turn_models, start_models=a.start_models, workers=a.workers,
                              source_commit=a.source_commit, dry_run=a.dry_run, horizons=horizons,
                              pools=ir._sizes_arg(a.pools), shock_window=window)
        return run(a.out_dir, turn_models=a.turn_models, start_models=a.start_models, workers=a.workers,
                   source_commit=a.source_commit, dry_run=a.dry_run, sizes_path=a.sizes,
                   pools=ir._sizes_arg(a.pools), targets=ir._sizes_arg(a.targets), floors=ir._sizes_arg(a.floors),
                   horizons=horizons, ttls=[int(x) for x in a.ttls.split(",")] if a.ttls else None,
                   shock_window=window, episodes=a.episodes, segment_rows=a.segment_rows)
    except ValueError as exc:
        print(f"[ttl_read] refused: {exc}", file=sys.stderr)
        return INVALID_EXIT


if __name__ == "__main__":
    sys.exit(main())
