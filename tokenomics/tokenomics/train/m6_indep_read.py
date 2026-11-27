"""The independent confirmation read of M6's result, F40 + v15 turn heads, on fresh worlds at 12 and 42 producers
(add-m6-independent-read). Task 1.1: the fresh worlds and the bar screen (design.md D2, D3).

Fresh worlds (D2): the Latin hypercube of the world-space generator under the atlas name `ATLAS_NAME`, the atlas
lever distribution, a pool of `POOL` draws per size in index order (as `order_es_worlds.fresh_candidates` under its
own name). Each world gets `EPISODES_PER_WORLD` episodes of the stage `STAGE`. A draw whose world seed or one of
whose episode seeds is reserved is skipped and recorded with the seed and who holds it; the next draw takes its
place. Reserved (`reserved_seeds`): everything `order_es_worlds.reserved_seeds` lists (except this set's own source,
`RESERVED_SOURCE`, which task 1.4 adds after the read), every `m4-es-train-v1` world seed (the first
`registry.M4_RESERVED_INDICES` indices at 12 and 42, as the gate's region draws reserve them), and the episode seeds
of every stage played since on any world those runs used: `m6_credit_horizon.contrast_earlier_stages` (M4 training
and validation, M5's held-out, every M6 stage, the credit-horizon stages incl. `m6-credit-horizon-contrast`, real
and dry) at their first `EARLIER_DEPTH` episodes on every atlas v1 sample world (12 and 42) and every
`m4-es-train-v1` pool draw. The fork audit and the RL stages played those stages' world-episodes and draw no
episode seed of their own. A superset: it reserves seeds never played, never misses one played.

Eligibility (D3), decided by the bar alone, in this order: measured rho > 0.28 (offline); the bar
(k5_rf5 + MWWk, EXP-0131's path `m6_imitation.side_effect_job(kind="monitor_base")`) alive on both episodes at
replicates 0 and 1; the bar's fill (mean fulfilled / ordered consumer units over those four rows) < 0.95. Worlds
are played in waves in index order until `TARGET` are kept per size; a wave holds the fewest draws that can still
reach the target (or `wave_min`, for idle workers), so the selection equals playing the whole pool and keeping
the first eligible worlds. Fewer than `FLOOR` eligible worlds in the pool: the read does not run (exit 3).

The selection file (`selection.json`, content-hashed) lists every draw with its status and reason, the kept worlds
as job-path entries, and the hash of the bar rows it was decided from. Task 1.2 builds candidate jobs only from a
selection file that `load_selection` verifies.
"""

from __future__ import annotations

import functools
import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import fmean
from typing import Any

ATLAS_NAME = "m6-indep-v1"  # world seeds / ids of the fresh draws hash this (D2)
STAGE = "m6-indep-read"  # episode-seed salt of every read world-episode (D2)
DRY_SUFFIX = "-dry"  # a dry run's episode salt: the registered stage stays unplayed until the real run
SIZES = (12, 42)
POOL = {12: 192, 42: 96}  # D2: the draw order per size
TARGET = {12: 48, 42: 24}  # D3: kept worlds per size
FLOOR = {12: 36, 42: 16}  # D3 / sizing.md: fewer eligible in the pool -> the read does not run
EPISODES_PER_WORLD = 2
REPLICATES = (0, 1)  # the orderer's draw-key replicates, the same in every arm (D4)
HORIZONS = {12: 100, 42: 200}  # M6's convention (D4)
RHO_LOADED = 0.28
SATURATION_FILL = 0.95  # eval.atlas.SATURATION_FILL (checked in `selection_inputs`)
BAR = "k5_rf5"  # k5_rf5 + MWWk, as EXP-0102 / EXP-0103 / EXP-0131 played it
RESERVED_SOURCE = "m6_indep"  # task 1.4's `order_es_worlds.reserved_seeds` key for this set (excluded here)
SELECTION_FORMAT = "m6-indep-selection-v1"
SELECTION_FILE = "selection.json"

# draw / world statuses, in the order the filters apply
SKIPPED_RESERVED = "skipped_reserved_seed"
SKIPPED_DUPLICATE = "skipped_duplicate_seed"  # a seed an earlier draw of this read already holds
DROPPED_RHO = "dropped_rho"
DROPPED_BAR_DEAD = "dropped_bar_dead"
DROPPED_SATURATED = "dropped_saturated"
KEPT = "kept"
UNPLAYED = "unplayed"  # in the next wave
NOT_NEEDED = "not_needed"  # after the target was reached (never played or never counted)
INCOMPLETE = "incomplete"  # a bar row missing (a failed job): the run is invalid
# per-size selection status
COMPLETE = "complete"  # the target reached
SHORT_OF_TARGET = "short_of_target"  # pool exhausted with floor <= kept < target: the read runs on the kept worlds
NO_ELIGIBLE = "no_eligible"  # pool exhausted below the floor
INVALID = "invalid"
NO_ELIGIBLE_EXIT = 3
INVALID_EXIT = 2

Reserved = Mapping[str, "frozenset[int] | set[int]"]  # {source: seeds}


def _canonical(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def content_hash(doc: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical({k: v for k, v in doc.items() if k != "content_hash"})).hexdigest()


def stage_name(dry_run: bool) -> str:
    return STAGE + (DRY_SUFFIX if dry_run else "")


# --- the reserved seeds (D2) ---


def earlier_stages() -> list[str]:
    """Every episode-seed stage an earlier run played, real and dry: the credit-horizon test's list (which holds
    every stage up to EXP-0135) plus the contrast's both salts."""
    from . import m6_credit_horizon as ch

    return list(dict.fromkeys([*ch.contrast_earlier_stages(False), ch.contrast_stage(True),
                               ch.contrast_stage(False)]))


def earlier_worlds() -> list[str]:
    """Every world id an earlier run played a stage on: the atlas v1 sample (atlas v1 / v2, every split) at 12 and
    42, and the `m4-es-train-v1` pool."""
    from ..eval.atlas import ATLAS, SCREEN_WORLDS
    from ..eval.world_space import world_id
    from .order_es_worlds import FRESH_ATLAS, FRESH_POOL, SIZE

    out = [world_id(ATLAS, size, i) for size, n in sorted(SCREEN_WORLDS.items()) for i in range(n)]
    return out + [world_id(FRESH_ATLAS, SIZE, i) for i in range(FRESH_POOL)]


@functools.lru_cache(maxsize=1)
def reserved_seeds() -> dict[str, frozenset[int]]:
    """{source: seeds} of D2 (module docstring)."""
    from ..eval.registry import M4_RESERVED_INDICES, M4_TRAIN_STREAM
    from ..eval.world_space import episode_seeds, world_seed
    from .m6_credit_horizon import EARLIER_DEPTH
    from .order_es_worlds import reserved_seeds as order_es_reserved

    out = {f"order_es:{k}": frozenset(v) for k, v in order_es_reserved().items() if k != RESERVED_SOURCE}
    out["m4_train_world"] = frozenset(world_seed(M4_TRAIN_STREAM, size, i) for size in SIZES
                                      for i in range(M4_RESERVED_INDICES))
    eps: set[int] = set()
    stages = earlier_stages()
    for w in earlier_worlds():
        for st in stages:
            eps.update(episode_seeds(w, EARLIER_DEPTH, st))
    out["stage_episode"] = frozenset(eps)
    return out


def holder(sources: Reserved, seed: int) -> str | None:
    """The first source (sorted) holding `seed`, else None."""
    return next((name for name in sorted(sources) if seed in sources[name]), None)


def reserved_digest(sources: Reserved) -> str:
    return hashlib.sha256(_canonical(sorted(set().union(*sources.values())))).hexdigest()


# --- the draws (D2) ---


@dataclass(frozen=True)
class Draw:
    """One fresh draw in index order: its point, episodes, offline rho and its offline screening."""

    point: Any  # world_space.WorldPoint
    episodes: tuple[int, ...]
    rho: float | None  # None when skipped before measuring
    screened: str | None = None  # SKIPPED_RESERVED / SKIPPED_DUPLICATE / DROPPED_RHO, else None (playable)
    detail: Mapping[str, Any] = field(default_factory=dict)

    @property
    def world(self) -> str:
        return self.point.world_id

    @property
    def size(self) -> int:
        return int(self.point.size)

    @property
    def index(self) -> int:
        return int(self.point.index)

    def entry(self) -> Any:
        from ..eval.atlas import space_entry

        return space_entry(self.point, self.episodes, split=STAGE)


def draws(size: int, *, pool: int | None = None, reserved: Reserved | None = None,
          seen: set[int] | None = None, dry_run: bool = False,
          shock_window: Sequence[int] | None = None) -> list[Draw]:
    """The pool at `size` in index order, each screened offline: a reserved world or episode seed -> skipped (the
    seed and its holder recorded); a seed an earlier draw holds (`seen`, shared across sizes) -> skipped; rho <=
    0.28 -> dropped. `shock_window` (dry runs) moves shock onsets for short horizons; the seeds are unchanged."""
    from ..eval.world_space import episode_seeds, sample_worlds
    from .order_es_worlds import _rho

    reserved = reserved_seeds() if reserved is None else reserved
    seen = set() if seen is None else seen
    out = []
    for point in sample_worlds(ATLAS_NAME, size, POOL[size] if pool is None else pool):
        if shock_window is not None:
            point = replace(point, shock_window=tuple(shock_window))
        eps = tuple(int(e) for e in episode_seeds(point.world_id, EPISODES_PER_WORLD, stage_name(dry_run)))
        seeds = (int(point.seed), *eps)
        hit = [{"seed": s, "kind": "world" if j == 0 else "episode", "source": h}
               for j, s in enumerate(seeds) if (h := holder(reserved, s)) is not None]
        dup = [{"seed": s, "kind": "world" if j == 0 else "episode"} for j, s in enumerate(seeds) if s in seen]
        if hit:
            out.append(Draw(point, eps, None, SKIPPED_RESERVED, {"hits": hit}))
        elif dup or len(set(seeds)) != len(seeds):
            out.append(Draw(point, eps, None, SKIPPED_DUPLICATE, {"hits": dup}))
        else:
            seen.update(seeds)
            rho = float(_rho(point))
            out.append(Draw(point, eps, rho, None if rho > RHO_LOADED else DROPPED_RHO, {"rho": rho}))
    return out


def pool_summary(pool_draws: Sequence[Draw]) -> dict[str, Any]:
    """Offline counts of a pool: draws, reserved / duplicate skips, how many pass rho > 0.28."""
    return {"draws": len(pool_draws),
            "skipped_reserved": sum(d.screened == SKIPPED_RESERVED for d in pool_draws),
            "skipped_duplicate": sum(d.screened == SKIPPED_DUPLICATE for d in pool_draws),
            "dropped_rho": sum(d.screened == DROPPED_RHO for d in pool_draws),
            "pass_rho": sum(d.screened is None for d in pool_draws)}


# --- the bar (D3) ---


def bar_jobs(d: Draw, horizon: int) -> list[dict[str, Any]]:
    """The bar's jobs on a draw: every episode at replicates 0 and 1 (the job fields `side_effect_job` reads)."""
    e = d.entry()
    return [{"arm": BAR, "kind": "monitor_base", "subject": BAR, "world": e.id, "size": e.size, "regime": e.regime,
             "world_seed": e.world_seed, "generator": e.generator, "episode": int(ep), "replicate": int(r),
             "horizon": int(horizon), "models": ""}
            for ep in e.episode_seeds for r in REPLICATES]


def play_bar(job: Mapping[str, Any]) -> dict[str, str]:
    """One keyed bar episode on EXP-0131's path (`m6_final_read.final_job`'s base arm): the gate row with trace
    cells, or the job's failure row (`contract.job_failure`, never fatal)."""
    from ..eval.contract import job_failure
    from . import m6_imitation as im

    t0 = time.perf_counter()
    try:
        row = im.side_effect_job(dict(job))
        row["arm"] = BAR
        row["seconds"] = repr(time.perf_counter() - t0)
        return row
    except Exception as exc:  # noqa: BLE001 - recorded as the job's failure; the run is then invalid
        return job_failure(job, exc).to_dict()


def is_failure(row: Mapping[str, str]) -> bool:
    return "scope" in row and "check" in row


def is_bar_row(row: Mapping[str, str]) -> bool:
    """A bar row, or a bar job's failure row; the selection reads nothing else."""
    return row.get("subject") == BAR if is_failure(row) else row.get("arm") == BAR


def _f(s: str | None) -> float | None:
    return None if s in (None, "", "None") else float(s)


@dataclass(frozen=True)
class BarOutcome:
    world: str
    complete: bool
    dead: tuple[tuple[int, int], ...] = ()  # (episode, replicate) where the bar died
    fill: float | None = None
    units: float | None = None


def bar_outcome(d: Draw, rows: Sequence[Mapping[str, str]]) -> BarOutcome:
    """The draw's bar filters from its bar rows only (rows of any other arm are ignored): complete only when every
    (episode, replicate) has one row; fill = the mean of fulfilled / ordered units over those rows (a row that
    ordered nothing adds no fill, as `order_es_worlds.world_outcome`)."""
    have: dict[tuple[int, int], Mapping[str, str]] = {}
    for r in rows:
        if is_bar_row(r) and not is_failure(r) and r.get("world") == d.world:
            have[(int(r["episode"]), int(r["replicate"]))] = r
    want = [(int(ep), int(rep)) for ep in d.episodes for rep in REPLICATES]
    if not set(want) <= set(have):
        return BarOutcome(d.world, False)
    dead = tuple(k for k in want if have[k]["dead"] == "true")
    fills = []
    for k in want:
        o, f = _f(have[k]["ordered_units"]), _f(have[k]["fulfilled_units"])
        if o and f is not None:
            fills.append(f / o)
    return BarOutcome(d.world, True, dead, fmean(fills) if fills else None,
                      fmean(float(have[k]["units"]) for k in want))


def draw_status(d: Draw, o: BarOutcome | None) -> str:
    if d.screened is not None:
        return d.screened
    if o is None:
        return UNPLAYED
    if not o.complete:
        return INCOMPLETE
    if o.dead:
        return DROPPED_BAR_DEAD
    if o.fill is not None and o.fill >= SATURATION_FILL:
        return DROPPED_SATURATED
    return KEPT


@dataclass
class Selection:
    """One size's place in the fixed order: `wave` = draws to play next; `status` None while waves remain."""

    size: int
    status: str | None
    kept: list[Draw] = field(default_factory=list)
    wave: list[Draw] = field(default_factory=list)
    statuses: dict[str, str] = field(default_factory=dict)
    outcomes: dict[str, BarOutcome] = field(default_factory=dict)
    reason: str = ""


def bar_subject(horizon: int) -> str:
    """The `subject` cell of a bar row at `horizon` (`side_effect_job`'s label)."""
    return f"monitor_base@h{int(horizon)}"


def failure_keys(rows: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """Every bar job's failure row as its key and check, sorted."""
    return sorted(({k: str(r.get(k, "")) for k in ("world", "episode", "replicate", "check", "error_type")}
                   for r in rows if is_bar_row(r) and is_failure(r)),
                  key=lambda x: (x["world"], x["episode"], x["replicate"], x["check"]))


def row_problems(pool_draws: Sequence[Draw], rows: Sequence[Mapping[str, str]], horizon: int) -> list[str]:
    """Bar rows of this pool's worlds that make the screen invalid, whatever the world's status: a failed job
    (D8), a row of another horizon or subject, a key that is no job of this read, a duplicate key."""
    eps = {d.world: set(d.episodes) for d in pool_draws}
    out: list[str] = []
    seen: set[tuple[str, int, int]] = set()
    for r in rows:
        w = str(r.get("world"))
        if not is_bar_row(r) or w not in eps:
            continue
        key = (w, int(r["episode"]), int(r["replicate"]))
        if is_failure(r):
            out.append(f"bar job {key} failed ({r.get('check')}: {r.get('error_type')})")
            continue
        if str(r.get("horizon")) != str(horizon) or r.get("subject") != bar_subject(horizon):
            out.append(f"bar row {key} has horizon {r.get('horizon')!r} / subject {r.get('subject')!r}, "
                       f"registered {horizon}")
        if key[1] not in eps[w] or key[2] not in REPLICATES:
            out.append(f"bar row {key} is not a job of this read")
        if key in seen:
            out.append(f"duplicate bar row {key}")
        seen.add(key)
    return out


def select(pool_draws: Sequence[Draw], rows: Sequence[Mapping[str, str]], *, target: int, floor: int,
           horizon: int, wave_min: int = 0, attempted: frozenset[str] | set[str] = frozenset()) -> Selection:
    """Walk the fixed order: count kept worlds and, for unplayed draws, queue them while kept + queued < target
    (then up to `wave_min` more, for idle workers; they never change the selection). Every played draw before
    the target is reached counts; a played (or `attempted`) draw with a missing bar row -> invalid. The pool
    exhausted: >= target -> complete, >= floor -> short_of_target, else no_eligible. Any `row_problems` (a failed
    bar job anywhere in the pool, a row of another horizon, a duplicate) -> invalid, before the walk."""
    size = pool_draws[0].size if pool_draws else 0
    sel = Selection(size, None)
    problems = row_problems(pool_draws, rows, horizon)
    if problems:
        sel.status = INVALID
        sel.reason = f"{len(problems)} bar row problems: " + "; ".join(problems[:5])
        return sel
    by_world: dict[str, list[Mapping[str, str]]] = {}
    for r in rows:
        if is_bar_row(r):
            by_world.setdefault(str(r.get("world")), []).append(r)
    pending: list[Draw] = []
    extra: list[Draw] = []
    for d in pool_draws:
        if d.screened is not None:  # offline screens are recorded over the whole pool
            sel.statuses[d.world] = d.screened
            continue
        if len(sel.kept) >= target:
            sel.statuses[d.world] = NOT_NEEDED
            continue
        mine = by_world.get(d.world, [])
        o = bar_outcome(d, mine)
        played = bool(mine) or d.world in attempted
        if len(sel.kept) + len(pending) >= target:
            if played:  # a played draw after the queued ones: its status waits for the queue
                sel.statuses[d.world] = UNPLAYED
            elif len(pending) + len(extra) < wave_min:
                extra.append(d)
                sel.statuses[d.world] = UNPLAYED
            else:
                sel.statuses[d.world] = NOT_NEEDED
            continue
        st = draw_status(d, o if played else None)
        sel.statuses[d.world] = st
        if played:
            sel.outcomes[d.world] = o
        if st == UNPLAYED:
            pending.append(d)
        elif st == KEPT:
            sel.kept.append(d)
        elif st == INCOMPLETE:
            sel.status, sel.reason = INVALID, f"{d.world} has missing bar rows"
            return sel
    if pending:
        sel.wave = pending + extra
        return sel
    for d in extra:  # nothing pending: the extras were not needed
        sel.statuses[d.world] = NOT_NEEDED
    if len(sel.kept) >= target:
        sel.status = COMPLETE
    elif len(sel.kept) >= floor:
        sel.status = SHORT_OF_TARGET
        sel.reason = f"pool exhausted at {len(sel.kept)} eligible worlds (target {target}, floor {floor})"
    else:
        sel.status = NO_ELIGIBLE
        sel.reason = f"only {len(sel.kept)} eligible worlds in the pool of {len(pool_draws)} (< floor {floor})"
    return sel


Player = Callable[[Sequence[Mapping[str, Any]]], list[dict[str, str]]]


def screen(pools: Mapping[int, Sequence[Draw]], play: Player, *, rows: Sequence[Mapping[str, str]] = (),
           horizons: Mapping[int, int] | None = None, targets: Mapping[int, int] | None = None,
           floors: Mapping[int, int] | None = None, wave_min: int = 0,
           on_wave: Callable[[list[dict[str, str]]], None] | None = None
           ) -> tuple[dict[int, Selection], list[dict[str, str]]]:
    """Play the bar in waves (both sizes' waves together) until every size has a status. `rows` = rows already
    played (a resume replays the waves from them); `play` runs a list of jobs and returns their rows (a failure row
    for a failed job); `on_wave` sees each wave's new rows (per-segment saves)."""
    horizons = HORIZONS if horizons is None else horizons
    targets = TARGET if targets is None else targets
    floors = FLOOR if floors is None else floors
    have = [dict(r) for r in rows]
    attempted: set[str] = set()
    while True:
        sels = {s: select(pools[s], have, target=targets[s], floor=floors[s], horizon=horizons[s],
                          wave_min=wave_min, attempted=attempted) for s in pools}
        known = {d.world for ds in pools.values() for d in ds}
        foreign = sorted({str(r.get("world")) for r in have if is_bar_row(r) and r.get("world") not in known})
        if foreign:
            for sel in sels.values():
                sel.status, sel.reason = INVALID, f"bar rows of worlds outside the pools: {foreign[:5]}"
            return sels, have
        jobs = [j for s, sel in sels.items() for d in sel.wave for j in bar_jobs(d, horizons[s])]
        if not jobs or any(sel.status == INVALID for sel in sels.values()):
            return sels, have
        attempted.update(str(j["world"]) for j in jobs)
        new = [dict(r) for r in play(jobs)]
        have.extend(new)
        if on_wave is not None:
            on_wave(new)


def exit_status(sels: Mapping[int, Selection]) -> int:
    if any(s.status == INVALID for s in sels.values()):
        return INVALID_EXIT
    if any(s.status == NO_ELIGIBLE for s in sels.values()):
        return NO_ELIGIBLE_EXIT
    return 0


# --- the selection file ---


ROW_FIELDS = ("world", "episode", "replicate", "arm", "subject", "horizon", "units", "dead", "ordered_units",
              "fulfilled_units", "demand_digest", "shock_digest")


def bar_rows_sha256(rows: Sequence[Mapping[str, str]]) -> str:
    """The hash of the bar rows the selection read (identity and filter fields, sorted)."""
    keep = sorted((tuple(str(r.get(k, "")) for k in ROW_FIELDS) for r in rows
                   if is_bar_row(r) and not is_failure(r)))
    return hashlib.sha256(_canonical(keep)).hexdigest()


def _world_doc(d: Draw, st: str, o: BarOutcome | None) -> dict[str, Any]:
    doc: dict[str, Any] = {"world": d.world, "index": d.index, "world_seed": int(d.point.seed), "status": st,
                           "episodes": list(d.episodes), "rho": d.rho}
    if d.screened in (SKIPPED_RESERVED, SKIPPED_DUPLICATE):
        doc["hits"] = [dict(h) for h in d.detail.get("hits", [])]
    if o is not None and o.complete:
        doc["bar"] = {"dead": [list(k) for k in o.dead], "fill": o.fill, "units": o.units}
    if st == KEPT:
        e = d.entry()
        doc["entry"] = {"id": e.id, "size": e.size, "regime": e.regime, "world_seed": e.world_seed,
                        "episode_seeds": list(e.episode_seeds), "generator": e.generator}
    return doc


def selection_inputs(*, dry_run: bool, pools: Mapping[int, int], horizons: Mapping[int, int],
                     targets: Mapping[int, int], floors: Mapping[int, int],
                     reserved: Reserved,
                     shock_window: Sequence[int] | None) -> dict[str, Any]:
    from ..eval.atlas import SATURATION_FILL as ATLAS_SATURATION
    from ..eval.world_space import GENERATOR_VERSION

    if ATLAS_SATURATION != SATURATION_FILL:
        raise ValueError(f"atlas saturation fill {ATLAS_SATURATION} != {SATURATION_FILL}")
    return {"atlas_name": ATLAS_NAME, "generator_version": GENERATOR_VERSION, "stage": stage_name(dry_run),
            "dry_run": dry_run, "pool": {str(s): int(n) for s, n in pools.items()},
            "target": {str(s): int(n) for s, n in targets.items()},
            "floor": {str(s): int(n) for s, n in floors.items()},
            "horizon": {str(s): int(n) for s, n in horizons.items()},
            "episodes_per_world": EPISODES_PER_WORLD, "replicates": list(REPLICATES),
            "shock_window": None if shock_window is None else list(shock_window),
            "filters": [f"measured rho > {RHO_LOADED} (offline)",
                        "the bar alive on every episode at replicates 0 and 1",
                        f"the bar's fill < {SATURATION_FILL}"],
            "bar": "k5_rf5 + MWWk: m6_imitation.side_effect_job(kind='monitor_base'), EXP-0131's base path",
            "reserved": {"sources": {k: len(v) for k, v in sorted(reserved.items())},
                         "sha256": reserved_digest(reserved)}}


def selection_doc(sels: Mapping[int, Selection], pools: Mapping[int, Sequence[Draw]],
                  rows: Sequence[Mapping[str, str]], inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Every draw with its status (and reason fields), the kept worlds as job-path entries, the per-size status, the
    bar rows' hash; content-hashed."""
    per: dict[str, Any] = {}
    for s, sel in sorted(sels.items()):
        ws = [_world_doc(d, sel.statuses.get(d.world, NOT_NEEDED), sel.outcomes.get(d.world)) for d in pools[s]]
        per[str(s)] = {"status": sel.status, "reason": sel.reason, "kept": [d.world for d in sel.kept],
                       "counts": {st: sum(w["status"] == st for w in ws)
                                  for st in sorted({w["status"] for w in ws})},
                       "worlds": ws}
    doc = {"format": SELECTION_FORMAT, "inputs": dict(inputs), "sizes": per,
           "bar_rows": sum(is_bar_row(r) and not is_failure(r) for r in rows),
           "bar_rows_sha256": bar_rows_sha256(rows), "failed_jobs": failure_keys(rows),
           "exit_status": exit_status(sels)}
    doc["content_hash"] = content_hash(doc)
    return doc


def write_selection(out_dir: str | Path, doc: Mapping[str, Any]) -> str:
    """Write `selection.json`; returns its file SHA-256 (task 1.2 records it before any learned-stack job)."""
    path = Path(out_dir) / SELECTION_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_selection(path: str | Path, sha256: str | None = None) -> dict[str, Any]:
    """A selection file whose content hash (and, given, file SHA-256) verifies; refuses otherwise."""
    p = Path(path)
    raw = p.read_bytes()
    if sha256 is not None and hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"{p}: file SHA-256 differs from the recorded {sha256}")
    doc = json.loads(raw)
    if doc.get("format") != SELECTION_FORMAT or doc.get("content_hash") != content_hash(doc):
        raise ValueError(f"{p}: not a verified {SELECTION_FORMAT} file")
    return doc


def kept_entries(doc: Mapping[str, Any], size: int) -> list[dict[str, Any]]:
    """The kept worlds at `size`, in index order, as job-path entries (task 1.2's only source of candidate
    worlds)."""
    ws = {w["world"]: w for w in doc["sizes"][str(size)]["worlds"]}
    return [ws[w]["entry"] for w in doc["sizes"][str(size)]["kept"]]


def build_pools(*, dry_run: bool = False, pools: Mapping[int, int] | None = None,
                reserved: Reserved | None = None,
                shock_window: Sequence[int] | None = None) -> dict[int, list[Draw]]:
    """Both sizes' pools, 12 then 42, sharing the duplicate check."""
    pools = POOL if pools is None else pools
    reserved = reserved_seeds() if reserved is None else reserved
    seen: set[int] = set()
    return {s: draws(s, pool=pools[s], reserved=reserved, seen=seen, dry_run=dry_run, shock_window=shock_window)
            for s in pools}


def run_screen(out_dir: str | Path, play: Player, *, dry_run: bool = False,
               pools: Mapping[int, int] | None = None, horizons: Mapping[int, int] | None = None,
               targets: Mapping[int, int] | None = None, floors: Mapping[int, int] | None = None,
               reserved: Reserved | None = None,
               shock_window: Sequence[int] | None = None, rows: Sequence[Mapping[str, str]] = (),
               wave_min: int = 0, on_wave: Callable[[list[dict[str, str]]], None] | None = None
               ) -> tuple[dict[str, Any], str, list[dict[str, str]]]:
    """The bar screen end to end: pools, waves, `selection.json` -> (doc, file SHA-256, bar rows). The caller
    exits with `doc["exit_status"]` (3 below a floor, 2 invalid) before any learned-stack job."""
    pools = POOL if pools is None else pools
    horizons = HORIZONS if horizons is None else horizons
    targets = TARGET if targets is None else targets
    floors = FLOOR if floors is None else floors
    reserved = reserved_seeds() if reserved is None else reserved
    pd = build_pools(dry_run=dry_run, pools=pools, reserved=reserved, shock_window=shock_window)
    sels, have = screen(pd, play, rows=rows, horizons=horizons, targets=targets, floors=floors, wave_min=wave_min,
                        on_wave=on_wave)
    inputs = selection_inputs(dry_run=dry_run, pools=pools, horizons=horizons, targets=targets, floors=floors,
                              reserved=reserved, shock_window=shock_window)
    doc = selection_doc(sels, pd, have, inputs)
    return doc, write_selection(out_dir, doc), have


def serial_player(jobs: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Play bar jobs in this process (local smokes; task 1.2 supplies the pod's worker pool)."""
    return [play_bar(j) for j in jobs]
