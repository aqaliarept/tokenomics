"""The independent confirmation read of M6's result, F40 + v15 turn heads, on fresh worlds at 12 and 42 producers
(add-m6-independent-read). Task 1.1: the fresh worlds and the bar screen (design.md D2, D3). Task 1.2: the arms,
the job layer, segments and the blind resume, `--mode timing` / `size` / `run` and the refusals (D1, D4, D7, D8;
the section "task 1.2" below). Task 1.3: the reading, the maps, `RESULT.md`'s skeleton and `--mode recompute` (D5, D6;
the section "the reading" below). Task 1.5: the pre-registration v27 (`--mode freeze`, pinned in `PREREG_V27_SHA256`;
the section "task 1.5" below). Rework R1 (director decision 2026-11-27, D2-D4): selection rows are never reading
rows.

Fresh worlds (D2): the Latin hypercube of the world-space generator under the atlas name `ATLAS_NAME`, the atlas
lever distribution, a pool of `POOL` draws per size in index order (as `order_es_worlds.fresh_candidates` under its
own name). Each world gets `EPISODES_PER_WORLD` **screening** episodes of the stage `SCREEN_STAGE` (the bar only) and
`EPISODES_PER_WORLD` **reading** episodes of the stage `STAGE` (every arm, the bar included); the two stages share no
seed. A draw whose world seed or one of whose episode seeds (either stage) is reserved is skipped and recorded with
the seed and who holds it; the next draw takes its place. Reserved (`reserved_seeds`): everything
`order_es_worlds.reserved_seeds` lists (except this set's own source, `RESERVED_SOURCE`, task 1.4's), every
`m4-es-train-v1` world seed (the first `registry.M4_RESERVED_INDICES` indices at 12 and 42, as the gate's region draws
reserve them), and the episode seeds of every stage played since on any world those runs used:
`m6_credit_horizon.contrast_earlier_stages` (M4 training and validation, M5's held-out, every M6 stage, the
credit-horizon stages incl. `m6-credit-horizon-contrast`, real and dry) at their first `EARLIER_DEPTH` episodes on
every atlas v1 sample world (12 and 42) and every `m4-es-train-v1` pool draw. The fork audit and the RL stages played
those stages' world-episodes and draw no episode seed of their own. A superset: it reserves seeds never played, never
misses one played.

Eligibility (D3), decided by the bar alone on the screening episodes only, in this order: measured rho > 0.28
(offline); the bar (k5_rf5 + MWWk, EXP-0131's path `m6_imitation.side_effect_job(kind="monitor_base")`) alive on both
screening episodes at replicates 0 and 1; the bar's fill (mean fulfilled / ordered consumer units over those four
rows) < 0.95. Worlds are played in waves in index order until `TARGET` are kept per size; a wave holds the fewest
draws that can still reach the target (or `wave_min`, for idle workers), so the selection equals playing the whole
pool and keeping the first eligible worlds. Fewer than `FLOOR` eligible worlds in the pool: the read does not run
(exit 3).

The selection file (`selection.json`, content-hashed) lists every draw with its status and reason, its screening
and reading episodes, the kept worlds as job-path entries (their reading episodes), and the hash of the screening
rows it was decided from. The reading jobs (every arm, the bar included, on the reading episodes) are built only
from a selection file that `load_selection` verifies, after its lock; a reading row of a screening episode, or of
another stage, makes the run invalid (`stage_problems`).
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import json
import math
import os
import re
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from statistics import fmean
from typing import Any

ATLAS_NAME = "m6-indep-v1"  # world seeds / ids of the fresh draws hash this (D2)
STAGE = "m6-indep-read"  # episode-seed salt of every reading world-episode: every arm, the bar included (D2, D4)
SCREEN_STAGE = "m6-indep-screen"  # episode-seed salt of the bar's screening episodes; never a reading row (D2, D3)
DRY_SUFFIX = "-dry"  # a dry run's episode salt: the registered stages stay unplayed until the real run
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
SELECTION_FORMAT = "m6-indep-selection-v2"  # v2: screening episodes apart (R1)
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
    """The reading stage's salt."""
    return STAGE + (DRY_SUFFIX if dry_run else "")


def screen_stage_name(dry_run: bool) -> str:
    """The screening stage's salt."""
    return SCREEN_STAGE + (DRY_SUFFIX if dry_run else "")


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
    """One fresh draw in index order: its point, reading episodes (`episodes`, every arm), screening episodes
    (`screen_episodes`, the bar only, deciding the selection), offline rho and its offline screening."""

    point: Any  # world_space.WorldPoint
    episodes: tuple[int, ...]  # the reading stage's episodes: the job-path entry's episode seeds
    rho: float | None  # None when skipped before measuring
    screened: str | None = None  # SKIPPED_RESERVED / SKIPPED_DUPLICATE / DROPPED_RHO, else None (playable)
    detail: Mapping[str, Any] = field(default_factory=dict)
    screen_episodes: tuple[int, ...] = ()  # the screening stage's episodes (none for a timing draw)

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


_DEFAULT = object()  # `draws(screen_stage=...)` not given: the read's screening stage


def draws(size: int, *, pool: int | None = None, reserved: Reserved | None = None,
          seen: set[int] | None = None, dry_run: bool = False,
          shock_window: Sequence[int] | None = None, atlas: str = ATLAS_NAME,
          stage: str | None = None, episodes: int = EPISODES_PER_WORLD,
          screen_stage: Any = _DEFAULT) -> list[Draw]:
    """The pool at `size` in index order, each screened offline: a reserved world or episode seed (reading or
    screening stage) -> skipped (the seed, its kind and its holder recorded); a seed an earlier draw holds (`seen`,
    shared across sizes), or one seed twice in a draw (the stages share no seed) -> skipped; rho <= 0.28 -> dropped.
    `shock_window` (dry runs) moves shock onsets for short horizons; the seeds are unchanged. `atlas` / `stage` /
    `screen_stage` default to the read's; the timing worlds (task 2.1) pass their own and no screening stage
    (`timing_draw`). `episodes` < 2 only in a dry run (a prefix of the registered episodes' order, both stages)."""
    from ..eval.world_space import episode_seeds, sample_worlds
    from .order_es_worlds import _rho

    reserved = reserved_seeds() if reserved is None else reserved
    seen = set() if seen is None else seen
    salt = stage_name(dry_run) if stage is None else stage
    ssalt = screen_stage_name(dry_run) if screen_stage is _DEFAULT else screen_stage
    out = []
    for point in sample_worlds(atlas, size, POOL[size] if pool is None else pool):
        if shock_window is not None:
            point = replace(point, shock_window=tuple(shock_window))
        eps = tuple(int(e) for e in episode_seeds(point.world_id, episodes, salt))
        seps = () if ssalt is None else tuple(int(e) for e in episode_seeds(point.world_id, episodes, ssalt))
        seeds = (int(point.seed), *eps, *seps)
        kinds = ("world", *(["episode"] * len(eps)), *(["screen_episode"] * len(seps)))
        hit = [{"seed": s, "kind": k, "source": h}
               for s, k in zip(seeds, kinds) if (h := holder(reserved, s)) is not None]
        # a seed an earlier draw holds, or one seed twice in this draw (e.g. a screening seed equal to a reading
        # one): both occurrences recorded with their kinds
        dup = [{"seed": s, "kind": k} for s, k in zip(seeds, kinds) if s in seen or seeds.count(s) > 1]
        if hit:
            out.append(Draw(point, eps, None, SKIPPED_RESERVED, {"hits": hit}, seps))
        elif dup:
            out.append(Draw(point, eps, None, SKIPPED_DUPLICATE, {"hits": dup}, seps))
        else:
            seen.update(seeds)
            rho = float(_rho(point))
            out.append(Draw(point, eps, rho, None if rho > RHO_LOADED else DROPPED_RHO, {"rho": rho}, seps))
    return out


def pool_summary(pool_draws: Sequence[Draw]) -> dict[str, Any]:
    """Offline counts of a pool: draws, reserved / duplicate skips, how many pass rho > 0.28."""
    return {"draws": len(pool_draws),
            "skipped_reserved": sum(d.screened == SKIPPED_RESERVED for d in pool_draws),
            "skipped_duplicate": sum(d.screened == SKIPPED_DUPLICATE for d in pool_draws),
            "dropped_rho": sum(d.screened == DROPPED_RHO for d in pool_draws),
            "pass_rho": sum(d.screened is None for d in pool_draws)}


# --- the bar (D3) ---


def _bar_job(entry: Mapping[str, Any], episode: int, replicate: int, horizon: int, stage: str) -> dict[str, Any]:
    """One bar job (the job fields `side_effect_job` reads) at a (world, episode, replicate) of `stage`."""
    return {"arm": BAR, "kind": "monitor_base", "subject": BAR, "world": entry["id"], "size": int(entry["size"]),
            "regime": entry["regime"], "world_seed": int(entry["world_seed"]), "generator": entry["generator"],
            "episode": int(episode), "replicate": int(replicate), "horizon": int(horizon), "models": "",
            "stage": stage}


def entry_dict(d: Draw) -> dict[str, Any]:
    """The draw's job-path entry (reading episodes) as the selection file records it."""
    e = d.entry()
    return {"id": e.id, "size": e.size, "regime": e.regime, "world_seed": e.world_seed,
            "episode_seeds": list(e.episode_seeds), "generator": e.generator}


def bar_jobs(d: Draw, horizon: int, *, stage: str = SCREEN_STAGE) -> list[dict[str, Any]]:
    """The bar's **screening** jobs on a draw: every screening episode at replicates 0 and 1. Never a reading job:
    the reading's bar jobs come from the locked selection (`read_jobs`). `stage` = the screening salt (stamped on the
    rows)."""
    ent = entry_dict(d)
    return [_bar_job(ent, ep, r, horizon, stage) for ep in d.screen_episodes for r in REPLICATES]


def play_bar(job: Mapping[str, Any]) -> dict[str, str]:
    """One keyed bar episode on EXP-0131's path (`m6_final_read.final_job`'s base arm, through `play_job`): the
    gate row with trace cells and the reward's terms, or the job's failure row (`contract.job_failure`, never
    fatal)."""
    return play_job(job)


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
    """The draw's bar filters from its bar rows on the screening episodes only (rows of any other arm, and bar rows
    of a reading episode, are ignored): complete only when every screening (episode, replicate) has one row; fill = the mean of fulfilled / ordered units over those rows (a row that
    ordered nothing adds no fill, as `order_es_worlds.world_outcome`)."""
    have: dict[tuple[int, int], Mapping[str, str]] = {}
    for r in rows:
        if is_bar_row(r) and not is_failure(r) and r.get("world") == d.world:
            have[(int(r["episode"]), int(r["replicate"]))] = r
    want = [(int(ep), int(rep)) for ep in d.screen_episodes for rep in REPLICATES]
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
    (D8), a row of another horizon or subject, a key that is no screening job (a reading episode's row included), a
    duplicate key."""
    eps = {d.world: set(d.screen_episodes) for d in pool_draws}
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
            out.append(f"bar row {key} is not a screening job of this read")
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
           on_wave: Callable[[list[dict[str, str]]], None] | None = None, stage: str = SCREEN_STAGE
           ) -> tuple[dict[int, Selection], list[dict[str, str]]]:
    """Play the bar on the screening episodes in waves (both sizes' waves together) until every size has a status.
    `rows` = screening rows already played (a resume replays the waves from them); `play` runs a list of jobs and
    returns their rows (a failure row for a failed job); `on_wave` sees each wave's new rows (per-segment saves);
    `stage` = the screening salt the jobs carry."""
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
        jobs = [j for s, sel in sels.items() for d in sel.wave for j in bar_jobs(d, horizons[s], stage=stage)]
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
                           "episodes": list(d.episodes), "screen_episodes": list(d.screen_episodes), "rho": d.rho}
    if d.screened in (SKIPPED_RESERVED, SKIPPED_DUPLICATE):
        doc["hits"] = [dict(h) for h in d.detail.get("hits", [])]
    if o is not None and o.complete:
        doc["bar"] = {"dead": [list(k) for k in o.dead], "fill": o.fill, "units": o.units}
    if st == KEPT:
        doc["entry"] = entry_dict(d)
    return doc


def selection_inputs(*, dry_run: bool, pools: Mapping[int, int], horizons: Mapping[int, int],
                     targets: Mapping[int, int], floors: Mapping[int, int],
                     reserved: Reserved,
                     shock_window: Sequence[int] | None, episodes: int = EPISODES_PER_WORLD) -> dict[str, Any]:
    from ..eval.atlas import SATURATION_FILL as ATLAS_SATURATION
    from ..eval.world_space import GENERATOR_VERSION

    if ATLAS_SATURATION != SATURATION_FILL:
        raise ValueError(f"atlas saturation fill {ATLAS_SATURATION} != {SATURATION_FILL}")
    return {"atlas_name": ATLAS_NAME, "generator_version": GENERATOR_VERSION, "stage": stage_name(dry_run),
            "screen_stage": screen_stage_name(dry_run), "dry_run": dry_run, "pool": {str(s): int(n) for s, n in pools.items()},
            "target": {str(s): int(n) for s, n in targets.items()},
            "floor": {str(s): int(n) for s, n in floors.items()},
            "horizon": {str(s): int(n) for s, n in horizons.items()},
            "episodes_per_world": int(episodes), "replicates": list(REPLICATES),
            "shock_window": None if shock_window is None else list(shock_window),
            "filters": [f"measured rho > {RHO_LOADED} (offline)",
                        "the bar alive on every screening episode at replicates 0 and 1",
                        f"the bar's fill on the screening episodes < {SATURATION_FILL}"],
            "selection_rows": "the bar's screening episodes only; never reading rows (design.md D3)",
            "bar": "k5_rf5 + MWWk: m6_imitation.side_effect_job(kind='monitor_base'), EXP-0131's base path",
            "reserved": {"sources": {k: len(v) for k, v in sorted(reserved.items())},
                         "sha256": reserved_digest(reserved)}}


def selection_doc(sels: Mapping[int, Selection], pools: Mapping[int, Sequence[Draw]],
                  rows: Sequence[Mapping[str, str]], inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Every draw with its status (and reason fields), its screening and reading episodes, the kept worlds as job-path
    entries (reading episodes), the per-size status, the screening rows' hash; content-hashed."""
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
    """Write `selection.json`; returns its file SHA-256 (the lock records it before any reading job)."""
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
    """The kept worlds at `size`, in index order, as job-path entries with their reading episodes (the only source of
    reading jobs)."""
    ws = {w["world"]: w for w in doc["sizes"][str(size)]["worlds"]}
    return [ws[w]["entry"] for w in doc["sizes"][str(size)]["kept"]]


def build_pools(*, dry_run: bool = False, pools: Mapping[int, int] | None = None,
                reserved: Reserved | None = None,
                shock_window: Sequence[int] | None = None,
                episodes: int = EPISODES_PER_WORLD) -> dict[int, list[Draw]]:
    """Both sizes' pools, 12 then 42, sharing the duplicate check."""
    pools = POOL if pools is None else pools
    reserved = reserved_seeds() if reserved is None else reserved
    seen: set[int] = set()
    return {s: draws(s, pool=pools[s], reserved=reserved, seen=seen, dry_run=dry_run, shock_window=shock_window,
                     episodes=episodes)
            for s in pools}


def run_screen(out_dir: str | Path, play: Player, *, dry_run: bool = False,
               pools: Mapping[int, int] | None = None, horizons: Mapping[int, int] | None = None,
               targets: Mapping[int, int] | None = None, floors: Mapping[int, int] | None = None,
               reserved: Reserved | None = None,
               shock_window: Sequence[int] | None = None, rows: Sequence[Mapping[str, str]] = (),
               wave_min: int = 0, on_wave: Callable[[list[dict[str, str]]], None] | None = None,
               episodes: int = EPISODES_PER_WORLD) -> tuple[dict[str, Any], str, list[dict[str, str]]]:
    """The bar screen end to end on the screening episodes: pools, waves, `selection.json` -> (doc, file SHA-256,
    screening rows). The caller exits with `doc["exit_status"]` (3 below a floor, 2 invalid) before any reading
    job."""
    pools = POOL if pools is None else pools
    horizons = HORIZONS if horizons is None else horizons
    targets = TARGET if targets is None else targets
    floors = FLOOR if floors is None else floors
    reserved = reserved_seeds() if reserved is None else reserved
    pd = build_pools(dry_run=dry_run, pools=pools, reserved=reserved, shock_window=shock_window, episodes=episodes)
    sels, have = screen(pd, play, rows=rows, horizons=horizons, targets=targets, floors=floors, wave_min=wave_min,
                        on_wave=on_wave, stage=screen_stage_name(dry_run))
    inputs = selection_inputs(dry_run=dry_run, pools=pools, horizons=horizons, targets=targets, floors=floors,
                              reserved=reserved, shock_window=shock_window, episodes=episodes)
    doc = selection_doc(sels, pd, have, inputs)
    return doc, write_selection(out_dir, doc), have


def serial_player(jobs: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Play bar jobs in this process (local smokes; `run` uses the worker pool)."""
    return [play_bar(j) for j in jobs]


# --- task 1.2: arms, jobs, segments, blind resume, timing, size, refusals (design.md D1, D4, D7, D8) ---
#
# Arms (D1): `f40_v15` deciding (F40 + v15 heads), `f40_def` (F40 + the default turns) and `imit` (the EXP-0110
# start, EXP-0100's imitated stack, default turns) reported, all through `m6_final_read.final_job`, i.e.
# `m6_onpolicy.load_start` + `deployed_policies` in the producer-turn env; the bar k5_rf5 + MWWk on EXP-0131's base
# path. Every arm of a world-episode plays the same `DrawKey(world, episode, replicate)`, replicates 0 and 1 (D4).
# The bar is an arm of the reading episodes like the others (D3, D4; R1): played after the selection lock, in the
# same wave as the learned arms, its rows stamped like theirs. Its screening rows never enter a reading.

DECIDING = "f40_v15"
F40_DEF = "f40_def"
IMIT = "imit"
LEARNED_ARMS = (DECIDING, F40_DEF, IMIT)
ARMS = (*LEARNED_ARMS, BAR)
# = m6_final_read.TURN_MODELS_SHA256 / REPLENISH_MODELS_SHA256 (a test checks equality; that module imports torch)
TURN_MODELS_SHA256 = "c62a3ce88befa54754cfe7407aebd0c2b3b12209ec7208d33fa9cf2674cbb2d8"  # EXP-0126 models.pt
START_MODELS_SHA256 = "697d94c08321fffe08cb6a44bfeaba14988da21821cbed502ec78d54fb528d2c"  # EXP-0110 start_models.pt
PREREG_V27_PATH = Path(__file__).resolve().parent / "registry" / "m6_prereg_v27.json"
PREREG_V27_SHA256: str | None = "46e3162c67531d2b1c35eb83334a6363a16d8c46115f87e5c264dfa58d152475"  # v27 (task 1.5)
LEDGER_KEY = "held-out/m6-indep-v1"
# the timing worlds (task 2.1; supervisor decision 2026-11-27): their own atlas name, never a pool world
TIMING_ATLAS = "m6-indep-v1-timing"
TIMING_STAGE = "m6-indep-timing"
TIMING_POOL = 8  # the timing LHS per size; the first playable draw is the timing world
RUN_FORMAT = "m6-indep-run-v2"  # v2 (R1): the bar plays the reading episodes; screening rows apart
TIMING_FORMAT = "m6-indep-timing-v2"  # v2 (R1): the bar timed on a screening and on a reading episode
SIZES_FORMAT = "m6-indep-sizes-v2"  # v2 (R1): the estimate prices the bar on the reading episodes
RUN_FILE = "run.json"
LOCK_FILE = "selection_lock.json"
SEGMENTS = "segments"
SCREEN_SEGMENT = "screen"  # segments/screen_NNNN.jsonl: one bar screening wave each
READ_SEGMENT = "read"  # segments/read_NNNN.jsonl: reading rows (every arm, the bar included)
ROWS_FILE = "episode_rows.jsonl"  # the reading rows only
SCREEN_ROWS_FILE = "screen_rows.jsonl"  # the screening rows the selection was decided from (reported, never read)
LIVE_FILE = "rows.live.jsonl"
READING_FILE = "reading.json"
SIZE_EXIT = 3  # sizes.json says the read must not run
HEX40 = re.compile(r"[0-9a-f]{40}")
FINISHED_AT = "finished_at"  # wall-clock stamp of every reading row (the lock must predate the earliest)
STAGE_FIELD = "stage"  # the episode stage of a job, stamped on its row by the worker pool

JobFn = Callable[[Mapping[str, Any]], dict[str, str]]


def timing_stage(dry_run: bool) -> str:
    return TIMING_STAGE + (DRY_SUFFIX if dry_run else "")


def confirmation_seeds() -> set[int]:
    """Every world and episode seed of this confirmation set (task 1.4's `order_es_worlds.reserved_seeds` source
    `RESERVED_SOURCE`): the whole pool at 12 and 42 (every draw, kept, dropped or skipped: a superset) with its
    reading-stage and screening-stage episodes, and the timing LHS with its timing-stage episodes. Seeds only: no
    reserved set, no rho, so `order_es_worlds` can call it cheaply."""
    from ..eval.world_space import episode_seeds, sample_worlds

    out: set[int] = set()
    timing = {s: TIMING_POOL for s in SIZES}
    for atlas, stages, pools in ((ATLAS_NAME, (STAGE, SCREEN_STAGE), POOL), (TIMING_ATLAS, (TIMING_STAGE,), timing)):
        for size, n in pools.items():
            for p in sample_worlds(atlas, size, n):
                out.add(int(p.seed))
                for stage in stages:
                    out.update(int(e) for e in episode_seeds(p.world_id, EPISODES_PER_WORLD, stage))
    return out


# --- one job: the deployed arms, the reward's terms ---


@contextlib.contextmanager
def _reward_terms(tracker: Any) -> Iterator[None]:
    """Attach `tracker` (env.potential.PotentialTracker) to the env `final_job` builds, on either path (the turn
    env of the learned arms, the bar's `side_effect_job` env), without copying either job function. Restored after
    the job; workers run one job at a time."""
    from . import m6_imitation as im
    from . import m6_onpolicy as op

    turn_env, episode_env = op.turn_env, im._episode_env

    def wrap(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def build(job: Any) -> Any:
            env = fn(job)
            tracker.attach(env)
            return env

        return build

    op.turn_env, im._episode_env = wrap(turn_env), wrap(episode_env)
    try:
        yield
    finally:
        op.turn_env, im._episode_env = turn_env, episode_env


def play_job(job: Mapping[str, Any]) -> dict[str, str]:
    """One keyed episode of `job["arm"]` on `m6_final_read.final_job` (EXP-0131's arms; `imit` = the start in both
    model slots with the default turns): the gate row (death, r_start / r_end, fills, holding, demand and shock
    digests) with trace cells, plus the reward's raw terms per episode (`term_units`, `term_rundown`,
    `term_starving`, `term_death`: Φ's terms at the side-effect X / Y, unweighted) and the guards' flags (`flag_*`,
    `order_es_validate.row_flags`). A job that raises, an action or observation outside its space (the contract
    monitor), or reward terms whose units differ from the row's -> the job's failure row (the run is invalid)."""
    from ..env.potential import PotentialTracker, PotentialWeights
    from ..eval.contract import job_failure
    from . import m6_final_read as fr
    from .order_es_validate import row_flags
    from .order_es_worlds import X_RUNDOWN, Y_STARVATION

    tracker = PotentialTracker(PotentialWeights(0.0, 0.0, 0.0, float(X_RUNDOWN), float(Y_STARVATION)))
    try:
        with _reward_terms(tracker):
            row = fr.final_job(dict(job))
        tot = tracker.totals()
        if not tracker.terms or abs(tot["units"] - float(row["units"])) > 1e-6:
            raise RuntimeError(f"reward terms not tracked: term units {tot['units']} != row units {row['units']}")
    except Exception as exc:  # noqa: BLE001 - recorded as the job's failure; the run is then invalid
        return job_failure(job, exc).to_dict()
    dead, rundown, starved = row_flags(row)
    row.update({"term_units": repr(tot["units"]), "term_rundown": repr(tot["rundown"]),
                "term_starving": repr(tot["starving"]), "term_death": repr(tot["death"]),
                "flag_dead": str(dead).lower(), "flag_rundown": str(rundown).lower(),
                "flag_starved": str(starved).lower()})
    return row


def arm_models(arm: str, turn_models: str, start_models: str) -> dict[str, str]:
    """The model slots `final_job` loads per arm (D1): F40 + v15 = EXP-0126 models.pt with the EXP-0110 start's
    replenish; `imit` = the start in both slots (no turn heads: the default turns)."""
    if arm in (DECIDING, F40_DEF):
        return {"turn_models": str(turn_models), "replenish_models": str(start_models), "models": str(turn_models)}
    if arm == IMIT:
        return {"turn_models": str(start_models), "replenish_models": str(start_models), "models": str(start_models)}
    raise ValueError(f"not a learned arm: {arm}")


def learned_jobs(entry: Mapping[str, Any], arms: Sequence[str], horizon: int, turn_models: str,
                 start_models: str, stage: str = STAGE) -> list[dict[str, Any]]:
    """The reading jobs on one kept world: every reading episode × replicate × arm (`arms` may hold the bar, which
    plays its EXP-0131 base path at the same keys)."""
    out = []
    for ep in entry["episode_seeds"]:
        for r in REPLICATES:
            for arm in arms:
                if arm == BAR:
                    out.append(_bar_job(entry, ep, r, horizon, stage))
                    continue
                out.append({"arm": arm, "subject": arm, "world": entry["id"], "size": int(entry["size"]),
                            "regime": entry["regime"], "world_seed": int(entry["world_seed"]),
                            "generator": entry["generator"], "episode": int(ep), "replicate": int(r),
                            "horizon": int(horizon), "generation": "0", "stage": stage,
                            **arm_models(arm, turn_models, start_models)})
    return out


def job_key(r: Mapping[str, Any]) -> tuple[str, str, str, str]:
    """(world, episode, replicate, arm); a failure row carries the arm as its `subject`."""
    arm = r.get("subject") if is_failure(r) else r.get("arm")
    return str(r["world"]), str(r["episode"]), str(r["replicate"]), str(arm)


# --- the plan (sizes.json) and the candidate jobs ---


@dataclass
class Plan:
    """What the read plays per size: the learned arms and how many kept worlds (the first in index order)."""

    arms: dict[int, list[str]]
    worlds: dict[int, int]

    def to_dict(self) -> dict[str, Any]:
        return {"arms": {str(s): list(a) for s, a in sorted(self.arms.items())},
                "worlds": {str(s): int(n) for s, n in sorted(self.worlds.items())}}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Plan":
        return cls({int(s): list(a) for s, a in d["arms"].items()}, {int(s): int(n) for s, n in d["worlds"].items()})


def default_plan() -> Plan:
    return Plan({s: list(LEARNED_ARMS) for s in SIZES}, dict(TARGET))


def plan_problems(plan: Plan, sizes: Sequence[int] = SIZES) -> list[str]:
    p = []
    for s in sizes:
        arms = plan.arms.get(s, [])
        if DECIDING not in arms:
            p.append(f"the plan drops {DECIDING} at {s} (never cut)")
        if set(arms) - set(LEARNED_ARMS) or len(set(arms)) != len(arms):
            p.append(f"the plan's arms at {s} are not distinct learned arms: {arms}")
    return p


def read_entries(doc: Mapping[str, Any], plan: Plan) -> dict[int, list[dict[str, Any]]]:
    """The read's worlds per size: the first `plan.worlds[size]` kept worlds of the verified selection."""
    return {s: kept_entries(doc, s)[:plan.worlds[s]] for s in plan.worlds}


def read_arms(plan: Plan, size: int) -> list[str]:
    """Every arm of the reading at `size`: the plan's learned arms and the bar (never cut)."""
    return [*plan.arms[size], BAR]


def read_jobs(selection_path: str | Path, selection_sha256: str, plan: Plan, horizons: Mapping[int, int],
              turn_models: str, start_models: str) -> list[dict[str, Any]]:
    """The reading jobs of every arm, the bar included, on the reading episodes, built only from a selection file
    whose SHA-256 was recorded (`load_selection` verifies it and its content hash) and whose screen ended with exit
    0. Longest first (42, then 12)."""
    if not selection_sha256:
        raise ValueError("no recorded selection SHA-256: reading jobs are built only from the hashed selection")
    doc = load_selection(selection_path, selection_sha256)
    if doc.get("exit_status") != 0:
        raise ValueError(f"the selection ended with exit {doc.get('exit_status')}: no reading job")
    stage = str(doc["inputs"]["stage"])
    jobs = [j for s, es in sorted(read_entries(doc, plan).items(), reverse=True) for e in es
            for j in learned_jobs(e, read_arms(plan, s), horizons[s], turn_models, start_models, stage)]
    return jobs


def collision_problems(entries: Sequence[Mapping[str, Any]], reserved: Reserved) -> list[str]:
    """A read world whose world or episode seed is reserved (spec: the run refuses and names the seed)."""
    p = []
    for e in entries:
        for kind, s in [("world", e["world_seed"]), *(("episode", x) for x in e["episode_seeds"])]:
            h = holder(reserved, int(s))
            if h is not None:
                p.append(f"{e['id']}: {kind} seed {int(s)} is reserved ({h})")
    return p


# --- validity (D8) ---


def digest_problems(rows: Sequence[Mapping[str, str]]) -> list[str]:
    """`m6_final_read.digest_problems` on the played rows: every arm of a world-episode-replicate saw the same demand
    and shock schedule."""
    seen: dict[tuple[str, str, str], set[tuple[str, str]]] = {}
    for r in rows:
        if not is_failure(r):
            seen.setdefault((str(r["world"]), str(r["episode"]), str(r["replicate"])), set()).add(
                (str(r.get("demand_digest")), str(r.get("shock_digest"))))
    bad = sorted(k for k, v in seen.items() if len(v) > 1)
    return [f"digests differ across the arms on {len(bad)} world-episode-replicates, e.g. {bad[:3]}"] if bad else []


def stage_problems(rows: Sequence[Mapping[str, Any]], doc: Mapping[str, Any]) -> list[str]:
    """Selection rows are never reading rows (design.md D3; spec "Selection rows are not reading rows"): a reading
    row (failure rows included) on one of its world's screening episodes, or stamped with another stage than the
    selection's reading stage, makes the read invalid."""
    want = str(doc["inputs"]["stage"])
    screen_eps = {str(w["world"]): {str(e) for e in w.get("screen_episodes", [])}
                  for sd in doc["sizes"].values() for w in sd["worlds"]}
    on_screen = sorted(job_key(r) for r in rows if str(r.get("episode")) in screen_eps.get(str(r.get("world")), ()))
    staged = sorted(job_key(r) for r in rows if str(r.get(STAGE_FIELD)) != want)
    p = []
    if on_screen:
        p.append(f"{len(on_screen)} reading rows are on a screening episode, e.g. {on_screen[:3]}")
    if staged:
        p.append(f"{len(staged)} reading rows are not of the stage {want}, e.g. {staged[:3]}")
    return p


def rows_problems(rows: Sequence[Mapping[str, str]], expected: Mapping[tuple[str, str, str, str], int]) -> list[str]:
    """Any of these makes the read `invalid` (exit 2), never a reading from partial rows: a failed job (incl. an
    action outside its space), a duplicate, foreign or missing row, a row of another horizon, a digest difference.
    `expected` = {job key: horizon}."""
    p: list[str] = []
    fails = [job_key(r) for r in rows if is_failure(r)]
    if fails:
        p.append(f"{len(fails)} failed jobs, e.g. {sorted(fails)[:3]}")
    keys = [job_key(r) for r in rows]
    if len(set(keys)) != len(keys):
        p.append(f"{len(keys) - len(set(keys))} duplicate rows")
    if set(keys) - set(expected):
        p.append(f"{len(set(keys) - set(expected))} rows are not jobs of this read, e.g. "
                 f"{sorted(set(keys) - set(expected))[:3]}")
    if set(expected) - set(keys):
        p.append(f"{len(set(expected) - set(keys))} jobs have no row, e.g. {sorted(set(expected) - set(keys))[:3]}")
    hz = [k for r in rows if not is_failure(r) and (k := job_key(r)) in expected
          and str(r.get("horizon")) != str(expected[k])]
    if hz:
        p.append(f"{len(hz)} rows of another horizon, e.g. {hz[:3]}")
    return p + digest_problems(rows)


# --- segments, the worker pool ---


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _jsonl(rows: Sequence[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(dict(r), sort_keys=True) + "\n" for r in rows)


def save_segment(out: Path, kind: str, rows: Sequence[Mapping[str, Any]]) -> Path | None:
    """One whole segment (a bar screening wave, or `segment_rows` reading rows) as `segments/<kind>_NNNN.jsonl`, written
    atomically: a resume reads whole segments only."""
    if not rows:
        return None
    d = out / SEGMENTS
    d.mkdir(parents=True, exist_ok=True)
    n = len(list(d.glob(f"{kind}_*.jsonl")))
    path = d / f"{kind}_{n:04d}.jsonl"
    _write_atomic(path, _jsonl(rows))
    return path


def load_segments(out: Path, kind: str) -> list[dict[str, str]]:
    return [json.loads(line) for p in sorted((out / SEGMENTS).glob(f"{kind}_*.jsonl"))
            for line in p.read_text().splitlines() if line.strip()]


class WorkerPool:
    """`job_fn` over jobs on `workers` spawned processes (BLAS pinned to one thread), or in this process when
    `workers` <= 1. Rows come back in completion order; each is appended to the live log."""

    def __init__(self, job_fn: JobFn, workers: int, live: Path | None = None) -> None:
        self.job_fn, self.workers, self.live = job_fn, int(workers), live
        self._ex: Any = None

    def __enter__(self) -> "WorkerPool":
        if self.workers > 1:
            from concurrent.futures import ProcessPoolExecutor
            from multiprocessing import get_context

            from .producer_es import _init_worker

            self._ex = ProcessPoolExecutor(self.workers, mp_context=get_context("spawn"), initializer=_init_worker)
        return self

    def __exit__(self, *exc: object) -> None:
        if self._ex is not None:
            self._ex.shutdown(wait=True, cancel_futures=True)

    def _log(self, row: Mapping[str, Any]) -> None:
        if self.live is not None:
            with self.live.open("a") as fh:
                fh.write(json.dumps(dict(row), sort_keys=True) + "\n")

    def stream(self, jobs: Sequence[Mapping[str, Any]], on_rows: Callable[[list[dict[str, str]]], None] | None = None,
               every: int = 0, stamp: bool = False) -> list[dict[str, str]]:
        """All rows; `on_rows` sees them in chunks of `every` (and the rest at the end). `stamp` adds `finished_at`
        (wall-clock time the row came back), so a pulled run shows the lock came before every reading row. A job's
        `stage` is stamped on its row (failure rows too), whatever `job_fn` returns."""
        rows: list[dict[str, str]] = []
        buf: list[dict[str, str]] = []

        def take(r: dict[str, str], job: Mapping[str, Any]) -> None:
            if STAGE_FIELD in job:
                r = {**r, STAGE_FIELD: str(job[STAGE_FIELD])}
            if stamp:
                r = {**r, FINISHED_AT: repr(time.time())}
            rows.append(r)
            buf.append(r)
            self._log(r)
            if on_rows is not None and every > 0 and len(buf) >= every:
                on_rows(list(buf))
                buf.clear()

        if self._ex is None:
            for j in jobs:
                take(self.job_fn(j), j)
        else:
            from concurrent.futures import as_completed

            futs = {self._ex.submit(self.job_fn, dict(j)): j for j in jobs}
            for fut in as_completed(futs):
                take(fut.result(), futs[fut])
        if on_rows is not None and buf:
            on_rows(list(buf))
        return rows

    def __call__(self, jobs: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
        return self.stream(jobs)


# --- refusals (D8) and the ledger (D7) ---


def prereg_problems(reserved: Reserved | None = None) -> list[str]:
    """A real run needs the pinned v27 (task 1.5): present, SHA-256 equal to the pin, format v27, and the document
    rebuilt from the code (on the run's reserved set) equal to the file; a difference names its sections."""
    from ..eval.provenance import sha256_file

    if PREREG_V27_SHA256 is None:
        return ["no pinned m6_prereg_v27.json (task 1.5: freeze and pin it)"]
    if not PREREG_V27_PATH.exists() or sha256_file(str(PREREG_V27_PATH)) != PREREG_V27_SHA256:
        return ["m6_prereg_v27.json does not match its pinned SHA-256"]
    doc = json.loads(PREREG_V27_PATH.read_text())
    if doc.get("format") != PREREG_FORMAT:
        return [f"m6_prereg_v27.json is not a {PREREG_FORMAT} document"]
    code = json.loads(json.dumps(registered_prereg_v27(reserved_seeds() if reserved is None else reserved)))
    diff = prereg_diff(doc, code)
    return [f"the v27 pre-registration differs from the code in {diff}"] if diff else []


def ledger_problems(path: Path) -> list[str]:
    """One shot (D7, as `m6_final_read.ledger_problems` on this key): exactly one pending entry for this set, the
    pre-registration and both checkpoints, and no closed one."""
    if not path.exists():
        return [f"no held-out ledger {path} (commit the pending {LEDGER_KEY} entry before the launch)"]
    es = [e for e in json.loads(path.read_text()).get("entries", []) if e.get("key") == LEDGER_KEY]
    pend = [e for e in es if e.get("status") == "pending" and e.get("prereg") == PREREG_V27_SHA256
            and e.get("turn_models_sha256") == TURN_MODELS_SHA256
            and e.get("replenish_models_sha256") == START_MODELS_SHA256]
    if len(pend) != 1 or any(e.get("status") != "pending" for e in es):
        return [f"the held-out ledger does not hold exactly one pending entry (and none closed) for {LEDGER_KEY}"]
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


def commit_problems(source_commit: str) -> list[str]:
    return [] if HEX40.fullmatch(source_commit or "") else ["a real run needs a 40-hex --source-commit"]


def refuse(problems: Sequence[str]) -> None:
    if problems:
        raise ValueError("not a valid real run (" + "; ".join(problems) + "); pass --dry-run")


# --- the blind resume (D7) ---


def job_fingerprint() -> str:
    """Job construction, the arms' wiring and the stage: a resume needs the same."""
    from . import m6_final_read as fr
    from . import m6_imitation as im

    parts = [inspect.getsource(f) for f in (_bar_job, bar_jobs, learned_jobs, read_arms, read_jobs, arm_models,
                                            play_job, _reward_terms, fr.final_job, im.side_effect_job)]
    return hashlib.sha256("".join([*parts, STAGE, SCREEN_STAGE, json.dumps(ARMS)]).encode()).hexdigest()


def resume_problems(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[str]:
    """A resume is blind: it compares the pins of `run.json` (identity fields only), never a row's values."""
    return [f"resume: {k} differs ({old.get(k)!r} recorded, {new.get(k)!r} now)"
            for k in sorted(set(old) | set(new)) if k != "started" and old.get(k) != new.get(k)]


def learned_resume_problems(rows: Sequence[Mapping[str, str]], jobs: Sequence[Mapping[str, Any]]) -> list[str]:
    """Saved reading rows on resume: no duplicate, every one a reading job of this read."""
    keys = [job_key(r) for r in rows]
    want = {job_key(j) for j in jobs}
    p = []
    if len(set(keys)) != len(keys):
        p.append(f"resume: {len(keys) - len(set(keys))} duplicate reading rows")
    if set(keys) - want:
        p.append(f"resume: {len(set(keys) - want)} saved reading rows are not jobs of this read")
    return p


# --- the reading (task 1.3; design.md D5, D6) ---
#
# D5, per size: g = the mean over the read's worlds of (arm − bar) consumer units, each world's value the mean over
# its episodes and replicates; floor = 3 × the SE of g over worlds (sample stdev / sqrt(n)); the guards are EXP-0102's
# (`producer_read._flags` / `_guard_ok`): deaths, run-down share and starvation share not above the bar's, counted
# over the arm's rows (world × episode × replicate) on the size's read worlds. Every row here is a reading row (the
# bar's included); the screening rows that decided the selection never enter (D3; `stage_problems`). `better` = g > floor and every guard;
# `parity` = g ≥ −floor and every guard; `short` otherwise, naming every failed clause. Overall from `f40_v15` at 12
# and 42. `f40_def` and `imit` by the same rule, reported. D6 (maps, reward terms, effects, per-world table,
# concentration) is computed from the same rows and never enters a reading. Edge rules: notes/1.3.md.

BETTER, PARITY, SHORT = "better", "parity", "short"
CUT = "cut"  # a reference arm the size rule cut at this size (never deciding)
UNDEFINED = "undefined"  # fewer than 2 worlds: no SE, no floor (impossible in a real run: floors 36 / 16)
NOT_PLAYED = "not_played"  # a size a dry run did not play
CONFIRMED, CONFIRMED_12, CONFIRMED_42, NOT_CONFIRMED = ("confirmed", "confirmed_12_only", "confirmed_42_only",
                                                        "not_confirmed")
READ_FLOOR_SE = 3.0
DEFICIT_MIN_WORLDS = 4
CLAUSES = ("units", "deaths", "rundown_share", "starvation_share")
AXES = ("makers_per_product", "rho_tercile", "regime", "demand_pattern")
EFFECTS = {"turn_heads": (DECIDING, F40_DEF), "rl": (F40_DEF, IMIT)}  # (a, b): a − b, world-paired
TERMS = ("term_units", "term_rundown", "term_starving", "term_death")
READ_RULE = ("design.md D5 per size: g = mean over worlds of (arm - k5_rf5 + MWWk) consumer units (each world = "
             "mean over its episodes and replicates); floor = 3 x SE of g over worlds; guards (producer_read."
             "_guard_ok, rows = world x episode x replicate): deaths, run-down share, starvation share not above the "
             "bar's; better = g > floor and every guard; parity = g >= -floor and every guard; short otherwise "
             "(failed clauses named). Overall from f40_v15: confirmed if 12 and 42 read parity or better, "
             "confirmed_12_only / confirmed_42_only if one does, else not_confirmed. f40_def and imit by the same "
             "rule, reported. Maps, reward terms, effects and the per-world table (D6) never decide.")
D10 = {CONFIRMED: "M6's result holds independently at both sizes. Whether to make F40 + v15 the gate candidate, and "
                  "the roster with k5_rf5 + MWWk such a gate needs, are the user's decisions.",
       CONFIRMED_12: "The failed clause at 42 is the target. Missing units or a worse run-down share points to a "
                     "short-horizon gates pilot at 42, after a power check there and after the gradient by reward "
                     "term.",
       CONFIRMED_42: "Not expected, since 12 producers is where the stack was trained and read better. The failed "
                     "clause at 12 is diagnosed first (which worlds; imitation or RL) before anything is concluded "
                     "from 42.",
       NOT_CONFIRMED: "EXP-0131's reading did not survive fresh worlds. Diagnose the cause (which worlds, which "
                      "arm: imitation or RL) before anything else."}
DEFICIT_D10 = "A deficit cell at a size that passed is a diagnosed weak region: a target for a later proposal."


def mean_se(values: Sequence[float]) -> tuple[float | None, float | None]:
    """(mean, SE = sample stdev / sqrt(n)); SE None below 2 values, mean None with none."""
    import statistics

    if not values:
        return None, None
    m = fmean(values)
    return m, (statistics.stdev(values) / math.sqrt(len(values)) if len(values) >= 2 else None)


def world_means(rows: Sequence[Mapping[str, str]], worlds: Sequence[str], field_: str = "units"
                ) -> dict[str, dict[str, float]]:
    """{world: {arm: mean of `field_` over the world's (episode, replicate) rows}}."""
    acc: dict[str, dict[str, list[float]]] = {w: {} for w in worlds}
    for r in rows:
        if str(r["world"]) in acc:
            acc[str(r["world"])].setdefault(str(r["arm"]), []).append(float(r[field_]))
    return {w: {a: fmean(v) for a, v in sorted(av.items())} for w, av in acc.items()}


def paired_gaps(units: Mapping[str, Mapping[str, float]], a: str, b: str) -> dict[str, float]:
    return {w: u[a] - u[b] for w, u in units.items() if a in u and b in u}


def gap_stats(gaps: Mapping[str, float]) -> dict[str, Any]:
    """g, its SE over worlds and the floor = READ_FLOOR_SE × SE (None below 2 worlds)."""
    g, se = mean_se(list(gaps.values()))
    return {"g": g, "se": se, "floor": None if se is None else READ_FLOOR_SE * se, "worlds": len(gaps)}


def arm_reading(stats: Mapping[str, Any], flags: Mapping[str, Any], bar_flags: Mapping[str, Any]
                ) -> dict[str, Any]:
    """D5 on one arm at one size: the reading, every clause and the failed ones."""
    from .producer_read import _guard_ok

    floor, g = stats["floor"], stats["g"]
    guards = {"deaths": flags["deaths"] <= bar_flags["deaths"],
              "rundown_share": (flags["rundown_share"] or 0) <= (bar_flags["rundown_share"] or 0),
              "starvation_share": (flags["starvation_share"] or 0) <= (bar_flags["starvation_share"] or 0)}
    if all(guards.values()) != _guard_ok(flags, bar_flags):  # the clauses named are EXP-0102's guard
        raise AssertionError("guard clauses disagree with producer_read._guard_ok")
    clauses = {"units": None if floor is None else g >= -floor, **guards}
    failed = [c for c in CLAUSES if clauses[c] is False]
    if floor is None:
        reading = UNDEFINED
        failed = ["floor undefined: fewer than 2 worlds", *failed]
    elif failed:
        reading = SHORT
    else:
        reading = BETTER if g > floor else PARITY
    return {**stats, "reading": reading, "clauses": clauses, "failed": failed,
            "deaths": flags["deaths"], "bar_deaths": bar_flags["deaths"],
            "rundown_share": flags["rundown_share"], "bar_rundown_share": bar_flags["rundown_share"],
            "starvation_share": flags["starvation_share"], "bar_starvation_share": bar_flags["starvation_share"]}


def overall_reading(per_size: Mapping[int, str | None]) -> str:
    ok = {s: per_size.get(s) in (BETTER, PARITY) for s in SIZES}
    return (CONFIRMED if all(ok.values()) else CONFIRMED_12 if ok[12] else CONFIRMED_42 if ok[42]
            else NOT_CONFIRMED)


def world_axes(entry: Mapping[str, Any]) -> dict[str, str]:
    """A read world's registered cells (D6) from its job-path entry: makers per product = the choice lever, regime,
    demand pattern (the ρ tercile is per size, `rho_terciles`)."""
    lv = entry["generator"]["params"]["levers"]
    return {"makers_per_product": str(lv["choice"]), "regime": str(entry["regime"]),
            "demand_pattern": str(lv["pattern"])}


def rho_terciles(rhos: Mapping[str, float]) -> tuple[dict[str, str], list[float]]:
    """Per size, fixed from the selection: the read's worlds sorted by (ρ, world id); rank i of n -> tercile
    floor(3i / n) + 1 (sizes differ by at most one: 16 / 16 / 16 at 48 worlds, 8 / 8 / 8 at 24). Returns the cells
    and the upper ρ of the first two terciles."""
    order = sorted(rhos, key=lambda w: (rhos[w], w))
    n = len(order)
    cells = {w: f"t{3 * i // n + 1}" for i, w in enumerate(order)}
    tops = [max((rhos[w] for w in order if cells[w] == f"t{k}"), default=None) for k in (1, 2)]
    return cells, [t for t in tops if t is not None]


def axis_cells(gaps: Mapping[str, float], axes: Mapping[str, Mapping[str, str]]) -> dict[str, dict[str, Any]]:
    """Per axis and cell: worlds, mean gap ± SE, share negative, worst world; a deficit cell = at least
    DEFICIT_MIN_WORLDS worlds with mean gap < −READ_FLOOR_SE × SE (reported, never deciding)."""
    out: dict[str, dict[str, Any]] = {}
    for ax in AXES:
        groups: dict[str, list[str]] = {}
        for w in sorted(gaps):
            groups.setdefault(axes[w][ax], []).append(w)
        cells = {}
        for c, ws in sorted(groups.items()):
            m, se = mean_se([gaps[w] for w in ws])
            worst = min(ws, key=lambda w: (gaps[w], w))
            cells[c] = {"worlds": ws, "n": len(ws), "mean_gap": m, "se": se,
                        "share_negative": sum(gaps[w] < 0 for w in ws) / len(ws),
                        "worst_world": worst, "worst_gap": gaps[worst],
                        "deficit": se is not None and len(ws) >= DEFICIT_MIN_WORLDS and m < -READ_FLOOR_SE * se}
        out[ax] = cells
    return out


def concentration(gaps: Mapping[str, float]) -> dict[str, Any]:
    """The share of the total gap carried by the top quarter (ceil(n / 4)) of worlds by gap; None when the total is
    not positive (no gain to concentrate)."""
    order = sorted(gaps, key=lambda w: (-gaps[w], w))
    k = math.ceil(len(order) / 4)
    top, total = order[:k], sum(gaps.values())
    return {"top_quarter": top, "top_quarter_gap": sum(gaps[w] for w in top), "total_gap": total,
            "share": sum(gaps[w] for w in top) / total if total > 0 else None}


def reward_terms(rows: Sequence[Mapping[str, str]], arm: str, worlds: Sequence[str]) -> dict[str, Any]:
    """Per arm: the reward's raw terms (mean per episode row), deaths, run-down and starvation shares, holding."""
    from .producer_read import _flags

    f = _flags(rows, arm, set(worlds))
    rs = [r for r in rows if r["arm"] == arm and r["world"] in set(worlds)]
    return {"rows": f["rows"], **{t: fmean(float(r[t]) for r in rs) if rs else None for t in TERMS},
            "units": fmean(float(r["units"]) for r in rs) if rs else None, "deaths": f["deaths"],
            "rundown_share": f["rundown_share"], "starvation_share": f["starvation_share"],
            "holding_units_per_cycle": f["holding_units_per_cycle"]}


def size_reading(rows: Sequence[Mapping[str, str]], doc: Mapping[str, Any], plan: Plan, size: int
                 ) -> dict[str, Any]:
    """D5 and D6 at one size, from the rows of its read worlds."""
    from .producer_read import _flags

    entries = read_entries(doc, plan)[size]
    worlds = [str(e["id"]) for e in entries]
    rows = [r for r in rows if str(r["world"]) in set(worlds)]
    sdoc = doc["sizes"][str(size)]
    target = int(doc["inputs"]["target"][str(size)])
    reduced = []
    if plan.worlds[size] < target:
        reduced.append(f"the size rule plays {plan.worlds[size]} of the target {target}")
    if len(worlds) < plan.worlds[size]:
        reduced.append(f"the selection kept {len(worlds)} ({sdoc['status']}: {sdoc['reason']})")
    units = world_means(rows, worlds)
    bar_flags = _flags(rows, BAR, set(worlds))
    arms: dict[str, Any] = {}
    gaps: dict[str, dict[str, float]] = {}
    for a in LEARNED_ARMS:
        if a not in plan.arms[size]:
            arms[a] = {"reading": CUT, "failed": [], "note": "cut by the size rule (sizes.json): never deciding"}
            continue
        gaps[a] = paired_gaps(units, a, BAR)
        arms[a] = arm_reading(gap_stats(gaps[a]), _flags(rows, a, set(worlds)), bar_flags)
    effects = {}
    for name, (a, b) in EFFECTS.items():
        if a in plan.arms[size] and b in plan.arms[size]:
            effects[name] = {"a": a, "b": b, **gap_stats(paired_gaps(units, a, b))}
        else:
            effects[name] = {"a": a, "b": b, "g": None, "note": "an arm was cut by the size rule"}
    rho = {w["world"]: float(w["rho"]) for w in sdoc["worlds"] if w["world"] in set(worlds)}
    terc, bounds = rho_terciles(rho)
    axes = {str(e["id"]): {**world_axes(e), "rho_tercile": terc[str(e["id"])]} for e in entries}
    maps = axis_cells(gaps[DECIDING], axes)
    deaths = {a: {w: sum(r["dead"] in ("true", "True") for r in rows if r["arm"] == a and r["world"] == w)
                  for w in worlds} for a in (*plan.arms[size], BAR)}
    per_world = [{"world": w, "rho": rho[w], **axes[w], "units": units[w],
                  "gap": {a: gaps[a][w] for a in gaps}, "deaths": {a: deaths[a][w] for a in deaths}}
                 for w in worlds]
    return {"worlds": worlds, "n_worlds": len(worlds), "target": target, "planned": plan.worlds[size],
            "selection_status": sdoc["status"], "reduced": reduced, "arms": arms, "bar": bar_flags,
            "reward_terms": {a: reward_terms(rows, a, worlds) for a in (*plan.arms[size], BAR)},
            "effects": effects,
            "maps": {"arm": DECIDING, "rho_tercile_upper": bounds, "cells": maps},
            "deficit_cells": [{"axis": ax, "cell": c, **{k: v for k, v in cell.items() if k != "deficit"}}
                              for ax, cs in maps.items() for c, cell in cs.items() if cell["deficit"]],
            "per_world": per_world, "concentration": concentration(gaps[DECIDING])}


def build_reading(rows: Sequence[Mapping[str, str]], doc: Mapping[str, Any], plan: Plan) -> dict[str, Any]:
    """D5 per size (the deciding arm decides, the reference arms are reported), the overall reading, and D6. Called
    only with complete, valid rows (`rows_problems` empty)."""
    per = {s: size_reading(rows, doc, plan, s) for s in SIZES if s in plan.worlds}
    readings = {str(s): ({a: per[s]["arms"][a]["reading"] for a in LEARNED_ARMS} if s in per
                         else {a: NOT_PLAYED for a in LEARNED_ARMS}) for s in SIZES}
    overall = overall_reading({s: readings[str(s)][DECIDING] for s in SIZES})
    return {"rule": READ_RULE, "deciding_arm": DECIDING, "reading": overall, "readings": readings,
            "failed_clauses": {str(s): per[s]["arms"][DECIDING]["failed"] if s in per else [NOT_PLAYED]
                               for s in SIZES},
            "per_size": {str(s): v for s, v in per.items()}, "leads_to": D10[overall],
            "deficit_cells_at_passing_sizes": [
                {"size": s, "axis": c["axis"], "cell": c["cell"]} for s in per
                if readings[str(s)][DECIDING] in (BETTER, PARITY) for c in per[s]["deficit_cells"]]}


def reading_doc(run_pins: Mapping[str, Any], problems: Sequence[str], doc: Mapping[str, Any] | None, plan: Plan,
                rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """`reading.json`'s content (run and recompute build it alike): `invalid` on any problem, else the reading; a dry
    run is marked "not a reading"."""
    dry = bool(run_pins["dry_run"])
    base = {"dry_run": dry, "not_a_reading": dry, "note": "dry run: not a reading" if dry else None,
            "source_commit": run_pins["source_commit"], "prereg": run_pins["prereg"],
            "selection_content_hash": None if doc is None else doc.get("content_hash"),
            "plan": plan.to_dict(), "rows": len(rows)}
    if problems:
        return {**base, "reading": INVALID, "invalid": list(problems)}
    assert doc is not None
    return {**base, "invalid": [], **build_reading(rows, doc, plan)}


def _canon_json(obj: Any) -> Any:
    return json.loads(json.dumps(obj, sort_keys=True, default=str))


# --- RESULT.md skeleton ---

RESULT_MARKER = ("<!-- m6_indep_read skeleton: the driver rewrites this file while this line is here; delete the line "
                 "once you edit it -->")


def _fmt(x: Any, nd: int = 2) -> str:
    return "–" if x is None else f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def result_skeleton(reading: Mapping[str, Any], doc: Mapping[str, Any] | None) -> str:
    """The `RESULT.md` skeleton: the numbers the plain-language write-up (task 3.1) needs, with TODO slots."""
    L = [RESULT_MARKER, "# EXP-NNNN: independent confirmation read of F40 + v15 (add-m6-independent-read)", ""]
    if reading.get("dry_run"):
        L += ["**Dry run: not a reading.**", ""]
    L += ["## Question", "", "Is F40 + v15 turn heads not worse, or better, than k5_rf5 + MWWk on fresh worlds at 12 "
          "and 42 producers (design.md D5)?", "", "## Result (plain English)", "", "TODO (task 3.1).", ""]
    if reading.get("reading") == INVALID:
        return "\n".join(L + ["## Reading", "", "**invalid**: no reading.", "",
                              *[f"- {p}" for p in reading["invalid"]], ""])
    L += ["## Reading", "", f"Overall: **{reading['reading']}**.", "",
          "| size | arm | reading | g | SE | floor | worlds | deaths (bar) | run-down share (bar) | "
          "starvation share (bar) | failed |", "|---|---|---|---:|---:|---:|---:|---|---|---|---|"]
    for s, ps in sorted(reading["per_size"].items(), key=lambda kv: int(kv[0])):
        for a in LEARNED_ARMS:
            r = ps["arms"][a]
            if r["reading"] == CUT:
                L.append(f"| {s} | {a} | cut | | | | | | | | |")
                continue
            L.append(f"| {s} | {a} | {r['reading']} | {_fmt(r['g'])} | {_fmt(r['se'])} | {_fmt(r['floor'])} | "
                     f"{r['worlds']} | {r['deaths']} ({r['bar_deaths']}) | {_fmt(r['rundown_share'], 3)} "
                     f"({_fmt(r['bar_rundown_share'], 3)}) | {_fmt(r['starvation_share'], 3)} "
                     f"({_fmt(r['bar_starvation_share'], 3)}) | {', '.join(r['failed']) or '–'} |")
    L += ["", "## Effects (reported)", "", "| size | effect | g | SE | floor |", "|---|---|---:|---:|---:|"]
    for s, ps in sorted(reading["per_size"].items(), key=lambda kv: int(kv[0])):
        for name, e in ps["effects"].items():
            L.append(f"| {s} | {name} ({e['a']} − {e['b']}) | {_fmt(e.get('g'))} | {_fmt(e.get('se'))} | "
                     f"{_fmt(e.get('floor'))} |")
    L += ["", "## Reward terms (mean per episode row; reported)", "",
          "| size | arm | units | run-down term | starvation term | death term | deaths | run-down share | "
          "starvation share | holding |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s, ps in sorted(reading["per_size"].items(), key=lambda kv: int(kv[0])):
        for a, t in ps["reward_terms"].items():
            L.append(f"| {s} | {a} | {_fmt(t['units'])} | {_fmt(t['term_rundown'])} | {_fmt(t['term_starving'])} | "
                     f"{_fmt(t['term_death'])} | {t['deaths']} | {_fmt(t['rundown_share'], 3)} | "
                     f"{_fmt(t['starvation_share'], 3)} | {_fmt(t['holding_units_per_cycle'])} |")
    L += ["", "## Axis maps (f40_v15 − bar; reported, never deciding)", "",
          "| size | axis | cell | worlds | mean gap | SE | share negative | worst world (gap) | deficit |",
          "|---|---|---|---:|---:|---:|---:|---|---|"]
    for s, ps in sorted(reading["per_size"].items(), key=lambda kv: int(kv[0])):
        for ax, cs in ps["maps"]["cells"].items():
            for c, cell in cs.items():
                L.append(f"| {s} | {ax} | {c} | {cell['n']} | {_fmt(cell['mean_gap'])} | {_fmt(cell['se'])} | "
                         f"{_fmt(cell['share_negative'])} | {cell['worst_world']} ({_fmt(cell['worst_gap'])}) | "
                         f"{'**deficit**' if cell['deficit'] else ''} |")
    L += ["", "## Concentration of the gain", ""]
    for s, ps in sorted(reading["per_size"].items(), key=lambda kv: int(kv[0])):
        c = ps["concentration"]
        L.append(f"- {s}: the top {len(c['top_quarter'])} of {ps['n_worlds']} worlds carry "
                 f"{_fmt(c['top_quarter_gap'])} of a total gap {_fmt(c['total_gap'])} "
                 f"(share {_fmt(c['share'])}).")
    if doc is not None:
        L += ["", "## Selection (dropped worlds)", "",
              f"Decided by the bar on the screening episodes ({doc['inputs'].get('screen_stage')}) only; every arm, "
              f"the bar included, was read on other episodes ({doc['inputs'].get('stage')}).", ""]
        for s, sd in sorted(doc["sizes"].items(), key=lambda kv: int(kv[0])):
            L.append(f"- {s}: {sd['status']}; counts {json.dumps(sd['counts'], sort_keys=True)}")
    L += ["", "## What it leads to (design.md D10)", "", reading["leads_to"]]
    if reading.get("deficit_cells_at_passing_sizes"):
        L += ["", DEFICIT_D10]
    L += ["", "## Conclusions", "", "TODO (task 3.1).", ""]
    return "\n".join(L)


def write_result_skeleton(out: Path, reading: Mapping[str, Any], doc: Mapping[str, Any] | None) -> None:
    """Write `RESULT.md` unless someone has edited it (the marker line is gone)."""
    path = out / "RESULT.md"
    if path.exists() and RESULT_MARKER not in path.read_text().splitlines()[:1]:
        return
    _write_atomic(path, result_skeleton(reading, doc))


# --- --mode run ---


def run(out_dir: str | Path, *, turn_models: str, start_models: str, ledger: str | Path, workers: int = 1,
        source_commit: str = "", dry_run: bool = False, sizes_path: str | Path | None = None,
        pools: Mapping[int, int] | None = None, targets: Mapping[int, int] | None = None,
        floors: Mapping[int, int] | None = None, horizons: Mapping[int, int] | None = None,
        arms: Sequence[str] | None = None, shock_window: Sequence[int] | None = None,
        episodes: int | None = None, reserved: Reserved | None = None, job_fn: JobFn = play_job,
        segment_rows: int = 0, log: Callable[[str], None] = print) -> int:
    """The read end to end, resumable on the same `out_dir`: the bar screen on the screening episodes in waves (each
    wave a segment), the selection file and its lock, then every arm, the bar included, on the reading episodes in
    segments, then the rows' validity and the reading (1.3).
    Exit 0, 2 (invalid), 3 (below a floor, or sizes.json says no run). Dry-run filters: `pools` (its keys = the
    sizes played), `targets`, `floors`, `horizons`, `arms`, `shock_window`, `episodes` (per world, a prefix)."""
    from ..eval.provenance import sha256_file

    out = Path(out_dir)
    filters = {"pools": pools, "targets": targets, "floors": floors, "horizons": horizons, "arms": arms,
               "shock_window": shock_window, "episodes": None if episodes is None else [episodes]}
    sizes_doc = json.loads(Path(sizes_path).read_text()) if sizes_path else None
    reserved = reserved_seeds() if reserved is None else reserved
    if not dry_run:
        p = prereg_problems(reserved) + checkpoint_problems(turn_models, start_models) + commit_problems(source_commit)
        p += ledger_problems(Path(ledger))
        if any(v is not None for v in filters.values()):
            p.append(f"a filter is set ({sorted(k for k, v in filters.items() if v is not None)})")
        if sizes_doc is None:
            p.append("a real run needs --sizes (sizes.json from --mode size)")
        elif sizes_doc.get("format") != SIZES_FORMAT or sizes_doc.get("dry_run") is not False:
            p.append("--sizes is not a real sizes.json")
        elif PREREG_V27_SHA256 is None or sizes_doc.get("prereg") != PREREG_V27_SHA256:
            p.append("--sizes was not sized under the pinned v27")
        refuse(p)
    if sizes_doc is not None and not sizes_doc.get("run"):
        log(f"[indep_read] sizes.json says the read must not run: {sizes_doc.get('reason')}")
        return SIZE_EXIT
    plan = Plan.from_dict(sizes_doc["plan"]) if sizes_doc is not None else default_plan()
    pools_ = POOL if pools is None else dict(pools)
    sizes = tuple(sorted(pools_))
    plan = Plan({s: [a for a in plan.arms[s] if arms is None or a in arms] for s in sizes},
                {s: plan.worlds[s] for s in sizes})
    if plan_problems(plan, sizes):
        raise ValueError("; ".join(plan_problems(plan, sizes)))
    n_eps = EPISODES_PER_WORLD if episodes is None else int(episodes)
    horizons_ = HORIZONS if horizons is None else dict(horizons)
    targets_ = TARGET if targets is None else dict(targets)
    floors_ = FLOOR if floors is None else dict(floors)
    pins = {"format": RUN_FORMAT, "dry_run": dry_run, "source_commit": source_commit, "prereg": PREREG_V27_SHA256,
            "job_fingerprint": job_fingerprint() if job_fn is play_job else f"injected:{job_fn.__name__}",
            "reserved_sha256": reserved_digest(reserved), "plan": plan.to_dict(),
            "sizes_sha256": sha256_file(str(sizes_path)) if sizes_path else None,
            "turn_models": str(turn_models), "start_models": str(start_models),
            "filters": {k: (None if v is None else (sorted(v.items()) if isinstance(v, Mapping) else list(v)))
                        for k, v in filters.items()}}
    pins = json.loads(json.dumps(pins))
    run_path = out / RUN_FILE
    if run_path.exists():
        refuse_resume = resume_problems(json.loads(run_path.read_text()), pins)
        if refuse_resume:
            raise ValueError("; ".join(refuse_resume))
        log(f"[indep_read] resume in {out}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        _write_atomic(run_path, json.dumps({**pins, "started": time.time()}, indent=1, sort_keys=True) + "\n")
    screen_rows = load_segments(out, SCREEN_SEGMENT)
    read_rows = load_segments(out, READ_SEGMENT)
    lock_path = out / LOCK_FILE
    if read_rows and not lock_path.exists():
        return _finish(out, ["reading rows exist without a selection lock"], None, plan, log)
    with WorkerPool(job_fn, workers, out / LIVE_FILE) as pool:
        # a resume after the lock rebuilds the screen beside the locked selection.json, never over it
        screen_dir = out / "resume_screen" if lock_path.exists() else out
        doc, sel_sha, have = run_screen(screen_dir, pool, dry_run=dry_run, pools=pools_, horizons=horizons_,
                                        targets=targets_, floors=floors_, reserved=reserved,
                                        shock_window=shock_window, rows=screen_rows, wave_min=max(0, workers),
                                        on_wave=lambda new: save_segment(out, SCREEN_SEGMENT, new), episodes=n_eps)
        log(f"[indep_read] selection {sel_sha[:12]} exit {doc['exit_status']} "
            f"kept {[len(doc['sizes'][str(s)]['kept']) for s in sizes]}")
        if lock_path.exists():
            lock = json.loads(lock_path.read_text())
            if lock.get("selection_sha256") != sel_sha:
                return _finish(out, [f"the resumed screen gives selection {sel_sha}, the lock holds "
                                     f"{lock.get('selection_sha256')}"], doc, plan, log)
        if doc["exit_status"] != 0:
            log(f"[indep_read] the screen stops the read: {[doc['sizes'][str(s)]['reason'] for s in sizes]}")
            if doc["exit_status"] == INVALID_EXIT:
                return _finish(out, ["the bar screen is invalid"], doc, plan, log)
            return int(doc["exit_status"])
        entries = [e for es in read_entries(doc, plan).values() for e in es]
        coll = collision_problems(entries, reserved)
        if coll:
            raise ValueError("a read world collides with a reserved seed: " + "; ".join(coll[:5]))
        if not lock_path.exists():  # recorded before any reading job is built
            _write_atomic(lock_path, json.dumps({"selection_sha256": sel_sha, "content_hash": doc["content_hash"],
                                                 "locked": time.time(), "reading_rows": 0}, indent=1) + "\n")
        jobs = read_jobs(out / SELECTION_FILE, json.loads(lock_path.read_text())["selection_sha256"], plan,
                         horizons_, turn_models, start_models)
        p = learned_resume_problems(read_rows, jobs)
        if p:
            raise ValueError("; ".join(p))
        done = {job_key(r) for r in read_rows}
        left = [j for j in jobs if job_key(j) not in done]
        log(f"[indep_read] reading jobs: {len(jobs)} ({len(done)} saved, {len(left)} to play)")
        seg = segment_rows or max(8, 4 * max(1, workers))
        read_rows += pool.stream(left, lambda rs: save_segment(out, READ_SEGMENT, rs), seg, stamp=True)
    _write_atomic(out / SCREEN_ROWS_FILE, _jsonl(sorted(have, key=job_key)))
    rows = sorted(read_rows, key=job_key)  # the reading rows only: the screening rows never enter (D3)
    _write_atomic(out / ROWS_FILE, _jsonl(rows))
    lock = json.loads(lock_path.read_text())
    return _finish(out, read_problems(rows, doc, plan, lock), doc, plan, log, rows)


def read_problems(rows: Sequence[Mapping[str, Any]], doc: Mapping[str, Any], plan: Plan,
                  lock: Mapping[str, Any]) -> list[str]:
    """Every validity check of the reading rows (run and recompute alike): the job set, failures, horizons and
    digests (`rows_problems`), no screening row (`stage_problems`), the lock before every reading row."""
    return (rows_problems(rows, expected_keys(doc, plan)) + stage_problems(rows, doc)
            + lock_order_problems(lock, rows))


def lock_order_problems(lock: Mapping[str, Any], rows: Sequence[Mapping[str, str]]) -> list[str]:
    """The selection lock predates every reading row, the bar's included (task 3.1's verify; `--mode recompute`
    reuses it)."""
    played = [r for r in rows if not is_failure(r)]
    stamps = [float(r[FINISHED_AT]) for r in played if r.get(FINISHED_AT) not in (None, "")]
    if len(stamps) != len(played):
        return [f"{len(played) - len(stamps)} reading rows carry no {FINISHED_AT} stamp"]
    if stamps and float(lock["locked"]) > min(stamps):
        return [f"the selection lock ({lock['locked']}) is later than the first reading row ({min(stamps)})"]
    return []


def _finish(out: Path, problems: Sequence[str], doc: Mapping[str, Any] | None, plan: Plan,
            log: Callable[[str], None], rows: Sequence[Mapping[str, str]] = ()) -> int:
    run_pins = json.loads((out / RUN_FILE).read_text())
    doc_out = _canon_json(reading_doc(run_pins, problems, doc, plan, rows))
    _write_atomic(out / READING_FILE, json.dumps(doc_out, indent=1, sort_keys=True) + "\n")
    write_result_skeleton(out, doc_out, doc)
    if problems:
        log(f"[indep_read] invalid: {list(problems)[:3]}")
        return INVALID_EXIT
    log(f"[indep_read] done: {len(rows)} rows, reading {doc_out.get('reading')} {doc_out.get('readings')}")
    return 0


def expected_keys(doc: Mapping[str, Any], plan: Plan) -> dict[tuple[str, str, str, str], int]:
    """{job key: horizon} of every reading row the read must hold: the bar's and the plan's learned arms' on the
    reading episodes of the read worlds of the verified selection, at the selection's horizons (run and recompute
    alike)."""
    hz = {int(s): int(h) for s, h in doc["inputs"]["horizon"].items()}
    out: dict[tuple[str, str, str, str], int] = {}
    for s, es in read_entries(doc, plan).items():
        for e in es:
            out.update({job_key(j): hz[s] for j in learned_jobs(e, read_arms(plan, s), hz[s], "", "")})
    return out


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
    rebuilt = _canon_json(reading_doc(run_pins, problems, doc, plan, rows))
    if recorded.get("reading") == INVALID or rebuilt.get("reading") == INVALID:
        log(f"[indep_read] recompute: invalid (recorded {recorded.get('invalid')}, rebuilt {rebuilt.get('invalid')})")
        return INVALID_EXIT
    if rebuilt == recorded:
        log(f"[indep_read] recompute: MATCH ({rebuilt['reading']} {rebuilt['readings']})")
        return 0
    diff = sorted(k for k in set(rebuilt) | set(recorded) if rebuilt.get(k) != recorded.get(k))
    log(f"[indep_read] recompute: MISMATCH in {diff}")
    return INVALID_EXIT


# --- --mode timing (task 2.1) ---


def timing_draw(size: int, *, reserved: Reserved, pool_seeds: set[int], dry_run: bool = False,
                shock_window: Sequence[int] | None = None) -> Draw:
    """The timing world at `size`: the first playable draw (not reserved, no seed of the pool, rho > 0.28) of the
    LHS under `TIMING_ATLAS` (never a pool world; supervisor decision 2026-11-27), with its two timing-stage episodes:
    the first times the bar's screening episode, the second every arm's reading episode (R1; the same seeds as
    before, so the reserved count of the timing worlds is unchanged)."""
    ds = draws(size, pool=TIMING_POOL, reserved=reserved, seen=set(pool_seeds), dry_run=dry_run,
               shock_window=shock_window, atlas=TIMING_ATLAS, stage=timing_stage(dry_run), screen_stage=None)
    for d in ds:
        if d.screened is None:
            return d
    raise ValueError(f"no playable timing draw at {size} in {TIMING_POOL}")


def pool_seeds(pools: Mapping[int, Sequence[Draw]]) -> set[int]:
    """Every world, reading and screening seed of the pools."""
    return {int(s) for ds in pools.values() for d in ds for s in (d.point.seed, *d.episodes, *d.screen_episodes)}


TIMING_SCREEN = f"{BAR}@screen"  # timing.json's sample key of the bar on the screening episode


def timing_jobs(tdraws: Mapping[int, Draw], horizons: Mapping[int, int], workers: int, turn_models: str,
                start_models: str, stage: str = TIMING_STAGE) -> list[dict[str, Any]]:
    """Per size: the bar on the timing world's first episode (the screen's cost) and every arm, the bar included, on
    its second (the read's cost); each size's batch copied over replicates 0.. so every worker is busy
    (ceil(workers / (arms + 1)) copies), 42 first."""
    copies = max(1, math.ceil(max(1, workers) / (len(ARMS) + 1)))
    out = []
    for s in sorted(tdraws, reverse=True):
        d = tdraws[s]
        ent = {**entry_dict(d), "episode_seeds": [d.episodes[1]]}
        for r in range(copies):
            out.append(_bar_job(ent, d.episodes[0], r, horizons[s], stage))
            out += [{**j, "replicate": r} for j in learned_jobs(ent, ARMS, horizons[s], turn_models, start_models,
                                                                 stage) if j["replicate"] == 0]
    return out


def run_timing(out_dir: str | Path, *, turn_models: str, start_models: str, workers: int = 1,
               source_commit: str = "", dry_run: bool = False, horizons: Mapping[int, int] | None = None,
               pools: Mapping[int, int] | None = None, shock_window: Sequence[int] | None = None,
               reserved: Reserved | None = None, job_fn: JobFn = play_job,
               log: Callable[[str], None] = print) -> int:
    """`timing.json`: each arm's seconds per reading episode per size (the bar included) and the bar's seconds per
    screening episode (`screen_seconds`) on the timing worlds with every worker busy, and the pool's offline
    load-filter counts per size (computed). Exit 2 on a failed job, a missing arm or a digest difference."""
    from ..eval.provenance import sha256_file

    reserved = reserved_seeds() if reserved is None else reserved
    if not dry_run:
        refuse(prereg_problems(reserved) + checkpoint_problems(turn_models, start_models)
               + commit_problems(source_commit)
               + ([] if horizons is None and pools is None and shock_window is None else ["a filter is set"]))
    horizons_ = HORIZONS if horizons is None else dict(horizons)
    pd = build_pools(dry_run=dry_run, pools=POOL if pools is None else pools, reserved=reserved,
                     shock_window=shock_window)
    seeds = pool_seeds(pd)
    tdraws = {s: timing_draw(s, reserved=reserved, pool_seeds=seeds, dry_run=dry_run, shock_window=shock_window)
              for s in SIZES}
    jobs = timing_jobs(tdraws, horizons_, workers, turn_models, start_models, timing_stage(dry_run))
    t0 = time.perf_counter()
    with WorkerPool(job_fn, workers) as pool:
        rows = pool(jobs)
    wall = time.perf_counter() - t0
    fails = [job_key(r) for r in rows if is_failure(r)]
    samples: dict[str, dict[str, list[float]]] = {}
    size_of = {d.world: s for s, d in tdraws.items()}
    for r in rows:
        if not is_failure(r):
            s = size_of[str(r["world"])]
            key = TIMING_SCREEN if int(r["episode"]) == tdraws[s].episodes[0] else str(r["arm"])
            samples.setdefault(str(s), {}).setdefault(key, []).append(float(r["seconds"]))
    means = {s: {a: fmean(v) for a, v in sorted(av.items())} for s, av in sorted(samples.items())}
    seconds = {s: {a: v for a, v in av.items() if a != TIMING_SCREEN} for s, av in means.items()}
    screen_seconds = {s: av[TIMING_SCREEN] for s, av in means.items() if TIMING_SCREEN in av}
    problems = ([f"{len(fails)} failed timing jobs: {sorted(fails)[:3]}"] if fails else []) + digest_problems(rows)
    missing = [f"{s}/{a}" for s in SIZES for a in (*ARMS, TIMING_SCREEN) if a not in means.get(str(s), {})]
    if missing and not fails:
        problems.append(f"no timing for {missing}")
    doc = {"format": TIMING_FORMAT, "dry_run": dry_run, "source_commit": source_commit, "prereg": PREREG_V27_SHA256,
           "workers": int(workers), "cpu_count": os.cpu_count(),
           "affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
           "atlas": TIMING_ATLAS, "stage": timing_stage(dry_run),
           "worlds": {str(s): {"world": d.world, "world_seed": int(d.point.seed),
                               "screen_episode": int(d.episodes[0]), "read_episode": int(d.episodes[1]),
                               "rho": d.rho} for s, d in sorted(tdraws.items())},
           "horizons": {str(s): int(h) for s, h in sorted(horizons_.items())},
           "seconds": seconds, "screen_seconds": screen_seconds, "samples": samples, "wall_seconds": wall, "jobs": len(jobs),
           "load_filter": {str(s): pool_summary(pd[s]) for s in sorted(pd)},
           "reserved_sha256": reserved_digest(reserved),
           "turn_models_sha256": sha256_file(turn_models) if turn_models and Path(turn_models).exists() else None,
           "start_models_sha256": sha256_file(start_models) if start_models and Path(start_models).exists() else None,
           "invalid": problems}
    _write_atomic(Path(out_dir) / "timing.json", json.dumps(doc, indent=1, sort_keys=True) + "\n")
    log(f"[indep_read] timing {json.dumps(seconds)} screen {json.dumps(screen_seconds)} load filter "
        f"{ {s: v['pass_rho'] for s, v in doc['load_filter'].items()} } {problems}")
    return INVALID_EXIT if problems else 0


# --- --mode size (sizing.md's rule) ---


@dataclass
class SizeConfig:
    """sizing.md's numbers (frozen into v27 by task 1.5)."""

    tranche_vcpu_h: float = 15.0
    stop_factor: float = 1.5
    pod_workers: int = 16
    setup_seconds: float = 240.0
    # the screen's upper bound: every draw that passes the load filter (timing.json's `load_filter` pass_rho), since
    # the screen stops only at the target or at pool exhaustion (review round 1); None = take it from the timing
    screen_draws: dict[int, int] | None = None
    worlds: dict[int, int] = field(default_factory=lambda: dict(TARGET))
    floors: dict[int, int] = field(default_factory=lambda: dict(FLOOR))
    arms: dict[int, list[str]] = field(default_factory=lambda: {s: list(LEARNED_ARMS) for s in SIZES})


SIZING_MD_SCREEN_DRAWS = {12: 80, 42: 40}  # sizing.md's "about 80 / 40 draws": reported beside the upper bound

# sizing.md's cut order; never f40_v15, the bar or the bar screen
SIZE_CUTS = ("imit@42", "f40_def@42", "worlds@42", "imit@12")


def estimate(timing: Mapping[str, Any], cfg: SizeConfig) -> dict[str, Any]:
    """CPU-seconds and billed vCPU-h from timing.json's per-episode seconds (sizing.md's table): the bar screen
    (screen_draws, its upper bound, × episodes × replicates × the bar's screening-episode seconds), then the reading
    wave: the bar on the reading episodes (worlds × episodes × replicates × bar; never cut, scales with the worlds)
    and the learned arms (worlds × episodes × replicates × Σ arms); each phase's wall = max(CPU-s / workers, its
    longest episode); billed = (Σ walls + setup) × workers."""
    sec = {int(s): {a: float(v) for a, v in av.items()} for s, av in timing["seconds"].items()}
    if not all(str(s) in (timing.get("screen_seconds") or {}) for s in SIZES):
        raise ValueError("timing.json has no screening-episode timing of the bar (screen_seconds)")
    ssec = {s: float(timing["screen_seconds"][str(s)]) for s in SIZES}
    per = EPISODES_PER_WORLD * len(REPLICATES)
    w = max(1, cfg.pod_workers)
    screen = {s: cfg.screen_draws[s] * per * ssec[s] for s in SIZES}
    bar_read = {s: cfg.worlds[s] * per * sec[s][BAR] for s in SIZES}
    arms = {s: cfg.worlds[s] * per * sum(sec[s][a] for a in cfg.arms[s]) for s in SIZES}
    walls = {"screen": max(sum(screen.values()) / w, max(ssec.values())),
             "read": max((sum(bar_read.values()) + sum(arms.values())) / w,
                         max(sec[s][a] for s in SIZES for a in (*cfg.arms[s], BAR)))}
    billed = (sum(walls.values()) + cfg.setup_seconds) * w / 3600.0
    return {"cpu_seconds": {"screen": {str(s): v for s, v in screen.items()},
                            "bar_read": {str(s): v for s, v in bar_read.items()},
                            "arms": {str(s): v for s, v in arms.items()}},
            "cpu_seconds_total": sum(screen.values()) + sum(bar_read.values()) + sum(arms.values()),
            "wall_seconds": walls, "billed_vcpu_h": billed,
            "episodes": {"screen": {str(s): cfg.screen_draws[s] * per for s in SIZES},
                         "bar_read": {str(s): cfg.worlds[s] * per for s in SIZES},
                         "arms": {str(s): cfg.worlds[s] * per * len(cfg.arms[s]) for s in SIZES}}}


def _cut(cfg: SizeConfig, name: str) -> None:
    arm, _, size = name.partition("@")
    if arm != "worlds":
        cfg.arms[int(size)] = [a for a in cfg.arms[int(size)] if a != arm]


def size_rule(timing: Mapping[str, Any], billed_so_far: float, cfg: SizeConfig | None = None) -> dict[str, Any]:
    """sizing.md: plan at most (tranche − billed so far) / stop_factor; cut in `SIZE_CUTS` order until the estimate
    fits (the worlds at 42 one at a time down to the floor); below the floors, or not fitting after every cut: the
    read does not run, and the result names the shortfall and the default sizes' cost."""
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
        if name == "worlds@42":
            n0 = n = c.worlds[42]
            while n > c.floors[42] and not fits(replace(c, worlds={**c.worlds, 42: n})):
                n -= 1
            if n != n0:
                c.worlds[42] = n
                cuts.append(f"worlds@42:{n0}->{n}")
        else:
            _cut(c, name)
            cuts.append(name)
    est = estimate(timing, c)
    floors = all(c.worlds[s] >= c.floors[s] for s in SIZES) and all(DECIDING in c.arms[s] for s in SIZES)
    timing_ok = not timing.get("invalid")
    run_ = timing_ok and floors and est["billed_vcpu_h"] <= limit
    reason = (None if run_ else "timing.json is invalid" if not timing_ok
              else f"below the floors {c.floors}" if not floors
              else "the estimate after every cut does not fit the tranche")
    return {"format": SIZES_FORMAT, "run": run_, "limit_vcpu_h": limit, "billed_so_far": billed_so_far,
            "cuts": cuts, "estimate": est, "default_estimate": default,
            "screen_draws_upper_bound": {str(k): v for k, v in base.screen_draws.items()},
            "estimate_sizing_md_screen": estimate(timing, replace(c, screen_draws=dict(SIZING_MD_SCREEN_DRAWS))),
            "plan": Plan(c.arms, c.worlds).to_dict(),
            "config": json.loads(json.dumps(asdict(c))), "dry_run": bool(timing.get("dry_run")),
            "stop_vcpu_h": min(base.stop_factor * est["billed_vcpu_h"], base.tranche_vcpu_h - billed_so_far),
            "shortfall": None if run_ else {"vcpu_h_over_limit": est["billed_vcpu_h"] - limit,
                                            "estimate_after_cuts_vcpu_h": est["billed_vcpu_h"],
                                            "default_vcpu_h": default["billed_vcpu_h"], "limit_vcpu_h": limit},
            "reason": reason}


def run_size(timing_path: str | Path, billed_so_far: float, out_dir: str | Path, *, dry_run: bool = False,
             log: Callable[[str], None] = print) -> int:
    """sizes.json from a timing.json; exit 3 when the read must not run. A real size refuses a dry timing, one not
    timed under the pinned v27, and a v27 that misses its pin or differs from the code; sizes.json records the pin."""
    from ..eval.provenance import sha256_file

    timing = json.loads(Path(timing_path).read_text())
    if timing.get("format") != TIMING_FORMAT:
        raise ValueError(f"{timing_path} is not a {TIMING_FORMAT} file")
    if not dry_run and timing.get("dry_run") is not False:
        raise ValueError("a real size needs a real timing.json (not a dry run)")
    if not dry_run:
        refuse(prereg_problems() + ([] if PREREG_V27_SHA256 is not None and timing.get("prereg") == PREREG_V27_SHA256
                                    else ["timing.json was not timed under the pinned v27"]))
    doc = {**size_rule(timing, billed_so_far), "dry_run": dry_run, "prereg": PREREG_V27_SHA256,
           "timing_sha256": sha256_file(str(timing_path))}
    _write_atomic(Path(out_dir) / "sizes.json", json.dumps(doc, indent=1, sort_keys=True) + "\n")
    log(f"[indep_read] size: run {doc['run']} cuts {doc['cuts']} estimate {doc['estimate']['billed_vcpu_h']:.2f} "
        f"vCPU-h limit {doc['limit_vcpu_h']:.2f} {doc['reason'] or ''}")
    return 0 if doc["run"] else SIZE_EXIT


# --- task 1.5: the pre-registration v27 (frozen before any data) ---
#
# `registered_prereg_v27(reserved)` rebuilds the whole document from the code: every constant, threshold and rule
# the screen, the play, the size rule and the reading use, the stages and how their episode seeds are derived, the
# reserved-seed digest, the checkpoint and input SHA-256s, and source fingerprints of the functions that implement the
# rules (a changed rule fails the pin). `--mode freeze` writes it; `PREREG_V27_SHA256` pins the file; a real run (and a
# real timing / size) refuses when the file misses its pin or differs from the rebuilt document (`prereg_problems`).

PREREG_FORMAT = "m6-prereg-v27"
CHANGE = "add-m6-independent-read"
USER_PLANNING_ASSUMPTIONS = (  # notes/user-decisions.md, as written; not asked of the user
    "The worlds are filtered like the training population (loaded, not saturated, bar alive). A read on a wider "
    "population would be a different question.",
    "Both sizes decide. EXP-0131 let only 12 producers decide.",
    "The floor is 3 standard errors over this read's worlds, because fresh worlds have no atlas noise floor.",
    "After the read the worlds are reserved: they cannot be used for training or tuning.")
DECISIONS_V27 = {
    "user_2026_11_27": "the independent read approved for planning (\"propose what you consider more appropriate\"); "
                       "compute authority up to 100 vCPU-h per day, the 15 vCPU-h tranche set under it",
    "director_2026_11_27": "selection and reading use different episodes (design.md D3): the bar screens on 2 "
                           "episodes of m6-indep-screen, every arm, the bar included, plays 2 other episodes of "
                           "m6-indep-read; every threshold and filter kept (the superviser's options: state the "
                           "asymmetry, a death tolerance, drop the bar-death filter, not taken)",
    "supervisor_2026_11_27_timing_worlds": "the timing worlds are drawn under their own atlas name m6-indep-v1-timing "
                                           "(same generator, same reserved-seed skip, never a pool world)",
    "supervisor_2026_11_27_screen_pricing": "the size rule prices the bar screen at every draw that passes the load "
                                            "filter (timing.json's load_filter pass_rho), not sizing.md's about "
                                            "80 / 40; cut order, floors and limit unchanged; sizes.json reports both"}
READING_EDGE_RULES = (  # notes/1.3.md's edge rules as rewritten in R1
    "1 deaths are counted over rows (world x episode x replicate; producer_read._flags, as EXP-0102 / EXP-0131); "
    "every row counted is a reading row (stage m6-indep-read), the bar's included; the bar-alive filter is "
    "evaluated on the separate screening episodes, so the bar can die or saturate on a read world's reading "
    "episodes, the world stays, and the deaths guard compares two stacks on the same reading rows",
    "2 the run-down and starvation shares are flagged rows / all rows of that arm on the size's read worlds "
    "(order_es_validate.row_flags at the registered X / Y)",
    "3 fewer than 2 worlds: no SE, no floor, reading undefined (failed starts with 'floor undefined: fewer than 2 "
    "worlds'), counted as not passing; SE = 0 gives floor 0 and the rule applies unchanged",
    "4 rho terciles per size from the selection over the worlds actually read: sorted by (rho, world id), rank i of "
    "n -> tercile floor(3i / n) + 1 (t1 = low rho); rho_tercile_upper = the largest rho of t1 and t2",
    "5 an arm the size rule cut reads cut, never deciding (only imit and f40_def can be cut); an effect needing a "
    "cut arm is g null with a note; a size a dry run did not play is not_played and counts as not passing",
    "6 a world count between the floor and the target: the reading on the worlds actually read, nothing rescaled; "
    "per_size.reduced names the reason, n_worlds / planned / target recorded",
    "7 axis cells describe f40_v15 - bar only: makers per product = the generator's choice lever, regime = the "
    "entry's regime, demand pattern = the pattern lever; cell SE = sample stdev / sqrt(k), undefined below 2 "
    "worlds; deficit = k >= 4 and mean gap < -3 SE with SE defined (SE 0: any negative mean); worst world = the "
    "smallest gap, ties by world id; share negative counts gaps < 0",
    "8 concentration: the top quarter = the ceil(n / 4) worlds with the largest f40_v15 - bar gap (ties by world "
    "id); share = their gap sum / the total gap; null when the total is <= 0; above 1 possible",
    "9 effects are world-paired: turn heads = mean_w(f40_v15 - f40_def), RL = mean_w(f40_def - imit), each with SE "
    "and 3 SE, reported only",
    "10 reward terms per arm, the bar included: the mean per episode row of term_units, term_rundown, "
    "term_starving, term_death (Phi's raw terms at X / Y, unweighted), with units, deaths (a row count), both "
    "shares and holding_units_per_cycle",
    "11 the driver writes RESULT.md's skeleton while its first line is the marker comment, never after an edit; a "
    "dry run's skeleton and reading.json say 'not a reading'; an invalid run's skeleton lists the problems",
    "12 confirmed_42_only carries design.md D10's wording")


def _sources(fns: Sequence[Callable[..., Any]]) -> str:
    return hashlib.sha256("".join(inspect.getsource(f) for f in fns).encode()).hexdigest()


def code_fingerprints() -> dict[str, str]:
    """sha256 of the sources that implement each registered rule (any edit to one changes v27's document). The
    world generator's config build itself is pinned by `GENERATOR_VERSION` and the seed digests (review round 1)."""
    from ..eval import families as fam
    from ..eval import routing_audit as ra
    from ..eval import world_space as ws
    from . import order_es_validate as ov
    from . import order_es_worlds as oew
    from . import producer_read as pr

    return {
        "jobs": job_fingerprint(),
        "draws_and_reserved": _sources([earlier_stages, earlier_worlds, reserved_seeds, reserved_digest, holder,
                                        draws, entry_dict, confirmation_seeds, timing_draw, pool_seeds]),
        # D3's first filter: the measured rho of `draws` = demand units per cycle / top-layer throughput
        "load_filter": _sources([oew._rho, fam.demand_units_per_cycle, fam.top_layer_throughput]),
        "sampling_and_seeds": _sources([ws.sample_worlds, ws.sample_levers, ws.lhs_columns, ws.world_seed,
                                        ws.world_id, ws.episode_seeds, ra.grid_seed]),
        "selection": _sources([bar_outcome, draw_status, row_problems, select, screen, exit_status, bar_rows_sha256,
                               selection_inputs, selection_doc, load_selection, kept_entries]),
        "validity": _sources([read_entries, collision_problems, digest_problems, stage_problems, rows_problems,
                              read_problems, lock_order_problems, expected_keys, plan_problems]),
        "size_rule": _sources([estimate, _cut, size_rule, timing_jobs]),
        "reading": _sources([mean_se, world_means, paired_gaps, gap_stats, arm_reading, overall_reading, world_axes,
                             rho_terciles, axis_cells, concentration, reward_terms, size_reading, build_reading,
                             pr._flags, pr._guard_ok, ov.row_flags]),
    }


def registered_prereg_v27(reserved: Reserved) -> dict[str, Any]:
    """The v27 document from the code, with the reserved set's digest (`reserved_seeds()` for a real run)."""
    from ..eval.gate import DEFAULT_PARAMS
    from ..eval.provenance import sha256_file
    from ..eval.registry import REGISTRY_V1, REGISTRY_V2
    from ..eval.world_space import GENERATOR_VERSION
    from .order_es_worlds import X_RUNDOWN, Y_STARVATION

    conf = confirmation_seeds()
    sizes = [str(s) for s in SIZES]
    return {
        "format": PREREG_FORMAT, "change": CHANGE,
        "task": "1.5 (frozen before any data; the timing seed 2.1 and the read 3.1 run under it)",
        "subject": {
            "candidate": "F40 + v15 turn heads: m6_onpolicy.load_start with EXP-0126 models.pt (F40's trunk, gates, "
                         "v15 turn heads, EXP-0100's orderer) and the EXP-0110 start's replenish head, played only "
                         "through m6_onpolicy.deployed_policies in the producer-turn env (m6_final_read.final_job)",
            "bar": "k5_rf5 + MWWk on EXP-0131's base path (m6_imitation.side_effect_job(kind='monitor_base'))",
            "deciding_arm": DECIDING},
        "arms": {
            "arms": list(ARMS), "learned": list(LEARNED_ARMS), "bar": BAR, "deciding": DECIDING,
            "models": {a: arm_models(a, "EXP-0126 models.pt", "EXP-0110 start_models.pt") for a in LEARNED_ARMS},
            "turns": {DECIDING: "the v15 heads' fund and accept policies", F40_DEF: "the default turns",
                      IMIT: "the default turns (the start has no turn heads)"},
            "reported": [F40_DEF, IMIT], "never_cut": [DECIDING, BAR, "the bar screen"]},
        "checkpoints_sha256": {"turn_models (EXP-0126 artifacts/models.pt)": TURN_MODELS_SHA256,
                               "start_models (EXP-0110 artifacts/start_models.pt)": START_MODELS_SHA256},
        "inputs_sha256": {"eval/registry/side_effect_params_v2.json (X / Y of the guards)": sha256_file(
                              str(DEFAULT_PARAMS)),
                          "eval/registry/worlds_v1.json (reserved seeds)": sha256_file(str(REGISTRY_V1)),
                          "eval/registry/worlds_v2.json (reserved seeds)": sha256_file(str(REGISTRY_V2))},
        "worlds": {
            "atlas_name": ATLAS_NAME, "generator_version": GENERATOR_VERSION, "sizes": list(SIZES),
            "draw_rule": "world_space.sample_worlds(atlas_name, size, pool[size]): the Latin hypercube of the "
                         "world-space generator over the atlas lever distribution, in index order; world i's seed "
                         "= sha256(atlas_name, size, i); 12 before 42, one duplicate check across both sizes",
            "pool": {s: POOL[int(s)] for s in sizes}, "target": {s: TARGET[int(s)] for s in sizes},
            "floor": {s: FLOOR[int(s)] for s in sizes},
            "floor_rule": "fewer eligible worlds in the pool than the floor at either size: the read does not run "
                          "(exit 3) and the implementer reports",
            "short_of_target": "pool exhausted with floor <= kept < target: the read runs on the kept worlds",
            "skip_rule": "a draw whose world seed, a reading seed or a screening seed is reserved is skipped "
                         "(skipped_reserved_seed, the seed, its kind and its holder recorded); a seed an earlier "
                         "draw holds, or one seed twice in a draw, is skipped (skipped_duplicate_seed, both "
                         "occurrences with their kinds); the next draw takes its place"},
        "stages": {
            "screen": {"name": SCREEN_STAGE, "role": "the bar only; decides the selection; never a reading row"},
            "read": {"name": STAGE, "role": "every arm, the bar included; the only reading rows; played after the "
                                            "selection lock"},
            "episode_seeds": "world_space.episode_seeds(world_id, episodes_per_world, stage) = grid_seed(world_id, "
                             "stage, j) for j < episodes_per_world (prefix-stable); the two stages share no seed by "
                             "the skip rule",
            "episodes_per_world": EPISODES_PER_WORLD,
            "dry_run_salts": [screen_stage_name(True), stage_name(True), timing_stage(True)],
            "dry_run_rule": "a dry run plays the -dry salts only, so the registered stages stay unplayed"},
        "reserved": {
            "rule": "every order_es_worlds.reserved_seeds source except this set's own (m6_indep), every "
                    "m4-es-train-v1 world seed (the first registry.M4_RESERVED_INDICES indices at 12 and 42), and "
                    "the first EARLIER_DEPTH episode seeds of every stage in m6_credit_horizon.contrast_earlier_"
                    "stages plus both contrast salts on every atlas v1 sample world and every m4-es-train-v1 pool "
                    "draw (a superset)",
            "sources": {k: len(v) for k, v in sorted(reserved.items())},
            "sha256": reserved_digest(reserved),
            "digest_rule": "sha256 of the canonical JSON of the sorted union of every source",
            "confirmation_set": {
                "source": RESERVED_SOURCE, "seeds": len(conf),
                "sha256": hashlib.sha256(_canonical(sorted(conf))).hexdigest(),
                "rule": "every m6-indep-v1 pool draw (kept, dropped or skipped) with its world seed and its "
                        "m6-indep-screen and m6-indep-read episode seeds, plus the m6-indep-v1-timing LHS with its "
                        "m6-indep-timing episode seeds; order_es_worlds.reserved_seeds lists it (task 1.4), so no "
                        "later training or selection run draws them; this read's own reserved set leaves it out"},
            "collision_rule": "a read world whose world or episode seed is reserved refuses the run, naming the "
                              "seed"},
        "eligibility": {
            "order": "applied in index order on the screening episodes only until target worlds are kept",
            "filters": [f"measured rho > {RHO_LOADED} (offline)",
                        "the bar alive on both screening episodes at replicates 0 and 1",
                        f"the bar's fill on the screening episodes < {SATURATION_FILL}"],
            "rho_loaded": RHO_LOADED, "saturation_fill": SATURATION_FILL,
            "fill": "the mean of fulfilled / ordered consumer units over the four screening rows (a row that "
                    "ordered nothing adds no fill)",
            "selection_rows": "the bar's screening episodes only; never reading rows (design.md D3, director "
                              "decision 2026-11-27); a world stays in the read whatever the bar does on its reading "
                              "episodes",
            "waves": "the fewest draws that can still reach the target (plus up to workers more for idle "
                     "workers), so the selection equals playing the whole pool and keeping the first eligible "
                     "worlds",
            "selection_file": f"{SELECTION_FILE} ({SELECTION_FORMAT}), content-hashed, every draw with its status "
                              "and reason, written and its SHA-256 locked before any reading job is built"},
        "play": {
            "horizons": {s: HORIZONS[int(s)] for s in sizes}, "replicates": list(REPLICATES),
            "draw_key": "DrawKey(world, episode, replicate), the same in every arm of a world-episode",
            "digests": "demand and shock digests equal across the arms of every world-episode-replicate",
            "rows": "the gate row (death, r_start / r_end, fills, holding, demand and shock digests), trace cells, "
                    "units, the reward's raw terms (term_units / term_rundown / term_starving / term_death) and "
                    "flag_dead / flag_rundown / flag_starved",
            "side_effect_xy": [float(X_RUNDOWN), float(Y_STARVATION)]},
        "timing": {
            "atlas": TIMING_ATLAS, "stage": TIMING_STAGE, "pool": TIMING_POOL,
            "world_rule": "per size the first playable draw (not reserved, no seed of the pool, rho > 0.28) of "
                          "the m6-indep-v1-timing LHS; never a pool world (supervisor decision 2026-11-27)",
            "episodes": "the first timing episode times the bar's screening episode, the second every arm, the bar "
                        "included, on a reading episode",
            "copies": "ceil(workers / (arms + 1)) copies per size over replicates 0.., 42 first, every worker busy",
            "load_filter": "timing.json records the pool's offline pass_rho per size"},
        "size_rule": {
            "config": json.loads(json.dumps(asdict(SizeConfig()))),
            "cuts": list(SIZE_CUTS), "sizing_md_screen_draws": {str(k): v for k, v in SIZING_MD_SCREEN_DRAWS.items()},
            "steps": ["estimate from timing.json at the default sizes: the bar screen = screen_draws x episodes x "
                      "replicates x the bar's screening-episode seconds, screen_draws = every draw passing the load "
                      "filter (supervisor decision; sizing.md's 80 / 40 reported beside it); the bar on the reading "
                      "episodes = worlds x episodes x replicates x the bar's reading seconds (never cut); the learned "
                      "arms = worlds x episodes x replicates x their seconds; each phase's wall = max(CPU-s / "
                      "pod_workers, its longest episode); billed = (screen wall + read wall + setup_seconds) x "
                      "pod_workers / 3600",
                      "limit = (tranche_vcpu_h - billed so far) / stop_factor",
                      "cut in order until it fits: imit@42, f40_def@42, worlds@42 one at a time down to the floor, "
                      "imit@12; a later cut never undoes an earlier one",
                      "never cut: f40_v15, the bar, the bar screen",
                      "floor 36 worlds at 12 and 16 at 42; below the floors, or not fitting after every cut, or an "
                      "invalid timing: run false, exit 3, the shortfall and the default sizes' cost named",
                      "stop = min(stop_factor x estimate, tranche_vcpu_h - billed so far)",
                      "a real size refuses a dry timing or one not timed under the pinned v27"]},
        "reading": {
            "rule": READ_RULE, "floor_se": READ_FLOOR_SE, "clauses": list(CLAUSES),
            "readings": [BETTER, PARITY, SHORT, UNDEFINED, CUT, NOT_PLAYED],
            "boundaries": "better needs g > floor; parity needs g >= -floor (g = +floor reads parity)",
            "guards": "producer_read._guard_ok over the arm's rows on the size's read worlds against the bar's: "
                      "deaths <= the bar's, run-down share <= the bar's, starvation share <= the bar's",
            "overall": [CONFIRMED, CONFIRMED_12, CONFIRMED_42, NOT_CONFIRMED],
            "overall_rule": "from f40_v15: confirmed if 12 and 42 read parity or better; confirmed_12_only / "
                            "confirmed_42_only if only that size does; not_confirmed otherwise (undefined, cut, "
                            "not_played count as not passing)",
            "reference_arms": "f40_def and imit read by the same rule, reported, never in the overall reading",
            "edge_rules": list(READING_EDGE_RULES)},
        "maps": {
            "arm": DECIDING, "axes": list(AXES), "deficit_min_worlds": DEFICIT_MIN_WORLDS,
            "deficit_rule": "a cell of at least deficit_min_worlds worlds whose mean gap < -floor_se x its SE "
                            "(sample stdev / sqrt(k)); reported, never deciding",
            "cell_fields": ["worlds", "n", "mean_gap", "se", "share_negative", "worst_world", "worst_gap", "deficit"],
            "effects": {k: list(v) for k, v in EFFECTS.items()}, "terms": list(TERMS),
            "concentration": "the share of the total f40_v15 - bar gap carried by the top quarter (ceil(n / 4)) of "
                             "worlds by gap; null when the total is not positive",
            "never_deciding": "no map, reference arm, effect, reward term or concentration changes a size's reading"},
        "outcomes": {"leads_to": dict(D10), "deficit_cell": DEFICIT_D10},
        "planning_assumptions": list(USER_PLANNING_ASSUMPTIONS),
        "decisions": dict(DECISIONS_V27),
        "validity": ["a real run refuses: v27 not matching its pin; the document rebuilt from the code (on the "
                     "run's reserved set) differing from v27 (the sections named); a checkpoint SHA-256 not v27's; a "
                     "source commit that is not 40-hex; the held-out ledger without exactly one pending entry for "
                     "held-out/m6-indep-v1 naming v27 and both checkpoint SHA-256s, or with a closed one; a dry-run "
                     "filter; a sizes.json that is not a real one sized under the pinned v27",
                     "a failed job, an action or observation outside its space, a missing, duplicate or foreign row, "
                     "a row of another horizon, a digest difference, a reading row on a screening episode or of "
                     "another stage, or a reading row stamped before the selection lock: invalid, exit 2, no reading",
                     "segments saved as they finish; a resume is blind (same commit, pre-registration, plan, job "
                     "fingerprint, reserved digest); --mode recompute rebuilds reading.json from the pulled rows "
                     "(MATCH 0, MISMATCH or invalid 2)",
                     "the roster, registry, champion and gate parameter files are not read for change and not "
                     "written"],
        "ledger": {"path": "experiments/m6_heldout_ledger.json", "key": LEDGER_KEY,
                   "pending_fields": ["key", "status", "subject", "turn_models_sha256", "replenish_models_sha256",
                                      "prereg", "opened"],
                   "rule": "committed pending before the launch (task 1.5); closed with the reading by task 3.1"},
        "formats": {"selection": SELECTION_FORMAT, "run": RUN_FORMAT, "timing": TIMING_FORMAT, "sizes": SIZES_FORMAT},
        "code_fingerprints": code_fingerprints(),
    }


def prereg_diff(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """The differing sections of two documents, one level down where both hold a dict (e.g. `reading.rule`)."""
    out = []
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k), b.get(k)
        if x == y:
            continue
        if isinstance(x, dict) and isinstance(y, dict):
            out += [f"{k}.{j}" for j in sorted(set(x) | set(y)) if x.get(j) != y.get(j)]
        else:
            out.append(k)
    return out


def freeze(turn_models: str, start_models: str, path: Path | None = None,
           reserved: Reserved | None = None) -> str:
    """Write v27 from the code (refused when a checkpoint is not the registered one); returns its SHA-256, to pin in
    PREREG_V27_SHA256."""
    from ..eval.provenance import sha256_file

    p = checkpoint_problems(turn_models, start_models)
    if p:
        raise ValueError("cannot freeze v27: " + "; ".join(p))
    path = PREREG_V27_PATH if path is None else Path(path)
    doc = registered_prereg_v27(reserved_seeds() if reserved is None else reserved)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return sha256_file(str(path))


# --- CLI ---


def _sizes_arg(s: str | None) -> dict[int, int] | None:
    """`12:4,42:3` -> {12: 4, 42: 3}."""
    if not s:
        return None
    return {int(k): int(v) for k, v in (x.split(":") for x in s.split(",") if x)}


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    from . import m6_imitation as im

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("freeze", "timing", "size", "run", "recompute"), required=True)
    ap.add_argument("--turn-models", default="", help="EXP-0126 models.pt")
    ap.add_argument("--start-models", default="", help="EXP-0110 start_models.pt")
    ap.add_argument("--ledger", default=str(im.HELDOUT_LEDGER), help="the held-out ledger (a staged copy on the pod)")
    ap.add_argument("--out-dir", help="every mode but freeze")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--timing", help="size: timing.json")
    ap.add_argument("--billed-vcpu-h", type=float, default=0.0, help="size: the tranche billed so far")
    ap.add_argument("--sizes", help="run: sizes.json")
    ap.add_argument("--pools", help="dry run: e.g. 12:4,42:3")
    ap.add_argument("--targets", help="dry run: e.g. 12:2,42:1")
    ap.add_argument("--floors", help="dry run: e.g. 12:1,42:1")
    ap.add_argument("--horizon", type=int, help="dry run: one horizon for both sizes")
    ap.add_argument("--arms", help="dry run: learned arms, e.g. f40_v15")
    ap.add_argument("--episodes", type=int, help="dry run: episodes per world (1 or 2)")
    ap.add_argument("--shock-profile", choices=("shocks-i-smoke",), help="dry run: shock onsets at cycles 2-8")
    ap.add_argument("--segment-rows", type=int, default=0)
    a = ap.parse_args(argv)
    horizons = None if a.horizon is None else {s: a.horizon for s in SIZES}
    window = None
    if a.shock_profile:
        from ..eval.shock_profiles import SMOKE_START_WINDOW

        window = tuple(SMOKE_START_WINDOW)
    if a.mode != "freeze" and not a.out_dir:
        ap.error(f"--mode {a.mode} needs --out-dir")
    try:
        if a.mode == "freeze":
            sha = freeze(a.turn_models, a.start_models)
            print(f"[indep_read] froze {PREREG_V27_PATH.name}: sha256 {sha} (pin it in PREREG_V27_SHA256)")
            return 0
        if a.mode == "recompute":
            return recompute(a.out_dir)
        if a.mode == "size":
            return run_size(a.timing, a.billed_vcpu_h, a.out_dir, dry_run=a.dry_run)
        if a.mode == "timing":
            return run_timing(a.out_dir, turn_models=a.turn_models, start_models=a.start_models, workers=a.workers,
                              source_commit=a.source_commit, dry_run=a.dry_run, horizons=horizons,
                              pools=_sizes_arg(a.pools), shock_window=window)
        return run(a.out_dir, turn_models=a.turn_models, start_models=a.start_models, ledger=a.ledger,
                   workers=a.workers, source_commit=a.source_commit, dry_run=a.dry_run, sizes_path=a.sizes,
                   pools=_sizes_arg(a.pools), targets=_sizes_arg(a.targets), floors=_sizes_arg(a.floors),
                   horizons=horizons, arms=a.arms.split(",") if a.arms else None, shock_window=window,
                   episodes=a.episodes, segment_rows=a.segment_rows)
    except ValueError as exc:
        print(f"[indep_read] refused: {exc}", file=sys.stderr)
        return INVALID_EXIT


if __name__ == "__main__":
    sys.exit(main())
