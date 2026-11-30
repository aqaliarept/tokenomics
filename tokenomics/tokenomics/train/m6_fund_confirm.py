"""The fund-rule confirmation read (add-fund-rule-confirmation, task 1.1; design.md D1-D8): today's split of the
investment fund (`cutoff`) against `cutoff_spill` (ADR-0064) for the bar `k5_rf5` (+ MWWk) and the deployed learned
stack `f40_v15` (deciding), neither rebuilt, on fresh worlds (deciding) and on registry v2's development gate worlds
(reported). Every reading job plays as a recording system (add-event-store, ADR-0065): no eval observer is attached,
and the fund tables and the fund identities are queries over the dataset.

Worlds (D1). Fresh: `m6_indep_read.draws` under the atlas `m6-fund-v1`, pools 192 / 96, targets 48 / 24, floors
36 / 16, horizons 100 / 200, 2 episodes x replicates 0 / 1; a screening stage (`m6-fund-screen`, the bar under today's
rule only, EXP-0139's three filters, in waves; `m6_indep_read.screen` / `select` unchanged) and a reading stage
(`m6-fund-read`) that share no seed; `selection.json` and its lock are written before any reading job is built. Timing
worlds under `m6-fund-v1-timing`. Gate (reported): registry v2 entries with split `development` and status `gate` (12 per
size), the first three episode seeds the registry lists, replicate 0, horizon 100 (the gate's; director's ruling 2):
288 episodes; a job naming a sealed world refuses the run.

Arms and rules (D2): each arm on its EXP-0139 job path (`m6_ttl_read.play_ttl_job` at TTL 2), the rule reaching the
world through `m6_fund_rule._ruled` (import; nothing pinned is edited), the same draw keys under both rules.

Recording (D3): the env builders of both paths are wrapped so the env plays with `record_events` on
(`build_system(..., record_events=True)`); the episode's tables go to the job's work directory and the parent merges,
converts (and uploads) them per segment through `m6_event_slice`'s writer. Twins (the same job unrecorded, inside the
job): replicate 0 at 12, the first 8 kept worlds at 42 (replicate 0), and the first gate world of each size x regime;
both rules, both arms. `--mode size` cuts recording (`events`) first when the timing step saw a recording problem, and
the read then runs without it (checks D4.3 and D4.5 named as dropped).

Validity (D4; any miss = invalid, exit 2), readings (D5; per size and arm: prize, guards and label by EXP-0143's rules
unchanged, `m6_fund_rule.paired_units` / `guard_check` / `spill_reading`; the reading from `f40_v15`: `confirmed` /
`confirmed_12_only` / `confirmed_42_only` / `not_confirmed`, `undefined` when a size stops below its floor), reported
tables (D6), what each reading leads to (D7) and the cautions (D8): see each section below.

Nothing here feeds a policy, a gate world, a registry, a roster or a champion; no rule is adopted.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import json
import os
import socket
import sys
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Any, NoReturn

from . import m6_fund_rule as fr
from . import m6_indep_read as ir
from . import m6_slack_read as sr
from . import m6_ttl_read as tr

CHANGE = "add-fund-rule-confirmation"
ATLAS_NAME = "m6-fund-v1"
STAGE = "m6-fund-read"  # every fresh reading row
SCREEN_STAGE = "m6-fund-screen"  # the bar's screening episodes under today's rule; never a reading row
TIMING_ATLAS = "m6-fund-v1-timing"
TIMING_STAGE = "m6-fund-timing"
TIMING_POOL = 8  # the timing LHS per size; the first playable draw is the timing world
TIMING_EPISODES = 1
GATE_STAGE = "registry-v2-development"  # the stamped label of a gate row (its seeds are the registry's)
DRY_SUFFIX = ir.DRY_SUFFIX
SIZES = (12, 42)
POOL, TARGET, FLOOR = dict(ir.POOL), dict(ir.TARGET), dict(ir.FLOOR)  # 192 / 96, 48 / 24, 36 / 16
HORIZONS = dict(ir.HORIZONS)  # 100 / 200
EPISODES_PER_WORLD = ir.EPISODES_PER_WORLD  # 2
REPLICATES = ir.REPLICATES  # (0, 1)
GATE_HORIZON = 100  # the gate's horizon at both sizes (gate_cli's default; the registry file holds none)
GATE_REPLICATE = 0
GATE_EPISODES = 3  # ruling 2: the first three registry episode seeds of each development gate world
TTL = 2
TTL_FIELD, RULE_FIELD = tr.TTL_FIELD, fr.RULE_FIELD  # order_ttl, fd_rule
RULE_IN_FORCE, TWIN_RULE_IN_FORCE, UNSET = fr.RULE_IN_FORCE, fr.TWIN_RULE_IN_FORCE, fr.UNSET
CUTOFF, SPILL = fr.CUTOFF, fr.SPILL
RULES = (CUTOFF, SPILL)  # D2: no ceiling arm
K5, V15 = ir.BAR, ir.DECIDING  # k5_rf5, f40_v15
ARMS = (V15, K5)
DECIDING_ARM = V15
FRESH, GATE = "fresh", "gate"
PART_FIELD, KIND_FIELD = "fc_part", "fc_kind"
SCREEN_KIND, COPY_KIND = "screen", "copy"
TWIN_REPLICATE_12, TWIN_WORLDS_42 = 0, 8  # D3
RESERVED_SOURCE = "m6_fund"  # this read's source in order_es_worlds.post_v29_reserved_seeds (ruling 1)
OWN_PREFIXES = ("fc_", "fd_", "es_")  # this driver's job fields and cells
TIMING_FIELDS = ("seconds", ir.FINISHED_AT)
JOB_EXTRA = (PART_FIELD, KIND_FIELD, "fc_twin", "fc_record", RULE_FIELD, "es_episode_id", "es_work", "es_dataset")
SLIM_DROP = ("trace_capacity_ratio_trace", "consumer_fulfilled_units_trace", "fund_shares")
EVENT_SEGMENT, SCREEN_SEGMENT = "event", ir.SCREEN_SEGMENT  # row segments; `event` keeps m6_event_slice's numbering
RUN_FILE, ROWS_FILE, LIVE_FILE, READING_FILE = ir.RUN_FILE, ir.ROWS_FILE, ir.LIVE_FILE, ir.READING_FILE
SCREEN_ROWS_FILE, SELECTION_FILE, LOCK_FILE = ir.SCREEN_ROWS_FILE, ir.SELECTION_FILE, ir.LOCK_FILE
MANIFEST_FILE, DATASET_DIR, TIMING_EVENTS = "manifest.json", "dataset", "timing_events"
STATS_FILE = "segment_stats.jsonl"
SELECTION_FORMAT, RUN_FORMAT = "m6-fund-confirm-selection-v1", "m6-fund-confirm-run-v1"
TIMING_FORMAT, SIZES_FORMAT = "m6-fund-confirm-timing-v1", "m6-fund-confirm-sizes-v1"
READING_FORMAT, EXIT_FORMAT = "m6-fund-confirm-reading-v1", "m6-fund-confirm-exit-v1"
INVALID, INVALID_EXIT, SIZE_EXIT, ERROR_EXIT = ir.INVALID, ir.INVALID_EXIT, ir.SIZE_EXIT, 1
X86 = sr.X86
ANALYSES = Path(__file__).resolve().parents[1] / "eval" / "events" / "analyses"
IDENTITY_SQL, TABLES_SQL = ANALYSES / "fund_identities.sql", ANALYSES / "fund_tables.sql"
PREREG_V34_PATH = Path(__file__).resolve().parent / "registry" / "m6_prereg_v34.json"
PREREG_V34_SHA256 = "7400b717d589c4cb00b1b29d33f644f2dbd514b75970d317a06127e299269e40"  # task 1.2 review round 1 (v34 re-frozen 2026-11-30)
PREREG_FORMAT = "m6-prereg-v34"

Key = tuple[str, str, str, str, str, str]  # (world, episode, replicate, arm, order_ttl, fd_rule)
JobFn = Callable[[Mapping[str, Any]], dict[str, str]]

# D5 (EXP-0143's rules, unchanged; the line and the floors are m6_fund_rule's)
CONFIRMED, CONFIRMED_12, CONFIRMED_42, NOT_CONFIRMED = ("confirmed", "confirmed_12_only", "confirmed_42_only",
                                                        "not_confirmed")
UNDEFINED, NOT_PLAYED = ir.UNDEFINED, ir.NOT_PLAYED
LEVER, HARMFUL = fr.LEVER, fr.HARMFUL
READING_RULE = (
    "design.md D5, per size (12 and 42) and arm, on the fresh worlds only, by EXP-0143's rules unchanged "
    "(m6_fund_rule.paired_units, guard_check, spill_reading): (1) prize of cutoff_spill against cutoff = per world the "
    "mean over its episodes x replicates of the paired difference in delivered units, the mean over worlds, floor 3 SE "
    "(sample stdev / sqrt n) -> gains / level / loses (undefined below 2 worlds); relative prize = that mean / the mean "
    "over the same worlds of the world-mean units under cutoff. (2) Guards against the same stack under cutoff: "
    "run-down and starvation share worse when the paired per-world difference is above its 3 SE floor; deaths worse "
    "when that fires or the death share rises by more than 0.01. (3) Label: lever (gains, relative >= 0.05, no guard "
    "worse) / minor (gains otherwise, the failing condition named) / none (level) / harmful (loses). The reading, from "
    "f40_v15: a size confirms when f40_v15 reads lever there and the bar (k5_rf5) is not harmful there; confirmed when "
    "both sizes confirm, confirmed_12_only / confirmed_42_only when only that size does, not_confirmed when neither; "
    "undefined when a size stopped below its floor of worlds or a label there is undefined. The bar's labels are "
    "reported beside it. Nothing here is marked diagnostic: the worlds are fresh.")
D7 = {CONFIRMED: "The director brings an ADR to the user proposing cutoff_spill as the rule of new world sets (existing "
                 "sets keep today's rule and stay reproducible), with what adoption needs: the gate's registry, roster "
                 "and parameters re-screened under the rule (gate v3; each a human gate), the learned stack rebuilt or "
                 "re-read under it, and the side effects (held stock, run-down).",
      CONFIRMED_12: "To the user with the size that failed (42) and its cause read from the recorded events, before any "
                    "proposal.",
      CONFIRMED_42: "To the user with the size that failed (12) and its cause read from the recorded events, before any "
                    "proposal.",
      NOT_CONFIRMED: "EXP-0143's gain did not carry to fresh worlds; the difference between the two world sets is "
                     "diagnosed from the events and EXP-0143's rows first.",
      UNDEFINED: "A size stopped below its floor of worlds (or a label is undefined): the director decides on a wider "
                 "pool; no reading."}
D8 = ("The stacks were built under today's rule (not rebuilt for cutoff_spill).",
      "The roster's hindsight baseline under the rule is not measured: two stacks on development gate worlds show the "
      "direction, not the gate's new reference.",
      "Sealed worlds are not read.",
      "A world where the asks exceed the fund is not in the sample unless the screen draws one.")
REPORTED = ("Reported, never deciding (design.md D6): the bar's labels; the edge f40_v15 - k5_rf5 under each rule by "
            "EXP-0139's rule; from the event store per rule, arm and size the share of the fund spent, budgets, asks and "
            "grants by role, asks unmet after stage 2 and after the rule, the share of cycles where the pool did not "
            "cover every unmet ask, input orders never funded by role; held stock, investment rejection, lost units by "
            "the routing tracer's reasons; by regime and rho tercile; per world; the gate's development worlds (prize per "
            "arm by size and regime, with the same guards); the store at scale (recording overhead from the twins, bytes "
            "per episode and table, conversion, upload and query times).")
CHECKS = ("D4.1 screening rows are the bar under today's rule only; no reading row before the selection lock",
          "D4.2 demand and shock digests equal across rules, arms and replicates of a world-episode",
          "D4.3 every twin equals its recorded play on every field but the timing fields",
          "D4.4 every row ran under its job's rule, read from the system at reset (unset on a cutoff job), and the "
          "dataset's episode records the same rule",
          "D4.5 fund identities per cycle from the recorded grants (a query over the dataset; director's ruling 6, as "
          "EXP-0143 counted them): under both rules a producer's stage-2 grants <= its stage-1 budget, total grants <= "
          "the fund, no order above its target (and the record consistent: a budget row for every granted producer, "
          "stage 2 + extra = granted, nothing negative); under cutoff no extra grant; under cutoff_spill extra grants "
          "only to orders stage 2 left below target",
          "D4.6 (timing only) each timing job under cutoff played through the pinned method and with the rule path's "
          "copy bound gives equal rows",
          "D4.7 a failed job, an observation or action outside its space, a missing, doubled or foreign row, a dataset "
          "file that differs from the manifest")
DROPPED_WITHOUT_EVENTS = (CHECKS[2], CHECKS[4])


# --- stages and the reserved seeds (D1) ---


def stage_name(dry_run: bool) -> str:
    return STAGE + (DRY_SUFFIX if dry_run else "")


def screen_stage_name(dry_run: bool) -> str:
    return SCREEN_STAGE + (DRY_SUFFIX if dry_run else "")


def timing_stage(dry_run: bool) -> str:
    return TIMING_STAGE + (DRY_SUFFIX if dry_run else "")


def earlier_stages() -> list[str]:
    """Every episode-seed stage played before this read, real and dry: the TTL read's list and its own three stages
    (EXP-0140 to EXP-0143 and the event slice replayed EXP-0139's jobs and drew no seed)."""
    own = [f(d) for d in (False, True) for f in (tr.stage_name, tr.screen_stage_name, tr.timing_stage)]
    return list(dict.fromkeys([*tr.earlier_stages(), *own]))


@functools.lru_cache(maxsize=1)
def reserved_seeds() -> dict[str, frozenset[int]]:
    """{source: seeds}: every `order_es_worlds.all_reserved_seeds` source (the closed and later tiers, both frozen by
    v29), the `m4-es-train-v1` world seeds, and the first `EARLIER_DEPTH` episodes of every earlier stage on every
    world those runs used. The post-v29 tier holds only this read's own source at the freeze and later reads add theirs
    there, so it is left out: this read's reserved set never moves after v34."""
    from ..eval.registry import M4_RESERVED_INDICES, M4_TRAIN_STREAM
    from ..eval.world_space import episode_seeds, world_seed
    from .m6_credit_horizon import EARLIER_DEPTH
    from .order_es_worlds import all_reserved_seeds

    out = {f"order_es:{k}": frozenset(v) for k, v in all_reserved_seeds().items() if k != RESERVED_SOURCE}
    out["m4_train_world"] = frozenset(world_seed(M4_TRAIN_STREAM, size, i) for size in SIZES
                                      for i in range(M4_RESERVED_INDICES))
    eps: set[int] = set()
    stages = earlier_stages()
    for w in ir.earlier_worlds():
        for s in stages:
            eps.update(episode_seeds(w, EARLIER_DEPTH, s))
    out["stage_episode"] = frozenset(eps)
    return out


def fund_read_seeds() -> set[int]:
    """Every world and episode seed of this read (source `RESERVED_SOURCE`): every pool draw at 12 and 42 with its
    screening and reading episodes, and the timing LHS with its timing episodes. Seeds only (cheap)."""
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


def training_reservation_problems() -> list[str]:
    """A real run needs this read's seeds reserved for every later training draw (ruling 1): the post-v29 tier
    (`order_es_worlds.post_v29_reserved_seeds`) holds `RESERVED_SOURCE` with exactly `fund_read_seeds()`, and the
    training union (`training_reserved_union`, what `run_bar` passes to `fresh_candidates`) holds them all."""
    from .order_es_worlds import every_reserved_seeds, post_v29_reserved_seeds, training_reserved_union

    got = post_v29_reserved_seeds().get(RESERVED_SOURCE)
    if got is None:
        return [f"this read's seeds are not reserved for training: order_es_worlds.post_v29_reserved_seeds has no "
                f"source {RESERVED_SOURCE!r}"]
    own = fund_read_seeds()
    p = [] if set(got) == own else [f"the reserved source {RESERVED_SOURCE!r} differs from fund_read_seeds()"]
    if set(every_reserved_seeds().get(RESERVED_SOURCE, ())) != own or not own <= training_reserved_union():
        p.append("the training union (order_es_worlds.training_reserved_union) does not hold this read's seeds")
    return p


def fund_seeds_digest() -> str:
    """sha256 of this read's sorted seeds (v34 pins the post-v29 tier's `m6_fund` source by this content)."""
    return hashlib.sha256(json.dumps(sorted(fund_read_seeds())).encode()).hexdigest()


# --- the screen (D1): the bar under today's rule, in waves ---


def build_pools(*, dry_run: bool = False, pools: Mapping[int, int] | None = None,
                reserved: ir.Reserved | None = None, episodes: int = EPISODES_PER_WORLD) -> dict[int, list[ir.Draw]]:
    pools = POOL if pools is None else pools
    reserved = reserved_seeds() if reserved is None else reserved
    seen: set[int] = set()
    return {s: ir.draws(s, pool=pools[s], reserved=reserved, seen=seen, dry_run=dry_run, atlas=ATLAS_NAME,
                        stage=stage_name(dry_run), episodes=episodes, screen_stage=screen_stage_name(dry_run))
            for s in sorted(pools)}


def screen_player(pool: ir.Player) -> ir.Player:
    """Every screening job at TTL 2, under today's rule, marked as a screening job."""

    def run(jobs: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
        return pool([{**j, TTL_FIELD: TTL, KIND_FIELD: SCREEN_KIND} for j in jobs])

    return run


def selection_inputs(*, dry_run: bool, pools: Mapping[int, int], horizons: Mapping[int, int],
                     targets: Mapping[int, int], floors: Mapping[int, int], reserved: ir.Reserved,
                     episodes: int) -> dict[str, Any]:
    from ..eval.atlas import SATURATION_FILL as ATLAS_SATURATION
    from ..eval.world_space import GENERATOR_VERSION

    if ATLAS_SATURATION != ir.SATURATION_FILL:
        raise ValueError(f"atlas saturation fill {ATLAS_SATURATION} != {ir.SATURATION_FILL}")
    return {"atlas_name": ATLAS_NAME, "generator_version": GENERATOR_VERSION, "stage": stage_name(dry_run),
            "screen_stage": screen_stage_name(dry_run), "screen_rule": f"{CUTOFF} (unset)", "screen_ttl": TTL,
            "dry_run": dry_run, "pool": {str(s): int(n) for s, n in pools.items()},
            "target": {str(s): int(n) for s, n in targets.items()},
            "floor": {str(s): int(n) for s, n in floors.items()},
            "horizon": {str(s): int(n) for s, n in horizons.items()},
            "episodes_per_world": int(episodes), "replicates": list(REPLICATES),
            "filters": [f"measured rho > {ir.RHO_LOADED} (offline)",
                        "the bar alive on every screening episode at replicates 0 and 1, under today's rule",
                        f"the bar's fill on the screening episodes under today's rule < {ir.SATURATION_FILL}"],
            "selection_rows": "the bar's screening episodes under today's rule only; never reading rows (D1)",
            "bar": "k5_rf5 + MWWk: m6_imitation.side_effect_job(kind='monitor_base'), EXP-0131's base path",
            "reserved": {"sources": {k: len(v) for k, v in sorted(reserved.items())},
                         "sha256": ir.reserved_digest(reserved)}}


def selection_doc(sels: Mapping[int, ir.Selection], pools: Mapping[int, Sequence[ir.Draw]],
                  rows: Sequence[Mapping[str, str]], inputs: Mapping[str, Any]) -> dict[str, Any]:
    doc = ir.selection_doc(sels, pools, rows, inputs)
    doc["format"] = SELECTION_FORMAT
    doc["content_hash"] = ir.content_hash(doc)
    return doc


def load_selection(path: str | Path, sha256: str | None = None) -> dict[str, Any]:
    p = Path(path)
    raw = p.read_bytes()
    if sha256 is not None and hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"{p}: file SHA-256 differs from the recorded {sha256}")
    doc = json.loads(raw)
    if doc.get("format") != SELECTION_FORMAT or doc.get("content_hash") != ir.content_hash(doc):
        raise ValueError(f"{p}: not a verified {SELECTION_FORMAT} file")
    return doc


def read_sizes(doc: Mapping[str, Any]) -> dict[int, str]:
    """Each screened size's status; a size is read when its screen ended complete or short of target."""
    return {int(s): str(v["status"]) for s, v in doc["sizes"].items()}


def readable(status: str) -> bool:
    return status in (ir.COMPLETE, ir.SHORT_OF_TARGET)


def screen_problems(rows: Sequence[Mapping[str, Any]], dry_run: bool) -> list[str]:
    """D4.1 on the screening rows: the bar only, at TTL 2, under today's rule (the job's and the system's at reset),
    of the screening stage."""
    bad = []
    for r in rows:
        if ir.is_failure(r):
            continue  # the selection is invalid already (m6_indep_read.row_problems)
        k = ir.job_key(r)
        if r.get("arm") != K5:
            bad.append(f"{k}: arm {r.get('arm')!r}")
        if str(r.get(TTL_FIELD)) != str(TTL):
            bad.append(f"{k}: TTL {r.get(TTL_FIELD)!r}")
        if r.get(RULE_FIELD) != CUTOFF or r.get(RULE_IN_FORCE) != UNSET:
            bad.append(f"{k}: rule {r.get(RULE_FIELD)!r}, in force {r.get(RULE_IN_FORCE)!r}")
        if r.get(ir.STAGE_FIELD) != screen_stage_name(dry_run):
            bad.append(f"{k}: stage {r.get(ir.STAGE_FIELD)!r}")
    return [f"{len(bad)} screening rows are not the bar under today's rule (D4.1), e.g. {bad[:3]}"] if bad else []


# --- the gate's development worlds (D1) ---


def registry_v2() -> Any:
    from ..eval.registry import REGISTRY_V2, load_registry

    return load_registry(REGISTRY_V2)


def gate_entry(e: Any) -> dict[str, Any]:
    return {"id": e.id, "size": int(e.size), "regime": str(e.regime), "world_seed": int(e.world_seed),
            "episode_seeds": [int(x) for x in e.episode_seeds], "generator": dict(e.generator)}


def gate_world_ids(registry: Any, size: int) -> list[str]:
    """Registry v2's development gate worlds at `size`, in id order."""
    from ..eval.registry import DEVELOPMENT

    return sorted(e.id for e in registry.gate_worlds(DEVELOPMENT) if int(e.size) == size)


def gate_twin_worlds(registry: Any, ids: Sequence[str]) -> set[str]:
    """D3: the first gate world (id order) of each size x regime among `ids`."""
    first: dict[tuple[int, str], str] = {}
    for w in sorted(ids):
        e = registry.entry(w)
        first.setdefault((int(e.size), str(e.regime)), w)
    return set(first.values())


def sealed_problems(world_ids: Sequence[str], registry: Any) -> list[str]:
    """Spec: a job of a rule read naming a sealed world refuses the run; a gate job must name a development gate
    world."""
    from ..eval.registry import DEVELOPMENT, GATE as GATE_STATUS

    ids = {e.id: e for e in registry.entries}
    p = []
    for w in sorted(set(world_ids)):
        e = ids.get(w)
        if e is None:
            p.append(f"{w} is not a registry v2 world")
        elif e.split != DEVELOPMENT:
            p.append(f"{w} is a {e.split} world: sealed worlds are never played")
        elif e.status != GATE_STATUS:
            p.append(f"{w} has status {e.status!r}, not gate")
    return p


# --- the plan (sizing.md) ---


@dataclass
class Plan:
    """What the read plays: recording on or cut, the gate sizes, the fresh worlds per size (the first in index order)
    and the fresh replicates per size."""

    events: bool = True
    gate: list[int] = field(default_factory=lambda: list(SIZES))
    worlds: dict[int, int] = field(default_factory=lambda: dict(TARGET))
    replicates: dict[int, list[int]] = field(default_factory=lambda: {s: list(REPLICATES) for s in SIZES})

    def to_dict(self) -> dict[str, Any]:
        return {"events": bool(self.events), "gate": sorted(int(s) for s in self.gate),
                "worlds": {str(s): int(n) for s, n in sorted(self.worlds.items())},
                "replicates": {str(s): sorted(int(x) for x in v) for s, v in sorted(self.replicates.items())}}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Plan":
        return cls(bool(d["events"]), [int(s) for s in d["gate"]], {int(s): int(n) for s, n in d["worlds"].items()},
                   {int(s): [int(x) for x in v] for s, v in d["replicates"].items()})


SIZE_CUTS = ("events", "gate@42", "fresh@42:replicate1", "gate@12", "fresh@42:worlds")  # sizing.md, in order


def apply_cut(plan: Plan, name: str) -> Plan:
    p = Plan.from_dict(plan.to_dict())
    if name == "events":
        p.events = False
    elif name.startswith("gate@"):
        p.gate = [s for s in p.gate if s != int(name.split("@")[1])]
    elif name == "fresh@42:replicate1":
        p.replicates[42] = [0]
    else:
        raise ValueError(name)
    return p


def floor_plan(events: bool = True) -> Plan:
    """sizing.md's floor: fresh 12 whole (48 worlds, both replicates) and fresh 42 at 16 worlds, replicate 0."""
    return Plan(events, [], {12: TARGET[12], 42: FLOOR_42}, {12: list(REPLICATES), 42: [0]})


FLOOR_42 = 16  # sizing.md: fresh@42 worlds 24 -> 16


def plan_problems(plan: Plan) -> list[str]:
    """A real plan is one the size rule can give: fresh 12 whole; 16 <= worlds at 42 <= 24; the cuts in order (gate@42
    before replicate 1 at 42, before gate@12, before worlds at 42)."""
    p = []
    if plan.worlds.get(12) != TARGET[12] or sorted(plan.replicates.get(12, [])) != list(REPLICATES):
        p.append("fresh 12 is not whole")
    n42, r42 = plan.worlds.get(42), sorted(plan.replicates.get(42, []))
    if n42 is None or not FLOOR_42 <= n42 <= TARGET[42]:
        p.append(f"fresh worlds at 42 ({n42}) outside {FLOOR_42} .. {TARGET[42]}")
    if r42 not in ([0], [0, 1]):
        p.append(f"fresh replicates at 42 {r42}")
    if set(plan.gate) - set(SIZES):
        p.append(f"gate sizes {plan.gate}")
    order = [42 not in plan.gate, r42 == [0], 12 not in plan.gate, (n42 or 0) < TARGET[42]]
    if any(later and not earlier for earlier, later in zip(order, order[1:])):
        p.append(f"the plan's cuts are not in sizing.md's order: {plan.to_dict()}")
    return p


# --- the reading jobs (D1-D3) ---


def fresh_twin(size: int, index: int, replicate: int) -> bool:
    return replicate == TWIN_REPLICATE_12 if size == 12 else (index < TWIN_WORLDS_42 and replicate == 0)


def _order(j: Mapping[str, Any], i: int) -> tuple[int, bool, bool, int]:
    """Longest first: 42 before 12, twins first, the learned arm before the bar."""
    return (-int(j["size"]), not j["fc_twin"], j["arm"] == K5, i)


def with_ids(jobs: list[dict[str, Any]], out: Path, dataset: str) -> list[dict[str, Any]]:
    """Each job's episode id (a 64-bit hash of the dataset name and the job key: unique across datasets, equal on a
    re-run), work directory and dataset name; longest first."""
    from ..eval.events.record import episode_id

    jobs = [j for _, j in sorted(((_order(j, i), j) for i, j in enumerate(jobs)), key=lambda x: x[0])]
    for i, j in enumerate(jobs):
        j["es_episode_id"] = episode_id(dataset, json.dumps(list(key(j))))
        j["es_dataset"] = dataset
        j["es_work"] = str(out / "work" / f"e{i:06d}")
    return jobs


def key(r: Mapping[str, Any]) -> Key:
    return fr.key(r)


def fresh_jobs(doc: Mapping[str, Any], plan: Plan, horizons: Mapping[int, int], turn_models: str, start_models: str,
               *, arms: Sequence[str] = ARMS, rules: Sequence[str] = RULES, episodes: int | None = None
               ) -> list[dict[str, Any]]:
    """Every fresh reading job: per readable size the plan's first kept worlds, their reading episodes x the plan's
    replicates x arms x rules (`m6_indep_read.learned_jobs`, the same draw keys under both rules)."""
    status = read_sizes(doc)
    stage = str(doc["inputs"]["stage"])
    out = []
    for s in SIZES:
        if s not in plan.worlds or not readable(status.get(s, "")):
            continue
        for index, entry in enumerate(ir.kept_entries(doc, s)[:plan.worlds[s]]):
            eps = list(entry["episode_seeds"])[:episodes] if episodes is not None else list(entry["episode_seeds"])
            for j in ir.learned_jobs(entry, list(arms), horizons[s], turn_models, start_models, stage):
                rep = int(j["replicate"])
                if int(j["episode"]) not in eps or rep not in plan.replicates[s]:
                    continue
                for rule in rules:
                    out.append({**j, TTL_FIELD: TTL, RULE_FIELD: rule, PART_FIELD: FRESH,
                                "fc_twin": plan.events and fresh_twin(s, index, rep), "fc_record": plan.events})
    return out


def gate_jobs(registry: Any, world_ids: Sequence[str], plan: Plan, horizon: int, turn_models: str,
              start_models: str, *, arms: Sequence[str] = ARMS, rules: Sequence[str] = RULES,
              episodes: int | None = None) -> list[dict[str, Any]]:
    """Every gate job: the named development gate worlds (refused if one is sealed), the first `GATE_EPISODES`
    registry episode seeds (ruling 2; a dry run's `episodes` instead), replicate 0, arms x rules."""
    bad = sealed_problems(world_ids, registry)
    if bad:
        raise ValueError("refused: " + "; ".join(bad))
    twins = gate_twin_worlds(registry, world_ids)
    out = []
    for w in world_ids:
        e = gate_entry(registry.entry(w))
        e["episode_seeds"] = e["episode_seeds"][:GATE_EPISODES if episodes is None else episodes]
        for j in ir.learned_jobs(e, list(arms), horizon, turn_models, start_models, GATE_STAGE):
            if int(j["replicate"]) != GATE_REPLICATE:
                continue
            for rule in rules:
                out.append({**j, TTL_FIELD: TTL, RULE_FIELD: rule, PART_FIELD: GATE,
                            "fc_twin": plan.events and w in twins, "fc_record": plan.events})
    return out


# --- one job: the rule, the record, the twin ---


@contextlib.contextmanager
def _recording(envs: list[Any]) -> Iterator[None]:
    """The env builders of both paths (`m6_onpolicy.turn_env`, `m6_imitation._episode_env`) wrapped so the env plays as
    a recording system (`env.record_events`: `build_system(..., record_events=True)` at reset); no observer. Restored
    after; workers run one job at a time."""
    from . import m6_imitation as im
    from . import m6_onpolicy as op

    turn_env, episode_env = op.turn_env, im._episode_env

    def wrap(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def build(job: Any) -> Any:
            env = fn(job)
            env.record_events = True
            envs.append(env)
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
    return {k: v for k, v in row.items() if k not in TIMING_FIELDS and k != ir.STAGE_FIELD and not _own(k)}


def row_diff(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """The fields two rows differ in, the timing, stage and own fields aside (D4.3)."""
    x, y = comparable(a), comparable(b)
    return sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))


def comparable_sha(row: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(comparable(row), sort_keys=True).encode()).hexdigest()


def _base(job: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in job.items() if k not in JOB_EXTRA}


def screen_job(job: Mapping[str, Any]) -> dict[str, str]:
    """One bar screening episode under today's rule (no `_ruled`, no recording), its rule in force read at reset."""
    seen: list[str] = []
    with fr._rule_read(seen):
        row = tr._stamped(tr.play_ttl_job, _base(job))
    return {**row, RULE_FIELD: CUTOFF, RULE_IN_FORCE: fr.seen_text(seen)}


def copy_job(job: Mapping[str, Any]) -> dict[str, str]:
    """D4.6: `m6_fund_rule.play_rule_job`'s copy play under cutoff, its pinned play first as the reference."""
    row = fr.play_rule_job({**_base(job), RULE_FIELD: CUTOFF, "fd_reference": fr.TWIN, "fd_history": 8,
                            "fd_copy": True})
    return {**row, KIND_FIELD: COPY_KIND}


def play_confirm_job(job: Mapping[str, Any]) -> dict[str, str]:
    """One job. A screening or copy job goes to its own player. A reading job plays under its rule (`_ruled`): a twin
    job first unrecorded (its row is the neutrality reference), then recorded (`fc_record`), the episode's tables
    written to its work directory. Every row, failure rows too, carries `order_ttl`, `fd_rule`, its part and the rule
    its system ran under, read at reset."""
    from ..eval.contract import job_failure

    kind = job.get(KIND_FIELD)
    if kind == SCREEN_KIND:
        return screen_job(job)
    if kind == COPY_KIND:
        return copy_job(job)
    base, rule = _base(job), str(job[RULE_FIELD])
    stamp = {RULE_FIELD: rule, PART_FIELD: str(job[PART_FIELD]), "es_episode_id": str(job.get("es_episode_id", "")),
             "es_work": str(job.get("es_work", "")), "fc_record": str(bool(job["fc_record"])).lower()}
    twin: dict[str, str] | None = None
    twin_s, played = 0.0, 0.0
    twin_seen: list[str] = []
    seen: list[str] = []
    envs: list[Any] = []
    with fr._ruled(rule):
        if job["fc_twin"]:
            t0 = time.perf_counter()
            with fr._rule_read(twin_seen):
                twin = tr._stamped(tr.play_ttl_job, base)
            twin_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        with (_recording(envs) if job["fc_record"] else contextlib.nullcontext()), fr._rule_read(seen):
            row = tr._stamped(tr.play_ttl_job, base)
        played = time.perf_counter() - t0
    out = {**row, **stamp, RULE_IN_FORCE: fr.seen_text(seen), "es_seconds": repr(played)}
    if twin is not None:
        bad = ir.is_failure(twin)
        out.update({"es_plain_seconds": repr(twin_s), TWIN_RULE_IN_FORCE: fr.seen_text(twin_seen),
                    "fc_twin_ok": str(not bad).lower(), "fc_twin_sha256": "" if bad else comparable_sha(twin),
                    "fc_twin_diff": json.dumps(["(the unrecorded play failed)"] if bad
                                               else ["(the recorded play failed)"] if ir.is_failure(row)
                                               else row_diff(row, twin))})
        if ir.is_failure(row) and not bad and job["fc_record"]:  # the plain play ran, the recorded one failed
            out["fc_recording_failed"] = "true"
    if ir.is_failure(row) or not job["fc_record"]:
        return out
    try:
        from ..eval.events import record, store

        if len(envs) != 1:
            raise RuntimeError(f"{len(envs)} envs built, not 1")
        env = envs[0]
        tables = record.episode_tables(
            env.config, record.Played(env.episode_stats, env, played), arm=str(job["arm"]), world=str(job["world"]),
            world_seed=int(job["world_seed"]), seed=int(job["episode"]), horizon=int(job["horizon"]),
            producer_turns=bool(env.producer_turns), job_key=json.dumps(list(key({**row, **stamp}))),
            dataset=str(job["es_dataset"]))
        work = Path(str(job["es_work"]))
        for p in work.glob("*"):  # a replay after a crash: the writer appends (review round 1)
            p.unlink()
        writer = store.SegmentWriter(work)
        record.write_episode(writer, int(job["es_episode_id"]), tables)
        writer.close()
    except Exception as exc:  # noqa: BLE001 - the job's failure row (a recording failure); the run is then invalid
        fail = {**job_failure(base, exc).to_dict(), TTL_FIELD: str(job[TTL_FIELD]), **stamp,
                "fc_recording_failed": "true"}
        return {**fail, **{k: v for k, v in out.items() if k.startswith(("fc_twin", "es_plain"))
                           or k == TWIN_RULE_IN_FORCE}}
    out.update({"es_events": str(sum(len(c) for c in env.event_log)),
                "es_rows": json.dumps({t: len(r) for t, r in tables.items()}, sort_keys=True),
                "es_replayable": str(bool(tables["episodes"][0]["replayable"])).lower()})
    return out


# --- validity (D4), streamed one row at a time ---


def iter_rows(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open() as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def slim(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k not in SLIM_DROP}


class Reducer:
    """D4.1-D4.4 and D4.7 (rows) over the reading rows, one row at a time; keeps each row's slim copy."""

    def __init__(self, jobs: Sequence[Mapping[str, Any]], doc: Mapping[str, Any] | None,
                 lock: Mapping[str, Any] | None) -> None:
        self.jobs = {key(j): j for j in jobs}
        self.screen_eps = ({str(w["world"]): {str(e) for e in w.get("screen_episodes", [])}
                            for sd in doc["sizes"].values() for w in sd["worlds"]} if doc else {})
        self.stage = str(doc["inputs"]["stage"]) if doc else None
        self.lock = lock
        self.seen: set[Key] = set()
        self.dups: list[Key] = []
        self.foreign: list[Key] = []
        self.failures: list[str] = []
        self.recording_failures: list[str] = []
        self.horizon: list[Key] = []
        self.lacking: set[str] = set()
        self.staged: list[Key] = []
        self.on_screen: list[Key] = []
        self.early: list[Key] = []
        self.twins: dict[Key, list[str]] = {}
        self.rule_force: list[str] = []
        self.digests: dict[tuple[str, str], set[tuple[str, str]]] = {}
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
            text = f"{k}: {r.get('check')} ({r.get('error_type')}) {str(r.get('message', ''))[:160]}"
            (self.recording_failures if r.get("fc_recording_failed") == "true" else self.failures).append(text)
            return
        if str(r.get("horizon")) != str(job["horizon"]):
            self.horizon.append(k)
        need = (*tr.ROW_FIELDS, *(tr.LEARNED_ROW_FIELDS if r.get("arm") == V15 else ()))
        self.lacking.update(f for f in need if r.get(f) in (None, ""))
        want_stage = self.stage if job[PART_FIELD] == FRESH else GATE_STAGE
        if want_stage is not None and str(r.get(ir.STAGE_FIELD)) != str(want_stage):
            self.staged.append(k)
        if job[PART_FIELD] == FRESH and str(r.get("episode")) in self.screen_eps.get(str(r.get("world")), ()):
            self.on_screen.append(k)
        if self.lock is not None:
            stamp = r.get(ir.FINISHED_AT)
            if stamp in (None, "") or float(stamp) < float(self.lock["locked"]):
                self.early.append(k)
        self.rule_force += rule_force_problems(r, job)
        self.digests.setdefault((str(r["world"]), str(r["episode"])), set()).add(
            (str(r.get("demand_digest")), str(r.get("shock_digest"))))
        if job["fc_twin"]:
            d = list(json.loads(r.get("fc_twin_diff") or '["(no twin)"]'))
            if not d and r.get("fc_twin_sha256") != comparable_sha(r):
                d = ["(the twin's hash differs from the stored row)"]
            if d:
                self.twins[k] = d
        self.rows.append(slim(r))

    def problems(self) -> list[str]:
        p: list[str] = []
        for name, items in (("failed jobs", self.failures), ("jobs whose recording failed", self.recording_failures),
                            ("duplicate rows", self.dups), ("rows that are not jobs of this read", self.foreign),
                            ("rows of another horizon", self.horizon),
                            ("rows of another stage than their part's", self.staged),
                            ("fresh reading rows on a screening episode", self.on_screen),
                            ("reading rows stamped before the selection lock (or unstamped)", self.early)):
            if items:
                p.append(f"{len(items)} {name}, e.g. {list(items)[:2]}")
        missing = sorted(set(self.jobs) - self.seen)
        if missing:
            p.append(f"{len(missing)} jobs have no row, e.g. {missing[:2]}")
        if self.lacking:
            p.append(f"rows lack registered fields {sorted(self.lacking)[:5]}")
        if self.twins:
            k0 = sorted(self.twins)[0]
            p.append(f"{len(self.twins)} rows differ from their unrecorded twin (D4.3), e.g. {k0} in "
                     f"{self.twins[k0][:5]}")
        if self.rule_force:
            p.append(f"{len(self.rule_force)} plays ran under another fund rule than their job (D4.4), e.g. "
                     f"{self.rule_force[:2]}")
        bad = sorted(k for k, v in self.digests.items() if len(v) > 1)
        if bad:
            p.append(f"demand or shock digests differ across rules, arms or replicates on {len(bad)} world-episodes "
                     f"(D4.2), e.g. {bad[:3]}")
        return p


def rule_force_problems(r: Mapping[str, Any], job: Mapping[str, Any]) -> list[str]:
    want = fr.expected_in_force(str(job[RULE_FIELD]))
    p = []
    if r.get(RULE_IN_FORCE) != want:
        p.append(f"{key(r)}: ran under {r.get(RULE_IN_FORCE)!r}, its job {want!r}")
    if job["fc_twin"] and r.get(TWIN_RULE_IN_FORCE) != want:
        p.append(f"{key(r)}: its twin ran under {r.get(TWIN_RULE_IN_FORCE)!r}, the job {want!r}")
    return p


def reduce_rows(rows: Iterator[Mapping[str, Any]] | Sequence[Mapping[str, Any]], jobs: Sequence[Mapping[str, Any]],
                doc: Mapping[str, Any] | None, lock: Mapping[str, Any] | None) -> Reducer:
    red = Reducer(jobs, doc, lock)
    for r in rows:
        red.add(r)
    return red


# --- the dataset: manifest, episodes, the rule in force, the fund identities (D4.4, D4.5, D4.7) ---

# ruling 6 (as EXP-0143 counted them): under both rules stage-2 grants <= budget, total <= the fund, no order above its
# target (plus the record's own consistency: a budget row, stage2 + extra = granted, nothing negative); under cutoff
# no extra grant; under cutoff_spill extra grants only to orders stage 2 left below target
IDENTITY_BOTH = ("no_budget", "stage2_over_budget", "split_mismatch", "negative", "over_fund", "above_target")
IDENTITY_RULE = {SPILL: ("extra_not_below",), CUTOFF: ("extra_any",)}
TABLE_FIELDS = ("budget", "asked", "granted", "stage2", "extra", "unmet2", "unmet", "input_orders",
                "input_never_funded", "investment_orders", "investment_never_funded", "fund", "cycles_with_asks",
                "cycles_unmet2", "cycles_pool_short")
EPISODE_FIELDS = ("fund", "cycles_with_asks", "cycles_unmet2", "cycles_pool_short")  # fund_tables.sql's 'ALL' row only


def identity_misses(row: Mapping[str, Any]) -> list[str]:
    """D4.5 on one episode's counts (fund_identities.sql): the identities of both rules and of its own rule."""
    rule = str(row["rule"])
    if rule not in IDENTITY_RULE:
        return [f"rule {rule!r} is not a rule of this read"]
    return [f"{n} {row[n]}" for n in (*IDENTITY_BOTH, *IDENTITY_RULE[rule]) if int(row[n] or 0) != 0]


def dataset_checks(con: Any, dataset: str | Path, manifest: Mapping[str, Any],
                   recorded: Mapping[int, Mapping[str, Any]]) -> tuple[list[str], dict[str, Any]]:
    """D4.7 (files = the manifest; one episode per recorded job, none foreign), D4.4 (the episode's fund rule = its
    job's) and D4.5 (the identities, by query); returns (problems, {episode id: {role: fund table}}) for D6."""
    from ..eval.events import store

    bad = store.verify(con, dataset, manifest)
    if bad:
        return [f"manifest: {b}" for b in bad[:5]] + ["fund identities not checked: the dataset does not match its "
                                                       "manifest"], {}
    store.attach_views(con, dataset)
    p: list[str] = []
    eps = {int(e): (str(rule), str(ds)) for e, rule, ds in con.execute(
        "SELECT episode_id, coalesce(fund_rule, 'cutoff'), dataset FROM episodes").fetchall()}
    missing = sorted(set(recorded) - set(eps))
    foreign = sorted(set(eps) - set(recorded))
    if missing:
        p.append(f"{len(missing)} recorded jobs have no episode in the dataset, e.g. {missing[:2]}")
    if foreign:
        p.append(f"{len(foreign)} episodes of the dataset are no job of this read, e.g. {foreign[:2]}")
    wrong = [e for e, j in recorded.items() if e in eps and eps[e][0] != str(j[RULE_FIELD])]
    if wrong:
        p.append(f"{len(wrong)} episodes record another fund rule than their job (D4.4), e.g. {wrong[:2]}")
    cur = con.execute(IDENTITY_SQL.read_text())
    cols = [d[0] for d in cur.description]
    miss = []
    for vals in cur.fetchall():
        r = dict(zip(cols, vals))
        m = identity_misses(r)
        if m:
            miss.append(f"{recorded.get(int(r['episode_id']), {}).get('world', r['episode_id'])} "
                        f"({r['rule']}): {m[:3]}")
    if miss:
        p.append(f"{len(miss)} episodes miss a fund identity (D4.5), e.g. {miss[:2]}")
    cur = con.execute(TABLES_SQL.read_text())
    cols = [d[0] for d in cur.description]
    tables: dict[int, dict[str, dict[str, float | None]]] = {}
    for vals in cur.fetchall():
        r = dict(zip(cols, vals))
        tables.setdefault(int(r["episode_id"]), {})[str(r["role"])] = {
            f: (None if r[f] is None else float(r[f])) for f in TABLE_FIELDS}
    return p, tables


# --- the readings (D5) ---


def _f(x: Any) -> float:
    return float(x) if x not in (None, "") else 0.0


def _f_or_none(x: Any) -> float | None:
    return float(x) if x not in (None, "") else None


def cell_rows(rows: Sequence[Mapping[str, Any]], part: str, size: int, arm: str, rule: str
              ) -> list[Mapping[str, Any]]:
    return [r for r in rows if r.get(PART_FIELD) == part and int(r["size"]) == size and r.get("arm") == arm
            and r.get(RULE_FIELD) == rule]


def arm_reading(rows: Sequence[Mapping[str, Any]], part: str, size: int, arm: str) -> dict[str, Any]:
    """D5 (1)-(3) for one arm at one size: prize, guards and label of cutoff_spill against cutoff."""
    at = {rule: cell_rows(rows, part, size, arm, rule) for rule in RULES}
    if not at[CUTOFF] or not at[SPILL]:
        return {"status": NOT_PLAYED, "label": NOT_PLAYED}
    p = fr.paired_units(at[CUTOFF], at[SPILL])
    g = fr.guard_check(at[SPILL], at[CUTOFF], arm)
    lab = fr.spill_reading(p, g)
    return {"status": "read", "prize": {k: v for k, v in p.items() if k != "diffs"}, "guards": g,
            "label": lab["reading"], "failing": lab["failing"]}


def size_confirms(per_arm: Mapping[str, Mapping[str, Any]]) -> str:
    """One size: `confirms` (f40_v15 lever, the bar not harmful), `fails`, or `undefined`."""
    v, b = per_arm.get(V15, {}).get("label"), per_arm.get(K5, {}).get("label")
    if v in (None, UNDEFINED, NOT_PLAYED) or b in (None, UNDEFINED, NOT_PLAYED):
        return UNDEFINED
    return "confirms" if v == LEVER and b != HARMFUL else "fails"


def overall_reading(per_size: Mapping[int, Mapping[str, Mapping[str, Any]]], stopped: Sequence[int]) -> dict[str, Any]:
    """D5: the reading from f40_v15 at 12 and 42, the bar not harmful at a confirming size."""
    c = {s: (UNDEFINED if s in stopped else size_confirms(per_size.get(s, {}))) for s in SIZES}
    if UNDEFINED in c.values():
        r = UNDEFINED
    elif c[12] == c[42] == "confirms":
        r = CONFIRMED
    elif c[12] == "confirms":
        r = CONFIRMED_12
    elif c[42] == "confirms":
        r = CONFIRMED_42
    else:
        r = NOT_CONFIRMED
    why = {str(s): {"size": c[s], "f40_v15": per_size.get(s, {}).get(V15, {}).get("label"),
                    "k5_rf5": per_size.get(s, {}).get(K5, {}).get("label"),
                    "stopped_below_floor": s in stopped} for s in SIZES}
    return {"reading": r, "per_size": why, "leads_to": D7[r]}


def build_readings(rows: Sequence[Mapping[str, Any]], stopped: Sequence[int]) -> dict[str, Any]:
    per = {s: {a: arm_reading(rows, FRESH, s, a) for a in ARMS} for s in SIZES}
    return {"readings": {str(s): v for s, v in per.items()}, **overall_reading(per, stopped)}


# --- reported tables (D6; never deciding) ---


def sum_tables(tables: Mapping[int, Mapping[str, Mapping[str, float | None]]], eids: Sequence[int]
               ) -> dict[str, Any]:
    """The query's per-episode fund tables summed over episodes, by role, with the shares D6 names."""
    acc: dict[str, dict[str, float]] = {}
    n = 0
    for e in eids:
        t = tables.get(int(e))
        if t is None:
            continue
        n += 1
        for role, vals in t.items():
            a = acc.setdefault(role, {f: 0.0 for f in TABLE_FIELDS})
            for f in TABLE_FIELDS:
                a[f] += vals.get(f) or 0.0

    def div(x: float, y: float) -> float | None:
        return x / y if y else None

    out: dict[str, Any] = {"episodes": n, "by_role": {}}
    for role, a in sorted(acc.items()):
        if role != "ALL":  # the fund and the cycle counts are per episode, not per role
            a = {f: v for f, v in a.items() if f not in EPISODE_FIELDS}
        out["by_role"][role] = {**a, "unmet2_share": div(a["unmet2"], a["asked"]),
                                "unmet_share": div(a["unmet"], a["asked"]),
                                "input_never_funded_share": div(a["input_never_funded"], a["input_orders"])}
    al = acc.get("ALL")
    if al:
        out["spent_share"] = div(al["granted"], al["fund"])
        out["pool_short_share"] = div(al["cycles_pool_short"], al["cycles_with_asks"])
        out["unmet2_cycle_share"] = div(al["cycles_unmet2"], al["cycles_with_asks"])
        out["extra_share"] = div(al["extra"], al["granted"])
    return out


def loss_reasons(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    n = len(rows)
    return {reason: (sum(_f(r.get(f)) for r in rows) / n if n else None)
            for reason, f in tr.ORDER_LOSS_FIELDS.items()}


def axis_prizes(rows: Sequence[Mapping[str, Any]], part: str, size: int, arm: str, cells: Mapping[str, str]
                ) -> dict[str, Any]:
    c, s_ = cell_rows(rows, part, size, arm, CUTOFF), cell_rows(rows, part, size, arm, SPILL)
    if not c or not s_:
        return {}
    return fr.axis_cells(fr.paired_units(c, s_)["diffs"], cells)


def reported_tables(rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Mapping[str, Any]],
                    tables: Mapping[int, Mapping[str, Mapping[str, float | None]]] | None,
                    events_note: str | None) -> dict[str, Any]:
    """Every D6 table per part and size (nothing here enters a reading)."""
    from . import m6_supply_ttl as st

    out: dict[str, Any] = {}
    for part in (FRESH, GATE):
        for s in SIZES:
            rs = [r for r in rows if r.get(PART_FIELD) == part and int(r["size"]) == s]
            if not rs:
                continue
            t: dict[str, Any] = {"cells": {}, "per_world": {}, "by_regime": {}, "by_rho_tercile": {}, "edge": {}}
            worlds = sorted({str(r["world"]) for r in rs})
            regime = {w: str(meta[w]["regime"]) for w in worlds}
            terc = ir.rho_terciles({w: float(meta[w]["rho"]) for w in worlds})[0] if part == FRESH else {}
            for a in ARMS:
                for rule in RULES:
                    c = cell_rows(rs, part, s, a, rule)
                    if not c:
                        continue
                    cell = {"side_effects": st.side_effects(c), "lost_units": loss_reasons(c)}
                    if tables is None:
                        cell["fund"] = {"dropped": events_note}
                    else:
                        cell["fund"] = sum_tables(tables, [int(r["es_episode_id"]) for r in c])
                        if rule == CUTOFF and "pool_short_share" in cell["fund"]:  # today's rule has no pool
                            cell["fund"]["pool_short_share"] = None
                    t["cells"][f"{a}:{rule}"] = cell
                pr = arm_reading(rs, part, s, a)
                if part == GATE:
                    t.setdefault("prize", {})[a] = pr
                    t["by_regime"][a] = {g: arm_reading([r for r in rs if regime[str(r["world"])] == g], part, s, a)
                                         for g in sorted(set(regime.values()))}
                else:
                    t["by_regime"][a] = axis_prizes(rs, part, s, a, regime)
                    t["by_rho_tercile"][a] = axis_prizes(rs, part, s, a, terc)
                units = {rule: ir.world_means(cell_rows(rs, part, s, a, rule), worlds) for rule in RULES}
                diffs = fr.paired_units(cell_rows(rs, part, s, a, CUTOFF), cell_rows(rs, part, s, a, SPILL))["diffs"] \
                    if cell_rows(rs, part, s, a, CUTOFF) and cell_rows(rs, part, s, a, SPILL) else {}
                t["per_world"][a] = {w: {"regime": regime[w], "rho": meta[w].get("rho"), "rho_tercile": terc.get(w),
                                         "units": {rule: units[rule].get(w, {}).get(a) for rule in RULES},
                                         "prize": diffs.get(w)} for w in worlds}
            for rule in RULES:  # the edge f40_v15 - k5_rf5 under each rule, by EXP-0139's rule
                r = [x for x in rs if x.get(RULE_FIELD) == rule]
                if any(x["arm"] == V15 for x in r) and any(x["arm"] == K5 for x in r):
                    t["edge"][rule] = ir.arm_reading(ir.gap_stats(ir.paired_gaps(ir.world_means(r, worlds), V15, K5)),
                                                     fr.guard_flags([x for x in r if x["arm"] == V15], V15),
                                                     fr.guard_flags([x for x in r if x["arm"] == K5], K5))
            out[f"{part}:{s}"] = t
    return out


def store_report(rows: Sequence[Mapping[str, Any]], out: Path, manifest: Mapping[str, Any] | None
                 ) -> dict[str, Any]:
    """The store at scale (reported): recording overhead per size, part and arm from the twins, bytes and rows per
    episode and table from the manifest, the recorded events per episode."""
    over: dict[str, dict[str, float]] = {}
    for r in rows:
        if r.get("es_plain_seconds") not in (None, "") and r.get("es_seconds") not in (None, ""):
            o = over.setdefault(f"{r[PART_FIELD]}:{r['size']}:{r['arm']}",
                                {"plain_seconds": 0.0, "recorded_seconds": 0.0, "episodes": 0})
            o["plain_seconds"] += float(r["es_plain_seconds"])
            o["recorded_seconds"] += float(r["es_seconds"])
            o["episodes"] += 1
    for o in over.values():
        o["overhead"] = o["recorded_seconds"] / o["plain_seconds"] - 1.0 if o["plain_seconds"] else None
    doc: dict[str, Any] = {"overhead": over}
    rec = [r for r in rows if r.get("fc_record") == "true"]
    if manifest is not None and rec:
        n = len(rec)
        by: dict[str, dict[str, int]] = {}
        for f in manifest["files"]:
            t = by.setdefault(f["path"].split("/")[0], {"bytes": 0, "rows": 0})
            t["bytes"] += int(f["bytes"])
            t["rows"] += int(f["rows"])
        doc.update({"episodes": n, "bytes_per_episode": {t: v["bytes"] / n for t, v in sorted(by.items())},
                    "rows_per_episode": {t: v["rows"] / n for t, v in sorted(by.items())},
                    "bytes_total": sum(v["bytes"] for v in by.values()),
                    "events_per_episode": fmean(float(r.get("es_events") or 0) for r in rec)})
    return doc


def store_timing(out: Path) -> dict[str, float]:
    """Conversion and upload seconds per segment (reported; wall-clock, so outside the recompute's comparison)."""
    p = out / STATS_FILE
    if not p.exists():
        return {"convert_seconds": 0.0, "upload_seconds": 0.0}
    st = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    return {"convert_seconds": sum(s["convert_seconds"] for s in st), "upload_seconds": sum(s["upload_seconds"] for s in st)}


def world_meta(doc: Mapping[str, Any] | None, registry: Any, gate_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if doc is not None:
        for s, sd in doc["sizes"].items():
            ws = {w["world"]: w for w in sd["worlds"]}
            for i, w in enumerate(sd["kept"]):
                out[w] = {"size": int(s), "index": i, "regime": str(ws[w]["entry"]["regime"]),
                          "rho": float(ws[w]["rho"]), "part": FRESH}
    for w in gate_ids:
        e = registry.entry(w)
        out[w] = {"size": int(e.size), "regime": str(e.regime), "rho": None, "part": GATE}
    return out


def reading_doc(pins: Mapping[str, Any], problems: Sequence[str], rows: Sequence[Mapping[str, Any]],
                meta: Mapping[str, Mapping[str, Any]], tables: Mapping[int, Any] | None, stopped: Sequence[int],
                store_doc: Mapping[str, Any]) -> dict[str, Any]:
    plan = Plan.from_dict(pins["plan"])
    note = None if plan.events else "recording cut by the size step (sizing.md): checks D4.3 and D4.5 dropped"
    doc: dict[str, Any] = {
        "format": READING_FORMAT, "change": CHANGE, "dry_run": bool(pins.get("dry_run")),
        "note": "dry run: not a reading" if pins.get("dry_run") else None, "plan": plan.to_dict(),
        "events": plan.events, "checks": list(CHECKS),
        "checks_dropped": [] if plan.events else list(DROPPED_WITHOUT_EVENTS), "events_note": note,
        "deciding": {"arm": DECIDING_ARM, "rule": SPILL, "against": CUTOFF, "sizes": list(SIZES), "part": FRESH},
        "rule": READING_RULE, "reported_note": REPORTED, "cautions": list(D8), "rows": len(rows),
        "stopped_below_floor": sorted(stopped), "invalid": list(problems), "dataset": pins.get("dataset"),
        "manifest_sha256": store_doc.get("manifest_sha256")}
    if problems:
        return {**doc, "status": INVALID, "reading": INVALID}
    return {**doc, "status": "valid", **build_readings(rows, stopped),
            "reported": reported_tables(rows, meta, tables, note), "store": {k: v for k, v in store_doc.items()
                                                                              if k != "manifest_sha256"}}


# --- RESULT.md skeleton ---

RESULT_MARKER = ("<!-- m6_fund_confirm skeleton: the driver rewrites this file while this line is here; delete the "
                 "line once you edit it -->")
_fmt = ir._fmt


def result_skeleton(reading: Mapping[str, Any]) -> str:
    L = [RESULT_MARKER, "# EXP-NNNN: does the spill rule's gain carry to fresh worlds? (add-fund-rule-confirmation)", ""]
    if reading.get("dry_run"):
        L += ["**Dry run: not a reading.**", ""]
    L += ["## Question", "", "On fresh worlds at 12 and 42 producers, does cutoff_spill (the tokens stage 2 left "
          "ungranted fill the asks still unmet) deliver clearly more consumer units than today's rule for the deployed "
          "learned stack, without harming the bar? (design.md D5)", "", "## Cautions (design.md D8)", "",
          *[f"- {c}" for c in D8], "", "## Result (plain English)", "", "TODO (task 2.1).", ""]
    if reading.get("events_note"):
        L += [f"**{reading['events_note']}**", ""]
    if reading.get("status") == INVALID:
        return "\n".join(L + ["## Reading", "", "**invalid**: no reading.", "",
                              *[f"- {p}" for p in reading["invalid"]], ""])
    L += ["## Reading (deciding: fresh worlds, f40_v15)", "", f"**{reading['reading']}**", "", reading["rule"], "",
          "| size | arm | prize (mean, floor, relative) | guards worse | label |", "|---:|---|---|---|---|"]
    for s in SIZES:
        for a in ARMS:
            x = reading["readings"][str(s)][a]
            if x.get("status") != "read":
                L.append(f"| {s} | {a} | {x.get('status')} | – | – |")
                continue
            p = x["prize"]
            L.append(f"| {s} | {a} | {p['reading']} ({_fmt(p.get('mean'), 1)}, {_fmt(p.get('floor'), 1)}, "
                     f"{_fmt(p.get('relative'), 3)}) | {', '.join(x['guards']['worse']) or 'none'} | {x['label']}"
                     + (f" ({'; '.join(x['failing'])})" if x.get("failing") else "") + " |")
    L += ["", "## What it leads to (design.md D7; a proposal, nothing adopted)", "", reading["leads_to"], "",
          "## Fund, side effects and the gate's development worlds (reported)", "",
          "| part:size | arm:rule | units / episode | deaths | run-down | starvation | held / cycle | inv. rejection | "
          "fund spent | unmet after rule | pool short |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for ps, t in reading["reported"].items():
        for c, v in t["cells"].items():
            se_, fu = v["side_effects"], v["fund"]
            al = (fu.get("by_role") or {}).get("ALL", {}) if isinstance(fu, Mapping) else {}
            L.append(f"| {ps} | {c} | {_fmt(se_.get('units_per_episode'), 1)} | {_fmt(se_.get('deaths'), 3)} | "
                     f"{_fmt(se_.get('rundown'), 3)} | {_fmt(se_.get('starvation'), 3)} | "
                     f"{_fmt(se_.get('holding_units_per_cycle'), 1)} | {_fmt(se_.get('investment_rejection_rate'), 3)} | "
                     f"{_fmt(fu.get('spent_share'), 3)} | {_fmt(al.get('unmet_share'), 3)} | "
                     f"{_fmt(fu.get('pool_short_share'), 3)} |")
    L += ["", "## The store at scale (reported)", "", "TODO (task 2.1): overhead, bytes per episode, where the dataset "
          "is.", "", "## Conclusions", "", "TODO (task 2.1).", ""]
    return "\n".join(L)


def _write_result(out: Path, doc: Mapping[str, Any]) -> None:
    path = out / "RESULT.md"
    if not path.exists() or RESULT_MARKER in path.read_text().splitlines()[:1]:
        ir._write_atomic(path, result_skeleton(doc))


# --- refusals ---


def prereg_problems() -> list[str]:
    """A real timing, size or run needs the pinned v34 (task 1.2), equal to the code's document."""
    if not PREREG_V34_SHA256:
        return ["no pinned m6_prereg_v34.json (task 1.2: freeze and pin it)"]
    if sr._sha(PREREG_V34_PATH) != PREREG_V34_SHA256:
        return ["m6_prereg_v34.json does not match its pinned SHA-256"]
    doc = json.loads(PREREG_V34_PATH.read_text())
    if doc.get("format") != PREREG_FORMAT:
        return [f"m6_prereg_v34.json is not a {PREREG_FORMAT} document"]
    diff = ir.prereg_diff(doc, json.loads(json.dumps(registered_prereg_v34())))
    return [f"the v34 pre-registration differs from the code in {diff}"] if diff else []


def v29_problems() -> list[str]:
    """v29 (the TTL read's screen, selection and job path, used here by import) on its pin and equal to the code. This
    read's seeds sit in the post-v29 tier, which v29 neither fingerprints nor rebuilds (ruling 1)."""
    return [f"v29: {x}" for x in tr.prereg_problems()]


def engine_problems() -> list[str]:
    try:
        import duckdb
    except ImportError:
        return ["duckdb is not installed (the events extra)"]
    from ..eval.events.store import ENGINE_VERSION

    return [] if duckdb.__version__ == ENGINE_VERSION else [
        f"duckdb {duckdb.__version__} is installed, the store is pinned to {ENGINE_VERSION}"]


def real_problems(turn_models: str, start_models: str, source_commit: str, filters: Mapping[str, Any]) -> list[str]:
    """Every real-mode refusal: v34, v33 and v29, the checkpoints, the source commit, a host that is not x86, the
    engine version, this read's seeds reserved for training, a filter."""
    p = (prereg_problems() + [f"v33: {x}" for x in fr.prereg_problems()] + v29_problems()
         + tr.checkpoint_problems(turn_models, start_models) + ir.commit_problems(source_commit) + fr.arch_problems()
         + engine_problems() + training_reservation_problems())
    set_ = sorted(k for k, v in filters.items() if v is not None)
    return p + ([f"a filter is set ({set_})"] if set_ else [])


def _filters(**kw: Any) -> dict[str, Any]:
    return {k: (None if v is None else (sorted(v.items()) if isinstance(v, Mapping) else
                                       sorted(v) if isinstance(v, (list, tuple, set)) else v)) for k, v in kw.items()}


# --- --mode run ---


def job_fingerprint() -> str:
    """Job construction, the rule switch, the recording seam and the twin (with the TTL read's job fingerprint)."""
    return ir._sources([fresh_jobs, gate_jobs, fresh_twin, gate_twin_worlds, with_ids, _recording, play_confirm_job,
                        screen_job, copy_job, comparable, row_diff, comparable_sha, fr._ruled, fr._rule_read,
                        fr.play_rule_job]) + ":" + tr.job_fingerprint()


def resolve_upload(upload: str | None, dry_run: bool) -> str | None:
    """`--upload`: a name = the bucket's dataset, an absolute path = a local stand-in; omitted on a real run = the
    bucket when the credentials file exists (dataset name), else none (the watchdog pulls the dataset)."""
    if upload is not None:
        return upload
    if dry_run:
        return None
    from ..eval.events.store import ENV_FILE

    return "bucket" if ENV_FILE.exists() else None


def run(out_dir: str | Path, *, turn_models: str, start_models: str, workers: int = 1, source_commit: str = "",
        dry_run: bool = False, sizes_path: str | Path | None = None, dataset: str | None = None,
        upload: str | None = None, pools: Mapping[int, int] | None = None, targets: Mapping[int, int] | None = None,
        floors: Mapping[int, int] | None = None, horizon: int | None = None, episodes: int | None = None,
        arms: Sequence[str] | None = None, rules: Sequence[str] | None = None, gate: Mapping[int, int] | None = None,
        gate_ids: Sequence[str] | None = None, events: bool | None = None, reserved: ir.Reserved | None = None,
        job_fn: JobFn = play_confirm_job, segment_rows: int = 0, log: Callable[[str], None] = print) -> int:
    """The read end to end, resumable on the same `out_dir`: the bar screen in waves, the selection and its lock, the
    reading jobs (fresh, gate) recorded in segments, the dataset and its manifest, validity (D4), readings (D5),
    reported tables (D6). Exit 0 valid, 2 invalid, 3 (sizes.json says no run). Dry-run filters: `pools` (its keys =
    the fresh sizes played), `targets`, `floors`, `horizon` (fresh and gate), `episodes` (per world, both parts),
    `arms`, `rules`, `gate` (first n development gate worlds per size, `{}` = none), `gate_ids`, `events`."""
    filters = _filters(pools=pools, targets=targets, floors=floors, horizon=horizon, episodes=episodes, arms=arms,
                       rules=rules, gate=gate, gate_ids=gate_ids, events=events)
    sizes_doc = json.loads(Path(sizes_path).read_text()) if sizes_path else None
    if not dry_run:
        p = real_problems(turn_models, start_models, source_commit, filters)
        if not dataset:
            p.append("a real run needs --dataset (its name keys the episode ids; the EXP directory's name)")
        p += (["a real run needs --sizes (sizes.json from --mode size)"] if sizes_doc is None
              else sizes_problems(sizes_doc))
        ir.refuse(p)
    if sizes_doc is not None and not sizes_doc.get("run"):
        log(f"[fund_confirm] sizes.json says the read must not run: {sizes_doc.get('reason')}")
        return SIZE_EXIT
    out = Path(out_dir)
    plan = Plan.from_dict(sizes_doc["plan"]) if sizes_doc is not None else Plan()
    if events is not None:
        plan.events = bool(events)
    registry = registry_v2()
    pools_ = POOL if pools is None else dict(pools)
    sizes = tuple(sorted(pools_))
    targets_ = TARGET if targets is None else dict(targets)
    floors_ = FLOOR if floors is None else dict(floors)
    horizons = {s: (horizon if horizon is not None else HORIZONS[s]) for s in SIZES}
    gate_h = GATE_HORIZON if horizon is None else int(horizon)
    if gate_ids is not None:
        gids = list(gate_ids)
    else:
        n_gate = {s: (len(gate_world_ids(registry, s)) if s in plan.gate else 0) for s in SIZES} if gate is None \
            else {int(s): int(n) for s, n in gate.items()}
        gids = [w for s in SIZES for w in gate_world_ids(registry, s)[:n_gate.get(s, 0)]]
    bad = sealed_problems(gids, registry)
    if bad:
        raise ValueError("a gate job names a world this read never plays: " + "; ".join(bad))
    plan = Plan(plan.events, plan.gate, {s: (min(plan.worlds.get(s, 0), targets_[s])) for s in sizes},
                {s: plan.replicates.get(s, list(REPLICATES)) for s in sizes})
    n_eps = EPISODES_PER_WORLD if episodes is None else int(episodes)
    reserved = reserved_seeds() if reserved is None else reserved
    dataset = dataset or out.name
    up = resolve_upload(upload, dry_run)
    pins = json.loads(json.dumps({
        "format": RUN_FORMAT, "dry_run": dry_run, "source_commit": source_commit, "prereg": PREREG_V34_SHA256,
        "job_fingerprint": job_fingerprint() if job_fn is play_confirm_job else f"injected:{job_fn.__name__}",
        "reserved_sha256": ir.reserved_digest(reserved), "plan": plan.to_dict(), "gate_worlds": gids,
        "host_arch": sr.host_arch(), "sizes_sha256": sr._sha(Path(sizes_path)) if sizes_path else None,
        "turn_models": str(turn_models), "start_models": str(start_models), "filters": filters, "dataset": dataset,
        "upload": up, "registry_v2_sha256": sr._sha(Path(registry_path()))}))
    run_path = out / RUN_FILE
    if run_path.exists():
        bad = ir.resume_problems(json.loads(run_path.read_text()), pins)
        if bad:
            raise ValueError("; ".join(bad))
        log(f"[fund_confirm] resume in {out}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        ir._write_atomic(run_path, json.dumps({**pins, "started": time.time()}, indent=1, sort_keys=True) + "\n")
    screen_rows = ir.load_segments(out, SCREEN_SEGMENT)
    read_rows = ir.load_segments(out, EVENT_SEGMENT)
    lock_path = out / LOCK_FILE
    if read_rows and not lock_path.exists():
        return _finish(out, ["reading rows exist without a selection lock"], [], None, registry, gids, None, [], log)
    con, upload_root = None, None
    if plan.events:
        from ..eval.events import store

        con = store.connect()
        if up == "bucket":
            upload_root = f"{store.create_secret(con, store.read_env())}/{dataset}"
        elif up is not None:
            upload_root = up if up.startswith("/") else f"{store.create_secret(con, store.read_env())}/{up}"
    if con is not None:
        orphan = orphan_rows(out)
        if orphan:
            from . import m6_event_slice as es

            gone = [r["es_work"] for r in orphan if not Path(r["es_work"]).is_dir()]
            if gone:
                raise ValueError(f"resume: the last row segment's dataset segment never closed and {len(gone)} of its "
                                 f"work directories are gone (e.g. {gone[0]}); resume without the bucket (notes/1.2.md)")
            log(f"[fund_confirm] resume: closing the last row segment's dataset segment ({len(orphan)} episodes)")
            es.close_segment(out, orphan, con, upload_root, log)
    with ir.WorkerPool(job_fn, workers, out / LIVE_FILE) as pool:
        screen_dir = out / "resume_screen" if lock_path.exists() else out  # never over the locked selection
        pd = build_pools(dry_run=dry_run, pools=pools_, reserved=reserved, episodes=n_eps)
        sels, have = ir.screen(pd, screen_player(pool), rows=screen_rows, horizons=horizons, targets=targets_,
                               floors=floors_, wave_min=max(0, workers),
                               on_wave=lambda new: ir.save_segment(out, SCREEN_SEGMENT, new),
                               stage=screen_stage_name(dry_run))
        inputs = selection_inputs(dry_run=dry_run, pools=pools_, horizons={s: horizons[s] for s in sizes},
                                  targets=targets_, floors=floors_, reserved=reserved, episodes=n_eps)
        doc = selection_doc(sels, pd, have, inputs)
        sel_sha = ir.write_selection(screen_dir, doc)
        log(f"[fund_confirm] selection {sel_sha[:12]} exit {doc['exit_status']} "
            f"kept {[len(doc['sizes'][str(s)]['kept']) for s in sizes]}")
        sp = screen_problems(have, dry_run)
        if lock_path.exists():
            lock = json.loads(lock_path.read_text())
            if lock.get("selection_sha256") != sel_sha:
                return _finish(out, [f"the resumed screen gives selection {sel_sha}, the lock holds "
                                     f"{lock.get('selection_sha256')}"], [], doc, registry, gids, None, [], log)
        if doc["exit_status"] == INVALID_EXIT or sp:
            return _finish(out, ["the bar screen is invalid", *sp], [], doc, registry, gids, None, [], log)
        stopped = [s for s, st in read_sizes(doc).items() if not readable(st)]
        entries = [e for s in sizes if s not in stopped for e in ir.kept_entries(doc, s)[:plan.worlds[s]]]
        coll = ir.collision_problems(entries, reserved)
        if coll:
            raise ValueError("a read world collides with a reserved seed: " + "; ".join(coll[:5]))
        if not lock_path.exists():  # recorded before any reading job is built
            ir._write_atomic(lock_path, json.dumps({"selection_sha256": sel_sha, "content_hash": doc["content_hash"],
                                                    "locked": time.time()}, indent=1) + "\n")
        lock = json.loads(lock_path.read_text())
        doc = load_selection(out / SELECTION_FILE, lock["selection_sha256"])
        jobs = with_ids(fresh_jobs(doc, plan, horizons, turn_models, start_models, arms=arms or ARMS,
                                   rules=rules or RULES, episodes=episodes)
                        + gate_jobs(registry, gids, plan, gate_h, turn_models, start_models, arms=arms or ARMS,
                                    rules=rules or RULES, episodes=episodes), out, dataset)
        keys = [key(r) for r in read_rows]
        if len(set(keys)) != len(keys) or set(keys) - {key(j) for j in jobs}:
            raise ValueError("resume: saved rows are doubled or not jobs of this read")
        done = set(keys)
        left = [j for j in jobs if key(j) not in done]
        log(f"[fund_confirm] reading jobs: {len(jobs)} ({sum(bool(j['fc_twin']) for j in jobs)} with a twin, "
            f"recording {'on' if plan.events else 'cut'}; {len(done)} saved, {len(left)} to play); stopped below a "
            f"floor: {stopped}")

        def on_rows(rs: list[dict[str, str]]) -> None:
            # the rows first, then their dataset segment (numbered by the row segments saved, so row segment k closes
            # dataset segment k + 1): a crash in between leaves an orphan the resume re-closes from the same work
            # directories, equal bytes, so a bucket upload finds equal objects (review round 1)
            ir.save_segment(out, EVENT_SEGMENT, rs)
            good = [r for r in rs if not ir.is_failure(r) and r.get("fc_record") == "true"]
            if good and con is not None:
                from . import m6_event_slice as es

                es.close_segment(out, good, con, upload_root, log)

        read_rows += pool.stream(left, on_rows, segment_rows or max(8, 4 * max(1, workers)), stamp=True)
    ir._write_atomic(out / SCREEN_ROWS_FILE, ir._jsonl(sorted(have, key=ir.job_key)))
    ir._write_atomic(out / ROWS_FILE, ir._jsonl(sorted(read_rows, key=key)))
    del read_rows
    if con is not None and any(j["fc_record"] for j in jobs):
        from . import m6_event_slice as es

        es.finish_dataset(out, con, source_commit, upload_root, dataset)
    return _finish(out, [], jobs, doc, registry, gids, lock, stopped, log, dataset_dir=out / DATASET_DIR)


def orphan_rows(out: Path) -> list[dict[str, str]]:
    """The last row segment's recorded rows when their dataset segment (number = the row segments saved) never closed:
    a crash between `save_segment` and the end of `close_segment`."""
    paths = sorted((out / ir.SEGMENTS).glob(f"{EVENT_SEGMENT}_*.jsonl"))
    if not paths:
        return []
    rows = [json.loads(x) for x in paths[-1].read_text().splitlines() if x.strip()]
    good = [r for r in rows if not ir.is_failure(r) and r.get("fc_record") == "true"]
    st = out / STATS_FILE
    closed = {json.loads(x)["segment"] for x in st.read_text().splitlines() if x.strip()} if st.exists() else set()
    return [] if not good or len(paths) in closed else good


def registry_path() -> Path:
    from ..eval.registry import REGISTRY_V2

    return Path(REGISTRY_V2)


def evaluate(out: Path, jobs: Sequence[Mapping[str, Any]], doc: Mapping[str, Any] | None, registry: Any,
             gids: Sequence[str], lock: Mapping[str, Any] | None, stopped: Sequence[int],
             dataset_dir: Path | str | None) -> tuple[list[str], Reducer, dict[int, Any] | None, dict[str, Any]]:
    """Validity and the dataset's tables from `episode_rows.jsonl` (streamed) and the dataset."""
    pins = json.loads((out / RUN_FILE).read_text())
    plan = Plan.from_dict(pins["plan"])
    red = reduce_rows(iter_rows(out / ROWS_FILE), jobs, doc, lock)
    problems = red.problems()
    if (out / SCREEN_ROWS_FILE).exists():
        problems += screen_problems(list(iter_rows(out / SCREEN_ROWS_FILE)), bool(pins["dry_run"]))
    tables: dict[int, Any] | None = None
    store_doc: dict[str, Any] = {}
    recorded = {int(j["es_episode_id"]): j for j in jobs if j["fc_record"]}
    if plan.events and recorded:
        from ..eval.events import store

        if not (out / MANIFEST_FILE).exists():
            problems.append("no manifest.json: the dataset was not finished")
        else:
            manifest = json.loads((out / MANIFEST_FILE).read_text())
            con = store.connect()
            t0 = time.perf_counter()
            try:
                dp, tables = dataset_checks(con, dataset_dir or out / DATASET_DIR, manifest, recorded)
            except Exception as exc:  # noqa: BLE001 - an unreadable dataset is a problem of the run, not a crash
                dp, tables = [f"dataset checks failed: {type(exc).__name__}: {str(exc)[:200]}"], None
            problems += dp
            store_doc = {**store_report(red.rows, out, manifest), "manifest_sha256": store.manifest_sha256(manifest),
                         "_query_seconds": time.perf_counter() - t0}
    else:
        store_doc = store_report(red.rows, out, None)
    return problems, red, tables, store_doc


def _finish(out: Path, early: Sequence[str], jobs: Sequence[Mapping[str, Any]], doc: Mapping[str, Any] | None,
            registry: Any, gids: Sequence[str], lock: Mapping[str, Any] | None, stopped: Sequence[int],
            log: Callable[[str], None], dataset_dir: Path | str | None = None) -> int:
    pins = json.loads((out / RUN_FILE).read_text())
    if early:
        problems, rows, tables, store_doc = list(early), [], None, {}
    else:
        problems, red, tables, store_doc = evaluate(out, jobs, doc, registry, gids, lock, stopped, dataset_dir)
        rows = red.rows
    timing = {**store_timing(out), "query_seconds": store_doc.pop("_query_seconds", None)}
    rd = ir._canon_json(reading_doc(pins, problems, rows, world_meta(doc, registry, gids), tables, stopped,
                                    store_doc))
    ir._write_atomic(out / READING_FILE, json.dumps(rd, indent=1, sort_keys=True) + "\n")
    ir._write_atomic(out / "store_timing.json", json.dumps(timing, indent=1, sort_keys=True) + "\n")
    _write_result(out, rd)
    if problems:
        log(f"[fund_confirm] invalid: {list(problems)[:3]}")
        return INVALID_EXIT
    log(f"[fund_confirm] valid: {len(rows)} rows, reading {rd['reading']} "
        f"{json.dumps({s: {a: v[a].get('label') for a in ARMS} for s, v in rd['readings'].items()})}")
    return 0


# --- --mode recompute (streaming) ---


def recompute(out_dir: str | Path, *, dataset_dir: str | Path | None = None, log: Callable[[str], None] = print) -> int:
    """Rebuild `reading.json` from `episode_rows.jsonl` (streamed), the screening rows, the locked selection and the
    dataset (verified against the manifest, the identity and table queries re-run); MATCH 0, MISMATCH or invalid 2."""
    out = Path(out_dir)
    recorded = json.loads((out / READING_FILE).read_text())
    pins = json.loads((out / RUN_FILE).read_text())
    registry = registry_v2()
    gids = list(pins["gate_worlds"])
    problems: list[str] = []
    doc, lock = None, None
    jobs: list[dict[str, Any]] = []
    stopped: list[int] = []
    try:
        lock = json.loads((out / LOCK_FILE).read_text())
        doc = load_selection(out / SELECTION_FILE, lock["selection_sha256"])
        f = dict(pins.get("filters") or {})
        plan = Plan.from_dict(pins["plan"])
        h = f.get("horizon")
        horizons = {s: (int(h) if h is not None else HORIZONS[s]) for s in SIZES}
        stopped = [s for s, st in read_sizes(doc).items() if not readable(st)]
        jobs = with_ids(fresh_jobs(doc, plan, horizons, pins["turn_models"], pins["start_models"],
                                   arms=f.get("arms") or ARMS, rules=f.get("rules") or RULES,
                                   episodes=f.get("episodes"))
                        + gate_jobs(registry, gids, plan, GATE_HORIZON if h is None else int(h), pins["turn_models"],
                                    pins["start_models"], arms=f.get("arms") or ARMS, rules=f.get("rules") or RULES,
                                    episodes=f.get("episodes")), out, str(pins["dataset"]))
        problems, red, tables, store_doc = evaluate(out, jobs, doc, registry, gids, lock, stopped,
                                                    dataset_dir or out / DATASET_DIR)
        store_doc.pop("_query_seconds", None)
        rows = red.rows
    except (ValueError, OSError, KeyError) as exc:
        problems, rows, tables, store_doc = [f"recompute: {exc}"], [], None, {}
    rebuilt = ir._canon_json(reading_doc(pins, problems, rows, world_meta(doc, registry, gids), tables, stopped,
                                         store_doc))
    if recorded.get("status") == INVALID or rebuilt.get("status") == INVALID:
        log(f"[fund_confirm] recompute: invalid (recorded {recorded.get('invalid')}, rebuilt {rebuilt.get('invalid')})")
        return INVALID_EXIT
    diff = sorted(k for k in set(rebuilt) | set(recorded) if rebuilt.get(k) != recorded.get(k))
    if diff:
        log(f"[fund_confirm] recompute: MISMATCH in {diff}")
        return INVALID_EXIT
    log(f"[fund_confirm] recompute: MATCH (reading {rebuilt['reading']})")
    return 0


# --- --mode timing (sizing.md step 1) ---


def timing_draw(size: int, *, reserved: ir.Reserved, pool_seeds: set[int], dry_run: bool = False) -> ir.Draw:
    ds = ir.draws(size, pool=TIMING_POOL, reserved=reserved, seen=set(pool_seeds), dry_run=dry_run,
                  atlas=TIMING_ATLAS, stage=timing_stage(dry_run), episodes=TIMING_EPISODES, screen_stage=None)
    for d in ds:
        if d.screened is None:
            return d
    raise ValueError(f"no playable timing draw at {size} in {TIMING_POOL}")


def timing_jobs(tdraws: Mapping[int, ir.Draw], registry: Any, horizons: Mapping[int, int], gate_h: int,
                turn_models: str, start_models: str, stage: str) -> list[dict[str, Any]]:
    """Per size: on the timing world's episode each arm x rule recorded with its twin (part fresh), the first
    development gate world's first episode likewise (part gate), and per arm the copy play of D4.6 (cutoff)."""
    plan = Plan()
    out: list[dict[str, Any]] = []
    for s in sorted(tdraws, reverse=True):
        ent = ir.entry_dict(tdraws[s])
        for j in ir.learned_jobs(ent, list(ARMS), horizons[s], turn_models, start_models, stage):
            if int(j["replicate"]) != 0:
                continue
            out += [{**j, TTL_FIELD: TTL, RULE_FIELD: rule, PART_FIELD: FRESH, "fc_twin": True, "fc_record": True}
                    for rule in RULES]
            out.append({**j, TTL_FIELD: TTL, RULE_FIELD: CUTOFF, PART_FIELD: FRESH, KIND_FIELD: COPY_KIND,
                        "fc_twin": False, "fc_record": False})
        gw = gate_world_ids(registry, s)[:1]
        out += [{**j, "fc_twin": True} for j in gate_jobs(registry, gw, plan, gate_h, turn_models, start_models,
                                                           episodes=1)]
    return out


def run_timing(out_dir: str | Path, *, turn_models: str, start_models: str, workers: int = 1,
               source_commit: str = "", dry_run: bool = False, horizon: int | None = None,
               sizes: Sequence[int] | None = None, reserved: ir.Reserved | None = None, job_fn: JobFn = play_confirm_job,
               log: Callable[[str], None] = print) -> int:
    """`timing.json`: per size, part, arm and rule the recorded and plain seconds, the copy check (D4.6), the timing
    dataset's bytes per episode and table, the pool's load-filter counts, and `recording` (ok, problems): a twin
    difference, a recording failure, a fund identity miss or a dataset problem (the size step then cuts `events`).
    Exit 2 on a plain play that failed, a copy difference, a rule in force or a digest difference, a missing cell."""
    filters = _filters(horizon=horizon, sizes=sizes)
    reserved = reserved_seeds() if reserved is None else reserved
    if not dry_run:
        ir.refuse(real_problems(turn_models, start_models, source_commit, filters))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    registry = registry_v2()
    sz = tuple(sorted(sizes)) if sizes else SIZES
    horizons = {s: (horizon if horizon is not None else HORIZONS[s]) for s in SIZES}
    gate_h = GATE_HORIZON if horizon is None else int(horizon)
    pd = build_pools(dry_run=dry_run, pools={s: POOL[s] for s in sz}, reserved=reserved)
    tdraws = {s: timing_draw(s, reserved=reserved, pool_seeds=ir.pool_seeds(pd), dry_run=dry_run) for s in sz}
    base = out / TIMING_EVENTS
    jobs = with_ids(timing_jobs(tdraws, registry, horizons, gate_h, turn_models, start_models, timing_stage(dry_run)),
                    base, f"{out.name}-timing")
    t0 = time.perf_counter()
    with ir.WorkerPool(job_fn, workers) as wp:
        rows = wp(jobs)
    wall = time.perf_counter() - t0
    size_of = {**{d.world: s for s, d in tdraws.items()}, **{w: s for s in sz for w in gate_world_ids(registry, s)}}
    problems, rec_problems = [], []
    copies = [r for r in rows if r.get(KIND_FIELD) == COPY_KIND]
    plays = [r for r in rows if r.get(KIND_FIELD) != COPY_KIND]
    copy_rec = []
    for r in copies:
        d = ["(failed)"] if ir.is_failure(r) else list(json.loads(r.get("fd_copy_diff") or '["(no pinned play)"]'))
        copy_rec.append({"key": list(key(r)), "diff": d})
        if d:
            problems.append(f"copy check (D4.6): {key(r)} differs in {d[:5]}")
        if not ir.is_failure(r) and r.get(RULE_IN_FORCE) != UNSET:
            problems.append(f"copy check: {key(r)} ran under {r.get(RULE_IN_FORCE)!r}")
    seconds: dict[str, Any] = {}
    by_key = {key(j): j for j in jobs if j.get(KIND_FIELD) != COPY_KIND}

    def cell(r: Mapping[str, Any], recorded: float | None) -> None:
        seconds.setdefault(str(size_of[str(r["world"])]), {}).setdefault(r[PART_FIELD], {}).setdefault(
            str(r["arm"]), {})[str(r[RULE_FIELD])] = {"recorded": recorded,
                                                       "plain": _f_or_none(r.get("es_plain_seconds"))}

    for r in plays:
        if r.get("fc_twin_ok") == "false" or (ir.is_failure(r) and r.get("fc_recording_failed") != "true"):
            problems.append(f"plain play failed: {key(r)} {r.get('message', '')[:160]}")
            continue
        if ir.is_failure(r):  # the plain play ran: its seconds stay, the size step cuts `events` (review round 1)
            rec_problems.append(f"recording failed: {key(r)} {r.get('message', '')[:160]}")
            want = fr.expected_in_force(str(by_key[key(r)][RULE_FIELD]))
            if r.get(TWIN_RULE_IN_FORCE) != want:
                problems.append(f"{key(r)}: its twin ran under {r.get(TWIN_RULE_IN_FORCE)!r}, the job {want!r}")
            cell(r, None)
            continue
        job = by_key[key(r)]
        problems += rule_force_problems(r, job)
        d = json.loads(r.get("fc_twin_diff") or '["(no twin)"]')
        if d:
            rec_problems.append(f"twin difference: {key(r)} in {d[:5]}")
        cell(r, _f(r.get("es_seconds")))
    problems += tr.digest_problems([r for r in plays if not ir.is_failure(r)])
    missing = [f"{s}/{p}/{a}/{rule}" for s in sz for p in (FRESH, GATE) for a in ARMS for rule in RULES
               if (seconds.get(str(s), {}).get(p, {}).get(a, {}).get(rule) or {}).get("plain") is None]
    if missing:  # recording is never the cause here: a recording failure keeps its plain seconds
        problems.append(f"no timing for {missing}")
    bytes_doc: dict[str, Any] = {}
    good = [r for r in plays if not ir.is_failure(r) and r.get("fc_record") == "true"]
    if good:
        try:
            from ..eval.events import store
            from . import m6_event_slice as es

            con = store.connect()
            es.close_segment(base, good, con, None, log)
            man = es.finish_dataset(base, con, source_commit, None, f"{out.name}-timing")
            dp, _ = dataset_checks(store.connect(), base / es.DATASET_DIR, man,
                                   {int(r["es_episode_id"]): {**r, RULE_FIELD: r[RULE_FIELD]} for r in good})
            rec_problems += dp
            bytes_doc = store_report(good, base, man)
        except Exception as exc:  # noqa: BLE001 - a recording problem: the size step cuts events
            rec_problems.append(f"dataset: {type(exc).__name__}: {str(exc)[:200]}")
    doc = {"format": TIMING_FORMAT, "dry_run": dry_run, "source_commit": source_commit, "prereg": PREREG_V34_SHA256,
           "host_arch": sr.host_arch(), "workers": int(workers), "cpu_count": os.cpu_count(),
           "horizons": {str(s): int(horizons[s]) for s in sz}, "gate_horizon": gate_h,
           "worlds": {str(s): {"world": d.world, "world_seed": int(d.point.seed), "episode": int(d.episodes[0]),
                               "rho": d.rho, "gate_world": gate_world_ids(registry, s)[0]} for s, d in tdraws.items()},
           "seconds": seconds, "wall_seconds": wall, "jobs": len(jobs), "copy_check": copy_rec,
           "store": bytes_doc, "load_filter": {str(s): ir.pool_summary(pd[s]) for s in sorted(pd)},
           "reserved_sha256": ir.reserved_digest(reserved),
           "recording": {"ok": not rec_problems, "problems": rec_problems[:20]}, "invalid": problems}
    ir._write_atomic(out / "timing.json", tr.timing_text(doc))
    log(f"[fund_confirm] timing {json.dumps(seconds)} recording ok {not rec_problems} {problems[:3]}")
    return INVALID_EXIT if problems else 0


# --- --mode size (sizing.md's rule) ---


@dataclass
class SizeConfig:
    """sizing.md's numbers (v34 freezes them)."""

    tranche_vcpu_h: float = 35.0
    stop_factor: float = 1.5
    workers: int = 8  # ccx33
    setup_seconds: float = 145.0


def gate_layout(registry: Any, size: int) -> list[tuple[str, int, bool]]:
    """(world, episodes, twin) of every development gate world at `size` (its first `GATE_EPISODES` seeds)."""
    ids = gate_world_ids(registry, size)
    twins = gate_twin_worlds(registry, ids)
    return [(w, min(GATE_EPISODES, len(registry.entry(w).episode_seeds)), w in twins) for w in ids]


def estimate(timing: Mapping[str, Any], plan: Plan, cfg: SizeConfig, registry: Any) -> dict[str, Any]:
    """Every episode of the plan at its measured seconds (recorded, + the twin's plain seconds where it has one; plain
    only when recording is cut), the bar screen at its upper bound (every draw passing the load filter); wall =
    max(CPU-s / workers, the longest job) + setup; billed = wall x workers / 3600. A cell the plan needs and the timing
    lacks (or holds as null, e.g. the recorded seconds of a recording failure) is listed in `missing_cells`, never
    raised: the size rule then gives no run (review round 1)."""
    sec = timing.get("seconds") or {}
    missing: list[str] = []

    def need(*path: str) -> float:
        c: Any = sec
        for k in path:
            c = c.get(k) if isinstance(c, Mapping) else None
        if c is None:
            name = "/".join(path)
            if name not in missing:
                missing.append(name)
            return 0.0
        return float(c)

    def cost(s: int, part: str, arm: str, rule: str, twin: bool) -> float:
        if not plan.events:
            return need(str(s), part, arm, rule, "plain")
        return need(str(s), part, arm, rule, "recorded") + (need(str(s), part, arm, rule, "plain") if twin else 0.0)

    cpu: dict[str, float] = {}
    eps: dict[str, int] = {}
    longest = 0.0

    def add(name: str, c: float, n: int) -> None:
        nonlocal longest
        cpu[name] = cpu.get(name, 0.0) + c * n
        eps[name] = eps.get(name, 0) + n
        longest = max(longest, c)

    untimed = [s for s in SIZES if str(s) not in sec]
    for s in SIZES:
        if s in untimed:
            if not timing.get("dry_run"):  # a real timing times every size
                missing.append(f"{s} (no seconds at this size)")
            continue
        passed = ((timing.get("load_filter") or {}).get(str(s)) or {}).get("pass_rho")
        if passed is None:
            missing.append(f"load_filter/{s}/pass_rho")
        n = int(passed or 0) * EPISODES_PER_WORLD * len(REPLICATES)
        add(f"screen/{s}", need(str(s), FRESH, K5, CUTOFF, "plain"), n)
        for i in range(plan.worlds[s]):
            for rep in plan.replicates[s]:
                for a in ARMS:
                    for rule in RULES:
                        add(f"fresh/{s}/{a}/{rule}", cost(s, FRESH, a, rule, plan.events and fresh_twin(s, i, rep)),
                            EPISODES_PER_WORLD)
        if s in plan.gate:
            for _w, n_eps, twin in gate_layout(registry, s):
                for a in ARMS:
                    for rule in RULES:
                        add(f"gate/{s}/{a}/{rule}", cost(s, GATE, a, rule, plan.events and twin), n_eps)
    w = max(1, cfg.workers)
    total = sum(cpu.values())
    wall = max(total / w, longest) + cfg.setup_seconds
    return {"cpu_seconds": dict(sorted(cpu.items())), "episodes": dict(sorted(eps.items())),
            "cpu_seconds_total": total, "wall_seconds": wall, "longest_job_seconds": longest,
            "billed_vcpu_h": wall * w / 3600.0, "untimed_sizes": untimed, "missing_cells": missing}


def size_rule(timing: Mapping[str, Any], billed_so_far: float, cfg: SizeConfig | None = None,
              registry: Any = None) -> dict[str, Any]:
    """sizing.md: `events` first when the timing saw a recording problem; then, while 1.5 x the estimate exceeds 35 -
    billed so far: gate@42, fresh@42:replicate1, gate@12, then fresh worlds at 42 one at a time down to 16; not fitting
    at the floor, an invalid timing, or a cell the final plan needs missing from the timing: no run, never a raise."""
    cfg = SizeConfig() if cfg is None else cfg
    registry = registry_v2() if registry is None else registry
    limit = (cfg.tranche_vcpu_h - billed_so_far) / cfg.stop_factor
    plan = Plan()
    default = estimate(timing, plan, cfg, registry)
    cuts: list[str] = []
    if not (timing.get("recording") or {}).get("ok", False):
        plan = apply_cut(plan, "events")
        cuts.append("events")

    def fits(p: Plan) -> bool:
        return estimate(timing, p, cfg, registry)["billed_vcpu_h"] <= limit

    for name in SIZE_CUTS[1:4]:
        if fits(plan):
            break
        plan = apply_cut(plan, name)
        cuts.append(name)
    n0 = plan.worlds[42]
    while not fits(plan) and plan.worlds[42] > FLOOR_42:
        plan.worlds[42] -= 1
    if plan.worlds[42] != n0:
        cuts.append(f"fresh@42:worlds:{n0}->{plan.worlds[42]}")
    est = estimate(timing, plan, cfg, registry)
    timing_ok = not timing.get("invalid")
    run_ = timing_ok and not est["missing_cells"] and est["billed_vcpu_h"] <= limit
    reason = (None if run_ else "timing.json is invalid" if not timing_ok
              else f"timing.json lacks cells the plan needs: {est['missing_cells'][:8]}" if est["missing_cells"]
              else f"the estimate at the floor ({est['billed_vcpu_h']:.2f} vCPU-h) does not fit the limit "
                   f"{limit:.2f} vCPU-h")
    return {"format": SIZES_FORMAT, "run": run_, "limit_vcpu_h": limit, "billed_so_far": billed_so_far, "cuts": cuts,
            "estimate": est, "default_estimate": default, "plan": plan.to_dict(),
            "floor": floor_plan(plan.events).to_dict(), "config": asdict(cfg),
            "recording": timing.get("recording"), "dry_run": bool(timing.get("dry_run")),
            "stop_vcpu_h": min(cfg.stop_factor * est["billed_vcpu_h"], cfg.tranche_vcpu_h - billed_so_far),
            "reason": reason}


def sizes_problems(sizes_doc: Mapping[str, Any]) -> list[str]:
    """A real sizes.json: real, sized under the pinned v34, its embedded timing real, under the pin and hashing to
    `timing_sha256`, and the rule re-run on it giving the same run and plan."""
    if sizes_doc.get("format") != SIZES_FORMAT or sizes_doc.get("dry_run") is not False:
        return ["--sizes is not a real sizes.json"]
    timing = sizes_doc.get("timing")
    if not isinstance(timing, Mapping) or "billed_so_far" not in sizes_doc:
        return ["--sizes embeds no timing (re-run --mode size)"]
    p = []
    if not PREREG_V34_SHA256 or sizes_doc.get("prereg") != PREREG_V34_SHA256:
        p.append("--sizes was not sized under the pinned v34")
    if timing.get("format") != TIMING_FORMAT or timing.get("dry_run") is not False:
        p.append("--sizes embeds a timing that is not a real timing.json")
    if not PREREG_V34_SHA256 or timing.get("prereg") != PREREG_V34_SHA256:
        p.append("--sizes embeds a timing not timed under the pinned v34")
    if sizes_doc.get("timing_sha256") != hashlib.sha256(tr.timing_text(timing).encode()).hexdigest():
        p.append("--sizes: the embedded timing's SHA-256 differs from the recorded timing_sha256")
    if p:
        return p
    try:
        again = size_rule(timing, float(sizes_doc["billed_so_far"]))
    except (ValueError, KeyError) as exc:
        return [f"--sizes: the size rule does not re-derive on its timing ({exc})"]
    diff = [k for k in ("run", "plan") if again[k] != sizes_doc.get(k)]
    return ([f"--sizes differs from the size rule re-derived on its timing in {diff}"] if diff else []) + \
        plan_problems(Plan.from_dict(sizes_doc["plan"]))


def run_size(timing_path: str | Path, billed_so_far: float, out_dir: str | Path, *, dry_run: bool = False,
             log: Callable[[str], None] = print) -> int:
    raw = Path(timing_path).read_bytes()
    timing = json.loads(raw)
    if timing.get("format") != TIMING_FORMAT:
        raise ValueError(f"{timing_path} is not a {TIMING_FORMAT} file")
    if not dry_run:
        ir.refuse(prereg_problems() + (["a real size needs a real timing.json (not a dry run)"]
                                       if timing.get("dry_run") is not False else [])
                  + ([] if PREREG_V34_SHA256 and timing.get("prereg") == PREREG_V34_SHA256
                     else ["timing.json was not timed under the pinned v34"]))
    doc = {**size_rule(timing, billed_so_far), "dry_run": dry_run, "prereg": PREREG_V34_SHA256,
           "timing_sha256": hashlib.sha256(raw).hexdigest(), "timing": timing}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    ir._write_atomic(Path(out_dir) / "sizes.json", json.dumps(doc, indent=1, sort_keys=True) + "\n")
    log(f"[fund_confirm] size: run {doc['run']} cuts {doc['cuts']} estimate {doc['estimate']['billed_vcpu_h']:.2f} "
        f"vCPU-h limit {doc['limit_vcpu_h']:.2f} {doc['reason'] or ''}")
    return 0 if doc["run"] else SIZE_EXIT


# --- the pre-registration v34 (task 1.2 reviews, freezes and pins it) ---


RULINGS = {
    "1_reserved_seeds": "a third tier order_es_worlds.post_v29_reserved_seeds holds this read's source m6_fund; it is "
                        "fingerprinted by no frozen pre-registration (v34 pins its m6_fund source by content); training "
                        "draws (order_es_worlds.run_bar) take every tier through training_reserved_union; v21-v33 stay "
                        "on their pins; later reads add their seeds to that tier only",
    "2_gate_sample": f"the 12 status-gate development worlds of registry v2 per size, their first {GATE_EPISODES} "
                     f"episode seeds, replicate {GATE_REPLICATE}: 288 episodes; reported only",
    "3_twins": "twins on both rules and both arms (D3's sample)",
    "4_size_confirms": "a size confirms when f40_v15 reads lever there and the bar is not harmful there",
    "5_below_floor": "a size below its floor reads undefined, the rest plays, the overall reading is undefined",
    "6_fund_identities": "decide under both rules as EXP-0143 counted them, any miss invalidates the run: both rules "
                         "stage-2 grants <= budget, total <= fund, grant <= target; cutoff no extra; cutoff_spill extra "
                         "only to orders stage 2 left below target",
    "7_gate_horizon": f"{GATE_HORIZON} at both sizes; fresh worlds keep 100 / 200",
}
PIN_LINE = "PREREG_V34_SHA256 = "


def driver_fingerprint() -> str:
    """This module's source whole, the pin line masked (the pin cannot hash itself)."""
    lines = Path(__file__).read_text().splitlines(keepends=True)
    text = "".join(PIN_LINE + "<pin>\n" if ln.startswith(PIN_LINE) else ln for ln in lines)
    return hashlib.sha256(text.encode()).hexdigest()


def _files(*paths: Path) -> str:
    return hashlib.sha256("".join(f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}\n" for p in paths).encode()
                          ).hexdigest()


def code_fingerprints() -> dict[str, str]:
    from ..domain import config as dc
    from ..domain import events as de
    from ..domain import order as do
    from ..domain import recording as drec
    from ..domain import system as ds
    from ..eval import routing_audit as ra
    from ..eval.events import record, store
    from . import m6_event_slice as es
    from . import m6_imitation as im
    from . import m6_onpolicy as op
    from . import order_es_validate as oev
    from . import order_es_worlds as oew
    from . import producer_read as pr

    src = ir._sources
    ev = Path(store.__file__).resolve().parent
    return {
        "driver": driver_fingerprint(),
        "jobs": src([job_fingerprint, fresh_jobs, gate_jobs, fresh_twin, gate_twin_worlds, with_ids, _recording,
                     play_confirm_job, screen_job, copy_job, timing_jobs, timing_draw, op.turn_env, im._episode_env,
                     ra.job_config, tr.play_ttl_job, tr._stamped, fr._ruled, fr._rule_read, fr._copy_bound,
                     fr.play_rule_job, fr.expected_in_force, fr.seen_text, record.episode_tables,
                     record.static_tables, store.SegmentWriter, es.close_segment, es.finish_dataset])
        + ":" + tr.job_fingerprint(),
        "draws_and_reserved": src([earlier_stages, reserved_seeds, fund_read_seeds, fund_seeds_digest,
                                   training_reservation_problems, build_pools, ir.draws, ir.earlier_worlds,
                                   ir.reserved_digest, ir.holder, ir.collision_problems, oew.every_reserved_seeds,
                                   oew.training_reserved_union]),
        "selection": src([screen_player, selection_inputs, selection_doc, load_selection, read_sizes, readable,
                          ir.select, ir.screen, ir.bar_outcome, ir.draw_status, ir.row_problems, ir.selection_doc,
                          ir.kept_entries]),
        "gate": src([registry_v2, gate_entry, gate_world_ids, gate_twin_worlds, sealed_problems, gate_jobs,
                     gate_layout]),
        "validity": src([key, comparable, row_diff, comparable_sha, Reducer, rule_force_problems, screen_problems,
                         identity_misses, dataset_checks, evaluate, real_problems, v29_problems, prereg_problems,
                         plan_problems, sizes_problems, run, run_timing, recompute]),
        "size_rule": src([Plan, apply_cut, floor_plan, SizeConfig, gate_layout, estimate, size_rule]),
        "readings": src([cell_rows, arm_reading, size_confirms, overall_reading, build_readings, fr.paired_units,
                         fr.guard_check, fr.guard_flags, fr.spill_reading, fr.prize_label, oev.row_flags, pr._flags,
                         pr._guard_ok]),
        "reported": src([sum_tables, loss_reasons, axis_prizes, reported_tables, store_report, result_skeleton]),
        # the recording code whole (domain record, the eval layer's tables and store), the store's schema and views
        "recording": _files(Path(drec.__file__), Path(de.__file__), Path(record.__file__), Path(store.__file__),
                            ev / "schema.sql", ev / "views.sql"),
        "analyses": _files(IDENTITY_SQL, TABLES_SQL),
        # the fund-rule path in domain/ (v33's rule fingerprint without its eval recorder) and today's pinned stages
        "fund_rule_domain": src([ds.FundGrant, ds.distribute_by_fund_rule, ds._grant, ds.distribute_investment_fund,
                                 ds.System._start_ordering_by_rule, ds.System.start_ordering, ds.System.__init__,
                                 do.Order.top_up, dc.Configuration.__post_init__, dc.Configuration.validate])
        + ":" + json.dumps({"FUND_RULES": list(dc.FUND_RULES), "DEFAULT_FUND_RULE": dc.DEFAULT_FUND_RULE}),
    }


def registered_prereg_v34() -> dict[str, Any]:
    """The v34 document from the code (task 1.2; frozen before any data)."""
    from ..eval.events.store import ENGINE_VERSION

    reg = registry_v2()
    gate_ids = [w for s in SIZES for w in gate_world_ids(reg, s)]
    reserved = reserved_seeds()
    own = fund_read_seeds()
    return {
        "format": PREREG_FORMAT, "change": CHANGE, "task": "1.2 (frozen before any data)",
        "rulings": {"by": "director, 2026-11-30 (design.md 'Rulings before the v34 freeze')", **RULINGS},
        "worlds": {"atlas_name": ATLAS_NAME, "timing_atlas": TIMING_ATLAS, "pool": {str(s): n for s, n in POOL.items()},
                   "target": {str(s): n for s, n in TARGET.items()}, "floor": {str(s): n for s, n in FLOOR.items()},
                   "horizons": {str(s): h for s, h in HORIZONS.items()}, "episodes_per_world": EPISODES_PER_WORLD,
                   "replicates": list(REPLICATES), "timing_pool": TIMING_POOL, "timing_episodes": TIMING_EPISODES,
                   "screen_filters": [f"measured rho > {ir.RHO_LOADED} (offline)",
                                      "the bar alive on every screening episode at replicates 0 and 1, today's rule",
                                      f"the bar's fill on the screening episodes under today's rule < "
                                      f"{ir.SATURATION_FILL}"],
                   "rho_loaded": ir.RHO_LOADED, "saturation_fill": ir.SATURATION_FILL,
                   "stages": {"screen": SCREEN_STAGE, "read": STAGE, "timing": TIMING_STAGE},
                   "reserved_source": RESERVED_SOURCE},
        "seeds": {"tier": "order_es_worlds.post_v29_reserved_seeds (third tier; fingerprinted by no pre-registration)",
                  "source": RESERVED_SOURCE, "seeds": len(own), "sha256": fund_seeds_digest(),
                  "training_union": "order_es_worlds.training_reserved_union (every tier; order_es_worlds.run_bar)",
                  "reserved_for_this_read": {"rule": "every order_es_worlds.all_reserved_seeds source (closed and later "
                                                     "tiers), the m4-es-train-v1 world seeds, the first EARLIER_DEPTH "
                                                     "episodes of every earlier stage on the earlier worlds",
                                             "sources": {k: len(v) for k, v in sorted(reserved.items())},
                                             "sha256": ir.reserved_digest(reserved)}},
        "gate": {"registry": "eval/registry/worlds_v2.json", "registry_sha256": sr._sha(registry_path()),
                 "split": "development", "status": "gate", "episodes": f"the first {GATE_EPISODES} registry episode "
                                                                       "seeds", "episodes_per_world": GATE_EPISODES,
                 "replicate": GATE_REPLICATE, "horizon": GATE_HORIZON, "worlds": gate_ids,
                 "worlds_sha256": hashlib.sha256(json.dumps(gate_ids).encode()).hexdigest(),
                 "episodes_total": len(gate_ids) * GATE_EPISODES * len(ARMS) * len(RULES), "deciding": False,
                 "sealed": "a job naming a sealed world (or a development world whose status is not gate) refuses the run"},
        "arms": {"arms": list(ARMS), "deciding": DECIDING_ARM, "rules": list(RULES), "ttl": TTL},
        "twins": {"12": f"replicate {TWIN_REPLICATE_12}", "42": f"the first {TWIN_WORLDS_42} kept worlds, replicate 0",
                  "gate": sorted(gate_twin_worlds(reg, gate_ids)), "rules": list(RULES), "arms": list(ARMS),
                  "compared": "every field but the timing fields, the stage and the driver's own fields "
                              f"({', '.join(OWN_PREFIXES)})"},
        "checks": list(CHECKS),
        "fund_identities": {"both": list(IDENTITY_BOTH), **{r: list(v) for r, v in IDENTITY_RULE.items()}},
        "reading": {"rule": READING_RULE, "floor_se": fr.FLOOR_SE, "lever_line": fr.LEVER_LINE,
                    "death_share_rise": fr.DEATH_SHARE_RISE,
                    "values": [CONFIRMED, CONFIRMED_12, CONFIRMED_42, NOT_CONFIRMED, UNDEFINED],
                    "leads_to": dict(D7), "reported": REPORTED, "cautions": list(D8)},
        "size_rule": {"config": asdict(SizeConfig()), "cuts": list(SIZE_CUTS), "floor_42_worlds": FLOOR_42,
                      "default": Plan().to_dict(), "floor": floor_plan().to_dict()},
        "checkpoints_sha256": {"turn_models (EXP-0126 artifacts/models.pt)": tr.TURN_MODELS_SHA256,
                               "start_models (EXP-0110 artifacts/start_models.pt)": tr.START_MODELS_SHA256},
        "earlier_pins": {"v29": tr.PREREG_V29_SHA256, "v33": fr.PREREG_V33_SHA256},
        "engine": {"duckdb": ENGINE_VERSION, "host_arch": "x86 only"},
        "formats": {"selection": SELECTION_FORMAT, "run": RUN_FORMAT, "timing": TIMING_FORMAT, "sizes": SIZES_FORMAT,
                    "reading": READING_FORMAT, "exit": EXIT_FORMAT},
        "code_fingerprints": code_fingerprints(),
    }


def freeze(turn_models: str, start_models: str, path: Path | None = None) -> str:
    p = tr.checkpoint_problems(turn_models, start_models)
    if p:
        raise ValueError("cannot freeze v34: " + "; ".join(p))
    target = PREREG_V34_PATH if path is None else Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(registered_prereg_v34(), indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return str(sr._sha(target))


# --- the exit marker and CLI ---


def write_exit_marker(out_dir: str | Path, mode: str, code: int, error: str | None = None) -> Path:
    """`<out-dir>/<mode>.exit`, written atomically as the mode's very last act."""
    path = Path(out_dir) / f"{mode}.exit"
    doc = {"format": EXIT_FORMAT, "mode": mode, "exit_code": int(code), "error": error,
           "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "unix": time.time(),
           "host": socket.gethostname(), "pid": os.getpid()}
    ir._write_atomic(path, json.dumps(doc, sort_keys=True) + "\n")
    return path


MODES = ("freeze", "timing", "size", "run", "recompute")


def _prescan(argv: Sequence[str]) -> tuple[str | None, str | None]:
    """`--mode` and `--out-dir` read before argparse (no abbreviations), so a stale marker goes even when parsing
    fails (review round 1)."""
    found: dict[str, str] = {}
    it = iter(argv)
    for tok in it:
        for name in ("--mode", "--out-dir"):
            if tok == name:
                found[name] = next(it, "")
            elif tok.startswith(name + "="):
                found[name] = tok[len(name) + 1:]
    mode = found.get("--mode")
    return (mode if mode in MODES else None), (found.get("--out-dir") or None)


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    args = list(sys.argv[1:] if argv is None else argv)
    pre_mode, pre_out = _prescan(args)
    if pre_mode and pre_out:
        Path(pre_out, f"{pre_mode}.exit").unlink(missing_ok=True)  # before parsing: a parse error leaves no stale one
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--turn-models", default="", help="EXP-0126 models.pt")
    ap.add_argument("--start-models", default="", help="EXP-0110 start_models.pt")
    ap.add_argument("--out-dir", help="every mode but freeze")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--timing", help="size: timing.json")
    ap.add_argument("--billed-vcpu-h", type=float, default=0.0, help="size: the tranche billed so far")
    ap.add_argument("--sizes", help="run: sizes.json")
    ap.add_argument("--dataset", help="run: the dataset's name (a real run: the EXP directory's name)")
    ap.add_argument("--upload", help="run: a bucket dataset name, or an absolute local directory standing in for it; "
                                     "omitted: the bucket when ~/.config/tokenomics/s3.env exists (real runs)")
    ap.add_argument("--dataset-dir", help="recompute: where the dataset is (default <out-dir>/dataset)")
    ap.add_argument("--pools", help="dry run: e.g. 12:4 (its keys = the fresh sizes played)")
    ap.add_argument("--targets", help="dry run: e.g. 12:2")
    ap.add_argument("--floors", help="dry run: e.g. 12:1")
    ap.add_argument("--horizon", type=int, help="dry run: one horizon (fresh and gate)")
    ap.add_argument("--episodes", type=int, help="dry run: episodes per world (both parts)")
    ap.add_argument("--arms", help="dry run: e.g. k5_rf5")
    ap.add_argument("--rules", help="dry run: e.g. cutoff")
    ap.add_argument("--gate", help="dry run: the first n development gate worlds per size, e.g. 12:1 (12:0 = none)")
    ap.add_argument("--gate-ids", help="dry run: gate world ids, comma-separated")
    ap.add_argument("--no-events", action="store_true", help="dry run: recording cut")
    ap.add_argument("--sizes-timed", help="timing dry run: e.g. 12")
    ap.add_argument("--segment-rows", type=int, default=0)
    try:
        a = ap.parse_args(args)
    except SystemExit as exc:  # an argparse error: a fresh marker (exit 2) where the mode and out dir are known
        if exc.code not in (0, None) and pre_mode and pre_out:
            Path(pre_out).mkdir(parents=True, exist_ok=True)
            write_exit_marker(pre_out, pre_mode, INVALID_EXIT, "argument error (argparse; see stderr)")
        raise
    if a.mode != "freeze" and not a.out_dir:
        ap.error(f"--mode {a.mode} needs --out-dir")

    def arg_error(msg: str) -> NoReturn:
        if a.out_dir:
            write_exit_marker(a.out_dir, a.mode, INVALID_EXIT, f"argument error: {msg}")
        ap.error(msg)

    try:
        pools, targets, floors = ir._sizes_arg(a.pools), ir._sizes_arg(a.targets), ir._sizes_arg(a.floors)
        gate = ir._sizes_arg(a.gate)
        if a.gate == "":
            gate = {}
    except ValueError as exc:
        arg_error(f"size argument: {exc}")
    arms = [x for x in a.arms.split(",") if x] if a.arms else None
    if arms and set(arms) - set(ARMS):
        arg_error(f"--arms: unknown {sorted(set(arms) - set(ARMS))}")
    rules = [x for x in a.rules.split(",") if x] if a.rules else None
    if rules and set(rules) - set(RULES):
        arg_error(f"--rules: unknown {sorted(set(rules) - set(RULES))}")
    if a.out_dir:
        Path(a.out_dir, f"{a.mode}.exit").unlink(missing_ok=True)  # a stale marker must not end a new session
    code, error = ERROR_EXIT, None
    try:
        if a.mode == "freeze":
            if a.dry_run:
                raise ValueError("--mode freeze writes the registered v34; it has no dry run")
            sha = freeze(a.turn_models, a.start_models)
            print(f"[fund_confirm] froze {PREREG_V34_PATH.name}: sha256 {sha} (pin it in PREREG_V34_SHA256)")
            code = 0
        elif a.mode == "recompute":
            code = recompute(a.out_dir, dataset_dir=a.dataset_dir)
        elif a.mode == "size":
            code = run_size(a.timing, a.billed_vcpu_h, a.out_dir, dry_run=a.dry_run)
        elif a.mode == "timing":
            code = run_timing(a.out_dir, turn_models=a.turn_models, start_models=a.start_models, workers=a.workers,
                              source_commit=a.source_commit, dry_run=a.dry_run, horizon=a.horizon,
                              sizes=[int(x) for x in a.sizes_timed.split(",")] if a.sizes_timed else None)
        else:
            code = run(a.out_dir, turn_models=a.turn_models, start_models=a.start_models, workers=a.workers,
                       source_commit=a.source_commit, dry_run=a.dry_run, sizes_path=a.sizes, dataset=a.dataset,
                       upload=a.upload, pools=pools, targets=targets, floors=floors, horizon=a.horizon,
                       episodes=a.episodes, arms=arms, rules=rules, gate=gate,
                       gate_ids=[x for x in a.gate_ids.split(",") if x] if a.gate_ids else None,
                       events=False if a.no_events else None, segment_rows=a.segment_rows)
    except ValueError as exc:
        print(f"[fund_confirm] refused: {exc}", file=sys.stderr)
        code, error = INVALID_EXIT, f"refused: {exc}"
    except SystemExit as exc:  # the store's refusals (credentials file mode, a dataset written once, ...)
        code = 0 if exc.code is None else exc.code if isinstance(exc.code, int) else INVALID_EXIT
        error = None if exc.code is None or isinstance(exc.code, int) else f"refused: {exc.code}"
        if error:
            print(f"[fund_confirm] {error}", file=sys.stderr)
    except BaseException as exc:  # noqa: BLE001 - the marker must still appear; re-raised below
        error = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:]
        if a.out_dir:
            write_exit_marker(a.out_dir, a.mode, ERROR_EXIT, error)
        raise
    if a.out_dir:
        write_exit_marker(a.out_dir, a.mode, code, error)
    return code


if __name__ == "__main__":
    sys.exit(main())
