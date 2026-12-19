"""Gate v3 pre-screen (add-gate-v3 design.md R9 and the director's R9 rulings of 2026-12-01; task 15.1).

The deciding (gate) worlds of registry v3 are hard-family worlds whose measured headroom a pre-screen confirms before
any registry episode is played:

- **Candidates.** Per (split, family, size, regime), the draws of one stream per (split, size, family)
  (`world_space.gate_v3_stream(split, family)`, n = `R9_POOL`), calm from indices 0..255 and shocked from 256..511,
  in index order. A draw whose tightness ρ (built with the candidate's choice and the regime's levers) is outside
  (0, 3.1] is recorded and is never a candidate (ruling 2). `ws_loaded` alternates dense / sparse_f4 by candidate
  index (ruling 6); `ws_wide` is sparse_f14 and exists at 42 only (ruling 1).
- **Selection members and keep rule (`--rule`, a pin).** Each member with its recorded contract, on 3 selection
  episode seeds (`registry.selection_seed`, never a registry episode seed), under v3's rules (`spend_cutoff`,
  `by_part`, TTL 2), through the gate's own job runner. A candidate is kept when its survivors live (no death in any
  episode or replicate) and the best member's world fill (per member the mean over the 3 episodes of fulfilled /
  ordered units, replicate means) is at least the 0.50 fill floor and below the cell's line: 0.93 calm, 0.88 shocked.
  - `r10` (the default; add-gate-v3 R10 ruling 3, ADR-0071): `k5_rf5x` × `makeable_split` (R 1), `k5_rf5x` ×
    `makeable_weighted_whole` (R 2), `random` × `makeable_split` (R 1); survivors = both `k5_rf5x` members (the random
    member's death does not disqualify); at most 8 × (gates + reserves) candidates per cell in the first pass.
    **Read in stages** (R10 ruling 8): the members are played in that order and a candidate is dropped as soon as the
    rule is decided: a survivor dies (`death`) or a played member's fill is at or above the line (`line`; the best
    fill of the three can then only be at or above it). The 0.50 fill floor is tested only after all three. The kept
    set is the full rule's by construction; a dropped candidate's record holds the members played
    (`members_played`, `staged_stop`).
  - `r9` (EXP-0149 / EXP-0150 as run, reproducible): `k5_rf5` × `makeable_split` and × MWW (R = 2), both survivors,
    4 × (gates + reserves) (R9 point 3, rulings 2 and 4).
- **Filling.** Kept candidates fill their cell in draw order: the gates first, then `R9_RESERVES` reserves. At most
  the rule's factor × (gates + reserves) candidates are played per (split, family, size, regime) (ruling 4; R10). At 42 each family takes
  half a cell; a family's gate shortfall passes to the other family, which goes on within 4 × its enlarged count
  (ruling 5). A cell that cannot be filled is reported and left short, never forced.
- **Ratio (ruling 11).** When too few calm worlds are kept for calm ≥ 2 × shocked at a split and size, shocked gate
  worlds are trimmed until it holds (`trim_to_ratio`); a trimmed world becomes the first reserve of its cell. A calm
  cell keeping fewer than half its count is flagged `short` (in `selection.json` and the run's report).
- **Lock.** `selection.json` is written once, when every cell is decided, with `selection_lock.json` holding its
  sha256; `--mode draft` builds the v3 draft from a selection only when the lock matches (R9 point 3).

Candidates are played in waves (each unfilled cell plays its next `2 × still needed` candidates, within budget);
the selection is a function of the rows only, never of the wave sizes, and a rerun on the same `--out-dir` resumes
from the rows when every pin matches. Rows go to `episodes.csv` (gate row format, rules and order counts), failures to
`contract_failures.csv`; any failure makes the run invalid (exit 2). Every candidate world seed and selection episode
seed of every pool draw is reserved for training draws (`reserved_seeds`, the source `RESERVED_SOURCE` of
`order_es_worlds.post_v29_reserved_seeds`).

Usage (from tokenomics/):
    python -m tokenomics.eval.prescreen --mode run --workers N --source-commit C --out-dir D
    python -m tokenomics.eval.prescreen --mode draft --selection D/selection.json --out worlds_v3_draft.json
    python -m tokenomics.eval.prescreen --mode widen --workers N --source-commit C --out-dir D   (R9 ruling 16)
    python -m tokenomics.eval.prescreen --mode rejudge --workers N --source-commit C --out-dir D \
        [--reference EXP-0153/artifacts/prescreen/selection.json]        (add-gate-v4 D2: v3's hard worlds, v4 rules)
    python -m tokenomics.eval.prescreen --mode draft-v4 [--selection D/selection.json] --out worlds_v4_draft.json
Dry runs (`--dry-run`, never a selection to draft from) allow `--splits --sizes --families --regimes --horizon
--scale` (gate counts divided by `--scale`, at least 1)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any, Callable, Mapping, Sequence

from .gate import CALM, REGIMES, SHOCKED, EpisodeRow
from .registry import (
    DEVELOPMENT,
    GATE,
    R9_GATE_COUNTS,
    R9_POOL,
    R9_REGIME_INDICES,
    R9_RESERVES,
    R9_RHO_MAX,
    R9_SELECTION_EPISODES,
    REGION_FAMILIES,
    REGISTRY_V3,
    RESERVE,
    RULE_FIELDS,
    SEALED,
    SPLITS,
    V3_FUND_MECHANISM,
    V3_PARTIAL_DELIVERY,
    V4_RULES,
    WORLD_SPACE_GENERATOR,
    Registry,
    WorldEntry,
    _region_draw,
    _rho,
    draft_worlds_v3_r9,
    draft_worlds_v4,
    load_registry,
    slots_for,
    r9_choice,
    r9_families,
    selection_seed,
)
from .roster import Roster, RosterMember, contract_for, is_stochastic

K5 = "entity_planner_buyahead_k5_rf5"
K5X = "entity_planner_buyahead_k5_rf5_ex"  # `k5_rf5x` (= baselines.K5_RF5X; ADR-0071)
MS, MWW = "makeable_split", "makeable_weighted_whole"
MEMBERS = ((K5, MS), (K5, MWW))  # R9 point 3, the director: keep both (the `r9` rule)
REPLICATES = 2  # ruling 7 (the `r9` rule)
LINES = {CALM: 0.93, SHOCKED: 0.88}  # R9 point 3
FLOOR = 0.50  # ruling 2: the 0.50 fill floor
BUDGET_FACTOR = 4  # ruling 4 (the `r9` rule)
WIDEN_FACTOR = 4  # ruling 16: a widening adds another 4 × (gates + reserves) to a thin cell, under either rule
MIN_BATCH = 4  # candidates a cell plays per wave at least (wall time only; the selection is the same)
SIZES = (12, 42)
FORMAT = "gate-v3-selection-v1"
RESERVED_SOURCE = "gate_v3_prescreen"
SELECTION_FILE, LOCK_FILE, CANDIDATES_FILE = "selection.json", "selection_lock.json", "candidates.csv"
DRIVER = "tokenomics.eval.prescreen"
KEEP, LINE, FLOOR_DROP, DEATH = "kept", "line", "fill_floor", "death"  # decision labels (fill_floor: below 0.50)


@dataclass(frozen=True)
class KeepRule:
    """The pre-screen's selection members (producing, ordering, replicates), the members whose death disqualifies a
    candidate, and the first-pass candidate budget factor."""

    name: str
    members: tuple[tuple[str, str, int], ...]
    survivors: tuple[str, ...]
    budget_factor: int
    staged: bool = False  # R10 ruling 8: members played in order, a candidate dropped once the rule is decided

    @property
    def member_ids(self) -> tuple[str, ...]:
        return tuple(f"{p}/{o}" for p, o, _ in self.members)


R9 = KeepRule("r9", ((K5, MS, 1), (K5, MWW, REPLICATES)), (f"{K5}/{MS}", f"{K5}/{MWW}"), BUDGET_FACTOR)
R10 = KeepRule("r10", ((K5X, MS, 1), (K5X, MWW, 2), ("random", MS, 1)), (f"{K5X}/{MS}", f"{K5X}/{MWW}"), 8,
               staged=True)
# add-gate-v4 D12 / ruling 16: the keep rule of `ws_heavy`'s pre-screen (`eval/prescreen_v4.py`, under W = 30), read in
# stages as `r10`; both members survivors. Never a rule of the v3 streams: `run` and `widen` refuse it.
K5X_NOCAP = "entity_planner_buyahead_k5_rf5_ex_nocap"  # `k5_rf5x_nocap` (ADR-0074)
R11 = KeepRule("r11", ((K5X_NOCAP, MS, 1), (K5X, "random", 2)), (f"{K5X_NOCAP}/{MS}", f"{K5X}/random"), 8,
               staged=True)
RULES = {r.name: r for r in (R9, R10, R11)}
V3_RULES = (R9.name, R10.name)  # the rules of the v3 streams (`run`, `widen`, `--rule`)
DEFAULT_RULE = R10.name


def selection_roster(rule: str = R9.name) -> Roster:
    """The rule's members as one roster at the largest replicate count (its payload and hash; `r9` plays it as is).
    A rule whose members differ in R plays through `selection_rosters`."""
    r = RULES[rule]
    return Roster(name="gate-v3-prescreen", replicates=max(n for *_, n in r.members), members=tuple(
        RosterMember(p, o, contract_for(p, o), is_stochastic(p, o)) for p, o, _ in r.members))


def selection_rosters(rule: str) -> tuple[Roster, ...]:
    """The rule's members grouped by replicate count, one roster each, so every member plays its own R (R10: the
    random member at R 1 beside MWW at R 2). `r9` is the single roster of `selection_roster`."""
    if rule == R9.name:
        return (selection_roster(R9.name),)
    r = RULES[rule]
    out = []
    for n in sorted({n for *_, n in r.members}):
        out.append(Roster(name=f"gate-v3-prescreen-{rule}-r{n}", replicates=n, members=tuple(
            RosterMember(p, o, contract_for(p, o), is_stochastic(p, o)) for p, o, k in r.members if k == n)))
    return tuple(out)


def selection_jobs(entry: WorldEntry, rule: str, stage: int | None = None) -> list[dict]:
    """Every selection job of a candidate under the rule (each member at its own R); with `stage`, only the jobs of
    the rule's `stage`-th member (ruling 8)."""
    from . import gate_cli as g

    js = [j for ros in selection_rosters(rule) for j in g.build_jobs([entry], ros, None)]
    if stage is None:
        return js
    want = RULES[rule].member_ids[stage]
    return [j for j in js if j["subject"] == want]


def member_rows_complete(rows: Sequence[EpisodeRow], rule: str) -> list[str]:
    """The rule's members, in order, whose rows are complete (every selection episode and replicate), up to the first
    incomplete one."""
    have: dict[str, set[tuple[int, int]]] = {}
    for r in rows:
        have.setdefault(r.subject, set()).add((r.episode, r.replicate))
    out = []
    for p, o, n in RULES[rule].members:
        m = f"{p}/{o}"
        if len(have.get(m, ())) != n * R9_SELECTION_EPISODES:
            break
        out.append(m)
    return out


def staged_decision(rows: Sequence[EpisodeRow], regime: str, rule: str,
                    warmup: int | None = None) -> tuple[dict | None, int]:
    """Ruling 8: (the decision, or None while undecided; the stage to play next). After each complete member in order,
    a survivor's death or a played fill at or above the line decides; the floor is tested only after the last
    member, by `judge` on every row. A decided record names the members played and whether it stopped early."""
    r = RULES[rule]
    done = member_rows_complete(rows, rule)
    if len(done) == len(r.members):
        return judge(rows, regime, rule, warmup) | {"members_played": list(done), "staged_stop": False}, len(done)
    if done:
        played = [x for x in rows if x.subject in set(done)]
        d = judge(played, regime, rule, warmup)
        if d["decision"] in (DEATH, LINE):
            return d | {"members_played": list(done), "staged_stop": True}, len(done)
    return None, len(done)


def selection_runs(rule: str) -> int:
    """Rows per selection episode under the rule."""
    return sum(ros.replicates_for(m) for ros in selection_rosters(rule) for m in ros.members)


def _shock_levers(regime: str) -> tuple[bool, str]:
    from .world_space import CYCLIC, DRIFT

    return (False, CYCLIC) if regime == CALM else (True, DRIFT)


def stream_of(split: str, family: str) -> str:
    from .world_space import gate_v3_stream

    return gate_v3_stream(split, family)


@dataclass
class Draw:
    """One pool draw of a cell's regime half: a candidate (`candidate` set) or out of the ρ band."""

    index: int
    seed: int
    choice: str
    rho: float
    candidate: int | None


def draws(split: str, family: str, size: int, regime: str) -> list[Draw]:
    """Every draw of the regime's half of the stream, in index order, with candidate indices (ruling 2, 6): the
    choice of a draw is the next candidate's; an out-of-band draw keeps the candidate index for the next draw."""
    stream = stream_of(split, family)
    shocks, pattern = _shock_levers(regime)
    lo, hi = R9_REGIME_INDICES[regime]
    out, k = [], 0
    for i in range(lo, hi):
        choice = r9_choice(family, k)
        point = _region_draw(stream, size, R9_POOL, choice, shocks, pattern)[i]
        rho = _rho(point.config())
        ok = 0 < rho <= R9_RHO_MAX
        out.append(Draw(i, point.seed, choice, rho, k if ok else None))
        k += ok
    return out


def candidate_id(split: str, family: str, size: int, regime: str, k: int) -> str:
    return f"pre-{split[:3]}-{family}-{size}-{regime}-c{k:03d}"


def candidate_entry(split: str, family: str, size: int, regime: str, d: Draw,
                    rules: Mapping[str, object] | None = None) -> WorldEntry:
    """The candidate as a world the gate's job runner plays: the region generator ref (as `r9_region_entry`), the
    selection episode seeds, v3's rules (or `rules`, add-gate-v4 D2: the v4 re-judging's)."""
    from .shock_profiles import SHOCKS_I

    shocks, pattern = _shock_levers(regime)
    point = _region_draw(stream_of(split, family), size, R9_POOL, d.choice, shocks, pattern)[d.index]
    params: dict = {"producers": size, "levers": point.levers.to_dict(), "shock_window": list(point.shock_window)}
    if regime == SHOCKED:
        params["shock_profile"] = SHOCKS_I
    return WorldEntry(
        id=candidate_id(split, family, size, regime, d.candidate),  # type: ignore[arg-type]
        split=split, family=family, size=size, regime=regime, world_seed=point.seed,
        episode_seeds=tuple(selection_seed(stream_of(split, family), size, d.index, j)
                            for j in range(R9_SELECTION_EPISODES)),
        generator={"generator": WORLD_SPACE_GENERATOR, "params": params}, status=GATE,
        **({"fund_mechanism": V3_FUND_MECHANISM, "partial_delivery": V3_PARTIAL_DELIVERY} if rules is None
           else {f: rules.get(f) for f in RULE_FIELDS} | {
               "accept_slots": slots_for(rules.get("accept_slots"), size)}
           | ({} if rules.get("warmup_cycles") is None else {"warmup_cycles": rules["warmup_cycles"]})))  # D9


def reserved_seeds() -> set[int]:
    """Every pool draw's world seed and its selection episode seeds, for every split, size and family R9 draws
    (ruling 3): reserved for training whatever the pre-screen keeps."""
    from .world_space import world_seed

    out: set[int] = set()
    for split in SPLITS:
        for size in SIZES:
            for family in r9_families(size):
                stream = stream_of(split, family)
                for i in range(R9_POOL):
                    out.add(world_seed(stream, size, i))
                    out.update(selection_seed(stream, size, i, j) for j in range(R9_SELECTION_EPISODES))
    return out


def judge(rows: Sequence[EpisodeRow], regime: str, rule: str = R9.name, warmup: int | None = None) -> dict:
    """One candidate's decision from its rows (every member, selection episode and replicate). Only the rule's
    survivors' deaths disqualify (R10: the random member's does not); the best fill is over every member. With a
    warm-up W (add-gate-v4 D9) the fills read the orders placed after cycle W (`gate.after_warmup`); deaths the
    whole episode."""
    if warmup is not None:
        from .gate import after_warmup

        rows = [after_warmup(r, warmup) for r in rows]
    fills: dict[str, dict[int, list[float]]] = {}
    survivors = set(RULES[rule].survivors)
    dead = False
    for r in rows:
        dead |= r.dead and r.subject in survivors
        fills.setdefault(r.subject, {}).setdefault(r.episode, []).append(
            (r.fulfilled_units or 0.0) / r.ordered_units if r.ordered_units else 0.0)
    world = {m: fmean(fmean(v) for v in eps.values()) for m, eps in fills.items()}
    best = max(world.values())
    reason = DEATH if dead else FLOOR_DROP if best < FLOOR else LINE if best >= LINES[regime] else KEEP
    return {"fills": world, "best_fill": best, "dead": dead, "decision": reason}


@dataclass
class FamilyCell:
    split: str
    family: str
    size: int
    regime: str
    target: int  # gate worlds
    draws: list[Draw]
    decisions: dict[int, dict] = field(default_factory=dict)  # candidate -> judge()
    budget_target: int = -1  # the largest gate target the family has held (a donor's budget never shrinks)
    base_budget: int | None = None  # a widening (ruling 16): the locked selection's budget, frozen
    budget_factor: int = BUDGET_FACTOR  # the rule's first-pass factor (r9 4, r10 8)
    extra: int = 0  # a widening: another 4 × (gates + reserves) candidates for a thin cell
    greedy: bool = False  # a widening plays a thin cell's whole remaining budget in one wave (wall time only)
    reserves: int = R9_RESERVES  # reserves the cell fills after its gates (add-gate-v4 D12: `prescreen_v4.RESERVES`)

    def __post_init__(self) -> None:
        self.budget_target = max(self.budget_target, self.target)

    @property
    def candidates(self) -> list[Draw]:
        return [d for d in self.draws if d.candidate is not None]

    @property
    def budget(self) -> int:
        base = (self.budget_factor * (self.budget_target + self.reserves) if self.base_budget is None
                else self.base_budget)
        return base + self.extra

    def prefix(self) -> list[Draw]:
        """The candidates decided in draw order up to the first undecided one."""
        out = []
        for d in self.candidates[:self.budget]:
            if d.candidate not in self.decisions:
                break
            out.append(d)
        return out

    def kept(self) -> list[Draw]:
        return [d for d in self.prefix() if self.decisions[d.candidate]["decision"] == KEEP]  # type: ignore[index]

    def filled(self) -> bool:
        return len(self.kept()) >= self.target + self.reserves

    def spent(self) -> bool:
        p = self.prefix()
        return len(p) >= min(self.budget, len(self.candidates))

    def done(self) -> bool:
        return self.filled() or self.spent()

    def next_batch(self) -> list[Draw]:
        """The next candidates to play: 2 × still needed (at least `MIN_BATCH`, so late waves keep a worker busy),
        within budget, never one already decided. The selection does not depend on the batch size."""
        if self.done():
            return []
        need = self.target + self.reserves - len(self.kept())
        start = len(self.prefix())
        todo = [d for d in self.candidates[start:self.budget] if d.candidate not in self.decisions]
        return todo if self.greedy else todo[:max(2 * need, MIN_BATCH)]

    def used(self) -> list[Draw]:
        """The candidates the fill read: up to the one that filled the cell, else the whole decided budget."""
        out, n = [], 0
        for d in self.prefix():
            out.append(d)
            n += self.decisions[d.candidate]["decision"] == KEEP  # type: ignore[index]
            if n >= self.target + self.reserves:
                break
        return out


def plan_cells(splits: Sequence[str], sizes: Sequence[int], families: Sequence[str] | None,
               regimes: Sequence[str], scale: int, budget_factor: int = BUDGET_FACTOR) -> list[list[FamilyCell]]:
    """Cells per (split, size, regime): one FamilyCell per family drawn there, each with half the gates (ruling 5)."""
    out = []
    for split in splits:
        for size in sizes:
            fams = [f for f in r9_families(size) if not families or f in families]
            shocked = max(1, R9_GATE_COUNTS[split][size][SHOCKED] // scale)
            scaled = {SHOCKED: shocked, CALM: max(2 * shocked, R9_GATE_COUNTS[split][size][CALM] // scale)}
            for regime in regimes:  # a dry run's scale keeps calm at twice shocked (gate-harness "Regimes")
                total = scaled[regime] if fams else 0
                share = [total // len(fams) + (i < total % len(fams)) for i in range(len(fams))] if fams else []
                out.append([FamilyCell(split, f, size, regime, s, draws(split, f, size, regime),
                                       budget_factor=budget_factor) for f, s in zip(fams, share)])
    return out


def rebalance(group: list[FamilyCell]) -> bool:
    """Ruling 5: once a family is spent short of its gates, the shortfall passes to a family still able to fill.
    True when a target changed."""
    changed = False
    for a in group:
        if not a.done() or a.filled():
            continue
        short = a.target - min(a.target, len(a.kept()))
        if short <= 0:
            continue
        for b in group:
            if b is not a and not (b.spent() and not b.filled()) and short > 0:
                b.target += short
                b.budget_target = max(b.budget_target, b.target)
                a.target -= short
                short = 0
                changed = True
    return changed


def selection_doc(groups: list[list[FamilyCell]], pins: Mapping) -> dict:
    cells = []
    for group in groups:
        for c in group:
            kept = c.kept()
            gates, reserves = kept[:c.target], kept[c.target:c.target + R9_RESERVES]
            used = c.used()
            reasons = {r: sum(c.decisions[d.candidate]["decision"] == r for d in used)  # type: ignore[index]
                       for r in (KEEP, LINE, FLOOR_DROP, DEATH)}
            last = used[-1].index if used else None
            cells.append({
                "split": c.split, "family": c.family, "size": c.size, "regime": c.regime,
                "target_gates": c.target, "budget": c.budget,
                "gates": [{"candidate": d.candidate, "index": d.index, "seed": d.seed, "choice": d.choice,
                           "rho": d.rho, **c.decisions[d.candidate]} for d in gates],  # type: ignore[index]
                "reserves": [{"candidate": d.candidate, "index": d.index, "seed": d.seed, "choice": d.choice,
                              "rho": d.rho, **c.decisions[d.candidate]} for d in reserves],  # type: ignore[index]
                "short_gates": c.target - len(gates), "short_reserves": R9_RESERVES - len(reserves),
                "candidates_used": len(used), "decided": reasons,
                "out_of_band": sum(d.candidate is None for d in c.draws if last is not None and d.index <= last),
                "choices_kept": {ch: sum(d.choice == ch for d in gates) for ch in sorted({d.choice for d in gates})},
                "trimmed": 0, "short": False,
            } | ({"widened_by": c.extra} if c.extra else {}))
    short = trim_to_ratio(cells)
    return {"format": FORMAT, "pins": dict(pins), "cells": cells, "short": short}


def trim_to_ratio(cells: list[dict]) -> list[dict]:
    """R9 ruling 11, per (split, size): when the kept calm gate worlds are fewer than twice the kept shocked ones
    (gate-harness "Regimes"), shocked gate worlds are trimmed until the ratio holds, never waived. A trimmed world
    becomes the first reserve of its cell, ahead of the cell's other reserves, in draw order. The latest kept
    shocked gate goes first, from the family holding the most shocked gates (ties: the first family in
    `REGION_FAMILIES` order). A calm (split, size) cell that keeps fewer than half its count is flagged `short` on its
    family cells and listed in the returned short cells (split, size, regime, kept, count). Nothing here assumes
    the candidate stream is finished: a widening appends kept worlds in draw order and the trim is recomputed."""
    from .registry import REGION_FAMILIES

    short = []
    by: dict[tuple[str, int], dict[str, list[dict]]] = {}
    for c in cells:
        by.setdefault((c["split"], c["size"]), {}).setdefault(c["regime"], []).append(c)
    for (split, size), regimes in sorted(by.items()):
        calm, shocked = regimes.get(CALM, []), regimes.get(SHOCKED, [])
        n_calm = sum(len(c["gates"]) for c in calm)
        count = sum(c["target_gates"] for c in calm)
        while 2 * sum(len(c["gates"]) for c in shocked) > n_calm:
            c = max(shocked, key=lambda c: (len(c["gates"]), -REGION_FAMILIES.index(c["family"])))
            c["reserves"].insert(c["trimmed"], c["gates"].pop())
            c["trimmed"] += 1
            c["short_gates"] += 1  # review finding 7: short_gates counts every missing gate; `trimmed` names why
        for c in shocked:  # the trimmed worlds in draw order, ahead of the cell's other reserves
            c["reserves"][:c["trimmed"]] = sorted(c["reserves"][:c["trimmed"]], key=lambda x: x["index"])
        if calm and 2 * n_calm < count:
            short.append({"split": split, "size": size, "regime": CALM, "kept": n_calm, "count": count})
            for c in calm:
                c["short"] = True
    return short


def write_candidates(path: Path, groups: list[list[FamilyCell]], rule: str = R9.name) -> None:
    """`r9`'s columns name the router (`fill_<router>`, as EXP-0149 / EXP-0150 wrote them); another rule's name the
    member (`fill_<producing>/<router>`), since two of its members share a router."""
    ids = [f"{p}/{o}" for p, o, _ in RULES[rule].members]
    names = [f"fill_{o}" for _, o in MEMBERS] if rule == R9.name else [f"fill_{m}" for m in ids]
    cols = ("split", "family", "size", "regime", "index", "seed", "choice", "rho", "candidate", "played",
            "best_fill", "dead", "decision", *names)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for group in groups:
            for c in group:
                for d in c.draws:
                    dec = c.decisions.get(d.candidate) if d.candidate is not None else None
                    w.writerow({"split": c.split, "family": c.family, "size": c.size, "regime": c.regime,
                                "index": d.index, "seed": d.seed, "choice": d.choice, "rho": repr(d.rho),
                                "candidate": "" if d.candidate is None else d.candidate,
                                "played": dec is not None,
                                "best_fill": "" if dec is None else repr(dec["best_fill"]),
                                "dead": "" if dec is None else dec["dead"],
                                "decision": ("out_of_band" if d.candidate is None else "" if dec is None
                                             else dec["decision"]),
                                **{n: "" if dec is None else repr(dec["fills"].get(m, ""))
                                   for n, m in zip(names, ids)}})


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _play(out: Path, spec: dict, groups: list[list[FamilyCell]], rule: str, horizon: int, workers: int,
          run_job_fn: Callable[[dict], dict[str, str]], log: Callable[[str], None], *, rebalancing: bool) -> int:
    """Play the cells' candidates in waves until every cell is decided, from the rows on disk (a rerun resumes).
    Returns the waves played, or -1 on a contract failure (the spec is marked invalid). A widening never rebalances:
    its targets are the locked selection's (ruling 16)."""
    from . import gate_cli as g

    episodes = out / "episodes.csv"
    init = (horizon, None, None)
    wave = 0
    while True:
        rows = g.read_rows(episodes) if episodes.exists() and episodes.stat().st_size else []
        by_cand: dict[str, list[EpisodeRow]] = {}
        for r in rows:
            by_cand.setdefault(r.world, []).append(r)
        want = selection_runs(rule)
        staged = RULES[rule].staged
        stage_of: dict[str, int] = {}
        changed = True
        while changed:  # decide every candidate whose rows are complete, then pass shortfalls on (ruling 5)
            for group in groups:
                for c in group:
                    for d in c.candidates:
                        cid = candidate_id(c.split, c.family, c.size, c.regime, d.candidate)  # type: ignore[arg-type]
                        rs = by_cand.get(cid, [])
                        if d.candidate in c.decisions:
                            continue
                        if staged:
                            dec, stage_of[cid] = staged_decision(rs, c.regime, rule)
                            if dec is not None:
                                c.decisions[d.candidate] = dec  # type: ignore[index]
                        elif len(rs) == want * R9_SELECTION_EPISODES:
                            c.decisions[d.candidate] = judge(rs, c.regime, rule)  # type: ignore[index]
            changed = rebalancing and any(rebalance(group) for group in groups if all(c.done() for c in group))
        batch = [(c, d) for group in groups for c in group for d in c.next_batch()]
        if not batch:
            return wave
        wave += 1
        jobs = []
        for c, d in batch:
            e = candidate_entry(c.split, c.family, c.size, c.regime, d)
            jobs += selection_jobs(e, rule, stage_of.get(e.id, 0)) if staged else selection_jobs(e, rule)
        keys = {g.job_key(j["world"], j["episode"], j["subject"], j["replicate"]) for j in jobs}
        log(f"[prescreen] wave {wave}: {len(batch)} candidates, {len(jobs)} jobs")
        g._execute(out, spec, rows, jobs, keys, workers, init, run_job_fn, log)
        failures = g.read_failures(out)
        if failures:
            spec["status"] = g.INVALID
            spec["result"] = {"status": g.INVALID, "contract_failures": len(failures)}
            g._write_spec(out, spec)
            log(f"[prescreen] {len(failures)} contract failure(s): invalid")
            return -1


def cell_report(groups: list[list[FamilyCell]]) -> list[dict]:
    """Per cell (R10 ruling 8): the candidates read (decided), kept, the keep rate, the candidates of the stream still
    unread, and how many were dropped after fewer than all members (staged). In the run's spec, never in the selection."""
    out = []
    for group in groups:
        for c in group:
            read = [d for d in c.candidates if d.candidate in c.decisions]
            kept = sum(c.decisions[d.candidate]["decision"] == KEEP for d in read)  # type: ignore[index]
            out.append({"split": c.split, "family": c.family, "size": c.size, "regime": c.regime, "target": c.target,
                        "budget": c.budget, "read": len(read), "kept": kept,
                        "keep_rate": kept / len(read) if read else None,
                        "unread": len(c.candidates) - len(read),
                        "staged_stops": sum(bool(c.decisions[d.candidate].get("staged_stop"))  # type: ignore[index]
                                            for d in read)})
    return out


def _shortfalls(doc: dict) -> list[str]:
    short = [f"{c['split']}/{c['family']}/{c['size']}/{c['regime']}: {c['short_gates']} gate(s), "
             f"{c['short_reserves']} reserve(s) short" for c in doc["cells"]
             if c["short_gates"] or c["short_reserves"]]
    short += [f"{c['split']}/{c['size']}/calm SHORT (ruling 11): kept {c['kept']} of {c['count']}" for c in doc["short"]]
    short += [f"{c['split']}/{c['family']}/{c['size']}/shocked: {c['trimmed']} gate(s) trimmed to reserves (ruling 11)"
              for c in doc["cells"] if c["trimmed"]]
    return short


def selection_pins(*, horizon: int, dry_run: bool, splits: Sequence[str], sizes: Sequence[int],
                   families: Sequence[str] | None, regimes: Sequence[str], scale: int, rule: str = R9.name) -> dict:
    """Every pin of a pre-screen but its source: what a widening rebuilds from today's code and must find equal to the
    locked selection's (the 15.3 review), so it continues the same streams under the same rule. `r9`'s pins are
    EXP-0149 / EXP-0150's exactly (no `keep_rule` key); another rule adds its name, members with their R, survivors
    and factor, so its selection and lock differ from every `r9` one."""
    pins = {"driver": DRIVER, "format": FORMAT, "horizon": horizon, "dry_run": dry_run, "splits": list(splits),
            "sizes": list(sizes), "families": list(families or []), "regimes": list(regimes), "scale": scale,
            "pool": R9_POOL, "lines": LINES, "fill_floor": FLOOR, "budget_factor": BUDGET_FACTOR,
            "reserves": R9_RESERVES, "replicates": REPLICATES, "members": [f"{p}/{o}" for p, o in MEMBERS],
            "selection_episodes": R9_SELECTION_EPISODES, "rho_max": R9_RHO_MAX,
            "fund_mechanism": V3_FUND_MECHANISM, "partial_delivery": V3_PARTIAL_DELIVERY}
    if rule == R9.name:
        return pins
    r = RULES[rule]
    return pins | {"keep_rule": r.name, "budget_factor": r.budget_factor, "members": list(r.member_ids),
                   "replicates": {f"{p}/{o}": n for p, o, n in r.members}, "survivors": list(r.survivors),
                   "widen_factor": WIDEN_FACTOR} | ({"evaluation": "staged"} if r.staged else {})


def rule_of(pins: Mapping) -> str:
    """The keep rule a selection's pins name (`r9` when they name none: EXP-0149 / EXP-0150)."""
    return pins.get("keep_rule", R9.name)


KEPT_FIELDS = ("index", "seed", "choice", "rho", "decision", "best_fill", "dead")  # a kept world, compared whole


def _kept_worlds(doc: dict) -> dict[tuple, dict]:
    return {(c["split"], c["family"], c["size"], c["regime"], x["candidate"]): {k: x.get(k) for k in KEPT_FIELDS}
            for c in doc["cells"] for x in c["gates"] + c["reserves"]}


def _gate_worlds(doc: dict) -> set[tuple]:
    return {(c["split"], c["family"], c["size"], c["regime"], x["candidate"]) for c in doc["cells"] for x in c["gates"]}


def _sibling_spare(doc: dict) -> list[str]:
    """A 42-producer cell still short of gate worlds whose sibling family (same split and regime) keeps spare worlds:
    reported for the director, never acted on (the widening does not re-plan a cell; 15.3 review)."""
    by = {(c["split"], c["family"], c["size"], c["regime"]): c for c in doc["cells"]}
    out = []
    for (split, fam, size, regime), c in sorted(by.items()):
        if size != max(SIZES) or not c["short_gates"]:
            continue
        for (s2, f2, z2, r2), o in sorted(by.items()):
            if (s2, z2, r2) == (split, size, regime) and f2 != fam and o["reserves"]:
                out.append(f"{split}/{fam}/{size}/{regime} short {c['short_gates']} gate(s); {f2} keeps "
                           f"{len(o['reserves'])} reserve(s)")
    return out


def run(out: Path, *, workers: int, horizon: int = 100, source_commit: str | None = None, dry_run: bool = False,
        splits: Sequence[str] = SPLITS, sizes: Sequence[int] = SIZES, families: Sequence[str] | None = None,
        regimes: Sequence[str] = REGIMES, scale: int = 1, rule: str = DEFAULT_RULE,
        run_job_fn: Callable[[dict], dict[str, str]] | None = None, log: Callable[[str], None] = print) -> int:
    """The pre-screen under `rule`. 0 = selection locked (short cells listed in it), 2 = invalid (contract
    failures)."""
    from . import gate_cli as g
    from .provenance import source_fingerprint

    if not dry_run and (horizon != 100 or tuple(splits) != SPLITS or tuple(sizes) != SIZES or families
                        or tuple(regimes) != REGIMES or scale != 1):
        raise ValueError("a real pre-screen plays every split, size, family and regime at horizon 100; filters need "
                         "--dry-run")
    if not dry_run and (not source_commit or len(source_commit) != 40):
        raise ValueError("a real pre-screen needs a 40-hex --source-commit")
    if rule not in V3_RULES:
        raise ValueError(f"unknown keep rule {rule!r} for the v3 streams; one of {sorted(V3_RULES)}")
    run_job_fn = run_job_fn or g.run_job
    rosters = selection_rosters(rule)
    source = source_fingerprint(source_commit or None)
    pins = selection_pins(horizon=horizon, dry_run=dry_run, splits=splits, sizes=sizes, families=families,
                          regimes=regimes, scale=scale, rule=rule) | {
        "source": {"tree_sha256": source["tree_sha256"], "commit": source["commit"]}}
    out.mkdir(parents=True, exist_ok=True)
    spec_path = out / "spec.json"
    old = json.loads(spec_path.read_text()) if spec_path.exists() else None
    if old is not None and old.get("pins") != pins:
        other = rule_of(old.get("pins") or {})
        hint = f" (it was run under keep rule {other!r}; pass --rule {other} to resume it)" if other != rule else ""
        raise ValueError(f"{out} holds a pre-screen with other pins{hint}; refusing to resume")
    if (out / "episodes.csv").exists() and old is None:
        raise ValueError(f"{out}/episodes.csv exists without spec.json; refusing to resume")
    lock = out / LOCK_FILE
    roster_doc = ({"roster": rosters[0].payload() | {"content_hash": rosters[0].version}} if rule == R9.name else
                  {"rosters": [r.payload() | {"content_hash": r.version} for r in rosters]})
    spec = g._open_spec(out, old, workers, {"experiment": out.name, "driver": DRIVER, "mode": "prescreen",
                                            "kind": "dry-run" if dry_run else "prescreen", "pins": pins,
                                            **roster_doc, "source": source})
    g._write_spec(out, spec)
    g.ensure_failures_file(out)
    groups = plan_cells(splits, sizes, families, regimes, scale, RULES[rule].budget_factor)
    wave = _play(out, spec, groups, rule, horizon, workers, run_job_fn, log, rebalancing=True)
    if wave < 0:
        return 2
    doc = selection_doc(groups, pins)
    text = (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode()
    digest = sha256_bytes(text)
    if lock.exists():
        locked = json.loads(lock.read_text())["selection_sha256"]
        if locked != digest:
            raise ValueError(f"{lock} locks selection {locked}, the rows give {digest}: refusing to overwrite")
    else:  # review finding 5: the selection lands atomically, then its lock
        sel_tmp = out / (SELECTION_FILE + ".tmp")
        sel_tmp.write_bytes(text)
        sel_tmp.replace(out / SELECTION_FILE)
        tmp = lock.with_suffix(".tmp")
        tmp.write_text(json.dumps({"format": FORMAT, "selection_sha256": digest, "dry_run": dry_run,
                                   **({"evaluation": "staged"} if RULES[rule].staged else {}),
                                   "locked_at": datetime.now(timezone.utc).isoformat()}, indent=1) + "\n")
        tmp.replace(lock)
    write_candidates(out / CANDIDATES_FILE, groups, rule)
    short = _shortfalls(doc)
    spec["status"] = "complete"
    spec["result"] = {"selection_sha256": digest, "waves": wave, "short": short, "cells": cell_report(groups),
                      "note": "dry run: not a selection to draft from" if dry_run else ""}
    g._write_spec(out, spec)
    log(f"[prescreen] selection {digest} locked; short cells: {short or 'none'}")
    return 0


def widen(out: Path, *, workers: int, source_commit: str | None = None,
          run_job_fn: Callable[[dict], dict[str, str]] | None = None, log: Callable[[str], None] = print) -> int:
    """R9 ruling 16: widen the thin cells of a locked selection by ruling 11's mechanism. A cell is thin when it is
    short of gate worlds or holds fewer than `R9_RESERVES` reserves; it continues its own candidate stream in draw
    order with another 4 × (gates + reserves) candidates on top of its budget. Every cell's gate target is the locked
    selection's (no rebalancing), so every world already kept stays kept (checked; a widening that would drop one is
    refused). The lock is extended, not replaced: the first selection is kept as `selection_<sha12>.json` and the new
    lock names its sha256 under `extends`. One widening per selection (a lock that already extends one is refused);
    an interrupted widening resumes from the rows. A cell still short is reported, never forced. 0 = locked, 2 =
    invalid or refused."""
    from . import gate_cli as g
    from .provenance import source_fingerprint

    spec = json.loads((out / "spec.json").read_text())
    pins = spec["pins"]
    old_doc, old_sha = load_selection(out / SELECTION_FILE)
    lock_path = out / LOCK_FILE
    old_lock = json.loads(lock_path.read_text())
    if old_lock.get("extends"):
        raise ValueError(f"{lock_path} already extends {old_lock['extends'][0]['selection_sha256'][:12]}; one "
                         "widening per selection (ruling 16)")
    if not pins["dry_run"] and (not source_commit or len(source_commit) != 40):
        raise ValueError("a real widening needs a 40-hex --source-commit")
    rule = rule_of(old_doc["pins"])
    if rule not in V3_RULES:
        raise ValueError(f"the locked selection names keep rule {rule!r}, which today's code does not know; refusing")
    today = json.loads(json.dumps(selection_pins(
        horizon=pins["horizon"], dry_run=pins["dry_run"], splits=pins["splits"], sizes=pins["sizes"],
        families=pins["families"] or None, regimes=pins["regimes"], scale=pins["scale"], rule=rule)))
    locked_pins = {k: v for k, v in old_doc["pins"].items() if k != "source"}
    if today != locked_pins or {k: v for k, v in pins.items() if k != "source"} != locked_pins:
        diff = sorted(k for k in set(today) | set(locked_pins) if today.get(k) != locked_pins.get(k))
        raise ValueError(f"today's code rebuilds other pre-screen pins than the locked selection's ({diff or 'spec'}); "
                         "a widening continues the locked streams under the locked rule only")
    run_job_fn = run_job_fn or g.run_job
    groups = plan_cells(pins["splits"], pins["sizes"], pins["families"] or None, pins["regimes"], pins["scale"],
                        RULES[rule].budget_factor)
    locked = {(c["split"], c["family"], c["size"], c["regime"]): c for c in old_doc["cells"]}
    widened = []
    for group in groups:
        for c in group:
            o = locked[(c.split, c.family, c.size, c.regime)]
            c.target, c.base_budget = o["target_gates"], o["budget"]
            c.budget_target = max(c.budget_target, c.target)
            if o["short_gates"] or len(o["reserves"]) < R9_RESERVES:
                c.extra = WIDEN_FACTOR * (c.target + R9_RESERVES)
                c.greedy = True
                widened.append(f"{c.split}/{c.family}/{c.size}/{c.regime} +{c.extra}")
    source = source_fingerprint(source_commit or None)
    spec.setdefault("widenings", [])
    if not spec["widenings"] or spec["widenings"][-1].get("extends") != old_sha:
        spec["widenings"].append({"extends": old_sha, "source": {"tree_sha256": source["tree_sha256"],
                                                                 "commit": source["commit"]},
                                  "cells": widened, "started": datetime.now(timezone.utc).isoformat()})
    spec["status"] = "widening"
    g._write_spec(out, spec)
    log(f"[prescreen] widening {len(widened)} thin cell(s): {widened}")
    waves = _play(out, spec, groups, rule, pins["horizon"], workers, run_job_fn, log, rebalancing=False)
    if waves < 0:
        return 2
    for group in groups:  # a thin cell whose stream gave nothing more stays as locked (no `widened_by`)
        for c in group:
            if c.extra and len(c.used()) <= locked[(c.split, c.family, c.size, c.regime)]["candidates_used"]:
                c.extra, c.greedy = 0, False
    doc = selection_doc(groups, pins) | {"extends": old_sha, "widening_source": {
        "tree_sha256": source["tree_sha256"], "commit": source["commit"]}}
    before, after = _kept_worlds(old_doc), _kept_worlds(doc)
    dropped = sorted(k for k in before if k not in after)
    if dropped:
        raise ValueError(f"the widening would drop kept worlds {dropped[:3]}; refusing (ruling 16)")
    moved = sorted(k for k in before if after[k] != before[k])
    if moved:
        raise ValueError(f"kept worlds {moved[:3]} replay with another seed, choice, rho or decision; the widening "
                         "does not rebuild the selection it extends; refusing")
    demoted = [f"{s}/{f}/{z}/{r} candidate {k}" for s, f, z, r, k in sorted(_gate_worlds(old_doc) - _gate_worlds(doc))]
    sibling = _sibling_spare(doc)
    text = (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode()
    digest = sha256_bytes(text)
    keep = out / f"selection_{old_sha[:12]}.json"
    if not keep.exists():
        keep.write_bytes((out / SELECTION_FILE).read_bytes())
    sel_tmp = out / (SELECTION_FILE + ".tmp")
    sel_tmp.write_bytes(text)
    sel_tmp.replace(out / SELECTION_FILE)
    tmp = lock_path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"format": FORMAT, "selection_sha256": digest, "dry_run": pins["dry_run"],
                               **({"evaluation": "staged"} if RULES[rule].staged else {}),
                               "extends": [{"selection_sha256": old_sha, "file": keep.name,
                                            "locked_at": old_lock.get("locked_at")}],
                               "locked_at": datetime.now(timezone.utc).isoformat()}, indent=1) + "\n")
    tmp.replace(lock_path)
    write_candidates(out / CANDIDATES_FILE, groups, rule)
    short = _shortfalls(doc)
    spec["status"] = "complete"
    report = {"short": short, "gate_to_reserve": demoted, "short_42_sibling_spare": sibling,
              "cells": cell_report(groups)}
    spec["widenings"][-1] |= {"selection_sha256": digest, "waves": waves} | report
    spec["result"] = {"selection_sha256": digest, "extends": old_sha,
                      "note": "dry run: not a selection to draft from" if pins["dry_run"] else ""} | report
    g._write_spec(out, spec)
    log(f"[prescreen] widened selection {digest} locked (extends {old_sha[:12]}); short: {short or 'none'}")
    for line in demoted:
        log(f"[prescreen] FOR THE DIRECTOR: gate world before the widening, a reserve after the ratio trim: {line}")
    for line in sibling:
        log(f"[prescreen] FOR THE DIRECTOR: 42-producer cell still short with a sibling's spare: {line}")
    return 0


def load_selection(path: Path) -> tuple[dict, str]:
    """A selection and its hash, refused unless its lock file names the same hash, or if it is a dry run's."""
    lock_path = path.parent / LOCK_FILE
    if not path.exists() or not lock_path.exists():
        raise ValueError(f"{path}: no locked selection ({path.name} and {LOCK_FILE} must both exist); refusing")
    text = path.read_bytes()
    digest = sha256_bytes(text)
    lock = json.loads(lock_path.read_text())
    if lock.get("selection_sha256") != digest:
        raise ValueError(f"{path}: sha256 {digest} is not the locked {lock.get('selection_sha256')}")
    chain = lock.get("extends", [])
    for prev in chain:  # a widened lock names the selection it extends (ruling 16)
        f = path.parent / prev["file"]
        if not f.exists():
            raise ValueError(f"{f}: the selection this lock extends is missing; refusing")
        if sha256_bytes(f.read_bytes()) != prev["selection_sha256"]:
            raise ValueError(f"{prev['file']}: not the extended selection {prev['selection_sha256'][:12]}")
    doc = json.loads(text)
    if doc.get("extends") != (chain[0]["selection_sha256"] if chain else None):
        raise ValueError(f"{path}: extends {doc.get('extends')!r}, its lock "
                         f"{chain[0]['selection_sha256'] if chain else None!r}; refusing")
    return doc, digest


def write_draft(selection: Path, out: Path, *, allow_dry_run: bool = False) -> str:
    doc, digest = load_selection(selection)
    if doc["pins"]["dry_run"] and not allow_dry_run:
        raise ValueError(f"{selection} is a dry run's selection; the v3 draft is built from a real one")
    reg = draft_worlds_v3_r9(doc, digest)
    out.write_text(reg.to_json())
    return reg.version


# --- add-gate-v4 D2: the hard families' keep decisions taken again under the v4 rules ---
#
# The 89 hard-family gate and reserve worlds of registry v3 (development 35, sealed 54) are played again by the keep
# rule `r10` (unchanged, read in stages: R10 ruling 8) on their own selection episode seeds, under the v4 rule values
# (`registry.V4_RULES`). Nothing is drawn: each world is the pre-screen candidate it was (same draw, choice, candidate
# number and id `pre-...-cNNN`). A cell keeps, in v3 order (its gates by id, then its reserves by position), the worlds
# still kept: the first v3 gate count become gates, the next `R9_RESERVES` reserves; R9 ruling 11's calm-to-shocked
# trim applies. A cell short of its gates is reported, never filled from the stream here (the director decides any
# widening, add-gate-v4 task 2.1). `selection.json` + `selection_lock.json` as the v3 pre-screen writes them;
# `--mode draft-v4` builds the v4 draft from the locked re-judging.

V4_FORMAT = "gate-v4-rejudge-v1"
V4_RULE = "r10"


def v4_rule_pins(rules: Mapping[str, object] = V4_RULES) -> dict:
    """The rule values as JSON pins (slots by size as "12": [bids, reservations, pending])."""
    return {f: ({str(k): list(v) for k, v in rules[f].items()} if f == "accept_slots" else rules[f])  # type: ignore
            for f in RULE_FIELDS}


def v4_candidates(v3: Registry, *, splits: Sequence[str] = SPLITS, sizes: Sequence[int] = SIZES,
                  families: Sequence[str] | None = None, regimes: Sequence[str] = REGIMES,
                  max_worlds: int | None = None, rules: Mapping[str, object] = V4_RULES
                  ) -> list[tuple[WorldEntry, WorldEntry, Draw]]:
    """(v3 entry, the candidate under `rules`, its draw) for every hard-family gate and reserve world of `v3` inside
    the filters, per cell in v3 order (gates by id, reserves by position); `max_worlds` keeps a cell's first n (dry
    runs). The candidate is the pre-screen's own: its draw, choice and world seed must equal the v3 entry's."""
    out = []
    cells: dict[tuple, list[WorldEntry]] = {}
    for e in v3.entries:
        if (e.family in REGION_FAMILIES and e.status in (GATE, RESERVE) and e.split in splits and e.size in sizes
                and (not families or e.family in families) and e.regime in regimes):
            cells.setdefault((e.split, e.family, e.size, e.regime), []).append(e)
    for key in sorted(cells):
        es = sorted(cells[key], key=lambda e: (e.status != GATE, e.reserve_position or 0, e.id))
        for e in es[:max_worlds] if max_worlds else es:
            rec, region = e.region["record"], e.region  # type: ignore[index]
            d = Draw(index=rec["index"], seed=rec["seed"], choice=e.generator["params"]["levers"]["choice"],
                     rho=(rec.get("coordinates") or {}).get("rho"), candidate=region["candidate"])
            c = candidate_entry(e.split, e.family, e.size, e.regime, d, rules)
            if (c.world_seed, c.generator) != (e.world_seed, e.generator):
                raise ValueError(f"{e.id}: candidate {c.id} is not the same world (seed {c.world_seed} against "
                                 f"{e.world_seed}); refusing")
            out.append((e, c, d))
    return out


def reference_problems(cands: Sequence[tuple[WorldEntry, WorldEntry, Draw]], ref: Mapping, ref_sha: str) -> list[str]:
    """Each carried world against EXP-0153's locked selection (the review of 1.4): its v3 entry names that selection,
    and the selection's cell lists it (gates or reserves) with the same draw index, seed, choice and candidate."""
    cells = {(c["split"], c["family"], c["size"], c["regime"]): c for c in ref.get("cells", [])}
    out = []
    for e, _, d in cands:
        if (e.region or {}).get("selection") != ref_sha:
            out.append(f"{e.id}: its region names selection {(e.region or {}).get('selection')!r}, the reference "
                       f"is {ref_sha[:12]}")
            continue
        cell = cells.get((e.split, e.family, e.size, e.regime))
        listed = [x for x in (cell or {}).get("gates", []) + (cell or {}).get("reserves", [])
                  if x.get("candidate") == d.candidate]
        if len(listed) != 1 or (listed[0]["index"], listed[0]["seed"], listed[0]["choice"]) != (d.index, d.seed,
                                                                                                d.choice):
            out.append(f"{e.id}: candidate {d.candidate} (index {d.index}, seed {d.seed}, {d.choice}) is not the "
                       f"reference cell's record {listed}")
    return out


def _play_fixed(out: Path, spec: dict, cands: Sequence[tuple[WorldEntry, WorldEntry, Draw]], horizon: int,
                workers: int, run_job_fn: Callable[[dict], dict[str, str]],
                log: Callable[[str], None], events: Mapping[str, Any] | None = None) -> dict[str, dict] | None:
    """Every candidate decided by `r10` in stages from the rows on disk (a rerun resumes); None on a contract
    failure (the spec is marked invalid). With `events` ({"dataset", "sizes", "con"}), the jobs at those sizes record
    and each wave's episodes close into one segment (`gate_events`)."""
    from . import gate_cli as g
    from . import gate_events as ge

    episodes = out / "episodes.csv"
    wave = 0
    while True:
        rows = g.read_rows(episodes) if episodes.exists() and episodes.stat().st_size else []
        by_cand: dict[str, list[EpisodeRow]] = {}
        for r in rows:
            by_cand.setdefault(r.world, []).append(r)
        decisions: dict[str, dict] = {}
        jobs: list[dict] = []
        for e, c, _ in cands:
            dec, stage = staged_decision(by_cand.get(c.id, []), c.regime, V4_RULE, c.warmup_cycles)
            if dec is not None:
                decisions[e.id] = dec
            else:
                jobs += selection_jobs(c, V4_RULE, stage)
        if events is not None:
            jobs = ge.mark_jobs(jobs, out, events["dataset"], events["sizes"])
            done = [{"world": r.world, "episode": r.episode, "subject": r.subject, "replicate": r.replicate,
                     "size": r.size} for r in rows]  # a batch a crash left unmerged: only episodes with rows
            ge.close_batch(out, events["con"], ge.recorded_ids(done, events["dataset"], events["sizes"]), log)
        if not jobs:
            return decisions
        wave += 1
        keys = {g.job_key(j["world"], j["episode"], j["subject"], j["replicate"]) for j in jobs}
        log(f"[prescreen] rejudge wave {wave}: {len(cands) - len(decisions)} worlds undecided, {len(jobs)} jobs")
        g._execute(out, spec, rows, jobs, keys, workers, (horizon, None, None), run_job_fn, log)
        if events is not None:
            done = [{"world": r.world, "episode": r.episode, "subject": r.subject, "replicate": r.replicate,
                     "size": r.size} for r in g.read_rows(episodes)]
            ge.close_batch(out, events["con"], ge.recorded_ids(done, events["dataset"], events["sizes"]), log)
        failures = g.read_failures(out)
        if failures:
            spec["status"] = g.INVALID
            spec["result"] = {"status": g.INVALID, "contract_failures": len(failures)}
            g._write_spec(out, spec)
            log(f"[prescreen] {len(failures)} contract failure(s): invalid")
            return None


def rejudge_doc(v3: Registry, cands: Sequence[tuple[WorldEntry, WorldEntry, Draw]], decisions: Mapping[str, dict],
                pins: Mapping, reference: Mapping | None = None) -> dict:
    """The v4 selection: per cell the v3 worlds carried, the decisions, the gates and reserves kept (v3 order, R9
    ruling 11's trim), shortfalls; with `reference` (EXP-0153's locked selection) its cell's candidates read and kept
    beside it."""
    ref = {(c["split"], c["family"], c["size"], c["regime"]): c for c in (reference or {}).get("cells", [])}
    cells = []
    by: dict[tuple, list[tuple[WorldEntry, WorldEntry, Draw]]] = {}
    for x in cands:
        e = x[0]
        by.setdefault((e.split, e.family, e.size, e.regime), []).append(x)
    for key in sorted(by):
        xs = by[key]
        split, family, size, regime = key
        target = sum(e.status == GATE for e, _, _ in xs)
        item = [{"world": e.id, "candidate_id": c.id, "candidate": d.candidate, "index": d.index, "seed": d.seed,
                 "choice": d.choice, "rho": d.rho, "v3_status": e.status, **decisions[e.id]} for e, c, d in xs]
        kept = [i for i in item if i["decision"] == KEEP]
        gates, reserves = kept[:target], kept[target:target + R9_RESERVES]
        cell = {"split": split, "family": family, "size": size, "regime": regime, "target_gates": target,
                "carried": len(item), "kept": len(kept), "keep_share": len(kept) / len(item) if item else None,
                "keep_share_denominator": "worlds kept once (v3's gates and reserves of the cell)",
                "decided": {r: sum(i["decision"] == r for i in item) for r in (KEEP, LINE, FLOOR_DROP, DEATH)},
                "worlds": item, "gates": gates, "reserves": reserves, "short_gates": target - len(gates),
                "short_reserves": R9_RESERVES - len(reserves), "trimmed": 0, "short": False}
        if key in ref:
            r = ref[key]
            cell["exp0153"] = {"candidates_used": r.get("candidates_used"),
                               "kept": len(r["gates"]) + len(r["reserves"]),
                               "keep_rate": ((len(r["gates"]) + len(r["reserves"])) / r["candidates_used"]
                                             if r.get("candidates_used") else None),
                               "keep_rate_denominator": "candidates read from the drawn stream (EXP-0153, staged)"}
        cells.append(cell)
    short = trim_to_ratio(cells)
    for c in cells:  # the review of 1.4: a former reserve that became a gate because a v3 gate dropped, by id
        c["promoted"] = [x["world"] for x in c["gates"] if x["v3_status"] == RESERVE]
    return {"format": V4_FORMAT, "pins": dict(pins), "source_registry": v3.version, "cells": cells, "short": short,
            "promoted": [w for c in cells for w in c["promoted"]]}


def rejudge(out: Path, *, workers: int, horizon: int = 100, source_commit: str | None = None, dry_run: bool = False,
            splits: Sequence[str] = SPLITS, sizes: Sequence[int] = SIZES, families: Sequence[str] | None = None,
            regimes: Sequence[str] = REGIMES, max_worlds: int | None = None, registry: Path = REGISTRY_V3,
            reference: Path | None = None, record_events: bool = False, event_sizes: Sequence[int] = SIZES,
            dataset: str | None = None, run_job_fn: Callable[[dict], dict[str, str]] | None = None,
            log: Callable[[str], None] = print) -> int:
    """add-gate-v4 D2 / task 2.1: the v3 hard-family worlds judged again under the v4 rules. 0 = selection locked
    (short cells listed in it), 2 = invalid (contract failures)."""
    from . import gate_cli as g
    from .provenance import source_fingerprint, sha256_file

    if not dry_run and (horizon != 100 or tuple(splits) != SPLITS or tuple(sizes) != SIZES or families
                        or tuple(regimes) != REGIMES or max_worlds):
        raise ValueError("a real re-judging plays every split, size, family and regime at horizon 100; filters "
                         "need --dry-run")
    if not dry_run and (not source_commit or len(source_commit) != 40):
        raise ValueError("a real re-judging needs a 40-hex --source-commit")
    if not dry_run and reference is None:
        raise ValueError("a real re-judging needs --reference (EXP-0153's locked selection)")
    if not dry_run and (not record_events or sorted(int(s) for s in event_sizes) != list(SIZES)):
        raise ValueError("a real re-judging records every play (--record-events, sizes 12 and 42; the events-first "
                         "rule)")
    v3 = load_registry(registry)
    ref_doc, ref_sha = load_selection(reference) if reference is not None else (None, None)
    run_job_fn = run_job_fn or g.run_job
    rosters = selection_rosters(V4_RULE)
    source = source_fingerprint(source_commit or None)
    cands = v4_candidates(v3, splits=splits, sizes=sizes, families=families, regimes=regimes, max_worlds=max_worlds)
    if ref_doc is not None:
        bad = reference_problems(cands, ref_doc, ref_sha)  # type: ignore[arg-type]
        if bad:
            raise ValueError(f"{len(bad)} carried world(s) differ from the reference selection: {bad[:3]}")
    pins = selection_pins(horizon=horizon, dry_run=dry_run, splits=splits, sizes=sizes, families=families,
                          regimes=regimes, scale=1, rule=V4_RULE) | {
        "format": V4_FORMAT, "mode": "rejudge", "max_worlds": max_worlds, "rules": v4_rule_pins(),
        "source_registry": {"file": registry.name, "sha256": sha256_file(str(registry)), "version": v3.version},
        "reference_selection": ref_sha, "worlds": [e.id for e, _, _ in cands],
        "source": {"tree_sha256": source["tree_sha256"], "commit": source["commit"]}} | (
        {"events": {"dataset": dataset or out.name, "sizes": sorted(int(s) for s in event_sizes)}}
        if record_events else {})
    for k in ("fund_mechanism", "partial_delivery"):  # the v3 values `selection_pins` names; the rules say v4's
        pins.pop(k)
    out.mkdir(parents=True, exist_ok=True)
    spec_path = out / "spec.json"
    old = json.loads(spec_path.read_text()) if spec_path.exists() else None
    if old is not None and old.get("pins") != pins:
        raise ValueError(f"{out} holds a re-judging with other pins; refusing to resume")
    if (out / "episodes.csv").exists() and old is None:
        raise ValueError(f"{out}/episodes.csv exists without spec.json; refusing to resume")
    spec = g._open_spec(out, old, workers, {
        "experiment": out.name, "driver": DRIVER, "mode": "rejudge", "kind": "dry-run" if dry_run else "rejudge",
        "pins": pins, "rosters": [r.payload() | {"content_hash": r.version} for r in rosters], "source": source})
    g._write_spec(out, spec)
    g.ensure_failures_file(out)
    events = None
    if record_events:
        from .events import store

        events = {"dataset": dataset or out.name, "sizes": tuple(int(s) for s in event_sizes),
                  "con": store.connect(memory=MANIFEST_MEMORY)}
    decisions = _play_fixed(out, spec, cands, horizon, workers, run_job_fn, log, events)
    if decisions is None:
        return 2
    return _finish_rejudge(out, spec, v3, cands, decisions, pins, ref_doc, events, dry_run, source["commit"] or "", log)


MANIFEST_MEMORY = "2GB"  # DuckDB's cap for the manifest's file hashes: `store.connect`'s 400 MB default refused a
# 284 MB Parquet file (EXP-0180: read_blob asked 512 MiB); `store.py` is pinned whole, so the cap is passed here


def _finish_rejudge(out: Path, spec: dict, v3: Registry, cands: Sequence[tuple[WorldEntry, WorldEntry, Draw]],
                    decisions: Mapping[str, dict], pins: Mapping, ref_doc: Mapping | None,
                    events: Mapping[str, Any] | None, dry_run: bool, source_commit: str,
                    log: Callable[[str], None]) -> int:
    """The tail of a re-judging once every world is decided: the event dataset closed and checked, then the selection
    written and locked (or checked against its lock) and the spec completed."""
    from . import gate_cli as g

    if events is not None:
        from . import gate_events as ge

        man = ge.finish(out, events["con"], source_commit, events["dataset"])
        bad = ge.verify(out, events["con"])
        if bad:
            raise ValueError(f"the event dataset does not verify against its manifest: {bad[:3]}")
        rows = [{"world": r.world, "episode": r.episode, "subject": r.subject, "replicate": r.replicate,
                 "size": r.size} for r in g.read_rows(out / "episodes.csv")]
        gap = ge.missing_episodes(out, events["con"], rows, events["dataset"], events["sizes"])
        if gap:
            raise ValueError(f"the event dataset and the rows disagree: {gap[:3]} ({len(gap)} in all)")
        spec["events"] = {"dataset": events["dataset"], "files": len(man.get("files", [])),
                          "manifest": "events/manifest.json"}
    doc = rejudge_doc(v3, cands, decisions, pins, ref_doc)
    text = (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode()
    digest = sha256_bytes(text)
    lock = out / LOCK_FILE
    if lock.exists():
        locked = json.loads(lock.read_text())["selection_sha256"]
        if locked != digest:
            raise ValueError(f"{lock} locks selection {locked}, the rows give {digest}: refusing to overwrite")
    else:
        sel_tmp = out / (SELECTION_FILE + ".tmp")
        sel_tmp.write_bytes(text)
        sel_tmp.replace(out / SELECTION_FILE)
        tmp = lock.with_suffix(".tmp")
        tmp.write_text(json.dumps({"format": V4_FORMAT, "selection_sha256": digest, "dry_run": dry_run,
                                   "evaluation": "staged", "locked_at": datetime.now(timezone.utc).isoformat()},
                                  indent=1) + "\n")
        tmp.replace(lock)
    short = _shortfalls(doc)
    spec["status"] = "complete"
    spec["result"] = {"selection_sha256": digest, "short": short,
                      "cells": [{k: c[k] for k in ("split", "family", "size", "regime", "target_gates", "carried",
                                                   "kept", "keep_share", "decided", "short_gates", "short_reserves",
                                                   "trimmed", "promoted")}
                                | ({"exp0153": c["exp0153"]} if "exp0153" in c else {}) for c in doc["cells"]],
                      "promoted": doc["promoted"],
                      "note": "dry run: not a selection to draft from" if dry_run else ""}
    g._write_spec(out, spec)
    log(f"[prescreen] re-judging {digest} locked; short cells: {short or 'none'}")
    return 0


def finish_rejudge(out: Path, *, reference: Path | None, source_commit: str, memory: str = MANIFEST_MEMORY,
                   registry: Path = REGISTRY_V3, log: Callable[[str], None] = print) -> int:
    """A re-judging whose plays are all done but whose tail failed (EXP-0180: the manifest's DuckDB cap): the same
    tail (`_finish_rejudge`) from the rows on disk, playing nothing. Refuses a directory with an undecided world, a
    completed spec, or a source tree other than the pinned one but for the files this mode and its connection cap
    touch (`prescreen.py`, `gate_events.py`); the spec names this finish (`finished_by`)."""
    from . import gate_cli as g
    from . import gate_events as ge
    from .events import store
    from .provenance import sha256_file, source_fingerprint

    spec = json.loads((out / "spec.json").read_text())
    pins = spec["pins"]
    if spec.get("status") == "complete":
        raise ValueError(f"{out} is complete; nothing to finish")
    if sha256_file(str(registry)) != pins["source_registry"]["sha256"]:
        raise ValueError(f"{registry.name}: not the pinned source registry")
    v3 = load_registry(registry)
    cands = v4_candidates(v3, splits=pins["splits"], sizes=pins["sizes"], families=pins["families"] or None,
                          regimes=pins["regimes"], max_worlds=pins["max_worlds"])
    if [e.id for e, _, _ in cands] != pins["worlds"]:
        raise ValueError("the carried worlds are not the pinned list")
    ref_doc = None
    if pins["reference_selection"] is not None:
        if reference is None:
            raise ValueError("the run pins a reference selection: pass --reference")
        ref_doc, ref_sha = load_selection(reference)
        if ref_sha != pins["reference_selection"]:
            raise ValueError(f"{reference}: not the pinned reference")
    rows = g.read_rows(out / "episodes.csv")
    by: dict[str, list[EpisodeRow]] = {}
    for r in rows:
        by.setdefault(r.world, []).append(r)
    decisions = {}
    for e, c, _ in cands:
        dec, _stage = staged_decision(by.get(c.id, []), c.regime, V4_RULE, c.warmup_cycles)
        if dec is None:
            raise ValueError(f"{e.id} is undecided from the rows: resume the re-judging instead")
        decisions[e.id] = dec
    if g.read_failures(out):
        raise ValueError(f"{out} records contract failures: invalid, nothing to finish")
    ev = pins.get("events")
    events = None
    if ev is not None:
        events = {"dataset": ev["dataset"], "sizes": tuple(ev["sizes"]), "con": store.connect(memory=memory)}
        keep = ge.recorded_ids([{"world": r.world, "episode": r.episode, "subject": r.subject,
                                 "replicate": r.replicate, "size": r.size} for r in rows], ev["dataset"], ev["sizes"])
        ge.close_batch(out, events["con"], keep, log)
    spec["finished_by"] = {"mode": "rejudge-finish", "source": source_fingerprint(source_commit or None),
                           "duckdb_memory": memory,
                           "note": "the plays are the pinned run's; this finish writes the manifest, checks it and "
                                   "writes the selection with the same code as the run's tail"}
    return _finish_rejudge(out, spec, v3, cands, decisions, pins, ref_doc, events, pins["dry_run"],
                           pins["source"]["commit"] or "", log)


def recompute_rejudge(out: Path, *, reference: Path | None = None, registry: Path = REGISTRY_V3,
                      memory: str = MANIFEST_MEMORY) -> list[str]:
    """A finished re-judging rebuilt from its rows (add-gate-v4 2.1, the director's checks before intermediates go):
    the source registry by sha256, the carried worlds equal to the pinned list, every world decided from
    `episodes.csv` by `r10` in stages, the selection document rebuilt from the spec's own pins byte-equal to the locked
    `selection.json`; with recorded events, the dataset against its manifest and its episodes against the rows. Empty:
    MATCH. Plays nothing, writes nothing."""
    from . import gate_cli as g
    from . import gate_events as ge
    from .provenance import sha256_file

    spec = json.loads((out / "spec.json").read_text())
    pins = spec["pins"]
    problems = []
    if sha256_file(str(registry)) != pins["source_registry"]["sha256"]:
        problems.append(f"{registry.name}: not the pinned source registry")
        return problems
    v3 = load_registry(registry)
    cands = v4_candidates(v3, splits=pins["splits"], sizes=pins["sizes"], families=pins["families"] or None,
                          regimes=pins["regimes"], max_worlds=pins["max_worlds"])
    if [e.id for e, _, _ in cands] != pins["worlds"]:
        problems.append("the carried worlds are not the pinned list")
    ref_doc = None
    if pins["reference_selection"] is not None:
        if reference is None:
            return problems + ["the run pins a reference selection: pass --reference"]
        ref_doc, ref_sha = load_selection(reference)
        if ref_sha != pins["reference_selection"]:
            return problems + [f"{reference}: not the pinned reference {pins['reference_selection'][:12]}"]
    rows = g.read_rows(out / "episodes.csv")
    by: dict[str, list[EpisodeRow]] = {}
    for r in rows:
        by.setdefault(r.world, []).append(r)
    decisions = {}
    for e, c, _ in cands:
        dec, _stage = staged_decision(by.get(c.id, []), c.regime, V4_RULE, c.warmup_cycles)
        if dec is None:
            problems.append(f"{e.id}: undecided from the rows")
        else:
            decisions[e.id] = dec
    if problems:
        return problems
    doc = rejudge_doc(v3, cands, decisions, pins, ref_doc)
    text = (json.dumps(doc, indent=1, sort_keys=True) + "\n").encode()
    lock = json.loads((out / LOCK_FILE).read_text())["selection_sha256"]
    if sha256_bytes(text) != lock or (out / SELECTION_FILE).read_bytes() != text:
        problems.append(f"the selection rebuilt from the rows ({sha256_bytes(text)[:12]}) is not the locked {lock[:12]}")
    ev = pins.get("events")
    if ev is not None:
        from .events import store

        con = store.connect(memory=memory)  # the manifest's file hashes need more than the 400 MB default (EXP-0180)
        problems += [f"dataset: {x}" for x in ge.verify(out, con)]
        problems += [f"dataset: {x}" for x in ge.missing_episodes(
            out, con, [{"world": r.world, "episode": r.episode, "subject": r.subject, "replicate": r.replicate,
                        "size": r.size} for r in rows], ev["dataset"], ev["sizes"])]
        small = sorted((r for r in rows if r.size == min(ev["sizes"])), key=lambda r: (r.world, r.episode, r.subject,
                                                                                       r.replicate))
        if small and not problems:  # one episode replayed exactly from its Parquet tables (the first in key order)
            from .events import record

            first = small[0]
            eid = record.episode_id(ev["dataset"], ge.job_key_text({"world": first.world, "episode": first.episode,
                                                                     "subject": first.subject,
                                                                     "replicate": first.replicate}))
            problems += [f"dataset: {x}" for x in ge.replay_problems(out, con, eid)]
    return problems


def write_draft_v4(selection: Path | None, out: Path, *, registry: Path = REGISTRY_V3,
                   allow_dry_run: bool = False) -> str:
    """The v4 draft (`registry.draft_worlds_v4`) from registry v3 and, when given, a locked v4 re-judging of it. D2's
    draft (`dca6058b…`), retired by add-gate-v4 ruling 17: set v4 is drafted from `ws_heavy`
    (`prescreen_v4 --mode draft`, `registry.REGISTRY_V4_DRAFT`)."""
    v3 = load_registry(registry)
    if selection is None:
        reg = draft_worlds_v4(v3)
    else:
        doc, digest = load_selection(selection)
        if doc.get("format") != V4_FORMAT:
            raise ValueError(f"{selection} is not a v4 re-judging ({doc.get('format')!r})")
        if doc["pins"]["dry_run"] and not allow_dry_run:
            raise ValueError(f"{selection} is a dry run's selection; the v4 draft is built from a real one")
        if doc["source_registry"] != v3.version:
            raise ValueError(f"{selection} re-judged registry {doc['source_registry'][:12]}, not {v3.version[:12]}")
        reg = draft_worlds_v4(v3, doc, digest)
    out.write_text(reg.to_json())
    return reg.version


def _exit_marker(out: Path | None, mode: str, code: int, error: str = "") -> None:
    if out is None:
        return
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{mode}.exit.tmp"
    tmp.write_text(json.dumps({"format": "gate-v3-prescreen-exit-v1", "exit_code": code, "error": error,
                               "time": datetime.now(timezone.utc).isoformat()}) + "\n")
    tmp.replace(out / f"{mode}.exit")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("run", "draft", "widen", "rejudge", "rejudge-recompute", "rejudge-finish",
                                       "draft-v4"), default="run")
    ap.add_argument("--out-dir", help="run: the pre-screen directory")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--source-commit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--sizes", default="12,42")
    ap.add_argument("--families")
    ap.add_argument("--regimes", default=",".join(REGIMES))
    ap.add_argument("--scale", type=int, default=1, help="dry run: gate counts divided by this, at least 1")
    ap.add_argument("--rule", choices=sorted(V3_RULES), default=DEFAULT_RULE,
                    help="run: the keep rule (r10 = R10 ruling 3, the default; r9 = EXP-0149 / EXP-0150 as run)")
    ap.add_argument("--selection", help="draft: a locked selection.json")
    ap.add_argument("--out", help="draft: the registry file to write")
    ap.add_argument("--allow-dry-run-selection", action="store_true", help="draft: tests and dry runs only")
    ap.add_argument("--max-worlds", type=int, help="rejudge dry run: each cell's first n worlds")
    ap.add_argument("--reference", help="rejudge: EXP-0153's locked selection.json, reported beside each cell")
    ap.add_argument("--record-events", action="store_true",
                    help="rejudge: record the event record of the plays at --event-sizes (gate_events)")
    ap.add_argument("--event-sizes", default="12,42", help="rejudge: the sizes whose plays record")
    ap.add_argument("--dataset", help="rejudge: the event dataset's name (default: the out directory's)")
    ap.add_argument("--duckdb-memory", default=MANIFEST_MEMORY,
                    help="rejudge-finish / rejudge-recompute: DuckDB's memory cap")
    a = ap.parse_args(argv)
    if a.mode == "draft-v4":
        if not a.out:
            ap.error("--mode draft-v4 needs --out (and --selection for a draft from a re-judging)")
        try:
            print(write_draft_v4(Path(a.selection) if a.selection else None, Path(a.out),
                                 allow_dry_run=a.allow_dry_run_selection))
        except ValueError as exc:
            print(f"[prescreen] refused: {exc}", file=sys.stderr)
            return 2
        return 0
    if a.mode == "draft":
        if not a.selection or not a.out:
            ap.error("--mode draft needs --selection and --out")
        try:
            print(write_draft(Path(a.selection), Path(a.out), allow_dry_run=a.allow_dry_run_selection))
        except ValueError as exc:
            print(f"[prescreen] refused: {exc}", file=sys.stderr)
            return 2
        return 0
    if not a.out_dir:
        ap.error("--mode run needs --out-dir")
    out = Path(a.out_dir)
    if a.mode == "rejudge-finish":
        try:
            code = finish_rejudge(out, reference=Path(a.reference) if a.reference else None,
                                  source_commit=a.source_commit or "",
                                  memory=a.duckdb_memory)
        except ValueError as exc:
            print(f"[prescreen] refused: {exc}", file=sys.stderr)
            _exit_marker(out, "finish", 2, str(exc))
            return 2
        _exit_marker(out, "finish", code)
        return code
    if a.mode == "rejudge-recompute":
        bad = recompute_rejudge(out, reference=Path(a.reference) if a.reference else None, memory=a.duckdb_memory)
        print("[prescreen] rejudge recompute " + ("MATCH" if not bad else "MISMATCH: " + "; ".join(bad[:5])))
        _exit_marker(out, "recompute", 0 if not bad else 2, "; ".join(bad[:5]))
        return 0 if not bad else 2
    if a.mode == "rejudge":
        try:
            code = rejudge(out, workers=a.workers, horizon=a.horizon, source_commit=a.source_commit,
                           dry_run=a.dry_run, splits=a.splits.split(","), sizes=[int(x) for x in a.sizes.split(",")],
                           families=a.families.split(",") if a.families else None, regimes=a.regimes.split(","),
                           max_worlds=a.max_worlds, reference=Path(a.reference) if a.reference else None,
                           record_events=a.record_events,
                           event_sizes=[int(x) for x in a.event_sizes.split(",")], dataset=a.dataset)
        except ValueError as exc:
            print(f"[prescreen] refused: {exc}", file=sys.stderr)
            _exit_marker(out, "rejudge", 2, str(exc))
            return 2
        except Exception:  # noqa: BLE001 - the watchdog needs a marker
            _exit_marker(out, "rejudge", 1, traceback.format_exc()[-2000:])
            raise
        _exit_marker(out, "rejudge", code)
        return code
    if a.mode == "widen":
        try:
            code = widen(out, workers=a.workers, source_commit=a.source_commit)
        except ValueError as exc:
            print(f"[prescreen] refused: {exc}", file=sys.stderr)
            _exit_marker(out, "widen", 2, str(exc))
            return 2
        except Exception:  # noqa: BLE001 - the watchdog needs a marker
            _exit_marker(out, "widen", 1, traceback.format_exc()[-2000:])
            raise
        _exit_marker(out, "widen", code)
        return code
    try:
        code = run(out, workers=a.workers, horizon=a.horizon, source_commit=a.source_commit, dry_run=a.dry_run,
                   splits=a.splits.split(","), sizes=[int(x) for x in a.sizes.split(",")],
                   families=a.families.split(",") if a.families else None, regimes=a.regimes.split(","),
                   scale=a.scale, rule=a.rule)
    except ValueError as exc:
        print(f"[prescreen] refused: {exc}", file=sys.stderr)
        _exit_marker(out, "run", 2, str(exc))
        return 2
    except Exception:  # noqa: BLE001 - the watchdog needs a marker
        _exit_marker(out, "run", 1, traceback.format_exc()[-2000:])
        raise
    _exit_marker(out, "run", code)
    return code


if __name__ == "__main__":
    sys.exit(main())
