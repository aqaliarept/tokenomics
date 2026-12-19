"""add-gate-v4 D12 / ruling 16, tasks 8.1 / 8.2: the pre-screen of `ws_heavy`, keep rule `r11` under W = 30.

**Candidates** (`gate_v4_worlds`, the leaf module): per (split, size, regime) the draws of the cell's own stream
(`select_stream`, a Latin hypercube of `SELECT_POOL` rows over the atlas lever distribution with k_c and m_q
log-uniform on [13.6 / 8, 8] and the capacity scale on [0.25, 0.5]), in draw order, kept as candidates when the load
k_c x m_q is above 13.6 and the draw is not excluded (a shared seed). Calm worlds have no shocks and the sampler's
demand pattern; shocked worlds are `drift` under `shocks-i`. Fresh streams: none of the corner read's worlds
(EXP-0187) is drawn again. Each candidate's tightness ρ is recorded, never a filter.

**Keep rule `r11`** (`prescreen.R11`): `k5_rf5x_nocap` x `makeable_split` (R 1) then `k5_rf5x` x `random` (R 2), on
3 selection episode seeds, under the set's rule values (`registry.V4_HEAVY_RULES`: D1's with the family's accept
slots) and W = 30, through the gate's job runner. A candidate is kept when neither member dies and the best member's
fill of the orders placed after W (the mean over the 3 episodes, replicate means) lies in [0.50, 0.93) calm or
[0.50, 0.88) shocked. Read in stages as `r10` (`prescreen.staged_decision` with W): the second member plays only when
the first neither died nor reached the line.

**Filling** (`prescreen.FamilyCell`): v3's gate counts per split, size and regime (`registry.R9_GATE_COUNTS`), then
`RESERVES[size]` reserves (2 a cell), from at most 8 x (gates + reserves) candidates per cell in waves of 2 x still needed; a cell
that cannot be filled is reported short, never forced; calm >= 2 x shocked per split and size (shocked gates trimmed
to reserves, R9 ruling 11). **Each kept world records whether its best member is still rising** (its fill of the orders
placed in cycles 76-100 above that of cycles 31-50 by more than 0.05, `fill_by_placement_v2.sql` over the recorded
episodes of that member), at 12 producers where events are recorded; at 42 `null` (not recorded).

**Events** on every 12-producer play (`gate_events`); the dataset is checked (verify, rows = episodes) before the lock.

**Timing and size:** the run plays every member on the first `N_TIMING` candidates of each cell (rows kept for the
read), takes each (size, member)'s mean seconds a play, and prices the read from EXP-0187's keep and first-stage drop
shares (`PRIOR`, pinned) with a wave overshoot: an estimate over `ALLOWANCE` (18: D12's 15, raised by the superviser
under rebuild ruling 36) stops the run (exit 3, `sizes.json`).

**Lock:** `selection.json` + `selection_lock.json` (sha256), written once; `--mode recompute` rebuilds the selection
from `episodes.csv` and the dataset and must equal the lock (MATCH 0 / MISMATCH 2); `--mode draft` builds the v4 draft
(`registry.draft_worlds_v4_heavy`) from a locked real selection."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import gate_v4_worlds as V
from .gate import CALM, REGIMES, SHOCKED, EpisodeRow
from .prescreen import (DEATH, FLOOR_DROP, KEEP, LINE, LOCK_FILE, MIN_BATCH, R11, SELECTION_FILE, Draw, FamilyCell,
                        load_selection, selection_jobs, sha256_bytes, staged_decision)
from .registry import (GATE, R9_GATE_COUNTS, R9_RESERVES, REGISTRY_V3, RULE_FIELDS, V4_HEAVY_RULES, V4_HEAVY_WARMUP,
                       WORLD_SPACE_GENERATOR, WS_HEAVY, WorldEntry, _rho, draft_worlds_v4_heavy, load_registry,
                       slots_for)

DRIVER = "tokenomics.eval.prescreen_v4"
FORMAT = "gate-v4-heavy-selection-v1"
RULE = R11.name
WARMUP = V4_HEAVY_WARMUP
SPLITS = V.SELECT_SPLITS
SIZES = V.HEAVY_SIZES
EVENT_SIZES = (12,)  # the director: events on the 12-producer plays
BLOCKS = ((31, 50), (76, 100))
RISE = 0.05
UNITS_QUERY = Path(__file__).parent / "events" / "analyses" / "fill_by_placement_v2.sql"  # named literally
MANIFEST_MEMORY = "2GB"
N_TIMING = 2  # candidates per cell played with every member first (the timing step)
# EXP-0187 above load 13.6 (r11's two members, one episode): (keep share, first-stage drop share) per (size, regime)
PRIOR = {(12, CALM): (0.24, 0.64), (12, SHOCKED): (0.21, 0.76), (42, CALM): (0.33, 0.44), (42, SHOCKED): (0.50, 0.42)}
OVERSHOOT = 1.2  # a last wave of 2 x still needed plays past the fill
# allowance 18: D12's 15, raised by the superviser under rebuild ruling 36 (up to 20% over the room)
ALLOWANCE, STOP_FACTOR, MARGIN = 18.0, 1.5, 1.2
# reserves a cell fills after its gates, by size (one constant: D12's reading of v3's counts is the director's;
# v3 held 2 per family, so 2 a cell at 12 and 4 at 42 with its two families)
RESERVES = {12: R9_RESERVES, 42: R9_RESERVES}
SETUP_S, TAIL_S = 420.0, 1200.0
VCPU = {"ccx23": 4, "ccx33": 8, "ccx43": 16, "ccx53": 32}


# --- candidates ---


def point_of(split: str, size: int, regime: str, index: int) -> Any:
    return V.select_pool(split, size, regime)[index]


def draws(split: str, size: int, regime: str, limit: int | None = None) -> list[Draw]:
    """The cell's candidates in draw order (`limit`: the first n, the budget), with their tightness recorded."""
    pts = V.select_candidates(split, size, regime)
    pts = pts[:limit] if limit is not None else pts
    return [Draw(p.index, p.seed, p.levers.choice, _rho(p.config()), k) for k, p in enumerate(pts)]


def candidate_id(split: str, size: int, regime: str, k: int) -> str:
    return f"pre4-{split[:3]}-{WS_HEAVY}-{size}-{regime}-c{k:03d}"


def candidate_entry(split: str, size: int, regime: str, d: Draw) -> WorldEntry:
    """The candidate as a world the gate's job runner plays, with its selection episode seeds, the set's rule values
    and W."""
    from .shock_profiles import SHOCKS_I

    p = point_of(split, size, regime, d.index)
    params: dict = {"producers": size, "levers": p.levers.to_dict(), "shock_window": list(p.shock_window)}
    if regime == SHOCKED:
        params["shock_profile"] = SHOCKS_I
    return WorldEntry(
        id=candidate_id(split, size, regime, d.candidate),  # type: ignore[arg-type]
        split=split, family=WS_HEAVY, size=size, regime=regime, world_seed=p.seed,
        episode_seeds=V.selection_seeds(p), generator={"generator": WORLD_SPACE_GENERATOR, "params": params},
        status=GATE, warmup_cycles=WARMUP,
        **{f: V4_HEAVY_RULES.get(f) for f in RULE_FIELDS if f != "accept_slots"},  # type: ignore[arg-type]
        accept_slots=slots_for(V4_HEAVY_RULES["accept_slots"], size))  # type: ignore[arg-type]


def plan(splits: Sequence[str], sizes: Sequence[int], regimes: Sequence[str], scale: int,
         max_candidates: int | None = None) -> list[FamilyCell]:
    """One cell per (split, size, regime): v3's gate counts (a dry run's `scale` keeps calm at twice shocked), the
    rule's first-pass budget of 8 x (gates + reserves), its candidates up to that budget."""
    out = []
    for split in splits:
        for size in sizes:
            shocked = max(1, R9_GATE_COUNTS[split][size][SHOCKED] // scale)
            counts = {SHOCKED: shocked, CALM: max(2 * shocked, R9_GATE_COUNTS[split][size][CALM] // scale)}
            for regime in regimes:
                budget = R11.budget_factor * (counts[regime] + RESERVES[size])
                if max_candidates is not None:  # a dry run's cap (the budget then holds those only)
                    budget = min(budget, max_candidates)
                out.append(FamilyCell(split, WS_HEAVY, size, regime, counts[regime],
                                      draws(split, size, regime, budget), budget_factor=R11.budget_factor,
                                      base_budget=budget if max_candidates is not None else None,
                                      reserves=RESERVES[size]))
    return out


def judge_stage(rows: Sequence[EpisodeRow], regime: str) -> tuple[dict | None, int]:
    return staged_decision(rows, regime, RULE, WARMUP)


# --- play ---


def _rows_by_world(out: Path) -> tuple[list[EpisodeRow], dict[str, list[EpisodeRow]]]:
    from . import gate_cli as g

    episodes = out / "episodes.csv"
    rows = g.read_rows(episodes) if episodes.exists() and episodes.stat().st_size else []
    by: dict[str, list[EpisodeRow]] = {}
    for r in rows:
        by.setdefault(r.world, []).append(r)
    return rows, by


def _close(out: Path, events: Mapping[str, Any], log: Callable[[str], None]) -> None:
    from . import gate_cli as g
    from . import gate_events as ge

    episodes = out / "episodes.csv"
    rows = g.read_rows(episodes) if episodes.exists() and episodes.stat().st_size else []
    done = [{"world": r.world, "episode": r.episode, "subject": r.subject, "replicate": r.replicate, "size": r.size}
            for r in rows]  # a batch a crash left unmerged: only the episodes with rows
    ge.close_batch(out, events["con"], ge.recorded_ids(done, events["dataset"], events["sizes"]), log)


def _run_jobs(out: Path, spec: dict, jobs: list[dict], horizon: int, workers: int,
              run_job_fn: Callable[[dict], dict[str, str]], events: Mapping[str, Any] | None,
              log: Callable[[str], None]) -> bool:
    """One wave of jobs (events marked at the recorded sizes, the wave's episodes closed after); False on a contract
    failure (the spec is marked invalid)."""
    from . import gate_cli as g
    from . import gate_events as ge

    rows, _ = _rows_by_world(out)
    if events is not None:
        jobs = ge.mark_jobs(jobs, out, events["dataset"], events["sizes"])
    keys = {g.job_key(j["world"], j["episode"], j["subject"], j["replicate"]) for j in jobs}
    g._execute(out, spec, rows, jobs, keys, workers, (horizon, None, None), run_job_fn, log)
    if events is not None:
        _close(out, events, log)
    if g.read_failures(out):
        spec["status"] = g.INVALID
        spec["result"] = {"status": g.INVALID, "contract_failures": len(g.read_failures(out))}
        g._write_spec(out, spec)
        log(f"[prescreen_v4] {len(g.read_failures(out))} contract failure(s): invalid")
        return False
    return True


def decide(cells: Sequence[FamilyCell], by: Mapping[str, list[EpisodeRow]]) -> dict[str, int]:
    """Every candidate whose rows decide it gets its decision; the stage each undecided one plays next."""
    stage: dict[str, int] = {}
    for c in cells:
        for d in c.candidates:
            if d.candidate in c.decisions:
                continue
            cid = candidate_id(c.split, c.size, c.regime, d.candidate)  # type: ignore[arg-type]
            dec, stage[cid] = judge_stage(by.get(cid, []), c.regime)
            if dec is not None:
                c.decisions[d.candidate] = dec  # type: ignore[index]
    return stage


def timing_jobs(cells: Sequence[FamilyCell]) -> list[dict]:
    """Every member's jobs on each cell's first `N_TIMING` candidates (all stages, so both members are timed)."""
    out = []
    for c in cells:
        for d in c.candidates[:N_TIMING]:
            out += selection_jobs(candidate_entry(c.split, c.size, c.regime, d), RULE)
    return out


def size_plan(cells: Sequence[FamilyCell], seconds: Sequence[Mapping[str, str]], type_: str = "ccx33") -> dict:
    """Each (size, member)'s mean seconds a play from the timing rows; per cell the expected candidates (gates +
    reserves over the prior keep share) at the staged cost (3 plays of the first member, then 6 of the second on the
    share the first does not drop), x OVERSHOOT; wall = max(CPU-s / workers, the longest play) x MARGIN + setup + tail.
    An estimate over ALLOWANCE stops (exit 3)."""
    w = VCPU[type_]
    first, second = R11.member_ids
    per: dict[tuple[int, str], list[float]] = {}
    for r in seconds:
        per.setdefault((int(r["size"]), r["subject"]), []).append(float(r["seconds"]))
    mean = {k: statistics.fmean(v) for k, v in per.items()}
    cpu, rows, timing_extra = 0.0, [], 0.0
    for c in cells:
        keep, drop = PRIOR[(c.size, c.regime)]
        n = min(c.budget, (c.target + c.reserves) / keep)
        a, b = mean.get((c.size, first)), mean.get((c.size, second))
        if a is None or b is None:
            return {"run": False, "why": f"no timing seconds for size {c.size}", "seconds": {f"{k[0]}|{k[1]}": v
                                                                                          for k, v in mean.items()}}
        each = 3 * a + (1 - drop) * 6 * b
        extra = min(N_TIMING, len(c.candidates)) * drop * 6 * b  # the timing step plays the second member regardless
        cpu += n * each * OVERSHOOT + extra
        timing_extra += extra
        rows.append({"split": c.split, "size": c.size, "regime": c.regime, "target": c.target, "expected": n,
                     "seconds_each": each})
    longest = max((float(r["seconds"]) for r in seconds), default=0.0)
    wall = max(cpu / w, longest) * MARGIN + SETUP_S + TAIL_S
    est = wall * w / 3600
    return {"run": est <= ALLOWANCE, "type": type_, "workers": w, "cpu_s": round(cpu, 1), "wall_s": round(wall, 1),
            "estimate_vcpu_h": round(est, 3), "stop_vcpu_h": round(STOP_FACTOR * est, 3), "tail_s": TAIL_S,
            "timing_extra_s": round(timing_extra, 1),
            "allowance": ALLOWANCE, "seconds": {f"{k[0]}|{k[1]}": round(v, 3) for k, v in mean.items()},
            "cells": rows, "prior": {f"{k[0]}|{k[1]}": v for k, v in PRIOR.items()}, "overshoot": OVERSHOOT}


def _seconds(out: Path) -> list[dict[str, str]]:
    from . import gate_cli as g

    p = out / g.JOB_SECONDS_FILE
    if not p.exists():
        return []
    with p.open(newline="") as fh:
        return list(csv.DictReader(fh))


# --- the selection ---


def block_rows(con: Any) -> dict[int, dict[int, tuple[float, float]]]:
    out: dict[int, dict[int, tuple[float, float]]] = {}
    for eid, placed, ordered, units in con.execute(
            f"SELECT episode_id, placed, ordered, units FROM ({UNITS_QUERY.read_text()})").fetchall():
        out.setdefault(int(eid), {})[int(placed)] = (float(ordered), float(units))
    return out


def rising(c: FamilyCell, d: Draw, by: Mapping[str, list[EpisodeRow]], blocks: Mapping[int, Mapping[int, tuple]],
           dataset: str) -> dict:
    """The kept world's best member's fill by block after W over its recorded episodes (every episode and
    replicate pooled), and whether it is still rising; at an unrecorded size `rising` is None."""
    from . import gate_events as ge
    from .events import record

    dec = c.decisions[d.candidate]  # type: ignore[index]
    order = R11.member_ids  # ties to the first member, as `gate.episode_bests` and the probe (the review)
    best = max(dec["fills"], key=lambda m: (dec["fills"][m], -order.index(m)))
    if c.size not in EVENT_SIZES:
        return {"best_member": best, "rising": None, "blocks": None}
    cid = candidate_id(c.split, c.size, c.regime, d.candidate)  # type: ignore[arg-type]
    eids = [record.episode_id(dataset, ge.job_key_text({"world": r.world, "episode": r.episode, "subject": r.subject,
                                                       "replicate": r.replicate}))
            for r in by.get(cid, []) if r.subject == best]
    fills = []
    for lo, hi in BLOCKS:
        o = sum(v[0] for e in eids for cyc, v in blocks.get(e, {}).items() if lo <= cyc <= hi)
        u = sum(v[1] for e in eids for cyc, v in blocks.get(e, {}).items() if lo <= cyc <= hi)
        fills.append(u / o if o else None)
    up = None if None in fills else fills[1] > fills[0] + RISE  # type: ignore[operator]
    return {"best_member": best, "rising": up, "blocks": fills}


def trim(cells: list[dict]) -> list[dict]:
    """R9 ruling 11 per (split, size): the latest shocked gates are trimmed while calm < 2 x shocked and become the
    first reserves of their cell, in draw order; a calm cell keeping fewer than half its count is flagged short."""
    short = []
    by: dict[tuple[str, int], dict[str, dict]] = {}
    for c in cells:
        by.setdefault((c["split"], c["size"]), {})[c["regime"]] = c
    for (split, size), rs in sorted(by.items()):
        calm, shocked = rs.get(CALM), rs.get(SHOCKED)
        n_calm = len(calm["gates"]) if calm else 0
        while shocked is not None and 2 * len(shocked["gates"]) > n_calm:
            shocked["reserves"].insert(0, shocked["gates"].pop())
            shocked["trimmed"] += 1
        if shocked is not None:  # the trimmed worlds in draw order, ahead of the cell's other reserves (as v3)
            k = shocked["trimmed"]
            shocked["reserves"][:k] = sorted(shocked["reserves"][:k], key=lambda x: x["index"])
        for c in (calm, shocked):  # the shortfalls as they stand after the trim (the review)
            if c is not None:
                c["short_gates"] = c["target_gates"] - len(c["gates"])
                c["short_reserves"] = max(0, c["target_reserves"] - len(c["reserves"]))
        if calm is not None and 2 * n_calm < calm["target_gates"]:
            short.append({"split": split, "size": size, "regime": CALM, "kept": n_calm, "count": calm["target_gates"]})
            calm["short"] = True
    return short


def selection_doc(cells: Sequence[FamilyCell], by: Mapping[str, list[EpisodeRow]],
                  blocks: Mapping[int, Mapping[int, tuple]], pins: Mapping) -> dict:
    out = []
    for c in cells:
        kept, used = c.kept(), c.used()

        def item(d: Draw) -> dict:
            p = point_of(c.split, c.size, c.regime, d.index)
            return {"candidate": d.candidate, "index": d.index, "seed": d.seed, "choice": d.choice, "rho": d.rho,
                    "load": V.load_of(p), "capacity_scale": p.levers.capacity_scale, "pattern": p.levers.pattern,
                    **c.decisions[d.candidate],  # type: ignore[index]
                    **rising(c, d, by, blocks, pins["events"]["dataset"])}

        gates, reserves = kept[:c.target], kept[c.target:c.target + c.reserves]
        out.append({"split": c.split, "family": WS_HEAVY, "size": c.size, "regime": c.regime,
                    "target_gates": c.target, "target_reserves": c.reserves, "budget": c.budget,
                    "candidates_used": len(used),
                    "decided": {r: sum(c.decisions[d.candidate]["decision"] == r for d in used)  # type: ignore[index]
                                for r in (KEEP, LINE, FLOOR_DROP, DEATH)},
                    "gates": [item(d) for d in gates], "reserves": [item(d) for d in reserves],
                    "short_gates": c.target - len(gates), "short_reserves": c.reserves - len(reserves),
                    "trimmed": 0, "short": False})
    short = trim(out)
    return {"format": FORMAT, "pins": dict(pins), "cells": out, "short": short}


def shortfalls(doc: Mapping) -> list[str]:
    out = [f"{c['split']}/{c['size']}/{c['regime']}: {c['short_gates']} gate(s), {c['short_reserves']} reserve(s) "
           f"short" for c in doc["cells"] if c["short_gates"] or c["short_reserves"]]
    return out + [f"{c['split']}/{c['size']}/calm SHORT: kept {c['kept']} of {c['count']}" for c in doc["short"]]


def cell_report(cells: Sequence[FamilyCell]) -> list[dict]:
    out = []
    for c in cells:
        read = [d for d in c.candidates if d.candidate in c.decisions]
        kept = sum(c.decisions[d.candidate]["decision"] == KEEP for d in read)  # type: ignore[index]
        out.append({"split": c.split, "size": c.size, "regime": c.regime, "target": c.target, "budget": c.budget,
                    "read": len(read), "kept": kept, "keep_rate": kept / len(read) if read else None,
                    "staged_stops": sum(bool(c.decisions[d.candidate].get("staged_stop"))  # type: ignore[index]
                                        for d in read)})
    return out


# --- the run ---


def pins_of(*, horizon: int, dry_run: bool, splits: Sequence[str], sizes: Sequence[int], regimes: Sequence[str],
            scale: int, dataset: str, source: Mapping[str, Any], max_candidates: int | None = None) -> dict:
    return {"driver": DRIVER, "format": FORMAT, "keep_rule": RULE, "members": list(R11.member_ids),
            "replicates": {f"{p}/{o}": n for p, o, n in R11.members}, "survivors": list(R11.survivors),
            "budget_factor": R11.budget_factor, "evaluation": "staged", "warmup_cycles": WARMUP,
            "horizon": horizon, "dry_run": dry_run, "splits": list(splits), "sizes": list(sizes),
            "regimes": list(regimes), "scale": scale, "max_candidates": max_candidates, "pool": V.SELECT_POOL, "load_min": V.SELECT_LOAD_MIN,
            "ranges": {k: [r.lo, r.hi] for k, r in V.SELECT_RANGES.items()}, "excluded": sorted(
                list(x) for x in V.excluded_draws()), "reserves": {str(k): v for k, v in RESERVES.items()}, "selection_episodes": V.SELECT_EPISODES,
            "lines": {CALM: 0.93, SHOCKED: 0.88}, "fill_floor": 0.50,
            "rules": {f: ({str(k): list(v) for k, v in V4_HEAVY_RULES[f].items()} if f == "accept_slots"  # type: ignore
                          else V4_HEAVY_RULES[f]) for f in RULE_FIELDS},
            "events": {"dataset": dataset, "sizes": list(EVENT_SIZES)},
            "source": {"tree_sha256": source["tree_sha256"], "commit": source["commit"]}}


def run(out: Path, *, workers: int, horizon: int = 100, source_commit: str | None = None, dry_run: bool = False,
        splits: Sequence[str] = SPLITS, sizes: Sequence[int] = SIZES, regimes: Sequence[str] = REGIMES,
        scale: int = 1, dataset: str | None = None, type_: str = "ccx33", max_candidates: int | None = None,
        run_job_fn: Callable[[dict], dict[str, str]] | None = None, log: Callable[[str], None] = print) -> int:
    """The pre-screen. 0 = selection locked, 2 = invalid (contract failures or a dataset problem), 3 = no run (the size
    step)."""
    from . import gate_cli as g
    from .events import store
    from .provenance import source_fingerprint

    if not dry_run and (horizon != 100 or tuple(splits) != SPLITS or tuple(sizes) != SIZES
                        or tuple(regimes) != REGIMES or scale != 1 or max_candidates is not None):
        raise ValueError("a real pre-screen plays every split, size and regime at horizon 100; filters need --dry-run")
    if not dry_run and (not source_commit or len(source_commit) != 40):
        raise ValueError("a real pre-screen needs a 40-hex --source-commit")
    dataset = dataset or out.name
    run_job_fn = run_job_fn or g.run_job_timed
    source = source_fingerprint(source_commit or None)
    pins = pins_of(horizon=horizon, dry_run=dry_run, splits=splits, sizes=sizes, regimes=regimes, scale=scale,
                   dataset=dataset, source=source, max_candidates=max_candidates)
    out.mkdir(parents=True, exist_ok=True)
    spec_path = out / "spec.json"
    old = json.loads(spec_path.read_text()) if spec_path.exists() else None
    if old is not None and old.get("pins") != pins:
        raise ValueError(f"{out} holds a pre-screen with other pins; refusing to resume")
    if (out / "episodes.csv").exists() and old is None:
        raise ValueError(f"{out}/episodes.csv exists without spec.json; refusing to resume")
    from .prescreen import selection_rosters

    spec = g._open_spec(out, old, workers, {
        "experiment": out.name, "driver": DRIVER, "mode": "prescreen", "kind": "dry-run" if dry_run else "prescreen",
        "pins": pins, "rosters": [r.payload() | {"content_hash": r.version} for r in selection_rosters(RULE)],
        "source": source, "host": {"machine": platform.machine(), "node": platform.node()}})
    g._write_spec(out, spec)
    g.ensure_failures_file(out)
    events = {"dataset": dataset, "sizes": EVENT_SIZES, "con": store.connect(memory=MANIFEST_MEMORY)}
    _close(out, events, log)  # a crash's unmerged batch first
    cells = plan(splits, sizes, regimes, scale, max_candidates)
    # the timing step: every member on each cell's first candidates, then the size
    t_jobs = timing_jobs(cells)
    log(f"[prescreen_v4] timing: {len(t_jobs)} jobs on {N_TIMING} candidates a cell")
    if not _run_jobs(out, spec, t_jobs, horizon, workers, run_job_fn, events, log):
        return 2
    t_keys = {g.job_key(j["world"], j["episode"], j["subject"], j["replicate"]) for j in t_jobs}
    secs = [r for r in _seconds(out)
            if g.job_key(r["world"], int(r["episode"]), r["subject"], int(r["replicate"])) in t_keys]
    sp = size_plan(cells, secs, type_)
    if dry_run:
        sp["run"] = True
    tmp = out / "sizes.json.tmp"
    tmp.write_text(json.dumps(sp, indent=2, sort_keys=True) + "\n")
    tmp.replace(out / "sizes.json")
    if not sp["run"]:
        log(f"[prescreen_v4] no run: estimate {sp.get('estimate_vcpu_h')} over {ALLOWANCE} ({sp.get('why', '')})")
        return 3
    log(f"[prescreen_v4] estimate {sp['estimate_vcpu_h']} vCPU-h, stop {sp['stop_vcpu_h']}")
    wave = 0
    while True:
        _, by = _rows_by_world(out)
        stage = decide(cells, by)
        batch = [(c, d) for c in cells for d in c.next_batch()]
        if not batch:
            break
        wave += 1
        jobs = []
        for c, d in batch:
            e = candidate_entry(c.split, c.size, c.regime, d)
            jobs += selection_jobs(e, RULE, stage.get(e.id, 0))
        log(f"[prescreen_v4] wave {wave}: {len(batch)} candidates, {len(jobs)} jobs")
        if not _run_jobs(out, spec, jobs, horizon, workers, run_job_fn, events, log):
            return 2
    return finish(out, spec, cells, pins, events, log)


def finish(out: Path, spec: dict, cells: Sequence[FamilyCell], pins: Mapping, events: Mapping[str, Any],
           log: Callable[[str], None]) -> int:
    """The dataset closed and checked, the selection written and locked (or checked against its lock)."""
    from . import gate_cli as g
    from . import gate_events as ge
    from .events import store

    con = events["con"]
    man = ge.finish(out, con, pins["source"]["commit"] or "", events["dataset"])
    rows, by = _rows_by_world(out)
    bad = ge.verify(out, con) + ge.missing_episodes(
        out, con, [{"world": r.world, "episode": r.episode, "subject": r.subject, "replicate": r.replicate,
                    "size": r.size} for r in rows], events["dataset"], events["sizes"])
    if bad:
        spec["status"] = g.INVALID
        spec["result"] = {"status": g.INVALID, "dataset_problems": bad[:20]}
        g._write_spec(out, spec)
        log(f"[prescreen_v4] dataset problems: {bad[:3]}")
        return 2
    store.attach_views(con, out / ge.EVENTS_DIR / "dataset")
    doc = selection_doc(cells, by, block_rows(con), pins)
    text = (json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n").encode()
    digest = sha256_bytes(text)
    lock = out / LOCK_FILE
    if lock.exists():
        locked = json.loads(lock.read_text())["selection_sha256"]
        if locked != digest:
            raise ValueError(f"{lock} locks selection {locked}, the rows give {digest}: refusing to overwrite")
    else:
        tmp = out / (SELECTION_FILE + ".tmp")
        tmp.write_bytes(text)
        tmp.replace(out / SELECTION_FILE)
        ltmp = lock.with_suffix(".tmp")
        ltmp.write_text(json.dumps({"format": FORMAT, "selection_sha256": digest, "dry_run": pins["dry_run"],
                                    "evaluation": "staged", "locked_at": datetime.now(timezone.utc).isoformat()},
                                   indent=1) + "\n")
        ltmp.replace(lock)
    short = shortfalls(doc)
    spec["status"] = "complete"
    spec["events"] = {"dataset": events["dataset"], "files": len(man.get("files", [])),
                      "manifest": "events/manifest.json"}
    spec["result"] = {"selection_sha256": digest, "short": short, "cells": cell_report(cells),
                      "note": "dry run: not a selection to draft from" if pins["dry_run"] else ""}
    g._write_spec(out, spec)
    log(f"[prescreen_v4] selection {digest} locked; short cells: {short or 'none'}")
    return 0


def recompute(out: Path, memory: str = MANIFEST_MEMORY) -> list[str]:
    """The selection rebuilt from `episodes.csv` and the dataset (decisions in stages, the rising flags from the
    query) byte-equal to the locked one; the dataset verified against its manifest and its episodes against the rows;
    one 12-producer episode replayed exactly. Empty: MATCH."""
    from . import gate_cli as g
    from . import gate_events as ge
    from .events import record, store

    spec = json.loads((out / "spec.json").read_text())
    pins = spec["pins"]
    cells = plan(pins["splits"], pins["sizes"], pins["regimes"], pins["scale"], pins["max_candidates"])
    rows, by = _rows_by_world(out)
    for _ in range(len(cells) + 1):  # decide in the run's order (a decided prefix fixes the next candidates)
        decide(cells, by)
    problems = []
    con = store.connect(memory=memory)
    problems += [f"dataset: {x}" for x in ge.verify(out, con)]
    problems += [f"dataset: {x}" for x in ge.missing_episodes(
        out, con, [{"world": r.world, "episode": r.episode, "subject": r.subject, "replicate": r.replicate,
                    "size": r.size} for r in rows], pins["events"]["dataset"], pins["events"]["sizes"])]
    if problems:
        return problems
    store.attach_views(con, out / ge.EVENTS_DIR / "dataset")
    doc = selection_doc(cells, by, block_rows(con), pins)
    text = (json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n").encode()
    lock = json.loads((out / LOCK_FILE).read_text())["selection_sha256"]
    if sha256_bytes(text) != lock or (out / SELECTION_FILE).read_bytes() != text:
        problems.append(f"the selection rebuilt from the rows ({sha256_bytes(text)[:12]}) is not the locked {lock[:12]}")
    small = sorted((r for r in rows if r.size in pins["events"]["sizes"]),
                   key=lambda r: (r.world, r.episode, r.subject, r.replicate))
    if small and not problems:
        f = small[0]
        eid = record.episode_id(pins["events"]["dataset"], ge.job_key_text(
            {"world": f.world, "episode": f.episode, "subject": f.subject, "replicate": f.replicate}))
        problems += [f"dataset: {x}" for x in ge.replay_problems(out, con, eid)]
    return problems


def write_draft(selection: Path, out: Path, *, registry: Path = REGISTRY_V3, allow_dry_run: bool = False) -> str:
    """The v4 draft from registry v3's guards and a locked `r11` selection."""
    doc, digest = load_selection(selection)
    if doc.get("format") != FORMAT:
        raise ValueError(f"{selection} is not a ws_heavy selection ({doc.get('format')!r})")
    if doc["pins"]["dry_run"] and not allow_dry_run:
        raise ValueError(f"{selection} is a dry run's selection; the v4 draft is built from a real one")
    reg = draft_worlds_v4_heavy(load_registry(registry), doc, digest)
    out.write_text(reg.to_json())
    return reg.version


def seed_problems() -> list[str]:
    """A seed of the selection streams another reserved source holds."""
    from ..train.order_es_worlds import every_reserved_seeds

    mine = V.select_seeds()
    return [f"{len(mine & s)} selection seeds held by {src}" for src, s in every_reserved_seeds().items()
            if src != V.SELECT_SOURCE and mine & s]


def _exit_marker(out: Path | None, mode: str, code: int, error: str = "") -> None:
    if out is None:
        return
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{mode}.exit.tmp"
    tmp.write_text(json.dumps({"format": "gate-v4-heavy-prescreen-exit-v1", "exit_code": code, "error": error[:2000],
                               "host": platform.node(), "time": datetime.now(timezone.utc).isoformat()}) + "\n")
    tmp.replace(out / f"{mode}.exit")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("run", "recompute", "draft", "seeds"), default="run")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--type", default="ccx33", choices=sorted(VCPU))
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--sizes", default=",".join(map(str, SIZES)))
    ap.add_argument("--regimes", default=",".join(REGIMES))
    ap.add_argument("--scale", type=int, default=1, help="dry run: gate counts divided by this (calm >= 2 x shocked)")
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--max-candidates", type=int, default=None, help="dry run: candidates a cell at most")
    ap.add_argument("--selection", default=None, help="draft: the locked selection.json")
    ap.add_argument("--out", default=None, help="draft: the draft registry's path")
    ap.add_argument("--allow-dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.mode == "seeds":
        bad = seed_problems()
        print("[prescreen_v4] seeds: " + ("free" if not bad else "; ".join(bad)))
        return 0 if not bad else 2
    if a.mode == "draft":
        if not a.selection or not a.out:
            ap.error("--mode draft needs --selection and --out")
        print("[prescreen_v4] draft " + write_draft(Path(a.selection), Path(a.out), allow_dry_run=a.allow_dry_run))
        return 0
    if not a.out_dir:
        ap.error("--out-dir is required")
    out = Path(a.out_dir)
    if a.mode == "recompute":
        bad = recompute(out)
        print("[prescreen_v4] recompute " + ("MATCH" if not bad else f"MISMATCH {bad[:3]}"))
        code = 0 if not bad else 2
        _exit_marker(out, "recompute", code, "; ".join(bad[:5]))
        return code
    try:
        if not a.dry_run:
            problems = seed_problems()
            if platform.machine() not in ("x86_64", "AMD64"):
                problems.append(f"a real run needs an x86 host, got {platform.machine()}")
            if problems:
                print("[prescreen_v4] refused: " + "; ".join(problems))
                _exit_marker(out, "run", 2, "; ".join(problems))
                return 2
        code = run(out, workers=a.workers, horizon=a.horizon, source_commit=a.source_commit or None,
                   dry_run=a.dry_run, splits=a.splits.split(","), sizes=[int(x) for x in a.sizes.split(",")],
                   regimes=a.regimes.split(","), scale=a.scale, dataset=a.dataset, type_=a.type,
                   max_candidates=a.max_candidates)
    except Exception as exc:  # noqa: BLE001 - the marker names it
        import traceback

        _exit_marker(out, "run", 1, traceback.format_exc()[-2000:])
        raise
    _exit_marker(out, "run", code)
    return code


if __name__ == "__main__":
    sys.exit(main())
