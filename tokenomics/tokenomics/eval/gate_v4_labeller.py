"""add-gate-v4 ruling 4, task 3.4: the labeller's level on the gate's own worlds (play only, no fit).

Does the labeller (the stage-B planner with level buying, `invest:utilg` + `q:level`, as EXP-0179 played it through
`rb_dagger_level.play_row(stack="labeller")`) reach the gate's margins on the v4 development gate worlds where the
rebuilt candidate `s6` did not (EXP-0181)? On EXP-0181's own world-episodes, so every row pairs with its rows and
its baseline A (the best of all the preview's members per world-episode):
- the labeller on the 12-producer shocked cell's 12 world-episodes (registry positions 3 to 5) and on the first played
  episode of each of the 11 worlds at 42;
- at 42, recorded replays of `k5_rf5x` x `random` (replicate 0) and `k5_rf5x_nocap` x `mww_keyed` on those 11
  episodes, each equal to its EXP-0181 row (neutrality), so the raw tier can be compared from the events.

**Job path.** The labeller's job is the gate world's entry (`worlds_v4_draft.json`) as the rebuild's teacher jobs
carry it (`spend_cutoff` turned to `spend_receipts` + `fund_use = asked` by `rb_receipts_v_read._with_signal`, `bound =
headroom`, accept slots 1,024/128/96 at 42 and none at 12, where the gate's default is unset); every play's
configuration must hash to the gate job's for the same entry, else a contract failure. `play_labeller` is
`rb_dagger_level.play_row`'s labeller branch, copied with this run's dataset (`rb_dagger_level` is pinned; a test holds
the copy equal and pins the original's source).

**Order and resumption.** Every job longest first by its expected seconds (the two `ws_wide` 42 shocked labeller plays
first; the cheap member replays and 12-producer plays fill the pool around the long ones). Each finished job's row goes to `rows.jsonl` and its recorded episode to the dataset at
once; a rerun on the same out-dir plays only what has no row. A guard kill leaves `plan.json` and the rows, so the
record names what was played. A cell with an unplayed episode reads `undefined`.

**Events.** Every play records (the labeller through `rb_record`, the members through `gate_events`) into one dataset;
after the plays `RAW_TIER_QUERY` and `LOST_QUERY` run over it.

**Reading (ruling 4, pre-stated in notes/3.4.md).** Per cell (12 shocked, 42 calm, 42 shocked): the labeller's ratio
to EXP-0181's baseline A on the same world-episodes (world = its played episodes' mean labeller units over their mean
baseline; cell = equal-weight mean over worlds): `teacher_clears` at or above the gate's margin (1.05 calm, 1.10
shocked) with no world below 1; else `teacher_short`; `undefined` with any planned episode unplayed. The 42 calm worlds
the candidate lost in EXP-0181 are read apart: the labeller against the member that set the baseline there."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

REPO = Path(__file__).resolve().parents[3]
# inputs, named literally (one per path)
REGISTRY = REPO / "experiments/EXP-0180-gate-v4-rejudge/artifacts/worlds_v4_draft.json"
EXP0181 = REPO / "experiments/EXP-0181-gate-v4-preview/artifacts"
EXP0181_EP12 = REPO / "experiments/EXP-0181-gate-v4-preview/artifacts/rep12/episodes.csv"
EXP0181_EP42 = REPO / "experiments/EXP-0181-gate-v4-preview/artifacts/rep42/episodes.csv"
EXP0181_SPEC12 = REPO / "experiments/EXP-0181-gate-v4-preview/artifacts/rep12/spec.json"
EXP0181_SPEC42 = REPO / "experiments/EXP-0181-gate-v4-preview/artifacts/rep42/spec.json"
ANALYSES = Path(__file__).resolve().parent / "events" / "analyses"
RAW_TIER_QUERY = ANALYSES / "raw_tier_bids_by_kind.sql"  # the director's query (ruling 4)
LOST_QUERY = ANALYSES / "lost_by_reason.sql"

HORIZON = 100
COMBO = "forecast|mean|5|0.5"  # EXP-0159's chosen combination (`rb_teacher_read.combination()`), EXP-0179's labeller
SIGNAL = "asked"
BOUND = "headroom"
SLOTS_42 = (1024, 128, 96)
LABELLER = "reference:labeller"
MEMBERS_42 = ("entity_planner_buyahead_k5_rf5_ex/random", "entity_planner_buyahead_k5_rf5_ex_nocap/mww_keyed")
MARGINS = {"calm": 1.05, "shocked": 1.10}
CELLS = ((12, "shocked"), (42, "calm"), (42, "shocked"))
# EXP-0166's own labeller-family plays at 42 (seconds per episode, `size82.PL_OWN`): the order of the 42 plays
SECONDS_42 = {("ws_loaded", "calm"): 273.2, ("ws_loaded", "shocked"): 640.1, ("ws_wide", "calm"): 1309.8,
              ("ws_wide", "shocked"): 2820.9}
ROWS = "rows.jsonl"
FAILURES = "failures.jsonl"
STAGING = "staging"


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


# --- jobs ---


def _grid(spec: Path) -> dict[str, Any]:
    return json.loads(spec.read_text())["pins"]["grid"]


def plan(horizon: int = HORIZON, limit: int | None = None, labeller_sizes: Sequence[int] = (12, 42)) -> list[dict]:
    """Every job, in play order: member replays and 12-producer labeller plays, then the 42 labeller plays longest
    first. Episodes are EXP-0181's (its spec's pinned grid): the 12 shocked worlds' played episodes and each 42 world's
    first played episode."""
    from . import gate_cli as g
    from dataclasses import replace

    from .registry import load_registry
    from .roster import load_roster

    reg = load_registry(REGISTRY)
    by_id = {e.id: e for e in reg.entries}
    g12 = {w: x for w, x in _grid(EXP0181_SPEC12).items() if x["regime"] == "shocked"}
    g42 = _grid(EXP0181_SPEC42)
    lab12 = [labeller_job(by_id[w], ep, 12, horizon) for w, x in sorted(g12.items()) for ep in x["episodes"]]
    lab42 = [labeller_job(by_id[w], x["episodes"][0], 42, horizon) for w, x in sorted(g42.items())]
    v4 = load_roster(REPO / "experiments/EXP-0181-gate-v4-preview/inputs/roster_v4_draft.json")
    roster = replace(v4, name="roster-v4-dry-run", replicates=1, members=tuple(m for m in v4.members
                                                                              if m.id in MEMBERS_42),
                     frozen=False, pruning=None, screened_on=None)
    mem = []
    for w, x in sorted(g42.items()):
        e = replace(by_id[w], episode_seeds=(x["episodes"][0],))
        for j in g.build_jobs([e], roster, None):
            mem.append(dict(j) | {"kind": "member", "key": key_of(j)})
    if limit:
        lab12, lab42, mem = lab12[:limit], lab42[:limit], mem[:limit]
    lab12, lab42 = (lab12 if 12 in labeller_sizes else []), (lab42 if 42 in labeller_sizes else [])
    jobs = mem + lab12 + lab42
    return sorted(jobs, key=lambda j: -expected_seconds(j))  # longest first: the pool fills in around the long plays


# expected seconds of the other jobs (recorded): the labeller at 12 (EXP-0169's 24.6 s + 4.3 s of recording); a member
# replay at 42 (EXP-0181's measured mean, about 26 s, x 1.74 for recording)
SECONDS_LAB12 = 28.9
SECONDS_MEMBER42 = 45.0


def expected_seconds(job: Mapping[str, Any]) -> float:
    if job["kind"] == "member":
        return SECONDS_MEMBER42
    return SECONDS_42[(job["family"], job["regime"])] if int(job["size"]) == 42 else SECONDS_LAB12


def labeller_job(e: Any, episode: int, size: int, horizon: int) -> dict:
    """The labeller's job on a gate world-episode, as the rebuild's teacher jobs carry an entry."""
    entry = e.to_dict() | {"fund_mechanism": "spend_cutoff", "partial_delivery": "by_part"}
    job = {"kind": "labeller", "part": "G4", "size": size, "world": e.id, "episode": int(episode),
           "regime": e.regime, "family": e.family, "replicate": 0, "horizon": horizon, "entry": entry,
           "combo": COMBO, "bound": BOUND, "subject": LABELLER}
    if size == 42:
        job["slots"] = list(SLOTS_42)
    return job | {"key": key_of(job)}


def key_of(job: Mapping[str, Any]) -> str:
    from .gate_events import job_key_text

    return job_key_text(job)


def gate_config_digest(e: Any) -> str:
    """The gate job's configuration for an entry (as `gate_cli._run_job` builds it)."""
    from .routing_audit import config_digest

    return config_digest(e.config())


# --- plays (in workers) ---


def play_labeller(job: dict, out: str, dataset: str) -> dict[str, Any]:
    """`rb_dagger_level.play_row(stack="labeller")` with this run's dataset and key (copied: the module is pinned; the
    copy is held equal by a test), plus the configuration check."""
    from ..train import rb_dagger_level as L
    from . import rb_receipts_v_read as rv
    from .contract import ContractViolation
    from .events import rb_record as rr
    from .events import record as erec
    from .routing_audit import config_digest

    envs: list = []
    key = job["key"]
    with rr.recorded(envs):
        j = rv._with_signal(job | {"job_id": f"invest:utilg|{job['world']}|{job['episode']}", "kind": "teacher_b",
                                   "arm": "invest:utilg"}, SIGNAL)
        with L._Patched():
            row = rv.play(j)
        row = dict(row) | {"stack": "labeller"}
    want = gate_config_digest(_gate_entry(job))
    got = config_digest(envs[-1].config)
    if got != want:
        raise ContractViolation("config_digest", f"{key}: the labeller's world hashes {got[:12]}, the gate job's "
                                                 f"{want[:12]}")
    eid = erec.episode_id(dataset, key)
    work = Path(out) / "events" / STAGING / str(eid)
    seed = (job.get("entry") or {}).get("world_seed", 0)
    rr.write_job(work, eid, rr.job_tables(envs[-1], dataset=dataset, job_key=key, arm=row.get("stack", "labeller"),
                                          world=job["world"], world_seed=int(seed), seed=int(job["episode"]),
                                          horizon=int(job["horizon"]), seconds=float(row.get("seconds") or 0.0)))
    return {"kind": "labeller", "key": key, "world": job["world"], "episode": int(job["episode"]),
            "size": int(job["size"]), "regime": job["regime"], "family": job["family"], "units": float(row["units"]),
            "dead": bool(row.get("dead")), "demand_digest": row.get("demand_digest"),
            "shock_digest": row.get("shock_digest"), "gate_row": row.get("gate_row"),
            "seconds": float(row.get("seconds") or 0.0), "config_digest": got, "es_episode_id": str(eid)}


def _gate_entry(job: Mapping[str, Any]) -> Any:
    from .registry import load_registry

    return next(e for e in load_registry(REGISTRY).entries if e.id == job["world"])


def play_member(job: dict, out: str, dataset: str) -> dict[str, Any]:
    """A member's replay through the gate's job path, recorded (`gate_events.record_episode`)."""
    from . import gate_cli as g
    from .events import record as erec

    eid = erec.episode_id(dataset, job["key"])
    t0 = time.perf_counter()
    row = g.run_job(job | {"es_dataset": dataset, "es_episode_id": eid,
                           "es_work": str(Path(out) / "events" / STAGING / str(eid))})
    return {"kind": "member", "key": job["key"], "world": job["world"], "episode": int(job["episode"]),
            "subject": job["subject"], "size": int(job["size"]), "regime": job["regime"], "row": row,
            "seconds": round(time.perf_counter() - t0, 3), "es_episode_id": str(eid)}


def _init(horizon: int) -> None:
    from . import gate_cli as g

    g._init_worker(horizon, None, None)


def play(args: tuple[dict, str, str]) -> dict[str, Any]:
    """One job, its failure as a row (never fatal)."""
    job, out, dataset = args
    try:
        return play_labeller(job, out, dataset) if job["kind"] == "labeller" else play_member(job, out, dataset)
    except Exception as exc:  # noqa: BLE001 - every job failure is recorded
        from .contract import ContractViolation

        return {"kind": job["kind"], "key": job["key"], "failure": type(exc).__name__,
                "check": exc.check if isinstance(exc, ContractViolation) else "exception", "message": str(exc)[:2000]}


# --- the run ---


def _rows(out: Path) -> list[dict]:
    p = out / ROWS
    if not p.exists():
        return []
    text = p.read_text()
    if text and not text.endswith("\n"):  # a torn last line (a crash mid-write) is cut off
        text = text[: text.rfind("\n") + 1]
        p.write_text(text)
    return [json.loads(x) for x in text.splitlines() if x.strip()]


def _append(path: Path, d: Mapping[str, Any]) -> None:
    with path.open("a") as fh:
        fh.write(json.dumps(d, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _close(out: Path, con: Any, eids: Sequence[str], log: Callable[[str], None]) -> None:
    """Move finished jobs' staged work directories into `events/work/` and merge them (`gate_events.close_batch`, which
    keeps exactly the given episodes; nothing still playing is under `work/`)."""
    from . import gate_events as ge

    base = out / "events"
    (base / ge.WORK).mkdir(parents=True, exist_ok=True)
    for e in eids:
        src = base / STAGING / e
        if src.is_dir():
            os.replace(src, base / ge.WORK / e)
    ge.close_batch(out, con, {int(e) for e in eids}, log)


def run(out: Path, dataset: str, workers: int, horizon: int, source_commit: str, dry_run: bool, limit: int | None,
        labeller_sizes: Sequence[int] = (12, 42), log: Callable[[str], None] = print) -> int:
    import shutil

    from .events import store

    out.mkdir(parents=True, exist_ok=True)
    jobs = plan(horizon, limit, labeller_sizes)
    pins = {"format": "gate-v4-labeller-v1", "dataset": dataset, "horizon": horizon, "dry_run": dry_run,
            "limit": limit, "labeller_sizes": list(labeller_sizes), "registry_sha256": _sha(REGISTRY), "exp0181_episodes_sha256": [_sha(EXP0181_EP12),
                                                                                            _sha(EXP0181_EP42)],
            "queries_sha256": [_sha(RAW_TIER_QUERY), _sha(LOST_QUERY)], "source_commit": source_commit,
            "jobs": [j["key"] for j in jobs]}
    spec_path = out / "plan.json"
    if spec_path.exists():
        old = json.loads(spec_path.read_text())
        if old["pins"] != pins:
            raise ValueError(f"{out} holds a run with other pins; refusing to resume")
    else:
        _write_atomic(spec_path, json.dumps({"pins": pins, "host": {"machine": platform.machine(),
                                                                    "node": platform.node()}}, indent=2) + "\n")
    con = store.connect(memory="2GB")
    done = _rows(out)
    done_keys = {r["key"] for r in done}
    # rows whose merge a crash cut (their staged directories moved and merged first), then a crash's unfinished plays,
    # whose jobs play again
    _close(out, con, [r["es_episode_id"] for r in done if "es_episode_id" in r], log)
    staged = out / "events" / STAGING
    if staged.is_dir():
        shutil.rmtree(staged)
    todo = [j for j in jobs if j["key"] not in done_keys]
    log(f"[labeller] {len(jobs)} jobs, {len(done)} done, {len(todo)} to play")

    def finish(r: dict) -> None:
        if "failure" in r:
            _append(out / FAILURES, r)
            log(f"[labeller] FAILURE {r['key']}: {r['check']} {r['message'][:200]}")
            return
        _append(out / ROWS, r)
        _close(out, con, [r["es_episode_id"]], log)
        log(f"[labeller] {r['kind']} {r['key']} units={r.get('units', r.get('row', {}).get('units'))} "
            f"{r['seconds']:.0f}s")

    ctx = get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init, initargs=(horizon,)) as pool:
        futs = [pool.submit(play, (j, str(out), dataset)) for j in todo]
        for f in as_completed(futs):
            finish(f.result())
    return finalise(out, dataset, source_commit, horizon, con, log)


def finalise(out: Path, dataset: str, source_commit: str, horizon: int, con: Any,
             log: Callable[[str], None] = print) -> int:
    """Manifest, verify, episodes against rows, the two queries, the reading."""
    from . import gate_events as ge

    rows = _rows(out)
    ge.finish(out, con, source_commit, dataset)
    bad = ge.verify(out, con)
    have = ge.episode_ids(out, con)
    want = {int(r["es_episode_id"]) for r in rows}
    bad += [f"row without an episode: {e}" for e in sorted(want - have)] + [
        f"episode without a row: {e}" for e in sorted(have - want)]
    queries(out, con)
    doc = reading(out, rows, horizon)
    doc["dataset_problems"] = bad
    if bad:
        doc["status"] = "invalid"
    _write_atomic(out / "reading.json", json.dumps(doc, indent=2, sort_keys=True) + "\n")
    log(f"[labeller] status {doc['status']}; " + "; ".join(f"{k}: {v['label']}" for k, v in doc["cells"].items()))
    return 0 if doc["status"] == "valid" else 2


def queries(out: Path, con: Any) -> None:
    from .events import store

    from ..train import m6_event_slice as es

    store.attach_views(con, out / "events" / es.DATASET_DIR)
    res = {}
    for q in (RAW_TIER_QUERY, LOST_QUERY):
        cur = con.execute(q.read_text())
        cols = [d[0] for d in cur.description]
        res[q.name] = {"sha256": _sha(q), "rows": [dict(zip(cols, [_plain(v) for v in r])) for r in cur.fetchall()]}
    _write_atomic(out / "queries.json", json.dumps(res, indent=1, sort_keys=True, default=str) + "\n")


def _plain(v: Any) -> Any:
    return float(v) if hasattr(v, "is_integer") else v


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# --- reading ---


def reading(out: Path, rows: Sequence[Mapping[str, Any]], horizon: int) -> dict[str, Any]:
    """Ruling 4's pre-stated reading (notes/3.4.md) and the validity checks against EXP-0181."""
    from . import gate as G
    from . import gate_cli as g
    from .roster import roster_from_dict

    jobs = json.loads((out / "plan.json").read_text())["pins"]["jobs"]
    failures = [json.loads(x) for x in (out / FAILURES).read_text().splitlines()] if (out / FAILURES).exists() else []
    full = horizon == HORIZON
    prev = {}
    rosters = {}
    for size, ep, sp in ((12, EXP0181_EP12, EXP0181_SPEC12), (42, EXP0181_EP42, EXP0181_SPEC42)):
        for r in g.read_rows(ep):
            prev.setdefault((r.world, r.episode), []).append(r)
        rosters[size] = roster_from_dict(json.loads(sp.read_text())["roster"])
    import csv

    raw42 = {}
    with EXP0181_EP42.open() as fh:
        for d in csv.DictReader(fh):
            raw42[(d["world"], int(d["episode"]), d["subject"], int(d["replicate"]))] = d
    problems: list[str] = [f"failure {f['key']}: {f['check']}" for f in failures]
    lab = {(r["world"], r["episode"]): r for r in rows if r["kind"] == "labeller"}
    for r in rows:
        if r["kind"] == "member":
            ref = raw42.get((r["world"], r["episode"], r["subject"], 0))
            if "check" in r["row"]:
                problems.append(f"member {r['key']} failed: {r['row'].get('check')}")
            elif full and (ref is None or any(str(r["row"].get(k)) != v for k, v in ref.items())):
                problems.append(f"neutrality: {r['key']} differs from its EXP-0181 row")
        elif full:
            cand = next((x for x in prev.get((r["world"], r["episode"]), []) if x.subject == G.CANDIDATE), None)
            if cand is None or cand.demand_digest != r["demand_digest"] or cand.shock_digest != r["shock_digest"]:
                problems.append(f"digest: {r['key']} does not pair with EXP-0181's row")
    cells: dict[str, Any] = {}
    for size, regime in CELLS:
        planned = [k for k in jobs if json.loads(k)[2] == LABELLER and _size_of(json.loads(k)[0]) == size
                   and _regime_of(json.loads(k)[0]) == regime]
        worlds: dict[str, list[tuple[float, float, float]]] = {}
        unplayed = []
        for k in planned:
            w, ep = json.loads(k)[0], json.loads(k)[1]
            if (w, ep) not in lab:
                unplayed.append(k)
                continue
            ros = rosters[size]
            eprows = [x for x in prev[(w, ep)] if not G.is_twin(x.subject)]
            base = G.episode_baseline({m: G._subject_value(eprows, m) for m in ros.member_ids})
            cand = G._subject_value(eprows, G.CANDIDATE)
            worlds.setdefault(w, []).append((lab[(w, ep)]["units"], base, cand))
        wr = {w: {"labeller": statistics.fmean(v[0] for v in vs), "baseline": statistics.fmean(v[1] for v in vs),
                  "candidate": statistics.fmean(v[2] for v in vs), "episodes": len(vs)} for w, vs in worlds.items()}
        for x in wr.values():
            x["ratio"] = x["labeller"] / x["baseline"] if x["baseline"] else None
            x["candidate_ratio"] = x["candidate"] / x["baseline"] if x["baseline"] else None
        ratios = [x["ratio"] for x in wr.values() if x["ratio"] is not None]
        ratio = statistics.fmean(ratios) if ratios else None
        losing = sorted(w for w, x in wr.items() if x["ratio"] is not None and x["ratio"] < G.NO_LOSING_FLOOR)
        if unplayed or ratio is None:
            label = "undefined"
        else:
            label = "teacher_clears" if ratio >= MARGINS[regime] and not losing else "teacher_short"
        cells[f"{size}:{regime}"] = {"label": label, "ratio": ratio, "margin": MARGINS[regime], "losing": losing,
                                     "worlds": wr, "unplayed": unplayed,
                                     "candidate_ratio": statistics.fmean(x["candidate_ratio"] for x in wr.values()
                                                                         if x["candidate_ratio"] is not None)
                                     if wr else None,
                                     "deaths": sum(1 for (w, _), r in lab.items() if r["dead"] and _size_of(w) == size
                                                   and _regime_of(w) == regime)}
    # the 42 calm worlds the candidate lost in EXP-0181 (its verdict), read apart against the member that set the
    # baseline on the episode played here
    verdict = json.loads((EXP0181 / "rep42" / "verdict.json").read_text())
    apart = {}
    grid42 = _grid(EXP0181_SPEC42)
    for w in verdict["worlds"]:
        if w["regime"] == "calm" and w["ratio"] is not None and w["ratio"] < 1:
            ep = grid42[w["world"]]["episodes"][0]  # the episode played here (the grid's first, registry order)
            eprows = [x for x in prev[(w["world"], ep)] if not G.is_twin(x.subject)]
            ref = G.reference_member(eprows, rosters[42])
            refu = G._subject_value(eprows, ref)
            lu = lab.get((w["world"], ep), {}).get("units")
            apart[w["world"]] = {"episode": ep, "reference_member": ref, "member_units": refu,
                                 "candidate_units": G._subject_value(eprows, G.CANDIDATE), "labeller_units": lu,
                                 "labeller_over_member": (lu / refu) if lu is not None and refu else None}
    played = {k for k in (r["key"] for r in rows)}
    return {"format": "gate-v4-labeller-reading-v1", "status": "invalid" if problems else "valid",
            "problems": problems, "full_horizon": full, "cells": cells, "losing_42_calm_apart": apart,
            "played": sorted(played), "unplayed": sorted(set(jobs) - played)}


def _size_of(world: str) -> int:
    return 42 if "-42-" in world else 12


def _regime_of(world: str) -> str:
    return "shocked" if "-shocked-" in world else "calm"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=("run", "finalise", "recompute"), required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--limit", type=int, help="dry run: at most this many jobs of each kind")
    ap.add_argument("--labeller-sizes", default="12,42", help="dry run: the sizes the labeller plays")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    sizes = tuple(int(x) for x in a.labeller_sizes.split(",") if x)
    if a.mode == "run" and not a.dry_run and (a.horizon != HORIZON or a.limit or sizes != (12, 42)
                                              or len(a.source_commit) != 40):
        ap.error("a real run needs horizon 100, no filter and a 40-hex --source-commit")
    if a.mode == "finalise":  # after a play deadline: the dataset, queries and reading from the rows on disk
        from .events import store

        pins = json.loads((out / "plan.json").read_text())["pins"]
        con = store.connect(memory="2GB")
        done = _rows(out)
        _close(out, con, [r["es_episode_id"] for r in done if "es_episode_id" in r], print)
        return finalise(out, pins["dataset"], pins["source_commit"], pins["horizon"], con)
    if a.mode == "run":
        return run(out, a.dataset or out.name, a.workers, a.horizon, a.source_commit, a.dry_run, a.limit, sizes)
    from .events import store

    pins = json.loads((out / "plan.json").read_text())["pins"]
    doc = reading(out, _rows(out), pins["horizon"])
    old = json.loads((out / "reading.json").read_text())
    old.pop("dataset_problems", None)
    from . import gate_events as ge

    con = store.connect(memory="2GB")
    vbad = ge.verify(out, con)
    ok = (not vbad and doc["status"] == old["status"] and doc["cells"] == old["cells"]
          and doc["losing_42_calm_apart"] == old["losing_42_calm_apart"])
    print(f"[labeller] recompute {'MATCH' if ok else 'MISMATCH'}" + (f"; verify: {vbad[:2]}" if vbad else ""))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
