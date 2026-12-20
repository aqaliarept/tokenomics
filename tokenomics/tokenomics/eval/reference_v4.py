"""add-gate-v4 ruling 20, task 9.4c: the labeller's reference rows on the frozen set v4, by D4's cut (play only).

**What plays.** The labeller (the stage-B planner with level buying, `invest:utilg` + `q:level`, as `gate_v4_labeller`
plays it: `rb_dagger_level.play_row`'s labeller branch through `rb_receipts_v_read.play`) on set v4's development gate
worlds (`registry.REGISTRY_V4`, status `gate`; the guards are not read): every registry episode at 12, the first
episode of each world at 42 (D4). Each play's world configuration must hash to the gate job's for the same entry
(`gate_cli`'s config, the set's rules and accept slots), else a contract failure.

**The rows.** Each play gives a gate row (`reference:labeller`, replicate 0) with the after-W cells and the block cells
of the gate's own observer (`eval/warmup.py`, attached at the env's reset: the planner never forks the system), so
`gate --mode reference` merges them into the s6 report (EXP-0190) and the report reads them after W as it reads its own
rows. `reference.csv` is written in the gate's row format.

**Events.** Every play records into one dataset (`rb_record`); after the plays the dataset is finished and verified, its
episodes are exactly the rows', and every row's units after W, before W and by block equal `fill_by_placement_v2.sql`.

**The timing step and the line.** One play per size x regime (the first gate world's first episode) prices the rest
(`price`: the 12-producer plays at their cell's measured seconds over the workers; the 42 plays in rounds of
max(the slowest timing play at 42 x 2.25, EXP-0182's slowest 2,670 s), since the labeller's 42 plays vary about
21-fold; plus the timing round's measured wall; x `MARGIN` + setup + tail). **An estimate over `LINE` (25, ruling 22; 15 under ruling 20) stops the run** (exit 3, `sizes.json`). The timing
plays are kept as rows (the same jobs)."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from . import gate_v4_labeller as LB

DRIVER = "tokenomics.eval.reference_v4"
FORMAT = "gate-v4-reference-run-v1"
LINE, STOP_FACTOR, MARGIN = 25.0, 1.5, 1.2  # ruling 22 (was 15, ruling 20): over the line, no plays; stop 1.5 x it
SETUP_S, TAIL_S = 240.0, 600.0
# the 9.4c review: the labeller's 42 plays (EXP-0182's rows.jsonl, 11 plays: 126 to 2,670 s, mean 1,186 s)
SLOW_42, SLOWEST_42_S = 2.25, 2670.0  # the slowest over the mean; the slowest play
VCPU = {"ccx23": 4, "ccx33": 8, "ccx43": 16, "ccx53": 32}
WARMUP = 30
LABELLER = LB.LABELLER
ROWS, FAILURES, REFERENCE = "rows.jsonl", "failures.jsonl", "reference.csv"


def _write(path: Path, doc: Mapping) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


@lru_cache(maxsize=1)
def registry() -> Any:
    from .registry import REGISTRY_V4, load_registry

    return load_registry(REGISTRY_V4)


def _entry(world: str) -> Any:
    return next(e for e in registry().entries if e.id == world)


# --- the plan ---


def job_of(e: Any, episode: int, horizon: int) -> dict:
    """The labeller's job on a set-v4 gate world-episode: the entry as the rebuild's teacher jobs carry it (its fund
    mechanism given as `spend_cutoff`, which `_with_signal` turns into the set's `spend_receipts` + `asked`; its partial
    delivery rule named, as `gate_v4_labeller.labeller_job` names it), the set's accept slots at its size,
    `bound = headroom`."""
    entry = e.to_dict() | {"fund_mechanism": "spend_cutoff", "partial_delivery": e.config().partial_delivery}
    job = {"kind": "labeller", "part": "G4v4", "size": e.size, "world": e.id, "episode": int(episode),
           "regime": e.regime, "family": e.family, "replicate": 0, "horizon": horizon, "entry": entry,
           "combo": LB.COMBO, "bound": LB.BOUND, "subject": LABELLER}
    if e.accept_slots is not None:
        job["slots"] = list(e.accept_slots)
    return job | {"key": LB.key_of(job)}


def plan(reg: Any, horizon: int = 100, filters: Mapping[str, Any] | None = None) -> list[dict]:
    """D4's cut: every gate world's registry episodes at 12, its first episode at 42; in world order."""
    from .registry import DEVELOPMENT, GATE

    f = filters or {}
    out = []
    for e in sorted(reg.entries, key=lambda e: e.id):
        if e.split != DEVELOPMENT or e.status != GATE:
            continue
        if f.get("sizes") and e.size not in f["sizes"] or f.get("regimes") and e.regime not in f["regimes"]:
            continue
        eps = e.episode_seeds if e.size == 12 else e.episode_seeds[:1]
        if f.get("episodes_per_world"):
            eps = eps[: f["episodes_per_world"]]
        out += [job_of(e, ep, horizon) for ep in eps]
    if f.get("max_jobs"):
        out = out[: f["max_jobs"]]
    return out


def timing_keys(jobs: Sequence[dict]) -> list[str]:
    """The first job of each size x regime."""
    seen: dict[tuple[int, str], str] = {}
    for j in jobs:
        seen.setdefault((int(j["size"]), j["regime"]), j["key"])
    return list(seen.values())


def price(jobs: Sequence[dict], secs: Mapping[tuple[int, str], float], type_: str, done_cpu: float = 0.0,
          done_keys: Sequence[str] = (), timing_wall_s: float = 0.0) -> dict:
    """The 9.4c review: the labeller's 42-producer plays vary about 21-fold (EXP-0182: 126 to 2,670 s, the slowest
    2.25 x the mean), so one timing play cannot stand for a 42 play. The 42 part is priced in rounds: the rest of the
    42 plays in ceil(n / workers) rounds, each as long as max(the slowest timing play at 42 x `SLOW_42`, EXP-0182's
    slowest `SLOWEST_42_S`); the 12 part at its measured seconds spread over the workers; plus the timing round's own
    measured wall. wall = (timing wall + 42 rounds + 12 CPU / workers) x `MARGIN` + setup + tail."""
    import math

    w = VCPU[type_]
    cpu12, n42, t42, missing = 0.0, 0, 0.0, []
    for j in jobs:
        s = secs.get((int(j["size"]), j["regime"]))
        if s is None:
            missing.append(f"{j['size']}|{j['regime']}")
            continue
        if int(j["size"]) == 42:
            t42 = max(t42, s)
        if j["key"] in done_keys:
            continue
        if int(j["size"]) == 42:
            n42 += 1
        else:
            cpu12 += s
    round_s = max(t42 * SLOW_42, SLOWEST_42_S) if n42 else 0.0
    rounds = math.ceil(n42 / w)
    play = timing_wall_s + rounds * round_s + cpu12 / w
    wall = play * MARGIN + SETUP_S + TAIL_S
    est = wall * w / 3600
    return {"type": type_, "workers": w, "cpu12_s": round(cpu12, 1), "plays42_rest": n42, "rounds42": rounds,
            "round42_s": round(round_s, 1), "timing_wall_s": round(timing_wall_s, 1), "slow_42": SLOW_42,
            "slowest_42_s": SLOWEST_42_S, "margin": MARGIN, "wall_s": round(wall, 1), "cpu_s": round(done_cpu + cpu12 + n42 * round_s, 1),
            "estimate_vcpu_h": round(est, 3), "stop_vcpu_h": round(STOP_FACTOR * est, 3), "tail_s": TAIL_S,
            "line": LINE, "run": est <= LINE and not missing, "missing": sorted(set(missing))}


# --- plays (in workers) ---


@contextmanager
def _observed(seen: list[tuple[Any, Any]]) -> Iterator[None]:
    """Every env reset inside the block gets the gate's warm-up observer on its new system (read-only: it counts the
    orders placed and delivered per cycle; `eval/warmup.py`)."""
    from ..env.aec_env import TokenomicsAECEnv
    from .warmup import WarmupObserver

    orig = TokenomicsAECEnv.reset

    def reset(self: Any, seed: int | None = None, options: dict | None = None) -> Any:
        out = orig(self, seed=seed, options=options)
        obs = WarmupObserver()
        obs._wrap(self.system)
        seen.append((self, obs))
        return out

    TokenomicsAECEnv.reset = reset  # type: ignore[method-assign]
    try:
        yield
    finally:
        TokenomicsAECEnv.reset = orig  # type: ignore[method-assign]


def play_reference(job: dict, out: str, dataset: str) -> dict[str, Any]:
    """`gate_v4_labeller.play_labeller` on a set-v4 entry with the warm-up observer: the gate row with the after-W and
    block cells, the configuration checked against the gate job's, the episode recorded."""
    from ..train import rb_dagger_level as L
    from . import gate as G
    from . import rb_receipts_v_read as rv
    from .contract import ContractViolation
    from .events import rb_record as rr
    from .events import record as erec
    from .routing_audit import config_digest

    envs: list = []
    seen: list[tuple[Any, Any]] = []
    key = job["key"]
    t0 = time.perf_counter()
    with rr.recorded(envs), _observed(seen):
        j = rv._with_signal(job | {"job_id": f"invest:utilg|{job['world']}|{job['episode']}", "kind": "teacher_b",
                                   "arm": "invest:utilg"}, LB.SIGNAL)
        with L._Patched():
            row = rv.play(j)
    env = envs[-1]
    want = LB.gate_config_digest(_entry(job["world"]))
    got = config_digest(env.config)
    if got != want:
        raise ContractViolation("config_digest", f"{key}: the labeller's world hashes {got[:12]}, the gate job's "
                                                 f"{want[:12]}")
    obs = next(o for e, o in reversed(seen) if e is env)
    gate_row = dict(row["gate_row"]) | {"subject": LABELLER, "replicate": 0}
    ref = replace(G.row_from_dict(_as_strings(gate_row)), **obs.cells(WARMUP), **obs.block_cells())
    eid = erec.episode_id(dataset, key)
    work = Path(out) / "events" / LB.STAGING / str(eid)
    seed = (job.get("entry") or {}).get("world_seed", 0)
    seconds = round(time.perf_counter() - t0, 3)
    rr.write_job(work, eid, rr.job_tables(env, dataset=dataset, job_key=key, arm="labeller", world=job["world"],
                                          world_seed=int(seed), seed=int(job["episode"]),
                                          horizon=int(job["horizon"]), seconds=seconds))
    return {"kind": "labeller", "key": key, "world": job["world"], "episode": int(job["episode"]),
            "size": int(job["size"]), "regime": job["regime"], "family": job["family"], "row": G.row_to_dict(ref),
            "seconds": seconds, "config_digest": got, "es_episode_id": str(eid)}


def _as_strings(d: Mapping[str, Any]) -> dict[str, str]:
    """A gate row as `rb_receipts_v_read` returns it, in the CSV's string form `row_from_dict` reads."""
    out: dict[str, str] = {}
    for k, v in d.items():
        if v is None:
            out[k] = ""
        elif isinstance(v, bool):
            out[k] = "true" if v else "false"
        elif isinstance(v, (dict, list)):
            out[k] = json.dumps(v, sort_keys=True, separators=(",", ":"))
        else:
            out[k] = str(v)
    return out


def play(args: tuple[dict, str, str]) -> dict[str, Any]:
    job, out, dataset = args
    try:
        return play_reference(job, out, dataset)
    except Exception as exc:  # noqa: BLE001 - every job failure is recorded
        from .contract import ContractViolation

        return {"kind": job["kind"], "key": job["key"], "failure": type(exc).__name__,
                "check": exc.check if isinstance(exc, ContractViolation) else "exception", "message": str(exc)[:2000]}


# --- the run ---


def _play_all(out: Path, jobs: Sequence[dict], dataset: str, workers: int, horizon: int, con: Any,
              log: Callable[[str], None]) -> int:
    """Play `jobs` (longest first by size), each row and its episode written as it finishes; returns failures."""
    bad = 0
    todo = sorted(jobs, key=lambda j: -int(j["size"]))
    ctx = get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=LB._init,
                             initargs=(horizon,)) as pool:
        futs = [pool.submit(play, (j, str(out), dataset)) for j in todo]
        for f in as_completed(futs):
            r = f.result()
            if "failure" in r:
                LB._append(out / FAILURES, r)
                log(f"[reference_v4] FAILURE {r['key']}: {r['check']} {r['message'][:200]}")
                bad += 1
                continue
            LB._append(out / ROWS, r)
            LB._close(out, con, [r["es_episode_id"]], log)
            log(f"[reference_v4] {r['key']} units={r['row']['units']} {r['seconds']:.0f}s")
    return bad


def run(out: Path, *, workers: int, type_: str, source_commit: str, dataset: str | None = None, dry_run: bool = False,
        horizon: int = 100, filters: Mapping[str, Any] | None = None, log: Callable[[str], None] = print) -> int:
    import shutil

    from .events import store

    filters = dict(filters or {})
    if not dry_run and (filters or horizon != 100):
        raise ValueError("filters or another horizon need --dry-run")
    if not dry_run and (len(source_commit) != 40 or any(c not in "0123456789abcdef" for c in source_commit)):
        raise ValueError("a real run needs a full 40-hex --source-commit")  # the 9.4c review, as `run_report`
    reg = registry()
    if reg.warmup_cycles != WARMUP:  # the 9.4c review: W is the set's, read and checked
        raise ValueError(f"set v4's warm-up is {reg.warmup_cycles}, the rows count after {WARMUP}")
    out.mkdir(parents=True, exist_ok=True)
    jobs = plan(reg, horizon, filters)
    dataset = dataset or out.name
    pins = {"format": FORMAT, "driver": DRIVER, "dataset": dataset, "horizon": horizon, "dry_run": dry_run,
            "filters": filters, "registry_version": reg.version, "warmup": WARMUP, "line": LINE,
            "stop_factor": STOP_FACTOR, "margin": MARGIN, "source_commit": source_commit,
            "jobs": [j["key"] for j in jobs]}
    plan_p = out / "plan.json"
    if plan_p.exists() and json.loads(plan_p.read_text())["pins"] != pins:
        raise ValueError(f"{out} holds a reference run with other pins; refusing to resume")
    if not plan_p.exists():  # the host's architecture recorded (x86 rows; arm64 changes learned rows)
        _write(plan_p, {"pins": pins, "host": {"machine": platform.machine(), "node": platform.node()}})
    con = store.connect(memory="2GB")
    done = LB._rows(out)
    LB._close(out, con, [r["es_episode_id"] for r in done if "es_episode_id" in r], log)
    staged = out / "events" / LB.STAGING
    if staged.is_dir():
        shutil.rmtree(staged)
    done_keys = {r["key"] for r in done}
    # the timing step: the first job of each size x regime, kept as rows
    tkeys = timing_keys(jobs)
    t_todo = [j for j in jobs if j["key"] in tkeys and j["key"] not in done_keys]
    tw_p = out / "timing_wall.json"
    if t_todo:
        log(f"[reference_v4] timing: {len(t_todo)} plays")
        t0 = time.time()
        if _play_all(out, t_todo, dataset, workers, horizon, con, log):
            return 2
        if not tw_p.exists():
            _write(tw_p, {"seconds": round(time.time() - t0, 1)})
    timing_wall = float(json.loads(tw_p.read_text())["seconds"]) if tw_p.exists() else 0.0
    done = LB._rows(out)
    secs = {(r["size"], r["regime"]): r["seconds"] for r in done if r["key"] in tkeys}
    sizes_p = out / "sizes.json"
    if not sizes_p.exists():
        sp = price(jobs, secs, type_, done_cpu=sum(secs.values()), done_keys=tkeys, timing_wall_s=timing_wall)
        # the superviser (9.4c): the timing step prices the other small machine too (the run goes on the created one;
        # over the line there with the other under it, exit 3 and the superviser relaunches on the other)
        sp["alternatives"] = {t: price(jobs, secs, t, done_cpu=sum(secs.values()), done_keys=tkeys,
                                       timing_wall_s=timing_wall)["estimate_vcpu_h"] for t in ("ccx23", "ccx33")}
        if dry_run:
            sp["run"] = True
        _write(sizes_p, sp | {"seconds": {f"{k[0]}|{k[1]}": v for k, v in secs.items()}})
    sp = json.loads(sizes_p.read_text())
    if not sp["run"]:
        log(f"[reference_v4] no run: estimate {sp['estimate_vcpu_h']} over {LINE} ({sp.get('missing', [])[:3]})")
        return 3
    log(f"[reference_v4] estimate {sp['estimate_vcpu_h']} vCPU-h, stop {sp['stop_vcpu_h']}")
    done_keys = {r["key"] for r in LB._rows(out)}
    if _play_all(out, [j for j in jobs if j["key"] not in done_keys], dataset, workers, horizon, con, log):
        return 2
    return finalise(out, dataset, source_commit, con, log)


def finalise(out: Path, dataset: str, source_commit: str, con: Any, log: Callable[[str], None] = print) -> int:
    """Manifest, verify, episodes against rows, the unit check, `reference.csv`."""
    from . import gate as G
    from . import gate_events as ge

    rows = LB._rows(out)
    planned = json.loads((out / "plan.json").read_text())["pins"]["jobs"]
    ge.finish(out, con, source_commit, dataset)
    bad = dataset_problems(out, con, dataset, rows)
    missing = sorted(set(planned) - {r["key"] for r in rows})
    bad += [f"unplayed: {k}" for k in missing[:20]]
    refs = [G.row_from_dict(r["row"]) for r in sorted(rows, key=lambda r: r["key"])]
    (out / REFERENCE).write_text(G.rows_to_csv(refs))
    status = "valid" if not bad else "invalid"
    _write(out / "run_report.json", {"format": FORMAT, "status": status, "rows": len(rows), "problems": bad[:50],
                                     "time": datetime.now(timezone.utc).isoformat()})
    log(f"[reference_v4] {status}: {len(rows)} rows" + (f"; {bad[:3]}" if bad else ""))
    return 0 if not bad else 2


def dataset_problems(out: Path, con: Any, dataset: str, rows: Sequence[Mapping[str, Any]]) -> list[str]:
    from . import gate as G
    from . import gate_events as ge

    bad = ge.verify(out, con)
    have = ge.episode_ids(out, con)
    want = {int(r["es_episode_id"]) for r in rows}
    bad += [f"row without an episode: {e}" for e in sorted(want - have)[:20]]
    bad += [f"episode without a row: {e}" for e in sorted(have - want)[:20]]
    if not bad:
        sizes = sorted({int(r["size"]) for r in rows})
        bad += ge.unit_problems(out, con, [G.row_from_dict(r["row"]) for r in rows], dataset, sizes)
    return bad


def recompute(out: Path) -> list[str]:
    """The rows against the plan's jobs (none unplayed), the dataset verified again with its episode and unit checks,
    `reference.csv` rebuilt from the rows equal to the written one, one recorded episode replayed exactly (no rows, or
    no replay, is no MATCH). Empty: MATCH."""
    from . import gate as G
    from . import gate_events as ge
    from .events import store

    pins = json.loads((out / "plan.json").read_text())["pins"]
    rows = LB._rows(out)
    # the 9.4c review: no row or an unplayed job is a problem, and no replay is no MATCH
    if not rows:
        return ["no rows"]
    unplayed = sorted(set(pins["jobs"]) - {r["key"] for r in rows})
    problems = [f"unplayed: {k}" for k in unplayed[:20]]
    con = store.connect(memory="2GB")
    problems += dataset_problems(out, con, pins["dataset"], rows)
    refs = [G.row_from_dict(r["row"]) for r in sorted(rows, key=lambda r: r["key"])]
    if not (out / REFERENCE).exists() or G.rows_to_csv(refs) != (out / REFERENCE).read_text():
        problems.append("reference.csv missing or differs from the rows")
    if not problems:
        problems += [f"replay: {p}" for p in ge.replay_problems(out, con, int(sorted(rows, key=lambda r: r["key"])[0]
                                                                              ["es_episode_id"]))]
    return problems


def _exit_marker(out: Path, mode: str, code: int, error: str = "") -> None:
    out.mkdir(parents=True, exist_ok=True)
    _write(out / f"{mode}.exit", {"format": "gate-v4-reference-exit-v1", "exit_code": code, "error": error[:2000],
                                  "host": platform.node(), "time": datetime.now(timezone.utc).isoformat()})


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=DRIVER, allow_abbrev=False)
    ap.add_argument("--mode", choices=("run", "recompute"), required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--type", default="ccx33", choices=sorted(VCPU))
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dataset")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--sizes")
    ap.add_argument("--regimes")
    ap.add_argument("--episodes-per-world", type=int)
    ap.add_argument("--max-jobs", type=int)
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    (out / f"{args.mode}.exit").unlink(missing_ok=True)
    try:
        if args.mode == "recompute":
            problems = recompute(out)
            print("[reference_v4] recompute " + ("MATCH" if not problems else f"MISMATCH {problems[:5]}"))
            code = 0 if not problems else 2
        else:
            filters: dict[str, Any] = {}
            if args.sizes:
                filters["sizes"] = [int(x) for x in args.sizes.split(",")]
            if args.regimes:
                filters["regimes"] = args.regimes.split(",")
            if args.episodes_per_world:
                filters["episodes_per_world"] = args.episodes_per_world
            if args.max_jobs:
                filters["max_jobs"] = args.max_jobs
            code = run(out, workers=args.workers, type_=args.type, source_commit=args.source_commit,
                       dataset=args.dataset, dry_run=args.dry_run, horizon=args.horizon, filters=filters)
        _exit_marker(out, args.mode, code)
        return code
    except Exception as exc:  # noqa: BLE001 - the marker names the error, then it re-raises
        _exit_marker(out, args.mode, 1, repr(exc))
        raise


if __name__ == "__main__":
    sys.exit(main())
