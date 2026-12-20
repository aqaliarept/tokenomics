"""add-gate-v4 ruling 20, task 9.4: the development report of `s6` (subject `rebuilt`) on the frozen set v4, with a
timing step, a line, and the event record (every 12-producer play, and the candidate's plays at 42).

**The report** is `gate_cli.run_report` unchanged in substance (`--subject rebuilt --split development`, the frozen set
v4: `registry.REGISTRY_V4`, `roster.ROSTER_V4`, `gate.PARAMS_V4`; `record_events`, `event_sizes (12,)`,
`event_candidate_sizes (42,)`; the candidate's shock-free twins on shocked worlds); its own checks stay its own: the
dataset finished and verified against its manifest, its episodes exactly the rows that record
(`gate_events.missing_episodes`, both ways), every recorded row's units equal to `fill_by_placement_v2.sql`
(`gate_events.unit_problems`). The overlap list is empty on v4 (`gate_cli.overlap_pin`; the fact it rests on in the
spec's pins). This driver adds only what runs around it.

**The timing step** (`timing/`, its rows never reused): per family x size x regime the first development world (gate
or guard, in id order), its first episode, every member at replicate 0, the candidate and (on shocked worlds) its twin,
**recorded as the report records them** into a small dataset of its own (`<dataset>-timing`), so the seconds are the
report's own form. Each (family, size, subject)'s seconds price the whole report (`price`): every planned play at the
measured seconds of its family, size and subject; wall = max(CPU-s / workers, the longest play x `LONGEST`) x
`MARGIN` + the serial conversion of every recorded episode (the timing's measured seconds per episode) + setup + tail;
the estimate = the worker's billed life. **An estimate over `LINE` (65, ruling 20) stops the run before the report**
(exit 3, `sizes.json`).

**`--mode recompute`**: `gate --mode recompute` on the report (verdict and resilience MATCH), the dataset verified
again with its episode and unit checks, the timing dataset verified, one recorded episode replayed exactly: MATCH 0 /
MISMATCH 2."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

DRIVER = "tokenomics.eval.report_v4"
FORMAT = "gate-v4-report-run-v1"
LINE, STOP_FACTOR, MARGIN = 65.0, 1.5, 1.2  # ruling 20: over the line, no report; stop 1.5 x the estimate
SETUP_S, TAIL_S = 240.0, 1800.0  # worker setup; the report's finish, the recompute and the dataset checks
# a slow episode over its member's mean, measured on `ws_heavy` member plays (EXP-0187 / EXP-0188, as `screen_v4`)
LONGEST = {12: 1.8, 42: 2.6}
EVENT_SIZES, CANDIDATE_SIZES = (12,), (42,)  # ruling 20: every 12-producer play; the candidate's plays at 42
VCPU = {"ccx33": 8, "ccx43": 16, "ccx53": 32}
REPORT, TIMING = "report", "timing"


def _write(path: Path, doc: Mapping) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def _rows(path: Path) -> list[Any]:
    from . import gate_cli as g

    p = path / "episodes.csv"
    return g.read_rows(p) if p.exists() else []


def _kept(e: Any, filters: Mapping[str, Any]) -> bool:
    return all(not filters.get(k) or getattr(e, a) in filters[k]
               for k, a in (("sizes", "size"), ("families", "family"), ("regimes", "regime")))


def inputs() -> tuple[Any, Any, Any, dict]:
    """The frozen set v4 (registry, roster, parameters and the parameters' payload)."""
    from .gate import PARAMS_V4, load_side_effect_params
    from .registry import REGISTRY_V4, load_registry
    from .roster import ROSTER_V4, load_roster

    return (load_registry(REGISTRY_V4), load_roster(ROSTER_V4), load_side_effect_params(PARAMS_V4),
            json.loads(PARAMS_V4.read_text()))


# --- timing and price ---


def timing_entries(reg: Any, filters: Mapping[str, Any] | None = None) -> list[Any]:
    from dataclasses import replace

    from .registry import DEVELOPMENT

    seen: dict[tuple, Any] = {}
    for e in sorted(reg.played_worlds(DEVELOPMENT), key=lambda e: e.id):
        if _kept(e, filters or {}):
            seen.setdefault((e.family, e.size, e.regime), replace(e, episode_seeds=e.episode_seeds[:1]))
    return list(seen.values())


def timing_jobs(entries: Sequence[Any], roster: Any, subject: str) -> list[dict]:
    from . import gate_cli as g

    twins = {e.id for e in entries if g.twin_params(e) is not None}
    return [j for j in g.build_jobs(list(entries), roster, subject, twin_worlds=twins) if int(j["replicate"]) == 0]


def seconds_of(path: Path, entries: Sequence[Any]) -> dict[tuple[str, int, str], float]:
    """(family, size, subject) -> mean seconds a play, from a run's `job_seconds.csv`."""
    from . import gate_cli as g

    fam = {e.id: e.family for e in entries}
    p = path / g.JOB_SECONDS_FILE
    per: dict[tuple[str, int, str], list[float]] = {}
    if p.exists():
        with p.open(newline="") as fh:
            for r in csv.DictReader(fh):
                if r["world"] in fam:
                    per.setdefault((fam[r["world"]], int(r["size"]), r["subject"]), []).append(float(r["seconds"]))
    return {k: statistics.fmean(v) for k, v in per.items()}


def play_counts(reg: Any, roster: Any, subject: str, filters: Mapping[str, Any] | None = None) -> list[tuple]:
    """(family, size, subject, plays, recorded plays) over the report's development worlds: every member at its
    replicates, the candidate once per world-episode, its twin on shocked worlds; every play at 12 records, at 42 the
    candidate's and its twin's."""
    from . import gate_cli as g
    from .gate import CANDIDATE, TWIN
    from .registry import DEVELOPMENT

    eps: dict[tuple[str, int], int] = {}
    shocked: dict[tuple[str, int], int] = {}
    f = filters or {}
    for e in g.select_worlds(reg, DEVELOPMENT, sizes=f.get("sizes"), families=f.get("families"),
                             regimes=f.get("regimes"), max_worlds=f.get("max_worlds")):
        epw = (filters or {}).get("episodes_per_world")
        n = min(len(e.episode_seeds), epw) if epw else len(e.episode_seeds)
        eps[(e.family, e.size)] = eps.get((e.family, e.size), 0) + n
        if g.twin_params(e) is not None:
            shocked[(e.family, e.size)] = shocked.get((e.family, e.size), 0) + n
    out = []
    for (fam, size), n in sorted(eps.items()):
        rec = size in EVENT_SIZES
        for m in roster.members:
            k = n * roster.replicates_for(m)
            out.append((fam, size, f"{m.producing}/{m.ordering}", k, k if rec else 0))
        reps = roster.replicates if subject.startswith("baseline:") and "random" in subject else 1
        cand_rec = rec or size in CANDIDATE_SIZES
        out.append((fam, size, CANDIDATE, n * reps, n * reps if cand_rec else 0))
        t = shocked.get((fam, size), 0) * reps
        if t:
            out.append((fam, size, TWIN, t, t if cand_rec else 0))
    return out


def price(counts: Sequence[tuple], secs: Mapping[tuple[str, int, str], float], type_: str, convert_s: float,
          done_cpu: float = 0.0) -> dict:
    """The estimate (module docstring): `secs` are recorded seconds where the report records."""
    w = VCPU[type_]
    cpu, longest, recorded, missing = done_cpu, 0.0, 0, []
    for fam, size, subject, plays, rec in counts:
        s = secs.get((fam, size, subject))
        if s is None:
            missing.append(f"{fam}|{size}|{subject}")
            continue
        cpu += plays * s
        recorded += rec
        longest = max(longest, s * LONGEST.get(size, max(LONGEST.values())))
    conv = recorded * convert_s
    wall = max(cpu / w, longest) * MARGIN + conv + SETUP_S + TAIL_S
    est = wall * w / 3600
    return {"type": type_, "workers": w, "cpu_s": round(cpu, 1), "recorded_episodes": recorded,
            "convert_s_per_episode": round(convert_s, 4), "conversion_s": round(conv, 1), "longest_s": round(longest, 1),
            "longest_ratio": {str(k): v for k, v in LONGEST.items()}, "margin": MARGIN, "wall_s": round(wall, 1),
            "estimate_vcpu_h": round(est, 3), "stop_vcpu_h": round(STOP_FACTOR * est, 3), "tail_s": TAIL_S,
            "line": LINE, "run": est <= LINE and not missing, "missing": missing}


# --- the run ---


def pins_of(*, dataset: str, horizon: int, dry_run: bool, filters: Mapping[str, Any], reg: Any, ros: Any,
            params: Any, subject: str, source_commit: str) -> dict:
    return {"format": FORMAT, "driver": DRIVER, "dataset": dataset, "horizon": horizon, "dry_run": dry_run,
            "filters": dict(filters), "registry_version": reg.version, "roster_version": ros.version,
            "params_version": params.version, "subject": subject, "event_sizes": list(EVENT_SIZES),
            "event_candidate_sizes": list(CANDIDATE_SIZES), "line": LINE, "stop_factor": STOP_FACTOR,
            "margin": MARGIN, "setup_s": SETUP_S, "tail_s": TAIL_S, "source_commit": source_commit}


def real_problems(reg: Any, ros: Any, params: Any, source_commit: str, models: str | None,
                  head: str | None) -> list[str]:
    """The 9.4 review: what would refuse the real report, checked before the timing step so a bad pin costs nothing:
    the source commit, the candidate pair against its pins, the frozen roster, the registry's admission, the set."""
    import hashlib

    from . import gate_cli as g
    from .gate_rebuilt import checkpoint_problems
    from .registry import DEVELOPMENT

    bad = []
    if len(source_commit) != 40 or any(c not in "0123456789abcdef" for c in source_commit):
        bad.append("no full 40-hex source commit")
    paths = {"rebuilt_models": models, "rebuilt_head": head}
    hashes = {k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for k, v in paths.items() if v and Path(v).is_file()}
    bad += checkpoint_problems(paths, hashes)
    if not ros.frozen:
        bad.append(f"roster {ros.version[:12]} is not frozen")
    bad += reg.admission_problems(DEVELOPMENT)
    mixed = g.version_set_problem(reg, ros, params)
    if mixed:
        bad.append(mixed)
    return bad


def _init(horizon: int, subject: str, models: str | None, head: str | None) -> tuple:
    from . import gate_cli as g

    return (horizon, None, None, (str(models), str(head))) if subject == g.REBUILT else (horizon, None, None)


def run(out: Path, *, workers: int, type_: str, source_commit: str, dataset: str | None = None, dry_run: bool = False,
        horizon: int = 100, filters: Mapping[str, Any] | None = None, subject: str | None = None,
        models: str | None = None, head: str | None = None, log: Callable[[str], None] = print) -> int:
    from . import gate_cli as g
    from . import gate_events as ge
    from .events import store
    from .registry import DEVELOPMENT

    subject = subject or g.REBUILT
    filters = dict(filters or {})
    if not dry_run and (filters or subject != g.REBUILT or horizon != 100):
        raise ValueError("filters, another subject or another horizon need --dry-run")
    if subject == g.REBUILT:
        from .gate_rebuilt import pair_paths

        pair_paths(models, head)  # refuses a missing path before anything
    reg, ros, params, payload = inputs()
    if not dry_run:
        bad = real_problems(reg, ros, params, source_commit, models, head)
        if bad:
            raise ValueError("not a valid real report (" + "; ".join(bad) + ")")
    out.mkdir(parents=True, exist_ok=True)
    dataset = dataset or out.name
    pins = pins_of(dataset=dataset, horizon=horizon, dry_run=dry_run, filters=filters, reg=reg, ros=ros,
                   params=params, subject=subject, source_commit=source_commit)
    plan_p = out / "plan.json"
    if plan_p.exists() and json.loads(plan_p.read_text())["pins"] != pins:
        raise ValueError(f"{out} holds a report run with other pins; refusing to resume")
    if not plan_p.exists():
        _write(plan_p, {"pins": pins, "host": {"machine": platform.machine(), "node": platform.node()}})
    init = _init(horizon, subject, models, head)
    # the timing step: the report's own form, recorded into a small dataset of its own
    tdir = out / TIMING
    entries = timing_entries(reg, filters)
    t_jobs = timing_jobs(entries, ros, subject)
    tdir.mkdir(parents=True, exist_ok=True)
    t_dataset = f"{dataset}-timing"
    con_t = store.connect(memory=g.REPORT_MANIFEST_MEMORY)
    have = {g.job_key(r.world, r.episode, r.subject, r.replicate) for r in _rows(tdir)}
    todo = [j for j in t_jobs if g.job_key(j["world"], j["episode"], j["subject"], j["replicate"]) not in have]
    conv_p = tdir / "conversion.json"
    if todo:
        g.ensure_failures_file(tdir)
        marked = ge.mark_jobs(todo, tdir, t_dataset, EVENT_SIZES, CANDIDATE_SIZES)
        log(f"[report_v4] timing: {len(todo)} plays on {len(entries)} worlds")
        g._execute(tdir, {"pins": {"mode": "report-timing", **pins}}, _rows(tdir), marked,
                   {g.job_key(j["world"], j["episode"], j["subject"], j["replicate"]) for j in t_jobs}, workers, init,
                   g.run_job_timed, log)
        if g.read_failures(tdir):
            log("[report_v4] a timing play failed: invalid")
            return 2
    if not conv_p.exists():
        keys = g._row_keys(_rows(tdir))
        t0 = time.perf_counter()
        n = ge.close_batch(tdir, con_t, ge.recorded_ids(keys, t_dataset, EVENT_SIZES, CANDIDATE_SIZES), log)
        conv = time.perf_counter() - t0
        ge.finish(tdir, con_t, source_commit, t_dataset)
        bad = ge.verify(tdir, con_t) + ge.missing_episodes(tdir, con_t, keys, t_dataset, EVENT_SIZES, CANDIDATE_SIZES)
        if bad:
            log(f"[report_v4] the timing dataset does not check: {bad[:3]}")
            return 2
        _write(conv_p, {"episodes": n, "seconds": round(conv, 3), "per_episode": conv / n if n else 0.0})
    convert_s = float(json.loads(conv_p.read_text())["per_episode"])
    secs = seconds_of(tdir, entries)
    timing_cpu = sum(secs_ for secs_ in _seconds(tdir))
    counts = play_counts(reg, ros, subject, filters)
    sp = price(counts, secs, type_, convert_s, done_cpu=timing_cpu) | {"timing_cpu_s": round(timing_cpu, 1)}
    if dry_run:
        sp["run"] = True
    sizes_p = out / "sizes.json"
    if not sizes_p.exists():
        _write(sizes_p, sp | {"seconds": {f"{k[0]}|{k[1]}|{k[2]}": round(v, 3) for k, v in secs.items()}})
    sp = json.loads(sizes_p.read_text())
    if not sp["run"]:
        log(f"[report_v4] no run: estimate {sp['estimate_vcpu_h']} over {LINE} ({sp.get('missing', [])[:3]})")
        return 3
    log(f"[report_v4] estimate {sp['estimate_vcpu_h']} vCPU-h, stop {sp['stop_vcpu_h']}")
    rdir = out / REPORT
    try:
        report, _counts = g.run_report(
            out_dir=rdir, subject=subject, split=DEVELOPMENT, horizon=horizon, workers=workers, registry=reg,
            roster=ros, params=params, params_payload=payload, rebuilt_models=models, rebuilt_head=head,
            record_events=True, event_sizes=EVENT_SIZES, event_candidate_sizes=CANDIDATE_SIZES, dataset=dataset,
            source_commit=source_commit, dry_run=dry_run, sizes=filters.get("sizes"),
            families=filters.get("families"), regimes=filters.get("regimes"), max_worlds=filters.get("max_worlds"),
            episodes_per_world=filters.get("episodes_per_world"), log=log)
    except ValueError as exc:  # the report's own dataset checks (verify, episodes, units) raise
        log(f"[report_v4] invalid: {exc}")
        _write(out / "run_report.json", {"format": FORMAT, "status": "invalid", "error": str(exc)[:2000],
                                         "time": datetime.now(timezone.utc).isoformat()})
        return 2
    status = "invalid" if report is None else "complete"
    _write(out / "run_report.json", {"format": FORMAT, "status": status, "overall": getattr(report, "overall", None),
                                     "failing_clauses": list(getattr(report, "failing_clauses", ())),
                                     "time": datetime.now(timezone.utc).isoformat()})
    log(f"[report_v4] report {status}" + (f": {report.overall}" if report is not None else ""))
    return 0 if report is not None else 2


def _seconds(path: Path) -> list[float]:
    from . import gate_cli as g

    p = path / g.JOB_SECONDS_FILE
    if not p.exists():
        return []
    with p.open(newline="") as fh:
        return [float(r["seconds"]) for r in csv.DictReader(fh)]


def recompute(out: Path) -> list[str]:
    """The report recomputed (`gate --mode recompute`), the report's and the timing's datasets verified with their
    episode checks, the report's unit check, one recorded episode replayed exactly. Empty: MATCH."""
    from . import gate_cli as g
    from . import gate_events as ge
    from .events import record, store
    from .gate import CANDIDATE, TWIN

    pins = json.loads((out / "plan.json").read_text())["pins"]
    rdir, tdir = out / REPORT, out / TIMING
    _report, ok = g.recompute(rdir)
    problems = [] if ok else ["report: recompute MISMATCH"]
    con = store.connect(memory=g.REPORT_MANIFEST_MEMORY)
    rows = _rows(rdir)
    keys = g._row_keys(rows)
    ds = pins["dataset"]
    problems += [f"dataset: {p}" for p in ge.verify(rdir, con) + ge.missing_episodes(
        rdir, con, keys, ds, EVENT_SIZES, CANDIDATE_SIZES)]
    if not problems:
        problems += [f"units: {p}" for p in ge.unit_problems(rdir, con, rows, ds, EVENT_SIZES, CANDIDATE_SIZES)]
    con_t = store.connect(memory=g.REPORT_MANIFEST_MEMORY)
    problems += [f"timing dataset: {p}" for p in ge.verify(tdir, con_t) + ge.missing_episodes(
        tdir, con_t, g._row_keys(_rows(tdir)), f"{ds}-timing", EVENT_SIZES, CANDIDATE_SIZES)]
    rec = sorted((k for k in keys if ge.recorded(k["size"], k["subject"], EVENT_SIZES, CANDIDATE_SIZES)),
                 key=lambda k: (k["world"], k["episode"], k["subject"], k["replicate"]))
    # one member episode and (the 9.4 review) one candidate episode at 12, each replayed exactly
    picks = [next((k for k in rec if k["subject"] not in (CANDIDATE, TWIN)), None),
             next((k for k in rec if k["subject"] == CANDIDATE and int(k["size"]) == 12), None)]
    # the 9.4 review: no replay is no MATCH (the intermediates rule's third check), so nothing is deleted after it
    for what, k in zip(("member", "candidate at 12"), picks):
        if problems:
            break
        if k is None:
            problems.append(f"replay: no recorded {what} episode to replay")
            continue
        eid = record.episode_id(ds, ge.job_key_text(k))
        problems += [f"replay {k['subject']}: {p}" for p in ge.replay_problems(rdir, con, eid)]
    return problems


def _exit_marker(out: Path, mode: str, code: int, error: str = "") -> None:
    out.mkdir(parents=True, exist_ok=True)
    _write(out / f"{mode}.exit", {"format": "gate-v4-report-exit-v1", "exit_code": code, "error": error[:2000],
                                  "host": platform.node(), "time": datetime.now(timezone.utc).isoformat()})


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=DRIVER, allow_abbrev=False)
    ap.add_argument("--mode", choices=("run", "recompute"), required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--type", default="ccx53", choices=sorted(VCPU))
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dataset")
    ap.add_argument("--rebuilt-models")
    ap.add_argument("--rebuilt-head")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--subject")
    ap.add_argument("--sizes")
    ap.add_argument("--families")
    ap.add_argument("--regimes")
    ap.add_argument("--episodes-per-world", type=int)
    ap.add_argument("--max-worlds", type=int)
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    (out / f"{args.mode}.exit").unlink(missing_ok=True)
    try:
        if args.mode == "recompute":
            problems = recompute(out)
            print("[report_v4] recompute " + ("MATCH" if not problems else f"MISMATCH {problems[:5]}"))
            code = 0 if not problems else 2
        else:
            filters: dict[str, Any] = {}
            if args.sizes:
                filters["sizes"] = [int(x) for x in args.sizes.split(",")]
            if args.families:
                filters["families"] = args.families.split(",")
            if args.regimes:
                filters["regimes"] = args.regimes.split(",")
            if args.episodes_per_world:
                filters["episodes_per_world"] = args.episodes_per_world
            if args.max_worlds:
                filters["max_worlds"] = args.max_worlds
            try:
                code = run(out, workers=args.workers, type_=args.type, source_commit=args.source_commit,
                           dataset=args.dataset, dry_run=args.dry_run, horizon=args.horizon, filters=filters,
                           subject=args.subject, models=args.rebuilt_models, head=args.rebuilt_head)
            except ValueError as exc:  # a refusal (a bad pin, a filter on a real run): exit 2, nothing played
                print(f"[report_v4] refused: {exc}", file=sys.stderr)
                _exit_marker(out, args.mode, 2, str(exc))
                return 2
        _exit_marker(out, args.mode, code)
        return code
    except Exception as exc:  # noqa: BLE001 - the marker names the error, then it re-raises
        _exit_marker(out, args.mode, 1, repr(exc))
        raise


if __name__ == "__main__":
    sys.exit(main())
