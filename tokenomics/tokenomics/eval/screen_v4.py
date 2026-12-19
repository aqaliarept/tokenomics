"""add-gate-v4 ruling 18, task 9.2: the two-wave screen of roster v4 on the draft registry v4, with a timing step, the
event record in form (b), a stop line, and a re-size before wave 2.

**The screen** is `gate_cli.run_screen_v3` (`--member-waves v3`: wave 1 = every 12-producer development world, gate
and guard, x the draft roster v4 (`roster.build_roster_v4()`, 47 members, stochastic members at R 5); wave 2 = every
42-producer world x W2 = the wave-1 winners, H36 and U4 (D3); the argmax read after W, D9) on `registry.
REGISTRY_V4_DRAFT`, unchanged; this driver adds only what runs around it, through the screen's hooks.

**The timing step** (`timing/`, its rows never reused): per family x size x regime the first development world (gate
or guard, in id order), its first episode, every member at replicate 0, unrecorded. Each (family, size, member)'s
seconds price the whole screen (`price`): every planned play, a recorded 12-producer play at `REC12` x its seconds,
the stochastic replicates 1-4 at the measured seconds, W2 at its upper end (the whole roster); wall = max(CPU-s /
workers, the longest play x `LONGEST` (measured: 1.8 at 12, 2.6 at 42)) x `MARGIN` (1.2) + the serial conversion of the recorded plays + setup + tail; the estimate
= the worker's billed life. The on-demand reserves are priced at their upper end beside it (`reserve_counts`,
`reserves_upper`), not in it; two reserves per 42-producer cell, by W2, are in it (`RESERVES_PRICED`). **An
estimate over `LINE` (55) stops the run before wave 1** (exit 3, `sizes.json`).

**The event record, form (b)** (ruling 18): every 12-producer play of replicate 0 records (every deterministic member,
and each stochastic member's replicate 0); replicates 1-4 and the 42-producer plays do not. Each wave's recorded
episodes close into a segment after the wave. After the screen: the dataset finished and verified against its
manifest, its episodes equal to the rows form (b) marks, and every recorded row's units, after W, before and by block,
equal to `fill_by_placement_v2.sql` (`gate_events.unit_problems`); a miss makes the run `invalid` (exit 2) and the
frozen files are moved aside (`frozen.invalid/`).

**The re-size before wave 2** (ruling 18): the timing's and wave 1's measured CPU seconds (wave 1's reserves included) plus the real W2 at the timing's
42-producer seconds give `sizes_wave2.json`; an estimate over `LINE`, or over the stop set after the timing, stops the
run before wave 2 (exit 3; a resume on the same directory continues from the rows).

**`--mode recompute`**: the screen re-derived from its own rows (`gate_cli.run_rederive_v3` into a sibling
directory, MATCH under the re-derivation's declared differences), the dataset verified again, the recorded episodes and
the unit check again, one recorded episode replayed exactly: MATCH 0 / MISMATCH 2."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

DRIVER = "tokenomics.eval.screen_v4"
FORMAT = "gate-v4-screen-run-v1"
LINE, STOP_FACTOR, MARGIN = 55.0, 1.5, 1.2  # ruling 18: an estimate over 55 stops before wave 1; stop 1.5 x it
SETUP_S, TAIL_S = 240.0, 1200.0  # worker setup; finalise + recompute (the one tail figure, sizes.json `tail_s`)
REC12 = 2.09  # recorded / unrecorded seconds at 12 producers (add-gate-v4 notes/3.1.md, the gate path)
CONVERT_S = 49.0 / 444  # serial conversion per recorded 12-producer episode (EXP-0181)
# a slow episode over its member's mean, measured on `ws_heavy` member plays (the 9.1 review): the largest ratio of
# EXP-0187 / EXP-0188 was 1.73 at 12 and 2.55 at 42 (EXP-0188's job_seconds.csv), rounded up
LONGEST = {12: 1.8, 42: 2.6}
EVENT_SIZE = 12
VCPU = {"ccx33": 8, "ccx43": 16, "ccx53": 32}
SCREEN, TIMING = "screen", "timing"


def recorded(item: Mapping[str, Any]) -> bool:
    """Form (b): a 12-producer play of replicate 0 records."""
    return int(item["size"]) == EVENT_SIZE and int(item["replicate"]) == 0


def mark(jobs: Sequence[dict], out: Path, dataset: str) -> list[dict]:
    from . import gate_events as ge

    return [ge.mark_jobs([j], out, dataset, (EVENT_SIZE,))[0] if recorded(j) else j for j in jobs]


def _row_key(r: Any) -> dict:
    return {"world": r.world, "episode": r.episode, "subject": r.subject, "replicate": r.replicate, "size": r.size}


def recorded_ids(rows: Sequence[Any], dataset: str) -> set[int]:
    from . import gate_events as ge
    from .events import record

    return {record.episode_id(dataset, ge.job_key_text(_row_key(r))) for r in rows if recorded(_row_key(r))}


def _rows(path: Path) -> list[Any]:
    from . import gate_cli as g

    p = path / "episodes.csv"
    return g.read_rows(p) if p.exists() and p.stat().st_size else []


def inputs(out: Path) -> tuple[Any, Any, Path]:
    """The draft registry v4 and the draft roster v4, the roster written once to `inputs/` (the re-derivation reads it
    by path)."""
    from .registry import REGISTRY_V4_DRAFT, REGISTRY_V4_DRAFT_VERSION, load_registry
    from .roster import build_roster_v4, load_roster

    reg = load_registry(REGISTRY_V4_DRAFT)
    if reg.version != REGISTRY_V4_DRAFT_VERSION:
        raise ValueError(f"{REGISTRY_V4_DRAFT} is version {reg.version[:12]}, not {REGISTRY_V4_DRAFT_VERSION[:12]}")
    ros = build_roster_v4()
    p = out / "inputs" / "roster_v4_draft.json"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(ros.to_json())
    if load_roster(p).version != ros.version:
        raise ValueError(f"{p} is not the draft roster v4 ({ros.version[:12]})")
    return reg, ros, p


# --- timing and price ---


def _kept(e: Any, filters: Mapping[str, Any]) -> bool:
    """A dry run's filters (sizes, families, regimes) on a world."""
    return all(not filters.get(k) or getattr(e, a) in filters[k]
               for k, a in (("sizes", "size"), ("families", "family"), ("regimes", "regime")))


def timing_entries(reg: Any, filters: Mapping[str, Any] | None = None) -> list[Any]:
    from dataclasses import replace

    from .registry import DEVELOPMENT

    seen: dict[tuple, Any] = {}
    for e in sorted(reg.played_worlds(DEVELOPMENT), key=lambda e: e.id):
        if not _kept(e, filters or {}):
            continue
        seen.setdefault((e.family, e.size, e.regime), replace(e, episode_seeds=e.episode_seeds[:1]))
    return list(seen.values())


def timing_jobs(entries: Sequence[Any], roster: Any) -> list[dict]:
    from . import gate_cli as g

    return [j for j in g.build_jobs(list(entries), roster, None) if int(j["replicate"]) == 0]


def seconds_of(path: Path, entries: Sequence[Any]) -> dict[tuple[str, int, str], float]:
    """(family, size, member) -> mean seconds a play, from a run's `job_seconds.csv`."""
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


def play_counts(reg: Any, roster: Any, w2: Sequence[str] | None, filters: Mapping[str, Any] | None = None
                ) -> list[tuple]:
    """(family, size, member, plays, recorded plays) over the screen's development worlds: wave 1 = every member at 12,
    wave 2 = W2 at 42 (every member when W2 is not known yet)."""
    from .registry import DEVELOPMENT

    eps: dict[tuple[str, int], int] = {}
    for e in reg.played_worlds(DEVELOPMENT):
        if not _kept(e, filters or {}):
            continue
        eps[(e.family, e.size)] = eps.get((e.family, e.size), 0) + len(e.episode_seeds)
    out = []
    for (fam, size), n in sorted(eps.items()):
        for m in roster.members:
            mid = f"{m.producing}/{m.ordering}"
            if size != EVENT_SIZE and w2 is not None and mid not in w2:
                continue
            r = roster.replicates_for(m)
            out.append((fam, size, mid, n * r, n if size == EVENT_SIZE else 0))
    return out


RESERVES_PRICED = {42: 2}  # the 9.2 review: two reserves per 42-producer cell, at W2, are in the estimate


def reserve_counts(reg: Any, roster: Any, filters: Mapping[str, Any] | None = None,
                   per_cell: Mapping[int, int] | None = None, w2: Sequence[str] | None = None) -> list[tuple]:
    """On-demand reserve replacements (the 9.1 / 9.2 reviews), recorded at 12 as wave 1's plays are.
    `per_cell` None: every development reserve by the whole roster, the upper end, reported beside the estimate
    (`reserves_upper`). `per_cell` {size: n}: the first n reserves (by `reserve_position`) of each family x regime
    cell of that size, by W2 at 42 (the whole roster while W2 is unknown); these are in the estimate
    (`RESERVES_PRICED`: two per 42-producer cell, since bar-death replacement plays them). Wave 1's reserves, if any,
    are counted as measured in the re-size before wave 2."""
    from .registry import DEVELOPMENT, RESERVE

    cells: dict[tuple[str, int, str], list[Any]] = {}
    for e in reg.entries:
        if e.split != DEVELOPMENT or e.status != RESERVE or not _kept(e, filters or {}):
            continue
        if per_cell is not None and e.size not in per_cell:
            continue
        cells.setdefault((e.family, e.size, e.regime), []).append(e)
    eps: dict[tuple[str, int], int] = {}
    for (fam, size, _regime), es in cells.items():
        if per_cell is not None:
            es = sorted(es, key=lambda e: (e.reserve_position, e.id))[:per_cell[size]]
        eps[(fam, size)] = eps.get((fam, size), 0) + sum(len(e.episode_seeds) for e in es)
    out = []
    for (fam, size), n in sorted(eps.items()):
        for m in roster.members:
            mid = f"{m.producing}/{m.ordering}"
            if size != EVENT_SIZE and w2 is not None and mid not in w2:
                continue
            out.append((fam, size, mid, n * roster.replicates_for(m), n if size == EVENT_SIZE else 0))
    return out


def price(counts: Sequence[tuple], secs: Mapping[tuple[str, int, str], float], type_: str,
          done_cpu: float = 0.0, skip_size: int | None = None) -> dict:
    """The estimate (module docstring); `done_cpu` and `skip_size` re-size before wave 2 (wave 1's measured CPU
    seconds stand in for its plays)."""
    w = VCPU[type_]
    cpu, conv, longest, missing = done_cpu, 0.0, 0.0, []
    for fam, size, mid, plays, rec in counts:
        if size == skip_size:
            continue
        s = secs.get((fam, size, mid))
        if s is None:
            missing.append(f"{fam}|{size}|{mid}")
            continue
        cpu += (plays - rec) * s + rec * s * REC12
        conv += rec * CONVERT_S
        longest = max(longest, s * (REC12 if rec else 1.0) * LONGEST.get(size, max(LONGEST.values())))
    wall = max(cpu / w, longest) * MARGIN + conv + SETUP_S + TAIL_S
    est = wall * w / 3600
    return {"type": type_, "workers": w, "cpu_s": round(cpu, 1), "conversion_s": round(conv, 1),
            "longest_s": round(longest, 1), "longest_ratio": {str(k): v for k, v in LONGEST.items()},
            "margin": MARGIN, "wall_s": round(wall, 1), "estimate_vcpu_h": round(est, 3),
            "stop_vcpu_h": round(STOP_FACTOR * est, 3), "tail_s": TAIL_S, "line": LINE,
            "run": est <= LINE and not missing, "missing": missing}


def resize(counts2: Sequence[tuple], secs: Mapping[tuple[str, int, str], float], type_: str, wave1_cpu: float,
           stop: float) -> dict:
    """The re-size before wave 2: wave 1's measured CPU seconds and the real W2 at the timing's seconds; `run` is False
    when the estimate passes the line or the stop set after the timing."""
    sp2 = price(counts2, secs, type_, done_cpu=wave1_cpu, skip_size=EVENT_SIZE)
    sp2["run"] = sp2["estimate_vcpu_h"] <= LINE and sp2["estimate_vcpu_h"] <= stop and not sp2["missing"]
    return sp2 | {"wave1_cpu_s": round(wave1_cpu, 1), "stop_after_timing": stop}


class ScreenStop(Exception):
    """The re-size stops the screen before wave 2 (exit 3)."""


def _write(path: Path, doc: Mapping) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


# --- the run ---


def pins_of(*, dataset: str, horizon: int, dry_run: bool, filters: Mapping[str, Any], reg: Any, ros: Any,
            source_commit: str) -> dict:
    return {"format": FORMAT, "driver": DRIVER, "dataset": dataset, "horizon": horizon, "dry_run": dry_run,
            "filters": dict(filters), "registry_version": reg.version, "roster_version": ros.version,
            "recording": "b: 12-producer replicate 0", "line": LINE, "stop_factor": STOP_FACTOR, "margin": MARGIN,
            "rec12": REC12, "setup_s": SETUP_S, "tail_s": TAIL_S, "source_commit": source_commit}


def run(out: Path, *, workers: int, type_: str, source_commit: str, dataset: str | None = None, dry_run: bool = False,
        horizon: int = 100, filters: Mapping[str, Any] | None = None, log: Callable[[str], None] = print) -> int:
    from . import gate_cli as g
    from . import gate_events as ge
    from .events import store

    filters = dict(filters or {})
    if not dry_run and filters:
        raise ValueError("filters need --dry-run")
    out.mkdir(parents=True, exist_ok=True)
    reg, ros, roster_path = inputs(out)
    dataset = dataset or out.name
    pins = pins_of(dataset=dataset, horizon=horizon, dry_run=dry_run, filters=filters, reg=reg, ros=ros,
                   source_commit=source_commit)
    plan_p = out / "plan.json"
    if plan_p.exists() and json.loads(plan_p.read_text())["pins"] != pins:
        raise ValueError(f"{out} holds a screen run with other pins; refusing to resume")
    if not plan_p.exists():
        _write(plan_p, {"pins": pins, "host": {"machine": platform.machine(), "node": platform.node()}})
    sizes = filters.get("sizes")
    # the timing step
    tdir = out / TIMING
    entries = timing_entries(reg, filters)
    t_jobs = timing_jobs(entries, ros)
    tdir.mkdir(parents=True, exist_ok=True)
    have = {g.job_key(r.world, r.episode, r.subject, r.replicate) for r in _rows(tdir)}
    todo = [j for j in t_jobs if g.job_key(j["world"], j["episode"], j["subject"], j["replicate"]) not in have]
    if todo:
        tspec = {"pins": {"mode": "screen-timing", **pins}}
        g.ensure_failures_file(tdir)
        log(f"[screen_v4] timing: {len(todo)} plays on {len(entries)} worlds")
        g._execute(tdir, tspec, _rows(tdir), todo, {g.job_key(j["world"], j["episode"], j["subject"], j["replicate"])
                                                    for j in t_jobs}, workers, (horizon, None, None),
                   g.run_job_timed, log)
        if g.read_failures(tdir):
            log("[screen_v4] a timing play failed: invalid")
            return 2
    secs = seconds_of(tdir, entries)
    counts = play_counts(reg, ros, None, filters) + reserve_counts(reg, ros, filters, RESERVES_PRICED)
    timing_cpu = 0.0  # the superviser: the timing step's own cost counts toward the run, inside the stop
    tj = tdir / g.JOB_SECONDS_FILE
    if tj.exists():
        with tj.open(newline="") as fh:
            timing_cpu = sum(float(r["seconds"]) for r in csv.DictReader(fh))
    sp = price(counts, secs, type_, done_cpu=timing_cpu) | {"timing_cpu_s": round(timing_cpu, 1)}
    rc = reserve_counts(reg, ros, filters)
    up = price(play_counts(reg, ros, None, filters) + rc, secs, type_, done_cpu=timing_cpu)
    sp["reserves_priced"] = {"per_cell": {str(k): v for k, v in RESERVES_PRICED.items()},
                             "plays": sum(c[3] for c in reserve_counts(reg, ros, filters, RESERVES_PRICED))}
    sp["reserves_upper"] = {"plays": sum(c[3] for c in rc), "decides": False,
                            "estimate_with_every_reserve_vcpu_h": up["estimate_vcpu_h"], "missing": up["missing"]}
    if dry_run:
        sp["run"] = True
    sizes_p = out / "sizes.json"
    if not sizes_p.exists():
        _write(sizes_p, sp | {"seconds": {f"{k[0]}|{k[1]}|{k[2]}": round(v, 3) for k, v in secs.items()}})
    sp = json.loads(sizes_p.read_text())
    if not sp["run"]:
        log(f"[screen_v4] no run: estimate {sp['estimate_vcpu_h']} over {LINE} ({sp.get('missing', [])[:3]})")
        return 3
    log(f"[screen_v4] estimate {sp['estimate_vcpu_h']} vCPU-h, stop {sp['stop_vcpu_h']}")
    sdir = out / SCREEN
    con = store.connect(memory="2GB")

    def after_wave() -> None:
        ge.close_batch(sdir, con, recorded_ids(_rows(sdir), dataset), log)

    def before_wave(plan: Any, rows: Sequence[Any]) -> None:
        p = out / "sizes_wave2.json"
        if plan.w2 is None or any(int(r.size) != EVENT_SIZE for r in rows) or p.exists() and json.loads(
                p.read_text()).get("run"):
            return
        wave1_cpu = 0.0
        jp = sdir / g.JOB_SECONDS_FILE
        if jp.exists():
            with jp.open(newline="") as fh:
                wave1_cpu = sum(float(r["seconds"]) for r in csv.DictReader(fh))
        # the timing step's CPU stays inside the re-sized estimate too (the superviser)
        sp2 = resize(play_counts(reg, ros, list(plan.w2), filters)
                     + reserve_counts(reg, ros, filters, RESERVES_PRICED, list(plan.w2)), secs, type_,
                     wave1_cpu + float(sp.get("timing_cpu_s", 0.0)), sp["stop_vcpu_h"])
        if dry_run:
            sp2["run"] = True
        _write(p, sp2 | {"w2": list(plan.w2)})
        if not sp2["run"]:
            raise ScreenStop(f"re-size before wave 2: estimate {sp2['estimate_vcpu_h']} (line {LINE}, stop "
                             f"{sp['stop_vcpu_h']})")
        log(f"[screen_v4] re-size before wave 2: estimate {sp2['estimate_vcpu_h']} (W2 {len(plan.w2)})")

    sdir.mkdir(parents=True, exist_ok=True)
    after_wave()  # a crash's unmerged batch first
    try:
        _outcome, code = g.run_screen_v3(
            out_dir=sdir, horizon=horizon, workers=workers, registry=reg, roster=ros, q=0.05, reserves="on-demand",
            sizes=sizes, families=filters.get("families"), regimes=filters.get("regimes"),
            max_worlds=filters.get("max_worlds"), worlds_per_family=filters.get("worlds_per_family"),
            episodes_per_world=filters.get("episodes_per_world"), source_commit=source_commit, dry_run=dry_run,
            run_job_fn=g.run_job_timed, log=log, mark_jobs=lambda js: mark(js, sdir, dataset), after_wave=after_wave,
            before_wave=before_wave)
    except ScreenStop as exc:
        log(f"[screen_v4] stopped: {exc}")
        return 3
    problems = dataset_problems(sdir, con, dataset, source_commit, finish=True)
    _write(out / "run_report.json", {"format": FORMAT, "screen_exit": code, "dataset_problems": problems,
                                     "time": datetime.now(timezone.utc).isoformat()})
    if problems:
        frozen = sdir / "frozen"
        if frozen.is_dir():
            aside = sdir / "frozen.invalid"  # the 9.2 review: an earlier session's aside never stops the move
            k = 1
            while aside.exists():
                aside, k = sdir / f"frozen.invalid.{k}", k + 1
            frozen.rename(aside)
        log(f"[screen_v4] invalid: {problems[:3]}")
        return 2
    log(f"[screen_v4] screen exit {code}; dataset checked")
    return code


def dataset_problems(sdir: Path, con: Any, dataset: str, source_commit: str, finish: bool) -> list[str]:
    """The dataset against its manifest, its episodes against the rows form (b) marks, the unit check on them."""
    from . import gate_events as ge

    if finish:
        ge.finish(sdir, con, source_commit, dataset)
    rows = _rows(sdir)
    bad = ge.verify(sdir, con)
    have = ge.episode_ids(sdir, con)
    want = recorded_ids(rows, dataset)
    # `form_b_episodes` (the implementer's rule, notes/9.2.md): the recorded episodes are exactly the rows form (b) marks
    bad += [f"form_b_episodes: row without an episode: {e}" for e in sorted(want - have)[:20]]
    bad += [f"form_b_episodes: episode without a row: {e}" for e in sorted(have - want)[:20]]
    bad += ge.unit_problems(sdir, con, [r for r in rows if recorded(_row_key(r))], dataset, (EVENT_SIZE,))
    return bad


def recompute(out: Path) -> list[str]:
    from . import gate_cli as g
    from . import gate_events as ge
    from .events import record, store
    from .registry import REGISTRY_V4_DRAFT

    pins = json.loads((out / "plan.json").read_text())["pins"]
    sdir = out / SCREEN
    f = pins["filters"]
    target = out.parent / f"{out.name}-rederive"
    if target.exists():  # the 9.2 review: an earlier recompute's re-derivation is cleared first
        shutil.rmtree(target)
    code, problems = g.run_rederive_v3(
        from_dir=sdir, out_dir=target, registry_path=REGISTRY_V4_DRAFT, roster_path=out / "inputs" /
        "roster_v4_draft.json", horizon=pins["horizon"], q=0.05, reserves="on-demand", sizes=f.get("sizes"),
        families=f.get("families"), regimes=f.get("regimes"), max_worlds=f.get("max_worlds"),
        worlds_per_family=f.get("worlds_per_family"), episodes_per_world=f.get("episodes_per_world"),
        source_commit=pins["source_commit"], dry_run=pins["dry_run"], log=lambda s: None)
    out_problems = [f"rederive: {p}" for p in problems] if code not in (0, g.HEADROOM_FAILED) or problems else []
    con = store.connect(memory="2GB")
    out_problems += [f"dataset: {p}" for p in dataset_problems(sdir, con, pins["dataset"], pins["source_commit"],
                                                                 finish=False)]
    rows = sorted((r for r in _rows(sdir) if recorded(_row_key(r))),
                  key=lambda r: (r.world, r.episode, r.subject, r.replicate))
    if rows and not out_problems:
        r = rows[0]
        eid = record.episode_id(pins["dataset"], ge.job_key_text(_row_key(r)))
        out_problems += [f"replay: {p}" for p in ge.replay_problems(sdir, con, eid)]
    return out_problems


def _exit_marker(out: Path, mode: str, code: int, error: str = "") -> None:
    out.mkdir(parents=True, exist_ok=True)
    _write(out / f"{mode}.exit", {"format": "gate-v4-screen-exit-v1", "exit_code": code, "error": error[:2000],
                                  "host": platform.node(), "time": datetime.now(timezone.utc).isoformat()})


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    ap.add_argument("--mode", choices=("run", "recompute"), default="run")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--type", default="ccx53", choices=sorted(VCPU))
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--sizes", default=None)
    ap.add_argument("--families", default=None)
    ap.add_argument("--regimes", default=None)
    ap.add_argument("--max-worlds", type=int, default=None)
    ap.add_argument("--worlds-per-family", type=int, default=None)
    ap.add_argument("--episodes-per-world", type=int, default=None)
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    if a.mode == "recompute":
        bad = recompute(out)
        print("[screen_v4] recompute " + ("MATCH" if not bad else f"MISMATCH {bad[:3]}"))
        code = 0 if not bad else 2
        _exit_marker(out, "recompute", code, "; ".join(bad[:5]))
        return code
    filters = {k: v for k, v in {
        "sizes": [int(x) for x in a.sizes.split(",")] if a.sizes else None,
        "families": a.families.split(",") if a.families else None,
        "regimes": a.regimes.split(",") if a.regimes else None, "max_worlds": a.max_worlds,
        "worlds_per_family": a.worlds_per_family, "episodes_per_world": a.episodes_per_world}.items() if v is not None}
    try:
        if not a.dry_run:
            problems = []
            if len(a.source_commit) != 40:
                problems.append("a real run needs a 40-hex --source-commit")
            if platform.machine() not in ("x86_64", "AMD64"):
                problems.append(f"a real run needs an x86 host, got {platform.machine()}")
            if a.horizon != 100:
                problems.append("a real run plays horizon 100")
            if problems:
                print("[screen_v4] refused: " + "; ".join(problems))
                _exit_marker(out, "run", 2, "; ".join(problems))
                return 2
        code = run(out, workers=a.workers, type_=a.type, source_commit=a.source_commit, dataset=a.dataset,
                   dry_run=a.dry_run, horizon=a.horizon, filters=filters)
    except Exception:  # noqa: BLE001 - the marker names it
        import traceback

        _exit_marker(out, "run", 1, traceback.format_exc()[-2000:])
        raise
    _exit_marker(out, "run", code)
    return code


if __name__ == "__main__":
    sys.exit(main())
