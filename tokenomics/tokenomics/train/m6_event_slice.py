"""Event-store verification slice (add-event-store task 2.2, design.md D9): EXP-0139's TTL-2 reading jobs replayed through
`m6_ttl_read`'s job path with the domain's event record on, written to gzip'd JSON lines per segment, converted to
Parquet as each segment closes (and uploaded when `--upload NAME` is given), with the checks of D9:

- **neutrality**: every row equals its EXP-0139 row on every field but the timing fields and this driver's own (`es_*`,
  `ft_*`); off the registered horizon (a dry run) every job is played twice, recorded and unrecorded, and the rows are
  compared instead;
- **replay**: a seeded sample of episodes per size and arm is replayed from the stored decisions and `world_config`
  and equals the recorded record table by table, and the episode row;
- **manifest**: every Parquet file's SHA-256, bytes and rows re-read and equal to `manifest.json`;
- **fund accounting**: `analyses/fund_accounting.sql` over the dataset equals the `FundObserver` cells (`ft_fund`) each
  job's own observer recorded, and those equal EXP-0142's `ft_fund` cells for the same job (skipped with a note when
  `--exp0142` is not given, is not valid, or the run is off the registered horizon).

Slice (D9): 12 producers, the first 48 kept worlds, 2 episodes x replicates 0 / 1, arms `k5_rf5` (the bar) and `f40_v15`
(384 jobs); 42 producers, the first 4 kept worlds, episode 0, replicate 0, both arms (8 jobs); TTL 2. Infrastructure: no
reading, no threshold, no pre-registration beyond the pins (inputs by hash, source commit, engine version). A real run
refuses a host that is not x86, a missing 40-hex `--source-commit`, an input or checkpoint hash mismatch and any filter.
`--mode recompute` re-derives the checks from the saved dataset and compares them with `report.json` (MATCH / MISMATCH).
Every mode writes `<out-dir>/<mode>.exit` as its last act (a watchdog pulls and destroys the worker on it).

    python -m tokenomics.train.m6_event_slice --mode run --exp0139 D --turn-models T --start-models S \\
        --source-commit SHA --out-dir OUT [--exp0142 D] [--upload NAME] [--workers N]
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import socket
import sys
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn

import duckdb

from ..eval.events import record, replay, store
from . import m6_indep_read as ir
from . import m6_slack_read as sr
from . import m6_supply_ttl as ss
from . import m6_ttl_read as tr

CHANGE = "add-event-store"
RUN_FORMAT, REPORT_FORMAT, EXIT_FORMAT = "m6-event-slice-run-v1", "m6-event-slice-report-v1", "m6-event-slice-exit-v1"
BAR, DECIDING = ir.BAR, ir.DECIDING
ARMS = (BAR, DECIDING)
TTL = 2  # the TTL of EXP-0139's reading rows the slice replays
SIZES = (12, 42)
# D9: per size, how many kept worlds (the first in index order), reading episodes and replicates
SLICE = {12: {"worlds": 48, "episodes": 2, "replicates": (0, 1)}, 42: {"worlds": 4, "episodes": 1, "replicates": (0,)}}
HORIZONS = dict(tr.HORIZONS)  # 100 / 200
TIMING_FIELDS = ss.TIMING_FIELDS  # the only reference fields a replay may differ in
OWN_PREFIXES = ("es_", "ft_")  # this driver's job fields and the fund observer's cells
JOB_EXTRA = ("es_episode_id", "es_work", "es_reference", "es_twin", "es_dataset")
EXP0139, TWIN = "exp0139", "twin"  # a job's neutrality reference
EVENT_SEGMENT = "event"
REPLAY_SAMPLE = {12: 2, 42: 1}  # per size and arm played
REPLAY_SALT = "m6-event-slice-replay-v1"
INVALID_EXIT, ERROR_EXIT = ir.INVALID_EXIT, 1
X86 = sr.X86
RUN_FILE, ROWS_FILE, REPORT_FILE, MANIFEST_FILE = "run.json", "episode_rows.jsonl", "report.json", "manifest.json"
DATASET_DIR, WORK_DIR, JSON_DIR, STATS_FILE = "dataset", "work", "segments_json", "segment_stats.jsonl"
WORLD_CONFIG_FILE = "world_config.jsonl.gz"
FUND_FIELDS = ("budget", "asked", "granted", "unmet", "unspent")
Key = tr.Key


# --- inputs and refusals ---


def real_problems(exp0139: str | Path, turn_models: str, start_models: str, source_commit: str,
                  filters: Mapping[str, Any]) -> list[str]:
    """Every real-run refusal: the EXP-0139 input hashes, the checkpoints, the source commit, a host that is not x86,
    a filter."""
    import duckdb

    p = (sr.input_problems(exp0139) + tr.checkpoint_problems(turn_models, start_models)
         + ir.commit_problems(source_commit) + ss.arch_problems())
    if duckdb.__version__ != store.ENGINE_VERSION:
        p.append(f"duckdb {duckdb.__version__} is installed, the store is pinned to {store.ENGINE_VERSION}")
    set_ = sorted(k for k, v in filters.items() if v is not None)
    return p + ([f"a filter is set ({set_})"] if set_ else [])


# --- jobs ---


def slice_jobs(doc: Mapping[str, Any], selection_path: str | Path, out: Path, turn_models: str, start_models: str, *,
               dataset: str = "slice", worlds: Mapping[int, int] | None = None, horizon: int | None = None, episodes: int | None = None,
               replicates: Sequence[int] | None = None, arms: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """The slice's jobs on EXP-0139's selection (`m6_indep_read.learned_jobs`, TTL 2), each with its episode id (its
    place in key order), work directory, neutrality reference and whether it is also played unrecorded (twin): the
    first job per size and arm on the registered horizon (the overhead sample), every job off it."""
    sel = tr.load_selection(selection_path, sr.SELECTION_SHA256)
    stage = str(sel["inputs"]["stage"])
    horizons = {s: horizon for s in SIZES} if horizon is not None else dict(HORIZONS)
    off_horizon = horizon is not None and any(horizon != HORIZONS[s] for s in SIZES)
    jobs: list[dict[str, Any]] = []
    for s in SIZES:
        if worlds is not None and s not in worlds:
            continue
        cfg = SLICE[s]
        n_worlds = int(worlds[s]) if worlds is not None else int(cfg["worlds"])
        n_eps = int(episodes) if episodes is not None else int(cfg["episodes"])
        reps = list(replicates) if replicates is not None else list(cfg["replicates"])
        for entry in ir.kept_entries(doc, s)[:n_worlds]:
            keep = list(entry["episode_seeds"])[:n_eps]
            for j in ir.learned_jobs(entry, list(arms or ARMS), horizons[s], turn_models, start_models, stage):
                if int(j["episode"]) in keep and int(j["replicate"]) in reps:
                    jobs.append({**j, tr.TTL_FIELD: TTL})
    jobs.sort(key=lambda j: (-int(j["size"]), tr.key(j)))
    first: set[tuple[int, str]] = set()
    for i, j in enumerate(jobs):  # `es_episode_id`: a 64-bit hash of the dataset name and the job key (ruling 10)
        mark = (int(j["size"]), str(j["arm"]))
        j["es_episode_id"] = record.episode_id(dataset, json.dumps(list(tr.key(j))))
        j["es_dataset"] = dataset
        j["es_work"] = str(out / WORK_DIR / f"e{i:06d}")
        j["es_reference"] = TWIN if off_horizon else EXP0139
        j["es_twin"] = off_horizon or mark not in first
        first.add(mark)
    return jobs


@contextlib.contextmanager
def _recording(envs: list[Any]) -> Iterator[None]:
    """The seam of `m6_supply_ttl._observed`: wrap the two env builders the arms use, so that the env the job plays has
    the event record on and a `FundObserver` attached (it only reads); the envs are kept for the job to read."""
    from ..eval.fund_trace import FundObserver
    from . import m6_imitation as im
    from . import m6_onpolicy as op

    turn_env, episode_env = op.turn_env, im._episode_env

    def wrap(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def build(job: Any) -> Any:
            env = fn(job)
            env.record_events = True
            obs = FundObserver()
            obs.attach(env)
            envs.append((env, obs))
            return env

        return build

    op.turn_env, im._episode_env = wrap(turn_env), wrap(episode_env)
    try:
        yield
    finally:
        op.turn_env, im._episode_env = turn_env, episode_env


def comparable(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in row.items() if k not in TIMING_FIELDS and not k.startswith(OWN_PREFIXES)}


def row_diff(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    x, y = comparable(a), comparable(b)
    return sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))


def play_event_job(job: Mapping[str, Any]) -> dict[str, str]:
    """One recorded replay: `m6_ttl_read.play_ttl_job` on the job as EXP-0139 built it, with the event record on; its
    tables go to the job's work directory (the parent merges them per segment). A `twin` job is played unrecorded first
    (its row is the neutrality reference; a second, timed unrecorded play is the overhead reference). A failed play is its failure row."""
    from ..eval.contract import job_failure

    base = {k: v for k, v in job.items() if k not in JOB_EXTRA}
    twin, plain_s = None, 0.0
    if job["es_twin"]:
        # an untimed unrecorded play first (the neutrality reference): it pays the cold start (this world's configuration,
        # the checkpoint load, imports), so the timed plain play and the recorded one below start equally warm
        twin = tr._stamped(tr.play_ttl_job, base)
        t0 = time.perf_counter()
        tr._stamped(tr.play_ttl_job, base)
        plain_s = time.perf_counter() - t0
    envs: list[Any] = []
    t0 = time.perf_counter()
    with _recording(envs):
        row = tr._stamped(tr.play_ttl_job, base)
    played = time.perf_counter() - t0
    if ir.is_failure(row):
        return row
    try:
        if len(envs) != 1:
            raise RuntimeError(f"{len(envs)} envs built, not 1")
        env, obs = envs[0]
        cfg = env.config
        tables = record.episode_tables(
            cfg, record.Played(env.episode_stats, env, played), arm=str(job["arm"]), world=str(job["world"]),
            world_seed=int(job["world_seed"]), seed=int(job["episode"]), horizon=int(job["horizon"]),
            producer_turns=bool(env.producer_turns), job_key=json.dumps(list(tr.key(row))),
            dataset=str(job["es_dataset"]))
        work = Path(str(job["es_work"]))
        writer = store.SegmentWriter(work)
        record.write_episode(writer, int(job["es_episode_id"]), tables)
        writer.close()
        cells = obs.cells()
    except Exception as exc:  # noqa: BLE001 - the job's failure row; the run is then invalid
        return {**job_failure(base, exc).to_dict(), tr.TTL_FIELD: str(job[tr.TTL_FIELD])}
    out = {**row, **cells, "es_episode_id": str(job["es_episode_id"]), "es_work": str(job["es_work"]),
           "es_reference": str(job["es_reference"]), "es_events": str(sum(len(c) for c in env.event_log)),
           "es_rows": json.dumps({t: len(r) for t, r in tables.items()}, sort_keys=True),
           "es_seconds": repr(played), "es_replayable": str(bool(tables["episodes"][0]["replayable"])).lower()}
    if twin is not None:
        bad = ir.is_failure(twin)
        out.update({"es_plain_seconds": repr(plain_s),
                    "es_twin_diff": json.dumps(["(the unrecorded play failed)"] if bad else row_diff(out, twin))})
    return out


# --- merging a chunk of jobs into a segment, converting, uploading ---


def _append_gz(dest: Path, src: Path) -> None:
    """gzip members concatenate: a segment table file is the jobs' files back to back."""
    with dest.open("ab") as out, src.open("rb") as inp:
        out.write(inp.read())


def _world_configs(out: Path) -> set[str]:
    path = out / WORLD_CONFIG_FILE
    if not path.exists():
        return set()
    import gzip

    with gzip.open(path, "rt") as fh:
        return {json.loads(line)["config_digest"] for line in fh if line.strip()}


def close_segment(out: Path, rows: Sequence[Mapping[str, str]], con: Any, upload_root: str | None = None,
                  log: Callable[[str], None] = print) -> dict[str, Any]:
    """Merge the work directories of `rows` into JSON-lines segment `n`, convert it to Parquet (and upload it), record
    the segment's stats, delete the work directories. World configurations go to one file, converted at the end."""
    n = len(list((out / ir.SEGMENTS).glob(f"{EVENT_SEGMENT}_*.jsonl")))
    seg = out / JSON_DIR / f"seg_{n:04d}"
    if seg.exists():  # a segment closed before a crash that saved no row segment: replace it
        for p in seg.glob("*"):
            p.unlink()
    seg.mkdir(parents=True, exist_ok=True)
    known = _world_configs(out)
    for r in sorted(rows, key=lambda r: int(r["es_episode_id"])):
        work = Path(r["es_work"])
        for p in sorted(work.glob("*.jsonl.gz")):
            if p.name == WORLD_CONFIG_FILE:
                import gzip

                with gzip.open(p, "rt") as fh:
                    for line in fh:
                        digest = json.loads(line)["config_digest"]
                        if digest not in known:
                            known.add(digest)
                            with gzip.open(out / WORLD_CONFIG_FILE, "at") as fo:
                                fo.write(line)
            else:
                _append_gz(seg / p.name, p)
    tables = [t for t in store.parse_schema() if t != "world_config"]
    t0 = time.perf_counter()
    stats = store.convert(seg, out / DATASET_DIR, con, n, tables)
    convert_s = time.perf_counter() - t0
    upload_s, problems = 0.0, []
    if upload_root is not None:
        t0 = time.perf_counter()
        problems = store.upload(con, seg, out / DATASET_DIR, upload_root, n, tables)
        upload_s = time.perf_counter() - t0
        if problems:
            raise RuntimeError(f"upload of segment {n} does not match the local files: {problems[:3]}")
    for r in rows:
        for p in Path(r["es_work"]).glob("*"):
            p.unlink()
        Path(r["es_work"]).rmdir()
    entry = {"segment": n, "episodes": len(rows), "convert_seconds": convert_s, "upload_seconds": upload_s,
             "bytes": {t: s["bytes"] for t, s in stats.items()}, "rows": {t: s["rows"] for t, s in stats.items()}}
    with (out / STATS_FILE).open("a") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
    log(f"[event_slice] segment {n}: {len(rows)} episodes, convert {convert_s:.1f}s")
    return entry


def finish_dataset(out: Path, con: Any, source_commit: str, upload_root: str | None = None,
                   dataset: str = "") -> dict[str, Any]:
    """The world configurations (one row per digest) as the dataset's last file, then `manifest.json`."""
    cfg_dir = out / "world_config_segment"
    cfg_dir.mkdir(exist_ok=True)
    src = out / WORLD_CONFIG_FILE
    if src.exists():
        (cfg_dir / "world_config.jsonl.gz").write_bytes(src.read_bytes())
    store.convert(cfg_dir, out / DATASET_DIR, con, 0, ["world_config"])
    if upload_root is not None:
        bad = store.upload(con, cfg_dir, out / DATASET_DIR, upload_root, 0, ["world_config"])
        if bad:
            raise RuntimeError(f"upload of world_config does not match the local file: {bad}")
    man = store.build_manifest(con, out / DATASET_DIR, source_commit=source_commit, name=dataset)
    ir._write_atomic(out / MANIFEST_FILE, store.manifest_text(man))
    return man


# --- the checks (run and recompute) ---


def row_key(r: Mapping[str, Any]) -> Key:
    return tr.key(r)


def rows_problems(rows: Sequence[Mapping[str, str]], jobs: Sequence[Mapping[str, Any]]) -> list[str]:
    p = []
    fails = sorted(row_key(r) for r in rows if ir.is_failure(r))
    if fails:
        p.append(f"{len(fails)} failed jobs, e.g. {fails[:3]}")
    got, want = [row_key(r) for r in rows], {tr.key(j) for j in jobs}
    if len(got) != len(set(got)):
        p.append("a job's row is doubled")
    if set(got) - want:
        p.append(f"{len(set(got) - want)} foreign rows")
    if want - set(got):
        p.append(f"{len(want - set(got))} jobs have no row")
    return p


def neutrality_problems(rows: Sequence[Mapping[str, str]], reference: Mapping[Key, Mapping[str, str]] | None
                        ) -> tuple[list[str], dict[str, int]]:
    """Every row against EXP-0139's row of its key (registered horizon) or against its own unrecorded twin (a dry run)."""
    problems, n_ref, n_twin = [], 0, 0
    for r in rows:
        if ir.is_failure(r):
            continue
        if r["es_reference"] == TWIN:
            n_twin += 1
            diff = json.loads(r.get("es_twin_diff", '["(no twin)"]'))
        else:
            n_ref += 1
            if reference is None or row_key(r) not in reference:
                diff = ["(no EXP-0139 row for this key)"]
            else:
                diff = row_diff(r, reference[row_key(r)])
        if diff:
            problems.append(f"{row_key(r)} differs from its reference in {diff[:4]}")
    return problems, {"against_exp0139": n_ref, "against_twin": n_twin}


def replay_sample(rows: Sequence[Mapping[str, str]]) -> list[Mapping[str, str]]:
    """Per size and arm played, the first `REPLAY_SAMPLE[size]` rows in sha256(salt|key) order."""
    out: list[Mapping[str, str]] = []
    groups: dict[tuple[int, str], list[Mapping[str, str]]] = {}
    for r in rows:
        if not ir.is_failure(r):
            groups.setdefault((int(r["size"]), str(r["arm"])), []).append(r)
    for (size, _arm), rs in sorted(groups.items()):
        rs = sorted(rs, key=lambda r: hashlib.sha256(f"{REPLAY_SALT}|{'|'.join(row_key(r))}".encode()).hexdigest())
        out.extend(rs[:REPLAY_SAMPLE.get(size, 1)])
    return out


def replay_checks(con: Any, rows: Sequence[Mapping[str, str]]) -> tuple[list[str], list[dict[str, Any]]]:
    problems, detail = [], []
    for r in replay_sample(rows):
        eid = int(r["es_episode_id"])
        tables = replay.load_tables(con, eid)
        t0 = time.perf_counter()
        replayed, row = replay.replay_episode(tables)
        secs = time.perf_counter() - t0
        bad = replay.compare_rows({t: store.read_table(con, t, eid) for t in replay.ev.TABLES}, replayed)
        diff = replay.compare_episode_row(tables["episodes"][0]["row"], row)
        detail.append({"key": list(row_key(r)), "episode_id": eid, "exact": not bad and not diff,
                       "replay_seconds": secs, "played_seconds": float(r["es_seconds"])})
        if bad or diff:
            problems.append(f"replay of {row_key(r)} differs: {dict(list(bad.items())[:2])} {diff}")
    return problems, detail


def fund_checks(con: Any, rows: Sequence[Mapping[str, str]], reference: Mapping[Key, Mapping[str, str]] | None
                ) -> tuple[list[str], dict[str, Any]]:
    """The SQL's cells against each job's own `ft_fund` cells; and those against EXP-0142's rows when given."""
    sql = {(int(e), role): dict(zip(("budget", "asked", "granted", "stage2", "extra", "unmet", "unspent"), v))
           for e, role, *v in con.execute(
               (Path(store.__file__).parent / "analyses" / "fund_accounting.sql").read_text()).fetchall()}
    problems, cells, against = [], 0, 0
    for r in rows:
        if ir.is_failure(r):
            continue
        if float(r["ft_problems"]) != 0.0:
            problems.append(f"fund observer checks failed on {row_key(r)}: {r['ft_problem_text'][:120]}")
        sums = json.loads(r["ft_fund"])
        eid = int(r["es_episode_id"])
        for role, vals in (("ALL", sums["global"]), *sums["by_role"].items()):
            got = sql.get((eid, role), {f: 0 for f in FUND_FIELDS})
            for f in FUND_FIELDS:
                cells += 1
                if float(got[f]) != float(vals[f]):
                    problems.append(f"fund {row_key(r)} {role}.{f}: sql {got[f]} observer {vals[f]}")
        if reference is not None and row_key(r) in reference:
            against += 1
            if reference[row_key(r)].get("ft_fund") != r["ft_fund"]:
                problems.append(f"ft_fund of {row_key(r)} differs from EXP-0142's")
    return problems[:20], {"sql_vs_observer_cells": cells, "episodes_vs_exp0142": against}


def load_exp0142(path: str | Path | None, dry: bool) -> tuple[dict[Key, dict[str, str]] | None, str]:
    """EXP-0142's `ft_fund` cells at TTL 2 by key (its `episode_rows.jsonl`, read a line at a time) when the directory
    holds a run that ended with exit 0; else None and the note why the comparison is skipped."""
    if path is None:
        return None, "skipped: no --exp0142"
    if dry:
        return None, "skipped: off the registered horizon"
    d = Path(path)
    marker = d / "run.exit"
    if not marker.exists() or json.loads(marker.read_text()).get("exit_code") != 0:
        return None, "skipped: EXP-0142 is not valid (no run.exit with exit_code 0)"
    out: dict[Key, dict[str, str]] = {}
    with (d / ROWS_FILE).open() as fh:
        for line in fh:
            if f'"{tr.TTL_FIELD}": "{TTL}"' not in line:  # rows are `json.dumps(sort_keys=True)` lines
                continue
            r = json.loads(line)
            if str(r.get(tr.TTL_FIELD)) == str(TTL) and "ft_fund" in r:
                out[tr.key(r)] = {"ft_fund": r["ft_fund"]}
    return out, f"compared against {d.name}"


def checks(out: Path, rows: Sequence[Mapping[str, str]], jobs: Sequence[Mapping[str, Any]],
           reference: Mapping[Key, Mapping[str, str]] | None, exp0142: Mapping[Key, Mapping[str, str]] | None,
           exp0142_note: str, source_commit: str) -> dict[str, Any]:
    """Validity (D9) from the rows and the saved dataset. Deterministic: the same inputs give the same document but
    for its timing fields, so `--mode recompute` can compare."""
    con = store.connect()
    problems = rows_problems(rows, jobs)
    neutral, n_neutral = neutrality_problems(rows, reference)
    manifest = json.loads((out / MANIFEST_FILE).read_text())
    man_bad = store.verify(con, out / DATASET_DIR, manifest)
    replay_bad: list[str] = []
    replay_detail: list[dict[str, Any]] = []
    fund_bad: list[str] = []
    fund_cells: dict[str, Any] = {"sql_vs_observer_cells": 0, "episodes_vs_exp0142": 0}
    if man_bad:  # the files are not the manifest's: nothing read from them can be trusted
        replay_bad = ["replay and fund accounting not run: the dataset does not match its manifest"]
    else:
        try:
            store.attach_views(con, out / DATASET_DIR)
            replay_bad, replay_detail = replay_checks(con, rows)
            fund_bad, fund_cells = fund_checks(con, rows, exp0142)
        except Exception as exc:  # noqa: BLE001 - an unreadable dataset is a problem of the run, not a crash
            replay_bad = [f"replay or fund accounting failed: {type(exc).__name__}: {str(exc)[:200]}"]
    not_replayable = [list(row_key(r)) for r in rows if not ir.is_failure(r) and r.get("es_replayable") != "true"]
    allp = problems + neutral + [f"manifest: {m}" for m in man_bad] + replay_bad + fund_bad
    return {"problems": allp, "rows": len(rows), "jobs": len(jobs), "neutrality": n_neutral,
            "manifest": {"files": len(manifest["files"]), "problems": man_bad, "sha256": store.manifest_sha256(manifest),
                         "source_commit": manifest["source_commit"]},
            "replay": [{k: v for k, v in d.items() if not k.endswith("_seconds")} for d in replay_detail],
            "fund": {**fund_cells, "exp0142": exp0142_note}, "not_replayable": not_replayable,
            "_timing": {"replay": replay_detail}}


def report_doc(out: Path, rows: Sequence[Mapping[str, str]], chk: Mapping[str, Any], run_s: float) -> dict[str, Any]:
    """Reported (never deciding): bytes per episode and table, recording overhead per size and arm, conversion and
    upload seconds, replay against played seconds."""
    stats = [json.loads(line) for line in (out / STATS_FILE).read_text().splitlines()] if (out / STATS_FILE).exists() else []
    man = json.loads((out / MANIFEST_FILE).read_text())
    n = max(1, len([r for r in rows if not ir.is_failure(r)]))
    by_table: dict[str, dict[str, int]] = {}
    for f in man["files"]:
        t = by_table.setdefault(f["path"].split("/")[0], {"bytes": 0, "rows": 0})
        t["bytes"] += f["bytes"]
        t["rows"] += f["rows"]
    over: dict[str, dict[str, float]] = {}
    for r in rows:
        if not ir.is_failure(r) and "es_plain_seconds" in r:
            o = over.setdefault(f"{r['size']}/{r['arm']}", {"plain_seconds": 0.0, "recorded_seconds": 0.0, "episodes": 0})
            o["plain_seconds"] += float(r["es_plain_seconds"])
            o["recorded_seconds"] += float(r["es_seconds"])
            o["episodes"] += 1
    for o in over.values():
        o["overhead"] = o["recorded_seconds"] / o["plain_seconds"] - 1.0 if o["plain_seconds"] else float("nan")
    rp = chk["_timing"]["replay"]
    return {"format": REPORT_FORMAT, "change": CHANGE, "episodes": n, "run_seconds": run_s,
            "bytes_per_episode": {t: v["bytes"] / n for t, v in sorted(by_table.items())},
            "rows_per_episode": {t: v["rows"] / n for t, v in sorted(by_table.items())},
            "bytes_per_episode_total": sum(v["bytes"] for v in by_table.values()) / n,
            "overhead_per_size_arm": over,
            "convert_seconds": sum(s["convert_seconds"] for s in stats), "upload_seconds": sum(s["upload_seconds"] for s in stats),
            "replay_seconds": sum(d["replay_seconds"] for d in rp), "replay_played_seconds": sum(d["played_seconds"] for d in rp)}


# --- --mode run ---


def job_fingerprint() -> str:
    """Job construction and the recording seam: a resume needs the same."""
    from ..eval.events import record as rec

    return ir._sources([slice_jobs, _recording, play_event_job, comparable, row_diff, rec.episode_tables,
                        rec.static_tables]) + ":" + tr.job_fingerprint()


def run(out_dir: str | Path, *, exp0139: str | Path, turn_models: str, start_models: str, workers: int = 1,
        source_commit: str = "", dry_run: bool = False, exp0142: str | Path | None = None, upload: str | None = None,
        dataset: str | None = None,
        worlds: Mapping[int, int] | None = None, horizon: int | None = None, episodes: int | None = None,
        replicates: Sequence[int] | None = None, arms: Sequence[str] | None = None, segment_rows: int = 0,
        job_fn: Callable[[Mapping[str, Any]], dict[str, str]] = play_event_job,
        log: Callable[[str], None] = print) -> int:
    """The slice end to end, resumable on the same `out_dir`. Exit 0 valid, 2 invalid / refused."""
    filters = {k: (None if v is None else sorted(v.items()) if isinstance(v, Mapping) else
                   sorted(v) if isinstance(v, (list, tuple, set)) else v)
               for k, v in dict(worlds=worlds, horizon=horizon, episodes=episodes, replicates=replicates,
                                arms=arms).items()}
    if not dry_run:
        p = real_problems(exp0139, turn_models, start_models, source_commit, filters)
        if dataset is None and upload is None:
            p.append("a real run needs --dataset (or --upload): the dataset's name keys its episode ids, and two "
                     "datasets of one name would collide")
        ir.refuse(p)
    elif sr.input_problems(exp0139):
        raise ValueError("; ".join(sr.input_problems(exp0139)))
    out, src = Path(out_dir), Path(exp0139)
    dataset = dataset or (Path(upload).name if upload and upload.startswith("/") else upload) or out.name  # the dataset's name: its episodes' ids and `dataset` column
    doc = sr.load_selection(src / sr.SELECTION_FILE)
    pins = json.loads(json.dumps({
        "format": RUN_FORMAT, "dry_run": dry_run, "source_commit": source_commit, "host_arch": sr.host_arch(),
        "job_fingerprint": job_fingerprint() if job_fn is play_event_job else f"injected:{job_fn.__name__}",
        "engine_version": duckdb.__version__, "schema_sha256": hashlib.sha256(store.SCHEMA_PATH.read_bytes()).hexdigest(),
        "inputs_sha256": {sr.SELECTION_FILE: sr.SELECTION_SHA256, sr.LOCK_FILE: sr.LOCK_SHA256,
                          sr.REFERENCE_FILE: sr.REFERENCE_ROWS_SHA256},
        "turn_models": str(turn_models), "start_models": str(start_models), "filters": filters, "upload": upload, "dataset": dataset}))
    run_path = out / RUN_FILE
    if run_path.exists():
        bad = ir.resume_problems(json.loads(run_path.read_text()), pins)
        if bad:
            raise ValueError("; ".join(bad))
        log(f"[event_slice] resume in {out}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        ir._write_atomic(run_path, json.dumps({**pins, "started": time.time()}, indent=1, sort_keys=True) + "\n")
    for name in (sr.SELECTION_FILE, sr.LOCK_FILE):
        (out / name).write_bytes((src / name).read_bytes())
    jobs = slice_jobs(doc, out / sr.SELECTION_FILE, out, turn_models, start_models, dataset=dataset, worlds=worlds, horizon=horizon,
                      episodes=episodes, replicates=replicates, arms=arms)
    rows = ir.load_segments(out, EVENT_SEGMENT)
    done = {row_key(r) for r in rows}
    left = [j for j in jobs if tr.key(j) not in done]
    log(f"[event_slice] jobs: {len(jobs)} ({sum(bool(j['es_twin']) for j in jobs)} also played unrecorded; "
        f"{len(done)} saved, {len(left)} to play)")
    con = store.connect()
    upload_root = None
    if upload is not None:  # a path is a local directory standing in for the bucket (tests); a name is the bucket's
        upload_root = upload if upload.startswith("/") else f"{store.create_secret(con, store.read_env())}/{upload}"

    def on_rows(rs: list[dict[str, str]]) -> None:
        good = [r for r in rs if not ir.is_failure(r)]
        if good:
            close_segment(out, good, con, upload_root, log)
        ir.save_segment(out, EVENT_SEGMENT, rs)

    t0 = time.perf_counter()
    with ir.WorkerPool(job_fn, workers, out / ir.LIVE_FILE) as wp:
        new = wp.stream(left, on_rows, segment_rows or max(8, 4 * max(1, workers)), stamp=True)
    rows = sorted(rows + new, key=row_key)
    run_s = time.perf_counter() - t0
    ir._write_atomic(out / ROWS_FILE, ir._jsonl(rows))
    finish_dataset(out, con, source_commit, upload_root, dataset)
    reference = ss.load_reference(src / sr.REFERENCE_FILE)
    ref0142, note = load_exp0142(exp0142, dry_run or horizon is not None and horizon != HORIZONS[12])
    chk = checks(out, rows, jobs, reference, ref0142, note, source_commit)
    rep = {**report_doc(out, rows, chk, run_s), "checks": {k: v for k, v in chk.items() if k != "_timing"},
           "status": "invalid" if chk["problems"] else "valid", "dry_run": dry_run}
    ir._write_atomic(out / REPORT_FILE, json.dumps(rep, indent=1, sort_keys=True) + "\n")
    if chk["problems"]:
        log(f"[event_slice] invalid: {chk['problems'][:3]}")
        return INVALID_EXIT
    log(f"[event_slice] valid: {len(rows)} episodes, {rep['bytes_per_episode_total'] / 1024:.0f} KB each, "
        f"overhead {json.dumps({k: round(v['overhead'], 3) for k, v in rep['overhead_per_size_arm'].items()})}")
    return 0


# --- --mode recompute ---


def recompute(out_dir: str | Path, *, exp0139: str | Path, exp0142: str | Path | None = None,
              log: Callable[[str], None] = print) -> int:
    """Re-derive every check from the saved rows and dataset and compare with `report.json`: MATCH (0) or MISMATCH (2)."""
    out = Path(out_dir)
    pins = json.loads((out / RUN_FILE).read_text())
    saved = json.loads((out / REPORT_FILE).read_text())
    rows = [json.loads(x) for x in (out / ROWS_FILE).read_text().splitlines() if x]
    doc = sr.load_selection(out / sr.SELECTION_FILE)
    f = pins["filters"]
    jobs = slice_jobs(doc, out / sr.SELECTION_FILE, out, pins["turn_models"], pins["start_models"], dataset=pins["dataset"],
                      worlds={int(k): v for k, v in f["worlds"]} if f.get("worlds") else None, horizon=f.get("horizon"),
                      episodes=f.get("episodes"), replicates=f.get("replicates"), arms=f.get("arms"))
    reference = ss.load_reference(Path(exp0139) / sr.REFERENCE_FILE)
    dry = bool(pins["dry_run"]) or (f.get("horizon") is not None and f["horizon"] != HORIZONS[12])
    ref0142, note = load_exp0142(exp0142, dry)
    chk = checks(out, rows, jobs, reference, ref0142, note, pins["source_commit"])
    now = {k: v for k, v in chk.items() if k != "_timing"}
    mismatch = [k for k in now if k != "fund" and now[k] != saved["checks"].get(k)]
    if now["fund"]["sql_vs_observer_cells"] != saved["checks"]["fund"]["sql_vs_observer_cells"]:
        mismatch.append("fund")
    if chk["problems"] or mismatch:
        log(f"[event_slice] recompute MISMATCH: {mismatch or chk['problems'][:3]}")
        return INVALID_EXIT
    log(f"[event_slice] recompute MATCH ({len(rows)} rows, {len(chk['replay'])} replays, "
        f"{chk['fund']['sql_vs_observer_cells']} fund cells)")
    return 0


# --- the exit marker and CLI ---


def write_exit_marker(out_dir: str | Path, mode: str, code: int, error: str | None = None) -> Path:
    """`<out-dir>/<mode>.exit`, written atomically as the mode's very last act (as `m6_supply_ttl`'s)."""
    path = Path(out_dir) / f"{mode}.exit"
    doc = {"format": EXIT_FORMAT, "mode": mode, "exit_code": int(code), "error": error,
           "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "unix": time.time(),
           "host": socket.gethostname(), "pid": os.getpid()}
    ir._write_atomic(path, json.dumps(doc, sort_keys=True) + "\n")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("run", "recompute"), required=True)
    ap.add_argument("--exp0139", required=True, help="EXP-0139's artifacts/run directory (selection, lock, rows)")
    ap.add_argument("--exp0142", help="EXP-0142's artifacts/run directory (its ft_fund cells)")
    ap.add_argument("--turn-models", default="", help="EXP-0126 models.pt")
    ap.add_argument("--start-models", default="", help="EXP-0110 start_models.pt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--source-commit", default="")
    ap.add_argument("--upload", help="upload each segment to this dataset name in the bucket")
    ap.add_argument("--dataset", help="the dataset's name (default: --upload, else the out dir's name)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--worlds", help="dry run: the first n kept worlds per size, e.g. 12:2 (its keys = sizes played)")
    ap.add_argument("--horizon", type=int, help="dry run: one horizon (off 100 / 200: every job also plays unrecorded)")
    ap.add_argument("--episodes", type=int)
    ap.add_argument("--replicates", help="dry run: e.g. 0")
    ap.add_argument("--arms", help="dry run: e.g. k5_rf5")
    ap.add_argument("--segment-rows", type=int, default=0)
    a = ap.parse_args(argv)

    def arg_error(msg: str) -> NoReturn:
        write_exit_marker(a.out_dir, a.mode, INVALID_EXIT, f"argument error: {msg}")
        ap.error(msg)

    try:
        worlds = ir._sizes_arg(a.worlds)
    except ValueError as exc:
        arg_error(f"--worlds: {exc}")
    arms = [x for x in a.arms.split(",") if x] if a.arms else None
    if arms and set(arms) - set(ARMS):
        arg_error(f"--arms: unknown {sorted(set(arms) - set(ARMS))}")
    Path(a.out_dir, f"{a.mode}.exit").unlink(missing_ok=True)  # a stale marker must not end a new session
    code, error = ERROR_EXIT, None
    try:
        if a.mode == "recompute":
            code = recompute(a.out_dir, exp0139=a.exp0139, exp0142=a.exp0142)
        else:
            code = run(a.out_dir, exp0139=a.exp0139, turn_models=a.turn_models, start_models=a.start_models,
                       workers=a.workers, source_commit=a.source_commit, dry_run=a.dry_run, exp0142=a.exp0142,
                       upload=a.upload, dataset=a.dataset, worlds=worlds, horizon=a.horizon, episodes=a.episodes,
                       replicates=[int(x) for x in a.replicates.split(",")] if a.replicates else None, arms=arms,
                       segment_rows=a.segment_rows)
    except ValueError as exc:
        print(f"[event_slice] refused: {exc}", file=sys.stderr)
        code, error = INVALID_EXIT, f"refused: {exc}"
    except SystemExit as exc:  # the store's refusals (credentials file mode, empty key, dataset written once, ...)
        code = exc.code if isinstance(exc.code, int) else INVALID_EXIT  # a message is a refusal: exit 2, text in `error`
        error = None if isinstance(exc.code, int) or exc.code is None else f"refused: {exc.code}"
        if error:
            print(f"[event_slice] {error}", file=sys.stderr)
        code = 0 if exc.code is None else code
    except BaseException as exc:  # noqa: BLE001 - the marker must still appear; re-raised below
        error = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-4000:]
        write_exit_marker(a.out_dir, a.mode, ERROR_EXIT, error)
        raise
    write_exit_marker(a.out_dir, a.mode, code, error)
    return code


if __name__ == "__main__":
    sys.exit(main())
