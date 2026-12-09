"""The event record on the gate's job path (add-gate-v4; the events-first rule, CLAUDE.md, ADR-0065): an opt-in
`--record-events` on a run that plays through `gate_cli._run_job`.

A job marked by `mark_jobs` carries its dataset name, its episode id (`record.episode_id(dataset, job key)`) and a work
directory; `_run_job` then plays the env as a recording system (`env.record_events`, read by `build_system(...,
record_events=True)` at reset) and `record_episode` writes the episode's tables there. The row is the unrecorded row
(the record only reads). After each executed batch the parent merges the work directories into one segment
(`m6_event_slice.close_segment`: JSON lines → Parquet under `<out>/events/dataset/`), and `finish` writes the world
configurations and `<out>/events/manifest.json` (`m6_event_slice.finish_dataset`). `events/record.py` and
`gate_cli._worker_init`, which pre-registrations pin, are used as they are. Nothing here runs without the flag, so
every unrecorded path (sets v1 to v3, their reports) is unchanged."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

EVENTS_DIR = "events"
WORK = "work"
FIELDS = ("es_dataset", "es_episode_id", "es_work")  # job fields of a recorded job (never written into a row)


def job_key_text(job: Mapping[str, Any]) -> str:
    """The job's key as the dataset names it (`episodes.job_key`): the gate's (world, episode, subject, replicate)."""
    return json.dumps([job["world"], int(job["episode"]), job["subject"], int(job["replicate"])])


def mark_jobs(jobs: Sequence[dict], out: Path, dataset: str, sizes: Sequence[int]) -> list[dict]:
    """The jobs, those at `sizes` marked to record into `<out>/events/work/<episode id>/`."""
    from .events import record

    marked = []
    for j in jobs:
        if int(j["size"]) in sizes:
            eid = record.episode_id(dataset, job_key_text(j))
            j = {**j, "es_dataset": dataset, "es_episode_id": eid,
                 "es_work": str(out / EVENTS_DIR / WORK / str(eid))}
        marked.append(j)
    return marked


def record_episode(job: Mapping[str, Any], env: Any, seconds: float) -> None:
    """Write a played recorded episode's tables into its work directory (`record.episode_tables`, the store's
    segment writer)."""
    from .events import record, store

    tables = record.episode_tables(
        env.config, record.Played(env.episode_stats, env, seconds), arm=str(job["subject"]), world=str(job["world"]),
        world_seed=int(job["world_seed"]), seed=int(job["episode"]), horizon=int(env.horizon),
        producer_turns=bool(getattr(env, "producer_turns", False)), job_key=job_key_text(job),
        dataset=str(job["es_dataset"]))
    work = Path(str(job["es_work"]))
    work.mkdir(parents=True, exist_ok=True)
    writer = store.SegmentWriter(work)
    record.write_episode(writer, int(job["es_episode_id"]), tables)
    writer.close()


def close_batch(out: Path, con: Any, log: Callable[[str], None] = print) -> int:
    """Merge every work directory under `<out>/events/work/` that holds files (the episodes recorded since the last
    merge, a crash's left-overs included) into one segment; none: nothing written. A marker
    `<out>/events/segments/event_NNNN.jsonl` names the segment's episodes (it also numbers the next segment). Returns
    the episodes merged."""
    from ..train import m6_event_slice as es
    from ..train import m6_indep_read as ir

    base = out / EVENTS_DIR
    root = base / WORK
    rows = [{"es_work": str(d), "es_episode_id": d.name} for d in sorted(root.iterdir())
            if d.is_dir() and any(d.iterdir())] if root.is_dir() else []
    if not rows:
        return 0
    entry = es.close_segment(base, rows, con, None, log)
    seg = base / ir.SEGMENTS
    seg.mkdir(parents=True, exist_ok=True)
    ir._write_atomic(seg / f"{es.EVENT_SEGMENT}_{entry['segment']:04d}.jsonl",
                     "".join(json.dumps({"es_episode_id": r["es_episode_id"]}) + "\n" for r in rows))
    return len(rows)


def finish(out: Path, con: Any, source_commit: str, dataset: str) -> dict[str, Any]:
    """The dataset's world configurations and its manifest (`<out>/events/manifest.json`)."""
    from ..train import m6_event_slice as es

    return es.finish_dataset(out / EVENTS_DIR, con, source_commit, None, dataset)


def verify(out: Path, con: Any) -> list[str]:
    """The dataset against its manifest (empty: MATCH)."""
    from ..train import m6_event_slice as es
    from .events import store

    base = out / EVENTS_DIR
    return store.verify(con, base / es.DATASET_DIR, json.loads((base / es.MANIFEST_FILE).read_text()))


def episode_ids(out: Path, con: Any) -> set[int]:
    """The episode ids the dataset holds."""
    from ..train import m6_event_slice as es
    from .events import store

    store.attach_views(con, out / EVENTS_DIR / es.DATASET_DIR)
    return {int(r[0]) for r in con.execute("select episode_id from episodes").fetchall()}


def missing_episodes(out: Path, con: Any, rows: Sequence[Mapping[str, Any]], dataset: str,
                     sizes: Sequence[int]) -> list[str]:
    """Rows at the recorded sizes whose episode is not in the dataset, and dataset episodes no row names."""
    from .events import record

    want = {record.episode_id(dataset, job_key_text(r)): f"{r['world']}/{r['episode']} {r['subject']} "
            f"r{r['replicate']}" for r in rows if int(r["size"]) in sizes}
    have = episode_ids(out, con)
    return ([f"not recorded: {w}" for i, w in sorted(want.items()) if i not in have]
            + [f"no row: episode {i}" for i in sorted(have - set(want))])
