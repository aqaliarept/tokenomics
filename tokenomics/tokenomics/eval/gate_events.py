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
from typing import Any, Callable, Collection, Mapping, Sequence

EVENTS_DIR = "events"
WORK = "work"
FIELDS = ("es_dataset", "es_episode_id", "es_work")  # job fields of a recorded job (never written into a row)


def job_key_text(job: Mapping[str, Any]) -> str:
    """The job's key as the dataset names it (`episodes.job_key`): the gate's (world, episode, subject, replicate)."""
    return json.dumps([job["world"], int(job["episode"]), job["subject"], int(job["replicate"])])


def recorded(size: object, subject: object, sizes: Collection[int], candidate_sizes: Collection[int] = ()) -> bool:
    """Whether a play records: every play at `sizes`; at `candidate_sizes` only the candidate's plays (the candidate and
    its shock-free twin; add-gate-v4 ruling 2: at 42 the preview records the candidate alone)."""
    from .gate import CANDIDATE, TWIN

    return int(size) in sizes or (int(size) in candidate_sizes and str(subject) in (CANDIDATE, TWIN))


def mark_jobs(jobs: Sequence[dict], out: Path, dataset: str, sizes: Sequence[int],
              candidate_sizes: Collection[int] = ()) -> list[dict]:
    """The jobs that record (`recorded`) marked to record into `<out>/events/work/<episode id>/`."""
    from .events import record

    marked = []
    for j in jobs:
        if recorded(j["size"], j["subject"], sizes, candidate_sizes):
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


def _readable(d: Path) -> bool:
    """Every table file of a work directory decompresses whole (a kill mid-write leaves a truncated member)."""
    import gzip

    try:
        for p in d.glob("*.jsonl.gz"):
            with gzip.open(p, "rb") as fh:
                while fh.read(1 << 20):
                    pass
        return True
    except (OSError, EOFError):
        return False


def _settle_pending(base: Path) -> None:
    """A marker written before its merge (`event_NNNN.jsonl.pending`) after a crash: kept (renamed final) when its
    segment's Parquet exists and none of its work directories remain (the merge finished), else removed (the merge
    did not finish: its work directories are merged again under the same number)."""
    from ..train import m6_event_slice as es
    from ..train import m6_indep_read as ir

    seg = base / ir.SEGMENTS
    for pending in sorted(seg.glob(f"{es.EVENT_SEGMENT}_*.jsonl.pending")) if seg.is_dir() else []:
        n = int(pending.name.split("_")[1].split(".")[0])
        ids = [json.loads(x)["es_episode_id"] for x in pending.read_text().splitlines() if x.strip()]
        merged = ((base / es.DATASET_DIR / "episodes" / f"seg_{n:04d}.parquet").exists()
                  and not any((base / WORK / str(i)).exists() for i in ids))
        if merged:
            pending.replace(pending.with_suffix(""))
        else:
            pending.unlink()


def close_batch(out: Path, con: Any, keep: Collection[int], log: Callable[[str], None] = print) -> int:
    """Merge into one segment every work directory under `<out>/events/work/` whose episode id is in `keep` (the
    episodes whose rows are on disk) and whose files read whole; every other one is deleted (an orphan of a crash
    between the tables and the row: its job is played again, so merging it too would double its episode). The marker
    `<out>/events/segments/event_NNNN.jsonl` names the segment's episodes; it is written (as `.pending`) before
    `close_segment` deletes the work directories and made final after, so a crash cannot reuse a segment number.
    Returns the episodes merged."""
    import shutil

    from ..train import m6_event_slice as es
    from ..train import m6_indep_read as ir

    base = out / EVENTS_DIR
    root = base / WORK
    _settle_pending(base)
    rows = []
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        if not d.is_dir():
            continue
        if d.name.isdigit() and int(d.name) in keep and any(d.iterdir()) and _readable(d):
            rows.append({"es_work": str(d), "es_episode_id": d.name})
        else:
            shutil.rmtree(d)
    if not rows:
        return 0
    seg = base / ir.SEGMENTS
    seg.mkdir(parents=True, exist_ok=True)
    n = len(list(seg.glob(f"{es.EVENT_SEGMENT}_*.jsonl")))  # close_segment numbers the segment the same way
    pending = seg / f"{es.EVENT_SEGMENT}_{n:04d}.jsonl.pending"
    ir._write_atomic(pending, "".join(json.dumps({"es_episode_id": r["es_episode_id"]}) + "\n" for r in rows))
    entry = es.close_segment(base, rows, con, None, log)
    if entry["segment"] != n:
        raise RuntimeError(f"segment numbered {entry['segment']}, its marker {n}")  # internal invariant
    pending.replace(pending.with_suffix(""))
    return len(rows)


def recorded_ids(rows: Sequence[Mapping[str, Any]], dataset: str, sizes: Collection[int],
                 candidate_sizes: Collection[int] = ()) -> set[int]:
    """The episode ids of the rows that record (what a merge keeps)."""
    from .events import record

    return {record.episode_id(dataset, job_key_text(r)) for r in rows
            if recorded(r["size"], r["subject"], sizes, candidate_sizes)}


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
                     sizes: Sequence[int], candidate_sizes: Collection[int] = ()) -> list[str]:
    """Rows at the recorded sizes whose episode is not in the dataset, and dataset episodes no row names."""
    from .events import record

    want = {record.episode_id(dataset, job_key_text(r)): f"{r['world']}/{r['episode']} {r['subject']} "
            f"r{r['replicate']}" for r in rows if recorded(r["size"], r["subject"], sizes, candidate_sizes)}
    have = episode_ids(out, con)
    return ([f"not recorded: {w}" for i, w in sorted(want.items()) if i not in have]
            + [f"no row: episode {i}" for i in sorted(have - set(want))])


def replay_problems(out: Path, con: Any, episode_id: int) -> list[str]:
    """One recorded episode replayed from its Parquet tables (`events.replay`): its event tables and episode row must
    equal the recorded ones (the director's third check before intermediates go). Empty: exact."""
    from ..train import m6_event_slice as es
    from .events import replay, store

    store.attach_views(con, out / EVENTS_DIR / es.DATASET_DIR)
    tables = replay.load_tables(con, episode_id)
    replayed, row = replay.replay_episode(tables)
    bad = replay.compare_rows({t: store.read_table(con, t, episode_id) for t in replay.ev.TABLES}, replayed)
    diff = replay.compare_episode_row(tables["episodes"][0]["row"], row)
    return [] if not bad and not diff else [f"replay of episode {episode_id} differs: {dict(list(bad.items())[:2])} "
                                            f"{diff}"]


UNITS_QUERY = "fill_by_placement_v2.sql"  # add-gate-v4 D9: units by placement cycle, open orders' parts counting


def unit_problems(out: Path, con: Any, rows: Sequence[Any], dataset: str, sizes: Collection[int],
                  candidate_sizes: Collection[int] = ()) -> list[str]:
    """add-gate-v4 D9: every recorded row's delivered units against the event query (`analyses/<UNITS_QUERY>`):
    the whole episode against `fulfilled_units`, and, on a row of a set with a warm-up W, the orders placed after
    cycle W against `aw_units` (and those placed in cycles 1 to W against `start_units`). Empty: MATCH. A shock-free
    twin's row is not checked: the query leaves twins out (`arm NOT LIKE 'twin%'`), and a report that records the
    candidate records its twin too (add-gate-v4 9.4: found by the report's dry run, a twin read 0 units)."""
    from ..train import m6_event_slice as es
    from .events import record, store

    from . import gate as G

    store.attach_views(con, out / EVENTS_DIR / es.DATASET_DIR)
    q = (Path(__file__).parent / "events" / "analyses" / UNITS_QUERY).read_text()
    by: dict[int, list[tuple[int, float]]] = {}
    orders: dict[int, list[tuple[int, float]]] = {}
    for eid, placed, ordered, units in con.execute(f"SELECT episode_id, placed, ordered, units FROM ({q})").fetchall():
        by.setdefault(int(eid), []).append((int(placed), float(units)))
        orders.setdefault(int(eid), []).append((int(placed), float(ordered)))
    bad = []
    for r in rows:
        if not recorded(r.size, r.subject, sizes, candidate_sizes) or r.subject == G.TWIN:
            continue
        key = {"world": r.world, "episode": r.episode, "subject": r.subject, "replicate": r.replicate}
        eid = record.episode_id(dataset, job_key_text(key))
        got = by.get(eid, [])
        where = f"{r.world}/{r.episode} {r.subject} r{r.replicate}"
        if r.fulfilled_units is not None and abs(sum(u for _, u in got) - r.fulfilled_units) > 1e-9:
            bad.append(f"{where}: {sum(u for _, u in got):g} units by the event query, the row {r.fulfilled_units:g}")
        if G.has_after_warmup(r):
            w = int(r.warmup_cycles)
            after = sum(u for c, u in got if c > w)
            start = sum(u for c, u in got if c <= w)
            if abs(after - r.aw_units) > 1e-9 or abs(start - r.start_units) > 1e-9:
                bad.append(f"{where}: after / before W {after:g} / {start:g} by the event query, the row "
                           f"{r.aw_units} / {r.start_units}")
        if G.has_blocks(r):  # add-gate-v4 ruling 17: each block's delivered units equal the query's
            from .warmup import BLOCKS

            for lo, hi in BLOCKS:
                q_units = sum(u for c, u in got if lo <= c <= hi)
                q_ordered = sum(o for c, o in orders.get(eid, []) if lo <= c <= hi)
                if abs(q_units - getattr(r, f"b{lo}_{hi}_units")) > 1e-9 or abs(
                        q_ordered - getattr(r, f"b{lo}_{hi}_ordered")) > 1e-9:
                    bad.append(f"{where}: block {lo}-{hi} {q_ordered:g} ordered / {q_units:g} units by the event "
                               f"query, the row {getattr(r, f'b{lo}_{hi}_ordered')} / "
                               f"{getattr(r, f'b{lo}_{hi}_units')}")
    return bad
