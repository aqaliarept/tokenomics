"""Driver tables (rebuild-learned-stack enrichments (b) and (d); the events-first rule): `label_decision` (the labeller's
decision beside the driver's on every recorded state; required by the final DAgger run's pre-registration) and
`plan_investment` (a planner's wanted fraction of each investment; for any read where a planner drives) and
`decision_intent` (a learned student's pre-decode intent on its decisions; schema version 2, rebuild ruling 68).

Beside the pinned recording files (`schema.sql`, `store.py`, `record.py` are fingerprinted whole by pre-registrations
with data): its own schema (`driver_schema.sql`), the same key columns and Parquet layout under the dataset, its own
views, and a manifest that lists the driver tables' files beside the episode tables' (so `store.verify` passes). A
dataset without driver tables reads, verifies and replays exactly as before; the replay reads only the episode tables.
"""

from __future__ import annotations

import contextlib
import hashlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from . import store

SCHEMA_PATH = Path(__file__).parent / "driver_schema.sql"  # hashed whole by a frozen pre-registration: never edited
SCHEMA_V3_PATH = Path(__file__).parent / "driver_schema_v3.sql"  # tables added from version 3 on (ruling 75)
SCHEMA_V4_PATH = Path(__file__).parent / "driver_schema_v4.sql"  # tables added from version 4 on (ruling 77)
SCHEMA_V5_PATH = Path(__file__).parent / "driver_schema_v5.sql"  # tables added from version 5 on (ruling 77, round C)
SCHEMA_VERSION = 5  # 2: + decision_intent (68); 3: + accept_rule (75); 4: + accept_parallel (77); 5: + accept_offplan,
# accept_head (77, round C); additive


def parse_schema() -> dict[str, list[tuple[str, str]]]:
    return store.parse_schema(SCHEMA_PATH) | store.parse_schema(SCHEMA_V3_PATH) | store.parse_schema(SCHEMA_V4_PATH) | \
        store.parse_schema(SCHEMA_V5_PATH)


TABLES = tuple(parse_schema())


def write(writer: store.SegmentWriter, episode_id: int, tables: Mapping[str, Iterable[Mapping[str, Any]]]) -> None:
    """A job's driver-table rows into its work directory (the episode tables' writer; keys added)."""
    for table, rows in tables.items():
        if table not in TABLES:
            raise ValueError(f"{table} is not a driver table ({TABLES})")
        writer.write(table, episode_id, rows)


def in_segment(segment: Path) -> list[str]:
    return [t for t in TABLES if (Path(segment) / f"{t}.jsonl.gz").exists()]


def convert(segment: Path, target: str | Path, con: Any, seg: int, tables: Sequence[str] | None = None
            ) -> dict[str, dict[str, int]]:
    """The segment's driver tables to Parquet, local or an `s3://` prefix (only those with rows: a dataset without them
    stays as before)."""
    stats: dict[str, dict[str, int]] = {}
    remote = str(target).startswith("s3://")
    for table, cols in parse_schema().items():
        if table not in in_segment(segment) or (tables is not None and table not in tables):
            continue
        dest = f"{str(target).rstrip('/')}/{table}/seg_{seg:04d}.parquet"
        if not remote:
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
        con.execute(f"COPY ({store._select(table, segment, cols)}) TO '{dest}' (FORMAT parquet, COMPRESSION zstd)")
        rows = con.execute(f"SELECT count(*) FROM read_parquet('{dest}')").fetchone()[0]
        stats[table] = {"rows": int(rows), "bytes": store.file_sha256(con, dest)[1]}
    return stats


def upload(con: Any, segment: Path, local: Path | str, remote: str, seg: int = 0) -> list[str]:
    """`store.upload` for the segment's driver tables (the same rules: an equal stored object counts as uploaded, a
    different one is refused, every object's SHA-256 read back against the local file's)."""
    names = in_segment(segment)
    todo = []
    for table in names:
        name = f"{table}/seg_{seg:04d}.parquet"
        path = f"{remote.rstrip('/')}/{name}"
        if not con.execute(f"SELECT count(*) FROM glob('{path}')").fetchone()[0]:
            todo.append(table)
        elif store.file_sha256(con, path) != store.file_sha256(con, f"{str(local).rstrip('/')}/{name}"):
            raise SystemExit(f"{path} exists and differs from the local file: a dataset is written once")
    if todo:
        convert(segment, remote, con, seg, todo)
    return [f"{t}/seg_{seg:04d}.parquet: the stored object differs from the local file" for t in names
            if store.file_sha256(con, f"{remote.rstrip('/')}/{t}/seg_{seg:04d}.parquet")
            != store.file_sha256(con, f"{str(local).rstrip('/')}/{t}/seg_{seg:04d}.parquet")]


def present(dataset: Path | str) -> list[str]:
    return [t for t in TABLES if any(Path(dataset).glob(f"{t}/seg_*.parquet"))]


def build_manifest(con: Any, dataset: Path | str, *, source_commit: str, name: str = "") -> dict[str, Any]:
    """`store.build_manifest` plus every driver table's files and the driver schema's hash (when any is present)."""
    man = store.build_manifest(con, dataset, source_commit=source_commit, name=name)
    tables = present(dataset)
    if not tables:
        return man
    for table in tables:
        for p in sorted(Path(dataset).glob(f"{table}/seg_*.parquet")):
            sha, size = store.file_sha256(con, p)
            rows = con.execute(f"SELECT count(*) FROM read_parquet('{p}')").fetchone()[0]
            man["files"].append({"path": f"{table}/{p.name}", "sha256": sha, "bytes": size, "rows": int(rows)})
    man["driver_tables"] = {"tables": tables, "schema_version": SCHEMA_VERSION,
                            "schema_sha256": hashlib.sha256(SCHEMA_PATH.read_bytes()).hexdigest()}
    if set(tables) & set(store.parse_schema(SCHEMA_V3_PATH)):  # only datasets holding a version-3 table name it
        man["driver_tables"]["schema_v3_sha256"] = hashlib.sha256(SCHEMA_V3_PATH.read_bytes()).hexdigest()
    if set(tables) & set(store.parse_schema(SCHEMA_V4_PATH)):  # likewise version 4
        man["driver_tables"]["schema_v4_sha256"] = hashlib.sha256(SCHEMA_V4_PATH.read_bytes()).hexdigest()
    if set(tables) & set(store.parse_schema(SCHEMA_V5_PATH)):  # likewise version 5
        man["driver_tables"]["schema_v5_sha256"] = hashlib.sha256(SCHEMA_V5_PATH.read_bytes()).hexdigest()
    return man


def attach_views(con: Any, roots: Path | str | Iterable[Path | str]) -> list[str]:
    """One view per driver table over every root that holds it (`store.attach_views`' roots: a dataset directory or
    `s3://` prefix, a glob over datasets, or a list); returns the tables attached. Call after `store.attach_views`."""
    rs = [str(roots)] if isinstance(roots, (str, Path)) else [str(r) for r in roots]
    attached = []
    for table in TABLES:
        files = [f"{r.rstrip('/')}/{table}/*.parquet" for r in rs]
        files = [f for f in files if con.execute(f"SELECT count(*) FROM glob('{f}')").fetchone()[0]]
        if not files:
            continue
        arg = repr(files[0]) if len(files) == 1 else repr(files)
        con.execute(f"CREATE OR REPLACE VIEW {table} AS SELECT * FROM read_parquet({arg})")
        attached.append(table)
    return attached


@contextlib.contextmanager
def with_driver_views(siblings: Sequence[Path | str] = ()) -> Iterator[None]:
    """Inside the block `store.attach_views` also attaches the driver tables (for `store.run_query`, whose code is
    pinned: it looks the function up at call time), over its roots and `siblings`: datasets of driver tables only, keyed
    by the same `episode_id`s as an episode dataset of the query."""
    orig = store.attach_views

    def both(con: Any, roots: Any) -> None:
        orig(con, roots)
        rs = [roots] if isinstance(roots, (str, Path)) else list(roots)
        attach_views(con, rs + [str(r) for r in siblings])

    store.attach_views = both  # type: ignore[assignment]
    try:
        yield
    finally:
        store.attach_views = orig  # type: ignore[assignment]


def _has_episode_tables(con: Any, root: Path | str) -> bool:
    """A dataset root with episode tables; a sibling dataset of driver tables only has none."""
    return bool(con.execute(f"SELECT count(*) FROM glob('{str(root).rstrip('/')}/episodes/*.parquet')").fetchone()[0])


def run_query(con: Any, sql_file: Path, datasets: Any, manifests: Any) -> dict[str, Any]:
    """`store.run_query` with the driver tables' views (the store CLI's `query`). A dataset of driver tables only (a
    sibling: no episode tables) is verified against its manifest and joins through its views; the episode datasets
    and their manifests go to `store.run_query` as before; the result names the siblings' manifests too."""
    roots = [datasets] if isinstance(datasets, (str, Path)) else list(datasets)
    mans = [manifests] if isinstance(manifests, Mapping) else list(manifests)
    if len(roots) != len(mans):
        raise ValueError(f"{len(roots)} datasets but {len(mans)} manifests")
    pairs = list(zip(roots, mans))
    sib = [(r, m) for r, m in pairs if not _has_episode_tables(con, r)]
    eps = [(r, m) for r, m in pairs if _has_episode_tables(con, r)]
    for r, m in sib:
        bad = store.verify(con, r, m)
        if bad:
            raise ValueError(f"the driver dataset {r} differs from its manifest: {bad[:3]}")
    with with_driver_views([r for r, _ in sib]):
        res = store.run_query(con, sql_file, [r for r, _ in eps], [m for _, m in eps])
    if sib:
        res["driver_manifests_sha256"] = {str(m.get("dataset") or r): store.manifest_sha256(m) for r, m in sib}
    return res
