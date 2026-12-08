"""Driver tables (rebuild-learned-stack enrichments (b) and (d); the events-first rule): `label_decision` (the labeller's
decision beside the driver's on every recorded state; required by the final DAgger run's pre-registration) and
`plan_investment` (a planner's wanted fraction of each investment; for any read where a planner drives).

Beside the pinned recording files (`schema.sql`, `store.py`, `record.py` are fingerprinted whole by pre-registrations
with data): its own schema (`driver_schema.sql`), the same key columns and Parquet layout under the dataset, its own
views, and a manifest that lists the driver tables' files beside the episode tables' (so `store.verify` passes). A
dataset without driver tables reads, verifies and replays exactly as before; the replay reads only the episode tables.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from . import store

SCHEMA_PATH = Path(__file__).parent / "driver_schema.sql"
SCHEMA_VERSION = 1


def parse_schema() -> dict[str, list[tuple[str, str]]]:
    return store.parse_schema(SCHEMA_PATH)


TABLES = tuple(parse_schema())


def write(writer: store.SegmentWriter, episode_id: int, tables: Mapping[str, Iterable[Mapping[str, Any]]]) -> None:
    """A job's driver-table rows into its work directory (the episode tables' writer; keys added)."""
    for table, rows in tables.items():
        if table not in TABLES:
            raise ValueError(f"{table} is not a driver table ({TABLES})")
        writer.write(table, episode_id, rows)


def convert(segment: Path, target: str | Path, con: Any, seg: int) -> dict[str, dict[str, int]]:
    """The segment's driver tables to Parquet (only those with rows: a dataset without them stays as before)."""
    stats: dict[str, dict[str, int]] = {}
    for table, cols in parse_schema().items():
        if not (Path(segment) / f"{table}.jsonl.gz").exists():
            continue
        dest = f"{str(target).rstrip('/')}/{table}/seg_{seg:04d}.parquet"
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        con.execute(f"COPY ({store._select(table, segment, cols)}) TO '{dest}' (FORMAT parquet, COMPRESSION zstd)")
        rows = con.execute(f"SELECT count(*) FROM read_parquet('{dest}')").fetchone()[0]
        stats[table] = {"rows": int(rows), "bytes": Path(dest).stat().st_size}
    return stats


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
    return man


def attach_views(con: Any, dataset: Path | str) -> list[str]:
    """One view per driver table present in the dataset (after `store.attach_views`); returns the tables attached."""
    tables = present(dataset)
    for table in tables:
        con.execute(f"CREATE OR REPLACE VIEW {table} AS SELECT * FROM "
                    f"read_parquet('{str(dataset).rstrip('/')}/{table}/*.parquet')")
    return tables
