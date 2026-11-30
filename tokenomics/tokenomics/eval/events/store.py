"""The prototype event store (add-event-store D5-D7, task 0.2): gzip'd JSON lines per table written with the standard
library, then typed Parquet (zstd, one thread) through DuckDB on local files. No bucket, no credentials.

`schema.sql` is the one definition of the columns (`parse_schema`); `row_dict` turns a domain event row into the JSON
object a line holds. NaN is NULL; dict-valued fields are JSON text of `[[key, value], ...]` pairs."""

from __future__ import annotations

import gzip
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import fields
from pathlib import Path
from typing import Any

from ...domain import events as ev

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
KEY_COLUMNS = ("episode_id", "cycle", "seq")
STATIC_TABLES = ("episodes", "world_producers", "world_sheets", "demand_schedule", "shock_schedule")
ENGINE_VERSION = "1.5.6"


def parse_schema(path: Path = SCHEMA_PATH) -> dict[str, list[tuple[str, str]]]:
    """table -> [(column, DuckDB type)] in schema order."""
    out: dict[str, list[tuple[str, str]]] = {}
    for m in re.finditer(r"CREATE TABLE (\w+) \((.*?)\);", path.read_text(), re.S):
        cols = []
        for part in m.group(2).split(","):
            name, typ = part.strip().split(" ", 1)
            cols.append((name, typ.strip()))
        out[m.group(1)] = cols
    return out


def _scalar(v: Any) -> Any:
    return None if isinstance(v, float) and math.isnan(v) else v


def row_dict(row: object) -> dict[str, Any]:
    """The JSON object of one event row (no episode_id / seq)."""
    out: dict[str, Any] = {}
    for f in fields(row):  # type: ignore[arg-type]
        v = getattr(row, f.name)
        t = str(f.type)
        if t.startswith("Pairs"):
            out[f.name] = json.dumps([[k, x] for k, x in v], separators=(",", ":"))
        elif t.startswith("tuple["):
            out[f.name] = [_scalar(x) for x in v]
        else:
            out[f.name] = _scalar(v)
    return out


def events_by_table(event_log: Iterable[Iterable[object]]) -> dict[str, list[dict[str, Any]]]:
    """Every recorded row of an episode as per-table dicts in emission order (cycle order, then the order the domain
    emitted them)."""
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cycle_events in event_log:
        for row in cycle_events:
            out[ev.table_of(row)].append(row_dict(row))
    return out


def with_keys(episode_id: int, rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Add episode_id and seq (position among the table's rows of that cycle)."""
    seen: dict[int, int] = defaultdict(int)
    out = []
    for r in rows:
        c = int(r["cycle"])
        out.append({"episode_id": episode_id, "seq": seen[c], **r})
        seen[c] += 1
    return out


class SegmentWriter:
    """gzip'd JSON lines, one file per table, under `directory` (a segment). Append-only; `close` flushes."""

    def __init__(self, directory: Path) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._files: dict[str, Any] = {}
        self.rows: dict[str, int] = defaultdict(int)

    def write(self, table: str, episode_id: int, rows: Iterable[Mapping[str, Any]]) -> None:
        fh = self._files.get(table)
        if fh is None:
            fh = self._files[table] = gzip.open(self.dir / f"{table}.jsonl.gz", "at", compresslevel=6)
        for r in with_keys(episode_id, rows):
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
            self.rows[table] += 1

    def close(self) -> None:
        for fh in self._files.values():
            fh.close()
        self._files = {}

    def bytes(self) -> dict[str, int]:
        return {p.name.removesuffix(".jsonl.gz"): p.stat().st_size for p in sorted(self.dir.glob("*.jsonl.gz"))}


def connect(memory: str = "400MB") -> Any:
    """In-process DuckDB, one thread and a memory cap (the research VM is small; one thread also keeps the Parquet
    bytes reproducible)."""
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads = 1")
    con.execute(f"SET memory_limit = '{memory}'")
    return con


def convert(segment: Path, out_dir: Path, con: Any | None = None) -> dict[str, dict[str, int]]:
    """JSON lines of one segment -> typed Parquet `<out_dir>/<table>/seg.parquet`, rows sorted by the key. Returns
    per table {rows, bytes}."""
    con = con or connect()
    schema = parse_schema()
    stats: dict[str, dict[str, int]] = {}
    for table, cols in schema.items():
        src = Path(segment) / f"{table}.jsonl.gz"
        dest = Path(out_dir) / table / "seg.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        spec = ", ".join(f"'{n}': '{t}'" for n, t in cols)
        if src.exists():
            query = (f"SELECT * FROM read_json('{src}', format='newline_delimited', columns={{{spec}}}) "
                     "ORDER BY episode_id, cycle, seq")
        else:  # a table with no row in this segment (e.g. no shocks) still gets its typed, empty file
            query = f"SELECT * FROM (SELECT {', '.join(f'CAST(NULL AS {t}) AS {n}' for n, t in cols)}) WHERE false"
        con.execute(f"COPY ({query}) TO '{dest}' (FORMAT parquet, COMPRESSION zstd)")
        rows = con.execute(f"SELECT count(*) FROM read_parquet('{dest}')").fetchone()[0]
        stats[table] = {"rows": int(rows), "bytes": dest.stat().st_size}
    return stats


def attach_views(con: Any, parquet_root: Path) -> None:
    """One view per table over its Parquet files, named as the table, so analyses are plain SQL."""
    for table in parse_schema():
        d = Path(parquet_root) / table
        if d.exists():
            con.execute(f"CREATE OR REPLACE VIEW {table} AS SELECT * FROM read_parquet('{d}/*.parquet')")


def read_table(con: Any, table: str, episode_id: int) -> list[dict[str, Any]]:
    """An episode's rows of one table in key order, as dicts (without episode_id / seq)."""
    cols = [n for n, _ in parse_schema()[table] if n not in ("episode_id", "seq")]
    res = con.execute(f"SELECT {', '.join(cols)} FROM {table} WHERE episode_id = ? ORDER BY cycle, seq",
                      [episode_id])
    return [dict(zip(cols, r)) for r in res.fetchall()]
