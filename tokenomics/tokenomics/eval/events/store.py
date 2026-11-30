"""The event store (add-event-store D5-D7): gzip'd JSON lines per segment and table written with the standard library,
then typed Parquet (zstd, one thread) through DuckDB, a manifest with every file's SHA-256, and verify / query. Local
files and, through an in-memory DuckDB secret built from `~/.config/tokenomics/s3.env`, the bucket.

`schema.sql` is the one definition of the columns (`parse_schema`); `row_dict` turns a domain event row into the JSON
object a line holds. NaN is NULL; dict-valued fields are JSON text of `[[key, value], ...]` pairs. Dataset layout:
`<root>/<dataset>/<table>/seg_<NNNN>.parquet` and `<root>/<dataset>/manifest.json`; a dataset is written once."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import platform
import re
import stat
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import fields
from pathlib import Path
from typing import Any

from ...domain import events as ev

HERE = Path(__file__).parent
SCHEMA_PATH = HERE / "schema.sql"
VIEWS_PATH = HERE / "views.sql"
SCHEMA_VERSION = 1
KEY_COLUMNS = ("episode_id", "cycle", "seq")
STATIC_TABLES = ("episodes", "world_config", "demand_schedule", "shock_schedule")
DIGEST_KEYED = {"world_config": ("config_digest",)}  # tables keyed by a digest instead of (episode, cycle, seq)
VIEW_TABLES = ("world_producers", "world_sheets")  # views over world_config (views.sql), never files
ENGINE_VERSION = "1.5.6"
ENV_FILE = Path(os.environ.get("EVENTS_S3_ENV", str(Path.home() / ".config/tokenomics/s3.env")))


def key_columns(table: str) -> tuple[str, ...]:
    return DIGEST_KEYED.get(table, KEY_COLUMNS)


def parse_schema(path: Path = SCHEMA_PATH) -> dict[str, list[tuple[str, str]]]:
    """table -> [(column, DuckDB type)] in schema order."""
    text = re.sub(r"--[^\n]*", "", path.read_text())
    out: dict[str, list[tuple[str, str]]] = {}
    for m in re.finditer(r"CREATE TABLE (\w+) \((.*?)\);", text, re.S):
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
        self._digests: dict[str, set[str]] = defaultdict(set)
        self.rows: dict[str, int] = defaultdict(int)

    def _file(self, table: str) -> Any:
        fh = self._files.get(table)
        if fh is None:
            fh = self._files[table] = gzip.open(self.dir / f"{table}.jsonl.gz", "at", compresslevel=6)
        return fh

    def write(self, table: str, episode_id: int, rows: Iterable[Mapping[str, Any]]) -> None:
        fh = self._file(table)
        for r in with_keys(episode_id, rows):
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
            self.rows[table] += 1

    def write_digest_keyed(self, table: str, rows: Iterable[Mapping[str, Any]]) -> None:
        """A table keyed by a digest column: one row per digest in the segment (repeats are dropped)."""
        (key,) = DIGEST_KEYED[table]
        fh = self._file(table)
        for r in rows:
            if r[key] in self._digests[table]:
                continue
            self._digests[table].add(r[key])
            fh.write(json.dumps(dict(r), separators=(",", ":")) + "\n")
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


def _select(table: str, segment: Path, cols: list[tuple[str, str]]) -> str:
    src = Path(segment) / f"{table}.jsonl.gz"
    spec = ", ".join(f"'{n}': '{t}'" for n, t in cols)
    if src.exists():
        order = ", ".join(key_columns(table))
        return (f"SELECT * FROM read_json('{src}', format='newline_delimited', columns={{{spec}}}) ORDER BY {order}")
    # a table with no row in this segment (e.g. no shocks) still gets its typed, empty file
    return f"SELECT * FROM (SELECT {', '.join(f'CAST(NULL AS {t}) AS {n}' for n, t in cols)}) WHERE false"


def convert(segment: Path, target: str | Path, con: Any | None = None, seg: int = 0,
            tables: Iterable[str] | None = None) -> dict[str, dict[str, int]]:
    """JSON lines of one segment -> typed Parquet `<target>/<table>/seg_<NNNN>.parquet`, rows sorted by the key; `target`
    is a directory or an `s3://` prefix (a secret must exist on `con`). Returns per table {rows, bytes}; bytes of a
    remote file are read back from the bucket."""
    con = con or connect()
    remote = str(target).startswith("s3://")
    stats: dict[str, dict[str, int]] = {}
    for table, cols in parse_schema().items():
        if tables is not None and table not in tables:
            continue
        dest = f"{str(target).rstrip('/')}/{table}/seg_{seg:04d}.parquet"
        if not remote:
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
        con.execute(f"COPY ({_select(table, segment, cols)}) TO '{dest}' (FORMAT parquet, COMPRESSION zstd)")
        rows = con.execute(f"SELECT count(*) FROM read_parquet('{dest}')").fetchone()[0]
        size = con.execute(f"SELECT octet_length(content) FROM read_blob('{dest}')").fetchone()[0] if remote \
            else Path(dest).stat().st_size
        stats[table] = {"rows": int(rows), "bytes": int(size)}
    return stats


def file_sha256(con: Any, path: str | Path) -> tuple[str, int]:
    """SHA-256 and size of a stored file, local or `s3://` (read through DuckDB: one file in memory at a time)."""
    sha, size = con.execute(f"SELECT sha256(content), octet_length(content) FROM read_blob('{path}')").fetchone()
    return sha, int(size)


def build_manifest(con: Any, dataset: Path | str, *, source_commit: str, host_arch: str | None = None,
                   name: str = "") -> dict[str, Any]:
    """Every Parquet file of the dataset with SHA-256, bytes and rows, plus its name (the `dataset` column of its
    episodes), the schema version, engine version, source commit and host architecture."""
    import duckdb

    files = []
    for table in parse_schema():
        for p in sorted(Path(dataset).glob(f"{table}/seg_*.parquet")):
            sha, size = file_sha256(con, p)
            rows = con.execute(f"SELECT count(*) FROM read_parquet('{p}')").fetchone()[0]
            files.append({"path": f"{table}/{p.name}", "sha256": sha, "bytes": size, "rows": int(rows)})
    return {"format": "event-manifest-v1", "dataset": name, "schema_version": SCHEMA_VERSION, "engine": "duckdb",
            "engine_version": duckdb.__version__, "source_commit": source_commit,
            "host_arch": host_arch or platform.machine(), "schema_sha256": hashlib.sha256(
                SCHEMA_PATH.read_bytes()).hexdigest(), "files": files}


def manifest_text(manifest: Mapping[str, Any]) -> str:
    return json.dumps(manifest, indent=1, sort_keys=True) + "\n"


def manifest_sha256(manifest: Mapping[str, Any]) -> str:
    return hashlib.sha256(manifest_text(manifest).encode()).hexdigest()


def verify(con: Any, dataset: Path | str, manifest: Mapping[str, Any]) -> list[str]:
    """Problems of a dataset (local directory or `s3://` prefix) against its manifest: a missing file, a different
    SHA-256, size or row count. Empty = MATCH."""
    problems = []
    for f in manifest["files"]:
        path = f"{str(dataset).rstrip('/')}/{f['path']}"
        try:
            sha, size = file_sha256(con, path)
            rows = con.execute(f"SELECT count(*) FROM read_parquet('{path}')").fetchone()[0]
        except Exception as exc:  # noqa: BLE001 - reported as a problem, not raised
            problems.append(f"{f['path']}: unreadable ({type(exc).__name__})")
            continue
        if sha != f["sha256"] or size != f["bytes"]:
            problems.append(f"{f['path']}: hash or size differs from the manifest")
        elif rows != f["rows"]:
            problems.append(f"{f['path']}: {rows} rows, manifest says {f['rows']}")
    return problems


def attach_views(con: Any, roots: Path | str | Iterable[Path | str]) -> None:
    """One view per table over its Parquet files, named as the table, then the world views of `views.sql`, so analyses
    are plain SQL. `roots` is a dataset directory or `s3://` prefix, a glob over datasets (`s3://b/events/v1/*`), or a
    list of them: the views then union the datasets (`episode_id` is unique across them, ruling 10). A world
    configuration stored in several datasets is one row (`SELECT DISTINCT`), so the world views never double."""
    rs = [str(roots)] if isinstance(roots, (str, Path)) else [str(r) for r in roots]
    for table in parse_schema():
        files = [f"{r.rstrip('/')}/{table}/*.parquet" for r in rs]
        arg = repr(files[0]) if len(files) == 1 else repr(files)
        distinct = "DISTINCT " if table in DIGEST_KEYED else ""
        con.execute(f"CREATE OR REPLACE VIEW {table} AS SELECT {distinct}* FROM read_parquet({arg})")
    con.execute(VIEWS_PATH.read_text())


def run_query(con: Any, sql_file: Path, datasets: Path | str | Sequence[Path | str],
              manifests: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Run an analysis file over one or several datasets (one manifest each, in order); the result carries the query's
    SHA-256, every manifest's SHA-256 (`manifests_sha256`, by dataset name; `manifest_sha256` when there is exactly one:
    what a reading pins), the engine version and the host architecture (design D7, ruling 10)."""
    import duckdb

    roots = [datasets] if isinstance(datasets, (str, Path)) else list(datasets)
    mans = [manifests] if isinstance(manifests, Mapping) else list(manifests)
    if len(roots) != len(mans):
        raise ValueError(f"{len(roots)} datasets but {len(mans)} manifests")
    text = Path(sql_file).read_text()
    attach_views(con, roots)
    cur = con.execute(text)
    cols = [d[0] for d in cur.description]
    shas = {str(m.get("dataset") or r): manifest_sha256(m) for r, m in zip(roots, mans)}
    out: dict[str, Any] = {"query": str(sql_file), "query_sha256": hashlib.sha256(text.encode()).hexdigest(),
                           "manifests_sha256": shas, "engine_version": duckdb.__version__,
                           "host_arch": platform.machine(), "columns": cols, "rows": [list(r) for r in cur.fetchall()]}
    if len(mans) == 1:
        out["manifest_sha256"] = manifest_sha256(mans[0])
    return out


def read_table(con: Any, table: str, episode_id: int) -> list[dict[str, Any]]:
    """An episode's rows of one table in key order, as dicts (without episode_id / seq)."""
    cols = [n for n, _ in parse_schema()[table] if n not in ("episode_id", "seq")]
    res = con.execute(f"SELECT {', '.join(cols)} FROM {table} WHERE episode_id = ? ORDER BY cycle, seq",
                      [episode_id])
    return [dict(zip(cols, r)) for r in res.fetchall()]


def read_config(con: Any, digest: str) -> str:
    return con.execute("SELECT config FROM world_config WHERE config_digest = ?", [digest]).fetchone()[0]


# --- the bucket (credentials only through an in-memory DuckDB secret) ---


def read_env(path: Path = ENV_FILE) -> dict[str, str]:
    """Parse (never source) the credentials file; refused unless mode 600."""
    mode = stat.S_IMODE(path.stat().st_mode)
    if mode != 0o600:
        raise SystemExit(f"{path} must be mode 600 (is {mode:o})")
    out: dict[str, str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            out[key.strip()] = value.strip()
    return out


def _quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def create_secret(con: Any, env: Mapping[str, str]) -> str:
    """An in-memory S3 secret; returns the bucket's `s3://<bucket>/events/v1` root. Values are never printed."""
    for key in ("S3_BUCKET", "S3_ACCESS_KEY", "S3_SECRET_KEY"):
        if not env.get(key):
            raise SystemExit(f"{key} empty in {ENV_FILE}")
    location = env.get("S3_LOCATION") or "hel1"
    endpoint = env.get("S3_ENDPOINT", "")
    if endpoint:  # another S3-compatible server (tests): scheme://host[:port], path-style addressing
        use_ssl, host, style = not endpoint.startswith("http://"), endpoint.split("://", 1)[-1].rstrip("/"), "path"
    else:
        use_ssl, host, style = True, f"{location}.your-objectstorage.com", "vhost"
    con.execute("INSTALL httpfs")
    con.execute("LOAD httpfs")
    con.execute(
        "CREATE OR REPLACE SECRET events_s3 (TYPE s3, "
        f"KEY_ID {_quote(env['S3_ACCESS_KEY'])}, SECRET {_quote(env['S3_SECRET_KEY'])}, "
        f"ENDPOINT {_quote(host)}, REGION {_quote(location)}, URL_STYLE {_quote(style)}, "
        f"USE_SSL {'true' if use_ssl else 'false'})")
    return f"s3://{env['S3_BUCKET']}/events/v{SCHEMA_VERSION}"


def upload(con: Any, segment: Path, local: Path | str, remote: str, seg: int = 0,
           tables: Iterable[str] | None = None) -> list[str]:
    """Write one segment's Parquet to the bucket (the same COPY, one thread, as the local file) and compare each stored
    object's SHA-256, read back, with the local file's. Returns problems (empty = MATCH). A dataset is written once:
    refuses when an object already exists under the prefix."""
    names = [t for t in parse_schema() if tables is None or t in tables]
    for table in names:
        path = f"{remote.rstrip('/')}/{table}/seg_{seg:04d}.parquet"
        if con.execute(f"SELECT count(*) FROM glob('{path}')").fetchone()[0]:
            raise SystemExit(f"{path} exists: a dataset is written once")
    convert(segment, remote, con, seg, names)
    problems = []
    for table in names:
        name = f"{table}/seg_{seg:04d}.parquet"
        if file_sha256(con, f"{remote.rstrip('/')}/{name}") != file_sha256(con, f"{str(local).rstrip('/')}/{name}"):
            problems.append(f"{name}: the stored object differs from the local file")
    return problems
