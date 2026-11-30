"""Environment check for the event store (add-event-store, design.md D5-D7).

JSON lines -> typed Parquet (zstd) -> query, on files; then, when the bucket credentials exist, the same
Parquet written to the bucket, its stored bytes hashed and a glob query run against it. Leaves one small
object, events/_smoke/smoke.parquet, overwritten on every run.

Usage:  /srv/research/tokenomics/.venv/bin/python scripts/events/events_smoke.py [--local-only]

Credentials: ~/.config/tokenomics/s3.env (mode 600; see s3.env.example). The file is parsed, never
sourced; its values go into an in-memory DuckDB secret and are never printed, logged or written elsewhere.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import stat
import sys
import tempfile
from pathlib import Path

import duckdb

ENV_FILE = Path(os.environ.get("EVENTS_S3_ENV", str(Path.home() / ".config/tokenomics/s3.env")))
COLUMNS = {
    "episode_id": "UBIGINT", "cycle": "USMALLINT", "seq": "UINTEGER",
    "producer": "VARCHAR", "units": "BIGINT", "price": "FLOAT",
}
ROWS = 5000


def connect() -> duckdb.DuckDBPyConnection:
    """One thread and a memory cap: the research VM has 2 cores and little free RAM; one thread also
    makes the Parquet bytes reproducible."""
    con = duckdb.connect()
    con.execute("SET threads = 1")
    con.execute("SET memory_limit = '400MB'")
    return con


def read_env(path: Path) -> dict[str, str]:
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


def quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def create_secret(con: duckdb.DuckDBPyConnection, env: dict[str, str]) -> str:
    """An in-memory S3 secret for the bucket; returns the bucket's s3:// root for event data."""
    for key in ("S3_BUCKET", "S3_ACCESS_KEY", "S3_SECRET_KEY"):
        if not env.get(key):
            raise SystemExit(f"{key} empty in {ENV_FILE}")
    location = env.get("S3_LOCATION") or "hel1"
    endpoint = env.get("S3_ENDPOINT", "")
    if endpoint:  # another S3-compatible server (tests): scheme://host[:port], path-style addressing
        use_ssl = not endpoint.startswith("http://")
        host = endpoint.split("://", 1)[-1].rstrip("/")
        style = "path"
    else:
        use_ssl, host, style = True, f"{location}.your-objectstorage.com", "vhost"
    con.execute("INSTALL httpfs")
    con.execute("LOAD httpfs")
    con.execute(
        "CREATE OR REPLACE SECRET events_s3 (TYPE s3, "
        f"KEY_ID {quote(env['S3_ACCESS_KEY'])}, SECRET {quote(env['S3_SECRET_KEY'])}, "
        f"ENDPOINT {quote(host)}, REGION {quote(location)}, URL_STYLE {quote(style)}, "
        f"USE_SSL {'true' if use_ssl else 'false'})"
    )
    return f"s3://{env['S3_BUCKET']}/events"


def write_parquet(con: duckdb.DuckDBPyConnection, source: Path, target: str) -> None:
    columns = ", ".join(f"{quote(name)}: {quote(kind)}" for name, kind in COLUMNS.items())
    con.execute(
        f"COPY (SELECT * FROM read_json({quote(str(source))}, format = 'newline_delimited', "
        f"columns = {{{columns}}}) ORDER BY episode_id, cycle, seq) "
        f"TO {quote(target)} (FORMAT parquet, COMPRESSION zstd)"
    )


def main() -> int:
    local_only = "--local-only" in sys.argv[1:]
    con = connect()
    want = (sum(n % 7 for n in range(ROWS)), ROWS)
    with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:  # /tmp is a small tmpfs on the research VM
        source = Path(tmp) / "events.jsonl.gz"
        with gzip.open(source, "wt") as handle:
            for n in range(ROWS):
                handle.write(json.dumps({
                    "episode_id": n // 500, "cycle": n % 100, "seq": n,
                    "producer": f"p{n % 12}", "units": n % 7, "price": n / 3,
                }) + "\n")
        local = Path(tmp) / "events.parquet"
        write_parquet(con, source, str(local))
        got = con.execute(f"SELECT sum(units), count(*) FROM read_parquet({quote(str(local))})").fetchone()
        if got != want:
            print(f"local round trip MISMATCH: want {want} got {got}")
            return 1
        local_sha = hashlib.sha256(local.read_bytes()).hexdigest()
        print(f"local: MATCH (duckdb {duckdb.__version__}, {local.stat().st_size} bytes, {ROWS} rows)")

        if local_only:
            return 0
        if not ENV_FILE.exists():
            print(f"bucket: skipped (no {ENV_FILE}; copy scripts/events/s3.env.example there, chmod 600)")
            return 0
        root = create_secret(con, read_env(ENV_FILE))
        remote = f"{root}/_smoke/smoke.parquet"
        write_parquet(con, source, remote)
        remote_sha, size = con.execute(
            f"SELECT sha256(content), octet_length(content) FROM read_blob({quote(remote)})").fetchone()
        if remote_sha != local_sha:
            print(f"bucket hash MISMATCH: stored object ({size} bytes) differs from the local file")
            return 1
        got = con.execute(
            f"SELECT sum(units), count(*) FROM read_parquet({quote(root + '/_smoke/*.parquet')})").fetchone()
        if got != want:
            print(f"bucket query MISMATCH: want {want} got {got}")
            return 1
        print("bucket: MATCH (write, stored hash equals the local file's, glob query)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
