"""`python -m tokenomics.eval.events <command>` (add-event-store D5-D7): convert, manifest, upload, verify, query.

    convert   --segment DIR --out DIR [--seg N]                 JSON lines -> Parquet, one thread
    manifest  --dataset DIR --source-commit SHA --out FILE      every file's SHA-256, bytes, rows; versions; host
    upload    --segment DIR --local DIR --name NAME [--seg N]   Parquet to the bucket, stored hashes read back
    verify    (--dataset DIR | --name NAME) --manifest FILE      MATCH (exit 0) or the differing files (exit 2)
    query     --sql FILE (--dataset DIR | --name NAME) --manifest FILE --out FILE   result with the query's hashes

Bucket access only through an in-memory DuckDB secret built from ~/.config/tokenomics/s3.env (mode 600, parsed,
never printed)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import store


def _con_and_root(a: argparse.Namespace) -> tuple[Any, str]:
    con = store.connect()
    if getattr(a, "name", None):
        return con, f"{store.create_secret(con, store.read_env())}/{a.name}"
    return con, str(a.dataset)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tokenomics.eval.events", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--segment", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--seg", type=int, default=0)
    m = sub.add_parser("manifest")
    m.add_argument("--dataset", type=Path, required=True)
    m.add_argument("--source-commit", required=True)
    m.add_argument("--out", type=Path, required=True)
    u = sub.add_parser("upload")
    u.add_argument("--segment", type=Path, required=True)
    u.add_argument("--local", type=Path, required=True)
    u.add_argument("--name", required=True)
    u.add_argument("--seg", type=int, default=0)
    for name in ("verify", "query"):
        v = sub.add_parser(name)
        g = v.add_mutually_exclusive_group(required=True)
        g.add_argument("--dataset", type=Path)
        g.add_argument("--name")
        v.add_argument("--manifest", type=Path, required=True)
        if name == "query":
            v.add_argument("--sql", type=Path, required=True)
            v.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "convert":
        print(json.dumps(store.convert(a.segment, a.out, None, a.seg), sort_keys=True))
        return 0
    if a.cmd == "manifest":
        con = store.connect()
        man = store.build_manifest(con, a.dataset, source_commit=a.source_commit)
        a.out.write_text(store.manifest_text(man))
        print(f"manifest {a.out}: {len(man['files'])} files, sha256 {store.manifest_sha256(man)}")
        return 0
    if a.cmd == "upload":
        con = store.connect()
        remote = f"{store.create_secret(con, store.read_env())}/{a.name}"
        bad = store.upload(con, a.segment, a.local, remote, a.seg)
        print("MATCH" if not bad else f"MISMATCH {bad}")
        return 0 if not bad else 2
    man = json.loads(a.manifest.read_text())
    con, root = _con_and_root(a)
    if a.cmd == "verify":
        bad = store.verify(con, root, man)
        print("MATCH" if not bad else "MISMATCH\n" + "\n".join(bad))
        return 0 if not bad else 2
    out = store.run_query(con, a.sql, root, man)
    a.out.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"{a.out}: {len(out['rows'])} rows, query sha256 {out['query_sha256'][:12]}…, manifest sha256 "
          f"{out['manifest_sha256'][:12]}…, duckdb {out['engine_version']}, {out['host_arch']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
