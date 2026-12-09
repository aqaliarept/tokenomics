"""Ruling 83 fact (b): every gate v3 registry world (any split or status) that the rebuild's records touch.

Sources (rebuild EXP-0156 to EXP-0179): every *.jsonl / *.csv row under the EXP dirs carrying a world id and an episode
seed; every event dataset's `episodes` table under /srv/research/event-data (world, world_seed, episode_seed); the
T list (`rb_worlds.train_list()`, every training draw), the V list (`valid_worlds.json`) and V's extension draws.
Overlap = a registry world id, a registry (generator, world_seed) pair, or a registry episode seed.
Run from tokenomics/: OMP_NUM_THREADS=1 ../.venv/bin/python ../openspec/changes/rebuild-learned-stack/notes/82-scripts/overlap83.py
"""
from __future__ import annotations

import collections
import csv
import glob
import json
import os
import sys

csv.field_size_limit(sys.maxsize)
ROOT = "/srv/research/tokenomics/"
EXPS = [f"{ROOT}experiments/EXP-{n:04d}-rb-" for n in range(156, 180)]


def registry() -> tuple[dict, dict, dict]:
    reg = json.load(open(ROOT + "tokenomics/tokenomics/eval/registry/worlds_v3.json"))["entries"]
    ids = {e["id"]: (e["split"], e["status"]) for e in reg}
    wseed = {(e["generator"]["generator"], e["world_seed"]): e["id"] for e in reg}
    eps = {s: e["id"] for e in reg for s in e["episode_seeds"]}
    return ids, wseed, eps


def rows() -> collections.Counter:
    seen: collections.Counter = collections.Counter()
    for pre in EXPS:
        for d in glob.glob(pre + "*"):
            for f in glob.glob(d + "/**/*.jsonl", recursive=True) + glob.glob(d + "/**/*.csv", recursive=True):
                if os.path.getsize(f) > 300e6:
                    continue
                try:
                    if f.endswith(".jsonl"):
                        it = (json.loads(x) for x in open(f))
                    else:
                        it = csv.DictReader(open(f))
                    for r in it:
                        if not isinstance(r, dict):
                            continue
                        w = r.get("world")
                        g = r.get("gate_row") if isinstance(r.get("gate_row"), dict) else {}
                        e = r.get("episode", r.get("episode_seed", g.get("episode")))
                        if w or e:
                            seen[(str(w), int(e) if str(e).lstrip("-").isdigit() else None, None, "row")] += 1
                except (ValueError, UnicodeDecodeError, OSError):
                    continue
    return seen


def datasets() -> collections.Counter:
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads = 1")
    con.execute("SET memory_limit = '400MB'")
    seen: collections.Counter = collections.Counter()
    files = [f for n in range(156, 180) for f in glob.glob(f"/srv/research/event-data/EXP-{n:04d}*/**/episodes/*.parquet",
                                                           recursive=True)]
    for f in files:
        for w, ws, es in con.execute(f"select world, world_seed, episode_seed from read_parquet('{f}')").fetchall():
            seen[(w, es, ws, "dataset")] += 1
    return seen, len(files)


def lists() -> collections.Counter:
    sys.path.insert(0, ROOT + "tokenomics")
    from tokenomics.train import rb_worlds as rw

    seen: collections.Counter = collections.Counter()
    for e in rw.train_list():
        for s in e.episode_seeds:
            seen[(e.id, s, (e.generator["generator"], e.world_seed), "T")] += 1
    v = json.load(open(ROOT + "experiments/EXP-0156-rb-v-ceiling/artifacts/v_select/valid_worlds.json"))["worlds"]
    for e in v:
        for s in e["episode_seeds"]:
            seen[(e["id"], s, (e["generator"]["generator"], e["world_seed"]), "V")] += 1
    for tag, d in rw.extension_draws():
        seen[(f"ext:{tag}", None, d, "V-ext")] += 1
    return seen


if __name__ == "__main__":
    ids, wseed, eps = registry()
    hits = collections.defaultdict(set)
    r = rows()
    ds, nfiles = datasets()
    li = lists()
    print("rows", sum(r.values()), "dataset episodes", sum(ds.values()), "from", nfiles, "files", "list entries", len(li))
    for src in (r, ds, li):
        for (w, e, ws, kind) in src:
            if w in ids:
                hits[("id", w, ids[w])].add(kind)
            if e in eps:
                hits[("episode_seed", eps[e], ids[eps[e]])].add(f"{kind}:{w}")
            if isinstance(ws, tuple) and ws in wseed:
                hits[("world_seed", wseed[ws], ids[wseed[ws]])].add(f"{kind}:{w}")
    for k in sorted(hits):
        print(k, sorted(hits[k])[:6])
    print("sealed touched:", sorted({k[1] for k in hits if k[2][0] == "sealed"}))
    print("registry worlds touched:", sorted({k[1] for k in hits}))
