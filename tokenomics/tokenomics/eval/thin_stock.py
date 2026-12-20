"""add-gate-v4 ruling 23, task 9.5: the event queries behind EXP-0190's reading, a thin stock that follows demand
(DIAGNOSTICS 72). The director's scratch queries (`/srv/research/scratch/pv183/r190_*.py`), ported unchanged in
substance to `eval/events/analyses/`, each file named literally here (DIAGNOSTICS 69).

Each query reads a temp table `ep` (episode_id, arm, world, episode_seed) of the episodes it covers, built from a
world pattern and a list of arms; `thin_stock_match.sql` also reads `match_kind` (kind). `RUNS` holds the runs that
give ruling 23's numbers; `main` plays them on a dataset and writes every result row (column names and values) with
the query's and the manifest's sha256.

    python -m tokenomics.eval.thin_stock --dataset D --manifest M --out results.json"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ANALYSES = Path(__file__).resolve().parent / "events" / "analyses"
QUERIES = {
    "lost": ANALYSES / "thin_stock_lost.sql",
    "other": ANALYSES / "thin_stock_other.sql",
    "rise": ANALYSES / "thin_stock_rise.sql",
    "match": ANALYSES / "thin_stock_match.sql",
    "tier": ANALYSES / "thin_stock_tier.sql",
    "cap": ANALYSES / "thin_stock_cap.sql",
}
CANDIDATE, TWIN = "candidate", "twin:candidate"
MEMBER = "entity_planner_buyahead_k5_rf5_ex_nocap/shock_reactive"  # sets the baseline on 39 of 40 shocked guards
HEAVY_MEMBER = "entity_planner_buyahead_k5_rf5_ex_nocap/makeable_split"
LOSING_MEMBER = "entity_planner_buyahead_k5_rf5_ex_nocap/even_split_rotating"  # the best on dev-ws_heavy-12-calm-01
RUNS: tuple[dict[str, Any], ...] = (
    {"name": "lost_guard12", "query": "lost", "worlds": "dev-sparse_wide-12-shocked-%", "arms": [CANDIDATE, TWIN, MEMBER]},
    {"name": "lost_guard42", "query": "lost", "worlds": "dev-sparse_wide-42-shocked-%", "arms": [CANDIDATE, TWIN]},
    {"name": "other_guard12", "query": "other", "worlds": "dev-sparse_wide-12-shocked-%",
     "arms": [CANDIDATE, TWIN, MEMBER]},
    {"name": "other_guard42", "query": "other", "worlds": "dev-sparse_wide-42-shocked-%", "arms": [CANDIDATE, TWIN]},
    {"name": "rise12", "query": "rise", "worlds": "dev-%-12-%", "arms": [CANDIDATE, MEMBER, HEAVY_MEMBER]},
    {"name": "match_consumer12", "query": "match", "worlds": "dev-%-12-%", "arms": [CANDIDATE, MEMBER],
     "kind": "consumer"},
    {"name": "match_input12", "query": "match", "worlds": "dev-%-12-%", "arms": [CANDIDATE, MEMBER],
     "kind": "replenishment"},
    {"name": "tier12", "query": "tier", "worlds": "dev-%-12-%", "arms": [CANDIDATE, MEMBER]},
    {"name": "cap_losing12", "query": "cap", "worlds": "dev-ws_heavy-12-calm-01", "arms": [CANDIDATE, LOSING_MEMBER]},
    {"name": "cap_guard12", "query": "cap", "worlds": "dev-sparse_wide-12-shocked-%", "arms": [CANDIDATE, MEMBER]},
)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _plain(v: Any) -> Any:
    if hasattr(v, "is_integer"):
        return float(v)
    return v if isinstance(v, (int, str, type(None))) else str(v)


def run_one(con: Any, spec: Mapping[str, Any]) -> dict[str, Any]:
    con.execute("DROP TABLE IF EXISTS ep")
    con.execute("CREATE TEMP TABLE ep AS SELECT episode_id, arm, world, episode_seed FROM episodes "
                "WHERE world LIKE ? AND arm IN (SELECT unnest(?))", [spec["worlds"], list(spec["arms"])])
    con.execute("DROP TABLE IF EXISTS match_kind")
    con.execute("CREATE TEMP TABLE match_kind AS SELECT ? AS kind", [spec.get("kind", "consumer")])
    n = con.execute("SELECT arm, count(*) FROM ep GROUP BY 1 ORDER BY 1").fetchall()
    cur = con.execute(QUERIES[spec["query"]].read_text())
    cols = [d[0] for d in cur.description]
    return {"spec": dict(spec), "episodes": {a: int(c) for a, c in n}, "columns": cols,
            "rows": [[_plain(x) for x in r] for r in cur.fetchall()]}


def run(dataset: Path, manifest: Path, specs: Sequence[Mapping[str, Any]] = RUNS) -> dict[str, Any]:
    from .events import store

    con = store.connect()
    con.execute("SET threads = 1")
    con.execute("SET memory_limit = '400MB'")
    store.attach_views(con, dataset)
    return {"format": "thin-stock-results-v1", "manifest_sha256": _sha(manifest),
            "queries": {k: {"file": p.name, "sha256": _sha(p)} for k, p in QUERIES.items()},
            "results": {s["name"]: run_one(con, s) for s in specs}}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tokenomics.eval.thin_stock", allow_abbrev=False)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", help="comma-separated run names (default: every run)")
    args = ap.parse_args(argv)
    specs = [s for s in RUNS if not args.runs or s["name"] in args.runs.split(",")]
    doc = run(Path(args.dataset), Path(args.manifest), specs)
    Path(args.out).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(f"[thin_stock] {len(doc['results'])} runs -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
