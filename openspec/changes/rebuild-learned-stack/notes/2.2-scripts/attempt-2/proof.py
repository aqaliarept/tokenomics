"""Ruling 20's proof before attempt 2 runs (the superviser, 2026-12-01): every chain EXP-0156 attempt 1 solved and kept
(its 6 run rows and 5 timing rows) is solved again from its trace with the attempt-2 code, on the attempt-2 worker, and
every bound must be identical to the recorded value (no tolerance). Exit 0 identical, 2 any difference or problem.

  python proof.py <EXP-0156 artifacts/ceiling> <workers>
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tokenomics.eval import plan_ceiling as pc
from tokenomics.eval.plan_ceiling_read import load_trace


def solve(item: tuple[str, str, dict]) -> dict:
    src, trace, bounds = item
    world, play = load_trace(Path(trace))
    c = pc.chain(world, play)
    got = {b: r.value for b, r in c.bounds.items()}
    diff = {b: [bounds.get(b), got.get(b)] for b in set(bounds) | set(got) if bounds.get(b) != got.get(b)}
    return {"source": src, "trace": Path(trace).name, "identical": not diff and not c.problems, "differs": diff,
            "problems": c.problems}


def main(ceiling: str, workers: int) -> int:
    d = Path(ceiling)
    items = []
    for name in ("rows.jsonl", "timing_rows.jsonl"):
        for ln in (d / name).read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                items.append((name, str(d / "traces" / r["trace"]), r["bounds"]))
    with ProcessPoolExecutor(workers) as ex:
        out = list(ex.map(solve, items))
    for o in out:
        print(json.dumps(o, sort_keys=True))
    bad = [o for o in out if not o["identical"]]
    print(f"proof: {len(out) - len(bad)} of {len(out)} chains identical", file=sys.stderr)
    return 0 if out and not bad else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2])))
