"""Ruling 20's proof before attempt 2 runs (the superviser, 2026-12-01): every chain EXP-0156 attempt 1 solved and kept
(its 6 run rows and 5 timing rows) is solved again from its trace with the attempt-2 code, on the attempt-2 worker.
Attempt 1 ran on `artifacts/host.json`'s CPU (AMD EPYC-Milan). On the same CPU model every bound must be identical; on
another model each bound must be within 1e-9 relative, both models are recorded and any difference beyond one unit
in the last place is flagged. Exit 0 when the rule holds, 2 otherwise.

  python proof.py <EXP-0156 artifacts/ceiling> <workers>
"""
from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tokenomics.eval import plan_ceiling as pc
from tokenomics.eval.plan_ceiling_read import load_trace


def _cpu() -> str:
    with open("/proc/cpuinfo") as fh:
        return next(ln.split(":", 1)[1].strip() for ln in fh if ln.lower().startswith("model name"))


def solve(item: tuple[str, str, dict]) -> dict:
    src, trace, bounds = item
    world, play = load_trace(Path(trace))
    c = pc.chain(world, play)
    got = {b: r.value for b, r in c.bounds.items()}
    diff = {b: [bounds.get(b), got.get(b)] for b in set(bounds) | set(got) if bounds.get(b) != got.get(b)}
    rel_ok = all(a is not None and g is not None and abs(a - g) <= 1e-9 * max(1.0, abs(a)) for a, g in diff.values())
    beyond = {b: v for b, v in diff.items()
              if v[0] is None or v[1] is None or abs(v[0] - v[1]) > math.ulp(max(abs(v[0]), abs(v[1])))}
    return {"source": src, "trace": Path(trace).name, "identical": not diff and not c.problems,
            "within_1e-9": rel_ok and not c.problems, "differs": diff, "beyond_last_bit": beyond,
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
    then = json.loads((d.parent / "host.json").read_text())["cpu"]
    now = _cpu()
    same = then == now
    for o in out:
        print(json.dumps(o, sort_keys=True))
    bad = [o for o in out if not (o["identical"] if same else o["within_1e-9"])]
    flagged = [o["trace"] for o in out if o["beyond_last_bit"]]
    print(json.dumps({"attempt_1_cpu": then, "this_cpu": now, "rule": "identical" if same else "within 1e-9 relative",
                      "chains": len(out), "failing": len(bad), "beyond_last_bit": flagged}, sort_keys=True))
    print(f"proof: {len(out) - len(bad)} of {len(out)} chains pass ({'identical' if same else 'within 1e-9'}); "
          f"CPU then {then!r}, now {now!r}; beyond the last bit: {flagged}", file=sys.stderr)
    return 0 if out and not bad else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2])))
