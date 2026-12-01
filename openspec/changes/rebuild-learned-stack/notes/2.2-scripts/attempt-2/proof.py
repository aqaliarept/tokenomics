"""Ruling 20's proof before attempt 2 runs (the superviser, 2026-12-01): every chain EXP-0156 attempt 1 solved and kept
(its 6 run rows and 5 timing rows) is played again in memory with the attempt-2 code, on the attempt-2 worker, the way
attempt 1's `play_job` played it (the member's episode, then the chain on the in-memory play), and compared with the
recorded bounds; the replayed play's units and demand / shock digests must equal the recorded row's.

Not from the traces: a trace's JSON round trip (`sort_keys`) rebuilds the play's dicts in sorted order, which changes
the programs' row and column order and moves the interior-point result by a few units in the last place (EXP-0156
attempt 2, DIAGNOSTICS 49); attempt 1 recorded the in-memory solve.

Attempt 1 ran on `artifacts/host.json`'s CPU (AMD EPYC-Milan). On the same CPU model every bound must be identical; on
another model each bound must be within 1e-9 relative, both models are recorded and any difference beyond one unit
in the last place is flagged. Exit 0 when the rule holds, 2 otherwise.

  python proof.py <EXP-0156 artifacts> <workers>
"""
from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tokenomics.eval import plan_ceiling as pc
from tokenomics.eval import plan_ceiling_read as r


def _cpu() -> str:
    with open("/proc/cpuinfo") as fh:
        return next(ln.split(":", 1)[1].strip() for ln in fh if ln.lower().startswith("model name"))


def _init() -> None:
    r._init(r.HORIZON)


def solve(item: tuple[str, dict, dict]) -> dict:
    """One kept row: play its member's episode in memory and solve the chain on that play."""
    src, member_job, row = item
    obs, units, st = r._play(member_job)
    c = pc.chain(obs.world, obs.play())
    got = {b: x.value for b, x in c.bounds.items()}
    bounds = row["bounds"]
    diff = {b: [bounds.get(b), got.get(b)] for b in set(bounds) | set(got) if bounds.get(b) != got.get(b)}
    rel_ok = all(a is not None and g is not None and abs(a - g) <= 1e-9 * max(1.0, abs(a)) for a, g in diff.values())
    beyond = {b: v for b, v in diff.items()
              if v[0] is None or v[1] is None or abs(v[0] - v[1]) > math.ulp(max(abs(v[0]), abs(v[1])))}
    problems = list(c.problems) + ([] if units == row["units"] else [f"units {units} != recorded {row['units']}"])
    problems += [f"{k} {st.get(k)} != recorded {row.get(k)}" for k in ("demand_digest", "shock_digest")
                 if st.get(k) != row.get(k)]
    return {"source": src, "world": row["world"], "member": row["member"], "identical": not diff and not problems,
            "within_1e-9": rel_ok and not problems, "differs": diff, "beyond_last_bit": beyond, "problems": problems}


def main(artifacts: str, workers: int) -> int:
    a = Path(artifacts)
    entries = r._entries(a / "v_select" / "valid_worlds.json", [12, 42])
    by_key = {(m["world"], m["subject"]): m for j in r.jobs(entries) for m in j["members"]}
    items = []
    for name in ("rows.jsonl", "timing_rows.jsonl"):
        for ln in (a / "ceiling" / name).read_text().splitlines():
            if ln.strip():
                row = json.loads(ln)
                items.append((name, by_key[(row["world"], row["member"])], row))
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        out = list(ex.map(solve, items))
    then = json.loads((a / "host.json").read_text())["cpu"]
    now = _cpu()
    same = then == now
    for o in out:
        print(json.dumps(o, sort_keys=True))
    bad = [o for o in out if not (o["identical"] if same else o["within_1e-9"])]
    flagged = [f"{o['world']} {o['member']}" for o in out if o["beyond_last_bit"]]
    print(json.dumps({"attempt_1_cpu": then, "this_cpu": now, "rule": "identical" if same else "within 1e-9 relative",
                      "path": "in-memory play", "chains": len(out), "failing": len(bad),
                      "beyond_last_bit": flagged}, sort_keys=True))
    print(f"proof: {len(out) - len(bad)} of {len(out)} chains pass ({'identical' if same else 'within 1e-9'}, "
          f"in-memory play); CPU then {then!r}, now {now!r}; beyond the last bit: {flagged}", file=sys.stderr)
    return 0 if out and not bad else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], int(sys.argv[2])))
