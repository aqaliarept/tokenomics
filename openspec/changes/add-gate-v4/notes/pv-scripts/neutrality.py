"""add-gate-v4 3.2 / D6: the rebuilt subject's neutrality check before the preview reads anything. Two of `s6`'s recorded
validation world-episodes (EXP-0179 `v12_rows.jsonl`: the first calm and the first shocked by world id and episode)
are played through the gate's job runner (`gate_cli.run_job`, subject `rebuilt`, the pinned checkpoint pair) on the
rebuild's V-12 world under the v4 rule values at 12 producers, horizon 100, and each row must equal EXP-0179's gate row
in every column but `subject` (the arm's name there, `candidate` here) and the candidate-only resilience inputs, which
EXP-0179's arm rows leave empty. Writes `neutrality.json`; exit 0 equal, 2 not.

    python neutrality.py --v12-rows EXP-0179/.../v12_rows.jsonl --models s6.pt --head s5_accept.pt --out D"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from tokenomics.eval import gate_cli as g
from tokenomics.eval import gate_rebuilt as grb
from tokenomics.eval import registry as R
from tokenomics.eval.roster import Roster, RosterMember
from tokenomics.train import rb_dagger_level as L

ONE = Roster(name="neutrality", replicates=1, members=(
    RosterMember("entity_planner_buyahead_k5_rf5_ex", "makeable_split", "joint_stack", False),))
RESILIENCE_ONLY = ("fulfilled_trace", "shock_schedule")
V4_12 = dict(fund_mechanism="spend_receipts", partial_delivery="by_part", fund_use="asked",
             replenish_bound="headroom", accept_slots=(64, 48, 48))  # registry.V4_RULES at 12 producers


def picks(rows: list[dict]) -> list[dict]:
    out = []
    for regime in ("calm", "shocked"):
        out.append(min((r for r in rows if r["regime"] == regime), key=lambda r: (r["world"], int(r["episode"]))))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v12-rows", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.v12_rows)]
    jobs = {f"{j['world']}|{j['episode']}": j for j in L.v12_jobs()}
    results = []
    for rec in picks(rows):
        key = f"{rec['world']}|{rec['episode']}"
        job = jobs[key]
        entry = replace(R.WorldEntry.from_dict(job["entry"]), episode_seeds=(int(job["episode"]),), **V4_12)
        (cand,) = [j for j in g.build_jobs([entry], ONE, grb.SUBJECT) if j["subject"] == g.CANDIDATE]
        g._init_worker(int(job["horizon"]), None, None, (a.models, a.head))
        t0 = time.perf_counter()
        row = g.run_job(cand)
        secs = time.perf_counter() - t0
        ref = rec["gate_row"]
        # the resilience inputs are written on the candidate's rows only (`gate.row_from_stats`); EXP-0179's row is an
        # arm's and leaves them empty, so they are compared where it holds them (the shock digest is compared always)
        diff = sorted(k for k in ref if k != "subject" and not (k in RESILIENCE_ONLY and ref[k] == "")
                      and str(row.get(k)) != str(ref[k]))
        results.append({"key": key, "regime": rec["regime"], "seconds": round(secs, 2), "failure": row.get("check"),
                        "differs": diff, "equal": not diff and "check" not in row})
    ok = all(r["equal"] for r in results)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "neutrality.json").write_text(json.dumps({"equal": ok, "pairs": results}, indent=2) + "\n")
    print(json.dumps({"equal": ok, "pairs": results}))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
