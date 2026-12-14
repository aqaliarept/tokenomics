"""add-gate-v4 ruling 2: step 4 (the two-wave development screen of roster v4) priced at recorded seconds, from the
preview's measured job seconds (EXP-0181 `job_seconds.csv`). Arithmetic only, no play.

Basis: the 82 sizing note's model (`rebuild-learned-stack/notes/82-scripts/size82.py`: EXP-0153 seconds per member and
family x the measured rule factor; an unmeasured member at its producer's median) calibrated per size by the preview:
c = sum of measured seconds / sum of the model's seconds over the preview's member plays (the candidate and its twins
left out). At 12 the preview's plays were recorded, so c12 prices a recorded play; an unrecorded one is that over the
measured recording factor 2.09 (notes/3.1.md). At 42 the preview's member plays were unrecorded.

World-episodes: the v4 draft registry's development gate and guard worlds (128 at 12, 118 at 42). Wave 1 = every member
at 12; wave 2 = W2 at 42, priced at both ends: H36 + U4 (40 members, no U winner) and the whole roster (47).
Stochastic members at R 5. Forms: (a) every 12-producer play recorded; (b) at 12 the deterministic members and the
stochastic members' replicate 0 recorded, their replicates 1-4 not. 42 unrecorded in both. ccx53 (32 workers), the
82 note's wall rule (max(CPU / 32, longest) + 60 s), billed + 4 min of setup, the serial conversion of recorded plays at
the preview's measured 0.11 s a 12-producer episode (3.1's 0.6 s was an estimate).

    python price_screen.py PREVIEW_DIR"""

from __future__ import annotations

import csv
import collections
import json
import sys
from pathlib import Path

ROOT = Path("/srv/research/tokenomics")
sys.path.insert(0, str(ROOT / "openspec/changes/rebuild-learned-stack/notes/82-scripts"))
import size82 as S  # noqa: E402

REC12 = 2.09  # recorded / unrecorded at 12 (notes/3.1.md, measured on the gate path)
CONVERT_S = 49.0 / 444  # serial conversion per recorded 12-producer play, measured (EXP-0181 run12.log: 444 in 49 s)
W, SETUP = 32, 240.0
U4 = ["k5_rf5_ex_nocap/makeable_split", "k5_rf5_ex_nocap/mww_keyed", "k5_rf5_ex/mww_keyed", "k5_rf5_ex_nocap/random"]


def calibration(preview: Path) -> dict[int, float]:
    fam_of = {}
    for e in json.load(open(ROOT / "experiments/EXP-0180-gate-v4-rejudge/artifacts/worlds_v4_draft.json"))["entries"]:
        fam_of[e["id"]] = e["family"]
    out = {}
    for size in (12, 42):
        meas = model = 0.0
        for r in csv.DictReader(open(preview / f"rep{size}" / "job_seconds.csv")):
            if r["subject"] in ("candidate", "twin:candidate"):
                continue
            meas += float(r["seconds"])
            model += S.member_s(S.short(r["subject"]), fam_of[r["world"]], size)
        out[size] = meas / model
    return out


def main(preview: str) -> None:
    c = calibration(Path(preview))
    reg = json.load(open(ROOT / "experiments/EXP-0180-gate-v4-rejudge/artifacts/worlds_v4_draft.json"))["entries"]
    we = collections.Counter()
    for e in reg:
        if e["split"] == "development" and e["status"] in ("gate", "guard"):
            we[(e["family"], e["size"])] += len(e["episode_seeds"])
    roster = S.H36 + S.U
    print("calibration (measured / model):", {k: round(v, 3) for k, v in c.items()}, "world-episodes", dict(we))
    for w2_name, w2 in (("W2 = H36 + U4", [m for m in roster if m in S.H36 or m[0] in U4]), ("W2 = all 47", roster)):
        for form in ("a", "b"):
            cpu = conv = longest = 0.0
            for (fam, size), n in we.items():
                members = roster if size == 12 else w2
                for m, r in members:
                    s = S.member_s(m, fam, size) * c[size]  # recorded at 12, unrecorded at 42
                    if size == 12:
                        rec = r if form == "a" else 1  # (b): replicate 0 recorded
                        cpu += n * (rec * s + (r - rec) * s / REC12)
                        conv += n * rec * CONVERT_S
                    else:
                        cpu += n * r * s
                    longest = max(longest, s * 1.6)  # a slow episode, as the preview's max / mean
            wall = max(cpu / W, longest) + 60.0 + conv
            est = W * wall / 3600
            print(f"{w2_name:15s} form ({form}): compute {cpu / 3600:6.2f}  estimate {est:6.2f}  stop {1.5 * est:6.2f}  "
                  f"billed {est + W * SETUP / 3600:6.2f}  wall {wall / 60:5.1f} min  (W2 {len(w2)} members)")


if __name__ == "__main__":
    main(sys.argv[1])
