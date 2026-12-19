"""add-gate-v4 ruling 17, task 9.1: the two-wave screen of roster v4 on the committed v4 draft (`registry.
REGISTRY_V4_DRAFT`: 88 `ws_heavy` worlds + v3's `sparse_wide` guards), priced at recorded seconds. Arithmetic only, no
play; the price goes to the director before any launch.

Basis: the 82 sizing note's model (`rebuild-learned-stack/notes/82-scripts/size82.py`: EXP-0153 seconds per member and
family x the measured rule factor; an unmeasured member at its producer's median), calibrated per family and size:
- `ws_heavy`: measured / model over EXP-0188's member plays on `ws_heavy` candidates (its `job_seconds.csv`), the model
  read on `ws_loaded` (the nearest family the model knows). At 12 those plays were recorded, at 42 not, so the
  calibration prices a recorded play at 12 and an unrecorded one at 42, as the screen plays them; EXP-0187's member
  plays (recorded at both sizes) are reported beside it as a cross-check.
- `sparse_wide` (the guards): the model as it stands (unrecorded; calibration 1.03 against EXP-0154), recorded at 12 x
  `REC12`.

World-episodes: the draft's development gate and guard worlds (each world's registry episode seeds). Wave 1 = every
roster v4 member (H36 + U11) at 12; wave 2 = W2 at 42 = the wave-1 winners, H36 and U4, priced at both ends: H36 + U4
(40 members, no U11 winner beyond U4) and the whole roster (47). Stochastic members at R 5. Forms: (a) every
12-producer play recorded; (b) at 12 the deterministic members and the stochastic members' replicate 0 recorded, their
replicates 1-4 not. 42 unrecorded in both. Wall = max(CPU / workers, longest) + 60 s + the serial conversion of the
recorded plays (0.11 s a 12-producer episode, EXP-0181), billed = (wall + setup) x vCPU / 3600, setup 4 min; stop 1.5 x
the estimate.

This script is reported only (ruling 17's price): it carries no margin and no reserve term. The screen's own size
rule (`eval/screen_v4.price`) applies the margin 1.2, a measured longest-play ratio and reports the reserves.

    python price_screen_v4h.py"""

from __future__ import annotations

import collections
import csv
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path("/srv/research/tokenomics")
sys.path.insert(0, str(ROOT / "openspec/changes/rebuild-learned-stack/notes/82-scripts"))
import size82 as S  # noqa: E402

DRAFT = ROOT / "tokenomics/tokenomics/eval/registry/worlds_v4_draft.json"
EXP0188 = ROOT / "experiments/EXP-0188-gate-v4-prescreen/artifacts/job_seconds.csv"
EXP0187 = ROOT / "experiments/EXP-0187-gate-v4-heavy/artifacts/rows.jsonl"
REC12 = 2.09  # recorded / unrecorded at 12 (notes/3.1.md)
CONVERT_S = 49.0 / 444  # serial conversion per recorded 12-producer play (EXP-0181)
SETUP = 240.0
MACHINES = {"ccx33": 8, "ccx53": 32}
U4 = ["k5_rf5_ex_nocap/makeable_split", "k5_rf5_ex_nocap/mww_keyed", "k5_rf5_ex/mww_keyed", "k5_rf5_ex_nocap/random"]


def calibration() -> dict[int, float]:
    out = {}
    rows = list(csv.DictReader(open(EXP0188)))
    for size in (12, 42):
        meas = model = 0.0
        for r in rows:
            if int(r["size"]) != size:
                continue
            meas += float(r["seconds"])
            model += S.member_s(S.short(r["subject"]), "ws_loaded", size)
        out[size] = meas / model
    return out


def cross_check() -> dict[int, float]:
    """EXP-0187's member plays (recorded at both sizes) against the same model: measured / model."""
    out = {}
    rows = [json.loads(x) for x in open(EXP0187)]
    for size in (12, 42):
        meas = model = 0.0
        for r in rows:
            if r["arm"] in ("s6", "labeller") or "seconds" not in r or f"-{size}-" not in r["world"]:
                continue
            try:
                m = S.member_s(S.short(r["arm"]), "ws_loaded", size)
            except KeyError:
                continue
            meas += float(r["seconds"])
            model += m
        out[size] = meas / model if model else float("nan")
    return out


def main() -> None:
    c = calibration()
    reg = json.load(open(DRAFT))["entries"]
    we = collections.Counter()
    for e in reg:
        if e["split"] == "development" and e["status"] in ("gate", "guard"):
            we[(e["family"], e["size"])] += len(e["episode_seeds"])
    roster = S.H36 + S.U
    print("calibration ws_heavy (EXP-0188, measured / model):", {k: round(v, 3) for k, v in c.items()},
          "| EXP-0187 cross-check (recorded at both):", {k: round(v, 3) for k, v in cross_check().items()})
    print("world-episodes (development gate + guard):", dict(we), "roster", len(roster))
    for w2_name, w2 in (("W2 = H36 + U4", [m for m in roster if m in S.H36 or m[0] in U4]), ("W2 = all 47", roster)):
        for form in ("a", "b"):
            cpu = conv = longest = 0.0
            for (fam, size), n in we.items():
                members = roster if size == 12 else w2
                for m, r in members:
                    if fam == "ws_heavy":
                        s = S.member_s(m, "ws_loaded", size) * c[size]  # recorded at 12, unrecorded at 42
                        s_plain = s / REC12 if size == 12 else s
                    else:
                        s_plain = S.member_s(m, fam, size)  # unrecorded
                        s = s_plain * REC12 if size == 12 else s_plain
                    if size == 12:
                        rec = r if form == "a" else 1
                        cpu += n * (rec * s + (r - rec) * s_plain)
                        conv += n * rec * CONVERT_S
                    else:
                        cpu += n * r * s
                    longest = max(longest, s * 1.6)
            for mach, w in MACHINES.items():
                wall = max(cpu / w, longest) + 60.0 + conv
                est = w * wall / 3600
                billed = w * (wall + SETUP) / 3600
                print(f"{w2_name:14s} ({form}) {mach}: CPU {cpu:8.0f} s ({cpu / 3600:5.2f} h)  wall {wall / 60:6.1f} min  "
                      f"estimate {est:6.2f}  billed {billed:6.2f}  stop {1.5 * est:6.2f}  (W2 {len(w2)})")


if __name__ == "__main__":
    main()
