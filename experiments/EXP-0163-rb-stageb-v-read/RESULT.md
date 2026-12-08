# EXP-0163: the stage-B teacher's read on V (rebuild ruling 53): valid; **the present teacher labels DAgger** (read 1 does not license the stage-B teacher)

**Plain English.** EXP-0162 attempt 2 showed a teacher that plans its own investments (with a restoration floor from the
gate) delivering 4.8% more units than the present teacher on the hard training worlds, with no death anywhere. Before
that teacher could label DAgger's training, ruling 53 asked it to pass the same test on fresh worlds (V) that the present
teacher passed in EXP-0160, plus two more: it must not be behind the present teacher, and it must not kill a world the
present teacher or R survive. **It passes three of the four clauses and fails the first.** On the shocked panel at 12 it
is clearly ahead of R (+1,242 units, 11 of 12 world-episodes). On V's calm worlds at 12 it is ahead of R on 14 of 16
worlds, by more than the present teacher on every one of those 14, but it loses heavily on two large worlds (`calm-065`
−3,613 units, −21%; `calm-078` −1,737), where the present teacher gains. Those two make the calm cell's spread so wide
(SE 313, line 940) that the cell reads `teacher_level`. 3.2's rule then licenses only through `teacher_ahead` on calm or
the secondary rule (calm ahead, shocked level), and neither applies, so **read 1 gives no licence and the present teacher
labels DAgger** (the pinned labeller rule). Against the present teacher it is level in both cells, ends with 1.56–1.70 ×
its working capacity, and no world dies. Why it loses the two large calm worlds is not diagnosed here.

- **Run:** ccx23 179475331 at 58ef93a4 (pre-registration `rb_prereg_stageb_read_v1` `06360d8c…`; both deviations: the
  untimed `invest:utilg` at 42 priced by the measured utilg / present cost ratio, R at 42 from EXP-0160's member rows by
  hash), estimate 5.06 vCPU-h, stop 6,613 s; run rc 0 in 3,440 s (every 12-producer job before any 42 job), recompute
  MATCH; worker life **4.065** vCPU-h (stage 3, billed 26.909); GUARD 8. Rows: `artifacts/read/` (`reading.json`,
  `rows.jsonl`, `run.json`, `sizes.json`).
- **Validity:** `valid`; the present teacher's 28 replays at 12 equal EXP-0160's rows; no upgrade past the sustainable
  max.

## Read 1: `invest:utilg` against R (3.2's pinned reading, the arm in the deciding place)

| cell | d (units) | SE | 3 SE line | world-episodes ahead | label |
|---|---|---|---|---|---|
| 12 calm (16) | +171.9 | 313.4 | 940.2 | 14 / 16 | `teacher_level` |
| 12 shocked panel (12; 4 worlds) | **+1,241.6** | 323.8 | 971.3 | 11 / 12 (4 / 4 worlds) | `teacher_ahead` |
| 42 calm (4), reported | +1,585.5 | 310.6 | 931.8 | 4 / 4 | `teacher_ahead` |
| 42 shocked (3; 1 world), reported | +2,404.3 | — | — | 3 / 3 | `undefined` |
| 42 V shocked (2), reported | +5,733.0 | 1,882.0 | 5,646.0 | 2 / 2 | `teacher_ahead` |

Reading `teacher_level`, licence `none`: the secondary rule needs calm `teacher_ahead` with the panel level; here the
calm cell is the level one.

**The calm cell, per world** (units against R; the present teacher's from EXP-0160): 14 worlds +105 to +2,005 (the
present teacher +51 to +1,267 on the same worlds, −13 on one); `calm-065` **−3,613** (R 17,184; the present teacher
+928) and `calm-078` **−1,737** (R 17,202; the present teacher +832). Both are among the largest worlds by units.

## Read 2: against the present teacher, paired per world

| cell | d | SE | label | working capacity at the end, utilg / present (plain; gate order) |
|---|---|---|---|---|
| 12 calm | −214.7 | 341.7 | `level` (14 / 16 worlds ahead) | 1.70; 1.00 |
| 12 shocked | +571.7 | 457.6 | `level` (3 / 4) | 1.56; 1.00 |

## The death clause and the labeller

No death on any V world-episode at 12 or 42. **Who labels DAgger:** `present`. Failing clause: "read 1 licenses
(`teacher_ahead` or `secondary_rule`)"; read 2 not behind (both cells), working capacity not lower (both), the death
clause: all hold.

## Reported (ruling 53)

| cell | worlds ≥ 1.05 × R / ≥ 1.10 × R | working capacity over R (gate order) | over the present teacher (plain) | utilg's own working capacity at the end / projected 20 cycles past it | deaths |
|---|---|---|---|---|---|
| 12 calm | 13 / 6 of 16 | 1.00 | 1.70 | 4,394 / 4,726 | 0 |
| 12 shocked | 3 / 2 of 4 | 1.00 | 1.56 | 6,554 / 7,566 | 0 |
| 42 calm | 4 / 2 of 4 | 1.00 | 2.01 | 21,735 / 22,962 | 0 |
| 42 shocked | 1 / 1 of 1 | 1.00 | 1.75 | 21,309 / 21,851 | 0 |
| 42 V shocked | 2 / 2 of 2 | 1.00 | 1.83 | 14,545 / 14,714 | 0 |

**At 42 (the director's question):** the stage-B teacher keeps its working capacity: about 1.75–2.0 × the present
teacher's recorded `cap_end` and not below R's in any 42 cell, where the present teacher ended at 0.89 / 0.83 of R's. Its
projection 20 cycles past the end is reported alone (deviation 2: EXP-0160's rows carry no projection).

## Conclusions

- **DAgger (3b) is labelled by the present teacher** (ruling 51: the pinned labeller rule).
- The stage-B teacher is ahead of R on the shocked panel and on 14 of 16 calm worlds, keeps working capacity everywhere
  (also at 42) and kills nothing, but loses heavily on two large calm worlds; the cause is not diagnosed (root cause
  before any reuse of this teacher).
