# EXP-0160: the teacher read (rebuild task 3.2, rulings 39, 41, 44–47): `teacher_level`, licence `secondary_rule`

**Plain English.** Before the learned stack is trained to imitate the forecast teacher (stage 3b), the teacher itself
has to be shown to beat the hand-written reference R on fresh worlds it was never tuned on. The teacher is the 5-cycle
planner chosen on T-hard in EXP-0159 (`rb_teacher`, `forecast|mean|5|0.5`); R is, per world-episode, the best of the
hand-written members (`k5_rf5x` / `k5_rf5x_nocap` with `makeable_split` / MWWk). The read plays them on V (fresh calm
worlds at 12 producers) and on a shocked panel at 12, with 42-producer cells reported. **At 12 producers the teacher is
ahead on calm worlds** (+387 units on average, 15 of 16 ahead, above its 3 SE line of 269) **and level on the shocked
panel** (+670, 11 of 12 world-episodes and all 4 worlds ahead, but the spread is wide: its 3 SE line is 833). The
pinned combination of the two cells reads `teacher_level`; the pre-registered secondary rule (a shocked panel of at
least 10 world-episodes, every world ahead, deaths not worse) holds, so the licence for stage 3b is
**`secondary_rule`**. The launch of stage 3b is the director's (ruling 26). At 42 producers (reported) the teacher is
ahead on calm (+1,433, 4 / 4) and on the two V shocked worlds (+4,586) **in units, but it ends with less working
capacity than R: 0.89 of R's on 42 calm and 0.83 on 42 V shocked** (the gate's run-down form, below its 0.95 line on 3
of 4 and 2 of 2 worlds). At 12 it ends close to R's working capacity on calm (0.975) and just under the line on the shocked panel (0.942 in the
gate's order, each world-episode capped first; 0.952 if each world's mean is capped instead). The teacher arms that read hidden information
(`rb_teacher_future`) or play the reference's own input quantities (`rb_teacher_kbuy`) are reported, never deciding:
`kbuy` dies on 50–100% of world-episodes.

- **Runs:** ccx13 179450916 at 153266e0 (2 vCPU, AMD EPYC-Milan): stopped at its size step's stop (`run_stop`, rc 124)
  with every 12-producer cell complete and 34 of 310 jobs missing, all at 42, worker life 2.571 vCPU-h (DIAGNOSTICS
  61: one timing world-episode per class under-priced the 42 / V planner classes). **Resume:** ccx13 179466207 at the
  same commit, the same `sizes.json` (every `run.json` pin unchanged), only the 34 jobs without a row played, stop
  4,055 s from the recorded class maxima: rc 0 in 2,273 s, recompute **MATCH**, worker life 1.420 vCPU-h. Stage 3 in
  all: 3.991 vCPU-h. Rows: `artifacts/read/` (`reading.json`, `rows.jsonl` 310 rows, `run.json`, `sizes.json`,
  `timing.json`).
- **Validity:** `status: valid`, `invalid: []`; neutrality 83 / 83 rows equal; twins 5 / 5 equal; no unplanned row.

## The deciding cells (12 producers, `rb_teacher` against R)

| cell | world-episodes (worlds) | d mean | SE | 3 SE line | ahead | deaths teacher / R | label |
|---|---|---|---|---|---|---|---|
| V calm | 16 (16) | **+386.6** | 89.6 | 268.9 | 15 / 16 | 0 / 0 | **`teacher_ahead`** |
| shocked panel | 12 (4) | +669.9 | 277.8 | 833.3 | 11 / 12 (worlds 4 / 4) | 0 / 0 | `teacher_level` |

- Combined: **`teacher_level`**. **Secondary rule:** applies and holds (panel 12 world-episodes ≥ 10, 4 / 4 worlds ahead,
  deaths not worse) → licence **`secondary_rule`**.
- The reading also reports `ratio_to_gate_baseline` on the gate worlds (12 shocked panel 1.03–1.45, 42 shocked 1.05). That baseline is the frozen gate v3
  screen's, played under the per-ask cap; under `headroom` it is superseded (ruling 39). **The ratio to R is the one to
  read.**
- Share of the room the teacher reaches (median over worlds; EXP-0156's bounds, solved on the capped member's play, so a
  share above 1 is not an error): calm 0.87 of C_buy's room, 0.49 of C_all's; shocked 0.73 and 0.47.

## Working capacity at the end against R (the gate's run-down form; reported, not deciding here)

The teacher's working capacity at the end over the R member's of the same world-episode. **The gate's order
(`gate.paired_world`): each world-episode's ratio capped at 1, then the mean over a world's episodes, then the
equal-weight mean over worlds**, against the 0.95 line (paired guards, ADR-0072). The reading's `end_capacity` caps each
world's mean ratio instead; the two orders differ only where a world has several episodes (the 12 shocked panel, 3 per
world).

| cell | worlds (world-episodes) | gate's order | each world's mean capped | worlds below 0.95 | per-world mean ratios (uncapped) |
|---|---|---|---|---|---|
| 12 calm | 16 (16) | 0.975 | 0.975 | 4 | 0.90–1.18 |
| 12 shocked | 4 (12) | **0.942** | 0.952 | 3 | 0.93, 0.94, 0.95, 0.99 |
| 42 calm | 4 (4) | **0.890** | 0.890 | 3 | 0.81, 0.83, 0.92, 1.55 |
| 42 shocked | 1 (3) | 0.963 | 0.963 | 0 | 0.96 |
| 42 V shocked | 2 (2) | **0.826** | 0.826 | 2 | 0.80, 0.85 |

At 42 the teacher buys its unit edge partly with capacity it does not restore: it ends with 11–17% less working
capacity than R. Full-order share and worst-served fill are not below R's in any cell (full-order ratio 1.10–1.26,
worst-fill ratio 1.0). The paired run-down guard in its older r_end form (current over max capacity, R11) reads below
its 0.95 line at 12 (0.908 calm, 0.876 shocked) and above it at 42 (0.959, 0.986, 0.953); the working-capacity form above
is the one the user's run-down guard reads (ruling 35).

## Every arm, every cell (d = arm − R; reported)

| cell | `rb_teacher` | `rb_teacher_future` (hidden information) | `rb_teacher_kbuy` | `rb_teacher_visible` |
|---|---|---|---|---|
| 12 calm (16) | +387 ahead | +413 ahead | −4,327 short, deaths 80% | −2,796 short |
| 12 shocked (12) | +670 level | +559 level | −6,606 short, deaths 50% | −5,766 short |
| 42 calm (4) | +1,433 ahead | +1,438 ahead | −9,130 short, deaths 80% | −2,759 level |
| 42 shocked (3, one world) | +1,972 undefined | +2,039 undefined | −20,333, deaths 100% | −6,513 |
| 42 V shocked (2) | +4,586 ahead | +4,613 ahead | −20,910 short, deaths 100% | −13,220 level |

- Seeing the true future (`future`) adds almost nothing over the forecast: +26 units on 12 calm, −111 on 12 shocked,
  +4.5 / +67 / +26.5 at 42. The forecast is not what limits the teacher (ruling 31).
- `kbuy` (the teacher's routing and production with `k5_rf5x`'s own input quantities) collapses: the plan's input
  buying is what carries the teacher.

## Accept slots at 42 (rulings 44, 45, 47; ADR-0075)

The teacher's arms at 42 played under `accept_slots` 1,024 / 128 / 96. A 42 cell is marked (its ratios not quoted) when
any arm's bid list passes 1,024: **no world-episode did**, so no 42 cell is marked. Longest bid list at 42: `rb_teacher`
and `rb_teacher_future` 75, `rb_teacher_visible` 82, `rb_teacher_kbuy` 497; R (the member that sets each world-episode's
reference) at most 344, R's other members up to 513 (`k5_rf5x` x `makeable_split`); at 12 at most 60.

- **R's lists are read by the marking rule too, against the env's default 64 slots:** R's members play the plain
  auction (no accept turn), so their counts (`bids_past_slots` 47,167 at 42 calm, max list 344; 31,131 at 42 shocked,
  max 215; 19 at 42 V shocked, max 83; none at 12, max 55) declined nothing; they are a size measure, not an effect.
- **Claims past the slots are counted but do not mark:** the marking reads bid lists only; `claims_past_slots` was 0 in
  every cell.

## Conclusions

- **The teacher clears V calm at 12 and the secondary rule on the shocked panel: licence `secondary_rule` for stage
  3b** (launch the director's). It is a measured reference, never a candidate.
- The teacher's edge is its own input buying (`kbuy` collapses), not foresight (`future` ≈ the forecast).
- At 42 (reported) the teacher is ahead in units wherever a cell is defined, **but ends with less working capacity than
  R (0.89 calm, 0.83 V shocked)**; no slot marking was needed.
- `kbuy` and `visible` fall far short in every cell (−2,759 to −20,910 units).
- Stage B (the teacher deciding its own investments, EXP-0162) builds on this teacher; it is read separately.
