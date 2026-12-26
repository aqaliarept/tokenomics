# Design: the second champion iteration

## D1. The decision (the user, 2026-12-20)

A second iteration on the present worlds and world rules. The next stack is to surpass `s7` and the labeller by
learning; the method is asked separately (D3). The alternatives put to the user were the next world step of the
roadmap (a closed economy) and a wider read of `s7` across the world space without retraining.

## D2. The headroom map of the champion (first, whatever the method)

**Question.** Where does `s7` leave room after the warm-up, how much, and what loses the units there?

**Sample** (set v4's rule values, W = 30, horizon 100, one episode a world; fresh streams):
- the world space at 12 producers: `world_space.sample_worlds` under atlas `champion2-map`, 256 worlds, ADR-0057's
  lever ranges, as EXP-0186;
- the `ws_heavy` region: 96 worlds at 12 and 32 at 42 from its region sampler, as EXP-0187.
Every world and episode seed is reserved as a new source in the newest tier (`champion2_map`); a seed another
source holds refuses the run. These worlds are neither training nor gate worlds until a later ruling says so.

**Plays** (the gate's job runner, rows in the gate's format with the after-warm-up cells):
- `s7` (the champion record's checkpoints) on every world, recorded;
- the five members U4 and `k5_rf5x` × `random`, as in the probe, for the best hand-written reference;
- the labeller on a seeded subset of the worlds where `s7` fills under 0.95 after the warm-up: at most 16 at 12
  and 8 at 42.

**Per world, by `s7`'s fill after the warm-up:** `full` (0.98 or more), `near` (0.95 to under 0.98), `room` (under
0.95), `dead`. Reported beside it: its units over the best of the six members.

**From the events, on the `room` worlds** (the committed queries `thin_stock_*.sql`, `lost_by_reason.sql`,
`fill_by_placement_v2.sql`; a new query is committed if one is missing): the lost consumer units by the last
failing reason; the input orders by buyer tier and reason; capacity asked against capacity held by tier; the
producer-cycles the inventory limit cut.

**Readings, stated before the play.**
- `room_exists` at a size when at least 10% of its sampled worlds are `room`; else `room_thin`.
- The map: the `room` share by tercile of each lever (load, capacity scale, choice, heterogeneity, pattern,
  shocks); reported.
- `leading_loss`: the reason group with the largest pooled share of the lost units on the `room` worlds when it
  leads the next by 0.10 or more, else `none`.
- The labeller on its subset: `teacher_ahead` when `s7`'s units over the labeller's average under 0.97, else
  `teacher_level`. It says how much of the room an imitation of the present teacher could still take.

**What follows.**
- `room_exists`: the iteration's training and gate worlds are drawn from the region the map names; what the gate's
  worlds contain is the user's decision and is brought with the map.
- `room_thin` at both sizes: the present worlds leave too little above the champion to show a second iteration;
  the options (a harder region, the start from empty stock, 120 producers, the next world step) go to the user.

**Size.** Priced by the superviser from EXP-0186 / EXP-0187 and EXP-0195's seconds; line 15 vCPU-h, a ccx33.

## D3 to D5. The method, the worlds and the reads of the round

Written after the user's answer on the method and after the map. Fixed already: the development read is by reuse
(rebuild ruling 88); two sealed reads are left on set v4.1 (`experiments/sealed_ledger_v4.json`), and no sealed row
of `s7` informs the next stack.

## Budget

Tranche **I2 = 60 vCPU-h** (the director, 2026-12-26): the map (line 15), the suite ledgers on a reserve line of 6,
the rest unallocated until D3 to D5 are written.
