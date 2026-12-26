# Design: gate v5

## D1. The decisions (the user, 2026-12-26)

1. The gate of the second iteration holds both groups the map found: hard worlds with room above the champion, and
   a guard sample from the whole world space where the hand-written rules cope.
2. The guard is read by the cell's mean and by every world: mean 0.98 or more as now, no guard world below 0.90
   of the hindsight baseline, no death.

## D2. Set v5

World rules, warm-up and episode lengths as set v4 (`V4_HEAVY_RULES`, W = 30, horizon 100). Four families:

| family | status | from | cells |
|---|---|---|---|
| `ws_heavy` | gate | set v4.1, unchanged | 12 / 42 × calm / shocked |
| `sparse_wide` | guard | set v4.1, unchanged | 12 / 42 × calm / shocked |
| `room` | gate | new: chosen for room above the champion (D3) | 12 / 42 × calm / shocked |
| `wide` | guard | new: the world space where the members cope (D4) | 12 / 42 × calm / shocked |

A world of the new families is `shocked` when its sampled shocks are on, else `calm`; its demand pattern is the
sampler's. Development and sealed splits come from separate streams. Every pool draw is reserved as a new source
in the newest tier (`gate_v5_prescreen`), and a seed another source holds refuses the run; the map's worlds
(`champion2_map`) are not reused as gate worlds.

Targets (gates then two reserves a cell, as v4): `room` 8 calm + 4 shocked development and twice that sealed at
each size; `wide` 16 calm + 8 shocked development and twice that sealed at each size. A cell that stays short
after the pool is read is reported, not padded: the map found `room` at 42 on one world in thirty.

## D3. `room` gate worlds: room above the champion

**Pool:** the world space (`world_space.sample_worlds`, ADR-0057's levers) and the `ws_heavy` region, by the cell's
size and regime.

**Keep rule `r12`** (r11 with the champion added): on 3 selection seeds, `k5_rf5x_nocap` × `makeable_split` (R 1),
`k5_rf5x` × `random` (R 2) and `s7`; a candidate is kept when none of the three dies and **the best of the three**
fills, after the warm-up, from 0.50 to under 0.93 (calm) or 0.88 (shocked). The band is v4's: it leaves a full-fill
ceiling of at least 1.075 / 1.136 over the best of the three. Staged as r10: `s7` first (it is the member most
likely to reach the line), a candidate dropped once a played fill reaches it.

## D4. `wide` guard worlds: where the members cope

**Pool:** the world space, every lever.

**Keep rule `g1`:** on 3 selection seeds, `k5_rf5x_nocap` × `makeable_split` (R 1) and `k5_rf5x` × `random` (R 2);
kept when neither dies and the better fills 0.95 or more after the warm-up. `s7` is not consulted: a guard world
is a world the hand-written rules cope with, whatever the champion does there.

## D5. Roster v5: the champion in the baseline

Roster v5 = roster v4's 46 members + **`champion:s7`**, a member played from the champion record's checkpoints
(`tokenomics/champion_rebuilt.json`: `s7.pt` 2dce3ee0…, the accept head 14859348…) through the rebuilt stack's job
path, deterministic, R 1. It enters the hindsight baseline, the reference of the paired guards and the tie rule
like any member. The teacher (the labeller) stays out of the roster and is reported beside the gate, as before.

Consequence, intended: on a `room` world the baseline is at least the champion's units, so a margin of 1.05 /
1.10 there means beating the champion by that much on the cell's mean, and `no_losing_world` means losing to
neither the champion nor a hand-written member on any gate world.

## D6. The clause `worst_guard_world`

A parameter file of set v5 carries `worst_guard_world_margin` = 0.90. Clause `worst_guard_world`: on every guard
world (both guard families, both sizes) the candidate's units after the warm-up over the world's hindsight
baseline (the world's mean over its episodes, as `no_losing_world` reads gate worlds) is 0.90 or more. It names
the failing worlds on the development split and only their count on the sealed split. A file without the field
decides as before, byte-identical. `no_regression` (0.98 on the cell's mean) and `zero_death` stand beside it.

## D7. The screen and the reuse of recorded rows

The pre-screen selects D3's and D4's worlds and locks the selection. The screen plays roster v5 on the new
development worlds; for set v4.1's development worlds the member rows of EXP-0190 and the champion's rows of
EXP-0195 are reused by hash under the checks of rebuild ruling 88. The saturation check reads the gate families
only. The freeze is the director's, on a green unconditional `full`, reported to the user.

The sealed split of set v5 holds set v4.1's sealed worlds: their member rows and the champion's (EXP-0196) are
reused, and a sealed read of set v5 counts as a sealed read of set v4.1 (two are left). The sealed ledger of set
v5 limits its reads to three.

## D8. Size and budget

Priced by the superviser from the map's and EXP-0190's seconds. Tranche **G3 = 150 vCPU-h** (the director,
2026-12-26): the pre-screen (line 40), the screen (line 60), ledgers on a reserve line of 10. A price above a line
comes back to the director.

## Risks

- **The `room` cells at 42 may stay short.** Reported; the 12-producer cells then carry the margin clauses for the
  family, and the director says so in the freeze.
- **A margin over a baseline that holds the champion is demanding** where the champion already fills 0.85: the
  shocked margin of 1.10 takes up to three quarters of the room. That is the user's requirement (surpass the
  champion); the screen reports the room per cell before the freeze.
- **`worst_guard_world` is a rule on single worlds** and gets harder with more worlds, like `no_losing_world`. The
  line of 0.90 leaves a tenth for one unlucky world; the screen reports how many members would break it.
