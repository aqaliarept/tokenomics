# EXP-0159: the forecast planner's T runs (rebuild-learned-stack 3.1, rulings 23 and 24)

## Attempt 4 (rebuild ruling 37: `max_replenish` removed as an action limit; grid, funnel and `future` under `headroom`)

**Plain English.** DIAGNOSTICS 54 found that the hindsight ceiling's room above the planner was the env's per-ask
replenishment cap (`max_replenish`, 8–14 units of one input per ask), which the planner obeyed and the ceiling did not.
The user ruled it an action limit, not a world rule, so it is removed under the opt-in `headroom` replenishment bound
(ADR-0074): an ask is then limited by the buyer's inventory room, its budget and its suppliers. Attempt 4 played the
whole teacher check again under that setting on the same T worlds: four reference members (the capped `k5_rf5x` and the
uncapped `k5_rf5x_nocap`, each with makeable_split and MWWk; R = the largest per world-episode), the 8 planner settings
without `ask_cap`, the funnel, `rb_teacher_future` at H 5, and the K check (whether the new action bound, 64 ×
`max_replenish`, ever binds the ceiling's purchases). **Removing the cap lifts the hand-written reference by about 18%
on the hard worlds, and the planner without it stays clearly ahead of that stronger reference (+5.4–5.8%, ahead on 16 of
16, no death), reaching about 99% of the hindsight buying ceiling.** No ask ever reached the action bound, and the
forecast is still not the limit.

- **Run:** ccx23 179392532 at 104d9299, every job under `headroom`; exit 0, recompute MATCH (grid, funnel, future);
  worker life 2.350 vCPU-h (stage 3; estimate about 3.0, guard 4.5).
- **Neutrality:** the 166 capped reference rows (`ref:makeable_split`, `ref:mww_keyed` on 83 world-episodes) equal
  attempt 3's on units, death, r_end, held and both rejection rates (`capped_neutrality`); the funnel's and `future`'s
  recorded plays equal their grid rows.

| member / setting (16 T-hard world-episodes) | mean units | vs R (SE) | ahead of R | deaths |
|---|---|---|---|---|
| `k5_rf5x` × makeable_split | 8,146 | | sets R on 7 | 0 |
| `k5_rf5x` × MWWk | 7,511 | | sets R on 0 | 0 |
| `k5_rf5x_nocap` × makeable_split | 9,586 | | sets R on 9 | 0 |
| `k5_rf5x_nocap` × MWWk | 8,187 | | sets R on 0 | 0 |
| R | 9,614 (8,205 under the cap) | | | |
| teacher, all 8 settings | 10,128 – 10,175 | +514 to +562 (94–125) | 16 / 16 | 0 |

- **Choice (ruling 34's rule):** all 8 settings tie and every one is ahead on 16 of 16, so the pinned order picks
  **`forecast|mean|5|0.5`** (+520, SE 98).
- **`future` at H 5:** future − teacher over R, mean +0.09%, median −0.18% (16): the forecast is not the limit.
- **K check** (ADR-0074; `eval/c_buy_keys.py` on the 16 T-hard C_buy solutions): the largest purchase for one (buyer,
  input, cycle) is 20.9 × `max_replenish` (per world 7.0–20.9 ×), **no purchase above K = 64**. **Edge asks** (raw at
  the box's edge): **0** on every row of every arm.
- **Teacher against C_buy** (C_buy on R's capped member's play, the ceiling's chain as it stands): median 0.992, mean
  1.026; above 1 on calm-010 (1.18), calm-040 (1.26), shocked-258 (1.11), calm-109 (1.02), where the teacher's own
  investments give it capacity the capped member's path (which C_buy holds) does not have.
- **The audit's cells** (reported, never deciding): the capped member's hidden cost cap lies below its headroom on
  86,465 of 132,800 producer-cycles (65%) but binds 0 times; the headroom rule cut 0 units; the largest bid list 64,
  `turn_beyond_k` 4 in all; small producers (max ≤ 10 at reset) 1.65 per world-episode, making 9.4% of the units.
- **By regime, the chosen setting over R** (rebuild ruling 39, the director's numbers from the rows): calm **1.057**
  (7 of 11 worlds at or above the calm margin 1.05), shocked **1.059** (0 of 5 at or above the shocked margin 1.10).
- **What the cap was worth where it bound** (R, capped → uncapped): calm-010 15,841 → 24,550; shocked-258 17,290 →
  23,725; calm-109 13,371 → 16,375; calm-040 12,151 → 15,032. On T's 43 easy `ws_loaded` worlds the uncapped member is
  0.9% below the capped one.
- **Working capacity at the end over R's member** (the gate's run-down reading, ruling 35): capped mean **0.952**, 8 of
  16 worlds below 0.95. **This sits at the line of the user's guard.** The teacher fires fewer upgrades than the
  uncapped member on most loaded worlds and holds about 0.4 of its stock.
- **Producers at the old sustainable max (A1, for the user's questions):** per world-episode, how many of the 12
  producers end with their restoration type's max capacity ≥ 0.9 × (100 × `restores` / degradation %)
  (`LimitProbe.near_sustainable_max`, from the grid's rows):

| T-hard world | teacher `mean,5,0.5` | `k5_rf5x` × ms | `k5_rf5x_nocap` × ms | `k5_rf5x` × MWWk | `k5_rf5x_nocap` × MWWk |
|---|---|---|---|---|---|
| calm-009 | 2 | 2 | 3 | 3 | 6 |
| calm-010 | 3 | 2 | 2 | 2 | 5 |
| calm-021 | 8 | 8 | 8 | 8 | 11 |
| calm-028 | 0 | 0 | 0 | 0 | 3 |
| calm-040 | 4 | 0 | 5 | 1 | 6 |
| calm-044 | 6 | 8 | 8 | 6 | 9 |
| calm-064 | 0 | 0 | 0 | 0 | 0 |
| calm-069 | 6 | 5 | 7 | 6 | 10 |
| calm-082 | 4 | 4 | 4 | 4 | 8 |
| calm-098 | 0 | 1 | 2 | 1 | 5 |
| calm-109 | 3 | 0 | 1 | 0 | 1 |
| shocked-258 | 4 | 4 | 6 | 4 | 10 |
| shocked-275 | 5 | 3 | 5 | 4 | 7 |
| shocked-298 | 1 | 1 | 1 | 1 | 4 |
| shocked-300 | 6 | 4 | 6 | 5 | 8 |
| shocked-307 | 4 | 5 | 6 | 5 | 10 |
| T-hard mean | 3.50 | 2.94 | 4.00 | 3.12 | 6.44 |
| all 83 T world-episodes, mean | 0.82 | 0.76 | 1.00 | 0.80 | 1.73 |

  (ms = makeable_split.) A producer cannot hold a max above 100 × `restores` / rate with one fixed-size restoration a
  cycle; the user then made an investment's size the producer's choice (rebuild ruling 40, `add-sized-investments`).
- **Status:** the 3.2 read is held (rebuild ruling 40 withdrew ruling 39's freeze): it waits for `add-sized-investments`
  and EXP-0159's grid replayed under the sizing rule.

## Attempt 3 (the planner after rulings 29–31: grid, swap, funnel and ceiling played again)

**Plain English.** Attempt 2 found the forecast planner level with the hand-written reference on the hard training
worlds and running its capacity down, because it deferred investments to an order's last cycle (ruling 29's
diagnosis). Ruling 30 fixed that (investments at their earliest cycle, the asks' lateness tie-break; 67367ef1), and
attempt 3 played the whole teacher check again at that code on the same 16 T-hard worlds and all of T: the 8-setting
grid, the swap table, the funnel and the ceiling (horizons 5 / 8 / 16 / 32). Worker `ccx23`, exit 0, recompute MATCH on
all four parts, worker deleted, 3.372 vCPU-h.

**Neutrality.** Every row the fix must not touch is unchanged: the 166 reference grid rows (`ref:makeable_split`,
`ref:mww_keyed`, 83 world-episodes each) and the 16 `K|R|R` swap rows equal attempt 2's on units, death, r_end,
rejection rates and held stock (only the new `reported` fields were added), and `K|R|R` still equals R's
`makeable_split` on 16 of 16. Every teacher row changed, as it should. The funnel and the ceiling report `neutral: true`
with no problem (each recorded play equals its unrecorded twin).

**The grid: the teacher is now ahead of R on T-hard, and the settings still tie.** Chosen as run by ruling 29's rule
`forecast|mean|5|0.5` (re-derived under ruling 34 below: `mean|5|0.9`) (best `forecast|periodic|5|0.9`; all 8 within 3 SE of it; no death in any setting). Paired
against R (the larger reference member per world-episode, 8,205 units on T-hard):

| setting | units | t − R (SE) | held |
|---|---|---|---|
| mean,5,0.5 (chosen) | 8,468 | +263 (162) | 323 |
| mean,5,0.9 | 8,605 | +400 (112) | 332 |
| mean,8,0.5 | 8,556 | +351 (121) | 438 |
| mean,8,0.9 | 8,574 | +369 (120) | 441 |
| periodic,5,0.5 | 8,554 | +349 (129) | 331 |
| periodic,5,0.9 | 8,622 | +417 (122) | 337 |
| periodic,8,0.5 | 8,534 | +329 (137) | 439 |
| periodic,8,0.9 | 8,571 | +366 (122) | 441 |

In attempt 2 every setting was behind R (−28 to −181). On all of T (83 world-episodes) the chosen setting is +94
(SE 33), 0 deaths. Consumer rejection on T-hard falls from R's 18.9% to 14.1%.

**Ruling 34: the tie rule's last form, and the choice re-derived from the rows.** Chosen on T-hard before any V play
and never amended again: the highest mean; ties within 3 SE; among ties no dead episode; then the most T-hard
world-episodes ahead of R; then mean < periodic, H 5 < 8, w 0.5 < 0.9. On attempt 3's rows (no replay) the ties count
16 / 16 world-episodes ahead of R for `mean|5|0.9` and `periodic|5|0.9`, 14 for `mean|8|0.5` and both `periodic|8`, 13
for `mean|8|0.9` and `periodic|5|0.5`, 12 for `mean|5|0.5`; **the choice is `forecast|mean|5|0.9`** (+400 units over R,
SE 112). `teacher/grid/choice.json` is re-derived (8790ebd4); the as-run choice (`mean|5|0.5`) is kept as
`choice_as_run.json`, and the swap, funnel and ceiling stay records of it (`played_choice`). Recompute: MATCH on grid,
swap, ceiling and funnel.

**(C): capacity at the end per world against R (T-hard, `mean|5|0.9`).** Each ratio is the teacher's over R's member's
on the same world-episode: working capacity at the end (`cap_end`), r_end = end capacity over the live maximum, r0_end =
end capacity over the maximum at reset (ruling 31.3). r0_end reads about 1.00 for everyone (the maximum grows about 7×
per episode in both stacks: 7.56× the teacher, 7.42× R), so it decides nothing. **Ruling 35 (the user's decision,
fa9b323f): the gate's run-down guard reads working capacity at the end over the hindsight-baseline member's, in absolute
units, at the margin 0.95; so the working-capacity column is the gate-relevant reading, and r_end's ratio (current /
max) is reported beside it.**

| world | R member | (t − R)/R | working capacity at end t / R | r_end t / R | r0_end t / R |
|---|---|---|---|---|---|
| calm-009 | makeable_split | +0.062 | 0.976 | 0.965 | 1.000 |
| calm-010 | makeable_split | +0.005 | 1.319 | 0.982 | 0.991 |
| calm-021 | makeable_split | +0.036 | 0.928 | 0.994 | 1.000 |
| calm-028 | makeable_split | +0.087 | 0.929 | 0.940 | 1.000 |
| calm-040 | makeable_split | +0.164 | 1.222 | 0.899 | 1.000 |
| calm-044 | mww_keyed | +0.088 | 0.904 | 1.045 | 1.000 |
| calm-064 | makeable_split | +0.027 | 1.402 | 0.949 | 0.979 |
| calm-069 | makeable_split | +0.051 | 0.961 | 0.939 | 1.000 |
| calm-082 | makeable_split | +0.059 | 0.930 | 0.903 | 1.000 |
| calm-098 | makeable_split | +0.071 | 0.910 | 0.904 | 1.000 |
| calm-109 | makeable_split | +0.029 | 1.296 | 1.094 | 1.053 |
| shocked-258 | makeable_split | +0.007 | 1.028 | 1.030 | 1.000 |
| shocked-275 | makeable_split | +0.025 | 1.171 | 1.139 | 1.005 |
| shocked-298 | makeable_split | +0.059 | 1.038 | 1.001 | 1.000 |
| shocked-300 | makeable_split | +0.081 | 1.029 | 0.928 | 1.000 |
| shocked-307 | makeable_split | +0.092 | 0.959 | 1.001 | 1.000 |

Mean of the ratios capped at 1, beside the paired guard's line 0.95: **working capacity at the end (the gate's run-down
reading, ruling 35) 0.969, above the line (5 of 16 worlds below 0.95)**; reported beside it, r_end 0.963 (7 below) and
r0_end 0.998. On all of T (83): working capacity 0.974 (18 below), r_end 0.967
(22 below). The as-run choice `mean|5|0.5` read r_end 0.959 (6 below) and r0_end 0.998 on T-hard.

**Swap: the teacher's strength is its buying; its accept and routing lose.** With every other decision fixed, the
planner's accept decision loses to the reference's in every combination: −4,616 (SE 1,019; `P|R|P` vs `P|R|R`),
−2,814 (633; `K|P|P` vs `K|P|R`), −8,135 (1,259; `K|R|P` vs `K|R|R`); with the reference's buying its routing loses
too, −1,208 (338; `K|P|R` vs `K|R|R`). Stage 3 takes buying (and investments) from the teacher, not its accept or
routing decisions.

**Ceiling: the forecast is not the limit** (medians over the 16 T-hard worlds, shares of R's units). Teacher − R: 0.059
at H 5, 0.074 at H 8 (0.059 at 16 and 32). The planner with the true future − the teacher: 0.003 (H 5), 0.002 (8), 0.006
(16 and 32). C_buy (buying with hindsight) − future: 0.025 (H 5), 0.017 (8), 0.015 (16), 0.014 (32). H 32's gate job
took 30 s (limit 600 s), not dropped. The room above the teacher is in buying with hindsight, not in a better forecast.

**Ruling 34, item 2: what C_buy does that the planner cannot — the per-ask replenishment cap** (DIAGNOSTICS 54).
Local, one episode on each of the three worlds where the ceiling sits furthest above the teacher, read-only (scripts
in `openspec/changes/rebuild-learned-stack/notes/3.1-scripts/`: `c_buy_trace.py`, `c_buy_cap_keys.py`,
`c_buy_capped.py`; 29–39 s and 0.39 GB per world). R's member is played with the plan observer, C_buy is solved with
every column labelled, and `mean|5|0.9` is played with the same observer; both plays equal their grid rows.

| world | R | teacher | C_buy | C_buy with the cap |
|---|---|---|---|---|
| calm-010 | 15,841 | 15,914 | 21,522 | 16,220 |
| shocked-258 | 17,290 | 17,404 | 22,257 | 17,517 |
| calm-109 | 13,371 | 13,761 | 16,762 | 13,676 |

- Capacity is not what binds: the plays use about 20% of the available capacity, and C_buy (on R's own capacity path)
  about 28–34%. Stock stays far below the inventory limits in all three.
- C_buy buys about 1.3× the inputs and makes them ahead (mean input stock about 1,070 units per cycle against the
  teacher's 134 on calm-010).
- The teacher's asks are flat (340 per cycle from cycle 11 on calm-010) because **98% of them sit exactly at
  `max_replenish`** (3,057 of 3,114 asks; 95% and 85% on the other two worlds). Decode caps each input ask at the
  producer's `max_replenish` (8–14 units per input per cycle here, ADR-0025); the teacher's program carries the cap
  (`ask_cap`), the ceiling does not. C_buy exceeds it on 1,271 of 1,566 (buyer, input, cycle) keys on calm-010, with
  27.5k of its 43k bought units above it.
- **Discriminating check:** with one row per (buyer, input, cycle made) holding the bought units at the cap, C_buy
  falls to within 2% of the teacher on all three worlds (last column). The cap is cut per cycle made, where the domain
  cuts per cycle asked; the two agree in steady state, so calm-109's capped bound sits 0.6% under the teacher.
- **So the room C_buy shows above the planner here is the ceiling's relaxation of the action space's replenishment cap,
  not something the planner's program misses.** The planner does not change, and its grid is not replayed. Whether the
  cap is a world rule (keep it and add it to the ceiling) or an encoding limit (widen it) is a question about the
  emulation; the superviser has sent it on for the user.

**Status.** `teacher/grid/choice.json` names `forecast|mean|5|0.9` (ruling 34). The 3.2 read points at it and is not
frozen: the director schedules the freeze after reading attempt 3.

## Attempt 2 (T-hard extended; grid, swap and timing played)

**Plain English.** The forecast planner (the teacher that plans production and buying on a forecast of consumer
demand) has three settings: the forecast rule (trailing mean or a periodic pattern), how many cycles ahead it plans
(H 5 or 8) and how much weight the forecast orders carry (w 0.5 or 0.9). The question was which of the 8 combinations
to pin, chosen only on hard training worlds, so that nothing about the teacher is tuned on the worlds that later judge
it. A "hard" world (T-hard) is a 12-producer `ws_loaded` training world where the hand-written reference
(`k5_rf5x` × `makeable_split`) rejects at least 10% of the consumer orders on its first episode. Attempt 1 found only 5;
the authorised extension continued T's `ws_loaded` 12 stream and found 11 more, so **16 T-hard worlds** decided (gate
12).

**The answer: the settings barely matter, and the pinned rule picks the cheapest one, `forecast|mean|5|0.5`.** All 8
combinations are within 3 standard errors of the best on T-hard (the best is `periodic|8|0.5`, 8,177 units against the
chosen 8,025; difference −153, SE 79). The pre-registered rule breaks such a tie towards mean, then H 5, then w 0.5,
so the chosen combination is `mean|5|0.5`. It is also the one combination with the lowest units and one death on
T-hard (`calm-082`, episode 547602183; `mean|5|0.9` dies there too). The rule does not read deaths; that is recorded
here, not acted on. Against the reference's larger member R (8,205 units on T-hard), every combination is level
(the chosen one −181, SE 185).

**Amended after the data (ruling 29, 8e7be2f9): the choice is `forecast|mean|8|0.5`.** Reason: ruling 26's licence
reads deaths, so a tie that dies should not be the teacher. The amended rule: among the settings within 3 SE of the
best, a setting with a dead episode loses to one without, then the pinned order (mean, H 5, w 0.5). It is applied to
the recorded rows, with no replay: `teacher/grid/choice.json` is re-derived (`chosen` and `rule` change; every table is
unchanged), and the as-run choice is kept as `teacher/grid/choice_as_run.json`. The swap and the timing were played
with the as-run choice (`mean|5|0.5`) and stay as played (`rb_teacher_grid.played_choice` reads the as-run file, so
`recompute` gives MATCH). `choice.json` is not pinned yet. If the planner changes after checks A–C, the grid is
replayed on T-hard and the rule applied again.

**Per world on T-hard (ruling 29's checks A and C, from the recorded rows).** The teacher's units against R (the
larger reference member per world-episode), its end-of-episode capacity ratio against R's member's, and its investment
rejection rate:

| world | R (units) | R member | mean,8,0.5 (t − R)/R | r_end t / R | mean,5,0.5 (t − R)/R | r_end t / R | investment rejection t / R |
|---|---|---|---|---|---|---|---|
| calm-009 | 4448 | makeable_split | +0.047 | 0.952 | +0.053 | 0.981 | 0.000 / 0.003 |
| calm-010 | 15841 | makeable_split | -0.017 | 0.943 | -0.024 | 0.952 | 0.000 / 0.000 |
| calm-021 | 5415 | makeable_split | +0.041 | 1.012 | +0.036 | 1.089 | 0.006 / 0.015 |
| calm-028 | 2429 | makeable_split | +0.051 | 0.955 | +0.052 | 0.953 | 0.003 / 0.028 |
| calm-040 | 12151 | makeable_split | +0.102 | 0.559 | +0.059 | 0.806 | 0.000 / 0.000 |
| calm-044 | 7335 | mww_keyed | +0.041 | 0.995 | +0.003 | 1.008 | 0.005 / 0.001 |
| calm-064 | 13895 | makeable_split | -0.030 | 0.858 | -0.048 | 0.839 | 0.000 / 0.000 |
| calm-069 | 6659 | makeable_split | -0.015 | 0.957 | -0.015 | 0.932 | 0.006 / 0.000 |
| calm-082 | 4488 | makeable_split | -0.519 | 0.495 | -0.540 (dead) | 0.398 | 0.106 / 0.009 |
| calm-098 | 2749 | makeable_split | +0.066 | 0.865 | +0.056 | 0.844 | 0.001 / 0.005 |
| calm-109 | 13371 | makeable_split | +0.013 | 1.059 | -0.003 | 1.063 | 0.000 / 0.000 |
| shocked-258 | 17290 | makeable_split | -0.053 | 0.895 | -0.070 | 0.923 | 0.001 / 0.000 |
| shocked-275 | 12042 | makeable_split | +0.004 | 1.142 | -0.009 | 1.110 | 0.000 / 0.001 |
| shocked-298 | 4356 | makeable_split | +0.031 | 0.899 | +0.035 | 0.909 | 0.004 / 0.000 |
| shocked-300 | 3236 | makeable_split | +0.039 | 0.914 | +0.037 | 0.824 | 0.003 / 0.006 |
| shocked-307 | 5580 | makeable_split | +0.057 | 1.009 | +0.058 | 0.963 | 0.000 / 0.005 |

- **`calm-082` collapses under every setting** (the grid's 8 settings give 1,578–2,765 units against R's 4,488; two
  die). Check A traced it (one episode, local; per cycle): from cycle 1 the planner's accept turn declines every
  investment bid that its program schedules in the order's last TTL cycle (16 of 16 at cycle 1, where R accepts 11),
  so the restorations clear in bursts at t + 2 and each producer restores once in three cycles. Every investment order
  is funded (the fund turn is not involved). The capacity ratio falls from 0.77 to 0.27 by cycle 90, against R's
  0.58–0.69. A delayed bid is not a rejected order, so the investment rejection rate (0.10) understates it; the
  run-down shows it.
- **The three large worlds `calm-010`, `calm-064`, `shocked-258`** (15,000–17,000 units): the teacher is 2–5% behind
  R, with a capacity ratio 0.86–0.95 of R's.
- **Where the teacher is ahead it usually runs capacity lower:** with `mean|8|0.5`, 11 of 16 worlds have an edge,
  and 7 of those 11 end with a lower capacity ratio than R's member (`calm-040` +10.2% at 0.56). Across the 16
  worlds the units difference and the capacity ratio move together (correlation 0.56; 0.78 with `mean|5|0.5`).
- **T's 43 easy `ws_loaded` worlds** (R rejects < 10%): `mean|8|0.5` is +1.6% over R on average (median +1.1%, range
  −1.3% to +4.9%), no death, median capacity ratio 0.96 of R's.

**The swap table answers "which of the planner's decisions loses to the reference's".** Each cell is buying | routing
| accept, each by the planner (P), the reference (R) or, for buying, `k5_rf5x`'s own asks (K). K|R|R equals R's
`makeable_split` member on all 16 world-episodes (check holds).
- Under the planner's own buying, its routing and its accept are level with the reference's (P|P|R vs P|R|R −227,
  SE 105; P|P|P vs P|P|R +275, SE 199). The full planner (P|P|P, 8,025) is level with the reference (K|R|R, 8,146).
- **The planner's accept only works with its own routing.** With the reference's routing it declines the bids it did
  not plan: P|R|P 1,780 units (7 of 16 dead), K|R|P 197 (15 dead).
- **The second loss** (ruling 23: the planner's routing under the reference's buying): K|P|R loses 1,145 units to
  K|R|R (SE 301), on all 16 worlds; K|P|P loses a further 3,015 (SE 636) with 11 of 16 dead. **Cause, from the rows:
  with `k5_rf5x`'s asks fixed in the program (`kbuy`), the program is unsolved in many cycles** (K|P|R 24 of 100
  cycles on average, up to 94; under the planner's own buying 0). An unsolved cycle leaves an empty plan: nothing is
  routed by plan, and the planner's accept declines every bid, investment bids included (K|P|P investment rejection
  0.49 against 0.002 in K|P|R; capacity runs down, r_end 0.31). The two largest routing losses are the worlds with the
  most unsolved cycles (calm-021 −4,634 at 94; calm-044 −3,383 at 72). Worlds with 1–3 unsolved cycles still lose
  250–750 units; that residual is not yet diagnosed (the rows carry no per-cycle solver status). `kbuy` is a reported
  arm; the teacher plays its own buying, where no cycle was unsolved.

**The `kbuy` residual (after ruling 29, local traces, one seed).** On worlds with 1–3 unsolved cycles the loss of
K|P|R against K|R|R (−250 to −750) has two parts. On `calm-064` (−432): the program is infeasible in cycles 1 and 2
(HiGHS), and the routing loss sits in cycles 3–20 (−357); letting `makeable_split` route cycles 1–2 leaves −257,
spread over the episode (the planner's solved routing around `k5_rf5x`'s asks, about −2.6 units per cycle);
`calm-109` shows the same start (−469 of −541 in cycles 1–20). **The infeasible constraint:** dropping the fixed
asks' lower bounds, the input-stock rows or the stock balance restores feasibility; dropping supplier capacity, the
inventory rule at the ask or the ask cap does not. The minimal conflicting set is 7 of the 32 fixed asks, the
downstream buyers' asks of composite inputs (products 10–12, 78 units), which their makers cannot make within the
order's lifetime from the stock they hold: the program forces asked = made, where the domain lets an unmade ask
expire (DIAGNOSTICS 51). The calm-082 collapse is DIAGNOSTICS 52.

**Ruling 29's checks, narrowed (A, C) and the ceiling on T-hard (B).**
- **Does the accept turn buy its units with capacity?** On `calm-082`, yes. The planner's accept defers restoration
  bids to t + 2: 302 of its 332 accepted restorations clear two cycles after placement. The gates then place half as
  many, so the capacity restored halves (4,546 units against 9,117 under P|P|R, the same plan with the default
  accept). All orders are funded.
- **On most other worlds, a lower r_end is mainly a ratio effect.** P|P|P's accept clears more upgrades, which raise
  max capacity, so r = current / max falls while absolute capacity is equal or higher.
  - Local traces of mean|5|0.5, one seed, `investment_completed` counted:
    - `calm-064`: 137 upgrades against 79 (R 74); end capacity 6,601 / 9,124 against R's 4,607 / 5,444.
    - `shocked-300`: 213 against 186; 1,376 / 2,388 against 1,285 / 2,237.
    - `calm-040` is mixed: 146 restorations deferred, more upgrades, end capacity equal to R's, mean capacity over the
      episode 7% lower.
  - The swap rows give the capped r_end ratio P|P|P / K|R|R a mean of 0.891 (P|P|R 0.973); P|P|P is below K|R|R on
    13 of 16 worlds.
  - That ratio mixes real loss with this effect. The rows carry no delivered-restoration counts and no absolute
    capacity.
- **(B) `artifacts/ceiling-1`** (ccx23 178654117 at 881b35a0, 0.632 vCPU-h, stage 3; the replayed member equals its
  grid row on 16 of 16, all bounds optimal, recompute MATCH). Played on the pinned planner before the instruction to
  wait for A and C, and valid as played. Per world, over R, H 5 / H 8:
  - teacher − R: mean −0.020 / −0.009, median +0.035 / +0.039.
  - **The future rows below are the planner before ruling 30's fix, superseded by attempt 3** (`ceiling.json` carries
    the same note). Only C_buy, C_all and the member's neutrality from this run carry forward.
  - future − teacher: mean +0.005 / +0.009 (pre-fix planner).
  - C_buy − future (pre-fix planner): mean +0.140 / +0.125, median +0.108 / +0.078. Large on `calm-082` (0.52), `calm-010` (0.37),
    `shocked-258` (0.32) and `calm-109` (0.25).
  - On `calm-040`, C_buy is below the future arm (−0.03 / −0.06). C_buy holds investments at R's, and the planner's
    extra upgrades beat that bound (C_all − C_buy 0.37 there).

**The two planner fixes, attributed (the director, after the review of 8c7bf183).** Three states of the chosen
setting (`rb_teacher`, `forecast|mean|8|0.5`), local, one seed, horizon 100: as run in attempt 2 (before ruling 30's
fix, 588ee304); with the investment fix only (ruling 30's earliest-cycle investments and the review's gate key by
investment kind); with the investment fix and the asks' lateness tie-break (67367ef1, what attempt 3 plays).

| world | units: as run / investment fix / + asks' tie-break | r_end | restorations accepted at placement | input asks accepted at placement |
|---|---|---|---|---|
| calm-082 | 2,158 / 4,602 / 4,606 | 0.340 / 0.621 / 0.629 | 27 of 369 / 682 of 682 / 700 of 700 | 448 / 611 / 1,049 of about 1,000–1,500 |
| calm-009 | 4,657 / 4,702 / 4,783 | 0.633 / 0.637 / 0.667 | 563 of 564 / 584 of 585 / 598 of 599 | 682 / 702 / 1,239 of about 1,550 |
| calm-010 | 15,577 / 15,698 / 15,309 | 0.763 / 0.760 / 0.805 | 512 of 527 / 541 of 541 / 524 of 524 | 2,290 / 2,286 / 2,728 of about 3,050 |

- The as-run row reproduces attempt 2's grid rows exactly (2,158, 4,657, 15,577).
- The investment fix carries calm-082's recovery (2,158 → 4,602) and changes the other two worlds by less than 3%.
- The asks' tie-break moves input asks to acceptance at placement on every world (calm-009 682 → 1,239; calm-010
  2,286 → 2,728) and raises r_end, but its effect on units differs in sign: +81 on calm-009, +4 on calm-082, −389 on
  calm-010 (−2.5%).
- **Attempt 3 plays both pieces together** (67367ef1); its rows measure their sum, not each piece.

**Planned against placed, and units clipped between them (the director, after the review).** A local read-only
trace of `rb_teacher` (`forecast|mean|8|0.5` at 67367ef1, the code attempt 3 plays, plus the decode counter of
3360a37f), one seed, horizon 100, on all 16 T-hard world-episodes: input units **planned** (the program's asks of each
cycle), **placed** (the event record's `order_placed`), and the units clipped on the way, counted at the action's
encode and decode (a read-only wrapper on `aec_env.decode_producing`): asks above `max_replenish` and units the decode's
headroom rule cut. Raw producers buy nothing.

| world | units | intermediate: planned = placed | final: planned = placed | clipped: over max_replenish / headroom |
|---|---|---|---|---|
| calm-010 | 15,309 | 15,986 = 15,986 | 15,594 = 15,594 | 0 / 0 |
| shocked-258 | 17,442 | 19,479 = 19,479 | 17,846 = 17,846 | 0 / 0 |
| calm-109 | 13,798 | 14,834 = 14,834 | 14,662 = 14,662 | 0 / 0 |
| calm-009 | 4,783 | 5,306 = 5,306 | 5,467 = 5,467 | 0 / 0 |
| calm-021 | 6,025 | 6,865 = 6,865 | 6,857 = 6,857 | 0 / 0 |
| calm-028 | 2,638 | 3,018 = 3,018 | 3,079 = 3,079 | 0 / 0 |
| calm-040 | 13,982 | 14,977 = 14,977 | 14,553 = 14,553 | 0 / 0 |
| calm-044 | 7,882 | 8,863 = 8,863 | 9,137 = 9,137 | 0 / 0 |
| calm-064 | 13,872 | 14,778 = 14,778 | 14,646 = 14,646 | 0 / 0 |
| calm-069 | 6,897 | 7,837 = 7,837 | 8,040 = 8,040 | 0 / 0 |
| calm-082 | 4,606 | 5,411 = 5,411 | 5,176 = 5,176 | 0 / 0 |
| calm-098 | 2,960 | 3,417 = 3,417 | 3,323 = 3,323 | 0 / 0 |
| shocked-275 | 12,640 | 13,261 = 13,261 | 13,563 = 13,563 | 0 / 0 |
| shocked-298 | 4,539 | 5,050 = 5,050 | 5,306 = 5,306 | 0 / 0 |
| shocked-300 | 3,475 | 4,018 = 4,018 | 4,102 = 4,102 | 0 / 0 |
| shocked-307 | 6,052 | 6,771 = 6,771 | 6,917 = 6,917 | 0 / 0 |

**Placed = planned on every world and level, and nothing is clipped at decode.** Planned − placed = clipped = 0
everywhere, so nothing goes elsewhere. The 3.2 pre-registration may say "placed = planned" citing this table. Attempt
3's funnel (launched at 548f3293, before the decode counter) carries planned and placed but not the clipped columns.

**Seconds per episode** (ccx23, under load, horizon 100):
- 12 producers (grid, 83 world-episodes each): chosen combination mean 9.1 s (max 22.2), H 8 about 12.5–13 s (max 43),
  the reference members about 2.8 s.
- 42 producers (timing, two T world-episodes): chosen 148 / 287 s, `future` 152 / 258 s, `visible` 70 / 91 s,
  `kbuy` 115 / 204 s (226 / 308 units: it collapses at 42 as at 12), reference `makeable_split` 42 / 58 s.

**A correction found before this run (`realised()`, a56895d1).** The clairvoyant arm's input `realised()` first read
cycle c's consumer order as `schedule[c % len]`; cycles count from 1 and a consumer's first order is its schedule's
entry 0, so the arm put cycle c + 1's order at cycle c (every order one cycle early). The leak test with `future` as its negative control found it and
the fix (`schedule[(c - 1) % len]`, checked against the recorded orders) went in before attempt 1. No reported number
was ever computed with the wrong index.

- **Run:** ccx23 178643131, commit fde1e05c, 10:03–10:52Z 2026-12-02; worker life **3.405 vCPU-h** (stage 3;
  guard 7.5). Every phase exited 0; `recompute`: grid, swap, timing MATCH.
- **Extension** (`teacher/extension/`): 107 more `ws_loaded` 12 draws read in the pinned order (2 calm : 1 shocked),
  11 kept, locked (`extension_lock.json`); the pool's seeds are reserved (`rb_train_extension`).
- **Choice** (`teacher/grid/choice.json`): `chosen` `forecast|mean|5|0.5`, the T-hard table and the all-T table
  (`table_all_t`, 83 world-episodes: every combination level with R, chosen −4, SE 37).
- **Stage 3 spent on EXP-0159:** attempt 1 0.342 + attempt 2 3.405 = **3.747 vCPU-h** (the ledger runs booked to
  stage 3 are recorded in their commits).

**Files** (`artifacts/attempt-2/`): `host.json`, `stamps`, `job.exit`, `recompute.log`, `worker_check.log`;
`teacher/extension/{extension.json, extension_lock.json, rows.jsonl}`, `teacher/grid/{spec.json, rows.jsonl,
hardness.json, choice.json}`, `teacher/swap/{spec.json, rows.jsonl, swap.json}`,
`teacher/timing/{spec.json, rows.jsonl, timing.json}`, the `*.exit` markers.

## Attempt 1 (stopped at the T-hard count gate)

**Plain English.** Before choosing the forecast planner's settings, the run measures which of the training (T)
worlds are hard enough to tell the settings apart: a `ws_loaded` 12-producer T world counts as hard when the
hand-written reference (`k5_rf5x` × `makeable_split`) rejects at least 10% of the consumer orders on its first episode
(ruling 24's addition). At least 12 such worlds must decide the choice. Only 5 of T's 48 `ws_loaded` worlds reach 10%,
so the run stopped there, as pre-registered: no grid, no fallback to all of T. Nothing was chosen.

- **What was measured** (ccx23 178631443, run commit 17af3474; R's two members on every 12-producer T world, first
  episode, horizon 100): `k5_rf5x` × `makeable_split` rejection rates per world in `artifacts/teacher/grid/hardness.json`.
  - `ws_loaded` (48 worlds): median 2.8%, maximum 41.5%; 16 worlds at ≥ 5%, **5 at ≥ 10%** (calm-009, calm-010,
    calm-021, calm-028, shocked-258).
  - `sparse_wide` (24 worlds): median 0.4%, maximum 2.1%.
- **Cost:** worker life 0.342 vCPU-h (worker check 41 s, R's pass 111 s); stage 3.
- **Next** is the superviser's and the director's: continue T's `ws_loaded` 12 streams (ruling 24's separate step:
  up to 16 found or 192 more candidates, fewer than 8 found → stop), or another hardness line.

**Files** (`artifacts/`): `host.json`, `stamps`, `job.exit` (14 `too_few_hard`), `worker_check.log`;
`teacher/grid/{spec.json, rows.jsonl (R's 144 rows), hardness.json}`, `teacher/grid.exit` (4).


## Note by rebuild rulings 44 / 45 (2026-12-07)

The 42-producer timing rows were played on `rb_imitation.make_env` (producer turns, 64 accept slots) and carry no counter; no reading of this record rests on them.
