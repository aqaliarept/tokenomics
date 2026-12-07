# EXP-0137: M6 independent read (F40 + v15 turn heads vs the bar on fresh worlds)

**Reading: `confirmed`. F40 + v15 heads read `better` at both 12 and 42 producers, with no guard failed and no
deficit cell.**

Change `add-m6-independent-read`, pre-registration v27 (`46e3162c…`, frozen before data), source commit `1403c8a8`
(clean tree, `--verify-source-commit`). Ledger entry `held-out/m6-indep-v1`: pending before the launch, `done` after.
One shot; not resumed.

## In plain English

**The question.** M6's result, F40 with the v15 turn heads, had beaten the hand-written bar (k5_rf5 producer + MWWk
orderer) on M6's own held-out worlds (EXP-0131). Those worlds had been played before and partly informed later work.
This read asks the same question on worlds nobody had ever played: freshly drawn worlds of the kind the stack was
built for, at 12 producers (48 worlds) and at 42 producers (24 worlds). Is the learned stack at least as good as the
bar there, or better?

**How the worlds were chosen.** Worlds were drawn from the world-space generator under a new name (`m6-indep-v1`)
in a fixed order. A world was kept if it was loaded enough (measured tightness ρ above 0.28), if the bar survived it,
and if the bar did not already fill 95% or more of consumer orders. The last two checks were made on two *screening*
episodes that only the bar played. The kept list was written and hashed before any reading episode was built. Then
every arm, the bar included, played two *other* episodes per world (the *reading* episodes), each with two orderer
draw replicates. So the worlds were chosen on the bar's results, but the comparison uses rows nobody selected on.

**What was measured.** For each world, the learned stack's consumer units minus the bar's (averaged over its 2
episodes × 2 replicates); g = the mean of that gap over worlds. The **floor** is 3 standard errors of g over worlds:
a gap above it is "better", one within it is "parity". Three **guards** must also hold: the stack may not die more
often than the bar, may not run its capacity down in a larger share of episodes (the *run-down share*: episodes ending
with mean capacity ratio below X = 0.75 of the starting one), and may not starve consumers in a larger share of
episodes (the *starvation share*: episodes in which some consumer gets less than Y = 0.73 of its ordered units). X / Y
are the frozen side-effect parameters v2.

**What came out.**
- **12 producers: `better`.** The learned stack completed on average **+478.7 consumer units per episode more** than
  the bar (+13.5% of the bar's 3,551), against a floor of 234.9 (SE 78.3). Guards: deaths 0 vs 0; run-down share
  0.380 vs 0.891; starvation share 0.536 vs 0.635. It is ahead on 45 of 48 worlds; the three behind are within 28
  units (12-0014 −27.8, 12-0059 −7.2, 12-0034 −6.5).
- **42 producers: `better`.** **+2,785.5 units per episode** (+8.9% of the bar's 31,358), floor 1,508.2 (SE 502.7).
  Guards: deaths 0 vs 0; run-down share 0.240 vs 0.823; starvation share 0.635 vs 0.792. Ahead on 23 of 24 worlds; the
  one behind is 42-0032 (−186).
- **Overall: `confirmed`.** Both sizes read `parity` or better (here both `better`). M6's result holds on fresh worlds,
  at both sizes, and its edge is not only in units: it runs capacity down in far fewer episodes than the bar.

**Where the gain comes from (reported, never deciding).**
- **RL vs imitation.** The imitated stack before RL (`imit`, EXP-0100's models) is only slightly ahead of the bar at
  12 (+131.0, floor 125.6: `better` by a hair) and level at 42 (−264.2, floor 1,087: `parity`). Its run-down share is
  0.760 at 12 (bar 0.891) and 0.792 at 42 (bar 0.823). RL's effect (F40 default turns − imit) is **+302.7 at 12
  (floor 233.5)** and **+2,549.6 at 42 (floor 1,679.9)**, both above their floors: RL carries most of the gain and most
  of the run-down relief. Of the bar-to-`f40_v15` relief (0.511 at 12, 0.583 at 42), RL gives 0.416 at 12 (about four
  fifths; imitation 0.130) and 0.573 at 42 (nearly all).
- **The turn heads.** The v15 turn heads add **+45.0 at 12 (floor 46.2)** and **+500.1 at 42 (floor 586.0)**: positive at
  both sizes but just inside their floors, so not resolved on their own. F40 with default turns already reads
  `better` at both sizes (+433.7 / +2,285.4). EXP-0131 had found the same split (+558.5 from F40, +49.9 from the heads
  at 12).
- **Where it is strong.** The gap grows with load: by ρ tercile it is +114 / +497 / +825 at 12 and +1,329 / +1,969 /
  +5,058 at 42. It is positive in every cell of every axis map (makers per product, ρ tercile, calm vs shocked, demand
  pattern); the weakest cells are 12 producers with cyclic or moving-hit demand (+154 / +128) and 42 producers with
  burst demand (2 worlds, +277). **No deficit cell** (a cell of ≥ 4 worlds with a mean gap below −3 SE) at either size.
- **How concentrated.** The top quarter of worlds carries 66% of the total gap at 12 (top world 12-0009 +2,504) and
  57% at 42 (top 42-0005 +7,299). The medians are lower than the means (+308 at 12, +1,890 at 42) but well positive,
  and dropping the top two worlds leaves +410 at 12 and +2,381 at 42, both still above the floors.
- **Cost of the gain.** The learned stack holds more inventory than the bar (holding 353 vs 275 units per cycle at
  12, 1,792 vs 1,592 at 42) and has a smaller run-down and starvation term; no arm died in any reading episode.

**The dropped worlds.** All filters were applied in draw order until 48 / 24 worlds were kept.
- 12 producers (192 draws): **55 dropped by ρ** (offline, over the whole pool; 21 of them before the 48th kept world),
  **2 dropped because the bar died** on a screening episode (12-0025, ρ 4.61: both replicates of one episode;
  12-0052, ρ 0.64: both episodes), **1 dropped as saturated** (12-0000: bar fill 0.960). 86 draws were not needed
  (after the 48th kept world; 13 of them screened in the last wave but not used). No reserved-seed or duplicate skip.
- 42 producers (96 draws): **32 dropped by ρ** (13 before the 24th kept world), **1 skipped** because its world seed is
  a reserved seed (42-0006, an earlier stage's episode seed), 39 not needed. No bar death, no saturated world: all 24
  screened worlds were kept.
- The cost of the filters (design.md D3): the two worlds where the bar died are not credited, even though the learned
  stack might have survived them.

**What this leads to (design.md D10, `confirmed`).** M6's result holds independently at both sizes. **Whether to make
F40 + v15 the gate candidate, and the roster with k5_rf5 + MWWk that such a gate needs, are the user's decisions.** No
roster, registry or champion file was changed. The read's worlds and seeds of both stages are now reserved (design.md
D2): they must not be used for training or tuning. Separately (user decisions, outside this change), the gradient by
reward term and the local reward share remain the next proposed step before any 42-producer pilot.

## Setup
- **Arms** (design.md D1): `f40_v15` (deciding; EXP-0126 `models.pt` `c62a3ce8…` + the EXP-0110 start's replenish
  head `697d94c0…`), `k5_rf5` (the bar, k5_rf5 + MWWk), `f40_def` (F40, default turns; reported), `imit` (EXP-0110
  `start_models.pt`; reported).
- **Worlds:** atlas `m6-indep-v1`, pools 192 / 96, kept 48 / 24 (targets; floors 36 / 16), horizon 100 / 200.
- **Stages:** `m6-indep-screen` (bar only, 2 episodes × replicates 0 / 1, selection only) and `m6-indep-read`
  (every arm, 2 episodes × replicates 0 / 1). No episode seed shared between the stages (checked: 0 overlap).
- **Reading rule** (v27 `reading`): design.md D5; overall from `f40_v15`. Floor 3 SE over worlds (fresh worlds have
  no atlas noise floor, so this differs from EXP-0131's floors; EXP-0131 is not re-read).

## Run (2026-11-27 UTC)
- Pod `33jvhcmc1ssqg0`, fresh `--create-pod`, secure cloud, cpu5c **16 vCPU**, `runpod/base:0.7.0-ubuntu2004`,
  EUR-IS-1, host 157.157.221.177, under the watchdog (`podrun.py`, hard stop 2,858 s from creation = 12.70 vCPU-h,
  periodic pull every 300 s, bad host refused). Log: `artifacts/launch_read.log`.
- Created 22:24:13; SSH 22:24:25; setup 38 s; job start 22:24:52; selection locked 22:27:24 (`selection.json` SHA
  `8313d08a…`, content hash `75999fd9…`); 1,152 reading jobs 22:27:29–22:59:06; exit 0; pulled; terminated 22:59:11.
- **Billed 16 vCPU × 2,098 s = 9.32 vCPU-h** (estimate 8.47, stop 12.70; not hit). 42-producer learned-arm episodes
  took about 1.6× the timing seed (`f40_v15` 96 s vs 57 s), 12-producer episodes at or below it; the screen was
  faster than priced (2.6 min vs ~5). Tranche: 9.48 of 15.

## Verification
- `--mode recompute` on `artifacts/run`: **MATCH** (exit 0).
- `reading.json`: `invalid` [], not a dry run, `prereg` = the v27 pin, source commit `1403c8a8…`, 1,152 rows.
- Lock order: `selection_lock.json` locked at 1795818444.4 with 0 reading rows; the first reading row finished at
  1795818462.2. Screening rows (352) all carry stage `m6-indep-screen`, reading rows (1,152) all `m6-indep-read`.
- 288 world-episode-replicates × 4 arms, none missing, no duplicate; demand and shock digests equal across the four
  arms on every one.

## Tables (from `artifacts/run/reading.json`)

| size | arm | reading | g | SE | floor | worlds | deaths (bar) | run-down share (bar) | starvation share (bar) |
|---|---|---|---:|---:|---:|---:|---|---|---|
| 12 | **f40_v15** | **better** | 478.67 | 78.31 | 234.94 | 48 | 0 (0) | 0.380 (0.891) | 0.536 (0.635) |
| 12 | f40_def | better | 433.69 | 74.94 | 224.82 | 48 | 0 (0) | 0.344 (0.891) | 0.547 (0.635) |
| 12 | imit | better | 130.97 | 41.85 | 125.55 | 48 | 0 (0) | 0.760 (0.891) | 0.594 (0.635) |
| 42 | **f40_v15** | **better** | 2785.49 | 502.72 | 1508.15 | 24 | 0 (0) | 0.240 (0.823) | 0.635 (0.792) |
| 42 | f40_def | better | 2285.36 | 422.16 | 1266.49 | 24 | 0 (0) | 0.219 (0.823) | 0.688 (0.792) |
| 42 | imit | parity | −264.23 | 362.45 | 1087.34 | 24 | 0 (0) | 0.792 (0.823) | 0.792 (0.792) |

| size | effect | g | SE | floor |
|---|---|---:|---:|---:|
| 12 | RL (f40_def − imit) | 302.72 | 77.83 | 233.49 |
| 12 | turn heads (f40_v15 − f40_def) | 44.97 | 15.41 | 46.22 |
| 42 | RL (f40_def − imit) | 2549.59 | 559.96 | 1679.87 |
| 42 | turn heads (f40_v15 − f40_def) | 500.12 | 195.33 | 585.99 |

Reward terms (mean per reading row):

| size | arm | units | run-down term | starvation term | death term | holding units / cycle |
|---|---|---:|---:|---:|---:|---:|
| 12 | f40_v15 | 4029.90 | 49.44 | 804.38 | 0 | 353.03 |
| 12 | f40_def | 3984.92 | 48.96 | 800.79 | 0 | 360.99 |
| 12 | imit | 3682.20 | 110.02 | 854.81 | 0 | 323.26 |
| 12 | k5_rf5 | 3551.23 | 123.49 | 877.78 | 0 | 275.47 |
| 42 | f40_v15 | 34143.11 | 362.60 | 4570.03 | 0 | 1791.80 |
| 42 | f40_def | 33642.99 | 359.29 | 4643.00 | 0 | 1888.29 |
| 42 | imit | 31093.40 | 791.50 | 5044.23 | 0 | 1758.81 |
| 42 | k5_rf5 | 31357.62 | 802.72 | 5216.77 | 0 | 1592.12 |

The full axis maps (makers per product, ρ tercile, regime, demand pattern; per cell worlds, mean gap, SE, share
negative, worst world) and the per-world table are in `artifacts/run/RESULT.md` and `artifacts/run/reading.json`.

## Files
- `artifacts/timing/timing.json`, `artifacts/sizes.json` (task 2.1)
- `artifacts/run/`: `run.json`, `selection.json`, `selection_lock.json`, `segments/` (2 screen waves, 18 read
  segments), `screen_rows.jsonl`, `episode_rows.jsonl`, `rows.live.jsonl`, `reading.json`, `RESULT.md` (driver's)
- `artifacts/launch_read.log` (watchdog + launcher log)

## Conclusions
- M6's result (F40 + v15 heads) is confirmed on fresh, never-played worlds at both sizes: `better` at 12 (+13.5%) and
  at 42 (+8.9%), every guard held, no deficit cell, ahead on 45 / 48 and 23 / 24 worlds.
- RL is what carries it (above its floor at both sizes); the turn heads add a positive but unresolved increment; the
  imitated start alone is about level with the bar.
- Gate candidacy and the roster it needs are the user's decisions (design.md D10).


## Marked by rebuild rulings 44 / 45 (2026-12-07): possibly affected at 42 producers

**The 64 accept slots declined no bid unit of `f40_def` or `imit` here and at most 0.00% of `f40_v15`'s consumer units at 42; the reading stands.** At 42 (deciding: `confirmed` needs both sizes): `f40_v15` `better`, `f40_def` `better`, `imit` `parity`. `f40_def` (3 / 96 rows, max 22) and `imit` (7 / 96, max 565): **0 bid units declined**, claims reordered only, not affected (so `imit`'s `parity` is not understated by the slots). `f40_v15`: `beyond_k` > 0 on 1 / 96 rows; in those rows 0 consumer-bid units and 892 input-bid units were declined for any reason, at most 0.00% of its consumer units at 42. The accept turn of a producing agent (ADR-0062) had 64 bid slots when this record was played; the slot counts became a setting (`accept_slots`) only with rebuild ruling 41. Bids past the 64th are declined; carried reservations, pending claims and fund requests past their slots are only kept in default order. `beyond_k` (the env's `turn_beyond_k`) counts all of them together. The rows tell declined bids apart through the routing tracer's `trace_rejected_bid_units_*_declined`: for an arm on the default accept turn (`f40_def`), which declines nothing by policy, every declined bid unit is a bid past the slots, and an arm that declined no bid unit at all lost none past them; for `f40_v15`, whose learned accept head declines by policy too, the declined units in rows with `beyond_k` > 0 are an upper bound. The readings are not recomputed. 12-producer readings are not concerned, and the hand-written stack on the plain auction never plays the accept turn. **Conservative where the learned stack is ahead:** the slots could only have held back the learned stack (under turns), never the hand-written stack (plain auction), so a reading with the learned stack ahead stands as a lower bound.
