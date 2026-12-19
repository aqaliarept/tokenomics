# EXP-0186: the world-space probe at 12 producers (add-gate-v4 D10, rulings 10 and 11, task 6.2): `no_room_12`

**Play only, no fit; not an acceptance read.**

## Plain English

The gate now reads only the consumer orders placed after a warm-up of 30 cycles (D9, ADR-0078); the start is reported
apart. On that reading, the v4 draft registry's hard families are filled by the best hand-written stack, so they leave
no room for a candidate to show an edge. This probe asked: **where in the world space does a strong stack still leave
room after the start?**

It sampled 256 worlds at 12 producers with the atlas sampler (ADR-0057's levers and ranges unchanged: consumer and
quantity multipliers, capacity scale, heterogeneity, shocks and the demand pattern). On each world, one episode was
played under the rules of new world sets by six stacks:
- the five hand-written members: the four of U4 and `k5_rf5x` × `random`;
- `s6`, reported only.

For each world the **best member** is the one that delivers the most units on the orders placed after cycle 30. Its
fill there sorts the world:
- **saturated:** 95% or more;
- **thin:** from the gate's line (93% calm, 88% shocked) to 95%;
- **in band:** 50% up to the line. This is room a candidate could use. It splits into **rising**, when the best member
  still fills 5 points more in cycles 76–100 than in cycles 31–50, and **flat** otherwise;
- **low:** under 50%;
- **dead:** the best member died.

The pre-stated reading: **room is found** when at least a tenth of the sample is in band. Otherwise the result is
`no_room_12`: the worlds as ruled are filled after the start wherever a stack survives, and what the worlds should
contain goes to the user.

**Results:**
- **`no_room_12`.** 16 of the 256 worlds are in band: 6.25%, under the 10% line. 9 of them are rising and 7 flat.
- **The rest:** 231 worlds (90%) are saturated, 7 thin and 2 low.
- **Deaths:** none. No best member died, and no world lost every member.
- **No lever range reaches a quarter in band.** The richest ranges are the heaviest loads and the smallest capacities:
  ρ top quartile 19% in band, quantity multiplier top quartile 16%, consumer multiplier top quartile 14%, capacity scale
  bottom quartile 13%. The in-band worlds are mostly heavily loaded, thinly capacitated worlds (k_c × m_q large,
  capacity scale under about 0.65). They appear in both regimes (9 calm, 7 shocked) and across choice and pattern.
- **One member sets the bar almost everywhere:** `k5_rf5x_nocap` × `makeable_split` is the best member on 233 of the
  256 worlds.
- **`s6`, reported:**
  - Over the 237 worlds where it is read, after W it delivers a median 0.969 of the best member's units (tenth
    percentile 0.874, worst 0.703). It is at or above the best member on 33 worlds and under 0.95 on 78.
  - On the in-band worlds, where the members leave room, it beats the best member on 10 of the 15 read, by up to
    1.69×.
  - 19 worlds are flagged and not read, because some `s6` bids went past the accept slots (64 / 48 / 48). These are
    mostly the heaviest worlds (median load 19.7 against the sample's 5.8). No `s6` play failed.

What changes: by D10's pre-stated reading, the world space at 12 producers, as the atlas samples it, holds little room
after the start. **The question of what the gate's worlds should contain goes to the user, with the table.** The
richest region is high load on thin capacity, which is also where `s6`'s accept slots overflow.

## Results

| class | calm (128) | shocked (128) | all (256) | share |
|---|---:|---:|---:|---:|
| saturated (≥ 0.95) | 117 | 114 | 231 | 0.902 |
| thin (line to 0.95) | 1 | 6 | 7 | 0.027 |
| in band, rising | 4 | 5 | 9 | 0.035 |
| in band, flat | 5 | 2 | 7 | 0.027 |
| low (< 0.50) | 1 | 1 | 2 | 0.008 |
| dead | 0 | 0 | 0 | 0 |
| **in band** | 9 | 7 | **16** | **0.0625** (line 0.10) |

**The lever bins with the highest in-band share** (quartile bins of the sample; none reaches 0.25, so none is named):

| lever bin | worlds | in band | saturated |
|---|---:|---:|---:|
| ρ q4 [1.21, 23.3] | 64 | 0.188 | 0.72 |
| m_q q4 [4.76, 7.95] | 64 | 0.156 | 0.78 |
| k_c q4 [4.02, 7.99] | 64 | 0.141 | 0.80 |
| capacity scale q1 [0.251, 0.423] | 64 | 0.125 | 0.81 |
| capacity scale q2 [0.423, 0.713] | 64 | 0.094 | 0.84 |

Pattern parameters reach 0.11 to 0.22 on bins of 7 to 10 worlds. Every bin, with the deaths and `s6`'s median ratio, is
in `artifacts/reading.json` (`by_lever`).

**The 16 in-band worlds** (the best member's fill after W; blocks 31–50 / 51–75 / 76–100; `s6` over the best member):

| world | regime | class | fill | blocks | k_c | m_q | capacity | `s6` |
|---|---|---|---:|---|---:|---:|---:|---:|
| 0007 | calm | flat | 0.557 | 0.54 / 0.57 / 0.56 | 5.08 | 6.70 | 0.54 | 1.692 |
| 0038 | shocked | rising | 0.811 | 0.66 / 0.74 / 1.00 | 2.29 | 6.61 | 1.01 | 0.839 |
| 0113 | calm | flat | 0.844 | 0.90 / 1.00 / 0.73 | 0.66 | 2.97 | 0.36 | 0.885 |
| 0129 | shocked | rising | 0.867 | 0.73 / 0.87 / 0.97 | 4.30 | 6.03 | 0.28 | 1.032 |
| 0130 | shocked | flat | 0.651 | 0.63 / 0.65 / 0.66 | 5.74 | 7.03 | 0.41 | 1.453 |
| 0146 | calm | flat | 0.891 | 0.87 / 0.88 / 0.92 | 0.51 | 2.30 | 1.67 | 0.873 |
| 0173 | shocked | rising | 0.689 | 0.63 / 0.71 / 0.72 | 3.55 | 5.91 | 0.44 | 1.441 |
| 0176 | calm | flat | 0.881 | 0.85 / 0.90 / 0.88 | 3.50 | 6.28 | 0.43 | 1.072 |
| 0180 | calm | rising | 0.654 | 0.60 / 0.65 / 0.70 | 5.96 | 3.73 | 0.65 | 1.383 |
| 0188 | calm | rising | 0.717 | 0.56 / 0.73 / 0.83 | 4.37 | 6.75 | 0.26 | 1.394 |
| 0201 | shocked | flat | 0.875 | 1.00 / 0.84 / 0.84 | 0.56 | 1.36 | 0.69 | 0.795 |
| 0207 | calm | rising | 0.817 | 0.61 / 0.81 / 1.00 | 5.68 | 3.75 | 0.34 | 1.188 |
| 0210 | shocked | rising | 0.840 | 0.75 / 0.90 / 0.85 | 5.35 | 3.47 | 0.39 | 1.169 |
| 0217 | shocked | rising | 0.747 | 0.55 / 0.82 / 0.84 | 6.26 | 5.96 | 0.38 | flagged |
| 0228 | calm | flat | 0.848 | 0.85 / 0.86 / 0.84 | 5.54 | 6.87 | 0.43 | 1.176 |
| 0253 | calm | rising | 0.907 | 0.80 / 0.93 / 0.97 | 2.53 | 6.48 | 0.31 | 0.973 |

## Validity

- 256 worlds × 6 plays = 1,536 plays. No member play failed and no `s6` play failed.
- Every world holds its five member rows, with equal demand and shock digests across its plays.
- The dataset (1,536 episodes, 499 MB of Parquet) verifies against its manifest and holds exactly the rows' episodes.
- Every recorded row's units, after and before W, equal the event query (`fill_by_placement_v2.sql`,
  `gate_events.unit_problems`).
- **Recompute MATCH**, on the worker and on the research VM. It rebuilds the reading, verifies the dataset, re-runs the
  query against `blocks.json` and re-runs the unit check.
- One `s6` episode replayed exactly from its Parquet tables (`ws-gate-v4-probe-12-0007`, 8.4 s).

**Cautions.**
- One episode a world. A world's class rests on one play per member.
- "Shocked" here is the sampler's `shocks` column: shock rate, magnitude and duration vary around the gate's `shocks-i`.
- The five members are the roster's strongest hand-written stacks. A world saturated by them may still be hard for a
  weaker stack; the gate's room is measured against the hindsight baseline, as here.
- `s6`'s 19 flagged worlds (past the accept slots) are not read. They are the heaviest, where an edge might sit.

## Run

- **Pre-registration:** `openspec/changes/add-gate-v4/notes/6.2.md`, frozen at f83a3e2c (sha256 `9490b5b0…`). Run
  commit `f83a3e2c`.
- **Worker:** ccx33 181728273, launched in the foreground; the alive check passed (guard, watchdog).
- **Timing:** the eight corner worlds priced the sample at 4.766 vCPU-h at 256, 29.3 s a world, so no cut (stop 7.15
  under the guard of 15).
- **Time and cost:** play 15.2 min. Worker life **2.568 vCPU-h**, booked to G2.

## Events

- **Dataset:** `EXP-0186-gate-v4-probe` at `/srv/research/event-data/EXP-0186-gate-v4-probe/run/probe/events/dataset`
  (outside git). Manifest: `artifacts/manifest.json`. Block table: `artifacts/blocks.json` (from
  `fill_by_placement_v2.sql`).
- **Intermediates:** the three checks held before they were deleted (verify MATCH, recompute MATCH, one exact replay).
  `segments_json/`, `work/` and `staging/` were deleted (1.3 GB). The Parquet and the manifest are untouched, and verify
  MATCHes after.

## Conclusions

- **`no_room_12`.** After the start, the world space at 12 producers is filled by the best hand-written member on 90%
  of worlds. Only 6% leave room in band, under the pre-stated 10%, and no lever range reaches a quarter.
- **Where room is, it is high load on thin capacity.** There `s6` beats the best member on most of the worlds it is
  read on, and also overflows its accept slots on the heaviest ones.
- **Next (D10 step 3, pre-stated):** what the gate's worlds should contain goes to the user, with this table (task 6.3,
  the director).
