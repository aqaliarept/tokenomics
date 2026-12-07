# EXP-0162: stage B, the teacher decides its own investments (rebuild rulings 41, 42, 46–50): attempt 1 `ahead` on T-hard, not promoted (deaths on the rest of T); **attempt 2 (restoration floor, ruling 50) `ahead` on all four clauses**

**Plain English.** Until now the forecast teacher planned production and input buying, while a hand-written rule (the
gates of the reference planner `k5_rf5x`) decided its restorations, upgrades and inventory expansions. Stage B lets the
teacher's own 5-cycle plan decide those investments too. A unit of capacity is worth something to the plan through the
orders it serves inside the window and through a terminal value: the producer's recent utilisation times the capacity's
value over its life, capped at what the forecast's last cycle needs from it (`invest:util`; `invest:path` takes
utilisation as 1; `invest:debt` drops ruling 48's sustainable-max limit on upgrades). The question: does a teacher that
plans its investments deliver more consumer units than the present teacher?

**On the hard worlds, yes:** on the 16 T-hard world-episodes `invest:util` delivers 489 units more than the present
teacher on average (+4.8% as the ratio of mean units; +5.1% as the mean of per-world ratios), ahead on all 16, with more working capacity at the end and no death. That is the pinned
reading's `ahead`. **But on the rest of T it kills the economy:** it dies on all 24 `sparse_wide` world-episodes and on
3 of 43 other `ws_loaded` ones, worlds the present teacher survives. The cause (DIAGNOSTICS 62): nothing in the plan
values survival. On a light world a producer's recent utilisation is near 0, so its capacity is worth 0 to the plan; it
is never restored, runs down to 0, and the raw products it makes (which are also every producer's investment product)
become unmakeable. The pinned reading checked deaths on T-hard only, a gap in its pre-registration. **Stage B is not
promoted.** The director's fix (ruling 50): the plan's restoration decision is OR-ed with the present teacher's
restoration gate, so the teacher never restores less than today's; attempt 2 reads it with deaths counted on every T
world-episode.

A second result corrects ruling 48: the ceiling `C_all` with max capacity bounded by what restorations can sustain keeps
its units to the last digit, so the 5–16% investment room it showed is reachable sustainably; `invest:util` is within
1.8–3.2% of it.

- **Run:** ccx23 179463758 at 057c9e56 (the first launch, 179461846 at 9e1029c1, never got past readiness:
  DIAGNOSTICS 60, 0.679 vCPU-h), 21:40–21:58Z, worker life **1.163** vCPU-h (stage 3, billed 19.858); AMD EPYC-Milan,
  4 vCPU; guard 3. Invest 21:43–21:51 (rc 0, stop 1,863 s), recompute MATCH (grid and invest), bounded `C_all`
  21:51–21:56 (6 of 7 worlds, `shocked-258` hit its 300 s stop; `job.exit` 11 `c_all_sust`). Rows:
  `artifacts/teacher/invest/` (`invest.json`, `rows.jsonl`, `spec.json`), `artifacts/c_all_sust/`.

## Attempt 2 (rebuild ruling 50): the restoration floor — `ahead`

**Plain English.** Attempt 1's teacher let producers on light worlds run down to death because its plan valued their
capacity at nothing (DIAGNOSTICS 62). Ruling 50 gives it a floor: each producer's restoration is the plan's decision OR
the present teacher's restoration gate in the same state, so it never restores less than today's teacher; upgrades and
inventory expansions stay the plan's. The new reading, pinned before the run, needs four things: (a) more units than
the present teacher on T-hard beyond 3 SE, (b) no less working capacity at the end there, (c) no death on any T
world-episode the present teacher survives, (d) on each family of the rest of T, not behind by more than 3 SE.
**All four hold.** On T-hard the floored teacher (`invest:utilg`) delivers 417 units more than the present teacher on
average (+4.1% as the ratio of mean units, +4.8% as the mean of per-world ratios), ahead on all 16, ending with 1.66 ×
its working capacity; nobody dies on any of the 83 world-episodes; on the rest of T it is level (`sparse_wide` −0.5
units, `ws_loaded` +25). Under ruling 51 the stage-B teacher now gets its own read on V (ruling 41) and, if that holds,
labels DAgger.

- **Run:** ccx23 179470864 at c0f9a144 (`invest2` mode, its reading `invest2_read` pinned in the code), 22:48–23:01Z,
  worker life **0.864** vCPU-h (stage 3, billed 22.450); AMD EPYC-Milan, 4 vCPU; guard 3. Invest2 rc 0 in 550 s (stop
  1,823 s: DIAGNOSTICS 61's rule, every class priced at its largest attempt-1 timing × 1.5, 4,861 CPU-s; the light worlds
  priced at the `ws_loaded` maximum, an upper bound since they were timed only while dying early); recompute MATCH (grid
  and invest2). Rows: `artifacts/attempt-2/teacher/invest2/` (`invest2.json`, `rows.jsonl`, `spec.json`); 182 jobs.
- **Validity:** neutral (every present-teacher replay equals its grid row on all 83), `invalid: []` (no floored row
  completed an upgrade past the sustainable max).

| clause | value | line | holds |
|---|---|---|---|
| (a) T-hard d = `utilg` − present | **+416.9** (SE 108.0), 16 / 16 ahead | > 323.9 (3 SE) | yes |
| (b) T-hard working capacity at the end, utilg / present | plain mean 1.66 (capped 1.00) | ≥ 1 | yes |
| (c) deaths where the present teacher survives | **0** of 83 | 0 | yes |
| (d) rest `sparse_wide` (24) | −0.54 (SE 0.37) | ≥ −1.10 | yes |
| (d) rest `ws_loaded` (43) | +25.3 (SE 9.0) | ≥ −27.1 | yes |

- `invest:pathg` (reported, T-hard): +471.1 (SE 126.9).
- Units on the rest of T, utilg / present: `sparse_wide` −0.1% (ratio of means; worst world 0.986), `ws_loaded` +0.8%
  (worst 0.972). Working capacity at the end there: 1.58 × and 1.56 × the present teacher's (capped 1.00 / 0.995).

**Reported per part and family** (sums over world-episodes; restoration toggles by source, applied investments against
the present teacher's, investment orders the plan wanted at a fraction in (0, 0.5] and so never placed):

| part | restoration toggles: plan alone / gate alone / both | applied, utilg / present: restoration, upgrade, inventory expansion | wanted, not placed: restoration, upgrade, expansion |
|---|---|---|---|
| T-hard `ws_loaded` (16) | 13,794 / 219 / 2,859 | 16,267 / 10,852; 3,559 / 2,807; 1,064 / 12,682 | 1,817; 1,729; 265 |
| rest `sparse_wide` (24) | 475 / **3,804** / 93 | 4,359 / 3,488; 582 / 45; 84 / 19,108 | 3,190; 177; 4 |
| rest `ws_loaded` (43) | 23,746 / 2,154 / 2,453 | 27,959 / 14,438; 3,612 / 2,603; 1,067 / 34,107 | 15,426; 5,448; 464 |

- On the light worlds the gate supplies almost every restoration (3,804 of 4,372 toggles): the floor is what keeps them
  alive, as DIAGNOSTICS 62 predicted. On the loaded worlds the plan restores more than the present teacher (16,267 and
  27,959 against 10,852 and 14,438).
- The plan expands inventory far less than the present teacher (84–1,067 against 12,682–34,107) and still matches or
  beats its units: stock is free (ADR-0071), so the present teacher's expansions buy little here.
- Wanted-but-not-placed fractions are large for restoration (the gate places many of those anyway) and for upgrades on
  the loaded worlds (1,729 on T-hard, 5,448 on the rest). Clause (d) holds and the T-hard edge is kept, so carried
  rounding (DIAGNOSTICS 62, the director's note) is not proposed.

## Attempt 1

## The pinned reading (`rb_teacher_grid.invest_read`)

T-hard, 16 world-episodes, d = arm − the present teacher (`forecast|mean|5|0.5`, replayed: equal to its grid rows,
`neutral`).

| arm | d mean | SE | ahead / 16 | worst | relative: ratio of means; mean of per-world ratios | deaths | upgrades past the sustainable max |
|---|---|---|---|---|---|---|---|
| **`invest:util`** (deciding) | **+489.2** | 121.7 (3 SE floor 365.1) | **16** | +118 | +4.8%; +5.1% | 0 | 0 |
| `invest:path` (reported) | +379.1 | 134.0 | 15 | −621 | +3.7%; +4.8% | 0 | 0 |
| `invest:debt` (reported, ruling 48) | −301.6 | 322.5 | 11 | −4,422 | −3.0%; −0.7% | 0 | 6,653 |

- Working capacity at the end, `util` / the present teacher: plain mean of ratios 1.71 (min 1.26), capped at 1: 1.00;
  20 cycles past the end under restoration alone: 1.32 (min 1.01).
- Reading **`ahead`**, `leads_to` "promoted: its own read on V". **Overruled: not promoted** (below).
- The invest arms use far less inventory expansion than the present teacher (9–156 against ~790 per world-episode).
- `check_blocked` (ruling 48's action check on upgrades): 0 for every arm (the plan's row left none to refuse).

## The rest of T: `invest:util` against the present teacher (reported; not in the pinned reading)

| family | world-episodes | dead | units, util / present |
|---|---|---|---|
| `sparse_wide` 12 | 24 | **24** | 0.11–0.23, median 0.15 |
| `ws_loaded` 12 (outside T-hard) | 43 | **3** (`calm-032` 0.33, `shocked-263` 0.15, `shocked-266` 0.11) | the other 40: 1.00–1.04 |

The present teacher dies on none of them. The dead plays placed 0–17 restoration toggles each (median 2).

## Why it dies (DIAGNOSTICS 62; local traces, `invest:util`, logged per plan cycle)

- **`sparse_wide-12-calm-000`:** the first producer to 0 is `p0_3` at t = 15 (it started at 14). It declares raw
  products 0 and 3; each is in one consumer product (20, 23) and each is every tier's investment product (product 3 is the
  restoration, upgrade and expansion of `p0_3` itself, `p1_3` and `p2_3`). In its last 8 plan cycles its §3b need was
  1.3–1.6 capacity units and its utilisation 0, so its terminal value per unit was 0; it was never restored. Then `p1_3`
  (whose restoration needs product 3) at t = 16, `p2_2` at 17, and product 13 (an intermediate of consumer product 23,
  declarers `p1_2`, `p1_3`) became unmakeable at t = 18. The present teacher keeps `p0_3` at 8 at t = 20.
- **`ws_loaded` `shocked-266`, `shocked-263`:** the first producers to 0 start the episode at capacity 1–4 with
  utilisation 0 at most cycles; at the death the raw products 0–3 are unmakeable, their four declarers at 0, never
  restored. Same cause.
- **`ws_loaded-12-calm-032`:** the raw producers run to 0 while the plan values a restoration (`p0_1`: capacity 21 at
  t = 28, §3b need 30.6; `p1_0` 148 → 0, need ~41), yet none is placed. The forced-column check (that cycle's program
  free, with the restoration forced to 1 and to 0; scratch code) gives the same objective to the digit in all three
  (−319.7185). The free solve makes 0.377 of the restoration (× 81 restores = 30.6, exactly the need); a whole one is
  worth no more (the terminal value is capped at the need), and without it a fraction of an upgrade takes its place. The
  plan places an investment only when it is planned above one half, so a restoration whose needed fraction is below 0.5
  is never placed. A model fact (one-unit orders continuous in the program, the terminal value saturating at the need,
  restoration and upgrade interchangeable), not a column bug; it also applies to the plan's upgrades and expansions.
- The §3b need counts consumer demand only: a raw product's use as every tier's investment product gives it no need.

## The ceiling bounded by the sustainable max (corrects ruling 48)

`C_all` (`notes/stage-b-scripts/c_all_sust.py --sust`) with each producer's max capacity bounded by max(its reset max,
100 · restores / d), the terminal capacity row kept. Units equal the unbounded `C_all`'s to the last digit on all six
solved worlds; max capacity at the end is 0.70–3.51 × R's member's instead of 4.7–9.9 ×. The unbounded solve's debt was
solver indifference: the 5.1–16.0% investment room over R is reachable without upgrade debt.

| world | R's member (capped) | bounded `C_all` | share of ordered | max at end / R's | upgrades, `C_all` / R | `invest:util` | util / `C_all` |
|---|---|---|---|---|---|---|---|
| calm-010 | 15,841 | 27,253.5 | 0.992 | 3.51 | 393 / 93 | 26,762 | 0.982 |
| calm-021 | 5,415 | 6,706.9 | 0.976 | 1.21 | 280 / 224 | 6,492 | 0.968 |
| calm-040 | 12,151 | 17,634.9 | 0.989 | 1.98 | 327 / 155 | 17,330 | 0.983 |
| calm-044 | 7,335 | 8,589.6 | 0.981 | 0.70 | 115 / 173 | 8,397 | 0.978 |
| calm-069 | 6,659 | 7,577.3 | 0.989 | 1.24 | 283 / 216 | 7,441 | 0.982 |
| shocked-307 | 5,580 | 6,355.2 | 0.991 | 1.67 | 338 / 199 | 6,216 | 0.978 |

`shocked-258`'s solve hit the 300 s stop and stays unsolved; six worlds agree.

## `invest:debt` does not pay in closed loop

Against `util` on T-hard: fewer units (−790 on average; −302 against the present teacher, worst −4,422), max capacity at
the end 2.7 × `util`'s, 6,653 upgrades past the sustainable max, and working capacity projected 20 cycles past the end at
0.67 of the present teacher's (0.07 at worst). Upgrade debt buys nothing inside the episode and leaves an economy that
cannot hold its capacity after it. Dropped from attempt 2 (ruling 50).

## Conclusions

- **Not promoted.** `ahead` on T-hard stands as computed, but promotion requires no death on any T world-episode the
  present teacher survives; 27 such deaths. The pinned `invest_read` counted deaths on T-hard only: a pre-registration
  gap, closed in attempt 2's reading (DIAGNOSTICS 62's last branch).
- **Cause:** the plan has no survival requirement. Light-world and low-capacity producers get a terminal value of 0, are
  never restored, and the raw tier (every producer's investment product) dies. On `calm-032` the plan needs only a
  fraction of a restoration (below one half) to reach the capped terminal value, and fractions below 0.5 are never
  placed: a model fact that also bears on the upgrades and expansions the plan keeps.
- **Next (rebuild ruling 50, done in attempt 2 above):** restoration = the plan's OR the present teacher's gate in the same state; upgrades and
  expansions the plan's; the sustainable-max row kept; no survival row, no utilisation floor. EXP-0162 attempt 2: the
  present teacher (replay), `invest:util` on all of T, `invest:path` on T-hard; `ahead` needs (a) T-hard d > 3 SE,
  (b) working capacity at the end not lower, (c) no death on any T world-episode the present teacher survives, (d) on the
  rest of T per family, util − present not below −3 SE; reported per family: restorations by the plan alone, by the gate
  alone and by both, upgrades and expansions against the present teacher's.
- **Ruling 48 corrected:** the investment room under today's one-unit rule is reachable sustainably, and `invest:util`
  already reaches 96.8–98.3% of it on the six bounded worlds.
