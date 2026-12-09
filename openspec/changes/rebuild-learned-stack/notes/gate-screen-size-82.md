# The gate revision's screen: rules and size (rebuild ruling 82, task 2; no build, nothing launched)

Arithmetic only, from recorded seconds; `82-scripts/size82.py` reproduces every number (`python3 size82.py`). The
roster question is with the user; nothing here is a plan to run.

## 1. World rules that differ from gate v3's freeze

Gate v3 (registry `worlds_v3.json` `9ffec605…`, EXP-0154 played, EXP-0157 re-derived) froze under
`fund_mechanism = spend_cutoff`, `partial_delivery = by_part`, TTL 2, horizon 100, `shocks-i`, every other setting
unset. The candidate `s6` is built and read under the world rules of new world sets. The world values that differ:

| setting (world file key) | v3 freeze | new world sets | source |
|---|---|---|---|
| `fund_mechanism` (`fundMechanism`) | `spend_cutoff` | `spend_receipts` | ADR-0076 (ruling 61) |
| `fund_use` (`fundUse`) | unset (none) | `asked` | ADR-0076 |
| `replenish_bound` (`replenishBound`) | unset = `max_replenish` (asks capped at `max_replenish`) | `headroom` (asks to K·B = 64 × `max_replenish`, the inventory headroom binds; edge counts written) | ADR-0074 (ruling 37) |
| `accept_slots` (`acceptSlots`) | unset = 64 / 48 / 48 | 1,024 / 128 / 96 | ADR-0075 (rulings 41, 44, 45) |

- `accept_slots` matters only to a stack under producer turns (the candidate); a hand-written member on the plain
  auction plays the same either way. ADR-0075 names the 42-producer cells; at 12 every recorded list fits today's
  slots (largest 60), so setting it on both sizes is neutral there and keeps one rule per set.
- Under `headroom` each hand-written planner's own program still bounds its asks (ADR-0074 point 4): the capped
  members stay capped, the `_nocap` references are the uncapped ones, the `random` producer keeps its legacy range.
- **Unchanged:** `partial_delivery = by_part`, TTL 2, horizon 100 at both sizes, `shocks-i`, the budget-first spread
  with the planners handed the whole fund (ADR-0068), held stock reported and not guarded (ADR-0071), the paired
  guards and their margins (ADR-0072), Z 0.95, G 0.98.
- **Not world rules, but the gate revision needs them** (harness and measure, named so nothing is missed):
  - the `portable` subject must build the candidate's env: producer turns (ADR-0062) with the learned accept head,
    the market view with the demand history (ADR-0067, ADR-0073, features v6), the `acc:exp` decode;
  - events recorded on every 12-producer episode at least (the events-first rule);
  - the run-down guard's measure the user changed on 2026-12-07 (absolute working capacity at the end against the
    hindsight-baseline member's, 0.95), still to be written as an add-gate-v3 ruling + ADR;
  - the roster: by the standing rule the uncapped references enter it (roster (i)); the stage-B planner is the
    user's question (roster (ii)).

## 2. Seconds and the model

- **Hand-written members:** EXP-0153's per-play seconds (ccx53, 32 jobs at once, `spend_cutoff` + `by_part`, first
  episode): every draft member on the 42-producer gate worlds (`membership_probe.jsonl`), 23 members on the
  12-producer gate and the guard worlds (`timing_classes.jsonl`, `guard_timings.jsonl`, `timing_guard_k5x.jsonl`);
  a member without a row of its own is priced at its producer's median in that cell (142 of 235 member × cell
  prices are its own, 93 its producer's median). **Calibration:** this model on EXP-0154's own plan (121 members on
  128 world-episodes at 12, W2's 39 on 128 at 42) gives 84.6 min on 32 workers against 82 measured (1.03), so no
  overrun factor is added (R12's × 1.2 is not needed).
- **The new rules' cost:** the same member on the same development world-episode under the new rules (EXP-0166,
  events recorded, ccx23) over EXP-0153's play: at 12, `k5_rf5x` × makeable_split / MWW on the four `ws_loaded`
  shocked worlds, 8 pairs, ratio 1.24-2.17, **median 1.33**; at 42, `dev-ws_loaded-42-shocked-00`, 3 pairs, **median
  1.15**. Machine and recording are inside these ratios. A `_nocap` member is priced as its capped twin (EXP-0166:
  0.85-1.0 of it); `mww_keyed` as MWW.
- **The stage-B planner** (the labeller; `invest:utilg` and `q:level` cost the same at 12, 20.0-21.1 s), one play
  per world-episode (deterministic), seconds per episode:

  | cell | 12 | 42, round B/C basis | 42, its own plays |
  |---|---|---|---|
  | `ws_loaded` calm | 21.1 | 234 | 273 (113, 433) |
  | `ws_loaded` shocked | 21.1 | 165 | 640 (596-695, on `dev-ws_loaded-42-shocked-00` itself) |
  | `ws_wide` calm | — | 1,109 | 1,310 (1,044, 1,576) |
  | `ws_wide` shocked | — | 1,142 | 2,821 (2,693, 2,948) |

  - 12: EXP-0166's plays (V-12 and the four development `ws_loaded` shocked worlds).
  - Round B/C basis (the ruling's): per-solve seconds of rounds B and C pooled, 16 dense cycles at their mean
    (`ws_wide` calm 35.8 s, shocked 44.5; `ws_loaded` 2.3 / 2.0) plus 84 cycles at the later mean (6.0 / 4.7; 2.2 /
    1.4), plus the play (the MWW reference's seconds). Those solves were on student-driven states.
  - Own plays: EXP-0166's nine 42-producer plays, every cycle solved (ccx23). They run **1.2-3.9 × the round B/C
    basis**, most on the shocked worlds (the planner's own states solve slower than the students'). For a stop I
    would take this basis: it is the thing the screen plays, measured.
  - **Unmeasured:** the planner on `sparse_wide` (the guard worlds) at either size; priced at `ws_loaded`'s seconds.
    One timing play per guard family would replace that before any size is frozen.
- **Billing** (gate v3's sizing rule): one ccx53, 32 workers, estimate = 32 × (CPU-s / 32 or the longest job, + 60 s),
  stop = 1.5 × estimate, billed adds 4 min of worker life (2.1 vCPU-h). Reserves (played on demand) are outside the
  totals.

## 3. Rosters and samples

- **H36** = gate v3's frozen roster (34 deterministic, 2 stochastic at R 5: 44 plays per world-episode).
- **U11** = the uncapped references: `k5_rf5x_nocap` × the nine orderers `k5_rf5x` holds in H36, × `mww_keyed`, and
  `k5_rf5x` × `mww_keyed` (R's members in the rebuild; three stochastic at R 5: 23 plays).
- **Roster (i)** = H36 + U11, 67 plays per world-episode. **Roster (ii)** = (i) + the stage-B planner, 68.
- Development: 128 world-episodes at 12 (64 gate `ws_loaded`, 64 guard `sparse_wide`) and 128 at 42 (22 gate
  `ws_loaded`, 42 gate `ws_wide`, 64 guard `sparse_wide`). Sealed: 216 at 12 (88 gate, 128 guard) and 256 at 42 (44
  `ws_loaded`, 84 `ws_wide`, 128 guard). R12 scopes the sealed screen to 12; the sealed 42 figures are for
  completeness.

## 4. Size (vCPU-h)

| roster | split | size | compute | estimate | **stop** | billed | wall on ccx53 |
|---|---|---|---:|---:|---:|---:|---:|
| (i) | development | 12 | 5.35 | 5.88 | 8.82 | 8.02 | 11 min |
| (i) | development | 42 | 41.31 | 41.84 | 62.76 | 43.97 | 78 min |
| (i) | development | both | 46.66 | 47.19 | **70.78** | 49.32 | 88 min |
| (i) | sealed | 12 | 8.27 | 8.80 | **13.20** | 10.93 | 17 min |
| (i) | sealed | 42 | 82.61 | 83.15 | 124.72 | 85.28 | 156 min |
| (ii), round B/C basis | development | 12 / 42 / both | 6.10 / 59.15 / 65.25 | 6.63 / 59.69 / 65.79 | 9.95 / 89.53 / **98.68** | 67.92 | 123 min |
| (ii), own plays | development | 12 / 42 / both | 6.10 / 80.80 / 86.90 | 6.63 / 81.33 / 87.43 | 9.95 / 122.0 / **131.15** | 89.57 | 164 min |
| (ii), B/C / own | sealed | 12 | 9.53 | 10.07 | **15.10** | 12.20 | 19 min |
| (ii), B/C / own | sealed | 42 | 118.31 / 161.60 | 118.84 / 162.14 | 178.26 / 243.20 | 120.97 / 164.27 | 223 / 304 min |

Every development stop is above 40, so by the standing rule it goes to the director. The longest single job is the
planner on a `ws_wide` shocked world (2,948 s measured), well inside every wall above.

**Where the cost sits** (development, roster (i)): at 42 the `ws_wide` worlds take 27.7 of 41.3 (30 of their 42
world-episodes are the three shocked worlds × 10 episodes); the five stochastic members at R 5 take 15.6 of 41.3. The
planner (own plays) adds 39.5 at 42, of which `ws_wide` shocked 23.5 and the guard worlds 8.9.

## 5. Per member and size (compute vCPU-h; roster (ii), own-plays basis for the planner)

| member | dev 12 | dev 42 | sealed 12 | sealed 42 |
|---|---:|---:|---:|---:|
| each deterministic planning member of H36 (`entity_planner`, `k4`, `k5_rf5`, `k5_rf5x` × an orderer; 30) | 0.07-0.09 | 0.56-0.77 (obs_price 0.28-0.37) | 0.11-0.14 | 1.12-1.54 (0.57-0.74) |
| `stock_aware` × even splits (2) | 0.07 | 0.53-0.54 | 0.11 | 1.05-1.07 |
| `obs_stock_aware` × even splits (2) | 0.03 | 0.16-0.18 | 0.05 | 0.32-0.37 |
| `k5_rf5x` × `random` (R 5) | 0.42 | 3.14 | 0.65 | 6.29 |
| `random` × MWW (R 5) | 0.38 | 3.02 | 0.59 | 6.04 |
| each deterministic `k5_rf5x_nocap` × orderer (8) | 0.08-0.09 | 0.37-0.77 | 0.12-0.14 | 0.74-1.54 |
| `k5_rf5x_nocap` × `random` (R 5) | 0.42 | 3.14 | 0.65 | 6.29 |
| `k5_rf5x_nocap` × `mww_keyed` (R 5) | 0.42 | 3.12 | 0.65 | 6.25 |
| `k5_rf5x` × `mww_keyed` (R 5) | 0.42 | 3.12 | 0.65 | 6.25 |
| **stage-B planner** (own plays; round B/C basis) | 0.75 (0.75) | **39.49** (17.85) | 1.27 (1.27) | **78.99** (35.69) |

The full per-member list is the script's output (`size82.py`, the "per member" block). **Corrected after 1248dccd:**
this table and the stochastic members' share (18.7) had been copied from a run still carrying R12's × 1.2, which section 2
drops; the totals in sections 4 and 6 were already without it.

## 6. Trims (development compute, 12 / 42)

| variant | roster (i) | roster (ii), own plays |
|---|---|---|
| as above | 5.35 / 41.31 | 6.10 / 80.80 |
| U11 → the rebuild's three (`nocap` × makeable_split, `nocap` × `mww_keyed`, `k5_rf5x` × `mww_keyed`) | 4.34 / 33.70 | |
| stochastic members at R 2 instead of R 5 (a gate-rule change) | 4.11 / 31.98 | |
| the planner on gate worlds only (not the `sparse_wide` guard worlds, where H36 already fills 0.998) | | 5.72 / 71.87 |
| all three | 3.36 / 26.25 | 3.74 / 56.81 |
| the procedure EXP-0154 ran (the 121-member draft at 12, W2 = 39 at 42) + U11, no planner | 20.52 / 50.37 | |

Fewer episodes per shocked world (v3 has 10) would cut every member at once; it changes the world set, so it is a
gate-design question for the director, not a trim.

## 7. What of EXP-0154 / EXP-0157 / EXP-0153 can be reused

- **Worlds and seeds: yes, as candidates.** Every entry (generator, parameters, world seed, episode seeds) can be
  carried into a revised registry with the rule fields changed (a new content hash). The seeds stay reserved for
  training (`gate_v3_registry`, `gate_v3_prescreen` in the third tier). **No sealed seed appears in any rebuild row**
  (checked over the rebuild's rows, EXP-0156 to EXP-0179). Five **development** gate worlds are in the rebuild's V and decided its
  students: `dev-ws_loaded-12-shocked-00` to `-03` and `dev-ws_loaded-42-shocked-00` (the three V-42 "panel"
  world-episodes); a development report should name them.
- **The pre-screen selection (EXP-0153): as the ordered list, not as the keep decision.** Its keep rule (both `k5_rf5x`
  members survive, best fill in [0.50, 0.93 / 0.88]) was played under `spend_cutoff`; under the new rules a kept world
  may now saturate or a member die. Either re-play the three selection members on the kept and reserve worlds under
  the new rules (about 1,000 plays, roughly 5 vCPU-h at these seconds), or carry the worlds as they are and let the
  screen's headroom check (median best fill < 0.95 per family) refuse them (exit 3).
- **Rows: no.** EXP-0154's 44,032 rows were played under `spend_cutoff`, capped asks and today's slots; a rule change
  changes every episode, the resume and `--mode rederive` refuse any pin difference, and ADR-0076 point 4 forbids
  comparing rows under two rules unnamed. They serve as the pricing basis here and as a prior for pruning (H36 = the
  members that ever set the hindsight baseline under the old rule).
- **EXP-0157: the decisions, not the numbers.** The paired guards, their margins 0.95, Z and G carry over; the X / Y
  values and the stand-in table are the old rule's and are derived again by the new screen.

## 8. Uncertainties

- The rule's cost ratio rests on 8 pairs at 12 and 3 at 42, all `k5_rf5x`; other producers are assumed to scale alike.
- The planner's seconds at 42 differ by up to 3.9 × between the two bases; on a ccx53 under 32 jobs they may be
  slower than on a ccx23 under 4. The planner on `sparse_wide` is unmeasured.
- The first episode stands for every episode of a world; reserves are not in the totals; the full-draft variant
  keeps EXP-0154's W2 (39), which the new rules would change.
- Event data: about 0.4 MB an episode at 12 (EXP-0166), so a development screen recording every 12-producer play of
  roster (i) holds about 3.4 GB; at 42 about 2 MB an episode if recorded.

## 9. Addendum (rebuild ruling 83): the plan under the user's roster

The user decided (ruling 83): the roster holds **decentralised hand-written stacks only**, the uncapped references
included, which is roster (i). The stage-B planner is not a roster member and never sets the hindsight baseline. Every
gate report lists it apart as a reference level, as the clairvoyant bound is. Roster (ii) and its figures in sections 4-6
are withdrawn.

### 9.1 The screen, roster (i): H36 + U11, 67 plays per world-episode

| split | size | world-episodes | compute | estimate | **stop** | billed | wall on ccx53 |
|---|---|---:|---:|---:|---:|---:|---:|
| development | 12 | 128 | 5.35 | 5.88 | 8.82 | 8.02 | 11 min |
| development | 42 | 128 | 41.31 | 41.84 | 62.76 | 43.97 | 78 min |
| **development** | **both (one run)** | 256 | 46.66 | **47.19** | **70.78** | 49.32 | 88 min |
| **sealed** | **12** (R12's scope) | 216 | 8.27 | **8.80** | **13.20** | 10.93 | 17 min |
| sealed | 42 | 256 | 82.61 | 83.15 | 124.72 | 85.28 | 156 min |

The per-member costs are section 5's rows without the planner; the trims are section 6's roster (i) column.

### 9.2 The stage-B planner as a reference, apart

- **What it plays:** one play per world-episode (it is deterministic) on **the report's development worlds only**, at
  12 and at 42. That is the report's played set (`played_worlds` = gate + guard), not the screen's candidates. Until
  the new screen freezes the revised set, the stand-in is v3's frozen development gate + guard worlds: 128
  world-episodes at 12 and 128 at 42. The planner is priced on `ws_loaded`'s seconds on the `sparse_wide` guard
  worlds, where it is unmeasured.
- **Its rows** carry the gate row format and the events (the events-first rule). They are compared with the
  candidate's and the hindsight baseline's per world-episode as a reported level only, never entering the verdict.

| basis | size | compute | worker | estimate | **stop** | billed | wall | longest play |
|---|---|---:|---|---:|---:|---:|---:|---:|
| own plays (EXP-0166) | 12 | 0.75 | ccx33 (8) | 0.88 | 1.33 | 1.42 | 7 min | 25 s |
| own plays | 42 | 39.49 | ccx53 (32) | 40.03 | **60.04** | 42.16 | 75 min | 2,948 s |
| own plays | 42 | 39.49 | ccx33 (8) | 39.63 | 59.44 | 40.16 | 5.0 h | 2,948 s |
| **own plays** | **12 + 42 (one run)** | 40.24 | ccx53 (32) | **40.78** | **61.17** | 42.91 | 76 min | 2,948 s |
| round B/C | 12 | 0.75 | ccx33 (8) | 0.88 | 1.33 | 1.42 | 7 min | 25 s |
| round B/C | 42 | 17.85 | ccx53 (32) | 18.38 | 27.57 | 20.51 | 34 min | 1,142 s |
| **round B/C** | **12 + 42 (one run)** | 18.60 | ccx53 (32) | **19.13** | **28.69** | 21.26 | 36 min | 1,142 s |

- At 42, `ws_wide` shocked takes 23.5 of the 39.5 own-plays compute (30 world-episodes at about 47 min each), and the
  `sparse_wide` guard worlds take 8.9 (unmeasured; one timing play per guard size settles it before a stop is set).
- **The basis for the stop:** the planner's own plays, the same thing measured (stop 61.2 for both sizes on a ccx53).
  The round B/C basis prices solves on students' states and runs 1.2-3.9 x lower; a stop set on it (28.7) would be
  likely to stop the run.

### 9.3 Where it runs: on its own worker after the report

Recommendation: **its own worker, after the report** (or beside it once the revised set is frozen; it needs no
report row).
- Its rows never enter the verdict. A failure, a stop or a slow solve must not invalidate or hold up the report.
- Its seconds are the least certain part of the plan (the two bases differ by up to 3.9 x, plus the unmeasured guard
  worlds). On its own they get their own stop; inside the report they would be about ten times the candidate's own plays
  at 42 (`s6` takes 66-157 s a play, EXP-0179: about 3 vCPU-h over the 128 world-episodes; the report itself is not
  yet sized) and would set its stop.
- It needs the new-rules env and the planner's own player (EXP-0166's job path), not the gate harness's subjects. The
  report's driver would otherwise grow a non-roster subject kind.
- At 12 alone (0.75 compute, stop 1.33) it would fit inside the report cheaply; one rule for both sizes keeps it
  simple, so it stays apart there too.

### 9.4 Reuse of EXP-0153 / EXP-0154 / EXP-0157 under the roster (i) plan

Section 7 stands; in brief:
- **Worlds and seeds:** carried as candidates into a revised registry with the four rule fields (new hash). The seeds
  stay reserved for training; no sealed seed is in any rebuild row; five development gate worlds are in the rebuild's
  V and are named in the report.
- **EXP-0153's selection:** the ordered list only. Its keep decisions were under `spend_cutoff`; either re-play the
  three selection members under the new rules (about 1,000 plays, about 5 vCPU-h) or let the screen's headroom check
  refuse.
- **EXP-0154's rows:** not reusable (another rule; the resume and `--mode rederive` refuse). They serve as the pricing
  basis and the pruning prior: roster (i) starts from H36, not the 121-member draft.
- **EXP-0157:** the decisions carry over (paired guards, margins 0.95, Z 0.95, G 0.98); X / Y and the stand-in table
  are derived again by the new screen.
