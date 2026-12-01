# EXP-0148: the gate v3 pilot under budget-first and partial delivery (add-gate-v3 6.1)

> **Not an acceptance read; prunes and calibrates nothing.** A dry-run screen of the pilot roster on the drafted v3
> worlds. Its rows decide what the v3 screen (task 7.1) and the full-order guard (design R8) should look like; they
> enter no frozen file.

## Question

Gate v3 replaces the v2 worlds' rules with the rules of new world sets: the budget-first fund (`spend_cutoff`,
ADR-0068) and partial delivery by part (`by_part`, ADR-0069), at TTL 2. It also adds region worlds drawn from the
headroom atlas: `ws_loaded` at 12 producers, `ws_wide` at 42. Before the full screen we asked four things:

1. **Headroom:** does the best roster member still leave room on each family?
2. **Attainability:** can a candidate reach the gate's margins, which ask for 5% (calm) or 10% (shocked) more units
   than the hindsight baseline?
3. **Routing:** do routers differ on the region worlds?
4. **Full orders:** how often does each member deliver a consumer order in full? The director needs this to set the
   margin Z of the new full-order guard (R8).

We used the pilot roster:
- `entity_planner` with the 11 v3 routers;
- `k5_rf5`, the hand-written stack's producer, with MWW (`makeable_weighted_whole`) and with `makeable_split`.

Every member played every development gate world (36 worlds; 5,568 runs) at horizon 100. No new policy was written or
tuned.

## Result (plain English)

**1. The rules saturate the v2 worlds.** On the 24 `sparse_wide` worlds (the v2 registry's worlds), the best member
fills almost every ordered unit:

| family | size | best member's median fill | headroom check (below 0.95) |
|---|---|---:|---|
| `sparse_wide` (v2 worlds) | 12 | 0.998 | **fails** |
| `sparse_wide` (v2 worlds) | 42 | 0.996 | **fails** |
| `ws_loaded` (region) | 12 | 0.941 | passes |
| `ws_wide` (region) | 42 | 0.831 | passes |

`entity_planner` alone also saturates them: 0.988 at 12 and 0.984 at 42. So the cause is the rules, not the added
`k5_rf5` members.

The dry-run screen therefore exits 3 (a headroom failure). Its tables are written all the same, and they are the
result. The two-wave screen of task 7.1 would exclude `sparse_wide` at both sizes for the same reason.

**2. Margins are attainable only on the region worlds.** The perfect-fill ratio is all ordered units over the
hindsight baseline's units. It measures what a candidate that filled every order would gain over the hindsight
baseline. Against the margins (1.05 calm, 1.10 shocked), with the whole pilot roster:

| family | 12 calm | 12 shocked | 42 calm | 42 shocked |
|---|---:|---:|---:|---:|
| `sparse_wide` | 1.002 ✗ | 1.004 ✗ | 1.003 ✗ | 1.005 ✗ |
| `ws_loaded` | 1.061 ✓ | 1.064 ✗ | | |
| `ws_wide` | | | 1.235 ✓ | 1.161 ✓ |

On the v2 worlds a perfect candidate would gain at most 0.5% over the hindsight baseline, so no candidate can pass
the units margins there. Pooled per size and regime, the gate's own aggregation, the margin is attainable only at 42
calm (1.080). The 12-producer cells (1.022, 1.024) and 42 shocked (1.057) are not.

**What this means for the region weight.** All the headroom and every attainable margin now sit on the region worlds.
- At 12 producers, `ws_loaded` is the only family with room, and only in calm worlds.
- Unless the v2 worlds are excluded or reweighted, they hold the size × regime means of the units clause below any
  attainable margin.

This is design Open Question 1–3 material for the director: the region weight, and whether the v2 worlds stay as
gate worlds under the new rules.

**3. Routing matters only on `ws_wide`.** The routing reading (design D3 step 4) asks whether MWW or `makeable_split`
beats the best blind router by at least 5%, above the world's noise floor, on at least a third of a family's worlds.
- `ws_wide`: `routing_matters` (meaning routers differ), calm and shocked, on 2 of 4 and 1 of 2 worlds. With
  `entity_planner` the routers span 5,064 to 9,447 units per episode on calm `ws_wide`.
- `ws_loaded` and the v2 worlds: `routing_flat` (no router clearly ahead). `ws_loaded`'s `entity_planner` routers
  span 2,206 to 2,891 calm units, a spread inside the noise floor.

**4. `k5_rf5` sets the hindsight baseline almost everywhere.** It lifts the bar far above `entity_planner` on the
region worlds:
- calm `ws_loaded`: 3,608 units against the best `entity_planner` router's 2,891;
- calm `ws_wide`: 23,267 against 9,447.

`k5_rf5` with `makeable_split` set the per-episode hindsight baseline on 24 of 36 world-episodes at 12 calm, 55 of 60
at 12 shocked, 27 of 36 at 42 calm and 57 of 60 at 42 shocked.

### Full orders (for R8's margin Z)

The full-order share of a run is its consumer orders delivered in full over its consumer orders placed (cohort of
played cycles). The share per world is the mean over its episodes. The share per cell is the mean over its worlds.

**By family, size and regime**, units per episode and full-order share for three member groups:

| cell | `k5_rf5` + `makeable_split` | `k5_rf5` + MWW | `entity_planner`, best router by units |
|---|---|---|---|
| `sparse_wide` 12 calm | 579 / 0.997 | 575 / 0.993 | `even_split_rotating` 569 / 0.980 |
| `sparse_wide` 12 shocked | 560 / 0.995 | 555 / 0.990 | `even_split_rotating` 541 / 0.955 |
| `sparse_wide` 42 calm | 1,938 / 0.996 | 1,925 / 0.992 | `even_split_rotating` 1,921 / 0.986 |
| `sparse_wide` 42 shocked | 1,908 / 0.994 | 1,893 / 0.990 | `even_split_rotating` 1,860 / 0.966 |
| `ws_loaded` 12 calm | 3,608 / 0.930 | 3,564 / 0.936 | `blend_0.5` 2,891 / 0.707 |
| `ws_loaded` 12 shocked | 4,237 / 0.913 | 4,194 / 0.928 | `makeable_split` 3,298 / 0.716 |
| `ws_wide` 42 calm | 23,267 / 0.733 | 20,428 / 0.781 | MWW 9,447 / 0.588 |
| `ws_wide` 42 shocked | 15,084 / 0.852 | 14,002 / 0.835 | MWW 10,387 / 0.726 |

Every member's row is in `analysis.json` (`share_tables`, by family and by size × regime).

On the region worlds the `entity_planner` routers that split deliver far fewer orders in full than those that route
whole. On calm `ws_wide`, `even_split_rotating` delivers 0.020 of its orders in full and `even_split` 0.139, against
0.588 for MWW.

**Table 1: the noise of the share.** For each replicated member (`random`, `random_whole`, `entity_planner` + MWW,
`k5_rf5` + MWW):
- take each replicate's world-mean share;
- form the ratio for every ordered pair of replicates (20 per member per cell);
- report the minimum, 5th percentile and median.

| size × regime | pooled min | pooled 5th pct | pooled median | lowest member (its min) |
|---|---:|---:|---:|---|
| 12 calm | 0.9934 | 0.9954 | 1.0000 | `random` 0.9934 |
| 12 shocked | 0.9904 | 0.9948 | 1.0000 | `random` 0.9904 |
| 42 calm | 0.9946 | 0.9964 | 1.0000 | `random_whole` 0.9946 |
| 42 shocked | 0.9965 | 0.9976 | 1.0000 | MWW (EP) 0.9965 |

Two replicates of the same policy differ by at most 1% in their cell's full-order share. A margin Z of 0.95 sits far
outside this noise.

**Table 2: the clause on the roster itself.** This applies R8's definition per size × regime, all families of the
size pooled:
- the hindsight baseline's share on a world-episode is the share of the member whose replicate-mean units set that
  episode's baseline;
- a world's baseline share is the mean over its episodes;
- a member's world ratio is its world share over the baseline world share;
- the cell value is the equal-weight mean of world ratios, as the units clause aggregates `world_ratio` into its
  `regime_ratio`. The lowest world ratio is shown beside it.

Shown are the five members with the most units in the cell, at Z = 0.95.

| size × regime | baseline share | member (mean units) | ratio | lowest world | fails at 0.95 |
|---|---:|---|---:|---:|---|
| 12 calm | 0.978 | `k5_rf5` + `makeable_split` (1,588) | 0.997 | 0.967 | |
| | | `k5_rf5` + MWW (1,571) | 0.996 | 0.984 | |
| | | EP `blend_0.5` (1,341) | 0.903 | 0.435 | **fails** |
| | | EP `makeable_split` (1,300) | 0.925 | 0.518 | **fails** |
| | | EP `proportional` (1,297) | 0.879 | 0.449 | **fails** |
| 12 shocked | 0.973 | `k5_rf5` + `makeable_split` (1,786) | 0.994 | 0.965 | |
| | | `k5_rf5` + MWW (1,768) | 0.996 | 0.987 | |
| | | EP `even_split_rotating` (1,458) | 0.852 | 0.386 | **fails** |
| | | EP `makeable_split` (1,453) | 0.893 | 0.588 | **fails** |
| | | EP `blend_0.5` (1,450) | 0.836 | 0.417 | **fails** |
| 42 calm | 0.917 | `k5_rf5` + `makeable_split` (9,048) | 0.990 | 0.883 | |
| | | `k5_rf5` + MWW (8,093) | 1.009 | 0.995 | |
| | | EP MWW (4,381) | 0.892 | 0.495 | **fails** |
| | | EP `makeable_split` (4,203) | 0.856 | 0.199 | **fails** |
| | | EP `round_robin` (4,166) | 0.866 | 0.433 | **fails** |
| 42 shocked | 0.947 | `k5_rf5` + `makeable_split` (6,300) | 1.000 | 0.999 | |
| | | `k5_rf5` + MWW (5,929) | 0.990 | 0.970 | |
| | | EP MWW (4,630) | 0.905 | 0.683 | **fails** |
| | | EP `makeable_split` (4,425) | 0.885 | 0.454 | **fails** |
| | | EP `round_robin` (4,292) | 0.875 | 0.587 | **fails** |

- Both `k5_rf5` stacks pass at Z = 0.95 in every cell.
- Every `entity_planner` member in the top five fails in every cell. Their cell means are 0.84–0.93, and their worst
  worlds (the region worlds) are 0.20–0.68.
- A per-world floor, if R8 adds one, would bind before Z: `k5_rf5` + `makeable_split` falls to 0.883 on one calm
  42-producer world while its cell mean is 0.990.

**Table 3: `k5_rf5` + `makeable_split` against `k5_rf5` + MWW** (units per episode / full-order share; all families of
the size pooled):

| size × regime | MWW | `makeable_split` | split − MWW, units |
|---|---|---|---:|
| 12 calm | 1,571 / 0.974 | 1,588 / 0.975 | +17 (+1.1%) |
| 12 shocked | 1,768 / 0.969 | 1,786 / 0.968 | +18 (+1.0%) |
| 42 calm | 8,093 / 0.922 | 9,048 / 0.909 | +955 (+11.8%) |
| 42 shocked | 5,929 / 0.938 | 6,300 / 0.946 | +371 (+6.3%) |

- Under `by_part` `makeable_split` plays, and it delivers more units than MWW with the same producer. The gain is
  slight at 12 producers and large at 42. Most of it comes from `ws_wide`: 23,267 against 20,428 calm (+14%), 15,084
  against 14,002 shocked.
- Its full-order share stays within about one point of MWW's, except on calm `ws_wide`: 0.733 against 0.781.
- EXP-0147 (D6 `whole_stays`) compared `even_split` and `proportional` with MWWk on EXP-0139's worlds. Neither beat
  it. The hand-written stack stays `k5_rf5` + MWWk.
- `makeable_split` was not in EXP-0147. Here it is the per-episode hindsight-baseline member on most world-episodes.
  This is a roster fact for the screen, not a change of the hand-written stack.

### The v2-world rows differ from EXP-0047 because of the rules

The supervisor's 6.1 brief predicted it: the criterion "`entity_planner` rows on v2 worlds reproduce EXP-0047 /
EXP-0048" cannot hold under R1 / R6.
- **Comparison.** 2,176 of the pilot's v2-world rows have a recorded twin in EXP-0047 or EXP-0048 (same world,
  episode, member, replicate). All 2,176 differ.
- **Size of the difference.** The median difference is +57 units per episode, which is more under the new rules.
  Per cell:
  - 12 calm: +15 (+2.9%);
  - 12 shocked: +28.5 (+5.9%);
  - 42 calm: +95 (+5.5%);
  - 42 shocked: +87 (+5.4%).
- **The rules alone explain it.** The no-rules replay played 52 of the same jobs again with the v2 registry's
  entries, under no world rule, through the gate's own job runner. It covered five `entity_planner` members
  (`proportional`, `even_split`, `random` at R = 5, `round_robin`, `random_whole` at R = 5) on the first gate world of
  each `sparse_wide` size × regime cell, first episode. All 52 rows equal EXP-0047 / EXP-0048 on every EXP-0047
  column. The code and seeds are unchanged.

### Deaths

14 of 5,568 runs died:
- `entity_planner` + `even_split` 6, `even_split_rotating` 3 and `obs_price` 3, all on calm `ws_wide`;
- `entity_planner` + `obs_price` once on each shocked `sparse_wide` size.

No `k5_rf5` run died.

## Cautions

- **Monitored only.** Under `by_part`, `inversion_rate` counts a partly delivered order as rejected. The
  denominators of `consumer_rejection_rate` include parts. Both are monitored only and never enter a verdict.
- **Not reproducible against v2.** The v2-world rows differ from EXP-0047 / EXP-0048 because of the rules (above);
  they are not a reproduction failure.
- **Pooled tables.** Tables 1–3 pool all families of a size, as the gate's size × regime clauses do. Per-family values
  are in `analysis.json`. The cell values weight `sparse_wide` (8 or 4 worlds) above the region family (4 or 2).
- **Episodes and reserves.** The pilot plays every registered episode of each world (3 calm, 10 shocked), with the
  roster's replicates. It plays no reserve (`--reserves none`), so zero-baseline worlds are not replaced. None
  occurred.

## Setup and run

- **Code:** run commit `34e67874232106ce38f2419cf6241de298ecf818`. It holds the review fixes (`b26a5752`), task 14.4's
  order counts (`cc768db9`) and the pilot's one-wave path (`34e67874`).
- **Inputs:**
  - `openspec/changes/add-gate-v3/drafts/worlds_v3_draft.json`;
  - `roster_v3_pilot_ep.json` (`b2bf8863…`): 13 members, 29 runs per world-episode.
- **Command:** `python -m tokenomics.eval.gate --mode screen --dry-run --reserves none --workers 32`, no filters,
  horizon 100.
- **Machine:** one Hetzner `ccx53` (32 vCPU, x86), plain ubuntu-24.04, tailnet only, firewall `worker-no-public`.
  The one-off cloud-init was deleted after create. The tree was proved byte-equal before and after install (6,492
  files).
- **Full suite** on the run commit: **3,776 passed, 4 skipped, 1 deselected, 0 failed** (139 files, 2 min 54 s).
- **Pilot:** 05:07:38Z → 05:29:05Z, 21.5 min, **11.44 vCPU-h** against an estimate of 12.58 (0.91×) and a stop of
  18.86. Exit 3 (headroom). `contract_failures.csv` is header-only. Every row is under `spend_cutoff` / `by_part` with
  the four order counts.
- **No-rules check:** 52 rows equal, 6 s.
- **Watchdog:** pulled `runs/pilot_v3/` here on the exit marker, sha256 lists equal (186 files), deleted the worker.
  `hcloud server list` shows only the research VM.
- **Worker life: 14.27 vCPU-h.**

  | step | vCPU-h |
  |---|---:|
  | setup | 1.07 |
  | suite | 1.55 |
  | pilot | 11.44 |
  | no-rules check | 0.05 |
  | marker → delete | 0.16 |

  Tranche G1 (75): billed 9.96 before + 14.27 = 24.23.

Files:
- `artifacts/screen/`: the driver's output (`episodes.csv`, `headroom.csv`, `screening.json`, `spec.json`,
  `contract_failures.csv`, the driver's skeleton `RESULT.md`);
- `artifacts/norules/`: the no-rules check, `norules_check.json`;
- `artifacts/suite/`, `artifacts/suite_counts.txt`, `artifacts/stamps`, `artifacts/job.exit`;
- `artifacts/logs/`: setup, watchdog and guard logs;
- `analysis.py` → `analysis.json`: the share tables, Tables 1–3 and the v2 comparison;
- `probes/attainability_v3.py` on the rows → `attainability_headroom.json` (pilot roster),
  `attainability_headroom_ep_only.json` (`entity_planner` alone), and `routing.json` (with `worlds_for_routing.csv`,
  family × regime groups).

## Director's addendum (2026-12-01): own check from the rows, and Z

Recomputed from `artifacts/screen/episodes.csv` (5,568 rows) without the analysis script: per world-episode the
member with the most units, its fill and the ratio of ordered units to its units.

- **Saturation confirmed.** Median fill of the best member per world-episode: `sparse_wide` 0.998 at 12 and 0.996 at
  42; `ws_loaded` 12 0.946; `ws_wide` 42 0.837 (the record's 0.941 and 0.831 take the median over worlds). The room a
  perfect candidate would have over the hindsight baseline: 1.002 to 1.005 on `sparse_wide`, 1.061 / 1.064 on
  `ws_loaded`, 1.235 / 1.161 on `ws_wide`: equal to the tables above.
- **`k5_rf5` with `makeable_split` sets the hindsight baseline** on 163 of 192 world-episodes.
- **Its full-order share by family** (the record pools by size and regime): equal to MWW's on `sparse_wide` (0.99) and
  `ws_loaded` (0.93 / 0.91 against 0.94 / 0.93), lower on calm `ws_wide` (0.733 against 0.781, a ratio of 0.94) and
  higher on shocked `ws_wide` (0.852 against 0.835). On the wide worlds a split that follows what producers can make
  gains many units and gives up about 5 points of orders in full in calm worlds.
- **Z is fixed at 0.95** (design.md R8). The pilot's replicate-against-replicate ratio of the world-mean full-order
  share is never below 0.990, so 0.95 is well outside the noise.
