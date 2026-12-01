# EXP-0154 — Gate v3: the screen (7.1) on the R10 world set

add-gate-v3 task 16.3, design.md R10 ruling 9. Run commit `15414054d6a467b47154a7b04ef325fb1d593b3e`. One Hetzner x86
`ccx53` (32 vCPU), 2026-12-01 15:21–16:49Z. **Not an acceptance read; nothing here is packaged or frozen.** The
`artifacts/screen/frozen/` files are the screen's candidate output only: the director holds them (the `ws_wide`
run-down line X, below).

## Question

The screen plays the 121-member draft roster on every development world of EXP-0153's draft. It:
- checks that each hard family still leaves headroom;
- prunes the roster to the members that ever set the hindsight baseline (the per-episode best member);
- derives the side-effect lines X (run-down) and Y (starvation) per family from those best members.

Wave 1 is every 12-producer world with the whole roster. Wave 2 is every 42-producer world with W2 (ruling 9): the wave-1
winners, every `k5_rf5x` member, both `k5_rf5` selection members, and the pinned list at the line 0.99.

## Answer

**The screen completed with every check passing**:
- headroom passed in every family;
- no world was excluded or replaced, and no baseline member died;
- no contract failure;
- the recompute matches.

**Two findings need the director: the `ws_wide` run-down line X is set by three random-producer episodes, and the
baseline at 42 producers is mostly `k5_rf5x` with the random router.**

**Headroom.** The median best fill per family is below the 0.95 saturation ceiling everywhere:

| family | size | worlds | median best fill |
|---|---|---|---|
| ws_loaded | 12 | 12 | 0.873 |
| ws_loaded | 42 | 5 | 0.920 |
| ws_wide | 42 | 7 | 0.900 |

**The roster.**
- Wave 1 played all 121 members.
- W2 came out at **39 members**: the wave-1 winners plus ruling 9's always-in members. The estimate had modelled 17 (11
  `k5_rf5x` + 2 `k5_rf5` + 2 list extras + 2 modelled winners); wave 1 had more winners than modelled.
- 82 members were not carried to wave 2.
- Pruning keeps **36 members**: every member that set the hindsight baseline on at least one episode.
  - All of them are planning producers (`entity_planner`, `k4`, `k5_rf5`, `k5_rf5x`), except `stock_aware` and
    `obs_stock_aware` with the even splits, and **`random` × MWW**.
  - No `noop`, `always_*` or `restore_when_low` member survives.

**X and Y per family** (q = 0.05, nearest rank, over the best members' episodes; v2's lines X 0.7516 / Y 0.7302):

| family | X (run-down) | Y (starvation) | episodes |
|---|---|---|---|
| sparse_wide (guard) | 0.739 | 0.990 | 128 |
| ws_loaded | 0.610 | 0.526 | 86 |
| ws_wide | **0.281** | 0.802 | 42 |

**What sets X** (the lowest run-down values among the best members, sorted; `analysis.json` has 12 per family):
- **`ws_wide`.** With 42 episodes, the 5% quantile is the 3rd lowest. The three lowest are all `random` ×
  `makeable_weighted_whole`, on calm worlds:

  | run-down | world | episode |
  |---|---|---|
  | 0.123 | `dev-ws_wide-42-calm-00` | 885851155 |
  | 0.278 | `dev-ws_wide-42-calm-02` | 1877294463 |
  | 0.281 | `dev-ws_wide-42-calm-02` | 176030208 |

  The next value is 0.639 (`k5_rf5x` × `random`, `shocked-02`), then 0.648 and 0.654, all `k5_rf5x` × `random` on
  shocked worlds. So X = 0.281 is set by three episodes in which the random producer is the best member by a small
  margin, while running its capacity far down. Without them X would sit near 0.65.
- **`ws_loaded`.** The lowest run-downs are `k5_rf5` × `even_split` and `k5_rf5x` × `random` / `makeable_split` on
  `shocked-01` / `shocked-02` (0.573, 0.599, 0.604, 0.605); X = 0.610 is `k5_rf5x` × `random` on
  `dev-ws_loaded-12-shocked-02`.
- **`sparse_wide`.** The lowest are `k4` and `k5_rf5x` members on `dev-sparse_wide-12-shocked-00` (0.699 to 0.726);
  X = 0.739 is `k5_rf5` × `round_robin` there.

**Who sets the hindsight baseline, and how often a random policy does** (per cell, episodes counted once):

| cell | episodes | top baseline members | random producer | random router |
|---|---|---|---|---|
| ws_loaded 12 calm | 24 | `k5_rf5x` × makeable_split 6, × even_split 3, × blend_0.5 3 | 0 | 0 |
| ws_loaded 12 shocked | 40 | `k5_rf5x` × makeable_split 25, `k5_rf5` × even_split 6, `k5_rf5x` × random 4 | 0 | 4 |
| ws_loaded 42 calm | 12 | `k5_rf5x` × random 6, `k4` × makeable_split 3, `k5_rf5x` × even_split 3 | 0 | 6 |
| ws_loaded 42 shocked | 10 | `k5_rf5x` × random 10 | 0 | 10 |
| ws_wide 42 calm | 12 | `k5_rf5x` × random 6, **random × MWW 3**, `k5_rf5x` × makeable_split 3 | 3 | 6 |
| ws_wide 42 shocked | 30 | `k5_rf5x` × random 30 | 0 | 30 |
| sparse_wide 12 / 42 (guard) | 128 | `k4` and `k5_rf5x` members with blends / splits | 0 | 0 |

At 42 producers the hindsight baseline is mostly `k5_rf5x` with the `random` router: 52 of the 64 gate episodes. The
`x_members` table in `screening.json` gives the same per family × size × regime.

**At the baseline: units, full-order share and held stock** (mean over the cell's episodes, the best member's
replicate means):

| cell | units | fill | orders in full | held units per cycle |
|---|---|---|---|---|
| ws_loaded 12 calm | 6,934 | 0.886 | 0.864 | 566 |
| ws_loaded 12 shocked | 11,019 | 0.739 | 0.702 | 570 |
| ws_loaded 42 calm | 21,596 | 0.911 | 0.896 | 3,038 |
| ws_loaded 42 shocked | 21,125 | 0.920 | 0.899 | 4,569 |
| ws_wide 42 calm | 22,868 | 0.913 | 0.902 | 8,396 |
| ws_wide 42 shocked | 25,377 | 0.872 | 0.847 | 7,811 |
| sparse_wide 12 calm / shocked (guard) | 579 / 561 | 0.999 / 0.998 | 0.999 / 0.998 | 69 / 90 |
| sparse_wide 42 calm / shocked (guard) | 1,940 / 1,912 | 0.998 / 0.998 | 0.997 / 0.997 | 230 / 342 |

Held stock is reported, never guarded (ADR-0071). On the 42-producer gate worlds the baseline members hold 3,000 to
8,400 units in stock per cycle, against 230 to 340 on the 42-producer guard worlds.

## Cautions

- The `frozen/` files (worlds, 36-member roster, side-effect parameters) are the screen's candidate output; the
  director decides what is frozen. The `ws_wide` X above is the reason it is held.
- One episode per world-episode key decides the baseline (replicate means for stochastic members, R = 5). Three
  `random` × MWW episodes ahead by 0.3 to 0.5% decide `ws_wide`'s X.
- Not an acceptance read.

## Cost and checks

- **Suite** on 15414054, gated on counts: 3,862 passed, 4 skipped, 1 deselected, 0 failed (as expected from the
  collect-only).
- **List `--check`:** MATCH (sha256 `386bc1c4…`).
- **Screen:** 82 min wall (stop 112 min), `job.exit` 0; recompute on the finished directory byte-identical (MATCH).
- **Contract failures:** none (the file holds its header only).
- **Worker life:** 46.93 vCPU-h (estimate 42.0 billed with setup; stop 63, guard 64). The watchdog pulled, the sha256
  lists are equal (199 files), the worker was deleted, and `hcloud` shows only the research VM.
- **Tranche G1:** 96.42 + 46.93 = 143.35 of 170.
- **The estimate's comparison, corrected:** the 0.99 list's ruling-9 variant was 39.1 compute / 42.0 billed. The
  variant with the list on top of ruling 17's set was 48.1 / 50.9, not 66.2 (that was the 0.95 list in EXP-0153).

## Files

- `artifacts/screen/`: `screening.json` (headroom, waves, W2, pruning, `x_members`, `xy_compare`), `episodes.csv`,
  `headroom.csv`, `attainability.csv`, `routing.csv`, `spec.json`, `contract_failures.csv`, the driver's own
  `RESULT.md`, and `frozen/` (candidate output, not frozen).
- `inputs/`: the 0.99 list and its estimate. `analysis.py` / `analysis.json`: the tables above.
- `artifacts/suite/`, `suite_counts.txt`, `stamps`, `screen.log`, `recompute.log`, `recompute.txt`, `job.exit`.
