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
  W2 (39): `entity_planner/blend_0.5`, `entity_planner/even_split`, `entity_planner/even_split_rotating`, `entity_planner/makeable_split`, `entity_planner/proportional`, `entity_planner/shock_reactive`, `entity_planner_buyahead_k4/blend_0.5`, `entity_planner_buyahead_k4/even_split`, `entity_planner_buyahead_k4/even_split_rotating`, `entity_planner_buyahead_k4/makeable_split`, `entity_planner_buyahead_k4/obs_price`, `entity_planner_buyahead_k4/proportional`, `entity_planner_buyahead_k4/round_robin`, `entity_planner_buyahead_k4/shock_reactive`, `entity_planner_buyahead_k5_rf5/blend_0.5`, `entity_planner_buyahead_k5_rf5/even_split`, `entity_planner_buyahead_k5_rf5/even_split_rotating`, `entity_planner_buyahead_k5_rf5/makeable_split`, `entity_planner_buyahead_k5_rf5/makeable_weighted_whole`, `entity_planner_buyahead_k5_rf5/obs_price`, `entity_planner_buyahead_k5_rf5/proportional`, `entity_planner_buyahead_k5_rf5/round_robin`, `entity_planner_buyahead_k5_rf5/shock_reactive`, `entity_planner_buyahead_k5_rf5_ex/blend_0.5`, `entity_planner_buyahead_k5_rf5_ex/even_split`, `entity_planner_buyahead_k5_rf5_ex/even_split_rotating`, `entity_planner_buyahead_k5_rf5_ex/makeable_split`, `entity_planner_buyahead_k5_rf5_ex/makeable_weighted_whole`, `entity_planner_buyahead_k5_rf5_ex/obs_price`, `entity_planner_buyahead_k5_rf5_ex/proportional`, `entity_planner_buyahead_k5_rf5_ex/random`, `entity_planner_buyahead_k5_rf5_ex/random_whole`, `entity_planner_buyahead_k5_rf5_ex/round_robin`, `entity_planner_buyahead_k5_rf5_ex/shock_reactive`, `obs_stock_aware/even_split`, `obs_stock_aware/even_split_rotating`, `random/makeable_weighted_whole`, `stock_aware/even_split`, `stock_aware/even_split_rotating`.
- 82 members were not carried to wave 2.
- Pruning keeps **36 members**: every member that set the hindsight baseline on at least one episode.
  - All of them are planning producers (`entity_planner`, `k4`, `k5_rf5`, `k5_rf5x`), except `stock_aware` and
    `obs_stock_aware` with the even splits, and **`random` × MWW**.
  - No `noop`, `always_*` or `restore_when_low` member survives.

**X and Y per family** (q = 0.05, nearest rank, over the best members' episodes; v2's lines X 0.7516 / Y 0.7302):

| family | X v3 (v2) | X's rank | Y v3 (v2) | Y's rank |
|---|---|---|---|---|
| sparse_wide (guard) | 0.739 (0.752) | 7th of 128 episodes | 0.990 (0.730) | 45th of 896 consumer fills |
| ws_loaded | 0.610 (0.752) | 5th of 86 | 0.526 (0.730) | 91st of 1,813 |
| ws_wide | **0.281** (0.752) | 3rd of 42 | 0.802 (0.730) | 98th of 1,960 |

Each value is the best member's replicate mean: 5 replicates for a stochastic member (a `random` producer or router),
1 for a deterministic one.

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

**What sets Y** (per-consumer fill rates of the best members, replicate means; the 5% quantile; the lowest values
with member, world, episode, consumer; `analysis.json` has 12 per family):
- **sparse_wide** (Y = 0.990): lowest 0.974 `k4/even_split_rotating` sparse_wide-42-shocked-02 ep 1547671687 consumer c0 (R 1); 0.980 `k4/even_split` sparse_wide-42-shocked-00 ep 81752346 consumer c3 (R 1); 0.980 `k4/makeable_split` sparse_wide-12-shocked-00 ep 1648273883 consumer c1 (R 1); 0.981 `k4/even_split_rotating` sparse_wide-42-shocked-02 ep 376871033 consumer c6 (R 1); 0.982 `k5_rf5_ex/makeable_split` sparse_wide-42-calm-00 ep 106209185 consumer c5 (R 1).
- **ws_loaded** (Y = 0.526): lowest 0.176 `k5_rf5_ex/makeable_split` ws_loaded-12-shocked-03 ep 256918537 consumer c10 (R 1); 0.219 `k5_rf5_ex/makeable_split` ws_loaded-12-shocked-03 ep 1744754492 consumer c7 (R 1); 0.225 `k5_rf5_ex/makeable_split` ws_loaded-12-shocked-03 ep 1195578785 consumer c7 (R 1); 0.232 `k5_rf5_ex/makeable_split` ws_loaded-12-shocked-03 ep 256918537 consumer c7 (R 1); 0.239 `k5_rf5_ex/makeable_split` ws_loaded-12-shocked-03 ep 1194573583 consumer c7 (R 1).
- **ws_wide** (Y = 0.802): lowest 0.724 `k5_rf5_ex/random` ws_wide-42-shocked-00 ep 1164840428 consumer c14 (R 5); 0.726 `k5_rf5_ex/random` ws_wide-42-shocked-00 ep 150260205 consumer c8 (R 5); 0.726 `k5_rf5_ex/random` ws_wide-42-shocked-01 ep 115817349 consumer c13 (R 5); 0.736 `k5_rf5_ex/random` ws_wide-42-shocked-01 ep 1502014544 consumer c46 (R 5); 0.736 `k5_rf5_ex/random` ws_wide-42-shocked-00 ep 1676377134 consumer c24 (R 5).

In `ws_loaded` the lowest consumer fills (0.18 to 0.25) are all `k5_rf5x` × `makeable_split` on
`dev-ws_loaded-12-shocked-03`; Y = 0.526 is the 91st of 1,813. In `ws_wide` the lowest are `k5_rf5x` × `random` on
the shocked worlds.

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
- **Worker life:** 46.93 vCPU-h, one attempt (estimate 42.0 billed with setup on ccx53; stop 63, guard 64): 12% above
  the estimate, mostly because W2 held 39 members instead of the 17 the estimate modelled. The watchdog pulled, the sha256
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

## Follow-up (2026-12-01)

The derived X / Y were not frozen. Under R11 (ADR-0072) the set was derived again from this screen's rows, with the
paired guards' margins added and nothing replayed: EXP-0157 (`--mode rederive`). EXP-0154's own files reproduce only at
its commit 15414054; at HEAD the screen's writer adds the margins and the stand-in table.
