# EXP-0154, the director's read (2026-12-01)

Own read of `artifacts/screen/episodes.csv` (44,032 rows, 256 world-episodes), stdlib only, without the gate code:
`read_0154.py` → `read_0154.txt`, `guards_0154.py` → `guards_0154.txt`, `guard_options_0154.py` →
`guard_options_0154.txt`.

## What matches the screen

- No contract failure, one demand / shock digest per world-episode, every member's replicate set complete.
- Headroom check (median over worlds of the hindsight-baseline member's fill; threshold 0.95): `ws_loaded` 12
  0.8731, `ws_loaded` 42 0.9200, `ws_wide` 42 0.9001. Equal to `screening.json`.
- X / Y per family equal to `screening.json`: `sparse_wide` 0.7388 / 0.9897, `ws_loaded` 0.6102 / 0.5260,
  `ws_wide` 0.2808 / 0.8023.

## Who sets the hindsight baseline

| cell | episodes | `k5_rf5x` producer | `random` producer | `random` router | fill | full-order share | held units per cycle | run-down |
|---|---|---|---|---|---|---|---|---|
| gate `ws_loaded` 12 calm | 24 | 15 | 0 | 0 | 0.886 | 0.864 | 566 | 0.722 |
| gate `ws_loaded` 12 shocked | 40 | 34 | 0 | 4 | 0.739 | 0.702 | 570 | 0.700 |
| gate `ws_loaded` 42 calm | 12 | 9 | 0 | 6 | 0.911 | 0.896 | 3,038 | 0.701 |
| gate `ws_loaded` 42 shocked | 10 | 10 | 0 | 10 | 0.920 | 0.899 | 4,569 | 0.673 |
| gate `ws_wide` 42 calm | 12 | 9 | 3 | 6 | 0.913 | 0.902 | 8,396 | 0.595 |
| gate `ws_wide` 42 shocked | 30 | 30 | 0 | 30 | 0.872 | 0.847 | 7,811 | 0.674 |
| guard `sparse_wide` 12 calm | 24 | 3 | 0 | 0 | 0.999 | 0.999 | 69 | 0.815 |
| guard `sparse_wide` 12 shocked | 40 | 1 | 0 | 0 | 0.998 | 0.998 | 90 | 0.811 |
| guard `sparse_wide` 42 calm | 24 | 9 | 0 | 0 | 0.998 | 0.997 | 230 | 0.805 |
| guard `sparse_wide` 42 shocked | 40 | 9 | 0 | 0 | 0.998 | 0.997 | 342 | 0.793 |

Gate worlds: 128 episodes, `k5_rf5x` sets the baseline on 107, a `random`-producer member on 3, a member with the
`random` router on 56 (all with `k5_rf5x`). No dead replicate among the baseline members. Held stock is reported,
never guarded (ADR-0071): the baseline members hold 8 to 37 times more units per cycle on the gate worlds than on
the guard worlds.

## Why the derived X / Y are not frozen

- **X of `ws_wide` 0.281.** `random/makeable_weighted_whole` sets the baseline on 3 of the family's 42 episodes
  (`dev-ws_wide-42-calm-00` episode 885851155; `-02` episodes 176030208 and 1877294463): 7,045 against 7,022
  (replicate sd 31 and 5), 11,519 against 11,458 (33 and 19), 11,511 against 11,476 (39 and 40), a lead of 0.30 to
  0.54%. Its run-down there: 0.123, 0.278, 0.281. With the best member of another producer in those episodes X is
  0.654.
- **Y of `sparse_wide` 0.990**, of `ws_loaded` 0.526, of `ws_wide` 0.802.
- **Under the derived lines** the member that sets the baseline passes both on 171 of 256 world-episodes; no played
  member passes both on 64 (gate 12 shocked 20 / 40, gate 42 shocked 18 / 40, guard 12 shocked 5 / 40, guard 42
  calm 3 / 24, guard 42 shocked 18 / 40). `k5_rf5x/random` as a stand-in candidate: 10 run-down and 175 starvation
  failures.
- **Under one X / Y for the whole set** (0.626 / 0.722): no member passes on 34 (`ws_loaded` 12: 6 / 24 calm,
  28 / 40 shocked).
- **Paired against the member that sets the baseline** (episode ratio capped at 1, world mean, cell mean):
  `k5_rf5x/random` run-down 0.951 to 1.000 and worst fill 0.936 to 1.000 per cell; `k5_rf5/makeable_split`
  run-down 0.983 to 1.000, worst fill 0.609 to 0.817 on the gate cells; `k4/makeable_split` run-down 0.741 to
  0.863 on the gate cells; `random/makeable_weighted_whole` run-down 0.199 to 0.582, worst fill 0.267 to 0.955.

The user chose the paired form (asked with the tool, 2026-12-01): add-gate-v3 design.md R11, ADR-0072,
DIAGNOSTICS 48. The freeze waits for tasks 17.1 / 17.2.
