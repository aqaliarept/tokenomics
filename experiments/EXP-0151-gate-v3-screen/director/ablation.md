# Director's ablation: why the random producer leads on the wide worlds (2026-12-01)

Local, throwaway, single episodes (the first episode seed of each world, replicate 0, router `makeable_split`,
`spend_cutoff` + `by_part`, the v3 draft `EXP-0150/artifacts/worlds_v3_draft.json`). Scripts beside this file:
`inventory_ablation.py` (arms registered in the process only, never in a roster), `wide_trace.py`. Run from
`tokenomics/`: `OMP_NUM_THREADS=1 ../.venv/bin/python ../experiments/EXP-0151-gate-v3-screen/director/inventory_ablation.py <world> <horizon> <producer> ...`.
**Not a reading**: three worlds, one episode each. It names the cause; the measured version is a worker run.

Arms: `k5_rf5` as it is; `diag_k5_exp` = `k5_rf5` with the inventory-expansion toggle forced on every cycle;
`diag_k5_up` = the upgrade toggle forced on; `diag_k5_up_exp` = both; `random` = the roster's random producer.

| world, horizon | arm | units | fill | orders in full | r_end | held units per cycle | investments completed |
|---|---|---:|---:|---:|---:|---:|---:|
| dev-ws_wide-42-calm-04, 40 | `k5_rf5` | 5,666 | 0.722 | 0.693 | 0.74 | 1,796 | 782 |
| | `diag_k5_up` | 5,501 | 0.701 | 0.661 | 0.43 | 2,253 | 2,634 |
| | `diag_k5_exp` | 7,003 | 0.893 | 0.874 | 0.72 | 4,951 | 1,926 |
| | `diag_k5_up_exp` | 7,037 | 0.897 | 0.882 | 0.44 | 5,447 | 3,375 |
| | `random` | 7,339 | 0.936 | 0.889 | 0.60 | 5,407 | 2,202 |
| dev-ws_loaded-12-calm-02, 100 | `k5_rf5` | 9,656 | 0.569 | 0.532 | 0.75 | 249 | 908 |
| | `diag_k5_exp` | 13,554 | 0.799 | 0.818 | 0.74 | 1,063 | 1,705 |
| | `diag_k5_up_exp` | 11,003 | 0.649 | 0.666 | 0.02 | 1,120 | 2,907 |
| | `random` | 3,659 | 0.216 | 0.200 | 0.04 | 407 | 1,615 |
| dev-ws_loaded-12-shocked-01, 100 | `k5_rf5` | 7,643 | 0.563 | 0.456 | 0.70 | 296 | 923 |
| | `diag_k5_exp` | 11,050 | 0.814 | 0.754 | 0.67 | 714 | 1,781 |
| | `random` | 2,882 | 0.212 | 0.139 | 0.09 | 389 | 1,562 |

End state on the wide world after 40 cycles (sums over the 14 producers of a level; stock / inventory limit):
`k5_rf5` intermediate 1,006 / 1,176, final 1,622 / 1,852; `diag_k5_exp` 1,706 / 11,261 and 4,743 / 11,707; `random`
4,744 / 6,103 and 6,293 / 6,780. Max capacity of the raw level: `k5_rf5` 2,396, `diag_k5_up` 37,648, `random` 18,051.

## What it shows

- **The inventory limit is what binds the hand-written planner on these worlds, not capacity.** Forcing the
  expansion on lifts its units by 24% (wide, 40 cycles) and by 40 to 45% (loaded, 100 cycles), with the full-order
  share up as well; forcing the upgrade on does nothing or harms (run-down to 0.02 to 0.44).
- **The random producer leads on the wide worlds because it expands its inventory limit about every other cycle**
  and buys large random input quantities; on the loaded worlds its random upgrades and restorations run capacity
  down and it loses.
- **No roster member expands as a rule** (the `always_*` producers buy no inputs and deliver nothing on these
  worlds), so the drafted hindsight baseline misses this lever on the loaded worlds entirely.
- **The price is stock:** held units per cycle rise 3 to 4 times. The gate reports held stock and does not guard it.
