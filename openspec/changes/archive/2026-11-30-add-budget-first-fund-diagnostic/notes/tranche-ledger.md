# Tranche ledger: add-budget-first-fund-diagnostic (30 vCPU-h of worker life)

| step | date | worker | vCPU-h | EUR | cumulative vCPU-h |
|---|---|---|---|---|---|
| setup + `--mode references` + full suite (3 passes) | 2026-11-30 | ccx53 x86 `worker-bf21` (id 178361397), 15:04:25Z → 15:22:09Z, 1,064 s × 32 vCPU | 9.46 | | 9.46 |
| 2.1 `--mode run` (EXP-0144) | 2026-11-30 | same, 15:22:09Z → 15:44:15Z (`run.exit`), 1,326 s | 11.79 | | 21.25 |
| on-worker recompute + pulls + delete | 2026-11-30 | same, 15:44:15Z → 15:46:16Z, 121 s | 1.08 | ≈ 0.51 prorated for the whole life (0.73 billed: one started hour at 0.7259 €/h) | 22.32 of 30 |

The suite + recompute budget (≤ 12) held: 9.46 + 1.08 = 10.54; the setup + suite step exceeded the suite's ≤ 4 sizing because 32
vCPU bill four times faster than 8 and the suite ran three times (a harness error, then a path fix). The run stayed
under its 14 stop (11.79).

## Task 3.2 (EXP-0145): stop 6 vCPU-h for the run, ≤ 12 for the whole worker

| step | date | worker | vCPU-h | EUR | cumulative vCPU-h |
|---|---|---|---|---|---|
| setup (sync of the pinned tree + `.git`, install) | 2026-11-30 | ccx43 x86 `worker-cap32` (id 178372561), 16:25:20Z → 16:27:38Z, 138 s × 16 vCPU | 0.61 | | 0.61 |
| `--mode references` (2 capped replays equal) | 2026-11-30 | same, 16:27:38Z → 16:28:00Z, 22 s | 0.10 | | 0.71 |
| full suite (one pass, 3,637 passed) and gaps | 2026-11-30 | same, 16:28:00Z → 16:32:37Z, 277 s | 1.23 | | 1.94 |
| 3.2 `--mode run` (EXP-0145) | 2026-11-30 | same, 16:32:37Z → 16:40:40Z (`run.exit`), 483 s | 2.15 | | 4.09 |
| on-worker recompute + pulls + delete | 2026-11-30 | same, 16:40:40Z → 16:41:57Z, 77 s | 0.34 | one started hour of a ccx43 | 4.43 of 12 |

The run stayed under its 6 stop (2.15; 2.49 from its start to the delete), and the whole worker under 12 (4.43).
The change's total is 22.32 + 4.43 = 26.75 vCPU-h.
