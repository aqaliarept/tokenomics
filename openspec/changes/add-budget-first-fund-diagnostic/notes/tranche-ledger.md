# Tranche ledger: add-budget-first-fund-diagnostic (30 vCPU-h of worker life)

| step | date | worker | vCPU-h | EUR | cumulative vCPU-h |
|---|---|---|---|---|---|
| setup + `--mode references` + full suite (3 passes) | 2026-11-30 | ccx53 x86 `worker-bf21` (id 178361397), 15:04:25Z → 15:22:09Z, 1,064 s × 32 vCPU | 9.46 | | 9.46 |
| 2.1 `--mode run` (EXP-0144) | 2026-11-30 | same, 15:22:09Z → 15:44:15Z (`run.exit`), 1,326 s | 11.79 | | 21.25 |
| on-worker recompute + pulls + delete | 2026-11-30 | same, 15:44:15Z → 15:46:16Z, 121 s | 1.08 | ≈ 0.51 prorated for the whole life (0.73 billed: one started hour at 0.7259 €/h) | 22.32 of 30 |

The suite + recompute budget (≤ 12) held: 9.46 + 1.08 = 10.54; the setup + suite step exceeded the suite's ≤ 4 sizing because 32
vCPU bill four times faster than 8 and the suite ran three times (a harness error, then a path fix). The run stayed
under its 14 stop (11.79).
