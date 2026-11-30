# Tranche ledger: add-ttl-under-budget-first (20 vCPU-h)

| step | date | worker | vCPU-h | cumulative vCPU-h |
|---|---|---|---:|---:|
| setup (pinned tree + `.git`, install, hashes) | 2026-11-30 | ccx53 x86 `worker-tb21`, 20:13:08Z → 20:15:13Z, 125 s × 32 vCPU | 1.11 | 1.11 |
| full suite (one pass, 3,719 passed) and gaps | 2026-11-30 | same, 20:15:13Z → 20:18:39Z, 206 s | 1.83 | 2.94 |
| 2.1 `--mode run` (EXP-0146) | 2026-11-30 | same, 20:18:39Z → 20:48:02Z (`run.exit`), 1,763 s | 15.67 | 18.61 |
| on-worker recompute + pulls + delete | 2026-11-30 | same, 20:48:02Z → 20:50:23Z, 141 s | 1.25 | 19.87 of 20 |

The run stayed under its 16 stop (15.67, 37 s short of the watchdog's stop), and the worker under the 20 tranche
(19.87). sizing.md's estimate of 11 vCPU-h of work was low by about 40%.
