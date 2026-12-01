# Tranche ledger: add-partial-delivery (15 vCPU-h)

| step | date | worker | vCPU-h | cumulative vCPU-h |
|---|---|---|---:|---:|
| setup (pinned tree + `.git`, install, hashes) | 2026-11-30 | ccx53 x86 `worker-pd21`, 22:54:54Z → 22:56:56Z, 122 s × 32 vCPU | 1.08 | 1.08 |
| full suite (one pass, 3,768 passed) | 2026-11-30 | same, 22:56:56Z → 22:59:51Z, 175 s | 1.56 | 2.64 |
| `--mode timing` (13 cells, each with its twin) | 2026-11-30 | same, 22:59:51Z → 23:03:05Z, 194 s | 1.72 | 4.36 |
| 2.1 `--mode run` (EXP-0147; plan cut `42:proportional`, stop 8.88) | 2026-11-30 | same, 23:03:05Z → 23:16:53Z, 828 s | 7.36 | 11.72 |
| on-worker recompute | 2026-11-30 | same, 23:16:53Z → 23:17:59Z, 66 s | 0.59 | 12.31 |
| pulls + delete | 2026-11-30 | same, 23:17:59Z → 23:19:32Z, 93 s | 0.83 | 13.14 of 15 |

The uncut plan (1,064 jobs) estimated 8.42 with a stop of 12.63, which did not fit 15 − 4.36; the first cut fitted.
sizing.md's prior of about 8 vCPU-h of work was close to the uncut estimate.
