# Sizing: add-event-store

Tranche: **20 vCPU-h** (director's authority; per-run stop ≤ 40, daily ≤ 100). Only task 3.1 spends it.

## Estimate (from EXP-0142's timing on a `ccx33`, x86, 8 workers)

Seconds per observed episode: 12 producers `k5_rf5` 1.6, `f40_def` 6.8, `f40_v15` 7.3–8.9; 42 producers
`k5_rf5` 42–50, `f40_def` 116–127.

| Part | Episodes | CPU-seconds |
|---|---|---|
| 12 producers, three arms × TTL 2 / 3 / 4 / 10 | 2,304 | ≈ 13,400 |
| 42 producers, EXP-0142's cells, no twins | as played | ≈ 10,200 |
| Total without recording | | ≈ 23,600 (6.6 vCPU-h) |

Recording overhead is not measured yet: assumed ≤ 50%. Conversion, upload, the fold sample and both analyses:
≈ 15 min of the worker (2 vCPU-h). Timing step ≈ 1 vCPU-h. **Estimate ≈ 12 vCPU-h.**

## Rule

1. `--mode timing`: per size and arm one episode at TTL 2 and 4 (10 at 12 producers) with `record_events` off
   and on, 8 jobs at a time: seconds, bytes per table, conversion seconds per MB.
2. `--mode size`: estimate = Σ episodes × measured seconds with recording + conversion + 145 s setup; billed =
   wall × 8 / 3600. The run starts if 1.5 × estimate ≤ 20 − billed so far. Cut order: 42 producers whole.
   Floor: 12 producers whole. Below the floor: no run, back to the director.
3. Stop = 1.5 × the estimate, counted from job start. Abort after 5 min of setup, one retry.

Machine: one Hetzner x86 `ccx33` (plain `ubuntu-24.04`, one-off cloud-init as EXP-0140 plus the pinned
`clickhouse` binary), tailnet only, a detached watchdog on the research VM that pulls the EXP directory and
destroys the worker on the exit marker. Data volume expected: 0.3 MB per episode at 12 producers, 2–3 MB at
42 (5–10 × EXP-0140's traces): about 1 GB for the dataset.
