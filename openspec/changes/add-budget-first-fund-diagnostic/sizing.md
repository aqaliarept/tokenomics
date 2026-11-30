# Sizing: add-budget-first-fund-diagnostic

Tranche: **18 vCPU-h** (director's authority; per-run stop ≤ 40, daily ≤ 100). Only task 2.1 spends it.

## Estimate (seconds per episode on a `ccx33`, x86, 8 workers, from EXP-0142 / EXP-0143)

12 producers: `k5_rf5` about 2, `f40_v15` about 9. 42 producers: `k5_rf5` about 50, `f40_v15` about 125.

| Part | Episodes | CPU-seconds |
|---|---|---|
| 12 producers, two arms × two mechanisms | 768 | ≈ 4,400 |
| 42 producers, two arms × two mechanisms | 192 | ≈ 16,800 |
| Twins without recording | 128 | ≈ 6,000 |
| Reference replay sample | 8 | ≈ 400 |
| Total | | ≈ 27,600 (7.7 vCPU-h) |

With setup, recording, conversion and the queries: **estimate ≈ 9 vCPU-h**. More asks funded may slow
episodes; EXP-0143 saw about 15% under the spill rule.

## Rule

No timing or size step: the run is small against its tranche. Stop = 14 vCPU-h billed (1.5 × the estimate,
rounded up), counted from job start and enforced by the watchdog. Abort after 5 min of setup, one retry. A stop
keeps what was pulled and goes to the director. Jobs run longest first, so a stop loses the cheap ones.

Machine: one Hetzner x86 `ccx33` (plain `ubuntu-24.04`, one-off cloud-init as EXP-0140, the `events` extra and
DuckDB's `httpfs` and `aws` extensions), tailnet only, a detached watchdog on the research VM that pulls the EXP
directory and the dataset and destroys the worker on the exit marker. Only `episode_rows.jsonl` and the
dataset's manifest are committed.
