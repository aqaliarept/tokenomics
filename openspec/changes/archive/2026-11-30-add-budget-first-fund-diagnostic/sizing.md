# Sizing: add-budget-first-fund-diagnostic

Tranche: **30 vCPU-h** (director's authority; per-run stop ≤ 40, daily ≤ 100): the run (task 2.1, stop 14
vCPU-h billed from its start) and, since the user's rule of 2026-11-30 that long operations run on a worker, the
full suite before it and the recompute after it (together ≤ 12 vCPU-h billed).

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

Machine (revised 2026-11-30: the user reports Hetzner raised the dedicated-vCPU limit): the largest dedicated
x86 type that creates, tried in the order `ccx53` (32 vCPU), `ccx43` (16), `ccx33` (8), workers = vCPU. The
stop stays 14 vCPU-h billed from the run's start, so the wall limit is 14 / vCPU hours (26 min on 32 vCPU).
EXP-0143's reference rows were played on a `ccx33`: the reference replay sample (D4.1) is played first, and if
it differs on the larger type the worker is destroyed and the run goes to a `ccx33`. One worker (plain `ubuntu-24.04`, one-off cloud-init as EXP-0140, the `events` extra and
DuckDB's `httpfs` and `aws` extensions), tailnet only, a detached watchdog on the research VM that pulls the EXP
directory and the dataset and destroys the worker on the exit marker. Only `episode_rows.jsonl` and the
dataset's manifest are committed.

## The stop's diagnosis (design.md D9, tasks 3.1 and 3.2; added 2026-11-30)

EXP-0144 billed 22.32 of the 30 vCPU-h. The tranche is raised to **42 vCPU-h** for the check: one worker, at
most 12 vCPU-h billed. Work: the bar only, 384 episodes at 12 producers (about 3 s each) and 96 at 42 (about
55 s), with twins and two reference replays: about 7,000 CPU-seconds, 2 vCPU-h. Machine: `ccx43` (16 vCPU),
`ccx33` if it does not create; a `ccx53` would bill mostly setup and the suite. Stop for the run: 6 vCPU-h
billed from its start (22 min on 16 vCPU). The suite and the recompute run on the same worker.
