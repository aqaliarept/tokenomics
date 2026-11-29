# Sizing: add-event-store

Tranche: **8 vCPU-h** (director's authority; per-run stop ≤ 40, daily ≤ 100). Only task 3.1 spends it.

## Estimate (seconds per episode from EXP-0142's timing on a `ccx33`, x86, 8 workers)

12 producers: `k5_rf5` 1.6, `f40_v15` 7.3–11.3. 42 producers: `k5_rf5` 42–50; `f40_v15` not timed there,
taken as `f40_def`'s 116–127.

| Part | Episodes | CPU-seconds |
|---|---|---|
| 12 producers, two arms, recorded | 384 | ≈ 2,500 |
| 12 producers, overhead sample, flag off | 32 | ≈ 200 |
| 42 producers, two arms, recorded and flag off | 8 + 8 | ≈ 2,800 |
| Replay sample (domain only) | 24 | ≈ 300 |
| Total without recording overhead | | ≈ 5,800 |

With recording overhead assumed ≤ 50%, 8 jobs at a time, the longest job (≈ 190 s) and 145 s of setup, plus
conversion, upload and the analysis: about 25–30 min of the worker. **Estimate ≈ 4 vCPU-h.**

## Rule

No timing or size step: the run is small against its tranche. Stop = 6 vCPU-h billed (1.5 × the estimate),
counted from job start. Abort after 5 min of setup, one retry. A stop keeps what was uploaded and goes to the
director.

Machine: one Hetzner x86 `ccx33` (plain `ubuntu-24.04`, one-off cloud-init as EXP-0140;
`scripts/events/clickhouse-install --prefix /usr/local/bin` after the code sync), tailnet only, a detached
watchdog on the research VM that pulls the EXP directory and destroys the worker on the exit marker. Data
volume expected: 0.3 MB per episode at 12 producers, 2–3 MB at 42 (5–10 × EXP-0140's traces): about 150 MB.
