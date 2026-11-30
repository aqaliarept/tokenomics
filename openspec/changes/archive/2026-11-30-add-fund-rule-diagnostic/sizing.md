# Sizing: add-fund-rule-diagnostic

Tranche: **25 vCPU-h** (director's authority; per-run stop ≤ 40, daily ≤ 100). Only task 2.1 spends it.

## Estimate (seconds per observed episode from EXP-0142's timing on a `ccx33`, x86, 8 workers, TTL 2)

12 producers: `k5_rf5` 1.6, `f40_v15` 7.3–11.3. 42 producers: `k5_rf5` 42–46; `f40_v15` not timed there,
taken as `f40_def`'s 116.

| Part | Episodes | CPU-seconds |
|---|---|---|
| 12 producers, two arms × three rules | 1,152 | ≈ 5,600 |
| 12 producers, twins (two new rules, replicate 0) | 384 | ≈ 1,900 |
| 42 producers, two arms × three rules | 288 | ≈ 23,300 |
| 42 producers, twins (two new rules, first 8 worlds) | 64 | ≈ 5,200 |
| Total at today's speeds | | ≈ 36,000 (10 vCPU-h) |

The new rules may slow episodes; unknown until timed. **Estimate ≈ 12 vCPU-h.**

## Rule

1. `--mode timing`: per size and arm the first kept world's first episode, replicate 0, under each rule, with
   its twin: seconds per size, arm and rule.
2. `--mode size`: estimate = Σ episodes × measured seconds; wall = max(CPU-seconds / 8, longest job) + 145 s;
   billed = wall × 8 / 3600. The run starts if 1.5 × estimate ≤ 25 − billed so far. Cuts, in order:
   `42:twins`, `42:whole`. Floor: 12 producers whole with its twins. Below the floor: no run (exit 3), back to
   the director.
3. Stop = 1.5 × the estimate, counted from job start. Abort after 5 min of setup, one retry. Segments are
   pulled as they close.

Machine: one Hetzner x86 `ccx33` (plain `ubuntu-24.04`, one-off cloud-init as EXP-0140), tailnet only, a
detached watchdog on the research VM that pulls the EXP directory and destroys the worker on the exit marker.
Only `episode_rows.jsonl` is committed; live rows and segments are working files.
