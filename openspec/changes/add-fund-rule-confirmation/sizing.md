# Sizing: add-fund-rule-confirmation

Tranche: **35 vCPU-h** (director's authority; per-run stop ≤ 40, daily ≤ 100). Only task 2.1 spends it.

## Estimate (seconds per episode on a `ccx33`, x86, 8 workers, from EXP-0142 / EXP-0143)

12 producers: `k5_rf5` about 2, `f40_v15` about 9. 42 producers, horizon 200: `k5_rf5` about 50, `f40_v15`
about 125; the spill rule adds about 15%.

| Part | Episodes | CPU-seconds |
|---|---|---|
| Screen, the bar, both pools (waves stop at the targets) | ≤ 576 | ≈ 5,000 |
| Fresh 12, two arms × two rules × replicates 0 / 1 | 768 | ≈ 4,500 |
| Fresh 42, two arms × two rules × replicates 0 / 1 | 384 | ≈ 36,000 |
| Gate development worlds, both sizes, three seeds, replicate 0 | 288 | ≈ 7,000 |
| Twins (recording off), both rules and arms | 496 | ≈ 12,000 |
| Total | | ≈ 64,500 (18 vCPU-h) |

Recording, conversion and upload: under 5% by the prototype's numbers, unmeasured for these cells.
**Estimate ≈ 19 vCPU-h.**

## Rule

1. `--mode timing`: per size and arm one timing-world episode under each rule, recorded and plain, plus the
   copy check of D4.6 and one gate world per size: seconds per cell, bytes per episode, any twin difference.
2. `--mode size`: estimate = Σ episodes × measured seconds; wall = max(CPU-seconds / 8, longest job) + 145 s;
   billed = wall × 8 / 3600. The run starts if 1.5 × estimate ≤ 35 − billed so far. Cuts, in order: `events`
   (only on a recording problem in timing, D3), `gate@42`, `fresh@42:replicate1`, `gate@12`,
   `fresh@42:worlds 24 → 16`. Floor: fresh 12 whole (48 worlds, both replicates) and fresh 42 at 16 worlds,
   replicate 0. Below the floor: no run (exit 3), back to the director.
3. Stop = 1.5 × the estimate, counted from job start. Abort after 5 min of setup, one retry. Segments and
   event segments are pulled as they close.

Machine: one Hetzner x86 `ccx33` (plain `ubuntu-24.04`, one-off cloud-init as EXP-0140, the package installed
with its `events` extra and DuckDB's `httpfs` and `aws` extensions), tailnet only, a detached watchdog on the
research VM that pulls the EXP directory and the dataset and destroys the worker on the exit marker. Only
`episode_rows.jsonl` and the dataset's manifest are committed.
