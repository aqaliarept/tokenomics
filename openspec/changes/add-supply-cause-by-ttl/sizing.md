# Sizing

**Tranche: 20 vCPU-h** of worker life for the whole change, setup included. Set under the user's authority of
2026-11-27 (up to 100 vCPU-h per day without asking). The user may lower it. No run may plan above 40 vCPU-h.

## Machine
- A Hetzner x86 worker with dedicated vCPU through the `hworker` skill: `ccx33` (8 vCPU), built as in EXP-0140
  (plain `ubuntu-24.04` image, a one-off cloud-init, the same package versions, tailnet-only, no
  `tailscale up --ssh`). No shared script, snapshot or firewall is changed; the worker is destroyed after the
  final pull.
- x86 only: the learned arms' rows differ on arm64 (EXP-0139).

## Rates (EXP-0140 as run on the ccx33, with an observer attached)
- 12 producers: the learned stack about 11 s per episode, the bar about 2 s.
- 42 producers: the learned stack about 139 s per episode, the bar about 34 s.
- The supply observer's overhead and the cost at TTL 3 and 4 are **unmeasured**. The timing step measures them.

## Estimate
| Part | Episodes | CPU-hours |
|---|---:|---:|
| 12 producers, `k5_rf5`, TTL 2 / 3 / 4 | 576 | ≈ 0.4 |
| 12 producers, `f40_def`, TTL 2 / 3 / 4, plus its unobserved twin for neutrality | 576 + 576 | ≈ 3.5 |
| 12 producers, `f40_v15`, TTL 2 / 3 / 4 | 576 | ≈ 1.8 |
| 42 producers, reported: `k5_rf5` and `f40_def`, replicate 0, TTL 2 / 3 (twin for `f40_def`) | 96 + 96 + 96 | ≈ 8.3 |
| **Total** | | **≈ 14** |

That is more than the 20 vCPU-h tranche allows at a 1.5× stop (13.3). The default plan therefore **drops the
unobserved twin at 42 producers** (`f40_def` neutrality is shown at 12 producers and on the first two
42-producer episodes): about 10.3 CPU-hours, **about 11 vCPU-h** of worker life with setup.

## One worker, three steps
1. **Timing:** per size, the first kept world's first episode, every arm at TTL 2 and TTL 4, observer on. On the
   worker.
2. **Size:** arithmetic on the worker. The read may plan at most (tranche − worker life so far) / 1.5.
   Cut order if it does not fit:
   1. the 42-producer part, whole;
   2. `f40_v15` at 12 producers;
   3. replicate 1 of `f40_def`'s unobserved twin.
   **Floor:** `k5_rf5` and `f40_def` at 12 producers, every world, both replicates, TTL 2, 3 and 4. Below it the
   read does not run: pull, destroy the worker and report the shortfall.
3. **Read:** if the size step does not refuse. Stop = min(1.5 × the estimate from the first segments' measured
   rate, what is left of the tranche), counted from worker creation. Pull segments every few minutes.

The pre-registration is frozen before step 1. No local step runs while the worker lives, apart from the pulls.
