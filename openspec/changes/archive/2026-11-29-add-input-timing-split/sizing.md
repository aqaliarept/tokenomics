# Sizing

**Tranche: 15 vCPU-h** of worker life for the whole change, setup included. Set under the user's authority of
2026-11-27 (up to 100 vCPU-h per day without asking). The user may lower it. No run may plan above 40 vCPU-h.

## Machine
- A Hetzner x86 worker with dedicated vCPU through the `hworker` skill: `ccx33` (8 vCPU), built as in EXP-0140
  (plain `ubuntu-24.04` image, a one-off cloud-init, the same package versions, tailnet-only, no
  `tailscale up --ssh`). No shared script, snapshot or firewall is changed; the worker is destroyed after the
  final pull.
- No policy is played, so torch is not exercised. x86 and the same scipy are kept so that F_A and F_B
  reproduce EXP-0140's values.

## Rates (EXP-0140 as run on the ccx33)
- 12 producers: the four bounds took about 1 s per episode; F_B 0.3 s.
- 42 producers: the four bounds took 55 to 59 s per episode on average (up to 346 s); F_B 15 to 17 s.
- The four new programs carry one more index and are **unmeasured**. The timing step measures them.

## Estimate
| Part | Episodes | CPU-hours |
|---|---:|---:|
| 12 producers: F_A, F_B again and the four new bounds | 384 | ≈ 0.4 |
| 42 producers: the same, assuming each new bound costs three times F_B | 96 | ≈ 5.9 |
| **Total** | | **≈ 6.3** |

On 8 workers that is about 50 minutes plus setup: **about 7.5 vCPU-h** of worker life.

## One worker, three steps
1. **Timing:** the first kept world per size, first episode, both arms: every bound of the chain. On the worker.
2. **Size:** arithmetic on the worker. The read may plan at most (tranche − worker life so far) / 1.5.
   - If it does not fit, cut the 42-producer set to the first 16 worlds of the selection.
   - **Floor:** every world at 12 producers and 16 worlds at 42. Below it the read does not run: pull, destroy
     the worker and report the shortfall.
   - Never cut: a bound of the chain, an arm, the 12-producer set.
3. **Read:** if the size step does not refuse. Stop = min(1.5 × the estimate from the first segments' measured
   rate, what is left of the tranche), counted from worker creation. Pull segments every few minutes.

The pre-registration is frozen before step 1. No local step runs while the worker lives, apart from the pulls.
