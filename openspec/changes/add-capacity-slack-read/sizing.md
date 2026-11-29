# Sizing

**Tranche: 36 vCPU-h** of worker life for the whole change, setup included (raised from 20 on 2026-11-29,
before the pre-registration and before any spend; see the addendum). Set under the user's authority of
2026-11-27 (up to 100 vCPU-h per day without asking). The user may lower it. No single run may plan above
40 vCPU-h.

## Machine
- A Hetzner **x86** worker with dedicated vCPU through the `hworker` skill: `ccx33` (8 vCPU), the largest type
  the account's dedicated-core quota allowed on 2026-11-28. A larger dedicated x86 type is used if the quota
  allows it at launch.
- The `worker-base` snapshot is arm64 only. The environment is built on a plain `ubuntu-24.04` x86 image by a
  one-off cloud-init, as in EXP-0139 (its `notes/3.1.md` in the archived change): Tailscale, uv, Python 3.12,
  `torch==2.15.0+cpu`, `pip install -e .[train,lp]`, firewall `worker-no-public`. No shared script, snapshot or
  firewall is changed, and the auth key is not left in a file.
- arm64 is not used: it changes the learned stack's rows (EXP-0139) and the read needs neutrality.

## Rates (EXP-0139 as run on the ccx33)
- All 1,728 reading rows (three TTLs) took 8,521 s of worker life on 8 vCPU: 18.94 vCPU-h. The TTL-2 third is
  about 6.3 vCPU-h.
- The observer's overhead and the cost of the four bounds are **unmeasured**. The timing seed measures both.

## Runs

| Task | Content | Estimate vCPU-h | Stop |
|---|---|---|---|
| 2.1 | Timing seed: one world-episode per size, both arms, observer on, all four bounds | 0.5 | 1.5 |
| 3.1 | The read: 576 replays with the observer, bounds, readings | ≈ 19 at the research VM's solve rate | min(1.5 × the estimate from the first segments' measured rate, what is left of the tranche) |
| **Total** | | **≈ 19.5** | **36** |

Stops count from worker creation. Estimate the whole from the measured rate of the first segments, not from the
timing seed alone. Pull segments every few minutes; destroy the worker at once after the final pull. No local
step runs while a worker lives, apart from the pulls.

## The size rule (frozen in the pre-registration before the timing seed)

1. Compute the estimate from the timing seed: the replays at their measured cost, plus the bounds at their
   measured cost for the default set: every episode at 12 producers, and replicate 0 at 42 producers.
2. The read may plan at most (tranche − billed so far) / 1.5.
3. If it does not fit, cut the set of episodes that get bounds, in this order:
   1. at 42 producers, the first 16 worlds of the selection (replicate 0);
   2. at 12 producers, replicate 0 only.
4. Never cut: a replay (neutrality needs every row), an arm, a bound of the chain.
5. **Floor:** bounds on every world at 12 producers and on 16 worlds at 42, replicate 0, both arms. If the
   rule cannot hold the floor, the read does not run and the implementer reports the shortfall.

## Addendum 2026-11-29: the bounds cost more than assumed

Measured by the superviser on the research VM before the freeze (task 1.2, one core per solve, HiGHS interior
point with crossover): at 12 producers the bounds on every episode cost about 0.2 vCPU-h; at 42 producers and
200 cycles the program has about 286k variables and the four bounds take 6.5 to 9 minutes per episode, so all
192 episodes would cost about 24.5 vCPU-h and replicate 0 alone about 12.3. Director decision (recorded in
notes/user-decisions.md):

- **Tranche 20 → 36 vCPU-h.** The plan limit after the timing seed is (36 − 0.5) / 1.5 ≈ 23.7 against an
  estimate of about 19 at the VM's rate. The stop of the read stays under the 40 vCPU-h per-run rule.
- **Default set of bounds at 42 producers: replicate 0 only** (both episodes of every world, both arms: 96
  episodes). Replicates differ only in the keyed draws of the same world-episode, and the readings pool over
  worlds, so replicate 1 adds little. At 12 producers every episode gets bounds. Every episode is still
  replayed, for neutrality.
- **The formulation stays as it is.** A smaller program is asked for only if the timing seed on the worker
  refuses the floor; that comes to the director first.
