# Sizing

**Tranche: 20 vCPU-h** of worker life for the whole change, setup included. Set under the user's authority of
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
| 3.1 | The read: 576 replays with the observer, bounds, readings | ≈ 8.5 | min(1.5 × the estimate from the first segments' measured rate, what is left of the tranche) |
| **Total** | | **≈ 9** | **20** |

Stops count from worker creation. Estimate the whole from the measured rate of the first segments, not from the
timing seed alone. Pull segments every few minutes; destroy the worker at once after the final pull. No local
step runs while a worker lives, apart from the pulls.

## The size rule (frozen in the pre-registration before the timing seed)

1. Compute the estimate from the timing seed: the replays at their measured cost, plus the bounds at their
   measured cost for the default set (every episode).
2. The read may plan at most (tranche − billed so far) / 1.5.
3. If it does not fit, cut the set of episodes that get bounds, in this order:
   1. at 42 producers, replicate 0 only;
   2. at 12 producers, replicate 0 only;
   3. at 42 producers, the first 16 worlds of the selection.
4. Never cut: a replay (neutrality needs every row), an arm, a bound of the chain.
5. **Floor:** bounds on every world at 12 producers and on 16 worlds at 42, replicate 0, both arms. If the
   rule cannot hold the floor, the read does not run and the implementer reports the shortfall.
