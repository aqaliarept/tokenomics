# Sizing

**Tranche: 30 vCPU-h** for the whole change, billed, setup included. It is set under the user's authority of
2026-11-27 (up to 100 vCPU-h per day without asking). The user may lower it.

## Rates (EXP-0133's timing seed, 12 producers, F40 + v15)
- Deployed episode, unscored: 6–8 s. Assumed 8 s.
- Episode with exploration and decision recording: assumed 15 s including the backward passes for three
  discounts and two roles (**unmeasured**).
- Step calibration: about 15 s per direction and target (EXP-0130's ε search).
- EXP-0133's 16-worker run was about 1.6 times slower per item than its 4-worker timing seed. The timing seed
  here runs with every vCPU busy.

## Runs

| Task | Content | Profile | Estimate vCPU-h | Stop |
|---|---|---|---|---|
| 2.1 | Timing seed: one gradient seed (4 siblings), 3 evaluation arms on 4 episodes, one calibration per role | cpu4 | 0.5 | 1.0 |
| 3.1 | The direction test | cpu32 | ≈ 15 | min(1.5 × the timed estimate, what is left of the tranche) |
| **Total** | | | **≈ 15.5** | **30** |

Stops count from job start; abort after 5 minutes of setup and retry once on a fresh pod (host
185.226.156.244 is known to be slow: terminate and recreate if the pod lands there). Created CPU pods have no
volume: pull segments as they finish.

## Default sizes

| Part | Episodes | CPU-seconds |
|---|---:|---:|
| Gradient set: 48 world-episodes × 4 siblings | 192 | 2,880 |
| Evaluation base | 192 | 1,536 |
| Evaluation arms: 2 roles × 4 directions × 3 steps (+0.1, +0.3, −0.3) × 192 | 4,608 | 36,864 |
| Zero-step arms: 2 × 8 | 16 | 128 |
| Tempered subsample: 8 directions × 48 at +0.3 | 384 | 3,072 |
| **Total** | | **≈ 44,500 (12.4 CPU-h)** |

On 32 workers that is about 23 minutes at the assumed rates, about 30 with the slowdown seen in EXP-0133, plus
setup: 13 to 17 billed vCPU-h.

## The size rule (frozen in the pre-registration before the timing seed)

1. Compute the billed estimate from the timing seed's costs at the default sizes.
2. The test may plan at most (tranche − billed so far) / 1.5.
3. If it does not fit, cut in this order:
   1. the tempered subsample;
   2. the − arms;
   3. the random direction's + 0.1 arm;
   4. the evaluation set, from 192 down to no fewer than 128 world-episodes (all arms together).
4. Never cut: the base, the + arms of γ 0.5, 0.8 and 0.99, the zero-step arms, the gradient set.
5. **Floor:** 128 evaluation world-episodes and 48 gradient world-episodes. If the rule cannot hold them, the
   test does not run and the implementer reports the shortfall and the cost of the default sizes.
