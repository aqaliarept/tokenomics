# Sizing

**Tranche: 15 vCPU-h** for the whole change, billed, setup included. Set under the user's authority of
2026-11-27 (up to 100 vCPU-h per day without asking). The user may lower it.

## Rates (EXP-0133 to EXP-0136)
- Learned stack, deployed: about 8 s per 12-producer episode; about 47 s per 42-producer episode at horizon 200
  on the timed world (24 to 63 s on others).
- Bar: about 1 s at 12 producers, about 15 s at 42.

## Runs

| Task | Content | Profile | Estimate vCPU-h | Stop |
|---|---|---|---|---|
| 2.1 | Timing seed: one world per size, every arm, one episode | cpu4 | 0.4 | 0.8 |
| 3.1 | The read: bar screen, selection, the arms | cpu16 | ≈ 8 | min(1.5 × the timed estimate, what is left of the tranche) |
| **Total** | | | **≈ 8.5** | **15** |

Stops count from job start; abort after 5 minutes of setup and retry once on a fresh pod (terminate and
recreate if the pod lands on host 185.226.156.244). Created CPU pods have no volume: pull segments as they
finish.

## Default sizes

| Part | Runs | CPU-seconds |
|---|---:|---:|
| Bar screen at 12 (screening episodes): about 80 draws × 2 episodes × 2 replicates | 320 | 320 |
| Bar screen at 42 (screening episodes): about 40 draws × 2 × 2 | 160 | 2,400 |
| Bar on the reading episodes: 48 × 2 × 2 at 12, 24 × 2 × 2 at 42 | 288 | 1,632 |
| Learned arms at 12 (reading episodes): 48 worlds × 2 × 2 × 3 arms | 576 | 4,608 |
| Learned arms at 42 (reading episodes): 24 worlds × 2 × 2 × 3 arms | 288 | 13,536 |
| **Total** | | **≈ 22,500 (6.2 CPU-h)** |

On 16 workers that is about 23 minutes plus setup, about 7 vCPU-h; with the slowdown seen in EXP-0133, about
8.5. The estimates in the table of runs stand.

## The size rule (frozen in the pre-registration before the timing seed)

1. Compute the billed estimate from the timing seed's costs at the default sizes.
2. The read may plan at most (tranche − billed so far) / 1.5.
3. If it does not fit, cut in this order:
   1. the `imit` arm at 42 producers;
   2. the `f40_def` arm at 42 producers;
   3. the worlds at 42 producers, from 24 down to no fewer than 16;
   4. the `imit` arm at 12 producers.
4. Never cut: `f40_v15`, the bar, the bar screen.
5. **Floor:** 36 worlds at 12 producers and 16 at 42. If the rule cannot hold them, the read does not run and
   the implementer reports the shortfall and the cost of the default sizes.
