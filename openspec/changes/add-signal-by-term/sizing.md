# Sizing

**Tranche: 8 vCPU-h** for the whole change, billed, setup included. Set under the user's authority of
2026-11-27 (up to 100 vCPU-h per day without asking). The user may lower it.

## Rates
- Scored 12-producer sibling episode (per-decision projected scores): about 10 s (EXP-0130). Recording the
  per-producer terms is assumed to add under 1 s (**unmeasured**).
- Every reading is computed offline from the rows; it adds minutes of one core.

## Runs

| Task | Content | Profile | Estimate vCPU-h | Stop |
|---|---|---|---|---|
| 2.1 | Timing seed: one world-episode, 4 siblings, both sets | cpu4 | 0.2 | 0.5 |
| 3.1 | The diagnostic: sets G and R | cpu16 | ≈ 3.3 | min(1.5 × the timed estimate, what is left of the tranche) |
| **Total** | | | **≈ 3.5** | **8** |

Stops count from job start; abort after 5 minutes of setup and retry once on a fresh pod (terminate and
recreate if the pod lands on host 185.226.156.244). Created CPU pods have no volume: pull segments as they
finish.

## Default sizes

| Part | Episodes | CPU-seconds |
|---|---:|---:|
| Set G: 96 world-episodes × 4 siblings | 384 | 4,200 |
| Set R: 96 world-episodes × 4 siblings | 384 | 4,200 |
| Offline readings | | ≈ 600 |
| **Total** | | **≈ 9,000 (2.5 CPU-h)** |

On 16 workers that is about 10 minutes plus setup: about 3.3 billed vCPU-h.

## The size rule (frozen in the pre-registration before the timing seed)

1. Compute the billed estimate from the timing seed's costs at the default sizes.
2. The run may plan at most (tranche − billed so far) / 1.5.
3. If it does not fit, cut both sets together: 96 world-episodes, then 72, then 48.
4. **Floor:** 48 world-episodes per set. Below it the run does not start, and the implementer reports the
   shortfall and the cost of the default sizes.
