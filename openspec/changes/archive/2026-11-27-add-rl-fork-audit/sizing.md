# Sizing

**Tranche: 25 vCPU-h for the whole change** (supervisor, 2026-11-27, under the user's compute authority of 100
vCPU-h per day; history: 10 vCPU-h, user 2026-11-26 → 13.5 after EXP-0133's timing seed → 15.5 after task 8.1's
first setup-only abort, both user 2026-11-27 → 25 after the second setup-only abort; all before any audit data:
`notes/user-decisions.md`). Billed spend counts, setup included. Spend beyond it is the supervisor's decision
within the daily authority.

**Measured rates (EXP-0133 timing seed, 2026-11-26; supersede the assumptions below).** 12 producers, scaled to the
arm's recorded mean episode: fork 3.15–3.53 s (main), 2.80–3.46 s (control), about 1.6× the assumed 2.0 s; unscored
base replay 5.8–8.2 s (assumed 4.0 s), base + census 13–16 s; deep copy 7–12 ms. 42 producers (H 200): fork 24.3 s
(assumed 20 s), base replay 47 s (assumed 40 s), deep copy 23 ms. With these rates the default sizes estimate
11.05 vCPU-h; at 0.91 billed and tranche 13.5 the registered rule gives `run: true` at 8.37 vCPU-h, stop 12.56
(EXP-0133 `artifacts/sizes.json`).

## Rates (original planning assumptions, superseded by EXP-0133's timing above)
- Unscored 12-producer episode of F40 + v15, greedy: 4.0 s (EXP-0130 `timing.json`). Scored: 10.2 s.
- A full-horizon fork from a uniformly sampled cycle: about 2.0 s at 12 producers, plus the deep copy
  (**unmeasured**).
- 42 producers, horizon 200: **unmeasured** for this stack unscored. Assumed 40 s per episode and 20 s per
  fork, from EXP-0110's 110 s scored and the 12-producer scored / unscored ratio.
- Pod setup: 1–4 minutes of billed time per launch. On a 16-vCPU pod 4 minutes is about 1.1 vCPU-h, so an
  image that already has Python and torch is worth choosing (CLAUDE.md, "Pick the `--image`").

## Runs

| Task | Content | Profile | Estimate vCPU-h | Stop |
|---|---|---|---|---|
| 3.1 | Stage 0a: the EXP-0040 re-read (seconds of compute) | cpu2 | 0.2 | 0.4 |
| 5.1 | Stage 0b: E5 on the staged score files (about 2.2 GB to sync) | cpu4 | 0.5 | 1.0 |
| 7.1 | Timing seed: fork cost per class at 12, base and fork cost at 42, deep copy | cpu4 | 0.3 | 0.5 |
| 8.1 | The fork audit | cpu16 | ≈ 6.2 | min(1.5 × the timed estimate, what is left of the tranche) |
| **Total** | | | **≈ 7.2** | **10** |

Every stop is counted from job start; abort after 5 minutes of setup and retry once. Created CPU pods have no
volume: pull per segment, and the watchdog pulls before it stops the pod.

## Default audit sizes (the registered size rule starts from these)

| Part | Count | Runs | CPU-seconds |
|---|---|---|---|
| Base episodes, F40 at 12 | 24 | 24 | 96 |
| Single forks, per episode: 66 gates (22 each), 44 accept turn (30 accept bits, 14 priority swaps), 30 routing, 5 fund order, 5 replenish | 24 × 150 | 3,600 | 7,200 |
| Null forks, 2% | | 72 | 144 |
| Coordinated moves | 24 × 15 | 360 | 720 |
| Second future: 40% of the gate, accept-turn and routing forks, both branches | 1,344 forks | 2,688 | 5,376 |
| Training-policy subsample: 3% of the single forks, 2 paired draws, both branches | 108 forks | 432 | 864 |
| Control start at 12: 12 base episodes, 66 gate forks each | | 804 | 1,632 |
| 42 producers: 3 base episodes, 40 forks each (gates and routing) | | 123 | 2,520 |
| **Total** | | | **≈ 18,550 (5.2 CPU-h)** |

On 16 workers that is about 19 minutes of wall time plus setup: about 6.2 billed vCPU-h.

Second-future forks per reading class at these sizes: `gates` 634, `accept_turn` 422, `routing` 288.

## The size rule (frozen in the pre-registration before the timing seed)

1. Compute the billed estimate from the timing seed's measured costs at the default sizes.
2. The audit may spend: tranche − billed so far. Its estimate must be ≤ that amount / 1.5.
3. If it is not, cut in this order until it fits:
   1. the training-policy subsample;
   2. the fund-order and replenish forks;
   3. the 42-producer sample;
   4. the coordinated moves, down to 24 × 8;
   5. one common factor on the single forks and their second-future share.
4. Never cut: the null forks, the control start, the second future.
At the assumed rates, with 1.0 vCPU-h billed before the audit, the limit is 6.0 and the default sizes estimate
6.2, so the first cut (the training-policy subsample) already applies.

5. **Floor:** each reading class keeps ≥ 250 second-future forks. If step 3 cannot hold the floor, the audit
   does not run and the implementer reports the shortfall and the cost of the default sizes to the user.
