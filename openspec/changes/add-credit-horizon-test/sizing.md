# Sizing

**Tranche: 30 vCPU-h** for the whole change, billed, setup included (raised to 40 for group 5: addendum 2). It is set under the user's authority of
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

## Addendum (2026-11-27): task 4.2, the random-direction check (design.md D12)

- **No new timing seed.** The costs are EXP-0134's measured per-item seconds (`artifacts/timing/timing.json`,
  SHA-256 `7690b8b1…`, pinned in v25), × its scale 1.0137: base episode 9.48 s, stepped gates episode 14.94 s
  (the zero step costed as one), gates calibration 14.53 s search + 2 × 14.04 s set build (the calibration set is
  sibling 0 of 2 gradient seeds, as in EXP-0134), setup 240 s, 32 workers.
- **Tranche left:** 30 − 15.46 billed = **14.54 vCPU-h**. Limit = 14.54 / 1.5 = **9.69 vCPU-h**.

| Part | Items | CPU-seconds (scaled) |
|---|---:|---:|
| Calibrations: 4 directions × 2 steps | 8 | 346 |
| Base re-played | 192 | 1,846 |
| Stepped arms: 4 directions × 2 steps × 192 | 1,536 | 23,264 |
| Zero step | 8 | 121 |
| Static flips (calibration set, 16 arms) | 1 task | ≈ 40, not in the estimate |
| **Total** | | **25,577 (7.10 CPU-h)** |

- Walls on 32 workers: calibrations 43 s (one round), evaluation 788 s, setup 240 s.
  **Estimate = (43 + 788 + 240) × 32 / 3600 = 9.53 vCPU-h** (fits the 9.69 limit).
- **Hard stop = min(1.5 × 9.53, 14.54) = 14.29 vCPU-h**, counted from pod creation (≈ 26.8 min wall at 32 vCPU).
- No cut is registered: an estimate above the limit means the check does not run (`--mode random-check-size`
  exit 3) and goes to the supervisor. EXP-0134's real setup was 53 s, not 240 s, so the billed cost is likely
  near 7.9 vCPU-h.
- After 4.2 the tranche keeps at least 30 − 15.46 − 14.29 = 0.25 vCPU-h, more by however much the run stays
  under its stop.

## Addendum 2 (2026-11-27): task 5.2, the fresh contrast (design.md D13)

- **Tranche raised from 30 to 40 vCPU-h** by the supervisor under the user's 100 vCPU-h/day authority
  (notes/supervisor-decisions.md, group 5). Billed so far 22.42 (ledger), so **40 − 22.42 = 17.58 vCPU-h** are left.
- **No new timing seed.** Per item the slower of the two references' measured mean row seconds, both on 32-vCPU
  pods with 32 workers (`eval_rows.jsonl`, SHA-256 pinned in v26; the costs are frozen in v26):

| Item | EXP-0134 | EXP-0135 | Costed (the slower) |
|---|---:|---:|---:|
| Base episode | 9.12 s | 8.11 s | 9.12 s |
| Gates stepped episode (every gates stepped row) | 13.81 s | 11.90 s | 13.81 s |
| Zero step | | | as a stepped episode |

| Part | Items | CPU-seconds |
|---|---:|---:|
| Base | 192 | 1,751 |
| Stepped arms: 6 directions × 2 steps × 192 | 2,304 | 31,825 |
| Zero step | 8 | 111 |
| **Total** | | **33,687 (9.36 CPU-h)** |

- No calibration and no gradient set (the ε and directions are the references'). Wall on 32 workers: evaluation
  1,053 s, setup 240 s (v24's figure; EXP-0134 / EXP-0135 measured 53 s / 71 s).
  **Estimate = (1,053 + 240) × 32 / 3600 = 11.49 vCPU-h.**
- **Limit = 17.58 / 1.5 = 11.72 vCPU-h**: the estimate fits.
- **Hard stop = min(1.5 × 11.49, 17.58) = 17.24 vCPU-h**, counted from pod creation (≈ 32.3 min wall at 32 vCPU).
- No cut is registered: an estimate above the limit means the contrast does not run (`--mode fresh-contrast-size`
  exit 3) and goes to the supervisor. At EXP-0135's measured rates and setup the billed cost would be about
  8.7 vCPU-h.
- After 5.2 the tranche keeps at least 40 − 22.42 − 17.24 = 0.34 vCPU-h, more by however much the run stays under
  its stop.
