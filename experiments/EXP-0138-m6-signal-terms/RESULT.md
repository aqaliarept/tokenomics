# EXP-0138: M6 signal by reward term (add-signal-by-term)

Change `add-signal-by-term`, tasks 2.1 (timing seed + size) and 3.1 (the diagnostic). Pre-registration v28
`1637d2a74ee9558791a026ac507931d56c6c4697f42022f578c83a60ed218cc4`, run code `8d662ff8` (clean,
`--verify-source-commit`). Policy F40 + v15 turn heads (EXP-0126 `models.pt` `c62a3ce8…`, EXP-0110
`start_models.pt` `697d94c0…`), 12 producers, horizon 100. Nothing was trained and no policy was stepped.

**Reading: `units_signal` = `none` for both head families.** Neither the investment gates nor input buying has a
reproducible gradient for consumer units, under any credit rule, at any discount tested. The consistency check
against EXP-0134 holds. The run is `valid`, and `--mode recompute` gives MATCH.

## In plain English

**What was asked.** The training reward of F40 has three parts:
- consumer units delivered (a bonus);
- a run-down penalty (producers whose capacity sinks below a line);
- a starvation penalty (consumers left without orders filled).

EXP-0134 showed that the gates' gradient of the whole reward points the same way across independent episodes
over short horizons. A *gradient* here is the direction in which the policy's parameters would have to move to
raise the reward. This run asked three things of that gradient, separately for the investment gates and for
input buying (how much of its inputs a producer buys):
1. Is there a reproducible gradient for **consumer units alone**, and not only for the penalties?
2. Does it point **with or against** the run-down gradient?
3. Is it found with **less noise** if each producer is credited only its own part of the reward (`own`), or its
   own part plus its recipe neighbours' (`k1`), instead of the whole economy's (`team`)?

**How.** Two sets of episodes were played, 96 fresh world-episodes × 4 siblings each:
- In set G only the gates explored (random gate choices at the v9 temperatures), and the gates' gradient was
  measured.
- In set R only input buying explored (noise on the bought fraction), and input buying's gradient was measured.

The siblings share a world and its demand and differ only in the exploration. That makes it possible to estimate,
per world-episode, the direction each reward term favours. Each term was read under three credit rules and four
discounts. A discount γ sets how many cycles of the future a decision is credited for: γ 0.5 ≈ 2, γ 0.8 ≈ 5,
γ 0.95 ≈ 20, γ 0.99 ≈ 100.

A gradient is called **reproducible** when two random halves of the 96 world-episodes give mean directions that
agree, measured by their cosine, more than pure noise would. The test is the median over 2,000 random splits,
compared with the 95th percentile of a zero-signal null (the 99th for question 1, which looks at nine cells).
**Seeds needed** is how many world-episodes per half would detect the gradient 80% of the time.

**What was found.**
- **Gates.**
  - The consumer-units gradient is not reproducible anywhere. Under `team` credit the split-half cosine is −0.11,
    −0.01, 0.20 and 0.04 at γ 0.5 / 0.8 / 0.95 / 0.99, against a 99th percentile of noise of 0.60–0.75. `own` and
    `k1` do not find it either: the best is 0.61 under `own` at γ 0.5, against 0.87.
  - The run-down gradient is very reproducible: cosine 0.98 / 0.98 / 0.91 / 0.67. 12 world-episodes per half
    would detect it at γ 0.5 / 0.8 / 0.95, and 96 at γ 0.99.
  - The gates' whole-reward gradient is almost entirely the run-down gradient. Measured as the projection share,
    run-down carries 97% of it at γ 0.5, 92% at 0.8 and 76% at 0.95. Consumer units carry 2% / 5% / 18%, and that
    part is not reproducible. The γ 0.99 shares (units 0.38, run-down 0.54) carry no meaning, because the whole
    reward's mean gradient is not reproducible there (cosine 0.02, debiased norm 0).
  - In words: what RL followed for the gates is run-down relief. No consumer-units direction can be told apart
    from noise.
  - **Size of what could have been missed.** The reviewer computed (`m6_power.detection`'s construction at 48 per
    half, 80% power; script
    `/srv/research/tokenomics/openspec/changes/add-signal-by-term/notes/3.1-detectable.py`) the smallest
    consumer-units gradient this test would have found:
    - `team`: 21 (q95) / 28 (q99) in projected norm at γ 0.5, 28 / 37 at 0.8, 65 / 86 at 0.95;
    - `own` γ 0.5: 29 / 38; `k1` γ 0.5: 25 / 36.
    The gates' run-down gradient has norm 71–81 in the same space. So the gates' `none` means: **no units gradient
    larger than about 0.4× run-down's at γ 0.5 (q99), about 0.5× at γ 0.8, and about run-down's own size at
    γ 0.95.** A smaller one is not excluded. For scale, units under `own` at γ 0.5 has a positive debiased norm
    (10.4) that would need 384 world-episodes per half, about 8× this run.
- **Input buying.**
  - No gradient is reproducible at all: not consumer units, not run-down, not starvation, not the whole reward,
    under any rule or discount. The highest split-half cosine is 0.52 (starvation at γ 0.8), against a 95th
    percentile of 0.86.
  - Size of what could have been missed (same construction and script): units under `team` 254 (q95) / 370 (q99) at γ 0.5,
    under `own` 90 / 143. Set R scores only the replenish head's parameters (`replenish_only`), and set G the
    trunk and gates (`gates_only`), each with its own projection. So input buying's norms cannot be compared with
    the gates', and the bound is stated within set R. Set R has no reproducible cell to scale it against.
  - EXP-0127 read the whole producer gradient as `absent` (every head exploring at once, reward with λ / 4, 24
    seeds; E3 would have needed 192 seeds per half, and replenish noise held 81% of the squared producer score).
    It had no discount sweep. Here input buying explored alone, at four discounts, and nothing was reproducible
    either.
- **The two follow-up questions.**
  - Whether consumer units point with or against run-down (question 2) is `undefined` for both families,
    because consumer units are never reproducible.
  - Local credit (question 3) reads `no_help` in every deciding cell, but for the gates' run-down the test could
    not show help at its discount:
    - For consumer units, `own` and `k1` have no discount at which to compare, because consumer units are never
      reproducible under `team`.
    - For the gates' run-down at the pre-registered γ 0.5, `own` and `k1` give the same direction as `team`
      (cosine 0.997 / 0.999). But `team` already needs only 12 world-episodes per half, the grid's minimum, so
      "half of team's" (6) is not on the grid. Off the grid (the reviewer's power run, n = 2…12) `team`, `own`,
      `k1` and `k1i` all reach 80% power at 3 per half, so the answer would not change: at γ 0.5 local credit
      does not cut the seeds needed.
    - Reported only, not deciding: at longer discounts `own` cuts run-down noise sharply. At γ 0.99 `own` needs
      12 per half against `team`'s 96 (off grid 6 vs 96; noise RMS 140 vs 424). At γ 0.95 off grid 3 vs 12.

**What changes because of it (design.md D7).** Neither head shows a short-horizon signal for deliveries above the
sizes this run could detect (above). Under D7,
RL for consumer units from this policy is closed at 12 producers for that reason. What remains is world design
(for example the order TTL), and that is the user's decision. No positive reading means no direction-test
proposal. D7 sends a positive reading to a direction-test *proposal*, never to training, and nothing here
qualifies. This run trained nothing.

**Caveat on input buying's exploration.** The noise σ_r = 0.42329 was frozen in v28 from EXP-0127's offline
calibration (target: a mean change of 0.02 in the bought fraction). On these 96 world-episodes it realised 0.0148
(median per episode 0.0146; 77 of 384 episodes below 0.01; range 0.003–0.026). The timing seed had realised
0.0199. That is 74% of the target. Only 97,250 of the 460,800 scored set-R decisions (21.1%) changed the
purchase the env actually made (timing seed 1,546 of 4,800, 32.2%), yet every decision's score enters the
estimate. The reading is taken as pre-registered. Input buying's `none` is a statement at that exploration size,
with the detectable sizes above.

## Readings (reading.json, deciding)

| family (set) | units_signal | terms_relation | local_credit units / own | units / k1 | rundown / own | rundown / k1 |
|---|---|---|---|---|---|---|
| gates (G) | **none**: no `team`, `own` or `k1` cell passes q99 at γ 0.5 / 0.8 / 0.95 | **undefined**, case `never_reproducible` (units never reproducible under `team`; run-down reproducible at all four γ) | no_help (`no_discount`) | no_help (`no_discount`) | no_help (`seeds_needed_not_half_of_team`): γ 0.5, cos with team 0.997 [0.990, 0.998], seeds 12 vs team 12 | no_help (`seeds_needed_not_half_of_team`): γ 0.5, cos 0.999 [0.997, 0.999], seeds 12 vs 12 |
| input buying (R) | **none**: no cell passes | **undefined**, case `never_reproducible` (neither units nor run-down reproducible under `team` at any γ) | no_help (`no_discount`) | no_help (`no_discount`) | no_help (`no_discount`) | no_help (`no_discount`) |

Reported only (`k1i`, recipe + investment neighbours): gates run-down `no_help` (seeds 12 vs 12; cos 0.9997
[0.9987, 0.9997]); every other `k1i` cell `no_help` (`no_discount`).

## Consistency check against EXP-0134

The gates' whole-reward (`phi`) gradient under `team` credit had to be reproducible at γ 0.5 and 0.8, as in
EXP-0134. **It holds.**

| γ | EXP-0134 (full parameter space, 48 seeds) | EXP-0138 (256-direction projection, 96 seeds) | null q95 here |
|---|---|---|---|
| 0.5 | 0.83, reproducible | 0.930, reproducible | 0.476 |
| 0.8 | 0.71, reproducible | 0.874, reproducible | 0.509 |
| 0.95 | not tested | 0.557, reproducible (barely) | 0.518 |
| 0.99 | 0.34, not detectable | 0.023, not reproducible | 0.559 |

The higher cosines are expected from twice the seeds. The 256-direction projection preserves cosines
approximately (design.md, Context).

## Every cell

How to read the table:
- **median cos**: the median split-half cosine.
- **null q95 / q99**: the zero-signal null at 48 per half.
- **noise RMS** and **mean norm (debiased)**: in the projected score space. A debiased norm of 0 means the mean is
  indistinguishable from noise.
- **seeds needed / half**: the smallest count on the grid 12 … 384 with 80% power. "—" means none on the grid
  (either the debiased norm is 0, or more than 384 per half would be needed).

### Gates (set G, 96 world-episodes)

| term | rule | γ | median cos | null q95 | null q99 | reproducible | noise RMS | mean norm (debiased) | seeds needed / half |
|---|---|---|---|---|---|---|---|---|---|
| units | team | 0.5 | -0.113 | 0.497 | 0.627 | False | 119.109 | 0.000 | — |
| units | team | 0.8 | -0.008 | 0.472 | 0.598 | False | 157.644 | 0.000 | — |
| units | team | 0.95 | 0.195 | 0.534 | 0.673 | False | 331.558 | 18.400 | — |
| units | team | 0.99 | 0.036 | 0.605 | 0.750 | False | 685.350 | 0.000 | — |
| units | own | 0.5 | 0.608 | 0.747 | 0.869 | False | 92.412 | 10.413 | 384 |
| units | own | 0.8 | 0.437 | 0.706 | 0.821 | False | 126.973 | 10.517 | — |
| units | own | 0.95 | 0.143 | 0.647 | 0.807 | False | 247.093 | 5.180 | — |
| units | own | 0.99 | 0.173 | 0.617 | 0.785 | False | 483.027 | 21.724 | — |
| units | k1 | 0.5 | 0.340 | 0.579 | 0.741 | False | 116.687 | 9.292 | 384 |
| units | k1 | 0.8 | 0.259 | 0.570 | 0.736 | False | 157.297 | 9.577 | — |
| units | k1 | 0.95 | 0.205 | 0.495 | 0.658 | False | 310.061 | 18.361 | — |
| units | k1 | 0.99 | 0.208 | 0.496 | 0.640 | False | 607.426 | 39.824 | 384 |
| units | k1i (reported) | 0.5 | 0.294 | 0.557 | 0.729 | False | 121.402 | 8.900 | 384 |
| units | k1i (reported) | 0.8 | 0.244 | 0.539 | 0.693 | False | 163.663 | 10.223 | — |
| units | k1i (reported) | 0.95 | 0.281 | 0.471 | 0.631 | False | 322.789 | 25.155 | 384 |
| units | k1i (reported) | 0.99 | 0.289 | 0.475 | 0.623 | False | 632.545 | 52.669 | 384 |
| rundown | team | 0.5 | 0.984 | 0.571 | 0.739 | True | 69.495 | 71.004 | 12 |
| rundown | team | 0.8 | 0.976 | 0.524 | 0.684 | True | 90.723 | 75.211 | 12 |
| rundown | team | 0.95 | 0.911 | 0.525 | 0.674 | True | 191.671 | 81.191 | 12 |
| rundown | team | 0.99 | 0.672 | 0.552 | 0.710 | True | 423.761 | 79.103 | 96 |
| rundown | own | 0.5 | 0.991 | 0.739 | 0.875 | True | 55.518 | 71.013 | 12 |
| rundown | own | 0.8 | 0.990 | 0.679 | 0.818 | True | 62.138 | 75.373 | 12 |
| rundown | own | 0.95 | 0.985 | 0.565 | 0.713 | True | 78.925 | 79.984 | 12 |
| rundown | own | 0.99 | 0.958 | 0.552 | 0.692 | True | 139.705 | 87.395 | 12 |
| rundown | k1 | 0.5 | 0.988 | 0.622 | 0.785 | True | 63.608 | 71.597 | 12 |
| rundown | k1 | 0.8 | 0.983 | 0.590 | 0.726 | True | 78.254 | 76.631 | 12 |
| rundown | k1 | 0.95 | 0.954 | 0.517 | 0.665 | True | 139.598 | 84.277 | 12 |
| rundown | k1 | 0.99 | 0.860 | 0.520 | 0.702 | True | 287.416 | 95.557 | 24 |
| rundown | k1i (reported) | 0.5 | 0.985 | 0.601 | 0.762 | True | 67.808 | 71.297 | 12 |
| rundown | k1i (reported) | 0.8 | 0.980 | 0.552 | 0.713 | True | 84.629 | 75.312 | 12 |
| rundown | k1i (reported) | 0.95 | 0.939 | 0.482 | 0.647 | True | 156.206 | 81.064 | 12 |
| rundown | k1i (reported) | 0.99 | 0.801 | 0.518 | 0.661 | True | 325.076 | 86.238 | 24 |
| starving | team | 0.5 | -0.019 | 0.608 | 0.760 | False | 49.363 | 0.000 | — |
| starving | team | 0.8 | 0.023 | 0.603 | 0.739 | False | 109.827 | 0.000 | — |
| starving | team | 0.95 | -0.155 | 0.612 | 0.768 | False | 333.487 | 0.000 | — |
| starving | team | 0.99 | -0.468 | 0.642 | 0.776 | False | 757.466 | 0.000 | — |
| phi | team | 0.5 | 0.930 | 0.476 | 0.607 | True | 147.438 | 71.438 | 12 |
| phi | team | 0.8 | 0.874 | 0.509 | 0.657 | True | 221.660 | 77.143 | 12 |
| phi | team | 0.95 | 0.557 | 0.518 | 0.680 | True | 556.984 | 81.481 | 96 |
| phi | team | 0.99 | 0.023 | 0.559 | 0.713 | False | 1261.057 | 0.000 | — |

Share of the whole reward's gradient (team) by term. The projection share is ⟨g_term, g_Φ⟩ / |g_Φ|²; the norm
ratio |g_term| / |g_Φ| is in brackets. The γ 0.99 row carries no meaning: Φ's mean gradient is not
reproducible there (debiased norm 0):

| γ | units | rundown | starving |
|---|---|---|---|
| 0.5 | 0.022 (0.14) | 0.965 (0.98) | 0.013 (0.06) |
| 0.8 | 0.050 (0.19) | 0.920 (0.94) | 0.031 (0.13) |
| 0.95 | 0.182 (0.39) | 0.758 (0.84) | 0.060 (0.27) |
| 0.99 | 0.381 (0.56) | 0.545 (0.73) | 0.074 (0.36) |

### Input buying (set R, 96 world-episodes)

| term | rule | γ | median cos | null q95 | null q99 | reproducible | noise RMS | mean norm (debiased) | seeds needed / half |
|---|---|---|---|---|---|---|---|---|---|
| units | team | 0.5 | -0.398 | 0.810 | 0.906 | False | 617.705 | 0.000 | — |
| units | team | 0.8 | 0.095 | 0.769 | 0.890 | False | 793.961 | 0.000 | — |
| units | team | 0.95 | 0.153 | 0.748 | 0.879 | False | 1561.549 | 21.198 | — |
| units | team | 0.99 | -0.043 | 0.766 | 0.889 | False | 3271.470 | 0.000 | — |
| units | own | 0.5 | 0.312 | 0.744 | 0.865 | False | 288.190 | 18.796 | — |
| units | own | 0.8 | 0.421 | 0.769 | 0.888 | False | 484.844 | 42.030 | — |
| units | own | 0.95 | 0.394 | 0.803 | 0.913 | False | 1279.406 | 83.704 | — |
| units | own | 0.99 | 0.118 | 0.832 | 0.922 | False | 2754.475 | 0.000 | — |
| units | k1 | 0.5 | -0.597 | 0.844 | 0.927 | False | 603.464 | 0.000 | — |
| units | k1 | 0.8 | -0.035 | 0.800 | 0.910 | False | 810.378 | 0.000 | — |
| units | k1 | 0.95 | 0.431 | 0.809 | 0.915 | False | 1738.173 | 148.189 | — |
| units | k1 | 0.99 | 0.299 | 0.802 | 0.905 | False | 3701.657 | 186.978 | — |
| units | k1i (reported) | 0.5 | -0.610 | 0.829 | 0.925 | False | 603.464 | 0.000 | — |
| units | k1i (reported) | 0.8 | -0.044 | 0.785 | 0.903 | False | 810.378 | 0.000 | — |
| units | k1i (reported) | 0.95 | 0.447 | 0.803 | 0.899 | False | 1738.173 | 148.189 | — |
| units | k1i (reported) | 0.99 | 0.299 | 0.791 | 0.920 | False | 3701.657 | 186.978 | — |
| rundown | team | 0.5 | -0.691 | 0.853 | 0.942 | False | 234.474 | 0.000 | — |
| rundown | team | 0.8 | -0.796 | 0.830 | 0.917 | False | 365.508 | 0.000 | — |
| rundown | team | 0.95 | -0.523 | 0.817 | 0.917 | False | 792.915 | 0.000 | — |
| rundown | team | 0.99 | -0.402 | 0.861 | 0.936 | False | 1651.792 | 0.000 | — |
| rundown | own | 0.5 | 0.198 | 0.830 | 0.923 | False | 68.907 | 1.723 | — |
| rundown | own | 0.8 | 0.292 | 0.800 | 0.903 | False | 112.052 | 6.170 | — |
| rundown | own | 0.95 | -0.164 | 0.802 | 0.917 | False | 279.598 | 0.000 | — |
| rundown | own | 0.99 | -0.357 | 0.775 | 0.901 | False | 527.639 | 0.000 | — |
| rundown | k1 | 0.5 | -0.465 | 0.821 | 0.930 | False | 173.329 | 0.000 | — |
| rundown | k1 | 0.8 | -0.719 | 0.843 | 0.929 | False | 280.937 | 0.000 | — |
| rundown | k1 | 0.95 | -0.453 | 0.812 | 0.929 | False | 642.943 | 0.000 | — |
| rundown | k1 | 0.99 | -0.298 | 0.797 | 0.916 | False | 1340.597 | 0.000 | — |
| rundown | k1i (reported) | 0.5 | 0.034 | 0.818 | 0.922 | False | 181.825 | 0.000 | — |
| rundown | k1i (reported) | 0.8 | -0.489 | 0.829 | 0.923 | False | 289.927 | 0.000 | — |
| rundown | k1i (reported) | 0.95 | -0.422 | 0.817 | 0.898 | False | 665.506 | 0.000 | — |
| rundown | k1i (reported) | 0.99 | -0.334 | 0.821 | 0.917 | False | 1411.928 | 0.000 | — |
| starving | team | 0.5 | 0.517 | 0.874 | 0.949 | False | 235.162 | 17.031 | — |
| starving | team | 0.8 | 0.524 | 0.856 | 0.941 | False | 538.929 | 39.117 | — |
| starving | team | 0.95 | 0.345 | 0.879 | 0.951 | False | 1663.230 | 62.097 | — |
| starving | team | 0.99 | 0.048 | 0.863 | 0.944 | False | 3868.630 | 0.000 | — |
| phi | team | 0.5 | -0.353 | 0.820 | 0.919 | False | 684.455 | 0.000 | — |
| phi | team | 0.8 | -0.203 | 0.786 | 0.908 | False | 1028.690 | 0.000 | — |
| phi | team | 0.95 | 0.169 | 0.795 | 0.920 | False | 2468.671 | 26.401 | — |
| phi | team | 0.99 | -0.014 | 0.820 | 0.915 | False | 5528.109 | 0.000 | — |

The term shares of the whole reward's mean gradient are reported but carry no meaning here: the mean gradient
itself is noise. Units / run-down / starving: γ 0.5 0.555 / 0.047 / 0.398; γ 0.8 0.604 / 0.045 / 0.351; γ 0.95
0.428 / 0.081 / 0.490; γ 0.99 0.333 / 0.127 / 0.540.

## Deaths and exploration as realised

| set | rows | deaths | decisions | exploration realised | deployed check | consumer units / episode |
|---|---:|---:|---:|---|---|---:|
| G | 384 | 0 | 460,800 | gate flip rate 3.70% (51,157 gate bits of 1,382,400) | `input_differs` 0 (max raw 9.5e-07, one float32 ulp) | 3,898.9 |
| R | 384 | 0 | 460,800 | mean \|Δ bought fraction\| 0.0148 over 992,000 replenish input rows (97,250 of 460,800 decisions, 21.1%, changed the purchase made) | `gate_differs` 0 | 3,897.4 |

The timing seed (task 2.1) had a gate flip rate of 3.88% and |Δfrac| 0.0199.

## Verification

- `--mode recompute --out-dir experiments/EXP-0138-m6-signal-terms/artifacts`: **MATCH (valid)**, exit 0, 40 s
  locally, after the pod had stopped.
- `reading.json` and `spec.json`: `status: valid`, `problems: []`, 768 rows (96 × 4 × 2), `dry_run: false`,
  prereg = pin, source commit `8d662ff8…`. Each family has one `units_signal`, one `terms_relation`, and a
  `local_credit` per term (units, rundown) and rule (own, k1).
- Term sums (D8): checked by the driver (status valid) and again here from `rows.jsonl`, over 76,800
  sibling-cycles:
  - the sum of the producers' own consumer units equals the team's exactly;
  - the sum of the producers' own run-down terms equals the team's within 4.4e-16 (`math.fsum`; the driver uses
    its own `fold_sum` exactly).
- No row is missing or doubled: 384 per set, one per (world-episode, sibling).
- Score files: 768 npz (922 MB) under `artifacts/local/scores/{G,R}/`, git-ignored. Their SHA-256s are in
  `artifacts/npz_sha256.txt` (`ccd4e335…`), and every row's `scores_sha256` is among them (768 / 768).
- Hashes: `reading.json` `2f1010a8…`, `rows.jsonl` `a4f6e49b…`, `spec.json` `95b64591…`, `plan.json` `9bafd1c7…`,
  `sizes.json` `81ac6d55…` (unchanged from 2.1).

## Run

- Pod `zkoau2ulgdumqq`, fresh `--create-pod`, secure cloud, cpu5c **16 vCPU**, `runpod/base:0.7.0-ubuntu2004`,
  EUR-IS-1, host 185.226.157.248 (not the bad host).
- Watchdog `podrun.py` with a hard stop of 1,435 s from creation (= `sizes.json` `stop_vcpu_h` 6.38) and
  `PERIODIC_PULL=300`. Trailing slashes were used on both sides; nothing was nested.
- Timeline (UTC):

| time | event |
|---|---|
| 10:48:36 | pod created |
| 10:48:48 | SSH up |
| 10:49:29 | job launched (setup 52 s) |
| 10:50:31 | first task started (the v28 check ran before it) |
| 11:04:12 | job exit 0 (`run_seconds` 860, readings included) |
| 11:04:27 | pulled |
| 11:04:28 | stopped and terminated |

- Two periodic pulls succeeded. `runpodctl pod list` afterwards: `[]`.
- **Billed 16 × 952 s = 4.23 vCPU-h** (estimate 4.25, stop 6.38). Tranche: 4.37 of 8 including the 2.1 timing.
- Per-episode cost on the pod: G 23.4 s, R 12.1 s. The scaled estimates were 17.8 and 13.1.
- Staged inputs `tokenomics/_pod_ckpts/signal_terms/` and `tokenomics/_pod_inputs/signal_terms/` were deleted
  after the run.

## Files

- `artifacts/reading.json`, `artifacts/spec.json`, `artifacts/plan.json`, `artifacts/rows.jsonl`,
  `artifacts/segments/{G,R}/`: from the pod.
- `artifacts/RESULT.md`: the driver's skeleton, left as written. This file is the record.
- `artifacts/sizes.json`, `artifacts/timing/`: task 2.1.
- `artifacts/launch_run.log`: the watchdog and launcher log, with the per-row lines removed.
- `artifacts/npz_sha256.txt`: score-file hashes. The score files themselves are under `artifacts/local/`,
  untracked.

## Conclusions

- **Gates.** `units_signal` `none`. The gates' training gradient follows run-down relief: run-down carries 97% of
  it at γ 0.5, and run-down is reproducible at every discount under every rule. Consumer units are not
  reproducible under `team`, `own` or `k1` at any γ: not detected above about 0.4× run-down's norm at γ 0.5
  (0.5× at 0.8, about 1× at 0.95). `terms_relation` is `undefined` (`never_reproducible`). `local_credit` reads
  `no_help` in every deciding cell. For consumer units there is no discount. For run-down at γ 0.5 the test
  could not show help: `team` sits at the grid's minimum of 12, and off the grid all rules reach 3 per half.
  Reported only: at γ 0.95 / 0.99 `own` needs far fewer seeds than `team` (3 vs 12, 6 vs 96 off grid).
- **Input buying.** `units_signal` `none`. Nothing is reproducible: no term, rule or discount, not even the whole
  reward. Units not detected above 254 / 370 (team, q95 / q99, γ 0.5) in set R's own projected norm. Read at a
  realised |Δfrac| of 0.0148 (74% of the 0.02 target), with 21% of scored decisions changing the purchase.
- **Consistency with EXP-0134** holds: Φ for the gates under `team` is reproducible at 0.5 and 0.8 (0.93 / 0.87),
  and not at 0.99.
- **D7.** `none` for both families: no short-horizon signal for deliveries was detected in either head, at the
  sizes above (D7 as pre-registered). RL for
  consumer units from F40 + v15 is closed at 12 producers for that reason. What remains is world design (the TTL),
  and that is the user's decision. No direction test is proposed. A positive reading would only have led to a
  direction-test proposal, never to training.
