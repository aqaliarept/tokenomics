# Supervisor decisions: add-credit-horizon-test

- 2026-11-27, task 1.1 → 1.3 (reward scale on fresh world-episodes). EXP-0110's `calibration.json` `bar` covers
  only its own 150 world-episodes, so `unit_scale = horizon / bar[world|episode]` has no value on the fresh
  episodes D2 / D6 require. Decision: on a world-episode without a recorded bar, use the mean of that world's
  recorded bars in the same `calibration.json`; a real run refuses a world with no recorded bar. Why: it keeps
  the per-seed weight on EXP-0110's normalisation (closest to how E3 was read in EXP-0130), costs no extra
  episodes and adds no new policy path. It is a positive constant within a seed, so it rescales a seed's weight in
  the mean gradient and the training-reward column, never consumer units or a seed's own direction. Recorded in
  the pre-registration (task 1.5).
- 2026-11-27, task 1.1 (exploration RNG stream). Approved: the gradient set's exploration stream is
  `default_rng([PROJ_SEED, 24, sha256(world), episode, sibling])` instead of EXP-0130's
  `[PROJ_SEED, 44, episode, sibling]`. Why: the gradient set plays fresh world-episodes, so it needs its own
  stream; putting the world in the key stops two worlds that share an episode seed from sharing draws. It changes
  which draws are taken, not their distribution (the reviewer showed that with tag 44 and no world the module
  reproduces EXP-0130's episodes bit for bit). Task 1.5 freezes the key in pre-registration v24.
- 2026-11-27, task 1.3 (tempered subsample base). Approved: the tempered subsample gets its own tempered base arm
  on the same 48 episodes with paired draws (D6's "with paired draws" needs a tempered reference; Δ against the
  greedy deployed base would mix the temperature with the step). Its 48 episodes are in the estimate and are the
  first thing cut with the subsample under sizing.md's rule.
- 2026-11-27, task 1.4 (edge rules of the readings, before any data). Approved as written in notes/1.4.md:
  a void + arm drops out of P (P rests on the other + arm; both void → P undefined, no `aligned` for that
  direction, and it blocks `myopic_trap`); cut arms are shown `cut` and never enter a reading; both short
  contrasts reported, `horizon_matters` needs contrast > 0 and ≥ 2 SE; `aligned` additionally needs P > 0 (so a
  step that changed nothing, P = SE = 0, cannot pass "P ≥ 3 SE"); deaths and run-down counted as episodes over
  the episodes the arm shares with the base, on the + arms P uses; `underpowered` = `flat` with the larger short
  SE > 8 units. Part A's null is computed on SVD-reduced gradients (48 × 48), which keeps every cosine; approved as
  a change of form only, conditional on the reviewer confirming `m6_power.detection`'s null depends on the data
  only through inner products. All frozen in pre-registration v24 (task 1.5).
- 2026-11-27, task 3.1 (pod shape and stop). The run uses the largest secure cpu5c pod available in EUR-IS-1:
  32 vCPU first; if 32 is out of stock after a few create attempts, 16 vCPU with `--workers 16`. The hard stop
  stays in vCPU-h (`sizes.json` `stop_vcpu_h` = 26.91), so the wall stop is 26.91 / vCPU hours from pod
  creation; the frozen 32-worker figure in v24 only feeds the billing estimate, which is per vCPU-h and roughly
  shape-independent. No re-freeze. If the stop is hit before the run completes, the watchdog pulls and stops;
  the partial run is not resumed without a supervisor decision (only 30 − 0.22 − 26.91 = 2.87 vCPU-h would be
  left in the tranche).
- 2026-11-27, task 4.1 (D12 vs the spec "A post-hoc analysis motivates and never decides"; before any check data).
  Option (b): the deciding reading uses fresh data only. `perturbation_gain` = mean R over the 4 new random
  directions (k = 1..4) ≥ 3 SE, R > 0, and ≥ 3 of the 4 with P > 0; else `no_general_gain` naming the failed
  clause. k = 0 (EXP-0134) and the contrast D = P(g0.5) − R are reported, never deciding: both re-use rows the
  post-hoc comparison already used. A pilot that wants to cite "gradient beats random" needs that contrast on fresh
  evaluation episodes. Also approved: R > 0 clause, no registered cut (exit 3 over the limit), the check's own
  sizes.json, calibration costed at 42.6 s, flip ON / OFF on the calibration set for all directions plus deployed
  flips for the 4 new ones (descriptive).
- 2026-11-27, task 4.1 review (D12 amendment, before any check data). Approved: the re-played base is compared with
  EXP-0134's rows on `REF_SIGNATURE` = `ZERO_SIGNATURE` without `actions_digest` (a hash of raw float32 action
  bytes, which differs across hosts / torch builds for an identical episode: EXP-0134's first evaluation episode
  re-played locally differs from the pod row only there). `params_digest`, the rewards / fill / demand / shock
  digests and every outcome stay in the guard. The zero-step arm keeps the full `ZERO_SIGNATURE` (same machine).
  A preflight plays the first evaluation episode's base beside the calibrations and refuses (exit 2) on a
  `REF_SIGNATURE` difference before any evaluation episode.
- 2026-11-27, group 5 (fresh contrast, D13; before any data). Design: gates only; arms = base, g0.5 (EXP-0134's unit
  direction and calibrated ε, no re-estimation) and the 5 random directions k = 0..4 (EXP-0134 / EXP-0135 directions
  and calibrated ε) at + KL 0.1 and + 0.3, on 192 fresh evaluation world-episodes of train-split worlds under a new
  stage name, collision-checked against every earlier stage incl. this change's gradient, evaluation and timing lists.
  Deciding reading (v26, frozen before data): D = P(g0.5) − R5 per episode (R5 = mean P over k = 0..4), SE over
  episodes; `gradient_beats_random` iff D > 0, D ≥ 3 SE, g0.5's P exceeds each of the 5 random directions' P (rank
  clause: guards against the direction-sampling spread, SD 31.6 in EXP-0135), and at g0.5's + arms deaths and
  run-down are not above the base's; `gradient_below_random` iff D ≤ −3 SE; else `gradient_equals_random` naming
  the failed clause. Reported: P(g0.5) and each random P vs base, run-down shares, flips, clustered SE, drop-1/2.
  Leads to: beats → a short-horizon gates pilot may be proposed (D11: 42 producers after a power check);
  equals / below → the gradient has no unit edge over random at these steps; its run-down relief is recorded;
  no gates pilot at 12.
  Tranche: raised from 30 to 40 vCPU-h under the user's 100 vCPU-h/day authority (estimate ~10 vCPU-h from
  EXP-0134 / EXP-0135 measured costs, stop min(1.5 × estimate, tranche left)).
