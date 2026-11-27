# Design: add-credit-horizon-test

## Context

See proposal.md for the motivation and `probes/README.md` for the post-hoc numbers. What shapes the approach:

- **The policy** is M6's result: F40 + v15 turn heads
  (`/srv/research/tokenomics/experiments/EXP-0126-m6-turn-imitation-v15/artifacts/models.pt`) with EXP-0100's
  orderer, which samples by a keyed softmax draw also when deployed.
- **E3** scores each of 4 same-seed siblings by its per-cycle return-to-go against the mean of the other three.
  M6 read it at discount γ = 0.99.
- **Recorded score files cannot be reused.** They hold each decision's score projected onto 256 random
  directions, so they give no step in the model's parameters; and the post-hoc analysis has already read them.
- **Paired episodes are noisy.** Any change of policy that flips a decision re-rolls the rest of the episode: a
  single flip moves consumer units by about 72 RMS (EXP-0133). A PPO-sized step is expected to move the mean by
  a few units, so the test needs steps larger than one PPO step and about 200 paired episodes per arm.
- **Code that exists:** `m6_onpolicy.OnPolicy` records every producer decision with what
  `decision_logp` needs to recompute its log-probability; `m6_mappo.orderer_logp` does the same for the orderer;
  `m6_stage0.advantages` gives E3's advantages for any γ; `m6_stage0c.perturbed` / `eps_for` step a model along
  a direction and calibrate the step by mean per-decision KL (random directions only, today);
  `m6_onpolicy.deployed_policies` is the deployed path.

## Goals / Non-Goals

**Goals:**
- Confirm or refute, on fresh seeds, that E3's gradient is reproducible at a short credit horizon, for the
  gates and for the orderer.
- Decide per role whether a step along that gradient improves the whole episode.
- Leave per-seed full-parameter gradients on disk for later sizing.

**Non-Goals:**
- Training, a new estimator, a new policy, or any promoted checkpoint.
- The turn heads and replenish (with every producer head noisy the short-horizon signal is not visible;
  `probes/README.md`).
- 42 producers.
- Tuning γ. The test reads two short discounts fixed in advance.

## Decisions

### D1. One run, two readings, two roles
- **Part A, reproducibility:** is the short-horizon gradient the same on two halves of fresh seeds?
- **Part B, direction:** does a step along it change the full-episode outcome of the deployed policy?
- Roles: **gates** (F40's investment gates; replenish and the turn heads greedy and frozen, as EXP-0130) and
  **orderer** (EXP-0100's orderer, all its parameters).
- **Alternative rejected:** a short training pilot at a small γ. It confounds the direction's quality with the
  optimiser, the clip and the KL anchor, and costs more. The direction test asks one question.

### D2. The gradient set
- 48 fresh world-episodes × 4 siblings at 12 producers, exploring exactly as EXP-0130: gates tempered at the v9
  temperatures, the orderer's own draw, full λ with EXP-0110's calibration.
- Both roles' decisions are random in the same rollouts, so one rollout set serves both.
- Per seed s, role and γ ∈ {0.5, 0.8, 0.99}: g_s(γ) = (1 / 4) Σ_siblings Σ_decisions A_t(γ) · ∇ log π(a), in
  the role's full parameter space. A_t(γ) is E3's leave-one-out advantage on the γ-discounted return-to-go. The
  log-probability is recomputed at the unstepped weights, so this is the plain score-function gradient.
- The three discounts share the rollouts and the forward passes; only the advantage weights differ.
- Per-seed gradients are saved (npz), with every sibling's per-cycle rewards.
- **Why 0.5 and 0.8:** about 2 and 5 cycles of credit, the range in which a decision's effect is still
  predictable. γ = 0 is the most reproducible and the most short-sighted; 0.5 stands in for it. 0.99 is the
  objective's own discount and the control.

### D3. Part A reading
- Per role and γ: the median cosine between the mean gradients of two halves, over 2,000 random equal splits of
  the 48 seeds, against the 95th percentile of `m6_power.detection`'s zero-signal null at 24 seeds per half.
- `reproducible` if the median exceeds that percentile, else `not_reproducible`.

### D4. Directions
- Per role, four unit directions: the mean gradient at γ 0.5, at 0.8, at 0.99, and one seeded random direction
  (`m6_power.direction`).
- The random direction calibrates what a matched step in an arbitrary direction does. The γ 0.99 direction
  shows what the long-horizon estimate gives at this sample size.

### D5. Matched steps
- For each direction, the step ε is found by bisection (as `m6_stage0c.eps_for`) so that the mean per-decision
  KL between the unstepped and the stepped policy, on a calibration set of the start's decisions, equals the
  target: **0.1 and 0.3 on the + side, 0.3 on the − side**. Tolerance 5%. A direction that reaches the search
  bound is void at that step.
- Gates: `m6_onpolicy.decision_kl` under the training temperatures. Orderer: the KL of its routing softmax.
- **Why larger than a PPO step (0.01):** the expected gain of one PPO step is far below the paired noise. A
  line search along a fixed direction at 10 and 30 times that policy change is what 192 episodes can resolve.
- **Why KL and not parameter norm:** a gradient direction changes decisions at a far smaller norm than a random
  one, so equal norms would compare unequal policy changes.

### D6. The evaluation set
- 192 fresh world-episodes on train-split worlds, under a stage name of their own; the gradient set uses
  another. A real run checks both against each other and against every earlier M6 stage, as
  `m6_final_read.seed_problems` does.
- Every arm plays `m6_onpolicy.deployed_policies`: producer heads greedy, the orderer's keyed draw with the same
  draw key in every arm.
- Arms: the unstepped base; per role and direction, + at KL 0.1, + at 0.3 and − at 0.3 (24 arms); and one
  zero-step arm per role on 8 episodes, which must reproduce the base exactly.
- Per arm and episode: consumer units, the training reward, death, the end capacity ratio and the run-down and
  starvation flags (side-effect parameters v2), and the share of greedy decisions that differ from the base.
- **Reported subsample:** the tempered training policy at + KL 0.3 on 48 episodes, with paired draws. It shows
  whether the objective the gradient belongs to moved, when the deployed policy did not.

### D7. Statistics
- Δ_e = units of the stepped arm − units of the base, per episode e.
- **P** (per direction) = the mean over episodes of the average of Δ_e at + 0.1 and + 0.3. Its standard error
  is taken over episodes, after averaging the two steps inside each episode.
- Reported: each arm's mean Δ; the slope [Δ(+0.3) − Δ(−0.3)] / 2; the contrast P(short) − P(0.99), paired by
  episode (`horizon_matters` when it is ≥ 2 SE); the same on the training reward.

### D8. Part B reading, per role

| Reading | Rule |
|---|---|
| `aligned` | P ≥ 3 SE for γ 0.8 or γ 0.5, and at that direction's + arms deaths are not above the base's and the run-down share is not above the base's |
| `myopic_trap` | P < 0 for both short discounts, and P ≤ −3 SE for at least one |
| `flat` | anything else; if only a side-effect clause failed, the result names it |

- **Why 3 SE:** two short discounts are two looks. At 3 SE each, a false `aligned` stays under 0.3%.
- **What it can resolve:** with 192 episodes and 72 units of paired noise, one SE is about 4 to 5 units, so
  3 SE is 11 to 16 units, 0.3–0.4% of an episode.
- **How Part A enters:** it does not change the reading. `flat` with a `reproducible` gradient means "real, and
  it does not convert at these steps"; `flat` with `not_reproducible` means the post-hoc finding did not
  replicate.
- These are the defaults; the pre-registration freezes them. A change before data goes to the user.

### D9. Validity guards
- The zero-step arms equal the base exactly, or the run is `invalid` (exit 2).
- A real run refuses without the pre-registration pin, the checkpoint SHA-256s, a 40-hex source commit, or with
  a world outside the train split, or with an overlap between the two sets.
- Segments are saved and pulled as they finish; the run resumes; `--mode recompute` rebuilds the readings from
  the pulled rows.
- No checkpoint is written to a place a later run could load as a candidate.

### D10. Where things live
- Driver `tokenomics/tokenomics/train/m6_credit_horizon.py`, tests `tokenomics/tests/test_m6_credit_horizon.py`,
  pre-registration `tokenomics/tokenomics/train/registry/m6_prereg_v24.json`.
- Sizes, the size rule and the tranche are in sizing.md; decisions and the ledger in `notes/`.

### D11. What each outcome leads to (not tasked)
- **`aligned` for the gates:** a proposal for a short-horizon E3 pilot. Its best use is where RL has not run
  (42 producers, after a power check there), because from F40 at 12 the remaining gradient is 28–58% of the one
  that earned +230 units.
- **`aligned` for the orderer:** the first usable learning signal for the role; a proposal to train it.
- **`myopic_trap`:** short-horizon credit is closed for that role, and DIAGNOSTICS 40 gains the mechanism.
- **`flat`:** RL of that role from this policy at 12 producers stays closed, now also at short horizons.
- In every case the independent read of F40 + v15 on fresh worlds at 12 and 42 producers remains open; it is
  not part of this change.

### D12. Random-direction check (added 2026-11-27, after EXP-0134; the user's choice)
- **Question.** EXP-0134 read the gates `aligned` (P +33.2 ± 11.0 along γ 0.5), but its single random gates
  direction (k = 0) gained +40.4 ± 12.8, and post hoc the gradient has no unit edge over random (−7.2 ± 9.4). Does a
  KL-matched random step of F40's gates gain consumer units in general, or was k = 0 one lucky draw? And does the
  γ 0.5 gradient beat the random average?
- **Arms.** The gates role only.
  - Random directions k = 1, 2, 3, 4: `m6_power.direction`, the same rule and seed formula as k = 0 in v24 (seed
    7000 + 100·index + k, `'producer'`).
  - Each KL-matched at + 0.1 and + 0.3 with v24's bisection, calibration set, tolerance and void rules: 8 new arms.
  - On the same 192 evaluation world-episodes as EXP-0134, with the same draw key.
  - The base re-played on all 192, and one zero-step arm on 8 episodes.
- **Pairing and reproduction guard.**
  - Every re-played base row must equal EXP-0134's base row exactly on `REF_SIGNATURE`: the zero-step
    signature (`ZERO_SIGNATURE`) without `actions_digest`. That digest hashes raw float32 action bytes, which can
    differ across hosts and torch builds on an identical episode (review of task 4.1: EXP-0134's first base,
    re-played locally, matched every other field). The zero-step arm, compared on the same machine, must equal
    the re-played base on the full `ZERO_SIGNATURE`. Otherwise the run is `invalid` (exit 2).
  - **Preflight:** the first evaluation episode's base is re-played beside the calibrations. A `REF_SIGNATURE`
    difference refuses the check (exit 2) before any evaluation episode, so a host that does not reproduce
    EXP-0134 costs the calibration wave, not the run.
  - The new steps must be calibrated on EXP-0134's gates calibration set (equal calibration digest).
  - EXP-0134's rows (base; gates g0.5, g0.8, g0.99 and random k = 0 at + 0.1 / + 0.3) are read from its pulled
    `eval_rows.jsonl`, pinned by SHA-256, and enter the analysis unchanged. Δ is taken against EXP-0134's base row.
- **Flip direction (descriptive).**
  - New row columns on every gates arm the check plays (stepped and zero), per gate type (restore, upgrade,
    expand): among the gate decisions that differ from the base, the count that turn an investment **on**
    (base 0 → stepped 1) and **off** (1 → 0).
  - EXP-0134's rows carry no flip columns. So that all 8 gates directions can be compared, the same counts are also
    taken on the gates calibration set (the start's states, not the deployed path) for every + arm: EXP-0134's
    g0.5 / g0.8 / g0.99 / random at their recorded ε, and the 8 new arms. That costs no episodes.
- **Reading** (pre-registered in v25 before any data; **fresh data only**, supervisor decision 4.1, option b).
  R_e = per episode, the mean over the **4 new** random directions k = 1..4 of that direction's
  (Δ+0.1 + Δ+0.3) / 2. SE over the 192 episodes.
  - `perturbation_gain`: mean R > 0 and ≥ 3 SE, **and** at least 3 of the 4 new random directions have P > 0.
  - `no_general_gain`: otherwise; the result names each clause that failed.
  - Why fresh only: the spec's "a post-hoc analysis motivates and never decides". EXP-0134's random k = 0 and g0.5
    rows were used by the post-hoc gradient-vs-random comparison that motivates this check, so they never decide.
    Changing them cannot change the reading (tested).
  - Edge rules: v24's (a void + arm drops out of its direction's P; both void → P undefined). An undefined new
    direction is not P > 0 and is left out of R. R is undefined if all four are, and the gain is then
    `no_general_gain`. Bounds inclusive; P > 0 and R > 0 strict.
- **Reported, never deciding.**
  - k = 0's P ± SE, and R5 = the same mean over all 5 random directions (k = 0 included).
  - The direction contrast D = P(g0.5) − R and D5 = P(g0.5) − R5, paired by episode, with SE, t and the
    world-clustered SE. No label. **A pilot that wants to cite "gradient beats random" needs that contrast on
    fresh evaluation episodes**: D here re-uses the g0.5 rows that produced `aligned`.
  - Each random direction's P ± SE; the SD of the random P across the 4 new and across all 5.
  - P and R with the SE clustered by world (64 × 3).
  - The ON / OFF flip shares per direction against P, for the 8 gates directions g0.5, g0.8, g0.99, random
    (k = 0), random1–random4: deployed for the 4 new ones, on the calibration set for all 8.
  - R, D and D5 without the 1 and 2 episodes of largest |value| (EXP-0134's sensitivity).
  - Per arm: deaths, run-down, starvation, gate and turn-head differ shares.
- **Limits.**
  - Only the 4 new random directions are fresh; the base row and every reference arm are EXP-0134 data.
  - Four random directions estimate the mean random gain, not its distribution's tail.
  - The check does not separate the trunk / turn-head channel from the gate heads (all directions span the gates
    role as registered, trunk included); the turn-head differ shares are reported.
  - The calibration-set flips are taken on exploring states, not on the deployed trajectory.
- **What each reading leads to.**

| Reading | Leads to |
|---|---|
| `perturbation_gain` | The gates' unit gain is a property of perturbing F40's gates, not of the gradient. No pilot. DIAGNOSTICS 40 gets the branch, and the flip-direction evidence names the next diagnostic. |
| `no_general_gain` | EXP-0134's random gain was one draw. |
| either | The `aligned` reading's unit gain stays uncredited to the gradient. A pilot proposal citing "gradient beats random" needs that contrast measured on fresh evaluation episodes; D here is reported only. |

- **Where.** `m6_credit_horizon.py --mode random-check` (with `random-check-size`, `random-check-freeze`;
  `--mode recompute` reads a check directory too), pre-registration `registry/m6_prereg_v25.json` (links v24 by
  SHA-256), task 4.2's sizes from EXP-0134's measured per-item costs (sizing.md, addendum).

### D13. Fresh contrast (added 2026-11-27, after EXP-0135; the user's choice, the supervisor's design)
- **Question.** EXP-0135 read `no_general_gain` (R −2.1 ± 10.1 over 4 fresh random gates directions) and reported
  D = P(g0.5) − R = +35.3 ± 8.3, but on EXP-0134's γ 0.5 rows, the rows that produced `aligned` and that the
  post-hoc comparison had already used. On evaluation episodes no earlier run has seen, does the γ 0.5 gates
  gradient gain more consumer units than KL-matched random steps of F40's gates? D12 names this contrast as what a
  pilot citing "gradient beats random" needs.
- **Arms.** The gates role only.
  - Base; g0.5 (EXP-0134's unit direction and calibrated ε, no re-estimation); the 5 random directions k = 0..4
    (k = 0 from EXP-0134, k = 1..4 from EXP-0135: their directions and calibrated ε). Each at + KL 0.1 and + 0.3:
    12 stepped arms.
  - No re-estimation and no re-calibration. The directions are byte copies of the references' `directions.npz`, the
    ε their `steps.json` values, all on one gates calibration digest (EXP-0134's set). The stepped parameters
    therefore equal those EXP-0134 / EXP-0135 played, bit for bit (tested against their recorded `params_digest`).
  - One zero-step arm (g0.5 at ε = 0) on the first 8 episodes, equal to the base on the full `ZERO_SIGNATURE`,
    else `invalid` (exit 2).
  - v24's deployed path and draw key (`DrawKey(world, episode, eval_replicate)` in every arm); v25's flip ON / OFF
    columns on every gates row.
- **Fresh episodes.** 192 evaluation world-episodes on train-split worlds under the new stage
  `m6-credit-horizon-contrast` (3 per world, round robin, its own world-order tag). Collision-checked against
  every earlier M6 stage (first 64 episodes per world, as v24) and this change's gradient, evaluation (= D12's)
  and timing stages, real and dry, and explicitly against v24's frozen lists. A new stage salt gives a new seed
  sequence per world: 512 fresh world-episodes exist (`notes/preflight-5.md`; the 240 of `notes/preflight.md` was
  the original design's need, not a limit).
- **Reading** (pre-registered in v26 before any data; every row is fresh). P per direction as v24 (Δ against
  this run's own base). R5_e = per episode the mean P_e over the 5 random directions; D_e = P_e(g0.5) − R5_e; SE
  over the 192 episodes.

| Reading | Rule |
|---|---|
| `gradient_beats_random` | D > 0 and D ≥ 3 SE, **and** P(g0.5) > each of the 5 random directions' P (rank clause), **and** at g0.5's + arms deaths and the run-down share are not above the base's |
| `gradient_below_random` | D < 0 and D ≤ −3 SE |
| `gradient_equals_random` | otherwise; the result names each failed clause (D, rank, side effect) |

  - Why the rank clause: random directions differ a lot from each other (SD 31.6 units across EXP-0135's
    directions, about 2.5 times one direction's SE). A mean over 5 can be pulled down by one bad direction; the
    gradient must beat each of them.
  - Edge rules: v24's void rule (a void + arm drops out of its direction's P; none is void in the references); an
    undefined random direction is left out of R5 and of the rank clause; D undefined → `gradient_equals_random`;
    `below` is checked first; bounds inclusive (≥ / ≤), D > 0, D < 0 and the rank strict. Deaths and run-down are
    counted as in D8, on g0.5's + arms; a random arm's side effects are reported, not clauses.
- **Reported, never deciding.** P(g0.5) and each random P against the base with the world-clustered SE; R5 and
  the SD of the random P; D, R5 and P(g0.5) without the 1 and 2 episodes of largest |value|; D and R5 on the
  training reward; per arm Δ units, Δ reward, deaths, run-down, starvation, gate and turn differ shares; per
  direction the deployed ON / OFF flip shares.

| Reading | Leads to |
|---|---|
| `gradient_beats_random` | A short-horizon gates pilot may be proposed (D11: at 42 producers, after a power check there). |
| `gradient_equals_random` / `gradient_below_random` | The gradient has no unit edge over random at these steps; its run-down relief is recorded. No gates pilot at 12 producers. |

- **Limits.** Five random directions estimate the random mean, not its tail. The steps are the calibrated ones of
  EXP-0134 / EXP-0135 (KL matched on the start's exploring states), not re-matched on the new episodes. Every
  direction spans F40's shared trunk, so a step also moves the turn heads; the turn differ shares are reported.
- **Size.** No new timing seed: per item the slower of EXP-0134's and EXP-0135's measured mean row seconds
  (sizing.md, addendum 2). The tranche is 40 vCPU-h (the supervisor, under the user's 100 vCPU-h/day authority).
  No cut is registered: an estimate above the limit means the run does not go (exit 3).
- **Where.** `m6_credit_horizon.py --mode fresh-contrast` (with `fresh-contrast-size`, `fresh-contrast-freeze`,
  `fresh-contrast-preflight`; `--mode recompute` reads a contrast directory), pre-registration
  `registry/m6_prereg_v26.json` (links v24 and v25 by SHA-256; freezes the fresh list, the 12 arms' ε, the
  references' SHA-256s, the rule and the size rule with its costs).
- **Spec.** No delta change. D13 is the fresh-data reading the requirement "A post-hoc analysis motivates and
  never decides" asks for. It keeps "paired, matched and controlled" (same world-episodes in every arm, KL-matched
  ε, random controls) and the side-effect clauses of "reads consumer units of the deployed policy". Its labels are
  a follow-up's, like D12's, beside the direction test's reading set.

## Risks / Trade-offs

- [A line search along one fixed direction understates what iterated updates could reach] → `flat` is worded
  "does not convert at the tested steps", and the per-step table is reported.
- [The direction from 48 seeds is itself noisy, most at γ 0.8] → Part A measures it, and the saved per-seed
  gradients give the direction's own split-half agreement next to each P.
- [KL-matched steps may flip few greedy decisions along the random direction] → the share of differing greedy
  decisions is reported per arm.
- [Paired noise may exceed the 72 units assumed] → the realised SE is reported; a `flat` reading whose SE is
  above 8 units is marked underpowered.
- [The producer's exploration adds noise to the orderer's estimate, since they share rollouts] → that is how the
  recorded runs were made, and the orderer's estimate was reproducible there; Part A reads it again.
- [A gain on fresh episodes of training worlds may not hold on other worlds] → the test asks only whether the
  direction is an ascent direction; generalisation belongs to a later validation read.
- [The thresholds were written after the post-hoc analysis] → all data of this run are fresh episodes, and the
  recorded rows are cited as motivation only.

## Open Questions

- How many fresh episodes per training world the stage seeding offers without colliding with earlier stages.
  Task 1.3 lists them before the pre-registration; it changes which world-episodes are named, not the design.
