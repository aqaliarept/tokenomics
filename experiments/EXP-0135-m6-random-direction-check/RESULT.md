# EXP-0135: random-direction check of F40's gates (add-credit-horizon-test 4.2, design.md D12)

**Status:** DONE (2026-11-27). Run `valid`, `--mode recompute` MATCH. Reading: **`no_general_gain`**. Extends
EXP-0134.

**F40 + v15:** M6's resulting policy. F40 is the producer whose investment gates were trained by RL (EXP-0116 /
EXP-0119); v15 are its imitated turn heads (EXP-0126); the orderer is EXP-0100's.

- Code 476712b0 (new-model), prereg v25 `0f8e3865…` (links v24 `2320cfc5…`), sizes.json `1c2ccf8c…`
  (`artifacts/sizes.json`), `--verify-source-commit`. Reference: EXP-0134's `artifacts/run/{plan.json 75b7227a…,
  steps.json 871f60a8…, directions.npz f1d69034…, eval_rows.jsonl b2156ea4…}`.
- Pod la3bzt5tryfw1n (secure cpu5c, 32 vCPU, EUR-IS-1, host 185.226.157.245), 32 workers. Lifetime 782 s.
  **Billed 6.96 vCPU-h** (estimate 9.53, stop 14.29). Change ledger 22.42 of 30.
- Artifacts: `artifacts/run/` (`reading.json`, `eval_rows.jsonl` with 1,736 rows, `calibration/`, `preflight/`,
  `static_flips.json`, `directions.npz`, `steps.json`, `segments/`, `reference/` = byte copies of EXP-0134's
  files, the driver's `RESULT.md`), `artifacts/sizes.json`, launcher logs `artifacts/launch_run.log` and
  `artifacts/run_live.log`.

## In plain language

**The question.**
- EXP-0134 nudged F40's investment gates along their short-horizon gradient (γ 0.5) and the deployed policy
  delivered more consumer units: P = +33.2 ± 11.0 per episode, read `aligned`. But its one control, a nudge of the
  same size in a **random** direction, gained even more (+40.4 ± 12.8).
- That leaves two explanations. Either *any* nudge of F40's gates gains units (then the gradient deserves no credit
  and a pilot would learn nothing from a unit gain), or that one random direction happened to be a lucky draw.
- This check asked: **does a random nudge of F40's gates gain consumer units in general?**

**How it was measured.**
- Four new random directions in the gates' parameters (k = 1–4, same seed rule as EXP-0134's k = 0).
- Each was stepped by a **KL-matched step**: the step size makes the gates' decisions change by the same amount as
  every other arm (mean per-decision KL 0.1 and 0.3 against the unstepped policy), so "how far" means "how much
  behaviour changed".
- Each stepped policy played the same 192 world-episodes as EXP-0134, with the same draw key. The unstepped base
  was played again on all 192, so the new arms pair with EXP-0134's rows.
- **P** of a direction = the average gain in consumer units over the base, across its +0.1 and +0.3 steps.
  **R** = the average P of the four new directions, per episode. **SE** = standard error over the 192 episodes.
- The rule, frozen before the run: `perturbation_gain` if R > 0 and R ≥ 3 SE and at least 3 of the 4 directions have
  P > 0; otherwise `no_general_gain`. Only the four new directions decide: EXP-0134's random direction and the
  γ 0.5 gradient rows had already been looked at after the fact, so they are reported, never deciding.

**What came out.**
- **R = −2.1 ± 10.1 units. Two of the four new directions gained, two lost. Reading: `no_general_gain`** (both
  clauses failed).
  - random1 +23.8 ± 11.9, random2 −10.4 ± 11.6, random3 **−43.3 ± 11.6**, random4 +21.5 ± 15.2.
  - So 4 fresh random directions do not support a general gain from nudging F40's gates; EXP-0134's +40.4 looks
    like one favourable draw. This does not show the mean random gain is zero: R's 95% interval is −21.8 to
    +17.6 units (episode SE), −28.0 to +23.8 with the world-clustered SE. A mean random gain above about 18 units
    (about 24 with clustered SE) is unlikely; one of about +15 (half of γ 0.5's P) is still compatible.
  - Robust to outliers: without the one or two most extreme episodes R is −5.9 ± 9.4 and −3.1 ± 9.0. With the SE
    clustered by world (64 worlds × 3 episodes) R's SE is 13.2.
- **Random directions differ a lot from each other.** The P of the four new directions has an SD of 31.6 units (33.3
  over all five), about 2.5× one direction's SE. A random nudge has a large effect whose sign depends on the
  direction. One random control is therefore not a control: it can land anywhere in a ±60-unit band.
- **The random nudges do not relieve run-down; the gradient nudges do.** Run-down (an episode ending with its
  capacity ratio below ~0.75 of its start) was 36% in the base. The γ 0.5 / 0.8 gradient arms cut it to 8–18%; the
  random arms left it at 34–55% (higher than the base in 7 of 8 new arms). Training reward: R −0.25 ± 0.55, against
  +9.8 ± 0.6 for γ 0.5.
- **Which way the changed gate decisions went (descriptive).** For each direction we counted, among the gate
  decisions that differ from the base, the share that turn an investment **on** (base off → stepped on):
  - On the calibration states, all three gradient directions only turn investments on (share 1.00, every gate
    type; their deployed flips were not recorded, EXP-0134's rows have no flip columns). The random directions mix: on-shares 0.29–0.86 on the calibration states, 0.25–0.84 on the deployed
    path of the new four.
  - "More on" is not by itself what gains units. random3 turned on almost only restorations (0.98) and upgrades
    (0.87) while turning off inventory expansions (on-share 0.01), and lost the most (−43). Across the 8 directions no
    relation between on-share and P is detectable (r = −0.16), but 8 points, 3 of them tied at 1.00, cannot test
    one (95% interval of r −0.78 to +0.62; over the 5 random directions alone r −0.51, p 0.38).
- **Reported only (not deciding): the gradient against the random average.**
  - k = 0 (EXP-0134's random) P = +40.4 ± 12.8; R5 (mean over all five random directions) = +6.4 ± 10.1.
  - **D** = P(γ 0.5) − R = **+35.3 ± 8.3** (t 4.24; world-clustered SE 11.65; +32.5 and +29.9 without the top one / two
    episodes). **D5** = P(γ 0.5) − R5 = +26.8 ± 7.8 (t 3.42; world-clustered SE 11.17).
  - Taken at face value, the γ 0.5 gradient beats the average random nudge by about 27–35 units. But **D re-uses
    EXP-0134's γ 0.5 rows, the same rows that produced `aligned`**, and the same evaluation episodes. It is
    reported, never a reading. **A pilot proposal that wants to cite "gradient beats random" needs this contrast
    measured on fresh evaluation episodes** (D12).

**What changes (D12's table).**
- `no_general_gain` → EXP-0134's random gain looks like one draw. 4 fresh directions do not support a general gain
  from perturbing F40's gates (KL-matched + steps); a mean random gain above about 18 units (about 24 with the
  world-clustered SE) is unlikely, a smaller one is not excluded.
- Either way, the `aligned` reading's unit gain stays **uncredited** to the gradient. No pilot is started. The
  contrast that would credit it (D) is suggestive here but sits on already-seen rows.
- DIAGNOSTICS 40 gets the `no_general_gain` branch: a single random control is too noisy to judge a direction; a
  random baseline needs several directions (here SD 31.6 across directions).

**Limits.**
- Only the 4 new directions are fresh data; the base and every EXP-0134 arm are EXP-0134 rows.
- Four directions estimate the average random gain, not the tail of its distribution.
- Every direction spans the gates role as registered, F40's shared trunk included, so the random nudges also moved
  the turn heads (fund turn differs on 16–38% of decisions, against 8–13% for the gradients). This check does not
  separate that channel.
- The calibration-state flips are taken on exploring states, not on the deployed path.

## Run facts

| Phase | Wall (32 workers) | Per item (estimate, EXP-0134 scaled) |
|---|---:|---|
| Setup (create → job start) | 71 s (SSH 41 s, upload 3 s, install 27 s) | 240 s assumed |
| Calibrations (8) + preflight base | ≤ 62 s | 18.7–28.1 s incl. set build (42.6 s) |
| Static flips + evaluation (193 tasks) | ≈ 644 s | base 8.1 s (9.48), stepped 11.9 s (14.94), zero 12.4 s |

- Timeline (UTC): launch 15:36:26, created 15:36:28, job 15:37:39 → 15:49:25, pulled, stopped and terminated by
  15:49:30. One watchdog pull (6 min period); no guard fired; no stock refusal. `runpodctl pod list` empty after.
- Billed 32 × 782 s = 6.96 vCPU-h against the 9.53 estimate: setup 71 s instead of 240 s and items ~20% faster than
  EXP-0134's timing.
- Validity (`status: valid`, `problems: []`):
  - Preflight: the first evaluation episode's base re-played equal to EXP-0134's on `REF_SIGNATURE` before any
    evaluation episode.
  - The re-played base equals EXP-0134's on all 192 episodes on `REF_SIGNATURE`; on this host `actions_digest`
    also matched on all 192 (checked independently over both `eval_rows.jsonl`).
  - Zero step exact on its 8 episodes (full `ZERO_SIGNATURE`, differ share 0).
  - All 8 calibrations hit their KL target (0.1 / 0.3), none void, calibration digest `2eb8a537…` equal to
    EXP-0134's.
  - 1,736 rows (192 base + 1,536 stepped + 8 zero), none missing or doubled.
  - `--mode recompute` locally: `recompute check MATCH (valid)`, 3 s. R recomputed independently from the rows:
    −2.111 ± 10.06.

## Directions

| direction | source | P units | world SE | P training reward | ON share, calibration states | ON share, deployed |
|---|---|---|---:|---|---:|---:|
| γ 0.5 | EXP-0134 | +33.2 ± 11.0 | 13.4 | +9.80 ± 0.56 | 1.000 | — |
| γ 0.8 | EXP-0134 | +18.1 ± 11.4 | 13.4 | +9.65 ± 0.54 | 1.000 | — |
| γ 0.99 | EXP-0134 | −0.7 ± 9.9 | 12.0 | +2.79 ± 0.42 | 1.000 | — |
| random (k = 0) | EXP-0134 | +40.4 ± 12.8 | 15.3 | +4.03 ± 0.63 | 0.569 | — |
| random1 | new | +23.8 ± 11.9 | 16.2 | +3.25 ± 0.55 | 0.295 | 0.307 |
| random2 | new | −10.4 ± 11.6 | 15.5 | −3.22 ± 0.68 | 0.551 | 0.252 |
| random3 | new | −43.3 ± 11.6 | 14.7 | −3.68 ± 0.76 | 0.860 | 0.835 |
| random4 | new | +21.5 ± 15.2 | 21.4 | +2.66 ± 0.81 | 0.807 | 0.763 |

Deployed ON share by gate type (restore / upgrade / expand): random1 0.34 / 0.19 / 0.66, random2 0.22 / 0.19 / 0.61,
random3 0.98 / 0.87 / 0.01, random4 0.76 / 0.71 / 0.87. Static ON share vs P across the 8 directions: r = −0.16 (3 points tied at 1.00; no relation detectable, none testable).

| quantity | value | world SE | drop 1 | drop 2 |
|---|---|---:|---|---|
| **R (deciding)** | **−2.1 ± 10.1** | 13.2 | −5.9 ± 9.4 | −3.1 ± 9.0 |
| R5 (reported) | +6.4 ± 10.1 | 13.1 | | |
| D = P(γ 0.5) − R (reported) | +35.3 ± 8.3, t 4.24 | 11.7 | +32.5 ± 7.9 | +29.9 ± 7.5 |
| D5 = P(γ 0.5) − R5 (reported) | +26.8 ± 7.8, t 3.42 | 11.2 | +24.1 ± 7.4 | +26.6 ± 7.0 |

SD of the random P across directions: 31.6 (new 4), 33.3 (all 5).

## Per arm (new arms; base 3,916.6 units, 0 deaths, run-down 0.365, starved 0.672)

Starved = share of episodes where some consumer's fill rate is below Y ≈ 0.73; essentially unchanged (0.661–0.693).

| arm | ε | Δ units | Δ reward | deaths | run-down | starved | gate differ | fund differ | accept differ |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| random1 +0.1 | 4.08 | +18.3 ± 11.1 | +2.41 ± 0.55 | 0 | 0.385 | 0.661 | 0.033 | 0.212 | 0.003 |
| random1 +0.3 | 10.49 | +29.2 ± 16.0 | +4.08 ± 0.76 | 0 | 0.339 | 0.661 | 0.080 | 0.323 | 0.007 |
| random2 +0.1 | 3.42 | +1.4 ± 10.7 | −1.80 ± 0.60 | 0 | 0.432 | 0.677 | 0.028 | 0.195 | 0.002 |
| random2 +0.3 | 6.19 | −22.2 ± 14.7 | −4.63 ± 0.87 | 0 | 0.484 | 0.672 | 0.051 | 0.277 | 0.004 |
| random3 +0.1 | 3.13 | −1.0 ± 10.6 | −0.05 ± 0.56 | 0 | 0.427 | 0.672 | 0.026 | 0.160 | 0.003 |
| random3 +0.3 | 6.16 | −85.6 ± 18.3 | −7.32 ± 1.22 | 0 | 0.552 | 0.682 | 0.052 | 0.238 | 0.005 |
| random4 +0.1 | 6.26 | +31.2 ± 15.4 | +2.59 ± 0.76 | 0 | 0.427 | 0.667 | 0.038 | 0.311 | 0.004 |
| random4 +0.3 | 10.97 | +11.8 ± 18.1 | +2.74 ± 1.05 | 0 | 0.474 | 0.693 | 0.067 | 0.383 | 0.008 |

EXP-0134's arms are in its RESULT.md and in `artifacts/run/RESULT.md` here.

**Post hoc, descriptive (5 points; not pre-registered, changes nothing).** Across the 5 random directions, P rises
with how much the step moved the gate and fund-turn decisions (r 0.93 with the gate differ share, 0.89 with the
fund-turn differ share) and falls with run-down (r −0.85). Five points cannot separate these; recorded only as a
lead for anyone reopening the trunk / turn-head question.
