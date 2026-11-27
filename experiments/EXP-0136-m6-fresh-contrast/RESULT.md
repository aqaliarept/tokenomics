# EXP-0136: fresh contrast, γ 0.5 gates gradient vs random (add-credit-horizon-test 5.2, design.md D13)

**Status:** DONE (2026-11-27). Run `valid`, `--mode recompute` MATCH. Reading: **`gradient_beats_random`**: no
clause failed; the rank clause held by 0.4 units (against random k = 0); D clears 3 SE on the registered episode SE
(t 3.60) but not on the reported world-clustered SE (t 2.50).
Extends EXP-0134 and EXP-0135.

**F40 + v15:** M6's resulting policy. F40 is the producer whose investment gates were trained by RL (EXP-0116 /
EXP-0119); v15 are its imitated turn heads (EXP-0126); the orderer is EXP-0100's.

- Code 87764bc1 (new-model), prereg v26 `f3b9beab…` (links v24 `2320cfc5…`, v25 `0f8e3865…`), sizes.json
  `ae7c7b97…` (`artifacts/sizes.json`), `--verify-source-commit`. References: EXP-0134 `artifacts/run/{plan.json
  75b7227a…, steps.json 871f60a8…, directions.npz f1d69034…}`, EXP-0135 `artifacts/run/{plan.json f4411a3c…,
  steps.json af1e6d27…, directions.npz 72d73a24…}`.
- Pod w4fpynl3vql5vb (secure cpu5c, 32 vCPU, EUR-IS-1, host 185.226.157.247), 32 workers. Lifetime 1,008 s.
  **Billed 8.96 vCPU-h** (estimate 11.49, stop 17.24). Change ledger 31.38 of 40.
- Artifacts: `artifacts/run/` (`reading.json`, `spec.json`, `eval_rows.jsonl` with 2,504 rows, `segments/`,
  `plan.json`, `eval_plan.json`, `directions.npz` and `steps.json` = the references' bytes, the driver's
  `RESULT.md`), `artifacts/sizes.json`, launcher logs `artifacts/launch_run.log` and `artifacts/run_live.log`.

## In plain language

**The question.**
- EXP-0134 nudged F40's investment gates along their short-horizon gradient (γ 0.5, about two cycles of credit)
  and the deployed policy delivered more consumer units (P = +33.2 per episode). But one random nudge of the same
  size gained as much, so the gain could not be credited to the gradient.
- EXP-0135 tried four more random nudges: on average they gained nothing (R = −2.1). The gradient beat the random
  average by D = +35.3 units there, but that number re-used the very episodes that had produced the first result,
  so it could not decide anything.
- This run asked the question again on **192 evaluation episodes no earlier run had seen**: **does the γ 0.5
  gates gradient gain more consumer units than KL-matched random nudges of the same gates?**

**How it was measured.**
- Seven policies played the same 192 fresh world-episodes (64 training-split worlds × 3), with the same random
  draws: the unchanged base, the γ 0.5 gradient nudge, and the five random nudges (k = 0 from EXP-0134, k = 1–4 from
  EXP-0135). Every nudge was played at two sizes.
- A **KL-matched step** means the nudge size was chosen so that the gates' decisions change by a fixed amount
  (mean per-decision KL 0.1 and 0.3 against the base), so "the same size" means "the same amount of behaviour
  change". The directions and step sizes are byte copies of EXP-0134 / EXP-0135's: nothing was re-estimated or
  re-tuned, so these are exactly the policies those runs played.
- **P** of a direction = its average gain in consumer units over the base, across its two step sizes, per episode.
  **R5** = per episode the average P of the five random directions. **D** = P(γ 0.5) − R5. **SE** = standard error
  over the 192 episodes.
- The rule, frozen before the run (prereg v26): **`gradient_beats_random`** if D > 0 and D ≥ 3 SE, **and** the
  gradient's P is above each of the five random P (the **rank clause**: random directions differ a lot, so the
  gradient must beat every one, not just their average), **and** the gradient's nudges cause no more deaths and no
  more run-down than the base. `gradient_below_random` if D < 0 and D ≤ −3 SE. Otherwise
  `gradient_equals_random`, naming the failed clause.

**What came out.**
- **D = +33.1 ± 9.2 units (t 3.60). Reading: `gradient_beats_random`; no clause failed** (`reading.json`:
  `"contrast": "gradient_beats_random"`, `failed_clauses: []`, `side_effect_failures: []`).
  - The D clause holds: +33.1 > 3 × 9.2 = 27.5.
  - The rank clause holds, **but by a hair against one direction**: the gradient's P is +35.4; the best random
    direction (k = 0, EXP-0134's) has +35.0. The gap is **0.4 units** (paired difference 0.4 ± 11.2, t 0.03). Against
    random1 the gap is 7.1 ± 10.7 (t 0.67). The gradient clearly beats the other three (random4 by 24.5, t 2.2;
    random2 by 44.1, t 3.7; random3 by 89.3, t 6.2). So the rule is met as written, but the data cannot tell the
    gradient apart from the two best random directions.
  - The side-effect clause holds: no deaths in any arm, and the gradient arms' run-down is far **below** the
    base's (see below).
- **How firm D is.**
  - Robust to outliers: without the one or two most extreme episodes D is +29.5 ± 8.5 (t 3.47) and +26.2 ± 7.9
    (t 3.33).
  - With the SE clustered by world (64 worlds × 3 episodes) D's SE is 13.2, so t is **2.50**: below 3. The
    registered rule uses the episode SE; the clustered one is reported and would not have cleared the bar.
  - On the training reward (what the gradient was estimated on) D = +9.04 ± 0.51.
- **Each direction against the base (fresh episodes; in brackets the earlier run's P on its episodes).**
  - γ 0.5 gradient **+35.4 ± 11.6** (+33.2 in EXP-0134): the gradient's gain reproduced on fresh data.
  - random k = 0 +35.0 ± 14.0 (+40.4); random1 +28.3 ± 13.6 (+23.8); random2 −8.7 ± 10.8 (−10.4); random3
    −53.9 ± 13.7 (−43.3); random4 +10.9 ± 14.5 (+21.5). R5 = +2.3 ± 10.9; SD across the five random directions 35.7.
  - Post hoc (not registered): each direction's P on the fresh episodes tracks its P on the earlier episodes
    closely (r 0.98 across the six directions). A nudge's effect is a stable property of its direction, not noise;
    the large spread between random directions is real.
- **Side effects and run-down.** Run-down = an episode ending with its capacity ratio below about 0.75 of its
  start. The base ran down in 40% of episodes. The gradient nudges cut that to **21% (+0.1) and 12% (+0.3)**. The
  random nudges left it at 32–55% (above the base in 7 of 10 random arms). No arm had a death. Starvation (some
  consumer filled below Y ≈ 0.73) was 0.70 in the base, 0.68–0.69 for the gradient, 0.66–0.69 for random arms.
- **Which way the changed gate decisions went (deployed path, first time recorded for the gradient).** Among the
  gate decisions that differ from the base, the share that turn an investment **on**: γ 0.5 **0.94** (restore 1.00,
  upgrade 0.68, inventory expansion 0.66). Random directions 0.25–0.83; the two random directions that gain most
  (k = 0 0.38, random1 0.31) mostly turn investments **off**, and random3 (0.83 on, mostly restorations and
  upgrades, expansions off) loses most. As in EXP-0135, "more on" alone does not predict the gain.
- **Turn heads.** Every direction spans F40's shared trunk, so nudges also change the fund-turn decisions. The
  gradient moves them least (8–12% of fund-turn decisions differ, against 16–41% for random arms).

**What it leads to (D13's table).**
- `gradient_beats_random` → on fresh evaluation episodes the γ 0.5 gates gradient beats the average KL-matched
  random nudge of F40's gates, and each of the five, without more deaths or run-down: **a short-horizon gates pilot
  may be proposed** (D11: at 42 producers, after a power check there). The proposal must name this reading.
- Read honestly, what the gradient has over random nudges shows on two measures: **the average random nudge**
  (D +33, robust to outliers; holds on the registered episode SE, t 3.60, not on the world-clustered SE, t 2.50) and **run-down relief** (12–21% vs 32–55%, every arm). On consumer units it is **not**
  distinguishable from the best one or two random directions (0.4 and 7.1 units, t 0.03 and 0.67), and D's
  world-clustered t is 2.5. A pilot proposal should carry both caveats: its unit gain may be partly a generic
  "good nudge" effect that some random directions share, and the evidence is one 192-episode set at 12 producers.
- DIAGNOSTICS 40: the credit-horizon branch gets its fresh-data contrast: a short-horizon direction can beat random
  on average and on run-down while sitting inside the random directions' unit band; a random control needs
  several directions and a per-direction comparison.

**Limits.**
- Five random directions estimate the random average, not its tail. Two of them reach the gradient's unit gain.
- The step sizes are EXP-0134 / EXP-0135's calibrated ones (KL matched on exploring states), not re-matched on the
  new episodes.
- Every direction moves the turn heads through the shared trunk; this run does not separate that channel.
- 12 producers only, from F40 at 12, where the remaining gradient is 28–58% of the one that earned +230 units (D11).

## Run facts

| Phase | Wall (32 workers) | Per item (costed in v26) |
|---|---:|---|
| Setup (create → job start) | 57 s (SSH 26 s, upload 3 s, install 28 s) | 240 s assumed |
| Evaluation (192 tasks, 2,504 rows) | ≈ 945 s (job 18:04:12 → 18:19:57) | base 7.96 s (9.12), stepped 11.66 s (13.81), zero 12.73 s |

- Timeline (UTC): launch 18:03:13, created 18:03:15, job 18:04:12 → 18:19:57, pulled, stopped and terminated by
  18:20:03. Two watchdog pulls (6 min period); no guard fired; no stock refusal. `runpodctl pod list` empty after.
- Billed 32 × 1,008 s = 8.96 vCPU-h against the 11.49 estimate: setup 57 s instead of 240 s and items ~15% faster
  than the costed rates. Row CPU total 28,492 s (costed 33,687).
- Validity (`status: valid`, `problems: []`):
  - Zero step (γ 0.5 at ε = 0) exact on its 8 episodes on the full `ZERO_SIGNATURE`; checked independently: every
    row field but `seconds` equal to the base's, `params_digest` and `actions_digest` included; gate differ 0.
  - 2,504 rows (192 base + 2,304 stepped + 8 zero), none missing or doubled; 13 arms × 192 + zero on 8.
  - The 192 episodes share no (world, episode) with EXP-0134's or EXP-0135's evaluation rows (checked
    independently); 64 worlds.
  - No deaths in any of the 2,504 rows.
  - `--mode recompute` locally: `recompute contrast MATCH (valid)`. D and every P recomputed independently from
    the rows: D +33.086 ± 9.182, world SE 13.23.

## Directions

| direction | source | P units (fresh) | world SE | P earlier run | P training reward | ON share, deployed (restore / upgrade / expand) |
|---|---|---|---:|---|---|---|
| **γ 0.5** | EXP-0134 | **+35.4 ± 11.6** | 14.0 | +33.2 | +10.37 ± 1.11 | 0.94 (1.00 / 0.68 / 0.66) |
| random (k = 0) | EXP-0134 | +35.0 ± 14.0 | 18.2 | +40.4 | +5.06 ± 1.51 | 0.38 (0.60 / 0.22 / 0.58) |
| random1 | EXP-0135 | +28.3 ± 13.6 | 15.4 | +23.8 | +4.48 ± 1.46 | 0.31 (0.35 / 0.19 / 0.67) |
| random2 | EXP-0135 | −8.7 ± 10.8 | 14.5 | −10.4 | −2.71 ± 0.62 | 0.25 (0.22 / 0.19 / 0.63) |
| random3 | EXP-0135 | −53.9 ± 13.7 | 19.9 | −43.3 | −3.19 ± 0.99 | 0.83 (0.97 / 0.86 / 0.01) |
| random4 | EXP-0135 | +10.9 ± 14.5 | 19.8 | +21.5 | +3.04 ± 1.57 | 0.76 (0.76 / 0.71 / 0.88) |

| quantity | value | world SE | drop 1 | drop 2 |
|---|---|---:|---|---|
| **D = P(γ 0.5) − R5 (deciding)** | **+33.1 ± 9.2, t 3.60** | 13.2 (t 2.50) | +29.5 ± 8.5 (t 3.47) | +26.2 ± 7.9 (t 3.33) |
| P(γ 0.5) | +35.4 ± 11.6 | 14.0 | +30.8 ± 10.7 | +35.3 ± 9.8 |
| R5 | +2.3 ± 10.9 | 14.4 | −2.1 ± 10.0 | +1.5 ± 9.4 |
| D on training reward | +9.04 ± 0.51 | 0.75 | | |

Paired γ 0.5 − each random direction (post hoc, describes the rank clause's margin): k = 0 +0.4 ± 11.2 (t 0.03),
random1 +7.1 ± 10.7 (t 0.67), random4 +24.5 ± 11.2 (t 2.19), random2 +44.1 ± 11.9 (t 3.72), random3 +89.3 ± 14.5
(t 6.17). SD of the random P across directions 35.7.

## Per arm (base 3,930.0 units, 0 deaths, run-down 0.401, starved 0.698)

| arm | ε | Δ units | Δ reward | deaths | run-down | starved | gate differ | fund differ | accept differ |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| γ 0.5 +0.1 | 0.088 | +31.6 ± 12.1 | +7.82 ± 0.81 | 0 | 0.208 | 0.682 | 0.032 | 0.080 | 0.001 |
| γ 0.5 +0.3 | 0.166 | +39.3 ± 14.0 | +12.93 ± 1.50 | 0 | 0.120 | 0.688 | 0.059 | 0.116 | 0.002 |
| random +0.1 | 7.93 | +26.1 ± 14.4 | +4.07 ± 1.51 | 0 | 0.333 | 0.693 | 0.040 | 0.329 | 0.005 |
| random +0.3 | 14.63 | +44.0 ± 15.5 | +6.05 ± 1.56 | 0 | 0.318 | 0.677 | 0.072 | 0.413 | 0.010 |
| random1 +0.1 | 4.08 | +22.8 ± 12.4 | +3.73 ± 1.42 | 0 | 0.406 | 0.656 | 0.033 | 0.212 | 0.003 |
| random1 +0.3 | 10.49 | +33.8 ± 18.3 | +5.22 ± 1.63 | 0 | 0.328 | 0.677 | 0.080 | 0.324 | 0.007 |
| random2 +0.1 | 3.42 | +4.2 ± 10.1 | −1.42 ± 0.60 | 0 | 0.443 | 0.672 | 0.029 | 0.194 | 0.002 |
| random2 +0.3 | 6.19 | −21.6 ± 14.4 | −3.99 ± 0.79 | 0 | 0.516 | 0.656 | 0.051 | 0.282 | 0.003 |
| random3 +0.1 | 3.13 | −14.4 ± 11.8 | −0.20 ± 0.58 | 0 | 0.427 | 0.688 | 0.026 | 0.160 | 0.002 |
| random3 +0.3 | 6.16 | −93.3 ± 20.6 | −6.18 ± 1.65 | 0 | 0.547 | 0.667 | 0.052 | 0.236 | 0.005 |
| random4 +0.1 | 6.26 | +15.8 ± 14.9 | +3.16 ± 1.54 | 0 | 0.411 | 0.688 | 0.038 | 0.313 | 0.004 |
| random4 +0.3 | 10.97 | +6.1 ± 16.6 | +2.92 ± 1.69 | 0 | 0.443 | 0.693 | 0.067 | 0.382 | 0.008 |

ε = the step along each direction, as calibrated in EXP-0134 / EXP-0135. The same KL target needs very different
parameter distances per direction, so ε is not comparable across directions; the KL target is what is matched.
