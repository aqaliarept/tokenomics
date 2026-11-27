# EXP-0134: M6 credit-horizon direction test (add-credit-horizon-test)

**Status:** DONE (2026-11-27). Run `valid`, `--mode recompute` MATCH. Readings: **gates `aligned`** (3.03 SE, sensitive),
**orderer `flat` (underpowered)**. Part A: both roles' gradients are `reproducible` at γ 0.5 and 0.8 and
`not_reproducible` at γ 0.99.

- Code 3ab761f3 (new-model), prereg v24 `2320cfc5…`, sizes.json `0d9752b3…`, `--verify-source-commit`.
- Pod plh5av2s5crqu4 (secure cpu5c, 32 vCPU, EUR-IS-1, host 185.226.156.225), 32 workers. Lifetime 1,714 s.
  **Billed 15.24 vCPU-h** (estimate 17.94, stop 26.91). Timing seed (2.1) 0.22. Change ledger 15.46 of 30.
- Artifacts: `artifacts/run/` (`reading.json`, `eval_rows.jsonl` with 3,280 rows, `grad/` with 48 per-seed npz,
  `calibration/`, `steps.json`, `segments/`, the driver's `RESULT.md`), `artifacts/timing/`, `artifacts/sizes.json`,
  launcher logs `artifacts/launch_run.log` and `artifacts/run_live.log`.

## In plain language

**The question.**
- M6's gradient estimator E3 compares 4 sibling episodes that share a seed. It scores each decision by how much
  better that sibling did afterwards than the other three. M6 read it with discount γ = 0.99. That means a
  decision gets credit for about the next 100 cycles of reward: a long **credit horizon**.
- At that horizon F40's gradient read "flat" (EXP-0130). The fork audit (EXP-0133) found why: one changed decision
  moves an episode by a lot, but whether that helps depends on the unseen future.
- A post-hoc look at old data suggested the effect is predictable for a few cycles. So the gradient might exist at
  a short horizon: γ 0.5 is about 2 cycles of credit, γ 0.8 about 5.
- This run asked two things on fresh episodes, for F40's investment gates and for the orderer:
  - **Part A:** is the short-horizon gradient the same when estimated from two different halves of the seeds?
  - **Part B:** if we nudge the policy along that gradient, do whole episodes deliver more consumer units?

**How it was measured.**
- 48 fresh seeds × 4 siblings gave a gradient per role at γ 0.5, 0.8 and 0.99.
- Each gradient became a direction. A seeded random direction was added as a control.
- The policy was stepped along each direction by a **KL-matched step**: the step size is chosen so the policy
  changes by the same amount in every direction. The amount is the mean per-decision KL divergence (0.1 or 0.3)
  between the stepped and the unstepped policy. So "how far" means "how much behaviour changed", not "how long a
  vector".
- Each stepped policy and the unstepped base played the same 192 fresh world-episodes as the deployed policy.
  "Deployed" means greedy gates and the orderer's keyed draw, with the same draw key in every arm.
- **P** is the average gain in consumer units over the base, across the +0.1 and +0.3 steps. **SE** is its
  standard error over the 192 episodes.

**Other terms.**
- **F40 + v15:** M6's resulting policy. F40 is the producer with the investment gates trained by RL (EXP-0116 /
  EXP-0119); v15 are its imitated turn heads (EXP-0126); the orderer is EXP-0100's.
- **Run-down:** an episode whose end capacity ratio is below X ≈ 0.75 × its start ratio (side-effect parameters
  v2).
- **Starved:** an episode where some consumer's fill rate is below Y ≈ 0.73.

**What the readings mean** (frozen in advance):
- **`aligned`:** P ≥ 3 SE along γ 0.5 or γ 0.8, with no more deaths and no more run-down than the base.
- **`myopic_trap`:** P < 0 along both short directions, and at least one of them ≤ −3 SE.
- **`flat`:** anything else. A `flat` whose SE is above 8 units is **underpowered**: the test was too noisy to
  rule out a gain of the size expected.
- **Part A, `reproducible`:** across 2,000 random half-splits of the 48 seeds, the median cosine between the two
  halves' gradients beats the 95th percentile of the same cosine under no signal.

**What came out.**
- **Part A confirms the post-hoc finding on fresh data, for both roles** (first pre-registered reading).
  - At γ 0.5 the two halves agree at cosine 0.83 (gates) and 0.90 (orderer). The no-signal bars are 0.51 and 0.67.
  - At γ 0.8 they agree at 0.71 and 0.70, against bars of 0.54 and 0.65.
  - At γ 0.99 they do not agree beyond chance: 0.34 and 0.40.
  - So the gradient is reproducible at a short credit horizon and not detectable at M6's horizon with 48 seeds.
    "Not detectable" is not "empty": the γ 0.99 gates direction still raised the training reward
    (+2.79 ± 0.42).
  - For the orderer this is the first pre-registered reading on fresh data of a reproducible gradient. The post-hoc
    probes (probes/README.md) had shown short-horizon cosines of 0.78–0.92 on recorded rows; every earlier
    pre-registered check read the orderer at γ 0.99 only.
  - The orderer's γ 0.8 margin is the thinnest: 0.70 against 0.65.
- **Gates: `aligned`, by the registered rule, barely, and the margin is sensitive (see "Sensitivity" below).**
  - Stepping along the γ 0.5 gradient raised consumer units by P = +33.2 ± 11.0 per episode. That is 3.03 SE, just
    over the 3 SE bar, and about 0.85% of the base's 3,917 units.
  - It caused no deaths and cut run-down from 36% to 12–18% of episodes.
  - The γ 0.99 direction did nothing to units (−0.7 ± 9.9). The short-minus-long contrast is +33.9 ± 8.0 units:
    the horizon matters.
- **But the random control gained as much (read this before acting on `aligned`).**
  - The random direction in the gates' parameters gained P = +40.4 ± 12.8 units, and +66.1 ± 14.8 at the
    larger step. Its step was matched on the gates' policy change (KL), as registered.
  - The match is on the gates only. The gates role includes F40's shared trunk, so a step also moves the greedy
    turn heads. The random step moved them more than any gradient step at the same step size: fund turn 3–4×, accept
    turn 3–7×. The fund turn's order differs on
    33% / 41% of fund decisions (+0.1 / +0.3), against 8–13% for every gradient arm. The accept turn differs on
    0.55% / 1.0% of decisions, against ≤ 0.2% (table below).
  - Compared directly on the same episodes, the γ 0.5 gradient is not better than random on units: −7.2 ± 9.4.
  - Where the gradient does beat random (post hoc, one evaluation set) is the training reward (+5.8 ± 0.5) and
    run-down. Its run-down share is lower by 0.20 ± 0.03, and its end capacity ratio higher by +0.017 ± 0.002. It
    relieves run-down, as RL of the gates did in M6's pilot (EXP-0116).
  - The registered rule has no clause against the random control, so the reading stands as `aligned`. But the unit
    gain cannot be credited to the gradient's direction: on these episodes, an arbitrary step of the gates
    parameters (trunk included) gained as many units.
  - Why the random step gains units is **not diagnosed**. There was one random direction only. The random step
    also changed the turn heads' decisions far more, but per-episode Δ is not correlated with the fund-turn differ
    share (|r| ≤ 0.1), so that is a candidate channel, not a cause. The rows do not record which way the changed
    gate decisions went.
  - This comparison with random was made after the data. It is descriptive and does not change the reading.
- **Orderer: `flat`, underpowered.**
  - Along γ 0.5 the step *lost* units: P = −43.0 ± 13.5 (−3.2 SE). Along γ 0.8 it was +3.2 ± 12.2, and along γ 0.99
    +12.9 ± 11.9.
  - A `myopic_trap` needs both short directions below zero. γ 0.8 was not, so the reading is `flat`.
  - The SE (13.5) is above the 8-unit bar, so the reading is marked underpowered.
  - Every orderer perturbation tends to hurt: random lost 67.4 ± 11.7. All three gradient directions beat random
    on units (by +24 to +80; post hoc, descriptive).
  - So the orderer's short-horizon gradient is reproducible, and a step along it does not convert into units at
    these steps. At γ 0.5 it loses them, and it also lowers the whole-episode training reward (−1.45 ± 0.56).
  - No short-run gain was measured, so this run does not show a trade of later units for immediate ones. It shows
    only a loss, smaller than a random step's (+24.4 ± 8.8 over random).
- **Sensitivity of `aligned` (post hoc; not a re-reading, the registered reading stands).**
  - One episode, `ws-m4-es-train-v1-12-0004|454526640`, has a per-episode P of +1,256.
    - Its base scored 4,982 units.
    - Every gates arm gains +709 to +1,345 there, γ 0.99 (+709 / +863) and random (+1,132 / +1,278) included.
    - That is the base's unlucky trajectory, shared by all arms, not an effect of a direction.
  - Without that episode: P = +26.8 ± 8.9 (3.00 SE). Without the two largest |Δ| episodes: +24.7 ± 8.7 (2.83 SE).
  - Median per-episode P: +6.5 (106 episodes positive, 85 negative).
  - With the SE clustered by world (64 worlds × 3 episodes): 13.4, t = 2.48.
  - About 60% of the per-episode Δ variance is base noise shared by every arm (mean covariance between arms 18.2k
    against a variance of 29.9k). The γ 0.5 and random per-episode P correlate at 0.70. So every arm's P carries
    the same base-luck term, with an SD of about 10 units.
  - The registered rule (episode SE, 3 SE) decides the reading. These numbers say the margin over it is thin.
- **The test was noisier than designed.** The design assumed 72 units of paired noise, from EXP-0133's single
  forks, so 1 SE of about 5 units. Stepped arms change 3–31% of decisions, so each episode's Δ has an RMS of 140–250
  units, and the realised SE was 10–17 units. Only effects of about 30+ units could reach 3 SE.

**What changes (design.md D11).**
- **Gates:** `aligned` licenses a *proposal* for a short-horizon E3 pilot of the gates. It starts nothing.
  - The margin is thin and sensitive to one episode.
  - Before any pilot, the random-control result has to be diagnosed: if an arbitrary step of the gates parameters
    gains these units, a pilot's gain in units would not show that the gradient led it there.
  - The gradient's own post-hoc effect over random is run-down relief, from one evaluation set.
- **Orderer:** RL of the orderer from this policy at 12 producers stays closed, now also at short horizons. It is
  worded "does not convert at the tested steps", and the reading is underpowered.
- The independent read of F40 + v15 on fresh worlds at 12 and 42 producers stays open. It is not part of this
  change.

**What the size rule cut.** The − 0.3 arms and the tempered subsample did not run (sizes.json), so the **slope**
(the +0.3 step's Δ minus the −0.3 step's Δ, halved) is **not measured**, and nothing shows how the tempered
training policy moved. The random direction's +0.1 arm was kept.

## Run facts

| Phase | Tasks | Wall (32 workers) | Per item (timed 4-worker 2.1) |
|---|---:|---:|---|
| Setup (create → job start) | — | 53 s (SSH 28 s, upload 2 s, install 22 s) | 240 s assumed |
| Gradient set | 48 seeds × 4 siblings | ≈ 80 s | 65.7 s / seed (62.6) |
| Calibrations | 16 | ≈ 16 s | 17.7 s (22.5–28.6) |
| Evaluation | 192 world-episodes × 17 arms + 16 zero | 25.0 min | base 9.1 s (9.5), stepped 14.2 s (14.9–16.8), zero 15.1 s |

- No slowdown at 32 workers (EXP-0133 saw 1.6×). Job 13:10:19 → 13:37:53 UTC. The pull, stop and terminate took 5 s.
- The watchdog pulled every 6 min (4 pulls). No guard fired.
- After the run, `runpodctl pod list` was empty.
- Validity:
  - Both zero-step arms (8 episodes each) are exact.
  - 3,280 evaluation rows (192 base + 3,072 stepped + 16 zero), none missing. 48 gradient seeds.
  - `problems: []`, `void_steps: []`.

## Gates

### Part A (D3)

| discount | median split-half cosine | null 95th pct | reading |
|---|---:|---:|---|
| γ 0.5 | 0.832 | 0.507 | reproducible |
| γ 0.8 | 0.710 | 0.544 | reproducible |
| γ 0.99 | 0.342 | 0.676 | not_reproducible |

### Part B (D7, D8): `aligned`, deciding direction γ 0.5

| direction | P units | P training reward | slope | split-half cosine |
|---|---|---|---|---:|
| γ 0.5 | **+33.2 ± 11.0** | +9.80 ± 0.56 | not measured (− arms cut) | 0.832 |
| γ 0.8 | +18.1 ± 11.4 | +9.65 ± 0.54 | not measured | 0.710 |
| γ 0.99 | −0.7 ± 9.9 | +2.79 ± 0.42 | not measured | 0.342 |
| random | +40.4 ± 12.8 | +4.03 ± 0.63 | not measured | — |

Base: 3,916.6 units per episode, 0 deaths, run-down share 0.365, starved share 0.672 (192 episodes).

| arm | ε | Δ units | Δ reward | deaths | run-down (base 0.365) | starved (base 0.672) | differing share |
|---|---:|---|---|---:|---:|---:|---:|
| γ 0.5 +0.1 | 0.088 | +26.4 ± 12.2 | +7.13 ± 0.57 | 0 | 0.177 | 0.672 | 0.032 |
| γ 0.5 +0.3 | 0.166 | +40.0 ± 12.4 | +12.47 ± 0.67 | 0 | 0.115 | 0.667 | 0.059 |
| γ 0.8 +0.1 | 0.093 | +13.0 ± 11.0 | +7.15 ± 0.52 | 0 | 0.156 | 0.667 | 0.034 |
| γ 0.8 +0.3 | 0.174 | +23.2 ± 14.0 | +12.15 ± 0.67 | 0 | 0.083 | 0.667 | 0.062 |
| γ 0.99 +0.1 | 0.043 | −5.2 ± 10.3 | +1.81 ± 0.45 | 0 | 0.245 | 0.667 | 0.030 |
| γ 0.99 +0.3 | 0.092 | +3.8 ± 11.6 | +3.77 ± 0.50 | 0 | 0.182 | 0.682 | 0.063 |
| random +0.1 | 7.926 | +14.7 ± 12.9 | +2.11 ± 0.64 | 0 | 0.344 | 0.677 | 0.040 |
| random +0.3 | 14.629 | +66.1 ± 14.8 | +5.94 ± 0.74 | 0 | 0.354 | 0.635 | 0.072 |
| all −0.3 arms | — | cut | | | | | |

Turn heads moved by the gates step (`differ_turns`: share of greedy turn decisions that differ from the base; the
orderer arms change none):

| arm | fund turn | accept turn |
|---|---:|---:|
| γ 0.5 +0.1 / +0.3 | 0.078 / 0.118 | 0.0009 / 0.0016 |
| γ 0.8 +0.1 / +0.3 | 0.086 / 0.124 | 0.0011 / 0.0020 |
| γ 0.99 +0.1 / +0.3 | 0.082 / 0.128 | 0.0008 / 0.0016 |
| random +0.1 / +0.3 | 0.329 / 0.412 | 0.0055 / 0.0104 |

- **Controls and contrast** (paired by episode): γ 0.5 − γ 0.99 = +33.9 ± 8.0 units (`horizon_matters`), +7.01 ±
  0.46 reward; γ 0.8 − γ 0.99 = +18.8 ± 7.6 units (`horizon_matters`), +6.86 ± 0.41 reward.
- **Against the random control** (post hoc, descriptive): γ 0.5 − random = −7.2 ± 9.4 units, +5.78 ± 0.53 reward;
  γ 0.8 − random = −22.3 ± 9.0 units, +5.62 ± 0.50 reward. Mean end capacity ratio: base 0.769, γ 0.5 +0.3 0.803,
  random +0.3 0.780.
  γ 0.5 − random, run-down share −0.20 ± 0.03, end capacity ratio +0.017 ± 0.002 (mean of the two steps).
- **Sensitivity** (post hoc, not a re-reading): see "In plain language". Without one outlier episode P is
  3.00 SE, without two 2.83 SE; the world-clustered SE gives t = 2.48.
- **Side effects:** no deaths in any arm. The short-horizon + arms cut run-down to a quarter to a half of the base's (0.083–0.177 vs 0.365);
  starvation unchanged. Both side-effect clauses of `aligned` hold.
- **Tempered subsample:** not run (cut by the size rule).

## Orderer

### Part A (D3)

| discount | median split-half cosine | null 95th pct | reading |
|---|---:|---:|---|
| γ 0.5 | 0.899 | 0.667 | reproducible |
| γ 0.8 | 0.696 | 0.646 | reproducible |
| γ 0.99 | 0.396 | 0.672 | not_reproducible |

### Part B (D7, D8): `flat`, underpowered (largest short SE 13.5 > 8)

| direction | P units | P training reward | slope | split-half cosine |
|---|---|---|---|---:|
| γ 0.5 | −43.0 ± 13.5 | −1.45 ± 0.56 | not measured | 0.899 |
| γ 0.8 | +3.2 ± 12.2 | +0.13 ± 0.50 | not measured | 0.696 |
| γ 0.99 | +12.9 ± 11.9 | +0.43 ± 0.48 | not measured | 0.396 |
| random | −67.4 ± 11.7 | −3.94 ± 1.09 | not measured | — |

| arm | ε | Δ units | Δ reward | deaths | run-down (base 0.365) | starved (base 0.672) | differing share |
|---|---:|---|---|---:|---:|---:|---:|
| γ 0.5 +0.1 | 0.205 | −31.2 ± 12.9 | −1.17 ± 0.60 | 0 | 0.354 | 0.661 | 0.134 |
| γ 0.5 +0.3 | 0.327 | −54.9 ± 17.1 | −1.74 ± 0.65 | 0 | 0.349 | 0.672 | 0.204 |
| γ 0.8 +0.1 | 0.202 | +1.8 ± 13.2 | +0.09 ± 0.55 | 0 | 0.328 | 0.661 | 0.118 |
| γ 0.8 +0.3 | 0.324 | +4.5 ± 13.5 | +0.17 ± 0.59 | 0 | 0.365 | 0.672 | 0.183 |
| γ 0.99 +0.1 | 0.184 | +16.4 ± 12.8 | +0.61 ± 0.55 | 0 | 0.401 | 0.677 | 0.093 |
| γ 0.99 +0.3 | 0.295 | +9.3 ± 12.9 | +0.26 ± 0.55 | 0 | 0.370 | 0.682 | 0.150 |
| random +0.1 | 13.928 | −13.3 ± 13.4 | −1.38 ± 1.41 | 0 | 0.354 | 0.667 | 0.129 |
| random +0.3 | 34.788 | −121.5 ± 15.6 | −6.51 ± 1.46 | 0 | 0.333 | 0.714 | 0.308 |
| all −0.3 arms | — | cut | | | | | |

- **Controls and contrast:** γ 0.5 − γ 0.99 = −55.9 ± 10.5 units, −1.89 ± 0.43 reward; γ 0.8 − γ 0.99 = −9.7 ± 7.9
  units. `horizon_matters` false for both.
- **Against the random control** (post hoc, descriptive): γ 0.5 / 0.8 / 0.99 − random = +24.4 ± 8.8 / +70.6 ± 11.1 /
  +80.3 ± 10.8 units.
- **Side effects:** no deaths. Run-down and starvation within a few points of the base, except random +0.3
  (starved 0.714).
- **Tempered subsample:** not run (cut by the size rule).

## Conclusions

1. **The credit horizon, as measured.** From F40 + v15 at 12 producers, E3's gradient is reproducible on fresh seeds
   at γ 0.5 and 0.8 for both the gates and the orderer, and not detectable at γ 0.99 with 48 seeds. M6's "absent"
   (EXP-0127, EXP-0130) was a reading at γ 0.99 only.
2. **Gates `aligned`, barely and sensitively** (P +33.2 ± 11.0 along γ 0.5, 3.03 SE, no side-effect cost).
   - Post hoc: 3.00 SE without one outlier episode, 2.83 without two, t = 2.48 with world-clustered SE.
   - A random step matched on gate KL gained as much (+40.4 ± 12.8), so the unit gain is not specific to the
     gradient's direction.
   - Separately, that random step moved the turn heads more than the gradient steps (fund turn 3–4×, accept turn
     3–7×).
   - Post hoc, on this evaluation set, the gradient beats random on run-down relief (training reward +5.8 ± 0.5).
   - The cause of the random gain is not diagnosed: one random direction; trunk / turn-head channel not separated;
     gate-flip direction not recorded.
3. **Orderer `flat`, underpowered.** Its reproducible γ 0.5 gradient loses units when stepped (−43.0 ± 13.5). It
   also loses training reward; no short-run gain was measured.
   Orderer RL from this policy at 12 producers stays closed at short horizons too.
4. **Noise.** The realised SE is 10–17 units, against about 5 designed. Each stepped arm changes many decisions, so
   per-episode Δ has an RMS of 140–250 units, not the 72 of a single fork.
5. **Not measured:** the slope (− arms cut) and the tempered subsample (cut).
