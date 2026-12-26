# EXP-0199: stage 0, the signal check (add-champion-iteration-2 task 2.2): direction_only

**Play only; not an acceptance read.** The check the search must pass before it runs (design D3): `s7` perturbed in
search space v1, a 26-number vector θ on top of `s7`, on EXP-0194's 128 training worlds.

## Plain English

**The question.** The next stack is to improve on `s7` by learning from the result of its own play: a search over 26
numbers on top of `s7` (its stock floor, expansion press, level head, investment toggles and accept head). Before any
search: does such a search see a reproducible direction of improvement? And does a step along that direction raise the
paired objective on worlds neither estimate used?

**What was played.**
- **The objective,** paired: each play is compared with `s7`'s play of the same world-episode, by the fill of the orders
  placed after cycle 30, less penalties in the gate's own terms. A penalty is charged for a death `s7` did not suffer,
  for working capacity under 0.98 of `s7`'s, and for the worst-served consumer more than 0.01 under `s7`'s.
- **The pairs:** 24 random directions, each played as a +/- pair on two independent halves of the worlds (16 worlds
  each): 1,536 plays.
- **The direction:** from all 48 pair differences. Steps of 0.5, 1 and 2 typical perturbations along it were each played
  on the 64 held worlds.

**The answer: `direction_only`.** The search sees a direction, and it is strongly reproducible. But no step along it
improves on `s7`.
- **The direction is real.** Over the 24 pairs, a pair's difference on one half predicts its difference on the other:
  the correlation is **0.851**, against a 95th percentile of **0.338** for shuffled pairs. The two halves' estimated
  directions agree at a cosine of 0.845.
- **No step gains.** Along the direction, J on the held worlds is −0.002 (±0.002), −0.007 (±0.003) and −0.036 (±0.010)
  at steps 0.5, 1 and 2. None is above 3 SE.
  - The fill itself hardly moves (+0.001, −0.001, −0.004 on average).
  - What grows is the penalty: working capacity under 0.98 of `s7`'s on 5, 8 and 17 of the 64 worlds, and the
    worst-served consumer on 6, 14 and 20. No step play died.
- **Random perturbations hurt `s7` on average:** fill −0.021 and penalties 0.043 over the pair plays.

**What the reading means.** `s7` sits near a local optimum of search space v1 under the gate's guards. The perturbations
mostly differ in how much they hurt, and the reproducible direction points towards hurting less, not towards gaining:
along it the fill does not rise above `s7`'s. In the direction, the largest components are:
- the upgrade toggles: raw +0.71, final +0.29, intermediate −0.28;
- the intermediate tier's level-head scale, −0.31;
- the raw restoration toggle, +0.24.

**What changes (D3, stated before the play).** `direction_only`: the search (2.3) does not run as planned. The director
reads the perturbed plays' events first, and the user hears the result. D3's fallback is the hindsight planner's value
targets.

## Results

- **Calibration** (`steps.json`):
  - 23 of 26 parameters kept, each step changing about 2% of the decisions it acts on.
  - **Dropped** (under 1% at the cap): `acc_logit_final`, `acc_logit_mid` (the accept head's decline logit moves no
    decision within ±4), and `gate_expand_raw`.
  - `floor_c_final` reads 3.3%, flagged `high`.
- **The signal:** the correlation of the pair differences 0.851, null 95th percentile 0.338, `corr_holds`; the halves'
  cosine 0.845. The differences on half A have mean −0.024 (sd 0.192), on B −0.009 (sd 0.081).

| step | J over H (SE) | fill gain | worlds penalised (of 64) | gains |
|---:|---:|---:|---:|---|
| 0.5 | −0.0021 (0.0017) | +0.0007 | 10 | no |
| 1 | −0.0071 (0.0026) | −0.0012 | 20 | no |
| 2 | −0.0358 (0.0098) | −0.0041 | 30 | no |

- **`s7`'s base fill** on the 96 planned worlds: 0.9745 after W.

## Validity

- **On the worker:**
  - the run valid: 1,824 plays (96 base, 1,536 pairs, 192 steps), no failure;
  - every planned play present, and every step play's θ equal to `step_theta`;
  - the dataset verified.
- **Recompute MATCH on the worker:**
  - the calibration's inputs re-hashed (EXP-0194's record files against `round.json`, the live logs), `calibrate`
    re-run on them and equal to `steps.json`;
  - the reading rebuilt equal;
  - the dataset's episodes exactly the 327 recorded plays', their units equal to the event query;
  - two replays exact.
  - The intermediates were deleted after it.
- **On the research VM:** the dataset verified again (MATCH, 267 MB).

## Run

- **Pre-registration:** `openspec/changes/add-champion-iteration-2/notes/2.2.md`, frozen at db3110d7 (sha256
  `3715d92d…`). The driver is `train/champion2_search.py` at 829d3236, the run commit db3110d7, with the suite ledger
  complete there.
- **Worker:** ccx33 183029902, launched in the foreground; the alive check passed.
- **Timing:** estimate 16.016 against the line 25. The stop was lowered from 37.5 to 24.023 at 12:41:09Z.
  - The plays ran 12:37 to 13:53Z, then the recompute (9 min, with the calibration re-run).
- **Cost:** worker life **12.473 vCPU-h**, in I2.

## Events

- **Dataset:** `EXP-0199-champion2-signal` at
  `/srv/research/event-data/EXP-0199-champion2-signal/run/bf/events/dataset` (outside git, 267 MB): 327 recorded plays,
  a seeded tenth of the pairs and every step play, with `decision_intent`. Manifest: `artifacts/manifest.json`.
- The calibration's live logs are at `.../run/bf/live/` (4.1 MB).

## Conclusions

- **`direction_only`.** Search space v1 holds a strongly reproducible direction (correlation 0.851 against a null of
  0.338), but every step along it leaves the fill where `s7` has it and raises the guard penalties. `s7` is near a local
  optimum of these 26 numbers under the gate's guards.
- **Next (D3):** the director reads the perturbed plays' events; the user hears the result; the fallback is the hindsight
  planner's value targets.
