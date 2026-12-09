# EXP-0173: DAgger at 42 producers, round B (rebuild ruling 74): stopped at the gate, `no_convergence` (`s4` 47,832 units against `s3`'s 48,734 on the held-out 42-producer worlds, −1.9%)

**Plain English.** Round A (EXP-0172) gave `s3`, which took the student from 0.46 to 0.85 of R at 42 producers. Round
B repeated the step on the same 16 training world-episodes, now driven by `s3` itself (healthier states than round A's
`s2`-driven half), with the labeller solving every cycle up to cycle 16 and every eighth after (ruling 73), and fitted
`s4` warm from `s3` on all the labels so far (12-producer rounds 0-2, rounds A and B at 42). The pre-stated gate asked
whether `s4`'s units on 4 held-out 42-producer training world-episodes exceed `s3`'s recorded 48,734. **They do not:
47,832 (−1.9%); the run stopped there (`no_convergence`) and the V reads were not played.** The round is not expected to
remove the over-acceptance loss by itself (ruling 75): the default acceptance takes orders the supplier holds no inputs
for, which labels do not teach.

## Results

**Gate** (no death; demand digests equal to `s3`'s recorded rows):

| world-episode | `s4` | `s3` (EXP-0172) |
|---|---|---|
| ws_loaded calm-001 | 20,495 | 21,460 |
| ws_loaded calm-006 | 18,361 | 18,309 |
| ws_loaded shocked-256 | 1,324 | 1,563 |
| ws_wide calm-004 | 7,652 | 7,402 |
| **sum** | **47,832** | **48,734** |

**Round B:** 16 rollouts driven by `s3`, no death; 420 labeller solves; 17,640 producer and 83,218 orderer records.
**The fit:** warm from `s3` (no copy re-choice), played epoch 2 of 6 (the held-out score best early), not diverged, 704
s; the 42-producer records 10.0% of the producer and 45.6% of the orderer training sample; **peak RSS 11.7 GB** (on a
16 GB ccx23: a further round adding records needs a larger type or a thinner sample).

**The labels rose, the student did not follow** (from the events; `label_levels_by_tier.sql`, `level_cut_by_tier.sql`):
- round B's `s3`-driven labels on `ws_wide`, mean of the positive level labels: intermediate **6.60**, final 5.35
  (round A: `s2`-driven 4.29 / 2.74, reactive-driven 9.49 / 5.32; the labeller's own level in its V-42 plays 10.5 /
  10.4); on `ws_loaded` 10.1 / 8.5 (round A 9.5-10.6 / 8.4-8.6);
- `s4`'s own level on the gate worlds against `s3`'s (ask + position on unbound positive asks): `ws_wide` calm-004
  intermediate 3.28 against 3.47 (asks 9,211 against 8,871), `ws_loaded` calm-001 16.3 against 17.3, calm-006 15.6
  against 15.2: the fit on rounds A + B left the intermediate tier's level where `s3` had it.

**Measured labeller prices per solve** (the amendment's per-cycle seconds; they size any later step):

| class | cycles 1-16 (dense) mean / max | after cycle 16 mean / max |
|---|---|---|
| ws_wide calm | 30.5 / 432 s | 5.1 / 8.9 s |
| ws_wide shocked | 37.6 / 385 s | 4.8 / 7.4 s |
| ws_loaded calm | 2.3 / 11.4 s | 2.3 / 5.5 s |
| ws_loaded shocked | 2.0 / 6.8 s | 1.5 / 4.8 s |

The dense early cycles cost 6-7 x the later ones on `ws_wide` (the trailing utilisation is still empty there); the
longest rollout took 1,272 s.

## Check (a) of the fit (ruling 76): `elsewhere`

**Question.** Does `s4`'s level head reproduce the labels it was fitted on at 42, or does it under-predict them (a fit
that the pooled 12-producer records diluted)? `train/rb_fit_check42.py` evaluated `s4` at its played epoch on the kept
42-producer records (48 files: round B, round A by driver, and the two held world-episodes' files, `held42`), no play,
no refit; pre-stated: `fit_at_42` when its mean predicted level on round B's records is under 0.8 of the mean label in
the `ws_wide` intermediate cell or over all of round B. The per-epoch reading (selection against dilution) cannot be
made from this fit: it kept only the played epoch's checkpoint.

**Answer: `elsewhere`.** On round B the predicted level is 0.978 of the label in the `ws_wide` intermediate cell and
1.005 over all of round B; the head beats each cell's constant predictor (deviance ratio 0.31-0.69 on round B).

| cell (round B) | predicted level | label | deviance / constant's |
|---|---|---|---|
| ws_wide intermediate | 5.39 | 5.50 | 0.43 |
| ws_wide final | 3.61 | 3.35 | 0.69 |
| ws_loaded intermediate | 7.26 | 7.36 | 0.31 |
| ws_loaded final | 4.87 | 4.97 | 0.54 |

- Round A by driver: the same, within -9% to +24% (the reactive-driven `ws_loaded` intermediate 1.24, the `s2`-driven
  `ws_wide` intermediate 0.91).
- **Held-out 42-producer worlds:** the head over-predicts (1.09-1.36 of the label) and on `ws_wide` intermediate does
  worse than the constant (deviance ratio 1.15): it does not generalise well to unseen 42-producer worlds.
- Shares of the 42-producer level deviance: round B 0.53, round A reactive-driven 0.26, `s2`-driven 0.21.
- One opposite pull: `ws_wide` intermediate at position 3-5, the reactive-driven labels below the prediction (-0.80)
  and the `s2`-driven above (+0.60).
- The label means per arm x family x tier reproduced from the recorded `label_decision` rows (EXP-0172's and this
  dataset, verified against their manifests) equal the records' in all twelve cells.

**Reading.** The student reproduces the labels on the states it was labelled on; it is not under-fitted at 42. The
labels themselves ask for less there: round B's `ws_wide` intermediate labels average 5.5 against the labeller's own
10.5 in its V-42 plays (the labeller labels the student's leaner states with a leaner level). What keeps `s4` under R
is not the fit of the level head: it is the states the students reach (and their acceptance, EXP-0174), and how a
level labelled on lean states carries to the student's own play.

**Run.** ccx13 179673553 (AMD EPYC-Milan) at a9049404, launched in the foreground, alive check passed; size estimate
0.286, guard 0.429, stop 451 s; run 136 s, rc 0, recompute MATCH; worker life **0.227** → stage 3 (billed **65.202**,
room **3.268**). Its ledger worker 1.064 → stage 3 (DIAGNOSTICS 69). Files: `artifacts/fitcheck/` (`reading.json`,
`raw.json`, size, exits, stamps, host).

## Run

- Pre-registration `rb_prereg_dagger_42b_v1` **7b1c9b09** (frozen at aa1be656; the superviser's pricing: `s3`'s states
  priced like round A's reactive driver's, not measured; allowance 7.7); run commit ef06c7d6; ccx23 179659137 (x86),
  launched in the foreground, alive check passed (guard and watchdog alive, state file stop 7.992).
- Size: 16 world-episodes, estimate 5.121, guard 7.682, stop 6,592 s. Run 2,871 s, rc 3 (`stopped:no_convergence`),
  recompute **MATCH**; worker life **3.433** → stage 3 (billed **63.911**, room 4.559). Its freeze's ledger worker 0.922
  → the reserve (standing rule).

## Events

Every play recorded (round B's rollouts with `label_decision` and `decision_intent`; the gate plays with their intent):
dataset **`EXP-0173-dagger42b`** at `/srv/research/event-data/EXP-0173-rb-dagger42b/run/read/events/dataset`, outside
git; verify MATCH. Manifest `artifacts/run/events/manifest.json` (sha256 a9dbaa0a…). Round B's record files at
`/srv/research/event-data/EXP-0173-rb-dagger42b/run/read/records/rB`, outside git.

## Files

- `artifacts/run/read/`: `reading.json`, `round_b_rows.jsonl` (each rollout's solves by cycle), `gate_rows.jsonl`, the
  fit (`fits/s4.json`), `models/s4.pt`, the size and exit markers; `artifacts/run/`: stamps, host, logs.

## Conclusions

- **A second DAgger round at 42 did not converge:** −1.9% on the held-out training worlds; `s4` is not a candidate.
- **The labels on `s3`'s states carry a higher intermediate level than round A's `s2`-driven ones, but the fit did
  not move the student's level:** what labels on these states teach at 42 is not reaching the intermediate tier's
  quantity; with the over-acceptance (ruling 75) still in place, more rounds of the same kind are not the remedy.
- **Next:** the director's (step 2, the accept arm, was built for `s4` and is held for the director's choice of
  student).
