# EXP-0165: the fund signal read (rebuild ruling 56): on the training worlds, `spend_receipts` is `level` with `spend_cutoff` for every stack; it removes almost every unfunded ask and leaves more of the fund idle in the raw tier

**Plain English.** Every cycle the investment fund is split into producer budgets; under today's world rule
(`spend_cutoff`, ADR-0068) a producer's share follows its held cut-off price. EXP-0163 found a loop in that rule on two
fresh worlds: a teacher that orders many investments raises the raw producers' price, the fund moves to them, and the
intermediate producers' input orders go unfunded. The user asked for a proper read of the other budget-first signal,
`spend_receipts` (a producer's share follows its averaged receipts, with a 10% equal floor, ADR-0066), on the training
worlds before deciding anything about the world rule. This read plays every training world at 12 producers (83
world-episodes) with R's four reference members, the present teacher and the stage-B teacher, each under both signals.
**Under `spend_receipts` no stack delivers more or fewer units in any cell beyond the noise**: the differences are 0.0
to 0.6% and every one reads `level`; nobody dies under either signal. **What changes is the funding:** the stage-B
teacher's unfunded input units fall from 47,447 to 63, R's plays lose their 22 world-episodes with starved
intermediates, and the stage-B teacher ends with 4% more working capacity (11% on T-hard). **The cost is idle
tokens:** with R and the present teacher the raw producers keep 22 to 25% of the fund unspent under `spend_receipts`,
against 6 to 9% under `spend_cutoff`. The world rule is the user's to choose.

- **Run:** ccx23 179485052 at ae4a6068 (pre-registration `rb_prereg_fund_signal_v1` `4a32171b…`), 996 jobs at 12 in
  1,497 s (stop 5,750 s), recompute MATCH; worker life **1.917** vCPU-h, booked to the reserve (allowance 7.4; 2.7 held
  for DAgger's round 3); GUARD 7. Rows: `artifacts/read/` (`reading.json`, `rows.jsonl`, `run.json`, `sizes.json`).
- **The 42 part was cut by ruling 56's pinned cut order** (the stage-B teacher at 42 first, then the whole 42 part; 12
  never cut): the three 42-producer worlds × both signals would have added about 36,000 CPU-s (the stage-B teacher at
  42 priced at 4,505 s per episode from EXP-0163, the present teacher at 1,337 s from EXP-0160), far over the 7.4
  allowance. No 42-producer cell is read.
- **Validity:** `valid`; every one of the **498 `spend_cutoff` plays equals its recorded row** (EXP-0159 attempt 4's grid
  for the members and the present teacher, EXP-0162 attempt 2 for `invest:utilg`) on units, deaths, r_end and held stock.
- `spend_receipts` exactly as ADR-0066 defines it (`domain/budget_first.py`, floor 1/10, average 1/2; the file pinned
  by hash); nothing tuned.

## Units: receipts − cutoff, paired per world (3 SE)

| stack | cell (world-episodes) | d | SE | label | receipts / cutoff: units, working capacity at the end, full-order share, worst fill |
|---|---|---|---|---|---|
| R | all T (83) | −1.3 | 4.0 | level | 1.000, 0.985, 1.003, 1.000 |
| R | T-hard (16) | −7.3 | 19.3 | level | 0.999, 0.983, 1.008, 1.000 |
| R | `sparse_wide` calm (16) / shocked (8) | +0.2 / +0.6 | 0.2 / 0.4 | level / level | 1.001 / 1.001 units |
| R | `ws_loaded` calm (39) / shocked (20) | −3.3 / +0.8 | 7.2 / 8.9 | level / level | 0.999 / 1.000 units |
| present | all T | +10.3 | 9.2 | level | 1.003, 0.997, 1.001, 1.001 |
| present | T-hard | +56.9 | 46.4 | level | 1.006, 0.993, 1.003, 0.999 |
| present | `sparse_wide` calm / shocked | 0.0 / +1.4 | 0.0 / 0.8 | level / level | 1.000 / 1.003 units |
| present | `ws_loaded` calm / shocked | +5.1 / +32.1 | 7.9 / 35.0 | level / level | 1.001 / 1.006 units |
| stage B | all T | +18.3 | 13.6 | level | 1.005, **1.041**, 1.001, 1.002 |
| stage B | T-hard | +68.1 | 66.3 | level | 1.006, **1.114**, 1.003, 1.007 |
| stage B | `sparse_wide` calm / shocked | +0.1 / −0.1 | 0.1 / 0.9 | level / level | 1.000 / 1.000 units |
| stage B | `ws_loaded` calm / shocked | +25.3 / +26.4 | 26.8 / 21.5 | level / level | 1.005 / 1.005 units |

- **Deaths:** none under either signal for any stack; no death under `spend_receipts` where `spend_cutoff` survives.
- **The stage-B teacher against the present teacher on T-hard:** +416.9 (SE 108.0) under `spend_cutoff`, +428.0 (SE
  94.3) under `spend_receipts`, ahead on 16 of 16 under both.

## Fund tables (each stack's plays summed; R's members over their 4 × 83 plays)

| stack, signal | input units unfunded | investment asks unfunded | world-episodes with starved intermediates (< 5% of the fund in the last quarter) | unspent share of the fund: raw / intermediate / final | intermediates' budget share, first → last quarter | raw tier's cut-off, first → last quarter |
|---|---|---|---|---|---|---|
| members, cutoff | 637 of 3.10 M | 1,396 of 414 k | 22 | 0.090 / 0.000 / 0.000 | 0.135 → 0.144 | 5.3 → 6.4 |
| members, receipts | 44 of 3.10 M | 1 of 412 k | 0 | **0.222** / 0.000 / 0.000 | 0.131 → 0.125 | 4.4 → 5.8 |
| present, cutoff | 109 of 703 k | 64 of 100 k | 3 | 0.056 / 0.000 / 0.000 | 0.149 → 0.145 | 2.8 → 2.3 |
| present, receipts | 77 of 703 k | 0 of 100 k | 0 | **0.252** / 0.000 / 0.000 | 0.108 → 0.112 | 2.1 → 2.0 |
| stage B, cutoff | **47,447 of 745 k** | 1,299 of 60 k | 3 | 0.091 / 0.048 / 0.114 | 0.173 → 0.149 | 12.0 → 14.9 |
| stage B, receipts | **63 of 692 k** | 0 of 60 k | 0 | 0.119 / 0.049 / 0.090 | 0.161 → 0.173 | 12.4 → 15.8 |

## Conclusions

- **On the training worlds the fund signal does not change units, deaths or the guards' measures for any stack.**
  The loop EXP-0163 found (DIAGNOSTICS 64) shows on T only as unfunded asks the stage-B teacher absorbs: 6.4% of its
  input units unfunded under `spend_cutoff`, none lost in units.
- **`spend_receipts` removes almost every unfunded ask** and the starved intermediates, and lets the stage-B teacher
  keep more working capacity; **its cost is a larger idle share of the fund** in the raw tier (22 to 25% for R and the
  present teacher), from the equal floor and the raw tier's receipts.
- The world rule is the user's (rebuild ruling 56); nothing here is chosen for the teacher (ruling 22(b)).
