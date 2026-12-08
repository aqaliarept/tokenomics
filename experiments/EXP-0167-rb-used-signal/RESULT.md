# EXP-0167: the use-factor read (rebuild ruling 58 as amended): valid; all three refinements are `level` with plain receipts in units for every stack, no new death; `asked` and `burnt` bring the idle fund back near `spend_cutoff`'s, `need` halfway; C's predicted loop does not show

**Plain English.** The user adopted receipts as the fund's share signal (ruling 57): each producer's budget follows
the tokens it received. Receipts cured the loop that starved intermediate producers under `spend_cutoff`, but left
22–25% of the fund idle, almost all of it held by raw producers that buy little. The user proposed a refinement: shrink
the share of a producer that does not use its budget. Three readings of "use" were built (`domain/budget_used.py`): **A
`asked`**, a cycle counts as used when the producer asked for anything; **B `need`**, the part of its budget its asks'
funding targets would take; **C `burnt`**, the part of its budget its own orders actually spent at auction. Each
multiplies the producer's averaged receipts by a **use factor** (the average of the used part). This read played every
training world at 12 producers (83 world-episodes) with R's four members, the present teacher and the stage-B teacher
under A, B and C, against the plain-receipts and cut-off rows EXP-0165 recorded. **No refinement changes units, deaths or
any guard's measure for any stack** (every cell `level`, ratios 0.997–1.003). **What they change is the idle fund:**
under A and C the share of the fund never spent falls from 22% to about 10% for R and from 25% to about 11% for the
present teacher, close to `spend_cutoff`'s 6–9%, while the unfunded asks and starved intermediates that receipts removed
stay removed. B goes halfway (15–16%). For the stage-B teacher A and C take it from 26% to 22%, B raises it to 27%. The
risk the director predicted for C (a producer whose bids lose on price spends nothing, is cut, and bids lower still)
does not show: input units funded and never accepted are no higher under C than under A or B, and no tier starves. The
choice of signal is the user's.

- **Run:** ccx23 179530777 at f0c91cb4 (pre-registration `rb_prereg_used_signal_v1` `933c160f…`; per-job pricing at each
  job's EXP-0165 receipts twin × 1.5, a named deviation from DIAGNOSTICS 61 agreed by the superviser and the director;
  allowance 6 from the reserve); 1,524 jobs, estimate 3.93, guard 5.89, stop 5,081 s; run rc 0 in 2,163 s, recompute
  MATCH; worker life **2.657** vCPU-h (the reserve); GUARD 6. AMD EPYC-Milan. Rows: `artifacts/read/` (`reading.json`,
  `rows.jsonl`, `run.json`, `sizes.json`).
- **Validity:** `valid`; the 30 plain-receipts replays (the first world-episode of each family × regime cell and of
  T-hard, every stack) equal their EXP-0165 rows (units, death, r_end, held); every row ran under its job's signal, read at
  reset.
- **The events rule (CLAUDE.md, "Events first") is not applied to this read:** it was launched at 08:55Z, before the rule
  (2026-12-08), and the rebuild's drivers had no event writer until 07d9a626 (`eval/events/rb_record.py`). No dataset.

## Units: each refinement − plain receipts, paired per world (3 SE)

| stack | signal | all T (83): d, SE, label | T-hard (16): d, SE, label | units / receipts (all T) | working capacity, full orders, worst fill (all T) |
|---|---|---|---|---|---|
| R | A `asked` | +3.7, 6.0, level | +23.1, 30.8, level | 1.0010 | 1.002, 1.000, 0.999 |
| R | B `need` | +5.3, 5.1, level | +14.0, 25.7, level | 1.0015 | 1.002, 1.000, 1.001 |
| R | C `burnt` | +7.5, 4.6, level | +28.0, 23.0, level | 1.0020 | 1.010, 1.001, 1.001 |
| present | A | −3.3, 3.5, level | −27.1, 16.1, level | 0.9991 | 0.997, 0.999, 0.999 |
| present | B | +1.0, 3.6, level | −2.3, 17.3, level | 1.0003 | 1.008, 1.001, 1.000 |
| present | C | −0.7, 3.3, level | −6.9, 15.7, level | 0.9998 | 1.004, 1.000, 1.000 |
| stage B | A | +0.3, 0.7, level | +3.1, 3.6, level | 1.0001 | 1.004, 1.000, 1.000 |
| stage B | B | +2.5, 2.1, level | +13.8, 10.3, level | 1.0006 | 1.007, 1.000, 1.000 |
| stage B | C | +2.4, 1.6, level | +12.8, 8.0, level | 1.0006 | 1.006, 1.000, 1.001 |

Every family × regime cell is `level` as well (`reading.json` `cells`). **No death under any refinement** where plain
receipts survived. The stage-B teacher against the present teacher on T-hard: A +458 (SE 100), B +444, C +448, receipts
+428, cutoff +417; ahead on 16 of 16 under every signal.

## The fund (summed over each stack's plays)

| stack | signal | share of the fund never spent (raw tier) | input units granted nothing | world-episodes with starved intermediates | burnt share of the budget: total (raw) | input units funded, never accepted |
|---|---|---|---|---|---|---|
| R's members (4 × 83) | cutoff | 9.1% (9.0%) | 637 of 3.10 M | 22 | — | — |
| | receipts | 22.2% (22.2%) | 44 | 0 | 0.744 (0.289)* | 17.0%* |
| | **A** | **9.5%** (9.5%) | 49 | 0 | 0.887 (0.410) | 13.5% |
| | B | 15.5% (15.4%) | 44 | 0 | 0.826 (0.234) | 13.6% |
| | **C** | **9.7%** (9.7%) | 51 | 0 | 0.887 (0.422) | 13.2% |
| present | cutoff | 5.7% (5.6%) | 109 of 703 k | 3 | — | — |
| | receipts | 25.2% (25.2%) | 77 | 0 | 0.725 (0.222)* | 1.8%* |
| | **A** | **10.8%** (10.8%) | 80 | 0 | 0.887 (0.340) | 1.5% |
| | B | 16.3% (16.2%) | 68 | 0 | 0.832 (0.187) | 1.6% |
| | **C** | **11.2%** (11.2%) | 75 | 0 | 0.883 (0.355) | 1.6% |
| stage B | cutoff | 25.4% (9.1%) | 47,447 of 745 k | 3 | — | — |
| | receipts | 25.8% (11.9%) | 63 | 0 | 0.755 (0.579)* | 0.3%* |
| | A | 22.0% (5.9%) | 69 | 0 | 0.777 (0.718) | 0.5% |
| | B | 27.5% (11.4%) | 50 | 0 | 0.722 (0.523) | 0.5% |
| | C | 22.1% (6.3%) | 64 | 0 | 0.775 (0.720) | 0.5% |

\* From the 30-job receipts neutrality sample only (5 world-episodes per stack): EXP-0165's rows carry neither field; the
cut-off column has none. **The restoration risk:** restoration asks granted nothing ≤ 1 of 28–124 k per stack and signal;
the restoration accept delay is unchanged (≥ 99% accepted in the cycle asked); the raw tier's working capacity at the end
0.66 (R), 0.69 (present), 0.87–0.88 (stage B) under every refinement. **The use factor at the end:** the raw tier's mean u
0.34 (R, A and C), 0.22 (R, B), 0.19–0.47 (teachers); final and intermediate producers 0.90–1.0 under A and C for R and
the present teacher (stage B 0.70–0.84), 0.24–0.63 under B (B counts a cycle by its asks' targets over its budget, which
is below 1 for producers that buy every cycle).

## Conclusions

- **On the training worlds the refinement changes no stack's units, deaths or guard measures** (every cell `level`).
- **`asked` and `burnt` remove most of receipts' idle fund** (R 22% → 10%, present 25% → 11%; `spend_cutoff` 6–9%)
  without bringing back the unfunded asks or the starved intermediates that receipts removed; **`need` goes halfway**
  (15–16%) because a producer whose asks' targets are small next to its budget is cut although it buys every cycle.
- **C's predicted loop is not seen:** funded input units never accepted are no higher under C than under A or B, and no
  tier starves; the raw tier's working capacity is the same.
- The choice of the signal is the user's (rebuild ruling 58); V (EXP-0166) is played once, under the chosen form.
