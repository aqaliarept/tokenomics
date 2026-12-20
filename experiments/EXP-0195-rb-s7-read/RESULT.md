# EXP-0195: `s7`'s development read by reuse (rebuild ruling 88, task 5.8 step 3): target_clears, refit_done

**A development read by reuse, play only, not an acceptance read of a champion.** `s7` (EXP-0194) and its shock-free
twins on every development world-episode of set v4 at 12 and 42 producers. The verdict is `gate.compute_report`
against EXP-0190's member rows; fidelity to the floored arm is read per cell against EXP-0193.

## Plain English

**The question.** `s6`, the best learned stack so far, failed set v4's development verdict (EXP-0190) because it held
too thin an input stock. A hand-set floor on its stock targets, the arm `buf:peak`, passes the verdict (EXP-0193).
`s7` is `s6` with that floor and the expansion rule learned rather than hand-set (EXP-0194). Does the learned stack
pass, and does it play as well as the arm, cell by cell?

**How it was read.** As EXP-0193, by reuse:
- `s7` and its twins played all 416 jobs, none reused;
- the roster's EXP-0190 rows set the hindsight baseline;
- the three checks held: 36 member plays (18 baseline setters) and 6 `s6` plays equal to EXP-0190's, and no contract
  failure.

**The answer: `target_clears`, verdict `accept`, and `leads_to: refit_done`.** Every clause passes at 12 and 42, no
play died, and `s7` reaches the arm in every cell: fidelity is held everywhere.

| cell | `s7` units ratio (margin) | worst fill | the arm (EXP-0193) | `s7` / arm | `s6` (EXP-0190) |
|---|---:|---:|---:|---:|---:|
| `ws_heavy` 12 calm | 1.139 (1.05) | 1.000 | 1.125 | 1.013 | 1.124 |
| `ws_heavy` 12 shocked | 1.172 (1.10) | 0.996 | 1.179 | 0.994 | 1.152 |
| `ws_heavy` 42 calm | 1.200 (1.05) | 1.000 | 1.209 | 0.993 | 1.178 |
| `ws_heavy` 42 shocked | **1.112** (1.10) | 0.995 | 1.116 | **0.996** | 1.098 ✗ |
| guard 12 calm | 1.000 (0.98) | 1.000 | 1.000 | 1.000 | 0.998 |
| guard 12 shocked | **0.994** (0.98) | **0.989** | 0.994 | 1.000 | 0.959 ✗ |
| guard 42 calm | 1.000 (0.98) | 0.999 | 1.000 | 1.000 | 0.998 |
| guard 42 shocked | **0.994** (0.98) | **0.972** | 0.994 | 1.000 | 0.953 ✗ |

**The thin cells** (ruling 89: the break-even fidelity is the margin over the arm's ratio):
- **`ws_heavy` 42 shocked: `s7` / arm 0.996 against break-even 0.986.** `s7` clears 1.10 at 1.112.
- **The shocked guards:** `s7` / arm 1.000 against break-even 0.986 (42) and 0.985 (12).
- **Two more thin numbers, both passing:**
  - the guard 42 shocked run-down reads **0.950** (0.9502) against its paired margin 0.95, as the arm's did (0.951);
  - `s7`'s lowest gate world is `ws_heavy` 12 calm-06 at 1.034.

**What changes** (ruling 88, `refit_done`): the refit ends here. `s7` is the candidate learned stack: it clears set
v4's development verdict where `s6` did not. It is the first learned stack to do so. The sealed read stays a full
play, ordered by the director.

## Results

**Gate cells** (`ws_heavy`; `verdict.json` `regimes`):

| size | regime | units ratio | full-order ratio | run-down | worst fill | world ratios (min to max) |
|---:|---|---:|---:|---:|---:|---|
| 12 | calm | **1.139** | 1.287 | 1.000 | 1.000 | 1.034 to 1.389 |
| 12 | shocked | **1.172** | 1.388 | 1.000 | 0.996 | 1.044 to 1.275 |
| 42 | calm | **1.200** | 1.392 | 1.000 | 1.000 | 1.068 to 1.489 |
| 42 | shocked | **1.112** | 1.336 | 1.000 | 0.995 | 1.075 to 1.187 |

**Guard cells** (`sparse_wide`; `verdict.json` `guards`):

| size | regime | units ratio | full-order ratio | run-down | worst fill |
|---:|---|---:|---:|---:|---:|
| 12 | calm | 1.000 | 1.000 | 0.957 | 1.000 |
| 12 | shocked | 0.994 | 0.993 | 0.959 | 0.989 |
| 42 | calm | 1.000 | 1.000 | 0.971 | 0.999 |
| 42 | shocked | 0.994 | 0.993 | **0.950** | 0.972 |

- **Fidelity** (`reading.json` `fidelity`): every cell held (units ≥ 0.99 of the arm, worst fill within 0.01).
  - Lowest: `ws_heavy` 42 calm 0.993, then 12 shocked 0.994; their worst-fill gaps are −0.003 or better.
  - Every guard cell equals the arm's to three decimals.
- **The verdict's guard worlds below 1.0** (`losing_worlds`): the shocked guards and `42-calm-04`, as in EXP-0193.
  These are guard worlds, read by no regression, not by the no-losing clause.
- **Resilience** (reported): 1,120 shock rows, 1 not recovered by the episode's end, as in EXP-0193.
- **`decision_intent`:** 1,123,200 rows on the 416 played rows.

## Validity

- **On the worker:**
  - the read valid, no problem: 416 plays, no contract failure, no death;
  - the three checks and the verdict code's reproduction of EXP-0190's verdict;
  - the units check on every recorded non-twin row, and intent on every played row;
  - the dataset verified with its driver tables;
  - the fidelity reference (EXP-0193's `reading.json`, `873bead5…`) copied and hashed.
- **Recompute MATCH on the worker:** `verdict.json`, `reading.json` (fidelity and thin cells included) and
  `resilience.csv` rebuilt equal, and three replays.
- **On the research VM:** the dataset verified again (MATCH, 558 MB); two twins replayed exactly
  (`dev-sparse_wide-12-shocked-00`, `dev-sparse_wide-42-shocked-00`).

## Run

- **Pre-registration:** `openspec/changes/rebuild-learned-stack/notes/5.8.md`, frozen at 80a33259 (sha256 `6b14254e…`).
  - `s7.pt` is EXP-0194's (`2dce3ee0…`); the run commit is 43a69ae5, with the suite ledger complete there.
- **Worker:** ccx33 181875100 (AMD EPYC-Milan, x86_64), launched in the foreground; the alive check passed.
- **Timing:** estimate **6.599** against the allowance 12: cpu 13,233 s, wall 2,969 s, longest play 137 s.
  - The stop was lowered from 18 to 9.898 at 11:34:40Z.
- **Plays:** 11:32–12:07Z (35 min), then the recompute (14 s). The intermediates were deleted on the worker.
- **Cost:** worker life **5.353 vCPU-h**, booked to RB-2 from the unallocated.

## Events

- **Dataset:** `EXP-0195-rb-s7-read` at `/srv/research/event-data/EXP-0195-rb-s7-read/run/bf/events/dataset` (outside
  git, 558 MB, with `decision_intent`). Manifest: `artifacts/manifest.json`.

## Conclusions

- **`target_clears`, `refit_done`.** `s7`, `s6` with a learned floor (g 0.999, k 2.001) and a learned press
  (threshold 0.786), passes set v4's whole development verdict at 12 and 42. It is the first learned stack to do so.
  - It clears each of the four clauses `s6` failed: 42 shocked 1.112, no losing gate world, the shocked guards
    0.994 / 0.994 with worst fill 0.989 / 0.972.
  - It holds fidelity to the arm in every cell; the thin cell `ws_heavy` 42 shocked sits at 0.996 of the arm against
    0.986 break-even.
- **Thin, but passing:** guard 42 shocked run-down 0.950 against 0.95, the arm's own level.
- **Next (ruling 88):** `s7` is the candidate. The sealed read, a full play on set v4's sealed split, is the
  director's to order.

## Under set v4.1 (add-run-down-tie-reference 2.1, ADR-0079)

The verdict was derived again from the recorded rows under `side_effect_params_v4_1.json` (`run_down_reference =
least_tied`: the run-down guard reads against the tied member with the least working capacity at the end), with no
play, by `python -m tokenomics.eval.derive_verdict`. The output is in `artifacts/v4_1/` (`verdict.json`,
`derived.json`). The recorded verdict rebuilds under its own file first.

- **Verdict:** accept → accept.
- **Guard run-down,** 12 calm / 12 shocked / 42 calm / 42 shocked: 0.957 / 0.959 / 0.971 / 0.950 under v4, and **0.984 / 0.986 / 0.991 / 0.970** under v4.1. These are the pre-stated values (D4); there is no difference.
- **Nothing else moves:** every other clause value is unchanged, and the gate cells read 1.000 under both files.
