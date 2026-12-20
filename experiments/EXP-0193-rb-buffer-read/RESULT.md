# EXP-0193: the development read by reuse of the arm `buf:peak` (rebuild ruling 88, task 5.7): target_clears

**A development read by reuse, play only, not an acceptance read of a champion.** The floored arm `buf:peak`
(EXP-0192) and its shock-free twins on every development world-episode of set v4 at 12 and 42 producers. The verdict
is `gate.compute_report` against EXP-0190's member rows.

## Plain English

**The question.** EXP-0192 found that flooring `s6`'s input stock targets cures the shocked guard losses at 12
producers. The floor sets each target at no less than twice the largest input need the producer was sent in the last
14 cycles, on both composite tiers, with an inventory-limit expansion where a floor binds. Does that floored arm pass
set v4's whole development verdict, at 12 and at 42, on every clause? If it does, it is worth teaching to the student
(the refit `s7`).

**How it was read: a development read by reuse** (rebuild ruling 88).
- Only the arm and its twins were played: 416 jobs, 100 of them EXP-0192's rows at 12, reused by hash.
- The roster's 46 hand-written members were not played again. Their EXP-0190 rows set the hindsight baseline (the best
  member per world-episode, counting orders placed after cycle 30).
- That is admissible under three checks, all of which held:
  - a seeded sample of member plays (36, the baseline setters among them, both sizes) replayed equal to EXP-0190's
    rows;
  - `s6` replayed equal on 6 world-episodes;
  - 4 reused rows replayed equal to EXP-0192's;
  - no contract failure.
- The verdict code also reproduced EXP-0190's verdict on EXP-0190's own rows before reading the arm.

**The answer: `target_clears`.** The verdict is `accept`: every clause passes at both sizes.

| clause | passes |
|---|---|
| units margins (calm 1.05, shocked 1.10) | yes |
| no world below the baseline | yes |
| no death | yes |
| run-down and worst-served consumer (paired guards) | yes |
| full-order share | yes |
| no regression on the guard worlds (0.98) | yes |

- **Against `s6`'s report (EXP-0190), each of its four failing clauses now passes:**
  - 42 shocked hard worlds: 1.098 → 1.116, over the 1.10 margin;
  - the three losing worlds: `12-calm-01` 0.936 → 1.089, `42-calm-01` 0.969 → 1.069, `12-shocked-02` 0.999 → 1.038;
  - the shocked guards: 0.959 / 0.953 → 0.994 / 0.994;
  - their worst-served consumer: 0.933 / 0.880 → 0.989 / 0.972.
- **The hard cells rise too:** 1.124 → 1.125 (12 calm), 1.152 → 1.179 (12 shocked), 1.178 → 1.209 (42 calm).
- **No play died** (416 rows).

**What changes** (ruling 88, stated before the play): the target clears, so the refit `s7` (task 5.8) may launch. `s7`
is `s6` with a learned floor and a learned press, fitted to this arm on fresh training worlds, then read the same way,
its fidelity to this arm checked per cell.

## Results

**Gate cells** (`ws_heavy`; `verdict.json` `regimes`; units after W over the hindsight baseline):

| size | regime | units ratio (margin) | full-order ratio | run-down | worst fill | world ratios (min to max) | `s6` (EXP-0190) |
|---:|---|---:|---:|---:|---:|---|---:|
| 12 | calm | **1.125** (1.05) | 1.266 | 1.000 | 1.000 | 1.034 to 1.333 | 1.124 |
| 12 | shocked | **1.179** (1.10) | 1.394 | 1.000 | 0.998 | 1.038 to 1.288 | 1.152 |
| 42 | calm | **1.209** (1.05) | 1.401 | 1.000 | 1.000 | 1.068 to 1.500 | 1.178 |
| 42 | shocked | **1.116** (1.10) | 1.343 | 1.000 | 0.998 | 1.081 to 1.187 | 1.098 ✗ |

**Guard cells** (`sparse_wide`; `verdict.json` `guards`; no-regression margin 0.98, paired guards 0.95):

| size | regime | units ratio | full-order ratio | run-down | worst fill | `s6` (EXP-0190) |
|---:|---|---:|---:|---:|---:|---|
| 12 | calm | 1.000 | 1.000 | 0.957 | 1.000 | 0.998 |
| 12 | shocked | **0.994** | 0.993 | 0.959 | **0.989** | 0.959 ✗ / 0.933 ✗ |
| 42 | calm | 1.000 | 1.000 | 0.971 | 0.999 | 0.998 |
| 42 | shocked | **0.994** | 0.993 | 0.951 | **0.972** | 0.953 ✗ / 0.880 ✗ |

- **Guard worlds below 1.0.** `reading.json` `losing_worlds` lists the guard worlds whose ratio is below 1.0: the
  shocked guards at both sizes and `42-calm-04`. These are guard worlds, read by no regression (≥ 0.98 on the cell),
  not by the no-losing clause, which reads the gate worlds. No gate world is below 1.0.
- **Resilience** (`resilience.csv`, reported only): 1,120 shock rows against the twins; 1 shock not recovered by the
  episode's end.
- **The checks** (`reading.json` `checks`): 36 member plays (18 baseline setters), 6 `s6` plays and 4 reused-row
  replays, every one equal to its reference row.
- **`decision_intent`:** 668,800 rows on the 316 played rows.

## Validity

- **On the worker:**
  - the read valid, no problem; 316 plays and 100 reused rows, no contract failure, no death;
  - the three checks and the verdict code's reproduction of EXP-0190's whole verdict (every key but `reference`);
  - every recorded non-twin row's units equal to `fill_by_placement_v2.sql`;
  - every played row carrying its intent rows;
  - the dataset verified against its manifest, with the driver tables listed.
- **Recompute MATCH on the worker:** the checks, `verdict.json`, `reading.json` and `resilience.csv` rebuilt equal, and
  three replays (the arm at 12, at 42, and a twin).
- **On the research VM:** the dataset verified again (MATCH, 524 MB); two more twins replayed exactly
  (`dev-sparse_wide-12-shocked-00`, `dev-sparse_wide-42-shocked-00`).

## Run

- **Pre-registration:** `openspec/changes/rebuild-learned-stack/notes/5.7.md`, frozen at 48dffd4e (sha256 `0c70bd37…`).
  - Driver: `eval/buffer_check.py --mode read` at 106bb7ae (the review round's fixes).
  - The suite ledger is complete at f347a3d9 and at the run commit 48dffd4e.
- **Worker:** ccx33 181860153 (AMD EPYC-Milan, x86_64), launched in the foreground; the alive check passed.
- **Timing:** estimate **7.149** against the allowance 12: cpu 14,697 s, wall 3,217 s, merge 173 s at 0.467 s an
  episode, measured.
  - `lower_stop.sh` lowered the stop from 18 to 10.724 at 09:32:22Z.
- **Plays:** 09:30–10:10Z (40 min), then the recompute (19 s). The intermediates were deleted on the worker after it.
- **Cost:** worker life **6.177 vCPU-h**, booked to RB-2 from the unallocated.

## Events

- **Dataset:** `EXP-0193-rb-buffer-read` at
  `/srv/research/event-data/EXP-0193-rb-buffer-read/run/bf/events/dataset` (outside git, 524 MB, with
  `decision_intent`). Manifest: `artifacts/manifest.json`.
- The 100 reused rows' events are EXP-0192's, which carry no `decision_intent`.

## Conclusions

- **`target_clears`.** The floored arm passes set v4's whole development verdict at 12 and 42.
  - It clears each of the four clauses `s6` failed in EXP-0190: 42 shocked 1.116, no losing world, the shocked guards
    0.994 / 0.994 with the worst-served consumer 0.989 / 0.972.
  - It raises the hard cells as well, with no death.
- **Next (ruling 88):** the refit `s7` (task 5.8): the round on fresh training worlds, the fit of the six unit
  parameters, and `s7`'s development read by reuse with its fidelity to this arm per cell (this read's
  `reading.json`, pinned).
- **The reading is the arm's, a play-only policy with a hand-set floor.** It is not a learned stack's, and not an
  acceptance read. The sealed read stays a full play, ordered when a learned stack clears development.

## Under set v4.1 (add-run-down-tie-reference 2.1, ADR-0079)

The verdict was derived again from the recorded rows under `side_effect_params_v4_1.json` (`run_down_reference =
least_tied`: the run-down guard reads against the tied member with the least working capacity at the end), with no
play, by `python -m tokenomics.eval.derive_verdict`. The output is in `artifacts/v4_1/` (`verdict.json`,
`derived.json`). The recorded verdict rebuilds under its own file first.

- **Verdict:** accept → accept.
- **Guard run-down,** 12 calm / 12 shocked / 42 calm / 42 shocked: 0.957 / 0.959 / 0.971 / 0.951 under v4, and **0.984 / 0.986 / 0.991 / 0.970** under v4.1.
- **Nothing else moves:** every other clause value is unchanged, and the gate cells read 1.000 under both files.
