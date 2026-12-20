# EXP-0196: the sealed read of `s7` on set v4.1 (add-sealed-read-v4 task 2.1): accept

**An acceptance read on the sealed split, one full play.** The roster's 46 members and `s7` (EXP-0194's `s7.pt`)
with its shock-free twins played every sealed world-episode of set v4.1 at 12 and 42 producers, in one run. The
verdict is `gate.compute_report` on this run's rows under `side_effect_params_v4_1.json`. Only verdict-level numbers
are reported here (add-sealed-read-v4 D4): clauses, cell values, and counts of worlds against a line. The per-world
rows (`verdict.json`, `resilience.csv`, `rows.jsonl`, `members.jsonl`) and the candidate's events are kept for
validity checks only.

## Plain English

**The question.** `s7` is the first learned stack to pass set v4's development verdict (EXP-0195). The development
worlds were read many times while the stack was being built, so that pass could be partly fitted to them. The sealed
worlds were never played by anyone before this run. Does `s7` pass the same verdict on them, against the best
hand-written member on each world-episode (the hindsight baseline), with every member played afresh in the same run?

**How it was read.**
- The development checks came first. They replayed a seeded sample of development plays and compared each with its
  recorded row: 36 member plays (18 of them baseline setters) and 6 `s6` plays against EXP-0190, and 6 `s7` plays
  against EXP-0195. All were equal, so the sealed worlds were opened.
- The gate's sealed access check was logged before any play.
- Then 32,576 jobs were played: 31,744 member plays and 832 plays of `s7` and its twins, the latter recorded with
  `decision_intent`.

**The answer: `accept`.** All eight clauses pass at both sizes: the calm and shocked units margins, no losing gate
world, no death, run-down, worst-served consumer, full-order share, and no regression on the guard worlds.

| cell | units ratio (line) | full-order ratio | run-down | worst fill | worlds below 1.0 |
|---|---:|---:|---:|---:|---:|
| `ws_heavy` 12 calm | **1.236** (1.05) | 1.361 | 1.000 | 0.997 | 0 |
| `ws_heavy` 12 shocked | **1.243** (1.10) | 1.645 | 1.000 | 0.997 | 0 |
| `ws_heavy` 42 calm | **1.199** (1.05) | 1.347 | 1.000 | 1.000 | 0 |
| `ws_heavy` 42 shocked | **1.364** (1.10) | 1.902 | 1.000 | 1.000 | 0 |
| guard 12 calm | 1.000 (0.98) | 1.000 | 0.990 | 0.999 | 1 |
| guard 12 shocked | 0.995 (0.98) | 0.993 | 0.981 | 0.988 | 8 |
| guard 42 calm | 1.000 (0.98) | 1.000 | 0.981 | 1.000 | 0 |
| guard 42 shocked | 0.995 (0.98) | 0.993 | 0.980 | 0.971 | 8 |

The lines are 0.95 for the full-order, run-down and worst-fill ratios. Guard worlds are read by no regression on the
cell (≥ 0.98), not by the no-losing clause, which reads the gate worlds only; no gate world is below 1.0.

- **The thinnest clauses on the sealed split** are the shocked guards' units (0.995 against 0.98) and the guard 42
  shocked worst fill (0.971 against 0.95). These are the same cells that were thinnest in development (EXP-0195:
  0.994 / 0.972).
- **The hard cells read higher than in development** at three of four (EXP-0195: 1.139 / 1.172 / 1.200 / 1.112).
  The sealed worlds are a different draw, so this is not a gain over development, only a pass with room on each
  margin.

**What changes** (D3, stated before the play): `accept`. The director promotes `s7` to champion and reports it, with
this table, to the user. The sealed ledger's entry is closed with this verdict by the director's record.

## Validity

- **On the worker:** the read was valid with no problem: every planned job played, no contract failure, the units
  check on the candidate's rows, intent on every candidate row, and the dataset verified with its driver tables.
- **Recompute MATCH on the worker** (`sealed_read --mode recompute`):
  - the set's versions and the parameter file's hash equal to the run's pins;
  - the checks again;
  - `verdict.json`, `reading.json` and `resilience.csv` rebuilt equal;
  - three candidate episodes replayed exactly (one at each size, a twin).
  The intermediates were deleted on the worker after it.
- **On the research VM:** the dataset verified against its manifest again (MATCH, 1.2 GB).

## Run

- **Pre-registration:** `openspec/changes/add-sealed-read-v4/notes/2.1.md`, frozen at fcb4cea4 (sha256
  `b6573a04…`), with its pinned hashes: registry v4, roster v4, params v4.1, `s7.pt` `2dce3ee0…`, the accept head,
  EXP-0190's and EXP-0195's rows, and the manifest.
- **Sealed ledger:** `experiments/sealed_ledger_v4.json` holds one pending entry, for `s7` and this
  pre-registration. This is the first of at most three sealed reads on set v4.1.
- **Run commit:** a39e5f06, with the suite ledger complete there.
- **Worker:** ccx53 181950279 (AMD EPYC-Milan, x86_64, 32 vCPU), launched in the foreground; the alive check passed.
- **Timing:** estimate **93.429** against the line 115 (cpu 248,638 s, wall 10,511 s, longest play 175 s).
  The stop was lowered from 164 to 140.143 at 20:44:15Z.
- **Plays:** 20:41–23:04Z, then the recompute (19 s).
- **Cost:** worker life **81.475 vCPU-h**, booked to tranche S1 (170).

## Events

- **Dataset:** `EXP-0196-sealed-read-s7` at `/srv/research/event-data/EXP-0196-sealed-read-s7/run/bf/events/dataset`
  (outside git, 1.2 GB, the candidate and twins with `decision_intent`; members not recorded). Manifest:
  `artifacts/manifest.json`.
- Under D4 this dataset is read only by validity checks: no diagnosis from the sealed events.

## Conclusions

- **`accept`.** `s7` passes set v4.1's verdict on the sealed split at 12 and 42 producers, every clause, with no gate
  world below the hindsight baseline.
- **Next (D3):** the director promotes `s7` to champion, closes the sealed ledger's entry with this verdict, and
  reports to the user.
