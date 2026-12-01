# Proposal: add-affected-test-selection

Asked by the user on 2026-12-01 ("надо что-то сделать с объёмом тестов … запускать только тесты к изменённому коду";
he named a monorepo build tool such as Pants as one way).

## Why

- The suite is 3,837 tests in 145 files, 35 CPU-minutes. Every worker launch runs all of it first: 3.5 minutes on a
  32-vCPU machine, about 1.9 billed vCPU-h per launch, five to six launches on 2026-12-01 (about a quarter of that
  day's worker spend).
- A failure is found only after the big worker exists. On 2026-12-01 one failing test (`test_buyahead`, a wrong
  assumption about a new roster producer) cost a 2.64 vCPU-h launch and a relaunch cycle; the implementer's
  hand-picked "targeted tests" had not included it.
- Measured on the last 80 code commits (`notes/measure_selection.py`, import graph by `ast`): running only the test
  files that depend on the changed files would have run a median 69% of the suite's CPU time; a third of the
  commits under 10%, a third over 75%. Three core modules (`domain/system.py`, `eval/baselines.py`,
  `env/aec_env.py`) are imported by 85 to 93% of the test files. The 20 slowest files are 54% of the CPU time.

## What Changes

- **A selector with a ledger** (the idea of a build tool's dependency inference and result cache, without the tool):
  per test file a digest of everything it depends on; a ledger of the digests that passed; a run executes only the
  files whose digest differs. A complete ledger at a commit says what a full run would say.
- **Earlier and cheaper runs:** the affected set runs when the code is committed, locally if small, else on a small
  worker beside the review. A run's own worker checks the ledger and no longer runs the suite.
- **A safety net:** an unconditional full run at fixed checkpoints, compared against the ledger.
- **The push rule** of `/srv/research/tokenomics/CLAUDE.md` is reworded: a push carries code only when the ledger is
  complete at that commit.

## Not in this change

Adopting Pants or Bazel (design.md D1 says why). Rewriting, deleting or shortening tests. Line-level selection
(`pytest-testmon`): a later step if file-level selection proves too coarse.

## Impact

- New: `scripts/suite/` (selector, runner), `tokenomics/tests/suite_ledger.json`, worker scripts' suite step.
- Changed: CLAUDE.md's push rule and "Full suite on a worker" bullet; the superviser's launch routine.
- No change to package code, tests' content, pins or experiments.
