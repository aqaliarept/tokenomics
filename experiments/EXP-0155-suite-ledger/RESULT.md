# EXP-0155 — The first suite ledger (add-affected-test-selection task 1.2)

add-affected-test-selection design.md D2–D5. 2026-12-01. Infrastructure, not an experiment reading.

## Question

The suite selector (`scripts/suite/suite.py`) records, per test file, a digest of everything the file depends on. It
plays a file again only when that digest changes. Before it can be used, the selector needs a first **ledger**: one
full run that writes the digest of every passing file. This task also asks whether the selector would have missed
anything in the past: for every pair of kept worker suite runs, every file whose result changed must be among the files
the selector calls affected.

## Answer

**The ledger is complete at HEAD, and the history check finds no miss.**

- **Attempt 1** (`worker-ats12`, cpx32, commit 3e0a91f3 / 717cc44b): 82 of 145 files errored. The runner did not
  create the parent of pytest's `--basetemp`, so every `tmp_path` fixture failed. Fixed (f9bdc78e); every file's whole
  pytest output is now kept (98972d52). Worker life 0.63 vCPU-h. Files in `artifacts/attempt-1/`.
- **Attempt 2** (`worker-ats12`, cpx32, commit 98972d52): 144 of 145 files passed (3,825 passed, 4 skipped,
  1 deselected). Worker life 2.08 vCPU-h. The one failure was `test_order_es::test_scale_floor_recorded_and_refused_below`.
  - It compared `SCALE_FLOORS` (computed with `math.log1p`) exactly with `np.log1p(4.0) - np.log1p(2.0)`.
  - numpy picks its `log1p` kernel per CPU: the cpx32 gave a value 2 ULP lower than the research VM (AMD EPYC-Rome)
    and the ccx53 workers.
  - The test now compares with `math.log1p`, the way the constant is computed (ef7a7e4a); the code is untouched.
- **The ledger is portable between machines.** The 144 entries written on the worker gave, on the research VM, digests
  equal to the VM's own. Two things make that hold: the environment in the digest is the shared lock
  (`tokenomics/requirements.lock`), not what is installed, and dirty files hash through git's clean filters, so an LFS
  file is its committed pointer everywhere (717cc44b).
- **Completed on the VM:** `test_order_es` was played on the VM by `suite.py run`; `check` then said complete
  (0c172c81).
- **History check** (`openspec/changes/add-affected-test-selection/notes/history_check.py`): 8 kept worker suites,
  EXP-0148 to EXP-0154, so 7 consecutive pairs. Every file whose result differs between two runs is in the affected
  set: **no miss.**

  | pair | files with another result | files affected |
  |---|---|---|
  | EXP-0148 → EXP-0149 | 2 | 92 |
  | EXP-0149 → EXP-0150 | 1 | 95 |
  | EXP-0150 → EXP-0151 | 2 | 92 |
  | EXP-0151 → EXP-0152 | 4 | 50 |
  | EXP-0152 → EXP-0153a1 | 5 | 127 |
  | EXP-0153a1 → EXP-0153 | 2 | 2 |
  | EXP-0153 → EXP-0154 | 2 | 145 |

- **The routine since then** (task 1.3, e2553e9b): the first real `small_worker.sh run` (ccx23, 0.75 vCPU-h) played
  the 47 files affected by 205a1397. All passed, and the merged ledger was committed (20cd2c77).

## Cautions

- A file whose exact float result depends on the CPU model can be green on one x86 machine and red on another. The
  ledger records the CPU model and server type per entry, outside the digest (the director's ruling).
- The LFS subset a small worker carries follows the inputs: a module that names an experiment folder by its bare name
  pulls in the whole folder (`train/m6_e5.py` → EXP-0130, 1.17 GB).

## Files

- `artifacts/`: attempt 2's `full.log`, `check.log`, `job.exit`, `stamps`, `git_status.txt`, `suite_ledger.json` and
  every file's pytest log under `suite/`; `attempt-1/`.
- The ledger itself: `tokenomics/tests/suite_ledger.json`.
