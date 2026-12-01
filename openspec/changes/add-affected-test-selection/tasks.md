# Tasks

Local budget: 2 cores, about 3.8 GB RAM; `/tmp` is a 1.9 GB tmpfs (use `/var/tmp`).
Classes: local | remote:<profile>. Rules: `/srv/research/tokenomics/CLAUDE.md`, design.md. No package code, test
content or pin changes. After add-gate-v3 16.2's relaunch; never ahead of a running worker's needs.

## 1. Selector and ledger

- [ ] 1.1 [code][local] `scripts/suite/suite.py` (design.md D2 to D4): inputs per test file, digests, the ledger, modes `affected`, `run`, `check`, `full`; unit tests on a synthetic tree (an import chain, a relative import, a data file named and unnamed, a repository path literal, an uncommitted edit, an environment change) under `scripts/suite/tests/`; `--why`. Verify: `cd /srv/research/tokenomics && ./.venv/bin/python -m pytest -q scripts/suite/tests` passes; `affected --since <the commit before dbd2cedd>` lists `test_buyahead`
  - Resources: ≤ 1 core, ≤ 1 GB
- [ ] 1.2 [experiment][remote:small x86] The first ledger: `full` on a small worker on the current HEAD; pull and commit `tokenomics/tests/suite_ledger.json`. Then a check of the selector against history: for the last 20 code commits, `affected` at each against the ledger a `full` run of its parent would give must contain every test file whose result differs between parent and commit (replayed from the suite logs kept in `experiments/EXP-*/artifacts/suite/` where they exist). Verify: `check` exits 0 at HEAD; no selection miss
  - Resources: 4 to 8 vCPU, guard 3 vCPU-h
- [ ] 1.3 [code][local] The routine (design.md D5): worker scripts call `check` instead of the suite; a small-worker script for `run`; `/srv/research/tokenomics/CLAUDE.md` ("Approvals", "Long operations → worker", "Tests") reworded; the hworker skill's notes. Verify: a horizon-12 dry launch script passes `check` and refuses on an edited test input
  - Resources: ≤ 1 core, ≤ 1 GB

## Workflow follow-up

- The director reports the measured saving after a week of use (billed vCPU-h on suites per launch, failures found before a worker) and decides whether line-level selection is worth adding.
- Recorded, not fixed (the superviser, 2026-12-01): a test input that names an experiment folder by its bare name pulls in the whole folder. For example, `train/m6_e5.py` names EXP-0130, which is 1.17 GB, and the pin for the first `small_worker.sh run` held 6.5 GB for 47 test files. Naming the specific files a module reads, instead of the folder, would shrink the LFS subset a small worker carries.
- Ruling (the superviser, 2026-12-01): ledger entries with `"dirty": true` are allowed, through edit → `suite.py run` → commit with its ledger. `prelaunch.sh` still requires a clean tree.
