# Design: add-affected-test-selection

## D1. Why not a build tool

Pants gives three things: dependency inference, selection of what a change affects, and a cache of results. Here:
- **One package, a dense graph.** 150 modules and 145 test files in one distribution. File-level selection, which
  is what the tool infers, runs a median 69% of the suite on our commits (measured); the tool cannot do better than
  the graph allows.
- **Its cache is local to a machine; our workers are ephemeral.** Without a remote cache every worker starts empty.
- **Its sandbox needs every file dependency declared.** 62 of the 145 test files read repository files outside the
  package (experiment artifacts under git-lfs, probe scripts), 13 start subprocesses or process pools; the package
  has 74 data files. Each would need a target. Weeks of migration with pinned drivers in the way.
- **Bootstrap per worker** (the tool itself and a packaged torch) adds minutes to a 145-second setup; on the 2-core,
  3.8 GB research VM its daemon competes with the agent sessions.

The selection and the cache are about 200 lines over `ast` and git. That is what is built.

## D2. What a test file depends on (its inputs)

1. Its own file and every `conftest.py` above it.
2. The transitive closure of the package modules it imports (`ast`: `import`, `from … import`, relative imports,
   and string literals passed to `importlib.import_module` / `-m tokenomics.…` command lines).
3. Package data files (json, sql, csv): a data file is an input of every module whose source names its base name;
   a data file nobody names is an input of every module under its nearest package directory.
4. Repository files outside the package that the test file or a module in its closure names by a path literal
   (`experiments/…`, `openspec/…`, `scripts/…`): the file, or every tracked file under a named directory.
5. The environment: the Python minor version, the machine architecture, `pyproject.toml` and the lock file.

A test file's digest is the SHA-256 of the sorted (path, git blob id) pairs of 1 to 4 plus 5; an uncommitted file
is hashed from disk. The rule errs towards more inputs: a miss is a test not run, an extra input is a test run in
vain.

## D3. The ledger

`tokenomics/tests/suite_ledger.json`, committed: per test file the digest that last passed, the commit, passed /
skipped counts, seconds, the host architecture and the date. One writer: the suite runner. A test file is *green at
a commit* when its present digest equals its ledger digest. **The ledger is complete at a commit when every test
file is green there**; that is the statement "the full suite passes on this commit", for every dependency D2 sees.

## D4. Modes (`python scripts/suite/suite.py <mode>`)

- `affected [--since REV]`: the test files that are not green, with their recorded seconds; `--why FILE` names the
  changed inputs.
- `run [--only-fast SECONDS] [--workers N]`: plays the affected files in shards balanced by recorded seconds, every
  core used; writes the ledger for the files that pass; exit 0 only when every played file passed.
- `check`: exit 0 when the ledger is complete at HEAD, else 2 with the list. **The push gate and a worker's
  pre-run gate.**
- `full`: every file whatever the ledger says; then compares: a file that fails here although green by the ledger
  is a **selection miss**, reported with its failing tests (exit 3).

## D5. Where and when

- **At every code commit:** `affected`. Up to 120 recorded CPU-seconds: `run` on the research VM, one process.
  More: a small x86 worker (4 to 8 vCPU) started at once, beside the code review; its ledger is pulled and
  committed.
- **Before a run launches:** `check` on the VM. A worker is created only when it passes. The run's worker checks the
  ledger and the tree's byte equality, and does not run the suite.
- **Before a push:** `check`.
- **Unconditional `full`:** when the selector, a `conftest.py`, `pyproject.toml`, the lock file or the Python
  version changes; before a gate set is frozen or a champion promoted; and at least every 20 code commits or 7
  days. x86 only, as today.

- **LFS content (the director's ruling after 1.2, 2026-12-01).** `check` stays digest-only and is valid on the VM
  whatever is pulled. A local `run` never plays a test file one of whose inputs is held on this machine as an LFS
  pointer: the selector lists those under `needs_content` (`affected` marks them, `run` exits 4) and they go to the
  worker set even when the rest of the affected set is under the 120 CPU-s line. No automatic `git lfs pull` on the
  VM (disk). The second guard stays: a file that skipped all it collected, or more than at its last `full`, is never
  green.
- **The routine (task 1.3).** `scripts/suite/prelaunch.sh` (the VM's gate before any worker: `check`, exit 2 lists the
  files to play); `scripts/suite/small_worker.sh run|full` (a small x86 worker: the tree pinned at HEAD with LFS
  content, the venv from the shared lock, git-lfs's clean filter, `run` or `full` then `check`; watchdog pull and
  delete, guard 3 vCPU-h); `scripts/suite/worker_check.sh` (a run's worker: `check` instead of the suite). The digests
  are equal across machines because the environment is the shared lock (`tokenomics/requirements.lock`) and dirty or
  untracked files hash through git's clean filters (an LFS file is its committed pointer blob everywhere).
- **What 1.2 found.** A file whose exact float result depends on the CPU model (EXP-0155: `test_order_es` 2 ULP apart
  on a cpx32, equal on the ccx53 workers and the VM) can be red on one x86 machine and green on another; the
  environment records the architecture, not the CPU model. Left to the director (a tolerance in the test, or the CPU
  model in the environment).

## D6. What is expected

From the measured replay: a third of code commits need under 10% of the suite, and those run on the VM in under two
minutes; a third need nearly all of it, on a small worker (about 0.6 to 0.8 billed vCPU-h against 1.9 on a 32-vCPU
machine) and before any large worker exists. Today's failure would have been found during the review. The suite's
size is not reduced; what it costs per change is.

## D7. Risks

- **A dependency the rule does not see** (a module loaded by a computed name, a file opened through a computed
  path). `full` at the checkpoints finds it; each miss extends D2 and is recorded in `docs/DIAGNOSTICS.md`.
- **A stale ledger after a rebase or a failed pull.** `check` recomputes digests from the tree; a ledger entry is
  only ever trusted against the present digest.
- **Order dependence between test files.** Files are already played in separate processes; nothing changes.
