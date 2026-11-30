# Tasks

Local budget (probed 2026-11-30): 2 cores, 3814 MB RAM (300–800 MB available), 28 GB free on `/srv`; `/tmp` is
a 1.9 GB tmpfs, large temporary files go under `/var/tmp`.
Shared by supervisor + implementer + reviewer. Classes: local | local-exclusive | remote:<profile>.

Rules for every task: `/srv/research/tokenomics/CLAUDE.md`, design.md and sizing.md (tranche 20 vCPU-h). **After
adopt-budget-first-fund group 1** (the planner cap removed) and **before add-gate-v3's pilot (6.1)**: the gate's
world set may need the lifetime this read proposes. The pre-registration is frozen before data; a threshold or
design change before data goes to the director thread. No lifetime is adopted, no stack is rebuilt or tuned, no
registry, roster or gate file changes, and no code a pre-registration with data pins is edited: reuse by import.
Anything over ~2 min runs on a worker. Reports are in plain language first.

## 1. The driver

- [x] 1.1 [code][local] A thin driver `/srv/research/tokenomics/tokenomics/tokenomics/train/m6_ttl_budget_first.py` by import (`m6_ttl_read.play_ttl_job`, the fund mechanism set on the job's configuration as EXP-0144 / EXP-0145 did, `m6_fund_rule`'s paired difference, guard rule and labels, the event store): design.md D1 to D4; `reading.json` with D3's labels per arm and lifetime, the reading and D5's branch; the `RESULT.md` skeleton with D6's cautions; modes `run`, `recompute`, `freeze` and the exit markers of the earlier drivers; pre-registration `m6_prereg_v37.json` frozen and pinned, naming no machine. Tests on synthetic rows: each value of the reading, each invalidity. A local dry run: horizon 12, two worlds at 12 producers, both arms, lifetimes 2 and 3. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_m6_ttl_budget_first.py` passes and the dry run ends `valid`
  - Resources: ≤ 1 core, ≤ 1.5 GB, `--workers 1`

## 2. The read

- [x] 2.1 [experiment][remote:ccx53] On one worker: the full suite, `--mode run`, `--mode recompute`. Fill `/srv/research/tokenomics/experiments/EXP-NNNN-m6-ttl-budget-first/RESULT.md` in plain language: what a longer lifetime adds to each stack under the new fund rule, with labels and guards; the reading and its branch; where the expired units went at each lifetime; the edge of the learned stack; held stock and delivery delay; how the TTL-2 rows compare with EXP-0144 / EXP-0145's; the cautions; nothing adopted. README row, HISTORY paragraph, a DIAGNOSTICS line if a cause is diagnosed, the ledger. Verify: `run.exit` says 0, `reading.json` is `valid`, `recompute.exit` says MATCH on the worker, the dataset verifies against its manifest
  - Resources: the largest dedicated x86 type that creates (`ccx53` → `ccx43` → `ccx33`), about 11 vCPU-h of work, stop 16 vCPU-h billed from the run's start; the repo at `/srv/research/tokenomics` on the worker; detached watchdog pulls and destroys after `recompute.exit`

## Workflow follow-up

- One code-review round covers group 1; write-ups get no separate review.
- The director reads the result and brings D5's branch to the user; adopting a lifetime is the user's decision.
- Sync the `world-rule-read` spec and archive after the director has read the result; pushes stay the user's gate.
