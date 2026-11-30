# Tasks

Local budget (probed 2026-11-30): 2 cores, 3814 MB RAM (300–800 MB available), 28 GB free on `/srv`; `/tmp` is
a 1.9 GB tmpfs, large temporary files go under `/var/tmp`.
Shared by supervisor + implementer + reviewer. Classes: local | local-exclusive | remote:<profile>.

Rules for every task: `/srv/research/tokenomics/CLAUDE.md`, design.md and sizing.md. Worlds without
`fundMechanism` stay byte-identical. No registry, roster, champion or gate parameter file is frozen or replaced.
Only v35 and v36 may be retired; if a version from v21 to v34 reports a difference, stop and ask the director.
Anything over ~2 min runs on a worker. A design question goes to the director thread. Reports are in plain
language first.

## 1. The rule in the code

- [x] 1.1 [code][local] Remove the planner cap (design.md D1.1): `planner_funding_budget` in `/srv/research/tokenomics/tokenomics/tokenomics/eval/baselines.py` returns the whole fund under a mechanism too, `fit_investments` and its call sites are deleted. Retire v35 and v36 (D1.2): `/srv/research/tokenomics/tokenomics/tokenomics/train/registry/retired.json` with the experiment, run commit and decision record per version; their drivers refuse a real run and a recompute with a message naming the run commit; the pin tests accept a retired version only with its record. Tests: a world without the setting gives today's golden rows; under `spend_cutoff` a horizon-12 episode of the bar equals the same episode played by EXP-0145's swapped path (run that comparison before deleting the swap's targets, and keep its rows as the golden); pins v21 to v34 clean. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_fund_budget_first.py tests/test_prereg_retired.py` passes
  - Resources: ≤ 1 core, ≤ 1.5 GB
- [ ] 1.2 [code][remote:ccx33] Texts (design.md D1.3): `/srv/research/tokenomics/CLAUDE.md` (Domain Language "Investment Fund": `spend_cutoff` is the rule of new world sets, ADR-0068; the EXP-0144 / EXP-0145 driver entries marked retired with their run commits), ADR-0066's status line. Then the full suite on a worker. Verify: the suite passes with the passed / skipped counts of the last full run plus the tests added, or every extra skip named and run locally
  - Resources: one Hetzner x86 worker, `ccx33`, ≤ 30 min, ≤ 6 vCPU-h, the repo at `/srv/research/tokenomics` on the worker; destroyed after the log is pulled

## 2. The gate's reference under the rule

- [x] 2.1 [code][local] Done by the director on 2026-11-30 (add-gate-v3 design.md "Revision", tasks 14.1 and 14.2; the user is told in chat, and approves v3 after the screen as before): revise `/srv/research/tokenomics/openspec/changes/add-gate-v3/` for the rule (design.md D2) and bring the plan and its sizes to the user. Verify: `openspec validate add-gate-v3 --strict` passes and the user has the plan
  - Resources: none (planning)

## Workflow follow-up

- One code-review round covers group 1.
- The rebuild and the independent read (design.md D3) get their own tasks when the user has decided the learning method.
- Pushes stay the user's gate.
