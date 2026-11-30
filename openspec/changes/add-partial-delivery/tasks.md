# Tasks

Local budget (probed 2026-11-30): 2 cores, 3814 MB RAM (300–800 MB available), 28 GB free on `/srv`; `/tmp` is
a 1.9 GB tmpfs, large temporary files go under `/var/tmp`.
Shared by supervisor + implementer + reviewer. Classes: local | local-exclusive | remote:<profile>.

Rules for every task: `/srv/research/tokenomics/CLAUDE.md`, design.md, sizing.md (tranche 15 vCPU-h) and
`/srv/research/tokenomics/docs/adr/0069-partial-delivery.md`. **After add-gate-v3 14.2** (its suite covers the
commits before this change). With the rule unset every path stays byte-identical. `domain/` stays pure. No code
that a pre-registration with data pins is edited (design.md D2): a pin that must be retired goes to the director
first. No ordering policy, hand-written stack or learned stack is written, changed or tuned. No gate world,
registry, roster, champion or parameter file changes. New terms go into `/srv/research/tokenomics/GLOSSARY.md` in
the commit that first uses them. Anything over ~2 min runs on a worker. A design question goes to the director
thread. Reports are in plain language first.

## 1. The rule

- [ ] 1.1 [code][local] The rule in the domain (design.md D1, D2): `Configuration.partial_delivery` / `partialDelivery`, order resolution and deliveries per part under `by_part`, the buyer's bookkeeping, the delivered-share score rule; the chosen form written in `/srv/research/tokenomics/openspec/changes/add-partial-delivery/notes/1.1.md` before coding. Tests: design.md D4.1 to D4.4. The Order and TTL entries of the Domain Language section of `/srv/research/tokenomics/CLAUDE.md` say what a partly delivered order is. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_domain_partial_delivery.py` passes and every pin check passes
  - Resources: ≤ 1 core, ≤ 1.5 GB
- [ ] 1.2 [code][local] Measures and records (design.md D3, D4.5, D4.6): the episode statistics, the routing tracer's counts, the event record's `partial` outcome and per-part deliveries with an event replay, the market view's delivered and lost units with its SQL parity. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_partial_delivery_measures.py tests/test_event_market_parity.py tests/test_event_replay.py` passes
  - Resources: ≤ 1 core, ≤ 1.5 GB
- [ ] 1.3 [code][local] The read's driver `/srv/research/tokenomics/tokenomics/tokenomics/train/m6_partial_delivery.py`, thin and by import (the job path and the event store as `m6_ttl_budget_first`; `m6_fund_rule`'s paired difference and guard rule): design.md D5 and D6, modes `timing`, `size`, `run`, `recompute`, `freeze`, an exit marker per mode, `reading.json` with the labels per splitting orderer and D6's branch, a `RESULT.md` skeleton; pre-registration v38 frozen; a horizon-12 dry run of 2 worlds with all arms and both rules, valid, with its recompute MATCH. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_m6_partial_delivery.py` passes
  - Resources: ≤ 1 core, ≤ 1.5 GB, `--workers 1`

## 2. The read

- [ ] 2.1 [experiment][remote:ccx53] On one worker: the full suite, `--mode timing`, `--mode size`, `--mode run`, `--mode recompute`. Fill `/srv/research/tokenomics/experiments/EXP-NNNN-m6-partial-delivery/RESULT.md` in plain language: what the rule is worth for each splitting orderer, whether a splitting orderer beats the hand-written stack under the rule, the guards, orders in full beside units, the expired share by bid size; D6's branch; the neutrality checks. Index row in `/srv/research/tokenomics/experiments/README.md`, a paragraph in `/srv/research/tokenomics/experiments/HISTORY.md`, entries for the rule and the driver in `/srv/research/tokenomics/CLAUDE.md` and `/srv/research/tokenomics/ARCHITECTURE.md`. Verify: `run.exit` and `recompute.exit` say 0, the reading is valid, the worker is destroyed
  - Resources: the largest dedicated x86 type that creates (`ccx53` → `ccx43` → `ccx33`), stop from the timing step inside the 15 vCPU-h tranche; the repo at `/srv/research/tokenomics` on the worker; detached watchdog pulls and destroys after `recompute.exit`

## Workflow follow-up

- One code-review round covers group 1; the review checks the rule against design.md D1 and the user's words in `notes/user-decisions.md`. Write-ups get no separate review.
- The director reads the result, brings D6's branch to the user and writes add-gate-v3's revision R6 tasks; the gate's pilot and screen stay parked until then.
- Sync the `order-delivery` spec and archive after the director has read the result; pushes stay the user's gate.
