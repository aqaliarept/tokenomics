# Tasks

Local budget (probed 2026-11-30): 2 cores, 3814 MB RAM (300–800 MB available), 28 GB free on `/srv`; `/tmp` is
a 1.9 GB tmpfs, large temporary files go under `/var/tmp`.
Shared by supervisor + implementer + reviewer. Classes: local | local-exclusive | remote:<profile>.

Rules for every task: `/srv/research/tokenomics/CLAUDE.md`, design.md (D1 information set, D2 the signals, D3
where it lives, D4 verification) and sizing.md (no cloud run). **Start after add-budget-first-fund-diagnostic's
read has been reported to the director**; if that read is `harmful`, ask the director before the budget and
price signals. `domain/` stays pure. With the market view off every path stays byte-identical. No policy reads
the new feature version, nothing is trained, no rule is adopted, no gate world, registry, roster, champion or
gate parameter file changes, and no code a pre-registration with data pins is edited (v27–v33, v35 once it has
data): a composed system built by `build_system`, reuse by import; if a pinned function would need an edit,
stop and ask the director. An outage's reason is never exposed. A design question goes to the director thread.
Reports are in plain language first.

## 1. The market view

- [x] 1.1 [code][local] ADR-0067 in `/srv/research/tokenomics/docs/adr/` (what a producing agent may see and why, design.md D1; the signals of D2 with the reason groups; why prices at economy and supplier level and the supplier entry price; why the flat PettingZoo observation is not extended; D6's open point). The statistics and the view in `/srv/research/tokenomics/tokenomics/tokenomics/domain/` (design.md D2, D3): price series, requestor-side outcomes by reason group and delivery delay at both levels, receipts, derived demand, downstream stock, entry prices, budget; `ProducerEntityView.market`; built by `build_system(..., market_view=True)` and composed with the recording and budget-first systems; built by `build_market_system` and covered by `MARKET_VIEW_COVERAGE` (design.md rulings 1 and 2; `build_system` and `recording.SNAPSHOT_COVERAGE` are pinned and stay unedited). Tests: design.md D4.1, D4.2 and D4.4. New terms in the Domain Language section of `/srv/research/tokenomics/CLAUDE.md` (derived demand, entry price, market view). Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_domain_market_view.py` passes
  - Resources: ≤ 1 core, ≤ 1.5 GB
- [x] 1.2 [code][local] Feature version `v5` in `/srv/research/tokenomics/tokenomics/tokenomics/train/m6_gnn.py` (design.md D3): producer-wide, product and input columns, the supplier row set with its edges, and the prices and budget on the fund turn's request rows; `LATEST_FEATURES` unchanged. Tests: v2 to v4 arrays equal today's on recorded views; EXP-0126's `models.pt` and EXP-0110's `start_models.pt` play a horizon-12 episode unchanged; `v5` arrays finite at 12 and 42 producers; seconds per episode with the view on against off (design.md D4.5), reported. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_m6_features_v5.py` passes
  - Resources: ≤ 1 core, ≤ 1.5 GB (loads torch)
- [x] 1.3 [code][local] Parity with the event record (design.md D4.3): `/srv/research/tokenomics/tokenomics/tokenomics/eval/events/analyses/market_observations.sql`; on recorded dry-run episodes (horizon 12, 12 producers, plain auction and producer turns, today's rule and `spend_cutoff`) every value of the market view at every cycle equals the query's; a replay of a recorded episode rebuilds the same view. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_event_market_parity.py` passes
  - Resources: ≤ 1 core, ≤ 1.5 GB
- [x] 1.4 [code][remote:ccx33] Full suite; an entry for the market view and feature version `v5` in `/srv/research/tokenomics/CLAUDE.md` and in `/srv/research/tokenomics/ARCHITECTURE.md`. After 1.3. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q` passes **Where it runs (user's decision 2026-11-30): on a Hetzner x86 worker, not the research VM** (the director's brief of 2026-11-30 has the rule: same tree as the commit, the passed / skipped counts of the last full run on the VM or the difference named and those tests run locally as targeted tests, ≤ 30 min).
  - Resources: a Hetzner x86 worker (ccx33 or smaller x86), ≤ 30 min, ≤ 4 vCPU-h; destroyed after the log is pulled

## 2. The informativeness report

- [x] 2.1 [experiment][local] Done by the director on 2026-11-30 (addendum 2 of `/srv/research/tokenomics/experiments/EXP-0145-m6-fund-budget-first-cap/RESULT.md`: the bar at 12 producers; the learned stack and 42 producers not covered): design.md D5 from add-budget-first-fund-diagnostic's recorded dataset, with the queries of task 1.3, written as an addendum to that experiment's `RESULT.md`. Verify: the addendum names, per signal, what the events show and what it means for the rebuild proposal
  - Resources: ≤ 1 core, 400 MB query limit

## Workflow follow-up

- One code-review round covers group 1; the review checks every signal against design.md D2 and the user's words in `notes/user-decisions.md`.
- No policy uses `v5` in this change: the rebuild goes to the user with the adoption record.
- Sync the `producer-observations` spec and archive the change after the director has read the report; pushes stay the user's gate.
