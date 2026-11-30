# Tasks

Local budget (probed 2026-11-30): 2 cores, 3814 MB RAM (300–800 MB available), 28 GB free on `/srv`; `/tmp` is
a 1.9 GB tmpfs, large temporary files go under `/var/tmp`.
Shared by supervisor + implementer + reviewer. Classes: local | local-exclusive | remote:<profile>.

Rules for every task: `/srv/research/tokenomics/CLAUDE.md` (cloud runs on Hetzner workers, records, LSP for code
navigation), design.md (D4 validity, D5 readings) and sizing.md (tranche 35 vCPU-h, the three steps on one
worker). The pre-registration is frozen before data; a threshold or design change before data goes to the
director thread. No rule is adopted: no `domain/` or `env/` change, no gate world, registry, roster, champion
or gate parameter file changes, no training, no re-tuning, and no edit of code an earlier pre-registration pins
(v27–v33): reuse by import. Sealed registry worlds are never played. Seeds reserved for this read go into
`order_es_worlds.post_v29_reserved_seeds` (design.md ruling 1), never into the two older tiers. Workers: x86 only, tailnet-only, destroyed
by the watchdog after the final pull. Storage credentials are never printed. Local recomputes stream the rows
under a memory cap. Reports are in plain language first.

## 1. The driver

- [x] 1.1 [code][local] The driver `/srv/research/tokenomics/tokenomics/tokenomics/train/m6_fund_confirm.py` (design.md D1–D6), by import: `m6_indep_read.draws` under atlas `m6-fund-v1` (timing atlas `m6-fund-v1-timing`), `m6_ttl_read`'s screen, selection, lock and job path, `m6_fund_rule._ruled` and its guard rule and labels, the event store's recorder, writer, manifest, verify, upload and `fund_accounting.sql`. The read's seeds as source `m6_fund` in `order_es_worlds.post_v29_reserved_seeds`. Gate development jobs from registry v2 (split `development`, status `gate`; a sealed world refused). Recording through `build_system(..., record_events=True)` with the twins of D3; the dataset uploaded when `~/.config/tokenomics/s3.env` exists, else left for the watchdog's pull to `/srv/research/event-data/`. D4's checks, with the fund identities as a query over the dataset. Modes `timing`, `size`, `run` (segments, blind resume, exit marker as `m6_fund_rule`), `recompute` (streaming, MATCH / MISMATCH). `reading.json` with D5's labels per size and arm, the reading from `f40_v15`, D6's tables and D7's branch; a `RESULT.md` skeleton with D8's cautions. Refuses a host that is not x86, a missing 40-hex `--source-commit`, a checkpoint hash mismatch, a v33 or v29 pin problem, any filter on a real run. Tests on synthetic rows: each value of the reading, the bar harmful blocking `confirmed`, a size below its floor, each invalidity of D4, a sealed world refused. If a pinned function would need an edit, stop and ask the director. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_m6_fund_confirm.py` passes
  - Resources: ≤ 1 core, ≤ 1.5 GB, `--workers 1`
- [x] 1.2 [code][local] Freeze `/srv/research/tokenomics/tokenomics/tokenomics/train/registry/m6_prereg_v34.json` (the atlas and stage names, pools, targets, floors, horizons, the screen's filters, the arms and which decides, the two rules, the readings with the 3 SE floor, the 0.05 line and the guard rule, the reading's four values, the gate world list by hash of registry v2, the twin sample, the size rule and cuts, the checkpoint SHA-256s) and pin its SHA in the driver. Then a local dry run: horizon 12, pools `12:4`, targets `12:2`, both arms, both rules, one gate world, recording on with twins, file store, `--workers 1`. Verify: the dry run ends `valid` with every twin equal and the fund identities holding, the dataset verifies against its manifest, and `--mode recompute` prints MATCH
  - Resources: ≤ 1 core, ≤ 1.5 GB
- [ ] 1.3 [code][local-exclusive] Full suite; a driver entry in `/srv/research/tokenomics/CLAUDE.md` (modes, outputs, dry-run flags, where the dataset goes); DIAGNOSTICS 43 gains the confirmation as its follow-up check with design.md D7's branches, outcome open. After 1.2. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q` passes
  - Resources: 2 cores, ≤ 3 GB, nothing else running

## 2. The read

**Cancelled by the user on 2026-11-30 (`notes/user-decisions.md`): do not run 2.1.** The change is parked; the
director revises it after add-budget-first-fund-diagnostic to confirm the restored fund mechanism on the same,
never-played fresh worlds.

- [ ] 2.1 [experiment][remote:ccx33] On one worker: `--mode timing`, then `--mode size`, then, unless the size step refuses, `--mode run`. Fill `/srv/research/tokenomics/experiments/EXP-NNNN-m6-fund-confirm/RESULT.md` in plain language: per size and stack what the spill rule does to delivered units on fresh worlds against today's rule, with the label and the guards; the reading; the same on the gate's development worlds, apart; who gets the fund and what goes unfunded under each rule, from the event store; held stock, investment rejection; the edge of the learned stack under each rule; what recording cost (overhead, bytes) and where the dataset is; D8's cautions; D7's branch as a proposal, nothing adopted. Commit the dataset's manifest; add the README index row, the HISTORY paragraph, the DIAGNOSTICS outcome and the ledger. Verify: `run.exit` says 0, `reading.json` is `valid`, `--mode recompute` MATCH locally under a memory cap, the dataset verifies against its manifest
  - Resources: ccx33 fresh Hetzner x86 worker (plain `ubuntu-24.04`, one-off cloud-init as EXP-0140, the `events` extra, DuckDB `httpfs` and `aws` extensions installed), ~2.5 h, ~19 vCPU-h (stop = min(1.5 × the size step's estimate, what is left of the 35 vCPU-h tranche)); runs the commit after 1.3; sync the package tree of the run commit and prove it byte-equal on the worker; inputs staged under `tokenomics/_pod_ckpts/m6_fund_confirm/`: EXP-0126 `models.pt`, EXP-0110 `start_models.pt`; the credentials file copied mode 600 if it exists; detached watchdog on the research VM pulls the EXP directory and the dataset and destroys on the exit marker

## Workflow follow-up

- One code-review round covers group 1; write-ups get no separate review.
- Adoption is not part of this change: after the read the director brings D7's branch to the user.
- Sync the `world-rule-read` spec and archive the change after the director has read the result; pushes stay the user's gate.
