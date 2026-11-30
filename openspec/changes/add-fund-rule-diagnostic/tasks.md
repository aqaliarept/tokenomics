# Tasks

Local budget (probed 2026-11-30): 2 cores, 3814 MB RAM (about 750 MB available), 28 GB free on `/srv`; `/tmp`
is a 1.9 GB tmpfs, large temporary files go under `/var/tmp`.
Shared by supervisor + implementer + reviewer. Classes: local | local-exclusive | remote:<profile>.

Rules for every task: `/srv/research/tokenomics/CLAUDE.md` (cloud runs on Hetzner workers, records, LSP for code
navigation), design.md (D3 validity, D4 readings) and sizing.md (tranche 25 vCPU-h, the three steps on one
worker). Start after add-supply-cause-by-ttl is pushed and archived. The pre-registration is frozen before
data; a threshold or design change before data goes to the director thread. With `fund_rule` unset every path
stays byte-identical. No rule is adopted: no gate world, registry, roster, champion or gate parameter file
changes, no training, no re-tuning, no change of what agents observe or of `env/` spaces, and no edit of code
an earlier pre-registration pins (v27–v32, including `routing_audit.job_config` and `eval/fund_trace.py`):
reuse by import or subclass. No world is drawn: the read replays EXP-0139's selection. Workers: x86 only,
tailnet-only, destroyed by the watchdog after the final pull. Memory: local recomputes stream the rows and run
under a cap (the EXP-0142 recompute was killed for memory). Reports are in plain language first.

## 1. The rule and the driver

- [x] 1.1 [code][local] The setting and the rules (design.md D1): `fund_rule` on `Configuration` in `/srv/research/tokenomics/tokenomics/tokenomics/domain/config.py` (unset = today, omitted from digests; validation rejects unknown values) and stage 3 (`cutoff_spill`) and the ceiling (`all_asks`) in `/srv/research/tokenomics/tokenomics/tokenomics/domain/system.py`, today's arithmetic untouched when unset. ADR-0064 in `/srv/research/tokenomics/docs/adr/` (a diagnostic setting; why; no gate world or registry sets it; `all_asks` is a ceiling). One sentence in the Investment Fund glossary entry of `/srv/research/tokenomics/CLAUDE.md`. Tests: unset and `cutoff` give byte-identical episode rows on the plain auction and the producer-turn path; stage 3 arithmetic (pool = fund − stage 2 grants; order of filling; top-up of a partly funded order; an order without a target excluded; total ≤ fund; fund-turn scores still order stage 2); `all_asks` grants every target. Write `/srv/research/tokenomics/openspec/changes/add-fund-rule-diagnostic/notes/1.1.md`: what each arm observes of its budget and whether its asks depend on it. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_fund_rule.py` passes
  - Resources: ≤ 1 core, ≤ 1.5 GB
- [x] 1.2 [code][local] The driver `/srv/research/tokenomics/tokenomics/tokenomics/train/m6_fund_rule.py` (design.md D2–D5): EXP-0139's selection and reference rows by hash; jobs through `m6_ttl_read.play_ttl_job` by import with the rule applied to the world configuration in the driver (stop and ask the director if that needs an edit of a pinned function); the three observers attached as in `m6_supply_ttl`, by import, with stage 3 grants accounted in a new module under `/srv/research/tokenomics/tokenomics/tokenomics/eval/` that extends the fund recorder; twins per D3.2; the fund identities of D3.4 checked on every cycle; modes `timing`, `size`, `run` (segments, blind resume, exit marker as `m6_supply_ttl`), `recompute` (streaming, MATCH / MISMATCH); `reading.json` with D4's readings per arm, every reading marked diagnostic, and D5's tables; a `RESULT.md` skeleton naming D6's branch and D7's caveats. Refuses a host that is not x86, a missing 40-hex `--source-commit`, an input or checkpoint hash mismatch, any filter on a real run. A test pins the source hash of `System.start_ordering` (an edit there fails until `_start_ordering_by_rule` is ported), and a test deep-copies a system with a rule set and steps the copy apart from the original. Tests on synthetic rows: each label of D4.3 and D4.4, a guard demoting `lever`, each invalidity of D3. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_m6_fund_rule.py` passes
  - Resources: ≤ 1 core, ≤ 1.5 GB, `--workers 1`
- [x] 1.3 [code][local] Freeze `/srv/research/tokenomics/tokenomics/tokenomics/train/registry/m6_prereg_v33.json` (input hashes, the sample, the arms and which decides, the rules with `all_asks` marked ceiling, the readings with the 3 SE floor and the 0.05 line, the guards, the twin sample, the copy check of D3.6, the rule-in-force check of D3.7, the guard rule of D4.2 with its two clauses for deaths, the four labels of D4.4 and D6's precedence, the size rule, the checkpoint SHA-256s, the diagnostic mark) and pin its SHA in the driver. Then a local dry run: horizon 12, two worlds at 12 producers, both arms, the three rules, twins, `--workers 1`. Verify: the dry run ends `valid` with every `cutoff` twin equal and the fund identities holding, and `--mode recompute` prints MATCH
  - Resources: ≤ 1 core, ≤ 1.5 GB
- [ ] 1.4 [code][local-exclusive] Full suite; a driver entry in `/srv/research/tokenomics/CLAUDE.md` (modes, outputs, dry-run flags, the setting); a new entry in `/srv/research/tokenomics/docs/DIAGNOSTICS.md` (the fund's split starves the intermediate level: the check, design.md D6's outcome branches, outcome open). After 1.3. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q` passes
  - Resources: 2 cores, ≤ 3 GB, nothing else running

## 2. The read

- [ ] 2.1 [experiment][remote:ccx33] On one worker: `--mode timing` (with D3.6's copy check: a difference from EXP-0139's rows is `invalid`, no run), then `--mode size`, then, unless the size step refuses, `--mode run`. Fill `/srv/research/tokenomics/experiments/EXP-NNNN-m6-fund-rule/RESULT.md` in plain language: per stack what `cutoff_spill` and `all_asks` do to delivered units against today's rule, with the reading and the guards; what binds; what changes in the mechanism (who gets the fund, raw orders never funded, supplier acceptance, causes, deliveries from stock, held stock, investment rejection); 42 producers; that the stacks were not rebuilt, that `all_asks` is a ceiling and that the worlds were read before; D6's branch as a candidate. Add the README index row, the HISTORY paragraph, the DIAGNOSTICS outcome and the ledger. Verify: `run.exit` says 0, `reading.json` is `valid`, `--mode recompute` MATCH locally under a memory cap
  - Resources: ccx33 fresh Hetzner x86 worker (plain `ubuntu-24.04`, one-off cloud-init as EXP-0140), ~1.5 h, ~12 vCPU-h (stop = min(1.5 × the size step's estimate, what is left of the 25 vCPU-h tranche)); runs the commit after 1.4; sync the package tree of the run commit and prove it byte-equal on the worker; inputs staged under `tokenomics/_pod_ckpts/m6_fund/`: EXP-0126 `models.pt`, EXP-0110 `start_models.pt`, EXP-0139's `selection.json`, `selection_lock.json` and `episode_rows.jsonl`; detached watchdog on the research VM pulls and destroys on the exit marker

## Workflow follow-up

- One code-review round covers group 1; write-ups get no separate review.
- Adopting a rule, an adaptive rule or a fund agent is not part of this change: the director brings the result to the user first.
- Sync the `world-rule-read` spec and archive the change after the director has read the result; pushes stay the user's gate.
- add-event-store follows this change.
