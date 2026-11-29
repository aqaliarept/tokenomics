# Tasks

Local budget (probed 2026-11-29): 2 cores, 3814 MB RAM (about 750 MB available), 28 GB free on `/srv`; `/tmp`
is a 1.9 GB tmpfs, large temporary files go under `/var/tmp`.
Shared by supervisor + implementer + reviewer. Classes: local | local-exclusive | remote:<profile>.

Rules for every task: `/srv/research/tokenomics/CLAUDE.md` (cloud runs on Hetzner workers, records, LSP for code
navigation), design.md and sizing.md (tranche 8 vCPU-h). Start after add-supply-cause-by-ttl's read (EXP-0142)
has been reported. `domain/` stays pure: the record is returned, never written; no IO, logging, numpy or
randomness there. With `record_events` off every path stays byte-identical. No change of what agents observe,
of `env/` spaces, a rule, roster, registry, champion or gate parameter file, and no edit of code an earlier
pre-registration pins (v27–v32): reuse by import. No new Python dependency. No fold of events into state, no
server scripts, no observer port beyond fund accounting. Storage credentials: design.md D5, never printed
(`HCLOUD_TOKEN="$(cat ~/hcloud.env)"` for hcloud; never `source` a credentials file). Cap ClickHouse on the
research VM: `--max_threads 1 --max_memory_usage 500000000`. Workers: x86 only, tailnet-only, destroyed by the
watchdog after the final pull. A design question goes to the director thread. Reports are in plain language
first.

## 0. The environment

- [x] 0.1 [code][local] Done by the director on 2026-11-29 (`notes/0.1.md`): `/srv/research/tokenomics/scripts/events/clickhouse-install` (pinned 26.8.51.4, checksums in the script; installed at `~/.local/bin/clickhouse`), `events-s3-config` (credentials file → ClickHouse named collection `events_s3`, both mode 600), `events-smoke` (files round trip; bucket round trip when the config exists), `s3.env.example`. Verify: `/srv/research/tokenomics/scripts/events/events-smoke --local-only` prints `local: MATCH`

## 1. The record

- [ ] 1.1 [code][local] ADR-0064 in `/srv/research/tokenomics/docs/adr/` (the domain returns its per-cycle record; why it replaces observer closures; DIAGNOSTICS 22; why a snapshot and a replay, not a fold). `/srv/research/tokenomics/tokenomics/tokenomics/domain/events.py`: the frozen dataclasses of design.md D2 (decisions, flows, snapshot). `System(record_events=False)` and the producing agent fill them (design.md D1), reusing what `CycleResult` already carries; `CycleResult.events` additive. Prove a stable bid key from recorded facts, or add an index. Tests: flag off, no row is built and episode rows are byte-identical; flag on, episode rows equal flag off on the plain auction, the acceptance rule and the producer-turn path, shocks on; a deep-copied recording system stepped apart leaves the live record unchanged; the snapshot coverage test of design.md D3.1 (every mutable attribute recorded or excluded with a reason). Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_domain_events.py` passes
  - Resources: ≤ 1 core, ≤ 1.5 GB (learned-path cases load torch)
- [ ] 1.2 [code][local] Replay from recorded decisions (design.md D3.2): `/srv/research/tokenomics/tokenomics/tokenomics/eval/events/replay.py` plays an episode from static tables, schedules and the decision tables with scripted policies, no network, on the three paths; the replayed record and episode row equal the recorded ones; horizon ≤ 12 locally, TTL 2 and 4. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_event_replay.py` passes
  - Resources: ≤ 1 core, ≤ 1.5 GB

## 2. The store

- [ ] 2.1 [code][local] Schema, writer and CLI (design.md D5–D7): `/srv/research/tokenomics/tokenomics/tokenomics/eval/events/schema.sql` (ClickHouse DDL, schema v1, every table of D2); a standard-library writer of gzip'd JSON lines per segment and table, with the episode, world and schedule tables written by the eval layer; CLI `python -m tokenomics.eval.events` with `convert` (JSON lines → Parquet through `clickhouse local`), `manifest`, `upload` (byte for byte), `verify`, `query` (SQL file → result file with query hash, manifest hash, engine version, host architecture); bucket access only through `--config-file ~/.config/tokenomics/clickhouse-s3.xml` and the named collection `events_s3`. Tests: every record field has a column and the reverse; a files round trip (write, convert, manifest, verify, query), skipped without the binary. If `~/.config/tokenomics/clickhouse-s3.xml` exists, one bucket round trip under `events/_smoke/`; if not, say so in the report and continue. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_event_store.py` passes
  - Resources: ≤ 1 core, ≤ 1.5 GB
- [ ] 2.2 [code][local] Fund accounting from the store and the slice driver (design.md D8, D9): `/srv/research/tokenomics/tokenomics/tokenomics/eval/events/analyses/fund_accounting.sql` equal cell by cell to `eval/fund_trace.py` on dry-run episodes recorded with the observer attached (horizon 12, 12 producers, plain auction and producer turns). `/srv/research/tokenomics/tokenomics/tokenomics/train/m6_event_slice.py`: the slice of D9 through `m6_ttl_read`'s job path by import, segments converted and uploaded as they close; validity = neutrality against EXP-0139's rows by hash, the replay sample, manifest verify, fund accounting against EXP-0142's `ft_` cells; exit marker as `m6_supply_ttl`; refuses a host that is not x86, a missing 40-hex `--source-commit`, an input hash mismatch; `--mode recompute`. Dry run locally: horizon 12, two worlds at 12 producers, both arms, file store, `--workers 1`. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_event_analyses.py` passes, the dry run ends `valid` and `--mode recompute` prints MATCH
  - Resources: ≤ 1 core, ≤ 1.5 GB
- [ ] 2.3 [code][local-exclusive] Full suite; an entry for the record, the store CLI and the slice driver in `/srv/research/tokenomics/CLAUDE.md` (where datasets live, the credentials rule, the scripts of task 0.1); the dataset convention in `/srv/research/tokenomics/experiments/README.md` (manifest in the EXP directory, no event data in git-lfs). After 2.2. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q` passes
  - Resources: 2 cores, ≤ 3 GB, nothing else running

## 3. The verification slice

- [ ] 3.1 [experiment][remote:ccx33] Needs the user's bucket credentials (`~/.config/tokenomics/clickhouse-s3.xml` present and `events-smoke` printing `bucket: MATCH`); without them stop and tell the director. On one worker: the slice of design.md D9. Fill `/srv/research/tokenomics/experiments/EXP-NNNN-m6-event-slice/RESULT.md` in plain language: what was recorded, that no episode changed, that sampled episodes replay exactly without a network, bytes per episode and table, recording overhead per size and arm, conversion, upload and query times, replay against played seconds, fund accounting against EXP-0142's cells, what the store cannot answer. Commit the manifest; add the README index row and a HISTORY paragraph (infrastructure, no reading). Verify: `run.exit` says 0, `--mode recompute` MATCH on the worker, `python -m tokenomics.eval.events verify` MATCH from the research VM
  - Resources: ccx33 fresh Hetzner x86 worker (plain `ubuntu-24.04`, one-off cloud-init as EXP-0140, then `scripts/events/clickhouse-install --prefix /usr/local/bin`), ~30 min, ~4 vCPU-h (stop 6 vCPU-h billed); runs the commit after 2.3; inputs staged under `tokenomics/_pod_ckpts/m6_events/`: EXP-0126 `models.pt`, EXP-0110 `start_models.pt`, EXP-0139's selection files and `episode_rows.jsonl`, EXP-0142's `episode_rows.jsonl`; both credential files copied mode 600; detached watchdog on the research VM pulls and destroys on the exit marker

## Workflow follow-up

- One code-review round covers groups 1 and 2; write-ups get no separate review.
- The fund-rule diagnostic is the first consumer: its own change, written by the director after 3.1.
- Sync the `event-store` spec and archive the change after the director has read the result; pushes stay the user's gate.
