# Tasks

Local budget (probed 2026-11-29): 2 cores, 3814 MB RAM, 28 GB free on `/srv`.
Shared by supervisor + implementer + reviewer. Classes: local | local-exclusive | remote:<profile>.

Rules for every task: `/srv/research/tokenomics/CLAUDE.md` (cloud runs on Hetzner workers, records, LSP for code
navigation), design.md and sizing.md (tranche 20 vCPU-h). Start after add-supply-cause-by-ttl's read (EXP-0142)
has been reported. `domain/` stays pure: events are returned, never written; no IO, logging, numpy or
randomness there. With `record_events` off every path stays byte-identical. No change of what agents observe,
of `env/` spaces, a rule, roster, registry, champion or gate parameter file, and no edit of code an earlier
pre-registration pins (v27–v32): reuse by import. No new Python dependency. Storage credentials: design.md D5,
never printed (`HCLOUD_TOKEN="$(cat ~/hcloud.env)"` for hcloud; never `source` a credentials file). Workers:
x86 only, tailnet-only, destroyed by the watchdog after the final pull. A design question goes to the director
thread. Reports are in plain language first.

## 1. The event record

- [ ] 1.1 [code][local] ADR-0064 in `/srv/research/tokenomics/docs/adr/` (the domain returns a complete event record; why it replaces observer closures; DIAGNOSTICS 22). `/srv/research/tokenomics/tokenomics/tokenomics/domain/events.py`: the frozen event dataclasses of design.md D2. `System(record_events=False)` and the producing agent emit them at every state change of the cycle (design.md D1); `CycleResult.events` additive. Prove a stable bid key from recorded facts, or add an index. Tests: flag off, no event object is built and rows are byte-identical; flag on, episode rows equal flag off on the plain auction, the acceptance rule and the producer-turn path, shocks on; a deep-copied recording system stepped apart leaves the live record unchanged. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_domain_events.py` passes
  - Resources: ≤ 1 core, ≤ 1 GB
- [ ] 1.2 [code][local] The fold and the completeness test (design.md D3.1): `/srv/research/tokenomics/tokenomics/tokenomics/eval/events/fold.py` rebuilds producers, live orders, consumer balances, the fund and telemetry from the static tables and the events; after every cycle it equals the live system and the two snapshot events, a miss names the field. Three production paths, shocks on, TTL 2 / 4 / 10, 12 producers, horizon ≤ 12 locally. Telemetry bit for bit, or a telemetry snapshot event plus a note to the director. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_event_fold.py` passes
  - Resources: ≤ 1 core, ≤ 1.5 GB (learned-path cases load torch; `--workers 1`)
- [ ] 1.3 [code][local] Replay from recorded decisions (design.md D3.2): `/srv/research/tokenomics/tokenomics/tokenomics/eval/events/replay.py` plays an episode from static tables, schedules and the decision events with scripted policies, no network, on the three paths; replayed events equal the recorded ones. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_event_replay.py` passes
  - Resources: ≤ 1 core, ≤ 1.5 GB

## 2. The store

- [ ] 2.1 [code][local] Schema and writer (design.md D2, D6): `/srv/research/tokenomics/tokenomics/tokenomics/eval/events/schema.sql` (ClickHouse DDL, schema v1, every table of D2); a standard-library writer of gzip'd JSON lines per segment and table, with the episode, world and schedule tables written by the eval layer; a test that every event dataclass field has a column and the reverse. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_event_writer.py` passes
  - Resources: ≤ 1 core, ≤ 1 GB
- [ ] 2.2 [code][local] ClickHouse tooling (design.md D5, D7): `/srv/research/tokenomics/scripts/events/` with the pinned-version install (research VM and a worker cloud-init fragment), `events-server-up` / `events-server-down` (server on the tailnet address, password set, tables over the bucket); CLI `python -m tokenomics.eval.events` with `convert` (JSON lines → Parquet through `clickhouse local`), `manifest`, `upload`, `verify`, `query` (SQL file → result file with query hash, manifest hash, engine version, host architecture). Credentials from `~/.config/tokenomics/s3.env` (mode 600) through a generated config file only. Tests skip without the binary; a local round trip on files (write, convert, manifest, verify, query); one upload / verify / read round trip against the bucket with a throwaway prefix, removed after. Needs the user's bucket and credentials: if `~/.config/tokenomics/s3.env` is missing, do the file round trip, report to the director and continue with 2.3. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_event_store.py` passes, and `python -m tokenomics.eval.events verify --dataset <throwaway>` prints MATCH
  - Resources: ≤ 1 core, ≤ 1.5 GB (cap ClickHouse memory at 1.5 GB), ~0.6 GB disk for the binary
- [ ] 2.3 [code][local] The first two analyses with parity (design.md D8): `/srv/research/tokenomics/tokenomics/tokenomics/eval/events/analyses/fund_accounting.sql` against `eval/fund_trace.py`'s cells and `loss_reasons.sql` against the routing tracer's lost consumer units by reason, on dry-run episodes recorded with the observers attached (horizon 12, 12 producers, the three paths): equal cell by cell. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_event_analyses.py` passes
  - Resources: ≤ 1 core, ≤ 1.5 GB
- [ ] 2.4 [code][local] The reference driver `/srv/research/tokenomics/tokenomics/tokenomics/train/m6_event_reference.py` (design.md D9, sizing.md): EXP-0142's observed job set through `m6_supply_ttl`'s job builders by import, `record_events` on, segments converted and uploaded as they close; modes `timing`, `size`, `run`, `recompute`; validity = neutrality against EXP-0142's rows by hash, the fold on every episode at 12 and a seeded sample at 42, manifest verify, both analyses from the bucket equal EXP-0142's cells; exit marker as `m6_supply_ttl`; refuses a host that is not x86, a missing 40-hex `--source-commit`, an input hash mismatch. Dry run locally: horizon 12, two worlds at 12 producers, one arm per path, file store. Verify: the dry run ends `valid` and `--mode recompute` prints MATCH
  - Resources: ≤ 1 core, ≤ 1.5 GB, `--workers 1`
- [ ] 2.5 [code][local-exclusive] Full suite; a driver and store entry in `/srv/research/tokenomics/CLAUDE.md` (modes, the CLI, where datasets live, the credentials rule); the dataset convention in `/srv/research/tokenomics/experiments/README.md` (manifest in the EXP directory, no event data in git-lfs); a short note in `/srv/research/tokenomics/.agents/skills/hworker/SKILL.md` for the ClickHouse fragment. After 2.4. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q` passes
  - Resources: 2 cores, ≤ 3 GB, nothing else running

## 3. The reference dataset

- [ ] 3.1 [experiment][remote:ccx33] On one worker: `--mode timing`, `--mode size`, then, unless the size step refuses, `--mode run`. Fill `/srv/research/tokenomics/experiments/EXP-NNNN-m6-event-reference/RESULT.md` in plain language: what was recorded, that no episode changed, that the state rebuilds from the events, bytes per episode and table, recording overhead per arm, conversion and upload time, both analyses against EXP-0142's cells, query times, what the store cannot answer. Commit the manifest; add the README index row and a HISTORY paragraph (infrastructure, no reading). Verify: `run.exit` says 0, `--mode recompute` MATCH on the worker, `python -m tokenomics.eval.events verify` MATCH from the research VM
  - Resources: ccx33 fresh Hetzner x86 worker (plain `ubuntu-24.04`, one-off cloud-init as EXP-0140 plus the ClickHouse fragment), ~2 h, ~12 vCPU-h (stop = 1.5 × the size step's estimate, within the 20 vCPU-h tranche); runs the commit after 2.5; inputs staged under `tokenomics/_pod_ckpts/m6_events/`: EXP-0126 `models.pt`, EXP-0110 `start_models.pt`, EXP-0139's selection files, EXP-0142's `episode_rows.jsonl`; credentials file copied mode 600; detached watchdog on the research VM pulls and destroys on the exit marker

## Workflow follow-up

- One code-review round covers groups 1 and 2; write-ups get no separate review.
- The observer ports (supply causes, chain timing, capacity shares, gate statistics) are a follow-up change the director writes after 3.1.
- Sync the `event-store` spec and archive the change after the director has read the result; pushes stay the user's gate.
