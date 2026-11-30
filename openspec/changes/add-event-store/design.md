# Design: add-event-store

Scope cut on 2026-11-29 (`notes/user-decisions.md`): no fold of events into state, no server scripts, no
program of observer ports, no reference dataset of EXP-0142's whole job set.

## Context

Code map (2026-11-29, `tokenomics/tokenomics/`):

- One cycle in `domain/system.py`: `start_cycle` (emission, consumer orders, capacity hits) →
  `producing_agent_action` per producer (replenishment and investment orders) → fund turn
  (`set_funding_priorities`, `producer_turns` only) → `start_ordering` (`distribute_investment_fund`, stage 1
  and 2; orders handed to ordering agents) → accept turn (`set_producer_turn`, `producer_turns` only) →
  `ordering_agent_action` (sub-orders become bids) → `complete_cycle` (per producer `produce`: reservation
  re-validation, assembly, auction, degradation; then order accounting, deliveries, investments, TTL,
  resolution; then the next `start_cycle`).
- Three production paths in `ProducingAgent.produce`: the plain auction, the acceptance rule
  (`_produce_by_policy`), the producer turn (`_produce_scheduled`).
- `CycleResult.bid_outcomes`, `order_resolutions`, `consumer_outcomes`, `producer_auctions` and
  `end_capacities` are always on. Everything else the observers need they read from the live system through
  instance-attribute closures on `reset`, `start_ordering`, `produce` and `complete_cycle`. A deepcopy shares
  such a closure with the live system (DIAGNOSTICS 22).
- Nothing in `domain/` draws randomness. Demand and shock schedules are drawn by the env before the episode.
- Bids have no identity; observers use Python `id()`.

## D1. The domain returns the record; it writes nothing

`build_system(..., record_events=True)` returns a `RecordingSystem`, a subclass of `System` (ruling 9 below; the
first design had a constructor flag). When on, the domain collects frozen dataclasses from a new
`domain/events.py` in a plain list owned by the system and hands them over in `CycleResult.events` (additive,
default `()`). The record of cycle t holds everything from `start_cycle(t)` to the end of
`complete_cycle(t)`, and three kinds of rows:

1. **Decisions**: what each agent decided, as the decoded command the domain received.
2. **Flows**: what moved in the cycle.
3. **A state snapshot**, taken inside `complete_cycle` before the next `start_cycle` (where `end_capacities`
   is taken today).

- No IO, no logging, no numpy in `domain/`. A list of dataclasses is deep-copied with its system, so a search
  fork cannot write into the live episode (the failure of DIAGNOSTICS 22).
- Flag off: no row is built and every existing path is byte-identical. Flag on: the episode is also
  unchanged (D4).
- What `CycleResult` already carries is reused, not duplicated.
- ADR-0065 records the decision and why it replaces observer closures.

## D2. Tables (schema v1)

Key of every row: `episode_id`, `cycle`, `seq`. Orders keep the domain's ids. A bid gets a stable key from
recorded facts (producer, order, routed cycle, index); task 1.1 proves uniqueness. Python `id()` is never
recorded.

Written by the eval layer, once per episode:

| Table | Content |
|---|---|
| `episodes` | job key, world, episode seed, replicate, arm, rule values (`order_ttl`, fund rule), config hash, checkpoint hashes, source commit, host architecture, horizon, cycles played, the episode row of today's drivers |
| `world_producers`, `world_sheets` | producers, capacity types, `produces`, limits, degradation; process sheets |
| `demand_schedule`, `shock_schedule` | as drawn, with their digests |

Decisions (domain):

| Table | Content |
|---|---|
| `producer_command` | the producing agent's decoded command |
| `funding_priority` | fund-turn scores per request |
| `turn_decision` | accept turn: accept bit and priority per bid, priority per reservation and claim |
| `ordering_command` | the ordering agent's decoded command |
| `acceptance_decision` | the acceptance rule's output per bid (rule path) |

Flows (domain):

| Table | Content |
|---|---|
| `order_placed` | order id, kind (consumer / replenishment / investment + type), owner, product, quantity, tokens, TTL |
| `shock_applied` | capacity hit (producer, type, before, removed); outage active (producer) |
| `fund_budget` | producer, cut-off price used, stage-1 budget; the cycle's fund |
| `fund_grant` | order, asked, granted, rank |
| `bid_routed` | bid key, capacity bundle, inputs, tokens, price, order kind, remaining TTL |
| `bid_outcome` | completed / reserved / pending / rejected / failed, reason, capacity used per type, inputs consumed, tokens burnt |
| `delivery` | producer, product, quantity into stock, order |
| `investment_applied` | producer, type, capacity type, before, after |
| `order_resolved` | completed / rejected / expired, completed and lost units, tokens burnt, refund |

Snapshot at the end of every cycle (domain):

| Table | Content |
|---|---|
| `producer_state` | capacity and max per type, limit, inbound, cut-off price, running investments, outage, degradation applied |
| `producer_stock` | stock per product |
| `reservation_state` | every held reservation and pending claim: bid key, age, priority |
| `order_state` | every live order: tokens, funded, age, accepted, completed, failed, burnt |
| `consumer_state` | balance |
| `telemetry_state` | the telemetry series agents' observations read |

Prices are stored as the 32-bit floats the domain computed. Not recorded: observation tensors (rebuilt from
the snapshot), raw network outputs, anything from `train/`. If `telemetry_state` dominates the volume at 42
producers, the slice (D9) reports it and the director decides whether it stays.

## D3. Completeness without a second simulator

1. **The snapshot is the state.** A test lists the mutable attributes of the system, a producing agent, an
   order, a reservation, a consumer and the telemetry, and fails for any attribute that is neither in a
   snapshot table nor on a short exclusion list with a reason (caches, per-step flags). A new attribute in
   `domain/` therefore breaks the test until someone decides where it goes.
2. **Replay from decisions.** `eval/events/replay.py` plays an episode from its static tables, schedules and
   decision tables with scripted policies, no network. The replayed record (decisions, flows, snapshots) and
   episode row must equal the recorded ones, on the three production paths. A replay runs the domain only: no
   checkpoint, any architecture.

A flow that schema v1 lacks is recovered by a replay with the extra measurement attached, never by playing a
policy again. A new condition (another rule, another stack, another TTL) still needs simulation.

## D4. Recording changes no episode

Every episode row with `record_events` on equals the row with it off on every field but the timing fields,
on the three paths. In the verification slice (D9) every row equals its EXP-0139 row. A difference makes the
run invalid.

## D5. Storage

- One private bucket in Hetzner Object Storage, location `hel1` (the workers' location). Layout:
  `events/v1/<dataset>/<table>/seg_<NNNN>.parquet`, zstd, rows sorted by (`episode_id`, `cycle`, `seq`).
- A dataset is written once. Its `manifest.json` lists every file with SHA-256, bytes and rows, the schema
  version, the engine version, the source commit and the host architecture. The manifest is committed in the
  EXP directory; its SHA-256 is what a reading pins. Agents never delete or overwrite a sealed dataset;
  deletion is the user's call.
- Credentials: created by the user in the Hetzner Console (the only way; they cover every bucket of that
  project). Kept in `~/.config/tokenomics/s3.env`, mode 600 (refused otherwise). The store parses the file and
  puts the values into an in-memory DuckDB secret; nothing else is written. The file is copied to a worker for
  the job and is gone with the worker. Never sourced, never in a process argument, a log, the repository or an
  EXP directory.
- The object storage is the only durable copy. `git-lfs` holds no event data.

## D6. Writing

The driver writes, per segment and table, gzip'd JSON lines to the worker's disk, with the standard library
only. DuckDB then reads them against the typed columns of `eval/events/schema.sql` and writes Parquet, once
to local disk and once to the bucket, on one thread; the stored object's SHA-256 (read back from the bucket)
must equal the local file's, and that hash goes into the manifest. `schema.sql` is the single definition of
the columns; a test checks every record dataclass field against it. Segments are converted and uploaded as
they close, so a killed run keeps what it finished.

## D7. Engine

DuckDB, in process, pinned at 1.5.6 as the optional dependency `events` of the package (the user's choice of
2026-11-30, replacing ClickHouse: at 1 to 3 GB per experiment the engines are equal in capability, and DuckDB
needs no separate process and speaks near-standard SQL). The version is recorded in every manifest and every
result. It reads a dataset's Parquet straight from the bucket through its `httpfs` extension: on the worker at
the end of a run, on any later worker, and for small queries on the research VM under a memory cap and one
thread. The data stays plain Parquet, so another engine (ClickHouse, if a permanent analytics service is ever
wanted) can read the same files; only the SQL files would be rewritten.

Reproducible results: units and tokens are integers; a deciding number uses integer or decimal arithmetic, or
a float sum in a fixed order on one thread. A result file records the query's SHA-256, the manifest's
SHA-256, the engine version and the host architecture.

## D8. Analyses

An analysis is a versioned SQL file under `eval/events/analyses/` (or a Python function over query results
where the logic is procedural). It reads only the store, never a live system. It replaces an observer only
after it equals that observer cell by cell on the same episodes.

In this change: `fund_accounting`, against `eval/fund_trace.py`'s cells (budgets, asked and granted, unspent
overlap, blocked-shortfall cost split, cut-off price source and staleness, by role), on local dry-run episodes
and then on the slice against EXP-0142's recorded `ft_` cells. Other observers are ported one at a time, when
a question needs them.

## D9. Verification slice

A thin driver `train/m6_event_slice.py` plays, with `record_events` on, through `m6_ttl_read`'s job path by
import: EXP-0139's selection at 12 producers, TTL 2, arms `k5_rf5` and `f40_v15`, 2 episodes × replicates
0 / 1 (384 episodes); and at 42 producers the first 4 kept worlds, episode 0, replicate 0, both arms
(8 episodes). x86 only.

Valid when: every row equals its EXP-0139 row (D4); a seeded sample of episodes replays to an equal record
(D3); the uploaded files match the manifest; `fund_accounting`, run from the bucket, equals EXP-0142's `ft_`
cells for the same jobs (skipped with a note if EXP-0142 is not valid). Infrastructure: no reading, no
threshold, no pre-registration beyond the pins (inputs by hash, source commit, engine version).

Reported: bytes per episode and table, recording overhead per size and arm (the same sample with the flag on
and off), conversion and upload time, replay seconds against played seconds, query time.

## D10. Order of work and what follows

One stream. On 2026-11-30 the user put the fund-rule diagnostic (add-fund-rule-diagnostic) first: the
superviser starts this change after that read is reported. Task 0.1 (the environment) is done. The bucket and
credentials are needed from task 2.1's bucket round trip on. The first consumer is whichever diagnostic
follows this change: it records events from its first run, with no observer and no twin.

## Prototype findings and rulings (2026-11-30)

Task 0.2 built a working slice on branch `proto/event-store` (cb149773, off 41edb532; `notes/0.2.md`): the
record, JSON lines → Parquet through DuckDB on local files, replay, and fund accounting in SQL equal to
`FundObserver` in 80 cells. Measured at 12 producers, hand-written stack, horizon 100: recording adds 16–23%
to a 0.34–0.53 s episode (about 0.08 s, so about 1% of a learned-stack episode); 90 KB of Parquet per
episode; replay 0.27–0.37 s per episode, exact on the plain auction and the producer-turn path. The director
read the prototype's changes to `domain/system.py` (every hook sits behind `self._events is not None`); the
superviser reran its 20 tests. Not measured: 42 producers, a learned stack, the bucket.

The tasks below harden this branch; they do not rebuild it. Rulings where the prototype met the design:

1. **D1, the fund step.** `start_ordering` is pinned by v32, so a recording system binds
   `_start_ordering_recorded` on the instance. It calls the pinned method, or the fund rule's copy when a rule
   is set, and reads budgets, asks and grants around the call; it copies nothing, so it cannot drift. Under a
   fund rule the grant is recorded as two numbers, stage 2 and extra, from `System.last_fund_grants`.
2. **D2, the bid key.** `Bid.ordinal` is accepted: key = producer | order | routed cycle | ordinal. The field
   must not take part in comparison (`field(default=0, compare=False)`), so that a stamped and an unstamped bid
   never compare differently.
3. **D2, tables.** Added: `sub_order_outcome_state` and `system_state` (state the first list missed).
   `turn_decision` is one row per producer-cycle with list columns; a per-bid view sits over it.
4. **The acceptance-rule path.** Neither current stack uses it (the bar plays the plain auction, the learned
   stacks the producer turns). It is recorded and stays unchanged, but its decisions are not recorded: an
   episode on that path is marked `replayable = false` in `episodes`. `acceptance_decision` is built when a
   stack needs it.
5. **D3.2, the configuration.** A new table `world_config` holds, per configuration digest, the canonical
   JSON that `load_config` reads; `episodes` carries the digest. Replay rebuilds the world from that JSON, and
   a test round-trips configuration → JSON → configuration to an equal digest. `world_producers` and
   `world_sheets` stay, as views for SQL.
6. **Telemetry stays.** `telemetry_state` is 44% of the rows but 24 KB per episode; the snapshot is the state,
   and observations read it. Revisit only if 42 producers show it above half of the bytes.
7. **Typing and packaging.** `CycleResult.events` gets a union type of the row classes, not `object`.
   `schema.sql` and `analyses/*.sql` become package data.
8. **Volume.** About 35 MB for D9's slice, and well under 1 GB for an experiment at 12 producers; the earlier
   estimate (1–3 GB) was 5–10 times too high. 42 producers are unmeasured.

9. **A subclass, not a constructor flag** (2026-11-30, after the hardening met v33). Pre-registration v33 pins
   `System.__init__`, so the flag cannot be added there without re-freezing a read that is running.
   `RecordingSystem(System)` sets the flag and the list, runs the unchanged constructor (whose first
   `start_cycle` already records) and then binds `_start_ordering_recorded`, which calls the pinned method or
   the rule's copy by name: no stored inner function, no closure. `System` itself carries only class
   defaults (`record_events = False`, `_events = None`). A test holds the pinned functions' sources equal to
   the fund diagnostic's run commit, and a deep-copied recording system must step apart from the original.

10. **Queries across experiments** (2026-11-30, from the user's question). The bucket keeps every dataset, one
    per run, and the engine holds nothing: a query sees exactly the datasets it is pointed at. As built, the
    views attach to one dataset and `episode_id` is only unique inside it. So: `episode_id` becomes a 64-bit
    hash of the dataset name and the job key (unique across the bucket, stable on a re-run); `episodes` gains
    a `dataset` column; `attach_views` accepts a list of datasets (or a glob) and unions them. A reading still
    pins one manifest; a query over several datasets records every manifest's SHA-256 in its result.

Order: the fund-rule diagnostic cuts its run commit first; the hardened branch merges into `new-model` after
that, so the diagnostic's run never includes this code.

## Risks

- **Overhead.** Building rows in Python may slow episodes; the slice measures it. If over 50% at 42
  producers, the director decides between cutting snapshot tables and paying.
- **A tax on rule changes.** A change of the domain's rules must keep the record and the snapshot coverage
  test current. Accepted: the coverage test makes the miss visible.
- **One copy of the data.** The bucket is the only copy. Accepted; a second copy is the user's call.
- **Engine drift.** A DuckDB upgrade may change a float result or the Parquet bytes; the version is pinned
  and recorded.
