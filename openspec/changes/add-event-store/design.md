# Design: add-event-store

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
- `CycleResult.bid_outcomes` and `order_resolutions` are always on. Everything else the observers need they
  read from the live system through instance-attribute closures on `reset`, `start_ordering`, `produce` and
  `complete_cycle`. A deepcopy shares such a closure with the live system (DIAGNOSTICS 22).
- Nothing in `domain/` draws randomness. Demand and shock schedules are drawn by the env before the episode.
- State that changes without any record today: reservation age and priority, an order's age, degradation,
  consumer balances, telemetry series. Bids have no identity; observers use Python `id()`.

## D1. The domain returns the events; it writes nothing

`System(record_events: bool = False)`. When on, every state change appends a frozen dataclass from a new
`domain/events.py` to a plain list owned by the system; `ProducingAgent.produce` returns its events with its
result. `complete_cycle` moves the list into `CycleResult.events` (additive field, default `()`). The record of
cycle t holds everything from `start_cycle(t)` to the end of `complete_cycle(t)`; the events of the next
`start_cycle` belong to the next record.

- No IO, no logging, no numpy in `domain/`; a list of dataclasses is deep-copied with its system, so a search
  fork cannot write into the live episode (the failure of DIAGNOSTICS 22).
- Flag off: no event is built and every existing path is byte-identical. Flag on: the episode is also
  unchanged (D4).
- ADR-0064 records the decision and why it replaces observer closures.

## D2. Event tables (schema v1)

Key of every event row: `episode_id`, `cycle`, `seq` (position in the cycle's record). Orders keep the
domain's ids. A bid gets a stable key from recorded facts (producer, order, routed cycle, index); task 1.1
proves uniqueness. Python `id()` is never recorded.

Written by the env / eval layer, once per episode:

| Table | Content |
|---|---|
| `episodes` | job key, world, episode seed, replicate, arm, rule values (`order_ttl`, fund rule), config hash, checkpoint hashes, source commit, host architecture, horizon, cycles played, the episode row of today's drivers |
| `world_producers`, `world_sheets` | producers, capacity types, `produces`, limits, degradation; process sheets |
| `demand_schedule`, `shock_schedule` | as drawn, with their digests |

Returned by the domain, per cycle:

| Event | Content |
|---|---|
| `cycle_started` | emission, fund, consumer share |
| `order_placed` | order id, kind (consumer / replenishment / investment + type), owner, product, quantity, tokens, TTL |
| `shock_applied` | capacity hit (producer, type, before, removed); outage active (producer) |
| `producer_command` | the producing agent's decoded command |
| `funding_priority` | fund-turn scores per request |
| `fund_budget` | producer, cut-off price used, stage-1 budget |
| `fund_grant` | order, asked, granted, rank |
| `turn_decision` | accept turn: accept bit and priority per bid, priority per reservation and claim |
| `ordering_command` | the ordering agent's decoded command |
| `bid_routed` | bid key, capacity bundle, inputs, tokens, price, order kind, remaining TTL |
| `acceptance_decision` | acceptance-rule output per bid (rule path) |
| `bid_outcome` | completed / reserved / pending / rejected / failed, reason, capacity used per type, inputs consumed, tokens burnt |
| `reservation_state` | per held reservation and pending claim after `produce`: age, priority, dropped or kept |
| `degradation` | producer, type, amount |
| `delivery` | producer, product, quantity into stock, order |
| `investment_applied` | producer, type, capacity type, before, after |
| `order_resolved` | completed / rejected / expired, completed and lost units, tokens burnt, refund |
| `producer_state` | end of cycle: capacity and max per type, stock per product, limit, inbound, cut-off price, running investments, outage |
| `consumer_state` | balance |

`producer_state` and `consumer_state` are snapshots: redundant with the other events by D3, kept because a
query should not have to fold. Prices are stored as the 32-bit floats the domain computed.

Not recorded: observation tensors (rebuilt from the state, D3), raw network outputs, anything from `train/`.

## D3. Completeness is a test, in two parts

1. **Fold.** `eval/events/fold.py` rebuilds from the static tables and the events up to cycle t: every
   producer (capacities, max, stock, limit, inbound, cut-off price, reservations and pending claims with age
   and priority, flags), every live order (tokens, funded, age, accepted, completed, failed, burnt), consumer
   balances, the fund and the telemetry series. After every `complete_cycle` the fold must equal the live
   system and the two snapshot events, field for field; a miss names the field. Covered: the three production
   paths, shocks on, TTL 2 / 4 / 10, 12 producers. Telemetry must match bit for bit; if the fold cannot
   reproduce it from the events, a telemetry snapshot event is added and the director is told.
2. **Replay.** `eval/events/replay.py` plays an episode from its static tables, schedules and recorded
   decisions (`producer_command`, `funding_priority`, `turn_decision`, `ordering_command`,
   `acceptance_decision`) with scripted policies, no network. The replayed events must equal the recorded
   ones. This is the fallback when a question needs a field schema v1 does not have.

A new condition (another rule, another stack, another TTL) still needs simulation. The store removes replays
for new measurements, not new experiments.

## D4. Recording changes no episode

Every episode row with `record_events` on equals the row with it off on every field but the timing fields,
on the three paths. In the reference dataset (D9) every row equals its EXP-0142 row. A difference makes the
run invalid.

## D5. Storage

- One private bucket in Hetzner Object Storage, location `hel1` (the workers' location; traffic inside the
  region is free). Layout: `events/v1/<dataset>/<table>/seg_<NNNN>.parquet`, zstd, rows sorted by
  (`episode_id`, `cycle`, `seq`).
- A dataset is written once. Its `manifest.json` lists every file with SHA-256, bytes and rows, the schema
  version, the ClickHouse version that wrote it, the source commit and the host architecture. The manifest is
  committed in the EXP directory; its SHA-256 is what a reading pins. Agents never delete or overwrite a
  sealed dataset; deletion is the user's call.
- Credentials: created by the user in the Hetzner Console (the only way; they cover every bucket of that
  project). Kept in `~/.config/tokenomics/s3.env`, mode 600, on the research VM; copied to a worker for the
  job and gone with the worker. Never sourced into a shell that echoes, never in a query text, a process
  argument, a log, the repository or an EXP directory. ClickHouse reads them from a generated config file
  (a named collection), mode 600.
- The object storage is the only durable copy. `git-lfs` holds no event data.

## D6. Writing

The driver writes, per segment and table, gzip'd JSON lines to the worker's disk, with the standard library
only. `clickhouse local` then reads them against the typed structure of `eval/events/schema.sql`, writes
Parquet and uploads it. `schema.sql` (ClickHouse DDL) is the single definition of the columns; a test checks
every event dataclass field against it. Python gains no dependency. Segments are converted and uploaded as
they close, so a killed run keeps what it finished.

## D7. Engine

ClickHouse, one pinned version for writing and reading, recorded in every manifest and every result.

- **`clickhouse local`** (no daemon): conversion, readings, tests. It reads the dataset's Parquet straight from
  the bucket. Runs on the worker at the end of a run and on any later worker; small queries may run on the
  research VM under a memory cap.
- **A server on an ephemeral worker** for an analysis session: `scripts/events/events-server-up` creates the
  worker, starts the server on the tailnet address with a password (a default install listens unauthenticated
  with an admin user), defines the dataset's tables over the bucket and may load them into local tables for
  speed. `events-server-down` destroys it. Nothing durable lives there.
- **Reproducible results:** units and tokens are integers; a deciding number uses integer or decimal
  arithmetic, or a float sum in a fixed order on one thread. A result file records the query's SHA-256, the
  manifest's SHA-256, the engine version and the host architecture. Float results are compared across
  architectures before any reading relies on them.

No Kafka, no stream processor, no permanent server: runs are batches and deterministic.

## D8. Analyses

An analysis is a versioned SQL file under `eval/events/analyses/` (or a Python function over query results
where the logic is procedural). It reads only the store, never a live system. It replaces an observer only
after it equals that observer cell by cell on the same episodes.

In this change, both proved on local dry-run episodes and then on the reference dataset:

- `fund_accounting`: against `eval/fund_trace.py`'s cells (budgets, asked and granted, unspent overlap,
  blocked-shortfall cost split, cut-off price source and staleness, by role).
- `loss_reasons`: against the routing tracer's lost consumer units by reason.

Follow-up change: supply causes, chain timing, capacity shares and the slack bounds' inputs, the gate's
episode statistics.

## D9. Reference dataset

A thin driver `train/m6_event_reference.py` plays EXP-0142's observed job set (12 producers: three arms, TTL
2 / 3 / 4 / 10, 192 episodes each; 42 producers: the cells EXP-0142 played) through `m6_supply_ttl`'s job
builders unchanged, observers attached as in EXP-0142, with `record_events` on. No twin is played: EXP-0142's
rows are the reference, by hash. x86 only.

Valid when: every row equals its EXP-0142 row (D4); the fold holds on every episode at 12 and on a seeded
sample at 42 (D3); the uploaded files match the manifest; both analyses, run from the bucket, equal EXP-0142's
recorded cells. It is infrastructure: no reading, no threshold, no pre-registration beyond the pins (inputs by
hash, source commit, engine version). If EXP-0142 ends invalid, the reference rows become EXP-0139's for
`k5_rf5` and `f40_v15`, with a twin for `f40_def`, and the director re-sizes.

Reported: bytes per episode and table, recording overhead per arm (seconds with the flag on against off),
conversion and upload time, query time of both analyses.

## D10. Order of work and what follows

One stream: the superviser starts after EXP-0142 is reported. The bucket and credentials are needed from
task 2.2's upload test on. After this change: the observer ports (follow-up), then every new driver records
events and a pre-registration pins queries and a manifest instead of collection code. The fund-rule diagnostic
is planned after this change so that it records events from its first run.

## Risks

- **Overhead.** Building events in Python may slow episodes; measured in the timing step before the run is
  sized. If over 50% at 42 producers, the director decides between cutting snapshot events and paying.
- **Telemetry and float order.** The fold may not reproduce the telemetry series bit for bit; fallback in D3.
- **SQL ports of procedural classifiers** (supply causes) may be hard; D8 allows Python over query results.
- **One copy of the data.** The bucket is the only copy; every dataset is rebuildable by replay (D3) from its
  decision log only while the bucket lives, so a sealed dataset's decision tables are also the last line.
  Accepted; a second copy is the user's call.
- **Engine drift.** A ClickHouse upgrade may change a float result; the version is pinned and recorded.
