# Proposal: add-event-store

## Why

Three reads in a row replayed episodes that had already been played, only to measure something new on them:
EXP-0140 was replays in full (576 episodes), EXP-0142 replays EXP-0139's selection again, and each added its own
read-only observer wrapped around the live simulator (`eval/routing_trace.py`, `eval/supply_trace.py`,
`eval/slack_trace.py`, `eval/chain_timing.py`, `eval/fund_trace.py`). EXP-0141 needed no replay because
EXP-0140 happened to save the right trace. An observer records only what its question needs, so the next
question means another replay, another neutrality proof and another pre-registration of collection code.

The user's decision of 2026-11-29: collect the raw events of every episode into an event store and build the
analyses and aggregates there, without repeated simulation. Engine ClickHouse, run on a worker when analysis
is needed; raw events in Hetzner Object Storage.

What the simulator returns today is partial. `CycleResult` carries order outcomes, bid outcomes, auctions and
end capacities. It does not carry order placement, the fund's budgets and grants, routing, production detail,
deliveries, reservations and pending claims, stock, or the agents' decisions. No decision log exists, so no
episode can be repeated without its networks.

## What Changes

- **A complete per-cycle event record from the domain**, opt-in (`record_events`), returned in `CycleResult`.
  The domain stays pure: it returns data and writes nothing. With the flag off every path is byte-identical.
- **A completeness proof:** the simulator's state is rebuilt from the events after every cycle and compared
  with the live state, on all three production paths. A decision log lets any episode be replayed exactly
  without a network.
- **An event store:** typed Parquet files in a private Hetzner Object Storage bucket, one immutable dataset per
  run, sealed by a manifest of hashes kept in git.
- **ClickHouse as the engine**, pinned by version, with no permanent server: `clickhouse local` for readings
  and tests, a server on an ephemeral worker for an analysis session. Nothing durable lives in the server.
- **Analyses read only the store.** The first two (fund accounting, loss reasons) are checked cell by cell
  against today's observers.
- **A reference dataset:** EXP-0142's job set recorded once (12 and 42 producers, TTL 2 / 3 / 4 / 10), neutral
  against EXP-0142's rows, so later ports of the remaining observers need no replay.

Not in this change: the port of the supply-cause, chain-timing and slack observers (follow-up change), making
event recording the default of every driver, any change of what agents observe, of `env/` spaces, of a rule,
roster, registry, champion or gate parameter.

## Impact

- New: `domain/events.py`, `eval/events/` (fold, replay, writer, schema, CLI, analyses), `scripts/events/`,
  ADR-0064, spec `event-store`.
- Changed: `domain/system.py`, `domain/producing_agent.py` (emit events when the flag is on),
  `CycleResult` (one additive field).
- New tool: the `clickhouse` binary (worker cloud-init, research VM for small queries). No new Python
  dependency.
- Needs from the user: a bucket and S3 credentials.
- Compute: tranche 20 vCPU-h for the reference dataset (director's authority; estimate ≈ 12).
