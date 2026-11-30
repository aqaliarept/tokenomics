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

Scope cut on 2026-11-29 after the director's cost assessment (the user chose the reduced variant;
`notes/user-decisions.md`).

- **A per-cycle record from the domain**, opt-in (`record_events`), returned in `CycleResult`: the agents'
  decisions, the flows of the cycle, and a full snapshot of the state. The domain stays pure: it returns data
  and writes nothing. With the flag off every path is byte-identical.
- **Completeness without a second simulator:** the snapshot is the whole state by construction (a test fails
  when a state attribute is neither recorded nor excluded with a reason), and any episode replays exactly from
  its recorded decisions without a network when a flow turns out to be missing.
- **An event store:** typed Parquet files in a private Hetzner Object Storage bucket, one immutable dataset per
  run, sealed by a manifest of hashes kept in git.
- **ClickHouse as the engine**, one pinned version, run as `clickhouse local` (no daemon). A server on an
  ephemeral worker stays possible and is built when an analysis session needs it.
- **One analysis in this change:** fund accounting, checked against today's observer. Others are ported one at
  a time, when a question needs them.
- **A verification slice** on a worker: recorded episodes equal EXP-0139's rows, with the measured overhead and
  data volume.

Not in this change: a proof of completeness by folding events into state, server scripts, a program of
observer ports, a reference dataset of EXP-0142's whole job set, making recording the default of every driver,
any change of what agents observe, of `env/` spaces, of a rule, roster, registry, champion or gate parameter.
The fund-rule diagnostic runs before this change (the user's order of 2026-11-30); the first consumer is the
diagnostic that follows it.

## Impact

- New: `domain/events.py`, `eval/events/` (replay, writer, schema, CLI, one analysis), `scripts/events/`
  (done, task 0.1), ADR-0065, spec `event-store`.
- Changed: `domain/system.py`, `domain/producing_agent.py` (record when the flag is on), `CycleResult`
  (one additive field).
- New tool: the `clickhouse` binary, pinned 26.8.51.4 (installed on the research VM; a worker installs it with
  the same script). No new Python dependency.
- Needs from the user: a bucket and S3 credentials (`notes/0.1.md` has the three steps).
- Compute: tranche 8 vCPU-h for the verification slice (director's authority; estimate ≈ 4).
