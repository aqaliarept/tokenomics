# ADR-0065: The domain returns its per-cycle record (`record_events`)

Status: accepted (user choice 2026-11-29 / 2026-11-30, change `add-event-store`; rulings 2026-11-30 after the
prototype, branch `proto/event-store`)

## Context
Every diagnostic of the M6 arc ended up replaying episodes it had already played, with a new observer closure
attached to learn one more fact (supply causes, chain timing, the fund). About 63% of EXP-0142's compute and half
of each read's code tasks were data collection. Observer closures also fail in one specific way (DIAGNOSTICS 22): an
instance attribute that wraps `reset`, `start_ordering`, `produce` or `complete_cycle` is shared by a deep copy with
the live system, so a search fork writes into the live episode's tally. The user asked to collect raw events once, into
a store, and analyse them there without simulating again.

## Decision
- `build_system(..., record_events=True)` returns a `RecordingSystem`, a subclass of `System` (the env sets
  `env.record_events` before `reset`). It sets the flag and a plain list before the unchanged `System.__init__` runs
  (the first `start_cycle` already records) and collects frozen rows (`domain/events.py`) in that list, owned by the
  system; they come back in `CycleResult.events` (typed `tuple[EventRow, ...]`, default `()`). A subclass, not a
  constructor flag, because pre-registrations v32 and v33 hash `System.__init__`; `System` itself only gains class
  defaults (`record_events = False`, `_events = None`) and `if self._events is not None` guards in the methods the pins
  do not hash. A cycle's record holds everything from `start_cycle(t)` to the end of `complete_cycle(t)`: **decisions**
  (the decoded commands the domain received), **flows** (what moved) and a **snapshot** of the whole mutable state,
  taken before the next `start_cycle`.
- The domain does no IO, no logging and no numpy; `domain/recording.py` holds the row builders (pure functions) and
  `SNAPSHOT_COVERAGE`: every instance attribute of `System`, `ProducingAgent`, `Order`, `_Reservation`, `Bid`, the
  consumers and the telemetry is listed as recorded (the column that holds it) or excluded (why). A test fails for an
  attribute in neither, so a new domain attribute must be decided there.
- **Flag off: nothing is built and nothing installed**, and every episode is byte-identical to the code without the
  change (tested against hashes of episode rows played by the code before it, plain auction, producer turns and fund
  rules). Flag on: the episode is unchanged too.
- The fund step is recorded by a per-instance wrapper, `System._start_ordering_recorded`, bound at construction only
  when recording. It runs whichever `start_ordering` applies (the pinned method, or ADR-0064's rule copy when a rule is
  set) and copies nothing; it reads the stage-1 budgets and the asks with the same pure functions the fund observer
  reads, and under a rule the grant as two numbers, stage 2 and extra, from `last_fund_grants`. `start_ordering` and the
  fund's stages are hashed by pre-registration v32, so they are not edited.
- A bid has no identity in the domain. `Bid.ordinal` (`field(default=0, compare=False)`, stamped by `System` only when
  recording) is the placement ordinal among a producer's bids of the same order in the routing cycle; with the producer,
  the order and the routed cycle it makes a unique key (`recording.bid_key`).
- **Why a snapshot and a replay, not a fold.** The store keeps the decisions, the flows and the full state of every
  cycle. A fold of events into state would need a second simulator that must equal the domain on every rule; a replay
  runs the domain itself on the recorded decisions (no policy, no network) and must reproduce the record and the episode
  row exactly, which is a test, and the snapshot is what observations are read from. A fact the record lacks is
  recovered by a replay with the extra measurement attached, never by playing a policy again. A new condition (another
  rule, stack or TTL) still needs simulation.
- The acceptance-rule path (ADR-0061) records but its decisions are not a table: its episodes are marked
  `replayable = false`. Neither current stack uses it.
- Row order inside a snapshot must not depend on the process: the telemetry series are built from sets, so the snapshot
  sorts them by key (found by a replay in a process with another hash seed).

## Consequences
- A change of the domain's rules keeps `SNAPSHOT_COVERAGE` and the rows current (a tax, made visible by the test).
- Recording adds 16-23% to a hand-written episode at 12 producers (about 1% of a learned-stack episode) and about
  90 KB of Parquet per episode; 42 producers are unmeasured.
- Storage, replay, analyses and the verification slice live in `eval/events/` and `train/m6_event_slice.py`
  (`openspec/changes/add-event-store`).
