# Proposal: gate v4 (the gate set under the world rules of new world sets, a subject for the rebuilt stack)

## Why

The rebuild (`rebuild-learned-stack`, rulings 62 to 83) has a candidate. On validation worlds the stack `s6`
(EXP-0179) delivers more consumer units than the best hand-written member in hindsight at 12 producers (ratio
1.071 calm, 1.092 shocked) and at 42 (pooled 1.053, nine of nine world-episodes at 0.95 or more), with every
guard better and less held stock. It cannot be judged by the gate as packaged:

- **Gate v3's worlds are frozen under the old fund rule.** `worlds_v3.json` records `fund_mechanism =
  spend_cutoff`. The user adopted `spend_receipts` with `fund_use = asked` for new world sets (ADR-0076), removed
  the replenish cap as an action limit (ADR-0074) and widened the accept slots at 42 (ADR-0075). The candidate
  was built under those rules. None of EXP-0154's 44,032 screen rows can be reused.
- **The gate cannot play the candidate.** The `portable` subject loads `producer_scorer` and `orderer_scorer`
  checkpoints into `joint_stack_env` with `producer_turns = False`. The rebuilt stack needs producer turns with
  its accept head, the market view, its level head and the accumulator decode of its toggles.
- **The registry and its job rows record two world rules only** (`fund_mechanism`, `partial_delivery`). They
  cannot record, apply or check `fund_use`, `replenish_bound` or `accept_slots`.
- **The run-down guard reads the wrong quantity.** The user decided on 2026-12-07 that the gate reads working
  capacity at the end against the hindsight-baseline member's. `gate.run_down_statistic` still reads current
  over max capacity, and no frozen parameter file carries the new measure.
- **The roster lacks the strongest hand-written stacks.** The uncapped reference members are 17% ahead of their
  capped twins on the hard training worlds (EXP-0159 attempt 4). The user decided on 2026-12-09 that the roster
  holds decentralised hand-written stacks only, these included, and that the stage-B planner is reported beside
  the gate as a reference level.

A full new screen is costly (development estimate 47.2 vCPU-h, stop 70.8; sealed at 42 about 83). On validation
worlds the candidate does not yet clear the calm margin at 42 (1.018 against 1.05, one world at 0.980). So the
change is staged: the code and a cheap preview come first, and the screen is bought on evidence.

## What Changes

- **World rules of a gate set become recorded values.** The registry, every job row and the report's spec carry
  `fund_mechanism`, `fund_use`, `partial_delivery`, `replenish_bound` and `accept_slots`; each is applied when a
  world is built and checked in force at every reset. Unset values stay out of every hash, so sets v1 to v3 are
  byte-identical.
- **Registry v4 draft.** Every v3 world and seed is carried as a candidate under the new rule values and a new
  hash. The hard families' keep decisions are taken again under the new rules by v3's staged pre-screen.
- **Roster v4 draft.** Roster v3's 36 members plus the 11 uncapped reference members. Pruning by v3's rule. At
  42 producers the second wave plays the 36, the uncapped members that set a hindsight baseline at 12 in the
  first wave, and four uncapped members always.
- **A gate subject for the rebuilt stack** (`rebuilt`): its checkpoint pinned by hash, producer turns with the
  learned accept head, the market view, the level head with its position decode, the accumulator decode;
  events recorded on every 12-producer episode.
- **The run-down guard's measure in v4 parameter files:** working capacity at the end against the
  hindsight-baseline member's, margin 0.95, with the 20-cycle projection reported. An ADR records it.
- **The stage-B planner as a reported reference:** its rows on the report's development worlds, never in the
  hindsight baseline or the verdict.
- **A preview read before the screen** (marked "not an acceptance read"): the candidate and a small set of
  hand-written members on the development gate worlds, to decide whether the screen is bought now.

## Impact

- Specs: `gate-harness` (world rules recorded and enforced, roster v4, reference levels, the rebuilt subject),
  `side-effect-guards` (the run-down measure of v4 files).
- Code: `eval/registry.py`, `eval/gate_cli.py`, `eval/gate.py`, `eval/roster.py`, `eval/prescreen.py`, a new
  subject module; sets v1 to v3, their reports and every pre-registration pin stay byte-identical.
- Compute: tranche G2, 110 vCPU-h, staged (design.md D8). Sealed worlds are not played in this change.
- Decisions already taken by the user: the fund rule (ADR-0076), the replenish bound (ADR-0074), the run-down
  measure (2026-12-07), the roster (2026-12-09). Freezing and packaging the set are the director's.
