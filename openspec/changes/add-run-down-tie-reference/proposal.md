# Proposal: the run-down guard's reference among members tied at the hindsight baseline

## Why

The first learned stack cleared set v4's development read (`s7`, EXP-0195). Before a sealed read is spent, one
guard was found to be decided by a tie-break.

The paired run-down guard (ADR-0072, ADR-0077) compares the candidate's working capacity at the end of an episode
with that of the member that sets the episode's hindsight baseline, "ties to the smallest member id"
(`gate.reference_member`). On the guard worlds 36 to 84% of the 46 roster members tie at the baseline: they
deliver every order. Their working capacity at the end differs by up to a third, because the buy-ahead members
buy upgrades in the first cycles of a world that uses a tenth of its capacity. `s7`'s guard ratio is 0.950 to
0.971 under the present rule, 0.970 to 0.991 against the tied member with the least capacity and 0.884 to 0.929
against the one with the most (rebuild ruling 90 has the table). The line is 0.95. On the sealed split the guard
would hold in all four guard cells with a probability of about 0.3, by the alphabet.

The user decided on 2026-12-20 (ask tool, "С наименьшей мощностью"): **among the members tied at the baseline, the
reference of the run-down guard is the one with the least working capacity at the end.** A candidate has not run
its capacity down when it holds at least as much as one equally good member.

## What Changes

- A side-effect parameter file may name `run_down_reference = least_tied`. Under it the paired run-down guard
  takes, on each world-episode, the member with the least run-down statistic among the members whose units equal
  the hindsight baseline.
- A new parameter file for set v4 carries the field (set **v4.1**: the registry and the roster of v4 unchanged).
- The development verdicts of `s6`, the arm and `s7` are derived again from their recorded rows under v4.1. No
  world is played.
- An ADR records the decision.

Not changed: the units baseline, `full_orders` and `worst_fill_ratio` (they keep the present reference), the
line 0.95, the measure (working capacity at the end), every world and roster file, and every verdict under a
parameter file without the field.

## Impact

- Code: `eval/gate.py` (the paired run-down's reference), `eval/gate_cli.py` (the parameter field, its
  admission), the parameter file, tests. Files pinned by pre-registrations with data are not edited.
- Specs: `side-effect-guards`.
- Compute: one unconditional `full` before the freeze (about 1.3 vCPU-h); the re-derivations are arithmetic.
- The sealed read of `s7` is ordered by the director after the freeze, under `rebuild-learned-stack`.
