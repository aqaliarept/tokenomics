# ADR-0079: The paired run-down guard reads against the tied member with the least working capacity (`least_tied`)

**Status:** accepted. The user decided on 2026-12-20, asked with the tool ("С наименьшей мощностью"; rebuild
ruling 90, change `add-run-down-tie-reference` design D1). The code is that change's task 1.1. A parameter file
without the field decides as before, byte-identical.

## Context

The paired run-down guard (ADR-0072, read on working capacity since ADR-0077) compares a candidate's working
capacity at the end of an episode with the member that sets the episode's hindsight baseline. The baseline member
is `gate.reference_member`: the largest replicate-mean units, ties to the smallest member id.

On set v4's guard worlds (`sparse_wide`) 36 to 84% of the 46 roster members tie at the baseline, because they
deliver every order. Their working capacity at the end differs by up to a third: the buy-ahead members buy upgrades
in the first cycles of a world that uses a tenth of its capacity. So the guard was decided by the alphabet.

`s7`'s guard ratios (EXP-0195) by which tied member is taken (rebuild ruling 90), cells 12 calm / 12 shocked /
42 calm / 42 shocked:

| tied member taken | 12 calm | 12 shocked | 42 calm | 42 shocked |
|---|---:|---:|---:|---:|
| the smallest id (the present rule) | 0.957 | 0.959 | 0.971 | 0.950 |
| the least working capacity | 0.984 | 0.986 | 0.991 | 0.970 |
| the median | 0.954 | 0.949 | 0.956 | 0.944 |
| the most working capacity | 0.925 | 0.884 | 0.929 | 0.912 |

The line is 0.95. The alternatives put to the user were the present rule, and teaching the candidate to hold
capacity as the buy-ahead members do.

## Decision

A side-effect parameter file may name **`run_down_reference = least_tied`**.
- **The tied members:** those whose replicate-mean units equal the episode's largest, by `reference_member`'s own
  value and equality (after the warm-up under W).
- **The reference:** under the field, the paired run-down guard reads each world-episode against the tied member
  with the least run-down statistic (working capacity at the end under v4's measure), ties to the smallest id. A
  tied member whose statistic is unmeasurable is passed over; if none is measurable the present reference stands.
- **The projection** (reported) is read on the same member.
- **The other paired guard is unchanged:** `full_orders` and `worst_fill_ratio` keep `reference_member`. At a full
  baseline every tied member fills every consumer, so their worst fill is equal; the decision is about capacity.

A candidate has not run its capacity down when it holds at least as much as one equally good member.

**The rule's conditions.**
- **It needs the paired guards and a run-down measure;** a file with the field but without them is refused.
- **The screen does not write it.**
- **Set v4.1:** `worlds_v4.json` and `roster_v4.json` unchanged, with `side_effect_params_v4_1.json` (name
  `side-effect-params-v4-1`): v4's values and `screened_on`, plus the field. It is packaged beside v4 after its
  freeze, never a default. The v4 file stays, and every v4 verdict recomputes MATCH under it.

## Consequences

- **What moves:** only the run-down guard on world-episodes where members tie, which in practice means the guard
  worlds. On `ws_heavy` one member sets the baseline (a tied share of about 0.02).
- **The alternatives stay visible:** every development read reports per guard cell the ratio under the smallest
  id, the least, the median and the most working capacity among the tied, and the tied share
  (`eval/buffer_check.run_down_by_reference`).
- **A loose spot:** a tied member with very little capacity makes the guard loose on that world-episode. That is
  the decision's meaning: such a member is as good a hindsight baseline as any other.
