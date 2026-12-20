# Design: the run-down guard's reference among tied members

## D1. The decision (the user, 2026-12-20)

Among the members tied at the hindsight baseline of a world-episode, the paired run-down guard compares the
candidate with the one that has the least working capacity at the end. Asked with the table of rebuild ruling 90;
the alternatives were the present rule (the smallest member id) and teaching the candidate to hold capacity as
the buy-ahead members do.

## D2. The rule

- **Tied at the baseline:** the members whose replicate-mean units equal the largest replicate-mean units of the
  world-episode, by the same value and the same equality `gate.reference_member` uses (under a warm-up, the
  units after it).
- **The reference of the run-down guard:** among them, the member with the least run-down statistic
  (`run_down_statistic` under the file's measure; working capacity at the end for v4 files), ties to the smallest
  member id. A tied member whose statistic is unmeasurable is passed over; if none is measurable the present
  reference stands.
- **The projection** (reported) is read on the same member.
- **Nothing else moves.** `full_orders` and `worst_fill_ratio` keep `reference_member`. At a full baseline every
  tied member fills every consumer, so their worst fill is equal; the user's decision is about capacity.
- **Where it acts.** On `ws_heavy` one member sets the baseline (a tied share of 0.02), so the hard cells do not
  move. On the guard worlds the tied share is 0.36 to 0.84.

## D3. The parameter and the set

- A parameter file field `run_down_reference`, value `least_tied`; absent = the present rule, every path
  byte-identical. The screen does not write it, and its stand-in table (`gate.paired_stand_in`) keeps the present
  reference: a later screen of a v4.1 draft would report its stand-in table under the old rule. A file with the
  field and without the paired margins or without `run_down_measure` is refused.
- **Set v4.1** = `worlds_v4.json` and `roster_v4.json` unchanged, with `side_effect_params_v4_1.json`: the v4
  file's values and `screened_on`, plus the field. `gate_cli.version_set_problem` admits it as it admits v4 (the
  same `screened_on` in the three files). Packaged beside v4, never a default. The v4 parameter file stays, and
  EXP-0190's recompute stays MATCH under it.

## D4. The derived verdicts

The recorded rows of EXP-0190 (`s6`), EXP-0193 (the arm) and EXP-0195 (`s7`) are read again under v4.1 by the
development read's own arithmetic, into a directory of their own beside each record (the records are not
edited). Reported per guard cell: the run-down ratio under v4 and under v4.1, and the verdict. Pre-stated from
the director's scratch (`/srv/research/scratch/pv183/rd_ties.py`): `s7` 0.984 / 0.986 / 0.991 / 0.970 (12 calm,
12 shocked, 42 calm, 42 shocked) against 0.957 / 0.959 / 0.971 / 0.950; a difference from these goes to the
director before the freeze.

## D5. The freeze and what follows

An unconditional `full` passes before `side_effect_params_v4_1.json` is packaged (the director's freeze, reported
to the user). The sealed read of `s7` runs under set v4.1 and is ordered under `rebuild-learned-stack`.

## Risks

- **A change of the measure after a development result.** It removes an arbitrary choice and was decided on a
  table that shows every alternative, the unfavourable ones included; the hard cells and the units clauses do not
  move; no sealed world has been played.
- **A tied member with very little capacity** makes the guard loose on that world-episode. That is the decision's
  meaning: such a member is as good a hindsight baseline as any other. The reported table
  (`run_down_by_reference`: the present rule, least, median, most) stays in every read.

## Read of 2.1 (the director, 2026-12-20)

The derived verdicts equal the pre-stated values: `s7` 0.984 / 0.986 / 0.991 / 0.970, verdict `accept` under v4
and v4.1; the arm the same; `s6` 0.982 / 0.988 / 0.996 / 0.969 (re-derived independently from EXP-0190's rows:
0.9816 / 0.9882 / 0.9964 / 0.9693), `reject` on the same four clauses. No other clause value moves, and the hard
cells read 1.000 under both files. 2.2 goes ahead: the unconditional `full`, then the freeze of set v4.1.

## The freeze of set v4.1 (the director, 2026-12-20)

**Set v4.1 is frozen:** `worlds_v4.json` and `roster_v4.json` as packaged, with
`side_effect_params_v4_1.json` (name `side-effect-params-v4-1`, content hash `cebe041e…`, file sha256
`752ad5e3…`): v4's parameter file plus `run_down_reference = least_tied`, the same `screened_on`; no other key
differs (checked by the director). It is packaged beside v4 and never a default.

The unconditional `full` (task 2.2) ran at 82c98738: 226 files, 225 green, one failed,
`test_rb_s7::test_the_thin_cells_of_exp0193`. The failure was the test's own (its LFS-pointer skip looked at one
file and read another, which the worker did not hold); it was not green at that commit, so it is not a selection
miss. Between 82c98738 and 7ecd1a2f only that test file and the ledger changed, and the file is green at 7ecd1a2f.
The director takes the `full` as passed for the freeze: every file but one is green at the code that is frozen,
and the one exercises no gate arithmetic.
