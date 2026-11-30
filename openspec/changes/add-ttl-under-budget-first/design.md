# Design: add-ttl-under-budget-first

## Context

- ADR-0068 (the budget-first fund adopted), ADR-0063 (`order_ttl` 1 to 10, default 2, set by no gate world).
- `train/m6_ttl_read.py`: `play_ttl_job` plays a world-episode for an arm at a lifetime on each arm's job path;
  EXP-0144 and EXP-0145 set the fund mechanism on the job's configuration around it.
- After adopt-budget-first-fund group 1 the hand-written planner orders under the mechanism as it does under
  today's rule (the cap is gone), so the hand-written stack here is the one EXP-0145 played.
- EXP-0139's locked selection: 48 worlds at 12 producers, 24 at 42.

## D1. Sample and arms

- EXP-0139's selection by hash. **Deciding:** 12 producers, 48 worlds × 2 episodes × replicates 0 / 1, horizon 100.
  **Reported:** 42 producers, 24 worlds × 2 episodes × replicate 0, horizon 200.
- Arms `k5_rf5` (the hand-written stack, with MWWk) and `f40_v15` (the learned stack, trained at TTL 2 under today's fund: outside
  its training range twice over, reported beside the hand-written stack and never deciding alone).
- Fund rule `spend_cutoff` in every job. Lifetimes 2, 3 and 4, the same world-episodes, replicates and draw keys
  at each. TTL 2 is played here too, not taken from EXP-0144 / EXP-0145's rows, so the three lifetimes share one
  code path; its rows are compared with those experiments' rows and a difference is reported with its cause (the
  hand-written stack's rows should equal EXP-0145's).
- Every job records events (the store's standing use); twins on replicate 0 of the first 4 kept worlds per size.

## D2. Validity

A miss makes the run `invalid` (exit 2): demand and shock digests equal across arms, lifetimes and replicates of a
world-episode; every row ran under `spend_cutoff` and its job's lifetime, read at reset; every twin equals its
recorded play; the mechanism identities hold by the query; no failed, missing, doubled or foreign row; the dataset
equals its manifest.

## D3. Readings (12 producers; per arm and lifetime T = 3, 4; EXP-0143's rules)

1. **Price of the lifetime:** per world the mean over episodes and replicates of units at T minus units at TTL 2;
   the mean over worlds, floor 3 SE → `gains` / `level` / `loses`; relative to the mean at TTL 2.
2. **Guards** against the same arm at TTL 2: run-down and starvation share by the paired 3 SE floor; deaths by that
   floor or a rise of the death share above 0.01.
3. **Label:** `lever` (gains, relative ≥ 0.05, no guard worse) / `minor` (the failing condition named) / `none` /
   `harmful`.
4. **The reading** is the hand-written stack's label at T = 3, with the learned stack's label beside it; `lever_both` when both
   read `lever`, `lever_hand_written_only`, `lever_learned_only`, `no_lever`, `harmful` when either reads `harmful`.
   T = 4 is reported with the step from 3 to 4 (paired, same floor).

## D4. Reported, never deciding

The edge `f40_v15` − `k5_rf5` at each lifetime by EXP-0139's rule; consumer units lost at TTL split into waiting
for inputs and not; lost to dearer bids and to capacity; held stock; the delivery delay of input orders and the
share never delivered, from the events; by regime and ρ tercile; per world; everything at 42 producers.

## D5. What each reading leads to

- **`lever_both`, also at 42 (reported):** the director proposes TTL 3 (or 4 when the step from 3 to 4 gains too)
  to the user as part of the gate's new world set, before that set is screened. The user decides; it is a world
  rule.
- **`lever_hand_written_only` or `lever_learned_only`:** to the user with both tables; no proposal without the user.
- **`no_lever`:** TTL 2 stays; the expired units are diagnosed from the events (which of the two halves, at which
  recipe level) before any other lever is proposed.
- **`harmful`:** TTL 2 stays; the side effect is diagnosed first.

## D6. What the result cannot say

Neither stack was built for a longer lifetime, and the learned stack was trained under another fund rule. The
worlds were read by seven experiments: the reading is diagnostic. A longer lifetime changes the task for the hand-written stack
and for a candidate alike; it is not an improvement of an agent.

## Rulings before the run (director, 2026-11-30, on the superviser's three interpretations in v37)

1. **12 producers reads `lever_both` and 42 does not:** the result goes to the user with both tables and no
   proposal. Confirmed.
2. **"TTL 4 when the step from 3 to 4 gains too"** means the step `gains` for both stacks at 12 producers; the
   step at 42 is reported beside it. Confirmed.
3. **The label is `lever_hand_written_only`**, not `lever_bar_only`: GLOSSARY.md forbids "bar" bare, and the label
   was the director's own wording. v37 is re-frozen with the new name before any data.
4. **No recording cut (D2 stands).** A twin difference, a recording failure or an identity miss makes the run
   `invalid`; the cut EXP-0144 carried is removed from this driver. The store has been clean in more than 2,000
   recorded episodes, and the dataset-side lifetime check stays deciding. The twins are played first and the run
   stops at the first difference with the evidence saved, so an invalid run costs minutes.
5. **A missing label gives no "only" reading.** When either stack's label at T = 3 is `undefined`, the combined
   reading is `undefined`. It can occur only with fewer than 2 worlds, that is in a dry run.

