# Proposal: add-ttl-under-budget-first

## Why

Under the adopted budget-first fund (ADR-0068) the largest remaining loss is consumer orders that expire: at 12
producers the hand-written stack (`k5_rf5` + MWWk) delivers 4,258 units per episode and loses 1,632 to the order lifetime, 358 to dearer bids and
157 to capacity that does not fit (EXP-0145). The user's remark of 2026-11-30: many orders are not delivered
because of the TTL, so it is a lever for the next experiments.

The lifetime was read before, under today's fund rule: TTL 3 and 4 gained 4 to 5% for the hand-written stack and about 2% for the
learned stack at 12 producers and nothing at 42 (EXP-0139), TTL 10 gave no more, and the orders kept expiring
because their inputs were not delivered (EXP-0142). The user kept TTL 2. Those reads are no evidence under the new
rule: inputs are funded now, 22% of the delivered input orders arrive one or two cycles after they are placed
(EXP-0145, addendum 2), and of the 1,632 expired units 865 were waiting for inputs and 767 were not.

The order lifetime is a world rule. The gate's new world set (add-gate-v3, revised) would have to carry it, so it
is read before that set is screened.

## What Changes

- **One read:** the hand-written stack and the learned stack, neither rebuilt, under `spend_cutoff` at `order_ttl` 2, 3 and 4 on
  EXP-0139's locked selection (the worlds of EXP-0143 to EXP-0145): 12 producers decide, 42 are reported.
- **A pre-registered reading per stack and lifetime:** what a longer lifetime adds over TTL 2 under the same fund
  rule, with the guards, and whether the learned stack's edge over the hand-written stack holds.
- **Reported:** where the expired units go (waiting for inputs or not), held stock, delivery delay.

## Not in this change

No lifetime is adopted: a result goes to the user as a proposal for the gate's new world set. No stack is rebuilt
or tuned for a longer lifetime. No registry, roster or gate file changes.

## Impact

- Spec `world-rule-read` (one requirement added).
- A thin driver by import; pre-registration v37; one worker run of about 12 vCPU-h.
