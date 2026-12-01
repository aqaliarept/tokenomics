# Proposal: add-partial-delivery

## Why

EXP-0146 read the order lifetime under the budget-first fund and found no lever. The director's diagnosis from its
event record (RESULT.md, addendum 2; DIAGNOSTICS 45): the consumer orders that expire are the large cheap ones.
Every consumer puts its whole equal balance on one order, so a larger order has a lower price per unit, and a
producer serves bids and waiting reservations by price. Of the accepted units, 7% expire in bids of 1 to 2 units
and 44% in bids of 12 and more. An order is all or nothing: a failed part sinks the whole order
(`domain/order.py`, `complete_cycle`), so a large order gets nothing, not less.

The user's direction of 2026-11-30 (`notes/user-decisions.md`): build partial delivery, count delivered units
beside orders delivered in full, and let order splitting, excluded earlier, matter again. Asked with the tool, the
user chose **partial delivery by part of the order** (a sub-order is still made whole by its producer) and **the
gate's v3 worlds are screened after it**.

## What Changes

- **A world rule** `partial_delivery` (ADR-0069): under `by_part` every completed sub-order of an order is delivered
  and counts, whatever happens to the other parts. Unset, every path is byte-identical to today. It is the rule of
  new world sets; existing sets, registries and experiments keep all-or-nothing.
- **Measures:** delivered units include the delivered parts; orders delivered in full, partly delivered orders and
  their units are counted beside them.
- **A read** of what the rule is worth with the ordering policies that exist: the hand-written producer `k5_rf5`
  with MWWk (whole orders, the hand-written stack) and with two existing splitting orderers, under both rules, on
  EXP-0139's locked selection under `spend_cutoff`. No ordering policy is designed or tuned for it.

## Not in this change

- Partial delivery inside a sub-order (a producer making 5 of 8): the user chose by part first.
- The learned producer policy for accepting and working orders, with a penalty for accepting an order and not
  making it (the user's direction of the same day): it belongs to the rebuild proposal of the learned stack, the
  director's next plan.
- A splitting ordering policy, learned or hand-written. The gate's registry, roster and parameters (add-gate-v3
  carries the rule at registry level in its own revision R6).

## Impact

- New spec `order-delivery`. ADR-0069. `domain/` (order resolution, deliveries per part), `env/` and `eval/`
  measures, the event record's `order_resolved` outcome, the market view's delivered and lost units.
- A thin read driver by import; pre-registration v38; one worker run, tranche 15 vCPU-h.
- add-gate-v3: pilot 6.1 and screen 7.1 wait for group 1 of this change.
