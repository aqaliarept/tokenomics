# Proposal: add-budget-first-fund-diagnostic

## Why

The user's critique of 2026-11-30: a producing agent places its orders before it knows its budget, so the
fund's share gives no feedback and a producer cannot move the prices of investment products and raw inputs
through the fund.

The records agree. A producer's budget is computed after its asks, from who else asked. The tokens on an input
or investment order are a fixed cost from the world's configuration (`replenish_cost_per_unit × quantity`, the
investment's `cost`; the funding target of the decision record on greedy survival-first funding), and the fund
grants no more than that. So prices upstream are pinned by constants: cut-off prices are about 15 for final
producers (consumer tokens), about 1 for intermediate producers and about 2.3 for raw producers at every rule,
order lifetime and stack measured.

EXP-0143's rows show the consequence. At 12 producers the intermediate level receives about 22,000 tokens per
episode for what it sells, 8% of all tokens paid to producers, and asks the fund for 26,000 to 31,000, 40% of
all asks. Final producers receive 77 to 80% and ask 54%. No split of the fund by a signal measured at those
fixed prices can fund the intermediate level; EXP-0143's spill rule gains its 17 to 25% by ending the fund's
rationing, not by restoring a signal, and under it the intermediate level's stage-1 share is still 9%.

The original design said consumer tokens "do not cascade upstream". The user's principle reverses that: no
order without money, and a share that follows what a producer is paid. On 2026-11-30 the user accepted a
two-stage plan: a cheap mechanical diagnostic first, the full redesign (budget observed, token allocation as an
agent's decision, stacks rebuilt) only if the diagnostic is not worse than the spill rule.

## What Changes

- **Two diagnostic fund mechanisms**, default unchanged. Both: (1) each producer's budget is set at the start
  of the cycle, before it orders, and its planner receives it; (2) the budget is spent whole, spread over the
  producer's orders in proportion to their costs, with no cap at the cost. They differ in the share:
  `spend_cutoff` keeps the original requirement as the user recalled it on 2026-11-30 (the previous round's
  cut-off price; an equal share where there is no history); `spend_receipts` follows the tokens a producer
  received for accepted bids.
- **A read on EXP-0143's world-episodes at TTL 2:** the bar `k5_rf5` (deciding: a rule-based stack reads
  prices it was not trained on without harm) and the learned stack `f40_v15` (reported: it meets prices outside
  its training range), neither rebuilt, against EXP-0143's recorded rows under `cutoff` and `cutoff_spill`.
- **Two pre-registered readings for the bar, per mechanism:** against today's rule (`lever` / `minor` / `none`
  / `harmful`), and against the spill rule (`above_patch` / `matches_patch` / `below_patch`).
- **The mechanism, reported from the event store:** shares by chain level over time, prices by level, what
  expensive orders displace, run-down, held stock.

Not in this change: the full redesign, a change of what agents observe, a token-allocation action, training,
adopting any rule, a gate world, registry, roster, champion or gate parameter. Adoption of any fund rule waits
for this read and for add-fund-rule-confirmation's.

## Impact

- New: the mechanisms behind a diagnostic setting (touching nothing pre-registrations v27 to v34 pin),
  `train/m6_fund_budget_first.py`, `train/registry/m6_prereg_v35.json`, a decision record for the setting, a
  glossary term (receipts).
- Compute: tranche 18 vCPU-h on a Hetzner x86 `ccx33` (director's authority; estimate ≈ 9).
- Starts after add-fund-rule-confirmation's read is reported.
