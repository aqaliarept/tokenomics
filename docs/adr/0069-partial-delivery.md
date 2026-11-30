# ADR-0069: Partial delivery by part of the order

Status: **accepted by the user on 2026-11-30** (direction and the two choices below, asked with the tool; his words
are in `/srv/research/tokenomics/openspec/changes/add-partial-delivery/notes/user-decisions.md`). Built by the change
`add-partial-delivery`.

## Context
- An order is all or nothing: when a part fails after acceptance, the whole order is lost and the parts already
  made are wasted (`domain/order.py`, `complete_cycle`).
- Every consumer puts its whole equal balance on one order, whatever its quantity, so a larger order has a lower
  price per unit. A producer sorts its bids and its waiting reservations by price.
- EXP-0146 (addendum 2, DIAGNOSTICS 45): under the budget-first fund the orders that expire are the large cheap
  ones. Of the accepted units, 7% expire in bids of 1 to 2 units and 44% in bids of 12 and more; inside one size
  group the cheaper half expires about twice as often. A longer order lifetime removes little of it (`no_lever`).
- Because a split order was lost whole whenever one part failed, splitting did not pay: EXP-0066 read
  `whole_suffices`, and both stacks route every order whole.

## Decision
1. **Partial delivery by part.** Under the world rule `partial_delivery = by_part` every sub-order that its producer
   completes is delivered in the cycle it completes and counts, whatever happens to the order's other parts. A
   sub-order is still accepted and made whole by its producer. The order resolves `completed`, `partial` or
   `rejected`.
2. **It is the rule of new world sets.** Existing world sets, registries and experiments keep all-or-nothing and
   stay reproducible; with the rule unset every path is byte-identical.
3. **Delivered units are the measure, with whole orders beside them.** Delivered units include delivered parts;
   orders delivered in full and partly delivered orders are counted and reported beside them. Where a score counts
   orders, a partly delivered order counts by its delivered share.
4. **Tokens are unchanged.** A part's tokens are burnt at acceptance; quantity never accepted returns its tokens as
   a rejected order does today; nothing is carried between cycles.
5. **The gate's v3 worlds are screened under this rule** (the user's choice): the gate's code and timing continue,
   its pilot and screen wait for the rule.
6. **Order splitting is open again.** No splitting policy is adopted here; the change's read measures the existing
   splitting orderers under the rule, and a learned split belongs to the rebuild of the learned stack.

## Considered options
- **Partial delivery inside a sub-order** (a producer delivers 5 of 8). It would pay at once without any split, but
  it ends the auction's atomic acceptance and changes reservations. Not chosen now; the user took by part first.
- **Keep all-or-nothing and leave it to the agents** (learn to decline large cheap bids). Does not give a large
  order anything.
- **Priority by age for waiting reservations**, or **tokens in proportion to quantity** within a cycle. Both change
  what the price signals; left open with ADR-0068's rule questions.

## Consequences
- The hindsight baseline and every stack's numbers change under the rule; results under the two rules are never
  compared without naming the rule.
- EXP-0066's `whole_suffices` holds only under all-or-nothing.
- Both stacks route whole today, so for them the rule changes nothing until an ordering policy splits; the change
  tests exactly that equality.
- The user's direction of the same day, a learned producer policy for accepting and working orders with a penalty
  for accepting an order and not making it, is planned with the rebuild of the learned stack, not here.
