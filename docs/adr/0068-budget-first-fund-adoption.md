# ADR-0068: Adopt the budget-first fund as the rule of new world sets

Status: **accepted by the user on 2026-11-30** (the director proposed a fresh-world confirmation first; the user
chose "Внедрять сразу": adopt at once, without it). **Point 1's share signal amended by ADR-0076 (2026-12-08):** new
world sets use `spend_receipts`; the rest of this record stands. ADR-0067 is the producing agent's market view (change
`add-producer-market-observations`).

## Context
ADR-0066 restored the original fund cycle as a diagnostic setting (`fund_mechanism`): every producer's budget is set
at the start of the cycle, before it orders, and is spent whole over its orders. Three reads on the same
world-episodes (EXP-0139's locked selection at TTL 2; 12 producers decide, 42 are reported) now bracket it:

| per episode, 12 producers | the hand-written stack `k5_rf5` + MWWk | the learned stack `f40_v15` |
|---|---:|---:|
| today's rule (EXP-0143) | 3,391 | 3,894 |
| spill rule `cutoff_spill` (EXP-0143) | 4,234 | 4,541 |
| `spend_cutoff`, planner capped at budget ÷ configured cost (EXP-0144) | 3,400 | not applicable |
| `spend_cutoff`, stacks ordering as they do today (EXP-0144 learned, EXP-0145 bar) | 4,258 | 4,555 |

- With the stacks ordering as they do today the mechanism gains +25% (hand-written stack) and +17% (learned stack) over today's
  rule, in every one of the 48 worlds, equals the spill rule within its floor, and worsens no guard (deaths, run-down,
  starvation). At 42 producers: +35% and +21%.
- EXP-0144's stop was caused by a planner rule the diagnostic added (asks capped at the budget at configured cost);
  EXP-0145 removed it and the stop went with it (`cap_is_cause`).
- The shares follow prices: by chain level they move from 86 / 9 / 5 (final / intermediate / raw) to about
  57 / 18 / 25 within 20 cycles, and the intermediate level's accepted input price rises from about 1 to 5.6 tokens
  per capacity unit.
- **Not shown:** that moving prices add units beyond every ask being funded. The mechanism equals the spill rule;
  it does not beat it. Raw producers receive a quarter of the fund and leave two thirds of it unspent.
- **Diagnostic only:** these worlds have been read by seven experiments.

## Decision
1. **The rule of new world sets is `spend_cutoff`:** budgets at the start of the cycle by the previous round's cut-off
   price (an equal share without history), each budget spent whole over the producer's orders. Existing world sets,
   registries and experiments keep today's rule and stay reproducible at their run commits.
2. **A budget prices a producer's orders; a configured cost never caps a quantity.** The planner rule of ADR-0066
   point 3 and `fit_investments` are withdrawn from the mechanism. The configured costs remain only as the default
   weights that spread a budget over a producer's orders until a learned fund turn decides the split.
3. **No fresh-world confirmation before adoption** (the user's decision). The worlds `m6-fund-v1` stay reserved and
   unplayed; they serve the independent read of the rebuilt stack. The parked change `add-fund-rule-confirmation`
   is revised to that purpose.
4. **Adoption, in this order,** each a decision of the user's where marked:
   - the gate's registry, roster and side-effect parameters re-screened under the rule (gate v3; **human gates**);
   - the producing agent's market view (ADR-0067) and the fund turn as the split of the budget over the agent's
     orders; the learned stack rebuilt on them (**the learning method is the user's decision**: imitating today's
     teachers cannot teach the new columns);
   - the mechanism folded into `System`, which ends the diagnostic subclasses and retires the pins of v32 to v36 for
     code at HEAD (their experiments stay reproducible at their run commits).

## Open rule questions for the user (none blocks the adoption's first steps)
- **The share signal.** `spend_cutoff` is the original requirement. `spend_receipts` (the tokens a producer received)
  reads the same for both stacks at 12 producers and for the uncapped stacks at 42.
- **Unspent budgets.** Two thirds of the raw level's budget is not spent. Leave it (tokens are not value and expire),
  or return it to the producers that ask in the same cycle.
- **Adding tokens to an open order.** Today an order's tokens are fixed when it is funded, so a rejected order that is
  still open cannot be priced higher; only the next orders can.
- **One price over all capacity types.** Dormant today (every world has one type per producer and per recipe); to be
  revisited when producers with several capacity types enter the world space, as the user wants later.

## Considered options
- **Adopt the spill rule (ADR-0064).** Same units, a smaller change. Rejected by the user on 2026-11-30: an order is
  placed before its money is known, and the fund's share never reaches prices upstream.
- **Keep today's rule.** Loses 17 to 35% of delivered units on every stack measured.
- **Confirm on fresh worlds first.** The director's proposal (every read so far reused the same worlds); the user
  chose to adopt at once. The risk is carried by the gate's re-screen and by the later independent read.

## Consequences
- The hindsight baseline and every stack's numbers change under the rule; results under the two rules are never
  compared without naming the rule.
- The learned stack was trained under today's fund and plays the mechanism outside its training range until rebuilt.
- More stock is held (bar: 275 → 407 units per cycle), as under the spill.
