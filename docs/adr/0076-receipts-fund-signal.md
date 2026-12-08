# ADR-0076: The fund's share signal of new world sets follows receipts (refinement pending EXP-0167)

**Status:** draft. The user adopted receipts on 2026-12-08 ("Принять выручку"; rebuild-learned-stack ruling 57), then
proposed a refinement the same day (ruling 58): a producer's share shrinks with the part of its past budget it did not
use. **Which form is the signal is open** until both readings of the refinement are read on T beside plain receipts
(EXP-0167); V is played once, under the final form (EXP-0166, held). Amends ADR-0068 point 1 for the share signal only.

## Context

ADR-0068 made the budget-first fund (ADR-0066) the rule of new world sets with the share signal `spend_cutoff`: every
producer's budget at the start of the cycle follows its held cut-off price (the lowest accepted bid price per capacity
unit of its last round with an accepted bid; 1 / N without history). ADR-0066 also defined `spend_receipts`: the share
follows each producer's averaged receipts, r ← 0.5 r + 0.5 funds, share = 0.10 / N + 0.90 r / Σ r.

**The loop (DIAGNOSTICS 64, EXP-0163).** Raw products are every tier's restoration and upgrade product, and
investment bids carry a high price per capacity unit. A policy that orders many investments raises the raw producers'
cut-off price; `spend_cutoff` then moves the fund to them, though they spend little of it (they buy only their own
investments); the intermediate producers' budgets collapse, their input asks get zero tokens, and starved they accept
cheaper bids, so their own cut-off falls further. On V's `calm-065` the stage-B teacher lost 21% of its units against R
this way, with the intermediates' budget share 24% → 1%.

**The read on the training worlds (EXP-0165; T at 12 producers, 83 world-episodes; every `spend_cutoff` play equal to
its recorded row).** `spend_receipts` − `spend_cutoff` in delivered units is `level` (3 SE) for R's members, the
present teacher and the stage-B teacher in every cell (all of T, T-hard, each family × regime); units ratio 0.9997,
1.0027, 1.0047; no death under either signal. Working capacity at the end, receipts over cut-off: 0.986, 1.003, 1.009
(the stage-B teacher 1.08 on T-hard).

| stack | input units granted nothing: cutoff → receipts | world-episodes with starved intermediates | share of the fund never spent: cutoff → receipts |
|---|---|---|---|
| R's members (4 × 83 plays) | 637 → 44 (of 3.10 M) | 22 → 0 | 7.5% → 21.6% |
| present teacher | 109 → 77 (of 703 k) | 3 → 0 | 5.7% → 25.2% |
| stage-B teacher | 47,447 → 63 (of ~0.7 M) | 3 → 0 | 25.4% → 25.8% |

## Decision

1. **The fund's share signal of new world sets follows receipts:** `fund_mechanism = spend_receipts`, ADR-0066's
   definition (floor 0.10, average 0.5; `domain/budget_first.py`), nothing tuned; **or one of its two use-factor
   forms** (ruling 58, `domain/budget_used.py`, diagnostic until chosen): r_i is multiplied by a use factor u_i, the
   average (factor 0.5, from 1, unchanged where the budget is 0) of the part of its budget the producer used in a
   cycle: `asked` = 1 with any ask, else 0; `need` = min(1, its asks' summed funding targets / its budget). With u = 1
   both are plain receipts. A third, `burnt` (used = min(1, the producer's own orders' tokens burnt / its budget)), was added by
   ruling 58 as amended. **Open: plain, `asked`, `need` or `burnt`**, the user's choice on EXP-0167's rows. The chosen form
   is a world value beside `fund_mechanism` (`fund_use`, `fundUse`; `domain/fund_use.py`), so a replay, a registry and
   this record read the same value.
2. **ADR-0068 stands otherwise:** budgets set at the start of the cycle and spent whole over the producer's asks; a
   budget prices a producer's orders and a configured cost never caps a quantity; the hand-written planners are handed
   the whole fund.
3. **Existing world sets, registries and records stay under their rule** (today's split, or `spend_cutoff` where they
   set it) and stay reproducible at their run commits. Every record names the rule it ran under; results under the two
   signals are never compared without naming the signal.
4. **The rebuild's worlds T and V play under `spend_receipts` from ruling 57 on**, through new pre-registrations; no
   pinned driver with data is edited.
5. **A tripwire (the user's condition):** the first play under the chosen form is the teachers' read on V at 12 and 42
   producers (EXP-0166). If R or the present teacher `loses` units in a 12-producer cell (below −3 SE against their
   recorded `spend_cutoff` rows), or a death appears under receipts where the cut-off play survived, the decision goes
   back to the user before anything else is built on the rule.

## The named cost

**An idle fund.** Under receipts the raw tier holds about a third of the fund in the last quarter and spends little of
it: the share of the fund never spent rises to 22–25% for R and the present teacher (up to 32% on the light worlds).
Tokens are not value and expire every cycle (no accumulation, `docs/world-assumptions.md` section 0), so idle tokens
lose no units on T; they are a signal the economy does not use. Returning unspent budgets within the cycle stays an
open rule question (ADR-0068).

## Considered options

- **Keep `spend_cutoff`.** The original requirement; level in units on T, but it carries the loop, which costs units
  where a stack invests heavily (EXP-0163's two large V worlds).
- **Read V and 42 producers before deciding.** Not taken by the user; the tripwire carries that risk.
- **Look for another signal.** Not taken.

## Consequences

- The gate's revision under the rule carries the receipts signal (with `headroom`, the working-capacity guard,
  `accept_slots` under producer turns).
- The learned stack is trained under the adopted signal; the DAgger student of EXP-0164 is a student of the old one.
- `System.funding_budget(pid)` (the learned fund turn's input) keeps today's stage-1 formula, as under ADR-0066.
