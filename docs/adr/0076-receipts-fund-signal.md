# ADR-0076: The fund's share of new world sets is receipts weighted by the share of cycles a producer asked (`spend_receipts` + `fund_use = asked`)

**Status:** accepted by the user on 2026-12-08. Receipts were adopted first ("Принять выручку"; rebuild-learned-stack
ruling 57). The user then proposed a refinement (ruling 58): a producer that does not use its budget gets less. Three
readings were read on T (EXP-0167), and the user picked **variant A** ("Вариант А"; ruling 61). Amends ADR-0068 point 1,
for the share signal only.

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

**Plain receipts on the training worlds (EXP-0165; T at 12 producers, 83 world-episodes; every `spend_cutoff` play
equal to its recorded row).** In delivered units `level` (3 SE) with `spend_cutoff` for R's members, the present teacher
and the stage-B teacher in every cell (units ratio 0.9997, 1.0027, 1.0047); no death under either. The loop's
starvation is gone (input units granted nothing: R 637 → 44, the stage-B teacher 47,447 → 63; world-episodes with
starved intermediates 22 → 0 for R). **But the fund goes idle:** the raw tier holds about a third of the fund and spends
little of it.

**The refinement on the training worlds (EXP-0167; the same 83 world-episodes; the 30 receipts replays equal
EXP-0165's).** Each producer's receipts average r is multiplied by a **use factor** u, the exponential average of the
part of its budget it used in a cycle. Three readings: **A `asked`** (the budget was granted to at least one ask), **B
`need`** (its asks' summed funding targets over its budget, at most 1), **C `burnt`** (the tokens its own orders burnt
over its budget, at most 1). Every reading is `level` with plain receipts in units for every stack and cell (ratio 0.999
to 1.002, worst single world −2.6%), with no death; the starvation stays gone under all three.

| share of the fund never spent | cut-off | plain receipts | **A** | B | C |
|---|---|---|---|---|---|
| R (the best member per world-episode) | 7.5% | 21.6% | **9.4%** | 14.7% | 9.4% |
| the present teacher | 5.7% | 25.2% | **10.8%** | 16.3% | 11.2% |
| the stage-B teacher | 25.4% | 25.8% | **21.9%** | 27.5% | 22.1% |

On the light worlds the idle share falls 31.6% → 9.4% under A and C (23.9% under B). The risk predicted for C (a
producer whose funded bids are displaced burns nothing, is cut and bids lower still) did not show on T.

## Decision

1. **The fund's share signal of new world sets:** `fund_mechanism = spend_receipts` with **`fund_use = asked`**:
   share_i = 0.10 / N + 0.90 r_i u_i / Σ_j r_j u_j (the equal split while the sum is 0), r_i ADR-0066's average of
   receipts (factor 0.5, from 0), and u_i the exponential average (factor 0.5, **starting at 1**, **unchanged in a cycle
   whose budget is 0**) of "the producer's budget was granted to at least one ask in the cycle". Under the budget-first
   spread a positive budget is granted whole over the producer's asks, so this equals "the producer placed any ask"
   (tested, `tests/test_domain_fund_use.py`). No constant is new or tuned.
2. **A world value:** `fund_use` (`fundUse` in a world file; `config.FUND_USES`; `validate_fund_use`) beside
   `fund_mechanism`; unset = plain receipts, left out of digests, fingerprints and the stored world. Every builder (the
   env, the market view, the event record, a replay) builds the use-factor system the world names
   (`domain/fund_use.py`, `domain/budget_used.py`), so a replay, a registry and this record read the same rule.
   **`need` and `burnt` stay as diagnostic values**, never the rule of a world set.
3. **ADR-0068 stands otherwise:** budgets set at the start of the cycle and spent whole over the producer's asks; a
   budget prices a producer's orders and a configured cost never caps a quantity; the hand-written planners are handed
   the whole fund.
4. **Existing world sets, registries and records stay under their rule** (today's split, `spend_cutoff`, or plain
   receipts where they set it) and stay reproducible at their run commits. Every record names the rule it ran under;
   results under two rules are never compared without naming them.
5. **The rebuild's worlds T and V play under this rule from ruling 61 on**, through new pre-registrations; no pinned
   driver with data is edited.
6. **A tripwire (the user's condition):** the first play under the rule is the teachers' read on V (EXP-0166). If R or
   the present teacher `loses` units in a 12-producer cell (below −3 SE against their recorded `spend_cutoff` rows), or
   a death appears where the cut-off play survived, the decision goes back to the user before anything else is built
   on the rule.

## The named costs

- **The investing stack's idle fund stays near 22%.** A cuts the idle fund for R and the present teacher to about the
  cut-off rule's level, but the stage-B teacher (which orders its own investments) keeps 21.9% of the fund unspent.
  Tokens are not value and expire every cycle (no accumulation, `docs/world-assumptions.md` section 0), so idle tokens
  lose no units on T. Returning unspent budgets within the cycle stays an open rule question (ADR-0068).
- **Read on T at 12 only.** V and 42 producers are not yet read under the rule; the tripwire (decision 6) carries that
  risk.

## Considered options

- **Keep `spend_cutoff`.** The original requirement; level in units on T, but it carries the loop.
- **Plain receipts.** Removes the loop; leaves 22–25% of the fund idle.
- **B `need`.** Half A's effect on the idle fund; cuts producers that buy every cycle with small asks.
- **C `burnt`.** The same effect as A on T, but it can cut a producer whose funded bids are displaced on price.
- **Read V and 42 producers before deciding.** Not taken; the tripwire carries that risk.

## Consequences

- The gate's revision under the rule carries this signal (with `headroom`, the working-capacity guard, `accept_slots`
  under producer turns).
- The learned stack is trained under this rule; the DAgger student of EXP-0164 is a student of `spend_cutoff`.
- `System.funding_budget(pid)` (the learned fund turn's input) keeps today's stage-1 formula, as under ADR-0066.
