# Design: add-budget-first-fund-diagnostic

## Context

- The fund today (`domain/system.py`): the fund is half of the emission each cycle; `start_ordering` computes
  stage-1 budgets among the producers that have asks, by cut-off price, and stage 2 fills each producer's asks
  up to their funding targets (fixed costs). `cut_off_price` is the lowest accepted price of the cycle.
- A producer's receipts exist already: `ProducingAgent.funds` is the sum of the tokens of the bids it accepted
  this cycle.
- The hand-written planner (`domain/producer_planner.py`) takes a `funding_budget` and spends it in the
  domain's priority order; `eval/baselines.py` passes the whole fund, "because the current system fund is
  shared across producers". The learned producer observes the fund's level and its own cut-off price, not a
  budget (add-fund-rule-diagnostic `notes/1.1.md`).
- EXP-0143 (`experiments/EXP-0143-m6-fund-rule/`) holds rows for `cutoff` and `cutoff_spill` on EXP-0139's
  locked selection for both stacks: 192 episodes per arm and rule at 12 producers, 48 at 42. Measured from
  them (director, 2026-11-30): tokens received by level 77–82% / 8–10% / 10–16% (final / intermediate / raw),
  asks 52–55% / 40–45% / 3–7%, stage-1 budgets 85–87% / 9–10% / 4–6%.
- Pre-registrations v32 to v34 pin `System.__init__`, `start_ordering`, the fund's stages and
  `distribute_by_fund_rule`. ADR-0065's `RecordingSystem` shows the pattern for behaviour that must not touch
  them: a subclass built by `build_system`.

## D1. The two mechanisms

A diagnostic setting, unset by default and set by no gate world, registry or roster; with it unset every path
is byte-identical. Nothing v27 to v33 pin is edited (v34 has no data: its read was cancelled, and it is
re-frozen when that change is revised); the mechanisms live in a subclass or another unpinned
path, and every pin test passes.

Common to both:

1. **Budgets at the start of the cycle.** After the emission and before any producing agent acts, every
   producer gets a budget: budget_i = fund × share_i, integers by the largest-remainder rule, summing to the
   fund. The budget is readable from the system (`producer_budget(pid)`).
2. **The budget is spent whole.** At the fund step a producer's budget is spread over its orders that require
   funding in proportion to their funding targets, by the largest-remainder rule, with no cap at the target.
   An order without a target takes an equal weight. A producer with no such order leaves its budget unspent.
   An order that would receive 0 tokens is left unfunded, as today.
3. **The planner gets its budget.** For the bar, the planner's `funding_budget` is the producer's budget
   instead of the whole fund, so it trims its asks to what it can pay at cost. The learned stack's
   observations are unchanged.

The share:

- **`spend_cutoff`** (the original requirement, as the user recalled it): by the cut-off price of the previous
  round, as each producer holds it today (the price of its last round with an accepted bid). A producer with
  no price history gets the equal share 1 / N; the producers with a history split the rest in proportion to
  their cut-off prices. In the first round every producer gets 1 / N. Today's code differs from this in two
  ways the mechanism removes: it splits among the producers that have asks in the cycle, after the asks, and
  it gives a producer without history only the rounding remainder once any other producer has a price.
- **`spend_receipts`**: r_i is an exponential moving average of the tokens producer i received for accepted
  bids (`funds`), r_i ← 0.5 · r_i + 0.5 · funds_i after each cycle, starting at 0. share_i = 0.10 / N + 0.90 ·
  r_i / Σ r (the equal split alone while Σ r = 0). Receipts can be zero in a round, unlike a held cut-off
  price, hence the average and the floor. The two constants are set here once, before any data, and are not
  tuned.

## D2. Sample, arms, references

- EXP-0139's locked selection at TTL 2, by hash, as EXP-0143 played it: 12 producers, 48 worlds × 2 episodes ×
  replicates 0 / 1, horizon 100 (deciding); 42 producers, 24 worlds × 2 episodes × replicate 0, horizon 200
  (reported).
- Arms: `k5_rf5` (the bar, + MWWk; deciding) and `f40_v15` (reported, outside its training range). Each on
  its EXP-0139 job path by import, neither rebuilt.
- Both mechanisms are played with the same draw keys; `spend_cutoff` is the candidate the user chose to
  restore on 2026-11-30 and decides, `spend_receipts` is reported beside it. The references are EXP-0143's recorded rows under `cutoff` and `cutoff_spill`,
  by hash. A seeded sample of reference jobs (one per size, arm and reference rule: 8 jobs) is replayed and
  must equal its recorded row.

## D3. Recording

Every job plays as a recording system and writes the event tables of add-event-store, which then carry the
budgets, grants and receipts of every cycle. No eval-layer observer is attached. A twin without recording on
replicate 0 of the first 8 kept worlds per size must equal its recorded play. The dataset goes to the bucket
when it is configured, else to `/srv/research/event-data/` with its manifest committed. This read is the event
store's first run at full scale, so the twins are played first: on a twin difference or a recording failure
the driver cuts recording for the whole run, replays the affected jobs unrecorded and names it in the result;
checks 3 and 5 of D4 are then dropped and named as dropped. The reading does not wait for the store.

## D4. Validity

A miss makes the run `invalid` (exit 2, no reading):

1. The reference sample equals EXP-0143's rows (D2).
2. Demand and shock digests of every played row equal those of its two reference rows.
3. Every twin equals its recorded play.
4. Every row ran under its job's mechanism, read from the system at reset; a reference replay ran under its rule.
5. **Mechanism identities** per cycle, by a query over the dataset: budgets sum to the fund; a producer's
   grants never exceed its budget and equal it when it has an order to fund; each share equals its mechanism's
   formula recomputed from the recorded accepted bids and prices.
6. A failed job, an observation or action outside its space, a missing, doubled or foreign row, a dataset file
   that differs from the manifest.

## D5. Readings (the bar, 12 producers; `spend_cutoff` decides, `spend_receipts` is reported; diagnostic: these worlds were read before)

By EXP-0143's rules: per world the mean over episodes and replicates of the difference in delivered units, the
mean over worlds, floor 3 SE; guards by the paired 3 SE floor, deaths also by a rise of the death share above
0.01.

1. **Against today's rule** (mechanism − `cutoff`): `lever` (gains, relative ≥ 0.05, no guard worse than
   under `cutoff`) / `minor` / `none` / `harmful`.
2. **Against the spill rule** (mechanism − `cutoff_spill`): `above_patch` (gains) / `matches_patch` (level) /
   `below_patch` (loses), with the guards against `cutoff_spill` named when worse.

The difference between the two mechanisms (`spend_receipts` − `spend_cutoff`) is reported with its floor. The
learned stack gets the same tables, marked "outside its training range", and decides nothing.

## D6. Reported, never deciding

From the event store, per arm and size: budget shares by chain level in blocks of 10 cycles (whether and when
they settle), against EXP-0143's 86 / 9 / 5; tokens received and mean accepted price by level; asks trimmed by
the planner against the asks under `cutoff_spill`; budget left unspent for want of orders; producers at the
floor and for how long; at each supplier the accepted and displaced bids by kind (input, investment) and by
the buyer's level; restoration orders lost to a dearer bid. From the rows: run-down, starvation, deaths, held
stock, investment rejection, lost units by the routing tracer's reasons; by regime and ρ tercile; per world;
everything at 42 producers.

## D7. What each reading leads to

- **`spend_cutoff` reads `lever` and `matches_patch` or `above_patch`, no guard worse:** the director writes
  the adoption record for the user (the restored mechanism as the rule of new world sets) and revises
  add-fund-rule-confirmation to confirm it on the never-played fresh worlds; the proposal
  goes to the user: a decision record reversing "tokens do not cascade upstream", the budget in the producing
  agent's observations, the fund turn turned into an allocation of the budget over the agent's orders, the
  share signal, the stacks rebuilt, the gate's reference re-screened. The mechanical form then serves as the
  default allocation and as the rule-based stack's.
- **`spend_cutoff` reads `below_patch`:** the restored mechanism loses units the spill rule keeps; if
  `spend_receipts` does not, the share signal is the suspect. Spreading by cost loses units the spill rule keeps. The events say which orders lost
  their place; the user decides between betting on a learned allocation and adopting the spill rule.
- **`spend_cutoff` reads `harmful` or has a guard worse:** stop; the side effect is diagnosed from the events first.
- Adoption is the user's decision with a decision record; it needs the gate's reference re-screened under the
  rule and the learned stack rebuilt, whatever the reading.

## D8. What the result cannot say

A mechanical allocation says nothing of what a learned one reaches. The stacks were built under today's rule,
and the learned stack is outside its training range here. The two constants are untuned; a poor result may be
theirs. The worlds were read before.

## Rulings before the v35 freeze (director, 2026-11-30)

Asked by the superviser after tasks 1.1 and 1.2 (commit 343c7e71).

1. **The guard that stops (D7)** is a guard worse than under today's rule (`cutoff`), the one D5.1 uses for
   `lever`. A guard worse than under `cutoff_spill` is named in the reading (D5.2) and carried to the user in
   whichever branch applies; it does not stop. The spill rule is a reference for units, not a candidate.
2. **Order of D7's branches:** stop (`harmful`, or a guard worse than under `cutoff`) → `below_patch` (a
   `lever` below the patch included) → adoption (`lever` with `matches_patch` or `above_patch`) → `not_named`
   (`minor` or `none`, not below the patch: the director reads the tables and brings it to the user) → no
   branch when a reading is undefined.
3. **An order without a funding target** takes the mean target of the producer's other orders that have one;
   when none of its orders has a target, they share the budget equally. Weight 1 would leave it almost
   unfunded beside targets in tokens. The result reports how many such orders occurred (none is expected).
4. **`spend_cutoff` when every producer with a price history has price 0:** every producer gets 1 / N, as in
   the first round. The result reports how often it occurred (never is expected: a funded order carries at
   least one token).
5. **The learned stack's fund turn** reads `System.funding_budget(pid)` by today's formula, and its scores
   change nothing under a mechanism, which spreads the budget by cost. Accepted: it is what "observations
   unchanged" means here. The result says so beside "outside its training range".
6. **The bar asks within its budget, investments included.** D1.3 and the user's principle (no order without
   money) hold for every ask. Under a mechanism the planner layer re-applies the base planner's own rule and
   priority order (`domain/producer_planner.py`: restoration, replenishment, upgrade, inventory expansion,
   each only if what is left of the budget covers its cost) after it has set its input quantities: an upgrade
   or an inventory expansion that no longer fits is dropped. Only under a mechanism; with the mechanism unset
   the planner's path stays byte-identical. A test plays the bar under each mechanism and finds no
   producer-cycle whose asks at cost exceed its budget. D6 also reports, per arm, the share of producer-cycles
   whose asks at cost exceed the budget and by how much (expected 0 for the bar; for the learned stack it
   measures how often it orders without money).

## D9. The stop's diagnosis: is the planner's cap the cause? (director, 2026-11-30, after EXP-0144)

EXP-0144 read `stop` for the bar (`none` against today's rule, `below_patch`, deaths and run-down marginally
worse). The director's check of the raw rows equals the report. What the rows and tables show:

- The bar's losses under `spend_cutoff` look like today's rule, not like the spill: consumer units lost at TTL
  for want of inputs 1,389 per episode (today 1,446, spill 871); producer orders displaced 894 (901, 459).
- Money is not short in total: the grants are about three times the asks at cost (171,000 against 57,700 tokens
  per episode at 12 producers). Yet the bar's intermediate producers ask 19,820 at cost against 25,282 under the
  spill; their input asks are 14,555 against 18,917.
- The learned stack does not see its budget. Its asks at cost exceed its budget in 39% of its intermediate
  producer-cycles; those orders carry less than their cost and are still accepted. It delivers what the spill
  rule delivers (+13, floor 18), in every column of the loss table, with no guard worse.

**Hypothesis H1 (the director's own design is the suspect):** D1.3 and ruling 6 make the planner cap its asks
at budget ÷ the configured cost per unit. Under a mechanism that spends the budget whole, that cost is no
longer a price: the cap cuts the quantity ordered by producers whose budget is small in a cycle (restoration
included, hence the run-down), while the order would have been placed and accepted with fewer tokens.
**H2:** the split of the fund across producers (final 0.57, intermediate 0.18, raw 0.25, two thirds of the raw
level's budget unspent) starves the intermediate level whatever the planner does.

**The check (an ablation, one arm).** The bar under each mechanism with the planner as it is under today's
rule: its `funding_budget` is the whole fund and no investment is dropped for the budget (the per-job swap of
`eval/baselines.planner_funding_budget` and `fit_investments` by a new thin driver; nothing v35 pins is
edited). Everything else as EXP-0144: the same world-episodes, replicates, draw keys, recording, identities.
The bar only; 12 producers decide (192 episodes per mechanism), 42 reported (48 per mechanism).

- **References, by hash:** EXP-0144's rows for the capped bar under the same mechanism, EXP-0143's rows under
  `cutoff` and `cutoff_spill`. Two of EXP-0144's capped-bar jobs (one per size, `spend_cutoff`) are replayed
  first and must equal their rows.
- **Readings (the bar, 12 producers, `spend_cutoff` decides; EXP-0143's rules: paired per world, 3 SE floor):**
  1. cap effect = uncapped − capped: `gains` / `level` / `loses`;
  2. uncapped against today's rule: `lever` / `minor` / `none` / `harmful`, guards against `cutoff`;
  3. uncapped against the spill: `above_patch` / `matches_patch` / `below_patch`.
- **Verdict:** `cap_is_cause` when 1 gains, 3 is `matches_patch` or `above_patch`, and no guard is worse than
  under `cutoff`; `cap_partial` when 1 gains but 3 is `below_patch` or a guard is worse; `cap_not_cause` when 1
  is level or loses.
- **Leads to:** `cap_is_cause` → H1 holds, the stop is the planner rule's and not the mechanism's: the
  director brings the adoption record to the user with the rule "a budget prices a producer's orders; a
  configured cost never caps a quantity", and the budget and price signals of add-producer-market-observations
  go ahead. `cap_partial` → the remaining gap or guard is diagnosed from the events (the split across
  producers, producers at a small budget). `cap_not_cause` → H2 is the suspect; the events of both runs say
  where the intermediate level loses its inputs.
- **Reported:** the share of producer-cycles whose asks at cost exceed the budget, by level; asks and grants by
  level and kind beside EXP-0144's capped bar; lost units by reason; `spend_receipts`; 42 producers.
- Validity as D4 (reference replays equal, digests equal, twins on the first 4 kept worlds per size,
  identities by the query, no failed or missing row). Diagnostic: the worlds were read before.

## Outcome of D9 (director, 2026-11-30, after EXP-0145)

`cap_is_cause`. D1.3 (the planner gets its budget and trims its asks to what it can pay at cost) and ruling 6 (it
drops an investment that no longer fits) are **withdrawn**: they measured a producer's means at a configured cost
that is not a price under a mechanism, and they caused EXP-0144's stop. The code stays where v35 and v36 pin it and
is used by no further run. The mechanism itself is cleared: with the stacks ordering as they do today it reads
`lever` and `matches_patch` for the bar (EXP-0145) and for the learned stack (EXP-0144, reported), no guard worse.
The adoption proposal is ADR-0068 (proposed); the user decides.

## Risks

- **Pinned code.** If the mechanism or the planner's budget cannot be added without editing a pinned function,
  the implementer stops and asks the director.
- **Starvation at the floor.** A producer whose receipts stay at zero lives on the floor; D6 reports it.
- **Oscillating shares.** Receipts arrive in bursts; the average damps them, and D6 shows whether it suffices.
