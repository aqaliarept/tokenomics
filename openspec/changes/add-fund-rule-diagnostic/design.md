# Design: add-fund-rule-diagnostic

## Context

- The fund today (`domain/system.py`, ADR-0025): each cycle `investment_fund = cycle_emission // 2`, no
  carry-over. Stage 1 (`_stage1`) splits it across the producers that have orders to fund, in proportion to
  each producer's scalar cut-off price (producers without one split the rounding remainder). Stage 2 spends a
  producer's budget over its own orders, survival-first or by fund-turn score (ADR-0062), each order up to its
  funding target (`Order.funding_target`: the request's cost; `replenish_cost_per_unit × quantity` for an
  input order). Budget a producer does not spend is lost.
- EXP-0142 (`experiments/EXP-0142-m6-supply-ttl/RESULT.md`, fund accounting and the director addendum): the
  numbers in proposal.md. No unbounded funding target occurred (`orders_unbounded` 0).
- A world setting is carried as `Configuration.order_ttl` is: `None` = default, omitted from digests when
  unset; a job's override is applied in `eval/routing_audit.job_config`, which pre-registrations v29 and v32
  fingerprint.
- Reference rows: EXP-0139's `episode_rows.jsonl` holds `k5_rf5` and `f40_v15` at TTL 2 on the locked selection
  at 12 and 42 producers.

## D1. The setting and the three rules

`Configuration.fund_rule: str | None = None` (`fundRule` in a world file). Unset or `cutoff` is today's rule
and today's code path, byte-identical; unset is omitted from digests. Validation rejects any other value than
the three below. No gate world, registry or roster sets it; ADR-0064 records it as a diagnostic setting.

- **`cutoff`** (reference): today's stages 1 and 2.
- **`cutoff_spill`** (the deciding variant): stages 1 and 2 as today, then a stage 3. Every token of the fund
  not granted in stage 2 (unspent budgets and the unallocated remainder) forms one pool. The orders still
  below their funding target are filled from the pool, each up to its target, in one order over all producers:
  stage 2's priority class first (survival first), then creation order. An order partly funded in stage 2 is
  topped up. An order without a funding target takes no part in stage 3. Fund-turn scores order stage 2 as
  today and do not reorder stage 3. Total grants never exceed the fund.
- **`all_asks`** (ceiling): every order that requires funding and has a funding target is granted the target,
  whatever the fund holds; an order without a target gets today's grant. Tokens beyond the emission are
  created, so it is never a candidate rule: it bounds what any split of any fund size could give these stacks.

What agents observe is unchanged.

**How the rule is switched on (director's ruling, 2026-11-30).** v32 fingerprints `System.start_ordering` and
the fund's stages, so no branch is added there. When a rule is set, `System.__init__` binds
`_start_ordering_by_rule` in place of `start_ordering` on the instance: a copy of the same steps whose fund
call is `distribute_by_fund_rule`, which itself calls today's `distribute_investment_fund` unchanged for stages
1 and 2. Unset runs the pinned method. The copy is kept in step by three guards: a test that plays the copy
under `cutoff` and equals today's rows on both production paths; a test that pins the source hash of
`start_ordering`, so an edit there fails until the copy is ported; and D3.6 at full horizon. A deep-copied
system with a rule set must run its own copy (a bound method, not a closure; tested).

**What each stack sees of its budget** (`notes/1.1.md`). Neither stack sees its stage-1 budget when it asks,
and neither trims its asks to it: the bar caps its asks at the whole fund, which never binds on these worlds;
the learned producer sees the fund's level and its own cut-off price; only the v15 fund head sees the budget,
after the asks are placed, and it only orders stage 2. So a rule's first-order effect is the same asks with
more of them funded, and with more tokens on them.

## D2. Sample, arms, job path

- EXP-0139's locked selection, by hash (as v32 pins it), at TTL 2. **Deciding:** 12 producers, 48 worlds × 2
  episodes × replicates 0 / 1, horizon 100. **Reported only:** 42 producers, 24 worlds × 2 episodes ×
  replicate 0, horizon 200.
- Arms: `k5_rf5` (the bar, + MWWk) and `f40_v15` (the deployed learned stack; the deciding arm). Neither is
  rebuilt.
- Every job is played under the three rules with the same draw keys.
- Job path: `m6_ttl_read.play_ttl_job` by import. The rule reaches the world configuration through the new
  driver, without editing `routing_audit.job_config` or any function v27–v32 fingerprint: for the duration of
  one job the driver's `_ruled` swaps the module attribute `routing_audit.job_config` for a wrapper that
  returns the configuration with the rule set, and restores it in a `finally` (director's ruling, 2026-11-30:
  kept; a worker plays one job at a time; under `cutoff` nothing is swapped). Because the swap is
  process-wide, the effect is checked, not trusted: D3.7.
- Observers as EXP-0142, by import: the supply observer, the chain timing recorder, the fund recorder. Stage 3
  grants are accounted in a new module that extends the fund recorder; `eval/fund_trace.py` is not edited.

## D3. Validity

A miss of any of these makes the run `invalid` (exit 2, no reading):

1. **Default rule against the record.** Every `cutoff` row equals its EXP-0139 TTL-2 row on every field but the
   timing fields and the observers' own fields. This proves both that the domain change leaves the default
   path unchanged and that the observers are neutral.
2. **Twins under the new rules.** For `cutoff_spill` and `all_asks` no recorded row exists: the same job is
   played without observers on replicate 0 at 12 producers and on the first 8 kept worlds at 42; any
   difference outside the observers' fields is invalid.
3. **Same world-episodes.** Demand and shock digests equal across rules, arms and replicates of a
   world-episode.
4. **Fund identities per cycle**, from `System.last_fund_grants`. `cutoff`: a producer's grants ≤ its budget.
   `cutoff_spill`: a producer's stage 2 grants ≤ its budget; total grants ≤ the fund; no order above its
   target; a stage 3 grant only to an order stage 2 left below its target. `all_asks`: every order with a
   target is at its target.
5. A failed job, an observation or action outside its space, a missing, doubled or foreign row.
7. **The rule in force.** Every row records the rule the system actually ran under, read from the system at
   reset. It must equal the job's rule, and be unset on a `cutoff` job; a difference means a swap leaked into
   another job.
6. **The copy at full horizon.** In the timing step every timing job is also played under `cutoff` with the
   copy bound in place of `start_ordering`; each such row must equal its EXP-0139 row. The `cutoff` rows of
   the run go through the pinned method, so without this check nothing at full horizon would test the code
   every new-rule row runs through.

The deciding readings use delivered units from the episode rows only. An observer whose own consistency checks
fail on a cell drops that cell's mechanism tables and leaves validity and the readings untouched. EXP-0142's
fund recorder flags every new-rule cell (grants above the stage-1 budget, by design); its tables are dropped
there and the extension module's tables, built from `last_fund_grants`, are reported instead.

## D4. Readings (12 producers, per arm; `f40_v15` decides, the bar is read by the same rules)

1. **Prize of a rule R** against `cutoff`: per world the mean over its episodes and replicates of (units under
   R − units under `cutoff`); the mean over worlds, floor 3 SE over worlds → `gains` / `level` / `loses`
   (`undefined` with fewer than 2 worlds). The relative prize is that mean over the mean units under `cutoff`.
2. **Guards** against the same stack under `cutoff` (director's ruling, 2026-11-30, before any full-horizon
   row; the horizon-12 dry run had been seen). Run-down share and starvation share: worse when the paired
   per-world difference (R − `cutoff`) is above its 3 SE floor over worlds, the floor D4.1 uses. Deaths: worse
   when that paired difference is above its 3 SE floor, or when the death share rises by more than 0.01 (two
   deaths in 192 episodes), whichever fires. EXP-0139's rule (worse when strictly above) is reported beside
   it and never decides: it compared a candidate with the bar, and applied to one stack against itself at 192
   episodes it turns on a single episode.
3. **The reading of `cutoff_spill`:** `lever` (gains, relative prize ≥ 0.05, no guard worse), `minor` (gains
   otherwise; the failing condition named), `none` (level), `harmful` (loses).
4. **What binds**, from `all_asks`: `funding_not_the_limit` (`all_asks` level or below `cutoff`); else
   `split_binds` (`all_asks` − `cutoff_spill` level: the spill reaches the ceiling), `size_binds`
   (`all_asks` − `cutoff_spill` gains: asks exceed what the fund holds) or `overfunding_hurts` (`all_asks` −
   `cutoff_spill` loses: tokens beyond the fund lower deliveries). `undefined` with fewer than 2 worlds. The
   four labels cover every case.

All readings are marked diagnostic: the worlds were read by EXP-0139 to EXP-0142.

## D5. Reported, never deciding

Per rule, arm and size: the share of the fund spent, budgets and grants by role (final / intermediate / raw),
asks unmet, stage 3 grants and the share of cycles where the pool did not cover every unmet ask, tokens
granted beyond the fund under `all_asks`; raw-input orders never funded; the intermediate supplier's
acceptance; the nine cause classes and (b2) sub-causes; chain timing; the share of consumer orders completed
in their placement cycle; held stock, investment rejection, cut-off prices by role; the price of input bids at
the supplier's auction and the orders they displace, by kind (a topped-up order carries more tokens, so part of
a rule's prize may come from outbidding, not only from more funded orders); the edge `f40_v15` −
`k5_rf5` under each rule by EXP-0139's rule; per-world tables; by regime and ρ tercile; everything at 42
producers.

## D6. What each reading leads to

Total, by precedence, per arm (`f40_v15` decides; the bar is reported beside it):

1. **`harmful`:** the rule stays; the side effect is diagnosed first.
2. **`lever`:** the director brings the fund-rule options to the user (a fixed spill rule, an adaptive split,
   a fund agent) with an ADR, and names what binds beside it. Adoption then needs rebuilt stacks, a read on
   fresh worlds and the user's decision on the gate's baseline.
3. **`minor` or `none`, by what binds:**
   - `size_binds`: the asks exceed the fund. The director brings the emission's split and the cost of an input
     unit to the user.
   - `split_binds`, `funding_not_the_limit` or `overfunding_hurts`: funding is not what limits these stacks.
     The located limit left is what producers ask for (EXP-0142: the assembler's blocked inputs within budget
     and not ordered); the director brings input buying with demand visible upstream to the user.
4. **`undefined`** (fewer than 2 worlds): no branch.

`overfunding_hurts` is also reported on its own under any reading, with the outbid and investment tables: it
says a larger fund would cost deliveries. The bar and the learned stack disagreeing is reported as such; D7 is
the first suspect.

## D7. What the result cannot say

Both stacks were built under today's rule. Neither trims its asks to its budget (D1), so the prize measured is
"the same asks, more of them funded"; asks change only through the state that funding changes (stock, inbound,
blocked reservations, cut-off prices). The learned heads were still trained on episodes where a third of the
raw orders went unfunded, so what adapted stacks would do may be more or less than the prize measured. A `none` does not show that funding is irrelevant to a rebuilt
stack. `all_asks` is no rule. The worlds were read before.

## Risks

- **Slower episodes** under the new rules (more funded orders, more bids): the timing step measures it before
  the run is sized.
- **The override path** may need a pinned function (D2): then the director decides between a wrapper and
  re-freezing nothing.
- **Observer consistency** under stage 3 grants: handled by D3's last paragraph.
