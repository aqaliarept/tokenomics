# ADR-0064: A diagnostic investment-fund rule (`fund_rule`)

Status: accepted (user choice 2026-11-30, "Сначала диагностика фонда"; change `add-fund-rule-diagnostic` task 1.1)

## Context
The investment fund (ADR-0025, ADR-0027) is half of each cycle's emission, with no carry-over. Stage 1 splits it
across the producers that have orders to fund, in proportion to each producer's cut-off price; stage 2 spends a
producer's budget over its own orders (survival first, or by fund-turn score, ADR-0062), each up to its funding
target. Budget a producer does not spend is lost.

EXP-0142 measured this rule under today's stacks: final producers receive 86% of the fund and spend about a fifth
of it, intermediate producers have about half of their asks ungranted, 30–51% of raw-input orders are never
funded, and in almost every cycle the unspent budgets would have covered every unmet ask. Nothing recorded says
what deliveries would do under another split. The user named the fund rule as a possible adaptive rule or third
agent type (2026-11-29) and chose to size the prize first (2026-11-30). That needs the rule to be switchable per
world, without touching today's path.

## Decision
- `Configuration.fund_rule: str | None = None` (`fundRule` in a world file), in
  `tokenomics/tokenomics/domain/config.py`. **It is a diagnostic setting.** Values:
  - `cutoff` (= unset): today's stages 1 and 2. An explicit `cutoff` is normalised to unset; unset is left out of
    `routing_audit.config_digest` and `spaces.config_fingerprint`, so every default digest and fingerprint is
    unchanged.
  - `cutoff_spill`: stages 1 and 2 as today, then a stage 3. The pool is the fund minus every stage-2 grant
    (unspent budgets and the stage-1 remainder). The asks still below their funding target are filled from it,
    each up to its target, in one order over all producers: stage 2's priority class (survival first), then
    creation order. A partly funded ask is topped up; an ask without a target takes no part; fund-turn scores
    order stage 2 only. Total grants never exceed the fund.
  - `all_asks`: every ask with a funding target is granted its target, whatever the fund holds; an ask without a
    target keeps today's grant. **It creates tokens beyond the emission, so it is a ceiling, never a candidate
    rule**: it bounds what any split of any fund size could give a stack.
  - Validation (and `System`) refuses any other value.
- In `tokenomics/tokenomics/domain/system.py`: `distribute_by_fund_rule` runs today's
  `distribute_investment_fund` unchanged, then stage 3 or the ceiling, and returns per-ask `FundGrant` records
  (stage-2 and extra grants; diagnostic, no agent reads them). `Order.top_up` adds tokens to an ask funded
  earlier in the same pass. A `System` with a rule set runs `_start_ordering_by_rule` in place of
  `start_ordering` (bound per instance at construction). It is a copy, not a branch: `start_ordering`,
  `distribute_investment_fund`, `_stage1` and the order's funding methods are hashed by pre-registration v32's
  `fund_trace` fingerprint, so none of them is edited; a test plays the copy under `cutoff` against today's path.
- **No gate world, registry, roster or packaged config sets it.** What agents observe is unchanged.

## Consequences
- With the setting unset (or `cutoff`) every path is today's code, byte for byte; the plain auction and the
  producer-turn path give identical episode rows (tests/test_fund_rule.py), and every pinned pre-registration
  (v27–v32) still hashes to its pin.
- A world with `cutoff_spill` or `all_asks` gets a new config digest and fingerprint (the setting is
  economy-determining), not new observation or action shapes.
- Readings from these rules on worlds read before are diagnostic (the change's spec): adopting any rule, an
  adaptive rule or a fund agent needs the user's decision, rebuilt stacks and a pre-registered read on fresh
  worlds. Not decided here.
