# ADR-0066: Budget-first fund mechanisms (`fund_mechanism`), a diagnostic setting

Status: accepted as a diagnostic setting (user decisions 2026-11-30: "Да, как предложено", "Ок, тогда давай
восстановим изначальный цикл", "Ввести и сразу измерить"; change `add-budget-first-fund-diagnostic` task 1.1).
**Adopted by ADR-0068 (2026-11-30):** `spend_cutoff` is the rule of new world sets; `spend_receipts` stays a
diagnostic value; the planner cap (add-budget-first-fund-diagnostic D1.3 and ruling 6) is removed (EXP-0145 found
it the cause of EXP-0144's stop; change `adopt-budget-first-fund`). Existing world sets, registries and gate worlds
keep today's split. **ADR-0076 (2026-12-08):** `spend_receipts` replaces `spend_cutoff` as the signal of new world
sets, its definition here unchanged.

## Context
The investment fund (ADR-0025, ADR-0027, ADR-0064) is split after the producers have ordered: stage 1 divides it
among the producers that asked this cycle, by cut-off price, and stage 2 fills each producer's asks up to their
funding targets, which are fixed costs from the world's configuration. A producer therefore orders before it knows
its budget, and the tokens on its orders cannot exceed a constant, so the fund's share never reaches the prices of
investment products and raw inputs upstream. The original design said consumer tokens "do not cascade upstream".

The user's principle (2026-11-30): **no order without money**, and a share a producer can move through what it is
paid. The user also recalled the original requirement: the fund is split by the previous round's cut-off price, and
in the very first round, with no history, equally. The director traced it: the first emulator (March 2025) split
the fund among the orders placed by cut-off price with an equal split without history, and an order received its
whole share; the redesign of 14 June 2026 added input purchases, the per-producer split and the fixed cost that caps
an order's tokens. The user chose to restore the original cycle as a world setting and measure it at once.

## Decision
- `Configuration.fund_mechanism: str | None = None` (`fundMechanism` in a world file), in
  `tokenomics/tokenomics/domain/config.py`. **A diagnostic setting**, separate from `fund_rule` (ADR-0064) because
  `Configuration.validate` and the fund rule's path are hashed by pre-registration v33; `validate_fund_mechanism`
  checks it (called by `load_config` and by the system). The two settings are exclusive. Unset is left out of
  `routing_audit.config_digest` and `spaces.config_fingerprint`, so every existing digest and fingerprint holds.
- Both values share:
  1. **Budgets at the start of the cycle.** After the emission, before any producing agent acts, every producer
     (all N, whether or not it will ask) gets budget_i = fund × share_i, integers by the largest-remainder rule
     (exact rational quotas; ties to the earlier producer), summing to the fund. `BudgetFirstSystem.producer_budget(pid)`.
  2. **The budget is spent whole.** At the fund step a producer's budget is spread over its asks in proportion to
     their funding targets, by the largest-remainder rule, **with no cap at the target**. An ask without a target
     weighs as the mean target of the producer's targeted asks. An ask whose share is 0 stays
     unfunded and expires, as today. A producer with no ask leaves its budget unspent. Fund-turn scores (ADR-0062)
     order nothing under a mechanism. When none of a producer's asks has a positive target (none set, or all 0)
     they share its budget equally (ruling 3).
  3. **The hand-written planner gets its budget.** `eval/baselines.planner_funding_budget` gives the planner the
     producer's budget instead of the whole fund when a mechanism is set, so it trims its asks to what it can pay
     at cost. After the input quantities are set, `eval/baselines.fit_investments` re-applies the base planner's
     own rule in its priority order (restoration, replenishment, upgrade, inventory expansion, each only if what is
     left covers its cost) and drops an upgrade or an inventory expansion that no longer fits (ruling 6): every
     ask, investments included, fits the budget. Without a mechanism the command is returned as is. What agents observe is unchanged (no observation, space or action changes).
- The shares:
  - `spend_cutoff` (the original requirement): by each producer's held cut-off price, the price of its last round
    with an accepted bid. A producer without price history keeps 1 / N; the producers with a price split the rest
    in proportion to their prices (equally if every price is 0). The first round is the equal split. Today's code
    differs in two ways the mechanism removes: it splits among the producers that asked, after the asks, and a
    producer without history gets only the rounding remainder once any other has a price.
  - `spend_receipts`: r_i ← 0.5 · r_i + 0.5 · funds_i after each played cycle, from 0 (`funds` = the tokens of the
    bids the producer accepted that cycle); share_i = 0.10 / N + 0.90 · r_i / Σ r, the equal split while Σ r = 0.
    The two constants are set once, before any data, and are not tuned.
- Code: `tokenomics/tokenomics/domain/budget_first.py`. `build_system` builds `BudgetFirstSystem` (or
  `RecordingBudgetFirstSystem` with the event record, ADR-0065) when the setting is set; `System` is not edited.
  The fund step funds the asks from the budgets, then runs the pinned `System.start_ordering` on an emptied fund
  (its stages split zero and fund nothing; the rest of its steps unchanged) and restores the fund. A recording
  system writes every producer's budget to `fund_budget` and each ask's whole-budget grant to `fund_grant`
  (`stage2` = granted, `extra` = 0).
- **No gate world, registry, roster, champion, parameter file or packaged config sets it.**

## Consequences
- With the setting unset every path is today's code; every pinned pre-registration (v21–v33) still hashes to its
  pin.
- Under a mechanism the tokens on producers' orders follow the budget, not the fixed cost: an input or investment
  order can carry more than its target, so its bids price higher upstream. This reverses "consumer tokens do not
  cascade upstream" for the worlds that set it.
- The learned stacks were trained under today's fund and the fund turn's scores do nothing here; a read on them is
  outside their training range. The rule-based stack (the bar) decides a read of this setting (spec
  `world-rule-read`).
- Readings on worlds read before are diagnostic. Adopting the mechanism as the rule of new world sets needs a
  decision record of its own, the gate's reference re-screened under it and the stacks rebuilt (design.md D7).
  That record must put the budget in the producing agent's observations (user, 2026-11-30): a new feature changes
  the input today's checkpoints were trained on, so it is not added here. `System.funding_budget(pid)` (the
  learned fund turn's input) keeps today's stage-1 formula under a mechanism, unchanged.
