# Proposal: add-fund-rule-diagnostic

## Why

EXP-0142 located two limits behind the lost consumer units, at every order TTL, for the bar and for both
learned stacks:

- **The fund is split by chain level, not by need.** Stage 1 of the investment fund (ADR-0025) splits it in
  proportion to each producer's cut-off price. Cut-off prices differ by level: 13–15.5 for final producers,
  about 1 for intermediate producers, 2.1–2.4 for raw producers. So final producers receive 86% of the fund
  and spend 19–24% of it; intermediate producers receive 9–10%, spend 75–87% of it, and 46–58% of what they ask
  goes ungranted. 24–30% of the fund is spent per cycle while 22–32% of the asks go unmet, and in almost every
  cycle the unspent budgets would have covered every unmet ask.
- **The raw step fails on funding, not on capacity.** 30–37% of the intermediate producers' raw-input orders
  are never funded at 12 producers, 46–51% at 42. A funded raw order is accepted in 97–99.9% of cases.

The second limit is the assembler's buying rule (about half of the cost of its blocked inputs was within its
budget and not ordered); it is not this change's subject.

Nothing recorded says what deliveries do under another split: EXP-0142 measured today's stacks under today's
rule. The user named the fund rule on 2026-11-29 ("это сейчас хардкоженное правило и возможно его нужно
сделать адаптивным или третьим типом агентов") and chose this diagnostic on 2026-11-30, before the event
store. Before an adaptive rule or a fund agent is designed, the size of the prize has to be known.

## What Changes

- **A diagnostic world setting `fund_rule`**, default unchanged (today's rule, byte-identical). Two other
  values: `cutoff_spill` (today's split, then the tokens nobody spent fill the asks still unmet) and `all_asks`
  (every ask is granted whatever the fund holds: a ceiling, never a candidate rule). No gate world, registry
  or roster sets it.
- **A read on EXP-0139's worlds at TTL 2:** the bar `k5_rf5` and the deployed learned stack `f40_v15`, neither
  rebuilt, under the three rules on the same world-episodes; 12 producers deciding, 42 reported.
- **Pre-registered readings per stack:** the prize of `cutoff_spill` in delivered units (`lever` / `minor` /
  `none` / `harmful`, with the side-effect guards), and whether the split or the fund's size is what binds
  (`all_asks` against `cutoff_spill`).
- **The mechanism, reported:** EXP-0142's observers (causes, chain timing, fund accounting) under each rule.
- **Records:** an EXP directory, HISTORY, a DIAGNOSTICS entry, an ADR for the setting.

Not in this change: adopting any rule, an adaptive rule, a fund agent, a change of what agents observe, of the
buying rule, of a roster, registry, champion or gate parameter, training or re-tuning. The worlds were read
before, so the result is a diagnostic: adopting a rule needs the user's decision, rebuilt stacks and a read on
fresh worlds.

## Impact

- Changed: `domain/config.py` (`fund_rule`, default unset), `domain/system.py` (stage 3 and the ceiling rule
  behind the setting); ADR-0064; the Investment Fund glossary line.
- New: `train/m6_fund_rule.py`, a fund recorder extension under `eval/`, `train/registry/m6_prereg_v33.json`,
  a DIAGNOSTICS entry.
- Compute: tranche 25 vCPU-h on a Hetzner x86 `ccx33` (director's authority; estimate ≈ 12).
- add-event-store moves behind this change.
