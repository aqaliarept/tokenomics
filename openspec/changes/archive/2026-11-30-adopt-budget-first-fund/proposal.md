# Proposal: adopt-budget-first-fund

## Why

On 2026-11-30 the user accepted ADR-0068 with "Внедрять сразу": the budget-first fund (`spend_cutoff`, ADR-0066)
becomes the rule of new world sets at once, without a fresh-world confirmation first. EXP-0144 and EXP-0145
measured it on EXP-0139's worlds: with the stacks ordering as they do today it gains +25% (the hand-written stack) and +17% (the
learned stack) over today's rule at 12 producers, +35% and +21% at 42, equals the spill rule and worsens no guard.

Today the mechanism is a diagnostic setting, its planner rule (asks capped at the budget at configured cost) is
still in the code although EXP-0145 showed it to be the cause of EXP-0144's stop, and no world set, hindsight baseline or stack
exists under the rule.

## What Changes

- **The rule in the code (group 1).** The planner cap is removed, so every hand-written producer orders under the
  mechanism as it does today. The pre-registrations that pin the cap (v35, v36) are retired with a record of the
  commits at which their experiments stay reproducible. `fund_mechanism` stops being called a diagnostic setting:
  a world set may carry it.
- **The gate's reference under the rule (group 2, planned by the director first).** The open change `add-gate-v3`
  is revised so that its registry and roster drafts and its screen run under the rule; freezing a registry, a
  roster or side-effect parameters stays a human gate.
- **Later groups, named here and planned when their decisions exist:** the learned stack rebuilt on the market
  view (ADR-0067) with the fund turn as the split of the budget (the learning method is the user's decision); the
  independent read of the rebuilt stack on the reserved worlds `m6-fund-v1`.

## Not in this change

No registry, roster, champion or gate parameter file is frozen or replaced. Existing world sets, registries and
experiments keep today's rule. The open rule questions of ADR-0068 (the share signal, unspent budgets, adding
tokens to an open order, one price over all capacity types) are not decided here.

## Impact

- New capability spec `fund-mechanism`.
- `eval/baselines.py` (the cap removed), `train/registry/` (retired pins), `CLAUDE.md` (Investment Fund, the
  driver entries of EXP-0144 / EXP-0145), ADR-0066's status line.
- Group 1 needs no experiment; its full suite runs on a worker.
