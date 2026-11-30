# Design: adopt-budget-first-fund

## Context

- ADR-0068 (accepted), ADR-0066 (the mechanism), EXP-0144, EXP-0145.
- `domain/budget_first.py`: `BudgetFirstSystem` and its recording and market-view compositions, built by
  `build_system` / `build_market_system` when a world's configuration sets `fundMechanism`.
- `eval/baselines.py`: `planner_funding_budget` gives a hand-written planner its producer's budget under a
  mechanism, and `fit_investments` drops an investment that no longer fits (ADR-0066 point 3). EXP-0145 turned
  both off by a per-job swap and read `cap_is_cause`.
- Pre-registrations v35 (EXP-0144) and v36 (EXP-0145) have data and fingerprint that code. Run commits:
  EXP-0144 `7a0874a6`, EXP-0145 `417ecd40`.
- `add-gate-v3` (open): roster v3 and registry v3 drafts and a two-wave screen exist as code; no v3 experiment
  has run. It was written for the M4 per-order orderer, under today's fund rule.

## D1. The rule in the code

1. **The cap is removed.** `planner_funding_budget` returns the whole fund whatever the mechanism, as before
   ADR-0066, and `fit_investments` is deleted with its call sites. A hand-written producer's asks under the
   mechanism are then exactly what EXP-0145 played (its rows must be reproduced by a horizon-12 comparison of the
   swapped and the edited path).
2. **Retired pre-registrations.** Removing the cap changes code v35 and v36 fingerprint. They are retired, not
   re-frozen: a record `train/registry/retired.json` names, per version, the experiment, its run commit and the
   decision record (ADR-0068). A retired driver refuses a real run and a recompute at HEAD with a message naming
   the run commit; the pin tests accept a retired version only with its record. Nothing else may be retired by
   this change: if an earlier version (v21 to v34) reports a difference, stop and ask the director.
3. **A world rule, not a diagnostic setting.** Texts that call `fund_mechanism` diagnostic are corrected
   (`CLAUDE.md` Domain Language "Investment Fund", ADR-0066's status line pointing to ADR-0068, the two driver
   entries). `spend_cutoff` is the adopted value. `spend_receipts` and `fund_rule` stay diagnostic settings.
   The configuration digest already carries the setting when it is set.
4. **Nothing is folded into `System` here.** The subclasses stay; folding is a later cleanup with its own
   retirements (ADR-0068 point 4).
5. **Unchanged:** worlds without the setting play today's rule byte for byte; the learned stack's fund turn stays
   inert under the mechanism until the rebuild.

## D2. The gate's reference under the rule (planned before it is built)

The director revises `add-gate-v3` and brings the plan to the user before any v3 experiment runs:
- its registry draft's worlds carry `fundMechanism: spend_cutoff`; the v2 set stays packaged under today's rule;
- its roster draft holds the strongest known policies under the rule, the hand-written stack of the M6 reads (`k5_rf5` producer with MWWk)
  included (the user's standing rule that the roster holds the strongest policy);
- its pilot and screen are re-sized from EXP-0144 / EXP-0145's episode times under the mechanism;
- which of its parts written for the M4 per-order candidate still apply to the M6 stack.
Freezing any v3 file stays a human gate.

## D3. Later groups (not planned here)

- **The rebuild.** The learned stack on feature version `v5` (the market view) with the fund turn deciding the
  split of the budget. ADR-0068 leaves the learning method to the user; the director brings the options when the
  market view is merged.
- **The independent read.** The rebuilt stack against the hand-written stack on `m6-fund-v1` (reserved, never played), by
  revising the parked `add-fund-rule-confirmation`.

## Risks

- **Adopted on worlds read seven times.** The user's decision; the v3 screen and the later independent read are
  the first fresh evidence under the rule.
- **Retiring pins** is new in this repository: the record and the refusal message are what keep EXP-0144 and
  EXP-0145 reproducible in practice.
- **A stale gate plan.** `add-gate-v3` predates M5 and M6; D2 may show that part of it should be dropped.
