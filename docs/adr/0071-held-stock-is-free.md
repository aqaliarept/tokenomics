# ADR-0071: Held stock is free: the gate reports it and does not guard it

Status: **accepted by the user on 2026-12-01** (asked with the tool: "Запас свободен"). Recorded by the director;
carried out in `add-gate-v3` (design.md R10) and `rebuild-learned-stack` (design.md, rulings 15 to 17).

## Context
- EXP-0151's membership probe: on 6 of the 7 wide 42-producer gate worlds the best roster member has the `random`
  producer. The director's ablation (`/srv/research/tokenomics/experiments/EXP-0151-gate-v3-screen/director/ablation.md`, DIAGNOSTICS 47)
  names the cause: the hand-written planners hold their input stock at the inventory limit and almost never expand
  it. `k5_rf5` with the inventory-expansion toggle forced on delivers 24% more units on a wide world (40 cycles)
  and 40 to 45% more on two loaded 12-producer worlds (100 cycles), with 3 to 4 times the held stock.
- No roster member expands its limit as a rule, so the drafted hindsight baseline of gate v3 was far too low on the
  deciding worlds.
- The domain language calls inventory a liability, discouraged by a training reward in the env layer. The gate
  reports held stock (`holding_units_per_cycle`) and has no clause on it. Expanding the limit costs one investment
  product and has no upkeep.

## Decision
1. **The rules stay.** Delivered units decide; the guards are deaths, run-down, starvation and orders delivered in
   full (ADR-0069, amendment). **Held stock is reported beside every reading and is not a guard.** No world rule
   changes: inventory expansion keeps its present cost.
2. **The roster holds a hand-written member that expands its inventory limit** (a baseline only, never a product):
   `k5_rf5x`, the planner `k5_rf5` with the expansion toggle on in every cycle. The hard worlds are selected again
   with it.
3. **The agents are expected to learn the expansion themselves.** The rebuilt stack's teachers and reference
   members use `k5_rf5x`; its training reward carries no holding penalty.

## Considered options (offered to the user)
- **Held stock as a guard in the gate** (a candidate may not hold clearly more than the member that sets the
  hindsight baseline): a new clause, its margin and another pilot.
- **A world rule that prices stock** (a dearer expansion, or capacity spent on holding): a new rule with its ADR and
  every hard-world measurement repeated.

## Consequences
- Roster v3's draft grows from 110 to 121 members; the pre-screen's selection is revised and locked again; the
  screen 7.1 follows that.
- On worlds where stock decides, a stack that hoards will read well. The reports show held stock so that this stays
  visible, and the question can be reopened from the numbers.
- The domain language's "inventory is a liability" now describes a training choice that the rebuilt stack does not
  make; the Inventory entry of `/srv/research/tokenomics/CLAUDE.md` says so.
