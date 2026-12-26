# Proposal: rebuild-learned-stack

Status: **the learning method is decided: option B, by the user on 2026-12-01** (asked with the tool; design.md D3
and "Decision"). A hand-written optimiser is used as a training teacher only and never plays in the deployed stack.
Tasks in tasks.md, tranche in sizing.md, ADR-0070.

## Why

The learned stack `f40_v15` was built for a world that no longer exists.

- **The rules changed.** New world sets use the budget-first fund (ADR-0068) and partial delivery by part
  (ADR-0069). The stack was imitated and trained under the old fund split and all-or-nothing orders.
- **The standard worlds are solved.** Under the new rules the strongest hand-written stack delivers 99.6 to 99.8% of
  the ordered units on the v2 gate worlds (EXP-0148). Nothing is left to learn there.
- **The hard worlds are not.** On the gate's new deciding worlds the best hand-written member delivers 57 to 88% of
  the ordered units (EXP-0149).
- **The cause of the loss is known** (EXP-0146 addendum 2, DIAGNOSTICS 45): final producers accept more than the
  chain supplies; intermediate products arrive late or not at all; about 60% of held stock is of products the next
  cycle does not need; the buyer cannot see what will be asked of it; a producer accepts on capacity alone and
  serves by price, so large cheap orders expire.
- **What the agents may now see and do is wider than what any stack uses.** The market view (ADR-0067: budget,
  prices, derived demand, own order outcomes) is read by no policy. Splitting an order pays under partial delivery,
  and the strongest hand-written stack by units splits (EXP-0148, EXP-0149), at a cost in orders delivered in full
  on the hardest worlds. The user's directions of 2026-11-30 / 12-01 ask for a learned policy for accepting and
  working orders, with a penalty for accepting an order and not making it.
- **The earlier learning signal is exhausted.** Under the old rules imitation reached the hand-written stack and
  critic-free RL of the investment gates added 9 to 13% (EXP-0137), mostly by relieving the run-down penalty; no
  gradient for more delivered units was found for the gates or for input buying (EXP-0138), the accept turn's
  effects were unstable (EXP-0133) and the orderer's gradient was flat (EXP-0134).

## What Changes

A learned stack with no hand-written code at run time, rebuilt for the new rules:

- **Producing agent:** investment gates, input buying, which bids to accept and which accepted orders to work
  first (accept turn). The split of its budget over its orders stays the domain's in this change (design.md
  ruling 10). It reads the market view (feature version
  `v5`).
- **Ordering agent:** where each order goes and whether it is split.
- **Measured** on the gate's v3 set (hard worlds decide: units against the hindsight baseline, the full-order guard,
  no regression on the standard worlds, the side-effect guards) and then once on the reserved fresh worlds.
- **The learning method** is option B (the user, 2026-12-01): imitation, the hindsight plan ceiling, the
  visible-demand planner as the teacher, then RL for the accept turn.

## Not in this change

A new hand-written policy as a product. World changes (closed economy, richer recipes, several capacity types,
finished-goods stock, a lifetime chosen per order): the user's later steps. Folding the opt-in systems into `System`.

## Impact

- New training code and feature use under `tokenomics/tokenomics/train/`; a new reward term in the env layer; ADRs
  for the method and the reward.
- A new tranche, RB = 150 vCPU-h (the director's decision, sizing.md), with a stop per stage.
- Depends on add-gate-v3 being frozen for the final measurement; the first stages do not wait for it.
