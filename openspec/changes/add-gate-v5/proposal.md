# Proposal: gate v5 (the gate of the second champion iteration)

## Why

The headroom map of the champion (EXP-0197, add-champion-iteration-2 D2) found two kinds of worlds that gate set
v4.1 does not hold:
- hard worlds where `s7` is far ahead of every hand-written member and still fills only 0.88 of the orders placed
  after the warm-up: the room a second iteration can earn;
- worlds of moderate load, low capacity and thin choice where a hand-written member fills everything and `s7` fills
  0.59 to 0.95, and one very light world where `s7` dies: 14 of 352 worlds at 12 producers.

Set v4.1's guard worlds are one family at neutral capacity, and its guard clause reads a cell's mean: a sample in
which one world in twenty is at 0.6 of the hindsight baseline still averages above 0.98.

The user decided on 2026-12-26 (ask tool):
1. **"Обе группы":** the gate of the second iteration is built from both: hard worlds chosen for room above the
   champion, and a guard sample from the whole world space where the hand-written rules cope.
2. **"Среднее и каждый мир":** the guard reads the cell's mean (0.98, as now) **and** every guard world (none
   below 0.90 of the hindsight baseline), with no death.

## What Changes

- **Set v5** = set v4.1's worlds, plus `room` gate worlds chosen for room above the champion, plus `wide` guard
  worlds sampled from the whole world space.
- **The champion joins the baseline:** `s7` plays as a member of roster v5, so that the hindsight baseline a new
  stack must clear holds the champion as well as the hand-written members. The teacher stays out of the roster.
- **A new guard clause,** `worst_guard_world`: no guard world below 0.90 of the hindsight baseline.
- A pre-screen, a screen and a freeze for the new worlds; v4.1's rows are reused where the play is the same.

Not changed: the world rules of set v4, the measure after the warm-up, the margins (1.05 calm, 1.10 shocked), the
paired guards, the run-down reference among tied members, sets v1 to v4.1 and their verdicts.

## Impact

- Code: registry and roster v5 (a checkpoint member), the clause, the pre-screen's keep rules, the screen.
- Specs: `gate-harness`, `side-effect-guards`.
- Compute: tranche G3 = 150 vCPU-h (the pre-screen, the screen, the suite ledgers); sealed reads apart.
- `s7` does not pass set v5 by construction: it cannot clear a margin over itself, and it breaks the new clause.
