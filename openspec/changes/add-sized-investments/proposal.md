# Proposal

> **Status: parked by the user, 2026-12-07** (rebuild-learned-stack ruling 41). Nothing of this change is built.
> The hindsight ceiling under today's rule (one unit of each investment kind per cycle) already serves 97.6 to
> 99.2% of the units ordered on seven T-hard worlds, the four with most producers at the sustainable max among
> them; lifting the size bound adds 0.26 to 1.37% (notes/1.2.md and the superviser's table of 2026-12-07). The
> accept turn's slot counts (design D12) are built under rebuild-learned-stack instead. The artifacts stay as
> written for the day the rule is wanted.

## Why

A producing agent's investments come in one fixed size: one restoration returns a constant number of capacity
units, one upgrade and one inventory expansion add a constant step, and only one order of each kind can be open.
Degradation is a share of max capacity, so a producer cannot hold a max above 100 × `restores` / rate. On the
hard training worlds 3.5 to 6.4 of 12 producers end an episode at or above 0.9 of that ceiling, up to 8 to 11 on
the most loaded worlds (EXP-0159 attempt 4), and the hindsight ceiling puts as much room in free investments as
in input buying. The user decided on 2026-12-07 that the size of an investment is the producing agent's choice
(rebuild-learned-stack ruling 40; audit `docs/research/implicit-limits-audit-2026-12-07.md`, A1 and A6).

The same audit found the accept turn's slot counts (64 bids per producer and cycle) reached at 12 producers once
the per-ask cap was removed; they are raised here, in the same build, because everything played after this change
runs under producer turns.

## What Changes

- **A world rule, opt-in:** under it a restoration, an upgrade and an inventory expansion may each be ordered for
  several units in one cycle. The order asks for that many units of the required product, its funding target is
  that many times the configured cost, and its effect is that many times the configured amount. One open order per
  kind stays. Unset, every existing path is byte-identical.
- **The action** of a producing agent carries a size per investment kind beside today's toggles. A record made
  without the rule means the same command (one unit). Any bound the encoding needs is watched by a counter and
  shown not to bind.
- **The reference grows with the rule:** a hand-written member that sizes its investments joins the reference R
  of the rebuilt stack and, later, the gate's roster.
- **The forecast planner (the teacher)** plays the sized hand-written gates first; investments as variables of
  its program are a second, reported arm, promoted only if it is ahead on T-hard.
- **The hindsight ceiling** `C_all` is restated under the rule.
- **The accept turn's slot counts** become a setting; new world sets raise them, and a bid past the slots is
  counted in every row.
- **A read on the training worlds T** says what the rule is worth for the hand-written stack before anything is
  frozen on it.

Not in this change: the learned stack's size heads (rebuild-learned-stack, stage 3), the gate's revision
(add-gate-v3: the working-capacity statistic, the `headroom` setting, the uncapped and sized members), and any
play of the validation worlds V or of a gate world.

## Capabilities

### New Capabilities

- `investment-sizing`: the rule that lets a producing agent choose the size of a restoration, an upgrade and an
  inventory expansion, what the size scales, what bounds it, and how results name it.
- `producer-turn-slots`: the accept turn's slot counts as a setting, and the report of any bid or claim that
  falls past them.

### Modified Capabilities

- `order-delivery`: under partial delivery a delivered part of a sized investment order applies its effect.

## Impact

- **Domain** (`tokenomics/tokenomics/domain/`): a new opt-in rule applied to a built system, as partial delivery
  and the budget-first mechanism are (ADR-0066, ADR-0069). `ProducingAgent.handle_cmd` is fingerprinted by
  pre-registration v32 and `System.__init__` / `start_ordering` by v32 / v33, so none of them is edited.
- **Env** (`env/decode.py`, `env/spaces.py`, `env/producer_turns.py`): the producing action's size components and
  the slot-count setting.
- **Hand-written policies** (`eval/baselines.py`): one new member; existing members byte-identical.
- **Teacher and ceiling** (`eval/rb_teacher.py`, `eval/plan_ceiling.py`).
- **Event record** (`domain/events.py`, `eval/events/schema.sql`): the command row carries the sizes.
- **Records:** an ADR for the rule, an ADR note for the slot counts, `GLOSSARY.md`, `docs/world-assumptions.md`,
  `docs/DIAGNOSTICS.md`, CLAUDE.md's Domain Language (*Investment*, *Restoration*, *Upgrade*).
- **Compute:** tranche SI of 20 vCPU-h on Hetzner dedicated workers (the T read, the ceiling on T-hard, the
  ledger workers).
- **Downstream:** rebuild-learned-stack replays EXP-0159's grid on T under the rule, then freezes its teacher read;
  add-gate-v3 takes the rule in its single revision.
