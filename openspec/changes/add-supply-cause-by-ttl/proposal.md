# Proposal: add-supply-cause-by-ttl

## Why

In all 72 worlds of EXP-0139 every consumer product is a three-step chain: raw, intermediate, final. With TTL 2
a final unit without stock needs its raw input made in the order's first cycle, which no producer that sees
the demand can decide. That explains why input timing carries half of the losses (EXP-0140).

It does not explain EXP-0139. At TTL 3 the same chain fits today's observations: the assembler buys the
intermediate from open demand in the order's first cycle; its maker sees the waiting reservation in the second
cycle and buys the raw input; the raw is made in the second cycle, the intermediate in the third, the final
unit in the fourth, the order's last. Yet without rebuilding, the learned stack gained about 2% of units at
TTL 3 and nothing more at TTL 4, and the bar 4 to 5%. The lost units moved from "expired" to "displaced" and
"no fit". So something other than the calendar stops the chain, and nothing recorded says which step.

Two candidates were named after EXP-0140: pass open demand up the recipe (a change of what producers observe),
or first find why the chain does not run when it has the time. The user chose the second on 2026-11-29: "лучше
диагностировать его прежде чем менять наблюдения агентов". An observation change is only worth its cost
(an ADR, every stack rebuilt) if the step it speeds up is the one that fails.

A cause classifier for lost consumer units already exists: the supply observer of EXP-0074
(`eval/supply_trace.py`), with classes for capacity, inputs not ordered, inputs ordered but not delivered and
why, contention, outbidding and outages. It was last read at TTL 2 for hand-written producers. It has never
been read at TTL 3 or 4 for today's stacks.

## What Changes

- **A cause read at TTL 2, 3 and 4, with TTL 10 as a reported limit case** (added at the user's request), on
  EXP-0139's worlds at 12 producers: the bar, and the learned producer with
  default turns (the part RL trained, which carries most of the learned stack's lead), each replayed with the
  supply observer. The deployed stack with learned turn heads is read too if the observer's own consistency
  checks hold on it.
- **A chain timing table:** for consumer orders and for input orders at each recipe level, how many cycles each
  step took (held by a producer, funded, accepted upstream, delivered), against the minimum the calendar
  allows.
- **Two pre-registered readings per stack:** the leading cause of lost units at TTL 3, and which causes fall or
  rise when the TTL grows.
- **Records:** an EXP directory, HISTORY, a DIAGNOSTICS entry.
- **A small domain change:** the cap on a world's order TTL rises from 4 to 10 so that TTL 10 can be played. The
  default stays 2.
- **Not in this change:** any change of what agents observe; any training or re-tuning; any change of the
  default TTL or of a gate file.

## Capabilities

### New Capabilities
- `supply-cause-read`: how the causes of lost consumer units are read across values of a world rule: the same
  world-episodes under each value, a read-only observer whose classes must add up to the traced losses, an arm
  read only where the observer is consistent, and causes kept as diagnostics that never feed a policy.

### Modified Capabilities
<!-- none -->

## Impact

- **New code:** `tokenomics/tokenomics/train/m6_supply_ttl.py` (the read, the timing table, readings,
  recompute), its tests, pre-registration `train/registry/m6_prereg_v32.json`; a small read-only timing
  recorder in `tokenomics/tokenomics/eval/` if the supply observer's registry does not already hold the
  events.
- **Reused:** `eval/supply_trace.py` (`SupplyObserver`, its classes and consistency checks),
  `train/m6_ttl_read.py` and `train/m6_indep_read.py` (EXP-0139's locked selection, the job paths of the arms,
  the env-builder seam), EXP-0139's rows as the neutrality reference.
- **Changed in `domain/`:** `MAX_ORDER_TTL` in `domain/config.py`, 4 → 10, with a short ADR. In `eval/`: the
  supply observer's history length becomes a parameter (default unchanged).
- **Unchanged:** the default TTL, `env/`, every checkpoint, every observation, every gate file, and the code
  that earlier pre-registrations pin. No world is drawn.
- **Budget:** a tranche of 30 vCPU-h on a Hetzner x86 worker (sizing.md; the estimate is about 17), inside the
  user's 100 vCPU-h per day authority.
