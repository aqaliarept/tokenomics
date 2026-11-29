# Proposal: add-ttl-price-read

## Why

M6's result is confirmed on fresh worlds (EXP-0137), and the search for a learning signal toward more deliveries
at 12 producers has come back empty (EXP-0133 to EXP-0138): what RL follows from F40 is run-down relief. The
learned stack still delivers only 52% of ordered consumer units at 12 producers and 64% at 42 on loaded worlds.
A descriptive count over EXP-0137's rows puts 82–93% of the undelivered units on orders that expire at the
2-cycle TTL, about half of them with inputs short.

The TTL is a rule of the world, not a decision of any agent. EXP-0075 measured what it costs the hand-written
stack of that time (`entity_planner` with MWWk or round-robin): +14–15% consumer units at TTL 3 and +21–24% at
TTL 4. Nothing has measured it for today's stacks. Since then the hand-written producer gained buy-ahead
(k5_rf5), which recovered part of the same loss, and the learned stack replaced it. So the size of the lever
today is unknown, and so is whether the learned stack keeps its edge when the rule changes: it has only ever
seen orders with a 2-cycle life.

The user chose this read (2026-11-28) as evidence for their own decision about the TTL. It changes no rule.

## What Changes

- **A paired read on fresh worlds:** the learned stack (F40 + v15) and the bar (k5_rf5 + MWWk) play the same
  world-episodes at TTL 2, 3 and 4, at 12 and 42 producers. Worlds are selected at TTL 2 by the bar alone, on
  separate screening episodes, as in EXP-0137.
- **Two pre-registered readings per size:**
  - the **price of the TTL**: what each stack gains in consumer units at TTL 3 and 4 over TTL 2;
  - the **edge under the new rule**: whether the learned stack stays not worse than the bar at TTL 3 and 4.
- **Reported:** fill rates, the causes of lost units per TTL, deaths, run-down and starvation.
- **Records:** an EXP directory, HISTORY, and a paragraph for the user's world-design decision.
- **Not in this change:** any change of the default TTL, of a registry, roster, champion or gate file; any
  training or re-tuning at another TTL.

## Capabilities

### New Capabilities
- `world-rule-read`: how the cost of a world rule is measured without changing it: worlds selected under the
  default rule, the same world-episodes played under each value, both stacks under each value, and the limits
  of stacks that were built under the default.

### Modified Capabilities
<!-- none -->

## Impact

- **New code:** `tokenomics/tokenomics/train/m6_ttl_read.py` (the read, its readings, recompute), its tests,
  pre-registration `train/registry/m6_prereg_v29.json`.
- **Reused:** `train/m6_indep_read.py` (fresh draws, the bar screen, the selection lock, the arms, the rule and
  guards), the world setting `order_ttl` (task 7.12 of add-m4-orderer-redesign; the reservation lifetime
  follows it since task 7.16), the routing tracer's loss classes.
- **Unchanged:** `domain/`, `env/`, every checkpoint, the default TTL, every gate file. EXP-0137's worlds stay
  reserved and are not played.
- **Budget:** a tranche of 25 vCPU-h (sizing.md; the estimate is about 13.5), inside the user's 100 vCPU-h per day authority.
