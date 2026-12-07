# Design

## Context

See proposal.md for the motivation. What shapes the approach:

- **Today's code** (read 2026-12-07 at `1ff73c0a`). `ProducingAgentCommand` has three booleans
  (`domain/producing_agent.py:186-191`). `ProducingAgent.handle_cmd` turns each into one `InvestmentRequest` with
  the configured `cost` as its funding target (`:383-408`). `Order.new_investment_order` builds an order of
  quantity 1 (`domain/order.py:156-159`). Completion applies `restores` / `increases` once
  (`producing_agent.py:412-431`). The env's decode maps three toggles (`env/decode.py:131-132`).
- **Pinned code.** `ProducingAgent.handle_cmd` is fingerprinted by pre-registration v32
  (`train/m6_supply_ttl.py:1642`); `System.__init__` and `start_ordering` by v32 / v33; `build_system` by v35 /
  v36. Earlier rules reached a system without editing them: a subclass picked at build (`BudgetFirstSystem`,
  ADR-0066) or `apply(system, config)` right after the build (`domain/partial_delivery.py`, ADR-0069).
- **The other rules of new world sets:** `spend_cutoff` (a producer's budget is spread over its asks by funding
  target), `by_part`, TTL 2, producer turns, the market view, `replenish_bound = headroom` (ADR-0074). The rule
  must compose with all of them and with the event record.
- **The user's rulings that bind the design:** tokens are for distribution only; a configured cost never caps a
  quantity (ADR-0068); an input ask is bounded by the economy only (ruling 37); hand-written stacks are
  references and teachers, never the goal.

## Goals / Non-Goals

**Goals:**
- A sized investment as a rule of the world that any policy can use, with no constant that caps it silently.
- Every existing result reproducible: off is byte-identical, and a record made without sizes means the same
  command.
- A reference that uses the rule, so that a teacher or a student is never judged against a stack the rule holds
  back.
- A measured answer to "what is the rule worth for the hand-written stack" on T before anything is frozen on it.

**Non-Goals:**
- The learned producer's size heads and their training (rebuild-learned-stack, stage 3).
- The gate's revision and any play of V, of the panel or of a gate world.
- Investment lead times, a second recipe per investment, investments bought across chain levels (the user's later
  roadmap).
- Changing how a producer's budget is split between its asks (the parked price-signal question): sizes change the
  targets, the split rule stays.

## Decisions

### D1. The setting

`Configuration.investment_size` (`investmentSize` in a world file), value `chosen`. Unset = one unit per order.
Checked by its own validator (not the v33-pinned `validate`); unset it is left out of `config_digest`, the
checkpoint economy fingerprint and the stored world JSON, as `partial_delivery` and `replenish_bound` are.
*Alternative rejected:* a per-producer flag. The rule is the world's, and a mixed world has no reader.

### D2. The command

`ProducingAgentCommand` gains three optional sizes (`restoration_units`, `upgrade_units`,
`inventory_expansion_units`, default `None`). `None` with the boolean on means one unit, so every existing
command, record and replay means what it meant. A size above one without the rule is refused with a message
naming the rule; a size of zero with the boolean on is refused (one way to say "none").
*Alternative rejected:* replacing the booleans by sizes: it changes the event record's command row and every
recorded command.

### D3. What a size scales

For n units: the order's quantity is n (n units of the required product, so n times its capacity at the
supplier); `InvestmentRequest.cost` is n × the configured cost (its funding target, and its weight in the
budget-first spread); on completion the effect is n × `restores` (capacity capped at max, as today) or n ×
`increases`. A size that restores past max is allowed and wastes the excess: the domain does not second-guess a
decision. *Alternative rejected:* the domain trims a restoration to what is needed: it hides a bad decision from
its own cost.

### D4. One open order per kind stays

The size removes the reason for several orders. An open order keeps its kind locked until it resolves, as today
(audit B1). Under `by_part` see D5.

### D5. With partial delivery

Under `by_part` each completed sub-order of a sized investment order applies its share of the effect in the cycle
it completes, and the order resolves `completed` / `partial` / `rejected` as an input order does; the kind is
free again when the order resolves. Without `by_part` the order is all or nothing. A part's units are whole
investment units, so an effect is never fractional.

### D6. How the rule reaches a system

Without editing pinned functions, by the pattern of ADR-0069: `domain/sized_investments.py` with
`apply(system, config)` called right after the build by the env's reset, the event replay and
`build_market_system`; a system whose configuration sets the rule refuses its ordering step without it, the
message naming `apply`. The implementer's first note (task 1.1) names the exact seams (the command handler, the
order's quantity, the completion) and a drift guard for any function it has to copy: a test pins the copied
function's source hash and plays the copy against the original with every size at one.
*Alternative rejected:* a subclass picked in `build_system`: `build_system` is pinned by v35 / v36.

### D7. The action's encoding

Three size components are added to the producing action beside the toggles; a toggle on with its size component
at rest decodes to one unit, so EXP-0158's records and fits mean the same command. The scale is relative to the
producer's own state, not a configured constant:
- restoration: the fraction of the units that would restore capacity to max (n = ceil(f × need)), which is
  bounded by itself;
- upgrade and inventory expansion: a multiple of the producer's present max capacity or inventory limit, so the
  largest expressible order grows with the producer.

The implementer proposes the exact form in a few lines before coding (task 1.2), with the largest expressible size
set against the investments in the hindsight ceiling's solutions on T-hard. Any bound left in the form gets an
edge counter in every row (as `replenish_bound`'s K has), reported by every read.
*Alternative rejected:* sizes in absolute units with a fixed maximum: that is `max_replenish` again.

### D8. The reference member

`k5_rf5x_sized` (name to the glossary in the commit that first uses it): `k5_rf5x_nocap` with three sizing rules
and nothing else changed.
- Restoration, when its gate fires: the units that restore to max.
- Upgrade, when its gate fires: the units that close the gap between demand pressure and max capacity; the
  `over_sustainable_max` refusal of rf5 goes, because restoration now scales with the producer.
- Inventory expansion, when its gate fires: the units that cover the blocked shortfall above the headroom.

It is a wrapper in `eval/baselines.py`; `k5_rf5x` and `k5_rf5x_nocap` stay byte-identical. It is a reference, not
a tuned policy: its rules are stated here and not searched. If the T read (D11) shows it losing to the unsized
member, the cause is diagnosed before any rule is touched.

### D9. The teacher

Stage A: the forecast planner plays `k5_rf5x_sized`'s investment rules, as it plays `k5_rf5x`'s gates today
(rebuild ruling 23), and its program takes the sized orders as fixed work at the earliest feasible cycle (ruling
30). Stage B, a separate task: investments as variables of the program, as a reported arm, promoted only if it is
ahead of stage A on T-hard by the grid's own rule. A horizon of 5 to 8 cycles undervalues an upgrade, so stage B
needs a value for capacity at the horizon's end; that design is its own note to the director before any code.

### D10. The ceiling

`C_all` today frees investments around the reference's play. Under the rule it is restated: sizes are free
within the suppliers' capacity and the required product's supply, one open order per kind, the effect per unit as
configured, degradation as today. The note of task 1.3 states the program's changes and the nesting it keeps
(C_buy ≤ C_all); the bounds are solved for the sized member on T-hard only.

### D11. The read on T

One run on a dedicated worker, T's 83 world-episodes, under the rules of new world sets plus the sizing rule:
- arms: `k5_rf5x_nocap` and `k5_rf5x_sized`, each with `makeable_split` and MWWk; the unsized arms also without
  the rule, to prove their rows equal EXP-0159 attempt 4's (neutrality);
- reading, per regime on T-hard and reported on all of T: the sized reference against the unsized one, units per
  world, 3 SE over worlds → `gains` / `level` / `loses`; deaths not worse;
- reported: working capacity at the end and its ratio, producers at the old sustainable max, units ordered and
  applied per investment kind, the largest size and the count at the encoding's bound, the largest bid list and
  the count past the slots, held stock, full-order share.

The rule's adoption is the user's decision already; the read does not gate it. A `loses` reading is diagnosed
(the member's rules or the rule itself) and goes to the user with its cause.

### D12. The accept turn's slot counts

A setting of the world set (`accept_slots`: bids, reservations, pending claims), unset = 64 / 48 / 48 and out of
every digest. Set, the counts live on the env's spec and are read by the accept turn's decode, encode, spaces and
counter; the accept action is 2 × bids + reservations + pending wide, and a decision made under smaller slots
means the same whenever its lists fit. The learned turn heads are set-based (one row per bid or claim, no slot
count in the network), so checkpoints load and play unchanged; `m6_fork_audit` (pinned) stays on today's
constants. **The counts (director, 2026-12-07):** per kind, twice the largest list seen over a timing play of the
reference and the teacher at 12 and at 42 producers under `headroom` (task 1.2), rounded up to a power of two,
never below 128 / 96 / 96, pinned in the ADR note. The count past the slots and the largest list are
in every row. The default accept policy stays exact for every list that fits.

### D13. Records

The event record's command row gains the three sizes (additive columns, a schema version note). An ADR for the
rule, an ADR note for the slots, `GLOSSARY.md` (the setting's value, the member's name), CLAUDE.md's Domain
Language (*Investment*, *Restoration*, *Upgrade*), `docs/world-assumptions.md` (A1, A6 and their removal),
`docs/DIAGNOSTICS.md` (the sustainable-max ceiling as a diagnosed cause).

## Risks / Trade-offs

- **A copied pinned function drifts from its original** → the drift guard of D6 (source hash pinned, copy played
  against the original at size one), as ADR-0064's copy of `start_ordering` has.
- **Large investment orders crowd out input orders at raw suppliers** (every investment needs a raw product; a
  sized order takes n times the capacity) → the T read reports units by order kind at raw suppliers and the
  consumer rejection rate beside the units; a loss is diagnosed, not tuned away.
- **Under `spend_cutoff` a large investment ask takes a larger share of the producer's budget** (the split
  follows targets) → intended: the size is how a producer weighs investments against inputs; the read reports
  input units funded with and without the rule.
- **The sized member upgrades without the rf5 guard and runs capacity it cannot feed** → the read reports deaths,
  working capacity and the full-order share; the guard's removal is one of the member's three stated rules and is
  the first thing checked if it loses.
- **Another silent cap in the size encoding** → D7's relative scale and the edge counter; the ceiling's solutions
  on T-hard are the check.
- **The teacher's stage B is a research item** → kept out of the path: stage A is enough for the teacher read.

## Migration Plan

1. Build behind the settings; every existing test and pin unchanged; the full suite once (a domain rule).
2. The T read. The director reads the rows and reports to the user.
3. rebuild-learned-stack takes the settings into T, V and its drivers by its own ruling, replays EXP-0159's grid,
   then freezes its teacher read.
4. add-gate-v3 takes the rule in its single revision.

Rollback: the settings stay unset; nothing else changes.

## Open Questions

- The exact form of the size components comes from task 1.2's note and needs the director's approval before
  code; the slot counts follow D12's rule from that note's timing play. Neither changes the specs or the task
  list.
- Whether stage B of the teacher is worth building is decided after the T read and the grid's replay.
