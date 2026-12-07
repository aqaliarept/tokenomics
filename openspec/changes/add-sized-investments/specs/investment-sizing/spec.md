# Spec Delta

## Purpose

The rule under which a producing agent chooses the size of a restoration, an upgrade and an inventory expansion:
what a size scales, what bounds it, and how results name the rule they were made under.

## ADDED Requirements

### Requirement: Under the sizing rule an investment's size is the producing agent's choice

Under the sizing rule a producing agent SHALL be able to order a restoration, an upgrade and an inventory
expansion for a whole number of units of one or more in a cycle. An order of n units SHALL ask for n units of the
product the investment requires, SHALL carry a funding target of n times the configured cost, and on completion
SHALL apply n times the configured amount: capacity restored (never above max capacity), max and current capacity
added, or inventory limit added.

#### Scenario: A restoration of several units
- **WHEN** a producer whose restoration restores 20 units orders a restoration of 3 units under the rule
- **THEN** the order asks for 3 units of the restoration's product, its funding target is 3 times the
  restoration's cost, and on completion the producer's capacity rises by 60 units, or to max capacity if that is
  less

#### Scenario: An upgrade and an expansion of several units
- **WHEN** a producer orders an upgrade of 2 units and an inventory expansion of 4 units under the rule
- **THEN** on completion its max and current capacity rise by 2 times the upgrade's increase and its inventory
  limit by 4 times the expansion's increase

#### Scenario: A command without a size
- **WHEN** a command under the rule switches an investment on and names no size
- **THEN** the order is for one unit, as without the rule

### Requirement: Without the rule nothing changes

A world that does not set the sizing rule SHALL play exactly as before: every investment order is for one unit,
and every episode row, configuration digest, checkpoint fingerprint and stored world is byte-identical to the
same play before this change. A command that names a size above one in such a world SHALL be refused.

#### Scenario: An existing world set
- **WHEN** a world of the packaged gate registries, of T or of V is played without the rule
- **THEN** its rows equal the rows recorded before this change

#### Scenario: A sized command without the rule
- **WHEN** a command names a size above one in a world that does not set the rule
- **THEN** the command is refused with a message naming the rule

### Requirement: One open order of each kind

Under the rule a producing agent SHALL still have at most one open restoration order, one open upgrade order and
one open inventory expansion order.

#### Scenario: A second order of an open kind
- **WHEN** a producer with an open restoration order asks for another restoration
- **THEN** the request is refused, as without the rule

### Requirement: A size is bounded by the economy, not by the encoding

Under the rule the size of an investment order SHALL be limited by the producer's budget and by what its
suppliers accept and deliver. No configured constant and no constant of the action's encoding SHALL cap it
silently: where the encoding needs a bound, every command decoded at that bound SHALL be counted per episode, and
a read whose rows show such a command SHALL name it.

#### Scenario: The encoding's bound is reached
- **WHEN** a producing agent's action asks for a size at the encoding's bound
- **THEN** the episode's row counts it, and the read's record names the world and the count

#### Scenario: The bound against the hindsight ceiling
- **WHEN** the hindsight ceiling's solutions on the hard training worlds are read
- **THEN** no investment in them is larger than the encoding's bound allows, or the bound is raised before any
  read under the rule

### Requirement: Tokens stay a signal under the sizing rule

Under the rule tokens SHALL be handled as for any order: a sized order's tokens are burnt at acceptance, an order
that is not accepted returns nothing to the producer, and no balance is carried between cycles.

#### Scenario: A sized order that is not accepted
- **WHEN** a sized investment order expires unaccepted
- **THEN** the producer holds no tokens from it in the next cycle

### Requirement: The reference grows with the rule

Before a learned stack or a teacher is judged in a world under the rule, the reference it is judged against SHALL
contain a hand-written member that sizes its investments, and the gate's roster SHALL contain it before a gate
report is made under the rule.

#### Scenario: A teacher read under the rule
- **WHEN** a teacher is compared with the reference R in a world under the rule
- **THEN** R is the largest of its members' units per world-episode, the sized member among them

### Requirement: Results name their sizing rule

Every result SHALL record whether its worlds set the sizing rule, and a comparison SHALL only be made between
rows made under the same rule unless the comparison is the rule's own effect.

#### Scenario: Rows under different rules
- **WHEN** a read compares a stack's rows with a reference's rows
- **THEN** both were played under the same sizing rule, and the record names it
