# Spec Delta

## ADDED Requirements

### Requirement: A delivered part of a sized investment order applies its effect

Under the partial-delivery rule and the sizing rule together, each sub-order of an investment order that its
producer completes SHALL apply its share of the investment's effect in the cycle it completes, and the order
SHALL resolve completed, partly delivered or rejected as an input order does. Without the partial-delivery rule a
sized investment order SHALL apply its whole effect on completion or none.

#### Scenario: A restoration of 4 units delivered in two parts
- **WHEN** two suppliers each complete a sub-order of 2 units of a 4-unit restoration order in different cycles
- **THEN** the producer's capacity rises by 2 times the restoration's amount in each of those cycles

#### Scenario: A sized order reaching its lifetime with one part delivered
- **WHEN** a 4-unit upgrade order reaches its lifetime with 1 unit delivered
- **THEN** the producer keeps the 1 unit's increase, the order resolves partly delivered, and the producer may
  place a new upgrade order

#### Scenario: All or nothing
- **WHEN** a world sets the sizing rule and not the partial-delivery rule
- **THEN** a sized investment order applies its whole effect on completion and nothing if it is rejected
