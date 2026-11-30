# fund-mechanism Specification

## Purpose
TBD - created by archiving change adopt-budget-first-fund. Update Purpose after archive.

## Requirements

### Requirement: New world sets use the budget-first fund
A world set created after ADR-0068 SHALL carry the fund mechanism `spend_cutoff`: every producer's budget is set
at the start of the cycle by the previous round's cut-off price (an equal share without history) and is spent
whole over the producer's orders. A world set that existed before SHALL keep the rule it was created under.

#### Scenario: A world without the setting
- **WHEN** a world's configuration does not set a fund mechanism
- **THEN** it plays today's fund rule and its episode rows equal those recorded before the adoption

### Requirement: A configured cost never caps a quantity
Under a fund mechanism no policy helper SHALL limit the quantity a producing agent orders by its budget divided by
a configured cost. A producer's budget prices its orders; the configured costs only weight the default split of a
budget over them.

#### Scenario: A hand-written producer under the mechanism
- **WHEN** a hand-written producer's asks at configured cost exceed its budget of the cycle
- **THEN** every ask is placed and funded from the budget in proportion to its cost

### Requirement: Results name their fund rule
A comparison of delivered units, a hindsight baseline or a gate verdict SHALL be made between results under the
same fund rule, or SHALL name the rule of each side.

#### Scenario: A stack read under both rules
- **WHEN** a result under the budget-first fund is set beside a result under today's rule
- **THEN** the record names the rule of each and draws no conclusion about the stack from the rule's difference

### Requirement: A retired pre-registration stays reproducible
A pre-registration whose pinned code an adopted decision changes SHALL be retired with a record of its experiment,
its run commit and the decision record, and its driver SHALL refuse to run at a later commit naming that run commit.

#### Scenario: A retired driver is started at HEAD
- **WHEN** the driver of a retired pre-registration is started for a real run or a recompute at a later commit
- **THEN** it refuses and names the commit at which the experiment is reproducible
