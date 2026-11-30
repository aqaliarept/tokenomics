# Spec Delta

## ADDED Requirements

### Requirement: A world rule is read again under a newly adopted rule before it enters a world set
A world rule read under an earlier fund rule SHALL NOT be carried into a new world set on that evidence. It SHALL
be read again under the adopted rule, on a rule-based stack and the learned stack, before the set is screened.

#### Scenario: The order lifetime after the fund rule changed
- **WHEN** the fund rule of new world sets has changed since the order lifetime was last read
- **THEN** the lifetime is read under the new fund rule before the gate's new world set is screened, and the earlier reading is cited as evidence under the earlier rule only
