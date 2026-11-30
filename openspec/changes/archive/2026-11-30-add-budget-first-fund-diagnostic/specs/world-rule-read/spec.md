# Spec Delta

## ADDED Requirements

### Requirement: A mechanism variant decides on a rule-based stack
A read of a rule variant that changes the tokens orders carry, or the prices stacks observe, SHALL decide on a
rule-based stack. A learned stack trained under other prices SHALL be played and reported as outside its
training range, and SHALL NOT decide.

#### Scenario: The learned stack loses under the variant
- **WHEN** a learned stack delivers less under a variant that changes prices it observes
- **THEN** the result reports it as outside its training range and draws no conclusion about the variant from it

### Requirement: Recorded reference rows are reproduced before they are compared
A read that compares new rows with an earlier experiment's recorded rows SHALL replay a seeded sample of the
reference jobs on its own code and SHALL equal the recorded rows, and every compared world-episode SHALL carry
the same demand and shock digests as its reference.

#### Scenario: A replayed reference job differs
- **WHEN** a replayed reference job differs from its recorded row outside the timing fields
- **THEN** the run is invalid and gives no reading
