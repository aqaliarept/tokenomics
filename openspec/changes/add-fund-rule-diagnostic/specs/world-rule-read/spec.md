# Spec Delta

## ADDED Requirements

### Requirement: A rule variant on already-read worlds is a diagnostic
A read that plays variants of a world rule on worlds an earlier experiment has read SHALL mark its readings as
diagnostic. No rule SHALL be adopted, or proposed for adoption as measured, from such readings without a
pre-registered read on fresh worlds.

#### Scenario: A variant gains on already-read worlds
- **WHEN** a rule variant shows a gain on worlds read by an earlier experiment
- **THEN** the result states that the worlds were read before, and names the fresh-world read that adoption
  would need

### Requirement: The default rule reproduces the recorded reference
Where recorded rows exist for the default rule on the same world-episodes, a rule read SHALL replay the
default rule and SHALL equal those rows on every field except timing fields and the read's own fields.

#### Scenario: A default-rule row differs from its recorded row
- **WHEN** a row played under the default rule differs from its recorded reference row
- **THEN** the run is invalid and gives no reading

### Requirement: A ceiling arm is never a candidate rule
An arm that breaks a conservation rule of the world, such as granting more tokens than the fund holds, SHALL be
reported as a ceiling only, SHALL be named as such in every table, and SHALL NOT be proposed as a rule.

#### Scenario: The ceiling arm gains
- **WHEN** the ceiling arm delivers more units than every realizable variant
- **THEN** the result reports the difference as what no rule of the fund's size can reach, and proposes no rule
  from it
