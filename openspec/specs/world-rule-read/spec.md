# world-rule-read Specification

## Purpose
Defines how the cost of a world rule, such as the order TTL, is measured without changing the rule: which worlds
are played, how values of the rule are compared, and what the result may and may not be used for.

## Requirements

### Requirement: A rule read changes no rule
A world-rule read SHALL NOT change the default value of the rule, a registry, a roster, a champion or a gate
parameter file, and SHALL NOT train or re-tune a policy.

#### Scenario: Read completes
- **WHEN** the read finishes with any reading
- **THEN** the default rule value and every gate file are as before the run, and no checkpoint was written

### Requirement: Worlds are selected under the default rule
The worlds of a rule read SHALL be selected under the rule's default value, from the reference stack's episodes
and offline measures only, before any episode under another value is played.

#### Scenario: Selection is frozen first
- **WHEN** an episode under a non-default value is built
- **THEN** it is built from a selection file whose hash was recorded before any such episode ran

### Requirement: Rule values are compared on the same world-episodes
Every value of the rule SHALL be played on the same world-episodes with the same draw keys, and a comparison
between values SHALL be paired by world.

#### Scenario: Demand differs between values
- **WHEN** a world-episode's demand digest under one value differs from its digest under another
- **THEN** the run is marked `invalid` and gives no reading

#### Scenario: Paired gain
- **WHEN** the gain of a value over the default is reported
- **THEN** it is the mean over worlds of each world's own difference, with its floor from the spread of those
  differences

### Requirement: Both stacks play every value
A rule read SHALL play the candidate and the reference stack under every value, and SHALL report each stack's
gain and the candidate's gap to the reference under each value.

#### Scenario: Gap under a non-default value
- **WHEN** the read completes
- **THEN** the candidate's gap to the reference is read under each value by the registered rule, with the
  side-effect guards

#### Scenario: A value cut by the size rule
- **WHEN** the registered size rule drops a value at one size to fit the budget
- **THEN** that value's readings at that size are marked as cut, and no reading that needs every value is
  given as passed at that size

### Requirement: The result states what the stacks were built for
The result of a rule read SHALL state that both stacks were built under the default value, and SHALL describe
the measured gain as what the rule change gives without re-tuning or retraining.

#### Scenario: Result written
- **WHEN** the result reports a gain under a non-default value
- **THEN** it names which parts of each stack were tuned or trained under the default, and does not present the
  gain as the outcome of adopting the new value

### Requirement: Rule read readings are pre-registered on fresh worlds
The worlds, values, arms, readings and floors SHALL be frozen under a content hash before any data, and the
worlds SHALL be disjoint by construction from every earlier world set.

#### Scenario: Unpinned run
- **WHEN** a real run starts and the pre-registration's hash does not match the pinned value
- **THEN** the run refuses to start

#### Scenario: A reserved world is drawn
- **WHEN** a drawn world's seed or one of its episode seeds belongs to an earlier world set or stage
- **THEN** that draw is skipped and recorded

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

### Requirement: A world rule is read again under a newly adopted rule before it enters a world set
A world rule read under an earlier fund rule SHALL NOT be carried into a new world set on that evidence. It SHALL
be read again under the adopted rule, on a rule-based stack and the learned stack, before the set is screened.

#### Scenario: The order lifetime after the fund rule changed
- **WHEN** the fund rule of new world sets has changed since the order lifetime was last read
- **THEN** the lifetime is read under the new fund rule before the gate's new world set is screened, and the earlier reading is cited as evidence under the earlier rule only
