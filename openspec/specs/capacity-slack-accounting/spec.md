# capacity-slack-accounting Specification

## Purpose
Defines how lost consumer units are attributed to unused capacity: what a slack observer records, what a slack
bound holds fixed, how the bounds divide the loss into classes, and what such a result may be used to claim.

## Requirements

### Requirement: The slack observer changes no episode
A slack read SHALL replay recorded world-episodes with a read-only observer, and every replayed row SHALL equal
its reference row on every field except timing.

#### Scenario: A replayed row differs
- **WHEN** a replayed row differs from its reference row in a field other than timing
- **THEN** the run is invalid and no reading is given

#### Scenario: A host of another architecture
- **WHEN** a real run starts on a host whose architecture differs from the reference rows' architecture
- **THEN** the run refuses to start

### Requirement: Capacity is fully accounted
For every producer, capacity type and cycle the observer SHALL record the capacity at production and its split
into worked, held and free capacity, and the capacity missing against the maximum.

#### Scenario: The split does not add up
- **WHEN** worked, held and free capacity do not sum to the capacity at production, or free capacity is negative
- **THEN** the run is invalid

#### Scenario: An accepted bid waits without capacity
- **WHEN** an accepted bid waits as a pending claim that holds no capacity
- **THEN** its capacity is counted neither as worked nor as held

### Requirement: Lost units are fully accounted
The lost consumer units the observer records SHALL sum, in every row, to the lost consumer units of that
episode's routing trace.

#### Scenario: The sums differ
- **WHEN** the recorded lost units differ from the traced lost units of the row
- **THEN** the run is invalid

### Requirement: A slack bound holds the realised production fixed
A slack bound SHALL count only units that could have been made in addition to everything actually produced:
within the capacity it offers, with inputs from stock that no realised production needed or from extra inputs
made in an earlier cycle, and against lost units of the same product within the lost order's allowed cycles.

#### Scenario: Extra work would take inputs from realised work
- **WHEN** an extra unit would leave a producer's stock negative in any cycle
- **THEN** the bound does not count it

#### Scenario: A bound is not solved
- **WHEN** a bound's program does not reach an optimal solution
- **THEN** the run is invalid

### Requirement: The bounds divide the loss into classes
The bounds SHALL be nested in a fixed, pre-registered order, and their differences SHALL assign every lost unit
to exactly one class.

#### Scenario: Classes of an episode
- **WHEN** an episode's bounds are solved
- **THEN** the class units are non-negative and sum to the episode's lost consumer units

#### Scenario: A chain that does not nest
- **WHEN** a later bound is below an earlier one beyond the registered tolerance
- **THEN** the run is invalid

### Requirement: Slack readings are pre-registered and state their limits
The sample, the bounds, their order, the reading rule and its thresholds SHALL be frozen under a content hash
before any data. The result SHALL state that the bounds are upper bounds under their stated relaxations, that
they hold the realised production fixed, and that they are not a ceiling on what a policy could deliver.

#### Scenario: Unpinned run
- **WHEN** a real run starts and the pre-registration's hash does not match the pinned value
- **THEN** the run refuses to start

#### Scenario: Result written
- **WHEN** the result reports that slack existed
- **THEN** it does not present the slack as a gain a policy has reached or will reach
