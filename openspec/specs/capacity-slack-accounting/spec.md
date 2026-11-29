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

### Requirement: A loss class is refined on recorded traces without changing it
A refinement of one loss class SHALL be computed from the recorded traces of the read that produced the class,
by bounds that lie between the two bounds defining the class, and its sub-classes SHALL sum to the recorded
class in every episode.

#### Scenario: Sub-classes of an episode
- **WHEN** an episode's refining bounds are solved
- **THEN** the sub-class units are non-negative and sum to that episode's recorded class units

#### Scenario: A refining bound outside the class
- **WHEN** a refining bound is below the class's lower bound or above its upper bound beyond the registered
  tolerance
- **THEN** the run is invalid

### Requirement: Recorded bounds are reproduced before a refinement is read
A refinement SHALL first solve the two recorded bounds of the class again from each trace, and SHALL give a
reading only if they equal the recorded values within the registered tolerance and every trace matches its
recorded hash.

#### Scenario: A recorded bound is not reproduced
- **WHEN** a re-solved bound differs from its recorded value beyond the tolerance
- **THEN** the run is invalid and no reading is given

#### Scenario: A trace differs from its record
- **WHEN** a trace's hash differs from the hash in its row
- **THEN** the run refuses that trace and is invalid

### Requirement: A timing refinement states what each sub-class would have needed
A refinement by timing SHALL define each sub-class by when the missing input could have been made relative to
the lost order's placement, and the result SHALL state for each sub-class what an agent would have had to know
at that time and which relaxations make it an upper bound.

#### Scenario: Result written
- **WHEN** the result reports a reactive sub-class
- **THEN** it names the observation that carries the order at that time, and does not present the sub-class as
  units a policy has recovered or will recover

### Requirement: The refinement leaves the pinned read reproducible
Code added for a refinement SHALL NOT change the code or constants that the earlier read's pre-registration
pins.

#### Scenario: The earlier read is recomputed
- **WHEN** the earlier read's recompute runs after the refinement's code is added
- **THEN** its pre-registration still matches its pin and the recompute returns its recorded reading
