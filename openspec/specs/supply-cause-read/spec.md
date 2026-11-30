# supply-cause-read Specification

## Purpose
Defines how the causes of lost consumer units are read across values of a world rule: which episodes are
compared, what makes an observer's classes trustworthy, and what the causes may be used for.

## Requirements

### Requirement: Causes are compared on the same world-episodes under each value
A cause read across values of a world rule SHALL replay the same world-episodes, replicates and draw keys under
every value, and SHALL compare a cause across values per world before pooling.

#### Scenario: Change of a cause between two values
- **WHEN** the change of a cause class between two values is reported
- **THEN** it is the mean over worlds of each world's own difference, with its floor from the spread of those
  differences

### Requirement: The cause observer changes no episode
Every replayed row SHALL equal its reference row on every field except timing and the observer's own fields.
Where no recorded reference exists for an arm, the reference SHALL be the same job played without the observer.

#### Scenario: A replayed row differs
- **WHEN** a replayed row differs from its reference in a field the observer does not own
- **THEN** the run is invalid

### Requirement: Cause classes add up to the traced losses
For every row and every traced loss reason, the cause classes refining that reason SHALL sum to the routing
trace's lost consumer units for the reason.

#### Scenario: Classes do not add up for an arm
- **WHEN** an arm's rows fail the sum, or the observer's check counters are not zero
- **THEN** that arm is reported as not read with the failing check, and no reading is given for it

#### Scenario: Classes do not add up for a required arm
- **WHEN** the failing arm is one the pre-registration names as required
- **THEN** the run is invalid

### Requirement: Cause readings are pre-registered
The sample, the arms and which of them are required, the rule values, the classes, the reading rules and their
thresholds SHALL be frozen under a content hash before any data.

#### Scenario: Unpinned run
- **WHEN** a real run starts and the pre-registration's hash does not match the pinned value
- **THEN** the run refuses to start

### Requirement: Causes are diagnostics and never feed a policy
The cause classes read state that agents cannot observe. A cause read SHALL NOT write any value into a policy,
an observation, a training target or a gate file, and its result SHALL name a cause without presenting a fix
as measured.

#### Scenario: Result written
- **WHEN** the result names the leading cause under a rule value
- **THEN** it states which decision or rule the cause points to as a candidate, and that no fix was tested
