# Spec Delta

## ADDED Requirements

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
