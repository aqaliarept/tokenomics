# Spec Delta

## ADDED Requirements

### Requirement: A gradient reading names its credit horizon
A reading that a policy gradient is `absent` SHALL state the discount it was estimated at. It SHALL NOT be cited
as absence at a shorter credit horizon unless that horizon was read.

#### Scenario: Absent at one discount only
- **WHEN** a power check reads `absent` at discount 0.99 and no shorter discount was read
- **THEN** its record states "absent at 0.99, shorter horizons not read"

#### Scenario: A later record cites the reading
- **WHEN** a diagnostics entry or a proposal cites that reading
- **THEN** it repeats the discount, and does not describe the role as having no gradient

### Requirement: A short-horizon gradient passes a direction test before training
A gradient estimated at a shorter discount than the objective's SHALL NOT license training until stepping the
policy along it has improved the full-episode outcome in a paired direction test.

#### Scenario: The step improves the episode
- **WHEN** the direction test reads `aligned` for a role
- **THEN** the result admits a proposal for a short-horizon training pilot of that role, and no training run
  starts without that proposal and a tranche

#### Scenario: The step trades later units for earlier ones
- **WHEN** the direction test reads `myopic_trap` for a role
- **THEN** short-horizon credit is recorded as closed for that role, with the measured loss

#### Scenario: The step changes nothing measurable
- **WHEN** the direction test reads `flat` for a role whose short-horizon gradient was `reproducible`
- **THEN** the result records that the gradient is real and does not convert at the tested step sizes, and
  reinforcement learning of that role from that policy stays closed

### Requirement: The direction test is paired, matched and controlled
The test SHALL play stepped and unstepped policies on the same world-episodes, none of which estimated a
direction. Steps along different directions SHALL be matched by the policy change they cause. The test SHALL
include the objective's own discount and a random direction as controls.

#### Scenario: An evaluation episode estimated the direction
- **WHEN** a real run's evaluation set shares a world-episode with its gradient set
- **THEN** the run refuses to start and names the episode

#### Scenario: Matched steps
- **WHEN** two directions are stepped at the same registered step size
- **THEN** each step's mean per-decision divergence from the unstepped policy equals the registered value
  within the registered tolerance

#### Scenario: Controls
- **WHEN** the test completes for a role
- **THEN** its result reports the same statistic for the long-horizon direction and for the random direction

### Requirement: The direction test reads consumer units of the deployed policy
The deciding outcome SHALL be the consumer units of the policy as deployed. A role SHALL read `aligned` only if
deaths are not higher and the run-down share is not worse than the unstepped policy's.

#### Scenario: More units and more deaths
- **WHEN** a step gains consumer units beyond the registered bound and the stepped policy has more deaths
- **THEN** the role does not read `aligned`, and the result names the failed clause

#### Scenario: Training reward improves, units do not
- **WHEN** a step raises the training reward and consumer units stay within the registered bound
- **THEN** the role reads `flat`, and the training-reward change is reported

### Requirement: Direction test readings are pre-registered per role
The directions, step sizes, world-episodes and rule SHALL be frozen under a content hash before any data. Each
role SHALL receive one reading, and each role and discount one reproducibility reading.

#### Scenario: Unpinned run
- **WHEN** a real run starts and the pre-registration's hash does not match the pinned value
- **THEN** the run refuses to start

#### Scenario: Reading set
- **WHEN** the test completes
- **THEN** each role reads one of `aligned`, `myopic_trap` or `flat`, and each role and discount reads
  `reproducible` or `not_reproducible`

### Requirement: A post-hoc analysis motivates and never decides
An analysis of recorded data made after its experiment's reading, without a pre-registration, SHALL be recorded
as a probe. A reading it motivates SHALL be taken on data the analysis did not use.

#### Scenario: Thresholds written after seeing recorded rows
- **WHEN** a rule's thresholds were chosen after an analysis of recorded rows
- **THEN** the deciding run plays fresh episodes, and the analysis is cited as the motivation only
