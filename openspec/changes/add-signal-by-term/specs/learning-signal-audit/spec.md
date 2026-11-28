# Spec Delta

## ADDED Requirements

### Requirement: A signal for consumer units is read on the consumer-units term
A gradient reading that is cited as a signal for delivering more consumer units SHALL be estimated on the
consumer-units term of the reward alone, and SHALL be reported next to the reading on the penalty terms.

#### Scenario: Whole-reward gradient cited for deliveries
- **WHEN** a result reports a reproducible gradient of the whole training reward
- **THEN** it also reports the reading on the consumer-units term alone, and states which term carries the
  whole-reward gradient

#### Scenario: Terms pull apart
- **WHEN** the consumer-units gradient and the penalty gradient of a head family read `opposed`
- **THEN** the result states that following one costs the other, and no proposal cites the whole-reward
  gradient as a signal for deliveries

### Requirement: A head family's signal is read with that family exploring alone
A signal reading for one head family SHALL come from rollouts in which that family explores and every other
head of the role plays as deployed.

#### Scenario: Input buying is read
- **WHEN** the signal of the input-buying head is estimated
- **THEN** the investment gates and the turn heads play greedily in those rollouts, and the result names the
  exploration each family used

### Requirement: Local credit is judged against team credit
A local credit rule SHALL be admitted for later use only if its gradient is reproducible, agrees in direction
with the team-credit gradient of the same term, and needs at most half the seeds. Every reported outcome SHALL
stay on the whole economy's reward and consumer units.

#### Scenario: Local credit helps
- **WHEN** a local rule's gradient is reproducible, its cosine with the team-credit gradient is above zero
  beyond the registered bound, and its seeds needed are at most half of team credit's
- **THEN** the head family and term read `helps` for that rule

#### Scenario: Local credit points elsewhere
- **WHEN** a local rule's gradient is reproducible and its cosine with the team-credit gradient is not above zero
- **THEN** it reads `no_help`, and the result states that the local reward leaves out an effect the team reward
  sees

### Requirement: Signal readings are pre-registered on fresh episodes
The world-episodes, the exploration of each set, the terms, the credit rules, the discounts and the reading
rules SHALL be frozen under a content hash before any data, and the rollouts SHALL be episodes no earlier run
has played.

#### Scenario: Unpinned run
- **WHEN** a real run starts and the pre-registration's hash does not match the pinned value
- **THEN** the run refuses to start

#### Scenario: A reserved world is listed
- **WHEN** a real run's world-episode list includes a world of a closed confirmation set or an episode an
  earlier stage played
- **THEN** the run refuses to start and names it

### Requirement: A signal reading licenses a direction test only
A reproducible gradient on any term SHALL admit a proposal for a direction test of that head family and SHALL
NOT license training.

#### Scenario: Consumer-units signal found
- **WHEN** a head family reads a consumer-units signal
- **THEN** the result names the direction test that reading admits, and no training run starts
