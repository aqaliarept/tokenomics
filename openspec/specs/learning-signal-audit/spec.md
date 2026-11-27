# learning-signal-audit Specification

## Purpose

Defines how the project measures, before any learner is funded, whether a trained policy still has reachable
improvement: what makes a fork of the simulator a valid measurement, how headroom is read without knowledge of
the future, when fork outcomes may become training labels, and how a variance reducer is judged.

## Requirements

### Requirement: A flat gradient is diagnosed before a learner is proposed
A proposal to train from a policy whose gradient check read `absent` SHALL cite the measured meaning of the
flat start for each decision class it trains: saturation, exhausted advantage or cancellation. An audit reading
SHALL NOT start training by itself.

#### Scenario: A class reads hidden headroom
- **WHEN** the fork audit reads `hidden_headroom` for a decision class
- **THEN** the result names the training branch that reading admits, and no training run starts until a
  separate proposal names that reading and the user grants a tranche

#### Scenario: Every class is exhausted
- **WHEN** every single-change class and the coordinated moves read `exhausted`
- **THEN** the diagnostics registry records exhausted advantage as the cause at that size, and reinforcement
  learning from that policy at that size stays closed

### Requirement: A fork is independent of the live episode
Playing a fork forward SHALL NOT advance or alter the episode it was copied from.

#### Scenario: Base episode after its forks
- **WHEN** an episode is played with forks taken at sampled decisions and each fork is played to the end
- **THEN** the episode's statistics equal those of the same episode played with no fork

#### Scenario: Shared end-of-cycle hook
- **WHEN** a fork is requested on an environment whose end-of-cycle hook would be shared with its copy
- **THEN** the audit refuses that fork and names the hook

### Requirement: The null fork is exact
A fork that changes no decision SHALL reproduce the base episode's consumer units and reward exactly. A real
audit run SHALL include null forks.

#### Scenario: Null fork matches
- **WHEN** a null fork is played from any sampled decision
- **THEN** its difference in consumer units and in reward is exactly zero

#### Scenario: Null fork differs
- **WHEN** any null fork of a run has a non-zero difference
- **THEN** the run is marked `invalid`, it exits with a non-zero status, and no reading is produced

### Requirement: A fork changes one decision on the deployed path
A fork SHALL change exactly the named decision, or the named coordinated set, and SHALL continue with the
policy as deployed and with the base episode's random draws.

#### Scenario: Single change
- **WHEN** a fork flips one investment gate of one producer in one cycle
- **THEN** every decision before it equals the base episode's, and the first differing action is that gate

#### Scenario: Refused change
- **WHEN** the domain refuses the alternative action
- **THEN** the fork is recorded `infeasible` and is excluded from every statistic

#### Scenario: Branch ends in system death
- **WHEN** a changed branch ends in system death
- **THEN** the fork is flagged, and its class is reported both with and without flagged forks

### Requirement: Headroom is read without knowledge of the future
The deciding headroom of a decision class SHALL select changes by their outcome on one future and score them
on a different, resampled future. The headroom on the realised future alone SHALL be reported as a clairvoyant
bound and SHALL NOT decide a reading.

#### Scenario: Two futures
- **WHEN** a fork pair is replayed with the demand after the fork cycle resampled, the same in both branches
- **THEN** the class headroom counts the second future's difference only where the first future's difference
  is positive

#### Scenario: Demand pattern that cannot be forked
- **WHEN** a sampled world has a moving-hit or regime-switch demand pattern
- **THEN** it is left out of the second-future sample and the result counts it

### Requirement: Fork outcomes pass the observation test before label training
A decision class SHALL read `hidden_headroom` only if a model given the acting agent's own observation alone
predicts, on worlds it was not fitted on, which changes help. When only the state of all agents predicts it,
the class SHALL read `global_only`.

#### Scenario: Local observation suffices
- **WHEN** the rule "change where the local model predicts a gain" has a positive realised mean difference on
  held-out worlds beyond its pre-registered error bound
- **THEN** the local probe passes for that class

#### Scenario: Only global state predicts
- **WHEN** the local probe fails and the same test on all agents' state passes
- **THEN** the class reads `global_only`, and the result states that the agent lacks an observation

### Requirement: Audit readings are pre-registered per decision class
The sample, the seeds, the thresholds and the reading rule SHALL be frozen under a content hash before any
audit data exists, and each registered reading class SHALL receive exactly one reading from the registered
set.

#### Scenario: Unpinned run
- **WHEN** a real audit run is started and the pre-registration's hash does not match the pinned value
- **THEN** the run refuses to start

#### Scenario: Reading set
- **WHEN** the audit completes
- **THEN** each registered reading class reads one of `exhausted`, `hidden_headroom`, `global_only`,
  `unstable` or `inconclusive`

#### Scenario: Too few forks for a reading
- **WHEN** the registered size rule cannot give a reading class its registered minimum of second-future forks
  inside the tranche
- **THEN** the audit does not run, and the shortfall is reported to the user

### Requirement: Audit worlds are training worlds
The audit SHALL play only train-split world-episodes, and SHALL NOT change a roster, registry, champion or gate
parameter file.

#### Scenario: Held-out world requested
- **WHEN** a real audit run is given a validation or held-out world
- **THEN** it refuses that world and names it

### Requirement: A variance reducer is judged by the seeds it saves
A baseline or control variate SHALL be judged by the seeds per half needed for 80% detection power at the
recorded gradient size. Its inputs SHALL be fixed before the decision's action is sampled, and it SHALL be
fitted on seeds other than those it is applied to.

#### Scenario: Baseline helps
- **WHEN** the estimator with the baseline needs no more seeds than the pre-registered `helps` line
- **THEN** it reads `helps`, and a value baseline is admitted as a variance reducer only

#### Scenario: Baseline does not help
- **WHEN** it needs at least the pre-registered `no_help` count
- **THEN** it reads `no_help`, and the result records whether the state failed to predict the return or the
  remaining noise comes from later actions

#### Scenario: Input depends on the action
- **WHEN** a baseline input changes with the action of the decision it is applied to
- **THEN** the estimator rejects that input

### Requirement: A re-read of recorded labels keeps the registered reading
A later analysis of an experiment's recorded labels SHALL be recorded as an addendum. It SHALL NOT replace the
experiment's registered classification or reopen an arc that classification closed.

#### Scenario: Re-read finds the label usable
- **WHEN** the re-read of the recorded continuation labels reads `usable`
- **THEN** the experiment keeps its registered classification, the addendum admits the averaged expected
  outcome as a target form for new labels, and the closed routing-teacher arc stays closed
