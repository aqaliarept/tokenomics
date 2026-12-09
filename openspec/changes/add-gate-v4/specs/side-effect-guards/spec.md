## ADDED Requirements

### Requirement: Run-down is read on working capacity from parameter files v4
A side-effect parameter file from v4 on SHALL name the run-down measure. Under `working_capacity` the paired
run-down guard SHALL compare the candidate's working capacity at the end of the episode with that of the member
that sets the hindsight baseline on the same world-episode, capped at 1. A file that names no measure SHALL
decide as before.

#### Scenario: A stack that upgrades
- **WHEN** a candidate ends an episode with more working capacity than the reference member and a lower ratio
  of current to max capacity
- **THEN** under a v4 parameter file its run-down ratio for that episode is 1

#### Scenario: A v3 file decides as before
- **WHEN** a recorded v3 report is recomputed
- **THEN** its run-down clause and verdict are byte-identical

#### Scenario: The projection is reported
- **WHEN** a report is written under a v4 parameter file
- **THEN** it carries the capacity projected 20 cycles past the end under restoration alone, and that number
  enters no clause
