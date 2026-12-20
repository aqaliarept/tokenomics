## ADDED Requirements

### Requirement: The run-down guard's reference among members tied at the hindsight baseline
A side-effect parameter file MAY name `run_down_reference = least_tied`. Under it the paired run-down guard SHALL
compare the candidate, on each world-episode, with the member that has the least run-down statistic among the
members whose units equal the hindsight baseline, ties to the smallest member id. The guards `full_orders` and
`worst_fill_ratio` SHALL keep the member with the smallest id among them. A file without the field SHALL decide
as before.

#### Scenario: Several members tie at the baseline
- **WHEN** three members deliver the same units on a world-episode, those units are the hindsight baseline, and
  the members end with different working capacity
- **THEN** under `least_tied` the candidate's run-down ratio for that episode is read against the member with
  the least working capacity

#### Scenario: One member sets the baseline
- **WHEN** a single member has the largest units on a world-episode
- **THEN** the run-down guard's reference is that member, under either rule

#### Scenario: A file without the field decides as before
- **WHEN** a recorded report under a parameter file without `run_down_reference` is recomputed
- **THEN** its run-down clause and verdict are byte-identical

#### Scenario: The alternatives are reported
- **WHEN** a development read is written
- **THEN** it carries per guard cell the run-down ratio against the tied member with the smallest id, the least,
  the median and the most working capacity, and the tied share of the roster, and none of them but the file's
  own rule enters a clause
