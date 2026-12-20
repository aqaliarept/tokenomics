## ADDED Requirements

### Requirement: World rules of a gate set are recorded and enforced
From set v4 on, a registry SHALL record the world rule values its worlds are played under, and every job row
and spec SHALL carry them. The harness SHALL apply each value when it builds a world and read it back at every
reset; a value not in force SHALL be a contract failure of the job. A value a set does not record SHALL stay out
of every hash and row.

#### Scenario: A v4 world reports its rules in force
- **WHEN** a world of the v4 draft registry is built for a job
- **THEN** the job's row carries the fund mechanism, the fund's use factor, partial delivery, the replenish
  bound and the accept slots, and each equals the value read back at reset

#### Scenario: A rule value is not in force
- **WHEN** a job of a v4 set runs a world whose fund use factor differs from the registry's
- **THEN** the job is a contract failure and the run is invalid

#### Scenario: Earlier sets are unchanged
- **WHEN** the packaged v1, v2 and v3 files are loaded and a recorded report of each is recomputed
- **THEN** every file hash and every verdict is byte-identical to the recorded one

### Requirement: Roster v4 draft
The roster v4 draft SHALL hold roster v3's frozen members and the uncapped reference members. A planner that
solves over the state of every producer SHALL NOT be a roster member. On 42-producer worlds the second wave
SHALL play v3's frozen members, the uncapped members that set a hindsight baseline at 12 in the first wave, and
the uncapped members the screen's spec names as always played.

#### Scenario: The planner is not a member
- **WHEN** the roster v4 draft is built
- **THEN** it contains no stage-B planner and no search teacher

#### Scenario: The uncapped members of the draft
- **WHEN** the roster v4 draft is built
- **THEN** it holds `k5_rf5x_nocap` with every hand-written orderer of v3's `k5_rf5x` pairings and with
  `mww_keyed`, and `k5_rf5x` with `mww_keyed`, and its pruning uses development evidence only

#### Scenario: Wave 2 membership follows wave 1
- **WHEN** wave 1 is complete and an uncapped member set no hindsight baseline at 12 and is not one of the four
  always played
- **THEN** it is not played on the 42-producer worlds, and the screen's record names it as left out

### Requirement: Reference levels are reported apart
A report MAY carry rows of a reference level that is not a roster member, such as the stage-B planner. Such
rows SHALL be listed in a section of their own, SHALL name the worlds and episodes they cover, and SHALL NOT
enter the hindsight baseline, any clause or the verdict.

#### Scenario: Reference rows leave the verdict unchanged
- **WHEN** a report is recomputed with and without its reference rows
- **THEN** the verdict and every clause are equal

### Requirement: A subject for the rebuilt stack
The harness SHALL offer a subject that plays the rebuilt learned stack from one checkpoint pinned by SHA-256:
producer turns with its learned accept head, the market view, its level head with the position decode and the
accumulator decode of its toggles. The subject SHALL refuse a checkpoint whose hash differs from the pin and
SHALL record events on every 12-producer episode it plays. The `portable` subject and the baseline subjects
SHALL be unchanged.

#### Scenario: Recorded rows are reproduced through the subject
- **WHEN** a world-episode the candidate played outside the gate is played through the subject under the same
  world rules
- **THEN** the units and the guards' statistics equal the recorded row

#### Scenario: A checkpoint that does not hash
- **WHEN** the subject is given a checkpoint whose SHA-256 differs from the pinned one
- **THEN** the run records a contract failure and plays nothing with it

### Requirement: Worlds a candidate was built on are named
A development report of a candidate SHALL name every development gate world that was played while the
candidate was built or selected, and SHALL report each cell with and without those worlds.

#### Scenario: Overlap worlds in a development report
- **WHEN** a development report is written for a candidate whose validation set held five development gate
  worlds
- **THEN** the report names the five and gives each affected cell's ratios with and without them

### Requirement: Unit measures of a set with a warm-up read the orders placed after it
A gate set MAY record `warmup_cycles` W. Under it the harness SHALL read every unit measure (the unit clauses,
the hindsight baseline, `full_orders`, `worst_fill_ratio`, the screen's saturation check and the pre-screen's
keep rule) on the consumer orders placed after cycle W, and SHALL report the fill of the orders placed in cycles
1 to W without letting it decide.

#### Scenario: The start does not decide
- **WHEN** two candidates deliver the same units on the orders placed after cycle W and different units before
- **THEN** their verdicts and every clause are equal, and the report lists both starts

#### Scenario: A mixed set is refused
- **WHEN** a report is asked for with a registry recording W = 30 and a parameter file without it
- **THEN** the harness refuses the run naming the file

#### Scenario: Sets without a warm-up are unchanged
- **WHEN** a recorded report of set v1, v2 or v3 is recomputed
- **THEN** the verdict is byte-identical to the recorded one

