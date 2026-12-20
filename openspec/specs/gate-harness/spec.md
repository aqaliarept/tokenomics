# gate-harness Specification

## Purpose

Defines how a candidate policy stack is measured against the acceptance contract: which
baselines form the hindsight baseline, how the hindsight baseline and ratios are computed, which worlds may be
used for what, and what a gate report must contain so its verdict is honest and
reproducible.

## Requirements

### Requirement: Frozen baseline roster
The hindsight baseline SHALL be computed from a named, versioned roster of baseline stacks. Roster v1
SHALL contain every hand-written producing baseline paired with every hand-written ordering
baseline, plus `blend_0.5`. Roster v2 SHALL also pair every producing baseline with a
shock-reactive ordering baseline that reacts only to observed consequences of shocks. A roster
version's pairings SHALL range over the hand-written baselines that exist when that version is
drafted; a baseline added later SHALL enter only a later roster version. Every gate report SHALL
name the roster version it used.

#### Scenario: blend_0.5 is a roster member
- **WHEN** roster v1 is loaded
- **THEN** it contains a stack whose ordering policy is `blend_0.5`

#### Scenario: Roster edited without a new version
- **WHEN** a roster file's member list no longer matches the content hash recorded for its
  version
- **THEN** the harness refuses to compute a hindsight baseline from it

#### Scenario: Shock-reactive baseline in roster v2
- **WHEN** the draft roster v2 is loaded, before pruning
- **THEN** it contains a stack whose ordering policy is the shock-reactive baseline for every
  producing baseline

#### Scenario: Shock-reactive baseline sees no schedule
- **WHEN** the shock-reactive baseline runs the same episode twice, once with the shock
  schedule readable and once with it hidden from every policy
- **THEN** its actions are identical in both runs

#### Scenario: Baseline added after a freeze
- **WHEN** a new hand-written ordering baseline is added after roster v2 was frozen
- **THEN** roster v2 stays valid without it, and the new baseline appears only in a draft
  roster version drafted after it was added

### Requirement: Roster pruning uses development evidence only
A stack SHALL be dropped from a roster only before that roster version is frozen, and only
by a recorded rule applied to baseline-only runs on development worlds. Candidate results
SHALL NOT influence roster membership.

#### Scenario: Never-winning stack dropped
- **WHEN** a stack is the per-episode best member, and so sets the hindsight baseline, on no
  development episode at either economy size
- **THEN** it may be dropped before freezing, and the roster file records the rule and the
  development runs it was applied to

### Requirement: Random-baseline replicates
A roster member with a random policy SHALL run R replicates per episode, with R frozen in
the roster version. Each replicate's action seed SHALL be derived by a cryptographic hash of
(world id, episode seed, replicate index) and SHALL NOT equal the episode's event seed. The
member's per-episode value SHALL be the mean over its replicates.

#### Scenario: Action seed is independent of the event seed
- **WHEN** a random stack runs replicate 0 of episode seed 7 on world W
- **THEN** its action RNG is seeded from the hash of (W, 7, 0), not from 7

#### Scenario: Replicates are averaged, not maximised
- **WHEN** a random stack's three replicates deliver 4, 10 and 7 units on one episode
- **THEN** its per-episode value for the hindsight baseline is 7

### Requirement: Hindsight-baseline arithmetic
For each world, the per-episode hindsight baseline SHALL be the maximum over roster members of their
per-episode units. The world hindsight baseline SHALL be the mean of per-episode hindsight baselines over the
world's episodes. The world ratio SHALL be candidate mean units over world hindsight baseline on the
same episodes. A regime ratio SHALL be the equal-weight mean of its worlds' ratios.

#### Scenario: Per-episode max differs from max of means
- **WHEN** on two episodes stack A delivers 10 and 4 units, stack B delivers 6 and 8, and
  the candidate delivers 9 and 9
- **THEN** the world hindsight baseline is 9 (mean of 10 and 8), not 7, and the world ratio is 1.0

#### Scenario: Worlds weigh equally
- **WHEN** a regime has two worlds with ratios 1.2 and 1.0 and different episode counts
- **THEN** the regime ratio is 1.1

### Requirement: Identical demand across observation contracts
For a given world and episode seed, the candidate and every roster member SHALL face the
identical demand schedule and the identical shock schedule, even when they run under
different observation or ordering contracts. The harness SHALL verify this by comparing a
demand-schedule digest and a shock-schedule digest per episode.

#### Scenario: Digest mismatch
- **WHEN** a roster member's episode demand-schedule digest differs from the candidate's
  for the same world and episode seed
- **THEN** the gate run fails with an error naming the world, episode and member

#### Scenario: Shock digest mismatch
- **WHEN** a roster member's episode shock-schedule digest differs from the candidate's for
  the same world and episode seed
- **THEN** the gate run fails with an error naming the world, episode and member

#### Scenario: Twin shares the demand
- **WHEN** a shocked episode's shock-free twin is run
- **THEN** its demand-schedule digest equals the shocked episode's and its shock schedule
  is empty

### Requirement: World registry
Gate and development worlds SHALL be listed in a versioned registry. Each entry SHALL give
a world id, family, economy size, regime, a replayable generator reference, a world seed,
its episode seeds, and a split of `development` or `sealed`. Development and sealed worlds
SHALL use disjoint world seeds.

#### Scenario: Overlapping seeds rejected
- **WHEN** a registry lists the same family and world seed under both splits
- **THEN** loading the registry fails validation

### Requirement: Sealed worlds need a pre-registration
The harness SHALL refuse to evaluate sealed worlds unless given a frozen pre-registration
manifest binding the candidate checkpoint hashes and the roster, registry and side-effect
parameter versions. Every sealed evaluation SHALL be appended to an access log.

#### Scenario: Sealed run without a manifest
- **WHEN** a sealed world is requested without a pre-registration manifest
- **THEN** the harness exits with an error before running any episode

#### Scenario: Checkpoint differs from the manifest
- **WHEN** the candidate checkpoint's hash differs from the one in the manifest
- **THEN** the harness refuses the run and records nothing in the gate report

### Requirement: Zero-baseline screening
Before any candidate is evaluated on a registry version, the roster SHALL be run alone on
its worlds. A world whose hindsight baseline mean is zero SHALL be replaced by the next unused world
from its family's reserve list, in a fixed order. The outcome SHALL be recorded in the
registry version.

#### Scenario: Replacement is candidate-independent
- **WHEN** a proposed world has a zero hindsight baseline mean
- **THEN** it is replaced by the family's next reserve world before any candidate run, and
  the replacement is the same whichever candidate is later evaluated

### Requirement: Regimes
Every registry world SHALL declare one regime. A calm world SHALL have deterministic demand
and no shocks. A shocked world SHALL have seeded stochastic demand, supply shocks, or both.
At each economy size, the registry SHALL hold at least twice as many calm worlds as shocked
worlds. From registry v2 on, every shocked gate world SHALL carry supply shocks and demand
drift from a named, versioned shock profile.

#### Scenario: Stochastic demand is shocked
- **WHEN** a world uses seeded random demand and no supply shocks
- **THEN** it is registered and scored in the shocked regime

#### Scenario: Too few calm worlds
- **WHEN** a registry holds 10 shocked and 15 calm worlds at 42 producers
- **THEN** registry validation fails

#### Scenario: Calm world with shocks
- **WHEN** a registry entry declared calm configures shocks or demand drift
- **THEN** registry validation fails naming the entry

#### Scenario: Shocked v2 world without shocks
- **WHEN** a registry v2 shocked gate entry has no shock profile
- **THEN** registry validation fails naming the entry

### Requirement: Scale families
The harness SHALL provide sparse-wide and dense layered world families, each buildable at
about 12 and about 42 producers. Each family SHALL set its fanout — the number of
producers that declare each product — explicitly. In M1 the gate SHALL admit the sparse-wide
family only: the dense family SHALL stay buildable but SHALL NOT appear in the M1 world
registry (design D10 note).

#### Scenario: Dense world in the M1 registry
- **WHEN** a registry that holds dense worlds is used for a real screen or report
- **THEN** it is refused because dense is not a gate family in M1

#### Scenario: Why dense does not gate in M1
- **WHEN** EXP-0044's dense-12 worlds fail the headroom check (median best fill 0.954 > 0.95),
  and capacity cuts to 0.8× leave them at 0.955–0.962
- **THEN** dense is held out of M1 and sparse-wide, whose headroom medians are below the
  ceiling, gates alone; on calm worlds dense's shortfall is mostly warm-up (54% of it in cycles
  1–20 at 12 producers, 85% at 42), so capacity is not the lever; dense is revisited later with
  a demand-side retune

#### Scenario: Sparse-wide fanout
- **WHEN** a sparse-wide world is built with fanout 2 at 42 producers
- **THEN** every product is declared by exactly 2 producers

#### Scenario: Dense fanout
- **WHEN** a dense world is built at 42 producers
- **THEN** every product is declared by every producer in its layer

### Requirement: Constant economy ratios across sizes
For each family, demand units per unit of initial top-layer throughput SHALL be equal between
its 12-producer and 42-producer worlds within a tolerance recorded in the family definition,
computed over the family's worlds under a sampling protocol recorded there. Cycle emission
per producer SHALL be equal between the two sizes in every world.

#### Scenario: More producers, same pressure
- **WHEN** a family's 42-producer worlds are built
- **THEN** their consumer count and cycle emission are scaled so the family's demand ratio
  over its recorded sample matches the 12-producer sample within the recorded tolerance,
  and every world's emission per producer equals the 12-producer value

#### Scenario: A single world deviates
- **WHEN** one 12-producer world's own demand ratio differs from the 42-producer sample's
  by more than the tolerance, because of its seeded strong or marginal capacity draws
- **THEN** the requirement still holds if the family's ratios over the recorded samples
  (summed demand over summed throughput) agree within the tolerance

### Requirement: Development headroom check
A family SHALL enter the registry only if baseline-only runs on its development worlds show,
at both sizes, a hindsight baseline fill rate (fulfilled over ordered consumer units) below a
saturation ceiling recorded in the registry.

#### Scenario: Saturated family rejected
- **WHEN** the hindsight baseline already fulfils more ordered units than the saturation ceiling on a
  family's development worlds at 42 producers
- **THEN** that family is not admitted to the registry

### Requirement: Side-effect parameter calibration
The run-down factor X and the starvation floor Y SHALL be computed by a recorded rule from
baseline-only runs on development worlds, then frozen in a versioned parameter file before
any gate run reads them. Every gate report SHALL name the parameter version it used.

#### Scenario: Parameters changed after a gate run
- **WHEN** a candidate has been gated under parameter version 1
- **THEN** any change to X or Y creates version 2, and earlier reports keep naming version 1

### Requirement: Gate report contents
A gate report SHALL list, per world: candidate and hindsight baseline mean units, the world ratio,
deaths, and each hard side-effect check. Per regime it SHALL list the mean ratio and the
margin and no-losing-world verdicts. It SHALL also list the monitored side-effect metrics
and an overall verdict for each acceptance clause. On worlds with shocks it SHALL list the
candidate's per-shock resilience rows, and it SHALL list the contract-failure count.

#### Scenario: One clause fails
- **WHEN** every margin passes but one episode violates the starvation constraint
- **THEN** the report's overall verdict is reject and it names the failing clause, world and
  episode

#### Scenario: Resilience rows in a report
- **WHEN** a report covers a shocked world whose episodes carry shocks
- **THEN** it lists, for every candidate episode and every shock, the shock's kind, target,
  start, unit dip, recovery cycles and overlap flag, computed against the shock-free twin

#### Scenario: Resilience is not an acceptance clause
- **WHEN** a candidate recovers slowly from every shock but passes every acceptance clause
- **THEN** the overall verdict is unchanged by the resilience rows

### Requirement: Verdict is reproducible from rows
The gate verdict SHALL be a deterministic function of the report's per-episode rows and
its frozen parameter, roster and registry versions, so that anyone can recompute it from
the report alone.

#### Scenario: Recompute from the CSV
- **WHEN** the verdict is recomputed from a report's per-episode rows and named versions
- **THEN** it matches the verdict recorded in the report exactly

### Requirement: Provenance binding
Every gate report SHALL record the source tree fingerprint and commit, the SHA-256 of every
policy checkpoint, the roster, registry and side-effect parameter versions, and the runtime
environment.

#### Scenario: Report inspected later
- **WHEN** a reader opens a gate report
- **THEN** they can identify the exact code, checkpoints and frozen versions that produced
  it

### Requirement: Legacy measurement unchanged
Adding the harness SHALL NOT change the values of existing episode statistics keys, the
output of the existing scale generator, or the default seeding of existing episode runs.

#### Scenario: Existing fixture rerun
- **WHEN** an existing fixture world and policy pair is rerun after the harness lands
- **THEN** every pre-existing episode statistic is identical to the value before the change

### Requirement: Versioned registry for shocked worlds
Real shocks SHALL enter the gate only through new registry, roster and side-effect
parameter versions. Frozen v1 files SHALL NOT change. Registry v2 SHALL keep every v1 world,
world seed and episode seed. A report on registry v2 SHALL use a roster and parameter
version frozen by a baseline-only screen of registry v2.

#### Scenario: v1 untouched
- **WHEN** the shock model and registry v2 land
- **THEN** the frozen v1 registry, roster and parameter files have their recorded content
  hashes and every v1 world replays exactly as before

#### Scenario: Calm worlds carried over
- **WHEN** registry v2 is generated
- **THEN** each of its calm entries has the same world seed, episode seeds and replayed
  configuration as the v1 entry with the same id

#### Scenario: Mixed versions refused
- **WHEN** a real report is requested on registry v2 with roster v1 or parameter version 1
- **THEN** the harness refuses to run and names the mismatched version

### Requirement: Contract failures are counted
A gate or contract run SHALL count as contract failures: a checkpoint that does not load, an
episode that raises, an observation or action that does not fit its space, an episode that
ends neither by termination nor by truncation, and a digest mismatch between paired runs.
Death and low value SHALL NOT count as contract failures.

#### Scenario: Episode raises
- **WHEN** one candidate episode raises an exception during a run
- **THEN** the run records one contract failure naming the world, episode and error, and
  finishes the remaining jobs

#### Scenario: Action outside its space
- **WHEN** a policy returns an action of the right shape that holds NaN or exceeds the action
  bounds
- **THEN** the run records a contract failure for that job, even though the env would clip
  or decode the action without raising

#### Scenario: Episode without a terminal outcome
- **WHEN** an episode's step loop stops before the episode is terminated or truncated
- **THEN** the run records a contract failure for that job

#### Scenario: Failed run stays invalid
- **WHEN** a run with a recorded contract failure is resumed and the failed job then
  succeeds, or its verdict is recomputed from its rows
- **THEN** the failure record is kept and the run's status is invalid, never an acceptance
  verdict built from partial rows

#### Scenario: Death is not a contract failure
- **WHEN** a candidate episode ends in system death
- **THEN** the death is reported under the zero-death clause and the contract-failure count
  is unchanged

### Requirement: Baseline rule corrections create a new roster version
A defect found in a hand-written baseline SHALL be fixed under a new baseline name. The
original baseline SHALL keep its behaviour, so that frozen rosters naming it replay unchanged.
The fixed baseline SHALL reach the gate only as a member of a new roster version, after a
baseline-only screen that freezes new registry, roster and parameter versions.

#### Scenario: Defective rule fixed
- **WHEN** a diagnosis shows that a hand-written ordering rule misroutes orders
- **THEN** the fixed rule is added under a new name, the original rule's actions are
  unchanged, and the frozen v2 registry, roster and parameter files keep their content hashes

#### Scenario: Fixed rule in the hindsight baseline
- **WHEN** a fixed rule is to set the hindsight baseline
- **THEN** a draft roster version holding it is screened on the development worlds, and new
  frozen registry, roster and parameter versions sharing one `screened_on` are written before
  any report uses it

### Requirement: Raising the bar is a user decision
A new roster version that changes the hindsight baseline SHALL become the default for gate
reports only after the user approves it. Earlier reports SHALL keep naming the versions they
used.

#### Scenario: Re-screen finished
- **WHEN** a re-screen freezes roster v3 and its registry and parameter versions
- **THEN** the gate default stays v2 until the user approves v3, and EXP-0045 and EXP-0047
  keep naming their versions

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

### Requirement: Sealed reads of a gate set are recorded and limited
A read of a candidate on the sealed split of a gate set SHALL need one pending entry in the set's sealed ledger
naming the candidate and the pre-registration, and SHALL close it with the verdict. A set's sealed split SHALL
take at most three reads. A dry run SHALL refuse a sealed world.

#### Scenario: A read without a ledger entry
- **WHEN** a sealed read is started and the ledger holds no pending entry for its candidate and pre-registration
- **THEN** the run is refused before any world is played

#### Scenario: The limit
- **WHEN** the ledger of a set holds three closed entries and a fourth read is started
- **THEN** the run is refused

#### Scenario: A dry run
- **WHEN** a dry run names a sealed world
- **THEN** the run is refused

### Requirement: Sealed rows are not used for diagnosis
After a sealed read only its verdict-level numbers (clauses, cell values, counts of worlds against a line) SHALL
inform the next stack. The candidate's per-world sealed rows and sealed events SHALL be read only by validity
checks.

#### Scenario: A rejected candidate
- **WHEN** a sealed read ends in `reject`
- **THEN** its report names the failing clauses with their cell values, and the diagnosis that follows reads
  development and training worlds only
