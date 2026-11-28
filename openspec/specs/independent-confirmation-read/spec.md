# independent-confirmation-read Specification

## Purpose
Defines how a result first read on reused worlds is confirmed on worlds no earlier run has touched: how the
worlds are drawn and selected, that the read happens once, how each size decides, and what is reported without
deciding.

## Requirements

### Requirement: Confirmation worlds are disjoint by construction
A confirmation read SHALL play worlds whose world seeds and episode seeds no earlier training, selection,
monitor, validation or held-out run has used.

#### Scenario: A drawn seed is reserved
- **WHEN** a drawn world's seed or one of its episode seeds equals a seed of an earlier world set or stage
- **THEN** that draw is skipped and recorded, and the next draw in the fixed order takes its place

#### Scenario: A collision reaches a real run
- **WHEN** a real run's world list shares a world seed or an episode seed with an earlier set
- **THEN** the run refuses to start and names the seed

### Requirement: Worlds are selected without the candidate
The worlds of a confirmation read SHALL be chosen from offline measures and the reference stack's episodes only,
in a fixed order, before any episode of the candidate is played.

#### Scenario: Selection is frozen first
- **WHEN** the candidate's jobs are built
- **THEN** they are built from a selection file whose hash was recorded before any candidate episode ran

#### Scenario: Selection rows are not reading rows
- **WHEN** a size's reading is computed
- **THEN** no episode that decided a world's selection enters it, and the reference stack's reading rows come
  from episodes played after the selection was frozen

#### Scenario: A dropped world
- **WHEN** a drawn world is under-loaded, saturated for the reference stack, or the reference stack dies on it
- **THEN** it is dropped with its reason recorded, and the candidate never decides whether a world is kept

### Requirement: A confirmation read happens once
A confirmation set SHALL be read once per candidate through a ledger entry opened before the launch and closed
after it. Its worlds SHALL NOT become training, tuning or selection worlds afterwards.

#### Scenario: Second launch
- **WHEN** a real run is started for a candidate whose ledger entry on this set is already closed
- **THEN** the run refuses to start

#### Scenario: Later use of the set
- **WHEN** a later training or selection run lists a world of a closed confirmation set
- **THEN** that run refuses the world

### Requirement: Each size decides on its own
A confirmation read at several sizes SHALL give each size its own reading under the registered rule, and SHALL
read `confirmed` only if every size reads `parity` or `better`.

#### Scenario: One size falls short
- **WHEN** 12 producers read `better` and 42 producers read `short`
- **THEN** the overall reading is `confirmed_12_only`, and the result names the clause that failed at 42

### Requirement: The candidate is frozen and deployed
The read SHALL play registered checkpoints through the deployed path, with the same draw keys in every arm of a
world-episode.

#### Scenario: Checkpoint mismatch
- **WHEN** a checkpoint's hash differs from the registered one
- **THEN** the run refuses to start

#### Scenario: Arms see different demand
- **WHEN** two arms of one world-episode have different demand or shock digests
- **THEN** the run is marked `invalid` and gives no reading

### Requirement: Axis maps are reported and never decide
The gap by world-space axis SHALL be reported with the read. A cell where the candidate trails SHALL name a
target for diagnosis and SHALL NOT license training or change a reading.

#### Scenario: A deficit cell
- **WHEN** a registered cell of at least 4 worlds has a mean gap below its own floor
- **THEN** the result flags the cell and lists its worlds, and every size's reading is unchanged

### Requirement: A confirmation read changes no gate file
The read SHALL NOT change a roster, registry, champion or gate parameter file.

#### Scenario: Read completes
- **WHEN** the read finishes with any reading
- **THEN** the roster, registry, champion and gate parameter files have the hashes they had before the run
