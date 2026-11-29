# Spec Delta

## Purpose

Defines how raw simulator events are recorded, proved complete, stored and analysed, so that a new measurement
on already-played episodes needs no repeated simulation.

## ADDED Requirements

### Requirement: The domain returns its events and writes nothing
The domain SHALL return a per-cycle event record as data when recording is requested, and SHALL perform no
IO, logging or randomness for it. With recording off, every path SHALL be byte-identical to the path without
the feature.

#### Scenario: Recording is off
- **WHEN** an episode is played without event recording
- **THEN** no event is built and the episode row equals the row produced before the feature existed

#### Scenario: A search fork copies a recording system
- **WHEN** a recording system is deep-copied and the copy is stepped
- **THEN** the live system's event record is unchanged

### Requirement: Recording changes no episode
An episode played with recording on SHALL equal the same episode played with recording off on every field
except timing fields, on every production path.

#### Scenario: A recorded row differs from its reference
- **WHEN** a recorded episode row differs from its reference row in a non-timing field
- **THEN** the run is invalid and no dataset is sealed

### Requirement: The record holds the whole state every cycle
The record SHALL include a snapshot of the simulator's state at the end of every played cycle. Every mutable
attribute of the simulator's state SHALL be either in the snapshot or on an exclusion list with a reason, and
a test SHALL enforce it.

#### Scenario: A new state attribute is added to the domain
- **WHEN** a mutable attribute exists that is neither recorded nor excluded with a reason
- **THEN** the coverage test fails and names the attribute

### Requirement: An episode replays from its recorded decisions
Every recorded episode SHALL carry the agents' decoded decisions, and playing those decisions with scripted
policies SHALL reproduce the recorded events exactly, without a network.

#### Scenario: A needed field is missing from the schema
- **WHEN** an analysis needs a field the stored events do not carry
- **THEN** the episode is replayed from its recorded decisions, and no policy is run

### Requirement: Datasets are immutable and pinned by a manifest
An event dataset SHALL be written once and sealed by a manifest listing every file with its SHA-256, row count
and size, the schema version, the engine version, the source commit and the host architecture. The manifest
SHALL be kept in the experiment record. A sealed dataset SHALL NOT be overwritten or deleted by an agent.

#### Scenario: A file differs from the manifest
- **WHEN** a stored file's hash differs from the manifest
- **THEN** every result computed from the dataset is invalid until the dataset is rebuilt

### Requirement: Analyses read only the store
An analysis SHALL read only a sealed dataset, never a live simulator. It SHALL replace an existing observer
only after its output equals the observer's on the same episodes.

#### Scenario: A ported analysis disagrees with its observer
- **WHEN** an analysis and the observer it ports differ on any cell of the same episodes
- **THEN** the observer stays the source of that table and the difference is diagnosed

### Requirement: Results from the store are reproducible
A result computed from the store SHALL record the query's hash, the manifest's hash, the engine version and
the host architecture. A deciding number SHALL be computed with integer or decimal arithmetic, or with a float
sum in a fixed order.

#### Scenario: A result is recomputed
- **WHEN** the same query runs on the same manifest with the same engine version
- **THEN** the result is equal byte for byte

### Requirement: Storage credentials stay out of every record
Storage credentials SHALL NOT appear in the repository, an experiment directory, a log, a query text or a
process argument.

#### Scenario: A worker needs the bucket
- **WHEN** a worker reads or writes a dataset
- **THEN** it receives the credentials as a file readable only by its owner, and the file is gone with the worker
