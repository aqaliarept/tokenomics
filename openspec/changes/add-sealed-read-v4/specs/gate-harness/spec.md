## ADDED Requirements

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
