# Spec Delta

## ADDED Requirements

### Requirement: A test file is run again only when something it depends on changed
The suite runner SHALL compute, per test file, a digest of its inputs (its own file, the package modules it imports
transitively, the data files and repository files those name, and the environment) and SHALL run a test file only
when that digest differs from the digest recorded when it last passed.

#### Scenario: A leaf module changes
- **WHEN** a commit changes a module that one test file imports
- **THEN** only that test file is listed as affected

#### Scenario: A core module changes
- **WHEN** a commit changes a module that most test files import
- **THEN** every such test file is listed as affected

### Requirement: Code is pushed and runs are launched only on a complete ledger
A push that carries code, and the launch of a worker run, SHALL require that every test file is green at the
commit: its present digest equals the digest in the ledger.

#### Scenario: A commit with an unplayed affected test
- **WHEN** the ledger is not complete at HEAD
- **THEN** the check exits non-zero and names the test files still to be played

### Requirement: Unconditional full runs guard the selection
An unconditional full run SHALL be made when the selector, a conftest, the dependency files or the Python version
change, before a gate set is frozen or a champion promoted, and at least every 20 code commits or 7 days. A test
file that fails in it although green by the ledger SHALL be reported as a selection miss and the dependency rule
corrected.

#### Scenario: A dependency the rule did not see
- **WHEN** a full run finds a failing test file that the ledger held green
- **THEN** the run exits with the miss named, and the rule is extended before the ledger is trusted again
