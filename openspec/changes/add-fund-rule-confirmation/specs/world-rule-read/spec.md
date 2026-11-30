# Spec Delta

## ADDED Requirements

### Requirement: A rule variant is confirmed at every gate size
A read that confirms a rule variant found by a diagnostic SHALL be pre-registered on fresh worlds at every size
the gate reads, SHALL decide on the deployed stack, and SHALL require that the reference stack is not harmed.
Its result SHALL state what adoption still needs and SHALL NOT adopt the rule.

#### Scenario: The variant gains at one size only
- **WHEN** the variant meets the registered line at one size and not at another
- **THEN** the reading names the size that confirmed and the one that did not, and is not reported as confirmed

#### Scenario: The variant is confirmed
- **WHEN** the variant meets the registered line at every size and the reference stack is not harmed
- **THEN** the result lists what adoption still needs (a decision record, the gate's reference re-screened
  under the rule, the stacks' rebuilding) and leaves every world set, registry and gate file as it was

### Requirement: Gate worlds in a rule read are development worlds only
A rule read that plays a gate registry's worlds SHALL play development worlds only, SHALL report them apart
from the fresh worlds, and SHALL NOT use them in a deciding reading.

#### Scenario: A sealed world is requested
- **WHEN** a job of a rule read names a sealed world
- **THEN** the run refuses to start
