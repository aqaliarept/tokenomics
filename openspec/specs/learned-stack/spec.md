# learned-stack Specification

## Purpose
TBD - created by archiving change rebuild-learned-stack. Update Purpose after archive.

## Requirements

### Requirement: The deployed learned stack contains no hand-written policy
Every decision of the deployed learned stack (investment gates, input buying, the fund turn, the accept turn, the
routing and split of orders) SHALL come from a trained network. A hand-written optimiser MAY label decisions for
training and MAY be played as a stack to measure it; it SHALL NOT run in the deployed stack.

#### Scenario: The visible-demand planner as a teacher
- **WHEN** the visible-demand planner labels the states a learning stack reaches
- **THEN** the trained stack is evaluated without the planner, and every table that shows the planner's own play names it as a teacher

### Requirement: A stage runs only after the check before it
Each stage of the rebuild SHALL have a reading frozen in a pre-registration before its run. A stage SHALL NOT start
while the check before it has not passed, and a failed check SHALL be diagnosed with evidence and recorded before
another step is proposed.

#### Scenario: The teacher does not beat the reference
- **WHEN** the teacher read is `teacher_level` or `teacher_short`
- **THEN** no imitation of the teacher is trained, and the cause is diagnosed against the hindsight plan ceiling's chain

#### Scenario: No reproducible gradient for the accept turn
- **WHEN** the signal check of the acceptance term is not `reproducible`
- **THEN** the accept turn is not trained by RL and the result is reported

### Requirement: Training, validation and gate worlds are disjoint
Training draws SHALL exclude every reserved seed. The validation worlds SHALL come from streams of their own,
reserved against training, and SHALL be the only worlds a stage check reads. The gate's worlds SHALL NOT be trained
on and SHALL be read only by the gate's report.

#### Scenario: A training draw collides with a reserved seed
- **WHEN** a training draw would use a world or episode seed of the validation list or of any reserved source
- **THEN** the draw is refused

### Requirement: The hindsight plan ceiling is an upper reference
The hindsight plan ceiling SHALL be reported as an upper reference that uses the future demand and the shocks,
never as a policy's result or a training target. A ceiling run SHALL be invalid when a bound is below the units of
any stack played on the same episode, when its chain does not nest, or when a program is not solved to optimality.

#### Scenario: A played stack delivers more than the ceiling
- **WHEN** any played stack's units on an episode exceed that episode's ceiling beyond the tolerance
- **THEN** the run is invalid and no reading is written

### Requirement: The acceptance term is a training signal, not a token rule
The acceptance term (units of accepted bids delivered within the order's lifetime, minus c times the units of
accepted bids that fail) SHALL live in the training code. It SHALL NOT change the domain, the tokens or any gate
measure, and its weight c SHALL be fixed before the first training run that uses it.

#### Scenario: A stack trained with the term is measured
- **WHEN** a stack trained with the acceptance term is read
- **THEN** the reading uses delivered units and the guards, and the term does not appear among the deciding measures

### Requirement: Success is parity first and the gate last
A rebuilt stack SHALL be reported as reaching parity only when it is not below the reference members on the
validation worlds beyond the noise floor with no guard worse. It SHALL be reported as passing only on the frozen
gate's verdict.

#### Scenario: A stack ahead on the validation worlds
- **WHEN** a rebuilt stack reads `better` on the validation worlds
- **THEN** it is a candidate for the gate's development report, not a passed stack
