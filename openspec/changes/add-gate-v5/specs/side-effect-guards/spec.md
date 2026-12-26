## ADDED Requirements

### Requirement: No guard world far below the hindsight baseline
A side-effect parameter file MAY carry `worst_guard_world_margin`. Under it the clause `worst_guard_world` SHALL
fail when on any guard world the candidate's units after the warm-up, over the world's hindsight baseline, are
under the margin (0.90 in set v5). The clause `no_regression` on the cell's mean SHALL stand beside it. A file
without the field SHALL decide as before.

#### Scenario: A rare deep loss
- **WHEN** a candidate's guard cell averages 0.99 of the hindsight baseline and one of its guard worlds is at 0.60
- **THEN** `no_regression` passes, `worst_guard_world` fails, and the verdict is `reject`

#### Scenario: The sealed split
- **WHEN** `worst_guard_world` fails on the sealed split
- **THEN** the report gives the number of failing worlds and no world's name
