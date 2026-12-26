## ADDED Requirements

### Requirement: Gate set v5 holds room above the champion and a guard sample of the world space
Gate set v5 SHALL hold set v4.1's worlds, gate worlds of family `room` kept because the best of the champion and
two hand-written members fills under the saturation line after the warm-up, and guard worlds of family `wide`
kept from the whole world space because a hand-written member fills 0.95 or more. The champion SHALL play as a
member of roster v5 and enter the hindsight baseline; the teacher SHALL stay out of the roster.

#### Scenario: A new stack on a room world
- **WHEN** a candidate is read on a `room` world where the champion delivers more units than every hand-written
  member
- **THEN** the hindsight baseline of that world-episode is the champion's units, and the margin and
  `no_losing_world` clauses are read against it

#### Scenario: Earlier sets
- **WHEN** a report of set v1 to v4.1 is recomputed
- **THEN** its verdict is byte-identical
