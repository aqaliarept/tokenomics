## ADDED Requirements

### Requirement: A champion iteration starts from a headroom map of the champion
Before a new stack is trained against a champion, the champion SHALL be played on a sample of the world space
under the champion's world rules, and the worlds where it leaves room after the warm-up SHALL be named with what
loses the units there, from the recorded events. The iteration's training and gate worlds SHALL come from a region
the map names.

#### Scenario: The champion fills the sampled worlds
- **WHEN** fewer than 10% of the sampled worlds at a size are worlds where the champion fills under 0.95 of the
  orders placed after the warm-up
- **THEN** the map reads `room_thin` at that size and no training is started on it before the user decides where
  the iteration looks for room

#### Scenario: The champion leaves room
- **WHEN** at least 10% of the sampled worlds at a size are such worlds
- **THEN** the map reads `room_exists`, names the region by the levers and the leading loss by reason, and the
  gate-world question goes to the user with the map
