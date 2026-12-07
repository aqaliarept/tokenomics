# Spec Delta

## Purpose

The accept turn lists a producer's bids, reservations and pending claims in a fixed number of slots. This
capability says how many, who sets the number, and how a bid or claim that falls past the slots is made visible.

## ADDED Requirements

### Requirement: The slot counts are a setting

The number of bid, reservation and pending-claim slots of the accept turn SHALL be a setting of the world set.
Unset, the counts SHALL be the ones every existing result was made with (64, 48, 48) and every existing path
SHALL be byte-identical.

#### Scenario: An existing world set
- **WHEN** a world that does not set the slot counts is played under producer turns
- **THEN** its rows equal the rows recorded before this change

#### Scenario: A world set with raised counts
- **WHEN** a world sets larger slot counts
- **THEN** the default accept policy still reproduces the plain auction's decisions for every list that fits the
  slots

### Requirement: A bid past the slots is counted, and a read names it

Every episode row played under producer turns SHALL carry the largest bid list of a producer-cycle and the number
of bids and claims that fell past the slots. A read SHALL report both per arm and size, and SHALL name any arm
whose count is above zero.

#### Scenario: A list longer than the slots
- **WHEN** a producer receives more bids in a cycle than there are bid slots
- **THEN** the episode's row counts the bids past the slots, and the read's record names the arm and the count

### Requirement: Slot counts are raised before a size decides

Before a read at 42 producers decides anything under producer turns, the slot counts SHALL be large enough that
no bid falls past them on the worlds it plays.

#### Scenario: A deciding read at 42 producers
- **WHEN** a read whose 42-producer cells decide is sized
- **THEN** its timing step shows a count of zero past the slots, or the counts are raised first
