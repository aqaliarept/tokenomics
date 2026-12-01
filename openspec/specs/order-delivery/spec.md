# order-delivery Specification

## Purpose
TBD - created by archiving change add-partial-delivery. Update Purpose after archive.

## Requirements

### Requirement: Under the partial-delivery rule a delivered part of an order counts
A world MAY set `partial_delivery` to `by_part`. Under it every sub-order of an order that its producer completes
SHALL be delivered in the cycle it completes and SHALL count in the delivered units, whatever happens to the
order's other parts. A sub-order SHALL still be accepted and made whole by its producer.

#### Scenario: One part of a split order fails
- **WHEN** an order is split into two sub-orders, one is completed and the other fails after acceptance
- **THEN** the completed part's units are delivered and counted, the order resolves as partly delivered, and the failed part's units are lost

#### Scenario: An input order is delivered in part
- **WHEN** one sub-order of a producing agent's input order completes while another is still open
- **THEN** the completed part's units enter the buyer's inventory in that cycle and are usable from the next cycle

### Requirement: Without the rule and without a split nothing changes
With `partial_delivery` unset every path SHALL be byte-identical to the all-or-nothing rule. Under `by_part` an
episode in which no order ever has more than one sub-order SHALL give the same episode row as under all-or-nothing.

#### Scenario: A stack that routes every order whole
- **WHEN** a stack that routes every order whole to one producer plays the same world-episode under both rules
- **THEN** the two episode rows are equal on every field but the timing fields

### Requirement: Delivered units and whole orders are both measured
An episode's record SHALL give the delivered consumer units, the consumer orders delivered in full, the consumer
orders delivered in part and the units of those parts. A reading SHALL name which measure decides.

#### Scenario: A read under the rule
- **WHEN** a read compares stacks under the partial-delivery rule
- **THEN** its tables show delivered units and orders delivered in full side by side, and its pre-registration names the deciding measure

### Requirement: Tokens stay a signal under partial delivery
Partial delivery SHALL NOT add a token balance that anyone carries between cycles. A part's tokens are burnt when
the part is accepted, as today.

#### Scenario: A partly delivered consumer order
- **WHEN** a consumer order resolves partly delivered
- **THEN** only the tokens of quantity that was never accepted return to the consumer, as for a rejected order today
