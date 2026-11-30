# producer-observations Specification

## Purpose
TBD - created by archiving change add-producer-market-observations. Update Purpose after archive.

## Requirements

### Requirement: The market view is opt-in and leaves existing paths unchanged
The producing agent's market view SHALL exist only in a system built with it on. With it off, every episode
row, every existing feature version and every existing checkpoint's play SHALL be byte-identical to today's.

#### Scenario: A system built without the market view
- **WHEN** an episode is played by a system built without the market view
- **THEN** its row equals the row of today's code and no market statistic is kept

### Requirement: The market view respects the producing agent's information set
The market view of cycle t SHALL depend only on the producer's own state, on public state written before the
producing phase of cycle t and on statistics folded at the end of cycle t − 1. It SHALL NOT depend on another
agent's decision of cycle t, on a shock ahead of time or on hidden shock state.

#### Scenario: Another producer acts first
- **WHEN** the order in which producing agents act in a cycle is permuted, or another producer's command of that cycle changes
- **THEN** every producer's market view of that cycle is unchanged

#### Scenario: An input order is lost to an outage
- **WHEN** a producer's input order is rejected because its supplier is in an outage
- **THEN** the lost units are counted in the reason group `hidden` and no signal names the outage

### Requirement: Prices are observed per product at economy and supplier level
For every product a producing agent can order, the market view SHALL give last round's highest and lowest
accepted price in tokens per unit of product, over all suppliers declaring the product and per supplier, each
with its age, and each supplier's entry price for the product derived from its overall cut-off price.

#### Scenario: No bid for the product was accepted in the previous cycle
- **WHEN** a product had no accepted bid in the previous cycle but had one earlier
- **THEN** the earlier prices are held and their age says how many cycles ago they were set

### Requirement: Demand derived through the recipes is observed at every level
For every product a producing agent declares, the market view SHALL give the units of that product the open
consumer orders of the cycle take through the process sheets, the number of producers declaring it and the
units of it already downstream.

#### Scenario: An intermediate product with no consumer order of its own
- **WHEN** consumers order a product whose recipe takes an intermediate product
- **THEN** the intermediate product's derived demand is the ordered quantity times its content in that product

### Requirement: A producing agent observes the fate of its own orders
For every product a producing agent buys, the market view SHALL give, over all its orders and per supplier,
averages of the units ordered, funded, accepted, delivered and lost, the lost units by reason group, and the
delivery delay.

#### Scenario: An order loses its supplier's auction on price
- **WHEN** a producer's input order fits its supplier's capacity but is displaced by dearer bids
- **THEN** its units are counted as lost in the reason group `price` for that supplier at once, and at economy level when the order expires undelivered with that bid as its last failure

### Requirement: Budget and receipts are observed
The market view SHALL give the producer's budget of the cycle when the fund mechanism sets budgets before
orders, marked as known, and SHALL mark it unknown otherwise; it SHALL give the tokens the producer received
for accepted bids in the previous cycle and their average.

#### Scenario: Today's fund rule
- **WHEN** the system runs under a fund rule that sets budgets after the asks
- **THEN** the budget is marked unknown and reads zero

### Requirement: Every market statistic is reproducible from the event record
Every value of the market view SHALL equal the value a query over the same episode's recorded events computes.

#### Scenario: A statistic and the record disagree
- **WHEN** a market view value differs from the query's value on a recorded episode
- **THEN** the parity test fails and the statistic is not released
