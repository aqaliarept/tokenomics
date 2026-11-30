# ADR-0067: The producing agent's market view

Status: accepted as an opt-in observation (user decisions 2026-11-30, `openspec/changes/add-producer-market-observations/
notes/user-decisions.md`; change `add-producer-market-observations` task 1.1). Built in the domain and kept only by a
system built with it on. No policy reads it yet: feature version `v5` (task 1.2) carries it to the learned stack, and
which stack is rebuilt on it, and how it learns, is the user's decision in the adoption record.

## Context
A producing agent decides what to buy and how to split its budget over its asks, but its view
(`domain/producer_view.py`, ADR-0053) holds only its own state, the open consumer demand of its own products (zero for
an intermediate or raw producer), supplier-side EMAs and its own cut-off price. EXP-0141: the inputs a lost order
missed could have been made in time in 73-82% of the input-timing class, which needs demand visible upstream.
EXP-0142: late inputs lead the losses at TTL 3 and the buyer has no history of its own orders. EXP-0143 / EXP-0144:
the producer sees neither its budget nor any supplier's price, so a split of a budget over orders cannot respond to
prices. The user decided the signals (2026-11-30): the budget; per product it buys, last round's highest accepted and
cut-off price over the whole economy and per supplier; on the director's advice, derived demand, the outcome of its own
orders with the reason of a loss, the delivery delay and the tokens it received; a memory of rejections on price so it
can price higher.

## Decision

### What a producing agent may read (information set)
At its decision in cycle t (its command and its fund turn): (1) its own state; (2) public state written before the
producing phase of cycle t: the emission and the fund, the consumer orders, the consequences of shocks on capacity, the
budgets of a budget-first mechanism (ADR-0066), every producer's inventory, outstanding inbound and held cut-off price
as they stood at the start of the cycle; (3) statistics folded at the end of cycle t − 1. Never another agent's
decision of cycle t, a shock ahead of time or hidden shock state. The view is the same whatever the order in which
producing agents act (a leak test permutes it and changes other producers' same-cycle commands). Downstream stock is
taken at the start of the cycle because another producer's command of the cycle changes its outstanding inbound.

### The signals (`domain/market_view.py`, `ProducerMarketView`)
Prices are tokens per unit of product (a bid's or order's tokens / its quantity). EMAs use the telemetry's constant
α = 0.3, `α · this cycle + (1 − α) · previous`, from 0, folded every cycle (idle keys decay). A held value carries its
age in cycles (0 = set in the previous cycle) and a flag `known` (False = never set; value and age then read 0).

1. **Budget** (producer-wide): `fund` (this cycle's investment fund); `budget` and `budget_known` = True under a
   budget-first mechanism (`BudgetFirstSystem.producer_budget`, set at the start of the cycle); under today's rule no
   budget exists before the asks, so `budget` = 0 and `budget_known` = False; `budget_share` = budget / fund (0 when
   not known or the fund is 0). No "affordable quantity at cost" is derived: under a budget-first mechanism a configured
   cost is neither a cap nor a price (EXP-0144 / EXP-0145).
2. **Receipts** (producer-wide): `receipts` = tokens of the bids it accepted in cycle t − 1 (equal to its `funds`),
   and their EMA.
**Order slots (ruling 10).** The producer's own-order signals (signal 3's own prices, signals 5 and 6) are keyed by
order slot, not by product: one order slot per input product its recipes take (role `input`, its replenishment orders) and
one per investment kind it is configured for (`restoration`, `upgrade`, `inventory_expansion`, with that kind's
product), which is what the fund turn lists. A product bought both as an input and for an investment is two order slots: in
EXP-0144's worlds every producer's restoration and upgrade use the same product, and for a third of the producers an
input product is also an investment product; investment bids cleared at about 36 tokens per capacity unit and input
bids at about 2.7 at the same suppliers, so one key per product would mix prices 13 times apart. Market prices stay
per product (a supplier runs one auction whatever the kind) and reach an order slot through its product.

3. **Prices**, per product the producer can order (its product streams, ADR-0052: the recipe inputs of what it makes
   and the products its restoration, upgrade and inventory expansion require):
   - *economy level*: last round's highest and lowest accepted price for the product over all accepted bids of any
     order kind at any supplier (`PriceRange`; the round = the last cycle with an accepted bid for it); the lowest
     supplier entry price over its suppliers with a held cut-off price, and beside it `entry_unknown`, the number of
     its suppliers without one (no accepted bid yet). Those suppliers are left out of the minimum rather than read as
     0 (a supplier with no history is not free) or as unbounded; the count says how much of the market the minimum
     covers.
   - *supplier level*, per supplier (below): the supplier's last-round highest and lowest accepted price for the
     product; its **entry price** = its held cut-off price (tokens per capacity unit over all its products) × the
     capacity units one unit of the product takes, summed over all the recipe's capacity types. A supplier's capacity
     is shared by its products, so the product's own lowest accepted price can overstate what a bid needed. Beside it
     `entry_age` = cycles since the supplier last accepted any bid (its cut-off is held from then, for all its
     products).
   - *smoothed and from-below prices* (add-producer-market-observations ruling 12), per product at economy level and
     per (product, supplier): the **averaged lowest accepted price** (`accepted_low_avg`), an average (α 0.3) of
     each round's lowest accepted price, updated only in a cycle with an accepted bid and set by the first round; and
     the **highest displaced price** (`displaced_price`), last round's highest price displaced on price (any buyer).
     Each with its age (cycles since its last round) and a "none yet" flag; both read earlier cycles only. Why: a
     supplier's cut-off changes by a median factor of 2 from one cycle to the next (EXP-0145, addendum 2), so one
     held round is a weak forecast; the average smooths it and the displaced price brackets the threshold from below.
   - *own prices* (memory for pricing), **per order slot**: economy level, `own_order_price` = Σ tokens / Σ units of
     the order slot's orders funded in the last cycle it had one; supplier level, `own_routed_price` = the same over its sub-orders
     routed to that supplier. At both levels `own_lost_on_price` = the highest price among its bids displaced on price
     (`displaced`) in the last cycle it had one, and `own_accepted_price` = the lowest price among its accepted bids in
     the last cycle it had one; each held with its age. With the lost-on-price average (signal 5) and the market's
     cut-off they say how far below the threshold its bids were. The economy-level row is what the fund turn's request
     rows carry, each request through its own order slot (`ProducerMarketView.slot_row(role, product)`; the columns are added
     in feature version `v5`).
4. **Derived demand**, per declared product x: `derived_demand(x)` = Σ_f open(f) × content(x, f), with open(f) the
   unresolved quantity of open consumer orders for f (today's `open_demand_qty` source) and content(x, f) the units of
   x one unit of f takes: the sum over simple recipe paths f → … → x of the product of input quantities, content(x, x)
   = 1; a product already on the path is neither counted nor expanded again, so a circular recipe ends. For a consumer
   product without downstream use it equals `open_demand_qty`. Beside it: `declarers(x)` and `downstream_stock(x)` =
   Σ over producers q and products h of (inventory_q(h) + outstanding_inbound_q(h)) × content(x, h): x held by its
   buyers, embodied in products held, and in flight. It is the economy's need, not the producer's share.
5. **Outcomes of its own orders** (replenishment and investment orders), per order slot, at two levels (the order
   slot, and (order slot, supplier)):
   - *economy level follows the order*: EMAs of units ordered (orders placed), funded (placed and funded), accepted
     (its bids cleared an auction), delivered (orders delivered, whole) and lost. Orders are delivered whole
     (ADR-0025), so an order resolved undelivered is lost whole, in the reason group of its last rejected or failed
     bid: ordered = delivered + lost + still open.
   - *supplier level follows the bid*: units routed to the supplier, accepted there, completed there, and rejected or
     failed there by group, counted when it happens. A unit displaced at one supplier and delivered by another is lost
     at the first supplier and not lost at economy level; the economy level is not the sum of the supplier levels.
   - Reason groups: `price` ← displaced; `capacity` ← no_fit, dropped; `late` ← ttl; `declined` ← declined (and any
     reason an acceptance policy gives, ADR-0061); `unfunded` ← expired without funding (economy only); `unrouted` ←
     funded, but expired with no failing bid because no ordering agent routed it (economy only); `hidden` ← an outage.
     The outage's reason is never stored or exposed (ADR-0055, ADR-0061 D2: the routing agent sees `None` for it).
   - The routing tracer (`eval/routing_trace.py`) counts differently: a lost order's units are quantity −
     completed_qty under its last reason, and the completed part of a rejected order is "wasted". Here the buyer's
     view counts the whole order lost, since none of it reached its stock.
6. **Delivery delay**, same two levels: the unit-weighted mean of the cycles a delivery took, over the cycle's
   deliveries, averaged with α = 0.3. Economy level: from the order's placement to its delivery (whole orders).
   Supplier level: from the sub-order's routing (`Bid.routed_cycle`) to its completion there, so a supplier is not
   charged for the cycles an earlier supplier lost the units. The first
   delivery sets it, it changes only in a cycle with a delivery and is held otherwise; `delivered_any` marks "none
   yet". It does not start at 0, which would read as instant delivery.

**Supplier rows** are exactly the producers the buyer's ordering agent may route the product to under the domain's
eligibility rule (ADR-0028: a producer is eligible iff it lists the product in `produces`; `ordering_agent._eligible`).
The rule does not exclude the buyer, so the buyer has a row for itself when it declares the product.

### Where it lives
- `domain/market_view.py`: the data classes, the static structure (`MarketStructure`), the statistics
  (`MarketStatistics`). Pure: no IO, numpy, logging or randomness.
- `domain/market_system.py`: `MarketViewSystem(System)` and its compositions `RecordingMarketViewSystem`,
  `BudgetFirstMarketViewSystem`, `RecordingBudgetFirstMarketViewSystem` (MarketViewSystem first in the MRO, every
  override calling `super()` unchanged), built by `build_market_system(...)`, which picks the class as `build_system`
  does. `build_system` is fingerprinted by pre-registrations v35 / v36 and `System` by v32-v34, so neither is edited:
  a separate builder (ruling 1). The env reaches it through a wrapped env builder, `eval/market_env.py`
  (`enable_market_view` / `with_market_view`: the env's `reset` swaps `env.aec_env.build_system` for the call only);
  no env code is edited. `market_view(pid)` is readable in both phases of a cycle (command, fund turn, accept turn).
- Features: version `v5` in `train/m6_gnn.py` (`producer_features_v5`, `fund_features_v5`, `features_for`), v4 plus
  the view's producer-wide, product and input columns, a `slot` row per order slot (role one-hot), a `supplier` row
  per (order slot, supplier) with edges `sup_slot` to its order slot's row (and `slot_in` from an input order slot to
  its input row), and each request's order-slot economy columns and the budget on the fund turn's request rows. Selected explicitly; `LATEST_FEATURES` stays v4 and no model is built on it yet.
- Parity: `eval/events/analyses/market_observations.sql` computes every value of the view at every played cycle
  from the recorded flows; `tests/test_event_market_parity.py` proves it equal, and an event replay rebuilds the views.
- `ProducerEntityView.market: ProducerMarketView | None = None` (additive); a market system's `producer_entity_view`
  fills it, every other system leaves it None.
- The statistics need the tokens of accepted and displaced bids, which `CycleResult.bid_outcomes` does not carry. Each
  producer's `produce` is wrapped per instance by a `ProductionTap` that passes its `ProductionResult` to the system and
  returns it unchanged. A deep copy maps the tap to the copy's agent and buffer (DIAGNOSTICS 22).
- The event record: `domain/recording.py` is hashed whole by v34 / v35, so the new attributes are listed in
  `market_system.MARKET_VIEW_COVERAGE` (as `BUDGET_FIRST_COVERAGE` does), every statistic excluded from the snapshot as
  derived from recorded flows; task 1.3's parity query proves it.
- **Several capacity types per producer** are planned (the user, 2026-11-30): nothing here assumes one. The entry
  price uses a recipe's capacity units over all its types; prices are keyed by product and supplier, outcomes and own
  prices by order slot and supplier, never by a producer's single capacity type.
- The flat PettingZoo observation (`env/encode.py`) is not extended: no current stack reads it for the producing
  agent's M6 decisions.

## Consequences
- With the market view off every path is today's code (GOLDEN rows, producer turns, the acceptance rule); with it on,
  no episode changes (tests/test_domain_market_view.py).
- Choices the director confirmed (ruling 11):
  1. The supplier-level delay starts at the bid's routing cycle, the economy level at the order's placement.
  2. Several own orders of an order slot in one cycle give own price = Σ tokens / Σ units (several sub-orders at a supplier
     the same).
  4. "The last failing bid" of an order is the last rejected or failed bid in `CycleResult.bid_outcomes` order (the
     producers' order within a cycle, a reservation swept with its order last), as the routing tracer reads it.
  5. On the producer-turn path (ADR-0062) a bid the accept turn declines that would not have fitted is labelled
     `displaced` by the domain, so it counts as `price`, not `declined`; with today's default turn policies no bid is
     declined at all, so `declined` appears only with a learned accept head or an acceptance rule.
  6. `lowest_entry_price` is taken over the suppliers with a price history, `entry_unknown` beside it.
  7. Within one cycle the highest displaced price and the lowest accepted price are kept.
  - Choice 3 (one key per product) was overruled by ruling 10: the key is the order slot (above).
  - `unrouted` stays a group although the domain's API cannot produce it while every ordering agent is called: a
    driver that skips an ordering agent, or a future routing policy that may route part of an order, can.
- The event replay used to play producers in configuration order while the env acts in sorted-id order. The two
  coincide only when the ids sort in configuration order: in family worlds of 12 producers, not at 42 producers
  (two-digit indices: `p0_10` sorts before `p0_2`) and not in the parity test's hand-built world. Every event replay of
  a 42-producer episode would have diverged; none had run. The event replay now follows the recorded rows' order
  (DIAGNOSTICS 44).
- Not settled here, for the adoption record:
  - A new column helps only a policy that learns to use it. Today's teachers do not read the market view, and EXP-0138
    found no reproducible gradient on delivered units for input buying. The rebuild has to name how the stack learns
    from it (a teacher that reads it, or a learning signal other than delivered units).
  - An order's tokens are fixed when it is funded, so a rejected order still open cannot be given more. The price
    memory raises the price of the producer's next orders. Whether a producer may add tokens to an open order is a
    world rule for the user.
  - The auction prices a bid over the sum of its capacity units across types; with multi-type producers the cut-off
    does not say which type binds. To revisit with the multi-type change (price on the binding type, or a cut-off per
    type).
  - Derived demand counts the unresolved part of consumer orders: an accepted composite still waiting for inputs
    no longer counts, although its inputs are still needed. Downstream stock and the producer's own outcomes stand
    beside it.
- Pre-registrations v21-v36 hold unchanged.
