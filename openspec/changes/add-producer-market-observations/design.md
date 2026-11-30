# Design: add-producer-market-observations

## Context

- `domain/producer_view.py`: `ProducerEntityView` = globals (own cut-off price, inventory, inbound, running
  investments), capacity rows, product rows (open consumer demand of the product, supplier-side EMAs,
  makeability), input rows (inventory, inbound, blocked, downstream pressure from the producer's own products).
  `_open_consumer_qty` counts consumer orders only.
- `domain/telemetry.py`: `EconomyTelemetry`, EMAs keyed by (producer, product), folded in `complete_cycle`
  (routed, accepted, completed, rejected, failed, completion latency). No price series.
- `domain/orderer_view.py`: `SubOrderOutcome` (accepted / declined / completed / failed, with a reason; the
  reason is `None` when it would reveal an outage) reaches the routing agent the next cycle (ADR-0061 D2).
  Reasons: `no_fit`, `displaced`, `declined`, `dropped`, `ttl` (`outage` hidden).
- `train/m6_gnn.py`: `producer_features(view, ctx, version)` with versions v2 to v4 (`LATEST_FEATURES` v4);
  `ProducerContext.investment_fund` is the whole fund. The fund turn reads the producer's own requests and its
  stage-1 budget (ADR-0062 point 6).
- `domain/budget_first.py` (add-budget-first-fund-diagnostic, ADR-0066): `BudgetFirstSystem.producer_budget(pid)`
  is known at the start of the cycle; `RecordingBudgetFirstSystem` composes it with the event record.
- The event record (ADR-0065) holds every bid with product, quantity, tokens and outcome, every order placed
  and every delivery.

## D1. Information set

A producing agent's decision in cycle t (its command and its fund turn) may read:

1. its own state;
2. public state written before the producing phase of cycle t: the emission, the consumer orders, the
   consequences of shocks on capacity, the budgets of a budget-first mechanism, every producer's inventory and
   inbound as they stood at the start of the cycle;
3. statistics folded at the end of cycle t − 1.

It SHALL NOT read another agent's decision of cycle t, a shock ahead of time, or hidden shock state: a loss
whose reason is hidden from the routing agent today (an outage) stays in the group `hidden`. The market view of
every producer is the same whatever the order in which producing agents act in the cycle; a leak test permutes
that order.

## D2. The signals

Prices are in tokens per unit of product (a bid's tokens / its quantity). "Last round" for a price is the last
cycle with an accepted bid for that product at that level; the value is held, as a cut-off price is today,
with its age in cycles beside it (0 = previous cycle) and a flag when there has never been one. EMAs use the
telemetry's constant (0.3).

1. **Budget** (producer-wide). `budget` = the producer's budget of this cycle and `budget_known` = 1 under a
   budget-first mechanism; `budget_known` = 0 and `budget` = 0 under today's rule, where a budget does not exist
   before the asks. `budget_share` = budget / fund.
2. **Receipts** (producer-wide). Tokens of the bids the producer accepted in cycle t − 1 and their EMA.
3. **Prices of every product the producer can order** (its recipe inputs and the products its three investment
   kinds require), at two levels:
   - *economy:* over all suppliers declaring the product, last round's highest accepted price and lowest
     accepted price (the product's cut-off), and the lowest supplier entry price (below);
   - *supplier:* per declaring supplier, last round's highest and lowest accepted price for the product, and
     the supplier's **entry price** for it = its overall cut-off price (tokens per capacity unit, all its
     products) × the capacity units one unit of the product takes. A supplier's capacity is shared by its
     products, so a product's own lowest accepted price can overstate what a bid needed.
4. **Derived demand** (per declared product x). `derived_demand(x)` = Σ over products f with open consumer
   orders of open quantity(f) × content(x, f), where content(x, f) = units of x one unit of f takes through the
   process sheets (content(x, x) = 1; a product already on the path is not expanded again, so a circular recipe
   ends). For a consumer product without downstream use it equals today's `open_demand_qty`. Beside it:
   the number of producers declaring x, and `downstream_stock(x)` = units of x already below it: x held as an
   input by its buyers, x embodied in products held in any inventory, and x in flight to a buyer (inbound).
   Derived demand is the economy's, not the producer's share: orders may go to any declarer.
5. **Outcomes of the producer's own orders for products it buys** (per bought product, at both levels: all its
   orders, and per supplier they were routed to). EMAs of units ordered, funded, accepted, delivered and lost;
   lost units by reason group: `price` (`displaced`), `capacity` (`no_fit`, `dropped`), `late` (`ttl`),
   `declined`, `unfunded` (the order expired without funding; economy level only), `hidden` (reason withheld).
6. **Delivery delay** (same two levels). EMA, weighted by units, of the cycles from an order's placement to
   its delivery; a flag when nothing has been delivered yet.

## D3. Where it lives

- **Domain, pure.** The price series, the requestor-side outcome and delay series and the receipts are
  statistics folded in `complete_cycle`; derived demand, downstream stock and entry prices are functions of the
  state at the start of the cycle. No IO, numpy, logging or randomness. They exist only in a system built with
  the market view on (`build_system(..., market_view=True)`), composed with the recording and budget-first
  systems as `RecordingBudgetFirstSystem` composes those two. With it off no statistic is kept and every path
  is byte-identical. No code a pre-registration with data pins is edited (v27 to v33, and v35 once it has
  data); if a pinned function would need an edit, stop and ask the director.
- **The view.** `ProducerEntityView.market: ProducerMarketView | None = None` (additive): producer-wide
  scalars, one entry per declared product, one per bought product, and supplier rows keyed by (bought product,
  supplier).
- **The event record.** Every new mutable attribute is listed in `recording.SNAPSHOT_COVERAGE` as recorded or
  excluded with a reason; a replay of a recorded episode rebuilds the same market view.
- **Features.** `train/m6_gnn.py` gains version `v5` = v4 plus the market view: producer-wide, product and
  input columns, a supplier row set with its edges to the bought product, and the bought product's prices and
  the budget on the fund turn's request rows. Selected explicitly; `LATEST_FEATURES` stays v4 until a stack is
  rebuilt, so v2 to v4 arrays, every existing checkpoint and every pinned job path are byte-identical. Token
  and price columns use the same log scaling as the existing token columns.
- The flat PettingZoo observation (`env/encode.py`) is not extended: no current stack reads it for the
  producing agent's M6 decisions. The decision record says so.

## D4. Verification

1. Market view off: episode rows equal today's on the plain auction, the acceptance rule and the producer-turn
   path, shocks on; every pin test passes; EXP-0126's and EXP-0110's checkpoints play a horizon-12 episode
   unchanged.
2. Each signal of D2 on hand-built cases (a three-step chain, two suppliers of one product, a held price with
   its age, a never-priced product, an unfunded order, an outage whose loss reads `hidden`).
3. **Parity with the event record:** on recorded dry-run episodes (horizon 12, 12 producers, plain auction and
   producer turns, today's rule and `spend_cutoff`), every value of the market view at every cycle equals the
   value `eval/events/analyses/market_observations.sql` computes from the events.
4. Leak tests: the view does not change when another producer's command of the same cycle changes or the
   acting order is permuted; a deep-copied system stepped apart leaves the live statistics unchanged.
5. Size and cost: `v5` feature arrays are finite at 42 producers; seconds per episode with the view on against
   off, at 12 and 42 producers on a horizon-12 episode, reported.

## D5. Informativeness report (director, after add-budget-first-fund-diagnostic's read)

From that read's recorded dataset, by queries, per mechanism, size and chain level: the ratio of highest to
lowest accepted price per product at both levels and how often the supplier entry price is below the product's
own cut-off; how well derived demand at cycle t predicts the units an intermediate or raw producer is asked for
at t, t + 1 and t + 2, against its own EMA; lost input units by reason group; the delivery delay; receipts
against the next budget. Written as an addendum to that experiment's `RESULT.md`. Reported: it shapes the
rebuild proposal, it does not remove a signal the user decided.

## D6. What this change does not settle

A new column helps only a policy that learns to use it. Imitating today's teachers cannot teach the new
columns, because the teachers do not read them, and EXP-0138 found no reproducible gradient on delivered units
for input buying. The adoption record therefore has to name, for the user, how the rebuilt stack learns from
the market view (a teacher that reads it, or a learning signal other than delivered units).

## Rulings (director, 2026-11-30, on the implementer's note `notes/1.1.md`)

Where a ruling differs from the text above, the ruling holds.

1. **A separate builder.** `build_system` is fingerprinted by v35, which has data, so D3's
   `build_system(..., market_view=True)` is replaced by `domain/market_system.py: build_market_system(...)`,
   which picks the class as `build_system` does and adds the market view; a test proves both builders make the
   same consumers. The env reaches it the way a recording reaches `record_events` (a wrapped env builder,
   designed in task 1.2), with no pinned env code edited.
2. **Coverage beside the pinned module.** `domain/recording.py` is hashed whole by v34 and v35, so the new
   attributes are listed in a `MARKET_VIEW_COVERAGE` in the new module with a coverage test, as
   `BUDGET_FIRST_COVERAGE` does. Every statistic is excluded from the snapshot as derived from recorded flows;
   task 1.3's parity is what proves it.
3. **A seventh reason group `unrouted`** (economy level only): a funded order no ordering agent routed before
   it expired.
4. **Economy level follows the order, supplier level follows the bid.**
   - Economy level: an order resolved undelivered is lost whole (orders are delivered whole), in the group of
     its last failing bid; ordered = delivered + lost + still open.
   - Supplier level: units routed to the supplier, accepted, completed there, and rejected or failed there by
     group, counted when it happens. A unit displaced at one supplier and delivered by another is lost at the
     first supplier and not lost at economy level.
   - The economy level is not the sum of the supplier levels.
5. **Delay average:** the first delivery sets it; it changes only in a cycle with a delivery and is held
   otherwise; the flag marks "none yet". It does not start at 0, which would read as instant delivery.
6. **Supplier rows:** exactly the producers the buyer's ordering agent may route that product to under the
   domain's eligibility rule; the buyer itself only if its own order may be routed to it.
7. **Prices (D2.3, when unblocked)** take the accepted bids' tokens from the suppliers' bid lists before the
   cycle completes. Added by the director after EXP-0144: beside the market prices, the producer's own last
   price for the product (tokens per unit its orders carried), so it can place itself against the cut-off.
   EXP-0144 showed why: a configured cost is not a price once budgets are spent whole.

8. **Memory for pricing (the user, 2026-11-30: the agent must remember a rejection so it can price higher).**
   The memory is carried by statistics in the market view, not by a recurrent network, so every value can be
   checked against the event record. Per bought product, at economy and supplier level, beside ruling 7's own
   last price: the price of the producer's most recent bid lost on price (group `price`) and of its most recent
   accepted bid, each in tokens per unit of product with its age in cycles and a flag when there is none. With
   the lost-on-price average of D2.5 and the market's cut-off they tell the agent how far below the threshold
   it was. These columns also go on the fund turn's request rows, where the split of the budget is decided.
   They belong to the price signals (D2.3) and wait with them.
   - Not settled here, for the adoption record: today an order's tokens are fixed when it is funded, so a
     rejected order that is still open cannot be given more; the memory raises the price of the producer's next
     orders. Whether a producer may add tokens to an open order is a world rule for the user.

9. **Several capacity types per producer are coming (the user, 2026-11-30; timing open).** Every recorded world
   has one type per producer and per recipe, but nothing in the market view or in `v5` may assume it: the entry
   price uses the recipe's capacity units over all its types, prices and outcomes are keyed by product and
   supplier, never by a producer's single type, and D4.2's hand-built cases include a producer with two
   capacity types and a recipe that takes both.

10. **Own-order signals are keyed by order slot, not by product (director, 2026-11-30, on the implementer's
    choice 3).** A slot is what the fund turn already lists: one per input product (replenishment orders) and one
    per investment kind (restoration, upgrade, inventory expansion). Outcomes (D2.5), delay (D2.6), the own last
    price (ruling 7) and the price memory (ruling 8) are kept per slot, at economy level and per (slot, supplier).
    Market prices (D2.3) stay per product, because a supplier runs one auction whatever the kind, and are joined to
    a slot through its product. Checked on EXP-0144's 144 recorded worlds: every producer's restoration and
    upgrade use the same product, and for a third of the producers (384 of 1,152 at 12 producers, 672 of 2,016 at
    42) an input product is also its investment product. Under the mechanism an investment bid was accepted at
    about 36 tokens per capacity unit and an input bid at about 2.7 at the same raw suppliers (EXP-0144), so one
    key per product would mix prices 13 times apart and corrupt the memory of the last rejected and accepted
    price.
11. **The implementer's other choices are confirmed** (ADR-0067 names each): the supplier-level delay starts at
    the bid's routing cycle and the economy level at the order's placement; several own orders of a slot in one
    cycle give own price = Σ tokens / Σ units; the order's last failing bid is the last in `bid_outcomes` order;
    a turn-declined bid the domain labels `displaced` counts as `price`; `lowest_entry_price` is taken over
    suppliers with a price history, with the count of eligible suppliers still unknown beside it; within one
    cycle the highest displaced and the lowest accepted price are kept. `unrouted` stays as a group although the
    domain's API cannot produce it while every ordering agent is called.

12. **Smoothed and from-below price signals (director, 2026-11-30, from the events of EXP-0145, addendum 2 of its
    RESULT.md).** A supplier's cut-off changes by a median factor of 2 from one cycle to the next and stays
    within ±25% in 18% of the cases, so a held last value with its age is a weak signal. Added per product at
    economy level and per (product, supplier): an average (α 0.3, updated only in a cycle with an accepted bid) of
    the lowest accepted price, and last round's highest price that lost on price (`displaced`) with its age and a
    "none yet" flag. Both read earlier cycles only. They join the price signals of D2.3 and the parity query.

13. **An order outside every order slot is an error under the view (director, 2026-11-30, on the re-review of
    98bd37dd).** The domain accepts an input order for any product (`ProducingAgent` does not check it against the
    recipe); the market view shows only the producer's order slots, so it raises instead of dropping the order
    silently. Accepted. No policy places such an order today (the env's action decode names recipe inputs only).
    Condition for the rebuild: the first policy that reads `v5` comes with a test that its action space can name no
    product outside the producer's order slots.
14. **The user's direction for order lifetimes (2026-11-30; not part of this change):** the TTL becomes a parameter
    of the producing agent's order, chosen per order (`/srv/research/tokenomics/docs/world-assumptions.md`,
    "Direction set by the user", point 4). An order slot's signals then mix orders of different lifetimes; the
    rebuild proposal says whether a slot's statistics are kept per lifetime.

## Risks

- **Three opt-in systems compose** (recording, budget-first, market view). Folding them into `System` voids the
  pre-registrations that pin it and is an adoption decision.
- **Supplier rows at 42 producers** widen the input and slow the feature build; D4.5 measures it.
- **Derived demand counts the economy's need**, not one producer's share, and ignores which declarer will be
  chosen; the declarer count and downstream stock are given beside it.
