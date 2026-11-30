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

## Risks

- **Three opt-in systems compose** (recording, budget-first, market view). Folding them into `System` voids the
  pre-registrations that pin it and is an adoption decision.
- **Supplier rows at 42 producers** widen the input and slow the feature build; D4.5 measures it.
- **Derived demand counts the economy's need**, not one producer's share, and ignores which declarer will be
  chosen; the declarer count and downstream stock are given beside it.
