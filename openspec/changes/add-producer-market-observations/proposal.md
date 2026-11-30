# Proposal: add-producer-market-observations

## Why

On 2026-11-30 the user decided what a producing agent must see to order within its means and to move prices
through the fund (`notes/user-decisions.md`): its budget; for each product it buys, last round's highest
accepted price and cut-off price, over the whole economy and per supplier; and, on the director's advice, which
the user accepted ("Отлично, добавляй"): demand derived through the recipes, the outcome of its own input
orders with the reason of a loss, the delivery delay of its inputs, and the tokens it received.

Each signal answers a diagnosed loss, and none of them is observable today:

- **Demand is not visible upstream.** `domain/producer_view.py` gives a producer the open consumer demand of
  its own products only, which is zero for an intermediate or raw producer. EXP-0141: the inputs a lost order
  missed could have been made in time in 73 to 82% of the input-timing class, and the leading part needs the
  demand to be visible at every recipe level.
- **Inputs arrive late and the buyer does not know why.** EXP-0142: `b2_not_delivered` (late) leads at TTL 3
  for every stack; the slow step is the intermediate supplier's acceptance. A producer's input rows carry no
  history of its own orders ("requestor-side replenishment EMAs are deferred").
- **Prices and budgets are invisible where the money is split.** EXP-0143: raw-input orders never funded 30 to
  51%; the learned producer sees the whole fund and its own cut-off price, not its budget and no supplier's
  price (ADR-0062 point 6). A split of a budget over orders cannot respond to prices it does not see.

## What Changes

- **A market view for the producing agent**, opt-in, built by the domain as pure statistics: budget and
  receipts; prices per bought product at economy and supplier level; derived demand and downstream stock per
  declared product; outcomes by reason group and delivery delay of the producer's own input orders.
- **A feature version `v5`** for the learned stack's producer and fund-turn inputs that carries the market
  view. Versions v2 to v4, every existing checkpoint and every pinned path stay byte-identical.
- **Parity with the event record:** every statistic equals the same quantity computed by a query over a
  recorded episode's events.
- **An informativeness report** from add-budget-first-fund-diagnostic's recorded events (how wide the price
  ranges are, how far derived demand leads the orders a supplier receives, where input orders are lost).
  Reported, not a gate: the user has decided the signals.

## Not in this change

No policy reads the new version, nothing is trained, no rule is adopted, no gate world, registry, roster,
champion or gate parameter file changes. Which stack is rebuilt on `v5`, under which fund mechanism and by
which learning method, goes to the user with the adoption record after add-budget-first-fund-diagnostic's
read. Shocks stay unobserved ahead of time, and an outage's reason stays hidden (ADR-0055, ADR-0061 D2).

## Impact

- New capability spec `producer-observations`.
- `domain/` (pure statistics and the view), `train/m6_gnn.py` (feature version), `eval/events/analyses/` (the
  parity query), decision record ADR-0067, Domain Language terms.
- No cloud compute; local code and tests only.
