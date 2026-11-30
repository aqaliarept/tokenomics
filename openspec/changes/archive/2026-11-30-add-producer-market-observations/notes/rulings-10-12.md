# Rulings 10–12 and the event replay's acting order (2026-11-30)

Code only, all local; no worker. Words follow GLOSSARY.md, where the new terms are added in the same commit:
order slot, economy level / supplier level, own prices, averaged lowest accepted price, highest displaced price,
`entry_age`, `entry_unknown`, and the `slot` row in section 2.

## Ruling 10: own-order signals keyed by order slot
- **Order slot** = (role, product).
  - role `input`: one slot per recipe input of what the producer declares (its replenishment orders);
  - one slot per investment kind it is configured for (`restoration`, `upgrade`, `inventory_expansion`), with that
    kind's product.
  - It is what the fund turn lists.
- **Domain** (`domain/market_view.py`, `market_system.py`):
  - `MarketStructure.slots[pid]` is sorted by (product, role in `PRODUCT_ROLES` order);
  - the statistics are keyed by (buyer, role, product) at economy level and (buyer, role, product, supplier) at
    supplier level;
  - an order's role comes from `market_system.order_slot_role` (replenishment → `input`, else its investment kind).
  - View: `ProducerMarketView.slots: tuple[SlotMarket, ...]` (each with `role` and `product`) and `slot_row(role,
    product)`; `SupplierMarket` gained `role`.
  - Market prices (D2.3, ruling 12) stay per product and reach a slot through its product.
- **v5** (`train/m6_gnn.py`):
  - the `bought` block is now `slot`: one row per order slot, `V5_SLOT_COLS` = economy columns + role one-hot;
  - edges `slot_in` (input slot row → input row) and `sup_slot` (supplier row → slot row);
  - lists `slots` [(role, product)] and `suppliers` [(role, product, supplier)];
  - input rows carry the ("input", g) slot's columns;
  - a fund-turn request row carries its own slot's columns (`order_slot_role`).
- **SQL** (`market_observations.sql`):
  - inside the query the buyer key is `producer|role`, so every join on (buyer, product) keys by order slot, and
    market prices join through the product only;
  - the output long form gains a `slot` column: (episode_id, cycle, producer, level, slot, product, supplier, field,
    value), with levels `producer` / `declared` / `slot` / `supplier`;
  - the role comes from `order_placed.kind` (`replenishment` → `input`) and `detail` (the investment kind).
- **ADR-0067**: the order slot section, ruling 11's confirmed choices 1, 2 and 4–7 by number, choice 3 overruled,
  `unrouted` kept with its note.

## Ruling 12: two smoothed and from-below price signals
Both are per product at economy and supplier level, any buyer and any order kind; both read earlier cycles only.
- **Averaged lowest accepted price** (`accepted_low_avg`): α 0.3; it moves only in a cycle with an accepted bid and
  the first round sets it.
- **Highest displaced price** (`displaced_price`): last round's highest price displaced on price.
- Each is a held price (value, age since its round, known), on `SlotMarket` / `SupplierMarket`, in v5 (6 columns each
  in the economy and supplier rows) and in the SQL (rounds numbered per product, and per product and supplier; the
  average runs round by round with the domain's expression).

## The event replay's acting order (DIAGNOSTICS 44)
- `eval/events/replay.py` is not pinned: no v21–v36 `code_fingerprints` names it, and v34 / v35's `recording` and
  `analyses` lists do not include it. Branch taken: **fixed**.
- The event replay now plays the following in the order their rows were recorded, then any agent without a row in the
  system's order (`replay._acting_order`):
  - producers' commands;
  - fund-turn scores;
  - ordering commands;
  - accept-turn decisions.
- The env acts in sorted-id order, the system iterates configuration order; the two coincide in family worlds.

## Tests (each file alone, ≤ 1 core, run only when no other test was running)
- `tests/test_domain_market_view.py`: 25 passed (+1:
  `test_one_product_as_input_and_restoration_stays_two_slots`). The hand-checked chain now also checks ruling 12's
  values and that the unfunded upgrade order lands in the `upgrade` slot, not the input slot.
- `tests/test_event_market_parity.py`: 11 passed (+1: `test_one_product_bought_for_two_slots_stays_apart_in_view_and_query`).
  Parity covers ruling 12's fields, which are nonzero.
- `tests/test_m6_features_v5.py`: 7 passed (unchanged count; slot block, one-hot role, edges).
- `tests/test_event_replay.py`: +2 (`test_replay_acts_in_the_recorded_order_not_the_configuration_order[False]`,
  `[True]`); see the report for the count.
- No test removed.
- Added since the last full suite (48b4f9cc): +4 tests.
