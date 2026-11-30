# Design: add-partial-delivery

Sources: the user's decisions (`notes/user-decisions.md`), ADR-0069, EXP-0146 RESULT.md addendum 2, DIAGNOSTICS 45.

## D1. The rule

A world setting `Configuration.partial_delivery` (`partialDelivery` in a world file). Unset is today's
all-or-nothing rule: every path byte-identical, the setting left out of digests and fingerprints (as
`fund_mechanism`). The one value is `by_part`. It composes with `fund_rule`, `fund_mechanism`, the event record and
the market view.

Under `by_part`:

1. **A sub-order is unchanged.** It is routed, auctioned atomically and made whole by its producer, or it fails.
2. **A completed sub-order is delivered in the cycle it completes.**
   - Consumer order: its units count as delivered in that cycle.
   - Input order: its units enter the buyer's inventory in that cycle's completion step and are usable from the
     next cycle (as a whole order's delivery is today); the buyer's outstanding inbound falls by the part.
3. **An order resolves** when no quantity is left to bid and none is reserved, or at its TTL: `completed` (all
   units delivered), `partial` (some), `rejected` (none). A failed part no longer sinks the order.
4. **Bidding again is as today.** Quantity never accepted is bid again each cycle until the TTL. Quantity that
   failed after acceptance is not bid again (its tokens were burnt).
5. **Tokens are as today.** A part's tokens are burnt at acceptance. At resolution the tokens of quantity never
   accepted go where a rejected order's go today (a consumer's back to the consumer). No balance is carried
   (`/srv/research/tokenomics/docs/world-assumptions.md`, section 0).
6. **The buyer's bookkeeping follows the units.** At resolution a producing agent releases only the undelivered
   remainder of its outstanding inbound.
7. **Order-counting scores use the delivered share.** Where a score or reward term counts completed and rejected
   orders, a partly delivered order counts its delivered share as completed and the rest as rejected.
8. **Investment orders** are one unit and unchanged.

## D2. Where it lives

- `domain/` stays pure. The implementer chooses the least invasive form (an `Order` that knows the rule, built by
  the system from the configuration, and the system's completion step) and writes it in `notes/1.1.md` before
  coding.
- **No edit of code that a pre-registration with data pins** (v27 to v33, v37). Run the pin checks after every
  edit. If a pinned function or a file hashed whole (`domain/recording.py`, `domain/events.py`, the store files:
  v34 without data, v37 with data and archived) must change, stop and name the pin to the director, who rules on
  retiring it through `train/registry/retired.json` (the procedure of adopt-budget-first-fund D1.2).
- The event record: `order_resolved.outcome` gains the value `partial`; a `delivery` row per delivered part. No
  column changes if avoidable. An event replay of a recorded episode under the rule reproduces it.
- The market view (ADR-0067) counts delivered parts as delivered and loses only the undelivered units of an order
  slot's orders, in the group of the last failing bid; its SQL parity query follows.

## D3. Measures

- `consumer_fulfilled_units` and the drivers' `units`: delivered units, parts included. The fill rate keeps its
  formula.
- New episode statistics: `consumer_orders_placed`, `consumer_orders_full`, `consumer_orders_partial`,
  `consumer_partial_units` (units delivered in partly delivered orders). The same four for input orders in the
  routing tracer.
- The routing tracer's lost units are the undelivered units of resolved orders by the last failing reason; its
  `wasted_units` (completed parts of lost orders) are zero by construction under the rule.
- Guards (deaths, run-down, starvation) keep their definitions.

## D4. Verification (tests)

1. **Off is today:** golden rows and every pin check unchanged.
2. **On without a split is today:** both stacks route every order whole; on a recorded sample at horizon 12 (plain
   auction and producer turns, today's fund rule and `spend_cutoff`) every episode row under `by_part` equals the
   row without it but for the timing fields.
3. **Hand-checked worlds:** a two-part consumer order with one part failed delivers the other (units, tokens burnt,
   refund, resolution `partial`); a two-part input order whose first part arrives is usable from the next cycle and
   the buyer's outstanding inbound is right at every cycle; an order at its TTL with one part delivered; an order
   with nothing delivered resolves `rejected` as today.
4. **Composition:** the rule with the event record, with each fund setting and with the market view; a deep copy
   stepped apart leaves the live system unchanged.
5. **Event replay** of recorded episodes under the rule equals the record; the market view equals its SQL.
6. **Measures:** D3's statistics on the hand-checked worlds; `wasted_units` zero under the rule.

## D5. The read: what the rule is worth with the ordering policies that exist

- **Worlds:** EXP-0139's locked selection (the worlds of EXP-0143 to EXP-0146), every job under `spend_cutoff`,
  TTL 2. 12 producers decide (48 worlds × 2 episodes, horizon 100); 42 are reported (24 × 2, horizon 200).
- **Arms**, all with the hand-written producer `k5_rf5`, each under all-or-nothing and under `by_part` with the same
  draw keys:
  - `mww_keyed` (MWWk, whole orders; the hand-written stack), replicates 0 and 1 at 12, replicate 0 at 42;
  - `even_split` and `proportional`, the roster v2 orderers that split an order over the eligible producers,
    replicate 0.

  If either does not split under the stack's contract, the implementer names the nearest existing splitting orderer
  and the director rules before the freeze. No orderer is written or tuned for this read.
- **Neutrality (a miss = `invalid`):** every MWWk row under both rules equals its EXP-0146 TTL-2 row of the
  hand-written stack (`episode_rows.jsonl` by hash) on every field but the timing fields and this read's own; 8
  learned stack world-episodes under `by_part` equal their EXP-0146 rows.
- **Recording:** every job records (the event store), as EXP-0146; unrecorded twins on replicate 0 of the first 4
  kept worlds per size; a twin difference stops the run as `invalid`.
- **Readings** (12 producers; delivered units decide; EXP-0143's paired difference, 3 SE noise floor and guard
  rule), per splitting orderer s:
  - **worth of the rule:** units(s, `by_part`) − units(s, all-or-nothing): `gains` / `level` / `loses`;
  - **against the hand-written stack:** units(s, `by_part`) − units(MWWk): `split_beats_whole` (above the noise
    floor) / `split_matches_whole` (inside it) / `whole_stays_ahead` (below it), with the guards against MWWk named.
- **Reported, never deciding:** orders delivered in full, partly delivered orders and their units, the units wasted
  under all-or-nothing, the expired share by bid size (DIAGNOSTICS 45), lost units by reason, held stock, input
  orders by lag, everything at 42.
- **Pre-registration** v38, frozen before data, pinned as v37 was (driver whole, jobs, rule code, validity,
  readings, reported, recording files, queries); x86 and DuckDB 1.5.6 pinned.

## D6. What each reading leads to

- **A splitting orderer reads `split_beats_whole` with no guard worse:** `k5_rf5` with that orderer is the strongest
  hand-written stack under the rule. The director records it as the reference for later reads and checks that
  add-gate-v3's roster draft holds it; the ordering agent's split is reopened in the rebuild proposal.
- **None does:** the rule stays (the user's decision); the hand-written stack stays MWWk with whole orders; splitting
  is left to the learned orderer of the rebuild.
- **`loses` for the rule's worth on any arm:** diagnosed before anything else.

## D7. What the result cannot say

The splitting orderers were written for the all-or-nothing rule and for another producer; the worlds have been read
by eight experiments, so the reading is diagnostic. No learned policy splits today, so the read does not measure
what a learned split would deliver.

## Rulings (director, 2026-11-30)

1. **`env/potential.py` stays as v28 pins it** (the superviser's question before task 1.1's code). Under `by_part`
   its per-producer credit and its count of starved consumers do not see the delivered parts of split orders. That
   touches only the Φ training reward and the signal-terms tools, not this change's delivered units or its guards
   (deaths, run-down, starvation from the episode statistics). The RESULT and a DIAGNOSTICS note say that Φ under
   `by_part` undercounts split deliveries. The rebuild of the learned stack gets a new potential function beside the
   pinned one; v28 is not retired for it.
2. **The form of `notes/1.1.md` is accepted** (no `Order` attribute, `domain.partial_delivery.apply` after the system
   is built, `resolve` in place of `Order.complete_cycle` under the rule, parts delivered in the completion step),
   with one addition. Because the rule is applied by the callers and not by the pinned `build_system`, a caller that
   forgets it would play all-or-nothing on a world that sets the rule, silently. So:
   - a system whose configuration sets `partial_delivery` and whose instance was not given the rule refuses to run
     its first cycle (a check in unpinned code; the message names `domain.partial_delivery.apply`);
   - `build_market_system` applies the rule itself;
   - every episode row of a driver that can play the rule records the rule in force, read from the system at reset
     (as `bf_mechanism_in_force` does), and the read treats a difference from the job's rule as `invalid`.

