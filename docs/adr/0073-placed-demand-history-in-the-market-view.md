# ADR-0073: The producing agent sees the demand history of its products (feature version v6)

Status: **accepted by the user on 2026-12-02** (asked with the tool); the window corrected by the director on the
implementer's point (rebuild-learned-stack design.md ruling 24, da09411e). Carried out in `rebuild-learned-stack`.

## Context
- The rebuild's teacher is a forecast planner (ruling 23): it forecasts consumer demand from the orders placed so far
  by a fixed rule (a trailing 14-cycle mean, or a repeat of the history when it repeats with a short period).
- The student learns the teacher's decisions by imitation (DAgger). It cannot be taught a decision driven by a
  number it does not see. The market view (ADR-0067) shows only the current cycle's derived demand (open orders),
  which mixes this cycle's orders with older ones still open.

## Decision
1. **The market view adds, per product a producing agent declares, the derived demand of the consumer orders placed
   in each of the last 14 cycles, t − 13 … t (the current one last; zero before the episode's first cycle), and its
   mean over the cycles played (at most 14).** Derived as `derived_demand` is: each placed quantity through the
   recipes (content per unit). `DeclaredMarket.placed_history` / `placed_mean`.
2. **Why t is in the window:** cycle t's consumer orders are placed before the producing phase, inside ADR-0067's
   information set (state written before the producing phase). The agent already sees them inside the open-order
   figure, so this is no new kind of information. It is the series the teacher's forecast reads (placed, not open:
   open orders would count a two-cycle order twice).
3. **It is part of the opt-in market view:** with the view off every path is byte-identical; with it on, every
   existing feature version reads exactly what it read before.
4. **Feature version `v6`** = `v5` plus 15 columns on the product rows (the 14 values and the mean, through `v5`'s
   quantity transform), in `train/rb_v6.py`; `v5` (`m6_gnn`) and `rb_nets` are not edited. A `v5`-fitted network
   carried over with zero weights on the new columns (`rb_v6.widen_v5`) gives the `v5` network's outputs on `v6`
   inputs (tested).

## Considered options (offered to the user)
- The mean alone (no series): too little for a periodic rule.
- No addition: the student could not see what drives the teacher's buying.

## Consequences
- Stage 1 (task 1.3) runs on `v5` as pre-registered and is not repeated for this; DAgger (stage 3b) reads `v6`.
- The event store's market parity query does not compute the new series yet; the view's other values keep their
  parity (`tests/test_event_market_parity.py`).
