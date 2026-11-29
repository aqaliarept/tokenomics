# User decisions: add-input-timing-split

- 2026-11-29 (user, asked in the director thread after EXP-0140's report): of four options for the next step
  (a split of the input-timing losses on the saved traces; a planner with dual prices; the input-buying shift
  test; the path to the gate) the user chose **"Разбор времени входов (Recommended)"**. The option read: on
  EXP-0140's saved traces, with no new episodes: which part of these losses a purchase after the order appeared
  could remove, which part needs stock or a forecast, and what is left under the inventory limit; a few vCPU-h;
  the answer decides which input-buying policy to learn. That approves this change's planning and its
  implementation by the superviser.
- **Compute authority** (user, 2026-11-27): up to 100 vCPU-h per day without asking. The tranche of sizing.md is
  set under it.
- 2026-11-29 (**director rulings before the v31 freeze**, on the superviser's three choices after task 1.1;
  reported to the user):
  1. **Deeper inputs.** F_R counts only direct inputs of the lost product in the order's first cycle. A producer
     of an input of an input cannot see the final demand then (notes/1.1.md), so that case is not reactive under
     today's observations. It gets its own bound F_RX and sub-class B2x, "with demand visible upstream". The
     reading label `anticipation` becomes `beyond_reactive`.
  2. **No refill** is kept: using leftover stock now and buying its replacement counts as made ahead. This
     undercounts the reactive side and the result says so.
  3. **Inventory limit** is checked on stock after the cycle's deliveries, kept as implemented.
  With 1 and 2 the reactive share is conservative on both sides. The estimate rises to about 7.5 vCPU-h; the
  tranche stays 15.
- 2026-11-29 (**director ruling before the v31 freeze**, on the superviser's hold after task 1.2; reported to
  the user): the early check and the dry run showed B2 near zero. The cause is structural and was checked on
  every world's recipes from the saved traces: in all 72 worlds every unit of consumer demand is for a
  three-step product, so at TTL 2 no purchase visible to its buyer can start the chain in time. A share fixed by
  the recipes cannot decide a reading. **The deciding share becomes w = (B1 + B2 + B2x) / B**, "the inputs
  could have been made after the order appeared", with labels `within_window` / `made_ahead` / `mixed` and the
  same interval rule. r = (B1 + B2) / B is reported with the structural fact. This is a change of the reading
  rule before the freeze, after seeing two worlds of the sample; the reason is the recipes, not those values.
- 2026-11-29 (**user**, asked in the director thread after EXP-0141's report): **"Push + archive
  (Recommended)"** for this change. The next step was already chosen: add-supply-cause-by-ttl, with TTL 10 as
  its reported limit case.
- **Planning assumptions the user has not been asked about** (raise them if they matter):
  - The reactive part is divided in two: a purchase decided after the order was routed (input made in the
    order's second cycle) and one decided in the order's first cycle from open demand. The user was told of one
    reactive case.
  - The reading is decided by a bootstrap interval over worlds against 0.5, not by EXP-0140's point threshold,
    because that rule flagged every cell `unstable`.
  - The fund is not a constraint in any bound: the traces do not record it.
  - Demand persistence is reported as a first, crude measure of predictability.
- **Not decided, and outside this change:** a learning change for the input-buying head; the planner with dual
  prices; the shift test; a probe at 120 producers; the gate candidate.
