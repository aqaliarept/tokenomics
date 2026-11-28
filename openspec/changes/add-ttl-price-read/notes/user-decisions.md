# User decisions: add-ttl-price-read

- 2026-11-28 (user, asked in the director thread after EXP-0138's `none`): of four options for the next step
  (an input-buying shift test; a cost probe at 120 producers; the path to a gate; a read of the TTL's price) the
  user chose **"Цена TTL"**. The option read: the learned stack at TTL 3 and 4 on fresh worlds, about
  10 vCPU-h, evidence for the user's own decision about the TTL; the rule itself does not change. That approves
  this change's planning and its implementation by the superviser.
- **Compute authority** (user, 2026-11-27): up to 100 vCPU-h per day without asking. The tranche of sizing.md
  is set under it.
- 2026-11-28 (**director decision under that authority, not asked of the user; reported to the user in the
  director thread**), on the superviser's question before task 1.3, with nothing spent and v29 not frozen:
  - **Tranche 20 → 25 vCPU-h.** The estimate stays about 13.5. At 20 the size rule allowed
    (20 − 0.5) / 1.5 = 13.0 against an estimate of about 13, so a small slowdown at TTL 4 would have cut
    TTL 3 at 42 producers. That was a sizing flaw of the plan, not new scope.
  - **Edge reading when TTL 3 is cut at a size** (design.md D4): `erodes` if g reads `short` at TTL 4,
    otherwise `undetermined_ttl_cut`; `holds` is never read from one T. The superviser's edge rules in
    notes/1.2.md stand.
- **Planning assumptions the user has not been asked about** (raise them if they matter):
  - The estimate is about 13.5 vCPU-h, above the 10 named in the question: the 42-producer learned-stack
    episodes took 96 s in EXP-0137, and three TTLs are played.
  - The bar plays every TTL too, and TTL 2 is played again on the new worlds, so every comparison is paired.
  - Worlds are fresh draws; EXP-0137's set is left untouched.
  - Neither stack is re-tuned or retrained for TTL 3 or 4, so the result is the price without rebuilding.
- **Not decided, and outside this change:** whether to change the default TTL (a world-design decision with an
  ADR); the input-buying shift test; the cost probe at 120 producers; the gate candidate.
