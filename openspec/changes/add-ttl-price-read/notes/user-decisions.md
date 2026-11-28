# User decisions: add-ttl-price-read

- 2026-11-28 (user, asked in the director thread after EXP-0138's `none`): of four options for the next step
  (an input-buying shift test; a cost probe at 120 producers; the path to a gate; a read of the TTL's price) the
  user chose **"Цена TTL"**. The option read: the learned stack at TTL 3 and 4 on fresh worlds, about
  10 vCPU-h, evidence for the user's own decision about the TTL; the rule itself does not change. That approves
  this change's planning and its implementation by the superviser.
- **Compute authority** (user, 2026-11-27): up to 100 vCPU-h per day without asking. The 20 vCPU-h tranche of
  sizing.md is set under it.
- **Planning assumptions the user has not been asked about** (raise them if they matter):
  - The estimate is about 13.5 vCPU-h, above the 10 named in the question: the 42-producer learned-stack
    episodes took 96 s in EXP-0137, and three TTLs are played.
  - The bar plays every TTL too, and TTL 2 is played again on the new worlds, so every comparison is paired.
  - Worlds are fresh draws; EXP-0137's set is left untouched.
  - Neither stack is re-tuned or retrained for TTL 3 or 4, so the result is the price without rebuilding.
- **Not decided, and outside this change:** whether to change the default TTL (a world-design decision with an
  ADR); the input-buying shift test; the cost probe at 120 producers; the gate candidate.
