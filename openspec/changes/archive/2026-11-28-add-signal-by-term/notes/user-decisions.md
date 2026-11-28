# User decisions: add-signal-by-term

- 2026-11-28 (user, asked in the director thread after EXP-0137's `confirmed`): of four options for the next
  step (a signal diagnostic for deliveries and input buying; the path to a gate; both; pause) the user chose
  **"Сигнал по доставке и закупке входов"**, the diagnostic. The option's text gave an estimate of about
  2–3 vCPU-h. That approves this change's planning and, under the director / superviser arrangement, its
  implementation by the superviser.
- **Compute authority** (user, 2026-11-27): up to 100 vCPU-h per day without asking. The 8 vCPU-h tranche of
  sizing.md is set under it; the estimate is about 3.5.
- **Planning assumptions the user has not been asked about** (raise them if they matter):
  - 12 producers only, and only the gates and input buying. The orderer and the turn heads are left out.
  - The reward's weights are not changed; its terms are read separately.
  - The local share follows M5's first design (commit 980c307, D2 option c) at κ = 1, with an `own` variant
    added.
  - A positive reading leads to a direction test as a separate proposal, not to training.
- 2026-11-28 (director decision, not asked of the user; before any code or data): **a producer's consumer
  units are credited in the cycle the order completes** (design.md D2). The superviser found that a per-cycle
  sum of delivered sub-orders differs from `units_t` when an order is split. The completion rule sums to
  `units_t` exactly and stays inside `env/`. It changes no number of this run: the deployed orderer never
  splits (split share 0.0 on all 1,152 rows of EXP-0137).
- 2026-11-28 (director decision, not asked of the user; before the pre-registration, no data): **the deciding
  local rule `k1` uses recipe neighbours only; `k1i`, with investment purchases added, is reported and never
  decides** (design.md D2, D4). The source (M5's first design) read literally is `k1i`, but it makes 9 of 11
  producers neighbours on 12-producer worlds, close to team credit. The superviser recommended recipes only
  with no second rule; the second rule was added because an investment purchase loads its seller's capacity,
  which matters for the gates.
- **Not decided, and outside this change:** whether F40 + v15 becomes the gate candidate, and the roster with
  k5_rf5 + MWWk that such a gate needs.
- 2026-11-28 (user, in the director thread, after the EXP-0138 report): "Push + archive" — sync the
  `learning-signal-audit` delta, archive the change and push `new-model`. Next (outside this change): "Цена TTL",
  a read of the learned stack and the bar at TTL 3 and 4 on fresh worlds.
