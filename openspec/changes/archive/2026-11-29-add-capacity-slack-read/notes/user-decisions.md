# User decisions: add-capacity-slack-read

- 2026-11-29 (user, asked in the director thread after EXP-0139's report): of four options for the next step
  (capacity-load accounting; the input-buying shift test; a probe at 120 producers; the path to the gate) the
  user chose **"Учёт загрузки мощностей (Recommended)"**. The option read: replay the already selected worlds
  with an observer; for each lost unit check whether the needed capacity sat idle and whether other agents had
  the inputs; answer whether the losses come from the capacity limit or from coordination; no training; a few
  vCPU-h on x86. That approves this change's planning and its implementation by the superviser.
- **Compute authority** (user, 2026-11-27): up to 100 vCPU-h per day without asking. The tranche of sizing.md is
  set under it.
- **CPU runs go to Hetzner workers** (user, 2026-11-28; `/srv/research/tokenomics/CLAUDE.md`). The account's
  quotas on 2026-11-28: dedicated cores below 16, shared vCPU 50.
- 2026-11-29 (**director decision under that authority, reported to the user**), on the superviser's sizing
  warning before the v30 freeze, with nothing spent: the four bounds at 42 producers take 6.5 to 9 minutes per
  episode (research VM), which sizing.md had left unmeasured. **Tranche 20 → 36 vCPU-h**, and the default set
  of bounds at 42 producers is **replicate 0 only**; every episode is still replayed. The program is not
  reformulated unless the timing seed on the worker refuses the floor. Expected spend about 19.5 vCPU-h (about
  0.5 EUR on a `ccx33`).
- 2026-11-29 (**user**, asked in the director thread after EXP-0140's report): **"Push + archive
  (Recommended)"** for this change, with the literature note
  `/srv/research/tokenomics/docs/research/exo-mdp-literature-note.md` in the same push; and for the next step
  **"Разбор времени входов (Recommended)"** out of four options (a split of class B by input timing on the
  saved traces; a planner with dual prices; the input-buying shift test; the path to the gate).
- **Planning assumptions the user has not been asked about** (raise them if they matter):
  - The estimate is about 9 vCPU-h, above "a few": the replays alone are about 6, and the cost of the bounds is
    unmeasured.
  - The loss is divided by four slack bounds (a linear program per episode), not by per-order rules. The
    director told the user a plan to extend the existing cause classifier (`supply_trace`); the code map then
    showed it does not fit the learned stack's accept turn, so this change measures slack directly and leaves
    that classifier as it is. Reported to the user with the plan.
  - The read replays EXP-0139's worlds at TTL 2; no new world is drawn.
  - The bounds are upper bounds and hold the realised production fixed; they are not a ceiling for a policy.
- **Not decided, and outside this change:** the input-buying shift test; a probe at 120 producers; the gate
  candidate; any change of the default TTL (the user chose none after EXP-0139).
