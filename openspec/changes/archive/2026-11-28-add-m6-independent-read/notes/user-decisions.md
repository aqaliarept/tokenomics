# User decisions: add-m6-independent-read

- 2026-11-27 (user, in chat): after EXP-0134 to EXP-0136 the assistant offered three next steps: an independent
  read of F40 + v15 on fresh worlds at 12 and 42 producers, a gradient by reward term (with the local reward
  share), and a 42-producer pilot after both. Asked which to plan, the user answered "предложи то что считаешь
  более целесообразным" (propose what you consider more appropriate). The assistant chose the independent read.
  That approves this change's planning. Nothing was run.
- **Compute authority** (user, 2026-11-27): up to 100 vCPU-h per day without asking. The 15 vCPU-h tranche of
  sizing.md is set under it.
- **Planning assumptions the user has not been asked about** (raise them if they matter):
  - The worlds are filtered like the training population (loaded, not saturated, bar alive). A read on a wider
    population would be a different question.
  - Both sizes decide. EXP-0131 let only 12 producers decide.
  - The floor is 3 standard errors over this read's worlds, because fresh worlds have no atlas noise floor.
  - After the read the worlds are reserved: they cannot be used for training or tuning.
- 2026-11-27 (director decision, not asked of the user; before the pre-registration, no data): **selection and
  reading use different episodes** (design.md D3). The superviser reported that selecting worlds on the bar's
  survival and then reading the same rows gives the bar zero deaths by construction, so D5's death guard would
  mean "the candidate must never die". The fix keeps every threshold and filter: the bar screens on 2 episodes
  of the stage `m6-indep-screen`, and all arms, the bar included, play 2 other episodes of `m6-indep-read`.
  Cost: about +0.5 vCPU-h. The superviser's options (state the asymmetry; a death tolerance; drop the bar-death
  filter) were not taken.
- **Next, outside this change:** the gradient by reward term (consumer units against the penalty terms) and the
  local reward share, the untried option of M6's design D1. It should precede any pilot, because it sets the
  pilot's reward. A 42-producer pilot needs this read, that step and a power check at 42 first.
- 2026-11-28 (user, in the director thread, after the EXP-0137 report): "Push + archive" — sync the
  `independent-confirmation-read` spec, archive the change and push `new-model`. Gate candidacy and the roster
  remain open user decisions.
