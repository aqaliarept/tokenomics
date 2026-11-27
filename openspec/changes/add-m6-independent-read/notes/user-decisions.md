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
- **Next, outside this change:** the gradient by reward term (consumer units against the penalty terms) and the
  local reward share, the untried option of M6's design D1. It should precede any pilot, because it sets the
  pilot's reward. A 42-producer pilot needs this read, that step and a power check at 42 first.
