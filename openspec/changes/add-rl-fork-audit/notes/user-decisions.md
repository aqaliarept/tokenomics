# User decisions: add-rl-fork-audit

- 2026-11-26 (user, in chat, answering two questions after the plan was presented):
  1. **The RL track is reopened for the fork audit only**, with a **new tranche of 10 vCPU-h**
     ("Да, новый транш 10 vCPU-h"). The track had been closed on 2026-11-08
     (`/srv/research/tokenomics/openspec/changes/add-m6-joint-mpg-gnn/notes/user-decisions.md`).
  2. **Plan only at that point** ("Только план"): nothing was run. The user then asked for the plan on disk
     (`/srv/research/tokenomics/docs/research/rl-fork-audit-plan.md`) and for this change
     ("сделай все через openspec propose"), to hand the work to another agent.
- **Planning assumptions the user has not been asked about** (raise them if they matter):
  - The tranche covers the whole change, including stage 0's two small pod runs (about 0.7 vCPU-h). The user's
    words tied it to the fork audit; stage 0 was first described as needing no pod.
  - Fund order and replenish are sampled thinly and get no reading (design.md D5), to keep three reading
    classes above the fork floor inside 10 vCPU-h.
  - 42 producers is a small reported sample, not a deciding read.
- **Not decided, and outside this change:** any training (design.md D12). Each branch needs its own proposal
  and tranche.
