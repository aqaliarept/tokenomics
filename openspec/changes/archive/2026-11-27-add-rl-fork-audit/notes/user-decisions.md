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
- 2026-11-27 (user, answering the supervisor's question after task 7.1): **the tranche is raised from 10 to 13.5
  vCPU-h.** The timing seed (EXP-0133) measured a 12-producer fork at about 3.3 s, about 1.6× sizing.md's assumed
  2.0 s, so at 10 vCPU-h every registered cut left the second future at 288 / 192 / 134, below the 250 floor
  (`run: false`). The user chose this from three options: raise the tranche / drop routing / stop. Nothing else
  changed: the floor, the cut order, the thresholds and the sample stay as registered (prereg v23 re-frozen with
  only `tranche_vcpu_h` 13.5 and this decision added to its rulings list). Made after the timing seed and before
  any audit data.
- 2026-11-27 (user, later the same day): **the tranche is raised from 13.5 to 15.5 vCPU-h.** Task 8.1's first launch
  aborted in setup: the env install printed nothing for 5 minutes and the watchdog killed it, billing 1.56 vCPU-h with
  no job started (2.47 vCPU-h billed in all). At 13.5 the registered size rule refused a retry (routing 202 < 250).
  Nothing else changed: the floor, the cut order, the thresholds and the sample stay as registered; the rule applies
  mechanically from the new limit (15.5 − 2.47) / 1.5. Prereg v23 re-frozen with only `tranche_vcpu_h` 15.5 and this
  decision added to its rulings list. Made after a setup-only failure and before any audit data.
- 2026-11-27 (supervisor decision under the user's compute authority, given the same day: "you have 100vCPU day
  budged, act as you wish without my confirmation"): **the tranche is raised from 15.5 to 25 vCPU-h**, to cover a
  setup probe and a default-size audit. Task 8.1 attempt 2 also died in the env install: the cpu5c 16-vCPU pods'
  disk writes at about 2 MB/s, so the torch unpack alone took more than 10 minutes (5.35 vCPU-h billed in all, two
  setup-only failures; evidence in `notes/tranche-ledger.md`). Nothing else changed: the floor, the cut order, the
  thresholds and the sample stay as registered; the size rule is re-run right before launch with the billed figure
  at that time. Prereg v23 re-frozen with only `tranche_vcpu_h` 25 and this decision as rulings item 13. Made before
  any audit data.
