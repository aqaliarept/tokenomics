# Sizing

- **Local budget** (probed 2026-11-30): 2 cores, 3814 MB RAM, `/tmp` a 1.9 GB tmpfs (use `/var/tmp`). Code tasks:
  ≤ 1 core, ≤ 1.5 GB, targeted tests and horizon-12 dry runs only. Anything over ~2 min runs on a worker.
- **Tranche: 15 vCPU-h** for the worker (suite, timing, run, recompute). The read's stop is 1.5 × the estimate from
  its own timing step, counted from the run's start, never above what is left of the tranche. A stop above the
  tranche goes to the director before launch.
- **Jobs of the read** (design.md D5), all with the hand-written producer, no checkpoint but the neutrality sample:
  12 producers 768 (MWWk 192 × 2 rules, two splitting orderers 96 × 2 rules each), 42 producers 288, plus 8 learned
  stack jobs (16 plays with their unrecorded twins), as in design.md D5. Estimate before timing: about 8 vCPU-h, from EXP-0146's measured hand-written jobs; the timing step
  replaces it.
- **Cuts in order** if the estimate does not fit: 42 producers' second splitting orderer, then 42 producers whole.
  12 producers is never cut.
