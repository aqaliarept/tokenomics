# User decisions: add-credit-horizon-test

- 2026-11-27 (user, in chat): after the fork audit's results and a post-hoc analysis of its recorded data, the
  assistant offered to write step 1 of its proposed next steps, a direction test of the short credit horizon, as
  an OpenSpec change and to keep the analysis scripts as probes. The user answered "Давай". That approves this
  change's planning. Nothing was run.
- **Compute authority** (user, 2026-11-27, during add-rl-fork-audit): "you have 100vCPU day budged, act as you
  wish without my confirmation". The 30 vCPU-h tranche of sizing.md is set under it.
- **Planning assumptions the user has not been asked about** (raise them if they matter):
  - The estimate is about 15 vCPU-h. In chat the assistant had said 5–8; the paired noise of about 72 units per
    episode needs about 200 paired episodes per arm to resolve a gain of 11–16 units.
  - Both roles are tested in one run. Gates alone would cost about half.
  - The turn heads, replenish and 42 producers are out of scope.
- 2026-11-27 (user, after EXP-0134's result): run the **random-direction check** (4 more random gates
  directions, design.md D12) before any pilot, about 7–8 vCPU-h inside this change's tranche (14.54 left after
  15.46 billed). Tasks 4.1 (code) and 4.2 (the run) carry it; v25 pre-registers it.
- **Not decided, and outside this change:** any training after an `aligned` reading, and the independent read
  of F40 + v15 on fresh worlds at 12 and 42 producers.
- 2026-11-27 (user, after EXP-0135): chose the fresh contrast run — the γ 0.5 gates gradient against the random
  directions on fresh evaluation episodes, the contrast a pilot would need (D12).
