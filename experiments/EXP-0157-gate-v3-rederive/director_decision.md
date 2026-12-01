# Gate v3: the director's freeze decision (add-gate-v3 task 17.3, 2026-12-01)

**Decision.** The set in `/srv/research/tokenomics/experiments/EXP-0157-gate-v3-rederive/frozen/` is gate v3,
screened on development: `worlds_v3.json` (sha256 `3c9e7c30…`), `roster_v3.json` (`ecff1c5e…`),
`side_effect_params_v3.json` (content hash `735b0942…`). It is packaged by task 9.1 with the defaults left at v2.
The decision takes effect when two conditions hold, both already in progress and neither a judgement:
the unconditional full suite is green on the commit the packaging builds on, and EXP-0157's recompute gives MATCH
again at the commit that carries the re-derivation's review fixes.

**What was checked** (`director_check.py` → `director_check.txt` here; the read of the rows in
`/srv/research/tokenomics/experiments/EXP-0154-gate-v3-screen/director/`).

- The play record is EXP-0154: 44,032 rows, 256 world-episodes, no contract failure, recompute MATCH, one demand
  and shock digest per world-episode. Nothing was replayed for EXP-0157.
- The registry and the roster are byte-equal to EXP-0154's. The parameter file differs by `run_down_margin` 0.95,
  `worst_fill_margin` 0.95 and its content hash, nothing else. `screening.json` differs by the stand-in table only;
  `headroom.csv`, `attainability.csv`, `routing.csv` are byte-equal.
- Headroom check (median fill of the hindsight baseline against the saturation threshold 0.95): `ws_loaded` 12
  0.873, `ws_loaded` 42 0.920, `ws_wide` 42 0.900. It passes in the three gate cells; my own computation from the
  rows gives the same values.
- The code of the paired guards follows R11 ruling 1 (read by me), and its stand-in table equals my independent
  computation on 96 of 96 values.

**The set.**

| part | worlds |
|---|---|
| development, gate (decide) | 24: `ws_loaded` 12 calm 8, shocked 4; `ws_loaded` 42 calm 4, shocked 1; `ws_wide` 42 calm 4, shocked 3 |
| development, guard (no regression) | 24 `sparse_wide`: 12 calm 8, shocked 4; 42 calm 8, shocked 4 |
| development, reserve | 27 |
| sealed, gate | 44: `ws_loaded` 12 calm 16, shocked 4; `ws_loaded` 42 calm 8, shocked 2; `ws_wide` 42 calm 8, shocked 6 |
| sealed, guard | 48 `sparse_wide` |
| sealed, reserve | 26 |

Roster: 36 members after pruning (`k5_rf5x` 9, `k5_rf5` 8, `k4` 8, `entity_planner` 6, `stock_aware` 2,
`obs_stock_aware` 2, `random` 1). World rules `spend_cutoff` + `by_part`. Clauses under these parameters: units
margins 1.05 calm / 1.10 shocked and no losing world on the gate cells; no regression G 0.98 on the guard cells;
full orders Z 0.95; run-down ratio 0.95; worst-fill ratio 0.95; zero deaths. X and Y per family are recorded and
monitored, never deciding (ADR-0072).

**Accepted with open eyes.**

1. **Two short cells** (R10 ruling 9): sealed `ws_loaded` 12 shocked has 4 gate worlds of 8 and no reserve;
   development `ws_loaded` 42 shocked has 1 gate world. Hard shocked `ws_loaded` worlds are about 3% of draws once a
   planner expands its inventory limit (EXP-0153; again 0 of 80 in the rebuild's validation selection, EXP-0156).
2. **No single roster member passes both paired guards in all eight cells.** The closest, `k5_rf5x/random`, has
   0.936 on worst fill at gate 12 shocked and at least 0.951 elsewhere. That is the construction, not a defect: the
   reference is the best member of each episode, as for the units clause, where no member exceeds 1.0 and the
   candidate must reach 1.05 to 1.10. The guards ask less than the units clause does. A `random`-producer member
   fails run-down in every cell (0.20 to 0.58).
3. **At 42 producers the units margins ask for nearly everything.** A candidate that delivered every ordered unit
   would have a cell ratio of about 1.097 at 42 calm and 1.132 at 42 shocked, so the margins need about 96% and 97%
   of the ordered units delivered on the hard 42-producer worlds, where the best hand-written members deliver 85 to
   92%. At 12 producers they need about 93% (calm) and 80% (shocked). Whether a planner with hindsight reaches that
   is the question of the rebuild's ceiling read (rebuild-learned-stack stage 2); a reading `out_of_reach` goes to
   the user. The units margins are code constants and are not part of the frozen files.
4. **The hindsight baseline at 42 is mostly one stack:** `k5_rf5x` with the `random` router sets it on 52 of the 64
   development gate episodes there. Held stock at the baseline is 3,000 to 8,400 units per cycle on those worlds
   (reported, never guarded: ADR-0071).
5. **The sealed split is not screened yet.** Task 10.1 screens the sealed 12-producer groups; no sealed world has
   been played.

**Cost.** Tranche G1: 143.35 of 170 vCPU-h after the screen; the re-derivation ran in 13 s without a worker; the
suites for 17.1 and 17.2 are booked apart.
