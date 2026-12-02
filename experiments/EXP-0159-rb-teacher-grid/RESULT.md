# EXP-0159: the forecast planner's T runs (rebuild-learned-stack 3.1, rulings 23 and 24) — attempt 1 stopped at the T-hard count gate

**Plain English.** Before choosing the forecast planner's settings, the run measures which of the training (T)
worlds are hard enough to tell the settings apart: a `ws_loaded` 12-producer T world counts as hard when the
hand-written reference (`k5_rf5x` × `makeable_split`) rejects at least 10% of the consumer orders on its first episode
(ruling 24's addition). At least 12 such worlds must decide the choice. Only 5 of T's 48 `ws_loaded` worlds reach 10%,
so the run stopped there, as pre-registered: no grid, no fallback to all of T. Nothing was chosen.

- **What was measured** (ccx23 178631443, run commit 17af3474; R's two members on every 12-producer T world, first
  episode, horizon 100): `k5_rf5x` × `makeable_split` rejection rates per world in `artifacts/teacher/grid/hardness.json`.
  - `ws_loaded` (48 worlds): median 2.8%, maximum 41.5%; 16 worlds at ≥ 5%, **5 at ≥ 10%** (calm-009, calm-010,
    calm-021, calm-028, shocked-258).
  - `sparse_wide` (24 worlds): median 0.4%, maximum 2.1%.
- **Cost:** worker life 0.342 vCPU-h (worker check 41 s, R's pass 111 s); stage 3.
- **Next** is the superviser's and the director's: continue T's `ws_loaded` 12 streams (ruling 24's separate step:
  up to 16 found or 192 more candidates, fewer than 8 found → stop), or another hardness line.

**Files** (`artifacts/`): `host.json`, `stamps`, `job.exit` (14 `too_few_hard`), `worker_check.log`;
`teacher/grid/{spec.json, rows.jsonl (R's 144 rows), hardness.json}`, `teacher/grid.exit` (4).
