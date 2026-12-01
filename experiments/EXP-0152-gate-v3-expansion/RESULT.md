# EXP-0152 — Gate v3: what the planner's inventory expansion is worth

add-gate-v3 task 16.1, design.md R10 ruling 2; ADR-0071 (held stock is free). Code
`c27fcd22c041c7b06182948e679a7a263a934452`, driver `eval/expansion_diagnostic.py` (c29ffb43 as approved, with the
summary additions of c27fcd22). Two Hetzner x86 workers, 2026-12-01 12:55–13:14Z. **A diagnostic, not a reading and
not an acceptance read.**

## Question

EXP-0151 found the random producer leading on every wide 42-producer world. The director's local ablation traced the
lead to inventory expansions: the random producer raises its stock limit about every other cycle, while no hand-written
planner ever does. The user then decided that held stock is free (ADR-0071).

This run measures that lever on the gate's own worlds. Two producers play:
- **`k5_rf5` as it is** (the buy-ahead hand-written planner);
- **`diag_k5_exp`**: the same planner with its inventory-expansion switch on in every cycle, nothing else changed. It
  is the producer that 16.2 will register as `k5_rf5x`.

Each producer plays with both selection routers: `makeable_split` (deterministic, 1 replicate) and MWW (5 replicates).

The worlds are EXP-0150's draft registry: every development gate world (8 calm and 4 shocked `ws_loaded` worlds at 12
producers; 3 + 2 `ws_loaded` and 5 + 2 `ws_wide` at 42), plus 4 guard worlds per size (`sparse_wide`, 2 calm and 2
shocked). Each world plays its first 2 episodes under `spend_cutoff` + `by_part`, TTL 2, horizon 100. That makes 768
episodes.

It answers four questions:
1. What is the expansion worth, per world and per cell?
2. Does it harm anywhere (guard worlds, deaths, run-down)?
3. Do the present gate worlds stay inside the pre-screen's keep band with the expanding producer?
4. Does the random producer still lead on `ws_wide`?

## Answers in plain words

**1. The expansion is worth a lot where the stock limit binds, and nothing where it does not.**

| cell (size / family / regime) | worlds | units gain, `makeable_split` | units gain, MWW | fill (as is → expanding) | held units per cycle |
|---|---|---|---|---|---|
| 12 `ws_loaded` calm | 8 | +16.4% (±8.9) | +10.1% (±5.1) | 0.841 → 0.919 | 270 → 657 |
| 12 `ws_loaded` shocked | 4 | +27.3% (±14.9) | +12.8% (±7.4) | 0.685 → 0.792 | 319 → 562 |
| 42 `ws_loaded` calm | 3 | +8.2% (±3.1) | +4.3% (±2.4) | 0.863 → 0.931 | 977 → 2,691 |
| 42 `ws_loaded` shocked | 2 | +5.7% (±3.7) | +4.2% (±1.5) | 0.867 → 0.912 | 1,199 → 4,053 |
| 42 `ws_wide` calm | 5 | +12.4% (±5.8) | +16.5% (±6.6) | 0.847 → 0.923 | 2,339 → 5,001 |
| 42 `ws_wide` shocked | 2 | +13.1% (±0.5) | +15.8% (±2.5) | 0.791 → 0.894 | 2,440 → 5,297 |
| 12 / 42 `sparse_wide` (guard) | 8 | −0.2% to +0.1% | −0.1% to +0.1% | 0.99–1.00, unchanged | unchanged |

- The ± is one standard error over worlds of the paired per-world difference. The fill and held columns are for
  `makeable_split`.
- **Per world:** the expanding producer gains on 23 of the 24 gate worlds. The gains run from +2% to +40%; the largest
  are on loaded 12-producer worlds (`calm-02` +40%, `shocked-01` +39%, `shocked-00` +32%). The one loss is
  `ws_loaded-12-shocked-02`: −6.9% best router, fill 0.811 → 0.755.
- **Full-order share** rises with units in every gate cell. For example, 12 `ws_loaded` calm goes 0.810 → 0.918.
- **The price is stock.** Held units per cycle (best router of each arm) rise 1.1 to 4.3 times on 23 of the 24 gate
  worlds, as the director's ablation found; on `ws_loaded-12-shocked-00` they fall (0.8×). Under ADR-0071 stock is reported, not guarded.

**2. It harms nothing on the guard worlds and kills no one; run-down rises on the wide worlds.**
- **Deaths:** zero in every one of the 768 episodes.
- **Guard worlds** (`sparse_wide`): within ±0.5% of the planner as it is, with the same fill (0.99–1.00) and the same
  held stock.
- **Run-down** (an episode whose capacity ends below X = 0.7516 of where it started) rises on the wide worlds:
  - 42 `ws_wide` calm, `makeable_split`: the run-down share of its 10 episodes goes 0.20 → 1.00;
  - with MWW: 0.40 → 0.82.

  The expanding planner spends fund on expansions that the planner as it is spends on restoration. It ends the episode
  with less capacity while delivering more units.

  Smaller rises appear on the guard worlds with `makeable_split` (`sparse_wide` 42 calm 0.00 → 0.50, shocked 0.00 →
  0.25; 12 shocked 0.50 → 0.75). Those cells hold 4 episodes each.
- **Starvation** (a consumer filled below Y = 0.7302) falls or stays in every cell but one: 12 `ws_loaded` shocked
  with `makeable_split`, 0.50 → 0.75.
- X and Y are the **v2** side-effect lines (`side-effect-params-v2`, through `order_es_validate.row_flags`), not
  v3's. `summary.json` names them under `lines`.

**3. Most present gate worlds leave the keep band once the planner expands.**
- **The band:** a gate world is kept when the best fill is at least 0.50 and below 0.93 (calm) or 0.88 (shocked).
- **The judge:** the expanding producer, best fill of its two routers (both routers alive). Every world was inside
  with the planner as it is, except `ws_loaded-42-shocked-00` (0.884, already above 0.88 on these episodes).
- **With the expanding producer, 16 of the 24 gate worlds rise above the line; 8 stay inside.**

| cell | inside | above |
|---|---|---|
| 12 `ws_loaded` calm | 3 (`calm-00`, `-02`, `-03`) | 5 |
| 12 `ws_loaded` shocked | 3 (`shocked-00`, `-01`, `-02`) | 1 |
| 42 `ws_loaded` calm | 1 (`calm-02`) | 2 |
| 42 `ws_loaded` shocked | 0 | 2 |
| 42 `ws_wide` calm | 1 (`calm-01`) | 4 |
| 42 `ws_wide` shocked | 0 | 2 |

- No world falls below 0.50 and none dies.
- These are the gate's own development episodes (2 each), not the pre-screen's selection seeds, so this shows where
  the revised rule is headed, not its outcome.
- R10 ruling 3's member set also includes `random` × `makeable_split`, which can only raise the best fill.

**4. The random producer still edges the expanding planner on `ws_wide`, but only just.**
- **The comparison:** on the first episode of each `ws_wide` 42 world, the best random-producer member's units in
  EXP-0151's probe (replicate 0) against the expanding producer's best router here (MWW = mean of 5 replicates).
- **Result:** the random producer is ahead on 6 of 7 worlds, by 0.6% to 3.8%, and behind on `calm-02` (−2.4%).
- **Before:** the best member without a random policy trailed it by 4.6% to 20.5% (EXP-0151).
- The expansion closes most of that gap. What remains is within what one replicate of a stochastic member can show.
- **Cross-check:** `k5_rf5` × `makeable_split` here equals EXP-0151's probe rows on all 7 worlds' first episodes, unit
  for unit (same x86 path).

## What changes

- **The lever is real and large on the gate's hard worlds:** +4% to +27% units per cell, up to +40% on one world, with
  full orders up and no deaths. A hindsight baseline without an expanding member would understate what a simple rule
  reaches, which is the R10 premise. 16.2 registers this producer as `k5_rf5x` after the director reads this run.
- **The present gate selection would mostly fail the revised keep rule.** 16 of 24 worlds would sit above the line, so
  16.2's revised pre-screen (with widening) has to find the hard worlds again.
- **Run-down is the side effect to watch.** On wide worlds the expanding planner ends with less capacity in most
  episodes. This is reported for the director; the gate's clauses do not guard it here.

## Cautions

- **MWW's draws are not keyed per agent and product.** Once the producers act differently, the two arms' MWW draws
  diverge, so MWW's paired difference carries extra noise beyond the policy effect. The `makeable_split` column is
  deterministic and pairs exactly.
- **Small samples:** 2 episodes per world; the guard cells and the 42-producer shocked cells hold 2 worlds.
- **Not a reading:** nothing here was pre-registered, and no world, roster or parameter file was frozen or packaged.

## Cost and checks

- **Suite** (first worker, on c27fcd22): 3,837 passed, 4 skipped, 1 deselected, 0 failed.
- **The driver's dry run:** horizon 12, then a resume of it, both exit 0.
- **The run:** 768 / 768 rows, `contract_failures.csv` header-only, `run.exit` 0. A resume on the finished directory
  left every output byte-identical (MATCH).
- **The stop was underpriced, and the run went in two parts.** The timing step timed each job alone and priced MWW as
  `makeable_split`. Packed 32 at a time, jobs ran 1.75× slower than timed, so the 234 s stop cut the first worker at
  611 / 768 rows (`job.exit` 7, `run_stop`). The rest:
  - The 157 remaining jobs were priced from the 611 rows' packed throughput and resumed on a ccx33 under a 237 s stop.
    They finished in 140 s; the resume check gave MATCH (`resume/`).
  - The first worker's 611 rows are a byte prefix of the final `episodes.csv` (checked before the partial copy was
    removed).
  - The timing script now times every member packed (all workers busy, MWW at its own seconds). That fix is in
    `/srv/research/tokenomics/openspec/changes/add-gate-v3/notes/16.1-scripts/timing.py`; this run's output is
    unchanged by it.
- **Timing basis** (`artifacts/timing.json`, each job alone, horizon 100):
  - the expanding producer takes 1.07–1.17× the planner as it is;
  - per job: `ws_wide` 42 ≈ 20–21 s, `ws_loaded` 42 ≈ 6–7 s, `sparse_wide` 42 ≈ 3–4 s, 12-producer worlds ≈ 1 s.

| worker | type | life (vCPU-h) | steps |
|---|---|---|---|
| `worker-gv161` | ccx53 (32) | 5.59 | setup, suite 212 s, dry run 6 s, timing 22 s, run 234 s (stopped), pulls |
| `worker-gv161b` | ccx33 (8) | 0.77 | setup, run 140 s, resume check, pulls |

- **Total:** 6.36 vCPU-h, inside the task's 8 vCPU-h guard.
- **Cleanup:** both watchdogs found the sha256 lists equal and deleted their worker; `hcloud server list` shows only
  the research VM.
- **Tranche G1:** 61.68 + 6.36 = 68.04 of 130.

## Files

- `artifacts/run/`:
  - `episodes.csv`: the gate's rows, 768;
  - `summary.json`: per cell, per world with the keep band, and `lines`;
  - `spec.json`;
  - `contract_failures.csv`;
  - `run.exit`.
- `artifacts/`:
  - the first worker: `suite/`, `suite_counts.txt`, `dry/`, `timing.json`, `stamps`, `run.log`, `job.exit`;
  - `resume/`: the second worker's stamps, logs, `resume.exit`, and the sha256 lists of the resume check.
- Scripts: `/srv/research/tokenomics/openspec/changes/add-gate-v3/notes/16.1-scripts/`.
