# EXP-0152 — Gate v3: what the planner's inventory expansion is worth

add-gate-v3 task 16.1, design.md R10 ruling 2; ADR-0071 (held stock is free). Code
`c27fcd22c041c7b06182948e679a7a263a934452`, driver `eval/expansion_diagnostic.py` (c29ffb43 as approved, with the
summary additions of c27fcd22). Two Hetzner x86 workers, 2026-12-01 12:55–13:14Z. **A diagnostic, not a reading and
not an acceptance read.**

**The director's read:** `/srv/research/tokenomics/experiments/EXP-0152-gate-v3-expansion/director/addendum.md` (and
`director/read_0152.txt`). The decisions taken from it are add-gate-v3 design.md R10 rulings 1–7 (final form).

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

**2. No deaths, guard units unchanged; the run-down share rises in many cells, cause not diagnosed.**
- **Deaths:** zero in every one of the 768 episodes.
- **Guard worlds** (`sparse_wide`): units within ±0.5% of the planner as it is, with the same fill (0.99–1.00) and
  the same held stock.
- **Run-down:** an episode is run down when its capacity ends below X = 0.7516 of where it started (the v2 line).
  The table gives the share of run-down episodes per cell, as is → expanding:

| cell | `makeable_split` | MWW |
|---|---|---|
| 12 `sparse_wide` calm | 0.50 → 0.50 | 0.00 → 0.00 |
| 12 `sparse_wide` shocked | 0.50 → 0.75 | 0.35 → 0.30 |
| 12 `ws_loaded` calm | 0.75 → 1.00 | 0.93 → 0.95 |
| 12 `ws_loaded` shocked | 0.75 → 0.75 | 0.80 → 0.82 |
| 42 `sparse_wide` calm | 0.00 → 0.50 | 0.00 → 0.00 |
| 42 `sparse_wide` shocked | 0.00 → 0.25 | 0.25 → 0.20 |
| 42 `ws_loaded` calm | 1.00 → 1.00 | 1.00 → 1.00 |
| 42 `ws_loaded` shocked | 0.50 → 0.75 | 1.00 → 1.00 |
| 42 `ws_wide` calm | 0.20 → 1.00 | 0.40 → 0.82 |
| 42 `ws_wide` shocked | 0.75 → 1.00 | 1.00 → 1.00 |

  - **With `makeable_split` the share rises in 7 of 10 cells:**
    - gate: 12 `ws_loaded` calm, 42 `ws_loaded` shocked, 42 `ws_wide` calm (0.20 → 1.00) and 42 `ws_wide` shocked;
    - guard: 12 `sparse_wide` shocked, and 42 `sparse_wide` calm and shocked.
  - **With MWW it rises clearly only on 42 `ws_wide` calm** (0.40 → 0.82); 12 `ws_loaded` moves by 0.02.
  - Many cells are already at or near 1.00 with the planner as it is.
  - **Cause not diagnosed.** One candidate is that expansions take investment-fund tokens restoration would otherwise
    get. That is a hypothesis, not a finding: this run records no per-cycle fund split.
  - Guard cells hold 4 episodes each; gate cells 4 to 16.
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

## Per world

Best router of each arm by units. Fill, full-order share and held stock belong to that router. The keep band is
judged with the expanding producer: the best fill of its two routers, both alive.

| world | status | units as is → expanding (best router) | gain | fill | full-order share | held units / cycle | run-down share (ms; MWW) | keep band as is → expanding |
|---|---|---|---|---|---|---|---|---|
| `sparse_wide-12-calm-00` | guard | 599 → 597 | -0.3% | 1.000 → 0.997 | 1.000 → 0.997 | 90 → 90 | 0.00 → 0.00; 0.00 → 0.00 | guard |
| `sparse_wide-12-calm-01` | guard | 511 → 511 | +0.0% | 0.996 → 0.996 | 0.997 → 0.993 | 79 → 79 | 1.00 → 1.00; 0.00 → 0.00 | guard |
| `sparse_wide-12-shocked-00` | guard | 553 → 550 | -0.5% | 0.993 → 0.988 | 0.990 → 0.987 | 111 → 114 | 1.00 → 1.00; 0.70 → 0.40 | guard |
| `sparse_wide-12-shocked-01` | guard | 608 → 608 | +0.0% | 0.997 → 0.997 | 0.993 → 0.993 | 117 → 118 | 0.00 → 0.50; 0.00 → 0.20 | guard |
| `sparse_wide-42-calm-00` | guard | 2,104 → 2,107 | +0.1% | 0.995 → 0.997 | 0.995 → 0.995 | 308 → 309 | 0.00 → 0.00; 0.00 → 0.00 | guard |
| `sparse_wide-42-calm-01` | guard | 1,823 → 1,822 | -0.1% | 0.997 → 0.996 | 0.996 → 0.995 | 275 → 274 | 0.00 → 1.00; 0.00 → 0.00 | guard |
| `sparse_wide-42-shocked-00` | guard | 1,788 → 1,788 | +0.0% | 0.996 → 0.996 | 0.994 → 0.994 | 348 → 351 | 0.00 → 0.50; 0.50 → 0.40 | guard |
| `sparse_wide-42-shocked-01` | guard | 1,984 → 1,984 | +0.0% | 0.999 → 0.999 | 0.999 → 0.998 | 382 → 385 | 0.00 → 0.00; 0.00 → 0.00 | guard |
| `ws_loaded-12-calm-00` | gate | 3,073 → 3,183 | +3.6% | 0.892 → 0.924 | 0.833 → 0.923 | 291 → 463 | 1.00 → 1.00; 1.00 → 1.00 | inside → inside (0.924) |
| `ws_loaded-12-calm-01` | gate | 3,176 → 3,273 | +3.1% | 0.915 → 0.943 | 0.899 → 0.943 | 282 → 472 | 1.00 → 1.00; 1.00 → 1.00 | inside → above (0.943) |
| `ws_loaded-12-calm-02` | gate | 9,656 → 13,554 | +40.4% | 0.569 → 0.799 | 0.532 → 0.818 | 249 → 1,063 | 1.00 → 1.00; 1.00 → 1.00 | inside → inside (0.799) |
| `ws_loaded-12-calm-03` | gate | 4,700 → 4,826 | +2.7% | 0.855 → 0.877 | 0.833 → 0.867 | 258 → 600 | 1.00 → 1.00; 1.00 → 1.00 | inside → inside (0.877) |
| `ws_loaded-12-calm-04` | gate | 2,578 → 2,681 | +4.0% | 0.926 → 0.963 | 0.920 → 0.962 | 321 → 428 | 1.00 → 1.00; 1.00 → 1.00 | inside → above (0.963) |
| `ws_loaded-12-calm-05` | gate | 3,818 → 3,899 | +2.1% | 0.922 → 0.942 | 0.905 → 0.939 | 327 → 524 | 1.00 → 1.00; 1.00 → 1.00 | inside → above (0.942) |
| `ws_loaded-12-calm-06` | gate | 7,746 → 8,581 | +10.8% | 0.861 → 0.954 | 0.816 → 0.948 | 218 → 832 | 0.00 → 1.00; 1.00 → 1.00 | inside → above (0.954) |
| `ws_loaded-12-calm-07` | gate | 9,219 → 10,919 | +18.4% | 0.805 → 0.953 | 0.843 → 0.945 | 440 → 874 | 0.00 → 1.00; 0.40 → 0.60 | inside → above (0.953) |
| `ws_loaded-12-shocked-00` | gate | 12,219 → 16,133 | +32.0% | 0.521 → 0.689 | 0.584 → 0.643 | 461 → 385 | 0.00 → 0.00; 0.20 → 0.30 | inside → inside (0.689) |
| `ws_loaded-12-shocked-01` | gate | 7,877 → 10,908 | +38.5% | 0.573 → 0.794 | 0.457 → 0.726 | 339 → 712 | 1.00 → 1.00; 1.00 → 1.00 | inside → inside (0.794) |
| `ws_loaded-12-shocked-02` | gate | 2,705 → 2,518 | -6.9% | 0.811 → 0.755 | 0.796 → 0.741 | 313 → 343 | 1.00 → 1.00; 1.00 → 1.00 | inside → inside (0.755) |
| `ws_loaded-12-shocked-03` | gate | 5,087 → 5,594 | +10.0% | 0.847 → 0.931 | 0.792 → 0.911 | 354 → 808 | 1.00 → 1.00; 1.00 → 1.00 | inside → above (0.931) |
| `ws_loaded-42-calm-00` | gate | 12,700 → 13,514 | +6.4% | 0.918 → 0.977 | 0.927 → 0.963 | 3,200 → 3,409 | 1.00 → 1.00; 1.00 → 1.00 | inside → above (0.977) |
| `ws_loaded-42-calm-01` | gate | 16,818 → 17,440 | +3.7% | 0.904 → 0.938 | 0.877 → 0.929 | 946 → 2,213 | 1.00 → 1.00; 1.00 → 1.00 | inside → above (0.938) |
| `ws_loaded-42-calm-02` | gate | 24,063 → 26,532 | +10.3% | 0.798 → 0.880 | 0.753 → 0.871 | 712 → 2,451 | 1.00 → 1.00; 1.00 → 1.00 | inside → inside (0.880) |
| `ws_loaded-42-shocked-00` | gate | 17,290 → 17,702 | +2.4% | 0.884 → 0.905 | 0.819 → 0.866 | 1,397 → 3,771 | 0.00 → 0.50; 1.00 → 1.00 | above → above (0.905) |
| `ws_loaded-42-shocked-01` | gate | 23,740 → 25,654 | +8.1% | 0.850 → 0.919 | 0.746 → 0.864 | 1,001 → 4,336 | 1.00 → 1.00; 1.00 → 1.00 | inside → above (0.919) |
| `ws_wide-42-calm-00` | gate | 12,702 → 13,345 | +5.1% | 0.922 → 0.969 | 0.915 → 0.968 | 2,651 → 4,023 | 0.00 → 1.00; 0.00 → 0.20 | inside → above (0.969) |
| `ws_wide-42-calm-01` | gate | 6,726 → 6,895 | +2.5% | 0.880 → 0.902 | 0.894 → 0.912 | 2,490 → 3,027 | 1.00 → 1.00; 1.00 → 1.00 | inside → inside (0.902) |
| `ws_wide-42-calm-02` | gate | 24,621 → 28,810 | +17.0% | 0.797 → 0.933 | 0.800 → 0.922 | 2,632 → 8,082 | 0.00 → 1.00; 0.00 → 1.00 | inside → above (0.933) |
| `ws_wide-42-calm-03` | gate | 11,631 → 13,131 | +12.9% | 0.833 → 0.940 | 0.812 → 0.930 | 2,022 → 5,275 | 0.00 → 1.00; 0.80 → 1.00 | inside → above (0.940) |
| `ws_wide-42-calm-04` | gate | 15,813 → 18,777 | +18.7% | 0.806 → 0.957 | 0.782 → 0.949 | 2,632 → 5,762 | 0.00 → 1.00; 0.20 → 0.90 | inside → above (0.957) |
| `ws_wide-42-shocked-00` | gate | 13,116 → 14,874 | +13.4% | 0.780 → 0.884 | 0.739 → 0.861 | 2,383 → 5,205 | 1.00 → 1.00; 1.00 → 1.00 | inside → above (0.884) |
| `ws_wide-42-shocked-01` | gate | 14,933 → 16,845 | +12.8% | 0.802 → 0.904 | 0.762 → 0.881 | 2,496 → 5,390 | 0.50 → 1.00; 1.00 → 1.00 | inside → above (0.904) |

## What changes

- **The lever is real and large on the gate's hard worlds:** +4% to +27% units per cell, up to +40% on one world, with
  full orders up and no deaths. A hindsight baseline without an expanding member would understate what a simple rule
  reaches, which is the R10 premise. 16.2 registers this producer as `k5_rf5x` after the director reads this run.
- **The present gate selection would mostly fail the revised keep rule.** 16 of 24 worlds would sit above the line, so
  16.2's revised pre-screen (with widening) has to find the hard worlds again.
- **Run-down is the side effect to watch.** With `makeable_split` its share rises in 7 of 10 cells (on wide 42-producer
  worlds to all episodes). Its cause is not diagnosed. It is reported for the director; the gate's clauses do not guard
  it here.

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
