# Sizing (add-gate-v3)

## §pilot and §screen (task 5.2)

**Question.** What will the v3 pre-screen pilot (design D3 step 0, task 6.1) and the v3
development screen (D3 waves 1–2, task 7.1) cost on a pod, on which shape, and does either need
one of D3's pre-registered reductions to keep its hard stop (2 × billed) ≤ 40 vCPU-h?

**Method.**
- **Timing.** `/srv/research/tokenomics/openspec/changes/add-gate-v3/probes/timing_screen_v3.py`
  times the screen's own worker, `gate_cli.run_job`. It runs jobs built by `gate_cli.build_jobs`
  from Drafts' `worlds_v3_draft.json`: one roster-member job per call, horizon 100, the world's
  first episode, replicate 0. A stochastic member uses action seed
  `replicate_seed(world, episode, 0)`, as in the screen.
- **Members.** `entity_planner` × {`round_robin`, `proportional`, `makeable_weighted_whole`,
  `makeable_split`}, `noop` × `even_split` and `random` × `random`, plus `stock_aware` ×
  `proportional` (notes/5.2.md, departure 1).
- **Worlds.** For each (family, regime) cell I timed the **most loaded** development gate world
  (largest k_c × m_q) of **each choice level** the cell holds, and every member is priced at the
  max over those worlds. Each price is a load-based bound on its cell (by k_c × m_q), not a
  per-world guarantee (see Uncertainties):
  - `ws_loaded` calm: dense `dev-ws_loaded-12-calm-00` (k_c·m_q 7.1) and f4
    `dev-ws_loaded-12-calm-01` (13.8, the cell's maximum);
  - `ws_loaded` shocked: dense `dev-ws_loaded-12-shocked-00` (12.0, the cell's maximum) and f4
    `dev-ws_loaded-12-shocked-01` (5.1);
  - `ws_wide` calm: `dev-ws_wide-42-calm-01` (37.2, ρ 2.01), the cell's maximum;
  - `ws_wide` shocked: `dev-ws_wide-42-shocked-01` (16.4), the cell's maximum;
  - one v2 world, `dev-sparse_wide-12-calm-03`, for the 0.646 check. It is the world on which
    add-m3-development-audit derived the factor.
  - Round 0 timed only one world per `ws_loaded` cell (dense calm, f4 shocked) and called it the
    cell's most loaded, which was wrong for `ws_loaded`: the f4 calm and dense shocked worlds are
    more loaded. Review round 1 caught this. The two missing worlds are now timed, and the
    numbers below include them.
- **Raw lines** are in `probes/timing_screen_v3.jsonl`: 54 lines, 52 of them at horizon 100. Each
  line carries the load average, MemAvailable and peak RSS.
- **Extrapolation.**
  `/srv/research/tokenomics/openspec/changes/add-gate-v3/probes/extrapolate_screen_v3.py` builds
  the real job lists with `gate_cli.build_jobs` over the Drafts registry's development gate worlds
  and rosters. It prices each job and simulates the spawn pool:
  - jobs are submitted in `build_jobs` order (world, episode, member), as `gate_cli._execute`
    submits them, and each idle worker takes the next job;
  - each pool adds 3.5 s × 0.646 of worker start, and each run adds 60 s of parent work.
  - Outputs: `probes/extrapolate_screen_v3.json` (estimate) and
    `probes/extrapolate_screen_v3.central.json` (central).

**Local box.** 2 CPUs, shared, one command at a time, `--workers 1`, `nice -n 19`,
`OMP/MKL/OPENBLAS_NUM_THREADS=1`.
- Every horizon-100 command ran with load ≤ 2.15 and MemAvailable ≥ 721 MB (the round-1
  re-measure at load < 1). Peak RSS was about
  50 MB per process, since roster-only jobs import no torch.
- Two earlier attempts stalled when other sessions' test runs pushed the load to about 6 and
  MemAvailable to about 150 MB. They wrote no line. After that the probe refuses to start a job
  while the load is above 4 (`--guard-load 4`), and those cells were re-measured when the box was
  quiet.
- No 42-producer horizon-100 episode swapped. The longest command was 67.4 s, so nothing had to
  be extrapolated from a shorter horizon. The horizon-12 scout lines are tagged `h12-scout` and
  are not used.

### Measured seconds (local, horizon 100, first episode; † = system death)

| world | choice | ρ | k_c·m_q | EP/RR | EP/prop | EP/MWW | EP/MS | noop/ES | random/random | stock_aware/prop |
|---|---|---|---|---|---|---|---|---|---|---|
| dev-sparse_wide-12-calm-03 (v2) | f2 | – | – | 0.82 | 0.80 | 0.89 | 0.87 | 0.09 † | 0.73 † | 0.72 |
| dev-ws_loaded-12-calm-00 | dense | 0.49 | 7.1 | 1.97 | 2.45 | 2.65 | 2.40 | 0.73 † | 2.48 | 3.16 |
| dev-ws_loaded-12-calm-01 | f4 | 0.38 | 13.8 | 2.36 | 2.91 | 2.91 | 2.76 | 0.40 † | 2.36 † | 2.46 |
| dev-ws_loaded-12-shocked-00 | dense | 0.35 | 12.0 | 2.24 | 2.55 | 2.22 | 2.33 | 0.49 † | 2.40 | 2.06 |
| dev-ws_loaded-12-shocked-01 | f4 | 0.98 | 5.1 | 2.09 | 1.86 | 1.82 | 1.92 | 0.22 † | 2.65 | 2.87 |
| dev-ws_wide-42-calm-01 | f14 | 2.01 | 37.2 | 31.18 | **67.37** | 31.90 | 45.68 | 6.88 † | 42.53 | 41.46 |
| dev-ws_wide-42-shocked-01 | f14 | 0.61 | 16.4 | 27.63 | 54.70 | 30.70 | 36.08 | 9.65 † | 42.73 | 37.53 |

- **`ws_loaded`:** on the more loaded world of each cell the EP class prices rise against the
  round-0 world by 1.10 / 1.19 (calm, whole / splitting) and 1.07 / 1.33 (shocked). The calm-01
  timings sit with the reviewer's own (EP/RR 2.59 s against 2.36 s here).
  `ws_loaded` is a small share of either run, so totals move little.
- **Splitting routers cost most at 42 f14.** `proportional` is 2.0–2.2 × `round_robin`, and
  `makeable_split` 1.3–1.5 ×. Whole routers (RR, MWW) cost the same as each other.
- These sit with M4's measurements: on less loaded f14 worlds M4 timed `round_robin` at
  19.4–23.1 s (m4 sizing.md §EXP-0057), and the earlier m3 figures were 22.6–29.0 s for RR and
  27.8–53.0 s for proportional.
- **The 0.646 check.**
  - On the v2 world the surviving members took 0.72–0.89 s (mean 0.82 s). The m3 measurement on
    the same world was 0.685 s per surviving run, over EXP-0047's 48-member mix.
  - That gives a factor of **1.197**. It is either a slower box today or `entity_planner`'s
    members being slower than the mix average; the two cannot be separated here.
  - The estimate assumes the worst case: v2 runs are scaled up by 1.197, and today's region
    timings are used undivided. The **central** variant reads the factor as box slowdown, which
    lowers every number by about 15–17%.
  - **Reproduction.** On the v2 world the four probed members that EXP-0047 also ran
    (EP/proportional, noop/even_split, random/random, stock_aware/proportional) give EXP-0047's
    units exactly.
- **Determinism** (verify item). I reran the shocked `ws_wide` world, `dev-ws_wide-42-shocked-01`,
  for EP/RR and for the two stochastic members EP/MWW and random/random. Units equal the first run
  for all three: 11743, 12926 and 1830. The rerun lines are tagged `rerun`.

### Price models

- **v2 worlds:** EXP-0047's job mix as timed locally by m3 (0.581 s per run at 12 producers,
  2.642 s at 42, row-weighted over survived and died runs) × the 1.197 factor × 0.646. On a pod,
  EXP-0047 realized exactly this per-run cost without the factor. The promoted routers on the v2
  world cost the same as the v2 routers (0.82–0.89 s).
- **Region worlds, class (the estimate).** Each member is priced at its measured class, taking
  the max over the measured worlds of its family and regime:
  - EP × whole routers (RR, RW, MWW): max(RR, MWW);
  - EP × splitting routers (the other 8): max(proportional, MS);
  - noop: noop/ES;
  - random producer: random/random;
  - stock_aware and obs_stock_aware: stock_aware/prop;
  - the producers never timed (always_restore, always_both, restore_when_low): the cell's
    slowest measured member.
- **Region worlds, upper:** every member at the cell's slowest measured member.
- **Wave-2 roster (the model):** `entity_planner` × 11 plus 2 non-EP members, one of them
  stochastic. That is 13 members, 4 stochastic and 29 runs per world-episode, D3's "≈ 13 members,
  4 stochastic". The real W2 is decided by wave 1.
- **Reserves:** none are run in these totals. See the contingency below.
- **Billing:** billed vCPU-h = vCPU × (setup + driver wall). The setup is either **observed**,
  about 1 min on recent pods, or the **10-min planning basis**. Stop = 2 × billed on the planning
  basis.

### §pilot (task 6.1)

The pilot is a dry-run screen with the pilot roster (`entity_planner` × 11, 23 runs per
world-episode) on all 36 development gate worlds (24 v2 + 6 `ws_loaded` + 6 `ws_wide`), with no
reserves: 192 world-episodes, 4,416 jobs.

| model | pod compute vCPU-h (sparse_wide / ws_loaded / ws_wide) |
|---|---|
| **class (estimate)** | **7.43** (1.02 / 0.34 / 6.06) |
| upper | 9.26 |
| central (class) | 6.20 |

| shape | driver wall | longest job (pod) | workers busy | billed, observed | **billed, planning** | **stop = 2 × planning** |
|---|---|---|---|---|---|---|
| **cpu32** | **15.3 min** | 43.5 s | 0.97 | 8.7 | **13.5** | **27.0** (51 min of cpu32 pod life) |
| cpu16 | 29.2 min | 43.5 s | 0.99 | 8.1 | 10.5 | 20.9 (78 min of cpu16 pod life) |

- **Recommended shape: cpu32**, by the prefer-larger-pods rule (largest secure CPU pod first,
  workers = vCPU). It costs 13.5 billed on the planning basis and 8.7 on the observed one, with
  about 15 min of driver wall, and a stop of 27.0.
- **Fallback: cpu16**, at 10.5 billed and a stop of 20.9. On the upper model it is 12.2, with a
  stop of 24.5.
- **No reduction is needed.** Every shape and model stops ≤ 40; the largest is cpu32 upper at
  30.4.
- **Against task 6.1 and D10.** Task 6.1 registers "cpu16, ≈ 7 billed vCPU-h (≈ 5.1 compute),
  hard stop 14". That is too low: the measured compute is 7.4, not 5.1, so cpu16 bills 10.5 with a
  stop of 20.9. The difference is `ws_wide`. D3 assumed about 19 pod-s per f14 run; the class
  model averages about 30 pod-s on the most loaded worlds, because the splitting routers dominate
  (EP/prop costs 43.5 pod-s). 6.1's resources line needs the supervisor's re-size; it is not
  edited here.

### §screen (task 7.1)

- **Wave 1:** all 88 draft members (216 runs per world-episode) on the 24 v2 and 6 `ws_loaded`
  development gate worlds.
- **Wave 2:** the modelled W2 (29 runs per world-episode) on the 6 `ws_wide` worlds.
- Both waves run in one pod run, one pool each.

| variant | jobs | pod compute vCPU-h (sw / repro / ws_loaded / ws_wide), class | upper | central |
|---|---|---|---|---|
| no reduction | 35,488 | 20.18 (9.57 / – / 3.20 / 7.41) | 23.17 | 16.86 |
| reduction 1 (shocked region worlds at 5 episodes) | 33,038 | 17.02 (9.57 / – / 2.23 / 5.22) | 19.21 | 14.22 |
| reductions 1 + 2 (also reuse EXP-0047's v2 rows for the 48 v2-draft members; reproduction check: 1 world-episode per (size, regime) × 48 members) | 20,638 | 12.73 (5.14 / 0.14 / 2.23 / 5.22) | 14.92 | 10.63 |

Class model, driver wall = the two pool walls plus parent; longest job 43.5 pod-s in every
variant:

| variant | shape | driver wall (wave 1 + wave 2) | billed, observed | billed, planning | stop = 2 × planning | ≤ 40? |
|---|---|---|---|---|---|---|
| no reduction | cpu32 | 39.2 min (24.0 + 14.2) | 21.5 | 26.3 | 52.5 | no |
| no reduction | cpu16 | 77.0 min (48.0 + 28.0) | 20.8 | 23.2 | 46.4 | no |
| reduction 1 | cpu32 | 33.3 min (22.2 + 10.1) | 18.3 | 23.1 | 46.2 | no |
| reduction 1 | cpu16 | 65.1 min (44.3 + 19.8) | 17.6 | 20.0 | 40.06 | no (upper model: 44.4) |
| **reductions 1 + 2** | **cpu32** | **25.2 min (14.1 + 10.1)** | **14.0** | **18.80** | **37.6** (70 min of cpu32 pod life) | **yes** (upper model: 41.7) |
| reductions 1 + 2 | cpu16 | 49.0 min (28.2 + 19.8) | 13.3 | 15.7 | 31.5 | yes (upper model: 35.8) |

- **D3's rule** applies the reductions in order, only while 2 × billed exceeds 40.
- **Recommended: cpu32 with reductions 1 + 2.** That is 18.8 billed on the planning basis
  (14.0 observed), about 25 min of driver wall, and a stop of 37.6. On cpu32, reduction 1 alone
  leaves the stop at 46.2, so reduction 2 is needed.
  - Reduction 2 needs its reproduction check before the reuse: one world-episode per
    (size, regime) × all 48 v2-draft members, which must match EXP-0047 exactly. It costs 0.14
    compute and is included.
  - D3 records the reductions in `spec.json` and the registry (task 3.1's flags
    `--region-shocked-episodes 5` and `--reuse-rows <EXP-0047 dir>`).
- **cpu16 with reduction 1 only** now stops at 40.06 on the estimate (44.4 on the upper model),
  just over the cap, so it does not qualify. At round 0, with the under-priced `ws_loaded`, it sat
  at exactly 40.0.
- **On the observed setup basis**, reduction 1 alone fits cpu32: 2 × 18.3 = 36.6. If the
  supervisor adopts the observed basis for stops, reduction 2 and its reproduction dependency
  could be dropped. The planning basis is the convention used so far (m4 sizing.md), so the
  recommendation follows it.
- **Reserve contingency (not in the totals).**
  - Zero-baseline replacement never fired in EXP-0047. Region worlds, however, also get
    bar-death replacement (D3 step 3).
  - Suppose each of the 4 region gate groups consults one reserve: one calm reserve at 3 episodes
    and one shocked reserve at 5 (after reduction 1), per family.
  - That adds about 0.8 compute in wave 1 (`ws_loaded`: 8 world-episodes × 216 runs at about
    1.6 pod-s each) and about 1.9 in wave 2 (`ws_wide`: 8 × 29 runs at about 29 pod-s each).
  - Each extra reserve sub-wave is a separate pool, about 3–5 min of cpu32 wall.
  - About 2.7 compute plus about 3 vCPU-h of tail would raise the billed to about 24.5. That is
    within the 37.6 stop.
- **Against D3 / D10.** D3 estimated about 16.4 compute and D10 about 18 billed on cpu32 with a
  stop of 36, all without reductions. The measured compute without reductions is 20.2 (central
  16.9), so the unreduced stop of 52.5 exceeds 40. With D3's pre-registered reductions 1 + 2 the
  cpu32 run lands at 18.8 billed with a stop of 37.6, close to D10's line.

### Tranche G1 launch fit (65 vCPU-h, D10)

Each check is the **estimated billed spend of the earlier runs (class model, planning basis; not
the "central" variant)** plus this run's stop, on the recommended shapes. D10 calls this sum
"central billed spend", but the figures here are the class-model estimates. The teacher-read
and sealed-screen stops are D10's.
- pilot: 0 + 27.0 = 27.0 ✓;
- screen: 13.5 + 37.6 = 51.1 ✓;
- 42-producer teacher read: 13.5 + 18.8 + 40 (the largest stop its probe may set) =
  **72.3 > 65 ✗**;
- sealed screen: 13.5 + 18.8 + 12 + 5 = 49.3 ✓.

The teacher-read check misses by 7.3. Moving the pilot to cpu16 lowers it to 69.3, still a
miss. With the central variant's earlier spend (12.2 + 16.7) it would be 68.9, also a miss. This goes to the supervisor, to resize G1 or reorder, per D10. Nothing here edits D10 or
tasks.md.

### Uncertainties

- **The 1.197 factor.** It is box slowdown or member mix; the estimate assumes the worse
  reading. The central variant is about 15–17% lower.
- **Only the most loaded world per choice level** of each region cell was timed, at its first
  episode. Other worlds of the cell are priced at the max over those worlds, which bounds them if
  load drives cost: `ws_wide` gate worlds span k_c·m_q 2.4–37.2. Cost is not strictly
  monotone in k_c·m_q (e.g. `random` dies on calm-01), so this is a load-based bound, not a
  guarantee per world.
- **Untimed producers.** always_restore, always_both and restore_when_low were never timed. They
  are priced at the world's slowest member. On v2 worlds they ride on EXP-0047's realized
  per-run cost.
- **W2 is modelled.** D3's ≈ 13 members are a model; if wave 1 carries more winners, wave 2
  grows by about 0.25 compute per extra deterministic non-EP member.
- **The 0.646 factor** comes from EXP-0047's job mix. On EXP-0052 the realized driver vCPU-h was
  0.90 × the estimate made with it (m4 sizing.md §EXP-0057).

**Supervisor decision (2026-11-02, G1).** Task 5.2's measured costs make the teacher read's
launch-fit 13.48 + 18.80 + 40 = 72.3 > 65. Under the user's grant (gate-v3 budget from the M4
tranche under the supervisor's authority; design D10), **tranche G1 is resized to 75 vCPU-h**,
separate from M4's tranche A; run order unchanged. Pilot on cpu32 (stop 27.0), screen on cpu32
with D3 reductions 1 + 2 (stop 37.59). tasks.md 6.1 / 7.1 Resources lines are re-sized to these
rows in the next gate-v3 plan pass (carry-forward). Recorded in
add-m4-orderer-redesign/notes/user-decisions.md as D10 requires.

## §attainability (task 5.1)

**Question.** Does the offline script `probes/attainability_v3.py` reproduce the review's numbers
behind design D3 / Context (headroom, perfect-fill) on the recorded gate rows, and the D3
routing-rule table on EXP-0051's screen rows?

**Inputs.**
- **Gate rows:** EXP-0047 `episodes.csv` (v2 screen, 48 draft members), with the frozen v2 roster's
  six `entity_planner` members kept. For "v3" they are joined by EXP-0048's `entity_planner` rows
  for `round_robin`, `even_split_rotating` and `random_whole` (EXP-0048 reproduces EXP-0047's
  shared members exactly), as in the review's `sw_headroom.py` / `sw_maxratio.py`.
- **Screen rows:** EXP-0051 `artifacts/episodes.csv`, grouped by `worlds.csv`'s (size, choice) in
  ρ ∈ (0.28, 3.1], anchors excluded.

### Headroom (median over worlds of the argmax member's fill)

| Member set | sparse_wide / 12 | sparse_wide / 42 | Design |
|---|---|---|---|
| v2 (frozen roster v2) | **0.9037** | **0.8749** | 0.9037 / 0.8749 ✓ |
| v3 (+ RR, ESR, RW) | **0.9414** | **0.8921** | 0.9414 / 0.8921 ✓ |

### Perfect-fill ratio (Σ ordered units / Σ hindsight baseline per world, mean over worlds)

| Member set | 12 calm | 12 shocked | 42 calm | 42 shocked |
|---|---|---|---|---|
| v3, this script | **1.0519** | **1.0988** | **1.0972** | **1.1445** |
| v3, design Context | 1.052 | 1.099 | 1.097 | 1.137 |
| v2, this script | **1.0841** | **1.1886** | 1.1210 | 1.1790 |
| v2, design Context | 1.084 | 1.189 | – | – |

- **Five of the six design numbers reproduce to 3 decimals.**
- **v3 42 shocked: 1.1445, not 1.137.** The review's `sw_maxratio.py`, rerun, prints 1.1368 (and v2
  42 shocked 1.1712). It takes each episode's ordered units from whichever frozen member's row
  comes first in EXP-0047's CSV. On 1 of the 40 42-producer shocked episodes that row is a member
  that died, whose `ordered_units` count only the cycles it played. That truncated count pulls the
  world's ratio down.
- **The sensible definitions all give 1.144:**
  - the argmax member's ordered units: 1.1445;
  - the largest ordered units over members: 1.1445;
  - 1 / argmax fill: 1.1442;
  - a per-episode mean: 1.1444.
- So 1.137 is an artifact of the review's row choice. The conclusion stands either way: 42 shocked
  is attainable against its 1.10 margin, and 12 shocked is not (1.0988 < 1.10).

### Routing rule (EXP-0051 screen rows, one episode per world, `--floor cut-only`)

| Slice, ρ in (0.28, 3.1] | Worlds | Share with reach_gain ≥ 0.05 | Reading | `routing_rule_check.py` / D3 |
|---|---|---|---|---|
| 42 sparse_f14 | 16 | **0.75** | routing_matters | 0.75 matters ✓ |
| 42 dense | 18 | **0.39** | routing_matters | 0.39 matters ✓ |
| 12 dense | 107 | **0.21** | routing_flat | 0.21 flat ✓ |
| 12 sparse_f4 | 111 | **0.21** | routing_flat | 0.21 flat ✓ |
| 12 sparse_f2 | 97 | **0.05** | routing_flat | 0.05 flat ✓ |
| 42 sparse_f2 | 16 | **0.00** | routing_flat | 0.00 flat ✓ |
| 42 sparse_f4 | 11 | 0.09 | routing_flat | (not in D3's table) |
| 42 sparse_f7 | 16 | 0.31 | routing_flat | (not in D3's table) |

- `cut-only` is the reading D3's table used: one episode per world, so the 0.05 cut stands in for
  the floor.
- EXP-0051 has no `even_split_rotating` rows, so 8 of the 9 blind routers enter.
- The pre-registered floors are the default and apply to the screen's own rows (task 3.1).
- The review's independent `routing_rule_mine.py`, which reads `worlds.csv` and not the episode
  rows, gives the same eight shares.

**Commands** (from the repo root, each under 2 s):

```
python3 openspec/changes/add-gate-v3/probes/attainability_v3.py headroom \
  --episodes experiments/EXP-0047-registry-v2-calibration/episodes.csv@<6 frozen v2 members> \
  --episodes experiments/EXP-0048-random-routing-diagnosis/artifacts/episodes.csv@entity_planner/round_robin,entity_planner/even_split_rotating,entity_planner/random_whole
python3 openspec/changes/add-gate-v3/probes/attainability_v3.py routing \
  --episodes experiments/EXP-0051-headroom-atlas-screen/artifacts/episodes.csv \
  --worlds-csv experiments/EXP-0051-headroom-atlas-screen/worlds.csv --rho-band 0.28,3.1 \
  --slice choice --floor cut-only
```

## Revision 2026-11-30: under the budget-first fund (design.md "Revision", tasks 14.1 and 14.2)

Every number above was measured under today's fund rule and priced an 88-member roster; the draft now has 110
members (R2) and plays `spend_cutoff`. The pilot (≈ 13.5 vCPU-h billed) and the screen with reductions 1 + 2
(≈ 18.8) are therefore priors only. Task 14.2 measures the seconds again on the worker and replaces them here;
each run's stop is 1.5 × its new estimate, counted from job start, and a stop above 40 vCPU-h goes to the user.
Machine: the largest dedicated x86 type that creates, workers = vCPU. Tranche for 14.2: 12 vCPU-h.


### Measured under `spend_cutoff` (task 14.2, 2026-11-30)

**Method.** One Hetzner `ccx53` (32 vCPU, AMD EPYC-Milan, x86), tree of `08e9d1e5` proved byte-equal.
`probes/timing_screen_v3.py --worlds gate --members classes --workers 32` timed every development gate world (36)
× one member per pricing class (19: `entity_planner`, `entity_planner_buyahead_k4` and `entity_planner_buyahead_k5_rf5`
× round_robin / makeable_weighted_whole / proportional / makeable_split, and noop / random / stock_aware /
obs_stock_aware / always_restore / always_both / restore_when_low at their class router): 684 jobs, the world's first
episode, replicate 0, horizon 100, TTL 2 (no `orderTtl`), every row under `spend_cutoff` (job and row). The pool ran
32 jobs at once, the screen's own load, so a timing is a worker-second on the machine type that runs the pilot and the
screen; no machine factor. Raw lines: `probes/timing_screen_v3_spend_cutoff.jsonl` (684, 0 failed); 5,303 CPU-s, 2 min
47 s of wall. Extrapolation: `probes/extrapolate_screen_v3.py` (14.1 review fix 1: each job priced at its own world's
measurement of its class), output `probes/extrapolate_screen_v3_spend_cutoff.json`.

**Seconds per member class** (mean over the family's development gate worlds, max in brackets):

| member | sparse_wide 12 | ws_loaded 12 | sparse_wide 42 | ws_wide 42 |
|---|---|---|---|---|
| entity_planner / round_robin | 0.97 (1.00) | 2.27 (2.84) | 5.45 (5.53) | 28.7 (36.7) |
| entity_planner / makeable_weighted_whole | 1.02 (1.04) | 2.42 (3.10) | 5.57 (5.67) | 29.7 (39.3) |
| entity_planner / proportional | 0.99 (1.03) | 2.65 (3.79) | 5.39 (5.48) | 54.3 (99.1) |
| entity_planner / makeable_split | 1.02 (1.06) | 2.66 (3.54) | 5.60 (5.70) | 41.3 (56.2) |
| buyahead_k4 / round_robin | 0.93 (0.97) | 2.19 (2.75) | 5.25 (5.35) | 28.3 (36.4) |
| buyahead_k4 / makeable_weighted_whole | 0.99 (1.02) | 2.31 (2.94) | 5.42 (5.49) | 29.6 (38.7) |
| buyahead_k4 / proportional | 0.95 (1.01) | 2.56 (3.69) | 5.23 (5.36) | 52.6 (94.5) |
| buyahead_k4 / makeable_split | 1.01 (1.05) | 2.49 (3.22) | 5.46 (5.56) | 38.0 (51.4) |
| buyahead_k5_rf5 / round_robin | 0.94 (0.98) | 2.15 (2.62) | 5.29 (5.35) | 29.0 (39.2) |
| buyahead_k5_rf5 / makeable_weighted_whole | 0.98 (1.03) | 2.28 (2.74) | 5.43 (5.53) | 30.3 (42.4) |
| buyahead_k5_rf5 / proportional | 0.95 (0.98) | 2.30 (3.01) | 5.29 (5.52) | 45.3 (87.5) |
| buyahead_k5_rf5 / makeable_split | 0.99 (1.03) | 2.44 (3.19) | 5.46 (5.55) | 41.4 (78.7) |
| noop / even_split | 0.11 (0.14) | 0.49 (0.85) | 0.61 (0.68) | 7.0 (11.3) |
| random / random | 0.91 (1.15) | 2.66 (2.93) | 3.84 (4.35) | 41.3 (47.8) |
| stock_aware / proportional | 0.85 (0.91) | 2.14 (2.90) | 5.00 (5.13) | 35.5 (48.2) |
| obs_stock_aware / proportional | 0.45 (0.48) | 0.86 (1.26) | 2.37 (2.46) | 10.4 (15.6) |
| always_restore / proportional | 0.89 (0.94) | 1.95 (2.59) | 5.16 (5.27) | 27.7 (42.4) |
| always_both / proportional | 1.00 (1.07) | 2.11 (2.74) | 5.67 (5.80) | 29.3 (47.7) |
| restore_when_low / proportional | 0.71 (0.76) | 1.81 (2.44) | 4.50 (4.55) | 26.0 (38.5) |

- The buy-ahead producers cost what `entity_planner` costs (within ±10% per cell); splitting routers on `ws_wide` cost
  1.5–1.9 × whole ones, as in 5.2. The longest job is 99.1 s (`entity_planner / proportional` on a `ws_wide` world).
- `sparse_wide` at 42 producers is now timed per world (5.2 priced the v2 worlds from EXP-0047's mix): about 5.4 s a run.

**D3 reduction 2 is not available under the rule** (14.1 note): EXP-0047's rows were played under today's rule, so its
reproduction check fails and refuses the run. The screen is sized without it.

**Rule (sizing revision):** estimate = vCPU × driver wall (both pools + 60 s parent), counted from job start; stop =
1.5 × estimate. "Billed" adds 4 min of worker life outside the driver (create, install, staging, pull, delete; 14.2
used 3.7). Class model = each job at its class's measurement on its own world (first episode for every episode);
upper = each job at its world's slowest class.

#### §pilot (task 6.1) under the rule
Pilot roster (`entity_planner` × 11, 23 runs per world-episode), all 36 development gate worlds, no reserves: 4,416 jobs.

| shape | model | compute vCPU-h | driver wall | estimate | **stop (1.5 ×)** | stop as wall | billed with setup |
|---|---|---|---|---|---|---|---|
| **ccx53 (32)** | **class** | 11.83 | **23.9 min** | **12.76** | **19.13** | 35.9 min | 14.89 |
| ccx53 (32) | upper | 14.57 | 29.2 min | 15.59 | 23.38 | 43.8 min | 17.72 |
| ccx43 (16) | class | 11.83 | 46.1 min | 12.30 | 18.45 | 69.2 min | 13.36 |
| ccx33 (8) | class | 11.83 | 90.6 min | 12.08 | 18.12 | 135.9 min | 12.61 |

- By family: `sparse_wide` 2.71, `ws_loaded` 0.53, `ws_wide` 8.60 vCPU-h (class).
- **Stop ≤ 40 on every shape and model.** Against 5.2's prior (13.5 billed on cpu32): about the same, the rule's
  slower `ws_wide` runs offset by the measured worker.

#### §screen (task 7.1) under the rule
Wave 1: the 110-member draft (262 runs per world-episode) on the 24 v2 and 6 `ws_loaded` development gate worlds.
Wave 2: W2 on the 6 `ws_wide` worlds. W2 is decided by wave 1, so two models: **base** = `entity_planner` × 11 + 2
non-EP members (13 members, 29 runs, 5.2's model) and **upper** = the three planning producers × 11 + the same 2
(35 members, 75 runs; if the buy-ahead members win wave-1 episodes, as they should under the rule, W2 holds them).

| variant | W2 | jobs | compute (sw / ws_loaded / ws_wide), class | ccx53 driver wall (wave 1 + 2) | **estimate** | **stop** | stop as wall | billed with setup | upper-model stop |
|---|---|---|---|---|---|---|---|---|---|
| reduction 1 | base | 39,938 | 34.10 (23.57 / 3.25 / 7.28) | 65.7 min (50.4 + 14.3) | **35.0** | **52.5** | 98.5 min | 37.2 | 70.3 |
| reduction 1 | upper | 40,950 | 45.20 (23.57 / 3.25 / 18.38) | 86.2 min (50.4 + 34.9) | **46.0** | **69.0** | 129.3 min | 48.1 | 93.7 |
| no reduction | base | 42,848 | 38.81 (23.57 / 4.71 / 10.53) | 74.5 min (53.1 + 20.4) | 39.7 | 59.6 | 111.7 min | 41.9 | 79.8 |
| no reduction | upper | 44,320 | 54.73 (23.57 / 4.71 / 26.45) | 104.1 min (53.1 + 50.0) | 55.5 | 83.3 | 156.1 min | 57.6 | 113.6 |

- ccx43 / ccx33 give the same vCPU-h (busy ≥ 0.99) at 2× / 4× the wall (reduction 1, W2 base: 129.5 / 257.2 min).
- **No variant stops ≤ 40.** The smallest is reduction 1 with W2 base on ccx53: estimate 35.0, stop 52.5 (98.5 min).
  It goes to the director and the user before any launch (sizing revision). Since R6 (add-partial-delivery) the screen
  will run under partial delivery, so these numbers are a prior for that run too; they change with the rule.
- **Why it grew:** wave 1's v2 worlds are now played in full (no reduction 2): `sparse_wide` is 23.6 of 34.1 compute,
  of which the twelve 42-producer v2 worlds (3 or 10 episodes × 262 runs at about 5.4 s) are about 17. 5.2's
  recommended run (reductions 1 + 2) priced the v2 worlds at 5.1.
- **Uncertainties:** the first episode stands for every episode of a world; W2 is modelled; reserves (zero-baseline and
  bar-death replacement) are not in the totals; the probe ran at full load, so a screen run on the same type should
  match it.

**14.2 cost:** worker life 4.47 vCPU-h of the 12 tranche (10 stop): setup 1.1, suite 1.7 (3,732 passed, 4 skipped,
1 deselected, 0 failed on `08e9d1e5`), probe 1.5, pulls and delete 0.2.

### Re-timed under both delivery rules (after task 14.3, 2026-11-30)

**Method.** As 14.2, on the 14.3 commit `50112957` (tree proved byte-equal) and the rebuilt drafts (registry
`e9182777…`, roster `f811dfbe…`, pilot `18551343…`). One Hetzner `ccx53` (32 vCPU, x86), every job under
`spend_cutoff`, TTL 2. The probe timed every development gate world (36) × the 19 pricing classes, first episode,
replicate 0, 32 jobs at once, twice:
- under `by_part` (the registry's rule; every line and row read back `by_part`) →
  `probes/timing_screen_v3_spend_cutoff_by_part.jsonl`: 684 lines, 0 failed, 4,633 CPU-s, longest 61.9 s;
- under all-or-nothing (`--delivery all_or_nothing`, the rule stripped from the jobs) →
  `probes/timing_screen_v3_spend_cutoff_all_or_nothing.jsonl`: 684 lines, 0 failed, 4,963 CPU-s, longest 91.5 s.

Extrapolation `probes/extrapolate_screen_v3.py --delivery registry|all_or_nothing` →
`probes/extrapolate_screen_v3_spend_cutoff_{by_part,all_or_nothing}.json` (the same rule as 14.2: each job at its own
world's class measurement; estimate = vCPU × driver wall from job start; stop = 1.5 × estimate; billed adds 4 min).

**Seconds per class** (mean over the family's development gate worlds; all-or-nothing | `by_part`):

| member | sparse_wide 12 | ws_loaded 12 | sparse_wide 42 | ws_wide 42 |
|---|---|---|---|---|
| entity_planner / round_robin | 0.90 \| 0.92 | 2.07 \| 2.08 | 5.05 \| 5.09 | 26.9 \| 26.8 |
| entity_planner / makeable_weighted_whole | 0.94 \| 0.95 | 2.23 \| 2.25 | 5.21 \| 5.23 | 27.8 \| 28.1 |
| entity_planner / proportional | 0.91 \| 0.93 | 2.47 \| 2.35 | 4.99 \| 5.06 | 51.3 \| 34.5 |
| entity_planner / makeable_split | 0.97 \| 0.96 | 2.47 \| 2.42 | 5.16 \| 5.27 | 39.4 \| 33.2 |
| buyahead_k4 / round_robin | 0.88 \| 0.87 | 2.00 \| 2.03 | 4.91 \| 4.92 | 26.0 \| 26.2 |
| buyahead_k4 / makeable_weighted_whole | 0.92 \| 0.93 | 2.16 \| 2.18 | 5.03 \| 5.06 | 27.3 \| 28.2 |
| buyahead_k4 / proportional | 0.90 \| 0.89 | 2.39 \| 2.27 | 4.92 \| 4.92 | 49.6 \| 34.3 |
| buyahead_k4 / makeable_split | 0.94 \| 0.94 | 2.32 \| 2.26 | 5.07 \| 5.13 | 35.7 \| 32.3 |
| buyahead_k5_rf5 / round_robin | 0.88 \| 0.89 | 2.03 \| 2.02 | 4.92 \| 4.92 | 26.7 \| 27.3 |
| buyahead_k5_rf5 / makeable_weighted_whole | 0.93 \| 0.93 | 2.16 \| 2.18 | 5.04 \| 5.04 | 28.3 \| 28.5 |
| buyahead_k5_rf5 / proportional | 0.88 \| 0.89 | 2.16 \| 2.14 | 4.92 \| 4.94 | 43.0 \| 34.4 |
| buyahead_k5_rf5 / makeable_split | 0.93 \| 0.93 | 2.27 \| 2.25 | 5.12 \| 5.15 | 39.1 \| 33.5 |
| noop / even_split | 0.10 \| 0.10 | 0.44 \| 0.45 | 0.57 \| 0.57 | 6.5 \| 6.5 |
| random / random | 0.84 \| 0.84 | 2.45 \| 2.51 | 3.58 \| 3.56 | 38.9 \| 37.2 |
| stock_aware / proportional | 0.78 \| 0.79 | 1.96 \| 2.05 | 4.64 \| 4.66 | 33.6 \| 32.6 |
| obs_stock_aware / proportional | 0.41 \| 0.41 | 0.80 \| 0.83 | 2.22 \| 2.22 | 9.5 \| 10.0 |
| always_restore / proportional | 0.82 \| 0.83 | 1.81 \| 1.83 | 4.83 \| 4.81 | 25.6 \| 25.9 |
| always_both / proportional | 0.94 \| 0.95 | 1.97 \| 1.98 | 5.35 \| 5.33 | 27.5 \| 27.5 |
| restore_when_low / proportional | 0.68 \| 0.68 | 1.68 \| 1.73 | 4.18 \| 4.21 | 24.1 \| 24.1 |

- Under `by_part` the splitting routers on `ws_wide` run 9–33% faster (`proportional` 43–51 s → 34 s, `makeable_split`
  36–39 s → 32–33 s; the longest job 91.5 s → 61.9 s); every other class is within a few percent of all-or-nothing.
  (14.2's all-or-nothing seconds on the same machine type were 5–11% higher per class, median 7%: machine variance
  between the two workers.)

**6.1, the pilot** (pilot roster `entity_planner` × 11, 36 development gate worlds, 4,416 jobs):

| rule | shape | compute | driver wall | estimate | **stop** | billed with setup |
|---|---|---:|---:|---:|---:|---:|
| `by_part` | **ccx53 (32)** | 9.50 | 19.3 min | 10.29 | **15.44** | 12.42 |
| `by_part` | ccx43 / ccx33 | 9.50 | 37.0 / 72.7 min | ≈ 10.0 | ≈ 15.0 | |
| all-or-nothing | **ccx53 (32)** | 11.23 | 22.8 min | 12.16 | **18.24** | 14.30 |

Upper model (every job at its world's slowest class), ccx53: stop 17.95 (`by_part`), 22.55 (all-or-nothing). Every
pilot stop is ≤ 40.

**7.1, the screen** (wave 1: the 110-member draft on the 24 v2 and 6 `ws_loaded` worlds; wave 2: W2 on the 6 `ws_wide`
worlds; base / upper W2 as in 14.2; D3 reduction 2 unavailable under the rules), ccx53 (32 vCPU), class model:

| variant | W2 | jobs | `by_part`: wall, estimate, **stop** | all-or-nothing: wall, estimate, **stop** |
|---|---|---:|---|---|
| no reduction | base | 42,848 | 66.5 min, 35.5, **53.2** | 69.9 min, 37.3, **55.9** |
| no reduction | upper | 44,320 | 90.7 min, 48.4, **72.6** | 97.8 min, 52.2, **78.3** |
| reduction 1 | base | 39,938 | 59.1 min, 31.5, **47.3** | 61.4 min, 32.8, **49.1** |
| reduction 1 | upper | 40,950 | 75.7 min, 40.4, **60.6** | 80.8 min, 43.1, **64.6** |
| reduction 1 + v2 at 42: 3 episodes | base | 32,602 | 44.0 min, 23.5, **35.2** | 46.3 min, 24.7, **37.1** |
| reduction 1 + v2 at 42: 3 episodes | upper | 33,614 | 60.6 min, 32.3, **48.4** | 65.7 min, 35.0, **52.6** |
| **reduction 1 + v2 at 42: 1 episode** | **base** | 26,314 | 30.8 min, 16.5, **24.7** | 33.2 min, 17.7, **26.6** |
| **reduction 1 + v2 at 42: 1 episode** | upper | 27,326 | 47.4 min, 25.3, **37.9** | 52.6 min, 28.0, **42.1** |

- **The director's variant** plays the twelve 42-producer v2 worlds of wave 1 (8 calm at 3 episodes, 4 shocked at 10:
  64 world-episodes) at their first n episodes, priced for n = 1 (12 world-episodes) and n = 3 (36). Those worlds are
  most of the screen's cost: `sparse_wide` is 22.0 of 30.7 compute (`by_part`, reduction 1). With n = 1 it falls to
  6.9, saving 15.1 compute-vCPU-h (the estimate 31.5 → 16.5, −48%; the stop 47.3 → 24.7); with n = 3 it saves 8.1
  (stop 35.2). The 12-producer v2 worlds and the region worlds are unchanged.
- **Stops ≤ 40 on ccx53:** under `by_part`, reduction 1 + v2-42 at 1 episode (24.7 base, 37.9 upper) and at 3
  episodes with the base W2 (35.2). Under all-or-nothing the same at 1 episode (26.6 base; upper 42.1 is over) and
  at 3 episodes base (37.1). Every other variant is over 40 and goes to the director and the user.
- ccx43 / ccx33 give the same vCPU-h at about 2× / 4× the wall (e.g. `by_part`, reduction 1 + v2-42 at 1 episode, base:
  60.2 / 118.7 min).
- Uncertainties as in 14.2: the first episode stands for a world's episodes; W2 is modelled; reserves are not in the
  totals.

**Re-time cost:** worker life 5.49 vCPU-h of the 8 stop (ccx53, 23:35:56Z → 23:46:14Z): setup 1.07, full suite 1.48
(**3,770 passed, 4 skipped, 1 deselected, 0 failed** on `50112957`), probe `by_part` 1.30, probe all-or-nothing 1.40,
marker → delete 0.25. The watchdog pulled (sha256 lists equal, 180 files) and deleted the worker; `hcloud server list`
shows only the research VM.

### Pilot re-estimated with the R8 members (task 6.1, after 14.4, 2026-12-01)

The pilot roster draft gains `k5_rf5` (`entity_planner_buyahead_k5_rf5`) with `makeable_weighted_whole` (stochastic,
R = 5) and with `makeable_split` (deterministic), each with its recorded contract (`joint_stack`): 13 members, 29 runs
per world-episode (was 23), `roster_v3_pilot_ep.json` `b2bf8863…`. Priced from the re-time's `by_part` seconds (both
`k5_rf5` classes were timed on every development gate world): `probes/extrapolate_pilot_v3_r8_by_part.json`.

| shape | jobs | compute | driver wall | estimate | **stop** | billed with setup |
|---|---:|---:|---:|---:|---:|---:|
| **ccx53 (32)** | 5,568 | 11.85 | 23.6 min | 12.58 | **18.86** | 14.71 |
| ccx43 (16) | 5,568 | 11.85 | 45.8 min | 12.21 | 18.31 | 13.27 |
| ccx33 (8) | 5,568 | 11.85 | 90.2 min | 12.02 | 18.03 | 12.56 |

Upper model (every job at its world's slowest class), ccx53: estimate 14.76, stop 22.13. The class model is the
planning basis (as 14.2 and the re-time): the stop 18.86 is within the director's 20. The order counts add no play.
