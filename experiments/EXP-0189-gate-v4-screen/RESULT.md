# EXP-0189: the two-wave screen of roster v4 on the draft registry v4 (add-gate-v4 rulings 18, 19, task 9.2): headroom passed

**Play only, no fit; not an acceptance read.** The screen that freezes candidate files for set v4. Freezing and
packaging the set is the director's (task 9.3).

## Plain English

**The question.** Set v4 has its hard worlds: the 88 `ws_heavy` worlds picked by EXP-0188. The gate measures a
candidate against the best member of a roster on each world, the hindsight baseline. This screen plays roster v4 on
the development worlds to fix that baseline and check that the worlds still leave room:
- roster v4 is 47 hand-written stacks, H36 + U11;
- the development worlds are 24 `ws_heavy` gate worlds and 24 `sparse_wide` guard worlds at each size.

It then writes the set's candidate files: the screened registry, the pruned roster and the side-effect parameters.

**How it runs.** It runs in two waves, as in v3:
- **Wave 1:** every member on every 12-producer world.
- **Wave 2:** the 42-producer worlds with W2, the wave-1 winners plus a fixed list (D3).

The baseline is read on the orders placed after cycle 30 (the warm-up W, D9). A timing step first prices the whole
screen. Over the screen line (65 vCPU-h, ruling 19) it would not play.

**Results:**
- **Headroom passed at both sizes.** The headroom check asks whether the median best fill on the gate worlds stays
  under 0.95, so that a candidate has room to do better. It does:
  - **12 producers:** median best fill 0.883;
  - **42 producers:** 0.861.
- **The baseline stacks.** No world needed a replacement: no world had a zero baseline and no baseline member died.
  One member, `random` × `makeable_weighted_whole`, never set a baseline and was pruned, so the frozen roster has 46
  members.
- **Who sets the baseline on the hard worlds:** the new U11 members, `k5_rf5x_nocap` (`entity_planner_buyahead_k5_rf5_ex_nocap`) with
  `even_split`, `makeable_split`, `even_split_rotating`, `proportional` or `blend_0.5`, and `k5_rf5x` with `random`,
  `even_split` or `shock_reactive`.
- **Still rising:** on most hard worlds, the best stack's fill is still climbing at cycle 100 at both sizes. That means
  the fill of the orders placed in cycles 76–100 is more than 0.05 above that of cycles 31–50:
  - calm worlds: 7 of 8 at each size;
  - shocked worlds: 2 of 4 at each size;
  - guard worlds: none.
- **The side-effect parameters.** X and Y are monitored, never deciding, under paired guards. X is 0.567 and Y 0.587
  on `ws_heavy`, against 0.748 and 1.0 on `sparse_wide`. The deciding guards are the paired ones: run-down by working
  capacity and the worst-served consumer, each 0.95 of the hindsight-baseline member's.
- **The paired stand-in table.** It asks how each member would fare against the guards if it were the candidate. Few
  members clear both 0.95 guards on the hard worlds (0 or 1 of 46 per size and regime). Most clear them on the guard
  worlds (36 to 41 of 46).

**What changes.** The candidate files of set v4 exist and are checked:
- the screened registry `worlds_v4.json`, version `e2452493…`;
- the roster `roster_v4.json`, 46 members, `b15b50fd…`;
- the parameters `side_effect_params_v4.json`, `4ca094cb…`.

Next: the `full` suite, then the director's freeze and packaging decision (task 9.3).

## Results

**Headroom** (`headroom.csv`; gate families only):

| family | size | gate worlds | median best fill after W | ceiling | passed |
|---|---:|---:|---:|---:|---|
| `ws_heavy` | 12 | 12 | 0.883 | 0.95 | yes |
| `ws_heavy` | 42 | 12 | 0.861 | 0.95 | yes |

**Attainability** (`attainability.csv`, reported, never gating). It is the mean ratio of a perfect fill to the
baseline per cell, against the regime's margin:
- `ws_heavy` alone: 1.196 / 1.204 at 12 (calm / shocked) and 1.241 / 1.144 at 42.
- Pooled by size and regime with the guards: 42 shocked reads 1.072 against its margin 1.10, flagged `unattainable`.
  The guard worlds' perfect-fill ratio is 1.0 (they saturate), which pulls the pooled cell down.

**The hindsight-baseline members** (the after-W argmax per world, over its episodes and replicates):
- `ws_heavy` at 12:
  - `k5_rf5x_nocap` × `even_split` and × `makeable_split`: 4 each;
  - × `even_split_rotating`: 2;
  - × `blend_0.5`: 1;
  - `k5_rf5x` × `even_split`: 1.
- `ws_heavy` at 42:
  - `k5_rf5x_nocap` × `even_split`: 3;
  - × `even_split_rotating` and × `makeable_split`: 2 each;
  - × `proportional`: 1;
  - `k5_rf5x` × `random` and × `shock_reactive`: 2 each.
- `sparse_wide`:
  - `k5_rf5x_nocap` × `shock_reactive`: 9 of 12 at 12, 10 of 12 at 42;
  - the rest `stock_aware` × `even_split_rotating` and `k4` × `shock_reactive`.

**X and Y** (`frozen/side_effect_params_v4.json`, monitored):
- `ws_heavy`: X 0.567, Y 0.587 (128 episodes);
- `sparse_wide`: X 0.748, Y 1.0 (small sample).

The file carries `run_down_measure` `working_capacity`, the paired margins 0.95 / 0.95, `full_orders_margin` 0.95,
`no_regression_margin` 0.98, and W = 30.

**The paired stand-in table** (`paired_stand_in.csv`; 46 members, each as if it were the candidate): members
clearing run-down ≥ 0.95, worst fill ≥ 0.95, and both:

| status | size | regime | run-down | worst fill | both |
|---|---:|---|---:|---:|---:|
| gate | 12 | calm | 7 | 1 | 1 |
| gate | 12 | shocked | 9 | 0 | 0 |
| gate | 42 | calm | 4 | 0 | 0 |
| gate | 42 | shocked | 7 | 1 | 1 |
| guard | 12 | calm | 42 | 41 | 41 |
| guard | 12 | shocked | 42 | 36 | 36 |
| guard | 42 | calm | 44 | 36 | 36 |
| guard | 42 | shocked | 42 | 36 | 36 |

**Rising** (`gate.is_rising` on the baseline member's rows, from the block cells; at 42 too, unrecorded):

| family | 12 calm | 12 shocked | 42 calm | 42 shocked |
|---|---:|---:|---:|---:|
| `ws_heavy` | 7 / 8 | 2 / 4 | 7 / 8 | 2 / 4 |
| `sparse_wide` | 0 / 8 | 0 / 4 | 0 / 8 | 0 / 4 |

**W2:** all 47 members; every U11 member was a wave-1 winner or in H36 ∪ U4.

## Validity

- **Rows:** 17,152 rows, 4,288 per family and size. `contract_failures.csv` is header-only, and the demand and shock
  digests are equal per world-episode. Deaths: 1,298 rows, 961 of them with the `random` producer; no baseline
  member died (`bar_deaths` empty).
- **The dataset, form (b):** 6,016 episodes, every 12-producer play of replicate 0 (128 world-episodes × 47 members);
  25 Parquet files, 2.21 GB. On the worker:
  - verified against its manifest;
  - `form_b_episodes` holds: the dataset's episodes are exactly the rows form (b) marks;
  - every recorded row's units equal `fill_by_placement_v2.sql`, after W, before W and by block (`run_report.json`
    `dataset_problems` empty).
- **Recompute MATCH on the worker:**
  - the screen re-derived from its own rows (`rederive/`);
  - the dataset checked again;
  - one episode replayed exactly.
- **On the research VM:**
  - every Parquet file's sha256 and size equal the manifest's, with no stray file;
  - one more episode replayed exactly (`dev-ws_heavy-12-shocked-03`, `k5_rf5x_nocap` × `shock_reactive`, 4.7 s).
  - The store's `verify` stops on its 400 MB memory cap at one large table here (`telemetry_state`), so the VM check
    hashes the files instead.

**Cautions.**
- The 42-producer worlds recorded no events (form (b)). Their rising flags come from the block cells of the rows.
- The pooled 42 shocked cell reads `unattainable` because the guards saturate; `ws_heavy` alone is attainable at
  every cell.
- One episode per gate world per member at replicate 0 timed the price; the measured wave 1 replaced it in the
  re-size.

## Run

- **Pre-registration:** `openspec/changes/add-gate-v4/notes/9.2.md`.
  - Attempt 1 at 7264e976 (sha256 `eb83537e…`).
  - Re-frozen for attempt 2 under ruling 19 at 6268f19d (sha256 `97d75983…`, checked by
    `screen4-scripts/launch_screen4.sh`).
- **Attempt 1** (`artifacts/attempt-1/`):
  - ccx53 181799595, run commit 7264e976;
  - timing step only: 376 plays, 2,487 CPU-s;
  - estimate 75.158 over the line of 55, with two reserves per 42-producer cell priced, so exit 3 before wave 1;
  - nothing frozen or recorded; 4.613 vCPU-h.
- **Ruling 19** (8414a5b4):
  - a ccx53, with the 42-producer reserves reported and not priced;
  - the line 65 before wave 1 and at the re-size;
  - the guard 97.5 (1.5 × 65).
- **Attempt 2:**
  - **Commits:** run commit 6268f19d; suite ledger complete at ec1e2f9c (c9dcb9eb's `test_screen_v4` green, small
    worker 181801228).
  - **Worker:** ccx53 181802137, launched in the foreground; the alive check passed.
  - **Timing:** estimate 60.195 vCPU-h, stop 90.293. The every-reserve upper end, 84.342, was reported only.
    `lower_stop.sh` lowered the guard, the state file and the watchdog from 97.5 at 00:46:48Z, keeping the created
    time.
  - **The re-size before wave 2:** wave 1 measured at 27,688 CPU-s; estimate 52.862, run.
  - **Play:** 00:43–02:08Z (1 h 25 min); checks to 02:09Z.
  - **Cost:** worker life **48.577 vCPU-h**, booked to G2.

## Events

- **Dataset:** `EXP-0189-gate-v4-screen` at
  `/srv/research/event-data/EXP-0189-gate-v4-screen/attempt-2/sc/screen/events/dataset` (outside git). Manifest:
  `artifacts/manifest.json`.
- **Intermediates:** the three checks held before deletion (verify and recompute MATCH on the worker, the VM's
  manifest check, exact replays on the worker and the VM). `segments_json/` and `work/` were then deleted (5.1 GB).
  The Parquet and the manifest are untouched.

## Conclusions

- **Set v4's candidate files are frozen by the screen with headroom at both sizes.** Median best fill is 0.883 at 12
  and 0.861 at 42. No replacement and no baseline death; one member pruned.
- **The U11 members set the baseline on the hard worlds**, and the best stack is still rising at cycle 100 on most
  calm hard worlds at both sizes.
- **Next (task 9.3):** the `full` suite once this worker is gone, then the director's freeze and packaging decision.
