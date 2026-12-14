# EXP-0181: the gate v4 preview (add-gate-v4 task 3.2): `s6` passes the calm cells and misses both shocked cells, at 12 by 0.006

**A dry run, not an acceptance read.**

**Plain English.** Before buying the development screen of gate v4 (step 4, about 40 vCPU-h), the director wanted to
know roughly where the rebuilt learned stack `s6` stands. The question was asked on the v4 development gate worlds,
under the world rules of new world sets and the new run-down measure, against the hand-written members that most often
set gate v3's hindsight baseline (the best result per world-episode) plus four uncapped members (U4). The design's
pre-stated line (D8) buys the screen as designed when `s6` reaches the gate's margins in both 12-producer cells (calm
1.05, shocked 1.10 times the hindsight baseline) and comes within 0.03 of them in both 42-producer cells.

- **Calm worlds:** `s6` reaches the line at both sizes: 1.055 at 12 (line 1.05) and 1.021 at 42 (line 1.02).
- **Shocked worlds:** `s6` misses it at both sizes. At 12 it is 1.094 against 1.10, short by 0.006. At 42 it is 1.049
  against 1.07. Measured against the deterministic members only, the 42 shocked cell is 1.075 and passes; that cell is
  the one that splits between the two readings.
- **The side checks (guards):** none is close to failing. The working capacity left at the end, the worst-served
  consumer and the share of orders delivered in full are at or above the hand-written members' everywhere (lowest:
  the worst-served consumer at 42 calm, 0.971 against the 0.95 margin). No episode ended in system death.
- **Headroom:** no family and size has its median best member fill at the saturation ceiling 0.95 (the highest median
  is 0.910 at 12). The screen's headroom check would not stop it.

So by the pre-stated rule the screen is not bought as designed. The choice between more learning (the shocked cells
first) and a report expected to fail is the director's (task 3.3).

## What was played

- **Neutrality first (D6):** two of `s6`'s recorded validation world-episodes, played through the gate's job runner
  as the subject `rebuilt`, equal EXP-0179's rows in every column (whole rows; the candidate-only resilience inputs
  aside, which EXP-0179's arm rows leave empty). On the worker: 8.2 s and 7.8 s each.
- **Two dry reports, one per size** (`artifacts/rep12/`, `artifacts/rep42/`), on the v4 draft registry's development
  gate worlds (EXP-0180, `dca6058b…`): 12 worlds at 12 producers (36 world-episodes), 11 at 42 (33). Calm worlds at
  every episode; shocked worlds at registry positions 3 to 5 at 12 (outside the rebuild's overlap episodes, so no
  overlap episode is played) and 0 to 2 at 42. Horizon 100.
- **Members** (roster v4 draft, `80c838b7…`), one replicate each: U4 (`k5_rf5x_nocap` × `makeable_split`, ×
  `mww_keyed`, × `random`; `k5_rf5x` × `mww_keyed`), plus the seven most frequent v3 baseline setters at 12 and the
  five at 42. 783 plays (444 + 339), with a shock-free twin on every shocked candidate episode.
- **Parameters:** v3 + `working_capacity`, preview only, never a frozen v4 file
  (`inputs/params_v3_working_capacity_preview_only.json`).

## Results

Ratio A = against the best of all the preview's members; ratio B = against the best of its deterministic members only.
Coverage = the share of v3's development gate world-episodes whose baseline-setting member is in the preview's list
(EXP-0154). All guard ratios are the cell's mean over worlds (margin 0.95).

| cell | worlds | ratio A | ratio B | line | A | B | losing worlds (A) | run-down (working capacity) | projection, 20 cycles | worst fill | full orders | deaths | coverage |
|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 12 calm | 8 | **1.055** | 1.055 | 1.05 | pass | pass | none | 1.000 | 1.000 | 1.000 | 1.072 | 0 | 0.75 |
| 12 shocked | 4 | **1.094** | 1.094 | 1.10 | **fail** | **fail** | none | 1.000 | 1.000 | 1.000 | 1.145 | 0 | 0.95 |
| 42 calm | 8 | **1.021** | 1.054 | 1.02 | pass | pass | `ws_loaded-42-calm-03` 0.985, `ws_wide-42-calm-00` 0.949, `ws_wide-42-calm-02` 0.991 | 1.000 | 1.000 | 0.971 | 1.021 | 0 | 1.00 |
| 42 shocked | 3 | **1.049** | 1.075 | 1.07 | **fail** | pass | none | 1.000 | 1.000 | 1.000 | 1.054 | 0 | 1.00 |

- **D8's line (ratio A):** not met. Cells failing: 12 shocked, 42 shocked. Split between A and B: 42 shocked.
- **Per world at 12 shocked:** 1.037, 1.174, 1.085, 1.079: three of four below 1.10; `shocked-01` lifts the mean.
- **The weakest world at 42:** `dev-ws_wide-42-calm-00`, ratio 0.949 and worst fill 0.795 against its reference
  member (the only guard ratio below 0.95 on any world; the cell mean holds).
- **Overlap (D7):** the four overlap worlds are the 12 shocked cell; their overlap episodes (positions 0 to 2) were
  not played. The verdict's `overlap` section names them; "without" is empty.
- **Headroom pre-check** (median over gate worlds of the best member fill, U4 included): `ws_loaded` 12: 0.910 (max
  0.940); `ws_loaded` 42: 0.900 (max 0.927); `ws_wide` 42: 0.885 (max 0.925). No world at or above 0.95; no exit 3.

## Step 4 priced at recorded seconds (`notes/pv-scripts/price_screen.py`)

The 82 note's model calibrated by this run's measured job seconds (`job_seconds.csv`): measured / model = 1.46 at 12
(recorded plays) and 0.83 at 42 (unrecorded). Serial conversion measured at 0.11 s per recorded 12-producer episode
(3.1 assumed 0.6 s). v4 development gate + guard worlds (128 world-episodes at 12, 118 at 42), stochastic members R 5,
ccx53 (32 workers).

| wave 2 | form | compute | estimate | stop | billed | wall |
|---|---|---:|---:|---:|---:|---:|
| H36 + U4 (40) | (a) every 12-producer play recorded | 33.43 | 42.37 | 63.56 | 44.51 | 80 min |
| H36 + U4 (40) | (b) stochastic members recorded on replicate 0 only | 32.17 | 38.61 | 57.91 | 40.74 | 72 min |
| all 47 | (a) | 36.52 | 45.47 | 68.20 | 47.60 | 85 min |
| all 47 | (b) | 35.27 | 41.70 | 62.55 | 43.83 | 78 min |

Caution: the calibration ran 8 jobs at once on a ccx33; the screen runs 32 on a ccx53.

## Validity

- Neutrality equal (both pairs); `contract_failures.csv` header only in both reports; no missing row.
- `--mode recompute` MATCH on both reports (verdict and resilience), on the worker.
- Both datasets verify against their manifests and hold exactly the recorded rows' episodes (444 at 12; the 42
  candidate plays and 9 twins at 42).
- **Not compared at 42:** `s6`'s recorded and unrecorded plays at 42 are not played side by side. That recording
  leaves a row unchanged rests on the event store's guarantee (ADR-0065, `test_gate_events`) and on the 12-producer
  neutrality check (whole rows, unrecorded).

## Run

- Pre-registration `openspec/changes/add-gate-v4/notes/3.2.md`, frozen at 2df270b9 (sha256 `64735b43…`); run commit
  `beae3962`.
- ccx33 180520714 (AMD EPYC-Milan), foreground, alive check passed (guard and watchdog). Play: 42 producers 27.7 min,
  12 producers 6.8 min; worker life **5.031 vCPU-h** (estimate 5.72, stop 8.58; G2 step 3).
- Ledger before the launch: small worker 180518149, 154 files green, 1.275 vCPU-h (G2's reserve).

## Events

- Datasets `EXP-0181-gate-v4-preview-12` (444 episodes) and `EXP-0181-gate-v4-preview-42` (42 episodes), 1.57 GB with
  intermediates, at `/srv/research/event-data/EXP-0181-gate-v4-preview/run/preview/rep{12,42}/events/` (outside
  git). Manifests in `artifacts/rep{12,42}/manifest.json`.
- **The three checks before intermediates were deleted** (the director's rule): both datasets verify against their
  manifests; both reports recompute MATCH (on the worker); one candidate episode per dataset replayed exactly from its
  Parquet tables on the research VM (`gate_events.replay_problems`: `dev-ws_loaded-12-calm-02`, 3.8 s;
  `dev-ws_wide-42-calm-02`, 14.3 s; every episode in both datasets is marked replayable). Then `segments_json/` and
  `work/` of both datasets were deleted, **1.14 GB** (670 MB + 472 MB + small work dirs); the Parquet tables and
  manifests were not touched, and both datasets verify MATCH again afterwards. 425 MB remain.

## Conclusions

- **`s6` meets D8's line on the calm cells and misses it on both shocked cells**, by 0.006 at 12 and 0.021 at 42 (ratio
  A); the 42 shocked cell passes against the deterministic members only. The screen is not bought as designed; the
  director decides (task 3.3).
- **Its guards hold everywhere**; no death; full-order shares above the hand-written members'.
- **The screen would not stop at its headroom check.**
- **Step 4 at recorded seconds:** estimate 38.6 to 45.5 by form and W2, below the 82 note's play-only 47.19 because the
  measured conversion is cheaper than assumed and the members play faster at 42 than modelled.
