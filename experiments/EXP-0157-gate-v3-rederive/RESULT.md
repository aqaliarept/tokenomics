# EXP-0157 — The frozen gate v3 set derived again under the paired guards (add-gate-v3 17.2)

2026-12-01. Design.md R11 ruling 3; ADR-0072. A re-derivation: no episode was played. Not an acceptance read.
Nothing here is frozen or packaged; the freeze is the director's (17.3).

## Question

The gate v3 screen (EXP-0154) derived absolute run-down and starvation lines (X / Y) that cannot be frozen. Under
R11, run-down and starvation become **paired guards** instead. Each is a ratio of the candidate's statistic over the
statistic of the roster member that sets the hindsight baseline on the same world-episode, with a fixed margin of
0.95 (`run_down_margin`, `worst_fill_margin`).

The frozen set therefore needs a parameter file that carries the two margins. R11 ruling 3 asks for that file to be
derived again from EXP-0154's recorded rows, without replaying anything. The worlds and the roster must come out
byte for byte as before. The record must also give, per cell, both ratios of every pruned-roster member played as
if it were the candidate. Such a member is called a **stand-in**.

## Answer

**The re-derivation reproduces EXP-0154 exactly, except for the declared differences.**

Ran `python -m tokenomics.eval.gate --mode rederive` (code a9640f4a) on EXP-0154's screen directory with the
screen's own arguments: draft registry, draft roster, `--member-waves v3 --prune --q 0.05` and the 0.99 wave-2
list. Exit 0 in 13.4 s, 0.4 GB, on the research VM. `--mode recompute` gave MATCH.

- **Play record.** The run that played the episodes is EXP-0154:
  - `artifacts/screen/spec.json` sha256 `3c4a1554…`;
  - `episodes.csv` sha256 `252bbece…`, 44,032 rows;
  - source commit 15414054.

  Nothing from it is copied here.
- **Byte-equal to EXP-0154:**
  - `frozen/worlds_v3.json` (sha256 `3c9e7c30…`);
  - `frozen/roster_v3.json` (sha256 `ecff1c5e…`, 36 members);
  - `headroom.csv`, `attainability.csv`, `routing.csv`.
- **Equal to EXP-0154:**
  - every key of `screening.json` but the added `paired_stand_in`: the headroom, the waves, W2, the pruning,
    `x_members`, and X / Y per family;
  - the parameter file, but for the two margins and its content hash.
- **The parameter file** `frozen/side_effect_params_v3.json` (content hash `735b0942…`):
  - X / Y as EXP-0154 derived them: sparse_wide 0.739 / 0.990, ws_loaded 0.610 / 0.526, ws_wide 0.281 / 0.802;
    under the paired guards these are monitored and never decide;
  - Z 0.95 and G 0.98;
  - new: `run_down_margin` 0.95 and `worst_fill_margin` 0.95.
- **The stand-in table** (`paired_stand_in.csv`, also in `screening.json`) gives 36 members × 8 cells. Each cell is
  a size × regime, with gate and guard worlds apart. Its values equal the director's read
  (`EXP-0154-gate-v3-screen/director/guard_options_0154.txt`) on all 96 printed values. The test
  `tests/test_gate_paired_exp0154.py` checks the same numbers from the rows.

The six stand-ins the director read are shown below. A cell is the equal-weight mean, over its worlds, of the per-world
mean of the capped episode ratios. The margin is 0.95 for both ratios.

| stand-in | ratio | gate 12 calm | gate 12 shocked | gate 42 calm | gate 42 shocked | guard 12 calm | guard 12 shocked | guard 42 calm | guard 42 shocked |
|---|---|---|---|---|---|---|---|---|---|
| `k5_rf5_ex/random` | run-down | 0.951 | 0.979 | 0.985 | 1.000 | 0.996 | 0.986 | 0.996 | 0.991 |
| | worst fill | 0.965 | 0.936 | 0.988 | 1.000 | 0.985 | 0.978 | 0.985 | 0.980 |
| `k5_rf5_ex/makeable_split` | run-down | 0.975 | 0.986 | 0.994 | 0.955 | 0.992 | 0.964 | 0.971 | 0.980 |
| | worst fill | 0.965 | 0.966 | 0.840 | 0.793 | 0.996 | 0.994 | 0.996 | 0.991 |
| `k5_rf5_ex/even_split` | run-down | 0.968 | 0.985 | 0.982 | 0.889 | 1.000 | 0.982 | 0.998 | 0.989 |
| | worst fill | 0.985 | 0.949 | 0.861 | 0.772 | 0.994 | 0.992 | 0.995 | 0.991 |
| `k5_rf5/makeable_split` | run-down | 0.994 | 0.983 | 1.000 | 0.993 | 0.992 | 0.991 | 0.994 | 0.995 |
| | worst fill | 0.817 | 0.716 | 0.717 | 0.609 | 0.998 | 0.996 | 0.997 | 0.992 |
| `k4/makeable_split` | run-down | 0.849 | 0.863 | 0.861 | 0.741 | 0.992 | 0.990 | 0.996 | 0.994 |
| | worst fill | 0.648 | 0.432 | 0.424 | 0.282 | 0.997 | 0.995 | 0.996 | 0.991 |
| `random/makeable_weighted_whole` | run-down | 0.199 | 0.246 | 0.290 | 0.219 | 0.336 | 0.352 | 0.526 | 0.582 |
| | worst fill | 0.369 | 0.267 | 0.530 | 0.569 | 0.955 | 0.939 | 0.937 | 0.912 |

Member names drop the `entity_planner_buyahead_` prefix. Worlds per cell: 8 calm and 4 shocked, at each size and for
both gate and guard.

**What the numbers mean:**
- The `random`-producer member, whose capacity runs down, sits far below the margin in every cell (run-down 0.20 to
  0.58). The paired clause catches exactly the profile the absolute X let through on `ws_wide`.
- No member of the pruned roster stays at or above 0.95 on both ratios in all eight cells. The strongest single
  stack, `k5_rf5_ex/random`, misses only gate 12 shocked worst fill (0.936).
- A stand-in is compared with the best member per episode, so it is not a candidate. These numbers show the spread
  the margins sit in; they are not a verdict.

**Recompute at the fix commit.** The 17.2 review's fixes (15420446) change only refusal paths and what recompute
compares: it now checks only the files the re-derivation writes, not notes added beside them such as
`director_check.py` / `.txt`. `--mode recompute` on this directory at that code gives **MATCH** (2026-12-01).

## Cautions

- **EXP-0154 reproduces only at its own commit (15414054).** At HEAD the screen's writer adds the two margins and the
  stand-in table. Re-running EXP-0154's screen on its directory at HEAD would therefore write different files.
  EXP-0157 is the record of the set under the paired guards.
- The X / Y values in the parameter file are EXP-0154's, unchanged. Under parameter version 3 with margins they are
  reported as monitored and never decide.

## Reproduce

```
cd /srv/research/tokenomics/tokenomics && OMP_NUM_THREADS=1 ../.venv/bin/python -m tokenomics.eval.gate --mode rederive \
  --from ../experiments/EXP-0154-gate-v3-screen/artifacts/screen \
  --registry ../experiments/EXP-0153-gate-v3-prescreen-r10/artifacts/worlds_v3_draft.json \
  --roster ../openspec/changes/add-gate-v3/drafts/roster_v3_draft.json --member-waves v3 --prune --q 0.05 \
  --wave2-extra ../experiments/EXP-0154-gate-v3-screen/inputs/wave2_extra_0.99.json \
  --source-commit <40-hex> --out-dir <dir>
OMP_NUM_THREADS=1 ../.venv/bin/python -m tokenomics.eval.gate --mode recompute --out-dir ../experiments/EXP-0157-gate-v3-rederive
```

The input and play-record hashes and the recorded arguments are in `spec.json` (`inputs`, `play_record`,
`rederive_args`). EXP-0154's `episodes.csv` is LFS content.

## Files

`spec.json`, `screening.json`, `headroom.csv`, `attainability.csv`, `routing.csv`, `paired_stand_in.csv`,
`frozen/{worlds,roster,side_effect_params}_v3.json`.
