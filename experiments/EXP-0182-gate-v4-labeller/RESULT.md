# EXP-0182: the labeller on the gate's own worlds (add-gate-v4 ruling 4, task 3.4): `teacher_clears` in all three cells; the candidate's gap is imitation

**Play only, no fit; not an acceptance read.**

**Plain English.** In the preview (EXP-0181) the rebuilt learned stack `s6` fell short of the gate's margins in three
cells of four. Two causes would explain that, and they call for different moves:
- the student is short of its teacher, so another imitation round could close the gap;
- or the teacher itself, the planner `s6` learned from (the **labeller**: the stage-B planner with level buying, played
  exactly as EXP-0179 played it), cannot reach the margins on these worlds, so no imitation round could pass.

This run played the labeller on the preview's own world-episodes: the 12 shocked world-episodes at 12 producers, and
the first played episode of each of the 11 worlds at 42. It measured the labeller against the same reference the
candidate was measured against: the best of the preview's hand-written members on each world-episode (baseline A).

- **The labeller reaches the gate's margins in every cell, with no losing world:** 1.130 at 12 shocked (margin 1.10),
  1.093 at 42 calm (1.05), 1.135 at 42 shocked (1.10). On the same world-episodes `s6` reads 1.094, 1.021 and 1.048.
- **The three 42 calm worlds `s6` lost:** the labeller wins each against the member that set the baseline there, by
  7.7% to 10.0%.
- **No death** in any labeller play.

By ruling 4's pre-stated reading, every cell is `teacher_clears` (the labeller is at or above the margin with no world
below 1): **the candidate's gap is imitation**, not a teacher that cannot pass. The pre-stated next step is a round D at
42, ordered on what the events name.

## Results

Ratio = units over EXP-0181's baseline A on the same world-episodes (world = mean over its played episodes; cell =
equal-weight mean over worlds). Margins 1.05 calm, 1.10 shocked.

| cell | worlds | labeller | `s6` (same episodes) | margin | losing worlds (labeller) | label |
|---|---:|---:|---:|---:|---|---|
| 12 shocked | 4 (12 world-episodes) | **1.130** | 1.094 | 1.10 | none | `teacher_clears` |
| 42 calm | 8 (one episode each) | **1.093** | 1.021 | 1.05 | none | `teacher_clears` |
| 42 shocked | 3 (one episode each) | **1.135** | 1.048 | 1.10 | none | `teacher_clears` |

Per world (labeller / `s6`):
- 12 shocked: `shocked-00` 1.071 / 1.037, `-01` 1.207 / 1.174, `-02` 1.136 / 1.085, `-03` 1.105 / 1.079;
- 42 calm: `ws_loaded-42-calm-01` 1.078 / 1.061, `-02` 1.069 / 1.019, `-03` 1.100 / 0.984, `-r0` 1.073 / 1.058;
  `ws_wide-42-calm-00` 1.077 / 0.951, `-02` 1.078 / 0.992, `-03` 1.083 / 1.024, `-r0` 1.189 / 1.080;
- 42 shocked: `ws_loaded-42-shocked-r0` 1.141 / 1.074, `ws_wide-42-shocked-00` 1.152 / 1.044, `-01` 1.113 / 1.026.

**Read apart, the 42 calm worlds `s6` lost in EXP-0181** (the episode played here):

| world | baseline member | member | `s6` | labeller | labeller / member |
|---|---|---:|---:|---:|---:|
| `ws_loaded-42-calm-03` | `k5_rf5x` × `random` | 32,999 | 32,464 | 36,300 | 1.100 |
| `ws_wide-42-calm-00` | `k5_rf5x` × `random` | 7,057 | 6,709 | 7,598 | 1.077 |
| `ws_wide-42-calm-02` | `random` × MWW | 11,570 | 11,473 | 12,469 | 1.078 |

**What the events show at 42** (`raw_tier_bids_by_kind.sql`, the director's query; bids at each tier's producers by
order kind; replenishment = the buying tier's input orders):

| stack | family | raw tier: accepted / displaced / declined | intermediate tier: accepted / displaced / declined | final tier, consumer orders: accepted |
|---|---|---|---|---|
| labeller | `ws_loaded` | 0.80 / 0.02 / 0.17 | 0.74 / 0.01 / 0.24 | 0.85 |
| labeller | `ws_wide` | 0.76 / 0.02 / 0.22 | 0.68 / 0.01 / 0.31 | 0.88 |
| `k5_rf5x` × `random` | `ws_loaded` | 0.86 / 0.14 / 0 | 0.69 / 0.29 / 0 | 0.93 |
| `k5_rf5x` × `random` | `ws_wide` | 0.80 / 0.19 / 0 | 0.56 / 0.42 / 0 | 0.93 |
| `k5_rf5x_nocap` × `mww_keyed` | `ws_wide` | 0.62 / 0.33 / 0 | 0.40 / 0.40 / 0 | 0.92 |

The labeller's input orders are almost never outbid at the raw or intermediate tier (1–2% displaced, against 14–42% for
the members). What it does not accept it declines at its own accept turn. The members accept more consumer bids at the
final tier and lose them upstream. EXP-0181's events showed the same upstream shortage for `s6` (18 to 41% of the
intermediate tier's input bids outbid at the raw tier in `ws_wide`). The student-against-labeller comparison per tier
(EXP-0181's dataset beside this one) is the next query, named by ruling 4 for round D.

## Validity

- 45 of 45 jobs played; `failures.jsonl` empty. Every labeller configuration hashed to the gate job's for its entry.
- **Neutrality:** every member replay (22) equals its EXP-0181 row in every column.
- Every labeller row pairs with EXP-0181's row of the same world-episode (equal demand and shock digests).
- The dataset verifies against its manifest and holds exactly the rows' episodes.
- The driver's recompute: **MATCH** on the research VM. On the worker it stopped at an argument check that wrongly
  applied the real-run guard to `--mode recompute` (job.exit step `recompute`, exit 10, after the play and the
  finalise had completed). Fixed in the driver after the run (the guard now applies to `--mode run` only).
- One labeller episode (`dev-ws_loaded-12-shocked-00`) replayed exactly from its Parquet tables (2.1 s).

**Cautions.**
- At 42 the cell's baseline is the first episode's alone (EXP-0181 averaged three), so a 42 cell rests on 8 or 3
  world-episodes. `s6`'s ratio on the same episodes is beside it for that reason.
- The labeller solves a plan at every cycle, far more compute per decision than the student (up to 2,670 s an episode
  at 42); it is the target imitation aims at, not a deployable stack.

## Run

- Pre-registration `openspec/changes/add-gate-v4/notes/3.4.md`, frozen at 8d8796bd (sha256 `73e3dd9c…`); run commit
  `8d8796bd`.
- ccx23 180528053, foreground launch, alive check passed (guard, watchdog). Play 61 min (longest job 2,670 s, a
  `ws_wide` 42 shocked labeller play); job seconds 3.93 vCPU-h. Worker life **4.343 vCPU-h** (estimate 3.97, stop
  5.96), G2 step 3.

## Events

- Dataset `EXP-0182-gate-v4-labeller` (45 episodes, 93 MB of Parquet) at
  `/srv/research/event-data/EXP-0182-gate-v4-labeller/run/labeller/events/dataset` (outside git); manifest
  `artifacts/manifest.json`; query results `artifacts/queries.json`.
- The three checks before intermediates were deleted held (verify MATCH, recompute MATCH, one exact replay);
  `segments_json/`, `work/` and `staging/` deleted, 240 MB; Parquet and manifest untouched, verify MATCH after.

## Conclusions

- **`teacher_clears` in all three cells.** The labeller passes the gate's margins with no losing world wherever `s6`
  fails, and wins the three 42 calm worlds `s6` lost. The gap between `s6` and the gate is imitation.
- **The events point upstream:** the labeller keeps its input orders from being outbid at the raw and intermediate tiers;
  the members, and by EXP-0181's events `s6`, lose them there.
- **Next (pre-stated, ruling 4):** a round D at 42 on what the per-tier comparison names; the director orders it
  (task 3.5).
