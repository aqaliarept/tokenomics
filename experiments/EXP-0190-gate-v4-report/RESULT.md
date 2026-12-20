# EXP-0190: the development report of `s6` on the frozen set v4 (add-gate-v4 rulings 20, 21, task 9.4): reject

**A development report, not an acceptance read of a champion.** The rebuilt stack `s6` (EXP-0179) against roster v4
on set v4's development worlds, with the labeller's reference rows (EXP-0191) merged beside it.

## Plain English

**The question.** Set v4 is the gate's new world set (EXP-0189, frozen at 9.3):
- the hard family `ws_heavy`, heavy load on thin capacity;
- v3's `sparse_wide` worlds as guards.

The gate compares a candidate stack, world by world, with the hindsight baseline: the best of the 46 hand-written
roster members on that world-episode. It counts only the orders placed after cycle 30, the warm-up. Does `s6`, the
best learned stack so far, pass?

**What passing needs**, on the hard worlds (gate cells, per size and regime):
- delivered units at least 1.05 × the hindsight baseline on calm worlds and 1.10 × on shocked worlds;
- no world below the baseline;
- a full-order share at least 0.95 of the baseline member's;
- run-down of working capacity and the worst-served consumer each at least 0.95 of the baseline member's (the
  paired guards).

On the guard worlds, no regression: units at least 0.98 of the baseline, with the same paired guards.

**The answer: reject.** Four clauses fail:
- **`shocked_margin`:** at 42 producers on shocked hard worlds, `s6` delivers 1.098 × the baseline, just under the
  1.10 margin.
- **`no_losing_world`:** on three hard worlds `s6` is below the baseline:
  - `dev-ws_heavy-12-calm-01` at 0.936;
  - `dev-ws_heavy-42-calm-01` at 0.969;
  - `dev-ws_heavy-12-shocked-02` at 0.999.
- **`no_regression`:** on the shocked guard worlds (`sparse_wide`) `s6` delivers 0.959 (12) and 0.953 (42) of the
  baseline, against 0.98.
- **`worst_fill_ratio`:** on those same shocked guard worlds, the consumer `s6` serves worst gets 0.933 (12) and
  0.880 (42) of what the baseline member gives it, against 0.95.

**Where `s6` is strong.** On the hard worlds it clears the units margin in three of four cells:
- 1.124 at 12 calm, 1.152 at 12 shocked, 1.178 at 42 calm;
- it delivers more orders in full (1.28 to 1.36 × the baseline member's share);
- it never dies (256 candidate episodes, 0 deaths);
- its run-down and worst-served consumer hold on every hard cell.

On calm guard worlds it holds parity: 0.998 at both sizes.

**The labeller as a reference** (EXP-0191: the stage-B planner, a teacher that is not in the roster):
- it delivers 1.14 to 1.22 × the hindsight baseline on every hard cell;
- `s6` reaches 0.959 to 0.986 of the labeller.

So a planner shows the room is real, and `s6` takes most of it on the hard worlds.

**What changes.** The verdict and its four failing clauses are the director's to read (what to rebuild, and where). In
short:
- on the hard worlds `s6` misses by a little: one cell's margin, and three worlds;
- on the shocked guard worlds it loses ground that the hand-written stacks keep, both in units and in the
  worst-served consumer.

## Results

**Gate cells** (`ws_heavy`; `verdict.json` `regimes`):

| size | regime | units ratio (margin) | full-order ratio | run-down ratio | worst-fill ratio | world ratios (min to max) |
|---:|---|---:|---:|---:|---:|---|
| 12 | calm | **1.124** (1.05) | 1.280 | 1.000 | 0.982 | 0.936 to 1.495 |
| 12 | shocked | **1.152** (1.10) | 1.355 | 1.000 | 0.993 | 0.999 to 1.262 |
| 42 | calm | **1.178** (1.05) | 1.364 | 1.000 | 0.988 | 0.969 to 1.507 |
| 42 | shocked | **1.098** (1.10) ✗ | 1.301 | 1.000 | 1.000 | 1.023 to 1.186 |

**Guard cells** (`sparse_wide`; `verdict.json` `guards`, the margin G 0.98):

| size | regime | units ratio | full-order ratio | run-down ratio | worst-fill ratio |
|---:|---|---:|---:|---:|---:|
| 12 | calm | 0.998 | 0.998 | 0.953 | 0.993 |
| 12 | shocked | **0.959** ✗ | 0.955 | 0.963 | **0.933** ✗ |
| 42 | calm | 0.998 | 0.998 | 0.974 | 0.983 |
| 42 | shocked | **0.953** ✗ | 0.955 | 0.950 | **0.880** ✗ |

**The labeller's reference rows** (`verdict.json` `reference`; EXP-0191, merged with `gate --mode reference`, the
decision unchanged):

| size | regime | labeller / hindsight baseline | `s6` / labeller | worlds |
|---:|---|---:|---:|---:|
| 12 | calm | 1.172 | 0.959 | 8 |
| 12 | shocked | 1.170 | 0.986 | 4 |
| 42 | calm | 1.219 | 0.967 | 8 |
| 42 | shocked | 1.145 | 0.963 | 4 |

**Other facts:**
- 16,288 rows. 337 deaths, none of the candidate's: 0 of 256 candidate episodes died.
- Rising at cycle 100 (`gate.is_rising` on `s6`'s rows): none of its 24 hard worlds at either size. The best
  hand-written member was still rising on most of them (EXP-0189). `s6` builds its capacity early.
- The overlap list is empty on v4 (no world seed of `rb_worlds.train_list` among the set's worlds: 108 / 192 / 0,
  pinned in `spec.json`).

## The cause, from the events (add-gate-v4 ruling 23, DIAGNOSTICS 72)

**The director's reading.** One cause behind the four failing clauses: `s6` keeps a thin stock that follows demand,
and loses the orders of a product whose demand rises. The play-only buffer check (EXP-0192, rebuild ruling 87)
tests it before any fit.

**The queries.** The director's scratch queries, ported to `eval/events/analyses/thin_stock_{lost,other,rise,match,
tier,cap}.sql` and run by `eval/thin_stock.py` (its `RUNS`: world patterns and arms). Results:
`artifacts/thin_stock_results.json` (dataset manifest `bffbca6e…`, each query's sha256).

**Checked against ruling 23:**
- **Equal:**
  - the lost units' reason on the shocked guards: `rejected:declined` 83% of `s6`'s lost consumer units, 94% in the
    twins, 91% / 96% at 42; the member 0.01% lost;
  - the fill by the rise of demand on the shocked guards: 0.919 / 0.951 / 0.984, the member 1.000;
  - on `ws_heavy`: calm 0.849 / 0.947 / 0.975, shocked 0.887 / 0.942 / 0.976;
  - calm guards: 0.995 and 1.000;
  - `s6`'s final-tier stock in routed units: 1.61 shocked, 1.73 calm;
  - the declined units: 73% tier short, 27% misplaced;
  - the final tier's input orders: 6.4% unfilled, 6.2% declined; the intermediate tier's 0.3%;
  - `s6`'s stock per composite producer: 4.7–4.8 final, 3.5–3.6 intermediate;
  - `dev-ws_heavy-12-calm-01`: stock at the end 79 / 70 against 168 / 156, inventory limit 225 / 110 against 1,738 /
    1,711.
- **The member's numbers, two arms** (ruling 23 as the director scoped it, 2cc9beea):
  - ruling 23's three member numbers read `entity_planner_buyahead_k4/blend_0.5` on the 12-producer guard worlds,
    every recorded episode, orders and bids of cycles 31–100, stock at cycles 30, 65 and 99: final-tier stock in
    routed units 5.0 shocked and 4.3 calm, stock per composite producer 11 and 11 to 12, its final-tier input orders
    0.5% unfilled;
  - the ported queries read the member that sets the baseline, `k5_rf5_ex_nocap/shock_reactive` (`thin_stock.MEMBER`):
    6.14 shocked and 5.07 calm, 13 and 15 to 16, 0.2% unfilled. These stand as the record's, labelled with that arm.
- **Not re-run:** on `dev-ws_heavy-12-calm-01`, 25.7% (ruling 23's "26%") of all input units ordered in cycles 66–100
  end declined, both buyer tiers together; it is not a share of the final tier's orders.

## Validity

- **Inside the report:**
  - no contract failure, all rows present, demand and shock digests equal;
  - the dataset (8,352 episodes: every 12-producer play and the candidate's at 42) verified against its manifest;
  - its episodes exactly the rows that record;
  - every recorded non-twin row's units after W, before W and by block equal to `fill_by_placement_v2.sql`.
- **Recompute MATCH on the worker:** the gate recompute, both datasets with their checks, and the replays of a member
  episode and a candidate episode at 12.
- **On the research VM:**
  - every Parquet file's sha256 and size equal the manifest's (25 files, 3.47 GB);
  - one more candidate episode replayed exactly (`dev-ws_heavy-12-shocked-03`, 4.5 s);
  - after the reference merge, `gate --mode recompute` MATCH (verdict and resilience).
- `artifacts/report/verdict_before_reference.json` is the verdict as the worker wrote it. The merge adds the
  `reference` section only.

## The measured tail (ruling 21; the next price uses it)

From the job's stamps, its timestamped logs and the watchdog's log:

| step | seconds |
|---|---:|
| last play (06:36:47Z) to the serial conversion's end (8,352 episodes, 711.8 s of conversion) | 849 |
| the report's finish (dataset finish, verify, episode and unit checks) to `RUN_END` | 46 |
| recompute (`RECOMPUTE_START` to `CHECKS_END`): gate recompute 2.6, dataset verify 12.9, episodes 0.1, units 19.0, timing dataset 0.3, two replays 0.8 + 1.2 | 39 |
| deletion of the intermediates on the worker | 2 |
| pull (`job.exit` to the server's deletion: marker seen after 11 s, final pulls, sha256 lists) | 43 |

Apart from the serial conversion, which the price counts on its own (0.0987 s an episode measured, 825 s priced, 712 s
played), the tail was about **270 s against the 1,800 s reserved** (137 s of the first step besides the conversion,
then 46 + 39 + 2 + 43). A tail of 600 s would leave a margin of about 2.2 times.

## Run

- **Pre-registration:** `openspec/changes/add-gate-v4/notes/9.4.md`.
  - Attempt 1 at af9808f3 (sha256 `a46bd37c…`).
  - Re-frozen for attempt 2 under ruling 21 at 26d26b57 (sha256 `41526bcf…`); run commit 2f3ad43c.
- **Attempt 1** (`artifacts/attempt-1/`):
  - ccx53 181821926; the timing step only;
  - estimate 70.688 over the report line 65, so exit 3 before the report;
  - 4.231 vCPU-h.
- **Ruling 21** (97191e45): a ccx43, no code change.
- **Attempt 2:**
  - **Worker:** ccx43 181824717, launched in the foreground; the alive check passed.
  - **Timing:** estimate 54.343, stop 81.514. `lower_stop.sh` lowered the guard, the state file and the watchdog from
    97.5 at 04:14:05Z, keeping the created time.
  - **Play:** 04:06–06:51Z (2 h 45 min); checks to 06:52Z.
  - **Cost:** worker life **45.231 vCPU-h**, booked to G2.
- **The labeller's reference rows** (EXP-0191) played beside it on a ccx33 (ruling 22). They were merged here after
  the report completed.

## Events

- **Dataset:** `EXP-0190-gate-v4-report` at
  `/srv/research/event-data/EXP-0190-gate-v4-report/run2/rp/report/events/dataset` (outside git). Manifest:
  `artifacts/manifest.json`.
- **Timing dataset:** `EXP-0190-gate-v4-report-timing` (`artifacts/timing/manifest.json`).
- **Intermediates:** the report dataset's `segments_json/` and `work/` were never pulled (this change's watchdog copy)
  and were deleted on the worker after its three checks. The timing dataset's are kept. The Parquet and the manifests
  are untouched.

## Conclusions

- **Reject.**
  - On the hard worlds `s6` clears three of four units margins, delivers more orders in full and never dies. It misses
    42 shocked (1.098 against 1.10) and three worlds (0.936, 0.969, 0.999).
  - On the shocked guard worlds it regresses (0.959 and 0.953) and serves its worst consumer less well (0.933 and
    0.880).
- **The labeller stands 14 to 22% over the hindsight baseline on every hard cell**, and `s6` reaches 96 to 99% of it.
- **The measured tail is about 270 s beside the conversion,** against the 1,800 s reserved.
- **To the director:** the reading of the four clauses and what follows.

## Under set v4.1 (add-run-down-tie-reference 2.1, ADR-0079)

The verdict was derived again from the recorded rows under `side_effect_params_v4_1.json` (`run_down_reference =
least_tied`: the run-down guard reads against the tied member with the least working capacity at the end), with no
play, by `python -m tokenomics.eval.derive_verdict`. The output is in `artifacts/v4_1/` (`verdict.json`,
`derived.json`). The recorded verdict rebuilds under its own file first.

- **Verdict:** reject → reject (the same four failing clauses: `shocked_margin`, `no_losing_world`, `worst_fill_ratio`, `no_regression`; the run-down guard was never among them).
- **Guard run-down,** 12 calm / 12 shocked / 42 calm / 42 shocked: 0.953 / 0.963 / 0.974 / 0.950 under v4, and **0.982 / 0.988 / 0.996 / 0.969** under v4.1.
- **Nothing else moves:** every other clause value is unchanged, and the gate cells read 1.000 under both files.
