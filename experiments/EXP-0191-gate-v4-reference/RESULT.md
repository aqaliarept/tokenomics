# EXP-0191: the labeller's reference rows on the frozen set v4 (add-gate-v4 rulings 20, 22, D4, task 9.4c)

**Play only, reported beside the s6 report (EXP-0190), never in its decision.**

## Plain English

**The question.** How much does the labeller deliver on set v4's hard worlds? The labeller is the stage-B planner
with level buying, the teacher the rebuild learned from; it is not in the roster. The answer shows whether the room
over the hand-written stacks is real, and how close `s6` comes to a planner that uses it.

**What was played.** D4's cut, on set v4's development gate worlds (`ws_heavy`; the guards are not read): 76 plays.
- every registry episode of each of the 12 gate worlds at 12 producers;
- the first episode of each of the 12 gate worlds at 42.

Each play's world had to hash equal to the gate job's world for the same entry: the same rules and the same accept
slots. Every play was recorded.

**Results.** Merged into the s6 report with `gate --mode reference` (its decision unchanged), the labeller delivers,
after the warm-up:
- **12 producers:** 1.172 × the hindsight baseline on calm worlds and 1.170 × on shocked;
- **42 producers:** 1.219 × on calm and 1.145 × on shocked.

`s6` reaches 0.959, 0.986, 0.967 and 0.963 of the labeller in those cells.

**What changes.** A planner with level buying clears the gate's units margins on every hard cell, so the room on
`ws_heavy` is real. The learned stack takes most of it: 96 to 99% of the labeller. How to read the s6 verdict
(EXP-0190) is the director's.

## Results

The reference section of EXP-0190's `verdict.json`, gate cells (the labeller's played world-episodes; world = their
mean, cell = the equal-weight mean over worlds):

| size | regime | worlds | labeller / hindsight baseline | `s6` / labeller |
|---:|---|---:|---:|---:|
| 12 | calm | 8 | 1.172 | 0.959 |
| 12 | shocked | 4 | 1.170 | 0.986 |
| 42 | calm | 8 | 1.219 | 0.967 |
| 42 | shocked | 4 | 1.145 | 0.963 |

The labeller never died (76 plays). Its 42-producer plays took **38 to 4,613 s** on `ws_heavy`, a wider spread than
EXP-0182's 126 to 2,670 s on the old draft. The slowest play passed the price's round length of 2,670 s, but the other
plays were short, so the life stayed under the estimate: 12.48 against 18.37. A next price for the labeller at 42
should take its round length from these 12 plays, not EXP-0182's.

## Validity

- **The run:**
  - 76 rows, the full cut, `run_report.json` `status: valid`, `problems: []`;
  - every play's config hash equal to its gate job's;
  - the dataset verified against its manifest, its episodes exactly the rows';
  - every row's units after W, before W and by block equal to `fill_by_placement_v2.sql`.
- **Recompute MATCH on the worker:** the rows against the plan, the dataset again, `reference.csv` rebuilt equal, one
  episode replayed exactly.
- **On the research VM:**
  - every Parquet file's sha256 and size equal the manifest's (1,825 files, 63 MB);
  - one more episode replayed exactly (`dev-ws_heavy-12-shocked-03`, 3.1 s).
- **The merge:** into EXP-0190's report, refusing any change of decision; the merged report recomputes (MATCH).

## Run

- **Pre-registration:** `openspec/changes/add-gate-v4/notes/9.4c.md`, frozen under ruling 22 at 984ee62c (sha256
  `f89bf739…`), the run commit.
- **Ruling 22** (c4e1c01f):
  - the line 25 (raised from 15) on a ccx33;
  - the play beside the report, the merge after it.
- **Worker:** ccx33 181827732, launched in the foreground beside the report's ccx43; the alive check passed.
- **Timing:** 4 plays, timing round 704 s. Estimate 18.372, stop 27.557; the alternatives were ccx23 12.94 and ccx33
  18.37. `lower_stop.sh` lowered the guard, the state file and the watchdog from 37.5 at 04:50:43Z.
- **Play:** 04:34–06:05Z (1 h 30 min); recompute 4 s.
- **Cost:** worker life **12.480 vCPU-h**, booked to G2.

## Events

- **Dataset:** `EXP-0191-gate-v4-reference` at
  `/srv/research/event-data/EXP-0191-gate-v4-reference/run/rf/events/dataset` (outside git). Manifest:
  `artifacts/manifest.json`.
- **Intermediates** (`segments_json/`, `work/`, `staging/`): never pulled (this change's watchdog copy), and deleted
  on the worker after its three checks.

## Conclusions

- **The labeller clears every hard cell's units margin:** 1.14 to 1.22 × the hindsight baseline after the warm-up.
- **`s6` reaches 96 to 99% of it** (EXP-0190).
