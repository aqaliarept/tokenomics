# EXP-0180: gate v3's hard worlds judged again under the world rules of new world sets (add-gate-v4 task 2.1): 64 of 89 still hard; every drop at the line, none by death or the fill floor; one development cell and four sealed cells short of their gates

**Plain English.** Gate v3's deciding (gate) worlds were picked under the old fund rule (`spend_cutoff`): a world was
kept when the hand-written members could not already serve almost all of its orders (best fill below 0.93 on calm
worlds, 0.88 on shocked ones) and the expanding planner survived it. New world sets play under other rules (the
receipts fund signal with its use factor, uncapped input asks, wider accept slots). This run asked which of those 89
worlds are still hard under the new rules, using the same three selection members, the same three selection episodes
per world and the same keep rule (`r10`, read in stages: a world is dropped as soon as one member's fill reaches the
line). **64 worlds are still hard.** Each of the 25 that dropped did so because a hand-written member now fills it at or
above the line, most just over it (0.930 to 0.96 calm, 0.882 to 0.916 shocked). None dropped because a member died or
because the fill fell under the 0.50 floor. The development set keeps its gate counts everywhere but one cell
(`ws_wide` at 42 shocked: 2 of 3). Four sealed cells are short. By the pre-stated reading, the short cells go to the
director before any widening.

## Results

Per cell. "Carried" means v3's gates and reserves. A world's keep share counts out of worlds already kept once; EXP-0153's
keep rate counts out of candidates read from the drawn stream, so the two are different quantities.

| cell | v3 gates | carried | kept | keep share | dropped (all `line`) | gates short | reserves short | promoted reserves | EXP-0153 keep rate |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| dev `ws_loaded` 12 calm | 8 | 10 | 8 | 0.80 | 2 | 0 | 2 | r0, r1 | 0.22 |
| dev `ws_loaded` 12 shocked | 4 | 6 | 6 | 1.00 | 0 | 0 | 0 | — | 0.15 |
| dev `ws_loaded` 42 calm | 4 | 6 | 5 | 0.83 | 1 | 0 | 1 | r0 | 0.21 |
| dev `ws_loaded` 42 shocked | 1 | 2 | 1 | 0.50 | 1 | 0 | 2 | r0 | 0.05 |
| dev `ws_wide` 42 calm | 4 | 6 | 5 | 0.83 | 1 | 0 | 1 | r0 | 0.27 |
| dev `ws_wide` 42 shocked | 3 | 5 | 2 | 0.40 | 3 | **1** | 2 | — | 0.16 |
| sealed `ws_loaded` 12 calm | 16 | 18 | 16 | 0.89 | 2 | 0 | 2 | r0, r1 | 0.15 |
| sealed `ws_loaded` 12 shocked | 4 | 4 | 3 | 0.75 | 1 | **1** | 2 | — | 0.03 |
| sealed `ws_loaded` 42 calm | 8 | 10 | 7 | 0.70 | 3 | **1** | 2 | r0 | 0.13 |
| sealed `ws_loaded` 42 shocked | 2 | 4 | 2 | 0.50 | 2 | 0 | 2 | r1 | 0.08 |
| sealed `ws_wide` 42 calm | 8 | 10 | 6 | 0.60 | 4 | **2** | 2 | r0 | 0.45 |
| sealed `ws_wide` 42 shocked | 6 | 8 | 3 | 0.38 | 5 | **3** | 2 | — | 0.17 |
| **all** | 68 | 89 | 64 | 0.72 | 25 | 8 | | 10 | |

- **Dropped gates** (the best fill of the three members, all at or above the line):
  - development: `ws_loaded-12-calm-00` (0.936), `-03` (0.930); `ws_loaded-42-calm-00` (0.933); `ws_loaded-42-shocked-00`
    (0.885); `ws_wide-42-calm-01` (0.940); `ws_wide-42-shocked-02` (0.889) and both its reserves (0.885, 0.910);
  - sealed: 12 gates and 5 reserves (`selection.json`).
- **Promoted former reserves** (a v3 reserve that takes a dropped gate's place; their ids keep the `-r` suffix in the
  draft): `dev-ws_loaded-12-calm-r0`, `-r1`, `dev-ws_loaded-42-calm-r0`, `dev-ws_loaded-42-shocked-r0`,
  `dev-ws_wide-42-calm-r0`, `sea-ws_loaded-12-calm-r0`, `-r1`, `sea-ws_loaded-42-calm-r0`, `sea-ws_loaded-42-shocked-r1`,
  `sea-ws_wide-42-calm-r0`.
- **No calm-to-shocked trim** (R9 ruling 11): every split and size keeps calm ≥ 2 × shocked gates.
- **The rebuild's overlap worlds** (add-gate-v4 D7): the four `dev-ws_loaded-12-shocked` worlds are all still kept
  (best fill 0.64 to 0.81). `dev-ws_loaded-42-shocked-00` **dropped** at the line (0.885), so the development set at 42
  no longer holds it; `dev-ws_loaded-42-shocked-r0` takes its place.
- **The v4 draft built from this selection** (`artifacts/worlds_v4_draft.json`, content hash `dca6058b…`): 168 entries
  (v3's 193 less the 25 dropped). Development gates: 12 at 12 producers (8 calm, 4 shocked), 11 at 42 (`ws_loaded` 4 + 1,
  `ws_wide` 4 + 2: shocked 3 of 4). Every world keeps its v3 id, generator, world seed and episode seeds.

## What goes to the director (pre-stated)

The development set is short one gate world: `ws_wide` at 42 shocked holds 2 of 3, and the 42-producer shocked cell
holds 3 of 4. The sealed set is short 7 gates across four cells. This run reads no new candidate; widening a short cell
from its stream under the v4 rules, or accepting the smaller cell, is the director's call.

## Run

- **Pre-registration:** `openspec/changes/add-gate-v4/notes/2.1.md`, sha256 `6bd7fa11…`, frozen at eca55b2c, which is the
  run commit.
- **Run:** ccx33 179749824 (AMD EPYC-Milan), foreground, alive check passed. It played 823 of 933 jobs, then stopped at
  its 45-minute play timeout (`run_stop`); life 6.584 vCPU-h. Two causes, measured:
  - **Serial conversion between waves:** 287 s with all workers idle.
  - **Each play cost more than priced:** about 23 CPU-s a play against the 17.1 priced, because the recording's table
    writing is outside the seconds the size used (to be confirmed by a timing split; see below).
- **Resume (the superviser's ruling):** ccx23 179758091, same out directory, source pinned to eca55b2c (the
  resume-script commit 7442fe2b leaves the package tree equal), `segments_json` not uploaded (no reader on the resume
  path). It played the remaining 110 jobs with no contract failure; life 1.688 vCPU-h.
  - Its tail then failed: `finish_dataset` → `store.build_manifest` → `file_sha256` reads each Parquet file whole through
    DuckDB's `read_blob`, and `telemetry_state/seg_0001.parquet` (284 MB) asked for 512 MiB under `store.connect()`'s
    400 MB cap. `store.py` is pinned whole (v34 to v38), so the cap is not raised there (DIAGNOSTICS 70).
- **The tail, completed off the run path (a departure, approved by the superviser):** `prescreen --mode
  rejudge-finish` at **93ab7c46**, on the research VM, DuckDB cap 1 GB, under `systemd-run MemoryMax=1500M`.
  - What it does: the run's own tail (`_finish_rejudge`, factored out unchanged) from the 933 rows on disk, playing
    nothing; manifest, verify, selection and lock. 36 s, about 0.75 GB.
  - The spec records it in `finished_by` (mode, source fingerprint at 93ab7c46, DuckDB cap, note).
  - **The selection logic is identical between eca55b2c and 93ab7c46** (AST source of each function compared):
    - `prescreen.py`: `staged_decision`, `judge`, `member_rows_complete`, `R10`, `R9`, `RULES`, `KeepRule`, `LINES`,
      `FLOOR`, `trim_to_ratio`, `rejudge_doc`, `v4_candidates`, `reference_problems`, `candidate_entry`,
      `selection_jobs`, `selection_rosters`, `selection_pins`, `v4_rule_pins`;
    - `registry.py`: unchanged as a whole.
  - The package changes since eca55b2c are the recompute, replay and finish modes and the DuckDB cap's plumbing.
- **The three checks before intermediates were deleted** (`prescreen --mode rejudge-recompute` at f2c97c01, VM, DuckDB 1
  GB, MemoryMax 1500M, 25 s): **MATCH**.
  - The dataset verifies against its manifest.
  - Its episodes equal the recorded rows at both sizes (933 each way).
  - The selection rebuilt from the rows is byte-equal to the locked one.
  - One 12-producer episode replays exactly from its Parquet tables.
- **Cost:** 6.584 + 1.688 = **8.272 vCPU-h**, G2 step 2. The stops were 7.79 for the run and 2.5 for the resume, both
  approved; the total is within the superviser's ruling-36 limit of 9.35.

## Events

- Dataset **`EXP-0180-gate-v4-rejudge`**: every play at both sizes, 933 episodes, 1.9 GB of Parquet, at
  `/srv/research/event-data/EXP-0180-gate-v4-rejudge/resume/rejudge/events/dataset` (outside git).
- Manifest `artifacts/rejudge/manifest.json`.
- The first run's partial Parquet copy (`.../run/rejudge/events/dataset`, 1.3 GB, superseded by the resume's) is kept:
  the intermediates rule never deletes Parquet.
- Intermediates deleted after the three checks (the director's rule, 2026-12-09): both pulls' `segments_json` and work
  directories, **5.4 GB**. `/srv/research` went from 87% to 81% (18 GB free).

## Files

- `artifacts/rejudge/`: `selection.json`, `selection_lock.json` (`c3f313c4…`), `spec.json` (with `finished_by`),
  `episodes.csv` (LFS), `contract_failures.csv` (header only), `manifest.json`, `segment_stats.jsonl`, and the exit
  markers `rejudge.exit` (the resume's tail failure), `finish.exit`, `recompute.exit`.
- `artifacts/worlds_v4_draft.json`; `artifacts/run/` and `artifacts/resume/`: stamps, host, logs, watchdog logs.

## Conclusions

- **Under the new world rules, 64 of gate v3's 89 hard-family worlds are still hard.** The 25 others became too easy for
  the hand-written members, most of them just over the line.
- **The development set nearly holds:** one gate short (`ws_wide` 42 shocked). The sealed set is short 7 gates. Both go
  to the director before any widening.
- **Two infrastructure causes found:**
  - DuckDB's 400 MB cap on large Parquet files (DIAGNOSTICS 70, fixed by a cap on the events connection);
  - recorded plays priced on play-only seconds; the timing split to confirm this is the first follow-up.
