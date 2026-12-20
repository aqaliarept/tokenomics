# EXP-0194: `s7`'s round and fit (rebuild ruling 88, task 5.8, steps 1–2): the units land on the arm

**A training run, not a read.** The floored arm `buf:peak` played on fresh training worlds, its decisions recorded, and
`s7`'s six unit parameters fitted to them. `s7`'s read is EXP-0195.

## Plain English

**The question.** EXP-0193 showed that the floored arm, `s6` with a hand-set floor on its stock targets and a
hand-set expansion rule, passes set v4's development verdict. `s7` is `s6` with two small learned units: a floor on
the level target and a press on the expansion toggle. Can those units learn the arm from the arm's own plays?

**What was played.** The arm on 128 fresh training worlds that no gate set or read uses: 24 per cell at 12 producers
and 8 at 42, over `ws_heavy` and `sparse_wide`, calm and shocked. Every decision of a floored producer was saved as a
training record: 166,400 records, the input `peak14` included, labelled with what the arm played. Each record was
checked against the event record of the same play: the level against the decision's recorded target, the toggles
against what fired, and the 14-cycle peak against the routed bids.

**The fit.** Only the six unit parameters move; every other weight stays as in `s6`. Every eighth world is held out
(16 worlds, 20,800 decisions). The arm's own values are known: a floor gain of 1, a multiplier of 2, an offset of 0,
and an expansion threshold of 0.8.

**The answer: the units land on the arm.**

| parameter | fitted | the arm's |
|---|---:|---:|
| floor gain g | 0.9993 | 1 |
| floor multiplier k | 2.0006 | 2 |
| floor offset c | 0.0000 | 0 |
| expansion threshold −b / w | 0.786 | 0.8 |

On the held worlds:
- **the level:** the median relative error against the arm's target falls from 0.24 at the start to 0.000085;
- **the press:** it fires on 99.5% of the 2,448 decisions where the arm pressed, against 1.8% at the start.

**What changes.** `s7` (`artifacts/fit/s7.pt`, sha256 `2dce3ee0…`) is ready for its development read by reuse
(EXP-0195). That read decides, and checks `s7`'s fidelity to the arm per cell, the thin cells among them.

## Results

- **The round** (`artifacts/round.json`): valid, 128 plays, 166,400 records, no clash, no death.
  - Every record equals its `decision_intent` target, fired and pressed.
  - Every record's `peak14` equals the window peak from `bid_routed`.
- **The fit** (`artifacts/fit/fit.json`): 2,000 full-batch Adam steps (lr 0.05) on `s6`'s cached outputs. The best
  held step is the last; held loss 4.39 → 0.142.

  | step | 50 | 450 | 850 | 1,250 | 1,650 | 2,000 |
  |---|---:|---:|---:|---:|---:|---:|
  | held loss | 0.829 | 0.254 | 0.201 | 0.173 | 0.145 | 0.142 |

- **Representability on the held records** (start → fitted):
  - level relative error, median 0.243 → 0.000085, 99th percentile 1.0 → 0.00041;
  - press fired where the arm pressed: 0.018 → 0.995.

  The press's gain g_t is 0.268 at a slope of 1,000 · w (w 1.386).

## Validity

- **On the worker:**
  - the round valid: the dataset verified, episodes exactly the rows', the units check, and every record against the
    event record;
  - recompute MATCH (the checks, the records' sha256, two replays);
  - then the fit on the same worker;
  - the intermediates deleted after the recompute.
- **On the research VM:** the dataset verified again (MATCH), and the `ws_heavy` 42 world `rb-s7-ws_heavy-42-calm-0000`
  replayed exactly.

## Run

- **Pre-registration:** `openspec/changes/rebuild-learned-stack/notes/5.8.md`, frozen at 80a33259 (sha256 `6b14254e…`).
  - The code: 5.6 (baf85606, the review fixes 48a1643e) and 5.8 (3f52215b, 69683b52, 7b3e0b43).
  - The suite ledger is complete at c32c9aa0 and at the run commit 80a33259.
- **Worker:** ccx23 181871612 (AMD EPYC-Milan, x86_64), the first choice, launched in the foreground; the alive check
  passed.
- **Timing:** estimate **3.291** against the line 6: cpu 3,317 s; wall 2,962 s with the fit's 900 s × 1.2; longest play
  189 s.
  - The stop was lowered from 9 to 4.937 at 11:05:30Z.
- **Plays:** 11:03–11:17Z (14 min), the recompute 26 s, the fit 70 s.
- **Cost:** worker life **1.455 vCPU-h**, booked to RB-2 from the unallocated.

## Events and records

- **Dataset:** `EXP-0194-rb-s7-round` at `/srv/research/event-data/EXP-0194-rb-s7-round/run/bf/events/dataset`
  (outside git, 109 MB, with `decision_intent`). Manifest: `artifacts/manifest.json`.
- **The training records:** `/srv/research/event-data/EXP-0194-rb-s7-round/run/bf/records/` (133 MB, outside git),
  each pinned by sha256 in `artifacts/round.json`.

## Conclusions

- **`s7`'s units reproduce the arm on held training worlds.**
  - The floor at g 0.999, k 2.001, c 0.000: the arm's 2 × the 14-cycle peak.
  - The press at threshold 0.786 against the arm's 0.8, firing on 99.5% of the arm's presses.
- **Next:** EXP-0195, `s7`'s development read by reuse on set v4 at 12 and 42.
  - Fidelity per cell against EXP-0193.
  - The thin cells are reported: `ws_heavy` 42 shocked break-even 0.986, and the shocked guards 0.986 / 0.985.
