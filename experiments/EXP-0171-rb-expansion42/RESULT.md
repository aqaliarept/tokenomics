# EXP-0171: the expansion probe at 42 (rebuild ruling 71): valid; `more_than_expansion` and `not_inputs` (1 of 9 world-episodes at 0.95 of R each); with the expansion fixed, the final tier's level head under-asks at 42

**Plain English.** EXP-0170 found that the candidate stack `s2`, trained at 12 producers, collapses at 42: on 8 of 9
world-episodes it never raises its inventory limit, its input asks are cut to the space left, and three inputs (raw
counts of producers) sit far outside their trained range. This probe asked which part fails. It played only, with
nothing refitted, on the same nine 42-producer world-episodes, in three arms of `s2`:
- **`own`**: unchanged, a neutrality check on one world-episode. It must equal EXP-0170's row; it does (0.686 of R).
- **`reactive`**: the expansion bit forced on whenever the producer's own wanted asks were cut the cycle before; nothing
  else changed.
- **`neutral`**: the three producer counts (`suppliers`, `declarers`, `eligible_producer_count`) shown as if the world
  had 12 producers (count × 12 ÷ 42), after the size-free shares are computed; nothing else changed.

Each arm had a pre-stated reading at 0.95 of R on at least 7 of the 9 world-episodes: `expansion` for `reactive`,
`inputs` for `neutral`.

**Both readings are negative: `more_than_expansion` and `not_inputs`, 1 of 9 at the line each.**

| arm | `s2` / R by world-episode (sorted) |
|---|---|
| `own` (EXP-0170) | 0.108, 0.203, 0.205, 0.297, 0.347, 0.349, 0.354, 0.686, 1.045 |
| `reactive` | 0.626, 0.643, 0.689, 0.705, 0.749, 0.803, 0.806, 0.943, 1.038 |
| `neutral` | 0.111, 0.178, 0.211, 0.303, 0.530, 0.550, 0.562, 0.749, 1.044 |

**Fixing the expansion lifts every failing world-episode but does not reach R.** Under `reactive`:
- the limit grows (88–164 a producer at the end, against 30 under `own`);
- cut asks almost disappear (0.89–0.99 of wanted asks pass);
- the units rise from 0.11–0.69 to 0.63–0.94 of R.

**Rescaling the three counts alone barely helps.** Under `neutral` the expansion stays off (0–22 expansions on 8 of 9
world-episodes) and the asks stay cut. Only the panel world rises (0.35 → 0.53–0.56).

**What remains under `reactive`: the final tier asks too little.** With the asks passing, the student's level L̂ (on
unbound decisions, the labeller's selection) is set against the labeller's level from its own recorded 42-producer
plays. The labeller's level is an integer, about half a unit above a continuous L̂.

| world-episode | final tier: `s2` L̂ / labeller | intermediate tier: `s2` L̂ / labeller | `reactive` / R |
|---|---|---|---|
| panel shocked-00 (3 episodes) | **9.5–10.8 / 30.9–31.2** | 27.9–36.6 / 25.6–26.0 | 0.75–0.81 |
| V calm ws_loaded-004 | **7.6 / 11.7** | 14.0 / 9.6 | 0.943 |
| V calm ws_loaded-005 | **26.9 / 49.3** | 37.4 / 29.0 | 1.038 |
| V calm ws_wide-001 | **3.0 / 6.7** | 7.4 / 6.6 | 0.626 |
| V calm ws_wide-005 | **4.1 / 9.1** | 8.1 / 8.1 | 0.689 |
| V shocked ws_wide-259 | **5.0 / 16.4** | 9.4 / 16.7 | 0.705 |
| V shocked ws_wide-271 | **3.2 / 10.0** | 8.2 / 10.2 | 0.643 |

The final tier's level is a third to two-thirds of the labeller's on every world-episode. The intermediate tier's is at
or above the labeller's on the loaded worlds and on `ws_wide` calm, and below it on `ws_wide` shocked. The orderer is
not separated by this read.

**The three count columns** grow with the economy's size by construction: on average 4.0 producers declare a product at
12 and 12.2 at 42 (`count_columns` in `reading.json`).

**What follows (pre-stated):** neither `expansion` nor `inputs`, so the level and orderer heads are read at 42 before
anything is fitted. The next step is the director's.

## Run

- Pre-registration `rb_prereg_expansion42_v1` **ff73354c** (frozen at aaee5ddb, after two re-freezes: one for a JSON
  round trip in the pin check, one for the reviewer's notes); run commit 0b0bbfa8; ccx23 179624986 (x86).
- Size: 19 plays (`own` 1, `reactive` 9, `neutral` 9), estimate 1.063, guard 1.595 inside the allowance of 1.6 (raised
  from 1.0 by the director with the `neutral` arm), stop 1,218 s.
- Run 21:13–21:23Z, rc 0; recompute **MATCH**; worker life **0.902** → stage 3 (billed 49.692, room 1.86). Its ledger
  worker took 0.921 (one test needed an input outside git and was made self-contained).
- Validity: rows complete, digests equal to EXP-0166's present-teacher rows, `own` equal to EXP-0170's row, no action
  component but the expansion bit changed (zero by construction), the labeller's 42 dataset verified against its
  manifest (d258007b…), the dataset verifies, the shortest play replayed exact.

## Events

Every play was recorded, with `decision_intent`: dataset **`EXP-0171-expansion42`** (19 episodes, 65 MB) at
`/srv/research/event-data/EXP-0171-rb-expansion42/run/read/events/dataset`, outside git; verify MATCH. Manifest:
`artifacts/run/events/manifest.json` (sha256 35b01b6e…).

## Files

- `artifacts/run/read/`: `reading.json`, `rows.jsonl`, `labeller_levels.json`, `sizes.json`, the plan, exit markers.
- `artifacts/run/`: `job.exit`, `stamps`, `host.json`, logs.

## Conclusions

- **At 42 the collapse is more than the expansion head.** Firing the expansion from the producer's own cuts lifts the
  failing world-episodes from 0.11–0.69 to 0.63–0.94 of R, but only 1 of 9 reaches 0.95.
- **The raw producer counts are not the lever on their own:** shown at the size the students were fitted on, they leave
  the expansion off.
- **What remains points at the final tier's level head:** with the asks passing, its level is a third to two-thirds of
  the labeller's at 42.
- **Next:** the director's (the level and orderer heads at 42, by the pre-stated branch).
