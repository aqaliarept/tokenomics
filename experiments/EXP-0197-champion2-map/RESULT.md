# EXP-0197: the champion's headroom map (add-champion-iteration-2 task 1.2): room at 12, thin at 42

**Play only; not an acceptance read.** The champion `s7` and five hand-written members on fresh worlds under set v4's
rules, and the labeller (the stage-B planner `s7` imitates) on a subset of the worlds where `s7` leaves room.

## Plain English

**The question.** `s7` fills almost every order on the development worlds of set v4 (0.968 after the warm-up on the hard
worlds). A second iteration has to find worlds where `s7` still leaves orders unfilled: where in the world space is
that room, how much is there, and what loses those orders?

**What was played.**
- Fresh worlds that nobody had played: 256 from the whole world space at 12 producers (`space`), and 128 from the
  heavy-load corner `ws_heavy` (`heavy`), 96 at 12 and 32 at 42.
- On each world, `s7` (recorded with its events) and the five hand-written members U4 and `k5_rf5x` x `random`.
- The labeller on the worlds where `s7` filled under 0.95: 16 at 12. At 42 only one world qualified.

**The classes.** Each world is classed by the share of the orders placed after cycle 30 that `s7` delivered (its
"fill"): `full` (0.98 or more), `near` (0.95 to 0.98), `room` (under 0.95) or `dead` (`s7`'s economy died).

**The answer.**
- **At 12 producers there is room, but only just: `room_exists`.** 38 of 352 worlds are `room`, 11.5% of the heavy sample
  and 10.5% of the world-space sample, both just over the 10% line. On those worlds `s7` fills a median 0.876, and the
  lowest falls to 0.41. Elsewhere it fills almost everything: the median world's fill is 0.997, and 283 of 352 are `full`.
- **At 42 producers there is almost none: `room_thin`.** One world of 32 is `room` (fill 0.945); 29 are `full`.
- **Where the room is at 12** (the share of `room` worlds per bin; reported, never deciding):
  - the `burst` demand pattern (32% of the world-space worlds with it, 4 of 6 in the heavy sample);
  - the thinnest choice, `sparse_f2` (19% and 26%);
  - low capacity scale in the world space (20% in the lowest third);
  - the heaviest load third in the heavy sample (25%).
- **What loses the units (`leading_loss`).** At 12, no single reason leads: of the unfilled consumer units on the `room`
  worlds, 50% end with the supplier declining the sub-order (`rejected:declined`) and 44% outbid at the supplier's
  auction (`rejected:displaced`); the lead is 0.06, under the 0.10 line. At 42, on its one world, `rejected:displaced`
  leads by exactly the line (55% against 45%).
- **The teacher is ahead of `s7` there: `labeller_ahead` at 12.** On the 16 labelled `room` worlds `s7` delivers 0.924 of
  the labeller's units (the mean of the per-world ratios; 0.934 pooled), under the 0.97 line. At 42 the one labelled
  world reads 0.963 (`labeller_ahead`, `labeller_short`: one world, not eight).
- **Against the hand-written members** `s7` is at or above the best of the five almost everywhere: the median world reads
  1.0, and on the `room` worlds at 12, 1.015.
- **One `s7` death:** `ws-champion2-map-12-0229`, a world-space world where the best member fills 1.0.

**What changes (D2, stated before the play).** At 12 the map reads `room_exists`, so the iteration's training and gate
worlds come from the region the map names. That region is thin (just over 10%), concentrated in bursty demand and the
thinnest choice, and on it the present teacher is still about 8% ahead of `s7`. Which gate worlds the round adds is the
user's decision, brought by the director with this map. At 42 the map reads `room_thin`.

## Results

| size | sample | worlds | `full` | `near` | `room` | `dead` | `room` share | reading |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 12 | space | 256 | 208 | 20 | 27 | 1 | 0.105 | |
| 12 | heavy | 96 | 75 | 10 | 11 | 0 | 0.115 | |
| 12 | both | 352 | 283 | 30 | 38 | 1 | 0.108 | **`room_exists`** (both samples ≥ 0.10) |
| 42 | heavy | 32 | 29 | 2 | 1 | 0 | 0.031 | **`room_thin`** |

- **`leading_loss`:**
  - at 12, `none`: declined 0.496, displaced 0.435, no fit 0.065, lead 0.061;
  - at 42, `rejected:displaced`: 0.546 against declined 0.445, lead 0.10.
- **The labeller:**
  - at 12, `labeller_ahead`: 0.924 (pooled 0.934), 16 of 16 played;
  - at 42, `labeller_ahead` and `labeller_short`: 0.963 on 1 world.
- **The inventory-limit cut** (`champion2_limit_cuts.sql`, `room` worlds at 12): after the warm-up, 575 final-tier and
  1,828 intermediate-tier producer-cycles had their wanted input asks cut by the inventory limit's headroom. Against
  9,032 and 7,079 uncut, that is 6% and 21% of the asking producer-cycles; the units short are 83.8 k and 522 k. Every
  cut is explained by the headroom (cause `limit`; no `other`).
- **The input orders on the `room` worlds at 12** (`thin_stock_tier.sql`): about half of the input units ordered go
  unfilled, at both tiers (final 216 k of 432 k, intermediate 265 k of 499 k). The intermediate tier's losses end in
  `rejected:no_fit` (`thin_stock_other.sql`: 338 k units unfilled, the bundle did not fit the supplier's capacity).
- **The lever tables** (`reading.json` `by_lever`, per sample and size) and every event table (`tables.json`) are in
  `artifacts/`.

## Validity

- **On the worker:**
  - the run valid: 384 `s7` plays, 1,920 member plays and 17 labeller plays, with no failure;
  - digests equal across each world's plays;
  - the labeller's worlds equal to `s7`'s recorded ones;
  - every `s7` row's units equal the event query, each with its intent rows;
  - the dataset verified with its driver tables.
- **Recompute MATCH on the worker:**
  - the checks again, the labeller subset re-derived from `s7`'s rows and equal to the recorded one;
  - `reading.json` and `tables.json` rebuilt equal;
  - one `s7` episode per size and one labeller episode replayed exactly.
  - The intermediates were deleted after it.
- **On the research VM:** the dataset verified again (MATCH, 278 MB).

## Run

- **Pre-registration:** `openspec/changes/add-champion-iteration-2/notes/1.2.md`, frozen at fd23f0bb (sha256
  `bb41716c…`). The driver is `eval/champion2_map.py` at cc4fdac0. The suite ledger was complete at the run commit
  fd23f0bb.
- **Worker:** ccx33 183019793 (AMD EPYC-Milan, x86_64), launched in the foreground; the alive check passed.
- **Timing:** estimate **18.398** against the line 20. The stop was lowered from 30 to 27.597 at 11:07:44Z.
  - The run took 30 min, far under the estimate: the price had assumed eight labeller plays at 42, with the longest
    recorded one 4,613 s.
  - Only one world at 42 was under 0.95, and its labeller play took 73 s.
- **Cost:** worker life **4.424 vCPU-h**, in tranche I2.

## Events

- **Dataset:** `EXP-0197-champion2-map` at `/srv/research/event-data/EXP-0197-champion2-map/run/m/events/dataset`
  (outside git, 278 MB: `s7`'s plays with `decision_intent` and the labeller's). The five members are unrecorded (D2 as
  settled). Manifest: `artifacts/manifest.json`.

## Conclusions

- **`room_exists` at 12, thinly; `room_thin` at 42.** `s7` leaves room on about one world in nine at 12, concentrated in
  bursty demand, the thinnest choice and low capacity. On those worlds the present teacher is about 8% ahead of it. At
  42 it fills almost every sampled world.
- **What loses the units on the room worlds:** suppliers declining sub-orders and bids outbid at the auction in about
  equal parts. Upstream, the intermediate tier's input orders that did not fit their supplier's capacity, and the
  inventory limit cutting a fifth of the intermediate tier's asks.
- **Next (D2):** the director brings the map to the user with the gate-world question; the search's worlds (D4) come
  from the named region.
