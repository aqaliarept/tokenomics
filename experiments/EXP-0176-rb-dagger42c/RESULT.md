# EXP-0176: DAgger at 42 producers, round C (rebuild ruling 77, items 4-6): valid; the gate passed (`s5` 50,008 against `s3`'s 48,734); V at 42 `not_yet_at_42` (6 of 9 at 0.95 of R; pooled 0.992 of R; full orders under R's on 8 of 9); V at 12 `no_regression`; `s5` the candidate (ruling 78)

**Plain English.** At 42 producers the students lost units because suppliers took orders they had no inputs for
(EXP-0174), and the labels taught on those starved states asked for lean stock (ruling 77). Round C changed both: the
round's rollouts were driven by `s3` with the stock-net accept rule (decline an order whose inputs the stock, net of
what is already promised, cannot cover), and the students learned the accept turn themselves from that rule's labels.
The new student `s5` is `s3`'s level and routing refitted on all rounds plus a small **accept head**: a correction on
the default acceptance that may decline an order the default would take. The pre-stated gate asked whether `s5` beats
`s3` on 4 held-out 42-producer worlds: **it does (50,008 against 48,734, +2.6%)**, so the reads ran. On the nine V
world-episodes at 42 `s5` reaches 0.95 of R on **6** (the line asks 7): **`not_yet_at_42`**, but pooled it is **0.992 of
R** (paired: parity, −20 units, SE 647), 1.16 × `s3`, no death, with 79% of orders delivered in full (`s3` 51%) **but still under R's full-order share on 8 of
the 9** (mean of the nine ratios 0.91, under gate v3's 0.95 `full_orders` margin). At 12 it
does not regress against `s2` (`no_regression`), though its working capacity at the end is lower on the calm worlds
(a guard reported, not deciding). The prediction that round C's `ws_wide` intermediate labels average above 5.50 **did
not hold** (5.43).

## Results

**The gate** (EXP-0172's 4 held-out 42-producer world-episodes, demand digests equal to `s3`'s rows):

| world-episode | `s5` | `s3` |
|---|---|---|
| ws_loaded calm-001 | 19,780 | 21,460 |
| ws_loaded calm-006 | 18,287 | 18,309 |
| ws_loaded shocked-256 | 2,270 | 1,563 |
| ws_wide calm-004 | 9,671 | 7,402 |
| **sum** | **50,008** | **48,734** |

**V at 42** (EXP-0170's nine; `holds_at_42` needs 0.95 of R on at least 7 and no death):

| world-episode | / R | / `s3` | / labeller | / base | orders in full (`s3`) |
|---|---|---|---|---|---|
| ws_wide shocked-259 | **1.107** | 1.213 | 0.857 | 1.382 | 0.71 (0.38) |
| ws_loaded calm-005 | **1.036** | 0.993 | 0.984 | 1.068 | 0.98 (0.98) |
| ws_loaded calm-004 | **0.998** | 1.812 | 0.933 | 0.966 | 0.89 (0.20) |
| panel shocked-00, 1778699018 | **0.995** | 1.172 | 0.905 | 1.057 | 0.81 (0.59) |
| ws_wide shocked-271 | **0.988** | 1.244 | 0.802 | 0.957 | 0.67 (0.31) |
| panel shocked-00, 533770213 | **0.957** | 1.103 | 0.879 | 0.985 | 0.81 (0.65) |
| panel shocked-00, 652186053 | 0.945 | 1.075 | 0.871 | 0.967 | 0.79 (0.70) |
| ws_wide calm-005 | 0.911 | 1.658 | 0.857 | 0.899 | 0.75 (0.35) |
| ws_wide calm-001 | 0.843 | 1.207 | 0.781 | 0.882 | 0.68 (0.42) |

- Pooled **0.992 of R**, **1.162 of `s3`**; no death. Paired per world (7 worlds): against R `parity` (−20, SE 647, no
  guard worse; working capacity at the end +8,835, SE 1,960); against `s3` `better` (+3,109, SE 868); against the base
  stack `parity`; against the labeller `short` (−2,641, SE 594; full-order share and worst fill worse).
- Orders delivered in full: mean **0.79** against `s3`'s 0.51, **but under R's on 8 of the 9** (`s5` 0.67-0.89 against
  R's 0.75-0.93; ratio per world-episode 0.758 (`ws_wide` calm-001), 0.807 (calm-005), 0.891-0.974 elsewhere, 1.042 on
  `ws_loaded` calm-005); **the mean of the nine ratios is 0.91, under gate v3's 0.95 `full_orders` margin.** Not worse
  than R by the paired 3 SE floor (−0.083, SE 0.034), but a development report would fail that clause today (ruling
  78).
- In the reads the head declined 158,946 of 483,986 default-accepted composites at 42 (32.8%) and 21,599 of 287,551 at
  12 (7.5%) (`accept_head_by_episode.sql`, equal to the rows).

**V at 12** (against `s2`'s recorded rows, 3 SE per cell): `no_regression`; calm `parity` (−12.3, SE 16.4), shocked
`parity` (−234, SE 166). **Guard reported:** on calm, working capacity at the end is lower than `s2`'s (−378, SE 103;
the same against `s3`: −361, SE 113); full-order share and worst fill are not worse. The reading counts units only.

**Round C** (16 rollouts, no death): 421 labeller solves (5,969 s), 17,682 producer and 94,833 orderer records, 783,731
accept rows (the rule declines 455,224, 58%); the 12-producer accept rollouts (83, no death): 431,704 rows, 35,357
declines (8.2%).

- **The prediction did not hold:** round C's `ws_wide` intermediate `level_mean` is **5.43** against 5.50 (round B);
  `ws_wide` final 3.76, `ws_loaded` intermediate 7.96, final 5.98 (`label_levels_by_tier.sql`).
- **The parallel stock input against the rule** (`accept_parallel_by_tier.sql`): differs on **0.31%** (final) and
  **0.41%** (intermediate) of default-accepted composites; under the 0.05 line.
- **The off-plan share** (`accept_offplan_by_tier.sql`, labelled cycles): **80%** of routed bids at the final tier, **86%**
  intermediate, 86% raw, are beyond the units the labeller's routing would send that producer.

**The fits:**
- Level and routing (`s5`, warm from `s3`): 4 epochs, **played epoch 3** chosen on the held 42-producer records
  (summed held-42 loss 4.627 → 4.476 → **4.372** → 4.500); 595 s wall; **peak RSS 12,343 MB** (estimate 12,324); the
  42-producer orderer records capped at 138,000 of 218,668 (46.0% of the sample), producer records 45,612 (15.2%).
- The accept head: 1,127,860 training rows, 57,473 held 42-producer rows; played epoch 8; 2.2 s. **Against the rule on the
  held 42-producer rows: agreement 0.9993** (final 0.9997, intermediate 0.9990); decline rate head 0.311 against the
  rule's 0.310. On the held 12-producer rows: agreement 0.9989, 0.137 against 0.136.

## The read of the record (rebuild ruling 78): `routing` by the letter, not discriminating alone

**Question.** On `ws_wide` calm-001, calm-005 and the panel world (its three episodes), where does `s5` lose order
units against the labeller's and the base stack's recorded plays, and when an order is lost, could a like supplier
(another producer declaring the product) have made it in that cycle? `eval/rb_record_read78.py` read the recorded
plays only (no play): EXP-0176's (`s5`), EXP-0166's 42 step (the labeller, `invest:utilg`), EXP-0170's (the base stack,
`s2`), each verified against its manifest; R's plays at 42 are not in the record. Queries: `lost_by_reason.sql`,
`level_cut_by_tier.sql`, `failed_ttl_inputs.sql` and the new `like_supplier_slack.sql`. **Recorded plainly:** the
query ran once on `s5`'s dataset (91% / 89%) before the threshold was committed; the threshold is the ruling's "most"
(0.50), unchanged.

**Pre-stated branch: `routing`** (share 0.909 > 0.50; the stricter capacity-and-inputs class 0.891). **But the
measure alone does not discriminate:** on almost every lost order of every stack a like supplier had free capacity and
the inputs, whatever the reason of the loss (the base stack's and `s2`'s losses are `failed:ttl` and
`rejected:displaced`, their share by the branch's `rejected:declined` rule is 0 only because their default acceptance
never declines). What differs is how much is lost and where:

| stack | unfilled order units (consumer / input) | declined with a like supplier able | consumer units unfilled | level at the final tier (labeller 21.8) |
|---|---|---|---|---|
| `s5` | 26,220 | 23,821 (0.909) | 15,099 (all `rejected:declined` at the final tier) | 7.05 |
| labeller | 5,302 | 2,081 (0.392) | 1,087 | 21.76 |
| base stack | 109,647 | 0 (no declines: `failed:ttl` 40,060, `displaced` 66,437) | 11,636 | 45.94 |
| `s2` | 110,249 | 0 (`failed:ttl` 91,225) | 73,741 | 5.18 |

- **`s5` loses its consumer units at the final tier by declining:** its head declines consumer orders the final
  producer has no inputs for (15,036 of the 15,099 unfilled consumer units), while a like final producer had free
  capacity and the inputs (14,690). Its final-tier level is 7.05 against the labeller's 21.76 (cut share 0.025: the level
  is low by choice, not cut); intermediate 12.82 against 18.39. No accepted bid expires (`failed_ttl_inputs.sql`: none).
- Per world-episode, `s5`'s unit gap to R (97 to 1,969) sits beside its declined-with-a-like-supplier units (2,983 to
  8,111); the labeller is ahead of R on all five (996 to 2,117).
- **Two readings remain open,** which the swap check (EXP-0177) separates: the orders go to a final producer without
  inputs while a like one holds them (routing), or the final tier buys too little (the level).

Run: ccx13 179696305 at 11c4bcd1, 29 s, rc 0, recompute MATCH; worker life **0.158** → RB-2's step. Files:
`artifacts/record-read78/` (`reading.json` with every table).

## The read of round C's labels (rebuild ruling 79): `to_director`; the labels do not follow the orders received, and a re-routing caveat sits on the per-product sums

**Question.** Is the level taught to the wrong producers? On round C's labelled states (the 16 rollouts; the level
labels are in the event store, `label_decision`), per product the final tier's summed level labels against the input
need routed to it in the labels' window (cycles c .. c + 2, the plan's three-cycle consumption), and within a product and
cycle the label against the need each producer received; on `s5`'s V plays, how often an even share of the tier's stock
could not make a declined sub-order. `eval/rb_record_read79.py`, queries `label_assignment.sql`,
`declined_even_share.sql` (committed before the first run, no exploratory run) and `reroute_share.sql` (added after the
first run, reported only). **Pre-stated:** `assignment` when the received-weighted mean of |r - 1| per product is at most
0.15 and the within-product correlation of label with orders received is under 0.30; else to the director.

**Reading: `to_director`** (per-product deviation **0.366** > 0.15; correlation **0.057** < 0.30).
- **Per product:** the final tier's labels sum to **0.634** of the routed input need (184 world-episode x product cells,
  every one under 1: quartiles 0.59 / 0.65 / 0.74, max 0.99; `ws_wide` 0.585, `ws_loaded` 0.741).
- **Caveat on that measure:** a declined sub-order is routed again the next cycle while its order lives, and the routed
  need counts it each time. In round C **39.4%** of the routed consumer quantity (the final tier's input need comes from
  consumer bids) and 57.9% of the input-order quantity is an order routed again in a later cycle
  (`reroute_share.sql`). Counted once per order the final tier's ratio would be near 0.634 / (1 - 0.394) = 1.05, inside
  the 15% line (an estimate, not the pre-stated measure).
- **Within a product: the labels do not follow the orders received** (pooled within-group correlation 0.057 over 4,358
  of 4,844 product-cycle groups); 13.8% of the label mass sits on producers that received no order in the window.
- **Even shares at the final tier are too thin:** of `s5`'s declined final-tier sub-orders on V at 42, **42.7%** could not
  be made by an even share of the declarers' mean stock (calm-001 0.75, calm-005 0.39, the panel 0.17 to 0.19); at the
  intermediate tier 8.2%.
- **For the director:** the within-product half of `assignment` holds clearly (labels independent of where orders
  land); the per-product half fails by the letter, and the measure double-counts re-routed orders by about the margin it
  misses by.

Run: on the research VM (27 s, 1.7 GB, at the memory gate; no worker, no vCPU-h), recompute MATCH; EXP-0176's dataset
verified against its manifest. Files: `artifacts/record-read79/reading.json`.

### The total settled (rebuild ruling 80, task 1): `split_only`

Measure (1) repaired as ruled: each order counted once, at its first routing (`label_assignment_first.sql`; the line
committed before its first run at c9d04bcf: the pooled ratio of the final tier's summed labels to that need within
[0.85, 1.15] `split_only`, under `total_short`, above `total_over`). **Pooled ratio 1.144: `split_only`** (just inside
the line): the tier's labels hold about the input need of the orders routed to it, so the fault is the split across
producers, not the total. Per family `ws_loaded` 1.120, `ws_wide` 1.158; cells: quartiles 1.08 / 1.19 / 1.31, min 0.91,
max 2.06; received-weighted mean |r - 1| 0.152. On the VM, recompute MATCH; `artifacts/record-read79/reading.json`
(the `total` key).

## Run

- Pre-registration `rb_prereg_dagger_42c_v1` **616d7b7d** (frozen at 04e2fe6a after the review and the superviser's
  per-tier addition; the first freeze 86c13d9e was never run); run commit 5b2f62f8; ccx23 179683048 (AMD EPYC-Milan),
  launched in the foreground, alive check passed.
- Size (measured seconds): estimate 6.40, guard 9.60 within 9.708, stop 8,319 s, memory estimate 12,324 MB. Run 4,093 s
  (rollouts 2,844 s, level fit 612 s, gate 131 s, reads 473 s), rc 0, recompute **MATCH**; worker life **4.846** → RB-2,
  ruling 77's step. Ledger workers: the first freeze's 0.291 → RB-2's reserve; the re-freeze's on the VM.

## Events

Dataset **`EXP-0176-dagger42c`** at `/srv/research/event-data/EXP-0176-rb-dagger42c/run/read/events/dataset` (outside
git) with the driver tables `label_decision`, `decision_intent`, `accept_rule`, `accept_parallel`, `accept_offplan` and
`accept_head` (schema version 5); verify MATCH. Manifest `artifacts/run/events/manifest.json` (sha256 2d1071a0…). Queries:
`label_levels_by_tier.sql`, `accept_parallel_by_tier.sql`, `accept_offplan_by_tier.sql`, `accept_head_by_episode.sql`
(each checked against the rows). Round C's record files (level, orderer and accept rows) at
`/srv/research/event-data/EXP-0176-rb-dagger42c/run/read/records`, outside git. The dataset's `arm` names the driver
or the student, not the arm of a read: split by `episodes.job_key`.

## Files

- `artifacts/run/read/`: `reading.json`, the rows (`round_c_rows.jsonl`, `acc12_rows.jsonl`, `gate_rows.jsonl`,
  `v42_rows.jsonl`, `v12_rows.jsonl`), `fits/` (`s5.json`, `s5_accept.json`), `models/` (`s5.pt`, `s5_accept.pt`, every
  epoch of both), the size and exit markers, `phase.json`; `artifacts/run/`: stamps, host, logs.

## Conclusions

- **The gate passed for the first time at 42:** learning the accept turn with a refitted level beats `s3` by 2.6% on
  the held-out training worlds.
- **`not_yet_at_42` by one world-episode** (6 of 9 at 0.95; the panel's 652186053 at 0.945); the line stands as
  pre-stated. **Parity with R pooled (0.992) and paired** in units, 1.16 × `s3`, no death; **the full-order share is
  under R's on 8 of 9 (mean ratio 0.91, under gate v3's 0.95 margin)**. What remains is the `ws_wide` calm worlds
  (0.84, 0.91 of R in units; 0.76, 0.81 in full orders), as after EXP-0174.
- **The head learns the rule almost exactly** (0.999 agreement on held rows at both sizes); the remaining gap is not the
  acceptance.
- **The labels did not rise** (5.43 against the predicted > 5.50): healthier driving states did not lift the
  `ws_wide` intermediate level the labeller asks for.
- **At 12 no regression in units against `s2`, and still ahead of R** (the director's read, ruling 78: calm +549, SE
  120, 16 of 16, ratio 1.073; shocked +1,237, SE 343, 4 of 4, 1.090). **Working capacity at the end on calm worlds is
  lower than `s2`'s** (−378 per world, 3.7 SE; 6 to 7% under `s2`'s, 1.70 to 1.73 × R's): recorded, not acted on.
- **`s5` is the rebuild's candidate stack, in place of `s2`** (ruling 78: ahead of R at 12 by 7 to 9%, level with it
  at 42 in units).
- **Next (ruling 78):** a read of the record, no play, on `ws_wide` calm-001 and calm-005 and the panel world: where
  `s5` leaves units and full orders against R's and the labeller's plays, and whether a like supplier could have made
  what was declined.
