# EXP-0179: the final tier taught from `follow:1`'s rule (rebuild ruling 81): valid; `follow_at_12`, the gate passed (`s6` 55,816 against `s5`'s 50,008, +11.6%), **V at 42 `holds_at_42`** (9 of 9 at 0.95 of R; pooled 1.053 of R; full orders 1.044 of R's; no death); V at 12 `no_regression`, ahead of R

**Plain English.** At 42 producers the candidate `s5` was level with the hand-written reference R in units but one
world-episode short of the line, and short of R on full orders: its final-tier producers held too little stock, and the
labeller's level labels for that tier bore no relation to the orders each producer received (rulings 79-80). A
play-only arm (EXP-0178) showed that setting the final tier's level to three cycles of the input need of the orders a
producer is being sent (`follow:1`, from its own view) lifts `s5` over the line. This step taught that rule to the
student, without a new rollout or a planner solve: every round's training records were copied with the final tier's
level labels replaced by the rule's value on each record's own state, and the student refitted on them. First, a
play-only check at 12 (**`follow_at_12`**: `s5` with the rule on V at 12 not behind its own recorded rows by the 3 SE
floor in either cell, no death) passed. The new student **`s6`** (the refitted level and routing, plus `s5`'s learned
accept head) passed the gate (55,816 against `s5`'s 50,008 on the four held-out 42-producer world-episodes, +11.6%) and
**meets the line at 42: 9 of 9 world-episodes at 0.95 of R, pooled 1.053 of R, mean full-order ratio to R 1.044, no
death (`holds_at_42`).** At 12 it does not regress against `s5` and stays ahead of R (+678 units a world, 3 SE floor
cleared; better full orders and worst fill).

## Results

**Step 1, the rule at 12** (`s5` + `follow:1`, 28 world-episodes, against `s5`'s EXP-0176 rows): calm parity (−19.4, SE
11.4), shocked parity (+43.7, SE 59.5), no death: **`follow_at_12`**. Neutrality: `own` on calm-020 equals `s5`'s row.

**Step 2, the relabel** (final tier only; mean label in units of m, old → new):

| records | family | final-tier records | mean old → new |
|---|---|---|---|
| rounds 0-2 (12) | sparse_wide | 38,400 | 0.216 → 0.182 |
| rounds 0-2 (12) | ws_loaded | 94,400 | 0.939 → 0.997 |
| rounds A-C (42) | ws_loaded | 9,730 | 0.521 → 0.557 |
| rounds A-C (42) | ws_wide | 7,658 | 0.290 → **0.392** |

The tier from the records equalled `producer_roles` on every world; no final product had more than one input.

**Step 3, the fit** (warm from `s5`, `level_own` at zero weight: the start equal to `s5` on 256 decisions): 4 epochs,
played epoch 3 chosen on the held 42-producer records; 598 s; peak RSS 12.3 GB; not diverged.

**Step 4, the gate:**

| world-episode | `s6` | `s5` |
|---|---|---|
| ws_loaded calm-001 | 24,189 | 19,780 |
| ws_loaded calm-006 | 18,236 | 18,287 |
| ws_loaded shocked-256 | 2,689 | 2,270 |
| ws_wide calm-004 | 10,702 | 9,671 |
| **sum** | **55,816** | **50,008** |

**Step 5, V at 42** (EXP-0170's nine): **`holds_at_42`**.

| world-episode | / R | full orders / R's | / `s5` |
|---|---|---|---|
| ws_wide shocked-259 | 1.152 | 1.063 | 1.040 |
| ws_wide shocked-271 | 1.098 | 1.104 | 1.112 |
| panel 1778699018 | 1.054 | 1.072 | 1.059 |
| panel 652186053 | 1.035 | 1.041 | 1.094 |
| ws_loaded calm-005 | 1.034 | 1.042 | 0.999 |
| ws_loaded calm-004 | 1.033 | 1.036 | 1.036 |
| panel 533770213 | 1.028 | 1.037 | 1.073 |
| ws_wide calm-005 | 1.023 | 1.020 | 1.123 |
| ws_wide calm-001 | **0.980** | 0.979 | 1.163 |

- 9 of 9 at 0.95 of R (the least 0.980 on `ws_wide` calm-001, where `s5` stood at 0.843); pooled **1.053** of R and 1.062
  of `s5`; mean full-order ratio to R **1.044** (the least 0.979; `s5` 0.908); no death.

**V at 12** (28 world-episodes): against `s5`'s rows `no_regression` (calm parity −18.8, SE 10.3; shocked parity +33.1,
SE 49.6; no guard worse); **against R `better`** (+678 units a world, SE 127, 20 worlds; working capacity at the end
+2,354, full-order share +0.072, worst fill +0.098; no guard worse).

## Against gate v3's clauses, as far as these rows go (rebuild ruling 82)

`s6` (with `acc:exp`) is the rebuild's candidate in place of `s5` (ruling 82): a **candidate for a development report**;
"would pass" is not claimed. R here is the best of four reference members; the gate's roster is larger.

- **Units, calm:** the margin 1.05 is met at 12 (1.071) and **not at 42**: the four calm world-episodes average 1.018,
  and one (`ws_wide` calm-001) sits at 0.980, which would also fail `no_losing_world`.
- **Units, shocked:** the margin 1.10 is 1.092 at 12 (about 1.07 to 1.12 at 42).
- **Full orders:** the mean ratio to R at 42 is 1.044, inside the 0.95 `full_orders` margin.
- **The director's figures from the rows:** at 42 pooled 0.942 of the labeller; held stock 0.26 of R's; working capacity
  at the end 1.88 x R's (the least 1.47 x). At 12, calm +530 units a world (SE 113, 16 of 16, ratio 1.071) and shocked
  +1,270 (SE 335, 4 of 4, 1.092); 0.985 and 0.977 of the labeller; orders in full 0.955 / 0.930 against R's 0.891 /
  0.826; the worst-served consumer's fill 0.942 / 0.898 against 0.853 / 0.763; working capacity 1.70 to 1.77 x R's;
  held stock half of R's.

## Run

- Pre-registration `rb_prereg_dagger_42d_v1` **499ec010** (frozen at 2a757ba8 after one review round and its fixes at
  f2afe085); run commit c17252f2; ccx23 179714936 (AMD EPYC-Milan), foreground, alive check passed.
- Size (EXP-0176's measured seconds, the relabel at its measured 1.07 / 3.76 s a file, the routed-need input's measured
  16 s): estimate 2.649, guard 3.973 within 4.00 (the director's room 3.94, the superviser's extension). Run 1,569 s
  (step 1 139 s, relabel 240 s, fit 604 s, gate 121 s, reads 445 s), rc 0, recompute **MATCH**; worker life **2.023** →
  RB-2's step. Its freeze ledger ran on the VM.
- Validity: every planned row; `own` equal to `s5`'s; digests; the tier cross-check equal on every world; the start
  check equal; every episode in the dataset; the dataset verifies; `accept_head_by_episode.sql` equal to the rows.

## Events

Dataset **`EXP-0179-dagger42d`** at `/srv/research/event-data/EXP-0179-rb-dagger42d/run/read/events/dataset` (86 MB,
outside git), with `decision_intent` and `accept_head`; verify MATCH. Manifest `artifacts/run/events/manifest.json`
(sha256 3b752471…). The relabelled record copies (560 MB) at
`/srv/research/event-data/EXP-0179-rb-dagger42d/run/read/relabelled`, each with its stats and hash, outside git.

## Files

- `artifacts/run/read/`: `reading.json`, the rows (`follow12_rows.jsonl`, `gate_rows.jsonl`, `v42_rows.jsonl`,
  `v12_rows.jsonl`), `fits/s6.json`, `models/s6.pt` (and every epoch), the size and exit markers; `artifacts/run/`:
  stamps, host, logs.

## Conclusions

- **`s6` holds at 42 by the pre-stated line, the first learned stack to do so:** 9 of 9 world-episodes at 0.95 of R,
  pooled 1.053 of R, full orders 1.044 of R's, no death; and it stays ahead of R at 12 with no regression against `s5`.
- **The cause and the remedy are named:** the final tier's level now follows the orders a producer receives (taught
  from an own-state rule on the records already held, no new rollout or solve); the head declines fewer orders and the
  full-order share passes R's.
- **Next (ruling 82):** `s6` is the candidate; the roster question goes to the user before any gate work, and the
  gate revision's screen is sized under both answers before anything is built.
