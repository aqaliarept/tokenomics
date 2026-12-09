# EXP-0178: the level arms at 42 (rebuild ruling 80): valid; both arms `lifts`; pair reading `more_stock_enough` - with only its final tier holding more stock, `s5` meets the line at 42 (9 / 8 of 9 at 0.95 of R; pooled 1.046 / 1.047 of R; full orders 1.04 / 1.03 of R's)

**Plain English.** At 42 producers the candidate `s5` (EXP-0176) stays under the hand-written reference R because its
final-tier producers decline consumer orders they have no inputs for; the record shows the tier buys a thin level
(7.05 against the labeller's 21.76) and the labels, counted once per order, hold about the right total for the tier
(1.144, `split_only`) but spread it with no relation to where the orders land (ruling 79 / 80). This step changed only
the final tier's predicted stock level in play and kept everything else of `s5`: **`follow:1`** set it to 3 x the
per-cycle input need of the orders the producer is being sent (from its own view: an EMA of about 5 to 6 cycles of
routed units, re-routed orders counted again, through the recipe), **`scale:1.5`** multiplied `s5`'s own level by 1.5.
Pre-stated per arm: **`lifts`** when at 0.95 of R or more on at least 7 of 9 world-episodes **and** the mean full-order
ratio to R is at least 0.95. **Both lift:** `follow:1` on **9 of 9** (pooled **1.046** of R, full orders **1.040** of
R's), `scale:1.5` on **8 of 9** (1.047, 1.031); no death. Pair reading: **`more_stock_enough`**: more stock at the final
tier is enough to meet the line at 42; following the orders received does it with less stock than scaling.

## Results

| world-episode | `follow:1` / R (/ `s5`) | `scale:1.5` / R (/ `s5`) | full orders / R's (follow, scale) |
|---|---|---|---|
| ws_wide shocked-259 | 1.145 (1.034) | 1.169 (1.055) | 1.059, 1.087 |
| ws_wide shocked-271 | 1.089 (1.102) | 1.090 (1.104) | 1.097, 1.082 |
| panel 1778699018 | 1.049 (1.053) | 1.052 (1.057) | 1.087, 1.090 |
| ws_loaded calm-005 | 1.034 (0.999) | 1.036 (1.001) | 1.041, 1.043 |
| ws_loaded calm-004 | 1.024 (1.026) | 1.020 (1.022) | 1.027, 1.024 |
| panel 533770213 | 1.023 (1.069) | 1.036 (1.082) | 1.039, 1.056 |
| panel 652186053 | 1.018 (1.077) | 1.023 (1.081) | 1.032, 1.039 |
| ws_wide calm-005 | 1.013 (1.112) | **0.993** (1.089) | 1.014, 0.970 |
| ws_wide calm-001 | **0.969** (1.150) | **0.925** (1.097) | 0.961, 0.883 |

- **`follow:1`: `lifts`** (9 of 9 at 0.95; mean full-order ratio 1.040; no death). Pooled 1.046 of R, 1.055 of `s5`.
- **`scale:1.5`: `lifts`** (8 of 9: calm-001 at 0.925; mean full-order ratio 1.031; no death). Pooled 1.047 of R, 1.056
  of `s5`.
- **The two `ws_wide` calm world-episodes**, where `s5` was furthest from R (0.843, 0.911): `follow:1` 0.969 / 1.013,
  `scale:1.5` 0.925 / 0.993.
- **Stock and declines** (`stock_and_head_by_tier.sql`, checked against the rows; R's plays at 42 are not in the record):
  mean stock a final-tier producer holds, over the nine, `s5` 23.7, `follow:1` **34.3**, `scale:1.5` **47.3**; at the
  intermediate tier `s5` 57.0, `follow:1` 47.7, `scale:1.5` 39.9. The head declines **21.3%** (`follow:1`) and **19.7%**
  (`scale:1.5`) of the final tier's default-accepted composites against `s5`'s 34.3%. `follow:1` meets the line with
  less final-tier stock than `scale:1.5` (34.3 against 47.3) and on one more world-episode.
- **The hook fired:** every arm play changed the level of all 1,400 final-tier decisions (14 producers x 100 cycles; one
  play 1,399) and no other tier's.
- Neutrality: `own` on calm-004 equals EXP-0176's `s5` row (units, death, full-order counts, the head's counts).

## Run

- Pre-registration `rb_prereg_level_arms42_v1` **e0fdfd41** (frozen at 02a62c7b after one review round and its fixes
  at 9f49df3b); run commit 11b60fac; ccx13 179706770 (AMD EPYC-Milan), foreground, alive check passed.
- Size: 19 plays at `s5`'s measured seconds x 1.0 (the arms measured 0.83 / 0.91 of `own` at horizon 15) x 1.5: estimate
  1.089, guard 1.634, stop 2,723 s. Run 1,192 s, rc 0, recompute **MATCH**; worker life **0.810** → RB-2's step. Its
  freeze ledger ran on the VM.
- Validity: every planned row; digests equal to EXP-0176's; `own` equal; the hook fired on every arm play; every episode
  in the dataset; the dataset verifies; `accept_head_by_episode.sql` and the stock tables' head counts equal to the rows;
  EXP-0176's dataset verifies; the shortest play replayed exact; the decode copy's drift guard.

## Events

Dataset **`EXP-0178-level-arms42`** at `/srv/research/event-data/EXP-0178-rb-level-arms42/run/read/events/dataset` (68
MB, outside git), with `decision_intent` (each decision's `level_hat` after the arm) and `accept_head`; verify MATCH.
Manifest `artifacts/run/events/manifest.json` (sha256 ec52c6ea…). The `arm` column reads `s5:acc:exp` for every arm:
split by `episodes.job_key`.

## Files

- `artifacts/run/read/`: `reading.json` (per arm the reading, ratios, hook counts, per world-episode figures; the pair
  reading; the stock and head tables), `rows.jsonl`, the plan and size, exit markers; `artifacts/run/`: stamps, host,
  logs.

## Conclusions

- **`more_stock_enough`:** with only the final tier's level raised, `s5` meets the pre-stated line at 42 and the
  full-order guard (`follow:1` 9 of 9, 1.046 of R pooled, 1.040 of R's full orders; `scale:1.5` 8 of 9, 1.047, 1.031),
  no death. What held `s5` back at 42 is the final tier's thin stock.
- **Following the orders received does it with less stock** (34.3 against 47.3 a final producer) and reaches the line
  on the hardest world-episode (calm-001, 0.969 against 0.925).
- These are diagnostic arms, not a student: by ruling 80 the labeller variant is designed from the arm that lifts and
  is sized and read by play before it labels. **Next:** the director's.
