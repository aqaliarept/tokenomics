# EXP-0174: the accept arm at 42 (rebuild rulings 75-76, step 2): valid; `not_acceptance` (3 of 9 world-episodes at 0.95 of R), yet the stock-net rule lifts `s3` from 0.853 to 0.935 of R pooled and removes the accepted-then-failed loss

**Plain English.** At 42 producers the student `s3` loses units because its suppliers accept orders they hold no inputs
for: the default acceptance checks capacity only, never input stock, so an accepted order waits as a reservation and
expires unmade (EXP-0172's read, ruling 75). This step asked how much of the gap to R that costs. It played `s3` on the
nine V-42 world-episodes with one change at every accept turn (**`stocknet`**): a bid that needs inputs is declined
when the supplier's stock, net of the inputs already promised to its held orders and to bids it accepted earlier that
turn, cannot cover it (a declined order is routed again next cycle while it lives). Nothing was trained; the rule is a
diagnostic, never a candidate policy. Pre-stated: **`acceptance`** if `stocknet` reaches 0.95 of R on at least 7 of the
9 world-episodes. It reaches it on 3: **`not_acceptance`**. But the rule lifts `s3` on 8 of the 9 (pooled 1.096 of
`s3`, 0.935 of R) and the orders delivered in full rise from 0.51 to 0.71 on average: the over-acceptance costs about a
tenth of `s3`'s units at 42; the rest of the gap to R sits on the `ws_wide` calm worlds and calm-004.

## Results

| world-episode | `stocknet` / R | / `s3` own | orders in full | declines intermediate / final (of the default's accepted) |
|---|---|---|---|---|
| ws_wide shocked-259 | **1.093** | 1.197 | 0.67 | 62,135 / 90,878; 13,449 / 38,469 |
| ws_loaded calm-005 | **1.013** | 0.971 | 0.94 | 2,634 / 22,978; 4,422 / 27,045 |
| panel shocked-00, episode 1778699018 | **0.951** | 1.120 | 0.78 | 24,868 / 42,562; 11,007 / 30,671 |
| panel shocked-00, episode 533770213 | 0.942 | 1.085 | 0.81 | 21,142 / 38,102; 9,731 / 28,794 |
| panel shocked-00, episode 652186053 | 0.938 | 1.066 | 0.82 | 25,621 / 43,549; 10,452 / 29,101 |
| ws_wide shocked-271 | 0.873 | 1.099 | 0.48 | 18,913 / 33,142; 14,388 / 28,044 |
| ws_loaded calm-004 | 0.812 | **1.476** | 0.66 (`own` 0.20) | 8,458 / 14,112; 6,591 / 12,131 |
| ws_wide calm-001 | 0.765 | 1.096 | 0.61 | 17,794 / 27,453; 12,815 / 22,371 |
| ws_wide calm-005 | 0.716 | 1.303 | 0.59 | 24,956 / 37,855; 22,964 / 36,269 |

- Pooled over the nine: **0.935 of R** (`s3` 0.853), **1.096 of `s3`**, 0.836 of the labeller; no death.
- Orders delivered in full (the episode statistics' `orders_full` / `orders_placed`): mean 0.706 against `s3`'s 0.507.
- **No `failed:ttl` bid in the `stocknet` arm** (`failed_ttl_inputs.sql` on this dataset); `own` on calm-004 keeps its
  1,818 (intermediate) and 2,094 (final) accepted-then-failed bids, as `s3` had in EXP-0172 (27,101 and 28,703 over the
  nine). Raw producers are never declined (primal products need no inputs).
- `own` on calm-004 equals EXP-0172's `s3` row (0.551 of R): the neutrality check on the `ccx` holds (on the research
  VM the same play gives 3,979 units against the recorded 3,925: EXP-0155's CPU-family difference, both code paths
  equal there).

## Run

- Pre-registration `rb_prereg_accept42_v1` **b1ee3b09** (frozen at 77941da2; ruling 76: `s3`, round B's `s4` having
  failed its gate); run commit 9808bad6; ccx23 179668151 (AMD EPYC-Milan), launched in the foreground (the launch
  script's own alive check was missing; run by hand after the launch: guard and watchdog alive, state file stop 1.4;
  the script fixed at 32791788).
- Size: 10 plays at `s3`'s measured EXP-0172 seconds x the rule's measured overhead 1.077: estimate 0.665, guard 0.998,
  stop 680 s. Run 356 s, rc 0, recompute **MATCH**; worker life **0.640** → stage 5. Its freeze's ledger worker 0.936 →
  the reserve.
- Validity: every planned row; digests equal to the present teacher's; `own` equal to EXP-0172's; every row's episode in
  the dataset; `accept_rule_by_tier.sql` equal to the rows' declines cell by cell; EXP-0172's dataset verified against
  its manifest; the dataset verifies; the shortest play replayed exact.

## Events

Dataset **`EXP-0174-accept42`** at `/srv/research/event-data/EXP-0174-rb-accept42/run/read/events/dataset` (42 MB,
outside git), with the driver table `accept_rule` (driver schema version 3, `eval/events/driver_schema_v3.sql`); verify
MATCH. Manifest `artifacts/run/events/manifest.json` (sha256 83eddcd3…). Queries: `accept_rule_by_tier.sql`,
`failed_ttl_inputs.sql`.

## Files

- `artifacts/run/read/`: `reading.json` (the reading, per world-episode figures, declines by tier, `failed_ttl` for this
  run and for EXP-0172's `s3`), `rows.jsonl`, the plan and size, exit markers; `artifacts/run/`: stamps, host, logs.

## Conclusions

- **`not_acceptance` by the pre-stated line** (3 of 9 at 0.95 of R): blind acceptance is not the whole gap at 42.
- **It is a real part of it:** declining what the stock cannot cover removes every accepted-then-failed bid and lifts
  `s3` by 9.6% pooled (up to 1.48x on calm-004), with more orders delivered whole.
- **What remains** is on the `ws_wide` calm worlds (0.72-0.77 of R) and calm-004 (0.81).
- **By ruling 75's branch:** nothing more is built; the arm's tables go to the director.
