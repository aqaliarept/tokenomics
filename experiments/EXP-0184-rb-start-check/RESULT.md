# EXP-0184: the start check (rebuild ruling 84): `start_neither`; no start-up remedy lifts at 42

**Play only, no fit, no solve; not an acceptance read.**

**Plain English.** The rebuilt learned stack `s6` loses most of its gap to its teacher, the labeller, at the start of
the episode. On the validation worlds at 42 producers, `s6` delivers 12,199 fewer units than the labeller (pooled over
nine world-episodes). Counted by the cycle the order was placed, 9,710 of the 12,521 units the events count are on
consumer orders placed in cycles 1 to 15. In cycles 1 to 5 `s6` fills 25% of the demand placed against the
labeller's 73%. The events had named two differences:
- `s6`'s final tier buys no input in cycle 1, because the rule it was taught (`follow:1`) averages the orders a
  producer has received, which is zero at the start;
- at 42, the intermediate tier's input bids are outbid at the raw tier during the start.

This run asked which change to the start would close the gap, with no training. It replayed `s6` on the 37 validation
world-episodes (9 at 42, 28 at 12), changing one thing per arm:
- **`start:rule`**: the final tier's purchase level is the exact rule `s6` imitates (3 × the per-cycle input need of
  the orders routed to it), with no seed. This is the base the two seed arms are read against.
- **`start:seed`**: the same rule plus the producer's even share of current demand, fading as 0.7^(n−1) over the
  first cycles. n, the number of cycles played, is read from the producer's own demand history.
- **`start:floor`**: the final tier never plans for less than its even share of current demand.
- **`start:route`**: in cycles 1 to 15 the producers' input and investment orders go through the hand-written keyed
  router (`mww_keyed`); this is a diagnostic, never part of a candidate.
- **`start:seed+route`**: both.

Two terms used below:
- **The gap:** the labeller's units minus `s6`'s, pooled over the nine 42-producer world-episodes: 12,199.
- **Closed:** how much of that gap an arm recovers over its base, as a share. The base is `start:rule` for the seed
  arms and `s6` for the routing arms.

An arm **lifts at 42** when it closes at least half of the gap and is ahead of its base on at least 7 of the 9
world-episodes.

**Results.**
- **No arm lifts at 42**, so the pre-stated label is **`start_neither`**: back to the director with the tables. No
  arm lifts at 12 either.
- **The seed hardly helps.** Over the rule without it, `start:seed` adds 710 units at 42 (closed 0.06) and
  `start:floor` adds 1,338 (0.11). At 12 both are level with the rule.
- **`s6` plays its rule faithfully.** `start:rule` is level with `s6` at both sizes (−19 units of 197,681 at 42), so
  `s6`'s learned final-tier level is not the loss.
- **The start-up router does best at 42 but still falls short:** `start:route` closes 0.28 of the gap. It recovers
  2,730 units on orders placed in cycles 1 to 15, 28% of the start's 9,710-unit shortfall. It cuts the raw tier's
  outbid input bids in the start from 0.62 to 0.23 of a cycle's consumer demand.
- **At 12 the router hurts.** Fill of orders placed in cycles 1 to 5 drops from 0.32 to 0.19, and the start loses
  2,538 units in the calm cell and 5,721 in the shocked cell. The full-order share and the worst-served consumer's
  fill are both worse beyond 3 SE.
- **Seed and routing do not add up.** `start:seed+route` equals `start:route` at 42 (closed 0.001 over it) and is
  short of `s6` at 12 calm.
- No play died. Every arm's fill of orders placed after cycle 30 is within 0.005 of `s6`'s.

What this shows: the start shortfall is not explained by the zero first purchase. Seeding the first purchase closes
6–11% of the gap. Routing the producers' orders whole closes 28% at 42 and harms 12. The labeller fills 0.73 of
the demand placed in cycles 1 to 5 at 42, and none of these arms gets `s6` above 0.29 there.

## Results

Units, pooled over the nine 42-producer world-episodes. `s6` 197,681 (EXP-0179); labeller 209,880 (EXP-0166
`invest:utilg`); the gap is 12,199.

| arm | base | units | over base | closed (≥ 0.5) | ahead of base (≥ 7 / 9) | lifts at 42 |
|---|---|---:|---:|---:|---:|---|
| `start:rule` (reported) | `s6` | 197,662 | −19 | −0.002 | 7 | — |
| `start:seed` | `start:rule` | 198,372 | +710 | 0.058 | 7 | no |
| `start:floor` | `start:rule` | 199,000 | +1,338 | 0.110 | 8 | no |
| `start:route` | `s6` | 201,098 | +3,417 | 0.280 | 8 | no |
| `start:seed+route` | `s6` | 201,115 | +3,434 | 0.281 | 8 | no |

At 12, the paired per-world difference to the base (3 SE floor, `rb_dagger.paired`):

| arm | 12 calm: label, mean diff (SE) | 12 shocked: label, mean diff (SE) | guards worse (against the base) |
|---|---|---|---|
| `start:rule` vs `s6` (reported) | parity, −1.7 (3.7) | parity, −77 (66) | none |
| `start:seed` vs `start:rule` | parity, +4.2 (6.2) | parity, +30 (60) | none |
| `start:floor` vs `start:rule` | parity, +9.5 (8.1) | parity, +39 (44) | none |
| `start:route` vs `s6` | parity, −164 (56) | parity, −490 (188) | full-order share, worst fill (both cells) |
| `start:seed+route` vs `s6` | **short**, −180 (54) | parity, −484 (194) | full-order share, worst fill (both cells) |

**Gain over `s6` by the cycle the order was placed** (`gain_by_block`, units; 42 pooled, 12 per cell):

| arm | 42: 1–15 / 16 on | 12 calm: 1–15 / 16 on | 12 shocked: 1–15 / 16 on |
|---|---|---|---|
| `start:rule` | −54 / +20 | −35 / +29 | −58 / −841 |
| `start:seed` | +556 / +65 | +19 / +29 | −83 / −486 |
| `start:floor` | +463 / +990 | +79 / +73 | −92 / −375 |
| `start:route` | +2,730 / +770 | −2,538 / −93 | −5,721 / −68 |
| `start:seed+route` | +2,749 / +706 | −2,769 / −84 | −5,364 / −371 |
| labeller − `s6` (the gap) | **+9,710 / +2,811** | +2,185 / +15 | +3,303 / +1,364 |

**Fill of consumer orders by the cycle they were placed** (`fill_by_placement.sql`; the labeller's from EXP-0166's
dataset, `artifacts/labeller_blocks.json`):

| | 42: 1–5 / 6–15 / 16–30 / 31 on | 12 (all 28): 1–5 / 6–15 / 16–30 / 31 on |
|---|---|---|
| labeller | 0.73 / 0.98 / 1.00 / 1.00 | 0.61 / 0.98 / 1.00 / 1.00 (calm); 0.53 / 0.96 / 1.00 / 1.00 (shocked) |
| `s6` | 0.25 / 0.76 / 0.98 / 0.99 | 0.32 / 0.92 / 1.00 / 0.99 |
| `start:rule` | 0.25 / 0.76 / 0.98 / 0.99 | 0.32 / 0.92 / 0.99 / 0.99 |
| `start:seed` | 0.27 / 0.78 / 0.98 / 0.99 | 0.32 / 0.92 / 0.99 / 0.99 |
| `start:floor` | 0.27 / 0.77 / 0.98 / 0.99 | 0.32 / 0.92 / 0.99 / 0.99 |
| `start:route` | 0.29 / 0.87 / 0.99 / 0.99 | 0.19 / 0.73 / 0.99 / 0.99 |
| `start:seed+route` | 0.28 / 0.87 / 0.99 / 0.99 | 0.21 / 0.73 / 0.99 / 0.99 |

**Per tier at 42, cycles 1 to 15** (`startup_by_tier.sql`; units over the cycles' consumer demand; reported):

| stack | final: input units / stock at 15 | intermediate: input units / outbid at its suppliers | raw tier: outbid input bids | budget share final / intermediate / raw |
|---|---|---|---|---|
| `s6` (EXP-0179) | 1.01 / 2.03 | 1.04 / 0.02 | 0.62 | 0.39 / 0.09 / 0.52 |
| `start:rule` | 0.98 / 2.00 | 1.04 / 0.02 | 0.62 | 0.39 / 0.09 / 0.52 |
| `start:seed` | 1.08 / 2.13 | 1.07 / 0.01 | 0.62 | 0.39 / 0.10 / 0.51 |
| `start:floor` | 1.18 / 2.32 | 1.08 / 0.01 | 0.63 | 0.38 / 0.10 / 0.52 |
| `start:route` | 1.12 / 1.78 | 1.06 / 0.07 | 0.23 | 0.41 / 0.09 / 0.49 |

The seed raises the final tier's buying in the start (1.01 → 1.08–1.18 of a cycle's demand), but the raw tier's
outbidding stays at 0.62. Only the router lowers it, to 0.23. Per world-episode tables, stock, full-order and
working-capacity ratios are in `artifacts/reading.json`.

## Validity

- 187 of 187 plays (5 arms × 37 + 2 `own` replays), no failure.
- Every row's demand and shock digests equal `s6`'s EXP-0179 row and the labeller's EXP-0166 row.
- Both `own` replays equal `s6`'s EXP-0179 rows on every field but timing (the whole gate row, the capacity record,
  the probe and the head's counts).
- Every seed, floor and rule play changed final-tier levels and no other tier's; every route play routed producer
  orders by `mww_keyed` in cycles 1 to 15 and none after.
- Every n seen by the seed equals min(cycle, 14).
- The dataset (187 episodes, 269 MB of Parquet) verifies against its manifest and holds exactly the rows' episodes,
  and EXP-0179's dataset verified against its committed manifest on the worker.
- **Recompute MATCH**, on the worker and on the research VM. It rebuilds the reading, re-verifies the dataset and
  re-runs both queries against `queries.json`.
- One episode replayed exactly on the worker (`start:seed+route`, `rb-v-ws_loaded-12-calm-110`) and one on the VM
  (`start:floor`, `dev-ws_loaded-12-shocked-00`, 4.9 s).

**Cautions.**
- Each 42 world-episode is one episode; the 42 reading rests on 9.
- `fill_by_placement.sql` counts an order's units at its resolution (`order_resolved.completed_qty`). Parts delivered
  on orders still open at the horizon are not counted, so its totals run slightly under the rows' delivered units:
  `s6`'s nine 42 plays total 197,346 by the query against 197,681 in the rows (0.17%). The labeller's agree to within
  13 units. That is why the by-placement gap is 12,521 against the rows' 12,199. The deciding lines use the rows' units
  and the late fill compares the same query on both sides.
- The arms change one thing each and fit nothing: a remedy learned with training could behave differently.
- The router arms are diagnostics. A hand-written router never enters a candidate.

## Run

- Pre-registration `tokenomics/tokenomics/train/registry/rb_prereg_start_check_v1.json` (sha256 `edb29e77…`, pinned
  in `eval/rb_start_check.py`), frozen at 18345f4a. Run commit **ab0cc962**.
- ccx23 181689275, launched in the foreground; the alive check passed (guard, watchdog).
  - `worker_check` took 43 s and the play 35.2 min (the size: 32.4 min with its 1.1 margin).
  - Worker life **2.613 vCPU-h** (estimate 2.596, stop 3.89), on RB-2. The watchdog pulled and deleted the server at
    11:05:50Z.

## Events

- Dataset `EXP-0184-rb-start-check` at `/srv/research/event-data/EXP-0184-rb-start-check/run/read/events/dataset`
  (outside git). Manifest: `artifacts/manifest.json`.
- Query results: `artifacts/queries.json`. The queries are `eval/events/analyses/fill_by_placement.sql` and
  `startup_by_tier.sql`, ported from the director's scratch `/srv/research/scratch/pv183/percycle.py` and `startup.py`
  (read there by `blocks.py`, `v_blocks.py`, `su_read.py`, `su_bids.py`); see DIAGNOSTICS 71.
- The labeller's block fills on the same world-episodes: `artifacts/labeller_blocks.json`, from `fill_by_placement.sql`
  over EXP-0166's two datasets.
- The intermediates (`segments_json/`, `event_work/`) were empty after the per-row segment closing; they were removed
  after verify MATCH, recompute MATCH and the exact replays. The Parquet and the manifest are untouched.

## Conclusions

- **`start_neither`.** Neither a seeded first purchase nor a start-up router lifts `s6` at 42. Back to the director
  with the tables (rebuild ruling 84).
- **The zero first purchase is not the start's limit.** Seeding it closes 6–11% of the gap over the rule, and `s6`
  plays the rule faithfully.
- **The raw tier's start auction is part of it at 42 only.** Sending the producers' orders whole through a
  hand-written router in the start removes most of the raw-tier outbidding and recovers 28% of the start shortfall at
  42, but costs units and guards at 12.
- **The labeller's start stays far ahead:** 0.73 of the demand placed in cycles 1 to 5 at 42 against 0.25 to 0.29 for
  every arm.
