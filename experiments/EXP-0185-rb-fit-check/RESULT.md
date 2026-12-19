# EXP-0185: the fit check (rebuild ruling 85): `fit_neither`; fitting the orders to the suppliers' stock costs units at 42

**Play only, no fit, no solve; not an acceptance read.**

**Plain English.** EXP-0184 showed that `s6`, the rebuilt learned stack, loses most of its gap to its teacher (the
labeller) in the first 15 cycles, and that a better first purchase does not fix it. The director's events pointed at
where the orders go. At 42 producers the intermediate tier's stock and the final tier's input orders do not meet: much
of what is ordered goes to suppliers that cannot make it from their stock. The hypothesis was that, while stock is
thin, each sub-order should go to a supplier that can make it, in a size it can make.

This run replayed `s6` on the 37 validation world-episodes (9 at 42, 28 at 12), changing one thing per arm:
- **`fit_split`**, a new diagnostic router, splits every order by what each supplier can make right now. When the
  suppliers together cannot make the whole order, each gets what it can make and the rest goes to one supplier.
- **`start:fit`** uses it for every order in cycles 1 to 15; **`fit:inputs`** for the producers' own orders all
  episode; **`fit`** for every order all episode.
- **`msplit`** uses the plain `makeable_split` (no cap on sub-order size) all episode. It is reported only.
- **`mid:follow`** sets the intermediate tier's purchase level by the seeded rule of EXP-0184 (the orders it receives
  plus a fading share of demand), so its stock follows the orders instead.

An arm **lifts at 42** when it recovers at least half of `s6`'s 12,199-unit gap to the labeller and is ahead of `s6`
on 7 of the 9 world-episodes. It **holds at 12** when it is not worse than `s6` beyond the noise there. It
**qualifies** when it does both.

**Results.**
- **No arm lifts at 42, so the label is `fit_neither`**: back to the director with the tables.
- **Every fitting router loses units at 42.**

  | arm | share of the gap | ahead of `s6` |
  |---|---:|---:|
  | `start:fit` | −0.35 | 1 of 9 |
  | `fit:inputs` | −0.43 | 1 of 9 |
  | `fit` | −0.47 | 1 of 9 |
  | `msplit` | −0.48 | 0 of 9 |

  The loss sits in orders placed in cycles 6 to 15: their fill drops from `s6`'s 0.76 to 0.64–0.65.
- **`mid:follow` is level with `s6` at 42** (−0.08 of the gap, ahead on 3 of 9). It harms 12 shocked: −957 units, and
  the fill of late orders drops from 0.987 to 0.918.
- **At 12,** `start:fit`, `fit:inputs` and `msplit` hold; `fit` fails on the late fill at 12 shocked. No play died.

**What the events show, at 42 in `ws_wide`, intermediate tier, cycles 6 to 15** (reported). Measures are over the
cycles' consumer demand; the met share is the fraction of what could meet that does meet:

| stack | met share | stock makeable | accepted |
|---|---:|---:|---:|
| labeller | 0.95 | 1.53 | 1.26 |
| `s6` | 0.53 | 2.02 | 0.63 |
| `fit` | 0.74 | 0.92 | 0.41 |

- Fitting the orders to the stock does raise the met share, from 0.53 to 0.74.
- But the tier then holds less than half the stock: 0.92 against 2.02. It accepts less as a result: 0.41 against 0.63.
  The likely mechanism: its producers buy by the orders they receive, so suppliers that receive nothing stop buying.
- The labeller holds less stock than `s6` (1.53) yet nearly all of it meets the orders.

So routing to where the stock already sits starves the tier that has to build it. This is an observation from the
events, not a shown cause.

## Results

Units, pooled over the nine 42-producer world-episodes. `s6` 197,681 (EXP-0179); labeller 209,880 (EXP-0166
`invest:utilg`); the gap is 12,199.

| arm | units | over `s6` | closed (≥ 0.5) | ahead (≥ 7 / 9) | lifts at 42 | holds at 12 | qualifies |
|---|---:|---:|---:|---:|---|---|---|
| `start:fit` | 193,457 | −4,224 | −0.346 | 1 | no | yes | no |
| `fit:inputs` | 192,473 | −5,208 | −0.427 | 1 | no | yes | no |
| `fit` | 191,949 | −5,732 | −0.470 | 1 | no | no (late fill, 12 shocked) | no |
| `msplit` (reported) | 191,784 | −5,897 | −0.483 | 0 | no | yes | — |
| `mid:follow` | 196,672 | −1,009 | −0.083 | 3 | no | no (late fill, 12 shocked) | no |

At 12, the paired per-world difference to `s6` (3 SE floor), and the late fill against `s6`'s (line 0.005):

| arm | 12 calm: label, diff (SE) | 12 shocked: label, diff (SE) | late fill 12 shocked (`s6` 0.987) | guards worse |
|---|---|---|---:|---|
| `start:fit` | parity, +1.8 (4.6) | parity, +22 (12) | 0.989 | none |
| `fit:inputs` | parity, +5.9 (3.0) | parity, +1.1 (2.8) | 0.987 | none |
| `fit` | parity, +4.6 (5.1) | parity, −100 (120) | **0.979** | none |
| `msplit` | parity, −1.8 (5.2) | parity, −54 (62) | 0.984 | none |
| `mid:follow` | parity, −0.4 (3.3) | parity, −957 (634) | **0.918** | none |

**Gain over `s6` by the cycle the order was placed** (units; 42 pooled):

| arm | 1–15 | 16 on |
|---|---:|---:|
| `start:fit` | −2,536 | −1,667 |
| `fit:inputs` | −2,537 | −2,652 |
| `fit` | −2,575 | −3,098 |
| `msplit` | −2,653 | −3,279 |
| `mid:follow` | +168 | −1,051 |
| labeller − `s6` (the gap, EXP-0184) | +9,710 | +2,811 |

**Fill by the cycle the order was placed, at 42** (cycles 1–5 / 6–15 / 16–30 / 31 on): labeller 0.73 / 0.98 / 1.00 /
1.00; `s6` 0.25 / 0.76 / 0.98 / 0.99; `start:fit` 0.24 / 0.65 / 0.93 / 0.98; `fit:inputs` 0.24 / 0.64 / 0.91 / 0.98;
`fit` 0.24 / 0.65 / 0.91 / 0.98; `msplit` 0.23 / 0.65 / 0.91 / 0.98; `mid:follow` 0.26 / 0.76 / 0.97 / 0.98.

**Where stock and orders meet, at 42** (`stock_order_match.sql`; per tier and block of cycles 2–5 | 6–15 | 16–30;
met share / makeable / routed / accepted, the last three over the block's consumer demand; the labeller's from
EXP-0166's datasets, `artifacts/labeller_tables.json`):

| `ws_wide`, intermediate tier | 2–5 | 6–15 | 16–30 |
|---|---|---|---|
| labeller | 0.97 / 0.92 / 1.49 / 0.86 | 0.95 / 1.53 / 1.95 / 1.26 | 0.99 / 1.23 / 1.64 / 1.09 |
| `s6` | 0.42 / 0.59 / 1.38 / 0.18 | 0.53 / 2.02 / 2.28 / 0.63 | 0.60 / 3.14 / 2.30 / 1.03 |
| `start:fit` | 0.51 / 0.48 / 1.13 / 0.15 | 0.74 / 0.92 / 1.82 / 0.41 | 0.58 / 2.58 / 2.57 / 0.94 |
| `fit:inputs` | 0.48 / 0.48 / 1.31 / 0.16 | 0.63 / 0.92 / 2.13 / 0.41 | 0.68 / 1.96 / 2.66 / 0.85 |
| `fit` | 0.51 / 0.48 / 1.13 / 0.15 | 0.74 / 0.92 / 1.82 / 0.41 | 0.83 / 1.81 / 1.99 / 0.87 |
| `msplit` | 0.49 / 0.49 / 1.09 / 0.14 | 0.75 / 0.98 / 1.82 / 0.40 | 0.85 / 1.92 / 1.77 / 0.86 |
| `mid:follow` | 0.42 / 0.66 / 1.39 / 0.21 | 0.56 / 2.07 / 1.94 / 0.65 | 0.73 / 2.80 / 2.34 / 1.02 |

| `ws_loaded`, intermediate tier | 2–5 | 6–15 | 16–30 |
|---|---|---|---|
| labeller | 0.96 / 1.13 / 1.88 / 1.03 | 0.97 / 1.64 / 2.02 / 1.47 | 1.00 / 1.02 / 1.54 / 1.01 |
| `s6` | 0.66 / 1.04 / 1.52 / 0.58 | 0.77 / 2.00 / 2.03 / 1.11 | 0.91 / 2.80 / 1.10 / 0.97 |
| `fit` | 0.79 / 0.92 / 1.43 / 0.61 | 0.89 / 1.46 / 1.80 / 0.99 | 0.98 / 2.62 / 1.06 / 0.99 |
| `mid:follow` | 0.67 / 1.15 / 1.46 / 0.61 | 0.80 / 1.94 / 2.00 / 1.07 | 0.91 / 2.47 / 1.32 / 0.97 |

The final tier, the holders and receivers a product, the routed units declined as larger than the stock, and every
arm and family are in `artifacts/reading.json` (`match`).

## Validity

- 187 of 187 plays, no failure.
- Every row's demand and shock digests equal `s6`'s EXP-0179 row and the labeller's EXP-0166 row.
- Both `own` replays equal `s6`'s EXP-0179 rows on the whole row.
- **The routers fired where they should:**
  - `start:fit` never routed after cycle 15;
  - `fit:inputs` never routed a consumer's order;
  - the `mid:follow` hook changed intermediate-tier levels only, and every n it saw equals min(cycle, 14).
- The dataset (187 episodes) verifies against its manifest and holds exactly the rows' episodes. EXP-0179's dataset
  verified against its committed manifest on the worker.
- **Recompute MATCH**, on the worker and on the research VM. It rebuilds the reading, re-verifies the dataset and
  re-runs the three queries against `queries.json`.
- **Two exact replays:** on the worker (`msplit`, `rb-v-ws_loaded-12-calm-110`), and on the VM (`mid:follow`,
  `dev-ws_loaded-12-shocked-00`, 5.4 s).

**Cautions.**
- Each 42 world-episode is one episode; the 42 reading rests on 9.
- The arms swap a hand-written router or a rule into `s6` and fit nothing. `s6`'s level heads were trained beside its
  own orderer; the fall in the intermediate tier's stock under the fitting routers may come from that pairing.
- `fill_by_placement.sql` undercounts orders still open at the horizon (EXP-0184's caution). The deciding lines use
  the rows.

## Run

- Pre-registration `tokenomics/tokenomics/train/registry/rb_prereg_fit_check_v1.json` (sha256 `b3a5426a…`, pinned in
  `eval/rb_fit_check.py`), frozen at ab83d918. Run commit **a0be7d64**.
- ccx23 181699579, launched in the foreground; the alive check passed (guard, watchdog).
  - `worker_check` took 44 s and the play 29.1 min.
  - Worker life **2.195 vCPU-h** (estimate 2.823, stop 4.23), on RB-2. The watchdog pulled and deleted the server at
    12:11:29Z.

## Events

- Dataset `EXP-0185-rb-fit-check` at `/srv/research/event-data/EXP-0185-rb-fit-check/run/read/events/dataset` (outside
  git). Manifest: `artifacts/manifest.json`. Query results: `artifacts/queries.json`.
- **The queries:**
  - `eval/events/analyses/stock_order_match.sql`, ported from the director's `/srv/research/scratch/pv183/match_v.py`
    (read by `match_v_read.py`). It equals the scratch's results on EXP-0184's dataset cell by cell: 2,760 cells at
    42, 8,460 at 12.
  - `fill_by_placement.sql` and `startup_by_tier.sql` (DIAGNOSTICS 71).
- The labeller's match and block tables come from the same queries over EXP-0166's two datasets:
  `artifacts/labeller_tables.json`.
- The intermediates (`segments_json/`, `event_work/`) were empty, because segments were closed per row. They were
  removed after verify MATCH, recompute MATCH and the exact replays. The Parquet and the manifest are untouched.

## Conclusions

- **`fit_neither`.** Neither a stock-fitting router (in the start or for the whole episode) nor an intermediate level
  that follows the orders lifts `s6` at 42. Back to the director with the tables (rebuild ruling 85).
- **Fitting the orders to the stock costs units at 42.** It raises the met share but halves the intermediate tier's
  stock and lowers what it accepts. Suppliers that receive no orders stop buying.
- **The labeller's start is a placement of stock, not a quantity of it.** At 42 it holds less intermediate stock than
  `s6`, and 95–97% of it meets the orders in cycles 6 to 15.
