# EXP-0183: a play-only routing check on `s6` (add-gate-v4 rulings 5 and 6, task 3.6): `not_routing`; changing only the routing loses units in every cell

**Play only, no fit; not an acceptance read.**

**Plain English.** The rebuilt learned stack `s6` falls short of the gate's margins at 42 producers. Its own teacher,
the labeller, clears them on the same worlds (EXP-0182), so the gap is in what `s6` learned.

At 42 producers the recorded events pointed at `s6`'s orderer. It splits nearly every order across many suppliers in
proportion to its scores, so many buyers hand large shares to the same high-score suppliers at once. Their input orders
are then outbid at the raw tier: 23% of the capacity asked there is displaced at 42 calm. The labeller sends most orders
whole to one supplier and is almost never outbid.

The question was: **does changing only the routing, with `s6`'s producer heads untouched, close the gap?** We replayed
`s6` on EXP-0182's world-episodes with its ordering policy swapped for one of four arms:
- **`o:sampled`**: `s6`'s scores, each order sent whole to one supplier drawn from them.
- **`o:argmax_whole`** (reported only): each order sent whole to the top-scored supplier.
- **`o:mwwk:inputs`**: the hand-written keyed router (`mww_keyed`) for the producers' input and investment orders;
  `s6`'s orderer kept for consumer orders.
- **`o:mwwk`**: the keyed router for every order.

Each play is measured as a **ratio**: units delivered over EXP-0181's baseline on the same world-episode. That baseline
is the best hand-written member there. **Gap closed** is how far an arm moves from `s6` toward the labeller: 1 means it
reaches the labeller, 0 means no change, and a negative value means it moves away.

- **No arm helps anywhere.** At 42 calm every arm reads below `s6`'s 1.021: `o:mwwk:inputs` 0.969, `o:sampled` 0.799,
  `o:mwwk` 0.803, `o:argmax_whole` 0.363. At 42 shocked every arm reads below `s6`'s 1.048: 0.956, 0.782, 0.775 and
  0.320. The 12 shocked cell falls the same way, to between 0.34 and 0.80.
- **Every gap-closed value is negative,** from −0.72 to −21. No death occurred in any play.
- By the pre-stated reading the label is **`not_routing`**. `o:sampled` does not reach the margin in either 42 cell, and
  no keyed arm closes half the gap in both.
- **Ruling 4's branch applies:** a round D at 42 driven by `s6` on the producer's heads. The director orders it.

**What the events add (reported, not deciding).** The swap did remove the symptom the events had named. Under
`o:mwwk:inputs` the displaced share at the raw tier drops from 0.233 to 0.001 at 42 calm. Yet units fall. The load moves
instead to the intermediate tier: the share of producer-cycles asked for more than their working capacity rises from 0.04
to 0.14 at 42 calm, and from 0.06 to 0.21 at 42 shocked.

So raw-tier displacement is not, on its own, why `s6` falls short. `s6`'s producer heads appear tuned to its own split
routing: they buy inputs expecting orders spread thin across suppliers. This is an observation from one run, not a
diagnosed cause.

Two more points from the same tables:
- Whole routing as such is not the problem: the labeller splits only 24% of consumer orders at 42 and wins.
- Sending every order to the top score is ruinous. Under `o:argmax_whole` 67–80% of the final- and raw-tier
  producer-cycles at 42 receive no bid at all.

## Results

Ratio to EXP-0181's baseline A on the same world-episodes. A world's ratio is its mean units over its played episodes;
a cell's is the equal-weight mean over its worlds. Margins: 1.05 calm, 1.10 shocked.

| cell | `s6` | labeller | `o:sampled` | `o:argmax_whole` (reported) | `o:mwwk:inputs` | `o:mwwk` |
|---|---:|---:|---:|---:|---:|---:|
| 12 shocked (4 worlds, 12 world-episodes; reported) | 1.094 | 1.130 | 0.733 | 0.338 | 0.795 | 0.724 |
| 42 calm (8 worlds, one episode each) | 1.021 | 1.093 | 0.799 | 0.363 | 0.969 | 0.803 |
| 42 shocked (3 worlds, one episode each) | 1.048 | 1.135 | 0.782 | 0.320 | 0.956 | 0.775 |

Gap closed, (arm − `s6`) / (labeller − `s6`). The 42 gaps are 0.072 calm and 0.088 shocked.

| cell | `o:sampled` | `o:argmax_whole` | `o:mwwk:inputs` | `o:mwwk` |
|---|---:|---:|---:|---:|
| 42 calm | −3.08 | −9.11 | −0.72 | −3.03 |
| 42 shocked | −3.03 | −8.32 | −1.04 | −3.11 |

Worlds below 1 (losing worlds):
- `o:sampled`, `o:mwwk` and `o:argmax_whole`: every world in both 42 cells.
- `o:mwwk:inputs`: 5 of 8 at 42 calm, and 1 of 3 at 42 shocked (`ws_loaded-42-shocked-r0`, 0.763).
- At 12 shocked, every arm on every world.

`o:mwwk:inputs` is above 1 on three 42 calm worlds and two 42 shocked worlds; its best is 1.156, on
`ws_wide-42-calm-r0`. No death occurred in any of the 92 plays.

**Split measures** (`order_split.sql`): the share of routings sent to more than one supplier, and the mean number of
suppliers per routing. Pooled over the same world-episodes, weighted by routings. `s6` and the labeller are measured from
the EXP-0181 and EXP-0182 datasets, through the same query.

| 42 calm | consumer orders: split / suppliers | input orders: split / suppliers |
|---|---|---|
| `s6` | 0.83 / 4.3 | 0.54 / 2.5 |
| labeller | 0.24 / 1.3 | 0.29 / 1.4 |
| `o:mwwk:inputs` | 0.80 / 4.0 | 0 / 1 |
| `o:sampled`, `o:mwwk`, `o:argmax_whole` | 0 / 1 | 0 / 1 |

**Load by tier** (`supplier_spread.sql`, cycles from 10 on, 42 calm):
- **idle**: the share of producer-cycles with no bid;
- **over**: the share asked for more than their working capacity;
- **displaced**: the share of capacity asked that was displaced.

| stack | raw: idle / over / displaced | intermediate: idle / over / displaced | final: idle / over |
|---|---|---|---|
| `s6` | 0.30 / 0.03 / 0.23 | 0.03 / 0.04 / 0.00 | 0.20 / 0.03 |
| labeller | 0.12 / 0.01 / 0.00 | 0.08 / 0.02 / 0.01 | 0.14 / 0.01 |
| `o:mwwk:inputs` | 0.00 / 0.00 / 0.00 | 0.02 / 0.14 / 0.02 | 0.12 / 0.02 |
| `o:sampled` | 0.01 / 0.01 / 0.10 | 0.02 / 0.13 / 0.01 | 0.02 / 0.06 |
| `o:argmax_whole` | 0.67 / 0.02 / 0.16 | 0.44 / 0.10 / 0.03 | 0.75 / 0.15 |

The 42 shocked and 12 shocked cells read the same way; see `artifacts/comparison.json`.

## Validity

- 92 of 92 plays; `failures.jsonl` absent, so there were no failures. Every play's configuration hashed to the gate
  job's for its entry, and every row's demand and shock digests equal EXP-0181's candidate row.
- The dataset (92 episodes, 143 MB of Parquet) verifies against its manifest and holds exactly the rows' episodes.
- **Recompute MATCH**, both on the worker and on the research VM. Recompute rebuilds the reading, verifies the dataset
  and re-runs both queries against `queries.json`.
- One episode replayed exactly from its Parquet tables: `o:argmax_whole` on `dev-ws_loaded-12-shocked-00`, 2.2 s.

**Cautions.**
- At 42 each cell rests on one episode per world: 8 and 3 world-episodes.
- The arms change only the ordering policy. `s6`'s producer heads were trained beside its own split routing and are not
  refitted here. This check therefore answers "does a routing swap alone close the gap?". It does not answer "would a
  stack trained with whole routing do better?".

## Run

- Pre-registration: `openspec/changes/add-gate-v4/notes/3.6.md`, frozen at 9f0e83af (sha256 `60cd975c…`). Run commit
  `9f0e83af`.
- ccx23 180540420, launched in the foreground; the alive check passed (guard, watchdog).
  - `worker_check` took 35 s and play took 19.9 min. The longest job ran 171 s; job time totals 1.31 vCPU-h.
  - Worker life **1.580 vCPU-h** (estimate 2.33, stop 3.5), booked to G2 step 3. The watchdog pulled the results and
    deleted the server at 08:05:48Z.

## Events

- Dataset `EXP-0183-gate-v4-routing`, outside git, at
  `/srv/research/event-data/EXP-0183-gate-v4-routing/run/routing/events/dataset`. Manifest: `artifacts/manifest.json`.
- Query results: `artifacts/queries.json`.
- The comparison with EXP-0181 and EXP-0182 over the same world-episodes is in `artifacts/comparison.json`, built by
  `artifacts/compare_queries.py`, which runs the two committed queries.
- The three checks before deleting intermediates held: verify MATCH, recompute MATCH and one exact replay.
  `segments_json/`, `work/` and `staging/` were deleted (365 MB). The Parquet and the manifest are untouched, and verify
  still MATCHes after the deletion.

## Conclusions

- **`not_routing`.** Swapping `s6`'s routing, whether whole-order sampling, the keyed router on inputs or the keyed
  router everywhere, loses units in every cell. No arm closes any part of the gap.
- **The upstream outbidding the events named is removed by `o:mwwk:inputs` without gain.** Units still fall, and the
  load piles up at the intermediate tier instead. `s6`'s producer heads appear matched to its split routing; this is an
  observation, not a diagnosis.
- **Next (pre-stated by ruling 4):** a round D at 42 driven by `s6` on the producer's heads, ordered by the director
  (task 3.7).
