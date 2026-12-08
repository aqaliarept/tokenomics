# EXP-0170: the transfer read at 42 (rebuild ruling 70): valid; pre-stated label `transfers` by the letter, but the candidate stack `s2` does not hold at 42 in substance (0.11–0.69 of R on 8 of 9 world-episodes; it never expands its inventory limit there)

**Plain English.** EXP-0169's candidate stack `s2` is the third DAgger student: its producer and orderer are learnt, its
expansion bit is decoded by the accumulator (`acc:exp`), and it was trained on 12-producer worlds only. At 12 it beats R,
the best hand-written member per world-episode. This read asked whether it carries over to 42 producers.

`s2` and the base stack played EXP-0166's nine 42-producer world-episodes (V calm 4 worlds, V shocked 2, the shocked
panel world's 3 episodes) under the world rules of new world sets, with `accept_slots` 1,024 / 128 / 96. They were
compared with EXP-0166's recorded rows of R, the present teacher and the labeller (`invest:utilg`).

The pre-stated rule (`rb_prereg_transfer42_v1` f5feb8ce) said **`transfers`** when no `s2` play dies and `s2` is not
behind R by the 3 SE floor in the V calm cell. A base-stack death would be named and sent to the director (ruling 70 as
settled before the freeze).

**`s2` is not yet a candidate at 42 producers.** The pre-registered label and the substance are given below with
equal weight.

**The deciding rule could not fail (rebuild ruling 71).** The rule was the director's. Four worlds, one of them four
times the size of the others, give no 3 SE floor that a loss of 29% can reach. From here on a transfer read's deciding
clause carries a per-world-episode line (a share of R on a stated number of world-episodes), not only a paired floor.

**The base stack at 42 under the new rules** is 0.80 to 1.03 of R (0.94 to 1.03 on eight of the nine world-episodes).
The labeller is 1.05 to 1.29 of R.

**The pre-stated label is `transfers`, by the letter.**
- No play died.
- In V calm, `s2` is −5,972 units against R per world-episode, with SE 3,686 over 4 worlds: −1.6 SE, so not behind by
  the 3 SE floor.

**In substance it does not hold.** `s2` reaches R only on the one world-episode where it expands its inventory limit:

| world-episode | `s2` | base stack | R | labeller | `s2` / R | `s2` full-order share | `s2` expansions |
|---|---|---|---|---|---|---|---|
| V calm ws_loaded-004 | 4,892 | 7,363 | 7,129 | 7,626 | 0.686 | 0.37 | 0 |
| **V calm ws_loaded-005** | **45,974** | 42,654 | 44,011 | 46,330 | **1.045** | **0.98** | **360** |
| V calm ws_wide-001 | 3,715 | 11,958 | 12,518 | 13,514 | 0.297 | 0.13 | 0 |
| V calm ws_wide-005 | 3,769 | 18,838 | 18,579 | 19,763 | 0.203 | 0.11 | 0 |
| V shocked ws_wide-259 | 2,837 | 21,113 | 26,356 | 34,042 | 0.108 | 0.00 | 0 |
| V shocked ws_wide-271 | 3,327 | 16,709 | 16,194 | 19,937 | 0.205 | 0.01 | 0 |
| panel shocked-00, 3 episodes | 7,230–7,410 | 19,981–20,494 | 20,740–21,222 | 22,584–23,339 | 0.35 | 0.15–0.17 | 0–1 |

**Pooled units, `s2` against R / the labeller / the base stack:**

| cell | ratios | against R |
|---|---|---|
| V calm | 0.71 / 0.67 / 0.72 | `parity` (−1.6 SE) |
| V shocked | 0.15 / 0.11 / 0.16 | `short` (−18,193, SE 5,326; reported) |
| panel | 0.35 / 0.32 / 0.36 | (reported) |

**Guards, `s2` / R / labeller / base stack:**

| guard | V calm | V shocked |
|---|---|---|
| orders delivered in full | 0.40 / 0.92 / 0.99 / 0.91 | 0.003 / 0.75 / 0.95 / 0.65 |
| the worst-served consumer's fill | 0.41 / 0.90 / 0.98 / 0.81 | 0.06 / 0.65 / 0.93 / 0.53 |

Working capacity at the end is higher than R's: capacity that goes unused is not run down. Bids past the accept slots
are 0 for both stacks. The paired guards against R in V calm are not flagged `worse` only because the SE over 4 worlds
is wide: full-order share −0.52 (SE 0.20, −2.6 SE), worst fill −0.49 (SE 0.21, −2.4 SE).

**Why, from the events** (`eval/events/analyses/level_from_asks.sql` and the record's limits over this run's dataset):
- **The limit never moves.** On 8 of 9 world-episodes `s2`'s inventory limit at cycle 100 is still its starting 29–31
  a producer, with 0–1 expansions. On calm-005, the one it holds, the limit is 282 after 360 expansions. The base stack
  ends at 1,163–1,956 a producer, with 1,563–2,800 expansions an episode.
- **Its asks are cut.** From cycle 11 its asks fill the inventory headroom on 76% of intermediate- and final-tier
  producer-cycles, against the base stack's 12%.
- **Its inputs are out of the training range at 42.** The share of `s2`'s decisions with a column past the normaliser's
  clip, at 42 against its V-12 plays:

| network column | at 42 | at 12 |
|---|---|---|
| producer `input[28]` | 0.95 | 0.00 |
| producer `product[19]` | 0.95 | 0.00 |
| producer `input[33]` (`lost_price`) | 0.50 | 0.16 |
| producer `input[35]` | 0.39 | 0.15 |
| producer `input[40]` | 0.33 | 0.02 |
| producer `input[18]` | 0.16 | 0.00 |
| orderer `global[8]` | 0.90 | 0.00 |

This is the mechanism EXP-0169 had at 12 before its rounds: an expansion head that does not fire on states unlike
those it was labelled on.

**Not yet diagnosed:** whether the failure at 42 is the expansion head alone (on out-of-range inputs) or the level and
orderer heads too. Calm-005 (1.045 with 360 expansions) points at the expansion. A bit-swap replay at 42 (the
labeller's bit, or "cut last cycle", as EXP-0169's level probe did at 12) would separate the two. The next move is the
director's.

## Run

- Pre-registration `rb_prereg_transfer42_v1` **f5feb8ce** (frozen at df1bd2cd); run commit 4a4322d4; ccx23 179619029
  (x86).
- Size (DIAGNOSTICS 61; each play priced from EXP-0164's base-stack seconds on the same world-episode, × 1.458 for
  `s2`): estimate 1.21, guard 1.81 inside the allowance of 2.5, stop 1,414 s.
- Run 20:20–20:29Z, rc 0; recompute **MATCH**; worker life **0.830** vCPU-h → stage 3 (billed 47.869, room 3.68).
- Validity: 18 rows, digests equal to EXP-0166's present-teacher rows, dataset verify MATCH, the shortest base play
  replayed exact.

## Events

Every play was recorded: dataset **`EXP-0170-transfer42`** (18 episodes, `s2`'s with `decision_intent`), 67 MB, at
`/srv/research/event-data/EXP-0170-rb-transfer42/run/read/events/dataset`, outside git; verify MATCH. Manifest:
`artifacts/run/events/manifest.json` (sha256 fe945c91…).

## Files

- `artifacts/run/read/`: `reading.json`, `rows.jsonl`, `sizes.json`, the plan, exit markers.
- `artifacts/run/`: `job.exit`, `stamps`, `host.json`, logs.

## Conclusions

- **The pre-stated label is `transfers`, but the floor test over 4 calm worlds cannot discriminate here** (−5,972 at
  SE 3,686). The candidate stack trained at 12 does not hold at 42: 0.11–0.69 of R on 8 of 9 world-episodes, with
  full-order shares of 0.00–0.37.
- **The mechanism is the one EXP-0169 fixed at 12 with a round on the student's own states.** At 42 the expansion head
  never fires, the limit stays at its starting value, and the asks are cut to the headroom. Several inputs sit past the
  normaliser's clip on most decisions.
- **`s2` is not yet a candidate at 42 producers;** at 12 it stands (EXP-0169).
- **Next:** the director's (rebuild ruling 70's gate path waits on this). No probe is started until then.
