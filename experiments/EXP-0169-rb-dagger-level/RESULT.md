# EXP-0169: DAgger with the level labeller (rebuild rulings 65-66): valid stop at phase 1's gate (`gate_fails`); both student forms track the level offline and starve the intermediate tier in closed loop on two V worlds

**Plain English.** EXP-0168 showed that the stage-B teacher keeps its whole lead over R (the best hand-written stack per
world-episode) when it buys inputs by a rule a producer can compute: up to its plan's consumption over the next three
cycles (the **level** L), less what it holds and has on the way. This run tested whether a learned student can imitate
that rule. The teacher with level buying (the **labeller**) labels each state with L. The student's quantity head
predicts L, and its decode asks for L minus the position. Two head forms were built (ruling 66):
- **A** starts exactly as the base stack: the old head's output plus the position, plus a learned correction.
- **B** is a fresh level head.

The run had three phases, each a gate:
- **Phase 0:** reads on V at 12 producers.
- **Phase 1:** round 0 and a closed-loop gate on four worlds. Each form must reach 0.97 of the base stack's units on every world.
- **Phase 2:** the remaining DAgger rounds.

It stopped as designed at phase 1. **Both forms learn the level offline** (loss 0.58 to 0.69 of a constant's, slope
about 1). **In closed loop both fail on two of V's loaded worlds** (calm-007 at 0.33 / 0.40, calm-020 at 0.62 / 0.66 of
the base stack). There they hold a quarter to a third of the stock and buy about a third of the raw inputs the labeller
buys, in small orders that shrink over the episode.

## Phase 0: passed (V at 12, 28 world-episodes, `spend_receipts` + `fund_use = asked`)

| read | cell | difference, units per world-episode | SE | label |
|---|---|---|---|---|
| labeller vs `invest:utilg` (EXP-0166) | calm (16) | −9.8 | 11.1 | `parity` |
| | shocked (4) | −43.6 | 43.7 | `parity` |
| labeller vs R | calm | +654.8 | 132.4 | `better` |
| | shocked | +1,632.2 | 365.7 | `better` |
| base stack under the new rules vs its own rows | calm | −10.9 | 55.9 | `parity` |
| | shocked | −164.4 | 145.3 | `parity` |

No guard worse, no death. The labeller is the stage-B teacher's equal on V, and the base stack keeps its units under the
new fund rule.

## Phase 1: round 0, then the gate

**Start check:** form A equals the base stack before any fit. The largest ask difference is 1e-5 units, gates 0, orderer
1.2e-5. Form B keeps its gates and orderer.

**Offline (held-out loaded T worlds, 192 series a cell):** the loss is shown as a fraction of the best constant's loss, so below 0.70 means the head tracks. The slope is the series-mean prediction against the label.

| form | base-driven: loss / slope | labeller-driven: loss / slope |
|---|---|---|
| A | 0.61 / 0.98 | 0.69 / 1.00 |
| B | 0.58 / 0.97 | 0.68 / 0.96 |

**The gate (closed loop; units, ratio to the base stack; the line 0.97 on every world):**

| world | base stack | labeller | s0A | s0B |
|---|---|---|---|---|
| T calm-082 | 4,571 | n/a | 4,519 (0.989) | 4,295 (0.940) |
| V calm-003 | 3,699 | 4,140 | 3,893 (1.052) | 3,727 (1.008) |
| **V calm-007** | 8,754 | 9,915 | **2,850 (0.326)** | **3,517 (0.402)** |
| **V calm-020** | 6,246 | 7,109 | **3,886 (0.622)** | **4,103 (0.657)** |

Neither form passes, so the stop is `gate_fails` and phase 2 did not play.

**Stock and fill on the gate worlds** (mean stock per producer-cycle / consumer fill):

| world | base stack | labeller | s0A | s0B |
|---|---|---|---|---|
| calm-082 | 45.1 / 0.91 | 19.6 / 0.98 | 10.2 / 0.91 | 8.9 / 0.87 |
| calm-003 | 33.8 / 0.87 | 16.7 / 0.97 | 9.1 / 0.92 | 7.8 / 0.89 |
| calm-007 | 46.1 / 0.84 | 39.9 / 0.95 | 10.9 / **0.28** | 12.0 / **0.34** |
| calm-020 | 30.4 / 0.85 | 28.5 / 0.97 | 9.2 / **0.54** | 8.9 / **0.57** |

## From the events

`eval/events/analyses/replenish_by_tier.sql` over this run's dataset. These are the intermediate tier's raw-input asks on
the two failing worlds:

| world | stack | units asked | delivered | cycles with an ask | mean / largest order | by quarter |
|---|---|---|---|---|---|---|
| calm-007 | labeller | 10,434 | 1.00 | 0.82 | 14.8 / 66 | 2,665 / 2,578 / 2,598 / 2,593 |
| calm-007 | base | 10,102 | 0.95 | 0.99 | 8.4 / 12 | 1,909 / 2,760 / 2,752 / 2,681 |
| calm-007 | s0A | 3,022 | 0.99 | 0.75 | 3.2 / 19 | 1,070 / 760 / 645 / 547 |
| calm-007 | s0B | 3,708 | 0.98 | 0.93 | 3.5 / 15 | 1,236 / 948 / 787 / 737 |
| calm-020 | labeller | 7,434 | 1.00 | 0.72 | 12.7 / 41 | 1,951 / 1,867 / 1,829 / 1,787 |
| calm-020 | base | 8,090 | 0.83 | 0.91 | 8.4 / 14 | 1,533 / 2,261 / 2,204 / 2,092 |
| calm-020 | s0A | 4,048 | 0.99 | 0.99 | 3.0 / 14 | 1,016 / 1,056 / 1,018 / 958 |
| calm-020 | s0B | 4,222 | 0.99 | 0.99 | 3.8 / 18 | 1,025 / 1,096 / 1,063 / 1,038 |

The students' intermediate tier asks almost every cycle, in orders of 3 to 4 units against the labeller's 13 to 15.
Over the episode it buys 29 to 57% of the labeller's raw inputs. On calm-007 the asks fall quarter by quarter. What is
asked is delivered, so supply is not the limit: the asks are.

**Diagnosis from the record (option 2 of the superviser's two; `eval/events/analyses/level_from_asks.sql`): the
inventory limit binds, because the students never expand it.** The env fits a producer's input asks jointly into its
inventory headroom (the limit less what it holds and has on the way, ADR-0025). The query reads, per producer, input and
cycle, the recorded ask, the position and the headroom, and marks a producer-cycle `bound` when its asks filled the
headroom. Where not bound, the recorded ask is the policy's own; then ask + position is a level-buying stack's level,
exact against the labeller's recorded L on 13,748 of 13,748 decisions.

| world | stack | inventory limit a producer, cycle 10 / 50 / 100 | expansions an episode | `bound` share, intermediate / final tier, cycles 11–100 |
|---|---|---|---|---|
| calm-007 | labeller | 57 / 106 / 118 | 63 | 0.26 / 0.05 |
| calm-007 | s0A | 20 / 20 / 20 | 0 | 1.00 / 1.00 |
| calm-007 | s0B | 21 / 21 / 21 | 1 | 0.80 / 1.00 |
| calm-020 | labeller | 51 / 90 / 100 | 49 | 0.30 / 0.01 |
| calm-020 | s0A | 18 / 18 / 18 | 0 | 0.99 / 1.00 |
| calm-020 | s0B | 18 / 18 / 18 | 0 | 0.77 / 1.00 |
| calm-003 (control) | labeller | 35 / 52 / 55 | 22 | 0.21 / 0.01 |
| calm-003 (control) | s0A | 21 / 21 / 21 | 0 | 0.38 / 0.30 |
| calm-082 (control) | labeller | 39 / 59 / 67 | 28 | 0.40 / 0.01 |
| calm-082 (control) | s0A | 22 / 22 / 22 | 0 | 0.54 / 0.47 |

The base stack expands about 770 times an episode (limit about 1,230 at the end). The bound share is the share of producer-cycles 11 to 100
whose asks filled the headroom. On the failing worlds the students' asks are cut to a headroom of 7 to 12 units on 77 to
100% of producer-cycles from cycle 11, so the level head's answer hardly reaches the market there. The expansion bit the students
were fitted on is rare in the labels: the labeller wants it on 2.7% of loaded-world producer-cycles (0.4% on
`sparse_wide`, 0.7% on base-driven states), and the fitted gate never fires. On identical states (cycle 1, the
same producer and input, both unbound with a positive ask; 1 to 7 series a cell) the students' level is 0.76 to 1.32 of
the labeller's at the intermediate tier and 0.50 to 0.95 at the final tier, in the controls as on the failing worlds
(calm-007, the worst, 0.88 to 1.03): the head does not start low on V's states; the closed-loop loss on calm-007 and
calm-020 runs through the fixed limit. A play that swaps the labeller's expansion bit
into the student would confirm it (DIAGNOSTICS 65 check (a)); it needs a go.

**Record gap.** The gate plays wrote no `label_decision` (only round 0's rollouts did), so the labeller's L on the
students' own states is not in the record; the next DAgger driver records it on every student-driven play.

## Run

- Pre-registration `rb_prereg_dagger_level_v1` **264a8d4d** (frozen at b5ca5c93, the label = ceil(L − 1e-7), ruling 66
  (a)); run commit 75833f52; ccx23 179590823 (x86, AMD EPYC-Milan).
- Size: estimate 7.36, guard 11.04, stop 9,614 s (allowance 12.69, stage 3).
- Run 16:22–16:58Z, 2,182 s, exit 3 (`gate_stop`). Phase 0 took 282 s, round 0 986 s, the fits 861 s, the gate 48 s.
- Recompute **MATCH**. Worker life **2.657** vCPU-h → stage 3 (billed **41.519**, room 10.03).

## Events

Every play was recorded. The dataset **`EXP-0169-level`** (96 MB) is at
`/srv/research/event-data/EXP-0169-rb-dagger-level/run/events/dataset`, outside git; `verify` MATCH there. Its manifest
is committed: `artifacts/run/events/manifest.json` (sha256 33089d32…). Round 0's label records (171 MB of pickles) stay
at `/srv/research/dagger-records/EXP-0169/run/read/records/`.

## Files

`artifacts/run/read/`: `reading.json` (phase 0, start check, offline, gate, stock), `rollout_rows.jsonl`, `sizes.json`,
exit markers, `fits/` (s0A / s0B fit logs, offline report, start check), `models/` (s0A.pt, s0B.pt), `plays/` (labeller
and base stack on V, the gate plays). `artifacts/run/`: `job.exit`, `stamps`, `host.json`, logs.

## Conclusions

- **The labeller holds on V under the new fund rule**: level with `invest:utilg` and ahead of R (+655 calm, +1,632
  shocked). The base stack keeps its units under the rule.
- **A level head learns the level offline but loses in closed loop on V's loaded worlds.** Both forms are at 0.33 to
  0.66 of the base stack on calm-007 and calm-020, holding about a quarter of the stock and buying a third to a half of
  the raw inputs in small orders. This is the same shape as EXP-0168's check 1 and 59.2, now with a label that carries
  the edge.
- **The closed-loop loss runs through the inventory limit:** the students never expand it (0–1 expansions against the
  labeller's 22–63), and on calm-007 / calm-020 their asks are cut to the headroom on nearly every cycle. The fitted
  expansion bit learned a label that is on 0.4–2.7% of the time.
- **Next:** the director's (ruling 66).
