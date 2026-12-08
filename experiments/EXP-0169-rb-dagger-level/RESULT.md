# EXP-0169: DAgger with the level labeller (rebuild rulings 65-70): the third student `s2` (`acc:exp`) is ahead of R on V at 12 in both cells (+7.5% calm, +10.7% shocked, more than 4 SE) with every guard better than R's; 0.989 of its labeller; the rebuild's candidate stack

**The headline (rebuild ruling 70; the director's read from the rows, recomputed equal).** After two DAgger rounds the
third student `s2` is a learned stack whose producer and orderer are learnt (the accept turn is the default rule) and
whose expansion bit is decoded by the accumulator (`acc:exp`). On the validation worlds at 12 producers, under the
world rules of new world sets, it delivers more units than R, the best hand-written member in hindsight per
world-episode:

| cell (V at 12) | `s2` − R, units per world-episode | SE | worlds ahead | ratio |
|---|---|---|---|---|
| calm | **+561** | 125 | 16 / 16 | 1.075 |
| shocked panel | **+1,471** | 338 | 4 / 4 | 1.107 |

Both are more than 4 SE. Every guard is better than R's, and nothing dies:

| guard (`s2` / R's member / the labeller) | calm | shocked |
|---|---|---|
| orders delivered in full | 0.952 / 0.891 / 0.969 | 0.938 / 0.826 / 0.959 |
| the worst-served consumer's fill | 0.943 / 0.853 / 0.960 | 0.918 / 0.763 / 0.940 |
| held stock, units a cycle | 458 / 963 / 395 | 849 / 1,818 / 743 |

Working capacity at the end is 1.84 × R's (never under it; the least 1.29 ×) and 1.04 to 1.08 × the labeller's. `s2`
holds half R's stock, so this is not hoarding.

- **Against its teacher (the labeller):** 0.989 of its units, about 1% behind in every world (calm −94, SE 16;
  shocked −161, SE 41). The pooled closure of the labeller's lead over the base stack is 0.958; the second student's
  was 0.628.
- **Against the base stack:** the pre-registered label is **`parity`**. `s2` is ahead on 28 of 28 world-episodes, at
  ratios 1.225 (calm) and 1.420 (shocked), and +1,483 (SE 525) and +4,510 (SE 1,635). Each cell is 2.8 SE because the
  gain grows with the size of the world, which widens the standard error. The labeller's own lead over the base stack
  is 2.97 SE, so ruling 54's closure is undefined.
- **Limits:**
  - 12 producers only (the transfer to 42 is the next read);
  - 20 worlds;
  - three of the 16 calm worlds were used by the gate (without them `s2` is +1,659 over the base stack, 13 of 13);
  - not a gate report (gate v3 predates these world rules);
  - the accept turn is the default rule.
- No third round was played: `s2` is the rebuild's candidate stack until a later student replaces it (ruling 70).

**How it got here** (the sections below, in order):
1. The first run stopped at its gate: the students never expanded their inventory limit.
2. The level probe confirmed that by swapping the bit.
3. A rate decode of the bit was not enough (amendment 1).
4. Running the rounds was enough (amendment 2): they labelled the student's own cramped states, and two own-state inputs
   on the toggles' head let it read them.

## How the run began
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

## The level probe (rebuild ruling 67 and the director's additions)

**Plain English.** The diagnosis above said the students' buying was cut by an inventory limit they never raised. This
probe tested that by replaying and by playing, with nothing refitted:
- **Replay.** The four recorded gate plays of calm-007 and calm-082 were replayed from their recorded decisions, with the
  student's level L̂, its wanted asks before the cut, and the labeller's level L recomputed at every producing decision.
- **Play.** Each form was played on the gate's four worlds with only its inventory-expansion decision replaced: `swap`
  took the labeller's decision on the same state; `reactive` expanded when the producer's own wanted asks had been cut by
  the limit in the previous cycle. Neither is a candidate policy. A third arm, `own`, played the student unchanged as a
  check.
- **Offline.** The gate head was read on round 0's held-out records.

**Validity.**
- The replays are exact: every recorded event table equal, every recorded command reproduced, no feature column
  differing between the play path and the training records' path.
- `own` equals the recorded gate rows on all four worlds.
- No arm changed any action component but the expansion bit, on any of its 4,800 decisions.

**The arms.** Units ÷ the base stack under the new rules, then the expansions placed (s0A / s0B):

| world | `own` | `swap` (labeller's bit) | `reactive` (cut last cycle) |
|---|---|---|---|
| calm-082 (T) | 0.989 / 0.940; 0 / 0 | 1.012 / 0.998; 29 / 20 | 1.021 / 1.005; 15 / 18 |
| calm-003 | 1.052 / 1.008; 0 / 0 | 1.058 / 1.015; 28 / 27 | 1.075 / 1.017; 11 / 16 |
| calm-007 | 0.326 / 0.402; 0 / 1 | 1.016 / 1.084; 68 / 64 | 1.004 / 1.089; 47 / 39 |
| calm-020 | 0.622 / 0.657; 0 / 0 | 1.066 / 1.064; 52 / 48 | 1.079 / 1.054; 27 / 30 |

- **Both arms pass the gate's 0.97 line on all four worlds with both forms,** and nothing dies.
- **Limits:** on calm-007 the limit a producer reaches by cycle 100 is 120–126 under `swap` and 80–91 under `reactive`,
  against 20–21 for `own`.
- **Cuts:** from cycle 11 the share of producer-cycles whose asks filled the headroom falls from 0.77–1.00 to ≤ 0.26
  (intermediate tier) and ≤ 0.04 (final tier).
- **The reactive arm reaches the same units with about 40% fewer expansions than the labeller's bit.**

**The gate head** (held-out, teacher-driven; s0A; s0B within 0.03): AUC 0.983 / 0.922 / 0.925 for restoration /
upgrade / inventory expansion.
- On expansion's 88 positives (of 10,800 rows) the mean probability is 0.15, and 11% reach 0.5. Restoration's reach
  0.93.
- On base-driven states expansion's 29 positives score 0.012 on average, and none reach 0.5.
- The head ranks expansion states well but the label is too rare for its probability to cross 0.5.

**The level on the students' own states** (the labeller's L from a fresh solve; summed L̂ over summed L):
- calm-007: 0.83–1.50 at the intermediate tier, 0.64–1.31 at the final tier.
- calm-082: the intermediate tier falls to 0.35–0.52 from cycle 26.
- The per-decision slope of L̂ on L is low throughout (0.12–0.56): the head gets the mean level, not its variation.
- Offline per held-out loaded world, mean L̂ is within 10% of the mean label on every world and driver, and the
  series-mean slope is 0.54–1.01.

**Clip shares** (share of decisions with the column past the normaliser's clip; play on calm-007 / calm-082, against
the training records):

| column | play | training records |
|---|---|---|
| 5, `short` (the blocked input shortfall) | 0.26–0.29 / 0.00 | < 0.05 |
| 33, `lost_price` | 0.14–0.19 | 0.11 |
| 35, `lost_late` | 0.25–0.42 | 0.13 |
| 40, `delay` | 0.07–0.16 | 0.07 |

**Reading.** The closed-loop loss on calm-007 and calm-020 is the never-firing expansion gate. A reactive own-state
signal is enough to recover the units on these four worlds. The labeller's own expansions are only half reactive
(`expansion_trigger.sql`). The fix is the director's (ruling 67's pre-stated direction).

**Run.** `train/rb_level_probe.py` at ce225542 on ccx23 179601840. Job 255 s, rc 0; worker life **0.495** → stage 3.
The ledger worker before it took 0.855.

**Events.** The arms dataset **`EXP-0169-arms`** (24 episodes) is at
`/srv/research/event-data/EXP-0169-rb-dagger-level/probe/events/dataset`; verify MATCH. Its manifest is committed:
`artifacts/probe/events/manifest.json` (sha256 47ab5026…).

The sibling table `level_probe` (12,800 rows, keyed by `EXP-0169-level`'s episode ids) is at
`/srv/research/event-data/EXP-0169-rb-dagger-level/probe/level_probe_dataset`. Its manifest is
`artifacts/probe/events/level_probe_manifest.json` (file sha256 ce66c673…).

Outputs are in `artifacts/probe/`. The play-side clip table was computed from the `level_probe` rows, because the run's
offline reading was not handed the probe rows.

## The amendment: the toggle decode (rebuild ruling 68)

**Plain English.** The probe showed the students' expansion head ranks expansion states offline (AUC 0.92) but its
probability almost never reaches 0.5, so the threshold never fires. The director's amendment to this experiment's
pre-registration (`rb_prereg_dagger_level_amend_v1` 76d6e08a, amending v1 264a8d4d; the gate's line and worlds
unchanged) tried firing the bit at the rate the head predicts instead.

**The accumulator.** Per producer and bit, A starts at 0.5. Each decision adds the head's probability, and when A
reaches 1 the bit fires and A drops by 1. Two of its properties are named: in the β-mixed rollouts it advances only on
student-acted decisions, and a fire the domain gates off (an expansion already running) still uses its unit.

**What was played.** Each kept first student played the gate's four worlds under three decodes, with nothing refitted:
- `t50`: the threshold, as run;
- `acc:exp`: the accumulator on the expansion bit only;
- `acc:all`: the accumulator on all three bits.

A pair needed 0.97 of the base stack on all four worlds. Every play recorded the student's pre-decode intent
(`decision_intent`) and the labeller's labels on its states (`label_decision`).

**Result: a valid stop at the gate (`gate_fails`); no pair passes.**

| pair | calm-082 | calm-003 | calm-007 | calm-020 |
|---|---|---|---|---|
| A:t50 | 0.989 | 1.052 | 0.326 | 0.622 |
| A:acc:exp | 0.987 | 1.059 | 0.518 | 0.850 |
| A:acc:all | 0.949 | 1.023 | 0.559 | 0.744 |
| B:t50 | 0.940 | 1.008 | 0.402 | 0.657 |
| B:acc:exp | 0.965 | 1.002 | 0.558 | 0.672 |
| B:acc:all | 0.955 | 0.987 | 0.555 | 0.605 |

- The `t50` plays equal the recorded gate rows (validity), and nothing died.
- The accumulator adds 11–21% to the units but fires only 1–10 expansions an episode, against 48–68 when the
  labeller's bit was swapped in (the probe).

**Why.** On the students' own states the labeller says "expand" on 28–65% of decisions (about two-thirds on calm-007
and calm-020). The expansion head's probability there is 0.002–0.011 whether or not the labeller wants an expansion:

| world | mean p where the labeller says expand | mean p where it doesn't |
|---|---|---|
| calm-007, s0A | 0.0042 | 0.0056 |
| calm-020, s0A | 0.0102 | 0.0031 |

The head does not see the need on the states the student itself makes cramped. The AUC of 0.92 was read on teacher-driven
T states. A rate decode cannot repair a probability that does not move with the need.

**Next:** ruling 68's "none passes" branch. Refitting the expansion head with own-state features at zero weight (the
signed margin of its wanted asks against its headroom, the fill after its asks, "cut last cycle") is the director's
decision.

**Run.**
- `train/rb_dagger_level_amend.py` at abcb0e6c on ccx23 179607212.
- Size: estimate 5.04, guard 7.55, room 8.383 after its ledger worker (0.297).
- Gate 279 s, rc 3; recompute MATCH.
- Worker life **0.592** → stage 3.

**Events.** Dataset **`EXP-0169-amend`** (24 episodes, with the driver tables `label_decision` and `decision_intent`)
at `/srv/research/event-data/EXP-0169-rb-dagger-level/amend/events/dataset`; verify MATCH. Manifest:
`artifacts/amend/events/manifest.json` (sha256 689ad257…). Outputs in `artifacts/amend/`.

## Amendment 2: the rounds proceed, the gate behind the second student (rebuild ruling 69)

**Plain English.** Amendment 1 showed the cramped states, the ones where a producer's asks are cut again and again
because it never raised its limit, exist only when the student drives. Round 0's records never hold them, so the
first student's expansion head never learned them. Amendment 2 (`rb_prereg_dagger_level_amend2_v1` 8d0e7336,
amending v1 264a8d4d and amendment 1 76d6e08a) let DAgger do what it is for:
- **Round 1** on the training worlds was driven half by the first student (form A, the accumulator on the expansion
  bit) and labelled by the labeller everywhere.
- **The second student (s1)** was fitted on rounds 0 and 1. Its toggles' head read two own-state inputs, both
  computed from its own inventory columns and its own level head and started at zero weight: how far its wanted asks
  fall short of its inventory headroom, and how full it would be after them.
- **The gate** was moved behind s1 and asked only whether the procedure converges: s1's units on the four gate
  worlds must exceed the first student's 18,275.
- **Then round 2, the third student (s2)**, and the students' read on V at 12.

**The gate behind s1: passed.** 23,763 units against 18,275, and every world is above the 0.97 line:

| world | s1 ÷ base stack | first student |
|---|---|---|
| calm-082 | 1.048 | 0.987 |
| calm-003 | 1.078 | 1.059 |
| calm-007 | 0.995 | 0.518 |
| calm-020 | 1.005 | 0.850 |

s1 fires 15–36 expansions an episode, and the labeller's "expand" on its states falls to 484–491 of 1,200 on
calm-007 / calm-020, from 759–781. Its start was exact: gates and level on 32,400 held-out records, max difference 0.0.

**The reading (V at 12; 28 world-episodes, the base stack's and the labeller's rows from EXP-0169's phase 0).**
- **Against the base stack, the pre-registered label is `parity`** in both views. On V calm, s2 is +1,483 (SE 525)
  over all 28 world-episodes and +1,659 (SE 640) without the three gate V world-episodes. On the shocked panel it is
  +4,510 (SE 1,635). Each is about 2.8 SE, short of the 3 SE floor. No guard is worse, nothing dies, and s2 is ahead
  of the base stack on 28 of 28 world-episodes.
- **Pooled, s2 delivers 0.989 of the labeller's units** (1.33 × the base stack's) and closes 0.96 of the labeller's
  lead over the base stack. s1 closes 0.63.
- **Paired against the labeller, s2 is −107 units (SE 16), 1.1% short.**
- **Against R, s2 is `better`:** +743 (SE 143) over 20 worlds; the labeller is +850 (SE 153).
- **Ruling 54's closure is undefined.** It needs the labeller ahead of the base stack by 3 SE, and on V the labeller is
  itself +1,577 (SE 530), 2.97 SE. The pooled closure above is reported, not deciding. No third round was played in
  this run, as ruled.

**Run.**
- `train/rb_dagger_level_amend2.py` at b4ac5be5 on ccx23 179610984. Size: estimate 4.62, guard 6.92, the fits priced
  at the measured own-state ratio 1.07. Its ledger played on the VM.
- 45 min, rc 0, recompute MATCH. Worker life **3.281** → stage 3.

**Events.** The dataset **`EXP-0169-amend2`** holds rounds 1 and 2, the gate and the V read, with `label_decision`
and `decision_intent`. It is at `/srv/research/event-data/EXP-0169-rb-dagger-level/amend2/events/dataset` and
verifies MATCH; its manifest is `artifacts/amend2/events/manifest.json` (sha256 551e5f8b…). Rounds 1 and 2's record
files (171 MB) stay at `/srv/research/dagger-records/EXP-0169/amend2/read/records/`. Outputs, s1 / s2 and the fit
records are in `artifacts/amend2/`.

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
- **The level probe confirms it:** with only the expansion bit replaced, by the labeller's or by a reactive "cut last
  cycle" rule, both forms reach 0.998–1.089 of the base stack on all four gate worlds.
- **A rate decode of the expansion bit does not pass the gate** (ruling 68's amendment): on the students' own states
  the head's probability does not move with the labeller's "expand", so the accumulator fires 1–10 times an episode.
- **The rounds close the gap** (ruling 69's amendment 2): with round 1's labels on its own cramped states and two
  own-state inputs on its toggles' head, the second student clears the gate (0.995–1.078 of the base stack on all four
  worlds). The third student delivers 0.989 of the labeller's units on V at 12 (closure 0.96), is ahead of R by +743
  (SE 143) and of the base stack on 28 of 28 world-episodes. The pre-registered label against the base stack is
  `parity` (2.8 SE; the labeller itself is at 2.97 SE).
- **Next:** the director's.
