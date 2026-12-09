# EXP-0172: DAgger at 42 producers, round A (rebuild ruling 72, option (a); rulings 73 settled): valid; the gate passes (+58% over `s2` on the held-out 42-producer worlds), `not_yet_at_42` (1 of 9 at 0.95 of R), `no_regression` at 12

**Plain English.** The candidate stack `s2` was trained only on 12-producer worlds and collapsed at 42 (EXP-0170,
0.11–0.69 of R). This step ran the first round of DAgger on 42-producer training worlds: `s2` (and `s2` with its
expansion bit forced on after a cut, a second driver of states) played 16 training world-episodes; the planning labeller
labelled every eighth cycle (a full solve every cycle at 42 is too dear); a new student, `s3`, was fitted on those labels
together with all of `s2`'s 12-producer labels. Three questions, each with a line stated before the run:

- **Does the round converge?** (the gate) `s3`'s units summed over 4 held-out 42-producer training world-episodes must
  exceed `s2`'s there. **Yes: 48,734 against 30,823 (+58%).**
- **Does it hold at 42?** (`holds_at_42`) `s3` must reach 0.95 of R (the best of the reference planners) on at least 7
  of EXP-0170's 9 world-episodes, with no death. **Not yet: 1 of 9** (`not_yet_at_42`). It lifts every world-episode but
  one above `s2` (0.55–1.04 of R against 0.11–0.69), with no death.
- **Does it lose anything at 12?** (`no_regression`) `s3` must not be behind `s2` by 3 standard errors in either V cell.
  **No loss: parity in both cells.**

So the round helps a lot and costs nothing at 12, but one round does not reach the line at 42. By the settlement, round
B is ordered when the gate passes and the student does not yet hold: both hold.

## The sparse labels (ruling 73's reading first)

The labeller's stage-B terminal value uses each producer's trailing utilisation over 14 cycles, built from its own
solves; with labels every eighth cycle it rests on about two solves. A measurement (not a branch) compared, on one
`s2`-driven training world-episode (`ws_loaded` calm-002), a dense labeller (every cycle) with the sparse one on the same
states (`check_rows.jsonl`, 546 producer decisions on the labelled cycles).

**Ruling 73's reading:**
- **No bias in the levels.** Sparse over dense, summed per tier: 1.000 intermediate, 1.003 final (1.0012 overall,
  `check.level_total_ratio`); per tier and cycle the median difference 0.2%, none reaching 10%.
- **What differs row by row is one producer's share.** Level correlation 0.70 at the intermediate tier, 0.29 at the
  final tier (0.47 overall): at 42 about 12 like producers declare a product and the program's split of the work
  between them is arbitrary; a dense solve run twice would show much of the same (DIAGNOSTICS 67).
- **The approximation shows in the first labelled cycles' investments.** At cycle 10 the sparse labeller fires 17
  restorations and 15 upgrades where the dense fires 42 and 42; from cycle 18 on they agree within 2 per cycle
  (`check.toggles_by_cycle`).

`s3` is therefore judged as fitted, with **one named limitation: its early-cycle investment labels at 42 are too few.**
For a round B: labels every eighth cycle, every cycle solved up to cycle 16 (`ROUND_B`).

The check's headline figures, as the pre-registration states them: toggle agreement 0.930 / 0.947 / 0.987 (restoration
/ upgrade / expansion), on rows where the dense toggle is on 0.887 / 0.654 / 0.0 (336 / 81 / 4 rows); levels within one
unit on 0.453 of 1,128 input rows (under the 0.95 line, so `at_line` false). The `limitations` line written into
`reading.json` carries ruling 73's wording (the driver was re-frozen for it, v2 0126de3e).

## Results

**Gate** (4 held-out T-42 world-episodes; both played here):

| world-episode | `s3` | `s2` |
|---|---|---|
| ws_loaded calm-001 | 21,460 | 6,917 |
| ws_loaded calm-006 | 18,309 | 18,360 |
| ws_wide calm-004 | 7,402 | 2,960 |
| ws_loaded shocked-256 | 1,563 | 2,586 |
| **sum** | **48,734** | **30,823** |

**V at 42** (EXP-0170's nine world-episodes; references from EXP-0166 / EXP-0170):

| world-episode | `s3` / R | `s3` / `s2` | `s3` / labeller | `s3` / base | expansions |
|---|---|---|---|---|---|
| panel ws_loaded shocked-00 (3 episodes) | 0.849 / 0.868 / 0.880 | 2.45 / 2.49 / 2.49 | 0.77–0.81 | 0.89–0.90 | 638–708 |
| V ws_loaded calm-004 | 0.551 | **0.80** | 0.515 | 0.533 | 232 |
| V ws_loaded calm-005 | **1.043** | 1.00 | 0.991 | 1.076 | 381 |
| V ws_wide calm-001 | 0.698 | 2.35 | 0.647 | 0.731 | 387 |
| V ws_wide calm-005 | 0.550 | 2.71 | 0.517 | 0.542 | 601 |
| V ws_wide shocked-259 | 0.913 | 8.48 | 0.707 | 1.140 | 1,066 |
| V ws_wide shocked-271 | 0.794 | 3.87 | 0.645 | 0.770 | 683 |

**Pooled over the nine** (ruling 74): `s3` at **0.853 of R** (`s2` 0.461), **0.763 of the labeller**, 0.893 of the
base stack. **Orders delivered in full** (share of placed orders): 0.20 / 0.42 / 0.35 / 0.31 / 0.38 on `ws_loaded`
calm-004, `ws_wide` calm-001 / calm-005, `ws_wide` shocked-271 / -259 and 0.59–0.70 on the panel's three, against R's
0.75–0.93; 0.98 only on calm-005: **the units come back before the full orders do.**

Paired over the nine (3 SE floor): against R `parity` (−3,129 ± 1,133 units), full-order share and worst fill worse;
against the base stack `parity` (−2,141 ± 1,564), full-order share worse; against the labeller `short` (−5,750 ± 1,278);
against `s2` `parity` (+7,430 ± 2,844, just under the floor), no guard worse. No death; working capacity not worse.

**V at 12** (28 world-episodes, against `s2`'s recorded rows): calm `parity` (+7.1 ± 10.0, 16 worlds), shocked panel
`parity` (−35.9 ± 38.6, 4 worlds); no guard worse, no death.

**Round A:** 32 rollouts (16 world-episodes × `s2` / `reactive`), no death; 401 labeller solves, 16,842 producer and
76,768 orderer records. Labeller seconds per solve: `ws_loaded` calm 1.72, `ws_loaded` shocked 1.52, `ws_wide` calm
19.18, `ws_wide` shocked 12.60; by driver `s2` 11.20, `reactive` 5.89 (the cramped states solve about twice as slowly).
Seconds by cycle band were not recorded (the round-B driver should write each solve's cycle and seconds).

**The fit:** warm from `s2` with the copies re-chosen (scale trigger on every non-held record, clip trigger on round A's
producer and orderer records; the start exact against `s2`); 6 epochs, not diverged; 42-producer records 4.9% of the
producer and 21.9% of the orderer training sample (kept whole; the 12-producer records thinned to the rest; their counts
equal `s2`'s fit, 355,200 / 840,743 train).

## Read at 42 from the events (ruling 74; no new play)

Queries `eval/events/analyses/level_cut_by_tier.sql` and `lost_by_reason.sql` (test
`tests/test_event_level_cut_lost.py`) on this dataset (`s3:acc:exp`) and on EXP-0166's 42-producer labeller dataset
(`invest:utilg`, the same world-episodes):

| V world-episode | tier | `s3` level / labeller's | `s3` cut share / labeller's | `s3` input asks / labeller's |
|---|---|---|---|---|
| ws_loaded calm-004 | intermediate | 6.4 / 9.6 | 0.10 / 0.24 | 4,501 / 8,043 (0.56) |
| ws_loaded calm-004 | final | 3.6 / 11.7 | 0.00 / 0.08 | 6,279 / 8,072 (0.78) |
| ws_wide calm-005 | intermediate | 4.7 / 8.1 | 0.07 / 0.23 | 11,718 / 20,812 (0.56) |
| ws_wide calm-005 | final | 3.4 / 9.1 | 0.03 / 0.10 | 19,356 / 20,847 (0.93) |

Where the unfilled units are lost (the last failing sub-order's group):

| V world-episode | order kind (buyer) | `s3` unfilled / placed | of it `failed:ttl` | labeller unfilled / placed |
|---|---|---|---|---|
| ws_loaded calm-004 | consumer (final) | 3,761 / 7,658 (0.49) | 0.96 | 32 / 7,658 |
| ws_loaded calm-004 | input (final buys from intermediate) | 2,349 / 6,279 (0.37) | 0.85 | 146 / 8,072 |
| ws_loaded calm-004 | input (intermediate buys from raw) | 218 / 4,501 (0.05) | 0 (displaced) | 34 / 8,043 |
| ws_wide calm-005 | consumer (final) | 9,694 / 19,804 (0.49) | 0.96 | 41 / 19,804 |
| ws_wide calm-005 | input (final buys from intermediate) | 9,043 / 19,356 (0.47) | 0.96 | 376 / 20,847 |
| ws_wide calm-005 | input (intermediate buys from raw) | 362 / 11,718 (0.03) | 0 (displaced) | 68 / 20,812 |

**Reading.** The asks are no longer cut at 42 (cut shares 0.00–0.10, below the labeller's own): the expansion head
works. The units are lost one link up: the final tier's consumer orders and its input orders fail as `failed:ttl`
(accepted, not made before the order's lifetime ran out), while the intermediate tier buys about **0.56 of the
labeller's raw inputs** on both worlds and its level is 0.6 of the labeller's. The intermediate suppliers accept the
final tier's input orders they cannot make in time. Two parts are in play: the intermediate tier's level (what labels
teach, so another round can move it), and the default accept rule that accepts orders the supplier holds no inputs
for (what labels do not teach; the accept head is stage 4's, ruling 46). Which of the two binds is not separated by
these queries; a query of the `failed:ttl` bids against the supplier's input stock and inbound at acceptance would.

**The discriminating check (rulings 74-75; `failed_ttl_inputs.sql`, same test file).** For every bid accepted and then
failed at the order's lifetime, the supplier's position at its acceptance decision: `held` (stock covered that bid),
`inbound` (only stock with inbound did), `missing` (nothing did); `held_all` = its stock at the end of the acceptance
cycle still covered all its held reservations' inputs. On the nine V world-episodes at 42:

| supplier tier | held | inbound | missing | held_all |
|---|---|---|---|---|
| intermediate (the final tier's input orders) | 22,555 bids | 151 | 871 | 3 |
| final (consumer orders) | 19,947 | 7,586 | 1,796 | 6 |

The labeller on the same world-episodes: 196 such failures at the intermediate tier and 16 at the final tier. **The
default acceptance (`domain/producing_agent.py` step 3, both paths) checks capacity only, never input stock:** a
composite bid accepted without its inputs takes its capacity and waits as a reservation; the held reservations' claims
then consume stock in priority order, and the losers age to `failed:ttl`, keeping their capacity until they expire. The
labeller buys to its plan and accepts to its plan; the student took the labeller's lean buying and kept the default
rule's blind acceptance (ruling 75). A declined bid's quantity is routed again the next cycle while its order lives
(`order.py` `sub_rejected` / `unresolved_quantity`), an accepted-then-failed quantity never is.

**Where the low level came from (ruling 74's label question; `label_levels_by_tier.sql`, same test file).** Round A's
level labels by driver, mean of the positive labels: on `ws_wide` the `s2`-driven labels are 4.29 (intermediate) and
2.74 (final) against the reactive-driven 9.49 and 5.32 (the labeller's own level in its V-42 plays, the same family:
10.5 / 10.4); on `ws_loaded` the drivers agree (9.52 / 8.42 against 10.55 / 8.60). Half of round A's `ws_wide` labels
came from `s2`'s collapsed states, where the plan has the intermediate tier make little: they taught the low level.

## Run

- **v1** (`rb_prereg_dagger_42_v1` ea7763ed, run commit 4489c59f; ccx23 179632810): timing (one solve per family ×
  regime, 50 s), size (estimate 5.658, guard 8.486, all 16 world-episodes), round A and the fit complete, then
  **`invalid`** at 23:12Z on a bug in the driver's 12-producer counts check (round A subtracted twice; the counts equal
  `s2`'s). The guard and watchdog had died with the launching background task (DIAGNOSTICS 66); the server was pulled
  and deleted by hand at 00:30Z: worker life **8.533**.
- **v2** (`rb_prereg_dagger_42_v2` **0126de3e**, the fix and ruling 73's measures; names v1 as its predecessor and
  resumes on v1's kept files by hash; run commit cbb734ae; ccx23 179652683, launched in the foreground, the 60 s
  self-check passed): size-resume estimate 1.518, guard 2.277, stop 1,727 s; the gate and the two V reads, 582 s; rc 0,
  recompute **MATCH**; worker life **0.905**.
- Ledger workers for v2: 0.222 (superseded at 2104b021) + 1.126 (at e57622f1). Stage 3 billed **60.478**, room 1.992
  (sizing.md).

## Events

Every play recorded (with `label_decision` and `decision_intent` on round A): dataset **`EXP-0172-dagger42`** at
`/srv/research/event-data/EXP-0172-rb-dagger42/resume/read/events/dataset`, outside git; verify MATCH. Manifest:
`artifacts/resume/events/manifest.json` (sha256 80b79508…). Round A's record files (32) at
`/srv/research/event-data/EXP-0172-rb-dagger42/resume/read/records/rA`, outside git (digest f2a7b31a…).

## Files

- `artifacts/resume/read/`: `reading.json`, the rows (round A, gate, V-42, V-12), `check_rows.jsonl`, the fits, the
  models (`s3.pt`, the widened start), the size and exit markers; `artifacts/resume/`: stamps, host, logs.
- `artifacts/v1/`: v1's `reading.json` (the refusal), timing, size, stamps, logs.

## Conclusions

- **One DAgger round at 42 converges and lifts the student at 42 without loss at 12:** +58% on the held-out training
  worlds, 0.55–1.04 of R on V-42 (from 0.11–0.69), parity at 12.
- **It does not hold yet:** 1 of 9 at 0.95 of R; the weakest are calm `ws_loaded` calm-004 (also below `s2`) and
  `ws_wide` calm-005 (about 0.55); against R the full-order share and worst fill are worse.
- **The sparse labels are unbiased in their levels** but give too few early-cycle investments (ruling 73); round B
  solves every cycle up to cycle 16.
- **Next (pre-stated):** round B is ordered (the gate passed, the student does not hold at 42), sized apart from round A's
  measured labeller seconds; stage 3's room (1.99) does not cover it: the director's.
