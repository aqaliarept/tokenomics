# EXP-0164: DAgger stage 3b (rebuild ruling 54, plan C; the present teacher labels): valid, **`short`**; every student far below the base stack; the closure undefined (the teacher is level with the base stack on V)

**Plain English.** Stage 3b trains the learned stack (the "student") on the planning teacher's decisions at the states
the student itself reaches (DAgger), starting from stage 1's stack (the "base stack": producer and orderer heads
learned by imitating the hand-written planner, the domain's default accept turn). Round 0 recorded the teacher's labels
on 83 training worlds twice, once with the base stack driving and once with the teacher driving; each later round let
the newest student drive (half its decisions taken by the teacher in round 1, none in round 2), added the new records
and refitted. The pinned question: is the last student better than the base stack on V at 12 producers by more than
the noise, with no guard worse? **No, it is clearly worse:** the final student delivers 2,183 fewer units than the base
stack on V's calm worlds (SE 561) and fewer orders in full, ends with less working capacity, and serves its worst-off
consumer less well; every round's student is short. A second finding: on V at 12 the present teacher is only +1,298
units above the base stack (SE 518, level by 3 SE), so the closure measure (how much of the teacher–base gap a student
closes) is undefined in every round and the pinned rule for a third round could not fire. **Why the students lose
(diagnosed after the run, below; DIAGNOSTICS 65):** the loss sits in the student's input-buying quantities (the
replenish head), and it is there before any fit: the student entering the first fit is already far under the base
stack. Its inputs do not tell it how much the teacher would buy, so its answer barely moves with the
teacher's; and its loss, nearly an absolute error on a label that is mostly zero with a long tail, settles on the
typical (median) quantity, so it buys about 45% of what the teacher buys.

- **Run:** ccx23 179482370 at 31c8eda5 (pre-registration `rb_prereg_dagger_v1` `eba4e311…`; the labeller `present`
  by EXP-0163's rule), timing on three world-episodes per class (rollouts 19.2 s student-driven, 14.3 s teacher-driven;
  monitors 13.2 s at 12, 90.1 s at 42), measured estimate 8.933 vCPU-h, stop 11,842 s; rounds 0–2 rc 0 in 4,203 s,
  recompute MATCH; worker life **5.080** vCPU-h (stage 3, billed 31.989); GUARD 17. Round 3 not played (closure
  undefined). Rows: `artifacts/run/` (`reading.json`, `fits/s0–s2.json`, `models/`, `monitor/`, `rollout_rows.jsonl`,
  `sizes.json`, `timing.json`); the rollouts' records stayed on the worker.

## The reading (both 12-producer cells decide; each student against the base stack, paired per world)

| student | 12 calm (16) | 12 shocked panel (4 worlds) | guards worse |
|---|---|---|---|
| s0 (round 0's records) | −3,626.8 (SE 380.6) `short` | −4,431.3 (SE 851.8) `short` | working capacity, full orders, worst fill (calm); working capacity, full orders (shocked) |
| s1 (β 0.5) | −4,217.9 (SE 702.7) `short` | −5,835.2 (SE 1,956.7) `parity` | the same, worst fill also in shocked |
| **s2 (β 0, final)** | **−2,183.3 (SE 561.3) `short`** | −3,526.4 (SE 1,303.8) `parity` | calm: working capacity, full orders, worst fill; shocked: working capacity, full orders |

- Reading **`short`** (s2 is short in the calm cell). Full-order share differences per world: −0.36 (calm) / −0.35
  (shocked) for s2, −0.47 to −0.64 for s0 and s1. No deaths in any monitor play.
- **42 cells (reported):** s2 −3,410 (42 calm, `parity`), −10,219 (42 V shocked, `short`); s0 and s1 −9,257 to −18,011.
- **Closure:** undefined in every round. The teacher minus the base stack on V at 12: **+1,297.75 (SE 517.9), `parity`**.
- **The replenish head:** 0 of 302,400 predictions at the upper edge in every round's monitor.

## The fits

| fit | records (producer / orderer) | epochs (played) | held-out: gates, inputs (Huber on u), orderer, epoch 1 → last | trunk max \|h\| |
|---|---|---|---|---|
| s0 | 177,600 / 300,000 | 4 (2) | 0.030 → 0.020; 0.0105 → 0.0096; **1.024 → 1.143** | 16.8 → 20.6 |
| s1 | 266,400 / 300,000 | 8 (8) | 0.026 → 0.012; 0.0159 → 0.0150; **1.080 → 1.154** | 18.7 → 28.3 |
| s2 | 300,000 / 300,000 | 8 (7) | 0.024 → 0.012; 0.0198 → 0.0190; **1.085 → 1.272** | 28.3 → 25.6 |

- No divergence stop (stage 1's or the trunk's). s0's normaliser refit restarted 32 producer columns (product 19,
  input 5, global 3, slot 3, capacity 1, supplier 1) and 8 orderer columns by the capped-fold rule; the replenish head's
  bias 0.125. Held-out clip shares above 5%: none, but s2's `product[10]` at 5.5%. (Where: each fit record
  `fits/s<k>.json` holds `clip_heldout` (producer) and `clip_orderer_heldout` (orderer), each with `blocks` = every
  column's share of held-out values strictly beyond the clip, and `above` = the columns over 5%; `above` is `[]` in s0
  and s1 because no column passes 5%, not because the report is empty; `clip_train` is the same on the training
  records, where s2's `product[10]` is at 6.7%.)
- **The orderer's held-out loss rises from the first epoch in every fit**, while the gates' and the inputs' fall. In
  play it costs little: the head swap below puts s2's orderer under the base producer at 0–9% below the base stack
  ((b): −3.8%, −0.1%, −8.7%), against 38–59% for s2's replenish head (s2 against (c)). A second, smaller loss, not the cause of
  `short`; why the orderer's held-out loss rises is not diagnosed.

## Why it is short (diagnosis after the run, not a reading; DIAGNOSTICS 65)

Local single-episode plays on the first three V calm world-episodes at 12 (horizon 100, default accept and fund turns);
scripts and output in `artifacts/diagnosis/` (`head_swap.py`, `ask_probe.py`, `ask_probe2.py`,
`ask_probe2_s2_driven.txt`).

**1. Which head carries the loss: swap one part of s2 for the base stack's at a time.** Units delivered (full-order
share in brackets):

| world | base | s2 | (a) s2 producer + base orderer | (b) base producer + s2 orderer | (c) s2 gates and orderer, base replenish quantities |
|---|---|---|---|---|---|
| calm-003 | 3,628 (.864) | 1,812 (.376) | 2,452 (.553) | 3,490 (.808) | 3,551 (.832) |
| calm-007 | 8,810 (.822) | 5,510 (.432) | 6,444 (.565) | 8,802 (.778) | 8,931 (.798) |
| calm-020 | 6,249 (.838) | 2,611 (.258) | 3,447 (.409) | 5,708 (.673) | 6,339 (.814) |

With only the replenish quantities put back (c), s2 is level with the base stack on all three worlds; s2's orderer
alone (b) costs 0–9%. **The loss is the replenish head** (how many input units a producer asks to buy).

**2. How much it asks, against the teacher on the same states** (every producer × input per cycle; the teacher's
answer computed beside the played policy, not played; units of input; every share depends on which stack drives the
states, named in the first column; zero share = ask below 0.5 units):

| states driven by | world | base head | s2 | teacher | s2 / teacher total | zero share: s2 / teacher | p90: s2 / teacher |
|---|---|---|---|---|---|---|---|
| base stack | calm-003 | 11,072 | 936 | 1,733 | 0.54 | — / 0.92 | — |
| s2 | calm-003 | 23,065 | 5,674 | 13,039 | **0.44** | 0.26 / 0.46 | 4.3 / 12 |
| s2 | calm-007 | 27,040 | 13,521 | 30,319 | **0.45** | 0.13 / 0.43 | 10.4 / 27 |

On its own states s2 asks less than half of what the teacher would. The base head asks more (1.77 × and 0.89 ×), which
is why the base stack is not short.

**3. The head's response to the teacher's label** (u = log1p(ask / max replenish), the fitted target; s2-driven
states; the teacher's positive asks cut into quartiles):

| world | teacher's mean u per quartile | s2's mean u in the same states | corr(s2 u, teacher u) |
|---|---|---|---|
| calm-003 | 0.13 / 0.29 / 0.48 / 0.85 | 0.13 / 0.14 / 0.17 / 0.23 | 0.47 |
| calm-007 | 0.23 / 0.55 / 0.88 / 1.47 | 0.26 / 0.29 / 0.36 / 0.48 | 0.41 |

The curve is nearly flat: s2 is right on the lowest quartile and gives about a quarter to a third of the teacher's u on
the highest. Its median matches the teacher's (u 0.086 vs 0.074 on calm-003, 0.205 vs 0.201 on calm-007) while its mean
is about half (0.123 vs 0.231; 0.281 vs 0.437).

**4. The head's loss against a constant on the same states:**

| world | Huber δ 0.1: s2 / constant median / constant mean | MSE: s2 / constant mean |
|---|---|---|
| calm-003 | 0.0152 / 0.0179 / 0.0196 | 0.084 / 0.092 |
| calm-007 | 0.0325 / 0.0371 / 0.0394 | 0.262 / 0.285 |

s2 is only 12–15% below the best constant under its own loss (8–9% under MSE): its inputs explain little of the
teacher's quantity.

**The cause, two parts.** (i) **The head's response is flat** (corr 0.41–0.47, loss barely below a constant; whether the
observation or the trunk is short is open, part 6 and rebuild ruling 62). (ii) **The loss settles on the median:** Huber with δ 0.1 on u is an absolute error for
nearly every residual (the teacher's u reaches 2.45), and an absolute error is minimised by the conditional median;
with inputs that separate states poorly, that is close to the label's overall median, and on a label that is zero in
43–46% of the states s2 reaches (s2-driven calm-003 / calm-007; 92% on base-driven calm-003, where the base head asks 6.4 ×
the teacher's total) with a long right tail the median lies far below the mean, so the total asked comes to ~45% of the
teacher's. Too few inputs bought → fewer orders filled in full and less working capacity (the guards). Why the base
head asks more is not part of this diagnosis (it imitates the hand-written planner's asks, not the teacher's).

**5. Where s0's loss starts: the student before any fit (0), and the base orderer on the teacher's labels (b′)**
(the director's additions; `prefit.py`, `prefit_c.py`, `prefit_output.txt`). (0) = `from_base`, the normaliser s0's fit
froze (its buffers in `s0.pt`; a fit never changes them), the capped fold with the recorded restarted columns (32
producer, 8 orderer) and their recorded clamped old means, the replenish head at zero weight with the recorded bias
0.125: the round-1 student exactly as it entered the first fit.

| world | base | (0) | (0) gates and orderer, base replenish quantities | (0) gates only (base quantities and orderer) | s0 (after the first fit) |
|---|---|---|---|---|---|
| calm-003 | 3,628 (.864) | 1,273 (.329) | 2,658 (.627) | 2,533 (.606) | see the reading |
| calm-007 | 8,810 (.822) | 1,795 (.120) | 6,864 (.608) | 7,505 (.685) | |
| calm-020 | 6,249 (.838) | 2,078 (.187) | 4,806 (.640) | 4,251 (.564) | |

- **(0) is already far under the base stack, below s2:** the loss is in what the fit starts from. Two parts: the
  replenish head's constant start (u = 0.125 for every input, asks of about an eighth of `max_replenish`), and **the
  normaliser refit with the capped fold, which changes the gates**: (0)'s gates alone, with the base quantities and
  orderer, deliver 15–32% less than the base stack, and their held-out loss is 0.17 against the base gates' 0.0046.
- **The fit repairs the gates and the orderer, not the quantities:** s2's gates and orderer with the base quantities
  ((c) above) are level with the base stack; the replenish head is the one part left short (parts 2–4).
- **(b′) The base orderer scored against the teacher's labels** on regenerated round-0 held-out records (2 of the 9
  held-out worlds, `sparse_wide-12-calm-000` / `-010`, both drivers: 4,800 producer and 6,455 orderer decisions), stage
  1's orderer term, the fits' evaluation: **base orderer 3.55, (0) 3.50, s0 0.80, s1 0.72, s2 0.69. Far above:** the
  teacher's routing labels differ from what the base orderer does, and the fits do learn them; the held-out rise inside
  each fit (1.02 → 1.14 to 1.27 over all 9 worlds) is overfitting after the first epoch, ending far below the base
  orderer's score. On these two worlds the fitted replenish head is also well below the constant (inputs 0.0022–0.0025
  against 0.0095): in distribution the head learns more than on the student's own V states (part 4).
- **Caveat:** two held-out worlds, both `sparse_wide` calm; the fits' numbers are over all nine.

## 6. The offline measurement (rebuild ruling 59 as amended; `train/rb_dagger_offline.py`)

**Question.** Is the replenish head flat where the student goes because of the world family, of who drives, or of the
split between training and V worlds; and would a mean-seeking loss (M1) or a hurdle (M2) fix it?

**What was done.** EXP-0164's rounds 0, 1 and 2 regenerated exactly (its teacher, betas, students and draws; 335
rollouts with the swap's three s2-driven V states), every rollout recorded as events (dataset `EXP-0164-regen`, 335
episodes, `/srv/research/event-data/EXP-0164-regen/`, `artifacts/offline/dataset_manifest.json`); the records kept
outside git (`/srv/research/dagger-records/EXP-0164/`, `artifacts/offline/records_manifest.json`). **Checks, all
passed before anything was read:** every rollout row equals EXP-0164's, the counts per fit equal the fit records',
**a refit of s0 reproduces the recorded first epoch to the last digit** (training 0.08284 / 0.02588 / 1.22229,
held-out 0.03001 / 0.01048 / 1.02388), one replay per driver from the dataset is exact. Then, on s2's frozen trunk, the
head as run, M1 (Poisson deviance on q / `max_replenish`, log link) and M2 (ask-or-not + M1 on the positives, played as
probability × size), M1 / M2 fitted on s2's training sample; every statistic on the held-out worlds by family × driver
and on the s2-driven V states (evaluation only). A head **tracks** a cell when its loss is at least 30% below the best
constant's (`ratio` ≤ 0.70), else it is **flat**; under 1,000 ask decisions a cell is `thin`.

| cell (ask decisions) | as run: ratio, asked / labels, AUC | M1: ratio, asked / labels | M2: ratio, asked / labels, AUC |
|---|---|---|---|
| training sample (687 k) | 0.74, 0.58, 0.84 | **0.57 tracks**, 1.00 | **0.64 tracks**, 1.02, 0.84 |
| ws_loaded / base (19.2 k) | 0.98, 0.57, 0.92 | 0.85, 2.64 | 0.93, 1.71, 0.96 |
| ws_loaded / teacher (19.2 k) | 0.83, 0.51, 0.79 | 0.80, 1.16 | 0.87, 1.14, 0.78 |
| ws_loaded / r1 (19.2 k) | 0.76, 0.58, 0.77 | 0.79, 0.96 | 0.86, 0.99, 0.77 |
| ws_loaded / r2 (19.2 k) | 0.84, 0.73, 0.75 | 0.86, 1.07 | 0.89, 1.10, 0.76 |
| V, s2-driven (9.6 k) | 0.86, 0.44, 0.72 | 0.82, 0.81 | 0.87, 0.82, 0.70 |
| sparse_wide / each driver (4.8 k) | 0.71–0.95 | 0.90–1.06 | 0.88–0.95 |

The binned response on V (the teacher's positive u by quartile 0.16 / 0.39 / 0.67 / 1.23): as run 0.18 / 0.19 / 0.25 /
0.41, M1 0.32 / 0.35 / 0.40 / 0.56. On ws_loaded under the base stack (0.14 / 0.33 / 0.56 / 0.98): as run 0.07 / 0.11 /
0.13 / 0.18, M1 0.18 / 0.23 / 0.25 / 0.31.

**The verdict (pre-stated): `family`.** On every held-out loaded cell, whoever drives (the base stack, the teacher,
s1, s2), the head as run, M1 and M2 are only 2–24% below the cell's best constant (the line is 30%), so neither the
missing states (`driver`) nor the split is the cause. **M1 and M2 fix the totals:** asked / labels 0.96–1.16 on the
teacher- and student-driven cells (0.44–0.73 as run; 1.7–2.6 on the base-driven cell, 96% zeros; 0.81–0.82 on V).
Ask-or-not AUC 0.70–0.84 there (0.92–0.96 on the base-driven cells).

**What this does not show (corrected by the director, rebuild ruling 62).** (a) That what is fitted on the training
worlds fails to carry to other worlds: the training row (0.57 / 0.64) is pooled over families and drivers against one
constant (label mean 0.39 pooled, 0.03–0.33 by held-out cell), so it counts the variance between cells that a held-out
cell's own constant absorbs; no in-sample row by cell exists. (b) That the observation does not carry the teacher's ask:
M1 and M2 are **linear readouts** (`fit_m1`, `fit_logit`) of **s2's frozen trunk**, a trunk fitted under the
median-seeking loss from the disturbed start (ruling 60); what is shown is that a linear readout of that trunk is flat.
Three causes stay open (`trunk`, `timing`, `plan`, and `gap` if in-sample rows by cell track); measurement 59.2
(ruling 62) decides between them.

**The teacher buys in batches** (a query over this dataset, `eval/events/analyses/ask_batches.sql`; T at 12 producers,
cycles ≥ 3, one series = episode × producer × input product, medians over series): on `ws_loaded` the present teacher
asks in 34% of a series' cycles with a lag-1 autocorrelation of −0.13 and sizes given an ask of 6 / 26 / 76 (median /
p90 / p99); the base stack on its own states 45%, +0.19, 8 / 13 / 14. `sparse_wide`: 33%, −0.06, 2 / 4 / 6 against
27%, +0.06, 1 / 5 / 10. A per-decision fit can be bounded by that timing whatever the inputs hold.

**The run.** ccx23 179536998 at 2b4e18e9 (pre-registration f1ad922e): the regeneration completed in 24.5 min (rollouts
4,740 CPU-s against 9,865 priced), then killed (rc 137) in the checks phase on memory: `check_counts_and_refit` held s0's
aggregate and every round-0 record at once. Measured on the VM: 18.3 KB per producer record, 7.7 KB per orderer record,
6.1 KB of refit temporaries per round-0 record, so ≈ 17.9 GB against a ccx23's 16 GB. Amendment 1 (d1c57f5f, of
f1ad922e; only the load order, the memory log and `--resume` changed) resumed on the kept data: one stop at its own
input check (three half-written `.pkl.tmp` copies a periodic pull had caught; DIAGNOSTICS 60), then ccx23 179547156 at
e4728dc3, valid in 557 s, **peak resident memory 12.6 GB** at the round-0 + refit step (estimate 11.6). 59.1's worker
lives 2.090 + 0.324 + 0.956 = **3.370** vCPU-h (stage 3; allowance 6.1). The twin question: every recorded rollout row
equals EXP-0164's unrecorded one and one replay per driver is exact, so no separate twin sample was played.

## 7. Measurement 59.2 (rebuild ruling 62; `train/rb_dagger_offline2.py`, pre-registration d0c244a6)

**Question.** 59.1 left the head flat on held-out loaded worlds without saying why. Four causes, each with its own
response: `gap` (a fit tracks the training worlds cell by cell but not other worlds of the same family), `trunk` (s2's
frozen trunk read by a linear head is the limit; fit end to end), `timing` (the need is learnt but not the cycle of the
teacher's batch), `plan` (the ask is not a function of what a producer sees). Pre-stated reading on the held-out
`ws_loaded` cells under the base stack's and the teacher's driving, line 0.70 of the cell's constant: `gap` if linear M1
tracks in sample by cell on both and is flat held out on one; else `trunk` if arm E tracks at k = 1 on both; else
`timing` at k = 4; else `plan`. Arm E is the next run's student as it would be fitted: ruling 60's v2 student from the
base stack, M1's loss as a deviance through the head's log form, the trunk free. Then ruling 59's closed loop on the
swap's three V worlds decides the next fit's form: E within 3% of the base stack on all three → the v2 student with M1
end to end, else back to the director.

**Checks, all passed before anything was read.** The labels written as the driver table `label_decision` for all 335
rollouts (401,136 producing decisions; sibling dataset `EXP-0164-labels`, verified): record i = producing decision i on
every episode, every record's inputs its producer's recipe inputs, and on the 149,401 teacher-acted decisions the units
equal the recorded command on every one (50,367 toggles gated off by decode, as its rule says). M1 / M2 refitted equal
to 59.1 (biases and every held-out cell). E's start equals the base stack exactly (gates, u and the orderer, maximum
difference 0). All 105,600 prediction rows join exactly one label (keys unique). The closed-loop dataset (`EXP-0164-loop`)
verified, one replay per arm exact, the base stack's units equal EXP-0164's monitor rows. Peak memory 11.1 GB (estimate
11.0).

**Reading: `gap`.** M1 tracks in sample by cell on both reading cells (loss ratio `ws_loaded/base` 0.25,
`ws_loaded/teacher` 0.66) and is flat held out on both (0.85, 0.80). What a linear readout fits on the training worlds'
cells does not carry to the held-out worlds of the same family (ruling 62's `gap`: back to the director with the curves).

| cell (held out unless named) | as run | M1 | M2 | E, k = 1 | E, k = 4 | E asked / labels |
|---|---|---|---|---|---|---|
| `ws_loaded/base`, in sample | 0.69 | **0.25** | 0.01 | 0.14 | | |
| `ws_loaded/teacher`, in sample | 0.84 | **0.66** | 0.73 | 0.63 | | |
| `ws_loaded/base` | 0.98 | 0.85 | 0.93 | **0.59** | 0.49 | 1.02 |
| `ws_loaded/teacher` | 0.83 | 0.80 | 0.87 | **0.79** | 0.85 | 1.09 |
| `ws_loaded/r1`, `r2` | 0.76, 0.84 | 0.79, 0.86 | 0.86, 0.89 | 0.78, 0.82 | | 0.96, 1.07 |
| V (s2-driven) | 0.86 | 0.82 | 0.87 | 0.78 | 0.77 | 0.86 |

Arm E (fitted 4 epochs, played epoch 3, 280 s, no divergence) tracks on the base-driven loaded cell (0.59, windows 0.53 /
0.49 / 0.50 at k = 2 / 4 / 8) but not on the teacher-driven one (0.79, then 0.85 to 0.86): fitting the trunk end to end
with a mean-seeking loss helps where the base stack drives and not on the teacher's own states. The deviance ratios
(reported, never deciding) fall with the window on both cells (base 0.48 → 0.17, teacher 0.65 → 0.33). At the played
epoch 45.7% of the zero-label rows and 0.9% of the positive-label rows sit beyond u's clamp (none at the start).

**Closed loop: `to_director`.** Units against the base stack (V calm-003 / 007 / 020):

| arm | calm-003 | calm-007 | calm-020 |
|---|---|---|---|
| (c) s2's gates and orderer, the base stack's quantities | −2.1% | +1.4% | +1.4% |
| s2 + M1's head | −23% | −0.5% | −40% |
| s2 + M2's head | −28% | −4.5% | −48% |
| E | −19.5% | −5.7% | −46% |

No arm with a fitted replenish head comes within 3% of the base stack on all three worlds; only (c), the base stack's
own quantities, does. The present teacher's EXP-0160 units on these world-episodes: 3,907 / 9,487 / 6,672 (base 3,628 /
8,810 / 6,249).

**Why the closed loop fails (rebuild ruling 64, read by the director from the events and `ask_rows`).**
- **From the loop's events** (`eval/events/analyses/replenish_by_tier.sql` over `EXP-0164-loop`; replenishment orders
  resolved within the episode). On calm-020 E's **intermediate tier** asks 4,038 raw-input units against the base
  stack's 8,772 (the present teacher 7,478 in its own play under variant A, EXP-0166). From the second quarter E asks
  about 1,000 a quarter (967 / 983 / 1,038) against the base stack's 2,400 to 2,600 (2,622 / 2,425 / 2,111 from the
  first quarter's 1,614). The **final tier** then gets 40% of its input units delivered (base 68%, teacher 91%): its
  suppliers have no inputs. Stock per producer 17.9 units against 46.2, consumer fill 0.46 against 0.85 (the director's
  scratch query `loop_cause_ruling64.py`). No fund cause (asks granted nothing 0.0%) and no difference in investments
  placed. calm-003 the same shape: the intermediate tier 3,824 against 4,781, the final tier 49% delivered against 66%.
- **From `ask_rows`**: the level carries to held-out T worlds (E's series means against the labels' correlate 0.89 to
  0.96 on the loaded held-out cells, slope 0.83 to 1.05) but the timing does not (within a series 0.36 to 0.55); on
  the teacher- and student-driven training cells E is at 0.62 to 0.64 of the constant in sample, so the batches are not
  fitted on the training worlds either. **Labels above one `max_replenish` hold 43 to 63% of the label units on the
  held-out T cells and 59 to 90% for the intermediate tier on V; E returns 0.25 to 0.55 of those units in every cell.**
- **Cause (ruling 64):** the teacher buys raw inputs in batches several times the old action unit, at cycles its
  program over all producers picks; a head that sees one producer returns the conditional mean, less than half of each
  batch. On the loaded V worlds the batches are most of the units, so the intermediate tier's totals fall short and
  nothing in the student's rule pulls a low stock back up. The loss form, the trunk, the start and the window are each
  ruled out as sufficient. The next step is two play-only checks (ruling 64), no fit.

**Run.** ccx23 179574046 at d9dcaec0 (frozen at 6784adc2): job 1,089 s, exit 0; worker life **1.493** vCPU-h → stage 3
(allowance 4.0). Kept outside git: the records at `/srv/research/dagger-records/EXP-0164/off2/`, the datasets at
`/srv/research/event-data/EXP-0164-labels` and `/srv/research/event-data/EXP-0164-loop` (both verify MATCH there); in
`artifacts/offline2/`: `offline2.json`, `ask_rows.parquet` (the keyed predictions), both manifests, the fitted models
(`models/m1_m2.npz`, `models/e.pt`), sizes, exits and logs.

## Conclusions

- **Stage 3b as run does not improve on the base stack; its students are worse** at 12 in both cells, with the
  full-order share, working capacity and worst fill down. **Cause (DIAGNOSTICS 65): the replenish head.** Its response
  to the teacher's ask is flat (why is open, part 6), and its near-absolute loss on a zero-inflated, right-skewed label settles on the
  median, so it asks ~45% of the teacher's input units; swapping in the base stack's replenish quantities alone brings
  s2 level with the base stack. No fix or new arm is built here; the response is the director's.
- **Where it starts (part 5):** the student entering the first fit is already far under the base stack: its
  replenish head starts at a constant, and the normaliser refit with the capped fold changes the gates (15–32% fewer
  units with the gates alone). The fit repairs the gates and learns the teacher's routing (the base orderer scores 3.55
  on the teacher's labels, the fitted orderers 0.69–0.80); the quantities stay short.
- **The offline measurement (part 6) reads `family`:** the head is flat on held-out loaded worlds under every driver,
  the base stack's and the teacher's included (2–24% below the cell's constant); a mean-seeking loss (M1) or a hurdle
  (M2) fixes the totals (asked / labels about 1) but not the response. Whether the trunk, the batch timing of the
  teacher's asks or the observation is short is not shown (rebuild ruling 62); measurement 59.2 decides.
- **Measurement 59.2 (part 7) reads `gap`:** a linear readout of s2's trunk tracks the training worlds' loaded cells
  cell by cell (0.25, 0.66) and is flat on the held-out loaded worlds (0.85, 0.80). The v2 student fitted end to end
  with M1's loss tracks the base-driven held-out cell (0.59) but not the teacher-driven one (0.79). In closed loop no
  fitted replenish head comes within 3% of the base stack on the swap's three worlds (E −6% to −46%); the next fit's
  form goes back to the director.
- **The present teacher is level with the base stack on V at 12** (+1,298, SE 518): a student of this teacher has
  almost nothing to gain on V. Stage 3b needs the stronger teacher, which waits on the fund signal (rebuild rulings
  57–58).
