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

**The cause, two parts.** (i) **The inputs do not carry the teacher's ask** (flat response, corr 0.41–0.47, loss
barely below a constant). (ii) **The loss settles on the median:** Huber with δ 0.1 on u is an absolute error for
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

## Conclusions

- **Stage 3b as run does not improve on the base stack; its students are worse** at 12 in both cells, with the
  full-order share, working capacity and worst fill down. **Cause (DIAGNOSTICS 65): the replenish head.** Its inputs
  do not carry the teacher's ask, and its near-absolute loss on a zero-inflated, right-skewed label settles on the
  median, so it asks ~45% of the teacher's input units; swapping in the base stack's replenish quantities alone brings
  s2 level with the base stack. No fix or new arm is built here; the response is the director's.
- **Where it starts (part 5):** the student entering the first fit is already far under the base stack: its
  replenish head starts at a constant, and the normaliser refit with the capped fold changes the gates (15–32% fewer
  units with the gates alone). The fit repairs the gates and learns the teacher's routing (the base orderer scores 3.55
  on the teacher's labels, the fitted orderers 0.69–0.80); the quantities stay short.
- **The present teacher is level with the base stack on V at 12** (+1,298, SE 518): a student of this teacher has
  almost nothing to gain on V. Stage 3b needs the stronger teacher, which waits on the fund signal (rebuild rulings
  57–58).
