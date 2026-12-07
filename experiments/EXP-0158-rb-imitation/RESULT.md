# EXP-0158: stage 1 imitation (rebuild-learned-stack 1.3) — attempts 1–3 stopped at the size step; attempt 4: fit diverged; attempt 5: a healthy fit, not faithful at 12 (the learned accept head lacks the cumulative need its teacher decides on; the stage-1 base is the default-accept stack)

## Attempt 5's accept check (rulings 38, 46): `does_not_hold`; the accept head lacks the quantity its teacher decides on

**Plain English.** The stage-1 student's learned accept head (which bids a producer takes) cost 11–12% of units at 12
producers, while the same students on the default accept turn were level with their teachers. Ruling 38 asked whether
the head's unfitted input normaliser (the audit's C1) was the cause: it refit the turn heads alone on attempt 5's
records, as run (arm A) and with every normaliser fitted (arm B). **The normaliser is not the cause**: fitting it moves
the held-out accept loss by 1–2%. A per-bid diagnostic then found the cause. The teacher's accept label is a simple
rule: take the bids in price order, each while it still fits the capacity the earlier accepted ones leave. That rule
reproduces the label on every bid, but the head's input describes each bid alone (its own need, whether it fits the
whole budget alone), never the need of the higher-priced bids before it. The head is right on 93–96% of bids on loaded
worlds, and its mistakes sit on exactly the bids that fit alone but lose to the bids ahead of them (13–31% wrong there,
against 1–3% elsewhere); those bids are 12–16% of all bids on loaded worlds and almost none on sparse ones. More fitting
cannot find a quantity the input does not carry. **The stage-1 base stack is the default-accept stack** (producer and
orderer heads learned, turns by the domain's default policies): producer and orderer heads faithful at 12 under the
default accept turn; the learned accept head not faithful: its input lacks the capacity left after the higher-priced
bids. It moves to stage 4 with this finding (ruling 46, 5eb06e01).

- **Run:** ccx23 179424236 at 5e028f70 (`rb_prereg_accept_check_v1` `1ac7c559`), after two launches stopped at
  `worker_check` (DIAGNOSTICS 55 and 57: 0.403 and 0.424 vCPU-h); estimate 4.439 vCPU-h, stop 6.658; worker life
  **6.483** (stage 1 billed 36.382 of 40). `job.exit` 4 `line_does_not_hold`; the 42 mode never started (the
  run ended at the line; ruling 44 had cut it in any case). Rows: `artifacts/attempt-5-accept/check/` (`line.json`,
  `fits.json` with the curves, the four models).
- **The line** (pinned): B's held-out accept loss below 0.69 (split) **and** at most 0.8 × A (both stacks).

| stack | A (as run) | B (normalisers fitted) | B / A | harness: A against attempt 5 |
|---|---|---|---|---|
| split | 1.029 | 1.005 | 0.977 | 1.029 / 1.074, exact, within 10% |
| whole | 0.521 | 0.515 | 0.987 | 0.521 / 0.533, exact, within 10% |

  The reading stands on the relative clause. **The 0.69 clause was stated against a per-decision sum:** the accept
  loss is summed over a decision's bids and divided by the number of decisions (`rb_imitation.losses`), so it scales
  with list length (2.5 bids per decision on `sparse_wide`, 13–15 on loaded worlds) and 0.69 (ln 2 per bid) does not
  apply to it. In `fits.json`'s `group_curve`, `t_hard` / `t_rest` are training-sample losses, only the `v_*` groups
  held out.
- **Per bid** (the superviser's diagnostic, arm A's models on the check's groups, offline;
  `openspec/changes/rebuild-learned-stack/notes/1.3-scripts/accept_perbid.py`, about 45 s and 0.3 GB per stack on the
  research VM):

| stack / group | per-bid BCE | a constant's | accuracy | majority's | declined labels | bids / decision | decisions past the slots |
|---|---|---|---|---|---|---|---|
| split, T-hard (train) | 0.084 | 0.456 | 96.3% | 83.0% | 17.0% | 14.9 | 6 of 34,633 |
| split, T-rest (train) | 0.045 | 0.262 | 98.0% | 92.7% | 7.3% | 6.2 | 0 |
| split, V `ws_loaded` (held out) | 0.114 | 0.433 | 95.3% | 84.4% | 15.6% | 12.9 | 0 |
| split, V `sparse_wide` (held out) | 0.002 | 0.009 | 99.9% | 99.9% | 0.1% | 2.5 | 0 |
| whole, T-hard (train) | 0.141 | 0.455 | 93.5% | 83.1% | 16.9% | 5.4 | 0 |
| whole, V `ws_loaded` (held out) | 0.145 | 0.435 | 93.5% | 84.3% | 15.7% | 5.1 | 0 |

  Not the slots (6 decisions past them in all), not overfitting (train ≈ held-out per bid), not underfitting to a
  constant (about 4× below its BCE).
- **The rule and the head's input** (ruling 46): the label is `ProducingAgent.default_turn_decision`
  (`domain/producing_agent.py:523-539`): bids in price order, each accepted while it fits what the earlier accepted
  ones leave. Replayed from each decision's bid rows (one capacity type per producer; the row's log1p need and budget
  inverted), **it reproduces the label on 100.0% of bids in every group, both stacks.** The head's bid row
  (`train/m6_gnn.py:438`, `accept_features`) carries the bid's own need, a "fits alone" flag against the whole new-work
  budget and the budget's total, never the need of the higher-priced bids; rows meet only in one soft attention layer
  (`TurnHeads.accept_out`, `m6_gnn.py:694-699`), which cannot form a price-ordered prefix sum exactly.

| stack / group | "fits alone" reproduces the label | bids decided by the prefix (fit alone, declined) | head wrong on those | head wrong on the rest |
|---|---|---|---|---|
| split, T-hard (train) | 84.1% | 16.0% | 12.6% | 2.0% |
| split, V `ws_loaded` | 85.6% | 14.4% | 18.9% | 2.3% |
| split, V `sparse_wide` | 99.9% | 0.1% | 61% (31 bids) | 0.02% |
| whole, T-hard (train) | 86.2% | 13.8% | 28.1% | 3.1% |
| whole, V `ws_loaded` | 87.6% | 12.4% | 31.1% | 3.0% |

  These are the full pass (every record file of each group). Ruling 46 (5eb06e01) quotes a first pass on one record
  file per group (split only): bids decided by the prefix 18.7–20.9% of loaded groups' bids and the head wrong on 9.5–20.2%
  of them; the full pass gives 12–16% and 13–31% (both stacks). The finding is the same; the numbers here are the full
  pass's.
- **Where the head's wrong bids fall** (false accept = it takes a bid the teacher declines; false decline = the
  reverse; price rank 0 = the highest-priced bid of the decision; wrong share of the rank's bids):

| stack / group | false accepts / false declines (accept share) | ranks 0–4 | ranks 5–14 | ranks 15–63 |
|---|---|---|---|---|
| split, T-hard (train) | 10,433 / 8,731 (54%) | 1.1% (414 / 1,469) | 3.8% (4,218 / 4,343) | 7.0% (5,801 / 2,919) |
| split, V `ws_loaded` | 11,860 / 8,668 (58%) | 1.2% (538 / 1,352) | 5.0% (5,378 / 4,412) | 10.6% (5,944 / 2,904) |
| whole, T-hard (train) | 7,189 / 4,908 (59%) | 4.7% (2,535 / 3,583) | 9.9% (4,103 / 1,244) | 22.8% (551 / 81) |
| whole, V `ws_loaded` | 6,522 / 4,415 (60%) | 4.5% (2,284 / 3,166) | 10.2% (3,379 / 1,181) | 29.2% (859 / 68) |

  The link to units: at the top of the list the mistakes are mostly **false declines** (high-priced bids the teacher
  takes, dropped); deeper in the list they are mostly **false accepts** (bids the higher-priced ones had already left
  no room for, taken), and the error rate grows with the rank, as the missing cumulative need predicts. A false accept
  that cannot be made fails later or displaces work; a false decline loses a paying bid outright.
- **Next (ruling 46):** no further fit of the accept head in stage 1; the stage-1 base is the default-accept stack; the
  learned accept head goes to stage 4, where its form is decided with this finding (the cumulative need of the
  higher-priced bids, or the budget they leave, as an input).

## Attempt 5 (rulings 33–36): a healthy fit, `not_faithful` at 12; the gap is the learned accept head

**Plain English.** Attempt 5 trained the two students again with ruling 33's safeguards (the orderer's offset penalty,
a decaying learning rate, a checkpoint per epoch with the played one chosen on held-out losses, a divergence stop) and
with the 11 T-hard extension worlds in the training set, then played them on V's 24 worlds at 12 producers beside their
teachers. **The training is now healthy**: no divergence stop fired, the orderer's common logit offset fell steadily,
and every head but one improved on held-out data. **Neither student is faithful at 12**: both deliver 11–12% fewer
units than their teacher, with a lower share of orders delivered in full (and, for the whole stack, more deaths). But
the same students played with the **default accept turn** (the auction's own accept and order) instead of their learned
accept head are **level with their teachers**. So the producer and orderer heads copy the teacher faithfully; the loss
sits in the learned accept head, the one head whose held-out loss does not fall. That head reads its inputs through its
own normaliser, which the fit never fitted (the director's implicit-limits audit, C1): it stayed the identity with a
clip at 5, and on V's held-out decisions 55% of bid rows had a clipped input, chiefly the producer's remaining capacity
budget (clipped on 41–51% of bid rows) and the bid's tokens (6–21%). The fix (the normaliser fitted, 9ec7c4f7) came
after this run. Ruling 38's check refits the turn heads alone, with and without the fix, on these records.

- **Run:** timing on a ccx23 (0.562 vCPU-h; the size step refused at the first allowance, ruling 36 raised stage 1 to
  40), the run part on ccx23 179370529 at run commit e9e310cc, pre-registration `8e15240a…`, the timing reused (same pin,
  type, CPU model; the imitation code unchanged since 80c85575); estimate 9.361 vCPU-h, stop 14.041, worker life 9.487
  (stage 1 billed 28.256 of 40). Run rc 0, recompute MATCH. The 42 mode did not start (job.exit 15): no stack reads
  faithful at 12.
- **Reading at 12** (24 V worlds, both replicates; the stack against its own teacher, EXP-0137's rule, 3 SE):

| arm | units vs teacher | full-order share | guards worse |
|---|---|---|---|
| `rb_imit_split` | −524 (SE 168, −11.4%), loses | −0.086, loses | full-order share |
| `rb_imit_split_def` (default accept turn) | −11 (SE 18), level | +0.000, level | none |
| `rb_imit_whole` | −502 (SE 173, −11.8%), level by the 3 SE rule | −0.052, loses | deaths, full-order share |
| `rb_imit_whole_def` | −1 (SE 10), level | −0.001, level | none |

- **The fit (ruling 33's safeguards, `fit.json`):** played epochs 12 (split) and 14 (whole); no divergence stop. The
  median |slot mean logit| fell 0.67 → 0.21 (split) and 0.067 → 0.003 (whole); the largest logit stayed about flat
  (81 → 86, 10 → 15; reported only).
- **Curves** (train / held-out, epoch 1 → 20; T-hard against the rest of T):
  - **split, accept:** train 0.80 → 0.45; held-out 1.12 → 1.14 (flat from epoch 9); T-hard 2.01 → 1.19 against the
    rest 0.40 → 0.27.
  - **whole, accept:** train 0.40 → 0.32; held-out 0.54 → 0.54 (flat from epoch 2).
  - **gates, inputs, priority** fall on held-out (split gates 0.113 → 0.046, inputs 0.009 → 0.004); the orderer's
    held-out loss is about flat (split 0.85 → 0.84, whole 1.40).
  - **Fidelity:** input MAE where the teacher's fraction moved 0.040 / 0.027 (split / whole); orderer top-1 0.82 / 0.94.
- **C1 confirmed on the checkpoints** (attempts 4 and 5, both stacks): the turn heads' normaliser has centre 0 and scale
  1 on every fund, bid and claim column, clip 5, no log1p. On V's held-out records (local, read-only): bid rows with a
  clipped cell 55.5% (split) / 55.3% (whole); column 7 (remaining capacity budget for new work, log1p) clipped on 51% /
  41% of bid rows, column 8 (tokens, log1p) on 6% / 21%, column 0 (price) 1.0% / 2.5%; claim rows 0.1% / 0.3%.
- **Not shown here:** that fitting the normaliser closes the gap. Ruling 38's accept-head check decides it.
- **Records:** attempt 5's records (7.6 GB) and V's held-out records (2.0 GB) are kept on the research VM
  (`artifacts/attempt-5/run/imit/local/`, untracked) for ruling 38.

## Attempt 4 (rulings 25, 27, 28): fit diverged / stack non-functional; not an imitation reading

**Plain English.** Stage 1 trains two student stacks (`rb_imit_split`, `rb_imit_whole`) to copy the hand-written
`k5_rf5x` stacks. Attempt 4 trained them on the 12-producer training worlds and played them on V's 24 worlds at 12
producers beside their teachers. Both read `not_faithful`: the split student delivers 68% fewer units than its teacher
(−3,125 of 4,586, SE 771), with more deaths, more starvation and a 40-point lower full-order share; the whole student
is also far below. **This says nothing yet about whether imitation can work: the training itself blew up.** The
students' orderer losses grew without bound and, through the shared optimiser, froze or wrecked the other heads.

- **Run:** ccx23 178649205, run commit a3c4c5d0, pre-registration `ebb149ab…` (ruling 28: allowances 27 / 32 as launch
  arguments). Timing 10:47–10:53Z, size `run` (estimate 7.75, stop 11.63, room 16.66), run 10:53–12:16Z (rc 0,
  recompute MATCH), the 42 mode not started (no stack faithful at 12; `size42` exit 3, job.exit 15). Worker life
  6.216 vCPU-h; **stage 1 billed 15.99 of 32**.
- **The diagnosis (from `reading.json` `reported.curves`, the per-epoch training and held-out losses, and a local
  per-sample check on the pulled records and checkpoints):**
  - `rb_imit_split`: epoch 1 is normal (orderer 0.79, gates 0.16). In **epoch 2 the orderer loss jumps to 1.6 × 10⁸**
    and grows to 1.6 × 10¹⁹ by epoch 9. From epoch 3 on every other head is **frozen to the third digit** (gates
    0.0838, inputs 0.00586, accept 0.479, priority 0.0703): the gradient is clipped over both networks jointly
    (`clip_grad_norm_` over producer + orderer parameters), so the exploding orderer gradient takes the whole norm.
  - `rb_imit_whole`: the orderer loss sits at 1.37 (epochs 1–5), then **diverges from epoch 6–7** (11, 57, 264 …
    46,000), and the gates loss follows (0.06 → 500–1,070).
  - **The checkpoints' orderer logits are astronomical:** split about −5 × 10²⁶ on every option (differences of
    10²⁰), whole about 9 × 10¹¹; a whole-stack gate logit reaches 33,000. The inputs are bounded (the normaliser
    clamps every column), the largest weights are 50 (split orderer) and 12 (whole producer): the growth compounds
    through the message-passing rounds.
  - **A small store trains normally** (local, 2 records, 3 epochs, 144 steps: orderer 1.22 → 0.35, max logit 34, max
    weight 1.04): the divergence comes later, at the full run's scale (about 3,000 steps per epoch).
  - So the cause named: **the orderer head's logits grow without bound (cross-entropy against near-one-hot split
    labels and soft MWW labels, Adam at lr 3 × 10⁻³, no bound on the logits), and the joint gradient clip lets that
    head take over the whole update.** DIAGNOSTICS 53 has the check and the branches.
- **How the divergence produces the readings (local traces of the checkpoints, one V world at 12, horizon 20, beside
  the teacher):**
  - **`rb_imit_whole` delivers 0 units because it never buys an input.** Its input head outputs exactly 0 on every
    decision checked (60 of 60 sampled training decisions; the teacher's labels are positive on 9%), so the producer
    turn places no input order and no composite is ever made: exactly 0 units in all 96 episodes, its `_def` arm
    (default accept) too, so the accept turn is not the cause. The head's pre-sigmoid logits are −7,800 to −19,000
    (the diverged weights): the sigmoid is exactly 0 in float32 and its gradient is 0, so once there the head can never
    recover. Its routing is not the cause (the decoded producer
    agrees with MWWk's on 553 of 675 order rows), and it keeps investing (266 investments completed in 20 cycles).
  - **`rb_imit_split`'s orderer routes uniformly.** Its logits (about −5 × 10²⁶) are clipped to −B at decode, so every
    one of its 1,456 order rows is all −B, a uniform split, whatever the teacher would do; inputs are bought (1,672
    against 2,374 action units) but only 15 input orders completed against the teacher's 99.
  - **The split orderer's held-out NLL of 10¹⁹ is not a log of zero.** No slot has a masked or zero-probability
    teacher option: the logits are finite and their differences are about 10²⁰, so the log-softmax of the teacher's
    option is about −10¹⁹–10²⁰.
  - **The heads did learn before the divergence:** epoch 1 (split) and epochs 1–5 (whole) are normal on training and
    held-out losses; the split heads then freeze from epoch 3, the whole heads diverge from epoch 6–7.
  - The leftover `models_rb_imit_whole.pt.tmp` was byte-equal to the final checkpoint (an atomic write's temporary
    file pulled before its rename); deleted, not committed.
- **The mechanism, confirmed (ruling 32's per-step check, `artifacts/fit-trace-1/`; ccx13 179336407 at ab743313,
  1.180 vCPU-h, stage 1 now 17.17 of 32).** `notes/1.3-scripts/fit_trace.py` replays the fit exactly (its epoch means
  equal attempt 4's curve to the third digit: split 0.155 / 0.0106 / 0.785 / 0.612 / 0.0873, then orderer 1.63e8;
  whole epochs 1–8 likewise) with a per-step record.
  - **Gradual, not one batch.** Split: the largest |orderer logit| per 1,000 steps grows 390 → 830 → 2,200 → 3,000 →
    6,700 → … → 20,000 → 98,000 → 6.6e14 → 1.8e17; the loss stays at 0.6–1.0 while the logits are already 10³–10⁴ and
    passes 10 only at epoch 2 step 4,108; no non-finite value, one orderer jump flag, after the blow-up. Whole: the
    logits reach 3 × 10⁵ in epoch 3 while the loss sits at 1.37, then 10⁶–10¹⁰; the loss passes 10 at epoch 6 step
    3,916, the gates at epoch 8.
  - **A common offset the loss cannot see.** Cross-entropy over a softmax is unchanged when every option's logit shifts
    by the same amount, so nothing pulls a common drift back. In the checkpoints the spread of a slot's logits is
    2 × 10⁻⁷ of their size (split: |logit| 5.5e26, spread 1.1e20; whole 6.3e11 against 1.3e5): float32's resolution.
    Once the offset is large enough, the options' differences are rounded away and the loss explodes.
  - **(a) The orderer under its own clip: it still diverges** (epoch 2 orderer loss 4.8e7, the same logit curve). The
    joint clip is not what drives the orderer's divergence. It does carry it to the other heads. Before the departure
    the producer's gradients make about 0.7 of the clipped norm (median per half-epoch: split epoch 1–2, whole epochs
    5–6); once the orderer's gradient explodes (whole: 0.15 → 106 → 1.1e4 → 3.5e4 → 7e4 → 1.9e5 across epochs 6–8;
    split: 1e5 in epoch 2's second half) the producer's share falls to 1e-2, then 2e-4 to 5e-5 (whole) and 4e-6
    (split). The producer is then updated by a near-zero clipped gradient: the split heads freeze to the third digit
    from epoch 3, and the whole gates loss rises from 0.03 to 0.09 (epoch 7) and 0.73 (epoch 8's second half), the
    gates' own gradient growing from 0.19 to 3.7 (that Adam's per-parameter scaling makes such tiny steps noisy is
    the plausible link, not measured).
  - **(b) lr 1e-3: no divergence.** The largest logit levels off at 300–400; the orderer loss is 0.78 / 0.75 in epochs
    1 / 2; the other heads train normally.
  - So the cause: **the orderer's logits drift by a common offset under Adam at lr 3 × 10⁻³ (the loss is blind to it),
    until float32 loses their differences; the joint clip then hands the exploding gradient the whole update.** A fix
    has to remove or bound the common offset (centred or bounded logits) or slow it (a lower learning rate); a
    separate clip alone does not.
  - Reported: the whole orderer's training loss is flat at 1.37 in epochs 1–5 (soft MWW labels: part of it is their
    entropy; not decided here). The accept head's held-out loss is far above its training loss even before the
    divergence (split 1.17 against 0.48, whole 0.56 against 0.29): T is mostly easy worlds, V at 12 hard ones (the
    director's note, no action).
- **Not yet decided (the director's):** the fix (a separate optimiser and clip per network or head, a bound on the
  orderer's logits, weight decay or a lower orderer learning rate, label smoothing on the split labels) and whether a
  discriminating fit (the same full-size fit with the orderer loss detached, and the orderer alone with its own clip)
  runs on a worker first. The fit is fingerprinted: a fix refreezes the pre-registration.
- **Reported numbers (never deciding, and not meaningful while the fit diverges):** orderer top-1 agreement on held-out
  slots 0.60 (split) / 0.51 (whole); input head error 0.066 / 0.357 after buy-ahead moves; held stock −68% / about
  −98% against the teacher.

- **How the whole stack's orderer plays (ruling 33's note).** Its teacher (`mww_keyed`) draws a producer with
  weights by makeable quantity. The student (`rb_imitation.policies`, `decode == WHOLE`) does the same, not an argmax:
  it turns its logits into weights (`exp(z − max z)`) and draws one producer by `inverse_cdf` with MWWk's own keyed
  uniform (`keyed_uniform(key, agent, cycle, k)`), then routes the whole order there. With attempt 4's diverged logits
  (spread 1.3 × 10⁵ on a slot) the weights are one-hot, so its draw was in effect an argmax.

**Files** (`artifacts/attempt-4/`): `host.json`, `stamps`, `job.exit`, the logs, `imit/{reading.json, RESULT.md,
fit.json, run.json, sizes.json, timing.json, monitor_rows.jsonl, models_*.pt, *.exit}`. Not committed: the records
`imit/local/` (8.4 GB, regenerable by the same run) and a stray `models_rb_imit_whole.pt.tmp` (an unfinished atomic
write; the final checkpoint matches `fit.json`'s SHA-256).

## Attempts 2 and 3 (rulings 25, 27): stopped at the size step

- **Attempt 2** (ccx23, 09:01–09:08Z 2026-12-02): estimate 10.48, stop 15.73 against 18 − 8.52 billed: `run: false`.
  The size model blended the 42-producer jobs' compute rates into the 12 classes and counted the parent's memory
  twice; both fixed before attempt 3.
- **Attempt 3** (ccx23 178644382, 10:11–10:21Z): estimate 9.68, stop 14.51 against 18 − 9.28 = 8.72: `run: false`,
  `reason` null (a defect, fixed by ruling 28 with the allowances as launch arguments). Worker life 0.845.
- Their timing artifacts are in `artifacts/attempt-2/`, `artifacts/attempt-3/` (records `imit/local/` not
  committed).

## Attempt 1

**Plain English.** Stage 1 trains two networks to imitate the hand-written `k5_rf5x` stacks. Before the run, a timing
step on one worker measures what each kind of job costs and a size step decides whether the whole run fits the
budget. This attempt stopped at the size step: training was far too slow and needed far too much memory. Nothing was
trained and no reading exists.

- **What was measured** (ccx23 178596964, AMD EPYC-Milan, 4 workers under load, run commit 9910de2f, pre-registration
  `rb_prereg_imitation_v1` 0b3bed276778): job prices per class; decisions per record job (12 producers: 3,559
  `sparse_wide`, 5,283 `ws_loaded`; 42: 12,958 / 26,348 / 25,145), 1.5–2× the old producers × cycles × 3 bound;
  training 1.81 ms per decision and epoch; 27 KB per decision held in the parent.
- **Why it stopped:** the full plan has 4.45 M decisions; the fit ran one network forward per decision (a Python loop)
  and held a stack's samples in the parent, so it needed ~45 h of serial training and a 62 GB parent. No type within
  the load width holds that; the size rule raised instead of returning `run: false`, so the job ended with exit 7
  (size) rather than 3.
- **Fixed in 08637987..bd33b05a** (the superviser's option (a), checked): one forward per minibatch and kind (13–14×
  faster; per-step losses and gradients equal to the loop within 1e-6), the records read by random access with the
  old global minibatch order (bit-equal to holding them in memory), the stacks' fits in parallel processes, edge index
  arrays in the records, `run: false` = exit 3. The pre-registration is refrozen (5b9f54a0a69a); the new estimate still
  exceeds stage 1's remainder and is with the director.
- **Cost:** worker life 0.826 vCPU-h; stage 1 now 7.93 of 15.

**Files** (`artifacts/`): `host.json`, `stamps`, `job.exit`, `worker_check.log`, `timing.log`, `size.log`;
`imit/timing.json` (the measures), `imit/monitor_rows.jsonl` (the timing's teacher monitor rows),
`imit/local/timing_models_*.pt` (the one-epoch timing fits), `imit/{timing,size}.exit`. Not committed: the timing's
records `imit/local/rec/*.pkl` (1.3 GB, the old whole-job pickle format, replaced by bd33b05a's per-decision format;
kept on the research VM, regenerable by a timing step).

## For the director's ruling 25 (from this attempt's records and local runs; no worker)

**Decision shares** (this timing's records, one T world per size × family, first episode, both stacks; a routing
decision counts only when one of the ordering agent's slots has more than one eligible producer):

| size | family | producer | orderer | accept | orderer share |
|---|---|---|---|---|---|
| 12 | sparse_wide | 2,400 | 2,917 | 1,568 | 42.4% |
| 12 | ws_loaded | 2,400 | 5,822 | 2,084 | 56.5% |
| 42 | sparse_wide | 8,400 | 10,622 | 6,135 | 42.2% |
| 42 | ws_loaded | 8,400 | 35,718 | 7,358 | 69.4% |
| 42 | ws_wide | 8,400 | 29,694 | 6,363 | 66.8% |

Weighted by the full plan's record jobs: routing is 53.0% of the decisions at 12 producers and 62.8% at 42.

**Batched against per-sample fit on the dry worlds** (`--dry-run`, horizon 12, 1 T world, 2 V worlds, 5 epochs, same
records and seeds; learned monitor rows, 32 per variant; the teacher's 16 rows equal everywhere):

| comparison | rows identical (units, dead, fill) | mean abs units diff | mean rel |
|---|---|---|---|
| batched vs per-sample loop | 0 / 32 | 9.2 | 0.139 |
| loop with each minibatch reversed vs loop | 14 / 32 | 5.2 | 0.044 |
| loop with one weight + 1 ulp vs loop | 25 / 32 | 1.3 | 0.027 |

No deaths in any variant; mean learned units 87.5 (batched), 81.5 (loop), 86.4 (reversed), 80.8 (+1 ulp).

**What this shows, plainly.** On these barely trained dry networks the batched fit's monitor rows diverge from the
per-sample loop's about 3× more than the two float controls diverge from it (mean |units diff| 9.2 against 5.2 and
1.3; no batched row identical, against 14 and 25 of 32). They are not equal. What is shown is narrower:
- per step, on every branch the equivalence test covers (claims, a view without bids, a view without input rows, a
  single-eligible slot), the batched loss is within 1e-6 relative of the loop's and the whole gradient within 1e-6
  relative (L2); measured 2.1e-7 against the loop, where reversing the loop's sum order alone gives 1.1e-7;
- reading the records by random access gives the in-memory fit bit for bit (3 files, 3 epochs).

The director accepted this as engineering equality (2026-12-02); no further control is run.
