# EXP-0158: stage 1 imitation, attempt 1 (rebuild-learned-stack 1.3) — stopped at the size step, not a reading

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
