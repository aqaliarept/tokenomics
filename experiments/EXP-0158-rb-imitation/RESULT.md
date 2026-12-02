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
