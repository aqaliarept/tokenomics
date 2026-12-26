# Sizing

- **Local budget** (probed 2026-12-01): 2 cores, about 3.8 GB RAM, `/tmp` a 1.9 GB tmpfs (use `/var/tmp`). Code
  tasks: ≤ 1 core, ≤ 1.5 GB, targeted tests and horizon-12 dry runs only. Anything over ~2 min runs on a worker.
- **Tranche RB = 150 vCPU-h** (the director's decision, 2026-12-01). Per stage, estimates before any timing
  (design.md D5): stage 1 15, stage 2 15, stage 3 50, stage 4 40, stage 5 15; 15 unassigned.
- **After ruling 25** (2026-12-02): stage 1 15 → **18** (its 1.3 run's stop must fit 18 − 7.93 billed = 10.07); stage
  4 40 → **15** (the ceiling put about 3% of the room in the accept turn: the signal check and one pilot); the 25
  freed and stage 1's 3 net 22 into the unassigned reserve, **5.127 → 27.127**; stages 2, 3, 5 unchanged; RB stays 150.
  1.3 trains on T's 12-producer worlds only (train@42 = 0) and monitors V at 12 (both replicates) and at 42 (one).
- **After ruling 27** (2026-12-02): stage 1 18 → **20** (reserve 27.127 → **25.127**). The main run (V at 12 only)
  still fits its stop under 18 (18 − 8.56 billed = 9.44 less its timing); the 2 added cover only the 42 monitor,
  the pinned second mode (V at 42, replicate 0, on the main run's checkpoints, the stacks faithful at 12 only),
  which plays on the main run's worker when its stop fits 20 less what is billed. The worker's guard is 20 − 8.56 =
  11.44.
- **After ruling 28** (a16e4f49, 2026-12-02; EXP-0158 attempt 3 stopped at the size step: stop 14.51 > 18 − 9.28):
  stage 1 20 → **32** (reserve 25.127 → **13.127**); the method unchanged (both stacks, 20 epochs, both replicates
  at 12, no subsampling, one thread per fit). The main run's stop must fit **27 − billed**, the 42 mode's **32 −
  billed**; stage 1 is billed 9.41 before attempt 4 (8.56 + attempt 3's timing worker, 0.845). The allowances are
  **launch arguments** (`--allowance-vcpu-h` to `size` / `size42`, recorded in sizes.json / sizes42.json / run.json),
  out of the frozen pre-registration (which pins the size rule's form: estimate from the timing, stop 1.5 ×, cuts
  and floors); a missing one is refused. Attempt 4's worker guard is 32 − 9.41 = 22.59 (the watchdog's 22.39).
  Unspent allowance returns to the reserve when stage 1 closes.
- **After ruling 33** (5409f04d, 2026-12-07; EXP-0158 attempt 4's fit diverged, attempt 4 6.216 and ruling 32's fit
  trace 1.180 vCPU-h): stage 1 32 → **35** (reserve 13.127 → **10.127**). Launch arguments: `--allowance-vcpu-h 30`
  for the main run, `35` for the 42 mode. Stage 1 is billed **17.17** before attempt 5, so its worker's guard is
  35 − 17.17 = **17.83** (the watchdog's 17.63).
- **After ruling 36** (2026-12-07; attempt 5's size step refused: estimate 9.361, stop 14.041 > room 12.344 = 30 −
  17.656; its timing worker 0.562 vCPU-h): stage 1 35 → **40**, taken from stage 3 (50 → **45**); the reserve stays
  10.127. Launch arguments: `--allowance-vcpu-h 33.5` for the main run, `39.5` for the 42 mode. Stage 1 is billed
  **17.73** (17.17 + 0.562) before attempt 5's run part, which reuses attempt 5's timing (pin `8e15240a`, ccx23, the
  imitation code unchanged since 80c85575) and re-sizes with billed = 17.73 + its worker's life; guard 39.5 − 17.73 =
  **21.77** (the watchdog's 21.57).
- **The suite's ledger workers, booked by the change whose commit they played** (the superviser, 2026-12-07; small
  ccx23 workers, `scripts/suite/small_worker.sh run`): attempt 5 → **stage 1**: 9cd1970f 0.356 (superseded by the stop
  change before it merged), 20a007c2 0.347, 0c47e960 0.336 = **1.039**; rulings 34 / 35 and 3.2 → **stage 3**: 60144a13
  0.345, c5b32c05 0.355 = **0.700**. Stage 1 is then billed **18.769** with attempt 5's run part still to add; its run
  part was sized and guarded on 17.73 (before this booking), so its room is 1.039 vCPU-h smaller than its guard says
  (39.5 − 18.769 = 20.731 against the guard 21.77). The director may adjust.
- **EXP-0158 attempt 5's run part** (server 179370529, ccx23, run commit e9e310cc; run rc 0, recompute MATCH, the 42
  mode not started: no stack faithful at 12): life **9.487** vCPU-h (the watchdog's final life at deletion, 12:03:45Z;
  9.393 was its life at the exit marker) → **stage 1** billed 18.769 + 9.487 = **28.256** of its 40.
- **EXP-0159 attempt 4** (rebuild ruling 37) → **stage 3** (the superviser, 2026-12-07): estimate about 3.0 vCPU-h on a
  ccx23, guard **4.5**, watchdog 4.3.
- **The suite's ledger worker at 80dbb9ec** (ruling 37's build and its review fix): 0.974 vCPU-h → **stage 3** (the
  superviser). The ledger worker for ruling 38's check (at cae4adf6): 0.201 vCPU-h → **stage 1** (billed **28.457**).
- **EXP-0159 attempt 4** ran: worker life **2.350** vCPU-h → stage 3.
- **The ledger worker for the accept check** (at 0aa95591, 6 files): 0.327 vCPU-h → **stage 1** (billed **28.784**).
- **The accept check's first launch** (server 179409110, stopped at `worker_check`, DIAGNOSTICS 55): 0.403 vCPU-h →
  **stage 1** (the superviser; billed **29.187**). The clean ledger worker at 2221bc09 (6 files; the 9d8cab6a attempt
  was stopped in its pin step, no server): 0.288 vCPU-h → **stage 1** (billed **29.475**); the relaunch's guard
  40 − 29.475 = **10.525**. That relaunch (server 179420406, 12159260) refused at `worker_check` (DIAGNOSTICS 57: a VM
  commit between its pin and its setup): 0.424 vCPU-h → **stage 1** (billed **29.899**); the next relaunch's guard
  40 − 29.899 = **10.101**.
- **Ruling 38's accept-head check ran** (server 179424236 at 5e028f70): worker life **6.483** vCPU-h → **stage 1**
  (billed **36.382** of 40); `does_not_hold`, the 42 mode never started (EXP-0158's attempt-5 accept section). The
  per-bid diagnostic (ruling 46) ran on the research VM, no worker.
- **The teacher read (3.2)** → **stage 3** (rulings 39, 41): the ledger worker at c5d78e51 (`test_rb_teacher_read.py`)
  0.225 vCPU-h. Stage 3 billed before the read: EXP-0159 attempts 1 0.342, 2 3.405, ceiling-1 0.632, 3 3.372, 4 2.350;
  ledger workers 0.700 + 0.974 + 0.225 = **12.000** of its 45. The read launches on a ccx13 (`launch_read.sh`), its
  size step on allowance 12.000 + 7.8 = **19.8** with billed = 12.000 + its worker's life, so it refuses when its stop
  plus the worker's life would pass the watchdog; guard **8** (the superviser's stop authority), watchdog 7.8 (the
  run's own stop is sizes.json's, 1.5 × the timing's estimate).
- **The unconditional full at 2ea4ac67** (the selector fix, the slot-count setting, ruling 43's member; ccx23 179429127):
  **0.994** vCPU-h → **stage 3** (billed **12.994**). 154 files passed, `test_buyahead` failed (the new wrapper not
  excluded; fixed 93ba290a, played on the VM; ledger 488bdc1c). Ruling 43 / 44's combined worker (the upgrade refusal
  check + the slot timing play) → stage 3, guard 3: ran on ccx23 179437294 at 4e6f029a, worker life **0.796** (stage 3
  billed **13.790**; EXP-0161). The ledger worker at f02edc14 (the 3.2 refreeze; ccx23 179439567): **0.322** → stage 3
  (billed **14.112**); `test_rb_teacher_read` at 112f2d5a+ played on the VM. 3.2 launches on a ccx13 with STAGE3_BASE
  14.112 and GUARD 8.
- **Stage B's ledger worker** (at 03f51735, 9 files; ccx23 179452713): **0.338** → stage 3 (billed **14.450**, before 3.2's
  worker). Stage B's read on T (`notes/stage-b-scripts/`, EXP-0162) → stage 3: estimate about 2,400 CPU-s, about 1 vCPU-h
  on a ccx23; GUARD 3.
  The ledger worker at 80b06f4a (the upgrade-decay fix): **0.288** → stage 3 (billed **14.738**, before 3.2's
  worker). The ledger worker at f456c296: **0.293** → stage 3 (billed **15.031**).
- **3.2 ran** (EXP-0160, ccx13 179450916 at 153266e0): worker life **2.571** → stage 3; the run hit its stop
  (`run_stop`, rc 124) with the 12-producer cells complete and 34 of 310 jobs missing, all at 42 (the timing priced
  each 42 class from one light world-episode: the 42 / V teacher at 85 s, measured up to 891 s). The ledger worker at
  ba69f006 failed in setup (DIAGNOSTICS 60, server 179456146): about **0.108** → stage 3. Stage 3 billed **17.710**. The ledger worker at 993950bb (9 files; ccx23 179460578): **0.306** → stage 3 (billed
  **18.016**). Stage B's first launch (at 9e1029c1, ccx23 179461846) never got past
  readiness: the launcher matched the Tailscale hostname case-sensitively and Tailscale lowercases it (`worker-rbB-…` →
  `worker-rbb-…`); deleted after 10.2 min, nothing ran: **0.679** → stage 3 (billed **18.695**). Stage B ran at 057c9e56 (ccx23 179463758; EXP-0162): invest
  and its recompute complete (MATCH), `C_all` 6 of 7 worlds within its 300 s stop (`shocked-258` unsolved, `fin 11`);
  worker life **1.163** → stage 3 (billed **19.858**). The ledger worker at 1ff4adf4 (ruling 50, 9 files; ccx23 179467847): **0.308** → stage 3
  (billed **20.166**, before the 3.2 resume's worker). **3.2's resume** (EXP-0160, ccx13 179466207 at 153266e0, the 34 missing 42-producer jobs,
  stop 4,055 s): rc 0 in 2,273 s, recompute MATCH, reading `valid` / `teacher_level` / `secondary_rule`; worker life
  **1.420** → stage 3 (billed **21.586**). **EXP-0162 attempt 2** (ruling 50; ccx23 179470864 at c0f9a144, estimate 4,861 CPU-s, stop
  1,823 s): invest2 rc 0 in 550 s, recompute MATCH, reading `ahead`; worker life **0.864** → stage 3 (billed **22.450**). The ledger worker at 1b2097d1 (rulings 51 / 52: the off-plan accept, DAgger's
  core, the student; 3 files, 18 tests, the 42 neutrality replay included; ccx23 179473223): **0.223** → stage 3 (billed
  **22.673**). The ledger worker at cb506da5 (ruling 53's V read, 1 file; ccx23): **.171** → stage 3 (billed **22.844**). **EXP-0163** (ruling 53, the stage-B teacher's V read; ccx23 179475331 at 58ef93a4, estimate 5.06,
  stop 6,613 s): run rc 0 in 3,440 s, recompute MATCH, labeller `present`; worker life **4.065** → stage 3 (billed **26.909**). **EXP-0164** (DAgger 3b, ruling 54 plan C; ccx23 179482370 at 31c8eda5,
  measured estimate 8.933, stop 11,842 s, GUARD 17): rounds 0-2 rc 0 in 4,203 s, recompute MATCH, reading `short`, round 3
  not due (closure undefined); worker life **5.080** → stage 3 (billed **31.989**).
  **59.1, the offline measurement** (rebuild ruling 59 as amended; ccx23 179536998 at 2b4e18e9, pre-registration
  f1ad922e, allowance 6.1, GUARD 6): the regeneration complete (335 rollouts, records and the event dataset kept), then
  killed (rc 137) in the checks phase on memory; worker life **2.090** → stage 3 (billed **34.079**). Amendment 1
  (d1c57f5f) resumes it on the kept data: the first resume (ccx23 at e4728dc3) stopped at its own input check on three
  half-written `.pkl.tmp` copies a periodic pull had caught (DIAGNOSTICS 60), worker life **0.324**; the second (ccx23
  179547156 at e4728dc3, GUARD 3.7) rc 0 in 557 s, valid, reading `family`, peak resident memory 12.6 GB; worker life
  **0.956** → stage 3 (billed **35.359**; 59.1 in all **3.370** of its 6.1).
- **Stage 2's unspent 6.55 → stage 3 (rebuild ruling 62, the director, 2026-12-08):** stage 3 = 51.55, billed 35.359, room
  16.19; of it measurement 59.2's allowance 4.0 (stop 1.5 × its measured estimate), and at least 12 stays for the one
  DAgger run under the final fund signal.
  Booked against it: the ledger worker at 58f142af (59.2's code and the batch query, 77 files; ccx23 179567626):
  **0.857** → stage 3 (billed **36.216**, room 15.33).
  The ledger worker at 6784adc2 (59.2's freeze, 8 files; ccx23 179572463): **0.246** → stage 3 (billed **36.462**, room
  15.09).
  **59.2 ran** (ccx23 179574046 at d9dcaec0, estimate 1.993, GUARD 2.99): job 1,089 s, valid, reading `gap`, closed loop
  `to_director`; worker life **1.493** → stage 3 (billed **37.955**, room 13.60).
  **EXP-0168** (rebuild ruling 64, the play-only checks; allowance 2.5 from stage 3): its ledger played on the VM (2
  files, 73 s), no worker; launched with the billed base 37.955 and GUARD 2.5 (the allowance as backstop; the run's own
  size, on its worker after the timing step, refuses above 2.5).
  **EXP-0168 ran** (ccx23 179582919 at c0a28b14; timed estimate 1.046, guard 1.57, in-run stop 1,148 s): run 540 s,
  valid, check 1 `level_range`, check 2 `labeller_level`; worker life **0.907** → stage 3 (billed **38.862**, room 12.69).
  **EXP-0169** (rebuild rulings 65-66, DAgger with the level labeller; stage 3, room 12.69): its ledger played on the VM (2
  files, 90 s), no worker; size estimate 7.36, guard 11.04, stop 9,614 s; launched with the billed base 38.862 and GUARD
  11.04; a third round, if due, sized apart.
  **EXP-0169 ran** (ccx23 179590823 at 75833f52; stop 9,614 s): run 2,182 s, exit 3, valid stop at phase 1 (`gate_fails`),
  recompute MATCH; phase 2 not played; worker life **2.657** → stage 3 (billed **41.519**, room 10.03).
  The ledger worker at 5c3ec48d (EXP-0169's level probe and `level_from_asks.sql`, 84 files; ccx23 179599794): **0.855**
  → stage 3 (billed **42.374**, room 9.18). **EXP-0169's level probe** (ruling 67 and the director's additions; arms own /
  swap / reactive, the probe with the labeller, the offline readings): allowance 1.0 from stage 3, estimate ~0.6,
  GUARD 1.0, watchdog 0.8, in-run stop 450 s; launched with the billed base 42.374.
  **The level probe ran** (ccx23 179601840 at ce225542): job 255 s, rc 0, valid; worker life **0.495** → stage 3 (billed
  **42.869**, room 8.68).
  **EXP-0169's amendment** (rebuild ruling 68, `rb_prereg_dagger_level_amend_v1` 76d6e08a at db09335d): its ledger
  worker (16 files; ccx23 179606029): **0.297** → stage 3 (billed **43.166**, room 8.383); size (DIAGNOSTICS 61, the V
  read unlabelled) estimate 5.04, guard 7.55, inside the room, all three students read; launched with the billed base
  43.166 and GUARD 7.55 (the worker's size step decides the stop).
  **The amendment ran** (ccx23 179607212 at abcb0e6c): gate 279 s, valid stop `gate_fails` (rc 3), recompute MATCH; worker
  life **0.592** → stage 3 (billed **43.758**, room 7.79).
  **EXP-0169's amendment 2** (rebuild ruling 69, `rb_prereg_dagger_level_amend2_v1` 8d0e7336 at 0c6d9fe7): its ledger
  played on the VM (1 file, 9 s), no worker; size (DIAGNOSTICS 61, the fits at the own-state ratio 1.07) estimate 4.62,
  guard 6.92, inside stage 3's 7.79, no reserve; launched with the billed base 43.758 and GUARD 6.92.
  **Amendment 2 ran** (ccx23 179610984 at b4ac5be5): 45 min, rc 0, valid, recompute MATCH; worker life **3.281** →
  stage 3 (billed **47.039**, room 4.51).
  **EXP-0170** (rebuild ruling 70, the transfer read at 42; `rb_prereg_transfer42_v1` f5feb8ce at df1bd2cd; allowance
  2.5 from stage 3): its ledger played on the VM (1 file), no worker; size (DIAGNOSTICS 61, measured prices) estimate
  1.21, guard 1.81 inside 2.5, events recorded; launched with GUARD 1.81.
  **EXP-0170 ran** (ccx23 179619029 at 4a4322d4): 9 min, rc 0, valid, recompute MATCH; worker life **0.830** → stage 3
  (billed **47.869**, room 3.68).
  **EXP-0171** (rebuild ruling 71 and the director's `neutral` arm; `rb_prereg_expansion42_v1` ff73354c at aaee5ddb;
  allowance 1.6 from stage 3): its ledger worker (88 files at 1a507327; ccx23 179622675; one test needed an input outside
  git and was made self-contained, then played on the VM): **0.921** → stage 3 (billed **48.790**, room 2.76); size
  estimate 1.063, guard 1.595 inside 1.6; launched with GUARD 1.6.
  **EXP-0171 ran** (ccx23 179624986 at 0b0bbfa8): 10 min, rc 0, valid, recompute MATCH; worker life **0.902** → stage 3
  (billed **49.692**, room 1.86).
  **Stage 4 → stage 3 (rebuild ruling 72):** stage 4's room of 7.30 moves into stage 3 (stage 4 billed 7.704, room 0;
  stage 3 billed 49.692, room **9.16**).
  **Stage 1 → stage 3 (rebuild ruling 72 as settled at eb5b99e4):** stage 1 closes with **3.618** unspent (billed 36.382
  of 40, the last booking ruling 38's accept check); it moves into stage 3 (room 9.16 + 3.618 = **12.778**); the reserve
  untouched. **EXP-0172** (ruling 72, option (a); DAgger at 42, `rb_prereg_dagger_42_v1`): allowance **12.5** from stage
  3; round A cut 16 → 14 → 12 world-episodes when the worker's timed guard passes it, under 12 no run.
  **EXP-0172 v1 ran** (ccx23 179632810 at 4489c59f, size estimate 5.658, guard 8.486, stop 7,248 s): round A and the
  fit complete, then `invalid` at 23:12Z on a bug in the driver's 12-producer counts check (round A subtracted twice;
  the counts equal `s2`'s); the guard and watchdog had died with the launching background task (DIAGNOSTICS 66), the
  server idled until deleted by hand at 00:30Z: worker life **8.533** → stage 3 (billed **58.225**, room **4.245**).
  **EXP-0172 v2** (`rb_prereg_dagger_42_v2` 0126de3e at e57622f1, the fix and ruling 73; resumes on v1's kept files by
  hash): the gate and the two V reads only, guard inside 4.245. Ledger workers (the registry file an input of 146 test
  files): at 2104b021 (ccx23 179649351, superseded by ruling 73, deleted by hand) **0.222** and at e57622f1 (ccx23
  179650324, rc 0) **1.126** → stage 3 (billed **59.573**, room **2.897**); size-resume estimate 1.518, guard 2.277;
  launched with GUARD 2.897.
  **EXP-0172 v2 ran** (ccx23 179652683 at cbb734ae, foreground, self-check passed): 582 s, rc 0, recompute MATCH; worker
  life **0.905** → stage 3 (billed **60.478**, room **1.992**).
  **Stage 5 → stage 3 (rebuild ruling 74):** 6.0 of stage 5's 15 (the gate report's, which cannot be written for a
  stack that holds at one size only) moves into stage 3 (room **7.992**); the reserve (3.61) untouched. **EXP-0173**
  (round B, `rb_prereg_dagger_42b_v1`): allowance **7.7** from stage 3 (ruling 74's 7.5 raised by the superviser under
  ruling 36); round A's measured prices, s3's states priced like the reactive driver's (not measured); the cut 16 → 14 → 12.
  Its freeze's ledger worker (ccx23 179656874 at aa1be656, 91 files, rc 0): **0.922** → **the reserve** (the director,
  2026-12-09; the standing rule below); EXP-0173 launched with GUARD 7.992 (stage 3's room).
  **EXP-0173 ran** (ccx23 179659137 at ef06c7d6, foreground, alive check passed): 2,871 s, rc 3 (`stopped:no_convergence`,
  the gate), recompute MATCH; worker life **3.433** → stage 3 (billed **63.911**, room **4.559**).
  **EXP-0174** (rulings 75-76: the stock-net accept arm on `s3` at V-42; `rb_prereg_accept42_v1` b1ee3b09 at 77941da2):
  booked to **stage 5** (6.0 of its 15 moved to stage 3: 9 left), allowance 1.4; size estimate 0.665, guard 0.998.
  **EXP-0174 ran** (ccx23 179668151 at 9808bad6): 356 s, rc 0, recompute MATCH; worker life **0.640** → stage 5
  (billed **0.640** of 9).
- **Check (a) of round B's fit** (ruling 76; `train/rb_fit_check42.py`, no pre-registration: its ledger belongs to the
  run's own stage, the superviser): its ledger worker (ccx23 179670755 at 0e2a65e3, 94 files re-run on the selector's
  ownership shift, DIAGNOSTICS 69; rc 0): **1.064** → stage 3 (billed **64.975**, room **3.495**); the check on a ccx13,
  cap 0.45 (estimate 0.286, guard 0.429).
  **Check (a) ran** (ccx13 179673553 at a9049404): 136 s, rc 0, recompute MATCH, reading `elsewhere`; worker life
  **0.227** → stage 3 (billed **65.202**, room **3.268**).
- **Tranche RB-2 (rebuild ruling 77, the director, 2026-12-09): 40 vCPU-h in total, one ledger from here on; raised to
  60 by rebuild ruling 88 (the director, 2026-12-20, ce10bf17: the arm's read at 42 before the fit adds one read).** It takes
  over the first tranche's leftovers inside the 40: stage 3's room **3.268**, stage 5's **8.360** (9 − 0.640) and the
  reserve's **1.750** (13.378 together). Stages 3 and 5 and the first reserve close here; every later run and ledger
  worker books below. Purpose: a stack that holds at 42 without losing 12, then the gate report. Lines (the director):
  - **Ruling 77's step** (items 3-6: the rule at 12, round C, the fit, the gate and both reads): **10.0**, each item
    sized from measured seconds before its freeze (the superviser may raise it to 12.0 under ruling 36 and tells the
    director; above, to the director with trims, before the freeze).
  - **Reserve** (freeze ledger workers and infrastructure; the standing rule below): **6.0** (the 1.750 carried + 4.25);
    the superviser is told when it falls under 1.5.
  - **Unallocated** until this step is read: **24.0**.
  - **Item 3, EXP-0175** (the stock-net rule at 12, `rb_prereg_accept12_v1`): allowance 0.6 of the step's 10.0, ccx13;
    size estimate 0.310, guard 0.465 (29 plays at `s2`'s measured V-12 seconds × 1.077, the recording at 12).
  - EXP-0175's freeze ledger worker (ccx23 179676441 at 6aa7b50c, 26 files, rc 0, check_rc 0): **0.299** → the reserve.
  - **EXP-0175 ran** (ccx13 179677327 at 18a09121, foreground, alive check passed): 290 s, rc 0, recompute MATCH,
    `accept_at_12`; worker life **0.292** → the step.
  - EXP-0176's freeze ledger worker (ccx23 179681601 at ac13abbe, 27 files, rc 0, check_rc 0): **0.291** → the reserve.
  - **EXP-0176** (round C, items 4-6; `rb_prereg_dagger_42c_v1` 616d7b7d; estimate 6.40, guard 9.60 within 9.708):
    ccx23 179683048 at 5b2f62f8, foreground, alive check passed; run 4,093 s, rc 0, recompute MATCH; worker life
    **4.846** → the step. The re-freeze's ledger ran on the VM (no worker).
  - Ruling 78's record read, its ledger worker (ccx23 179693751 at cfa3a3bc, 97 files, rc 0; the selector's large set,
    DIAGNOSTICS 69's second case): **0.940** → the reserve.
  - Ruling 78's record read ran (ccx13 179696305 at 11c4bcd1, 29 s, rc 0, recompute MATCH): **0.158** → the step.
    EXP-0177's freeze ledger ran on the VM (one file, no worker).
  - **EXP-0177** (the orderer swap, ruling 78; `rb_prereg_orderer_swap42_v1` f86ee58f; allowance 1.5, estimate 0.961,
    guard 1.441): ccx13 179697894 at 9feb7759, run 994 s, rc 0, recompute MATCH; worker life **0.713** → the step.
  - Rulings 79-80's record reads ran on the VM (no vCPU-h).
  - **EXP-0178** (the level arms, ruling 80; `rb_prereg_level_arms42_v1` e0fdfd41; allowance 2.0, estimate 1.089, guard
    1.634): ccx13 179706770 at 11b60fac, run 1,192 s, rc 0, recompute MATCH; worker life **0.810** → the step. Its freeze
    ledger ran on the VM.
  - **The step raised to 10.76 for EXP-0179** (rebuild ruling 81; the superviser's ruling-36 raise of 0.35, then the
    director's yes to 3.94 of room: EXP-0179's measured freeze-time guard 3.936, the relabel pass priced at its measured
    1.07 s per 12-producer file and 3.76 s per 42-producer file): 0.76 from the unallocated (24.0 -> 23.24).
  - **EXP-0179** (ruling 81; `rb_prereg_dagger_42d_v1` 499ec010; estimate 2.649, guard 3.973 within 4.00: the
    director's room 3.94 and the superviser's extension for the measured fit cost): ccx23 179714936 at c17252f2, run
    1,569 s, rc 0, recompute MATCH; worker life **2.023** → the step. Its freeze ledger ran on the VM.
  - **RB-2 billed: 10.372** (step 8.842 of 10.76, left 1.918; reserve 1.530 of 6.0, left 4.470; unallocated 23.24).
  - **EXP-0184** (the start check, ruling 84; `rb_prereg_start_check_v1` edb29e77; the director's allowance 2.7 from
    the unallocated, estimate 2.596, guard 3.89): ccx23 181689275 at ab0cc962, foreground, alive check passed; run 2,114 s,
    rc 0, recompute MATCH; worker life **2.613** → the unallocated (23.24 -> 20.627). Its freeze ledger ran on the VM.
  - **RB-2 billed: 12.985** (step 8.842 of 10.76; reserve 1.530 of 6.0; ruling 84's check 2.613; unallocated 20.627).
  - **EXP-0185** (the fit check, ruling 85; `rb_prereg_fit_check_v1` b3a5426a; the director's allowance 3.0 from the
    unallocated, estimate 2.823, guard 4.23): ccx23 181699579 at a0be7d64, foreground, alive check passed; run 1,744 s,
    rc 0, recompute MATCH; worker life **2.195** → the unallocated (20.627 -> 18.432). Its freeze ledger ran on the VM.
  - **RB-2 billed: 15.180** (step 8.842 of 10.76; reserve 1.530 of 6.0; rulings 84 / 85's checks 2.613 + 2.195;
    unallocated 18.432).
  - EXP-0192's ledger worker (ruling 87's driver with its review fixes, and the 164 files add-gate-v4's archive moved
    under; ccx23 181848922 at 1c3894de, 165 files, rc 0, check complete; standing rule): **1.394** → the reserve (1.530
    -> 2.924 of 6.0, left 3.076). G2 stays closed at 163.037.
  - **RB-2 billed: 16.574** (step 8.842 of 10.76; reserve 2.924 of 6.0; rulings 84 / 85's checks 2.613 + 2.195;
    unallocated 18.432).
  - **EXP-0192** (the buffer check, ruling 87; `notes/5.3.md` db565c50; line 8 from the unallocated, estimate 4.317,
    stop 6.476): ccx33 181852367 at 7a070efb, foreground, alive check passed; run 14 min, rc 0, recompute MATCH;
    worker life **2.535** → the unallocated (18.432 -> 15.897).
  - **RB-2 billed: 19.109** (step 8.842 of 10.76; reserve 2.924 of 6.0; rulings 84 / 85 / 87's checks 2.613 + 2.195 +
    2.535; unallocated 15.897).
  - **Raised to 60** (ruling 88, ce10bf17): unallocated 15.897 -> 35.897; RB-2 billed 19.109 of 60.
  - **EXP-0193** (the development read by reuse of `buf:peak`, ruling 88; `notes/5.7.md` 0c70bd37; allowance 12 from
    the unallocated, estimate 7.149, stop 10.724): ccx33 181860153 at 48dffd4e, foreground, alive check passed; run
    40 min, rc 0, recompute MATCH; worker life **6.177** -> the unallocated (35.897 -> 29.720). Its ledger ran on the VM.
  - **RB-2 billed: 25.286 of 60** (step 8.842 of 10.76; reserve 2.924 of 6.0; rulings 84 / 85 / 87 / 88's checks
    2.613 + 2.195 + 2.535 + 6.177; unallocated 29.720).
  - The ledger worker of the 5.6 + 5.8 tree (`order_es_worlds` changed; ccx23 181867486 at 3f52215b, 166 files, rc 0,
    check complete; standing rule): **1.410** -> the reserve (2.924 -> 4.334 of 6.0, left 1.666); the three files
    69683b52 touched ran on the VM.
  - **RB-2 billed: 26.696 of 60** (step 8.842; reserve 4.334 of 6.0; checks 2.613 + 2.195 + 2.535 + 6.177;
    unallocated 29.720).
  - **EXP-0194** (`s7`'s round + fit, ruling 88; `notes/5.8.md` 6b14254e; line 6, estimate 3.291, stop 4.937): ccx23
    181871612 at 80a33259, foreground, alive check passed; plays 14 min, recompute MATCH, fit 70 s; worker life
    **1.455** -> the unallocated (29.720 -> 28.265).
  - **RB-2 billed: 28.151 of 60** (step 8.842; reserve 4.334 of 6.0; checks 2.613 + 2.195 + 2.535 + 6.177 + 1.455;
    unallocated 28.265).
  - **EXP-0195** (`s7`'s read by reuse, ruling 88; `notes/5.8.md` 6b14254e; allowance 12, estimate 6.599, stop 9.898):
    ccx33 181875100 at 43a69ae5, foreground, alive check passed; plays 35 min, recompute MATCH; worker life **5.353** ->
    the unallocated (28.265 -> 22.912).
  - **RB-2 billed: 33.504 of 60** (step 8.842; reserve 4.334 of 6.0; checks 2.613 + 2.195 + 2.535 + 6.177 + 1.455 +
    5.353; unallocated 22.912).
  - **add-run-down-tie-reference 2.2** (the unconditional full for set v4.1's freeze, 2026-12-20): two ccx23 workers,
    181938426 (stopped for a fix, about 0.43) and 181939548 (2.022); half, **1.226**, to the reserve (4.334 -> 5.560),
    the other half to add-sealed-read-v4's S1 reserve line.
  - **RB-2 final (the archive, 2026-12-26): billed 34.730 of 60** (step 8.842; reserve 5.560 of 6.0; checks 2.613 +
    2.195 + 2.535 + 6.177 + 1.455 + 5.353; unallocated 22.912, released). The goal is reached: `s7` is the champion
    (rebuild ruling 91, EXP-0196).
- **Standing rule (the director, 2026-12-09): the ledger worker a pre-registration's freeze triggers is booked to the
  reserve as infrastructure, by default, not to the stage of the run that follows it.** The superviser is told when the
  reserve falls under 1.5.
  **Its reason withdrawn (the director, 2026-12-09):** "a freeze costs about 1 vCPU-h by its nature" does not hold; the
  large ledgers were the selector's ownership shift of unowned data files (DIAGNOSTICS 69), now guarded by
  `test_unowned_data_files.py`. The booking to the reserve stands.
- **The reserve (10.127; rulings 54, 56):** 2.7 held for DAgger's round 3 (EXP-0164) if its rule fires. **EXP-0165** (ruling
  56, the fund signal read; ccx23 179485052 at ae4a6068, allowance 7.4, estimate 4.42, GUARD 7, the 42 part cut by the
  pinned order): run rc 0 in 1,497 s, recompute MATCH; worker life **1.917** → the reserve (billed **1.917**). **EXP-0167** (ruling 58 as amended, the use-factor read; ccx23 179530777 at f0c91cb4, allowance 6, estimate 3.93,
  guard 5.89, GUARD 6, per-job pricing): run rc 0 in 2,163 s, recompute MATCH; worker life **2.657** → the reserve (billed
  **4.574**).
  Ledger workers for ruling 58's world value and the events-first modules (fcd9f1eb, 6b343944; ccx23): **1.071** and
  **0.874** → the reserve (billed **6.519**).
  EXP-0173's ledger worker (standing rule above): **0.922** → the reserve (billed **7.441**, left **2.686**).
  EXP-0174's ledger worker (ccx23 179666065 at 77941da2, 94 files, rc 0; standing rule): **0.936** → the reserve (billed
  **8.377**, left **1.750**).
- **Stage 4 → 6 (the director, 2026-12-08):** EXP-0166's allowance of 9 comes wholly from stage 4 (15 → 6), none from
  the reserve (its room went to the ledger workers). Booked inside that 9 and against stage 4: the ledger worker at
  b768e259 (EXP-0166's freeze, 166 files; ccx23 179548836; `test_rb_receipts_v_read` failed there on two tests still
  filtering on plain receipts after the freeze under `asked`, fixed and played on the VM): **1.140** → stage 4 (billed
  **1.140**). EXP-0166's guard = min(1.5 × its estimate 4.04 = 6.06, 9 − 1.140) = **6.06**, the watchdog 5.86.
  **EXP-0166 ran** (ccx23 179564985 at 7aade860, estimate 4.038, stop 5,234 s): run rc 0 in 1,631 s, recompute MATCH,
  reading valid, tripwire empty, labeller `stage_b`; worker life **2.046** → stage 4 (billed **3.186** of the 9).
  **The 42 step** (rebuild ruling 63; the stage-B teacher's nine 42 plays, from what is left of the 9: 5.81): its ledger
  worker at 8ba08906 (the step's code and `fund_idle.sql`, 78 files; ccx23 179575001): **0.996** → stage 4 (billed
  **4.182**); the step's guard = min(1.5 × its estimate 3.511 = 5.27, 5.81 − 0.996) = **4.81**, the watchdog 4.61.
  **The 42 step ran** (ccx23 179577803 at f09227cd): run 2,965 s, valid, no death; worker life **3.522** → stage 4 (billed
  **7.704** of the 9).
  **EXP-0166's unspent 1.30 returns to stage 4 (rebuild ruling 65):** stage 4 billed 7.704, room 7.30.
- **Ruling 38's accept-head check** → **stage 1**: its main part's stop fits 40 − billed (ruling 38; the director confirmed
  40, 2026-12-07), the 42 mode 39.5 − billed at its start; if `size42` misses its room by a little, the superviser may
  raise stage 1's share by up to 3 from stage 3 (the director, 2026-12-07): the worker waits up to 30 minutes for the
  raised allowance instead of ending (`accept_job.sh`).
- **Ceiling read (stage 2) as booked** (rulings 20, 21): attempt 1's worker 13.99 vCPU-h → stage 1 (selection) and
  unassigned (the stopped read); attempt 2 (stopped at the proof) 0.79 → stage 2; attempt 3's timing worker (ccx23)
  → unassigned; the runs on a ccx13 → stage 2, re-sized before each part with billed = 0.79 + the ccx13's life.
- **Every run** has a timing step on real data first; its stop is 1.5 × that estimate, counted from the run's
  start, inside its stage's share. A stop above 40 vCPU-h, or a stage that needs more than its share, goes to the
  director before launch.
- **Workers:** the largest dedicated x86 type that creates (`ccx53` → `ccx43` → `ccx33`); the full suite first on
  the run's commit; a detached watchdog pulls and destroys on the exit marker.
- **The linear programs:** EXP-0140's programs took seconds per episode at 12 producers and about 8 minutes at 42
  on one core; the ceiling's and the planner's programs are timed before they are sized. The planner solves one
  small program per cycle; if a cycle's solve at 42 producers makes an episode longer than 20 minutes, 42 is cut
  from the teacher read and reported.
