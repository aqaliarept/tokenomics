# Tasks

Local budget: 2 cores, about 3.8 GB RAM; large scratch under `/srv/research/scratch`. Classes: local |
local-exclusive | remote:<profile>. Every task is one kind: **code** or **experiment**.

Rules for every task: `/srv/research/tokenomics/CLAUDE.md` and design.md. Sets v1 to v3, their reports and every
pre-registration pin stay byte-identical; code a pre-registration with data pins is not edited (a module beside
it under a drift guard). Every reading is frozen in a pre-registration before its run. A new data file is named
literally in its module in the commit that adds it (DIAGNOSTICS 69). Launches run in the foreground with the
guard and watchdog checked alive. Real runs on dedicated `ccx` machines; stop = 1.5 × the measured estimate
inside tranche G2 (110 vCPU-h; freeze ledgers on its reserve line). One review round per code task. New terms
go into `/srv/research/tokenomics/GLOSSARY.md` in the commit that first uses them.

## 1. Code (no play beyond dry runs)

- [x] 1.1 **code, local.** World rule values (D1): the registry, job rows and spec carry `fund_mechanism`,
      `fund_use`, `partial_delivery`, `replenish_bound`, `accept_slots`; applied at build, read back at reset, a
      value not in force is a contract failure. Tests: every packaged v1 / v2 / v3 file, report spec and hash
      byte-identical; a v4 draft world reports all five in force; a job with one value off fails by contract.
- [x] 1.2 **code, local.** The run-down measure (D5): `run_down_measure = working_capacity` in v4 parameter
      files, the statistic, the reported 20-cycle projection; ADR for the measure; the glossary row. Tests: a v3
      file decides as today (byte-identical verdict on EXP-0157's rows); a hand-built row pair where current
      over max falls and working capacity rises passes under the new measure and fails under the old.
- [x] 1.3 **code, local.** Roster v4 draft (D3): H36 + U11 as `build_roster_v4()`, the wave-2 rule for 42
      (H36, the U members that set a baseline at 12, U4 always), pruning rule named in the screen's spec. Tests:
      the draft's hash, wave-2 membership on a hand-built wave-1 table, v3's roster unchanged.
- [x] 1.4 **code, local.** Registry v4 draft (D2): v3's entries carried with the rule values, a new hash, the
      draft writer; the pre-screen accepts the v4 rules with rule `r10` unchanged. Tests: the same worlds and
      seeds as v3 entry by entry; the dry pre-screen of the change's notes runs under the new rules.
- [x] 1.5 **code, local-exclusive.** The subject `rebuilt` (D6) in a module of its own: env build, checkpoint
      pin, events on 12-producer episodes, refusal of a checkpoint that does not hash. Tests: a horizon-12 dry
      report with the subject; `portable` and baseline subjects byte-identical on their dry runs.
- [x] 1.6 **code, local.** The reference rows (D4) and the overlap (D7) in the report: a `reference` section
      listed apart and outside the verdict; the five overlap worlds named, each cell reported with and without
      them. Tests: the verdict is equal with and without reference rows; recompute MATCH on a dry report.

## 2. The re-selection

- [x] 2.1 **experiment, remote:ccx33.** Pre-register and run the staged pre-screen on the 89 hard-family gate
      and reserve worlds under the v4 rules (D2); estimate 5.89, stop 8.84. Output: the locked selection, the
      keep rate per cell against EXP-0153's, the v4 draft registry built from it. A cell short of its gates is
      reported to the director before any widening.

## 3. The preview read

- [x] 3.1 **experiment, local.** Size the preview from measured seconds (the candidate's plays of EXP-0179,
      the members' of EXP-0166 and EXP-0154): the development gate worlds kept by 2.1, the candidate, U4 and the
      three most frequent baseline-setting members per size. At most 8 vCPU-h; bring the size to the director
      if it does not fit.
- [x] 3.2 **experiment, remote:ccx23.** The neutrality check of the subject (two of `s6`'s validation
      world-episodes equal EXP-0179's rows through the gate subject), then the preview read as a dry run marked
      "not an acceptance read", events recorded. Output per size and regime: the candidate's unit ratio to the
      preview's hindsight baseline, losing worlds, the paired guards under the new measure, the full-order
      ratio; each cell with and without the overlap worlds.
- [x] 3.3 **experiment, local.** The director reads 3.2 against D8's pre-stated line and orders step 4 or
      records why not. No run.

## 3b. The labeller's level on the gate worlds (ruling 4)

- [x] 3.4 **experiment, remote:ccx23 or ccx33.** Pre-register and run ruling 4's discriminating run on the
      preview's own world-episodes: the labeller (the stage-B planner with level buying, as EXP-0179 played it)
      recorded on the 12 shocked cell's 12 world-episodes and on the first played episode of each 42-producer
      world; recorded replays at 42 of `k5_rf5x` × `random` replicate 0 and `k5_rf5x_nocap` × `mww_keyed` on
      those 11 episodes, each equal to its EXP-0181 row. Estimate at most 5.0, stop 1.5 times it. Output per
      cell: the labeller's ratio to EXP-0181's baseline A, the label `teacher_clears` / `teacher_short`, the
      losing 42 calm worlds apart; per tier the student against the labeller and the member from the events
      (the director's raw-tier query committed under `eval/events/analyses/`).
- [x] 3.5 **experiment, local.** The director reads 3.4 by ruling 4's pre-stated reading: a round D at 42, or
      the question to the user. No run.

- [x] 3.6 **experiment, remote:ccx23 or ccx33.** Pre-register and run ruling 5's play-only routing check on
      EXP-0182's world-episodes (11 at 42, 12 at 12 shocked): `s6`'s producer net with the arms `o:sampled`, `o:argmax_whole` (ruling 6, reported only),
      `o:mwwk:inputs`, `o:mwwk`, recorded. Estimate at most 3.0, stop 1.5 times it. Output per cell: each arm's
      ratio to EXP-0181's baseline A beside `s6`'s and the labeller's, losing worlds, the label `decode` /
      `orderer` / `not_routing`; the spread measures per tier and family from a committed query (the
      director's `/srv/research/scratch/pv182/overload.py`).
      Done: EXP-0183 (run commit 9f0e83af, ccx23, 1.580 vCPU-h): `not_routing`, every arm below `s6` in every cell.
- [x] 3.7 **experiment, local.** The director reads 3.6 by ruling 5's pre-stated reading. No run.
      Done: ruling 8 (`not_routing` verified from the rows; the gap is the start of the episode; round D not
      ordered as worded; the start check is rebuild ruling 84).
- [ ] 3.8 **experiment, remote.** After rebuild ruling 84's check and fit: the three preview cells of EXP-0182's
      world-episodes (12 shocked, 42 calm, 42 shocked) read once on the stack they produce, recorded, against
      EXP-0181's baseline A and the labeller. Ordered by the director with that stack's validation read.
      Not run in this change: carried at the archive (2026-12-20) to the stack's validation read, which the
      director orders; sections 4 and 5 stay superseded by ruling 10.

## 4. The development screen (superseded by ruling 10: the v4 draft registry has no room after the start)

- [ ] 4.1 **experiment, remote:ccx53.** Pre-register and run the two-wave development screen of roster v4 on
      the v4 draft registry; estimate 47.19, stop 70.78, re-sized from wave 1's measured seconds before wave 2.
      Output: the frozen candidate files of set v4, `screening.json`, `headroom.csv`, the paired stand-in
      table, events on the 12-producer episodes.
- [ ] 4.2 **experiment, remote:cpx or ccx23.** An unconditional `full` of the suite before the set is frozen,
      then the director's freeze and packaging decision, recorded with reasons. The defaults stay v2.

## 5. The development report (superseded by ruling 10; planned again after D10's selection)

- [ ] 5.1 **experiment, remote:ccx23 or ccx33.** Size, pre-register and run the development report of the
      candidate with the subject `rebuilt` on set v4; recompute MATCH on the worker. Not sealed.
- [ ] 5.2 **experiment, remote:ccx23.** The planner's reference rows on the report's development worlds by
      D4's cut, on their own worker after 5.1, priced on both bases first; added to the report's `reference`
      section.
- [ ] 5.3 **experiment, local.** The record: the EXP directories, the index rows, a HISTORY paragraph, the
      DIAGNOSTICS entries for any cause found; the director's reading to the user in plain words.

## 6. The state after the start (D9, D10; ruling 10)

- [x] 6.1 **code, local.** D9's measure: `warmup_cycles` in the registry and the parameter file (a mixed set
      refused); the row columns of the orders placed after W on every subject, from the env's statistics; the
      unit clauses, the hindsight baseline, `full_orders`, `worst_fill_ratio`, the screen's saturation check and
      the pre-screen's keep rule read them under the field; the start block in every report (reported only); the
      event query corrected for parts on orders open at the horizon and checked against the rows; an ADR; the
      glossary and CLAUDE.md lines. Verify: targeted tests pass; v1 to v3 files and recorded reports
      byte-identical (EXP-0157 and EXP-0181 recompute MATCH); a horizon-40 dry run with W = 10.
- [x] 6.2 **code, local, then experiment, remote:ccx.** D10's probe at 12 producers: the driver (sample, seeds
      reserved in the newest tier, classes, the table by lever, the reading), a dry run, the price to the
      director if the estimate passes 12; then the run, events recorded on every play, recompute on the worker.
- [x] 6.3 **experiment, local.** The director reads 6.2 from the rows and the events by D10's pre-stated
      reading; `no_room_12` and any choice of families go to the user.
      Done: ruling 12 (`no_room_12`; the room is the corner heavy load on thin capacity; the families go to the user).

## 7. The hard family `ws_heavy` (D11; ruling 13)

- [x] 7.1 **code, local.** The region sampler of `ws_heavy` (the corner's lever ranges, load above 9.1, `shocks-i`
      on shocked worlds), the seeds in a leaf module reserved in the newest tier (with the probe's, DIAGNOSTICS
      69), the member without the upgrade refusal as a playable member outside the roster, the family's accept
      slots from a timing play, the corner read's driver and reading (D11). One review round; a dry run.
- [x] 7.2 **experiment, remote:ccx.** The corner read at 12 and 42 with the labeller on eight worlds; priced
      from a timing step; recompute on the worker.
- [x] 7.3 **experiment, local.** The director reads 7.2 from the rows and the events by D11's pre-stated
      reading; the pre-screen of `ws_heavy` and the roster draft follow from it.
      7.3 done: ruling 16 (`family_thin`, the load floor raised to 13.6, the family goes to selection).

## 8. Set v4 from `ws_heavy` (D12; ruling 16)

- [x] 8.1 **code, local.** The registry admits `ws_heavy` (its sampler and seed source, no tightness band, the
      calm pattern free, v3's counts and the two-to-one balance), the pre-screen's keep rule `r11` under W with
      the staged reading and the rising flag, the v4 draft from a locked `r11` selection with the `sparse_wide`
      guards, the set's accept slots. Additive: v1 to v3 and recorded runs byte-identical. One review round; dry
      runs of the pre-screen at 12.
- [x] 8.2 **experiment, remote:ccx.** The pre-screen of `ws_heavy`, both splits and sizes, priced from a timing
      step (allowance: estimate at most 15, stop 1.5 times it; more comes back to the director); events on the
      12-producer plays; the locked selection.
- [x] 8.3 **experiment, local.** The director reads 8.2, builds the draft registry from the lock and orders the
      screen of roster v4 on the superviser's new price.
      8.3 done: ruling 17 (the lock re-derived; the draft and the screen ordered).

## 9. The screen and the freeze of set v4 (ruling 17)

- [x] 9.1 **code, local.** The draft registry v4 from EXP-0188's lock, committed with its hash; the three
      after-W block cells in the warm-up observer's row (reported; the rising flag at 42); the screen's price in
      two recording forms, to the director.
- [x] 9.2 **experiment, remote:ccx53 or ccx33.** The two-wave screen of roster v4 on the draft (development
      gate and guard worlds), re-sized from wave 1's seconds before wave 2; the frozen candidate files,
      `screening.json`, `headroom.csv`, the paired stand-in table.
      Done 2026-12-20: EXP-0189 (attempt 1 stopped at its line; attempt 2 under ruling 19): headroom passed at
      12 and 42, 48.577 + 4.613 vCPU-h.
- [x] 9.3 **experiment, remote.** An unconditional `full` of the suite; then the director's freeze and packaging
      decision, recorded with reasons. The defaults stay v2.
- [x] 9.4 **experiment, remote.** The development report of `s6` (subject `rebuilt`) on set v4 and the
      labeller's reference rows; the director's reading to the user.
      Played 2026-12-20: EXP-0190 (attempt 1 stopped at its line; attempt 2 on a ccx43, ruling 21): reject
      (shocked_margin at 42, no_losing_world, worst_fill_ratio and no_regression on the shocked guards), 49.462
      vCPU-h; EXP-0191 (the labeller's 76 reference rows, ruling 22) merged: 1.14-1.22 x the hindsight baseline,
      s6 at 0.96-0.99 of it, 12.480 vCPU-h. The director's reading: design.md ruling 23 (one cause named from the
      events, a thin stock that follows demand; tested by rebuild ruling 87's play-only check).
- [x] 9.5 **code, local.** Ruling 23's housekeeping: the director's six scratch queries
      (`/srv/research/scratch/pv183/r190_{lost,other,rise,match,tier,cap}.py`) ported to
      `tokenomics/tokenomics/eval/events/analyses/` (each named literally in its module, DIAGNOSTICS 69), their
      results on EXP-0190's dataset committed in the EXP directory and equal to ruling 23's numbers; EXP-0190's
      `RESULT.md` names them and the reading; a new DIAGNOSTICS entry (thin, demand-following stock); tasks 9.1
      and 9.3 ticked if done. Then the `gate-harness` spec synced and the change archived.
      Done: 52f100a9 (queries, `eval/thin_stock.py`, results, DIAGNOSTICS 72), 6dcaf6f1 (ledger); the member's
      numbers by arm and the 25.7% wording at the archive (ruling 23, 2cc9beea); specs synced by the archive.
