# Tasks

Local budget (probed 2026-12-01): 2 cores, about 3.8 GB RAM, 28 GB free on `/srv`; `/tmp` is a 1.9 GB tmpfs, large
temporary files go under `/var/tmp`. Shared by supervisor + implementer + reviewer.
Classes: local | local-exclusive | remote:<profile>.

Rules for every task: `/srv/research/tokenomics/CLAUDE.md`, design.md (D7 worlds, D8 checks, D9 code rules), sizing.md (tranche RB = 150
vCPU-h) and `/srv/research/tokenomics/docs/adr/0070-rebuild-learned-stack-planner-teacher.md`. No code that a pre-registration with data
pins is edited; every pin check passes after every code task. No hand-written policy is added to the roster or
tuned; the planner is a teacher and a measured reference only. No gate world, registry, roster, champion or
parameter file changes. Every reading is frozen in a pre-registration before its run. One review round per code
task. New terms go into `/srv/research/tokenomics/GLOSSARY.md` in the commit that first uses them. Anything over ~2 min runs on a
worker. A design question goes to the director thread. Reports are in plain language first.

Order: groups 1 and 2 need no result of each other and may interleave; 3 needs 2's reading; 4 needs 3 (or 1 if 3
stops); 5 needs add-gate-v3 frozen. A failed check stops its group (design.md D8, last paragraph).

## 1. Worlds and imitation (stage 1)

- [x] 1.1 [code][local] Worlds (design.md D7): the training list T and the validation list V on streams of their own, the keep rule of V by import from the pre-screen, V's seeds in the newest reserved tier as source `rb_validation` (no tier that a frozen pre-registration fingerprints is touched), a refusal when a training draw meets a reserved seed. Counts and the cost of V's selection in `/srv/research/tokenomics/openspec/changes/rebuild-learned-stack/notes/1.1.md` before coding. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_rb_worlds.py tests/test_fresh_candidates_guard.py` passes and every pin check passes Done: a105ff1a, bedd57c1, 143cd763, 34b0b026, 205a1397 (V selected and locked in EXP-0156, c2ad609e).
  - Resources: ≤ 1 core, ≤ 1.5 GB
- [x] 1.2 [code][local] The rebuilt networks and their imitation (design.md D2, D8.1), in new modules: a producer network on `v5` features (input quantities, gates, the accept turn's head; no fund head in stage 1, design.md ruling 3), an orderer whose scores decode as a split or whole by the keyed draw; recording of the two teacher stacks on T under both world rules; the fit; the monitor on V with the `faithful` rule and the guards incl. the full-order share; a pre-registration; modes `timing`, `size`, `run`, `recompute`, an exit marker per mode. The form chosen in `/srv/research/tokenomics/openspec/changes/rebuild-learned-stack/notes/1.2.md` before coding. A horizon-12 dry run of 2 worlds, valid, with its recompute MATCH. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_rb_imitation.py` passes and every pin check passes Done: 43e6370f, 67097b45, fff76088.
  - Resources: ≤ 1 core, ≤ 1.5 GB, `--workers 1`
- [x] 1.3 [experiment][remote:ccx53] On one worker: the full suite, V's selection, then the imitation of both stacks (timing, size, run, recompute). `/srv/research/tokenomics/experiments/EXP-NNNN-rb-imitation/RESULT.md` in plain language: for each stack `faithful` or not at 12 and 42, units and full-order share beside its teacher's, the guards, fidelity per head, the `v4`-input control if a stack is not `faithful`. Index row, HISTORY paragraph, CLAUDE.md entry for the driver. Verify: exit markers 0, recompute MATCH, the worker destroyed
  - Resources: the largest dedicated x86 type that creates; stop 1.5 × the timing estimate inside stage 1's 15 vCPU-h
  - Closed at the archive (2026-12-26): done as EXP-0158 (`rb-imitation`).

## 2. The hindsight plan ceiling (stage 2)

- [x] 2.1 [code][local] The ceiling (design.md D8.2) in `eval/`: an observer that records what the programs need from a reference member's play (by import of the existing observers where they fit), the chain `C_accept` ≤ `C_route` ≤ `C_buy` ≤ `C_all` as linear programs (scipy HiGHS, the `lp` extra), the validity rules, the reading `attainable` / `investment_needed` / `out_of_reach`, a pre-registration, modes `timing`, `size`, `run`, `recompute`. The programs' exact form (variables, lead times, order windows, stock limits, capacity path, shocks, what each bound holds fixed) in `/srv/research/tokenomics/openspec/changes/rebuild-learned-stack/notes/2.1.md`, **sent to the director before coding**. Tests: hand-checked tiny worlds where each bound is known; a world where the reference is optimal gives a chain of equal values; C_all never below a played stack. A horizon-12 dry run, valid. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_plan_ceiling.py` passes and every pin check passes Done: 22d967a5, bfb5507d (ruling 20's driver changes and refreeze: 3f8fa60c, 568e96aa, 4420a39c).
  - Resources: ≤ 1 core, ≤ 1.5 GB
- [x] 2.2 [experiment][remote:ccx53] The ceiling read on V's hard worlds at 12 producers (first episode per world, both reference members played and recorded), 42 producers on a few episodes per hard family if the timing allows. `/srv/research/tokenomics/experiments/EXP-NNNN-rb-plan-ceiling/RESULT.md` in plain language: the reading per regime, the chain's increments (which kind of decision holds the room), per world, the cautions (hindsight, divisible flows, no auction). `out_of_reach` goes to the director at once (it is a question for the user). Index row, HISTORY paragraph, a `docs/DIAGNOSTICS.md` entry for the ceiling as a check. Verify: exit markers 0, recompute MATCH, the worker destroyed Done: EXP-0156 attempt 3, `attainable` (e6bfcbd6; runs 365ccdd5; ruling 22).
  - Resources: stop 1.5 × the timing estimate inside stage 2's 15 vCPU-h

## 3. The visible-demand planner as the teacher (stage 3)

- [x] 3.1 [code][local] The planner (design.md D8.3) in `eval/`: each cycle one program on what is known in that cycle (open orders with their remaining lifetime, stocks, capacities, reservations, inputs in flight; no future demand, no shock schedule), horizon t … t + TTL (ruling 7), its plan turned into the agents' own actions under producer turns (routing and split of consumer and input orders, input quantities, accept bits and priorities; gates as `k5_rf5x` (ruling 18)). A leak test: the planner's actions do not change when the future demand or the shock schedule of the episode changes. The teacher read's driver and pre-registration (`teacher_ahead` / `teacher_level` / `teacher_short`). The form in `/srv/research/tokenomics/openspec/changes/rebuild-learned-stack/notes/3.1.md`, **sent to the director before coding**. A horizon-12 dry run, valid. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_rb_planner.py` passes and every pin check passes
  - Resources: ≤ 1 core, ≤ 1.5 GB
  - Closed at the archive (2026-12-26): done as the stage-B planner teacher (EXP-0159, EXP-0160, EXP-0162, EXP-0163).
- [x] 3.2 [experiment][remote:ccx53] The teacher read on V (12 producers decide; 42 if the timing allows, sizing.md). `/srv/research/tokenomics/experiments/EXP-NNNN-rb-teacher-read/RESULT.md` in plain language: the reading, units and full-order share beside the reference members', the share of the ceiling's room the planner reaches, where it loses. Anything but `teacher_ahead` stops group 3 and goes to the director with the diagnosis against the ceiling's chain. Verify: exit markers 0, recompute MATCH, the worker destroyed
  - Resources: stop 1.5 × the timing estimate; stages 3.2 + 3.4 inside stage 3's 50 vCPU-h
  - Closed at the archive (2026-12-26): done as EXP-0160, EXP-0163 and EXP-0166 (the teacher reads on V).
- [x] 3.3 [code][local] DAgger (design.md D8.4): the stage-1 stack drives, the planner labels the states it reaches, the heads of D8.4 are trained; rounds, mixing and sample counts in the pre-registration; the monitor on V with `better` / `parity` / `short` against the stage-1 stack and the closure to `rb_teacher`. **After 3.2 reads `teacher_ahead`.** A horizon-12 dry run, valid. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_rb_dagger.py` passes and every pin check passes
  - Resources: ≤ 1 core, ≤ 1.5 GB, `--workers 1`
  - Closed at the archive (2026-12-26): done as the DAgger driver of EXP-0164 and its successors (EXP-0169, EXP-0172 to EXP-0179).
- [x] 3.3e [code][local] The events-first enrichments (the user's hard rule, 2026-12-08; the director): (a) `analyses/burnt_vs_granted.sql` and (c) `analyses/bid_lists.sql` with parity tests (63763e6c); (b) `label_decision` and (d) `plan_investment` as driver tables beside the pinned schema (`eval/events/driver_tables.py`, d1a1ee92). **The final DAgger run's pre-registration requires `label_decision`** (written by its driver beside the episode's tables); `plan_investment` for any read where a planner drives. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_event_burnt_bids.py tests/test_event_driver_tables.py` passes

- [x] 3.4 [experiment][remote:ccx53] DAgger's run. `/srv/research/tokenomics/experiments/EXP-NNNN-rb-dagger/RESULT.md` in plain language: the reading at 12 and 42, the guards, the closure, fidelity per head, what the stack does differently from the stage-1 stack (inputs bought on visible demand, accepted bids that fail, orders in full). Verify: exit markers 0, recompute MATCH, the worker destroyed
  - Resources: stop 1.5 × the timing estimate inside stage 3's 50 vCPU-h
  - Closed at the archive (2026-12-26): done as EXP-0164, then EXP-0169, EXP-0172, EXP-0173, EXP-0176 and EXP-0179 (`s6`).

## 4. The accept turn by RL (stage 4)

- [x] 4.1 [code][local] The acceptance term (design.md D4, D8.5) in the training code, never in `domain/` or in a gate measure; c fixed from recorded episodes of the two reference members so that both score near zero on the term, recorded with its evidence; the signal check's driver (same-seed siblings, split halves, `m6_power.detection`'s null by import) and the pilot's driver (critic-free, the accept head only), each with its pre-registration. The form in `/srv/research/tokenomics/openspec/changes/rebuild-learned-stack/notes/4.1.md` before coding. Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_rb_accept.py` passes and every pin check passes
  - Resources: ≤ 1 core, ≤ 1.5 GB, `--workers 1`
  - Closed at the archive (2026-12-26), not run: the accept head was learned by imitation (EXP-0174, EXP-0175) and stage 4's share went to the scale target and the gate reads (design.md rulings); RL on the accept turn passes to add-champion-iteration-2.
- [x] 4.2 [experiment][remote:ccx53] The signal check. `/srv/research/tokenomics/experiments/EXP-NNNN-rb-accept-signal/RESULT.md` in plain language. Not `reproducible` stops group 4 and is reported. Verify: exit markers 0, recompute MATCH, the worker destroyed
  - Resources: stop 1.5 × the timing estimate; 4.2 + 4.3 inside stage 4's 40 vCPU-h
  - Closed at the archive (2026-12-26), not run: see 4.1.
- [x] 4.3 [experiment][remote:ccx53] The pilot, **after 4.2 reads `reproducible`**. `/srv/research/tokenomics/experiments/EXP-NNNN-rb-accept-pilot/RESULT.md` in plain language: `rb_accept` against the stack it started from, accepted bids that fail before and after, orders in full, the guards. Verify: exit markers 0, recompute MATCH, the worker destroyed
  - Resources: stop 1.5 × the timing estimate inside stage 4's 40 vCPU-h
  - Closed at the archive (2026-12-26), not run: see 4.1.

## 5. The gate (stage 5)

- [x] 5.1 [code][local] A gate subject for the rebuilt stack (its checkpoints, both world rules, producer turns), additive: v1 / v2 / v3 reports of every existing subject byte-identical. **After add-gate-v3 9.1.** Verify: `cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q tests/test_gate.py tests/test_gate_cli.py` passes and every pin check passes
  - Resources: ≤ 1 core, ≤ 1.5 GB
  - Closed at the archive (2026-12-26): superseded by add-gate-v4 (the `rebuilt` subject, `eval/gate_rebuilt.py`, EXP-0190) and by the reads by reuse (5.6).
- [x] 5.2 [experiment][remote:ccx53] The development report of gate v3 on the stack the director names. `/srv/research/tokenomics/experiments/EXP-NNNN-rb-gate-dev/RESULT.md` in plain language: the verdict per clause and cell. Verify: valid run, recompute MATCH, the worker destroyed
  - Resources: stop 1.5 × the timing estimate inside stage 5's 15 vCPU-h
  - Closed at the archive (2026-12-26): superseded by add-gate-v4's development report of `s6` (EXP-0190) and the reads by reuse (EXP-0193, EXP-0195); the sealed read is EXP-0196.

- [x] 5.3 [code][local] Ruling 87's buffer check driver: the arms `own`, `buf:peak`, `buf:peak:final`, `buf:peak:mid`, `buf:even` (and `buf:peak1`, reported only) as level-target floors on `s6` (own state only; the expansion toggle under the 0.8 rule), the labeller's reported plays, the reading, recompute, events recorded; the pre-registration note frozen. Verify: its tests pass; a horizon-12 dry run on one guard world and one `ws_heavy` world is valid and `own` equals the unfloored play
  - Resources: ≤ 1 core, ≤ 1.5 GB
- [x] 5.4 [experiment][remote:ccx33] EXP-0192, the buffer check on set v4's development worlds at 12 producers. `/srv/research/tokenomics/experiments/EXP-0192-rb-buffer-check/RESULT.md` in plain language: the label, the flag, the tier. Verify: valid run, `own` equal to EXP-0190's rows, recompute MATCH, dataset verified, the worker destroyed
  - Resources: line 8 vCPU-h in RB-2, stop 1.5 × the timing estimate
  - Done 2026-12-20: driver 1c3894de, frozen 7a070efb; EXP-0192 `buffer`, no flag, tier `both_needed`; 2.535 vCPU-h.
- [x] 5.5 [code][local] The decode's intent in the event record (events-first; the buffer check's `buf_*` cells are a stopgap): a decision column per producer-cycle and input with the level target L̂_i, the floor F_i and the target T_i the decode asked with (F_i empty when no floor is set), additive, the schema version noted in `eval/events/schema.sql`, a parity test (the recorded columns equal the driver's cells on a dry run, and a replay rebuilds them). Verify: its tests pass; `own` rows byte-equal with and without the column
  - Resources: ≤ 1 core, ≤ 1.5 GB
  - Closed at the archive (2026-12-26): done as the `decision_intent` table of the event record (EXP-0193, EXP-0195, EXP-0196 carry it).

- [x] 5.6 [code][local] Ruling 88: the development read by reuse (candidate and twins only, the verdict by `gate.compute_report` against EXP-0190's member rows, the three checks, files marked `development read by reuse`), usable for an arm of `eval/buffer_check.py` and for a stack; the refit of both composite tiers' level heads and the expansion toggle to the arm `buf:peak` (labels, the two own-state inputs, the arm's rollouts on fresh training draws through `training_reserved_union()`, the other heads frozen), stack `s7`; task 5.5's event columns. Verify: its tests pass; dry runs at horizon 12 valid; `s6` byte-identical
  - Resources: ≤ 1 core, ≤ 1.5 GB
- [x] 5.7 [experiment][remote:ccx33] EXP-0193, the development read of the arm `buf:peak` at 12 and 42 (ruling 88, order 1). Verify: valid, the three checks hold, recompute MATCH, dataset verified, the worker destroyed
  - Resources: priced from EXP-0190's `job_seconds.csv`; stop 1.5 × the estimate in RB-2
- [x] 5.8 [experiment][remote] The fit of `s7` after 5.7 reads `target_clears`; its fidelity against the arm; its development read by reuse. Verify: valid runs, recompute MATCH, the workers destroyed
  - Resources: priced by the superviser; RB-2's remainder, else back to the director

## Workflow follow-up

- The director checks every reading from the raw rows before the next group starts and reports it to the user.
- To the user (AskUserQuestion): an `out_of_reach` ceiling (2.2); a change of what an agent may decide that changes a world rule (design.md D9).
- The fresh worlds (`m6-fund-v1`) and a sealed read are a change of their own after 5.2.
- Sync the `learned-stack` spec and archive the change once the last group that ran is recorded.
