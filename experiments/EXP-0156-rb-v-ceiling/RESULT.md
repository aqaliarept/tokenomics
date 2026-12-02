# EXP-0156 — V's selection and the hindsight plan ceiling read (rebuild-learned-stack 1.1 V, 2.2)

2026-12-01. One Hetzner ccx53 worker (server 178536221, AMD EPYC-Milan, x86_64), run commit 05b54601. Worker life
13.99 vCPU-h: about 7.1 for V's selection (phase A) and 6.9 for 2.2 (phase B), split by wall clock.

## Question

The rebuild needs a validation list **V** of hard worlds. They are selected under the r10 keep rule with the
hand-written stack that expands its stock limit (`k5_rf5x`). Task 2.2 then reads the **hindsight plan ceiling** on V:
an upper bound, from five relaxed programs, on how many consumer units any policy could deliver on each world. That
bound shows whether the gate's units margins (1.05 calm, 1.10 shocked) are reachable at all.

## Answer

**V is locked: 38 worlds, and two of its cells are empty. The ceiling read gave no reading: it hit its hard stop.**

### V (phase A, valid)

The selection ran in 569 s against a stop of 1,095 s and exited 0. Lock `43c436f2…`, committed in c2ad609e before
anything read V.

| family | size | regime | target | kept | candidates played / budget |
|---|---|---|---|---|---|
| ws_loaded | 12 | calm | 16 | 16 | 104 / 128 |
| ws_loaded | 12 | shocked | 8 | **0** | 64 / 64 |
| ws_loaded | 42 | calm | 4 | 4 | 13 / 32 |
| ws_loaded | 42 | shocked | 2 | **0** | 16 / 16 |
| ws_wide | 42 | calm | 4 | 4 | 10 / 32 |
| ws_wide | 42 | shocked | 2 | 2 | 16 / 16 |

V also holds 12 standard draws, all `sparse_wide`: 6 calm and 2 shocked at 12 producers, 3 calm and 1 shocked at 42.

**Why the two shocked `ws_loaded` cells are empty.** All 80 candidates in them reached the shocked fill line 0.88
under `k5_rf5x`. None died and none fell below the 0.50 fill floor. Once the stock limit can be expanded, shocked
`ws_loaded` worlds are not hard. EXP-0153 saw the same thing in the gate's pre-screen: a keep rate of 0.03 in sealed
`ws_loaded` 12 shocked. The director's ruling 19 (b672478e) keeps V as locked, without widening.

### The ceiling read, attempt 1 (phase B, stopped)

- Timing: 17:26:59 to 17:30:17. One world per size was timed. The estimate came to 3.03 vCPU-h, and the size step
  passed.
- The run started at 17:30:17 with a stop of 511 s = 1.5 × (longest timed job 196 s + 145 s setup).
- It was killed at 17:38:48 (rc 124, `job.exit` 7). No `reading.json` and no recompute exist.

**Cause, diagnosed from the pulled traces and rows:**

1. **The timing sample did not represent the 42-producer worlds.**
   - Timing played one world per size, the first kept. At 42 that was `ws_loaded` 42 calm-004.
   - The run's 42-producer set was 2 `ws_loaded` calm, 2 `ws_wide` calm and 2 `ws_wide` shocked worlds, each with 3
     members. Only the two `ws_loaded` worlds finished, by 17:34:50.
   - All 12 `ws_wide` jobs were still running at the stop, so each took more than 510 s, against 196 s timed.
   - The same job also slows when many run at once: `ws_loaded-42-calm-004` × `makeable_split` took 176 s in timing
     (5 jobs side by side) and 270 s in the run (32 side by side).
2. **Finished jobs were not written as rows.**
   - The driver queues the 42-producer jobs first and writes rows in submission order (`ProcessPoolExecutor.map`).
   - All 32 jobs at 12 producers, the size that decides, finished between 17:30:40 and 17:31:52. Their traces are
     saved under `artifacts/ceiling/traces/`.
   - None of their rows was written, because they waited behind the unfinished 42-producer jobs. `rows.jsonl` holds
     only the 6 rows of the two `ws_loaded` 42 worlds.
3. **The 12-producer rows were lost to ordered `map`, not to slowness.** `play_job` saves a trace only after the
   chain is solved, and all 32 traces at 12 producers were written 23–95 s into the run. (An earlier note to the
   director, saying the 12-producer jobs were more than 25× slower than timed, was wrong.)

**Two diagnostics settle the explanations** (research VM, one capped process at a time; scripts and outputs in
`diagnostics/`):

- **(a) Thread oversubscription: refuted.** The hypothesis was that HiGHS starts its own thread pool in each of the
  32 worker processes and they thrash the box (DIAGNOSTICS 9). Test case: the chain of `ws_loaded-12-calm-003` ×
  `makeable_split`, re-solved from its trace, with HiGHS's threads left free and with them pinned to 1 (scipy passes
  `threads` to HiGHS verbatim).

  | run | free threads | pinned to 1 |
  |---|---|---|
  | alone | 32.7 s | 33.1 s |
  | two at once | 34.1 / 34.4 s | 34.6 / 35.0 s |

  - Every process peaked at 2 threads (the main thread and the measuring poller) and 343–345 MB RSS:
    `linprog(method="highs-ipm")` runs single-threaded.
  - All six runs gave identical values. Those values equal the recorded timing row, except `C_all` in its last bit
    (…528 on the VM's EPYC-Rome against …529 on the ccx53's EPYC-Milan).

- **(b) LP size: the cause of the stop.** Every program of the chain was built without solving, for the
  `makeable_split` member, on every 12-producer world the driver reads and on four of its six 42-producer worlds.
  - At 42, the two `ws_loaded` worlds came from their traces. One `ws_wide` calm and one `ws_wide` shocked world
    were played without a trace.
  - Building one `ws_wide` 42 world takes 1.2 GB, so not all six 42-producer worlds were built on the VM.
  - "nnz" is the number of non-zero entries in a program's constraint matrix (the programs are `C_work`,
    `C_accept`, `C_route`, `C_buy` and `C_all`):

  | world | family | nnz per program, thousands (work / accept / route / buy / all) | total nnz, millions | × the timed world |
  |---|---|---|---|---|
  | 12 calm-003 (timed) | ws_loaded | 125 / 156 / 190 / 143 / 966 | 1.58 | 1 |
  | 12, 16 worlds | ws_loaded | min / median / max of the total | 1.22 / 1.58 / 1.97 | 0.77 / 1.00 / 1.25 |
  | 42 calm-004 (timed) | ws_loaded | 379 / 606 / 669 / 670 / 9,201 | 11.52 | 1 |
  | 42 calm-005 | ws_loaded | 924 / 946 / 881 / 448 / 3,318 | 6.52 | 0.57 |
  | 42 calm-001 | ws_wide | 687 / 1,335 / 1,684 / 2,302 / 10,875 | 16.88 | 1.46 |
  | 42 shocked-259 | ws_wide | 527 / 2,368 / 2,539 / 2,042 / 10,784 | 18.26 | 1.58 |

  - At 12 producers the timed world is typical: the median ratio is 1.00.
  - At 42, the `ws_wide` programs before `C_all` are 2–4× the timed world's. For example, `C_accept` is
    1.3–2.4 M non-zeros against 0.6 M.
  - Scaling the run's measured seconds for `ws_loaded-42-calm-004` × `makeable_split`, program by program, linearly
    with nnz gives about 550 s for a `ws_wide` shocked job. That job ran 270 s under load, split as play 11 s, work
    14, accept 28, route 31, buy 36 and all 151.
  - 550 s already exceeds the 511 s stop before any superlinear interior-point cost. The `ws_wide` jobs ran out of
    time because their programs are larger, and the timing never played a `ws_wide` world.

4. **Found on the way, not a cause of the stop: 2.2 reads no `sparse_wide` world.**
   - `plan_ceiling_read._entries` drops every `sparse_wide` world, and all of V's standard draws are `sparse_wide`.
   - So at 12 producers 2.2 reads only the 16 `ws_loaded` calm worlds and has no shocked world at all.
   - Its only shocked worlds would be `ws_wide` 42 shocked (2 worlds), at a size that is reported, not deciding.

**Measured cost per world-episode** (play plus the whole chain, summed over the members, CPU-s):

| size | world | cost |
|---|---|---|
| 12 | `ws_loaded` calm-003, timing, 2 members | 36 |
| 42 | `ws_loaded` calm-004, 3 members | 509 in timing, 721 under 32-way load |
| 42 | `ws_loaded` calm-005, 3 members | 468 |
| 42 | `ws_wide` calm and shocked, 3 members | more than 1,530 (unfinished) |

The `C_all` program dominates: 45–151 s per job at 42 producers, 9 s at 12.

## What changes

Nothing is relaunched without the director's word. Every fix touches code the ceiling read's pre-registration
(`rb_prereg_ceiling_v1`) pins (`jobs`, `size_rule`), so a refreeze comes first. The options are reported to the
superviser:

- (a) write rows as jobs finish, and play the 12-producer jobs first;
- (b) time one world per hard family and size, under full parallel load;
- (c) decide whether 42 producers are read at all;
- (d) decide whether `sparse_wide` worlds enter the ceiling read.

## Attempt 2 (planned under ruling 20)

The rerun times on one ccx23 and measures the load factor 4-wide. The extra load comes from copies of the 12-producer
timing job only, so the factor is a lower-bound proxy for contention among the heavier 42-producer jobs.

## Attempt 2 (2026-12-01): stopped at the proof

Commit 62c78147, one ccx23 (server 178553181, AMD EPYC-Milan). The job's first gate is the proof: attempt 1's 11 kept
chains (6 run rows, 5 timing rows) are re-solved and must be identical, since the CPU model is attempt 1's. **0 of 11
were identical.** Every difference was 1.2 to 6.1 × 10⁻¹⁶ relative (a few units in the last place), and all 11 agreed
within 1e-9. The job exited 5 before any timing or run; the worker's life was 0.79 vCPU-h.

**Cause** (checked on the research VM). The proof re-solved from the saved traces. Playing `ws_loaded-12-calm-003` ×
MWW and solving the chain in memory gives C_all 4215.099320550527, identical to attempt 1's row even on the VM's
EPYC-Rome. Saving that play as a trace, loading it and solving again gives …529. The trace's JSON round trip
(`sort_keys`) rebuilds the play's dicts in sorted order, which reorders the programs' rows and columns and moves the
interior-point result by a few units in the last place. A proof by exact equality must replay in memory; the proof now
plays each kept chain's episode again (as attempt 1's `play_job` did) and also checks units and digests. The recompute,
which re-solves from traces, keeps its `NEST_TOL` tolerance.

## Attempt 3 (2026-12-01 / 02): the reading

**The question in plain words.** On the rebuild's hard worlds, could a planner that knows the whole episode in advance
deliver enough consumer units to clear the gate's units margins? The margins are 1.05 × the hindsight baseline on calm
worlds and 1.10 × on shocked ones. The hindsight baseline here is R, the best reference member's units on each
world-episode.

Five relaxed programs bound what any policy could do, each relaxing more than the one before:
- **C_accept:** accept differently;
- **C_route:** also route differently;
- **C_buy:** also buy inputs differently;
- **C_all:** also invest differently;
- **C_work:** reported only.

Every program relaxes the domain, so a bound below the margin is conclusive (`out_of_reach`). A bound above it is a
permission, not a promise.

**Answer: stage 2 reads `attainable`.** At 12 producers, the size that decides, input buying alone already lifts the
bound above both margins: calm 1.172 against 1.05, shocked 1.285 against 1.10. At 42 producers (reported) it reads
`investment_needed`: on the shocked panel worlds, input buying reaches 1.098, just under 1.10, and investment lifts it
to 1.128. No deciding member died anywhere.

| size | regime | source | world-episodes | R (units) | C_accept | C_route | C_buy | C_all | margin |
|---|---|---|---|---|---|---|---|---|---|
| 12 | calm | V | 16 | 105,845 | 1.027 | 1.028 | **1.172** | 1.255 | 1.05 |
| 12 | shocked | panel | 12 (4 worlds × 3) | 132,189 | 1.024 | 1.024 | **1.285** | 1.428 | 1.10 |
| 42 | calm | V | 4 | 79,263 | 1.034 | 1.042 | 1.103 | 1.107 | 1.05 |
| 42 | shocked | panel | 3 (1 world × 3) | 61,496 | 1.044 | 1.048 | **1.098** | 1.128 | 1.10 |

**Where the shocked regime comes from** (ruling 20). V has no hard shocked world at 12 producers (ruling 19). The
shocked regime therefore rests on the panel: the 4 development gate worlds of `ws_loaded` shocked in the frozen v3
registry, 3 episodes each, plus 1 world at 42. V's own 2 `ws_wide` shocked world-episodes at 42 stay in V's
`reading.json` (`ws_wide` shocked C_buy 1.243) and are not part of the combined reading.

**What it means.** The margins are not out of reach for a planner with hindsight on these worlds. Most of the room is
in when and how much input to buy:

| size | regime | from accepting | from routing | from buying | from investing |
|---|---|---|---|---|---|
| 12 | calm | +0.027 | +0.001 | +0.144 | +0.083 |
| 12 | shocked | +0.024 | 0.000 | +0.261 | +0.143 |

Each column is the step it adds to the ratio, from R through C_all.

`attainable` licenses stage 3 (the planner teacher). It does not promise that a learned policy reaches the bound.

**How it ran.** The run moved off the timing worker because its size rule picked a ccx13 (ruling 20). Under ruling 21
the timing worker is booked to RB unassigned.

| step | worker | what happened | vCPU-h | booked to |
|---|---|---|---|---|
| proof and timing | ccx23 178555019 | proof 11 / 11 identical, in memory (EPYC-Milan); both parts timed and sized to ccx13; `job.exit` 12 | 8.775 | RB unassigned |
| panel run | ccx13 178570026 | re-sized with billed 0.886, no cuts, stop 1.69 vCPU-h; ran 25 min; recompute MATCH | ccx13 total 7.661 | stage 2 |
| V run | same ccx13 | re-sized with billed 2.491, no cuts, stop 7.39 vCPU-h; ran 75 min, of 13,304 s allowed; recompute MATCH | (in the 7.661) | stage 2 |
| combined reading | same ccx13 | `--mode reading`, valid; `job.exit` 0 | (in the 7.661) | stage 2 |

V's 3 timing world-episodes and the panel's 2 were kept as plan rows and not solved again. The run played 19 of V's
22 world-episodes and 13 of the panel's 15.

**Stage 2 spend:** attempt 2's 0.79 + the ccx13's 7.661 = **8.45 of 15 vCPU-h**.

## Files

- `artifacts/`: `host.json`, `stamps`, `v.exit`, `job.exit`, `worker_check.log`, `v_select.log`, `v_valid.log`,
  `c_*.log`.
- `artifacts/v_select/`: `selection.json`, `selection_lock.json`, `valid_worlds.json`, `episodes.csv`, `spec.json`.
- `artifacts/ceiling/`: `timing.json`, `timing_rows.jsonl`, `sizes.json`, `rows.jsonl` (6 rows), `spec.json`,
  `traces/` (38 traces), `*.exit`.
- `artifacts/attempt-3/`: the timing worker's files (`v/`, `panel/` with `timing.json`, `sizes.json`, pass-A rows and
  traces; `proof.jsonl`); `artifacts/attempt-3/run/`: the ccx13 run (`v/`, `panel/` with `rows.jsonl`, `reading.json`,
  the run-time `sizes.json` and `sizes_timing.json`; `stage2/reading.json`, the combined reading; `stamps`, `job.exit`).
- `diagnostics/`: `threads_check.py` + `threads_check.jsonl` (a), `lp_size.py` + `lp_size.jsonl` (b).
- Notes: `openspec/changes/rebuild-learned-stack/notes/1.1.md` (V as run, ruling 19).
