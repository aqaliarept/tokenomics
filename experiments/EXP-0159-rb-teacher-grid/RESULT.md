# EXP-0159: the forecast planner's T runs (rebuild-learned-stack 3.1, rulings 23 and 24)

## Attempt 2 (T-hard extended; grid, swap and timing played)

**Plain English.** The forecast planner (the teacher that plans production and buying on a forecast of consumer
demand) has three settings: the forecast rule (trailing mean or a periodic pattern), how many cycles ahead it plans
(H 5 or 8) and how much weight the forecast orders carry (w 0.5 or 0.9). The question was which of the 8 combinations
to pin, chosen only on hard training worlds, so that nothing about the teacher is tuned on the worlds that later judge
it. A "hard" world (T-hard) is a 12-producer `ws_loaded` training world where the hand-written reference
(`k5_rf5x` × `makeable_split`) rejects at least 10% of the consumer orders on its first episode. Attempt 1 found only 5;
the authorised extension continued T's `ws_loaded` 12 stream and found 11 more, so **16 T-hard worlds** decided (gate
12).

**The answer: the settings barely matter, and the pinned rule picks the cheapest one, `forecast|mean|5|0.5`.** All 8
combinations are within 3 standard errors of the best on T-hard (the best is `periodic|8|0.5`, 8,177 units against the
chosen 8,025; difference −153, SE 79). The pre-registered rule breaks such a tie towards mean, then H 5, then w 0.5,
so the chosen combination is `mean|5|0.5`. It is also the one combination with the lowest units and one death on
T-hard (`calm-082`, episode 547602183; `mean|5|0.9` dies there too). The rule does not read deaths; that is recorded
here, not acted on. Against the reference's larger member R (8,205 units on T-hard), every combination is level
(the chosen one −181, SE 185).

**The swap table answers "which of the planner's decisions loses to the reference's".** Each cell is buying | routing
| accept, each by the planner (P), the reference (R) or, for buying, `k5_rf5x`'s own asks (K). K|R|R equals R's
`makeable_split` member on all 16 world-episodes (check holds).
- Under the planner's own buying, its routing and its accept are level with the reference's (P|P|R vs P|R|R −227,
  SE 105; P|P|P vs P|P|R +275, SE 199). The full planner (P|P|P, 8,025) is level with the reference (K|R|R, 8,146).
- **The planner's accept only works with its own routing.** With the reference's routing it declines the bids it did
  not plan: P|R|P 1,780 units (7 of 16 dead), K|R|P 197 (15 dead).
- **The second loss** (ruling 23: the planner's routing under the reference's buying): K|P|R loses 1,145 units to
  K|R|R (SE 301), on all 16 worlds; K|P|P loses a further 3,015 (SE 636) with 11 of 16 dead. **Cause, from the rows:
  with `k5_rf5x`'s asks fixed in the program (`kbuy`), the program is unsolved in many cycles** (K|P|R 24 of 100
  cycles on average, up to 94; under the planner's own buying 0). An unsolved cycle leaves an empty plan: nothing is
  routed by plan, and the planner's accept declines every bid, investment bids included (K|P|P investment rejection
  0.49 against 0.002 in K|P|R; capacity runs down, r_end 0.31). The two largest routing losses are the worlds with the
  most unsolved cycles (calm-021 −4,634 at 94; calm-044 −3,383 at 72). Worlds with 1–3 unsolved cycles still lose
  250–750 units; that residual is not yet diagnosed (the rows carry no per-cycle solver status). `kbuy` is a reported
  arm; the teacher plays its own buying, where no cycle was unsolved.

**Seconds per episode** (ccx23, under load, horizon 100):
- 12 producers (grid, 83 world-episodes each): chosen combination mean 9.1 s (max 22.2), H 8 about 12.5–13 s (max 43),
  the reference members about 2.8 s.
- 42 producers (timing, two T world-episodes): chosen 148 / 287 s, `future` 152 / 258 s, `visible` 70 / 91 s,
  `kbuy` 115 / 204 s (226 / 308 units: it collapses at 42 as at 12), reference `makeable_split` 42 / 58 s.

**A correction found before this run (`realised()`, a56895d1).** The clairvoyant arm's input `realised()` first read
cycle c's consumer order as `schedule[c % len]`; cycles count from 1 and a consumer's first order is its schedule's
entry 0, so the arm put cycle c + 1's order at cycle c (every order one cycle early). The leak test with `future` as its negative control found it and
the fix (`schedule[(c - 1) % len]`, checked against the recorded orders) went in before attempt 1. No reported number
was ever computed with the wrong index.

- **Run:** ccx23 178643131, commit fde1e05c, 10:03–10:52Z 2026-12-02; worker life **3.405 vCPU-h** (stage 3;
  guard 7.5). Every phase exited 0; `recompute`: grid, swap, timing MATCH.
- **Extension** (`teacher/extension/`): 107 more `ws_loaded` 12 draws read in the pinned order (2 calm : 1 shocked),
  11 kept, locked (`extension_lock.json`); the pool's seeds are reserved (`rb_train_extension`).
- **Choice** (`teacher/grid/choice.json`): `chosen` `forecast|mean|5|0.5`, the T-hard table and the all-T table
  (`table_all_t`, 83 world-episodes: every combination level with R, chosen −4, SE 37).
- **Stage 3 spent on EXP-0159:** attempt 1 0.342 + attempt 2 3.405 = **3.747 vCPU-h** (the ledger runs booked to
  stage 3 are recorded in their commits).

**Files** (`artifacts/attempt-2/`): `host.json`, `stamps`, `job.exit`, `recompute.log`, `worker_check.log`;
`teacher/extension/{extension.json, extension_lock.json, rows.jsonl}`, `teacher/grid/{spec.json, rows.jsonl,
hardness.json, choice.json}`, `teacher/swap/{spec.json, rows.jsonl, swap.json}`,
`teacher/timing/{spec.json, rows.jsonl, timing.json}`, the `*.exit` markers.

## Attempt 1 (stopped at the T-hard count gate)

**Plain English.** Before choosing the forecast planner's settings, the run measures which of the training (T)
worlds are hard enough to tell the settings apart: a `ws_loaded` 12-producer T world counts as hard when the
hand-written reference (`k5_rf5x` × `makeable_split`) rejects at least 10% of the consumer orders on its first episode
(ruling 24's addition). At least 12 such worlds must decide the choice. Only 5 of T's 48 `ws_loaded` worlds reach 10%,
so the run stopped there, as pre-registered: no grid, no fallback to all of T. Nothing was chosen.

- **What was measured** (ccx23 178631443, run commit 17af3474; R's two members on every 12-producer T world, first
  episode, horizon 100): `k5_rf5x` × `makeable_split` rejection rates per world in `artifacts/teacher/grid/hardness.json`.
  - `ws_loaded` (48 worlds): median 2.8%, maximum 41.5%; 16 worlds at ≥ 5%, **5 at ≥ 10%** (calm-009, calm-010,
    calm-021, calm-028, shocked-258).
  - `sparse_wide` (24 worlds): median 0.4%, maximum 2.1%.
- **Cost:** worker life 0.342 vCPU-h (worker check 41 s, R's pass 111 s); stage 3.
- **Next** is the superviser's and the director's: continue T's `ws_loaded` 12 streams (ruling 24's separate step:
  up to 16 found or 192 more candidates, fewer than 8 found → stop), or another hardness line.

**Files** (`artifacts/`): `host.json`, `stamps`, `job.exit` (14 `too_few_hard`), `worker_check.log`;
`teacher/grid/{spec.json, rows.jsonl (R's 144 rows), hardness.json}`, `teacher/grid.exit` (4).
