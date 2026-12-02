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
