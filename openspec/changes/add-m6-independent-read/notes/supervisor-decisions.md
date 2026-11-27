# Supervisor decisions: add-m6-independent-read

- 2026-11-27, task 1.1 → 2.1 (timing worlds). tasks.md 2.1 asks for "one drawn world per size that the draw
  rule ranks after the pool". A Latin-hypercube draw changes with the pool size, so "index 192+" of the same
  draw does not exist without changing the pool. Decision: the timing worlds are drawn under their own atlas
  name `m6-indep-v1-timing` (same generator, same reserved-seed skip, never a pool world), which keeps the
  task's intent (timing never touches a pool world). Their seeds are excluded from the pool's eligibility only
  by construction (another name); 1.4 reserves them with the set.
- 2026-11-27, task 1.2 review (size estimate, before data). The size rule prices the bar screen at every draw that
  passes the load filter (137 at 12, 63 at 42) instead of sizing.md's "about 80 / 40", so the estimate and the
  hard stop cannot understate a screen that has to play the whole loaded pool (+~0.45 vCPU-h at sizing.md's
  rates). Cut order, floors and limit unchanged; sizes.json reports both figures. Not one of the user's four
  planning assumptions.
