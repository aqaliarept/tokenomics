# Supervisor decisions: add-m6-independent-read

- 2026-11-27, task 1.1 → 2.1 (timing worlds). tasks.md 2.1 asks for "one drawn world per size that the draw
  rule ranks after the pool". A Latin-hypercube draw changes with the pool size, so "index 192+" of the same
  draw does not exist without changing the pool. Decision: the timing worlds are drawn under their own atlas
  name `m6-indep-v1-timing` (same generator, same reserved-seed skip, never a pool world), which keeps the
  task's intent (timing never touches a pool world). Their seeds are excluded from the pool's eligibility only
  by construction (another name); 1.4 reserves them with the set.
