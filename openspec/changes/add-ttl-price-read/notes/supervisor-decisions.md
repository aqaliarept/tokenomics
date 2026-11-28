# Supervisor decisions: add-ttl-price-read

- 2026-11-28, tasks 1.1 → 2.1 (timing worlds). As in add-m6-independent-read: a Latin-hypercube draw changes with
  the pool size, so "a world the draw rule ranks after the pool" does not exist without changing the pool. The
  timing worlds are drawn under their own atlas name `m6-ttl-v1-timing` (same generator, same reserved-seed
  skip, never a pool world); task 1.3 reserves their seeds with the set.
