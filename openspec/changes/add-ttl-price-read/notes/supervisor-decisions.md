# Supervisor decisions: add-ttl-price-read

- 2026-11-28, tasks 1.1 → 2.1 (timing worlds). As in add-m6-independent-read: a Latin-hypercube draw changes with
  the pool size, so "a world the draw rule ranks after the pool" does not exist without changing the pool. The
  timing worlds are drawn under their own atlas name `m6-ttl-v1-timing` (same generator, same reserved-seed
  skip, never a pool world); task 1.3 reserves their seeds with the set.
- 2026-11-28, task 1.1 (before data). Approved: the size rule prices the bar screen at every draw that passes the
  load filter (133 / 64), as v27 did, with sizing.md's 80 / 40 figure reported beside it; digests compared across
  arms, TTLs and replicates of each world-episode (D3's wording); the screen priced from the bar's TTL-2 time on the
  timing episode; 32 pod workers and 240 s setup as v27; no held-out ledger (D7 names none).
- 2026-11-28, task 1.3 constraint. Adding the read's seeds to the set later runs avoid must not void the closed
  pre-registrations v27 / v28 or their recomputes (they rebuild / fingerprint `order_es_worlds.reserved_seeds`).
  1.3 chooses a mechanism that keeps both valid (e.g. a source that closed pre-registrations exclude by name, or a
  separate later-sources registry that new drivers include) and shows v27, v28 and EXP-0137 / EXP-0138 recompute
  still pass.
