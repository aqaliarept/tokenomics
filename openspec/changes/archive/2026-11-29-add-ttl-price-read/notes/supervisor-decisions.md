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
- 2026-11-28, task 3.1 (infra, after attempt 1's pod was deleted by RunPod mid-read; 256 / 1,728 reading rows saved
  blind). Decision: blind resume per notes/1.3.md on the same `--out-dir` copy, inside task 3.1's remaining stop
  (20.95 − 9.03 billed = 11.92 vCPU-h). Pod shape: cpu5c 32 vCPU in EUR-IS-1, retried for up to ~30 min; if still
  out of stock, cpu5c 16 vCPU in EUR-IS-1 with `--workers 16` (run.json pins no worker count; billing per vCPU-h is
  roughly shape-independent; the watchdog limit stays in vCPU-h: 11.92 / vCPU hours). No other data center (unpinned
  pods lost SSH before). No rerun from scratch: the saved rows were not read.
- 2026-11-28, task 3.1 (supersedes the previous entry's fallback). The director found, and the supervisor confirmed
  with `runpodctl user`, a negative RunPod balance (clientBalance −0.065 USD, spend/hr 0, no pods): the likely cause
  of the pod deletion and of the refused creates. Create retries stopped; no 16-vCPU fallback. The blind resume
  waits for the user's top-up and a positive `runpodctl user` check, then runs as planned (EUR-IS-1, 32 vCPU first,
  inside 3.1's remaining stop of 11.92 vCPU-h).
- 2026-11-28, task 3.1 (after the read; records only). Accepted: the Python patch release and numpy version of the
  screen (RunPod, not recorded) and of the reading rows (Hetzner ccx33: Python 3.12.3, numpy 2.5.5; torch 2.15.0+cpu
  and the `.[train,lp]` extras the same on both). No reading row depends on it: screening rows never enter a
  reading, and the 256 RunPod reading rows replay identically on the ccx33 (256 / 256).
