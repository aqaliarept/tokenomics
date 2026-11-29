# Supervisor decisions: add-capacity-slack-read

- 2026-11-29, task 1.3 (before data). Approved as settled in notes/1.3.md: for a `mixed` reading the `unstable` flag
  uses the larger of the coordination and capacity shares (unstable when its 95% interval reaches 0.60); the prize
  denominator is the rows' delivered consumer units, partly delivered units of rejected orders reported apart; the
  size rule's setup time is a deliberate frozen value in v30 (1.4 picks it from EXP-0139's measured ccx33 setup,
  env build included); `traces/` goes under git-lfs. Recompute (with its re-solve sample) runs on the worker before
  the final pull and is run again locally after the worker is destroyed as the verification step (≈ 16 min on one
  core is acceptable for a check that re-solves recorded traces, not an experiment).
- 2026-11-29, task 1.3 review (before data). Approved, D5 definitions (reported only; stated in the result as
  `D5_NOTE`): *final* = the producer declares a product with consumer demand in the episode, *upstream* otherwise;
  "cycles in which consumer units were lost" = cycles inside a lost order's window (placement .. placement + TTL,
  clipped); stranded input capacity = Σ end-stock units × the product's per-unit capacity, one level, not recursive,
  smallest over the product's declarers — so it understates work that fed no delivery, and the note says so.
- 2026-11-29, task 1.4 (before data). Approved: the size rule's setup time is 145 s (EXP-0139's measured ccx33 setup
  incl. env build + final pull; archived add-ttl-price-read notes/3.1.md "Hetzner x86 finish"). The on-worker
  recompute (≈ 1.1–1.3 vCPU-h, 10 re-solves incl. two at 42) is not in the size estimate; it fits inside the 1.5×
  stop margin and is billed in 3.1's ledger row.

## 2026-11-29: 2.1's stop counts per attempt
2.1 used two ccx33 workers: attempt 1 was unreachable because `tailscale up --ssh` asked for a browser login, and attempt 2 ran the timing. Each stayed under the 1.5 vCPU-h stop counted from its own creation (0.77 and 1.44). Together they came to 2.207 vCPU-h.
Ruling: the stop applies per attempt, from that attempt's job start, and the one allowed retry gets a fresh stop. Both attempts are billed to the tranche, so B = 2.207 is correct in the size step. That leaves 33.8 of 36, above sizes.json's 17.15 stop. No rule changed.
For 3.1: do not pass `--ssh` to `tailscale up`. Check that public port 22 is unreachable. Make the wait loop's match exclude its own ssh command.
