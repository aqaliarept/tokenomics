# Supervisor decisions: add-event-store

## 2026-11-30: the branch review must check these explicitly (director)
- A deep-copied `RecordingSystem`, stepped apart from the original, must leave the original's record unchanged (DIAGNOSTICS 22). Add the test if it is missing.
- A recording system with an eval observer that wraps `start_ordering` (EXP-0142's `FundObserver`) must give the same rows as without it. One test with both attached.
- Nothing may build a recording system except through `build_system(..., record_events=True)`.
- The replay under a different `PYTHONHASHSEED` stays a permanent test.
- Task 3.1 needs no timing or size step. The watchdog enforces the stop from job start: 6 vCPU-h billed, 45 min of a `ccx33`. 3.1 also waits for the user's bucket keys.
- Order: the review and the merge happen only after EXP-0143 is through.

## 2026-11-30: 42-producer event replay (director)
- Before commit 98bd37dd (add-producer-market-observations, DIAGNOSTICS 44) the event replay acted in configuration order, which differs from the recorded order at 42 producers (`p0_10` sorts before `p0_2`); every 42-producer event replay would have diverged. No record claims one. Task 3.1's 42-producer replay sample is the first real check of an event replay at 42 producers on recorded episodes; its RESULT.md says so.
