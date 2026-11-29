# Tranche ledger: add-capacity-slack-read (36 vCPU-h of worker life)

| run | date | worker | vCPU-h | EUR | cumulative vCPU-h |
|---|---|---|---|---|---|
| 2.1 timing, attempt 1 (`worker-slack21`, unreachable: Tailscale SSH check; no job run) | 2026-11-29 | ccx33 hel1 (id 178198980), 12:44:02Z → 12:49:47Z, 346 s | 0.769 | 0.018 prorated (0.1883 billed, 1 started h) | 0.769 |
| 2.1 timing, attempt 2 (`worker-slack21b`, the timing) | 2026-11-29 | ccx33 hel1 (id 178199580), 12:50:26Z → 13:01:13Z, 647 s | 1.438 | 0.034 prorated (0.1883 billed, 1 started h) | 2.207 |
| 3.1 the read (`worker-slack31`; 576 replays, 480 bounded episodes, on-worker recompute MATCH) | 2026-11-29 | ccx33 hel1 (id 178200928), 13:05:46Z → 13:59:19Z, 3,213 s | 7.140 | 0.168 prorated (0.1883 billed, 1 started h) | 9.347 |
