# Tranche ledger: add-rl-fork-audit (15.5 vCPU-h, billed; user 2026-11-26 at 10, raised 2026-11-27 to 13.5, then 15.5)

| run | date | pod | billed vCPU-h | cumulative |
|---|---|---|---|---|
| 3.1 EXP-0040 re-read (prereg v21) | 2026-11-26 | jffvoj7wo7233d, secure cpu5c 2 vCPU, EUR-IS-1; created 23:04:33, SSH +11 s, upload 2 s, install 26 s, job 7 s (23:05:13–23:05:20), terminated 23:05:24; lifetime ≈ 53 s | 0.03 | 0.03 |
| 5.1 E5 (prereg v22, EXP-0132) | 2026-11-26 | p7scledu5kdxsl, secure cpu5c 4 vCPU, EUR-IS-1; created 23:06:03, SSH +12 s, upload 45 s (1.14 GB staged, ≈ 21 MB/s), install 27 s, job 51 s (23:07:27–23:08:18), terminated 23:08:23; lifetime ≈ 141 s | 0.16 | 0.19 |
| 7.1 timing seed (prereg v23, EXP-0133) | 2026-11-26 | t8509bdwgn4cbu, secure cpu5c 4 vCPU, EUR-IS-1; created 23:12:23, SSH +26 s, upload 2 s, install 24 s, job 9 min 47 s (23:13:16–23:23:03), terminated 23:23:08; lifetime ≈ 10.8 min; hard stop 15 min = 1.0 vCPU-h, above sizing.md's 0.5 because the upper estimate was ≈ 10 min (42-producer task at H 200 dominates: EXP-0131's 24.2 s/episode × up to 2.6×; `timing.json` is written only at the end) | 0.72 | 0.91 |
| 8.1 audit, attempt 1: ABORTED in setup, no data (EXP-0133) | 2026-11-27 | 112kspjqxf8zb4, secure cpu5c 16 vCPU, EUR-IS-1. Created 01:41:55, SSH +41 s, upload 4 s. The env install (venv + `pip install -e .[train]`) printed nothing for 5 min, and the watchdog's 5-min install bound killed it at 01:47:41 (earlier installs took 24–27 s). Stopped and terminated 01:47:43; lifetime ≈ 5.8 min; no job started. A retry does not fit the registered size rule: `--mode size --billed-vcpu-h 2.47` gives `run: false`, routing 202 < 250 | 1.56 | 2.47 |

Notes: an earlier 3.1 attempt the same day (22:40) created no pod. REST v1 (`rest.runpod.io`) had been retired
(infra-1), so it billed 0. Durations come from the timestamped launcher logs
(`experiments/EXP-0040-rollout-target-stability/artifacts/reread/launch.log`,
`experiments/EXP-0132-m6-e5-baseline/artifacts/launch.log`). Billed = lifetime × vCPU, rounded up.
