# Tranche ledger: add-credit-horizon-test (40 vCPU-h, billed; raised from 30 for group 5)

| run | date | pod | billed vCPU-h | cumulative |
|---|---|---|---|---|
| 2.1 timing seed (EXP-0134) | 2026-11-27 | o3psc0zgkee18w (cpu5c, 4 vCPU, EUR-IS-1; created 12:37:15Z, terminated by 12:40:26Z, 191 s) | 0.22 | 0.22 |
| 3.1 direction test (EXP-0134) | 2026-11-27 | plh5av2s5crqu4 (secure cpu5c, 32 vCPU, EUR-IS-1, host 185.226.156.225); created 13:09:26Z (launch 13:09:24), SSH +28 s, upload 2 s, install 22 s, job 13:10:19–13:37:53 (27.6 min; stop 2,967 s from creation = 26.91 vCPU-h, not reached), 4 watchdog pulls, pulled + stopped + terminated by 13:37:58Z; lifetime 1,714 s; no stock refusal, no guard | 15.24 | 15.46 |
| 4.2 random-direction check (EXP-0135) | 2026-11-27 | la3bzt5tryfw1n (secure cpu5c, 32 vCPU, EUR-IS-1, host 185.226.157.245); created 15:36:28Z (launch 15:36:26), SSH +41 s, upload 3 s, install 27 s, job 15:37:39–15:49:25 (11.8 min; stop 1,547 s from creation = 14.29 vCPU-h − 60 s margin, not reached), 1 watchdog pull, pulled + stopped + terminated by 15:49:30Z; lifetime 782 s; no stock refusal, no guard | 6.96 | 22.42 |
| 5.2 fresh contrast (EXP-0136) | 2026-11-27 | w4fpynl3vql5vb (secure cpu5c, 32 vCPU, EUR-IS-1, host 185.226.157.247); created 18:03:15Z (launch 18:03:13), SSH +26 s, upload 3 s, install 28 s, job 18:04:12–18:19:57 (15.75 min; stop 1,879 s from creation = 17.24 vCPU-h − 60 s margin, not reached), 2 watchdog pulls, pulled + stopped + terminated by 18:20:03Z; lifetime 1,008 s; no stock refusal, no guard | 8.96 | 31.38 |
