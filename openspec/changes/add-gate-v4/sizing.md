# Sizing and the tranche G2 ledger (add-gate-v4)

Tranche **G2 = 240 vCPU-h** (110 in design.md D8; 170 by ruling 18; 240 by ruling 20, 2026-12-20), with a reserve line of **24** for freeze ledgers (10 until ruling 17; 16 until 2026-12-20, raised by the director when 13.461 was used). Stops = 1.5 × the
measured estimate; every booking is a worker's billed life.

## Ledger

| date | step | what | billed vCPU-h | step total | G2 total | reserve used |
|---|---|---|---:|---:|---:|---:|
| 2026-12-09 | 0 | pin check (`notes/pin-check.md`), on the research VM | 0 | 0 | 0 | 0 |
| 2026-12-09 | reserve | suite ledger of 1.1 / 1.4 + recording at 18d3657c (small worker 179746072, ccx23) | 1.298 | — | 1.298 | 1.298 |
| 2026-12-09 | 2 | EXP-0180 re-judging, ccx33 179749824 (stopped at its play timeout, 823 of 933 plays) | 6.584 | 6.584 | 7.882 | 1.298 |
| 2026-12-09 | 2 | EXP-0180 resume, ccx23 179758091 (110 plays; tail finished on the VM, 93ab7c46) | 1.688 | 8.272 | 9.570 | 1.298 |
| 2026-12-14 | reserve | suite ledger of 1.2 / 1.3 / 1.5 / 1.6, the preview options and their fixes at 2df270b9 (small worker 180518149, ccx23; 154 files green) | 1.275 | — | 10.845 | 2.573 |
| 2026-12-14 | 3 | EXP-0181 preview, ccx33 180520714 (run commit beae3962; estimate 5.72, stop 8.58) | 5.031 | 5.031 | 15.876 | 2.573 |
| 2026-12-14 | 3 | EXP-0182 labeller on the gate worlds, ccx23 180528053 (run commit 8d8796bd; estimate 3.97, stop 5.96) | 4.343 | 9.374 | 20.219 | 2.573 |
| 2026-12-14 | 3 | EXP-0183 routing check on `s6`, ccx23 180540420 (run commit 9f0e83af; estimate 2.33, stop 3.5) | 1.580 | 10.954 | 21.799 | 2.573 |
| 2026-12-19 | reserve | suite ledger of 6.1 / 6.2 at d317a705 (small worker 181722382, ccx23; 157 files, 156 green, `test_m6_fund_confirm` fixed at 6c4dcfd0) | 1.130 | — | 22.929 | 3.703 |
| 2026-12-19 | reserve | suite ledger at 85a47bb9 after 6.2's fixes (small worker 181724983, ccx23; 157 files green: `order_es_worlds` imports the probe driver, so its edit re-affected every seed-tier test) | 1.207 | — | 24.136 | 4.910 |
| 2026-12-19 | 6.2 | EXP-0186 world-space probe at 12, ccx33 181728273 (run commit f83a3e2c; timing estimate 4.766 at 256, no cut, guard 15) | 2.568 | 2.568 | 26.704 | 4.910 |
| 2026-12-19 | reserve | suite ledger of 7.1 at df982d8a (small worker 181764960, ccx23; 158 files green: the new leaf module `eval/gate_v4_worlds.py` and the seed tier) | 1.204 | — | 27.908 | 6.114 |
| 2026-12-19 | 7.2 | EXP-0187 corner read of `ws_heavy` at 12 and 42, ccx33 181768270 (run commit df1bacd4; timing estimate 8.274, stop 12.411, lowered from 30 by `lower_stop.sh`) | 4.922 | 4.922 | 32.830 | 6.114 |
| 2026-12-19 | reserve | suite ledger of 8.1 at 7d464550 (small worker 181778493, ccx23; 159 files green: the leaf module, `prescreen`, `registry`, the seed tier) | 1.192 | — | 34.022 | 7.306 |
| 2026-12-19 | 8.2 | EXP-0188 pre-screen of `ws_heavy`, ccx33 181781937 (run commit e54212b6; timing estimate 12.608, stop 18.912, lowered from 27 by `lower_stop.sh`) | 7.728 | 7.728 | 41.750 | 7.306 |
| 2026-12-20 | reserve | suite ledger of 9.1 / 9.2 at 0b517358 (small worker 181796472, ccx23; 160 files green: the draft registry v4, the block cells, the screen driver and its hooks) | 1.400 | — | 43.150 | 8.706 |
| 2026-12-20 | 9.2 | EXP-0189 screen of roster v4, ccx53 181799595 (run commit 7264e976): the timing step only (376 plays, 2,487 CPU-s); estimate 75.158 over the 55 line, exit 3 before wave 1 | 4.613 | 4.613 | 47.763 | 8.706 |
| 2026-12-20 | reserve | suite ledger of ruling 19 at c9dcb9eb (small worker 181801228, ccx23; 1 file green: `test_screen_v4`) | 0.231 | — | 47.994 | 8.937 |
| 2026-12-20 | 9.2 | EXP-0189 attempt 2, ccx53 181802137 (run commit 6268f19d; timing estimate 60.195, stop 90.293, lowered from 97.5 by `lower_stop.sh`; re-size 52.862): headroom passed | 48.577 | 53.190 | 96.571 | 8.937 |
| 2026-12-20 | reserve | 9.3's unconditional `full` at f1dc0735 (small worker 181813213, ccx23; 216 of 216 files green, no selection miss) | 1.285 | — | 97.856 | 10.222 |
| 2026-12-20 | reserve | suite ledger of 9.3 / 9.4 at dac694a5 (small worker 181817841, ccx23; 164 of 165 files green, `test_m6_fund_confirm` red: its exact list of the newest tier's sources missed 9.3's `gate_v4_registry`, fixed with the replay nit) | 1.398 | — | 99.254 | 11.620 |
| 2026-12-20 | reserve | suite ledger at e023ddfc after the fix (small worker 181820606, ccx23; `test_m6_fund_confirm` and `test_report_v4` green) | 0.464 | — | 99.718 | 12.084 |
| 2026-12-20 | 9.4 | EXP-0190 s6 report on set v4, ccx53 181821926 (run commit af9808f3): the timing step only (2,089 s CPU of plays + conversion measured); estimate 70.688 over the report line 65, exit 3 before the report | 4.231 | 4.231 | 103.949 | 12.084 |
| 2026-12-20 | reserve | suite ledger of 9.4c's test file at 54a19bb7 (small worker 181823415, ccx23; `test_reference_v4` green, its merge test included) | 0.441 | — | 104.390 | 12.525 |
| 2026-12-20 | reserve | suite ledger of 9.4c's review fixes at d087de70 (small worker 181825588, ccx23; `test_reference_v4` 6 green) | 0.508 | — | 104.898 | 13.033 |
| 2026-12-20 | reserve | suite ledger of ruling 22's line at 13229824 (small worker 181826672, ccx23; `test_reference_v4` 6 green) | 0.428 | — | 105.326 | 13.461 |
| 2026-12-20 | 9.4c | EXP-0191 the labeller's reference rows on set v4, ccx33 181827732 (run commit 984ee62c; timing estimate 18.372, stop 27.557, lowered from 37.5 by `lower_stop.sh`): 76 rows valid, recompute MATCH | 12.480 | 12.480 | 117.806 | 13.461 |
| 2026-12-20 | 9.4 | EXP-0190 attempt 2, ccx43 181824717 (run commit 2f3ad43c; timing estimate 54.343, stop 81.514, lowered from 97.5 by `lower_stop.sh`): reject | 45.231 | 49.462 | 163.037 | 13.461 |

## Planned (from `rebuild-learned-stack/notes/gate-screen-size-82.md`, sections 10 and 10.4)

| step | what | estimate | stop |
|---|---|---:|---:|
| 2 | the staged re-selection of the hard families (89 worlds, ccx33) | 5.89 | 8.84 |
| 3 | the preview read (sized in task 3.1; the director's 12902429: the candidate, U4, three members at 12, five at 42, the two extra at 42 dropped if the size passes 8) | ≤ 8 | — |
| 4 | the development screen (ordered by the director only) | 47.19 | 70.78 |
| 5.2 | the planner reference: 64 development gate world-episodes at 12, the 12 gate worlds at 42 at their first episode; own-plays basis, ccx23 | 4.74 | 7.11 |
