# Pre-flight count (task 6.5): which world-episodes can be forked for the second future

Config only: every row comes from the world configuration (`eval.routing_audit.job_config(job)`); no env was
reset or stepped. Jobs = `m6_stage0.world_episodes` on the training set `EXP-0058-es-gradient-probe/bar` and
atlas v2 (`EXP-0052-headroom-atlas-confirm/reclassified/atlas_v2.json`, content hash `220886a7…`);
`m6_stage0.stage0_seeds` reproduces EXP-0130's 24 world-episodes exactly (same order as its
`episode_rows.jsonl`).

**Definitions.** *Fork rule accepts* = the demand pattern is not one `env/future_fork.py` refuses
(`REFUSED_PATTERNS` = moving hit, regime switch). *Resample changes demand* = the fork rule accepts and the world
has at least one randomized consumer (`ConsumerConfig.is_randomized`): `resample_future_demand` redraws only
those consumers' unconsumed tail, so a world of scripted consumers keeps its demand (its second future equals the
first). *Can be forked for the second future* = both (supervisor ruling 6, 2026-11-26). *Shocks* = the config
has a shock model (`shocks-i`: 2 generators, 0 explicit events; equals the `shocked` regime on every row).

## Result

- **15 of EXP-0130's 24 world-episodes can be forked for the second future** (≥ 12): no train-split
  world-episodes are added, and the main sample stays EXP-0130's 24 (D6, D7).
- **5 are refused by the fork rule** (left out of the second-future subsample and counted, D6):
  ws-atlas-v1-12-0321 (hit), ws-atlas-v1-12-0365 (switch), ws-m4-es-train-v1-12-0014 (switch),
  ws-m4-es-train-v1-12-0021 (hit, shocked), ws-m4-es-train-v1-12-0033 (switch).
- **4 are accepted but scripted** (0 randomized consumers; a resample changes nothing): ws-atlas-v1-12-0005,
  ws-atlas-v1-12-0094 (shocked), ws-atlas-v1-12-0176, ws-m4-es-train-v1-12-0000. Kept with the per-row flag
  `sf_changed_demand: false` (ruling 6); their Δ2 equals Δ1 by construction.
- By regime, the 15 forkable: 5 calm, 10 shocked. The 19 accepted (forkable + scripted): 8 calm, 11 shocked.
- All 112 train-split 12-producer world-episodes: 66 forkable, 28 refused (13 hit, 15 switch), 18 scripted.
- 42 producers (no second future at 42, design D7 / sizing.md): 26 of 38 world-episodes forkable. The registered
  42 sample = the first 3 of `stage0_seeds`' 42 seeds (sizing.md: 3, ruling 3): ws-atlas-v1-42-0000 (hit),
  ws-atlas-v1-42-0031 (hit), ws-atlas-v1-42-0037 (calm, B9). Patterns do not matter there (gates and routing
  forks on the realised future only).

## Consequence for the second-future count (frozen in v23; see notes/6.6.md)

sizing.md's second-future counts (gates 634, accept turn 422, routing 288) assume all 24 world-episodes. Drawn as
40% of the singles in the 19 accepted world-episodes only, routing would hold 0.4 × 19 × 30 = 228 < the 250 floor
at the default sizes, and the size rule would refuse the audit before any cut. v23 therefore keeps sizing.md's
**counts** (0.4 × each class's singles over all 24) and draws them only from the 19 accepted world-episodes
(≈ 50.5% of their singles); the estimate charges exactly those forks and caps the floor count at what the
accepted world-episodes hold. Flagged to the supervisor as an interpretation (no threshold changed).

## How additions would be chosen (not triggered)

Had fewer than 12 qualified: take, in the training list's order (`m6_imitation._training` on EXP-0058 bar, the
registered train split, minus the monitor set), the world-episodes at offsets 1, 2, 3 of each stride-4 block
(`j12[1::4]`, then `j12[2::4]`, `j12[3::4]`), keeping the first ones that can be forked for the second future,
until 12 of the sample can; they enter `worlds_12` in v23 after the 24.

## Reproduce

```
cd /srv/research/tokenomics/tokenomics && env ../.venv/bin/python <script>   # config only, ~10 s
# for each job of m6_stage0.world_episodes(EXP-0058 bar, atlas v2): cfg = routing_audit.job_config(job);
# randomized = [c for c in cfg.consumers if c.is_randomized]; accepts = cfg.demand_pattern is None or
# cfg.demand_pattern.kind not in future_fork.REFUSED_PATTERNS; resample changes = accepts and randomized
```

## EXP-0130's 24 world-episodes (the main sample)

| # | world | episode | regime | randomized / consumers | pattern | drift j | shocks | fork rule accepts | resample changes demand |
|---|---|---|---|---|---|---|---|---|---|
| 1 | ws-atlas-v1-12-0005 | 78907865 | calm | 0 / 4 | — | — | no | yes | no |
| 2 | ws-atlas-v1-12-0094 | 329380138 | shocked | 0 / 2 | — | — | yes | yes | no |
| 3 | ws-atlas-v1-12-0139 | 1722148477 | calm | 3 / 3 | burst | — | no | yes | yes |
| 4 | ws-atlas-v1-12-0176 | 434046227 | calm | 0 / 3 | — | — | no | yes | no |
| 5 | ws-atlas-v1-12-0302 | 1504978459 | shocked | 19 / 19 | burst | — | yes | yes | yes |
| 6 | ws-atlas-v1-12-0321 | 1658267042 | calm | 5 / 5 | hit | — | no | no | no |
| 7 | ws-atlas-v1-12-0344 | 1362234023 | shocked | 19 / 19 | burst | — | yes | yes | yes |
| 8 | ws-atlas-v1-12-0365 | 35744542 | calm | 5 / 5 | switch | — | no | no | no |
| 9 | ws-atlas-v1-12-0392 | 1170551273 | calm | 9 / 9 | — | 0.34 | no | yes | yes |
| 10 | ws-atlas-v1-12-0436 | 1177397051 | shocked | 7 / 7 | — | 0.34 | yes | yes | yes |
| 11 | ws-m4-es-train-v1-12-0000 | 1901237609 | calm | 0 / 10 | — | — | no | yes | no |
| 12 | ws-m4-es-train-v1-12-0004 | 1697262129 | shocked | 12 / 12 | — | — | yes | yes | yes |
| 13 | ws-m4-es-train-v1-12-0006 | 884936205 | calm | 10 / 10 | — | 0.34 | no | yes | yes |
| 14 | ws-m4-es-train-v1-12-0008 | 764830141 | shocked | 8 / 8 | seasonal | — | yes | yes | yes |
| 15 | ws-m4-es-train-v1-12-0011 | 1606396417 | calm | 6 / 6 | burst | — | no | yes | yes |
| 16 | ws-m4-es-train-v1-12-0014 | 226572137 | calm | 9 / 9 | switch | — | no | no | no |
| 17 | ws-m4-es-train-v1-12-0017 | 541812697 | shocked | 5 / 5 | — | — | yes | yes | yes |
| 18 | ws-m4-es-train-v1-12-0021 | 987311617 | shocked | 13 / 13 | hit | — | yes | no | no |
| 19 | ws-m4-es-train-v1-12-0023 | 2093456601 | calm | 3 / 3 | burst | — | no | yes | yes |
| 20 | ws-m4-es-train-v1-12-0025 | 2859859 | shocked | 20 / 20 | — | — | yes | yes | yes |
| 21 | ws-m4-es-train-v1-12-0030 | 13822738 | shocked | 9 / 9 | — | — | yes | yes | yes |
| 22 | ws-m4-es-train-v1-12-0033 | 680765608 | calm | 20 / 20 | switch | — | no | no | no |
| 23 | ws-m4-es-train-v1-12-0036 | 1529919415 | shocked | 6 / 6 | seasonal | — | yes | yes | yes |
| 24 | ws-m4-es-train-v1-12-0040 | 1096523584 | shocked | 15 / 15 | seasonal | — | yes | yes | yes |

## The other 88 train-split 12-producer world-episodes (candidates; m6_imitation._training on EXP-0058 bar, in order)

| index | world | episode | regime | randomized / consumers | pattern | drift j | shocks | fork rule accepts | resample changes demand |
|---|---|---|---|---|---|---|---|---|---|
| 1 | ws-atlas-v1-12-0060 | 401879355 | shocked | 7 / 7 | burst | — | yes | yes | yes |
| 2 | ws-atlas-v1-12-0060 | 91735197 | shocked | 7 / 7 | burst | — | yes | yes | yes |
| 3 | ws-atlas-v1-12-0094 | 1184750839 | shocked | 0 / 2 | — | — | yes | yes | no |
| 5 | ws-atlas-v1-12-0111 | 1121817825 | shocked | 8 / 8 | burst | — | yes | yes | yes |
| 6 | ws-atlas-v1-12-0111 | 1889601261 | shocked | 8 / 8 | burst | — | yes | yes | yes |
| 7 | ws-atlas-v1-12-0121 | 72674252 | calm | 19 / 19 | — | 0.34 | no | yes | yes |
| 9 | ws-atlas-v1-12-0139 | 1946809725 | calm | 3 / 3 | burst | — | no | yes | yes |
| 10 | ws-atlas-v1-12-0155 | 1281933034 | calm | 0 / 2 | — | — | no | yes | no |
| 11 | ws-atlas-v1-12-0155 | 474856157 | calm | 0 / 2 | — | — | no | yes | no |
| 13 | ws-atlas-v1-12-0230 | 656461431 | shocked | 2 / 2 | burst | — | yes | yes | yes |
| 14 | ws-atlas-v1-12-0254 | 1942251076 | shocked | 0 / 18 | — | — | yes | yes | no |
| 15 | ws-atlas-v1-12-0254 | 501535922 | shocked | 0 / 18 | — | — | yes | yes | no |
| 17 | ws-atlas-v1-12-0308 | 1275641963 | calm | 7 / 7 | seasonal | — | no | yes | yes |
| 18 | ws-atlas-v1-12-0308 | 203183553 | calm | 7 / 7 | seasonal | — | no | yes | yes |
| 19 | ws-atlas-v1-12-0321 | 575329393 | calm | 5 / 5 | hit | — | no | no | no |
| 21 | ws-atlas-v1-12-0340 | 1373890141 | shocked | 3 / 3 | seasonal | — | yes | yes | yes |
| 22 | ws-atlas-v1-12-0340 | 201539679 | shocked | 3 / 3 | seasonal | — | yes | yes | yes |
| 23 | ws-atlas-v1-12-0344 | 200096335 | shocked | 19 / 19 | burst | — | yes | yes | yes |
| 25 | ws-atlas-v1-12-0352 | 403398096 | shocked | 20 / 20 | switch | — | yes | no | no |
| 26 | ws-atlas-v1-12-0361 | 1871882284 | calm | 7 / 7 | — | — | no | yes | yes |
| 27 | ws-atlas-v1-12-0361 | 1839507911 | calm | 7 / 7 | — | — | no | yes | yes |
| 29 | ws-atlas-v1-12-0365 | 737650482 | calm | 5 / 5 | switch | — | no | no | no |
| 30 | ws-atlas-v1-12-0391 | 1645040764 | shocked | 22 / 22 | switch | — | yes | no | no |
| 31 | ws-atlas-v1-12-0391 | 406766145 | shocked | 22 / 22 | switch | — | yes | no | no |
| 33 | ws-atlas-v1-12-0392 | 1349000731 | calm | 9 / 9 | — | 0.34 | no | yes | yes |
| 34 | ws-atlas-v1-12-0408 | 788229651 | calm | 17 / 17 | seasonal | — | no | yes | yes |
| 35 | ws-atlas-v1-12-0408 | 517154806 | calm | 17 / 17 | seasonal | — | no | yes | yes |
| 37 | ws-atlas-v1-12-0483 | 1897978398 | shocked | 8 / 8 | — | — | yes | yes | yes |
| 38 | ws-atlas-v1-12-0483 | 463951027 | shocked | 8 / 8 | — | — | yes | yes | yes |
| 39 | ws-m4-es-train-v1-12-0000 | 867835099 | calm | 0 / 10 | — | — | no | yes | no |
| 41 | ws-m4-es-train-v1-12-0002 | 1600056319 | calm | 0 / 21 | — | — | no | yes | no |
| 42 | ws-m4-es-train-v1-12-0003 | 1973389111 | calm | 22 / 22 | seasonal | — | no | yes | yes |
| 43 | ws-m4-es-train-v1-12-0003 | 192798404 | calm | 22 / 22 | seasonal | — | no | yes | yes |
| 45 | ws-m4-es-train-v1-12-0004 | 47747607 | shocked | 12 / 12 | — | — | yes | yes | yes |
| 46 | ws-m4-es-train-v1-12-0005 | 2141806174 | calm | 21 / 21 | — | — | no | yes | yes |
| 47 | ws-m4-es-train-v1-12-0005 | 200560606 | calm | 21 / 21 | — | — | no | yes | yes |
| 49 | ws-m4-es-train-v1-12-0006 | 605551684 | calm | 10 / 10 | — | 0.34 | no | yes | yes |
| 50 | ws-m4-es-train-v1-12-0007 | 1480498576 | shocked | 21 / 21 | burst | — | yes | yes | yes |
| 51 | ws-m4-es-train-v1-12-0007 | 1468423735 | shocked | 21 / 21 | burst | — | yes | yes | yes |
| 53 | ws-m4-es-train-v1-12-0010 | 876698142 | calm | 6 / 6 | switch | — | no | no | no |
| 54 | ws-m4-es-train-v1-12-0010 | 583449320 | calm | 6 / 6 | switch | — | no | no | no |
| 55 | ws-m4-es-train-v1-12-0011 | 960545693 | calm | 6 / 6 | burst | — | no | yes | yes |
| 57 | ws-m4-es-train-v1-12-0013 | 2081303446 | calm | 10 / 10 | hit | — | no | no | no |
| 58 | ws-m4-es-train-v1-12-0013 | 1124120002 | calm | 10 / 10 | hit | — | no | no | no |
| 59 | ws-m4-es-train-v1-12-0014 | 362098158 | calm | 9 / 9 | switch | — | no | no | no |
| 61 | ws-m4-es-train-v1-12-0016 | 1929968846 | calm | 0 / 14 | — | — | no | yes | no |
| 62 | ws-m4-es-train-v1-12-0016 | 289538502 | calm | 0 / 14 | — | — | no | yes | no |
| 63 | ws-m4-es-train-v1-12-0017 | 986813588 | shocked | 5 / 5 | — | — | yes | yes | yes |
| 65 | ws-m4-es-train-v1-12-0018 | 1719590143 | calm | 10 / 10 | burst | — | no | yes | yes |
| 66 | ws-m4-es-train-v1-12-0019 | 1596548953 | shocked | 15 / 15 | hit | — | yes | no | no |
| 67 | ws-m4-es-train-v1-12-0019 | 1975693812 | shocked | 15 / 15 | hit | — | yes | no | no |
| 69 | ws-m4-es-train-v1-12-0021 | 1658926801 | shocked | 13 / 13 | hit | — | yes | no | no |
| 70 | ws-m4-es-train-v1-12-0022 | 1360957404 | calm | 2 / 2 | — | 0.34 | no | yes | yes |
| 71 | ws-m4-es-train-v1-12-0022 | 1267846658 | calm | 2 / 2 | — | 0.34 | no | yes | yes |
| 73 | ws-m4-es-train-v1-12-0023 | 550589643 | calm | 3 / 3 | burst | — | no | yes | yes |
| 74 | ws-m4-es-train-v1-12-0024 | 2125857552 | calm | 2 / 2 | seasonal | — | no | yes | yes |
| 75 | ws-m4-es-train-v1-12-0024 | 1873501390 | calm | 2 / 2 | seasonal | — | no | yes | yes |
| 77 | ws-m4-es-train-v1-12-0025 | 1916808878 | shocked | 20 / 20 | — | — | yes | yes | yes |
| 78 | ws-m4-es-train-v1-12-0029 | 320565123 | calm | 6 / 6 | — | — | no | yes | yes |
| 79 | ws-m4-es-train-v1-12-0030 | 609567904 | shocked | 9 / 9 | — | — | yes | yes | yes |
| 81 | ws-m4-es-train-v1-12-0032 | 658778403 | calm | 2 / 2 | burst | — | no | yes | yes |
| 82 | ws-m4-es-train-v1-12-0032 | 1352823277 | calm | 2 / 2 | burst | — | no | yes | yes |
| 83 | ws-m4-es-train-v1-12-0033 | 141870395 | calm | 20 / 20 | switch | — | no | no | no |
| 85 | ws-m4-es-train-v1-12-0034 | 105493452 | shocked | 17 / 17 | — | — | yes | yes | yes |
| 86 | ws-m4-es-train-v1-12-0034 | 941602896 | shocked | 17 / 17 | — | — | yes | yes | yes |
| 87 | ws-m4-es-train-v1-12-0036 | 1970093950 | shocked | 6 / 6 | seasonal | — | yes | yes | yes |
| 89 | ws-m4-es-train-v1-12-0037 | 1727519464 | shocked | 2 / 2 | hit | — | yes | no | no |
| 90 | ws-m4-es-train-v1-12-0037 | 1783463990 | shocked | 2 / 2 | hit | — | yes | no | no |
| 91 | ws-m4-es-train-v1-12-0040 | 1818130039 | shocked | 15 / 15 | seasonal | — | yes | yes | yes |
| 93 | ws-m4-es-train-v1-12-0041 | 526415511 | calm | 7 / 7 | — | 0.34 | no | yes | yes |
| 94 | ws-m4-es-train-v1-12-0041 | 1361968267 | calm | 7 / 7 | — | 0.34 | no | yes | yes |
| 95 | ws-m4-es-train-v1-12-0044 | 1092109868 | shocked | 0 / 19 | — | — | yes | yes | no |
| 96 | ws-m4-es-train-v1-12-0045 | 66994023 | shocked | 0 / 15 | — | — | yes | yes | no |
| 97 | ws-m4-es-train-v1-12-0045 | 1789244910 | shocked | 0 / 15 | — | — | yes | yes | no |
| 98 | ws-m4-es-train-v1-12-0046 | 1944349881 | calm | 21 / 21 | — | 0.34 | no | yes | yes |
| 99 | ws-m4-es-train-v1-12-0048 | 949578799 | calm | 13 / 13 | switch | — | no | no | no |
| 100 | ws-m4-es-train-v1-12-0048 | 1181815137 | calm | 13 / 13 | switch | — | no | no | no |
| 101 | ws-m4-es-train-v1-12-0049 | 1692962056 | calm | 9 / 9 | burst | — | no | yes | yes |
| 102 | ws-m4-es-train-v1-12-0049 | 700353372 | calm | 9 / 9 | burst | — | no | yes | yes |
| 103 | ws-m4-es-train-v1-12-0050 | 572716247 | shocked | 0 / 5 | — | — | yes | yes | no |
| 104 | ws-m4-es-train-v1-12-0050 | 1415999761 | shocked | 0 / 5 | — | — | yes | yes | no |
| 105 | ws-m4-es-train-v1-12-0051 | 1572602726 | calm | 3 / 3 | switch | — | no | no | no |
| 106 | ws-m4-es-train-v1-12-0051 | 1677368537 | calm | 3 / 3 | switch | — | no | no | no |
| 107 | ws-m4-es-train-v1-12-0053 | 1433987966 | calm | 18 / 18 | seasonal | — | no | yes | yes |
| 108 | ws-m4-es-train-v1-12-0054 | 58603260 | shocked | 6 / 6 | hit | — | yes | no | no |
| 109 | ws-m4-es-train-v1-12-0054 | 1051846258 | shocked | 6 / 6 | hit | — | yes | no | no |
| 110 | ws-m4-es-train-v1-12-0055 | 302755993 | calm | 16 / 16 | — | — | no | yes | yes |
| 111 | ws-m4-es-train-v1-12-0057 | 2069676497 | calm | 6 / 6 | hit | — | no | no | no |

## The 42-producer train-split candidates (m6_stage0.world_episodes: COLLECT_42_WORLDS × 2 episodes)

| stage0 seed | world | episode | regime | randomized / consumers | pattern | drift j | shocks | fork rule accepts | resample changes demand |
|---|---|---|---|---|---|---|---|---|---|
| 1 | ws-atlas-v1-42-0000 | 1568564090 | shocked | 10 / 10 | hit | — | yes | no | no |
| — | ws-atlas-v1-42-0000 | 510723620 | shocked | 10 / 10 | hit | — | yes | no | no |
| — | ws-atlas-v1-42-0013 | 1727508357 | shocked | 38 / 38 | burst | — | yes | yes | yes |
| — | ws-atlas-v1-42-0013 | 1503552443 | shocked | 38 / 38 | burst | — | yes | yes | yes |
| 2 | ws-atlas-v1-42-0031 | 95235004 | shocked | 14 / 14 | hit | — | yes | no | no |
| — | ws-atlas-v1-42-0031 | 1801888264 | shocked | 14 / 14 | hit | — | yes | no | no |
| — | ws-atlas-v1-42-0034 | 87443656 | shocked | 25 / 25 | burst | — | yes | yes | yes |
| — | ws-atlas-v1-42-0034 | 1508625449 | shocked | 25 / 25 | burst | — | yes | yes | yes |
| 3 | ws-atlas-v1-42-0037 | 659197871 | calm | 9 / 9 | — | — | no | yes | yes |
| — | ws-atlas-v1-42-0037 | 1464728728 | calm | 9 / 9 | — | — | no | yes | yes |
| — | ws-atlas-v1-42-0039 | 206537691 | calm | 76 / 76 | — | — | no | yes | yes |
| — | ws-atlas-v1-42-0039 | 640885040 | calm | 76 / 76 | — | — | no | yes | yes |
| 4 | ws-atlas-v1-42-0040 | 1860312000 | shocked | 21 / 21 | burst | — | yes | yes | yes |
| — | ws-atlas-v1-42-0040 | 2000372901 | shocked | 21 / 21 | burst | — | yes | yes | yes |
| — | ws-atlas-v1-42-0041 | 182530883 | calm | 0 / 9 | — | — | no | yes | no |
| — | ws-atlas-v1-42-0041 | 1999462898 | calm | 0 / 9 | — | — | no | yes | no |
| 5 | ws-atlas-v1-42-0043 | 217279724 | shocked | 8 / 8 | seasonal | — | yes | yes | yes |
| — | ws-atlas-v1-42-0043 | 885589667 | shocked | 8 / 8 | seasonal | — | yes | yes | yes |
| — | ws-atlas-v1-42-0052 | 163503541 | shocked | 0 / 13 | — | — | yes | yes | no |
| — | ws-atlas-v1-42-0052 | 561479172 | shocked | 0 / 13 | — | — | yes | yes | no |
| 6 | ws-atlas-v1-42-0054 | 1374177527 | shocked | 0 / 40 | — | — | yes | yes | no |
| — | ws-atlas-v1-42-0054 | 835487971 | shocked | 0 / 40 | — | — | yes | yes | no |
| — | ws-atlas-v1-42-0073 | 847136759 | calm | 20 / 20 | — | — | no | yes | yes |
| — | ws-atlas-v1-42-0073 | 764863077 | calm | 20 / 20 | — | — | no | yes | yes |
| 7 | ws-atlas-v1-42-0076 | 1903231059 | shocked | 10 / 10 | burst | — | yes | yes | yes |
| — | ws-atlas-v1-42-0076 | 1171148396 | shocked | 10 / 10 | burst | — | yes | yes | yes |
| — | ws-atlas-v1-42-0081 | 569171195 | shocked | 31 / 31 | — | 0.34 | yes | yes | yes |
| — | ws-atlas-v1-42-0081 | 1110501378 | shocked | 31 / 31 | — | 0.34 | yes | yes | yes |
| 8 | ws-atlas-v1-42-0093 | 1788257822 | shocked | 12 / 12 | hit | — | yes | no | no |
| — | ws-atlas-v1-42-0093 | 207989208 | shocked | 12 / 12 | hit | — | yes | no | no |
| — | ws-atlas-v1-42-0113 | 703487902 | shocked | 8 / 8 | burst | — | yes | yes | yes |
| — | ws-atlas-v1-42-0113 | 279702186 | shocked | 8 / 8 | burst | — | yes | yes | yes |
| — | ws-atlas-v1-42-0119 | 1126775699 | calm | 59 / 59 | burst | — | no | yes | yes |
| — | ws-atlas-v1-42-0119 | 1634757650 | calm | 59 / 59 | burst | — | no | yes | yes |
| — | ws-atlas-v1-42-0122 | 1536466083 | calm | 9 / 9 | seasonal | — | no | yes | yes |
| — | ws-atlas-v1-42-0122 | 2026865317 | calm | 9 / 9 | seasonal | — | no | yes | yes |
| — | ws-atlas-v1-42-0126 | 328120644 | calm | 11 / 11 | — | — | no | yes | yes |
| — | ws-atlas-v1-42-0126 | 346664402 | calm | 11 / 11 | — | — | no | yes | yes |
