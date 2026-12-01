# EXP-0151 — Gate v3: membership probe at 42 producers (7.1 held by the director)

add-gate-v3 task 15.5, design.md R9 ruling 18. Code `01364769cc91aa6d29fcf88dfdad89dfd07e1d5a`. One Hetzner x86 `ccx43`
(16 vCPU), 2026-12-01 11:47–12:15Z. This is not an acceptance read.

## Question

Ruling 17 chose wave 2's members (W2) from 12-producer evidence only. EXP-0150 showed `random/random` leading at 42
producers on `ws_wide`, where wave 1 could never select it. Ruling 18 therefore plays **every draft roster member
(110)** at replicate 0 on the first episode of each of the 12 development gate worlds at 42 producers. From those
rows it derives, by a rule fixed before they existed, the members that must join wave 2: every member reaching 0.93
(else 0.95) of the best member's units on at least one world.

The job was to launch the screen (7.1) on the same worker only if the by-size estimate with that list stayed at or
below 40 compute vCPU-h.

## Answer

**7.1 did not run.** The estimate with the list is above 40 at both lines, so the job stopped as ruling 18 says
(exit 11, `estimate_over_40`) and the question goes to the director.

| line | listed members | W2 (members, runs per world-episode) | wave 1 | wave 2 | total compute | estimate on ccx43 |
|---|---|---|---|---|---|---|
| 0.93 | 24 | 35, 99 | 11.85 | 44.31 | **56.16** | 56.5 |
| 0.95 | 16 | 29, 77 | 11.85 | 34.54 | **46.39** | 46.8 |

These are compute vCPU-h, class model, every episode, reserve replays not counted. The listed members are many
because on these worlds a large share of the roster lands within 5 to 7% of the best member.

**No family is saturated.** The median best fill over the full roster on the probe is:

| family | median best fill | worlds | saturation ceiling |
|---|---|---|---|
| `ws_loaded` 42 | 0.900 | 5 | 0.95 |
| `ws_wide` 42 | 0.935 | 7 | 0.95 |

`ws_wide` is close to the ceiling. **An approximation:** the stop reads the full-roster argmax member's fill on the
first episode at replicate 0, while the screen's headroom check reads the W2 argmax over replicate-mean units on every
episode.

## 7.1 is held by the director

The run's own stop (above) ended the job before the screen. The director then **holds 7.1 under every W2 variant**,
and also holds anything that fixes the rebuild's teachers or reference members: the strongest hand-written stack is
no longer known.

**The reason: a local ablation of the director's** (`/srv/research/tokenomics/experiments/EXP-0151-gate-v3-screen/
director/ablation.md`, scripts beside it; not part of this run's record, not edited here). It is three worlds, one
episode each, not a reading.
- The random producer leads on the wide worlds because **it expands its inventory limit about every other cycle**.
- `k5_rf5` with the inventory-expansion toggle forced on every cycle:
  - ws_wide-42-calm-04 (40 cycles): 5,666 → 7,003 units (the random producer 7,339; forcing the upgrade instead,
    5,501);
  - ws_loaded-12-calm-02: 9,656 → 13,554 (+40%; fill 0.57 → 0.80; full-order share 0.53 → 0.82);
  - ws_loaded-12-shocked-01: 7,643 → 11,050 (+45%).
- **The price is stock:** held units per cycle rise 3 to 4 times.
- No roster member expands as a rule, so the drafted hindsight baseline misses this lever.

The user is being asked whether stock is free, guarded or costly. A measured version of the ablation is prepared as a
diagnostic driver and waits for the director's launch.

**Since then (2026-12-01):** the user answered that held stock is free: it is reported, never guarded
(`/srv/research/tokenomics/docs/adr/0071-held-stock-is-free.md`; add-gate-v3 design.md R10). The measured ablation runs
as add-gate-v3 task 16.1 (`/srv/research/tokenomics/experiments/EXP-0152-gate-v3-expansion/`). The probe above stays as
it ran.

<!-- DIRECTOR ADDENDUM: reserved for the director's addendum (the ablation, the user's answer on stock, the ruling on
7.1). The implementer does not edit below this line. -->

## For the diagnosis: on `ws_wide` the random producer carries the result, not the router

Per world, the best member overall, with the `random` producer, with the `random` router, and with neither.

| world | best (units, fill) | best with the random producer | best with the random router | best with neither | best ÷ neither |
|---|---|---|---|---|---|
| ws_wide-42-calm-00 | random/makeable_split 13,422 (0.975) | same | random/random 12,931 | k5_rf5/blend_0.5 12,775 | +5.1% |
| ws_wide-42-calm-01 | random/MWW 7,013 (0.917) | same | k5_rf5/random 6,679 | k5_rf5/MWW 6,702 | +4.6% |
| ws_wide-42-calm-02 | random/makeable_split 28,144 (0.911) | same | random/random 23,522 | k5_rf5/makeable_split 24,621 | +14.3% |
| ws_wide-42-calm-03 | random/makeable_split 13,394 (0.959) | same | random/random 11,599 | k5_rf5/makeable_split 11,631 | +15.2% |
| ws_wide-42-calm-04 | random/makeable_split 19,113 (0.974) | same | random/random 17,088 | k5_rf5/shock_reactive 15,866 | +20.5% |
| ws_wide-42-shocked-00 | random/makeable_split 15,662 (0.921) | same | random/random 14,119 | k5_rf5/makeable_split 13,302 | +17.7% |
| ws_wide-42-shocked-01 | random/makeable_split 17,194 (0.935) | same | random/random 15,219 | k5_rf5/makeable_split 14,792 | +16.2% |
| ws_loaded-42-calm-00 | k5_rf5/MWW 12,726 (0.920) | random/makeable_split 12,493 | k5_rf5/random 12,299 | = best | |
| ws_loaded-42-calm-01 | k5_rf5/makeable_split 16,818 (0.904) | random/makeable_split 10,641 | k5_rf5/random 15,920 | = best | |
| ws_loaded-42-calm-02 | k5_rf5/shock_reactive 24,433 (0.810) | random/makeable_split 10,154 | k5_rf5/random 22,488 | = best | |
| ws_loaded-42-shocked-00 | k5_rf5/makeable_split 17,814 (0.900) | random/makeable_split 10,929 | k5_rf5/random 16,903 | = best | |
| ws_loaded-42-shocked-01 | k5_rf5/makeable_split 23,791 (0.843) | random/makeable_split 13,160 | k5_rf5/random 22,354 | = best | |

- **`ws_wide` 42:** a member with the **random producer** is the best on all 7 worlds, 4.6% to 20.5% above the best
  member using neither random policy. The random router with a planning producer does not do it: its best is −4.5%
  to +7.7% against that same member.
- **`ws_loaded` 42:** the random producer is far behind, at 34% to 98% of the best; the planners lead.
- **The caveat:** each is one episode at replicate 0 of a stochastic member (the roster plays R = 5).

Why a random producer beats the planning producers on wide worlds is diagnosed by the director's ablation above: its
inventory expansions. The measured version and the `docs/DIAGNOSTICS.md` entry are the director's to place.

## Cost and checks

- **Suite:** 3,822 passed, 4 skipped, 1 deselected, 0 failed, on `01364769`.
- **Probe:** 1,320 jobs, 0 failed, 20.8 min wall.
- **Lists:** both reproduce from the rows (`--check`); no world whose best member delivered 0.
- **Worker life:** 7.21 vCPU-h.

| step | wall | vCPU-h |
|---|---|---|
| create + setup | 95 s | 0.42 |
| suite | 208 s | 0.92 |
| probe | 1,250 s | 5.56 |
| lists + estimates | 32 s | 0.14 |
| pulls + delete | 38 s | 0.17 |

- **Cleanup:** sha256 lists of the 170 pulled files are equal, the worker was deleted, and `hcloud server list`
  shows only the research VM.
- **Tranche G1:** 54.47 + 7.21 = 61.68 of 130.

## Files

- `artifacts/membership_probe.jsonl`: 110 members × 12 worlds, with seconds, units, ordered and fulfilled units.
- `artifacts/wave2_extra_0.93.json`, `wave2_extra_0.95.json`: the lists with ruling 18's report (`per_world`,
  `headroom`, `approximation`).
- `artifacts/*.estimate.json`: the by-size estimates.
- `artifacts/suite/`, `suite_counts.txt`, `stamps`, `list.log`, `probe.log`, `job.exit`.
- Scripts: `/srv/research/tokenomics/openspec/changes/add-gate-v3/notes/15.5-scripts/` (launched copies under
  `/var/tmp/gv155/scripts`).
