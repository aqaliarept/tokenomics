# EXP-0153 — Gate v3: the hard worlds selected again with the expanding planner (R10)

add-gate-v3 task 16.2, design.md R10 rulings 3, 4, 6 and 8. Run commit `80826b349efcea1e15ff37aba033cd507e6972d1`.
One Hetzner x86 `ccx53` (32 vCPU), 2026-12-01 14:04–14:52Z, after a first attempt that stopped at its suite (below).
Not an acceptance read; nothing frozen or packaged.

## Question

EXP-0152 showed that the hand-written planner gains a lot when it expands its stock limit (`k5_rf5x`), and that two
thirds of the present gate worlds stop being hard once it does. The gate's hard worlds therefore have to be picked
again, judged by planners that expand. This run does that pick (the **pre-screen**), builds the new draft registry
from it, plays every roster member on the draft's 42-producer gate worlds (the **membership probe**), and estimates
what the full screen (task 7.1) would cost.

The revised keep rule (R10 ruling 3): each candidate world is played by `k5_rf5x` × `makeable_split`, `k5_rf5x` × MWW
(2 replicates) and `random` × `makeable_split`, on 3 selection seeds. It is kept when both `k5_rf5x` members survive
and the best fill of the three is at least 0.50 and below the line (0.93 calm, 0.88 shocked). The members are played
in that order and a candidate is dropped as soon as the outcome is decided (ruling 8, **staged**): a `k5_rf5x` death,
or a fill already at or above the line. This keeps exactly the set the full rule keeps, at a fraction of the cost.

## Answer

**Hard worlds are now rare, but almost every cell was filled.** Of the candidates read, 3% to 39% per cell were kept
(the old rule with `k5_rf5` kept roughly 10% to 60%). Most candidates are dropped after the first member, because the
expanding planner alone already fills them above the line.

| split | family | size | regime | gate worlds wanted | candidates read | kept | keep rate | dropped after fewer than 3 members | unread rest of the stream |
|---|---|---|---|---|---|---|---|---|---|
| development | ws_loaded | 12 | calm | 8 | 56 | 10 | 0.18 | 46 | 179 |
| development | ws_loaded | 12 | shocked | 4 | 43 | 6 | 0.14 | 37 | 192 |
| development | ws_loaded | 42 | calm | 4 | 40 | 7 | 0.18 | 33 | 195 |
| development | ws_wide | 42 | calm | 4 | 24 | 6 | 0.25 | 15 | 216 |
| development | ws_loaded | 42 | shocked | 1 | 44 | 2 | 0.05 | 42 | 197 |
| development | ws_wide | 42 | shocked | 3 | 32 | 5 | 0.16 | 26 | 208 |
| sealed | ws_loaded | 12 | calm | 16 | 135 | 18 | 0.13 | 117 | 101 |
| sealed | ws_loaded | 12 | shocked | 8 | 120 | 4 | 0.03 | 116 | 109 |
| sealed | ws_loaded | 42 | calm | 8 | 80 | 10 | 0.13 | 68 | 154 |
| sealed | ws_wide | 42 | calm | 8 | 31 | 12 | 0.39 | 18 | 206 |
| sealed | ws_loaded | 42 | shocked | 2 | 64 | 4 | 0.06 | 60 | 177 |
| sealed | ws_wide | 42 | shocked | 6 | 53 | 8 | 0.15 | 45 | 189 |

(Counts after the one widening. "Read" counts decided candidates; at 42 producers a family's shortfall passed to the
other family, so development `ws_loaded` 42 shocked wants 1 gate world and `ws_wide` 3.)

- **Three cells were thin after the first pass** and were widened once (ruling 16): development `ws_loaded` 42
  shocked, sealed `ws_loaded` 12 shocked, sealed `ws_loaded` 42 shocked. The widening cost 0.84 billed vCPU-h.
- **Two cells are still short** after the widening:
  - sealed `ws_loaded` 12 shocked: **4 of its 8 gate worlds** and both reserves missing (keep rate 0.03);
  - development `ws_loaded` 42 shocked: its 1 gate world kept, 1 reserve missing.

  What to do about them (more of the stream, which still holds 109 / 197 unread candidates, or fewer deciding worlds)
  is the director's decision on these numbers (ruling 8).
- **The selection is locked** (`selection_sha256` `1aa1f50f9415…`, extending the first pass `a4e5c69469ba…`; the
  lock records `evaluation: staged`). The draft registry built from it is `worlds_v3_draft.json` (content hash
  `f91e15812100…`). Its development gate worlds: 12 producers 8 calm + 4 shocked; 42 producers `ws_loaded` 4 calm +
  1 shocked, `ws_wide` 4 calm + 3 shocked.

**On the 42-producer gate worlds the expanding planner leads; the random producer no longer does.** The membership
probe played all 121 roster members on the first episode of each of the 12 development gate worlds at 42 (1,452
episodes, none failed). Per world the best member is `k5_rf5x` on 11 of 12, and `random` × MWW on one
(`ws_wide`-42-calm-02, 1.002 × `k5_rf5x`'s best). On the wide worlds the random producer reaches 0.78 to 1.00 of
`k5_rf5x`'s units; on the loaded worlds 0.36 to 0.78. On 8 of the 12 worlds `k5_rf5x`'s best router is the `random`
router, ahead of the best member using no random policy by 0.6% to 11%.

**The 7.1 screen as planned would cost about 66 to 73 billed vCPU-h**, above the 40 vCPU-h line, so it goes to the
director. Ruling 18's list of members that must also play wave 2 (within 0.93 / 0.95 of the best member on some
42-producer world) has **31 / 28 members**; with it, the screen by size is estimated at 72.7 / 66.2 billed vCPU-h on a
`ccx53`. Without the list (ruling 17's wave 2 plus both `k5_rf5x` members) it is 39.1; with every `k5_rf5` member
49.0. No 42-producer gate family is saturated: median best fill 0.913 (`ws_loaded`) and 0.902 (`ws_wide`) against
the 0.95 ceiling.

## Cautions

- The probe reads one episode at replicate 0 per world, the same approximation as EXP-0151; the screen itself reads
  every episode and replicate.
- The membership lists and the 7.1 estimate price the screen from class timings measured on this draft's gate worlds
  (the `k5_rf5x` classes on the guard worlds were measured here too; the rest of the guard classes are the re-time
  file's).
- Not an acceptance read.

## Cost and checks

- **Attempt 1** (`worker-gv162`, commit `adce9b85`): stopped at its suite gate (`job.exit` 4). One test,
  `test_buyahead::test_registered_k_values`, read buy-ahead attributes from every extra producer, and the new
  `k5_rf5x` wrapper has none. Fixed in the test (80826b34). Worker life 2.64 vCPU-h. Its files are under
  `artifacts/attempt-1/`.
- **Attempt 2:**
  - suite 3,857 passed, 4 skipped, 1 deselected, 0 failed;
  - packed timing and the staged estimate: first pass 10.9 + widening 6.1 = 16.9 billed vCPU-h (gate `measured`: the
    first pass had to fit 25, the widening its measured cost);
  - the pre-screen used 11.8 billed vCPU-h in 22 min; the widening 0.8; class timings 2.1; the membership probe 7.8;
  - lists reproduce from the rows (`--check` MATCH at both thresholds);
  - `job.exit` 0.
- **Worker life:** 25.74 vCPU-h (attempt 2) + 2.64 (attempt 1) = **28.38 vCPU-h**, inside the 37 guard.
- **Cleanup:** the watchdog pulled and deleted the worker. The sha256 lists are equal once the local `attempt-1/`
  folder, which the worker never had, is left out (210 files). `hcloud server list` shows only the research VM.
- **Tranche G1:** 68.04 + 28.38 = 96.42 of 150.

## Files

- `artifacts/prescreen/`: `selection.json` + `selection_lock.json` (extended), `selection_a4e5c69469ba.json` (the
  first pass), `candidates.csv`, `episodes.csv`, `spec.json` (with `result.cells`: per cell read, kept, keep rate,
  unread, staged stops), `contract_failures.csv`.
- `artifacts/worlds_v3_draft.json`: the new draft registry.
- `artifacts/membership_probe.jsonl`, `wave2_extra_0.93.json`, `wave2_extra_0.95.json` and their `.estimate.json`.
- `artifacts/timing.json`, `estimate.json`, `widen_estimate.json`, `timing_classes.jsonl`, `timing_guard_k5x.jsonl`,
  `guard_timings.jsonl`.
- `artifacts/suite/`, `suite_counts.txt`, `stamps`, logs, `job.exit`; `artifacts/attempt-1/`.
- Scripts: `/srv/research/tokenomics/openspec/changes/add-gate-v3/notes/16.2-scripts/`.
