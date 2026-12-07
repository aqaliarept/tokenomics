# EXP-0139: the TTL's price for the learned stack and the bar (add-ttl-price-read)

Task 3.1 of add-ttl-price-read; pre-registration v29 `7db42083…`, code `577ab85f6c3addeedc47e5cb985995120a62ccf3`,
`sizes.json` `a15e6b7c…` (no cut: 48 / 24 worlds, TTL 2 / 3 / 4 at both sizes). Run directory
`artifacts/run/` (`reading.json`, `episode_rows.jsonl`, `screen_rows.jsonl`, the driver's tables in
`artifacts/run/RESULT.md`). `--mode recompute` → **MATCH**, status valid (`invalid: []`).

## Question

The order lifetime (TTL) is fixed at 2 cycles. If it were 3 or 4, how many more consumer units would each stack
deliver on the same worlds: the learned stack (F40 + v15 turn heads, trained at TTL 2) and the bar (k5_rf5 + MWWk,
the best hand-written stack)? And does the learned stack keep its lead over the bar at the longer TTLs?

## Result (plain English)

**At 12 producers both stacks deliver a little more with a longer TTL, and the learned stack's lead holds. At 42
producers neither gain clears the noise, and the lead holds there too.**

How it was measured: 48 fresh worlds at 12 producers and 24 at 42 were selected by the bar at TTL 2 on separate
screening episodes. Then both stacks played every world at TTL 2, 3 and 4 (2 episodes × 2 replicates, the same
demand and shocks at every TTL; 1,728 episodes). The **price** of a TTL T is a stack's mean gain in consumer units
over its own TTL-2 result on the same world. The **floor** is 3 standard errors over worlds: a price inside it reads
`level` (no gain shown, not "zero gain"). The **edge** g is the learned stack's units minus the bar's at the same
TTL, read by EXP-0137's rule (`better` / `parity` / `short`, with guards on deaths, run-down and starvation).
An episode is **run down** when its producers end with less than X = 0.7516 of the capacity ratio they started
with (r_end < X · r_start), and **starved** when some consumer's fill rate is below Y = 0.7302 (side-effect
parameters v2); the run-down and starvation shares are the fractions of episodes flagged.

- **Price at 12 producers: `gains` for both stacks at TTL 3 and 4.** Learned stack +73.9 units per episode at
  TTL 3 (floor 32.9) and +78.5 at TTL 4 (floor 61.4), about 2% of its TTL-2 units. Bar +129.9 (floor 58.5) and
  +168.2 (floor 82.7), 4–5% of its units. So the bar gains more than the learned stack.
- **Price at 42 producers: `level` for both stacks.** Learned stack +461.6 (floor 626.9) and +626.2 (floor 1,262.9);
  bar +506.9 (floor 756.2) and +909.5 (floor 1,450.1). The point estimates are positive (1.4–3.2% of units), but
  the world-to-world spread at 42 is too wide to tell them from zero.
- **Edge: `better` at every TTL and both sizes, so `holds` at 12 and at 42.** At 12: g = +502.7 at TTL 2 (reported),
  +446.7 at TTL 3 (floor 218.2), +413.0 at TTL 4 (floor 235.6). It narrows by about 90 units because the bar gains
  more, but it stays about twice the floor. At 42: +5,082.8, +5,037.5 (floor 3,874.9), +4,799.5 (floor 3,644.7). No
  guard failed: the learned stack had 0 deaths everywhere, and its run-down and starvation shares are below the bar's
  at every TTL.
- **Side effects of a longer TTL (against the same stack at TTL 2; reported).** Run-down rises at 12 producers for
  both stacks (learned 0.375 → 0.417 → 0.427, bar 0.870 → 0.880 → 0.911) and for the bar at 42 (0.854 → 0.927 →
  0.969). The learned stack's run-down at 42 does not rise (0.344 → 0.344 → 0.323). Deaths: the learned stack has 0;
  the bar at 12 has 2 / 1 / 2 (TTL 2 / 3 / 4) and at 42 has 0. Starvation falls slightly. Held inventory rises, at 42 clearly: units held per
  cycle, learned 1,794 → 1,944 → 2,040 (+14% at TTL 4), bar 1,730 → 1,846 → 1,941 (+12%); at 12 learned
  348 → 354 → 355 (+2%), bar 275 → 285 → 289 (+5%).
- **Fill rates (fulfilled ÷ ordered consumer units, pooled).** Learned stack 0.602 / 0.613 / 0.614 at 12 and
  0.633 / 0.642 / 0.645 at 42. Bar 0.531 / 0.548 / 0.558 and 0.538 / 0.548 / 0.555.
- **Where the lost units go.** A longer TTL mostly turns "expired" losses into other losses. At 12, for the learned
  stack, order units lost to the TTL fall from 1,993 to 1,795 to 1,680 per episode, while units displaced by a
  better-paying bid rise from 351 to 423 to 494 and "no fit" losses from 147 to 173 to 185. The total loss falls
  only from 2,518 to 2,419 to 2,387. Expired bids with inputs short at routing fall from 1,149 to 1,057 to 1,007 and
  with inputs on hand from 844 to 738 to 673. At 42, and for the bar, the pattern is the same. These counts are
  consistent with most units rescued from expiry being lost again later to a competing bid or a full producer: at
  TTL 4 against TTL 2, TTL-lost units fall by 313, displaced plus no-fit rise by 181, and delivered units rise by
  78.5. Each lost order is counted by its last reason only, so no individual order was followed across TTLs.
- **Consistency with EXP-0137 at TTL 2 (a note; the worlds differ).** At 12 the TTL-2 edge is 0.148 of the bar's
  units (EXP-0137: 0.135). At 42 it is 0.177 (EXP-0137: 0.089), so the edge on these worlds is larger than in the
  confirmation read.
- **Dropped worlds** (screen, the bar at TTL 2). At 12: 58 below the load threshold ρ ≤ 0.28, 2 saturated (bar fill
  ≥ 0.95), 1 skipped for a reserved seed, 83 not needed once 48 were kept. At 42: 32 at ρ ≤ 0.28, 2 saturated,
  1 with the bar dead, 37 not needed.
- **Neither stack was rebuilt for TTL 3 or 4.** The learned stack was trained at TTL 2 and reads each order's
  remaining lifetime and each reservation's remaining wait raw. At TTL 3 and 4 it therefore sees values outside its
  training range. The bar keeps the
  buffer k = 5 tuned at TTL 2. Each price is what a longer TTL gives these stacks as they are, not what adopting the
  new value would give after retraining or re-tuning.
- **What it leads to (design.md D6; these are the pre-registered consequences, not measured findings).**
  - 12 producers, `gains_holds`: D6 maps this outcome to "the TTL is the larger remaining lever". No other lever was
    measured here, and the measured gain is about 2% of the learned stack's units (+73.9 / +78.5), against
    EXP-0075's +14–15% / +21–24% for round-robin and MWWk at 12 (other stacks, other worlds).
  - 42 producers, `level`: D6 maps this outcome to "today's stacks already recover what a longer TTL gave in
    EXP-0075; the remaining loss is lead time, and the open thread is input buying". `level` only says the gain
    cannot be told from zero at this sample. The 3-SE upper ends are +1,088.5 / +1,889.1 units for the learned stack
    (3.2% / 5.6% of its TTL-2 units) and +1,263.1 / +2,359.6 for the bar (4.4% / 8.2%). EXP-0075's gains at 42
    (+707–806 at TTL 3, +1,091–1,198 at TTL 4, round-robin and MWWk, other worlds) lie inside those ends, so this
    read neither shows nor excludes a gain of that size.
  - Both sizes carry D6's side-effects note: run-down rises with the TTL, mostly for the bar. **Whether to change the default TTL is the
  user's decision.** Adopting a new value would need an ADR, new gate inputs, and imitation plus RL repeated at the
  new value.

## Where each part ran, and the set-aside rows

- **Timing seed (task 2.1)**: RunPod `cpu5c` 4 vCPU, x86. **Screen + selection lock**: RunPod `cpu5c` 32 vCPU, x86
  (attempt 1, 2026-11-28 15:17–15:19Z; selection `a898dd35…`, locked before any reading row).
- **Every reading row (1,728)**: one Hetzner `ccx33` (8 dedicated vCPU, AMD EPYC-Milan, x86, hel1), `--workers 8`,
  2026-11-28 20:27:12–22:46:48Z. The run resumed blind on the attempt-1 directory: same `run.json` pins, the same
  selection rebuilt from the saved screen rows, and 0 reading rows reused.
- **Set aside, unread** (only `stage` / `size` / `arm` / `order_ttl` / `seconds` touched, for the split and the
  rate estimates): 256 reading rows from the RunPod pod (x86) in `artifacts/x86_reading_rows_archived/`, and 64 rows
  from the stopped Hetzner `cax41` attempt (arm64) in `artifacts/arm64_reading_rows_archived/`. Both folders
  carry their hashes in `SHA256SUMS`. Reason (director): every reading row on one architecture, the screen's.
- **Software**: RunPod pod torch 2.15.0+cpu, Python 3.12 (patch and numpy not recorded); Hetzner ccx33 Python 3.12.3,
  torch 2.15.0+cpu, numpy 2.5.5, scipy 1.18.1 (built for this run from the plain `ubuntu-24.04` image: uv venv,
  `pip install -e .[train,lp]`). On the ccx33 all 290 package files are byte-equal to `577ab85f`. The horizon-12 dry
  run gave the same 16 rows on the ccx33, on this VM (x86), and on the cax41 (arm64).
- **Known software differences between the screen and the reading rows** (reported): both installs were
  `pip install -e .[train,lp]` (RunPod by `run_pod_training.py` at `577ab85f`, `setup_env` CPU profile) with torch
  2.15.0+cpu. RunPod's Python patch release and numpy version were not recorded; the ccx33 ran Python 3.12.3 and
  numpy 2.5.5. This is harmless here: the 256 RunPod reading rows replay identically on the ccx33, and screening rows
  only select worlds and never enter a reading.

## Do rows reproduce across machines? (reported, never deciding)

Each set-aside row was compared with the ccx33 replay of the same job (world, episode, replicate, arm, TTL), field
by field except the timing fields.

| set aside | arm | size | TTL 2 | TTL 3 | TTL 4 |
|---|---|---|---|---|---|
| RunPod x86 (256) | f40_v15 | 42 | 39 / 39 equal | 40 / 40 | 40 / 40 |
| RunPod x86 (256) | k5_rf5 | 42 | 44 / 44 | 45 / 45 | 48 / 48 |
| Hetzner arm64 (64) | f40_v15 | 42 | 0 / 8 equal | 0 / 8 | 1 / 12 |
| Hetzner arm64 (64) | k5_rf5 | 42 | 12 / 12 | 12 / 12 | 12 / 12 |

- **Two x86 machines give identical rows**: 256 of 256, on different hosts and CPUs (RunPod cpu5c vs Hetzner EPYC-Milan).
- **arm64 differs for the learned stack**: 27 of 28 learned-stack episodes differ from x86 in units and every
  downstream field. Over the 27 differing episodes the mean |difference| is 390.8 units (1.0% of the episode, at most 1,435), with no sign bias (14
  higher, 13 lower). Demand digests are equal, so the learned network's floating-point arithmetic on arm64 changes
  some decisions and the episode diverges from there. The bar (no network) is equal on all 36. Mixing architectures
  inside one reading would therefore have tied the hardware to the learned arm.

## Finding: arm64 is slower for the learned stack

On the Hetzner `cax41` (Ampere arm64, 16 vCPU, €0.0657 per hour), against the x86 timing seed, the first 64 reading
jobs (42 producers) ran 5.1× longer per job for the learned stack and 2.1× longer for the bar. Most of that gap is
not the architecture: the first reading jobs are the longest ones. **On the same jobs, arm64 took 2.0× as long as
the ccx33 for the learned stack and 1.2× for the bar.** The ccx33 itself took 1.7–1.8× as long as the RunPod
cpu5c on the same 256 jobs. Learned-stack runs belong on x86: arm64 is slower, and its rows differ.

## Verification

`--mode recompute` MATCH (exit 0). `reading.json`: `invalid: []`, 1,728 rows, all stage `m6-ttl-read`, prereg v29
`7db42083…`, source commit `577ab85f…`. Selection lock (`locked` 15:19:15Z, `reading_rows: 0`) predates the first
reading row (20:28:55Z). Demand and shock digests equal across arms, TTLs and replicates on all 144 world-episodes.
Source pin: the package was exported with `git archive` at `577ab85f` (HEAD's package tree `3191a2f4…` is the same),
rsync'd to the worker, and the worker's 290-file manifest was byte-equal (`cmp`).

## Cost

| part | machine | life | vCPU-h | EUR |
|---|---|---|---|---|
| 2.1 timing seed | RunPod cpu5c 4 | 170 s | 0.189 | – |
| 3.1 attempt 1 (screen + 256 rows set aside) | RunPod cpu5c 32 | ≤ 1,016 s | 9.03 | – |
| 3.1 Hetzner arm64 (stopped at the estimate, 64 rows set aside) | cax41 16, nbg1 | 1,097 s | 4.88 | 0.066 (1 h billed; 0.020 prorated) |
| 3.1 Hetzner x86 (every reading row) | ccx33 8, hel1, €0.1883/h | 8,521 s (20:25:08–22:47:09Z) | 18.94 | 0.565 (3 h billed; 0.446 prorated) |

The ccx33's stop was min(1.5 × the estimate after the first two segments, the cap): 1.5 × 10,165 s = 15,250 s of
worker life, before the 40 vCPU-h (5 h) cap. The run ended at 8,521 s. Steal time was 0 throughout.

## Conclusions

- At 12 producers a TTL of 3 or 4 buys each stack a small gain beyond the floor: about 2% of units for the learned
  stack and 4–5% for the bar. At 42 producers the gain cannot be told from zero at this sample (upper ends 3–6% of
  units for the learned stack, 4–8% for the bar).
- The learned stack's lead over the bar survives TTL 3 and 4 at both sizes. It narrows slightly at 12 because the
  bar gains more.
- With a longer TTL, fewer units are lost to expiry and more to displacement and "no fit" (aggregate counts, not
  traced per order). It also raises run-down, mostly for the bar, and held inventory at 42 (+12–14%).
- Changing the default TTL remains the user's world-design decision. It needs an ADR and retraining at the new value.

## Addendum (director, 2026-11-28): descriptive counts over the rows, not registered

Computed after the reading from `artifacts/run/episode_rows.jsonl`; they change no reading. Scripts:
`/srv/research/tokenomics/openspec/changes/add-ttl-price-read/notes/descriptive/` (run from `artifacts/run/`).
The registered prices and edges reproduce from the rows.

- **At 42 the gain is positive in most worlds; one world makes the mean `level`.** Worlds with a positive
  price: learned stack 20 / 24 at TTL 3 and 21 / 24 at TTL 4, bar 21 / 24 and 23 / 24 (two-sided sign test
  p ≤ 0.002 each). Median per-world gain: learned +1.1% / +2.1% of its TTL-2 units, bar +2.1% / +5.3%. World
  `ws-m6-ttl-v1-42-0022` (calm) loses with a longer TTL for both stacks, in all four episodes: learned
  59,972 → 52,320 at TTL 4 (−13%), bar 54,260 → 45,165 (−17%). The three largest gains carry 47–60% of the
  summed gain at 42 (20–26% at 12). So at 42 the typical world gains about as much as at 12, and the rule can
  also cost a world a tenth of its units.
- **The gain saturates at TTL 3 for the learned stack at 12:** TTL 3 → 4 adds +4.6 units (3 SE 50.0).
- **The bar gains more than the learned stack**, by +56.0 (3 SE 57.6) at TTL 3 and +89.7 (79.2) at TTL 4 at 12
  producers; at 42 the difference is inside its spread (+45.3 and +283.3, 3 SE ≈ 463).
- **Doubling the lifetime removes about 4–5% of the learned stack's lost consumer units.** Loss per episode at
  TTL 2 → 4: 2,518 → 2,387 at 12 and 19,352 → 18,526 at 42. Of the units that stop expiring, 25% (12) and 31%
  (42) are delivered; the bar delivers 41% and 34%. The rest move to "displaced" and "no fit".
- **Longer-lived consumer orders crowd out investment orders.** Investment rejection rate at TTL 2 / 3 / 4:
  learned 0.128 / 0.140 / 0.159 at 12 and 0.124 / 0.149 / 0.168 at 42; bar 0.117 / 0.127 / 0.132 and
  0.104 / 0.118 / 0.131. Producer orders lost to displacement at 42 rise 9,794 → 11,248 (learned) and
  10,714 → 12,414 (bar). This fits the bar's rising run-down share (0.854 → 0.969 at 42).
- **By regime (learned stack):** at 42 the gain sits in the shocked worlds (+770 / +1,209 over 11 worlds,
  against +201 / +133 over 13 calm worlds, the latter including 42-0022); at 12 calm and shocked are alike
  (+85 / +89 against +62 / +67).

What these counts suggest, as a hypothesis and not a finding: the order lifetime is not what holds delivery at
60–64% of ordered units. Orders that get more time mostly lose to another bid or to a full producer. No
record says how busy capacity is while orders are lost (the rows hold only the minimum spare fraction), so
whether the unfilled demand is a capacity limit or a coordination loss is not measured.


## Marked by rebuild rulings 44 / 45 (2026-12-07): possibly affected at 42 producers

**The 64 accept slots declined at most 0.21% of `f40_v15`'s consumer units at 42 here; the reading stands.** At 42: price `level` for both stacks; the edge `better` at every TTL, `holds`. `f40_v15`: `beyond_k` > 0 on 29 / 288 rows; in those rows 20,989 consumer-bid units and 275,380 input-bid units were declined for any reason, at most 0.21% of its consumer units at 42. (TTL 2 / 3 / 4: 6 / 10 / 13 of 96 rows, max 162 / 602 / 1,121.) The accept turn of a producing agent (ADR-0062) had 64 bid slots when this record was played; the slot counts became a setting (`accept_slots`) only with rebuild ruling 41. Bids past the 64th are declined; carried reservations, pending claims and fund requests past their slots are only kept in default order. `beyond_k` (the env's `turn_beyond_k`) counts all of them together. The rows tell declined bids apart through the routing tracer's `trace_rejected_bid_units_*_declined`: for an arm on the default accept turn (`f40_def`), which declines nothing by policy, every declined bid unit is a bid past the slots, and an arm that declined no bid unit at all lost none past them; for `f40_v15`, whose learned accept head declines by policy too, the declined units in rows with `beyond_k` > 0 are an upper bound. The readings are not recomputed. 12-producer readings are not concerned, and the hand-written stack on the plain auction never plays the accept turn. **Conservative where the learned stack is ahead:** the slots could only have held back the learned stack (under turns), never the hand-written stack (plain auction), so a reading with the learned stack ahead stands as a lower bound.
