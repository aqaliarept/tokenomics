# EXP-0141: when the missing inputs would have had to be made (add-input-timing-split)

Task 2.1 of `add-input-timing-split`. Pre-registration v31 `9ee29eedbb6148861748e66488962dcc0c821a0d8d07ac388775a92ff3063dcc`,
run commit `910e5f8c3ee037db1d4f438c4c211cdb7fe1fbe0`. Input: EXP-0140's `artifacts/run` (rows `51765f86…`, selection
`a898dd35…`, the 480 bound-set traces, digest `faa39ffd…`). No episode was played and no seed was drawn. Hetzner x86
`ccx33`, 2026-11-29.

## Question

EXP-0140 found that about half of all lost consumer units are **class B, input timing**: the assembler of the
consumer product lacked an input, and capacity upstream that could have made that input sat idle earlier. Class B's
bound (F_B) lets the missing input be made in *any* earlier cycle and ignores the inventory limit, so it mixes
different cases. This read asks **when** the missing input would have had to be made, relative to the cycle a in
which the lost consumer order was placed, and whether the stock held ahead would have fitted the inventory limit.

## Result (plain English)

**In all four cells (12 and 42 producers, learned stack `f40_v15` and the bar `k5_rf5`), about three quarters of the
input-timing loss could have been made after the order appeared — but only if the whole three-step supply chain had
started in the order's very first cycle, including producers two steps upstream who cannot see the demand today.**
The pre-registered reading is `within_window` with sub-class **B2x leading** everywhere.

How the split works. For every lost unit in class B, four extra hindsight bounds ask whether the missing input could
have been made under a stricter timing rule. Each bound is a linear program over the saved trace: it offers only
capacity that really sat idle, keeps everything that was really produced, and counts an extra consumer unit only
against a lost unit of the same product inside the lost order's lifetime (TTL 2: cycles a, a + 1, a + 2). The
differences between the bounds are the five sub-classes:

- **B1, bought after routing** — a direct input of the lost product made in the order's second cycle, once the
  order was routed to the assembler. This is what today's reservation-driven buying can do. **1–2% of class B.**
- **B2, bought when the order appeared** — a direct input made in the order's first cycle by the assembler, from the
  open consumer demand it already sees before routing. **0.01–0.04% of class B.**
- **B2x, with demand visible upstream** — as B2, but the chain also needs an input *of the input* made in the order's
  first cycle, by a producer that today does not see that demand (open demand is shown only for the products a
  producer declares and, as pressure, their direct inputs). **71–72% of class B at 12 producers, 80–81% at 42.**
- **B3, made ahead within the stock limit** — an input made before the order existed and held as stock that fits
  the recorded inventory limit: a buffer, or a forecast. **25–26% at 12, 17–19% at 42.**
- **B4, made ahead beyond the stock limit** — the same, but the stock would not have fitted the limit.
  **0.2–1.7%.**

**The deciding share w** = (B1 + B2 + B2x) / B is the part that could all have been made after the order appeared.
It is 0.73 at 12 producers for both stacks (95% bootstrap interval over worlds 0.69–0.78) and 0.81–0.82 at 42
(0.74–0.89). Every interval lies well above the 0.5 line, so every cell reads `within_window`. Per world the median
w is 0.81–0.90; only 1–2 of 48 worlds at 12, and at most 1 of 24 at 42, fall below 0.5. Unlike EXP-0140, no
handful of heavy worlds moves the reading.

**Why B1 and B2 are almost empty.** The share that a purchase visible to its buyer could have recovered,
r = (B1 + B2) / B, is 0.017 / 0.013 at 12 and 0.012 at 42. This was expected before any data: on every world of this
sample every consumer product is a three-step chain (raw → intermediate → final; 100% of consumer demand is at
recipe depth 3, by the traces' process sheets). With TTL 2 and inputs usable one cycle after they are made, a final
unit without stock needs the raw input made in cycle a, the intermediate in a + 1 and the assembly in a + 2. Only the
assembler sees the demand in cycle a. So r is fixed near zero by the recipes and the TTL, whatever the policy; it is
reported and could not decide the reading.

**The prizes** (hindsight upper bounds, as a share of the consumer units the stack actually delivered):

- a reactive purchase on today's observations (F_R − F_A): **0.3–0.6%** of delivered units;
- with the whole chain started in the order's first cycle (F_RX − F_A): **24% (learned) / 34% (bar) at 12; 23% /
  35% at 42**;
- with stock made ahead within the limit as well (F_L − F_A): **33% / 45% at 12; 28% / 43% at 42**.

**Demand persistence and the anticipation part.** On average 72–74% of a cycle's consumer demand for a product was
already present in the previous cycle's demand for that product (per world 0.30–1.00 at 12, 0.42–0.93 at 42). So a
simple "same as last cycle" forecast would know much of the demand. But worlds with more persistent demand have a
*smaller* made-ahead share (B3 + B4) / B, not a larger one (correlation over worlds −0.19 / −0.24 at 12, −0.43 /
−0.58 at 42). Where demand repeats, the chain apparently runs inside the window more often, and what is left to
stock is the less predictable part. Persistence is a crude measure and never deciding; it does not suggest that a
forecast-driven buffer is the main missing piece.

**Where the two stacks differ.** The split is nearly the same for both stacks; what differs is the size of the loss.
The learned stack loses less class B than the bar: per episode −266 units at 12 (of −404 fewer lost units) and
−2,888 at 42 (of −5,182). Of that lead, B2x carries −199 at 12 and −2,445 at 42, B3 −50 and −374. So the learned
stack already runs more of the full chain inside the window than the bar, and the remaining prizes are smaller for
it (F_RX − F_A 0.24 vs 0.34 at 12).

**What the bounds relax.** Every sub-class is an upper bound on what a decision of that kind could have recovered,
never units a policy has recovered or will recover:

- hindsight over the whole episode; orders divisible; extra inputs need no funding (the traces do not record the
  fund); any declaring producer may assemble and any declaring producer may make the input, whoever the order or the
  purchase was really routed to;
- **no refill**: an extra input made for one order may not serve an order placed later than it was made, and may not
  replace leftover stock that a later realised assembly needed. "Use the stock now and buy its replacement" therefore
  counts as made ahead (B3), not as reactive or within the window. This undercounts w and r;
- **the inventory-limit row** checks stock after the cycle's deliveries plus the extra inputs held against the
  recorded limit. That is looser than the domain's decision-time rule, which also counts inbound orders the trace
  does not hold, so B4 may be undercounted and B3 overcounted. No recorded stock was over its limit
  (`limit_excess_producer_cycles` 0 in every cell).

**What it leads to (design.md D5, branch "`within_window`, B2x leading", all four cells).** The missing inputs could
have been made after the order appeared, but only if the whole chain started in the order's first cycle, and the
upstream producers cannot see the demand then. Two candidates follow, and this read claims neither:

1. an observation change that passes open demand up the recipe (the demand each product inherits from the final
   products it goes into). That is an observation design decision with an ADR, the user's call, and both stacks
   would have to be rebuilt on it;
2. a read of why the chain does not run when the calendar allows it.

**Caution.** At TTL 3 the same three-step chain fits inside the window *with today's observations* (design.md D5),
and EXP-0139 found that the unrebuilt stacks gained only about 2%
of units from TTL 3. So visibility alone may not convert into units; the second candidate (why the chain does not
run when it could) is the one queued as `add-supply-cause-by-ttl`. The B2x prize (about a quarter to a third of
delivered units) is a hindsight ceiling, not a reachable gain.

## Readings (deciding: D4)

Pooled over the bounded episodes: share = sub-class units / class B units; w = (B1 + B2 + B2x) / B with a 95%
percentile bootstrap interval over worlds (10,000 draws); `within_window` if the lower end > 0.5; leading sub-class
needs a 0.10 lead.

| size | stack | reading | leading | w | interval | B1 | B2 | B2x | B3 | B4 | worlds | episodes |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 12 | f40_v15 | within_window | B2x | 0.732 | 0.686 .. 0.777 | 0.017 | 0.000 | 0.715 | 0.262 | 0.006 | 48 | 192 |
| 12 | k5_rf5 | within_window | B2x | 0.734 | 0.694 .. 0.775 | 0.013 | 0.000 | 0.720 | 0.249 | 0.017 | 48 | 192 |
| 42 | f40_v15 | within_window | B2x | 0.811 | 0.743 .. 0.886 | 0.012 | 0.000 | 0.799 | 0.188 | 0.002 | 24 | 48 |
| 42 | k5_rf5 | within_window | B2x | 0.822 | 0.757 .. 0.887 | 0.011 | 0.000 | 0.810 | 0.174 | 0.004 | 24 | 48 |

## Sub-class units (pooled over the episodes read)

| size | stack | B1 | B2 | B2x | B3 | B4 | class B | lost | delivered |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | f40_v15 | 4,175.1 | 95.4 | 176,912.2 | 64,748.6 | 1,554.0 | 247,485.2 | 483,499 | 747,631 |
| 12 | k5_rf5 | 3,855.8 | 128.0 | 215,035.2 | 74,415.4 | 5,078.1 | 298,512.5 | 561,021 | 651,105 |
| 42 | f40_v15 | 5,276.7 | 88.2 | 364,035.4 | 85,492.8 | 683.4 | 455,576.5 | 925,042 | 1,627,780 |
| 42 | k5_rf5 | 6,762.0 | 89.1 | 481,389.4 | 103,421.5 | 2,537.9 | 594,199.8 | 1,173,768 | 1,377,367 |

## Prizes (bound − F_A over delivered consumer units)

| size | stack | F_R1 − F_A | F_R − F_A | F_RX − F_A | F_L − F_A |
|---|---|---:|---:|---:|---:|
| 12 | f40_v15 | 0.0056 | 0.0057 | 0.2423 | 0.3289 |
| 12 | k5_rf5 | 0.0059 | 0.0061 | 0.3364 | 0.4507 |
| 42 | f40_v15 | 0.0032 | 0.0033 | 0.2269 | 0.2795 |
| 42 | k5_rf5 | 0.0049 | 0.0050 | 0.3545 | 0.4296 |

## Reported, never deciding

**r and recipe depth.**

| size | stack | r = (B1 + B2) / B | consumer demand units by recipe depth |
|---|---|---:|---|
| 12 | f40_v15 | 0.017 | depth 3: 1,242,208 (100%) |
| 12 | k5_rf5 | 0.013 | depth 3: 1,225,429 (100%) |
| 42 | f40_v15 | 0.012 | depth 3: 2,563,902 (100%) |
| 42 | k5_rf5 | 0.012 | depth 3: 2,563,902 (100%) |

(At 12 the demand totals differ slightly between stacks because demand is counted over played cycles and some
episodes end early by system death.)

**Equal-weight shares** (each world's share, averaged):

| size | stack | B1 | B2 | B2x | B3 | B4 | per-world median w | worlds with w < 0.5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 12 | f40_v15 | 0.033 | 0.000 | 0.757 | 0.207 | 0.003 | 0.823 | 2 / 48 |
| 12 | k5_rf5 | 0.019 | 0.001 | 0.763 | 0.209 | 0.009 | 0.813 | 1 / 48 |
| 42 | f40_v15 | 0.018 | 0.000 | 0.834 | 0.147 | 0.001 | 0.892 | 1 / 24 |
| 42 | k5_rf5 | 0.013 | 0.000 | 0.832 | 0.152 | 0.003 | 0.903 | 0 / 24 |

**Demand persistence.**

| size | stack | pooled persistence | per-world range | correlation with (B3 + B4) / B | worlds |
|---|---|---:|---|---:|---:|
| 12 | f40_v15 | 0.718 | 0.30 – 1.00 | −0.189 | 48 |
| 12 | k5_rf5 | 0.719 | 0.30 – 1.00 | −0.244 | 48 |
| 42 | f40_v15 | 0.740 | 0.42 – 0.93 | −0.427 | 24 |
| 42 | k5_rf5 | 0.740 | 0.42 – 0.93 | −0.581 | 24 |

**By regime and ρ tercile** (B2x / B3 shares, pooled):

| size | stack | calm | shocked | ρ t1 | ρ t2 | ρ t3 |
|---|---|---|---|---|---|---|
| 12 | f40_v15 | 0.707 / 0.269 | 0.721 / 0.256 | 0.780 / 0.200 | 0.685 / 0.286 | 0.714 / 0.264 |
| 12 | k5_rf5 | 0.740 / 0.229 | 0.703 / 0.268 | 0.781 / 0.199 | 0.693 / 0.279 | 0.717 / 0.247 |
| 42 | f40_v15 | 0.814 / 0.168 | 0.789 / 0.201 | 0.877 / 0.094 | 0.747 / 0.243 | 0.818 / 0.168 |
| 42 | k5_rf5 | 0.819 / 0.164 | 0.803 / 0.183 | 0.880 / 0.096 | 0.778 / 0.207 | 0.816 / 0.170 |

**Paired difference `f40_v15` − bar** (units per episode, mean ± SE over worlds):

| size | worlds | B1 | B2 | B2x | B3 | B4 | B | lost | delivered |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 48 | 1.7 ± 1.2 | −0.2 ± 0.1 | −198.6 ± 36.6 | −50.3 ± 17.4 | −18.4 ± 6.8 | −265.8 ± 44.6 | −403.8 ± 89.1 | +502.7 ± 80.0 |
| 42 | 24 | −30.9 ± 18.9 | −0.0 ± 0.7 | −2,444.9 ± 572.5 | −373.5 ± 140.9 | −38.6 ± 22.3 | −2,888.0 ± 658.2 | −5,181.8 ± 1,301.2 | +5,216.9 ± 1,311.8 |

## Validity

- `reading.json`: `reading: valid`, `invalid: []`, 480 rows (384 at 12 = 48 worlds × 2 episodes × replicates 0 / 1 ×
  2 stacks; 96 at 42 = 24 worlds × 2 episodes × replicate 0 × 2 stacks). No cut (`sizes.json` `run: true`,
  `cuts: []`).
- D3 on every row: each trace's hash equal to its EXP-0140 row; F_A and F_B re-solved equal to the recorded values;
  every bound optimal; the chain nested; the five sub-classes summing to the recorded class B.
- Timing exit 0 (`invalid: []`), size exit 0, run exit 0.
- `--mode recompute`: **MATCH** locally after the destroy (`--workers 1`, 10 episodes re-solved, 68 s, 0.26 GB); the run
  dir was byte-identical before and after. **The on-worker recompute was not run** (see Cost).
- The worker's and the local sha256 lists of the run dir were equal (21 files); the second final pull moved 0 files.

## Cost

Hetzner `ccx33` (8 vCPU, x86_64), one worker, created 16:11:11Z, deleted 17:40:47Z: **5,376 s of life =
11.95 vCPU-h** (tranche 15). The work itself ended at 16:43:14Z (≈ 4.4 vCPU-h of life); the worker then sat idle for
about 57 minutes because the implementing agent's turn was paused, and it passed the read's stop (6.9 vCPU-h,
≈ 17:03Z) before it was destroyed. The on-worker recompute was skipped to stop spending; the local recompute gave
MATCH. Details: `/srv/research/tokenomics/openspec/changes/archive/2026-11-29-add-input-timing-split/notes/2.1.md`.

## Files

- `artifacts/timing/timing.json`, `sizes.json` (EXP root), `artifacts/run/` (`run.json`, `segments/`,
  `episode_rows.jsonl`, `reading.json`, `selection.json`, the driver's skeleton `RESULT.md`, left untouched).
- `artifacts/hetzner_envbuild_ccx33.log` (versions: Python 3.12.3, torch 2.15.0+cpu, numpy 2.5.5, scipy 1.18.1, the
  same as EXP-0140), `artifacts/hetzner_task_ccx33_timing.log`, `artifacts/hetzner_task_ccx33_read.log`.

## Conclusions

- The input-timing loss is overwhelmingly **a chain that did not start in the order's first cycle**, not a missing
  buffer: w 0.73 at 12 and 0.81–0.82 at 42, stable over worlds, for both stacks.
- A reactive purchase on today's observations has almost nothing to find (≤ 0.6% of delivered units), and by the
  three-step recipes at TTL 2 that is structural.
- Stock made ahead within the limit (B3) is the second part, 17–26%; the inventory limit itself (B4) barely binds.
- Registered branch: "`within_window`, B2x leading" in all four cells → two candidates for the director (upstream
  demand visibility, an observation/ADR decision for the user; or the read of why the chain fails when the calendar
  allows it), with the EXP-0139 TTL-3 caution (≈ 2%) that visibility alone may not be enough.


## Marked by rebuild rulings 44 / 45 (2026-12-07): possibly affected at 42 producers

**Through EXP-0140's traces, the 64 accept slots declined at most 0.07% of `f40_v15`'s consumer units at 42; the reading stands.** At 42 (deciding, D4): `within_window`, B2x leading, both stacks. No replay: the bounds come from EXP-0140's traces (see its mark: `f40_v15`'s declines in rows with `beyond_k` > 0 at most 0.07% of its consumer units); this record's own rows carry no counter. The accept turn of a producing agent (ADR-0062) had 64 bid slots when this record was played; the slot counts became a setting (`accept_slots`) only with rebuild ruling 41. Bids past the 64th are declined; carried reservations, pending claims and fund requests past their slots are only kept in default order. `beyond_k` (the env's `turn_beyond_k`) counts all of them together. The rows tell declined bids apart through the routing tracer's `trace_rejected_bid_units_*_declined`: for an arm on the default accept turn (`f40_def`), which declines nothing by policy, every declined bid unit is a bid past the slots, and an arm that declined no bid unit at all lost none past them; for `f40_v15`, whose learned accept head declines by policy too, the declined units in rows with `beyond_k` > 0 are an upper bound. The readings are not recomputed. 12-producer readings are not concerned, and the hand-written stack on the plain auction never plays the accept turn.
