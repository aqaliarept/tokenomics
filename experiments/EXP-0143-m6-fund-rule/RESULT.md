# EXP-0143: what the fund's split is worth in delivered units (add-fund-rule-diagnostic)

## Question

Each cycle half of the emission goes to the investment fund, which pays for every input and investment order
producers place. Today stage 1 splits the fund across producers in proportion to their cut-off prices, and stage 2
spends each producer's share on its own orders; whatever a producer does not spend is lost. EXP-0142 found that
final producers get about 86% of the fund and spend a fifth of it, while a third of the raw-input orders of the
intermediate makers are never funded. So: on EXP-0139's worlds at TTL 2 and 12 producers, how many more consumer
units does each stack deliver if the tokens nobody was granted fill the asks still unmet (`cutoff_spill`)? And is it
the split or the fund's size that binds (`all_asks`, a ceiling that grants every ask whatever the fund holds)?
(design.md D4; pre-registration v33 `41449012…`.)

## Setup

- EXP-0139's locked selection is replayed, not redrawn, at TTL 2. **Deciding:** 12 producers, 48 worlds × 2
  episodes × replicates 0 / 1, horizon 100 (192 episodes per stack and rule). **Reported only:** 42 producers,
  24 worlds × 2 episodes × replicate 0, horizon 200 (48 episodes per stack and rule). 1,440 rows.
- Two stacks, neither rebuilt: `k5_rf5` (the bar: hand-written producer + MWWk router) and `f40_v15` (the deployed
  learned stack with its fund / accept turn heads; deciding).
- Three fund rules on the same world-episodes and draw keys:
  - `cutoff`: today's rule (the reference).
  - `cutoff_spill`: today's stages 1 and 2, then a stage 3: every token stage 2 did not grant forms one pool, which
    fills the orders still below their funding target, survival class first, then creation order. Total grants never
    exceed the fund.
  - `all_asks (ceiling)`: every order with a funding target gets its target whatever the fund holds; tokens beyond
    the emission are created. **A ceiling, never a candidate rule.**
- Read-only recorders as EXP-0142 (supply causes, chain timing, fund accounting), plus a recorder of the stage-3 and
  ceiling grants.
- One Hetzner x86 `ccx33` worker; timing → size → read → recompute on the worker, then a local recompute.

## Result (plain English)

**Every reading here is diagnostic.** EXP-0139 to EXP-0142 already read these worlds, so nothing is adopted from
this read. Both stacks were built under today's rule and were not rebuilt. Neither trims its asks to its budget, so
what is measured is **"the same asks, more of them funded"**. A stack trained under another rule might ask
differently and gain more or less.

### Spilling the unused fund is worth about a sixth (learned) to a quarter (bar) more deliveries

- **Learned stack (`f40_v15`, deciding).**
  - Under `cutoff_spill` it delivers **+647.5 consumer units per episode** more than under today's rule
    (3,893.9 → 4,541.4).
  - The noise floor (3 standard errors over the 48 worlds) is 262.7, so the gain is real: reading `gains`.
  - That is **+16.6%** (relative prize 0.166), well over the 5% line, so `cutoff_spill` reads **`lever`**.
  - Every one of the 48 worlds gains (from +3.5 to +2,539 units per episode).
- **Bar (`k5_rf5`).**
  - **+843.0 units per episode** (3,391.2 → 4,234.1), floor 328.4: `gains`.
  - That is **+24.9%**, so it is also **`lever`**.
  - All 48 worlds gain as well.
- **Side effects (the guards).** No guard is worse for either stack. A guard compares the rule with the same stack
  under today's rule, world by world, against a 3 SE floor.
  - **Deaths:** none for the learned stack under any rule. The bar goes from 2 deaths to 1.
  - **Starvation share falls by about a third** for both stacks: 0.656 → 0.333 (learned), 0.766 → 0.453 (bar).
  - **Run-down share rises slightly:** 0.375 → 0.401 (learned), 0.870 → 0.922 (bar).
    - The paired rise (+0.026 learned, +0.052 bar) is below its floor (0.084 / 0.089), so it does not count as
      worse.
    - EXP-0139's stricter rule (worse if above at all) is reported beside it and never decides. It would flag
      run-down for both stacks.
- **The ceiling adds nothing at 12 producers.**
  - `all_asks` gives exactly the same deliveries as `cutoff_spill` on every world, for both stacks (gap 0.0).
  - The reason: the unused tokens always covered every unmet ask. After the spill no ask is left unmet, the pool
    was never short, and no token beyond the fund was ever needed.
  - So what binds is **`split_binds`**: the fund is big enough, and only the way it is split leaves asks unfunded.
- **42 producers (reported only)** read the same.
  - Learned: +7,346 units per episode (+21.7%). Bar: +10,039 (+35.0%). Both `lever`, both `split_binds`.
  - The ceiling adds +82.5 (learned) and +16.6 (bar) over the spill. Both are under the floor (247.5 / 49.9).
  - At 42 the pool ran short in 2.7% (learned) and 0.7% (bar) of cycles.
- **The learned stack still beats the bar under every rule, but by less.** g is the learned stack's units per
  episode minus the bar's, by EXP-0139's rule.
  - At 12 producers g falls from +502.7 under `cutoff` to +307.3 under `cutoff_spill`. Both read `better`.
  - At 42 g falls from +5,217 to +2,524. Both read `better`.
  - The bar gains more from the spill.
- **Tighter worlds gain the most.** ρ is capacity tightness (demand against capacity).
  - Learned, by ρ tercile, loosest to tightest: +304 / +535 / +1,103 units per episode.
  - Bar: +548 / +762 / +1,219.
  - Calm and shocked worlds gain about equally.

### What changes in the mechanism (reported, never deciding)

- **Who gets the fund.**
  - The stage-1 budget split is the same under every rule: final producers 0.85–0.87, intermediate 0.09–0.10, raw
    0.04–0.06.
  - What the spill changes is what is *granted*. At 12 producers, under today's rule final producers receive 0.67 of
    all granted tokens, intermediate 0.28, raw 0.05. Under `cutoff_spill` the shares are 0.53–0.55 / 0.40 /
    0.06–0.07.
  - Intermediate producers now spend 1.25–1.33× their own stage-1 budget (0.75–0.78× today). Final producers still
    spend only 0.18–0.21 of theirs.
- **The fund is far from used up.** Even with every ask funded, only 0.285 (bar) / 0.303 (learned) of the fund is
  spent at 12 producers, against 0.243 / 0.265 today.
  - The spill's stage 3 hands out 0.055–0.057 of the fund.
  - It tops up about 52,000 partly funded orders and funds about 37,000–38,000 that stage 2 had left at zero, per
    stack over 192 episodes.
  - So the fund's size is not the limit: what producers ask for is about a third of the fund.
- **Raw orders never funded.**
  - The intermediate makers' raw-input orders never funded go from **0.300 (learned) / 0.322 (bar) to 0.000**.
  - At 42 producers they go from 0.488 / 0.462 to 0.000.
  - The final producers' intermediate-input orders never funded go from 0.039 / 0.019 to 0.
- **Supplier acceptance improves.** The intermediate supplier now accepts more of the final producers' input orders
  at once:
  - learned 0.614 → 0.797, bar 0.628 → 0.777;
  - never accepted: 0.191 → 0.069 and 0.171 → 0.074;
  - rejected: 0.333 → 0.132 and 0.383 → 0.180.
  - At the intermediate supplier's auction, input bids displaced below an accepted input bid halve: 79,429 → 38,596
    (learned), 70,071 → 35,144 (bar). This fits funded raw inputs letting the intermediate maker take more of its
    orders; the tables do not trace it order by order.
- **Causes of the lost units.** b2 (input ordered, not delivered in time) still leads under every rule. Lost units
  fall by about a quarter: 483,499 → 363,326 (learned), 561,021 → 412,182 (bar).
  - b2's share falls: 0.608 → 0.515 (learned), 0.637 → 0.549 (bar).
  - b4 contention rises (0.182 → 0.221, 0.170 → 0.201), and so does c outbid (0.140 → 0.179, 0.127 → 0.168).
  - Within b2, `late` grows from 0.51 to 0.65 (learned) because the rejected-input sub-causes shrink.
- **Deliveries from stock** rise. The share of consumer orders completed in their placement cycle goes 0.525 → 0.642
  (learned) and 0.450 → 0.591 (bar).
- **Held stock rises:** 348 → 507 units per cycle (learned, +45%), 275 → 404 (bar, +47%). At 42 producers it is
  1,799 → 2,672 and 1,732 → 2,852.
- **Investment rejection almost vanishes:** 0.128 → 0.001 (learned), 0.117 → 0.001 (bar). Investment orders had been
  rejected mostly for lack of funding.

### Outbidding at the supplier's auction (reported)

A topped-up or newly funded input order carries more tokens, so it bids higher at the supplier's auction. Part of a
rule's prize could therefore come from outbidding other bids, not from more funded orders. The table shows where
that could happen.

- **Consumer bids are never outbid by input bids.**
  - Consumer bids land only at final suppliers, and no input bid is placed there.
  - Final-supplier consumer bids displaced below an input bid: 0 under every rule and size.
- **Investment bids all land at raw suppliers.** There:
  - investment bids displaced below an accepted input bid fall from 114 (learned) / 173 (bar) to 0 at 12 producers;
  - at 42 producers they fall from 69 / 122 to 1 / 0.
  - Total investment bids displaced at raw suppliers stay at about 280–330 per 192 episodes at 12 producers. At 42
    they fall from 75–131 to 11.
- **The price of an accepted input bid at the raw supplier** rises from 0.90 to 1.25 tokens per capacity unit (12
  producers) and from 0.96–0.97 to 1.37 (42). Raw-supplier input bids displaced rise a little: 17,246 → 21,342
  (learned).
- So the prize does not come from input bids taking capacity from consumer or investment bids. It comes from orders
  that were never funded now being funded and filled.

### What it leads to (design.md D6, a candidate, never an adopted rule)

**Learned stack (deciding): `lever` with `split_binds`**, and the bar agrees. D6's branch: the director brings the
fund-rule options to the user, with an ADR:

- a fixed spill rule;
- an adaptive split;
- a fund agent.

What binds is named beside it: the split, not the fund's size. At 12 producers the spill reached the ceiling
exactly.

Adoption would need:

- stacks rebuilt under the new rule;
- a pre-registered read on fresh worlds;
- the user's decision on the gate's baseline, since the bar gains more than the learned stack.

`overfunding_hurts` did not occur.

## Cautions

- **Diagnostic only.** EXP-0139 to EXP-0142 read these worlds before. No rule is adopted, or proposed for adoption as
  measured, from this read.
- **`all_asks` is a ceiling, not a rule.** It creates tokens beyond the emission. At 12 producers it never had to
  create any, because the fund already covered every ask.
- **The stacks were not rebuilt.** Both were trained or tuned under today's rule, and neither trims its asks to its
  budget, so the prize is "the same asks, more of them funded". The learned heads were trained on episodes where a
  third of the raw orders went unfunded.
- **The run-down guard is the one to watch.** Run-down rises a little for both stacks: below the pre-registered
  floor, but above it under EXP-0139's stricter rule. Held stock also rises by close to half.
- **The edge shrinks.** The learned stack's lead over the bar shrinks by about 40% at 12 producers under the spill.
  A rule change would move the gate's baseline.

## Conclusions

1. On EXP-0139's worlds, today's cut-off split leaves about 70–75% of the fund unspent. Meanwhile a fifth of the asks
   go unmet, and a third of the intermediate makers' raw orders are never funded. Spilling the unspent tokens onto the
   unmet asks raises deliveries by 16.6% (learned) and 24.9% (bar) at 12 producers, and by 21.7% / 35.0% at 42, with
   no guard worse. Reading: `lever` for both stacks (diagnostic).
2. The split binds, not the fund's size: the spill reaches the all-asks ceiling exactly at 12 producers, and within
   noise at 42.
3. The gain comes from funding orders that were never funded: raw orders never funded fall from 0.30 to 0; the
   intermediate supplier accepts more and rejects less; deliveries from stock rise. It does not come from outbidding
   consumer or investment bids. b2 (input late) still leads the lost units.
4. Next (D6): the director brings the fund-rule options (fixed spill, adaptive split, fund agent) to the user with an
   ADR. DIAGNOSTICS 43 outcome filled.

## Tables

Every number below comes from `artifacts/run/reading.json` or `artifacts/run/episode_rows.jsonl`.

### Readings (deciding: D4, 12 producers; diagnostic)

| arm | prize `cutoff_spill` (mean, 3 SE floor, relative) | prize `all_asks (ceiling)` | guards worse (spill) | `cutoff_spill` | binds |
|---|---|---|---|---|---|
| `k5_rf5` | gains (843.0, 328.4, 0.249) | gains (843.0, 328.4, 0.249) | none | lever | split_binds |
| `f40_v15` | gains (647.5, 262.7, 0.166) | gains (647.5, 262.7, 0.166) | none | lever | split_binds |

Ceiling gap (`all_asks (ceiling)` − `cutoff_spill`): 0.0 on all 48 worlds for both stacks → `level`.

### Guards (12 producers, `cutoff_spill` vs `cutoff`, paired per world; `all_asks` identical)

| arm | deaths (mean, floor; share cutoff → rule) | run-down (mean, floor) | starvation (mean, floor) | worse | EXP-0139 rule (reported) |
|---|---|---|---|---|---|
| `k5_rf5` | −0.0052, 0.0156; 0.0104 → 0.0052 | +0.0521, 0.0892 | −0.3125, 0.1779 | none | run-down (0.870 → 0.922) |
| `f40_v15` | 0, 0; 0 → 0 | +0.0260, 0.0843 | −0.3229, 0.1881 | none | run-down (0.375 → 0.401) |

### 42 producers (reported, same rules)

| arm | prize `cutoff_spill` (mean, floor, relative) | prize `all_asks (ceiling)` | ceiling gap (mean, floor) | guards worse | reading | binds |
|---|---|---|---|---|---|---|
| `k5_rf5` | gains (10,038.9, 7,124.8, 0.350) | gains (10,055.6, 7,134.1, 0.350) | level (16.6, 49.9) | none (EXP-0139 rule: run-down) | lever | split_binds |
| `f40_v15` | gains (7,346.4, 5,582.7, 0.217) | gains (7,428.9, 5,710.7, 0.219) | level (82.5, 247.5) | none | lever | split_binds |

### Delivered units, guards and fund per rule (reported)

| size | arm | rule | units / episode | fill | deaths | run-down | starvation | fund spent | unmet after rule | pool short | beyond fund |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | k5_rf5 | cutoff | 3391.2 | 0.531 | 0.010 | 0.870 | 0.766 | 0.243 | 0.222 | 1.000 | 0 |
| 12 | k5_rf5 | cutoff_spill | 4234.1 | 0.659 | 0.005 | 0.922 | 0.453 | 0.285 | 0.000 | 0.000 | 0 |
| 12 | k5_rf5 | all_asks (ceiling) | 4234.1 | 0.659 | 0.005 | 0.922 | 0.453 | 0.285 | 0.000 | 0.000 | 0 |
| 12 | f40_v15 | cutoff | 3893.9 | 0.602 | 0.000 | 0.375 | 0.656 | 0.265 | 0.228 | 1.000 | 0 |
| 12 | f40_v15 | cutoff_spill | 4541.4 | 0.702 | 0.000 | 0.401 | 0.333 | 0.303 | 0.000 | 0.000 | 0 |
| 12 | f40_v15 | all_asks (ceiling) | 4541.4 | 0.702 | 0.000 | 0.401 | 0.333 | 0.303 | 0.000 | 0.000 | 0 |
| 42 | k5_rf5 | cutoff | 28695.1 | 0.537 | 0.000 | 0.833 | 0.812 | 0.289 | 0.284 | 1.000 | 0 |
| 42 | k5_rf5 | cutoff_spill | 38734.1 | 0.725 | 0.000 | 0.917 | 0.458 | 0.337 | 0.001 | 0.007 | 0 |
| 42 | k5_rf5 | all_asks (ceiling) | 38750.7 | 0.725 | 0.000 | 0.917 | 0.458 | 0.337 | 0.000 | 0.000 | 17003 |
| 42 | f40_v15 | cutoff | 33912.1 | 0.635 | 0.000 | 0.375 | 0.646 | 0.302 | 0.318 | 1.000 | 0 |
| 42 | f40_v15 | cutoff_spill | 41258.5 | 0.772 | 0.000 | 0.375 | 0.333 | 0.344 | 0.006 | 0.027 | 0 |
| 42 | f40_v15 | all_asks (ceiling) | 41341.0 | 0.774 | 0.000 | 0.375 | 0.333 | 0.347 | 0.000 | 0.000 | 162879 |

(fund spent = granted / fund; unmet after rule = share of asked tokens left ungranted; pool short = share of cycles
where the pool did not cover every unmet ask (under `cutoff`, cycles with an unmet ask); beyond fund = tokens
created beyond the fund, all episodes.)

### Fund by role and the chain (reported)

Columns:

- **budget** and **granted:** final / intermediate / raw, as shares of the stage-1 budget and of the tokens granted.
- **stage 3:** stage-3 grants as a share of the fund.
- **unmet st. 2:** share of asked tokens unmet after stage 2, all producers and intermediate.
- **raw never funded:** raw-input orders never funded.
- **I-input acc.:** intermediate input orders accepted at once / never / rejected.
- **from stock:** share of consumer orders completed in their placement cycle.
- **holding:** held stock, units per cycle.
- **inv. rej.:** investment rejection rate.

| size | arm | rule | budget F/I/R | granted F/I/R | spent | stage 3 | unmet st. 2 (all, I) | raw never funded | I-input acc. now / never / rejected | from stock | holding | inv. rej. |
|---:|---|---|---|---|---:|---:|---|---:|---|---:|---:|---:|
| 12 | k5_rf5 | cutoff | 0.866/0.091/0.043 | 0.670/0.282/0.048 | 0.243 | 0.000 | 0.222, 0.463 | 0.322 | 0.628/0.171/0.383 | 0.450 | 274.9 | 0.117 |
| 12 | k5_rf5 | cutoff_spill | 0.857/0.092/0.050 | 0.530/0.404/0.066 | 0.285 | 0.055 | 0.192, 0.427 | 0.000 | 0.777/0.074/0.180 | 0.591 | 404.2 | 0.001 |
| 12 | k5_rf5 | all_asks (ceiling) | 0.857/0.092/0.050 | 0.530/0.404/0.066 | 0.285 | 0.055 | 0.192, 0.427 | 0.000 | 0.777/0.074/0.180 | 0.591 | 404.2 | 0.001 |
| 12 | f40_v15 | cutoff | 0.856/0.097/0.047 | 0.671/0.283/0.046 | 0.265 | 0.000 | 0.228, 0.473 | 0.300 | 0.614/0.191/0.333 | 0.525 | 348.2 | 0.128 |
| 12 | f40_v15 | cutoff_spill | 0.854/0.090/0.056 | 0.545/0.396/0.058 | 0.303 | 0.057 | 0.189, 0.445 | 0.000 | 0.797/0.069/0.132 | 0.642 | 506.5 | 0.001 |
| 12 | f40_v15 | all_asks (ceiling) | 0.854/0.090/0.056 | 0.545/0.396/0.058 | 0.303 | 0.057 | 0.189, 0.445 | 0.000 | 0.797/0.069/0.132 | 0.642 | 506.5 | 0.001 |
| 42 | k5_rf5 | cutoff | 0.866/0.092/0.041 | 0.701/0.265/0.034 | 0.289 | 0.000 | 0.284, 0.542 | 0.462 | 0.622/0.208/0.459 | 0.557 | 1732.2 | 0.104 |
| 42 | k5_rf5 | cutoff_spill | 0.851/0.098/0.051 | 0.532/0.413/0.055 | 0.337 | 0.078 | 0.232, 0.455 | 0.000 | 0.839/0.061/0.139 | 0.745 | 2852.2 | 0.000 |
| 42 | k5_rf5 | all_asks (ceiling) | 0.851/0.098/0.051 | 0.532/0.413/0.055 | 0.337 | 0.078 | 0.231, 0.455 | 0.000 | 0.839/0.060/0.139 | 0.745 | 2848.7 | 0.000 |
| 42 | f40_v15 | cutoff | 0.858/0.098/0.044 | 0.687/0.279/0.034 | 0.302 | 0.000 | 0.318, 0.579 | 0.488 | 0.660/0.186/0.333 | 0.654 | 1798.7 | 0.122 |
| 42 | f40_v15 | cutoff_spill | 0.857/0.090/0.053 | 0.551/0.406/0.043 | 0.344 | 0.079 | 0.233, 0.485 | 0.000 | 0.875/0.055/0.084 | 0.777 | 2671.9 | 0.001 |
| 42 | f40_v15 | all_asks (ceiling) | 0.856/0.090/0.054 | 0.552/0.405/0.043 | 0.347 | 0.081 | 0.233, 0.485 | 0.000 | 0.878/0.052/0.081 | 0.779 | 2699.6 | 0.000 |

Stage 3 at 12 producers ran in 0.944 (bar) / 0.948 (learned) of cycles. It topped up 53,083 / 52,056 orders and
funded 36,745 / 37,989 that stage 2 had left at zero.

### Causes of lost consumer units (reported; shares of lost units)

| size | arm | rule | lost units | b2 not delivered | b4 contention | c outbid | a capacity | reading | b2 `late` share |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|
| 12 | k5_rf5 | cutoff | 561,021 | 0.637 | 0.170 | 0.127 | 0.053 | leading b2 | 0.439 |
| 12 | k5_rf5 | cutoff_spill | 412,182 | 0.549 | 0.201 | 0.168 | 0.067 | leading b2 | 0.608 |
| 12 | f40_v15 | cutoff | 483,499 | 0.608 | 0.182 | 0.140 | 0.060 | leading b2 | 0.512 |
| 12 | f40_v15 | cutoff_spill | 363,326 | 0.515 | 0.221 | 0.179 | 0.070 | leading b2 | 0.648 |
| 42 | k5_rf5 | cutoff | 1,173,768 | 0.655 | 0.092 | 0.107 | 0.093 | leading b2 | 0.362 |
| 42 | k5_rf5 | cutoff_spill | 697,849 | 0.518 | 0.109 | 0.144 | 0.142 | leading b2 | 0.604 |
| 42 | f40_v15 | cutoff | 925,042 | 0.653 | 0.102 | 0.121 | 0.120 | leading b2 | 0.468 |
| 42 | f40_v15 | cutoff_spill | 576,867 | 0.562 | 0.120 | 0.150 | 0.163 | leading b2 | 0.670 |

(`all_asks (ceiling)` equals `cutoff_spill` at 12 producers; at 42 it is within 0.006 on every share.)

### Outbidding at the supplier's auction (reported)

The column "investment displaced there" is counted at the supplier role where investment bids actually land (raw if
all go to raw); it sits next to the run-down guard.

| size | arm | rule | input accepted price (raw / interm. / final suppliers) | investment bids land at | investment displaced there (all roles) | of which below an input bid there (all roles) | run-down |
|---:|---|---|---:|---|---:|---:|---:|
| 12 | k5_rf5 | cutoff | 0.90 / 1.08 / – | raw | 329 (329) | 173 (173) | 0.870 |
| 12 | k5_rf5 | cutoff_spill | 1.25 / 1.03 / – | raw | 297 (297) | 0 (0) | 0.922 |
| 12 | k5_rf5 | all_asks (ceiling) | 1.25 / 1.03 / – | raw | 297 (297) | 0 (0) | 0.922 |
| 12 | f40_v15 | cutoff | 0.90 / 1.08 / – | raw | 280 (280) | 114 (114) | 0.375 |
| 12 | f40_v15 | cutoff_spill | 1.25 / 1.04 / – | raw | 298 (298) | 0 (0) | 0.401 |
| 12 | f40_v15 | all_asks (ceiling) | 1.25 / 1.04 / – | raw | 298 (298) | 0 (0) | 0.401 |
| 42 | k5_rf5 | cutoff | 0.96 / 1.05 / – | raw | 131 (131) | 122 (122) | 0.833 |
| 42 | k5_rf5 | cutoff_spill | 1.37 / 1.02 / – | raw | 11 (11) | 0 (0) | 0.917 |
| 42 | k5_rf5 | all_asks (ceiling) | 1.37 / 1.01 / – | raw | 11 (11) | 0 (0) | 0.917 |
| 42 | f40_v15 | cutoff | 0.97 / 1.05 / – | raw | 75 (75) | 69 (69) | 0.375 |
| 42 | f40_v15 | cutoff_spill | 1.37 / 1.03 / – | raw | 11 (11) | 1 (1) | 0.375 |
| 42 | f40_v15 | all_asks (ceiling) | 1.37 / 1.04 / – | raw | 11 (11) | 1 (1) | 0.375 |

By role and bid kind, `cutoff` → `cutoff_spill`:

- **Bid kinds by role.** Final suppliers see consumer bids only. Intermediate suppliers see input bids only. Raw
  suppliers see input and investment bids.
- **Consumer bids displaced at final suppliers** (none below an input bid):
  - 12 producers: 25,449 → 23,828 (learned), 28,643 → 26,793 (bar);
  - 42 producers: 30,209 → 22,579, 34,759 → 27,003.
- **Input bids displaced below an accepted input bid at intermediate suppliers:**
  - 12 producers: 79,429 → 38,596 (learned), 70,071 → 35,144 (bar);
  - 42 producers: 269,153 → 98,221, 203,560 → 72,566.

### Edge `f40_v15` − `k5_rf5` per rule (reported, EXP-0139's rule)

| size | rule | g (units / episode) | floor | reading |
|---:|---|---:|---:|---|
| 12 | cutoff | 502.7 | 240.0 | better |
| 12 | cutoff_spill | 307.3 | 164.7 | better |
| 12 | all_asks (ceiling) | 307.3 | 164.7 | better |
| 42 | cutoff | 5,216.9 | 3,935.5 | better |
| 42 | cutoff_spill | 2,524.4 | 2,330.9 | better |
| 42 | all_asks (ceiling) | 2,590.3 | 2,461.2 | better |

### Prize of `cutoff_spill` by ρ tercile and regime (reported; mean, SE, worlds)

| size | arm | ρ t1 | ρ t2 | ρ t3 | calm | shocked |
|---:|---|---|---|---|---|---|
| 12 | k5_rf5 | 548.0, 159.3, 16 | 762.3, 168.4, 16 | 1,218.6, 208.0, 16 | 831.4, 161.3, 25 | 855.6, 150.2, 23 |
| 12 | f40_v15 | 304.3, 75.5, 16 | 535.4, 122.7, 16 | 1,103.0, 169.8, 16 | 632.9, 134.3, 25 | 663.4, 113.1, 23 |
| 42 | k5_rf5 | 1,886.9, 584.0, 8 | 6,754.2, 2,715.5, 8 | 21,475.7, 4,261.6, 8 | 9,002.0, 2,444.4, 13 | 11,264.4, 4,421.9, 11 |
| 42 | f40_v15 | 610.2, 221.6, 8 | 4,247.4, 1,263.2, 8 | 17,181.5, 3,288.9, 8 | 6,997.6, 2,541.9, 13 | 7,758.6, 2,860.6, 11 |

(ρ tercile edges at 12 producers: 0.564, 1.369.)

## Validity

- **Timing** (`artifacts/timing/timing.json`): exit 0, 16 jobs, `invalid: []`, `dropped_tables: {}`, `host_arch`
  x86_64, wall 331.7 s.
  - **D3.6 copy check:** the 4 timing world-episodes played under `cutoff` through the bound copy
    `_start_ordering_by_rule` all equal their EXP-0139 rows (`diff: []`, `fd_rule_in_force` `unset`). These are 12
    and 42 producers × `k5_rf5` / `f40_v15`.
- **Size** (`sizes.json`): exit 0, `run: true`, no cuts.
  - Estimate 14.11 vCPU-h, limit 15.97 (= (25 − 1.042) / 1.5), stop 21.17.
- **Run** (`artifacts/run/`): `run.exit` 0, `reading.json` `valid`, `invalid: []`, `dropped_tables: {}`.
  - 1,440 rows: 192 per stack and rule at 12 producers, 48 at 42.
  - **D3.1:** every `cutoff` row (480) was checked against its EXP-0139 TTL-2 row.
  - **D3.2:** 448 twins (384 at 12, 64 at 42), all with an empty `fd_twin_diff`.
  - **D3.4:** `fr_identity` is 0 on every row.
  - **D3.7:** the rule in force equals the job's rule on every row (`unset` on the 480 `cutoff` rows).
  - Measured CPU time 38,193 s against the estimated 49,639.
- **Recompute on the worker:** MATCH, 8 jobs replayed, exit 0. It ran 161 s, 10:12:40Z → 10:15:21Z
  (`artifacts/recompute_worker.log`, `artifacts/recompute.worker.exit`).
- **Recompute locally:** MATCH, 8 jobs replayed, exit 0. It ran under `MemoryMax=1.6G`, `--workers 1`: 7 min 16 s,
  peak RSS 0.59 GB (`artifacts/recompute_local.log`, `artifacts/run/recompute.exit`).
- **Cost:** one Hetzner x86 `ccx33` (`worker-fund21`), 08:43:34Z → 10:15:58Z: **12.320 vCPU-h** of the 25 tranche.
  The detached watchdog pulled the results (sha256 lists equal, 54 files) and deleted the worker.
- **Code and pins:** commit `da4ed46e17fa894245770584342511e605e7c481`; v33 `41449012…`, v32 `ce8e9bbf…`.
  - The pinned tree was proved byte-equal on the worker (308-file manifest, before and after install).
  - Env: `artifacts/hetzner_envbuild_ccx33.log`.
- Only `artifacts/run/episode_rows.jsonl` of the run rows is kept. `rows.live.jsonl` and `segments/` were deleted
  after the local recompute.

## Director addendum (2026-11-30)

**Independent check.** A streaming pass over `artifacts/run/episode_rows.jsonl` (1,440 rows) reproduces, per
size, arm and rule, the delivered units, the paired per-world difference to `cutoff` and its 3 SE floor
(12 producers: +647.5 / 262.7 learned, +843.0 / 328.4 bar; 42 producers: +7,346 / 5,583 and +10,039 / 7,125).
`cutoff_spill` gains in every world: 48 of 48 at 12 producers and 24 of 24 at 42, for each arm.

**My reading** (diagnostic: these worlds were read before; stacks not rebuilt):

1. **The size, in context.** +16.6% / +24.9% delivered units at 12 producers (learned / bar) and +21.7% /
   +35.0% at 42. A longer order lifetime gave +1.9% / +3.8% (TTL 3, EXP-0139 / EXP-0142). The learned stack's
   whole lead over the bar under today's rule is 502.7 units per episode, 14.8% of the bar's units.
2. **Lost units** fall by 25% / 27% at 12 producers and by 38% / 41% at 42.
3. **The gain grows with tightness.** By ρ tercile, learned stack: +304 / +535 / +1,103 units per episode at
   12 producers, +610 / +4,247 / +17,429 at 42. Calm and shocked worlds gain alike.
4. **Nothing above the simple rule.** The ceiling equals the spill on all 48 worlds at 12 producers and within
   noise at 42; about 30% of the fund is spent with every ask met. On these worlds, for these stacks' asks, an
   adaptive split or a fund agent has no room over "let unspent tokens fund unmet asks".
5. **What still loses units under the spill rule.** (b2) stays the largest class (0.52 / 0.55 at 12), now mostly
   inputs that arrive late (0.65 / 0.61 of b2; lost upstream 0.34 / 0.38); then contention (0.22 / 0.20),
   outbid (0.18 / 0.17) and capacity (0.07 at 12; 0.16 / 0.14 at 42).
6. **Side effects to carry forward.** Held stock rises by 46% / 47% at 12 producers. The run-down share rises
   within its floor (0.375 → 0.401 learned, 0.870 → 0.922 bar; at 42 the bar 0.833 → 0.917). The starvation
   share about halves.
7. **The learned stack's lead shrinks** from 502.7 to 307.3 units per episode at 12 producers (still `better`):
   the bar gains more from funding.

**Not shown.** Fresh worlds; the gate's worlds; rebuilt stacks; a world where the asks exceed the fund.


## Marked by rebuild rulings 44 / 45 (2026-12-07): possibly affected at 42 producers

**The 64 accept slots declined at most 0.04% of `f40_v15`'s consumer units at 42 here; the reading stands.** At 42 (reported only): both stacks `lever` / `split_binds`; the edge `better` under both rules. `f40_v15`: `beyond_k` > 0 on 5 / 144 rows; in those rows 2,435 consumer-bid units and 50,491 input-bid units were declined for any reason, at most 0.04% of its consumer units at 42. The accept turn of a producing agent (ADR-0062) had 64 bid slots when this record was played; the slot counts became a setting (`accept_slots`) only with rebuild ruling 41. Bids past the 64th are declined; carried reservations, pending claims and fund requests past their slots are only kept in default order. `beyond_k` (the env's `turn_beyond_k`) counts all of them together. The rows tell declined bids apart through the routing tracer's `trace_rejected_bid_units_*_declined`: for an arm on the default accept turn (`f40_def`), which declines nothing by policy, every declined bid unit is a bid past the slots, and an arm that declined no bid unit at all lost none past them; for `f40_v15`, whose learned accept head declines by policy too, the declined units in rows with `beyond_k` > 0 are an upper bound. The readings are not recomputed. 12-producer readings are not concerned, and the hand-written stack on the plain auction never plays the accept turn. **Conservative where the learned stack is ahead:** the slots could only have held back the learned stack (under turns), never the hand-written stack (plain auction), so a reading with the learned stack ahead stands as a lower bound.
