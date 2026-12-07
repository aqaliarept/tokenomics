# EXP-0144: the budget-first fund, restored (add-budget-first-fund-diagnostic)

## Question

Today a producing agent places its input and investment orders before it knows how much money it has. The fund
is split afterwards among the producers that asked, and each order carries a fixed cost from the world's
configuration, so the fund's share never reaches the prices paid upstream. The user's principle (2026-11-30) is
"no order without money". The user asked to restore the original mechanism and measure it at once.

The restored mechanism (`spend_cutoff`, the candidate) works in three steps:
- Every producer's budget is set at the start of the cycle, before it orders. The share follows the cut-off price of
  its last round with an accepted bid; a producer with no price history gets an equal share.
- The budget is spent whole over the producer's orders in proportion to their costs, with no cap at the cost.
- The hand-written planner of the bar is given its own budget, so it orders only what it can pay at cost,
  investments included.

`spend_receipts` was reported beside it. It sets the share from an average of the tokens the producer received for
the bids it accepted, with a 10% equal floor.

The question: does the bar (`k5_rf5`) deliver more consumer units under the restored mechanism than under today's
rule? And does it reach what the spill rule of EXP-0143 delivers? The spill rule lets the tokens nobody was granted
top up the unmet asks. (design.md D5; pre-registration v35 `f69557c2…`.)

## Setup

- EXP-0143's world-episodes are replayed, not redrawn: EXP-0139's locked selection at TTL 2.
  - **Deciding:** 12 producers, 48 worlds × 2 episodes × replicates 0 / 1, horizon 100 (192 episodes per stack and
    mechanism).
  - **Reported:** 42 producers, 24 worlds × 2 episodes × replicate 0, horizon 200.
  - 960 jobs in all.
- Two stacks, neither rebuilt:
  - `k5_rf5`: the bar, hand-written producer + MWWk router. **It decides.**
  - `f40_v15`: the deployed learned stack, reported only. It was trained under today's fund, so it meets prices
    outside its training range here. It does not see its budget, and its fund-turn scores do nothing under the
    mechanism.
- **The references** are EXP-0143's recorded rows for the same world-episodes under `cutoff` (today's rule) and
  `cutoff_spill` (the spill rule).
  - A sample of 8 of those jobs (one per size, stack and rule) was replayed first, on this run's code and machine.
  - All 8 equal their recorded rows, the learned stack included. That holds on a ccx53, a larger machine type than
    the ccx33 EXP-0143 ran on.
- **Every job was recorded in the event store.**
  - The dataset, 960 episodes and 0.88 GB of Parquet, sits outside git at
    `/srv/research/event-data/EXP-0144-m6-fund-budget-first/`; its manifest is committed.
  - 128 jobs were also played unrecorded first (the twins), and every one equals its recorded play.
- **The mechanism identities hold on every cycle of every episode**, checked by a query over the dataset:
  - one budget per producer per cycle, and the budgets sum to the fund;
  - a producer that asks is granted exactly its budget;
  - each budget is the share its mechanism gives, recomputed from the previous cycle's recorded state;
  - that state matches the auction's accepted bids.

## Result (plain English)

**The restored mechanism does not help the bar, and it costs it what the spill rule gained. D7's branch is `stop`.**

- **Against today's rule, the bar reads `none`.** Under `spend_cutoff` it delivers 3,400 units per episode against
  3,391 under today's rule: +8.9, well inside the noise floor of 216.
- **Against the spill rule, it reads `below_patch`.** It delivers 834 units per episode fewer than under
  `cutoff_spill` (−19.7%, floor 333).
- **Two side-effect guards are worse than under today's rule, so D7 says stop.** Both cross their lines only just:
  - **Deaths:** 4 dead episodes of 192 instead of 2. The death share rises by 0.0104 against a line of 0.01.
  - **Run-down:** the share of episodes that run capacity down rises by 0.078, against a 3 SE floor of 0.078.
  - Against the spill rule, deaths and starvation are worse; this is named, and does not stop by itself.
- **`spend_receipts` reads the same for the bar.** It is `none` against today's rule (+51, floor 375) and
  `below_patch` against the spill (−792). One guard is worse than under today's rule (deaths). The two mechanisms do
  not differ for the bar (+43, floor 323).
- **The learned stack, outside its training range, gains as the spill rule does.**
  - It reads `lever` against today's rule: +661 units (+17.0%) under `spend_cutoff`, +652 under `spend_receipts`.
  - It reads `matches_patch` against the spill (+13, floor 18). No guard is worse.
  - It does not see its budget and orders as it did before. In 18.5% of its producer-cycles its asks at cost exceed
    its budget. Because the budget is spread over whatever it orders, every order is funded.
- **42 producers (reported) look the same.**
  - The bar reads `none` against today's rule and `below_patch` against the spill under `spend_cutoff` (−10,022
    units, −26%, floor 7,175). One more episode dies.
  - Under `spend_receipts` the bar is `matches_patch` (−6,239, floor 6,880), and spend_receipts beats spend_cutoff
    there (+3,783, floor 3,144).
  - The learned stack reads `lever` / `matches_patch` under both mechanisms (+21%).

### Why the bar does not gain (what the tables show; a diagnosis is the next step, not done here)

- **The bar asks for less.**
  - Its planner now orders within its own budget: no producer-cycle's asks at cost exceed the budget.
  - Its intermediate producers ask for 19,820 tokens of orders at cost per episode, against 25,282 under the spill
    rule and 26,288 for the learned stack under the same mechanism.
  - Its consumer units lost to orders expiring unfinished (TTL) rise to 2,257 per episode, from 1,620 under the
    spill. That difference (+637) is most of the 834-unit gap.
  - So the per-cycle trim to the budget cuts the inputs the intermediate level buys. The events can say in which
    cycles the budget fell below what the planner wanted.
- **Where the budget goes.**
  - Shares by chain level settle within about 20 cycles, at about 0.57 final / 0.19 intermediate / 0.24 raw for the
    bar. EXP-0143's stage-1 shares were 0.86 / 0.09 / 0.05.
  - The intermediate level now gets twice its old share, and its accepted input price rises from about 1 to 5.6.
  - Raw producers receive a quarter of the fund but leave about two thirds of it unspent for want of orders: 37,000
    of 54,000 tokens per episode.
- **What did not happen.**
  - Restoration bids lost to a dearer bid stay negligible (0.2–0.5 per episode).
  - No order went without a target, and no cycle had every price at 0.
  - Investment rejection falls to about 0.001 under both mechanisms, as under the spill.

## Readings (deciding: the bar, `spend_cutoff`, 12 producers)

Rules: per world the mean over episodes and replicates of the paired difference in delivered units, then the mean
over worlds, with a floor of 3 SE over worlds. Guards: the paired 3 SE floor, and deaths also by a death-share rise
above 0.01. Labels: `lever` / `minor` / `none` / `harmful` against today's rule; `above_patch` / `matches_patch` /
`below_patch` against the spill.

| size | stack | mechanism | vs cutoff: mean (floor, relative) | label | vs spill: mean (floor) | label | guards worse (cutoff; spill named) |
|---:|---|---|---|---|---|---|---|
| 12 | k5_rf5 | spend_cutoff | +8.9 (216.3, +0.003) | none | −834.1 (332.6) | below_patch | deaths, rundown; deaths, starvation |
| 12 | k5_rf5 | spend_receipts | +51.4 (375.2, +0.015) | none | −791.5 (444.1) | below_patch | deaths; deaths, starvation |
| 12 | f40_v15 (outside training range) | spend_cutoff | +660.9 (265.6, +0.170) | lever | +13.4 (17.6) | matches_patch | none |
| 12 | f40_v15 (outside training range) | spend_receipts | +652.4 (266.6, +0.168) | lever | +4.9 (25.9) | matches_patch | none |
| 42 | k5_rf5 | spend_cutoff | +17.2 (3,080.5, +0.001) | none | −10,021.7 (7,175.4) | below_patch | deaths; deaths, starvation |
| 42 | k5_rf5 | spend_receipts | +3,800.3 (5,213.9, +0.132) | none | −6,238.6 (6,880.5) | matches_patch | none |
| 42 | f40_v15 (outside training range) | spend_cutoff | +7,173.4 (5,355.7, +0.212) | lever | −173.0 (465.6) | matches_patch | none |
| 42 | f40_v15 (outside training range) | spend_receipts | +7,378.1 (5,581.9, +0.218) | lever | +31.7 (82.3) | matches_patch | none |

spend_receipts − spend_cutoff: bar 12 +42.6 (floor 323.4, level), learned 12 −8.5 (26.9, level); bar 42 +3,783.1
(3,144.4, gains), learned 42 +204.7 (478.3, level).

## What it leads to (design.md D7; a proposal, nothing adopted)

**`stop`.** The bar's `spend_cutoff` reads `none` against today's rule, and two guards are worse than under today's
rule (deaths, run-down). By precedence, the side effect is diagnosed from the events first.
- Had the guards held, the branch would have been `below_patch`, since the bar loses 834 units against the spill.
  `spend_receipts` is below the patch too, so the share signal is not the suspect.
- The learned stack, reported only, would read `adoption_proposal` (lever, matches the patch). It decides nothing:
  it orders without seeing its budget, so it does not follow the user's principle.
- Both guard crossings are marginal: 2 more deaths in 192 episodes, and a run-down rise equal to its floor. The
  director weighs them; the rule makes them a stop.

## Cautions (design.md D8)

- A mechanical allocation says nothing of what a learned one reaches.
- The stacks were built under today's rule. The learned stack is outside its training range: its fund turn reads
  today's formula and its scores are inert, and it does not see its budget.
- `spend_receipts`' two constants (average 0.5, floor 0.10 of the fund) are untuned; a poor result may be theirs.
- The worlds were read before (EXP-0139 to EXP-0143): every reading is diagnostic.

## Run

- **Machine:** one Hetzner `ccx53` (32 vCPU, AMD EPYC-Milan, x86). It was created on the first try, so the raised
  limit allows it. Tailnet only, public port 22 closed.
- **Source:** run commit `7a0874a6ec2fc654ee08fc257b3b5f1ea5b09c43`, the `git archive` of the whole repo. The package
  tree (338 files) is byte-equal to the commit's, before and after install. All 7 input and checkpoint hashes match.
- **Order on the worker:** `--mode references` (8 equal, exit 0), then the full suite, then `--mode run` (exit 0,
  `valid`, `invalid: []`), then `--mode recompute` on the worker (MATCH, 34 s).
  - The detached watchdog then pulled the directory twice and deleted the worker.
  - The pulled files equal the worker's: all 405 remote files have equal hashes. The local copy also held 5,758
    per-episode scratch files under `work/`, pulled mid-run before the run deleted them; they were removed.
  - `eval.events verify` on the pulled dataset gives MATCH (10 s).
- **Full suite** (24 disjoint file sets; `artifacts/suite_worker.txt`): 3,608 passed, 1 failed, 6 skipped,
  1 deselected.
  - That is the last full VM run plus the 78 tests added since.
  - The failure compares a hard-coded `/srv/research/tokenomics` path; on the worker the repo sat at
    `/opt/tokenomics`.
  - Two extra skips need git history the worker lacks.
  - All three pass on the research VM as targeted tests.
  - The suite took three passes. The first had a harness error (`--basetemp` parent missing). The second showed 5
    path failures, cut to 1 by a symlink.
- **Cost:** worker life 22.32 vCPU-h of the 30 tranche (15:04:25Z → 15:46:16Z on 32 vCPU).
  - Setup, references and the suite: 9.46. That is over the ≤ 4 sizing set for the suite: 32 vCPU bill fast, and
    the suite ran three times.
  - The run: 11.79, under its 14 stop.
  - Recompute, pulls and delete: 1.08.
  - About €0.51 prorated, €0.73 billed (one started hour at €0.7259).
- **Store:** recording overhead from the twins is +17% (bar, 12), +9% (bar, 42) and −5 / −7% for the learned stack;
  the twin pays the checkpoint load. 175,000 events and 0.92 MB per episode on average.

Files: `artifacts/run/` (episode_rows.jsonl, reading.json, references.json, manifest.json, run.json, selection files,
exit markers, segment stats), `artifacts/watchdog.log`, `artifacts/recompute_worker.log`, `artifacts/suite_worker.txt`.

## Director addendum (2026-11-30)

**Independent check.** The eight readings were recomputed from `artifacts/run/episode_rows.jsonl` and EXP-0143's
`episode_rows.jsonl` (per world the mean paired difference, the mean over worlds, 3 SE): every mean and floor in
the table above is reproduced to the printed digit. Worlds where the mechanism is ahead: the bar under
`spend_cutoff` 19 of 48 against today's rule and 0 of 48 against the spill; the learned stack 48 of 48 against
today's rule. Guards for the bar against today's rule: run-down +0.0781 (floor 0.0779), deaths 4 against 2 of 192.

**What the rows add** (12 producers, per episode):

| stack, rule | units | consumer units lost at TTL, inputs short | producer orders displaced | producer orders lost at TTL | held stock per cycle |
|---|---:|---:|---:|---:|---:|
| bar, today's rule | 3,391 | 1,446 | 901 | 1,567 | 275 |
| bar, spill | 4,234 | 871 | 459 | 739 | 404 |
| bar, `spend_cutoff` | 3,400 | 1,389 | 894 | 1,262 | 280 |
| learned, today's rule | 3,894 | 1,149 | 1,016 | 1,129 | 348 |
| learned, spill | 4,541 | 728 | 499 | 427 | 507 |
| learned, `spend_cutoff` | 4,555 | 706 | 549 | 410 | 506 |

Under `spend_cutoff` the bar looks like the bar under today's rule in every column, and the learned stack looks
like the learned stack under the spill in every column.

**Reading of the stop (a hypothesis, to be tested; the suspect is the director's own design).** The mechanism
grants about three times the asks at cost (171,000 against 57,700 tokens per episode), so money is not short in
total. The bar's planner, by design.md D1.3 and ruling 6, caps its asks at budget ÷ the configured cost per unit.
Its intermediate producers then ask 19,820 at cost against 25,282 under the spill. The learned stack does not see
its budget: its asks at cost exceed the budget in 39% of its intermediate producer-cycles, the orders carry less
than their cost, they are accepted, and it delivers what the spill delivers. So the cap, not the mechanism, is the
suspected cause of the bar's missing gain and of its two marginal guards (a restoration the budget cannot pay at
cost is not ordered). The alternative is the split across producers (final 0.57, intermediate 0.18, raw 0.25, two
thirds of the raw level's budget unspent).

**Next:** the ablation of design.md D9 (the bar under the mechanism with the planner uncapped), tasks 3.1 and 3.2.
Whatever it reads, two facts stand: the shares do move with prices (86 / 9 / 5 to 57 / 18 / 25 within about 20
cycles, the intermediate input price from 1 to 5.6), and for the learned stack that movement adds nothing beyond
every ask being funded (`matches_patch`).


## Marked by rebuild rulings 44 / 45 (2026-12-07): possibly affected at 42 producers

**The 64 accept slots declined at most 0.05% of `f40_v15`'s consumer units at 42 here; the reading stands.** At 42 (reported): `f40_v15` `lever` / `matches_patch` under both mechanisms. `f40_v15`: `beyond_k` > 0 on 2 / 98 rows; in those rows 2,111 consumer-bid units and 28,576 input-bid units were declined for any reason, at most 0.05% of its consumer units at 42. The accept turn of a producing agent (ADR-0062) had 64 bid slots when this record was played; the slot counts became a setting (`accept_slots`) only with rebuild ruling 41. Bids past the 64th are declined; carried reservations, pending claims and fund requests past their slots are only kept in default order. `beyond_k` (the env's `turn_beyond_k`) counts all of them together. The rows tell declined bids apart through the routing tracer's `trace_rejected_bid_units_*_declined`: for an arm on the default accept turn (`f40_def`), which declines nothing by policy, every declined bid unit is a bid past the slots, and an arm that declined no bid unit at all lost none past them; for `f40_v15`, whose learned accept head declines by policy too, the declined units in rows with `beyond_k` > 0 are an upper bound. The readings are not recomputed. 12-producer readings are not concerned, and the hand-written stack on the plain auction never plays the accept turn.
