# EXP-0145: is the planner's cap the cause of EXP-0144's stop? (add-budget-first-fund-diagnostic 3.2, design.md D9)

## Question

EXP-0144 restored the budget-first fund (ADR-0066): every producer gets its budget at the start of the cycle and it is
spent whole over its orders. The bar (`k5_rf5`) did not gain from it. It read `none` against today's rule and
`below_patch` against EXP-0143's spill rule (−834 units per episode), with deaths and run-down marginally worse, so
D7 said `stop`.

The bar is a hand-written planner. Under the mechanism its planner was also told to stay inside its budget (design.md
D1.3 and ruling 6):

- it capped its input asks at budget ÷ the configured cost per unit;
- it dropped an upgrade or an inventory expansion that no longer fitted.

The learned stack had no such cap, and it gained like the spill. The director suspected the cap, not the mechanism
(H1); the other suspect was the split of the fund across producers (H2).

This run asks whether the bar recovers the spill's gain, with no side effect worse than today's, once its planner
asks as it does under today's rule. Everything else is EXP-0144's mechanism.

## Setup

- **Pre-registration:** v36 `59ae57ca…`, frozen before any data.
- **Run commit:** `417ecd4076251878b1f40c63b9046dcbc8f47783`.
- **Driver:** `train/m6_fund_budget_first_cap.py`. It imports the v35 driver; nothing v35 pins was edited.
- **What changed in the bar:** for each job, the planner's two budget functions are swapped, and put back after:
  - `eval.baselines.planner_funding_budget` returns the whole fund, as under today's rule;
  - `eval.baselines.fit_investments` returns the plan unchanged.

  The rest of the bar, the mechanisms, the worlds and the recording are EXP-0144's. Every row records how often each
  of the four versions (two replacements, two originals) was called during the job. A row counts as uncapped only
  when both replacements ran and neither original did.
- **Sample:** EXP-0144's world-episodes, replicates and draw keys at TTL 2. The bar only, both mechanisms:
  - 12 producers decide: 48 worlds × 2 episodes × replicates 0 / 1, so 192 episodes per mechanism, horizon 100;
  - 42 producers are reported: 24 worlds × 2 episodes × replicate 0, so 48 per mechanism, horizon 200.

  That is 480 reading jobs, all recorded in the event store. Twins: the first 4 kept worlds per size, replicate 0
  (32 jobs, each played first without recording).
- **References, by hash:**
  - EXP-0144's capped-bar rows under the same mechanism;
  - EXP-0143's bar rows under `cutoff` (today's rule) and `cutoff_spill` (the spill).

  Two capped-bar jobs, one per size under `spend_cutoff`, were replayed first with the cap on and had to equal their
  EXP-0144 rows.
- **Readings** (the bar at 12 producers under `spend_cutoff` decides; paired per world, 3 SE floor):
  1. cap effect = uncapped − capped (`gains` / `level` / `loses`);
  2. uncapped against today's rule (`lever` / `minor` / `none` / `harmful`, with the side-effect guards against
     `cutoff`);
  3. uncapped against the spill (`above_patch` / `matches_patch` / `below_patch`).

  The verdict is `cap_is_cause`, `cap_partial` or `cap_not_cause` (D9).

## Result (plain English)

**The cap was the cause.** With the cap removed, the bar under `spend_cutoff` at 12 producers delivers:

- 4,258 consumer units per episode;
- against 3,400 with the cap (EXP-0144);
- against 3,391 under today's rule;
- against 4,234 under the spill rule.

So:

1. **Removing the cap gains** 858 units per episode (+25%, floor 342).
2. **Against today's rule, the mechanism is now a `lever`:** +867 (+25.6%, floor 341), with no side effect worse:
   - deaths 0 of 192 against 2;
   - run-down share +0.031, inside its floor 0.066;
   - starvation share falls from 0.77 to 0.46.
3. **Against the spill, it `matches_patch`:** +24 units, floor 59.

The verdict is **`cap_is_cause`**. EXP-0144's stop came from the planner rule written into this change (D1.3 +
ruling 6), not from the budget-first mechanism. `spend_receipts` reads the same (+783 cap effect, `lever`,
`matches_patch`, `cap_is_cause`).

**How often the uncapped bar asks past its budget.** These asks are counted at the configured cost:

| | final | intermediate | raw | all producer-cycles | mean excess per over-budget producer-cycle |
|---|---:|---:|---:|---:|---:|
| 12, `spend_cutoff` | 5.1% | 35.3% | 10.8% | 17.1% | 37.8 tokens |
| 12, `spend_receipts` | 4.1% | 15.9% | 3.7% | 7.9% | 31.3 tokens |
| 42, `spend_cutoff` | 8.2% | 45.8% | 9.7% | 21.2% | 56.8 tokens |
| 42, `spend_receipts` | 5.7% | 22.7% | 6.4% | 11.6% | 51.5 tokens |

Those orders carry less than their configured cost and are still accepted, as the learned stack's were in EXP-0144.
With the cap the bar never asked past its budget.

**What the cap had suppressed.** At 12 producers under `spend_cutoff`, the intermediate level's asks per episode, at
cost:

| | uncapped | capped (EXP-0144) | spill (EXP-0144's director addendum) |
|---|---:|---:|---:|
| all intermediate asks | 25,293 | 19,820 | 25,282 |
| of which input asks | 18,881 | 14,555 | 18,917 |

So the uncapped bar orders upstream what the spill rule's bar orders. Final-level asks change little (33,297 against
34,575). Raw producers still leave most of their budget unspent (34,349 tokens per episode against 37,157 capped).

**Where the lost units moved.** Consumer units lost per episode at 12 producers, `spend_cutoff`, by the routing
tracer's reason:

| | TTL (inputs short) | displaced | no fit | outage | delivered |
|---|---:|---:|---:|---:|---:|
| uncapped | 1,632 | 358 | 157 | 16 | 4,258 |
| capped (EXP-0144) | 2,257 | 382 | 163 | 19 | 3,400 |
| today's rule (EXP-0143) | 2,373 | 371 | 149 | 21 | 3,391 |
| spill (EXP-0143) | 1,620 | 360 | 141 | 20 | 4,234 |

Almost the whole gain is consumer orders that no longer run out of time waiting for inputs. TTL losses fall by 625
per episode, to the spill's level. Displaced and no-fit losses move little. The other side effects shift as under the
spill:

- held stock per cycle rises from 280 to 407 (spill 404);
- fill rises from 0.54 to 0.66 (spill 0.66);
- the investment rejection rate stays near 0.001 (today's rule: 0.117).

**42 producers (reported, never deciding).**

- **`spend_cutoff`:** cap effect +9,928 (+34.6%, floor 7,050), `lever` against today's rule, `matches_patch` (−94,
  floor 257) → `cap_is_cause`. Delivered 38,641 per episode, against 28,712 capped, 28,695 under today's rule and
  38,734 under the spill. TTL losses 10,353 against 18,703 capped; no deaths.
- **`spend_receipts`:** cap effect +6,308 (+19.4%), inside its floor of 7,030 with 24 worlds, so `level` →
  `cap_not_cause` for that cell. It still reads `lever` against today's rule (+10,108) and `matches_patch` (+69). It
  delivers 38,803, as the spill does; the capped bar there was already less held back (32,495).

**What it leads to (D9, a proposal; nothing adopted).** H1 holds. The director brings the adoption record to the
user with the rule "a budget prices a producer's orders; a configured cost never caps a quantity". The budget and
price signals of add-producer-market-observations go ahead. Under this rule a producer's orders can carry fewer
tokens than their configured cost, which is what both stacks did here and in EXP-0144.

## Readings (deciding: the bar, `spend_cutoff`, 12 producers)

| size | mechanism | cap effect (mean, floor) | vs today's rule | vs spill (mean, floor) | guards worse | verdict |
|---:|---|---|---|---|---|---|
| **12** | **spend_cutoff** | **gains (+857.8, 341.5)** | **lever (+866.7, 340.5)** | **matches_patch (+23.7, 58.5)** | **none** | **cap_is_cause** |
| 12 | spend_receipts | gains (+783.3, 426.6) | lever (+834.7, 325.2) | matches_patch (−8.2, 47.2) | none | cap_is_cause |
| 42 | spend_cutoff | gains (+9,928, 7,050) | lever (+9,945, 7,065) | matches_patch (−93.5, 256.6) | none | cap_is_cause |
| 42 | spend_receipts | level (+6,308, 7,030) | lever (+10,108, 7,242) | matches_patch (+69.2, 209.7) | none | cap_not_cause |

The guards for the deciding cell against `cutoff`, paired per world with 3 SE floors:

- deaths −0.010 (floor 0.031);
- run-down share +0.031 (floor 0.066);
- starvation share −0.307 (floor 0.179).

EXP-0139's strict rule is reported beside them and never decides. It names run-down (0.901 against 0.870).

## Cautions (design.md D9)

- The uncapped planner asks without regard to its budget, as the learned stack does. Its asks exceed the budget in
  17% of producer-cycles (35% at the intermediate level), and those orders carry less than their configured cost.
- The stacks were built under today's rule, and the worlds were read before (EXP-0139 to EXP-0144). Every reading is
  diagnostic.
- A planner that ignores its budget recovering the spill's gain says nothing of what a learned allocation of the
  budget reaches. Nor does it say that the budget never binds.
- The 42-producer `spend_receipts` cell is `level` on 24 worlds, where the floor is wide. It is reported only.

## Run

- **Machine:** one Hetzner `ccx43` (16 vCPU, AMD EPYC-Milan, x86). It was created on the first try. Plain
  ubuntu-24.04, tailnet only, firewall `worker-no-public`; the one-off cloud-init was deleted right after create.
- **Source:** a `git archive` of the run commit with LFS content (6,303 files, byte-equal before and after install),
  plus `.git` without LFS objects. It sat at `/srv/research/tokenomics` on the worker, so the suite ran with history
  and the repository's own path. Hashes of v36, v35, v33 and the 5 inputs matched; DuckDB 1.5.6.
- **References:** both capped replays (`ws-m6-ttl-v1-12-0016` and `ws-m6-ttl-v1-42-0016`, cap on) equal their EXP-0144
  rows, exit 0, 22 s.
- **Full suite** (16 disjoint file sets, one pass, 3.9 min): **3,637 passed, 4 skipped, 1 deselected, 0 failed**.
  - That is EXP-0144's 3,608 + 26 new tests + the 3 that needed the repository path or git history (they pass now).
  - The 4 skips are the research VM's 4.
- **Run:** `--mode run`, exit 0, `valid`, `invalid: []`, recording on (no cut). It produced 482 rows: 480 reading
  rows, every one `bf_cap` = off, and 2 capped replays, `bf_cap` = on. All 32 twins equal their recorded play, and
  the ten mechanism identities are 0 on every recorded episode.
- **Recompute:** launched on the worker by the watchdog on `run.exit`. **MATCH**, exit 0, 16 s.
- **Watchdog:** two final pulls, both equal to the worker's files (sha256 lists equal: 200 run files, 193 dataset
  files). It then deleted the worker; `hcloud server list` shows only the research VM.
- **Dataset:** `EXP-0145-m6-fund-budget-first-cap`, 378 MB of Parquet, outside git at
  `/srv/research/event-data/EXP-0145-m6-fund-budget-first-cap/`. `eval.events verify` against the committed
  `artifacts/run/manifest.json` gives MATCH.
- **Cost:** worker life **4.43 vCPU-h** (16:25:20Z → 16:41:57Z on 16 vCPU), within the whole-worker cap of 12:

  | step | vCPU-h |
  |---|---:|
  | setup | 0.61 |
  | references | 0.10 |
  | suite (and gaps) | 1.23 |
  | `--mode run` (16:32:37Z → 16:40:40Z, under its 6 stop) | 2.15 |
  | recompute, pulls, delete | 0.34 |

Files:

- `artifacts/run/`: episode_rows.jsonl, reading.json, references.json, manifest.json, run.json, the selection files,
  exit markers, segment stats;
- `artifacts/watchdog.log` and its sha256 lists.

The worker's suite and run logs were not pulled; the suite counts above were read on the worker before it was
deleted.

## Director addendum (2026-11-30)

**Independent check.** Recomputed from this run's `episode_rows.jsonl`, EXP-0144's capped-bar rows and EXP-0143's
`cutoff` / `cutoff_spill` rows (per world the mean paired difference, the mean over worlds, 3 SE). At 12 producers
under `spend_cutoff`: uncapped − capped +857.8 (floor 341.5, 48 of 48 worlds ahead); against today's rule +866.7
(340.5, 48 of 48); against the spill +23.7 (58.5, 21 of 48 ahead: level). Guards against today's rule: deaths 0
against 2 of 192, run-down +0.031 (floor 0.066), starvation −0.307. At 42: +9,928 / +9,945 / −93.5 (floor 256.6).
`spend_receipts` at 12: +783 / +835 / −8. Every row carries `bf_cap` = `off` with no capped call.

**Reading.** `cap_is_cause` stands. The stop of EXP-0144 was the planner rule I specified (design.md D1.3 and ruling 6
of add-budget-first-fund-diagnostic), which measured a producer's means at the configured cost. Under a mechanism
that spends a budget whole, that cost is neither a price nor a limit: the uncapped bar's asks at cost exceed its
budget in 17% of its producer-cycles (35% at the intermediate level), those orders carry fewer tokens than their
cost, and they are delivered. I withdraw the rule. The mechanism equals the spill rule for both stacks and beats
neither it nor itself by moving prices; what it changes is the structure (a budget known before ordering, floating
prices). The adoption proposal is `/srv/research/tokenomics/docs/adr/0068-budget-first-fund-adoption.md`.

## Director addendum 2 (2026-11-30): what the recorded events say about the market view's signals

Task 2.1 of add-producer-market-observations (its design.md D5). Read from this run's dataset
(`/srv/research/event-data/EXP-0145-m6-fund-budget-first-cap/`): the bar, uncapped, under `spend_cutoff`, 12
producers, one episode per world (48 episodes, replicate 0), by queries run one episode at a time on the research
VM (5 s in all). Prices are tokens per capacity unit, as the auction ranks them. Not covered: the learned stack,
42 producers, receipts against the next budget (the budget is an identity of the held cut-off price).

**Prices carry information now.** Under today's rule the upstream prices were constants (about 1 and 2.3).
- 18% of the input bids routed lose on price (13,727 displaced of 75,519; 5% more do not fit). A displaced input
  bid carries 1.40 tokens per capacity unit on average, an accepted one 4.16.
- 89% of the displaced input bids are priced below their supplier's cut-off of that cycle, at a median of 0.65 of
  it. The rest lost at or above the cut-off (the capacity left did not hold them).
- At one upstream supplier in one cycle the dearest accepted input bid pays a median 2.3 times the cut-off (upper
  quartile 4.2, upper decile 8.4). The split by configured cost overpays most accepted orders and underpays the
  displaced ones: this is the room a learned split of the budget has. Its size in delivered units is not measured
  here; the displaced input units are about 500 per episode against 4,258 delivered consumer units.
- The same input product in the same cycle clears at prices a median 2.0 times apart across suppliers (upper
  decile 6.5), so the supplier level adds to the economy level.

**One round's cut-off is a weak forecast.** An upstream supplier's cut-off changes by a median factor of 2 from
one cycle to the next (median |ln ratio| 0.72); it stays within ±25% in 18% of the cases. A displaced input bid
re-priced at the supplier's previous cut-off plus 10% would clear the current one in 52% of the cases. The cut-off
is a minimum, set by whichever small cheap bid still fitted. Consequence for the view: a held last value with its
age is not enough; an average of the cut-off and the highest price that lost on price (the threshold seen from
below) are added (design.md ruling 12).

**Derived demand cannot be guessed from its own past.** For the 376 upstream product series, an average of past
derived demand (α 0.3) predicts the current cycle's value no better than the series mean (squared error over
variance: median 1.09, quartiles 0.85 and 1.25) and misses it by a median 56% of its level. An upstream producer
that sees only past orders cannot know the current need; the signal tells it.

**Delivery.** 89% of the input orders are delivered: 78% of those in the cycle they were placed, 14% one cycle
later, 8% two cycles later; 11% are never delivered. The delay signal is mostly 0, and its information is in the
late fifth and in the lost share, which the outcome groups carry.
