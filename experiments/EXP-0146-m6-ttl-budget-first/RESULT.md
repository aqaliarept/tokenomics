# EXP-0146: the order lifetime under the budget-first fund (add-ttl-under-budget-first 2.1)

## Question

Under the adopted budget-first fund (`spend_cutoff`, ADR-0068), the largest loss of the hand-written stack
(`k5_rf5` + MWWk) is consumer orders that expire: 1,632 consumer units per episode at 12 producers (EXP-0145). The
user saw the order lifetime (TTL) as a lever.

Does a longer lifetime, TTL 3 or 4 instead of 2, deliver more under the same fund rule? The question is asked of the
hand-written stack and of the learned stack (`f40_v15`), neither of them rebuilt. Does the learned stack's edge
survive it?

## Setup

- **Pre-registration and code:** v37 `dabd93b1…`, frozen before any data. Run commit
  `7d284450cc443d4f32f6b12214e8e55d202f5679`. Driver `train/m6_ttl_budget_first.py`, by import.
- **Worlds:** EXP-0139's locked selection, the worlds of EXP-0143 to EXP-0145, every job under `spend_cutoff`.
  - 12 producers decide: 48 worlds × 2 episodes × replicates 0 / 1, horizon 100.
  - 42 producers are reported: 24 × 2 × replicate 0, horizon 200.
  - Each world-episode is played at TTL 2, 3 and 4 with the same draw keys.
- **Jobs:** 1,440, every one recorded in the event store.
- **Unrecorded twins:** on replicate 0 of the first 4 kept worlds per size, at every stack and lifetime. They are the
  same job played without recording, played first. All 96 equal their recorded plays.
- **Ruling 4:** no recording cut. A difference stops the run as `invalid`; none occurred.
- **Readings** (design.md D3, EXP-0143's rules). Per stack and T = 3, 4:
  - the **price of the lifetime** p(T): units at T minus units at TTL 2, paired per world, with a noise floor of 3 SE
    over worlds;
  - the guards against the same stack at TTL 2;
  - a label: `lever` (gains, relative ≥ 0.05, no guard worse), `minor` (gains but a condition fails), `none` (level)
    or `harmful` (loses).

  The reading combines the two stacks' labels at TTL 3.

## Result (plain English)

**A longer order lifetime is not a lever under the new fund rule.**

At 12 producers it does deliver more, beyond the noise floor, for both stacks. The gain is small, though: 2 to 4%
at TTL 3 and 4 to 6% at TTL 4. For the hand-written stack a longer lifetime also comes with two deaths in 192
episodes where TTL 2 had none.

Both stacks read `minor` at TTL 3, so the reading is **`no_lever`**. D5's branch is **`ttl2_stays_diagnose_expired`**:
TTL 2 stays, and the expired units are diagnosed from the events (waiting for inputs or not, at which recipe level)
before any other lever is proposed. 42 producers read the same (reported).

| 12 producers | units at TTL 2 | TTL 3: price (noise floor), relative | label | TTL 4: price (noise floor), relative | label | TTL 4 − TTL 3 |
|---|---:|---|---|---|---|---|
| hand-written stack | 4,258 | +145 (108), +3.4% | `minor`: relative < 0.05; deaths 0 → 2 of 192 | +235 (132), +5.5% | `minor`: deaths 0 → 2 of 192 | +90 (45) `gains` |
| learned stack | 4,555 | +110 (43), +2.4% | `minor`: relative < 0.05 | +175 (64), +3.8% | `minor`: relative < 0.05 | +65 (28) `gains` |

The deaths guard fires through its line on the death share (+0.0104 > 0.01), as in EXP-0144: 2 of 192 episodes. The
paired difference (+0.010) stays inside its noise floor (0.031). The run-down and starvation guards are not worse:
starvation falls (−0.07), and run-down +0.02 is inside its noise floor 0.04.

**Where the expired units went** (12 producers, consumer units per episode). The "expired" counts are failed-bid
units at the lifetime, split by whether the inputs were short when the order was routed.

| | TTL | delivered | expired, waiting for inputs | expired, inputs there | displaced | no fit | input orders: mean delay (cycles) / never delivered | held stock per cycle |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| hand-written | 2 | 4,258 | 865 | 767 | 358 | 157 | 0.29 / 10.9% | 407 |
| hand-written | 3 | 4,403 | 712 | 621 | 403 | 157 | 0.38 / 8.0% | 431 |
| hand-written | 4 | 4,493 | 624 | 558 | 441 | 168 | 0.45 / 6.5% | 448 |
| learned | 2 | 4,555 | 706 | 690 | 322 | 138 | 0.23 / 8.6% | 506 |
| learned | 3 | 4,665 | 602 | 591 | 385 | 158 | 0.31 / 6.4% | 525 |
| learned | 4 | 4,729 | 532 | 534 | 425 | 168 | 0.37 / 5.3% | 537 |

A longer lifetime removes about a fifth of the expired units, in both halves: those waiting for inputs and those
whose inputs were there. But only about half of them become deliveries. More orders now lose their place to dearer
bids (displaced +45 to +100), and some do not fit capacity.

Input orders wait longer on average, by +0.1 to +0.2 cycles. That is because late inputs now still count, and fewer
input orders are never delivered (10.9% → 6.5% for the hand-written stack). Held stock rises by 6 to 10%.

**The learned stack's edge** (learned − hand-written, EXP-0139's rule) holds at every lifetime at 12 producers:

| lifetime | 12 producers | 42 producers (reported) |
|---|---|---|
| TTL 2 | +297 (noise floor 151) `better` | +2,445 (2,181) `better` |
| TTL 3 | +262 (182) `better` | +2,308 (2,280) `better` |
| TTL 4 | +236 (174) `better` | +2,001 (2,135) `parity` |

The edge narrows slowly with the lifetime, because the hand-written stack gains a little more.

**42 producers (reported, never deciding):**

| | TTL 3: price (noise floor), relative | label | TTL 4: price (noise floor), relative | label | TTL 4 − TTL 3 |
|---|---|---|---|---|---|
| hand-written | +1,249 (1,168), +3.2% | `minor` | +1,871 (2,049), +4.8% | `none` | `level` |
| learned | +1,112 (813), +2.7% | `minor` | +1,427 (1,284), +3.5% | `minor` | `level` |

No guard is worse at 42; the reading is `no_lever`.

**TTL 2 against the earlier experiments (D1, reported):** all 480 TTL-2 rows equal their reference rows on every
compared field, 0 differing, 0 missing. The references are EXP-0145's rows for the hand-written stack (the uncapped
planner) and EXP-0144's for the learned stack. So the three lifetimes share one code path that reproduces those
reads.

## Cautions (design.md D6)

- Neither stack was built for a longer lifetime. The learned stack was trained at TTL 2 under another fund rule,
  outside its training range twice over.
- The worlds were read by seven experiments (EXP-0139 to EXP-0145): the reading is diagnostic.
- A longer lifetime changes the task for the hand-written stack and for a candidate alike; it is not an improvement
  of an agent.
- The TTL-2 equality tests of the driver play with `record=False`. Recording neutrality rests on the 96 unrecorded
  twins of this run, all equal.

## Run

- **Machine:** one Hetzner `ccx53` (32 vCPU, x86), created on the first try. Plain ubuntu-24.04, tailnet only, firewall
  `worker-no-public`; the one-off cloud-init was deleted after create.
- **Source:** the `git archive` of the run commit with LFS content (6,372 files, byte-equal before and after install)
  and `.git` without LFS objects, at `/srv/research/tokenomics` on the worker, with `safe.directory`.
  - The synced `.git` carried the research VM's later `HEAD` (`5f427e37`, a director commit after the run commit).
    The worker's `HEAD` was set to the run commit with `git update-ref`; the working tree was untouched.
  - Hashes of v37, the selection and lock, the EXP-0144 / EXP-0145 rows and both checkpoints matched. DuckDB 1.5.6.
- **Full suite** (32 file sets, one pass, 3 min): **3,719 passed, 4 skipped, 1 deselected, 0 failed**. That is
  `d05a4937`'s 3,676 plus:
  - this change's `test_m6_ttl_budget_first` (32);
  - adopt-budget-first-fund's review fixes (`test_prereg_retired` +6, `test_fund_budget_first` +1);
  - the market-observations re-key (`test_domain_market_view` +1, `test_event_market_parity` +1,
    `test_event_replay` +2).

  No test was removed. The skips are unchanged.
- **Run:** `--mode run`, `--workers 0` = 32. The jobs with an unrecorded twin played first (96, all equal), then the
  rest. `run.exit` 0, **`valid`**, `invalid: []`, 1,440 rows; the ten mechanism identities and the lifetime of every
  placed order hold.
- **Recompute:** launched on the worker by the detached watchdog on `run.exit`: **MATCH**, 55 s.
- **Watchdog:** two final pulls, both equal to the worker's files (355 run files, 337 dataset files). It then deleted
  the worker; `hcloud server list` shows only the research VM.
- **Dataset:** `EXP-0146-m6-ttl-budget-first`, 1.3 GB of Parquet, outside git at
  `/srv/research/event-data/EXP-0146-m6-ttl-budget-first/`. `eval.events verify` against the committed
  `artifacts/run/manifest.json` gives MATCH.
- **Cost:** worker life **19.87 vCPU-h** of the 20 tranche (32 vCPU, 20:13:08Z → 20:50:23Z).

  | step | vCPU-h |
  |---|---:|
  | setup | 1.11 |
  | full suite and gaps | 1.83 |
  | the run (20:18:39Z → 20:48:02Z) | 15.67 |
  | recompute, pulls, delete | 1.25 |

  The run ended 37 s before its 16 stop. sizing.md's estimate of 11 was low by about 40%: recording every job and
  the 42-producer learned jobs cost more than EXP-0144's seconds implied.

Files:

- `artifacts/run/`: episode_rows.jsonl, reading.json, manifest.json, run.json, the selection files, exit markers,
  segment stats;
- `artifacts/watchdog.log` and its sha256 lists, `artifacts/recompute_worker.log`.

The driver's `RESULT.md` skeleton was replaced by this file.

## Director's addendum (2026-11-30): own check from the rows

Recomputed from `artifacts/run/episode_rows.jsonl` (1,440 rows) without the driver: units per stack and lifetime,
the per-world paired differences with their 3 SE noise floors, deaths, the guards' shares and the edge. Every number
equals the tables above.

- **The deaths are one world-episode.** Both deaths at TTL 3 and both at TTL 4 are the shocked world
  `ws-m6-ttl-v1-12-0009`, episode `1825061909`, replicates 0 and 1 (the hand-written stack). At TTL 2 that
  world-episode survives. The deaths guard therefore fires on one world of 48.
- **The reading does not rest on that guard.** At TTL 3, which decides, both stacks are below the 0.05 line
  (+3.4% and +2.4%) with or without it. Only the hand-written stack's `minor` at TTL 4 (+5.5%) is the guard's doing.
- **The gain is real and spread wide:** 47 of 48 worlds gain for the hand-written stack and 48 of 48 for the learned
  stack, at both lifetimes.
- **What this read does not test:** the user's direction of the same day, a lifetime chosen by the producing agent
  per order (`/srv/research/tokenomics/docs/world-assumptions.md`, "Direction set by the user", point 4). One longer
  lifetime for every order is another lever than an urgent order placed with a short one.
- **Next (D5's branch, the director):** the expired consumer units diagnosed from this run's events, before any
  other lever is proposed.

## Director's addendum 2 (2026-11-30): where the expired units come from (D5's branch)

**Question.** A consumer order expires when a final producer accepted its bid and did not make it within the
lifetime. Why, at which recipe level does the supply break, and why does a longer lifetime help so little?

**What was measured.** From this run's event record only, with `director/expired.py` and `director/expired2.py`
(research VM, one episode at a time, about 10 s per cell): replicate 0 of every world-episode at 12 producers,
96 episodes per stack and lifetime. Numbers are per episode, the hand-written stack at TTL 2 unless said otherwise.
An input order's fate is its completion, else the reason of its last failing bid. The inputs of an expired bid are
attributed in proportion to the buyer's input orders for that product placed while the bid waited: an approximation.

**What the numbers say.**

1. **Final producers accept more than the chain supplies.** The consumer bids they accept need 5,931 input units.
   They order 5,900 (as much as they accepted). 4,569 are ever delivered (77%). The expired bids' need is 1,637.
2. **The break is at the intermediate level, not at the raw level.**

   | input orders (units) | same cycle | 1 cycle later | 2 cycles later | accepted, then expired at the supplier | lost on price | did not fit |
   |---|---:|---:|---:|---:|---:|---:|
   | intermediate producers buying raw products | 87% | 7% | 2% | 0% | 3% | 0% |
   | final producers buying intermediate products | 46% | 20% | 12% | 12% | 7% | 3% |

   A delivered input is usable from the next cycle, and a product is made to order (no finished stock). So an input
   that is not delivered in the cycle it is ordered arrives after a TTL-2 consumer order has expired.
3. **The tracer's two halves are one mechanism.** For 47% of the expired units the final producer's stock at routing
   covered that bid alone, for 44% a part, for 9% nothing. Stock is shared by the bids of a cycle, and the accepted
   need exceeds it. "Inputs there" does not mean the inputs were this bid's.
4. **Waiting orders are the cheap ones.** An expired bid averages 8.8 units at 6.8 tokens per capacity unit; a
   completed one 5.9 units at 12.4. Of the accepted units, the share that expires rises with the bid's size: 7%
   (1 to 2 units), 14% (3 to 5), 23% (6 to 8), 33% (9 to 11), 44% (12 and more). Every consumer puts its whole equal
   balance on one order, so a larger order has a lower price per unit; capacity and inputs go to the dearer bids
   first, also to those that arrive later.
   Price and size both count (`director/expired4.py`). Within one size group the cheaper half of the accepted bids
   expires about twice as often as the dearer half (6 to 8 units: 30% against 16%; 12 and more: 58% against 29%). At
   a like price a larger bid still expires more often (about 13 to 15 tokens per capacity unit: 9% at 1 to 2 units,
   23% at 9 to 11). A producer sorts its bids and its waiting reservations by price (`domain/producing_agent.py`),
   never by age. An accepted order's tokens are burnt at acceptance, so an order that expires returns nothing: only
   4% of consumer orders carry a refund, those of orders never accepted.
5. **Why a longer lifetime helps little.** At TTL 4 the expired units are 1,195. For 30% of them the input orders
   were delivered at least two cycles before the bid failed, for another 15% in the last cycle, and for 35% the
   producer held enough of the input the cycle before the failure: the inputs went to dearer bids. The supply still
   falls short of the accepted need (4,836 delivered against 5,739). The bids rejected at the auction and bid again
   double (lost on price 1,557 → 3,125 units, no fit 594 → 1,252).
6. **Where the intermediate level loses time.** Of the final producers' input bids that an intermediate supplier
   accepted and let expire (738 units), the supplier's raw orders of that window were: delivered in the last cycle
   34%, delivered earlier and used elsewhere 30%, delivered late 12%, not ordered 17%, lost on price 6%.
7. **The learned stack** shows the same picture, milder: 58% of the final producers' input orders arrive in the
   same cycle, 7% expire at the supplier, 1,391 units expire.
8. **The stock that is held is not the stock that is needed** (`director/expired3.py`, end-of-cycle states). The
   inventory limit is not the cause: stock plus inbound orders reach it in 3% of producer-cycles, and producers hold
   0.55 to 0.64 of it on average. But about 60% of what an intermediate or final producer holds is of products the
   next cycle's bids do not need, and the matching part covers about 80% of that need (hand-written stack; learned
   stack 84 to 86%). Which product will be asked of which producer in the next cycle is not visible to the buyer.

**What changes.** Expiry is not a matter of the consumer order's lifetime. It is a shortfall and delay of
intermediate products at the final producers, met by an auction that accepts on capacity alone and serves by price.
Three things the diagnosis points at, none of them proposed here:
- the calendar of a made-to-order chain (an input usable the cycle after delivery, no finished stock): the user's
  direction of the same day covers it (finished-goods stock; a lifetime chosen per order);
- acceptance and routing that ignore whether the inputs can arrive in time;
- the consumer's price per unit, which falls with the order's size (a domain rule, the user's call).

**Not diagnosed:** how much of the mismatch of point 8 a buyer could remove with the demand visible upstream (the
market view's derived demand, ADR-0067; EXP-0141 found the same class leading under the earlier fund rule); 42
producers; replicate 1. DIAGNOSTICS 45.


## Marked by rebuild rulings 44 / 45 (2026-12-07): possibly affected at 42 producers

**The 64 accept slots declined at most 0.13% of `f40_v15`'s consumer units at 42 here; the reading stands.** At 42 (reported, never deciding): learned price `minor` / `minor`, `no_lever`; the edge TTL 2 `better`, TTL 3 `better`, TTL 4 `parity`. `f40_v15`: `beyond_k` > 0 on 6 / 144 rows; in those rows 8,013 consumer-bid units and 92,904 input-bid units were declined for any reason, at most 0.13% of its consumer units at 42. The TTL-4 `parity` (+2,001 against a floor of 2,135) may understate the learned arm. The accept turn of a producing agent (ADR-0062) had 64 bid slots when this record was played; the slot counts became a setting (`accept_slots`) only with rebuild ruling 41. Bids past the 64th are declined; carried reservations, pending claims and fund requests past their slots are only kept in default order. `beyond_k` (the env's `turn_beyond_k`) counts all of them together. The rows tell declined bids apart through the routing tracer's `trace_rejected_bid_units_*_declined`: for an arm on the default accept turn (`f40_def`), which declines nothing by policy, every declined bid unit is a bid past the slots, and an arm that declined no bid unit at all lost none past them; for `f40_v15`, whose learned accept head declines by policy too, the declined units in rows with `beyond_k` > 0 are an upper bound. The readings are not recomputed. 12-producer readings are not concerned, and the hand-written stack on the plain auction never plays the accept turn. **Conservative where the learned stack is ahead:** the slots could only have held back the learned stack (under turns), never the hand-written stack (plain auction), so a reading with the learned stack ahead stands as a lower bound.
