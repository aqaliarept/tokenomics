# EXP-0142: what loses the consumer units when the TTL grows (add-supply-cause-by-ttl)

## Question

Every consumer product on EXP-0139's worlds is made in three steps: raw → intermediate → final. At TTL 2 (an
order's lifetime in cycles) that chain cannot finish inside an order's life when it starts from empty stock; at
TTL 3 it can, just. In EXP-0139, giving the same stacks TTL 3 or 4 raised deliveries by only about 2% (learned stack)
to 5% (bar). So what loses each stack's consumer units at TTL 3, when the calendar does allow the chain? Which causes
shrink and which grow as the TTL goes from 2 to 3 to 4, with TTL 10 as a limit case? (design.md D4; pre-registration
v32 `ce8e9bbf…`.)

## Setup

- EXP-0139's locked selection is replayed, not redrawn: 48 worlds at 12 producers, 2 episodes × replicates 0 / 1,
  horizon 100, at TTL 2, 3, 4 and 10. That gives 192 episodes per stack and TTL, 2,304 rows.
  - 42 producers are reported only: 24 worlds, replicate 0, TTL 2 and 3, `k5_rf5` and `f40_def`, horizon 200,
    48 episodes per cell, 192 rows. The total is 2,496 rows.
- The three stacks:
  - `k5_rf5` is the bar: the hand-written producer with the MWWk router and the plain auction.
  - `f40_def` is the learned producer and orderer with the default producer turns. It is the learned arm that must be
    read.
  - `f40_v15` is the deployed stack with its learned fund / accept turn heads. It is read only if the observer is
    consistent on it.
- A read-only supply observer puts every lost consumer unit into one of nine classes:
  - **a_capacity:** the assembler lacked capacity for the bundle.
  - **b1_not_ordered:** an input was missing and no order for it had been placed.
  - **b2_not_delivered:** an input was missing although an order for it was live; the order's own fate is the
    sub-cause:
    - **late:** delivered in the order's last cycle (after assembly) or later;
    - **short:** delivered in time but too few;
    - **lost_<reason>:** the input order itself was rejected: displaced (outbid at the supplier), ttl (the
      supplier's reservation waited for its own inputs until the TTL), no_fit (the supplier lacked capacity), and so
      on;
    - **unfunded:** the fund never backed it;
    - **open:** still running at the episode's end.
  - **b3_upstream_unable:** no other producer could make the input.
  - **b4_contention:** the inputs were there at the cycle's start, but another waiting assembly took them.
  - **c_outbid:** higher-priced bids took the capacity.
  - **d_outage:** a shock outage.
  - **e_declined:** declined by a learned accept turn.
  - **never_bid.**
- Beside the classes, two reported-only recorders:
  - **chain timing:** how many cycles each step took, against the calendar's minimum;
  - **fund accounting:** what the investment fund gave each producer against what it asked for and needed.

## Result (plain English)

The stacks were built at TTL 2. Neither was rebuilt or re-tuned for TTL 3, 4 or 10. A cause at a longer TTL may
therefore be a habit of a TTL-2 stack rather than a property of the world. No fix was tested. Every lever named below
is a candidate (design.md D5), never a measured improvement.

### The cause at TTL 3 (the deciding reading)

**All three stacks read `leading b2_not_delivered`.** In plain terms: the assembler held the consumer order and had
ordered the missing intermediate input, but that input did not arrive in time.

| stack | share of lost units | share of bootstrap draws where b2 is largest | lead over the runner-up |
|---|---:|---:|---:|
| `k5_rf5` | 0.584 | 1.000 | 0.409 (b4_contention 0.174) |
| `f40_def` | 0.560 | 1.000 | 0.377 (b4_contention 0.183) |
| `f40_v15` | 0.551 | 1.000 | 0.361 (b4_contention 0.190) |

Both conditions of `leading` (largest in ≥ 90% of draws, lead ≥ 0.10) hold with wide margins. The other classes at
TTL 3, as shares of lost units (bar / f40_def / f40_v15):
- **b4 contention:** 0.174 / 0.183 / 0.190. The inputs were in stock, but another waiting assembly used them first.
- **c outbid:** 0.165 / 0.176 / 0.175.
- **a capacity:** 0.067 / 0.071 / 0.073.
- **The rest** together stay below 0.012: b1 never ordered (≤ 0.002), b3 nothing upstream could make it (≤ 0.002),
  d outage (≤ 0.009), e declined by the learned accept turn (0.001 for `f40_v15`, 0 elsewhere), never bid (0).

**The b2 sub-cause is `late` for all three, `leading` in 100% of the draws.** `late` means the intermediate was
delivered, but in the order's last cycle (after assembly) or later.

| stack | late (share of b2) | lead | runner-up |
|---|---:|---:|---|
| `k5_rf5` | 0.448 | 0.217 | lost_ttl 0.230 |
| `f40_def` | 0.489 | 0.271 | lost_displaced 0.218 |
| `f40_v15` | 0.505 | 0.272 | lost_displaced 0.233 |

The other b2 sub-causes are rejected input orders:
- displaced (outbid at the intermediate maker): 0.196 / 0.218 / 0.233;
- ttl (the intermediate maker's reservation waited for raw input until it expired): 0.230 / 0.177 / 0.140;
- no_fit: 0.082–0.085.

Together the rejected input orders are about as large as `late`: 0.53 / 0.49 / 0.48 of b2 in the chain timing table.
Unfunded intermediate orders are 0.003–0.004 of b2.

### TTL 2, 3 and 4 class by class

The pattern is the same at every TTL from 2 to 4 for all three stacks: b2 leads, then b4 and c, then a. As the TTL
grows, b2's share falls and c's and a's shares rise:
- **b2:** `k5_rf5` 0.637 → 0.584 → 0.556; `f40_def` 0.617 → 0.560 → 0.522; `f40_v15` 0.608 → 0.551 → 0.521.
- **c outbid:** 0.127 → 0.165 → 0.191; 0.137 → 0.176 → 0.209; 0.140 → 0.175 → 0.207.
- **a capacity:** 0.053 → 0.067 → 0.074; 0.057 → 0.071 → 0.079; 0.060 → 0.073 → 0.080.
- **b4** stays at 0.17–0.19.

### What changes with the TTL (paired per world, floor 3 SE; lost units per episode)

- **b2 falls at both steps for every stack:**

  | stack | TTL 2 → 3 | TTL 3 → 4 |
  |---|---:|---:|
  | `k5_rf5` | −224.5 | −140.7 |
  | `f40_def` | −200.2 | −121.0 |
  | `f40_v15` | −198.1 | −88.8 |

- **Tiny falls, also beyond the floor:** b1 for the bar at 2 → 3 (−3.3), and b3 for the learned stacks at 2 → 3
  (−3.0, −2.1).
- **Every other class is `level`.** c outbid (+52.9 to +91.7 per step) and a capacity (+11.1 to +34.7) rise, but stay
  under their floors.
- **Part of what b2 gives up therefore reappears as outbid and capacity losses.** Total lost units fall from 2 → 3 for
  all three stacks (−114.9, −96.2, −99.7). From 3 → 4 they fall only for `f40_def` (−52.6); the bar (−112.2) and
  `f40_v15` (−31.3) stay level.

### TTL 10, the limit case (reported only)

- **Deliveries do not rise.** Against TTL 2, deliveries per episode change by:
  - `k5_rf5` +111.8 (floor 255.5);
  - `f40_def` +2.3 (floor 254.8);
  - `f40_v15` −3.1 (floor 238.2).

  All three are `level`, and each stack delivers less than at TTL 4 (3,503 vs 3,559; 3,843 vs 3,937; 3,891 vs
  3,972).
- **Causes shift.** b2 still falls from 4 → 10 for all three (−346.1, −308.1, −314.1). b4 falls for the bar and
  `f40_def` (−141.9, −137.6). c outbid rises by +213 to +246 (`rises` for `f40_def`, just under the floor for the other two),
  and a capacity by +102.5 to +116.4 (level).
- **At TTL 10 the shares are:**

  | stack | b2 | c outbid | a capacity | reading |
  |---|---:|---:|---:|---|
  | `k5_rf5` | 0.449 | 0.297 | 0.123 | b2 leads |
  | `f40_def` | 0.412 | 0.322 | 0.130 | `no_single_cause`: b2 largest in 84% of draws, lead 0.090 |
  | `f40_v15` | 0.407 | 0.310 | 0.128 | `no_single_cause`: b2 largest in 87% of draws, lead 0.098 |

- **Deaths:**
  - `k5_rf5`: 0.010 of episodes (as at TTL 2);
  - `f40_def` and `f40_v15`: 0.005, one episode in 192 each, against none at TTL 2 to 4.
- **Run-down** (share of episodes failing the run-down check):
  - `k5_rf5` 0.870 at TTL 2 → 0.932;
  - `f40_def` 0.458 → 0.458;
  - `f40_v15` 0.375 → 0.448.
- **Starvation** falls slightly for all three, to 0.63–0.67.
- **Held stock rises:**
  - `k5_rf5` 274.9 → 312.7 units per cycle (+14%);
  - `f40_def` 357.8 → 364.4;
  - `f40_v15` 348.2 → 354.3.
- **The investment rejection rate rises** from 0.117–0.128 to 0.167–0.217.
- **The accept turn's slots overflow:** under the learned turns, 11,415 (`f40_def`, 36 of 192 rows) and 10,394
  (`f40_v15`, 32 rows) bids and claims fell beyond the accept turn's slots at TTL 10. At TTL 4 the counts were 67
  and 78.

Under D5's TTL-10 cross-check this is "deliveries still flat when time is plentiful": time is not what limits these
stacks. The causes left at TTL 10 are an input not delivered in time (b2, 0.41–0.45) and being outbid (c, 0.30–0.32).
Being outbid grows with the lifetime, as longer-lived orders and reservations compete for the same capacity.

### Chain timing against the calendar minimum (reported only)

The calendar allows 0 cycles for each step (held, funded, accepted, delivered); an input can be used one cycle after
delivery. At TTL 3 (bar / f40_def / f40_v15):
- **The assembler step is fast.** An assembler holds the consumer order in its placement cycle in 0.864 / 0.881 /
  0.882 of orders; 0.056 / 0.052 / 0.051 are never held.
- **Funding lag is always 0 or never: a producer order is funded in its first cycle or it expires.** That rules out
  funding delay as a slow step of the chain and leaves only "never funded".
  - The assembler's orders for intermediates are almost always funded: never funded 0.014 / 0.029 / 0.029.
  - The intermediate makers' orders for raw inputs are never funded in 0.339 / 0.329 / 0.313 of cases. When funded
    they are almost always accepted: funded but never accepted 0.013–0.015. They are delivered in their placement
    cycle in 0.59–0.60 of cases.
- **The slow step is the intermediate supplier.** Of the assembler's intermediate orders:
  - first accepted in the placement cycle 0.586 / 0.584 / 0.583, later 0.237 / 0.233 / 0.232, never 0.170 / 0.178 /
    0.179;
  - delivered in the placement cycle 0.301 / 0.365 / 0.363, later 0.343 / 0.322 / 0.335, rejected 0.341 / 0.302 /
    0.291.
  - The mean delivery lag of the delivered ones is 0.98 / 0.84 / 0.86 cycles, against a minimum of 0.
  - The lag grows with the TTL: 0.57–0.67 at TTL 2, 1.07–1.27 at TTL 4, 2.15–2.47 at TTL 10. Part of that is
    orders that would have expired at a shorter TTL now completing late.
- **For the b2 units**, the missing input is always an intermediate:
  - an order for it from the same assembler was already live when the assembler took the consumer order for 0.983 /
    0.993 / 0.993 of the units. It may have been placed for an earlier order, since stock is fungible.
  - that earliest live order was rejected for 0.699 / 0.653 / 0.643 of the units.
  - the input order the observer links (the latest live one) was a re-order placed in the consumer order's last
    cycle for 0.668 / 0.714 / 0.708 of the units, too late to help.
  - by that link, the input arrived after the order died for 0.33–0.34 of the units, arrived in its last cycle
    (after assembly) for 0.12–0.16, and was rejected for 0.48–0.53.

So the chain does start in time at the assembler. It stalls one level up: the intermediate maker accepts late or
never, delivers late, or loses the order. The tables show three things there at once:
- its own input orders for raw go unfunded about a third of the time;
- its reservations expire waiting for inputs (lost_ttl);
- it is outbid (lost_displaced).

The table times the assembler's intermediate order. It does not time the intermediate maker's raw order against that
maker's own reservation, so it cannot say whether the "raw ordered one cycle after reserving" lag of D5's first
sub-branch is present.

### Fund accounting (reported only)

At TTL 3 and 12 producers (bar / f40_def / f40_v15), the producers' orders draw only 0.245 / 0.264 / 0.265 of each
cycle's investment fund. The rest of the stage-1 budgets go unspent; the fund has no carry-over.

At the same time, 0.233 / 0.237 / 0.237 of the tokens asked for are not granted. Every unmet token could have been
covered by budget left unspent at another producer in the same cycle (overlap 1.000 in every 12-producer cell;
0.93–0.98 at 42).

The split follows the cut-off price, and it favours the final producers:
- **Final producers:** their cut-off price is set by consumer bids (mean ≈ 15 tokens per capacity unit). They get
  0.663 / 0.668 / 0.667 of the fund against 0.523 / 0.526 / 0.526 of the asks, spend only 0.189 / 0.206 / 0.206 of
  their budget, and see 0.027–0.032 of their asks unmet.
- **Intermediate producers:** their cut-off price is set by input bids (mean ≈ 1). They get 0.289 / 0.286 / 0.286 of
  the fund against 0.423 / 0.428 / 0.428 of the asks. They spend 0.767 / 0.788 / 0.791 of their budget and still see
  0.476 / 0.491 / 0.489 of their asks unmet; only 0.675 / 0.657 / 0.672 of their orders are funded.

This matches the chain timing's third of raw orders never funded.

Of the cost of the inputs that waiting reservations still lacked (the blocked shortfall):
- 0.190 / 0.171 / 0.150 exceeded the producer's own stage-1 budget (intermediate producers: 0.257 / 0.226 / 0.194);
- this part grows with the TTL: 0.103–0.135 at TTL 2, 0.335–0.392 at TTL 10;
- 0.318 / 0.331 / 0.346 was within budget but not ordered, 0.089 / 0.093 / 0.074 was ordered and not funded, and
  0.403 / 0.404 / 0.431 was ordered and funded.

The 42-producer cells look the same, with a larger unmet share: 0.28–0.32 of the asks, and 0.54–0.58 at the
intermediate producers.

These tables describe today's stacks under today's fund rule: stage 1 split by cut-off price, no carry-over,
ADR-0025. They test no alternative rule. A share of the blocked shortfall over budget while budget sat unspent
elsewhere makes the fund's split a candidate cause (design.md D5), never a measured improvement.

### `f40_v15` was read

The observer's consistency checks held on every deciding cell under the learned turn heads, so `f40_v15` has status
`read`. Its timing and fund tables are kept, and no cell was dropped. It reads like `f40_def`.

On the paired comparison, `f40_def` delivers fewer units than `f40_v15`:
- −53.5 per episode at TTL 2 and −55.6 at TTL 3 (`falls`, beyond the floor);
- −34.9 at TTL 4 and −48.1 at TTL 10 (`level`).

### Units and fill

| stack | TTL 2 | TTL 3 | TTL 4 | TTL 10 |
|---|---|---|---|---|
| `k5_rf5` | 3,391.2 / 0.531 | 3,521.1 / 0.548 | 3,559.4 / 0.558 | 3,503.0 / 0.549 |
| `f40_def` | 3,840.4 / 0.594 | 3,912.2 / 0.605 | 3,937.4 / 0.609 | 3,842.7 / 0.596 |
| `f40_v15` | 3,893.9 / 0.602 | 3,967.8 / 0.613 | 3,972.4 / 0.614 | 3,890.8 / 0.604 |

Each cell is delivered consumer units per episode / fill rate, at 12 producers. Against TTL 2, deliveries rise at
TTL 3 and 4 beyond the floor for all three stacks: +129.9 / +168.2 (bar), +71.8 / +97.1 (`f40_def`), +73.9 / +78.5
(`f40_v15`). At TTL 10 they are level. The `k5_rf5` and `f40_v15` rows at TTL 2, 3 and 4 equal EXP-0139's exactly.

### What it leads to (design.md D5; a candidate, not a tested fix)

The reading lands in D5's branch **"(b2) leading, late or lost upstream at its TTL: the chain starts and runs slower
than the calendar"**.

The timing table names the slow step: the intermediate supplier's acceptance and delivery of the assembler's
order. It is not the assembler, and it is not a funding delay, which cannot happen.

Within that branch, the closest sub-branch is **acceptance upstream**: capacity held by reservations and the accept
turn are the candidate lever. The signs are intermediate orders displaced or never accepted, and a third of all
intermediate orders rejected at TTL 3.

Two caveats keep this from being one lever:
- **The fund cross-check fires.** Budget sat unspent elsewhere covering every unmet token. Intermediate producers had
  about half their asks unmet, and their raw orders went unfunded a third of the time. The over-budget part of the
  blocked shortfall is 0.15–0.19 at TTL 3 and grows with the TTL. By D5, that makes the fund's split a candidate
  cause whatever class leads. The next step D5 names is a read of fund-rule variants as diagnostic arms. Making the
  rule adaptive, or giving it to a third kind of agent, is the user's world-design call with an ADR.
- **The "raw ordered one cycle after reserving" sub-branch is not measured** by these tables (see Chain timing
  above). This read gives no evidence for or against the observation change of passing demand up the recipe.

The TTL-10 cross-check says that time is not the limit for these stacks. The causes left, late inputs and being
outbid, point to the supplier and acceptance side rather than to the calendar.

The stacks were built at TTL 2. A stack rebuilt for TTL 3 might show a different cause.

## Conclusions

1. On EXP-0139's worlds at 12 producers, at TTL 3, all three stacks lose most consumer units to an intermediate input
   that was ordered but not delivered in time (b2: 0.584 bar, 0.560 `f40_def`, 0.551 `f40_v15`). The reading is
   `leading` in 100% of the draws with a lead of 0.36–0.41. The b2 sub-cause is `late` (0.45–0.51 of b2).
2. A longer TTL shrinks b2 at both steps for every stack. Outbid and capacity losses grow, but within the noise, so
   total lost units fall only from 2 → 3 (and from 3 → 4 for `f40_def`). At TTL 10 deliveries are level with TTL 2,
   and below TTL 4.
3. The chain starts in time at the assembler. The slow step is the intermediate supplier. Funding lag is always 0 or
   never, so funding is not a delay. But about a third of the intermediate makers' raw orders are never funded,
   while three quarters of the fund goes unspent.
4. D5 branch: (b2) late, with acceptance upstream and the fund's split as candidate causes side by side. Neither is
   tested, and the observation-change sub-branch is unmeasured. The director brings the result to the user before
   any change of rule, observation or learning.

## Tables

All numbers are from `artifacts/run/reading.json` (12 producers unless marked). Change cells read `reading mean (floor)` in lost units per episode, paired per world, floor = 3 SE over 48 worlds.

### Deciding reading: the cause at TTL 3 (D4.1)

| arm | reading | class | pooled share | draws largest | lead over runner-up | runner-up | b2 sub-cause (share of b2, draws, lead) | b2 runner-up |
|---|---|---|---:|---:|---:|---|---|---|
| k5_rf5 | leading | b2_not_delivered | 0.584 | 1.000 | 0.409 | b4_contention (0.174) | leading late (0.448, 1.000, 0.217) | lost_ttl (0.230) |
| f40_def | leading | b2_not_delivered | 0.560 | 1.000 | 0.377 | b4_contention (0.183) | leading late (0.489, 1.000, 0.271) | lost_displaced (0.218) |
| f40_v15 | leading | b2_not_delivered | 0.551 | 1.000 | 0.361 | b4_contention (0.190) | leading late (0.505, 1.000, 0.272) | lost_displaced (0.233) |

### Deciding reading: change per class (D4.2; 4 → 10 reported only)

| arm | step | a_capacity | b1_not_ordered | b2_not_delivered | b3_upstream_unable | b4_contention | c_outbid | d_outage | e_declined | never_bid | lost |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k5_rf5 | 2 → 3 | level +34.7 (43.1) | falls -3.3 (2.5) | falls -224.5 (115.4) | level -1.9 (3.4) | level -7.9 (49.1) | level +91.7 (102.3) | level -3.7 (6.6) | level +0.0 (0.0) | level +0.0 (0.0) | falls -114.9 (102.9) |
| k5_rf5 | 3 → 4 | level +11.1 (28.1) | level -1.3 (1.4) | falls -140.7 (115.5) | level -3.4 (4.0) | level -30.9 (35.8) | level +52.9 (70.0) | level +0.0 (3.4) | level +0.0 (0.0) | level +0.0 (0.0) | level -112.2 (137.7) |
| k5_rf5 | 4 → 10 (reported) | level +116.4 (127.1) | level -1.4 (1.7) | falls -346.1 (175.4) | level -0.5 (1.2) | falls -141.9 (123.0) | level +245.8 (247.2) | level -3.6 (6.5) | level +0.0 (0.0) | level +0.0 (0.0) | level -131.3 (187.2) |
| f40_def | 2 → 3 | level +28.5 (43.5) | level +0.5 (1.3) | falls -200.2 (113.3) | falls -3.0 (2.6) | level -2.7 (33.7) | level +82.7 (87.5) | level -2.0 (4.6) | level +0.0 (0.0) | level +0.0 (0.0) | falls -96.2 (44.0) |
| f40_def | 3 → 4 | level +15.8 (26.9) | level -0.7 (1.4) | falls -121.0 (78.9) | level +0.0 (4.2) | level -13.8 (37.1) | level +71.0 (76.4) | level -3.8 (7.0) | level +0.0 (0.0) | level +0.0 (0.0) | falls -52.6 (29.3) |
| f40_def | 4 → 10 (reported) | level +110.7 (135.2) | level -0.1 (0.4) | falls -308.1 (183.1) | level -2.7 (4.1) | falls -137.6 (123.8) | rises +241.5 (239.8) | level -1.7 (5.5) | level +0.0 (0.0) | level +0.0 (0.0) | level -98.0 (170.4) |
| f40_v15 | 2 → 3 | level +27.0 (33.1) | level +0.6 (1.1) | falls -198.1 (105.5) | falls -2.1 (2.1) | level +1.9 (31.7) | level +71.1 (79.3) | level -0.8 (4.9) | level +0.8 (3.1) | level +0.0 (0.0) | falls -99.7 (38.7) |
| f40_v15 | 3 → 4 | level +13.5 (18.5) | level -0.7 (1.0) | falls -88.8 (66.3) | level -1.1 (1.7) | level -25.0 (43.4) | level +71.6 (82.0) | level -0.2 (3.3) | level -0.6 (2.7) | level +0.0 (0.0) | level -31.3 (45.9) |
| f40_v15 | 4 → 10 (reported) | level +102.5 (128.1) | level -0.1 (0.3) | falls -314.1 (190.0) | level -1.2 (2.7) | level -100.1 (121.9) | level +213.0 (215.7) | level -5.8 (9.0) | level +3.3 (4.6) | level +0.0 (0.0) | level -102.5 (145.9) |

### Cause shares (12 producers; TTL 3 deciding, the rest reported)

| arm | TTL | a_capacity | b1_not_ordered | b2_not_delivered | b3_upstream_unable | b4_contention | c_outbid | d_outage | e_declined | never_bid | lost | worlds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| k5_rf5 | 2 | 0.053 | 0.003 | 0.637 | 0.002 | 0.170 | 0.127 | 0.008 | 0.000 | 0.000 | 561021 | 48 |
| k5_rf5 | 3 | 0.067 | 0.002 | 0.584 | 0.002 | 0.174 | 0.165 | 0.007 | 0.000 | 0.000 | 538954 | 48 |
| k5_rf5 | 4 | 0.074 | 0.001 | 0.556 | 0.000 | 0.170 | 0.191 | 0.008 | 0.000 | 0.000 | 517403 | 48 |
| k5_rf5 | 10 | 0.123 | 0.001 | 0.449 | 0.000 | 0.123 | 0.297 | 0.007 | 0.000 | 0.000 | 492188 | 48 |
| f40_def | 2 | 0.057 | 0.000 | 0.617 | 0.002 | 0.177 | 0.137 | 0.009 | 0.000 | 0.000 | 493980 | 48 |
| f40_def | 3 | 0.071 | 0.000 | 0.560 | 0.001 | 0.183 | 0.176 | 0.008 | 0.000 | 0.000 | 475502 | 48 |
| f40_def | 4 | 0.079 | 0.000 | 0.522 | 0.001 | 0.181 | 0.209 | 0.007 | 0.000 | 0.000 | 465402 | 48 |
| f40_def | 10 | 0.130 | 0.000 | 0.412 | 0.000 | 0.130 | 0.322 | 0.007 | 0.000 | 0.000 | 446577 | 48 |
| f40_v15 | 2 | 0.060 | 0.000 | 0.608 | 0.002 | 0.182 | 0.140 | 0.009 | 0.001 | 0.000 | 483499 | 48 |
| f40_v15 | 3 | 0.073 | 0.000 | 0.551 | 0.001 | 0.190 | 0.175 | 0.009 | 0.001 | 0.000 | 464359 | 48 |
| f40_v15 | 4 | 0.080 | 0.000 | 0.521 | 0.001 | 0.182 | 0.207 | 0.009 | 0.001 | 0.000 | 458351 | 48 |
| f40_v15 | 10 | 0.128 | 0.000 | 0.407 | 0.000 | 0.146 | 0.310 | 0.007 | 0.002 | 0.000 | 438673 | 48 |

### Delivered units and fill (reported)

| arm | TTL | delivered / episode | fill | vs TTL 2 (mean, floor, reading) | EXP-0139 delivered / episode (rows) | cause |
|---|---:|---:|---:|---|---|---|
| k5_rf5 | 2 | 3391.2 | 0.531 | – | 3391.2 (192) | leading b2_not_delivered |
| k5_rf5 | 3 | 3521.1 | 0.548 | +129.9, 58.5, rises | 3521.1 (192) | leading b2_not_delivered |
| k5_rf5 | 4 | 3559.4 | 0.558 | +168.2, 82.7, rises | 3559.4 (192) | leading b2_not_delivered |
| k5_rf5 | 10 | 3503.0 | 0.549 | +111.8, 255.5, level | not in EXP-0139 | leading b2_not_delivered |
| f40_def | 2 | 3840.4 | 0.594 | – | not in EXP-0139 | leading b2_not_delivered |
| f40_def | 3 | 3912.2 | 0.605 | +71.8, 39.9, rises | not in EXP-0139 | leading b2_not_delivered |
| f40_def | 4 | 3937.4 | 0.609 | +97.1, 52.7, rises | not in EXP-0139 | leading b2_not_delivered |
| f40_def | 10 | 3842.7 | 0.596 | +2.3, 254.8, level | not in EXP-0139 | no_single_cause (b2_not_delivered, c_outbid) |
| f40_v15 | 2 | 3893.9 | 0.602 | – | 3893.9 (192) | leading b2_not_delivered |
| f40_v15 | 3 | 3967.8 | 0.613 | +73.9, 32.9, rises | 3967.8 (192) | leading b2_not_delivered |
| f40_v15 | 4 | 3972.4 | 0.614 | +78.5, 61.4, rises | 3972.4 (192) | leading b2_not_delivered |
| f40_v15 | 10 | 3890.8 | 0.604 | -3.1, 238.2, level | not in EXP-0139 | no_single_cause (b2_not_delivered, c_outbid) |

### Side effects, TTL 2 to 10 (reported; TTL 10 is the limit case)

Shares are over the 192 episodes per cell (deaths, run-down, starvation flags). The accept-turn slot counts apply only to the learned turns.

| arm | TTL | deaths | run-down | starvation | held units / cycle | investment rejection | bids + claims beyond the accept turn's slots (rows) |
|---|---:|---:|---:|---:|---:|---:|---|
| k5_rf5 | 2 | 0.010 | 0.870 | 0.766 | 274.89 | 0.117 | – |
| k5_rf5 | 3 | 0.005 | 0.880 | 0.703 | 284.52 | 0.127 | – |
| k5_rf5 | 4 | 0.010 | 0.911 | 0.682 | 288.76 | 0.132 | – |
| k5_rf5 | 10 | 0.010 | 0.932 | 0.672 | 312.67 | 0.167 | – |
| f40_def | 2 | 0.000 | 0.458 | 0.661 | 357.81 | 0.128 | 0 (0) |
| f40_def | 3 | 0.000 | 0.469 | 0.661 | 358.52 | 0.145 | 0 (0) |
| f40_def | 4 | 0.000 | 0.464 | 0.651 | 363.58 | 0.160 | 67 (3) |
| f40_def | 10 | 0.005 | 0.458 | 0.630 | 364.44 | 0.217 | 11415 (36) |
| f40_v15 | 2 | 0.000 | 0.375 | 0.656 | 348.23 | 0.128 | 0 (0) |
| f40_v15 | 3 | 0.000 | 0.417 | 0.646 | 354.35 | 0.140 | 0 (0) |
| f40_v15 | 4 | 0.000 | 0.427 | 0.625 | 355.13 | 0.159 | 78 (2) |
| f40_v15 | 10 | 0.005 | 0.448 | 0.630 | 354.29 | 0.213 | 10394 (32) |

### Chain timing (reported)

Shares of orders (consumer orders; the assembler's input orders for intermediates; the intermediate makers' input orders for raw) and of b2 units. "At once" means lag 0 from placement, the calendar minimum. A delivered input is usable one cycle later. Funding lag is 0 or never on every row of every cell.

| arm | TTL | consumer order held at placement / later / never | assembler's intermediate orders: never funded | first accepted at once / later / never | delivered at once / later / rejected | mean delivery lag (delivered) | intermediate makers' raw orders: never funded | raw delivered at once | b2: earliest live order placed by the hold | b2: earliest order rejected | b2: latest link placed in the order's last cycle | b2 arrival (latest link): rejected / after the order died / in its last cycle |
|---|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| k5_rf5 | 2 | 0.897 / 0.058 / 0.045 | 0.019 | 0.628 / 0.196 / 0.171 | 0.328 / 0.279 / 0.383 | 0.67 | 0.322 | 0.602 | 0.981 | 0.718 | 0.750 | 0.545 / 0.291 / 0.148 |
| k5_rf5 | 3 | 0.864 / 0.079 / 0.056 | 0.014 | 0.586 / 0.237 / 0.170 | 0.301 / 0.343 / 0.341 | 0.98 | 0.339 | 0.589 | 0.983 | 0.699 | 0.668 | 0.528 / 0.332 / 0.116 |
| k5_rf5 | 4 | 0.838 / 0.097 / 0.062 | 0.014 | 0.550 / 0.269 / 0.172 | 0.277 / 0.386 / 0.319 | 1.27 | 0.344 | 0.586 | 0.982 | 0.688 | 0.595 | 0.505 / 0.358 / 0.102 |
| k5_rf5 | 10 | 0.733 / 0.156 / 0.100 | 0.011 | 0.470 / 0.328 / 0.177 | 0.233 / 0.464 / 0.261 | 2.47 | 0.372 | 0.563 | 0.980 | 0.706 | 0.397 | 0.489 / 0.349 / 0.062 |
| f40_def | 2 | 0.911 / 0.047 / 0.042 | 0.030 | 0.626 / 0.190 / 0.179 | 0.395 / 0.262 / 0.334 | 0.57 | 0.314 | 0.598 | 0.993 | 0.670 | 0.792 | 0.503 / 0.297 / 0.186 |
| f40_def | 3 | 0.881 / 0.066 / 0.052 | 0.029 | 0.584 / 0.233 / 0.178 | 0.365 / 0.322 / 0.302 | 0.84 | 0.329 | 0.589 | 0.993 | 0.653 | 0.714 | 0.493 / 0.340 / 0.149 |
| f40_def | 4 | 0.855 / 0.084 / 0.059 | 0.022 | 0.558 / 0.262 / 0.171 | 0.348 / 0.360 / 0.277 | 1.07 | 0.335 | 0.584 | 0.994 | 0.657 | 0.647 | 0.481 / 0.363 / 0.128 |
| f40_def | 10 | 0.752 / 0.142 / 0.095 | 0.017 | 0.481 / 0.327 / 0.168 | 0.300 / 0.436 / 0.227 | 2.15 | 0.358 | 0.569 | 0.995 | 0.683 | 0.467 | 0.464 / 0.361 / 0.084 |
| f40_v15 | 2 | 0.911 / 0.046 / 0.042 | 0.039 | 0.614 / 0.191 / 0.191 | 0.384 / 0.275 / 0.333 | 0.59 | 0.300 | 0.609 | 0.992 | 0.656 | 0.798 | 0.475 / 0.322 / 0.190 |
| f40_v15 | 3 | 0.882 / 0.066 / 0.051 | 0.029 | 0.583 / 0.232 / 0.179 | 0.363 / 0.335 / 0.291 | 0.86 | 0.313 | 0.602 | 0.993 | 0.643 | 0.708 | 0.475 / 0.341 / 0.164 |
| f40_v15 | 4 | 0.856 / 0.083 / 0.059 | 0.023 | 0.556 / 0.261 / 0.174 | 0.339 / 0.374 / 0.272 | 1.10 | 0.323 | 0.593 | 0.993 | 0.645 | 0.647 | 0.468 / 0.368 / 0.135 |
| f40_v15 | 10 | 0.758 / 0.143 / 0.089 | 0.016 | 0.488 / 0.331 / 0.158 | 0.294 / 0.457 / 0.214 | 2.15 | 0.347 | 0.575 | 0.996 | 0.670 | 0.469 | 0.425 / 0.405 / 0.084 |
| k5_rf5 @42 | 2 | 0.943 / 0.033 / 0.023 | 0.056 | 0.622 / 0.168 / 0.208 | 0.313 / 0.223 / 0.459 | 0.62 | 0.462 | 0.504 | 0.927 | 0.758 | 0.758 | 0.620 / 0.230 / 0.132 |
| k5_rf5 @42 | 3 | 0.923 / 0.046 / 0.030 | 0.055 | 0.566 / 0.203 / 0.228 | 0.283 / 0.271 / 0.438 | 0.92 | 0.492 | 0.477 | 0.936 | 0.754 | 0.707 | 0.622 / 0.252 / 0.103 |
| f40_def @42 | 2 | 0.952 / 0.028 / 0.021 | 0.053 | 0.674 / 0.142 / 0.182 | 0.474 / 0.185 / 0.337 | 0.40 | 0.502 | 0.466 | 0.988 | 0.709 | 0.854 | 0.580 / 0.237 / 0.173 |
| f40_def @42 | 3 | 0.935 / 0.039 / 0.026 | 0.052 | 0.620 / 0.172 / 0.204 | 0.435 / 0.227 / 0.333 | 0.61 | 0.511 | 0.458 | 0.991 | 0.720 | 0.796 | 0.596 / 0.262 / 0.129 |

### Caveats of the chain timing tables

- A (b2) unit is timed against the observer's own link, the latest input order live in the reservation's window, so that the table agrees with the (b2) class; the earliest live order follows (`ordered_first`, `arrival_first`). A re-order placed later wins the latest link.
- "Held" counts a bid accepted, reserved or completed. Under learned turn heads (f40_v15) an accepted bid may wait as a pending claim that holds no capacity; it counts as held, because the cycle results cannot tell a claim from a reservation.
- Input orders never funded and never accepted are shown over all placed input orders; never accepted is also shown over funded orders. Orders still open at the episode's end count only in the placed total.

### Fund accounting (reported, never deciding)

These tables describe today's stacks under today's fund rule (stage 1 split by cut-off price, no carry-over, ADR-0025). They test no alternative rule: a share of the blocked shortfall over budget while budget sat unspent elsewhere makes the fund's split a candidate cause (design.md D5), never a measured improvement.

The columns: fund spent = granted / fund; unmet = asked, not granted; overlap = unmet tokens that budget unspent at other producers in the same cycle could have covered; the blocked shortfall = the cost of inputs that waiting reservations still lacked, split into over budget / within budget, not ordered / ordered, not funded / ordered and funded.

| size | arm | TTL | fund spent | asked not granted / asked | overlap / not granted | shortfall over budget | within budget, not ordered | ordered, not funded | ordered and funded |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | k5_rf5 | 2 | 0.243 | 0.222 | 1.000 | 0.135 | 0.303 | 0.095 | 0.466 |
| 12 | k5_rf5 | 3 | 0.245 | 0.233 | 1.000 | 0.190 | 0.318 | 0.089 | 0.403 |
| 12 | k5_rf5 | 4 | 0.247 | 0.239 | 1.000 | 0.228 | 0.327 | 0.081 | 0.363 |
| 12 | k5_rf5 | 10 | 0.253 | 0.264 | 1.000 | 0.392 | 0.302 | 0.061 | 0.246 |
| 12 | f40_def | 2 | 0.264 | 0.224 | 1.000 | 0.120 | 0.320 | 0.100 | 0.460 |
| 12 | f40_def | 3 | 0.264 | 0.237 | 1.000 | 0.171 | 0.331 | 0.093 | 0.404 |
| 12 | f40_def | 4 | 0.265 | 0.243 | 1.000 | 0.204 | 0.341 | 0.086 | 0.369 |
| 12 | f40_def | 10 | 0.268 | 0.274 | 1.000 | 0.348 | 0.320 | 0.065 | 0.267 |
| 12 | f40_v15 | 2 | 0.265 | 0.228 | 1.000 | 0.103 | 0.331 | 0.075 | 0.490 |
| 12 | f40_v15 | 3 | 0.265 | 0.237 | 1.000 | 0.150 | 0.346 | 0.074 | 0.431 |
| 12 | f40_v15 | 4 | 0.266 | 0.244 | 1.000 | 0.187 | 0.350 | 0.070 | 0.393 |
| 12 | f40_v15 | 10 | 0.267 | 0.275 | 1.000 | 0.335 | 0.321 | 0.052 | 0.292 |
| 42 | k5_rf5 | 2 | 0.289 | 0.284 | 0.983 | 0.247 | 0.255 | 0.152 | 0.346 |
| 42 | k5_rf5 | 3 | 0.292 | 0.301 | 0.975 | 0.301 | 0.261 | 0.139 | 0.299 |
| 42 | f40_def | 2 | 0.297 | 0.306 | 0.935 | 0.164 | 0.252 | 0.203 | 0.381 |
| 42 | f40_def | 3 | 0.303 | 0.317 | 0.931 | 0.220 | 0.266 | 0.180 | 0.334 |

By role, with the cut-off price that set each stage-1 share:

| size | arm | TTL | role | fund share | asked share | shortfall cost share | mean cut-off | mean weighted price | stale | set mostly by |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| 12 | k5_rf5 | 2 | final | 0.670 | 0.538 | 0.516 | 15.075 | 16.460 | 0.188 | consumer |
| 12 | k5_rf5 | 2 | intermediate | 0.282 | 0.408 | 0.484 | 0.972 | 1.149 | 0.149 | input |
| 12 | k5_rf5 | 2 | raw | 0.048 | 0.054 | 0.000 | 2.315 | 3.697 | 0.086 | input |
| 12 | k5_rf5 | 3 | final | 0.663 | 0.523 | 0.495 | 15.076 | 16.523 | 0.186 | consumer |
| 12 | k5_rf5 | 3 | intermediate | 0.289 | 0.423 | 0.505 | 0.989 | 1.161 | 0.170 | input |
| 12 | k5_rf5 | 3 | raw | 0.048 | 0.054 | 0.000 | 2.313 | 3.738 | 0.083 | input |
| 12 | k5_rf5 | 4 | final | 0.660 | 0.515 | 0.484 | 15.042 | 16.630 | 0.189 | consumer |
| 12 | k5_rf5 | 4 | intermediate | 0.292 | 0.431 | 0.516 | 1.006 | 1.173 | 0.187 | input |
| 12 | k5_rf5 | 4 | raw | 0.048 | 0.054 | 0.000 | 2.316 | 3.749 | 0.076 | input |
| 12 | k5_rf5 | 10 | final | 0.665 | 0.499 | 0.470 | 15.477 | 17.149 | 0.201 | consumer |
| 12 | k5_rf5 | 10 | intermediate | 0.289 | 0.449 | 0.530 | 1.045 | 1.207 | 0.223 | input |
| 12 | k5_rf5 | 10 | raw | 0.046 | 0.052 | 0.000 | 2.344 | 3.989 | 0.067 | input |
| 12 | f40_def | 2 | final | 0.673 | 0.539 | 0.581 | 14.966 | 16.277 | 0.182 | consumer |
| 12 | f40_def | 2 | intermediate | 0.282 | 0.415 | 0.419 | 0.966 | 1.145 | 0.137 | input |
| 12 | f40_def | 2 | raw | 0.046 | 0.046 | 0.000 | 2.366 | 3.807 | 0.082 | input |
| 12 | f40_def | 3 | final | 0.668 | 0.526 | 0.554 | 14.957 | 16.401 | 0.186 | consumer |
| 12 | f40_def | 3 | intermediate | 0.286 | 0.428 | 0.446 | 0.978 | 1.158 | 0.151 | input |
| 12 | f40_def | 3 | raw | 0.046 | 0.046 | 0.000 | 2.364 | 3.808 | 0.074 | input |
| 12 | f40_def | 4 | final | 0.667 | 0.518 | 0.536 | 15.004 | 16.461 | 0.192 | consumer |
| 12 | f40_def | 4 | intermediate | 0.287 | 0.436 | 0.464 | 0.985 | 1.165 | 0.160 | input |
| 12 | f40_def | 4 | raw | 0.047 | 0.046 | 0.000 | 2.384 | 3.847 | 0.075 | input |
| 12 | f40_def | 10 | final | 0.672 | 0.498 | 0.492 | 15.509 | 16.953 | 0.210 | consumer |
| 12 | f40_def | 10 | intermediate | 0.284 | 0.457 | 0.508 | 1.006 | 1.192 | 0.180 | input |
| 12 | f40_def | 10 | raw | 0.044 | 0.044 | 0.000 | 2.329 | 3.952 | 0.073 | input |
| 12 | f40_v15 | 2 | final | 0.671 | 0.540 | 0.604 | 14.869 | 16.262 | 0.180 | consumer |
| 12 | f40_v15 | 2 | intermediate | 0.283 | 0.415 | 0.396 | 0.969 | 1.148 | 0.136 | input |
| 12 | f40_v15 | 2 | raw | 0.046 | 0.045 | 0.000 | 2.356 | 3.769 | 0.076 | input |
| 12 | f40_v15 | 3 | final | 0.667 | 0.526 | 0.569 | 14.815 | 16.309 | 0.183 | consumer |
| 12 | f40_v15 | 3 | intermediate | 0.286 | 0.428 | 0.431 | 0.979 | 1.158 | 0.148 | input |
| 12 | f40_v15 | 3 | raw | 0.047 | 0.046 | 0.000 | 2.327 | 3.794 | 0.076 | input |
| 12 | f40_v15 | 4 | final | 0.666 | 0.516 | 0.550 | 15.030 | 16.454 | 0.193 | consumer |
| 12 | f40_v15 | 4 | intermediate | 0.288 | 0.438 | 0.450 | 0.985 | 1.166 | 0.157 | input |
| 12 | f40_v15 | 4 | raw | 0.046 | 0.046 | 0.000 | 2.286 | 3.785 | 0.074 | input |
| 12 | f40_v15 | 10 | final | 0.670 | 0.496 | 0.508 | 15.404 | 16.851 | 0.211 | consumer |
| 12 | f40_v15 | 10 | intermediate | 0.286 | 0.460 | 0.492 | 1.002 | 1.190 | 0.178 | input |
| 12 | f40_v15 | 10 | raw | 0.044 | 0.044 | 0.000 | 2.274 | 3.916 | 0.071 | input |
| 42 | k5_rf5 | 2 | final | 0.701 | 0.544 | 0.398 | 13.069 | 14.797 | 0.152 | consumer |
| 42 | k5_rf5 | 2 | intermediate | 0.265 | 0.415 | 0.602 | 0.916 | 1.145 | 0.117 | input |
| 42 | k5_rf5 | 2 | raw | 0.034 | 0.041 | 0.000 | 2.070 | 3.560 | 0.073 | input |
| 42 | k5_rf5 | 3 | final | 0.695 | 0.526 | 0.382 | 13.031 | 14.882 | 0.156 | consumer |
| 42 | k5_rf5 | 3 | intermediate | 0.271 | 0.434 | 0.618 | 0.938 | 1.165 | 0.131 | input |
| 42 | k5_rf5 | 3 | raw | 0.034 | 0.040 | 0.000 | 2.099 | 3.582 | 0.070 | input |
| 42 | f40_def | 2 | final | 0.687 | 0.522 | 0.467 | 13.016 | 14.734 | 0.136 | consumer |
| 42 | f40_def | 2 | intermediate | 0.278 | 0.448 | 0.533 | 0.858 | 1.129 | 0.089 | input |
| 42 | f40_def | 2 | raw | 0.035 | 0.030 | 0.000 | 2.275 | 3.692 | 0.081 | input |
| 42 | f40_def | 3 | final | 0.686 | 0.514 | 0.446 | 13.142 | 14.763 | 0.147 | consumer |
| 42 | f40_def | 3 | intermediate | 0.279 | 0.456 | 0.554 | 0.884 | 1.150 | 0.100 | input |
| 42 | f40_def | 3 | raw | 0.034 | 0.030 | 0.000 | 2.343 | 3.720 | 0.081 | input |

The intermediate producers' side:

| size | arm | TTL | fund spent | unmet / asked | unmet covered by budget unspent elsewhere | final: budget spent, asks unmet | intermediate: budget spent, asks unmet, orders funded | intermediate: shortfall over budget |
|---:|---|---:|---:|---:|---:|---|---|---:|
| 12 | k5_rf5 | 2 | 0.243 | 0.222 | 1.000 | 0.189, 0.031 | 0.750, 0.463, 0.693 | 0.197 |
| 12 | k5_rf5 | 3 | 0.245 | 0.233 | 1.000 | 0.189, 0.027 | 0.767, 0.476, 0.675 | 0.257 |
| 12 | k5_rf5 | 4 | 0.247 | 0.239 | 1.000 | 0.189, 0.025 | 0.780, 0.485, 0.667 | 0.305 |
| 12 | k5_rf5 | 10 | 0.253 | 0.264 | 1.000 | 0.194, 0.020 | 0.806, 0.527, 0.624 | 0.479 |
| 12 | f40_def | 2 | 0.264 | 0.224 | 1.000 | 0.207, 0.033 | 0.774, 0.474, 0.679 | 0.168 |
| 12 | f40_def | 3 | 0.264 | 0.237 | 1.000 | 0.206, 0.032 | 0.788, 0.491, 0.657 | 0.226 |
| 12 | f40_def | 4 | 0.265 | 0.243 | 1.000 | 0.206, 0.026 | 0.804, 0.503, 0.645 | 0.265 |
| 12 | f40_def | 10 | 0.268 | 0.274 | 1.000 | 0.208, 0.020 | 0.828, 0.549, 0.591 | 0.437 |
| 12 | f40_v15 | 2 | 0.265 | 0.228 | 1.000 | 0.208, 0.041 | 0.776, 0.473, 0.690 | 0.140 |
| 12 | f40_v15 | 3 | 0.265 | 0.237 | 1.000 | 0.206, 0.032 | 0.791, 0.489, 0.672 | 0.194 |
| 12 | f40_v15 | 4 | 0.266 | 0.244 | 1.000 | 0.206, 0.025 | 0.803, 0.504, 0.654 | 0.236 |
| 12 | f40_v15 | 10 | 0.267 | 0.275 | 1.000 | 0.207, 0.020 | 0.830, 0.549, 0.601 | 0.411 |
| 42 | k5_rf5 | 2 | 0.289 | 0.284 | 0.983 | 0.234, 0.079 | 0.831, 0.542, 0.574 | 0.372 |
| 42 | k5_rf5 | 3 | 0.292 | 0.301 | 0.975 | 0.234, 0.078 | 0.850, 0.563, 0.546 | 0.433 |
| 42 | f40_def | 2 | 0.297 | 0.306 | 0.935 | 0.238, 0.087 | 0.857, 0.569, 0.515 | 0.245 |
| 42 | f40_def | 3 | 0.303 | 0.317 | 0.931 | 0.243, 0.088 | 0.867, 0.582, 0.502 | 0.319 |

### 42 producers (reported only; replicate 0, 24 worlds)

| arm | TTL | cause | b2 | a_capacity | c_outbid | b4 | lost | worlds | b2 sub-cause | change 2 → 3 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| f40_def | 2 | leading b2_not_delivered (lead 0.560) | 0.673 | 0.112 | 0.111 | 0.095 | 968796 | 24 | leading late | – |
| f40_def | 3 | leading b2_not_delivered (lead 0.496) | 0.632 | 0.126 | 0.137 | 0.101 | 947325 | 24 | no_single_cause (late, lost_displaced) | b2_not_delivered falls |
| k5_rf5 | 2 | leading b2_not_delivered (lead 0.549) | 0.655 | 0.093 | 0.107 | 0.092 | 1173768 | 24 | no_single_cause (late, lost_ttl) | – |
| k5_rf5 | 3 | leading b2_not_delivered (lead 0.492) | 0.625 | 0.110 | 0.133 | 0.095 | 1139788 | 24 | no_single_cause (late, lost_ttl) | b2_not_delivered falls |

Delivered per episode at 42 (vs TTL 2): `k5_rf5` 28,695.1 → 29,273.1 (+578.0, floor 972.9, level), `f40_def` 33,005.8 → 33,323.4 (+317.7, floor 794.2, level). The `k5_rf5` rows equal EXP-0139's.

### `f40_def` against `f40_v15` (reported)

| arm | TTL | f40_def − f40_v15 delivered / episode (mean, floor, reading) |
|---|---:|---|
| f40_def − f40_v15 | 2 | -53.5, 44.3, falls |
| f40_def − f40_v15 | 3 | -55.6, 42.2, falls |
| f40_def − f40_v15 | 4 | -34.9, 42.5, level |
| f40_def − f40_v15 | 10 | -48.1, 52.9, level |

### Arms

| arm | path | checks | TTL 10 | cells dropped (consistency) | timing tables | fund tables |
|---|---|---|---|---|---|---|
| k5_rf5 | plain auction: m6_imitation._episode_env (side_effect_job, kind monitor_base), no turns | read | played | none | kept | kept |
| f40_def | default turns: m6_onpolicy.turn_env with the default fund / accept policies | read | played | none | kept | kept |
| f40_v15 | learned turn heads: m6_onpolicy.turn_env with the v15 fund / accept heads | read | played | none | kept | kept |

## Validity

- **Exit codes.** `timing.exit` 0 (20:34:46Z), `size.exit` 0 (20:35:47Z, `run: true`, no cuts), `run.exit` 0
  (21:58:56Z), all on `worker-supply21`. `reading.json`: `reading: valid`, `invalid: []`, 2,496 rows.
- **Plan.** The default plan was run uncut: sizes 12 and 42, `f40_v15` read, TTL 10 on every arm with replicates 0 / 1,
  twins on replicates 0 / 1 (`sizes.json`: estimate 10.80 vCPU-h, stop 16.20, limit 19.39).
- **Neutrality.** Every row was checked against a reference:
  - **EXP-0139 rows:** every `k5_rf5` and `f40_v15` row at TTL 2, 3 and 4 equals its EXP-0139 row (1,152 at 12, plus
    96 `k5_rf5` rows at 42).
  - **Twins:** every `f40_def` row at 12 producers and every TTL-10 row carries an in-job twin (the same job played
    without the observer). `sc_twin_diff` is empty on all 1,156 twin-checked rows, 4 of them at 42; recompute
    re-verifies `sc_twin_sha256`.
  - **No reference:** at 42 producers `f40_def` has its twin on the first kept world only (4 rows), as
    pre-registered. Its other 92 rows have reference `none`, and they are reported only.
- **Consistency.** Every cell's classes sum to the routing tracer's losses, and every check counter is 0. No arm has
  a failing check, a dropped cell, a TTL-10 failure, a dropped timing table or a dropped fund table (`arms` in
  `reading.json`).
- **Recompute, twice, both MATCH.**
  - **On the worker,** launched by the watchdog after `run.exit` (`--workers 8`, 8 jobs replayed, exit 0;
    `artifacts/watchdog.log` 22:00:40Z). That `recompute.exit` was pulled (its sha256 `98766f6e…` is in
    `artifacts/watchdog.log.local.sha`) and later overwritten by the local one.
  - **Locally on the research VM,** after the pull, under a 1.6 GB memory cap with `--workers 1`: MATCH, exit 0, 8
    jobs replayed. The run dir is unchanged apart from the new `recompute.exit` (host `ubuntu-4gb-hel1-8`,
    22:10:50Z).
- **Provenance.**
  - Run commit `15b7b91e9e3ea01f8107a9433a2a0df6a844eeab`, synced to the worker as a `git archive` tree and proven
    byte-equal by manifest before and after install.
  - v32 `ce8e9bbf8d167c0c118ae091f10591536bfcb2589d7608517277243266d504b6`.
  - Inputs, checked by hash on the worker: EXP-0139 `episode_rows.jsonl` `93413026…`, `selection.json` `a898dd35…`,
    `selection_lock.json` `6ed85782…`; EXP-0126 `models.pt` `c62a3ce8…`; EXP-0110 `start_models.pt` `697d94c0…`.
  - Host `x86_64` (Hetzner ccx33, AMD EPYC-Milan, 8 vCPU; Python 3.12.3, torch 2.15.0+cpu, numpy 2.5.5, scipy
    1.18.1).
- **Cost.** Worker life 12.271 vCPU-h (20:28:56Z → 22:00:58Z), of the 30 vCPU-h tranche. The watchdog deleted the
  worker after the final pull, which compared equal sha256 lists over 87 files.
- **Files.**
  - `artifacts/run/`: `reading.json` and `episode_rows.jsonl`, under git-lfs. The run's working files `rows.live.jsonl` and `segments/` (the same 2,496 rows in another order, equal as sets, not byte-identical) were not committed and are deleted (director's storage ruling, 2026-11-30);
    `run.json`, the exit markers, and the driver's own `RESULT.md` skeleton (kept as pulled).
  - `artifacts/timing/` and `artifacts/size/`.
  - `artifacts/watchdog.log` with its sha256 lists, and `artifacts/hetzner_envbuild_ccx33.log`.
  - `sizes.json`: a copy of `artifacts/size/sizes.json`.

## Director addendum (2026-11-30)

**Independent check.** A streaming pass over `artifacts/run/episode_rows.jsonl` reproduces the (b2) share of
lost units and the delivered and lost units per episode for every size, arm and TTL (2,496 rows, no twin
difference). `rows.live.jsonl` and `segments/` hold the same 2,496 rows in another order (equal as sets of
lines, not byte for byte); they stay out of git.

**What the reported tables add up to** (my reading; reported, never deciding; ranges over arms and TTL 2 to 4
unless said):

1. **Deliveries come from stock.** 61–75% of completed consumer orders complete in their placement cycle at
   12 producers (76–83% at 42). At TTL 3, 7–8% complete in the order's last cycle (5–6% at 42).
2. **The fund is split by chain level, not by need.** Stage 1 gives final producers 86% of the fund,
   intermediate producers 9–10% and raw producers 4–5%, at every TTL, arm and size, because cut-off prices
   differ by level: 13–15.5 for final producers, about 1 for intermediate, 2.1–2.4 for raw. Final producers
   spend 19–24% of their budget. Intermediate producers spend 75–87% of theirs, and 46–58% of what they ask
   goes ungranted. 24–30% of the fund is spent.
3. **The raw step fails on funding, not on capacity.** 30–37% of raw-input orders are never funded at 12
   producers, 46–51% at 42. A funded raw order is accepted in 97–99.9% of cases.
4. **The intermediate step fails at the supplier.** 95–99% of the assembler's input orders are funded;
   55–63% are accepted at once and 27–38% are rejected at 12 producers (57–67% and 33–46% at 42).
5. **The assembler's buying rule is the second limit.** 43–54% of the cost of its blocked shortfall was within
   its budget and not ordered. For intermediate producers 33–46% of that cost was over budget or not funded at
   12 producers, 55–62% at 42.
6. **Cut-off price over several products.** The bid that sets it is not the producer's top product in 9–18% of
   producer-cycles: present, secondary to the level effect.
7. **TTL 10.** Investment rejection rises (0.12–0.13 → 0.17–0.22) and outbid losses reach 0.30–0.32 of lost
   units: long-lived orders compete with each other. Time is not the limit.

**Not shown.** What deliveries do under another split of the fund: no alternative was played. That the level
gap in cut-off prices comes from consumer tokens backing final orders is my explanation, not a measurement.

**Decisions (user, 2026-11-30).** Push and archive. Next: a fund-rule diagnostic (other splits as diagnostic
arms on the same world-episodes, stacks not rebuilt, the world's rule unchanged), before the event store.


## Marked by rebuild rulings 44 / 45 (2026-12-07): possibly affected at 42 producers

**The 64 accept slots declined 14 (TTL 2) and 55 (TTL 3) input-bid units of `f40_def` over 48 rows each and no consumer-bid unit at 42 here; the reading stands.** At 42 (reported only): `leading b2_not_delivered`, TTL 2 → 3 delivered `level`. `f40_def` (default turns): `beyond_k` > 0 on 5 / 48 rows at TTL 2 (max 6,922) and 9 / 48 at TTL 3 (max 14,602), the largest counts of any record, but the bids declined past the slots were **14 (TTL 2) and 55 (TTL 3) input-bid units over 48 rows, and 0 consumer-bid units** (`st_e_declined` 0): the counts are reordered claims almost entirely, and the record is barely affected. The accept turn of a producing agent (ADR-0062) had 64 bid slots when this record was played; the slot counts became a setting (`accept_slots`) only with rebuild ruling 41. Bids past the 64th are declined; carried reservations, pending claims and fund requests past their slots are only kept in default order. `beyond_k` (the env's `turn_beyond_k`) counts all of them together. The rows tell declined bids apart through the routing tracer's `trace_rejected_bid_units_*_declined`: for an arm on the default accept turn (`f40_def`), which declines nothing by policy, every declined bid unit is a bid past the slots, and an arm that declined no bid unit at all lost none past them; for `f40_v15`, whose learned accept head declines by policy too, the declined units in rows with `beyond_k` > 0 are an upper bound. The readings are not recomputed. 12-producer readings are not concerned, and the hand-written stack on the plain auction never plays the accept turn.
