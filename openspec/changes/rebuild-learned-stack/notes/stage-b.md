# Stage B: the teacher decides its investments under today's rule (ruling 41 item 3), a note before any code

Rule kept: one unit of each investment kind per order, one open order per kind (`docs/world-assumptions.md` §3).
Today the planner (`eval/rb_teacher.py`) takes `k5_rf5x`'s gates as fixed work (ruling 30, `fix_investments`); its
program does not model what an investment brings, so it cannot decide one.

## 1. What `C_all` does that `k5_rf5x`'s gates do not (seven T-hard worlds)

Measured locally, read-only (`/srv/research/scratch/stageb_cmp.py`): `C_all` at `y ≤ 1` solved on R's capped play as
in the superviser's table, its `y` / `M` / `K` columns read by label; R's member played again with every completed
investment logged (`ProducingAgent.investment_completed`, this process only). 12 producers each, 4 raw, 4
intermediate, 4 final; horizon 100. About 55 s and 0.55 GB per world.

| world | R units | C_all | upgrades C_all (cycles 1–33 / 34–66 / 67–100) | upgrades R | restorations C_all / R | max capacity at the end C_all / R | working capacity at the end C_all / R | of it raw + intermediate C_all / R |
|---|---|---|---|---|---|---|---|---|
| calm-021 | 5,415 | 6,707 | 335 / 395 / 388 | 207 / 17 / 0 | 1,027 / 833 | 14,216 / 3,021 | 1,989 / 1,807 | 0 / 1,160 |
| calm-044 | 7,335 | 8,590 | 366 / 395 / 388 | 169 / 3 / 1 | 1,085 / 806 | 23,466 / 3,848 | 2,709 / 2,762 | 0 / 1,413 |
| calm-069 | 6,659 | 7,577 | 360 / 393 / 388 | 214 / 2 / 0 | 1,062 / 878 | 14,377 / 2,992 | 2,923 / 2,107 | 0 / 917 |
| shocked-307 | 5,580 | 6,355 | 351 / 386 / 388 | 190 / 9 / 0 | 1,054 / 738 | 13,042 / 2,550 | 2,393 / 1,666 | 0 / 846 |
| calm-040 | 12,151 | 17,635 | 339 / 394 / 388 | 146 / 8 / 1 | 1,067 / 766 | 36,125 / 5,560 | 7,098 / 4,359 | 0 / 1,750 |
| calm-010 | 15,841 | 27,254 | 366 / 379 / 388 | 93 / 0 / 0 | 1,147 / 564 | 85,914 / 8,638 | 12,234 / 7,824 | 0 / 1,615 |
| shocked-258 | 17,290 | 27,135 | 334 / 391 / 388 | 118 / 4 / 1 | 1,048 / 580 | 43,828 / 5,723 | 5,574 / 4,767 | 0 / 1,581 |

(R here is the capped member of attempt 3, the play `C_all` was solved on; attempt 4's R adds the uncapped members.)

What it says:
1. **`C_all` invests at the rule's limit all the way through.** Almost every producer completes an upgrade and a
   restoration in almost every cycle (about 1,100 upgrades and 1,050–1,150 restorations per world, against 12 × 100 =
   1,200 producer-cycles). An upgrade adds `increases` to max *and* current capacity, so it works as a second
   restoration; the sustainable max (100 × `restores` / degradation %) binds `restores` alone, not
   `restores + increases` per cycle. Max capacity ends 4.7–10 × R's.
2. **`k5_rf5x`'s gates stop upgrading after the first third** (93–214 upgrades in cycles 1–33, 0–17 after): the gate
   refuses an upgrade once a producer nears the sustainable max. Restorations continue, at about 55–80% of
   `C_all`'s count.
3. **`C_all` runs raw and intermediate capacity to zero at the end** (0 on all seven worlds, against R's 846–1,750):
   capacity after the horizon is worth nothing to it. Its working capacity at the end sits entirely in the final
   producers. The user's run-down guard (ruling 35: working capacity at the end against the hindsight-baseline member,
   0.95) would fail every one of these plays.
4. **What it pays nothing for.** `C_all` has no tokens, no auction and no order life for investments. Each upgrade
   needs one raw unit and the raw supplier's capacity (both in the program), but no budget. In a real play every
   investment is a funded order that competes with input orders for the same budget and the same raw suppliers
   (EXP-0144: investment bids accepted at about 36 tokens per capacity unit, input bids at about 2.7). So the
   ceiling's 97.6–99.2% leans on about 5–10 × R's upgrading. Today's rule allows that, but the fund has not been
   shown to pay for it.

So the room the teacher leaves lies in upgrading well past the point where `k5_rf5x`'s gates stop. Whether that is
worth its tokens is exactly what stage B must decide, with a price and a terminal value that `C_all` lacks.

## 2. What stage B adds to the planner's program (today's rule)

Per producer m, kind k ∈ {restoration, upgrade, inventory expansion} and window cycle τ ∈ t … t + H:
- **Variables:** `z[m,k,τ] ∈ [0, 1]` (an order placed at τ, LP relaxed; the action rounds it: place if > 0.5);
  capacity `K[m,τ]`, max `M[m,τ]`, limit `L[m,τ]` as in `C_all`'s rows (`plan_ceiling.build`, the `free_cap` branch:
  degradation relaxed linearly, hits as known at t only, never the schedule).
- **One open order per kind:** `z[m,k,τ] + z[m,k,τ+1] + … (the order's life, TTL 2) ≤ 1` and 0 while an order of the
  kind is open at t (read from the view).
- **What it costs:** the required raw unit made by a declarer with capacity in the window (the program's existing ask
  machinery, the investment as an ask of kind investment), and **its tokens within the producer's budget**
  (`spend_cutoff`: the budget is set at the start of the cycle; at t from the view, later cycles at the
  trailing-mean budget, the same forecast rule as demand). Without this row the program reproduces `C_all`'s
  every-cycle upgrading.
- **What it brings:** `restores` / `increases` from the cycle after completion (lead one cycle, as `C_all`).
- **The action:** the gates are replaced by the plan's `z` at t; nothing else in the planner changes (routing, accept,
  input asks).


**The budget row is dropped (2026-12-07, rebuild ruling 49, 754ff4d5: the superviser's option (a), before any run; ruling 42's row withdrawn; the same error as the planner cap behind EXP-0144's stop: a budget prices asks, it does not cap them, ADR-0066 / ADR-0068).** It capped what a producer may
ask at its budget (Σ investment costs + unit cost × asks ≤ budget). The domain has no such cap: under `spend_cutoff` a
producer's budget is spread over whatever it asks in proportion to the funding targets (ADR-0066), so an ask past the
budget is placed and funded proportionally, only bidding at a lower price; the present teacher's program has no budget
row either. Measured on shocked-258 / 111619302 at horizon 100, `invest:util` with the row: 8,662 units; without it:
26,669 (the present teacher 24,796 in EXP-0159 attempt 4). The investment share of the budget stays a reported cell per
world. `InvestSpec` carries no budget.

## 3. The terminal value, and why

**Proposal:** at the window's end each unit of working capacity is worth its **shadow value in delivered units times
its expected remaining life, never truncated by the episode's end**:

`V = Σ_m λ_m · K[m, t+H] · Σ_{j=1..ℓ_m} (γ (1 − d_m))^j`, with ℓ_m = ⌈1 / d_m⌉ (the cycles a unit of capacity lasts
under degradation, 10–33 on these worlds), γ = the planner's 0.9, and λ_m = the consumer units one unit of m's
capacity serves per cycle when it binds: 1 / (capacity units per unit of m's product × the units of m's product in
one consumer unit along the recipe path), the same path factors as derived demand (ADR-0067). Max capacity and the
inventory limit carry no value of their own: they are worth what they let `K` hold.

Why this form:
1. **Without a terminal value the planner never invests.** Its window is H = 5; an upgrade pays back over tens of
   cycles. Today's program shows this (DIAGNOSTICS 52: left free it put investments at the window's end).
2. **Not truncated at the episode's end.** `C_all` shows what a truncated value does: capacity run to zero by cycle
   100. The gate's run-down guard reads working capacity at the end (ruling 35), and the episode's end is not the
   economy's end. ℓ_m is the same in cycle 3 and in cycle 98.
3. **In delivered units, the objective's own unit.** λ_m converts capacity into the units the program maximises, so
   the value needs no weight tuned on V. It is an upper estimate when m's capacity does not bind; γ and the
   degradation factor shrink it.
4. **Alternatives considered:**
   - **(a) λ from the program's own dual on m's capacity rows** (read from cycle t − 1's solve): self-consistent, but
     the dual is 0 wherever capacity does not bind in the 5-cycle window, so the planner would not upgrade ahead of
     a rise in demand; and it adds a solve's lag.
   - **(b) one weight w per unit of capacity chosen on T** (a grid like EXP-0159's): allowed (T is training data),
     but it values a raw unit and a final unit alike, and the recipe path makes them differ by the content factors.
   - I recommend the path form above, with (b) as the fallback if it under-invests on T.
5. **What it does not fix:** whether the fund can pay. That is the budget row in §2, and the read is in units with
   the working-capacity guard.

### 3a. The upgrade's added decay (the review of 03f51735, as the director corrected it)

> **Superseded by ruling 48 (31bd6ba3).** No arm pays a charge beyond the window: three charges gave three answers, and
> whether a stack may build max capacity restoration cannot hold is the user's question, not a discount factor's. Kept:
> the upgrade's added decay inside the window, the one-open-order fix and the cap of 3b, in every arm. The formula below
> stays as the record of what f456c296 tried.

Degradation is ceil(d × max capacity) (`ProducingAgent.degradation_for`), so an upgrade's added max decays d × `increases`
every later cycle, whatever the added units do. The program counts it twice, once in each place:

- **In the window:** an upgrade made at tt takes d × `increases` × (τ − tt − 1) off working capacity's bound at τ
  (the ceiling taken linear).
- **Beyond it**, in one formula, per unit:

  value of a unit of end capacity = u × λ × Σ_{j=1..ℓ} (γ (1 − d))^j;
  charge per unit of added max = u × λ × Σ_{j=1..ℓ} γ^j X_j, with X_j = d j − (1 − (1 − d)^j); ℓ = ⌈1/d⌉.

  **Why nothing is counted twice:** the value already gives every unit of end capacity, the upgrade's included, its own
  geometric decay ((1 − d)^j). The charge counts only the decay the added *max* causes beyond that: after j cycles the
  max-driven decay has taken d j per unit of added max, the geometric decay 1 − (1 − d)^j, and X_j is the difference.
  A restoration adds no max and pays nothing. The charge is a price, not the gate's refusal: past the sustainable max an
  upgrade is placed when the window's demand needs the capacity and the supply allows it (`tests/test_rb_teacher_invest.py`
  (a) / (b) / (c)).

### 3b. Valued end capacity is capped by the forecast's need (a change found by test (a))

With the value and the charge both proportional to u, an upgrade's net worth at the window's end is u × (value − charge)
× `increases` > 0 whenever u > 0, so an idle producer still upgraded near the window's end. The terminal value therefore
counts end capacity only up to what the forecast's last cycle needs of the producer: its derived demand through the
recipes (ADR-0067), times each product's capacity per unit, with every declarer's share counted whole (an upper bound)
(`capacity_need`). Capacity no forecast demand will use is worth nothing at the window's end. A producer whose products
reach no consumer product (an investment-only supplier) gets no terminal value.

### 3c. Recorded deviation: the utilisation stand-in

The domain records no worked capacity, so u is the mean over the last 14 cycles of the plan's own work at t over the
producer's free capacity (1 before any), not "the producer's trailing utilisation" of ruling 42. Accepted by the
superviser as a recorded deviation (the plan-to-play translation loses under 3%, EXP-0159 attempt 3); named in
EXP-0162's record beside the terminal value.

### 3d. Ruling 48: the sustainable-max row, the debt arm and the projection

- **`invest:util` (all of T, the arm `invest_read` reads) and `invest:path` (T-hard):** no upgrade whose completion
  would take ceil(d × max) past `restores` (`upgrades_held`: the domain's own arithmetic, open upgrade orders counted).
  A plan row, Σ planned upgrades ≤ `upgrades_held`, and a check on the action (`check_blocked`, 0 expected). What the
  plan still decides: which upgrades below the sustainable max, every restoration and every expansion. Their rows are
  invalid if the probe counts an upgrade completed past the sustainable max (the read is then `invalid`). Tests (a), (b).
- **`invest:debt` (T-hard, reported, never promoted):** `invest:util` without that row and without any charge beyond the
  window. Test (c): at the sustainable max with demand above the max it places restorations and an upgrade.
- **Every row of every arm, R's members (replayed here) and the present teacher included:** the summed working capacity
  and max at the end, the summed excess decay Σ max(0, ceil(d × max) − `restores`), and the working capacity projected
  20 cycles past the end under restoration alone, Σ min(max, max(0, K + 20 × (`restores` − ceil(d × max)))), with its
  ratio to R's member's (`CapacityProbe.debt`).
- **`C_all` with max capacity bounded by the sustainable max** (per producer, the largest max with ceil(d × max) ≤
  `restores`, never below its max at reset; ruling 42's terminal row kept; `stage-b-scripts/c_all_sust.py --sust`). The
  local feasibility check on calm-021 (47 s, 0.54 GB): feasible, **6,707 units, the same as unbounded** (97.6% of the
  ordered units), with 280 upgrades instead of 1,125, max capacity at the end 1.21 × R's and working capacity at the end
  1,809 against R's 1,816. On this world none of the ceiling's room rests on upgrade debt. The other six on the worker.

## 4. The reported arm and its promotion (ruling 41)

- **Arm `rb_teacher_invest`** (the forecast planner + §2–3) on T: the grid's 16 T-hard world-episodes and all of T,
  under `headroom`, against the present teacher `forecast|mean|5|0.5` and R (attempt 4's rows; the present teacher
  replayed for neutrality).
- **Promotion** by ruling 34's rule, only if it is ahead of the present teacher on T-hard (paired, 3 SE) **and its
  working capacity at the end is not lower** (the ratio to the present teacher's, ruling 35's statistic, ≥ 1 on the
  mean, and the 0.95 line per world reported).
- **Reported:** upgrades and restorations per third, investment tokens' share of the budget, unfunded investment
  asks, max and working capacity at the end by role, units, deaths.
- **A promoted teacher gets its own read on V** (ruling 41).
- **Cost:** the program grows by about 3 × 12 × 6 investment columns and the K / M / L rows: about 2× today's solve.
  The T grid at attempt 4's size is about 1.2 × 2 ≈ 2.5–3.5 vCPU-h on a ccx23, stage 3.

## 5. Questions for the director

1. The terminal value: the path form (§3), or (a) / (b)?
2. The budget row: later cycles at the trailing-mean budget (§2), or the budget at t held for the window?
3. The gates of `k5_rf5x` stay as the reference members' (R is unchanged); only the teacher decides. Agreed?
