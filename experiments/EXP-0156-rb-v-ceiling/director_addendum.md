# EXP-0156 attempt 3, the director's read of the ceiling (2026-12-02)

Own recomputation from `artifacts/attempt-3/run/{v,panel}/rows.jsonl` (stdlib; output in `director_read_2_2.txt`).
The pooled ratios of `stage2/reading.json` reproduce: 12 calm C_buy / R 1.172, C_all / R 1.255 (16 worlds);
12 shocked 1.285 / 1.428 (the panel, 4 worlds × 3 episodes); 42 calm 1.103 / 1.107; 42 shocked 1.098 / 1.128.
Every program optimal, the chains nest, no reference member that sets R died, recompute MATCH for both parts.
The pre-registered reading is `attainable` (12 producers decide), and it stands.

## What the pooled ratios hide

The reading pools units (Σ C / Σ R). The gate's units clause is the equal-weight mean of world ratios, so the
per-world view is the one that says how much room a candidate has.

| cell | margin | pooled C_buy / R | world mean | world median | worlds at or above the margin by input buying | with investments |
|---|---|---|---|---|---|---|
| 12 calm (V, 16 worlds) | 1.05 | 1.172 | 1.120 | 1.067 | 13 of 16 | 16 of 16 (lowest 1.067) |
| 12 shocked (panel, 4 worlds) | 1.10 | 1.284 | 1.235 | 1.234 | 3 of 4 (the fourth 1.094) | 4 of 4 (lowest 1.227) |
| 42 calm (4 world-episodes) | 1.05 | 1.103 | 1.110 | n/a | 4 of 4 (1.083 to 1.144) | 4 of 4 |
| 42 shocked, `ws_loaded` (panel, 1 world) | 1.10 | 1.098 | 1.098 | n/a | 0 of 1 | 1 of 1 (1.128) |
| 42 shocked, `ws_wide` (V, 2 worlds; in V's reading only) | 1.10 | 1.243 | 1.243 | n/a | 2 of 2 | 2 of 2 |

- At 12 calm three or four worlds carry the pooled figure (1.15 to 1.56); the median world has 6.7% of room from
  input buying and 14% with investments.
- These are bounds of a planner that knows the whole episode, divides orders freely and ignores the auction and
  the budgets. A policy gets a share of them.

## What a candidate has to capture

With the hindsight room from input buying as the denominator (world means): 12 calm 5 / 12 = about 40%; 12 shocked
10 / 23.5 = about 43%; 42 calm 5 / 11 = about 45%; 42 shocked on the `ws_loaded` world more than all of it (with
investments 10 / 12.8 = about 78%). Against the hindsight baseline (the best member per episode, at or above R)
the shares are a little higher.

## Where the room is

Increments over R at 12 (pooled): accepted work done +0.03, routing and split of consumer orders +0.001, input
buying +0.14 calm / +0.26 shocked, investments +0.08 / +0.14. At 42: accept +0.03 to +0.04, routing below +0.01,
input buying +0.05 to +0.06 (`ws_wide` shocked +0.08), investments +0.00 to +0.03 (`ws_wide` shocked +0.06).

- **Routing has no room** once the work accepted and the inputs are as realised. The orderer's choice matters only
  through what it lets the producers buy and accept.
- **Input buying is the lever**, as DIAGNOSTICS 41 / 45 said from the other side. Stage 3's planner is aimed at it.
- **The accept turn is worth about 3%** in hindsight: stage 4 (RL for the accept turn) cannot be the stage that
  clears a margin.
- **Investments hold 8 to 14% at 12 producers** and no stage of the plan learns them (the planner's gates are
  `k5_rf5x`'s, ruling 18). If stage 3's teacher is short, this is the first place to look.

## Decisions

- Stage 2 is closed: `attainable`. Stage 3a (the planner, tasks 3.1 / 3.2) goes ahead.
- The 42-producer margins stay as they are for now. The teacher read will say what share of the room a planner
  without foresight takes; `teacher_short` at 42, or a share below what the margins need, goes to the user with
  these numbers.
- Spend: stage 2 8.45 of 15 vCPU-h; RB's unassigned reserve holds attempt 1's stopped read (6.9) and attempt 3's
  timing worker (8.78, ruling 21).
