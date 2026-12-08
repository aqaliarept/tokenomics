# EXP-0168: ruling 64's play-only checks: valid; check 1 `level_range` (the student's mean rule holds on T's held-out loaded worlds, 5 of 6); check 2 `labeller_level` (the stage-B teacher with level buying keeps its whole edge over R; mean buying and the reference rule's quantities fall behind)

**Plain English.** DAgger's student failed in closed loop on the validation worlds V because its replenish head (how
many input units a producer asks to buy) returns the average of the teacher's batches, and on V's loaded worlds the
batches are most of the units (rebuild ruling 64, EXP-0164 part 7). Before any new fit, two questions were answered by
playing only, no learning:

1. **Check 1, the student side:** is the averaging student unstable wherever it plays, or only on V's high level range?
   The student fitted in measurement 59.2 (arm E) was played on the six held-out loaded worlds of the training set T,
   under the rules it was fitted on, with the base stack replayed beside it.
2. **Check 2, the teacher side:** which part of the stage-B teacher's behaviour carries its edge over the best
   hand-written stack R? On T-hard (16 hard training world-episodes, 12 producers, the fund rule of new world sets) the
   teacher was played with **only its input quantities changed**, its gates, investments, routing and accept turn as
   planned (the plan re-solved every cycle): `q:ref` buys what the reference planner (`k5_rf5x_nocap`) would buy on the
   same state; `q:mean` buys the plan's average ask over its horizon every cycle; `q:level` buys up to the plan's
   consumption over the next three cycles, net of stock and inbound. An arm **keeps** when it is not behind the
   teacher and is ahead of R by 3 standard errors (the director's wording, ruling 64).

**Check 1: `level_range`** (the pre-stated label). The student is within 3% of the base stack on 5 of the 6
world-episodes (0.991, 1.003, 1.004, 0.990, 0.997); the sixth (calm-082) is at 0.831 (3,747 units against 4,507; the
teacher 4,654). **What the events show is not a level range but V's shape** (rebuild ruling 65): on calm-082 the
intermediate tier asks 1,254 input units in the second quarter against the base stack's 1,977 and the final tier gets
55% of its input orders delivered against 77%; and **E holds a third to a half of the base stack's stock in every
world**, including shocked-298 where the units are equal (21 and 42 units a producer against 67 and 93). The mean rule
runs a thin buffer everywhere and loses units only where the world is tight; size alone does not sort the worlds
(shocked-298 4,353 units, calm-082 4,507).

**Check 2: `labeller_level`.** The stage-B teacher is ahead of R by +993 units per world-episode (SE 195, ahead on 16 of
16 worlds; the edge 15,882 units). Against it, with only the input quantities changed:

| arm | vs the teacher | vs R | share of the edge kept | keeps |
|---|---|---|---|---|
| **`q:level`** | **+6.5 (SE 14), level**, 7 of 16 ahead | +999 (SE 197), ahead, 16 of 16 | **100.7%** | **yes** |
| `q:mean` | −843 (SE 217), behind, 0 of 16 | +149 (SE 109), level | 15% | no |
| `q:ref` | −1,243 (SE 336), behind, 0 of 16 | −250 (SE 171), level | −25% | no |

No arm is ahead of the teacher. By the pre-stated order (`q:ref` → `q:level` → `q:mean`) **the labeller is the teacher
with level buying, and the head predicts the level** (ruling 64): a quantity a producer can compute (its plan's
consumption over three cycles, net of what it holds and has on the way) carries the whole edge; the batches as such are
not needed. A kept variant other than `invest:utilg` itself is read on V at 12 before it labels anything (ruling 64).

**How they buy, from the events** (`eval/events/analyses/replenish_by_tier.sql`, `stock_and_fill.sql` over this run's
dataset; T-hard, all 16 world-episodes):

| arm | intermediate tier: asked, delivered share, cycles with an ask, mean / largest order | final tier: delivered share, mean order | stock per producer | consumer fill |
|---|---|---|---|---|
| `invest:utilg` | 178,824, 0.998, 0.58, 23.2 / 196 | 0.974, 17.4 | 43.0 | 0.975 |
| `q:level` | 178,364, 0.998, 0.71, 19.6 / 155 | 0.998, 17.4 | 42.8 | 0.976 |
| `q:mean` | 160,431, 0.998, 1.00, 8.9 / 73 | 0.992, 7.3 | 18.3 | 0.911 |
| `q:ref` | 248,792, 0.634, 0.87, 25.8 / 350 | 0.553, 27.8 | 37.7 | 0.861 |

`q:level` buys the same totals as the teacher in smaller, more frequent orders and keeps the same stock; `q:mean` buys
about 10% less with less than half the stock; `q:ref`'s quantities belong to the reference planner, not to the teacher's
plan: it over-asks and a third of its input units are never delivered.

## Run

- Pre-registration `rb_prereg_quantity_checks_v1.json` **c8e24ecc** (frozen at b658f7fa; the plan copy
  `eval/rb_teacher_plan_copy.py`: the pinned `build_plan_invest` source plus five anchored insertions keeping the planned
  asks and production, drift-guarded); run commit c0a28b14; ccx23 179582919 (x86).
- **Timing step on the worker** (the q-arms leave other states than the teacher's): `q:mean` 16.4 s and `q:level` 14.1 s
  on the heaviest T-hard world-episode at full horizon (the teacher's EXP-0167 play there 22.5 s). **Size:** 140 plays,
  3,063 CPU-s, estimate 1.046, guard 1.57. **The hard stop was the in-run `stop_s` (1,148 s, 1.5 × the timed work); the
  outer guard was the allowance (2.5), the watchdog 2.3.** Run 540 s, exit 0, recompute **MATCH**; worker life **0.907**
  vCPU-h → stage 3 (allowance 2.5).
- **Checks, all passed:** the base stack's replays equal their EXP-0164 rows (units, death); the stage-B teacher's and
  R's members' re-plays equal their EXP-0167 `asked` rows (units, death, r_end, held), so the world value plays as
  EXP-0167's class seam and the plan copy is neutral; every check-2 play ran under `asked`; the dataset verifies.

## Events

Every play recorded: dataset **`EXP-0168-quantity`**, 140 episodes, 73 MB, at
`/srv/research/event-data/EXP-0168-rb-quantity-checks/run/events/dataset` (outside git; `verify` MATCH there); manifest
committed: `artifacts/run/events/manifest.json` (sha256 5b0a7c15…).

## Files

`artifacts/run/read/`: `reading.json` (both checks, the buying and stock tables), `rows.jsonl`, `run.json`,
`sizes.json`, `timing.json`, exit markers; `artifacts/run/`: `job.exit`, `stamps`, `host.json`, logs.

## Conclusions

- **The stage-B teacher's edge does not need its batches:** buying up to the plan's three-cycle consumption net of
  stock and inbound keeps the whole edge over R (100.7%, level with the teacher on T-hard), with the same totals in
  smaller orders. Mean buying keeps 15% and the reference rule's quantities none.
- **The student's mean rule runs a thin buffer everywhere** (a third to a half of the base stack's stock in every
  world) and loses units only where the world is tight: within 3% of the base stack on 5 of 6 held-out loaded T
  worlds, 0.83 on calm-082, which shows V's shape (pre-stated label `level_range`, ruling 65).
- **Next (ruling 65):** the labeller is the stage-B teacher with level buying (`q:level`); the student's quantity head
  predicts the level L (the plan's consumption over t … t+2) and its decode subtracts the position (stock and inbound);
  one staged run: reads on V at 12 (the labeller and the base stack under the new rules), round 0 and a closed-loop gate
  on four worlds, then the remaining rounds.
