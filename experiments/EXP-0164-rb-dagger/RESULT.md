# EXP-0164: DAgger stage 3b (rebuild ruling 54, plan C; the present teacher labels): valid, **`short`**; every student far below the base stack; the closure undefined (the teacher is level with the base stack on V)

**Plain English.** Stage 3b trains the learned stack (the "student") on the planning teacher's decisions at the states
the student itself reaches (DAgger), starting from stage 1's stack (the "base stack": producer and orderer heads
learned by imitating the hand-written planner, the domain's default accept turn). Round 0 recorded the teacher's labels
on 83 training worlds twice, once with the base stack driving and once with the teacher driving; each later round let
the newest student drive (half its decisions taken by the teacher in round 1, none in round 2), added the new records
and refitted. The pinned question: is the last student better than the base stack on V at 12 producers by more than
the noise, with no guard worse? **No, it is clearly worse:** the final student delivers 2,183 fewer units than the base
stack on V's calm worlds (SE 561) and fewer orders in full, ends with less working capacity, and serves its worst-off
consumer less well; every round's student is short. A second finding: on V at 12 the present teacher is only +1,298
units above the base stack (SE 518, level by 3 SE), so the closure measure (how much of the teacher–base gap a student
closes) is undefined in every round and the pinned rule for a third round could not fire. Why the students lose is not
yet diagnosed.

- **Run:** ccx23 179482370 at 31c8eda5 (pre-registration `rb_prereg_dagger_v1` `eba4e311…`; the labeller `present`
  by EXP-0163's rule), timing on three world-episodes per class (rollouts 19.2 s student-driven, 14.3 s teacher-driven;
  monitors 13.2 s at 12, 90.1 s at 42), measured estimate 8.933 vCPU-h, stop 11,842 s; rounds 0–2 rc 0 in 4,203 s,
  recompute MATCH; worker life **5.080** vCPU-h (stage 3, billed 31.989); GUARD 17. Round 3 not played (closure
  undefined). Rows: `artifacts/run/` (`reading.json`, `fits/s0–s2.json`, `models/`, `monitor/`, `rollout_rows.jsonl`,
  `sizes.json`, `timing.json`); the rollouts' records stayed on the worker.

## The reading (both 12-producer cells decide; each student against the base stack, paired per world)

| student | 12 calm (16) | 12 shocked panel (4 worlds) | guards worse |
|---|---|---|---|
| s0 (round 0's records) | −3,626.8 (SE 380.6) `short` | −4,431.3 (SE 851.8) `short` | working capacity, full orders, worst fill (calm); working capacity, full orders (shocked) |
| s1 (β 0.5) | −4,217.9 (SE 702.7) `short` | −5,835.2 (SE 1,956.7) `parity` | the same, worst fill also in shocked |
| **s2 (β 0, final)** | **−2,183.3 (SE 561.3) `short`** | −3,526.4 (SE 1,303.8) `parity` | calm: working capacity, full orders, worst fill; shocked: working capacity, full orders |

- Reading **`short`** (s2 is short in the calm cell). Full-order share differences per world: −0.36 (calm) / −0.35
  (shocked) for s2, −0.47 to −0.64 for s0 and s1. No deaths in any monitor play.
- **42 cells (reported):** s2 −3,410 (42 calm, `parity`), −10,219 (42 V shocked, `short`); s0 and s1 −9,257 to −18,011.
- **Closure:** undefined in every round. The teacher minus the base stack on V at 12: **+1,297.75 (SE 517.9), `parity`**.
- **The replenish head:** 0 of 302,400 predictions at the upper edge in every round's monitor.

## The fits

| fit | records (producer / orderer) | epochs (played) | held-out: gates, inputs (Huber on u), orderer, epoch 1 → last | trunk max \|h\| |
|---|---|---|---|---|
| s0 | 177,600 / 300,000 | 4 (2) | 0.030 → 0.020; 0.0105 → 0.0096; **1.024 → 1.143** | 16.8 → 20.6 |
| s1 | 266,400 / 300,000 | 8 (8) | 0.026 → 0.012; 0.0159 → 0.0150; **1.080 → 1.154** | 18.7 → 28.3 |
| s2 | 300,000 / 300,000 | 8 (7) | 0.024 → 0.012; 0.0198 → 0.0190; **1.085 → 1.272** | 28.3 → 25.6 |

- No divergence stop (stage 1's or the trunk's). s0's normaliser refit restarted 32 producer columns (product 19,
  input 5, global 3, slot 3, capacity 1, supplier 1) and 8 orderer columns by the capped-fold rule; the replenish head's
  bias 0.125. Held-out clip shares above 5%: none, but s2's `product[10]` at 5.5%.
- **The orderer's held-out loss rises from the first epoch in every fit**, while the gates' and the inputs' fall.

## Conclusions

- **Stage 3b as run does not improve on the base stack; its students are worse** at 12 in both cells, with the
  full-order share, working capacity and worst fill down. The cause is not yet diagnosed (root cause before any next
  step; the discriminating check is a head swap on one V world: s2's producer with the base orderer and the reverse).
- **The present teacher is level with the base stack on V at 12** (+1,298, SE 518): DAgger with this teacher had no
  significant gap to close on V.
