# Design: add-supply-cause-by-ttl

## Context

See proposal.md for the motivation. What shapes the approach:

- **The chain and the calendar.** Every consumer product in EXP-0139's worlds is raw → intermediate → final
  (checked on the traces of EXP-0140). Inputs are usable one cycle after they are made. An order placed in
  cycle a may be delivered up to a + TTL.
- **How inputs are bought today** (`eval/baselines.py`, `plan_producer_command`; the learned input-buying head
  imitates it). The target stock of an input is max(3, pressure + blocked + k cycles of recent use):
  - *pressure* is the open consumer demand for the buyer's products times the recipe. It is non-zero only for
    an assembler of final products.
  - *blocked* is what the buyer's waiting reservations still need. A maker of intermediates learns of demand
    only this way, one cycle after the order for the intermediate was routed to it.
- **So the reactive chain needs four cycles:** the assembler buys the intermediate in a; its maker reserves in a
  and buys raw in a + 1; raw is made in a + 1, the intermediate in a + 2, the final unit in a + 3. It cannot
  fit TTL 2. It fits TTL 3 with no slack and TTL 4 with one cycle of slack.
- **What EXP-0139 measured without rebuilding the stacks.** At 12 producers the learned stack gained +73.9
  units (about 2%) at TTL 3 and +78.5 at TTL 4; the bar +129.9 and +168.2. Lost units moved from expiry to
  "displaced" and "no fit", and the investment rejection rate rose. At 42 producers the gains were `level`.
- **The cause classifier exists.** `eval/supply_trace.py` (`SupplyObserver`, EXP-0074) refines the routing
  tracer's reason of every lost consumer unit into classes: (a) capacity-short, (b1) input not ordered, (b2)
  input ordered but not delivered, with its own cause (late, short, lost upstream by reason, unfunded, open),
  (b3) nothing upstream could make it, (b4) contention for stock, (c) outbid, (d) outage. Its classes must sum
  to the tracer's per reason. It supports a TTL sweep and was read at TTL 2 to 4 for `entity_planner` only
  (EXP-0075), at TTL 2 for the buy-ahead producers (EXP-0087, EXP-0115).
- **Paths.** The observer was built for the plain auction and has been attached to learned producers on that
  path (`train/m6_restore_probe.py`). The deployed stack runs producer turns with learned turn heads, where an
  accepted bid may wait without capacity; the observer is not validated there.
- **Which learned arm.** In EXP-0137 the learned producer with default turns (`f40_def`) carried +434 of the
  deployed stack's +479 units over the bar at 12 producers, and +2,285 of +2,786 at 42. The default turn
  policies reproduce the auction and the funding order.
- **Reference rows.** EXP-0139 holds the bar's and the deployed stack's rows at TTL 2, 3 and 4 on the locked
  selection. It holds none for `f40_def`.

## Goals / Non-Goals

**Goals:**
- Name, for each stack, the cause that carries the lost consumer units when the calendar allows the chain
  (TTL 3), and what changes between TTL 2, 3 and 4.
- Time each step of the chain against the minimum the calendar allows.
- Give the evidence an observation change would need before it is designed.

**Non-Goals:**
- Changing what agents observe, or testing any fix.
- Rebuilding or re-tuning a stack for TTL 3 or 4.
- A read at 42 producers as deciding evidence: EXP-0139 could not tell its TTL gains from zero there.
- Extending the supply observer's classes. If it is not consistent on an arm, that arm is not read.

## Decisions

### D1. Sample, arms and values
- EXP-0139's locked selection at 12 producers: 48 worlds, 2 episodes × replicates 0 / 1, horizon 100, the same
  draw keys. TTL 2, 3 and 4.
- Arms:
  - `k5_rf5`, the bar (required);
  - `f40_def`, the learned producer and orderer with default turns (required);
  - `f40_v15`, the deployed stack with learned turn heads (read only if D3's checks hold on it).
- 42 producers are **reported only**: replicate 0, TTL 2 and 3, arms `k5_rf5` and `f40_def`. This is the first
  thing sizing.md cuts.
- No world is drawn.

### D2. What is recorded
- **Cause classes** of every lost consumer unit, as `SupplyObserver` defines them, with (b2)'s sub-causes.
- **Per producer and cycle:** capacity ratio, input stock, inbound units, the fund granted to its new orders,
  replenishment units placed, delivered and rejected (the observer's `producer_cycles` table).
- **Chain timing**, from the orders the observer registers and the cycle results:
  - consumer orders: cycles from placement until a producer first holds the order (accepted, reserved or
    completed), and until completion or loss;
  - input orders, by recipe level (intermediate, raw): cycles from placement to funding, to the first
    acceptance by a supplier, and to delivery; the shares never funded and never accepted;
  - per lost consumer unit of class (b2): the cycle its missing input was ordered, counted from the cycle the
    assembler first held the order, and the cycle the input arrived against the order's last cycle.
- The minimum the calendar allows is stated next to each lag: 0 cycles to be held, 0 to funding, 0 to
  acceptance, delivery in the cycle of making, use one cycle later.

### D3. Checks
- **Neutrality.** `k5_rf5` and `f40_v15` rows equal EXP-0139's rows at the same TTL on every field except
  timing and the observer's own fields. `f40_def` rows equal the same job played without the observer.
- **Consistency.** For every row and traced loss reason, the classes sum to the routing tracer's lost consumer
  units, and the observer's check counters are zero.
- **Arm-level outcome.** A required arm that fails a check makes the run `invalid` (exit 2). `f40_v15` failing
  consistency is reported as not read, with the failing check; its neutrality failure makes the run `invalid`,
  since that would mean the observer changed the episode.
- A failed job, an observation or action outside its space, a missing or doubled row: `invalid`.
- Real runs are x86 only, as in EXP-0139 and EXP-0140.

### D4. Readings, at 12 producers, per arm that is read
1. **The cause at TTL 3.** Shares of lost consumer units by top-level class (a, b1, b2, b3, b4, c, d, and
   declined where turns are learned), pooled over episodes, with a bootstrap over worlds.
   - A class is `leading` if it has the largest share in at least 90% of the bootstrap draws and its pooled
     share leads the runner-up's by at least 0.10.
   - Otherwise the reading is `no_single_cause`, and the two largest classes are named.
   - Within (b2), the largest sub-cause is named the same way and reported.
2. **What a longer TTL changes.** Per class, the paired change in lost units per episode from TTL 2 to 3 and
   from 3 to 4, mean over worlds, floor 3 standard errors: `falls`, `level` or `rises`.

Reported, never deciding: the chain timing tables; the delivered units and fill rates against EXP-0139's; the
distance of `f40_def` from `f40_v15` per TTL; the 42-producer tables; the per-world tables.

These are the defaults; the pre-registration freezes them. A change before data goes to the director thread.

### D5. What each outcome leads to (not tasked)
- **(b1) leading at TTL 3:** the input was never ordered. The buying rule does not react even with time; the
  lever is the input-buying head, on today's observations.
- **(b2) leading, late or lost upstream at its TTL:** the chain starts and runs slower than the calendar. The
  timing table names the slow step.
  - If it is the raw order placed one cycle after the intermediate's maker reserved, the lag is the one that
    passing demand up the recipe would remove. This is the evidence for the observation change (an ADR, the
    user's call).
  - If it is funding, the lever is the fund and the fund turn.
  - If it is acceptance upstream, the lever is capacity held by reservations and the accept turn.
- **(a) or (c) leading:** the consumer order was not held by an assembler in time, or was outbid. With a
  longer TTL more reservations wait and hold capacity. The lever is acceptance and how long reservations hold;
  an observation change would not help.
- **(b4) leading:** inputs arrive and another waiting assembly takes them. The lever is the priority among
  waiting reservations.
- **`no_single_cause`:** the two largest classes and the timing table are reported; no lever is named.

Every outcome names a candidate. No fix is tested here.

### D6. Size
sizing.md holds the estimate, the machine and the cut order. Timing, size and the read run on one worker.

### D7. Where things live
- `tokenomics/tokenomics/train/m6_supply_ttl.py`: jobs on EXP-0139's selection, the observer attached through
  the env-builder seam, segments and resume, timing and size, readings, recompute. Pinned to
  `train/registry/m6_prereg_v32.json`.
- Chain timing: derived from `SupplyObserver`'s registry where it holds the events; otherwise a read-only
  recorder in a new module under `tokenomics/tokenomics/eval/`. Nothing pinned by an earlier pre-registration
  is edited.
- The result goes to a fresh `experiments/EXP-NNNN-m6-supply-ttl/`; the check gets a DIAGNOSTICS entry.

## Risks / Trade-offs

- **The observer is not consistent under learned turn heads** → `f40_v15` is optional by design; `f40_def`
  carries most of the learned lead and runs default turns. Task 1.1 tests the observer on both production
  paths before anything is frozen.
- **`f40_def` under default turns may still break the observer's assumptions** → the same early test; if it
  fails, the arm is played on the plain auction path and shown equal to the default-turns rows on recorded
  episodes, or the question comes to the director.
- **Last-reason attribution hides the first failure** → the classes say why the order's last bid failed, not
  where the chain first slipped. The chain timing table is there for that, and D5 reads the two together.
- **Stock is fungible** → an input order cannot be tied to one consumer order. The timing of (b2) units uses the
  observer's own link (the buyer's live input orders in the reservation's window); the result states it.
- **The stacks were built at TTL 2** → a cause at TTL 3 may be a habit of a TTL-2 stack, not a property of the
  world. The result says so; rebuilding at TTL 3 is outside this change.
- **Hidden state** → the classes read outages and other producers' stock. They are diagnostics only.
