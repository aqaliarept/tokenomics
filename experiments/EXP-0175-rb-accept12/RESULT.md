# EXP-0175: the stock-net rule at 12 (rebuild ruling 77, item 3): valid; `accept_at_12` (parity against `s2` in both cells, no death)

**Plain English.** The students will next learn the accept turn, the producer's decision which routed orders to take,
from EXP-0174's stock-net rule: decline an order that needs inputs when the supplier's stock, net of the inputs it has
already promised, cannot cover it. At 42 producers that rule lifted the student by about a tenth. Before teaching it at
12 too, this step asked whether the rule costs the 12-producer student anything. It played `s2` (the best student at
12) on the 28 V-12 world-episodes with the rule as its accept turn, against `s2`'s recorded rows from the same play path.
Pre-stated: **`accept_at_12`** when the rule is not behind `s2` by the 3 SE floor (paired per world) in either cell
(V calm, the shocked panel) and no play dies; else `accept_at_42_only`. **It is `accept_at_12`:** parity in both cells,
no death, no guard worse. The rule costs a little at 12, within the floor: 0.990 of `s2`'s units pooled on calm, 0.972 on
the shocked panel, and it removes every accepted-then-failed bid (2,729 under `s2`). So the accept head is taught at 12
and 42.

## Results

**Deciding** (`rb_dagger.paired`, `stocknet` minus `s2`'s recorded rows, per world):

| cell | worlds | mean units difference | SE | label | guards worse | deaths |
|---|---|---|---|---|---|---|
| V calm | 16 | −82.8 | 85.0 | parity | none | 0 |
| shocked panel | 4 | −419.4 | 386.0 | parity | none | 0 |

- Pooled units: calm 127,822 against `s2`'s 129,146 (**0.990**), shocked 177,995 against 183,028 (**0.972**).
- By world-episode 0.93–1.05 of `s2` but one: `dev-ws_loaded-12-shocked-00` episode 1211699923 at **0.839** (orders
  in full 0.66 against `s2`'s 0.96); calm-078 0.926 (orders in full 0.81 against 0.97); calm-110 1.053. Against R
  0.90–1.33 (25 of 28 above 1).
- Neutrality: `own` on calm-020 equals `s2`'s recorded row (7,004 units, no death).

**The rule at 12** (`accept_rule`, `accept_rule_by_tier.sql`, checked equal to the rows): it declines 13.9% of the final
tier's default-accepted bids (21,589 of 155,406; 57,853 units) and 7.8% of the intermediate tier's (10,979 of 140,674;
204,020 units); raw producers are never declined. At 42 it declined 36–68% at the intermediate tier (EXP-0174).
**Accepted-then-failed bids** (`failed_ttl_inputs.sql`): none under the rule; `s2` had 2,729 on the same 28
world-episodes (amendment 2's dataset, verified against its manifest), of which 827 with the inputs neither held nor
inbound (`missing`).

**The learned head's parallel stock input** (`accept_parallel`, `accept_parallel_by_tier.sql`, checked equal to the
rows; the superviser's settlement of ruling 77's composition question): the per-bid decision from stock net of the held
claims and of every higher-priced composite the default accepts differs from the rule's sequential decision on
**0.39%** of the final tier's default-accepted composites (606 of 155,406) and **0.40%** of the intermediate tier's
(559 of 140,674): well under the 0.05 line. It declines more than the rule, never less (by construction).

**Accept slots at 12:** at most 72 bids in a producer-cycle; 19 of 33,600 accept turns had more than the 64 slots (the
bids beyond are declined by the domain under either arm).

## Run

- Pre-registration `rb_prereg_accept12_v1` **f92165af** (frozen at 6aa7b50c after one review round: the dataset name
  set inside `own_state_heads`, a55d81e1's fix, EXP-0174 confirmed unaffected); run commit 18a09121; ccx13 179677327
  (AMD EPYC-Milan), launched in the foreground, alive check passed (guard, watchdog, state file).
- Size: 29 plays at `s2`'s measured V-12 seconds × 1.077 + the recording: estimate 0.310, guard 0.465, stop 619 s; GUARD
  0.6. Run 290 s, rc 0, recompute **MATCH**; worker life **0.292** → RB-2, ruling 77's step. Its freeze's ledger worker
  (ccx23 179676441): 0.299 → RB-2's reserve.
- Validity: every planned row; digests equal to `s2`'s rows; `own` equal; every episode in the dataset (named
  `EXP-0175-accept12`); both driver-table checks equal; amendment 2's dataset verifies; the dataset verifies; the shortest
  play replayed exact.

## Events

Dataset **`EXP-0175-accept12`** at `/srv/research/event-data/EXP-0175-rb-accept12/run/read/events/dataset` (20 MB,
outside git), with the driver tables `accept_rule` (schema version 3) and `accept_parallel` (version 4,
`eval/events/driver_schema_v4.sql`); verify MATCH. Manifest `artifacts/run/events/manifest.json` (sha256 ea5048a8…). The
dataset's `arm` reads `s2:acc:exp` for both arms: split them by episode id or `episodes.job_key`.

## Files

- `artifacts/run/read/`: `reading.json`, `rows.jsonl`, the plan and size, exit markers; `artifacts/run/`: stamps,
  host, logs.

## Conclusions

- **`accept_at_12`:** the stock-net rule does not set `s2` back at 12 by the pre-stated floor (calm 0.990, shocked 0.972
  pooled, no death, no guard worse). The accept head is taught at 12 and 42 (ruling 77).
- **It removes the accepted-then-failed loss at 12 as at 42,** at a small cost in units that the floor does not resolve;
  the shocked panel's one episode at 0.84 is the largest single loss.
- **The parallel input agrees with the rule on 99.6% of the default-accepted composites (2.7% of its own declines differ):** the head's own-state input as
  settled stands for round C (the 42 measure comes with round C's driver).
- **Next:** round C (ruling 77 item 4), built on this result.
