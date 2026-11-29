# Design: add-capacity-slack-read

## Context

See proposal.md for the motivation. What shapes the approach:

- **Capacity is a per-cycle rate.** A producer's `capacities` are never decremented by use; what is not used in a
  cycle is gone. Only reservations hold capacity across cycles, and they are re-validated each cycle
  (`domain/producing_agent.py`). Degradation applies at the end of `produce`; restoration and upgrades take
  effect in the next cycle.
- **Inputs gate execution through stock only.** A composite runs when its inputs are in `inventory` at
  execution. An input delivered in cycle t is first usable in cycle t+1 (deliveries are booked in the order
  loop, after every producer's `produce`). A consumer order is played TTL + 1 cycles.
- **Two production paths.** The bar runs the plain auction. The learned stack runs producer turns
  (`_produce_scheduled`, ADR-0062): an accepted bid that does not fit waits as a *pending* claim that holds no
  capacity; a reservation waiting for inputs does hold capacity.
- **Nothing exposes used capacity.** `available`, `survivors` and `start` are locals of `produce`. The workable
  route is the one `eval/split_need.py` took: wrap each producer's `produce` on the instance, snapshot before,
  read after.
- **Existing tools and their limits.**
  - `eval/split_need.py` (EXP-0066) classified only `no_fit` losses, in one cycle, on the plain auction; it
    subtracts every accepted bid from the leftover, which is wrong when accepted bids can be pending.
  - `eval/supply_trace.py` (EXP-0074) names an input cause per lost unit on the plain auction. It records free
    capacity only before the auction and never used capacity.
  - The routing tracer's `ttl` loss with inputs on hand can, under producer turns, be a pending claim that never
    got capacity.
- **The sample is already played.** EXP-0139 holds the locked selection (48 worlds at 12 producers, 24 at 42;
  `selection.json` SHA-256 `a898dd35…`) and every TTL-2 row of both stacks (`episode_rows.jsonl`,
  `93413026…`). x86 hosts reproduce those rows bit for bit (256 of 256); arm64 does not for the learned stack.
- **Attaching to both arms.** `m6_indep_read._reward_terms` patches the two env builders so a tracker attaches
  to either arm's env without copying a job function; `m6_ttl_read.run` accepts an injected `job_fn`.

## Goals / Non-Goals

**Goals:**
- Say how the installed capacity of each stack's episodes was spent: worked, held, free, missing.
- Say how many lost consumer units could have been made from what went unused, and which kind of decision
  stood in the way.
- Give the size of the prize for coordination levers, in units, before any of them is tried.

**Non-Goals:**
- A ceiling on what any policy could deliver. The bounds hold the realised production fixed.
- Extending `supply_trace` to producer turns, or re-reading its input-cause classes.
- Any training, re-tuning, or change of a policy, the domain, or a gate file.
- New worlds. The read replays EXP-0139's selection at TTL 2.

## Decisions

### D1. Sample and arms
- EXP-0139's locked selection, loaded by hash: 48 worlds at 12 producers, 24 at 42.
- Arms `f40_v15` (the learned stack) and `k5_rf5` (the bar), at TTL 2 only.
- The same 2 episodes × replicates 0 / 1, draw keys and horizons (100 / 200) as EXP-0139: 576 episodes.
- No seed is drawn. The world-episodes are already reserved (source `m6_ttl`).

### D2. Neutrality
- Every replayed row must equal its EXP-0139 TTL-2 row on every field except the timing fields.
- A difference in any row makes the run `invalid`. The observer is read-only, so a difference means the
  observer changed the episode or the host does not reproduce the reference.
- Real runs are x86 only; the host architecture is recorded, and a real run on another architecture refuses.

### D3. What the observer records
Per producer, capacity type and cycle, from a wrapper around that producer's `produce`:
- `cap`: the capacity at production (the snapshot before `produce`; degradation comes at its end), and `max`;
- `worked`: capacity of the bids completed in this cycle, split by order kind (consumer, input, investment);
- `held`: capacity of reservations that hold capacity at the end of `produce` without completing;
- `free` = `cap` − `worked` − `held`; `degraded` = `max` − `cap`;
- whether the producer was in an outage.

Per producer, product and cycle: the stock left right after `produce` (after this cycle's consumption, before
this cycle's deliveries). Per producer: its process sheets and `produces`.

Per consumer order that resolves with units undelivered: product, placement cycle, lost units. Its window is
the cycles the rule allowed it, placement to placement + TTL.

Identities, checked in every row (a miss makes the run `invalid`):
- `worked` + `held` + `free` = `cap`, with `free` ≥ 0, for every producer, type and cycle, on both paths;
- the lost units recorded sum to the routing tracer's lost consumer units of the row.

Pending claims hold no capacity and are not `held`. Capacity of work that failed or was dropped is not
`worked`.

### D4. Slack bounds
A bound answers: with what went unused, and without removing anything that was actually produced, how many of
the lost consumer units could have been made? It is one linear program per episode:
- **Variables:** extra units of product x made by producer j in cycle t, for j declaring x and not in outage.
- **Capacity:** the extra work of a producer in a cycle fits the capacity the bound offers, per type.
- **Stock:** an extra composite needs its inputs. The counterfactual stock (recorded stock, minus the extra use
  so far, plus extra inputs delivered in earlier cycles) is never negative at any producer, product and cycle.
  So nothing that actually ran loses its inputs.
- **Demand:** extra consumer units of a product count only against lost units of that product, in a cycle
  inside the lost order's window.
- **Objective:** the most lost consumer units recovered.

Four bounds differ in what they offer:

| bound | capacity offered | extra inputs |
|---|---|---|
| F_A, as is | free | none: leftover stock only |
| F_B, inputs made ahead | free | may be made at any producer declaring them, usable from the next cycle, by any assembler |
| F_C, holds released | free + held | as F_B |
| F_D, at max capacity | max − worked | as F_B |

They nest: F_A ≤ F_B ≤ F_C ≤ F_D ≤ lost. Every lost unit falls in one class:

| class | units | what stood in the way |
|---|---|---|
| A, fillable as is | F_A | routing and acceptance: free capacity and stock existed in the order's window |
| B, input timing | F_B − F_A | inputs were not there; idle capacity could have made them earlier |
| C, reservation holds | F_C − F_B | capacity blocked by reservations that waited |
| D, below max capacity | F_D − F_C | capacity missing against the maximum: degradation not restored, capacity hits |
| E, beyond installed capacity | lost − F_D | not makeable even at max capacity without giving up a delivered unit |

What every bound relaxes, so each is an upper bound on what was recoverable: hindsight over the whole episode;
orders divisible; extra inputs need no funding and ignore the inventory limit; any assembler can receive them.
So A to D are optimistic and E is a lower bound on the capacity-bound loss. The order of the chain is fixed
here; another order would move units between B, C and D.

Each bound is solved to optimality (scipy HiGHS through the `lp` extra). A bound that does not solve, or a
chain that does not nest within tolerance, makes the run `invalid`.

### D5. Reported use of capacity
Per size and stack, pooled over episodes, as shares of max capacity: worked (by order kind), held, free,
degraded. Split by producer role: *final* (declares a product that consumers order in that world) and
*upstream* (declares none). The same shares over the cycles in which consumer units were lost. Also the
capacity that worked for input units still in stock when the episode ended (work that fed no delivery).
Reported only.

### D6. Readings, per size and stack
Shares are pooled: a class's units over all episodes, divided by all lost units.
1. **Where the loss sits.** coordination share = A + B + C; capacity share = D + E.
   - `coordination` if the coordination share ≥ 0.60; `capacity` if the capacity share ≥ 0.60; else `mixed`.
   - A bootstrap over worlds gives a 95% interval for the deciding share. If it crosses 0.60 the reading
     carries the flag `unstable`.
2. **Leading class.** The largest of the five, if it leads the runner-up by at least 0.10; else `none`.
3. **The prize.** F_A, F_B and F_C as shares of the delivered consumer units. Reported with the reading.

Reported, never deciding: the per-world shares, the shares by regime and ρ tercile, the capacity shares of D5,
and the paired difference between the stacks per class (where the learned stack's lead comes from).

These are the defaults; the pre-registration freezes them. A change before data goes to the director thread.

### D7. What each outcome leads to (not tasked)
- **`coordination`, A leading:** units were lost while a producer had free capacity and stock. The lever is
  routing and the accept turn; F_A is its ceiling.
- **`coordination`, B leading:** input buying is the lever. The shift test proposed after EXP-0138 becomes the
  next proposal, with F_B − F_A as its ceiling.
- **`coordination`, C leading:** reservations hold capacity that does not work (DIAGNOSTICS 36). An acceptance
  study follows.
- **`capacity`, D leading:** restoration. The paired comparison says how much of it RL already took.
- **`capacity`, E leading:** the stack uses what is installed. More units need expansion, a different product
  mix, or other priorities between consumer orders and the producers' own orders (D5 shows how the worked
  capacity divides). Routing and buying have no slack to find on these worlds. The gate path and scale are
  the directions left, and both are the user's call.
- **`mixed` or `unstable`:** reported with the shares; no single lever is named.

A `coordination` reading says slack existed. It does not say a policy can reach it.

### D8. Validity
The run is `invalid` (exit 2), never read from partial rows, on: a neutrality difference; an identity miss; a
bound that is not optimal or a chain that does not nest; a failed job; an observation or action outside its
space; a missing or doubled row; a digest that differs from the reference.

### D9. Size
sizing.md holds the rates, the rule and the cut order. The timing seed measures the cost of an episode with
the observer on and of the four bounds, per size and arm. Replays are never cut: neutrality needs every row.
Cuts reduce only the set of episodes that get bounds.

### D10. Where things live
- `tokenomics/tokenomics/eval/slack_trace.py`: the observer and the bounds. Wrappers sit on instances, in
  `eval/`; `domain/` and `env/` are untouched.
- `tokenomics/tokenomics/train/m6_slack_read.py`: jobs on EXP-0139's selection, segments and resume, timing and
  size, readings, recompute. Pinned to `train/registry/m6_prereg_v30.json`.
- Per episode the recorded trace is saved compressed, with its hash in the row, so a bound can be solved again.
  `--mode recompute` rebuilds `reading.json` from the rows and re-solves the bounds of a registered sample of
  episodes from their traces.
- The result goes to a fresh `experiments/EXP-NNNN-m6-slack-read/`; the check gets a DIAGNOSTICS entry.

## Risks / Trade-offs

- **The linear program is slow at 42 producers** → the timing seed measures it; lost demand is bucketed by
  product and placement cycle (orders in a bucket are interchangeable once divisible); the cut order of
  sizing.md reduces bounds, not replays.
- **The observer misreads the accept turn** → tests cover both production paths on dry episodes with the
  capacity identity; a pending claim must show as neither `worked` nor `held`.
- **Optimistic bounds read as achievable gains** → the result states what each bound relaxes and that A to D
  are upper bounds; D7 keeps every consequence a proposal, not a claim.
- **The chain's order shapes B, C and D** → fixed before data and stated; the coordination / capacity split does
  not depend on the order of B and C, and E does not depend on the order at all.
- **Realised production is held fixed** → the bounds cannot credit a policy that would deliver different units
  with the same capacity. The result says so; a product-mix effect stays unmeasured.
- **Holding stock for later** → extra inputs made ahead ignore the inventory limit, which makes B optimistic.
  The trace keeps the limits, so a later read can tighten it.
