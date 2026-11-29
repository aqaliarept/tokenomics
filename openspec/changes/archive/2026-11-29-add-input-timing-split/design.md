# Design: add-input-timing-split

## Context

See proposal.md for the motivation. What shapes the approach:

- **The cycle's order of events** (`env/aec_env.py`, `domain/system.py`). Consumer orders for cycle a are placed
  when the cycle starts. Then each producing agent decides (input purchases, gates). Then the fund is
  distributed, orders are routed, the accept turn runs, and every producer produces. Inputs delivered in a
  cycle are booked after production, so they are usable from the next cycle. A consumer order placed at a may
  be delivered in a, a + 1 or a + 2 (TTL 2).
- **What a producing agent knows, and when.**
  - At its decision in cycle a it sees the system-wide open consumer demand per product it declares
    (`ProductRow.open_demand_qty`; "consumer orders exist before routing", `domain/producer_view.py`). It does
    not know yet which producer the order will be routed to.
  - From its decision in cycle a + 1 it knows the orders routed to it in a (its reservations and claims).
- **So a reactive purchase has two forms.**
  - Decided in cycle a from open demand: the input is made in a, usable in a + 1 or a + 2. Only the assembler
    sees that demand. The producer of an input of the input does not: open demand shows only for products a
    producer declares and, as pressure, for its direct inputs (task 1.1, notes/1.1.md). So a two-level chain
    inside the window (an input of the input made in a, the input in a + 1, the assembly in a + 2) fits the
    calendar but not today's observations.
  - Decided in cycle a + 1 after routing: the input is made in a + 1 and the assembly must run in a + 2, the
    order's last cycle.
- **EXP-0140's material.** 576 rows with a trace per episode (`slack-trace-v1`, hash in the row). The trace
  holds capacity per producer, type and cycle, the stock after production, the inventory limit per producer and
  cycle, deliveries, the lost consumer orders with their placement cycle, and the consumer demand per product
  and placement cycle. F_A and F_B are recorded for every episode at 12 producers (384) and for replicate 0 at
  42 (96).
- **Costs as run** (EXP-0140, ccx33): the four bounds took about 1 s per episode at 12 producers and 55 to 59 s
  on average at 42 (up to 346 s in the largest world). F_B alone averaged 15 to 17 s at 42.
- **v30 pins `eval/slack_trace.py`.** Editing its fingerprinted functions or constants would void EXP-0140's
  recompute. New programs therefore live in a new module.

## Goals / Non-Goals

**Goals:**
- Divide class B by when the missing input would have had to be made, relative to the order.
- Say how much of the anticipation part fits the inventory limit.
- Give each part's prize against delivered units, and a first measure of how predictable demand is.

**Non-Goals:**
- Any replay or new world. The read runs on saved traces only.
- A split of classes A, C, D or E.
- The fund as a constraint: the traces do not record it, so every bound stays optimistic there.
- A policy, a planner with free decisions, or any training.

## Decisions

### D1. Sample
- EXP-0140's rows and traces, loaded by hash (`episode_rows.jsonl` SHA-256 `51765f86…`, each trace by the hash in
  its row).
- The bound set is EXP-0140's: every episode at 12 producers (384) and replicate 0 at 42 producers (96).
- No episode is played and no seed is drawn.

### D2. The timing chain
Every bound offers free capacity only, as F_A and F_B do, holds the realised production fixed, and counts
extra consumer units only against lost units of the same product inside the lost order's window. For a lost
order placed in cycle a:

| bound | when an extra input may be made | stock held ahead |
|---|---|---|
| F_A (recorded) | never: leftover stock only | n/a |
| F_R1, bought after routing | a direct input of the lost product, in cycle a + 1 only | within the inventory limit |
| F_R, bought when the order appeared | a direct input of the lost product, in cycle a or a + 1; deeper inputs from leftover stock only | within the inventory limit |
| F_RX, with demand visible upstream | in cycle a or a + 1, at every level of the recipe | within the inventory limit |
| F_L, made ahead within the stock limit | in any earlier cycle | within the inventory limit |
| F_B (recorded) | in any earlier cycle | unlimited |

- "Within the inventory limit": at every producer and cycle the recorded stock plus the extra inputs held there
  does not exceed that producer's recorded inventory limit.
- **Inventory limit row:** stock after the cycle's deliveries (stock after production plus the recorded
  deliveries) plus the extra inputs held, against the limit recorded for that cycle. A limit of 0 means no
  limit, as in the domain. Recorded stock already over the limit leaves no room; such cases are reported. This
  is looser than the domain's decision-time rule, which also counts inbound orders the trace does not hold.
- **The tie, in F_R1, F_R and F_RX:** an extra input made for one order may not serve an order placed later than
  the input was made, and may not replace leftover stock that a later realised assembly needed. So "use the
  stock now and buy its replacement" counts as made ahead (B3), not as reactive. This undercounts the reactive
  side; the result says so.
- They nest: F_A ≤ F_R1 ≤ F_R ≤ F_RX ≤ F_L ≤ F_B.

Class B (F_B − F_A) divides into five sub-classes:

| sub-class | units | what would have been needed |
|---|---|---|
| B1, bought after routing | F_R1 − F_A | a purchase decided once the order was routed to the assembler; today's reservation-driven buying |
| B2, bought when the order appeared | F_R − F_R1 | a purchase by the assembler in the order's first cycle, from the open demand it sees, before routing |
| B2x, with demand visible upstream | F_RX − F_R | the same, plus a deeper input made in the order's first cycle by a producer that cannot see the demand today |
| B3, made ahead within the stock limit | F_L − F_RX | stock held before the order existed: a buffer or a forecast |
| B4, made ahead beyond the stock limit | F_B − F_L | the same, and more room for stock |

B1 and B2 are *reactive under today's observations*: the order exists and the buyer can see it when the
purchase is decided. B2x needs an observation the upstream producer does not have. B3 and B4 are
*anticipation*. B1 and B2 are counted conservatively on two sides: deeper inputs are excluded, and the
stock-and-replace swap is excluded.

Relaxations, so each bound stays an upper bound: hindsight over the whole episode; orders divisible; extra
inputs need no funding; any declaring producer may assemble, and any declaring producer may make the input,
whichever producer the order or the purchase was really routed to.

### D3. Checks before any reading
- Every trace's hash equals the one in its row.
- F_A and F_B solved again from the trace equal EXP-0140's recorded values within the registered tolerance.
- Every bound is optimal and the chain nests within tolerance.
- The five sub-classes sum to the episode's recorded class B.

A miss makes the run `invalid` (exit 2); no reading is given from partial rows.

### D4. Readings, per size and stack
Shares are pooled over the bounded episodes: sub-class units divided by all class B units.

**A structural fact found before the freeze (task 1.2's early check, then checked on every world's recipes).**
In all 72 worlds every consumer product is a three-step chain: raw, intermediate, final. With TTL 2 and inputs
usable one cycle after they are made, a final unit without stock needs the raw input made in the order's first
cycle, the intermediate in its second and the assembly in its third. Only the assembler sees the demand in the
first cycle. So the share that is reactive under today's observations, (B1 + B2) / B, is near zero by the
recipes and the TTL, whatever the policy. It is reported and cannot be the deciding line.

1. **Inside the order's window or made ahead.** w = (B1 + B2 + B2x) / B: the missing inputs could all have been
   made after the order appeared. A 95% bootstrap interval over worlds.
   - `within_window` if the interval's lower end is above 0.5.
   - `made_ahead` if its upper end is below 0.5.
   - `mixed` otherwise.
   - `undefined` with fewer than 2 worlds or no class B unit.
2. **Leading sub-class:** the largest of the five if it leads the runner-up by at least 0.10, else `none`.
3. **Prizes**, reported with the reading: F_R1 − F_A, F_R − F_A, F_RX − F_A and F_L − F_A as shares of
   delivered units.

Why an interval rule and not EXP-0140's point threshold: there a few heavy worlds flagged every cell
`unstable`, and the registered branch then named no lever. Here the interval decides directly.

Reported, never deciding:
- r = (B1 + B2) / B, the share reactive under today's observations, with the structural fact above;
- per size, the recipe depth of the consumer products, from the traces' process sheets;
- the shares with every world weighted equally, and the per-world table;
- the shares by regime and ρ tercile;
- the paired difference between the stacks per sub-class;
- **demand persistence** per world: over all cycles and products, the share of a cycle's consumer demand that
  the previous cycle's demand for the same product already covered (sum of the smaller of the two, over the
  sum of the cycle's demand), from the trace's demand table; and its correlation with the world's made-ahead
  share (B3 + B4) / B.

These are the defaults; the pre-registration freezes them. A change before data goes to the director thread.

### D5. What each outcome leads to (not tasked)
- **`within_window`, B2x leading:** the inputs could have been made after the order appeared, but only if the
  whole chain started in the order's first cycle, and the upstream producers cannot see the demand then. Two
  candidates follow, neither a claim:
  - an observation change that passes open demand up the recipe (the demand each product inherits from the
    final products it goes into). That is an observation design decision with an ADR, the user's call, and the
    stacks would have to be rebuilt on it;
  - a read of why the chain does not run when the calendar allows it. At TTL 3 the same chain fits today's
    observations, and the unrebuilt stacks gained only about 2% (EXP-0139). Visibility alone may not be enough.
- **`within_window`, B1 or B2 leading:** a reactive purchase on today's observations would have been enough.
  The lever is the learned input-buying head; F_R − F_A is its ceiling.
- **`made_ahead`, B3 leading:** stock ahead of demand. Demand persistence says how much a policy without
  hindsight could know. The next proposal is the planner with dual prices
  (`/srv/research/tokenomics/docs/research/exo-mdp-literature-note.md`).
- **B4 leading:** the inventory limit binds; the expansion gate for stock is the lever.
- **`mixed`:** the shares and prizes are reported, and the larger prize is named as the first candidate.

Every prize is a hindsight upper bound. A reading says which kind of decision the loss sits behind, not that a
policy will recover it.

### D6. Size
sizing.md holds the estimate, the machine and the rule. The timing step and the read may share one worker: the
size check is arithmetic and runs on the worker.

### D7. Where things live
- `tokenomics/tokenomics/eval/slack_timing.py`: the three programs and the sub-classes. It imports
  `eval/slack_trace.py` and edits nothing that v30 fingerprints.
- `tokenomics/tokenomics/train/m6_input_timing.py`: the read on saved traces, segments and resume, timing and
  size, readings, recompute. Pinned to `train/registry/m6_prereg_v31.json`.
- The result goes to a fresh `experiments/EXP-NNNN-m6-input-timing/`; the DIAGNOSTICS entry of the slack check
  (41) gets this split as a follow-up check with its outcome.

## Risks / Trade-offs

- **The tied programs are larger than F_B** → inputs are tied to the order's placement cycle, which adds an
  index but removes the long carry of stock over time; the timing step measures the cost, and sizing.md's cut
  reduces the 42-producer set only.
- **"Reactive" is still optimistic** → the bound may assemble at any declaring producer and buy from any
  declaring producer, with no funding limit. B1 and B2 are upper bounds on what a reactive policy could
  recover; the result says so.
- **The line between B2 and B3 depends on the information flow** → it is drawn at the order's placement cycle
  because that is when open demand becomes visible to producers. The design states it, and task 1.1 confirms
  it in the code with references.
- **Demand persistence is a crude measure of predictability** → it is reported, never deciding, and only
  frames how much of B3 a simple forecast could know.
- **Editing v30-pinned code by accident** → the new module imports and never edits; a test checks that
  `m6_slack_read`'s pre-registration still matches its pin.
