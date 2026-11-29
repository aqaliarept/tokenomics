# Proposal: add-input-timing-split

## Why

EXP-0140 measured where both stacks lose consumer units on EXP-0139's worlds. About half of all lost units are
class B, input timing: the assembler lacked inputs that idle capacity upstream could have made in an earlier
cycle. Capacity itself is mostly idle (48% of max at 12 producers, 60% at 42, for the learned stack), and
routing or acceptance alone could recover only about 1.5% of delivered units. In the typical world the prize
of class B is 0.30 of delivered units at 12 producers and 0.22 at 42, as a hindsight upper bound.

Class B does not say what kind of decision is missing. Its bound lets an input be made in **any** earlier cycle
and ignores the inventory limit. Two very different cases are mixed in it:

- The input could still have been made **after the order appeared**, and arrive within the order's three
  cycles. A producing agent sees the open consumer demand for its products at its decision point
  (`ProductRow.open_demand_qty`), and from the next cycle it knows which orders were routed to it. Such a loss
  is a reactive purchase that was not made or did not get through. No forecast is needed.
- The input had to be made **before the order existed**. Then only stock held ahead or a forecast of demand can
  help, and a policy without hindsight reaches only the predictable part of it. The stock may also not fit the
  inventory limit.

The two cases call for different work: a reactive input-buying policy on today's observations, against a
stock-and-forecast policy (and the planner with dual prices of the literature note). The traces saved by
EXP-0140 hold what the split needs, so no episode has to be played.

The user chose this step on 2026-11-29 ("Разбор времени входов").

## What Changes

- **Four more slack bounds per episode, on EXP-0140's saved traces.** They sit between F_A and F_B and
  restrict when an extra input may be made relative to the lost order's placement, and whether the stock held
  ahead fits the inventory limit.
- **Class B divided into five sub-classes:** bought after routing, bought when the order appeared, reachable
  only with demand visible further upstream, made ahead within the stock limit, made ahead beyond it.
- **One pre-registered reading per size and stack:** `reactive`, `beyond_reactive` or `mixed`, decided by a
  bootstrap interval over worlds, with the prize of each sub-class against delivered units.
- **Reported:** how persistent each world's demand is from one cycle to the next, as a first measure of how
  much of the anticipation part a policy without hindsight could know.
- **Records:** an EXP directory, HISTORY, the outcome in the DIAGNOSTICS entry of the slack check.
- **Not in this change:** any replay, training or re-tuning; any change of a policy, the domain or a gate file;
  the fund as a constraint (the traces do not hold it); any edit of the code that pre-registration v30 pins.

## Capabilities

### New Capabilities
<!-- none -->

### Modified Capabilities
- `capacity-slack-accounting`: adds how one loss class is refined by a chain of tighter bounds on recorded
  traces: the refinement leaves the class total unchanged, reproduces the recorded bounds first, and states
  which information each sub-class would need.

## Impact

- **New code:** `tokenomics/tokenomics/eval/slack_timing.py` (the four programs and the sub-classes),
  `tokenomics/tokenomics/train/m6_input_timing.py` (the read on saved traces, readings, recompute), their
  tests, pre-registration `train/registry/m6_prereg_v31.json`.
- **Reused:** `eval/slack_trace.py` (trace format, buckets, the F_A and F_B programs, the solver), EXP-0140's
  rows and traces, `m6_slack_read`'s segment and reading helpers.
- **Unchanged:** `eval/slack_trace.py` and `train/m6_slack_read.py` as pinned by v30, `domain/`, `env/`, every
  checkpoint, every gate file. No world is drawn and no episode is played.
- **Budget:** a tranche of 15 vCPU-h on a Hetzner x86 worker (sizing.md; the estimate is about 7.5), inside the
  user's 100 vCPU-h per day authority.
