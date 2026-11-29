# Proposal: add-capacity-slack-read

## Why

On loaded worlds the learned stack (F40 + v15) delivers 60–64% of ordered consumer units and the bar
(k5_rf5 + MWWk) 53–54% (EXP-0139). Nothing measured says why the rest is lost in terms of capacity:

- **The order lifetime is not the main limit.** EXP-0139 doubled the TTL and the learned stack's lost units fell
  by only 4–5%. Of the units that stopped expiring, 25–31% were delivered; the rest moved to "displaced" and
  "no fit". Rescued orders then compete for capacity.
- **The analytic ceiling does not help.** The input-output bound of the atlas (B_lp, EXP-0052) equals scheduled
  demand on 601 of 648 world-episodes. It leaves out lead time, the fund and inventory, so it cannot separate a
  capacity limit from a coordination loss.
- **The cause classifier predates the learned stack.** `eval/supply_trace.py` (EXP-0074, EXP-0087) put the
  hand-written producer's losses on input timing, with capacity at 2.5–6%. It was built for the plain auction.
  The learned stack runs the accept turn (ADR-0062), where an accepted bid can wait without capacity, so those
  classes do not carry over unchanged.
- **No record says how busy capacity is.** The only number is `min_spare_fraction`, an episode minimum of a
  scalar that its own docstring calls overstated.

Unused capacity does not carry over: a producer's capacity is a per-cycle rate. So capacity that sat idle in a
cycle while orders for its products were lost is a loss that some decision could have avoided, and capacity that
was fully used is a limit no routing or buying decision removes. Which of the two holds decides whether the next
step is a policy lever (routing, acceptance, input buying) or capacity itself (restoration, expansion).

The user chose this step on 2026-11-29 ("Учёт загрузки мощностей").

## What Changes

- **A read-only slack observer:** per producer, capacity type and cycle, how much capacity worked, was held by
  a waiting reservation, sat free, or was missing through degradation; and the input stock left over.
- **Slack bounds per episode:** how many of the lost consumer units could have been made with what went unused,
  holding everything that was actually produced fixed. A chain of four bounds assigns every lost unit to one of
  five classes, each tied to one kind of decision: fillable as is, input timing, reservation holds, run-down,
  beyond the installed capacity.
- **A paired read on EXP-0139's worlds at TTL 2:** both stacks replayed with the observer on the locked
  selection; the replay must equal EXP-0139's TTL-2 rows.
- **One pre-registered reading per size and stack:** `coordination`, `capacity` or `mixed`, with the leading
  class named, and the size of the prize (recoverable units against delivered units).
- **Records:** an EXP directory, HISTORY, a DIAGNOSTICS entry for the check.
- **Not in this change:** any training or re-tuning; any change of a policy, the domain, a registry, roster,
  champion or gate file; extending `supply_trace` to the accept turn.

## Capabilities

### New Capabilities
- `capacity-slack-accounting`: how lost units are attributed to unused capacity: what the observer records,
  what a slack bound holds fixed, how the bounds nest into loss classes, and what such a bound may and may not
  be used to claim.

### Modified Capabilities
<!-- none -->

## Impact

- **New code:** `tokenomics/tokenomics/eval/slack_trace.py` (the observer and the bounds),
  `tokenomics/tokenomics/train/m6_slack_read.py` (the read, its readings, recompute), their tests,
  pre-registration `train/registry/m6_prereg_v30.json`.
- **Reused:** `train/m6_ttl_read.py` and `train/m6_indep_read.py` (the locked selection, the job path of both
  arms, segments, the seam that attaches a tracker to both arms' envs), `eval/split_need.py` (the pattern of a
  `produce` wrapper), the atlas's linear-program tooling (scipy through the `lp` extra).
- **Unchanged:** `domain/`, `env/`, every checkpoint, every gate file. No new world is drawn: the read replays
  EXP-0139's selection.
- **Budget:** a tranche of 36 vCPU-h on a Hetzner x86 worker (sizing.md; the estimate is about 19.5), inside the
  user's 100 vCPU-h per day authority.
