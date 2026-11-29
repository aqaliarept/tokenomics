# Design: add-ttl-price-read

## Context

See proposal.md for the motivation. What shapes the approach:

- **The TTL is a world setting.** `Configuration.order_ttl` (default 2, at most 4; task 7.12 of
  add-m4-orderer-redesign). A producer's wait for inputs follows it (task 7.16). A job carries `order_ttl`, and
  the world is rebuilt with it.
- **Earlier reads.** EXP-0075 replayed `entity_planner` with MWWk and round-robin at TTL 2, 3 and 4: +14–15% and
  +21–24% consumer units at 12 producers, with MWWk reading `mixed` because a few more episodes ran down. That
  producer had no buy-ahead; k5_rf5 has it.
- **The stacks.** The learned stack is F40 + v15 turn heads with EXP-0100's orderer
  (`/srv/research/tokenomics/experiments/EXP-0126-m6-turn-imitation-v15/artifacts/models.pt`), played through
  `m6_onpolicy.deployed_policies`. The bar is k5_rf5 + MWWk.
- **Both stacks were built at TTL 2.** The learned stack's inputs include each order's remaining lifetime and
  each reservation's remaining wait (`train/m6_gnn.py`). At TTL 3 and 4 these take values it never saw. The
  bar's buffer size (k = 5) was chosen by a sweep at TTL 2.
- **Machinery to reuse.** `train/m6_indep_read.py` (EXP-0137): fresh world-space draws under an atlas name, the
  reserved-seed skip, the bar-only screen on separate episodes, the selection lock, the arms, the rule with its
  floor and guards, segments and recompute.
- **Costs** (EXP-0137 as run): a learned-stack episode took about 9 s at 12 producers and about 96 s at 42
  (horizon 200); the bar about 1 s and 20 s. The cost at a longer TTL is unmeasured: more orders stay alive.

## Goals / Non-Goals

**Goals:**
- Measure what each stack gains at TTL 3 and 4 over TTL 2 on the same worlds.
- Say whether the learned stack keeps its edge over the bar under those values.
- Show where the lost units go at each TTL.

**Non-Goals:**
- Changing the default TTL, or recommending a value. That is the user's world-design decision.
- Re-tuning the bar's buffer or retraining the learned stack at another TTL.
- A TTL below 2 or above 4 (the domain's limit).

## Decisions

### D1. Arms and values
- Arms: `f40_v15` (the learned stack) and `k5_rf5` (the bar).
- Values: TTL 2, 3 and 4. TTL 2 is played again on these worlds, so every comparison is paired inside the run.
- No reference arms (`f40_def`, `imit`): the question is the rule, not where the stack's gain comes from.

### D2. Worlds
- Fresh Latin-hypercube draws under a new atlas name, `m6-ttl-v1`: pools of 192 at 12 producers and 96 at 42,
  kept until 48 and 24, floors 36 and 16. Reserved seeds as EXP-0137's, plus EXP-0137's own worlds and stages
  and the stages played since.
- **Selection at TTL 2 only**, by the bar on 2 screening episodes (stage `m6-ttl-screen`): measured ρ > 0.28,
  the bar alive, bar fill < 0.95. These are EXP-0137's filters; the selection file is hashed before any reading
  episode is built.
- **Reading episodes:** 2 other episodes per world (stage `m6-ttl-read`), replicates 0 and 1 of the orderer's
  draw key, the **same** episodes and keys at each TTL and in each arm.
- After the read every seed of both stages joins the reserved set.
- **Why select at TTL 2:** the population is "loaded worlds where the bar works today". Selecting on rows of
  another TTL would choose worlds by the very effect being measured.

### D3. Validity
- A world-episode's demand digest and shock digest must be equal across both arms and all three TTLs. The TTL
  must change how long orders live, not what is ordered.
- A job that raises, an observation or action outside its space, or a missing row makes the run `invalid`.
- The TTL-2 gap between the stacks is compared with EXP-0137's (+13.5% at 12, +8.9% at 42) as a consistency
  note, not a gate: the worlds differ.

### D4. Readings, per size
World value = the mean over a world's 2 episodes × 2 replicates. Floor = 3 standard errors over worlds.

1. **Price of the TTL**, per stack and for T = 3 and 4: p(T) = the mean over worlds of units at TTL T minus
   units at TTL 2.
   - `gains`: p(T) > floor. `level`: |p(T)| ≤ floor. `loses`: p(T) < −floor.
   - Reported with it: the same as a share of TTL-2 units, and the fill rate at each TTL.
2. **Edge under the rule**, for T = 3 and 4: g(T) = the mean over worlds of the learned stack's units minus the
   bar's at TTL T, read by EXP-0137's rule (`better` / `parity` / `short`, with the death, run-down and
   starvation guards against the bar at the same TTL).
   - Per size: `holds` if g reads `parity` or `better` at both T; else `erodes`, naming the value and clause.
   - If the size rule cut a T at a size (sizing.md cut 2: TTL 3 at 42 producers), that T's price and edge read
     `cut` there. The size's edge reading is then `erodes` if g reads `short` at the played T, and otherwise
     `undetermined_ttl_cut`: `holds` is never read from one T. No threshold changes.
   - Fewer than 2 worlds at a size: `undefined`. Precedence: `erodes` > `undefined` > `undetermined_ttl_cut` >
     `holds`.
3. **Side effects of the rule**, per stack and T: deaths, run-down share and starvation share against the same
   stack at TTL 2. Reported; EXP-0075 saw more run-down at longer TTL for MWWk.

Reported, never deciding: the lost consumer units per class at each TTL (expired with inputs short, expired
with inputs available, displaced, no fit), holding, per-world tables, and the gain by ρ tercile and regime.

These are the defaults; the pre-registration freezes them. A change before data goes to the director thread.

### D5. What the numbers mean
- p(T) is what the rule gives **without re-tuning**: the learned stack reads lifetimes it never saw, and the
  bar keeps a buffer chosen for TTL 2. A stack rebuilt for the new value could gain more or less. The result
  says so.
- A learned stack that `erodes` is not a failure of M6's result, which is confirmed at TTL 2. It says the stack
  would need retraining after a rule change.

### D6. What each outcome leads to (not tasked)
- **The learned stack `gains` clearly and the edge `holds`:** the TTL is the larger remaining lever. Whether to
  change the world rule is the user's decision; adopting it would need an ADR, new gate inputs, and imitation
  plus RL repeated at the new value.
- **`level`:** today's stacks already recover what a longer TTL gave in EXP-0075. The remaining loss is lead
  time, and the open thread is input buying (the shift test proposed after EXP-0138).
- **The edge `erodes`:** recorded as a property of the learned stack for any later rule change.
- **The edge reads `undetermined_ttl_cut`:** the result says the edge at that size is known at TTL 4 only. It
  licenses nothing more than the TTL-4 reading does.
- **More run-down or deaths at a longer TTL:** reported next to the gain, as part of the price.

### D7. Where things live
- Driver `tokenomics/tokenomics/train/m6_ttl_read.py`, tests `tokenomics/tests/test_m6_ttl_read.py`,
  pre-registration `tokenomics/tokenomics/train/registry/m6_prereg_v29.json`.
- Sizes and the tranche in sizing.md; decisions and the ledger of spend in `notes/`.

## Risks / Trade-offs

- [The learned stack is out of its training range at TTL 3 and 4] → that is part of what is measured; D5 states
  it, and the bar is played beside it at every value.
- [Episodes may cost more at a longer TTL] → the timing seed times TTL 4 at both sizes; sizing.md has the cut
  order.
- [24 worlds at 42 give a wide floor] → the floor is reported; a `level` at 42 is worded "no gain beyond the
  floor".
- [The demand schedule might depend on the TTL in some world] → D3 makes that `invalid`, and task 1.1 checks it
  locally first.
- [A second fresh world set is spent] → EXP-0137's set stays untouched for any later confirmation.

## Open Questions

None. Task 1.1's early checks (digests across TTLs; the learned stack running at TTL 4 without a contract
failure) are reported to the director before the pre-registration if either fails.
