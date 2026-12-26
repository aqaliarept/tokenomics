# Design: the second champion iteration

## D1. The decision (the user, 2026-12-20)

A second iteration on the present worlds and world rules. The next stack is to surpass `s7` and the labeller by
learning; the method is asked separately (D3). The alternatives put to the user were the next world step of the
roadmap (a closed economy) and a wider read of `s7` across the world space without retraining.

## D2. The headroom map of the champion (first, whatever the method)

**Question.** Where does `s7` leave room after the warm-up, how much, and what loses the units there?

**Sample** (set v4's rule values, W = 30, horizon 100, one episode a world; fresh streams):
- the world space at 12 producers: `world_space.sample_worlds` under atlas `champion2-map`, 256 worlds, ADR-0057's
  lever ranges, as EXP-0186;
- the `ws_heavy` region: 96 worlds at 12 and 32 at 42 from its region sampler, as EXP-0187.
Every world and episode seed is reserved as a new source in the newest tier (`champion2_map`); a seed another
source holds refuses the run. These worlds are neither training nor gate worlds until a later ruling says so.

**Plays** (the gate's job runner, rows in the gate's format with the after-warm-up cells):
- `s7` (the champion record's checkpoints) on every world, recorded;
- the five members U4 and `k5_rf5x` × `random`, as in the probe, for the best hand-written reference;
- the labeller on a seeded subset of the worlds where `s7` fills under 0.95 after the warm-up: at most 16 at 12
  and 8 at 42.

**Per world, by `s7`'s fill after the warm-up:** `full` (0.98 or more), `near` (0.95 to under 0.98), `room` (under
0.95), `dead`. Reported beside it: its units over the best of the six members.

**From the events, on the `room` worlds** (the committed queries `thin_stock_*.sql`, `lost_by_reason.sql`,
`fill_by_placement_v2.sql`; a new query is committed if one is missing): the lost consumer units by the last
failing reason; the input orders by buyer tier and reason; capacity asked against capacity held by tier; the
producer-cycles the inventory limit cut.

**Readings, stated before the play.**
- `room_exists` at a size when at least 10% of its sampled worlds are `room`; else `room_thin`.
- The map: the `room` share by tercile of each lever (load, capacity scale, choice, heterogeneity, pattern,
  shocks); reported.
- `leading_loss`: the reason group with the largest pooled share of the lost units on the `room` worlds when it
  leads the next by 0.10 or more, else `none`.
- The labeller on its subset: `labeller_ahead` when `s7`'s units over the labeller's average under 0.97, else
  `labeller_level`. It says how much of the room an imitation of the present teacher could still take.

**What follows.**
- `room_exists`: the iteration's training and gate worlds are drawn from the region the map names; what the gate's
  worlds contain is the user's decision and is brought with the map.
- `room_thin` at both sizes: the present worlds leave too little above the champion to show a second iteration;
  the options (a harder region, the start from empty stock, 120 producers, the next world step) go to the user.

**Size.** Priced by the superviser from EXP-0186 / EXP-0187 and EXP-0195's seconds: 13.7 vCPU-h on a ccx33, the
labeller's plays at 42 setting the wall. **The line is 20** (raised from 15 by the director, 2026-12-26: the
margin was one long labeller play, and a stop there would cost a round trip worth more than the six vCPU-h).

**Settled on the implementer's questions before the freeze (2026-12-26).**
- The labeller's subset, the `leading_loss` rule, the lever tables, the classes and the event tables (a) to (c)
  as the implementer proposed.
- **`room_exists` is decided per sample, not on the pooled worlds:** a size reads `room_exists` when one of its
  samples has at least 10% `room` worlds (the world-space sample and the `ws_heavy` sample are drawn by different
  rules, and a pooled share would hide a region where room is common). Both shares are reported; a `dead` world
  counts in the denominator and is not `room`.
- **`labeller_ahead` is decided by the equal-weight mean of the per-world ratios** (the gate's arithmetic); the
  pooled ratio is reported.
- **Inventory-limit cuts (a new query, `champion2_limit_cuts.sql`):** a producer-cycle counts as cut by the limit
  only when the headroom explains it (the placed input units at most the headroom of limit minus held minus
  inbound, and the wanted units of `decision_intent` above it); a cycle where placed is under wanted for another
  reason is reported apart.
- **Rules and slots: `V4_HEAVY_RULES` on both samples** (256 / 96 / 96 at 12, 2,048 / 128 / 96 at 42): set v4 plays
  them on every world and `s7` was judged under them.
- **Recording:** `s7`'s plays and the labeller's; the five members unrecorded (they are a reference, and the disk
  holds 12 GB), named in the record.

**The read of the map (the director, 2026-12-26; EXP-0197, valid, recompute MATCH, 4.424 vCPU-h).** Re-derived
from `rows.jsonl` and `members.jsonl`, the classes equal to the record:

| sample | worlds | full | near | room | dead | room share |
|---|---:|---:|---:|---:|---:|---:|
| world space, 12 | 256 | 208 | 20 | 27 | 1 | 0.105 |
| `ws_heavy`, 12 | 96 | 75 | 10 | 11 | 0 | 0.115 |
| `ws_heavy`, 42 | 32 | 29 | 2 | 1 | 0 | 0.031 |

`room_exists` at 12 (both samples, just over the line), `room_thin` at 42. On the `room` worlds at 12 `s7` fills a
median 0.876; `labeller_ahead` at 0.924 on 16 worlds. 86% of every unit `s7` loses at 12 sits in the 38 `room`
worlds.

**The `room` worlds are two different things** (the record's median of `s7` over the best member, 1.015, hides it):
- **25 hard worlds** (median load 19.8): the best of the six hand-written members fills a median 0.64, `s7` 0.88.
  `s7` is far ahead and there is room above everyone. Thirteen of them have `burst` demand.
- **13 worlds where a hand-written member beats `s7` by more than 5%, and one world where `s7` dies** (14 of 352;
  13 of the 256 world-space worlds, 5%). The member, almost always `k5_rf5x_nocap` × `makeable_split`, fills 1.00
  on ten of them; `s7` fills 0.59 to 0.95. They are light to moderate worlds (median load 4.8) with low capacity
  (median scale 0.40) and thin choice (`sparse_f2` on 10 of 14), under every demand pattern. The dead world
  (`ws-champion2-map-12-0229`) has a load of 0.73.
- **From the events on those worlds** (`/srv/research/scratch/pv183/map_behind.py`, twelve worlds, orders after
  the warm-up): 14.5% of consumer units are lost, 12.3% declined for want of inputs; **59.8% of the input units
  ordered are lost, 44.5% as `no_fit`**; the raw tier is asked for 204 to 284 units of capacity a cycle and holds
  92 to 99, while the final tier is asked for a quarter of what it holds. The composite tiers ask upstream for two
  to three times what the raw tier can make, in sub-orders that do not fit.
- **Reading, a trace and not yet an ablation:** where a supplier cannot fill an ask at once, each tier's floor
  (twice the peak of what was asked of it) is computed on asks that are themselves inflated by the tier below, and
  the unfilled gap is asked again every cycle. The asks grow up the chain and stop fitting. The member's router
  sizes every sub-order to what the supplier can make. Whether the floor of `s7` causes this, or `s6` has it too,
  is not known: the map did not play `s6`.

**What follows.**
- **A check before anything is built on it (EXP-0198, play only, cheap):** the four arms of the buffer check
  (`own` = `s6`, `buf:peak`, `buf:peak:final`, `buf:peak:mid`) and `s7` on the fourteen worlds, recorded. Stated
  before the play: `floor_caused` when `s6` is within 0.05 of the best member on at least ten of the thirteen
  worlds that `s7` survives; `inherited` when `s6` is more than 0.05 behind on at least ten; else `mixed`. The dead
  world is read apart (which arm dies, and what runs out).
- **The gate did not see this region.** Set v4.1's guard worlds are one family at neutral capacity. What the gate's
  worlds contain, and whether a guard needs a rule for single worlds as well as for a cell's mean (a mean of 0.98
  passes a sample in which one world in twenty is at 0.6), go to the user with this map.
- The search's training worlds (D4) include this region beside the hard `room` worlds.

## D3. The method (the user, 2026-12-26, ask tool: "Поиск по результату")

The stack learns from the result of its own play, without a teacher: a search over a few dozen parameters on top
of `s7`, keeping the changes that deliver more consumer units without worsening the guards. The alternatives put
to the user were value targets from a hindsight planner (the fallback if the search stalls) and a stronger teacher
with the same imitation. Policy gradient from reward was not offered (EXP-0133 to EXP-0138 found no usable signal).

**What is searched (search space v1).** A vector θ; at θ = 0 the stack is `s7` bit for bit (tested). Every other
weight is frozen. The parts named to the user: stock, expansion and restoration of capacity, acceptance of orders.
- the stock floor's three numbers, apart for the final and the intermediate tier (6), and the expansion press's
  three (3): EXP-0194's fitted values are the start;
- the level head: per composite tier a scale and a shift on its output in its own raw scale (4);
- the investment toggles: per toggle (restoration, upgrade, expansion) and tier (raw, intermediate, final) a shift
  of its logit (9);
- the accept head: per composite tier a shift of the accept logit and of the stock margin it reads (4).
About 26 numbers. The orderer is not searched in v1 (EXP-0133 and EXP-0183: routing changes alone lose). The exact
wiring is settled in the pre-registration note; a parameter that cannot change a decision is left out, named.

**The objective.** Worlds are deterministic for a policy, so every candidate θ is compared with θ = 0 on the same
world-episodes (a paired difference). J(θ) = the equal-weight mean over the batch's worlds of the fill of the
orders placed after the warm-up under θ minus under `s7`, minus penalties in the gate's own terms, paired against
`s7`: a death, working capacity at the end under 0.98 of `s7`'s, the worst-served consumer's fill more than 0.01
under `s7`'s. No new measure is introduced.

**The search.** An evolution strategy with antithetic pairs and rank weights on a fixed batch of training worlds
per generation; the step size per parameter in that parameter's own unit, calibrated so that a step changes about
1 to 3% of decisions. The implementer reuses `train/order_es*`'s machinery where it fits.

**Stage 0, the signal check, before any search** (root cause before strategy: an earlier search plateaued). On the
128 training worlds of EXP-0194 (`rb-s7-*`, both families, both sizes): two independent estimates of the search
direction, each from 16 antithetic pairs on its own half of the worlds; then a step along their mean on worlds
neither half used. Stated before the play:
- `signal` when the two estimates' cosine is above the 95th percentile of the null (directions from shuffled
  ranks) **and** some step along the mean direction raises J by more than 3 SE over the held worlds;
- `direction_only` when the cosine holds and no step gains;
- `no_signal` otherwise.
`signal`: the search runs. `direction_only` or `no_signal`: the events of the perturbed plays are read by the
director before anything else, and the user hears the result; the fallback is the hindsight planner's values.

**Settled on the implementer's wiring before the freeze (2026-12-26).**
- **The 26 numbers as proposed:** the floor (g, k, c) per composite tier (6), the press (3), the level head's scale
  and shift per composite tier (4), the nine toggle logit shifts, the accept head's two shifts per composite tier
  (4); θ is the difference from `s7`'s values and a parameter at 0 is never applied. Left out: the raw tier's level
  and accept (no decision there), the orderer.
- **Step sizes** as proposed (the smallest step that alone changes 2% of the decisions the parameter acts on, by
  bisection; a parameter under 1% within its cap is dropped and named). A decision counts as changed when its
  decoded action differs (the asked units, a toggle fired, an accept bit). The accept head's calibration states may
  come from the timing step's live `s7` plays.
- **The objective** as proposed with λ = 1. A death is penalised only when `s7` survived the same world-episode.
- **Stage 0 is changed for power.** With 16 pairs in 26 dimensions two independent estimates agree at a cosine of
  about 0.37 even under a perfect linear signal, against a null 95th percentile near 0.32. Instead **the same 24
  antithetic pairs are played on both halves**, each on a fixed batch of 16 worlds of its half (stratified in the
  sample's proportions; the same number of plays). The statistic is the correlation, across the 24 pairs, of the
  pair's fitness difference on half A with its difference on half B: do the perturbations that help on one set of
  worlds help on another? Null: 2,000 permutations of the pairs, the 95th percentile. The cosine of the two
  per-half estimates is reported. The step direction comes from the 48 evaluations together; steps of 0.5, 1 and 2
  on the 64 held worlds, a gain being J above 3 SE over those worlds. The split 32 / 32 / 64 and the events sample
  stand. `signal` = the correlation above the null's 95th percentile and a gaining step; `direction_only` and
  `no_signal` as before.
- **Three points settled on the built code (2026-12-26):** the tiers follow `buffer_check.Floors`' rule (final = it
  declares a consumer product, intermediate = another composite, raw = primal), the rule `s7`'s floor was fitted
  under; the toggles' step sizes are calibrated on decisions logged live in the base plays (EXP-0194's records
  hold composite producers only); a step of length c is θ = c · √26 · σ ⊙ u for the unit direction u, so that
  step 1 has the norm of a typical perturbation.

## D4. The worlds of the round

- **Training and validation worlds** come from the region the map (D2) names `room`, with light worlds beside them
  so that the guard penalties see them (`sparse_wide` with drift); fresh draws through `training_reserved_union()`.
  Validation worlds are held out of the search and choose the final θ.
- **Gate worlds.** Set v4.1 stays the gate that a new stack must not lose on. Whether the round also needs gate
  worlds chosen for room above `s7` is the user's decision, brought with the map.

## D5. The reads and what counts as improvement (stated before the search)

The new stack is `s8` = `s7` with the chosen θ. It is an improvement when all three hold:
1. on the validation worlds its units after the warm-up exceed `s7`'s by more than 3 SE over worlds (paired), with
   no penalty term active on average;
2. set v4.1's development read by reuse reads `accept`, and no cell is more than 0.01 under `s7`'s;
3. the same read on any gate worlds added under D4.
Reported beside them: `s8` against the labeller on the labelled subset, and which parameters moved. A sealed read
(two are left on set v4.1) is the director's order after 1 to 3. If 1 fails after a search with `signal`, the
round closes as `stalled` and the fallback method goes to the user.

## Budget

Tranche **I2 = 60 vCPU-h** (the director, 2026-12-26): the map (line 20), the suite ledgers on a reserve line of 6,
the signal check (line 25); the search is priced after the signal check and the map, and the
tranche is raised then.
