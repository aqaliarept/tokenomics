# Design: add-signal-by-term

## Context

See proposal.md for the motivation. What shapes the approach:

- **The policy** is F40 + v15 turn heads
  (`/srv/research/tokenomics/experiments/EXP-0126-m6-turn-imitation-v15/artifacts/models.pt`) with EXP-0100's
  orderer. F40's input buying (replenish) comes from the start model's separate network.
- **The training reward** per cycle is Φ_t = s · units_t − λ · rundown_t − μ · starving_t − ν · death_t
  (`env/potential.py`). `rundown_t` is already a sum over producers of max(0, X − ρ_p,t); `units_t` is the
  consumer units completed in the cycle. `PotentialTracker` keeps only the sums.
- **A gradient is linear in the reward.** E3's gradient of Φ is the weighted sum of its gradients of each term.
  So one set of rollouts gives every term's gradient, every credit rule's and every discount's, offline.
- **Scores are already recorded per head family.** `m6_onpolicy.OnPolicy(score=True)` records each decision's
  score projected onto 256 random directions, with and without the replenish part
  (`m6_stage0c.rollout_job` writes both). A random projection keeps cosines and norms, which is all this
  diagnostic reads; it takes no step in parameter space.
- **Who completed what.** `CycleResult.end_capacities` gives each producer's capacities, and the additive
  diagnostic trace (`bid_outcomes`, `order_resolutions`) gives the producer of each completed consumer bid. No
  domain change is needed.
- **Earlier evidence.**
  - EXP-0134: the gates' gradient of Φ is reproducible at γ 0.5 and 0.8 (cosine 0.83 / 0.71) and not at 0.99.
  - EXP-0127: with every producer head exploring, the producer's gradient is not reproducible at any discount,
    and replenish noise holds 81% of the squared score.
  - M5's first design (commit 980c307, D2 option c) defines the local share: "agent i's reward is the Φ terms of
    its κ-hop graph neighbourhood: the consumers it serves or supplies, the producers it routes to or buys from",
    recommended at κ = 1 for the learning signal with the global Φ for every reading. It was never run.
- **Cost:** a scored 12-producer sibling episode takes about 10 s (EXP-0130).

## Goals / Non-Goals

**Goals:**
- Say whether a reproducible gradient of consumer units alone exists, for the gates and for input buying.
- Say whether it points with or against the penalty gradient.
- Say whether local credit gives the same direction with less noise.

**Non-Goals:**
- Any step of the policy, direction test or training.
- The orderer (its short-horizon step loses units; EXP-0134) and the turn heads.
- 42 producers.
- A new reward. The weights λ, μ, ν are not changed; the terms are read separately.

## Decisions

### D1. Two rollout sets, one head family exploring in each
- **Set G:** the investment gates explore at the v9 temperatures; input buying and the turn heads play as
  deployed. This is EXP-0130's and EXP-0134's exploration.
- **Set R:** input buying explores (Gaussian noise on its logit, σ calibrated offline to a mean absolute change
  of 0.02 in the bought fraction, as EXP-0127); the gates and the turn heads play greedily.
- Both sets play the same 96 fresh world-episodes × 4 siblings at 12 producers, on train-split worlds, under
  stage names of their own. EXP-0137's worlds are reserved and not used.
- **Why one family at a time:** EXP-0127 explored everything at once and saw nothing. Whether input buying has a
  signal of its own is the open question.
- **Why not the recorded rows of EXP-0127 to EXP-0134:** they hold the total reward per cycle, not its terms, and
  they have been read post hoc.

### D2. What is recorded
- Per decision: cycle, agent, the projected score of the exploring family.
- Per sibling and cycle: the four raw terms of Φ for the whole economy; and per producer p: its run-down term
  max(0, X − ρ_p,t) and the consumer units it completed.
- Per world: each producer's direct neighbours, from the configuration, in two sets:
  - **recipe neighbours:** the producers that declare a product p's recipes consume, and the producers whose
    recipes consume a product p declares;
  - **investment neighbours:** in addition, the producers that declare a restoration, upgrade or
    inventory-expansion product p buys, and the producers that buy such a product from p.
- **A producer's consumer units are credited when the order completes** (director decision 2026-11-28, on the
  superviser's task 1.1 finding). The tracker keeps each order's delivered units per producer; in the cycle the
  order completes, each producer is credited its share; partly delivered units of a rejected order go to nobody.
  - **Why:** it is the only rule whose per-producer sum equals `units_t` on every cycle (D8), and it is what Φ
    rewards. Crediting a sub-order when it is delivered would break that sum whenever an order is split.
  - **It does not change this run's numbers:** the deployed orderer never splits an order (split share 0.0 on
    all 1,152 rows of EXP-0137, both sizes), so both rules coincide here.
- `PotentialTracker` gains the per-producer terms as additive fields. `rewards()` and `totals()` stay
  byte-identical (a golden test).

### D3. Reward terms
- `units`: s · units; `rundown`: −λ · rundown; `starving`: −μ · starving; `phi`: the whole reward.
- Deaths are reported as a count and get no gradient of their own (none are expected).

### D4. Credit rules
For a decision of producer p at cycle t, the advantage is E3's: the γ-discounted return-to-go of a reward
stream, minus the mean of the other three siblings' at the same cycle.
- **`team`:** the whole economy's term.
- **`own`:** p's own part of the term: the consumer units p completed, or p's own run-down term.
- **`k1`:** p's part plus its **recipe** neighbours' (D2). This is the deciding local rule.
- **`k1i`** (reported, never deciding): p's part plus its recipe and investment neighbours'.
- **How this relates to the source** (director decision 2026-11-28, on the superviser's review question). M5's
  first design credits "the producers it routes to or buys from". Read literally that is `k1i`. On 12-producer
  worlds `k1i` gives a producer 9.0 of the 11 others as neighbours on average, against 5.33 for `k1`, and on
  `phase1.json` every producer; it is then close to `team` credit and tests little. So `k1` decides, and
  `k1i` is reported to show what the recipe-only neighbourhood leaves out. An investment purchase does load its
  seller's capacity, so for the gates `k1` may disagree with `team` where `k1i` agrees; that is a finding, read
  from the reported cells.
- `starving` is a property of consumers and is read under `team` only.
- **What local credit can miss:** an effect on producers outside the neighbourhood, for example through the
  shared investment fund. That is why D6 requires agreement with `team`, not only reproducibility.

### D5. Discounts
γ ∈ {0.5, 0.8, 0.95, 0.99}: about 2, 5, 20 and 100 cycles of credit. Input buying pays off when the inputs
arrive and are assembled, so 0.95 is added to EXP-0134's set.

### D6. Readings, per head family (gates from set G, input buying from set R)
A gradient is **`reproducible`** when the median cosine between the mean estimates of two halves, over 2,000
random equal splits of the 96 seeds, exceeds the 95th percentile of `m6_power.detection`'s zero-signal null at
48 per half (EXP-0134's rule).

1. **`units_signal`**. This reading looks at three discounts and three credit rules, so it uses the null's 99th
   percentile in place of the 95th.
   - `team`: the `units` gradient under `team` credit passes at γ 0.5, 0.8 or 0.95.
   - `local_only`: not under `team`, but under `own` or `k1`.
   - `none`: otherwise.
2. **`terms_relation`**, at the shortest discount where both `units` and `rundown` are reproducible under `team`:
   the cosine between the two mean gradients, with a 95% bootstrap interval over seeds.
   - `aligned`: the interval is above 0. `opposed`: it is below 0. `unrelated`: it holds 0.
   - `undefined`: one of the two is not reproducible at any discount, or each is reproducible only at discounts
     the other is not (director decision 2026-11-28). `reading.json` names which case. A direction that is not
     reproducible is noise, so a cosine taken with it would read `unrelated` when the honest answer is "cannot
     tell".
   - In the second case the cosine between the two gradients, each at its own shortest reproducible discount, is
     reported with its interval and never decides: it compares two credit horizons.
3. **`local_credit`**, per term (`units`, `rundown`) and rule (`own`, `k1`), at the same discount as reading 2
   (or the shortest where `team` is reproducible):
   - `helps`: the local gradient is reproducible, its cosine with the `team` gradient has a 95% bootstrap interval
     above 0, and its seeds needed are at most half of `team`'s.
   - `no_help`: otherwise, with the failed condition named.
   - **Seeds needed** = the smallest count in `m6_power`'s grid at which the estimator detects its own mean with
     80% power (the mean's norm debiased by the noise).

Reported, never deciding: every cell's noise RMS, mean norm and split-half cosine; the share of Φ's gradient
norm carried by each term; the `phi` reading (it must reproduce EXP-0134's `reproducible` at 0.5 and 0.8 for the
gates, a consistency check); deaths and flip rates per set.

These are the defaults; the pre-registration freezes them. A change before data goes to the director.

### D7. What each outcome leads to (not tasked)
- **Input buying reads `units_signal`:** the first learnable signal for the decision behind most of the
  remaining loss. A direction test of the input-buying head follows (EXP-0136's design, several random controls,
  fresh episodes), as its own proposal.
- **Gates read `units_signal` and `aligned`:** the gradient RL followed also serves deliveries; nothing new to
  test at 12 producers.
- **Gates read `units_signal` and `opposed`:** deliveries and capacity health pull apart for the gates. A
  consumer-units-weighted pilot would give back run-down relief; that trade goes to the user.
- **`none` for both families:** no short-horizon signal for deliveries exists in either head. RL for consumer
  units from this policy is closed at 12 producers with that reason; what remains is world design (the TTL),
  which is the user's decision.
- **`local_credit` reads `helps`:** any later direction test or pilot uses that rule for its gradient.

### D8. Validity guards
- A real run refuses without the pre-registration pin, the checkpoint SHA-256s, a 40-hex source commit, or with
  a world outside the train split, a reserved world, or an episode an earlier stage played.
- A consistency check: the sum over producers of the recorded own terms equals the recorded team term on every
  cycle, or the run is `invalid`.
- Segments are saved and pulled as they finish; the run resumes; `--mode recompute` rebuilds every reading from
  the pulled rows.

### D9. Where things live
- Driver `tokenomics/tokenomics/train/m6_signal_terms.py`, tests `tokenomics/tests/test_m6_signal_terms.py`,
  pre-registration `tokenomics/tokenomics/train/registry/m6_prereg_v28.json`.
- Score files (hundreds of MB) stay local and untracked under the EXP directory's `artifacts/local/`, with their
  hashes tracked, as EXP-0130's.

## Risks / Trade-offs

- [A reproducible gradient is not a gain: EXP-0134's was reproducible and matched random directions on units] →
  this run only screens; D7 sends every positive reading to a direction test.
- [Input-buying noise of 0.02 may be too small to move outcomes, or large enough to cause deaths] → the timing
  seed reports the realised change and any death; the pre-registration fixes σ before the run.
- [`own` and `k1` leave out effects through the investment fund and on the sellers of investment products] → D6
  requires agreement with `team`, and `k1i` is reported beside `k1`.
- [A 256-direction projection adds noise to cosines] → the same projection as EXP-0110 to EXP-0130; the `phi`
  cell must reproduce EXP-0134's reading, which was taken in full parameter space.
- [96 seeds may not resolve a weak consumer-units gradient] → every cell's seeds needed is reported, so `none`
  is worded with the size of signal it could have seen.
- [The readings were designed after post-hoc looks at earlier rows] → all data here are fresh episodes.

## Open Questions

None. Task 1.1 settled the attribution of consumer units (D2).
