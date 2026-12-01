# Design: rebuild-learned-stack

Sources: EXP-0133 to EXP-0138 (the learning-signal audit), EXP-0140 to EXP-0142 (where units are lost), EXP-0145 to
EXP-0149 (the new rules and the gate's new worlds), ADR-0062 / 0067 / 0068 / 0069,
`/srv/research/tokenomics/docs/research/exo-mdp-literature-note.md`, the user's directions in
`/srv/research/tokenomics/docs/world-assumptions.md` ("Direction set by the user").

## D1. What success means

1. **Stage target, parity:** the rebuilt stack is not below the strongest hand-written stack under the new rules on
   the gate's development worlds, within the noise floor, with no guard worse. (The user's rule of 2026-11-06:
   parity with the best hand-written completion, by agents trained by themselves.)
2. **Final target, the gate:** the rebuilt stack passes gate v3 as frozen: units above the hindsight baseline by the
   margins on the hard worlds (1.05 calm, 1.10 shocked), `full_orders` at Z = 0.95, `no_regression` at G = 0.98 on
   the standard worlds, the side-effect guards; then one read on the reserved fresh worlds (`m6-fund-v1`).
3. The hindsight baseline is the best of 110 hand-written members per world-episode. No single hand-written stack
   passes the gate's margins against it; passing means doing something no hand-written member does.

## D2. What is rebuilt

| decision | who | today's learned stack | rebuilt |
|---|---|---|---|
| restore / upgrade / expand | producer | learned gates (RL, F40) | kept, re-trained under the new rules |
| how much input to buy, and when | producer | learned fraction, never improved by RL | the main target (DIAGNOSTICS 45) |
| split of the budget over its orders | producer, fund turn | scores inert under the budget-first fund | learned split (ADR-0068 point 4) |
| which bids to accept, which to work first | producer, accept turn | v15 heads, imitation only | learned, with the penalty of D4 |
| where an order goes, split or whole | ordering agent | whole orders only | learned routing and split |

Observations: the producer reads `v5` (the market view); the ordering agent keeps its view (remaining lifetime, what
each producer can make) and gains the order's size against each producer's makeable quantity if it lacks it. Training
worlds are drawn from the hard families and the standard family with every reserved seed excluded
(`training_reserved_union`).

## D3. Options for the learning method (the user's decision)

### Option A. Imitation, then RL with local, short-horizon terms

1. Imitate the two strongest hand-written stacks under the new rules (`k5_rf5` with `makeable_split` for units,
   with whole orders for orders in full). This is the recipe that reached parity before (EXP-0100, EXP-0102).
2. RL from there, critic-free as F40 (same-seed sibling rollouts), on reward terms that are local in agent and time:
   D4's acceptance term first.

- **For it:** the code and the method exist; imitation is cheap and safe; short-horizon gradients are reproducible
  (EXP-0134); the acceptance term resolves within the order's lifetime, the best case for a gradient.
- **Against it:** imitation cannot teach the use of an observation the teacher does not read, so the market view
  and the input-buying target are left to RL, and RL found no gradient for more units from input buying or the gates
  under the old rules (EXP-0138). Nothing says the new rules changed that.

### Option B. A planner as the teacher, then RL for acceptance

1. Imitation as in A.1, for parity and as the starting point.
2. **A ceiling read first.** A perfect-information program per episode with free decisions (what to buy, accept,
   route and split, under capacity, lead time, lifetime, budget and stock limits): the *hindsight plan ceiling*.
   It tells how much above the hindsight baseline is attainable at all, per kind of decision. The gate's margins
   rest today on the perfect-fill ratio, which is only demand.
3. **A visible-demand planner as the teacher.** The same program, each cycle, on what is known in that cycle: the
   open orders and the states, no future demand. Its decisions depend only on information the agents can be given,
   so they can be learned. The agents are trained on its decisions at the states they themselves visit (DAgger).
   It targets the largest diagnosed loss: inputs that would have arrived in time had every recipe level reacted to
   the visible demand (EXP-0141's leading class, 73 to 82% of the input-timing loss).
4. RL for the accept turn with D4's penalty, after a signal check.

- **For it:** it addresses the diagnosed cause instead of hoping a gradient finds it; the labels are deterministic;
  the literature on this problem class reports wins from planner targets, not from model-free policy gradient; the
  ceiling is knowledge we lack whatever is chosen.
- **Against it:** a new component (the program), slow at 42 producers (EXP-0140's smaller programs took minutes per
  episode); a teacher that plans centrally can use coordination the decentralised agents cannot reproduce; it is a
  hand-written optimiser, used as a teacher only and never at run time, which the user should accept explicitly
  under the rule of 2026-11-06.

### Option C. The ceiling read alone, then decide

Only B.2, at 12 producers: about 10 to 15 vCPU-h. It decides between A and B with a number.

### Rejected with evidence

- **Search over forked rollouts as the teacher.** EXP-0133: the effect of one changed decision is large, depends on
  the future and does not add up; labels from it would be noise.
- **Evolution strategies on the policy's parameters.** Plateaued on the buy-ahead producer (EXP-0090 to EXP-0097).
- **More score-function variants with a critic.** A critic cuts noise; the audit found the signal missing, not noisy
  (DIAGNOSTICS 39, EXP-0132).

### The director's recommendation

**Option B, in this order: imitation, the ceiling read, then the visible-demand teacher if the ceiling shows room in
input buying, and RL for acceptance.** The ceiling read is the first thing bought either way, and it can stop the
planner path cheaply.

## D4. Reward and the acceptance penalty

- **Team terms as today:** delivered units, the run-down and starvation penalties, the holding penalty.
- **Acceptance term, new, local to the accepting producer:** for every bid it accepts, plus its units if they are
  delivered within the order's lifetime, minus c times its units if the accepted bid fails. Declining costs nothing
  by itself; the delivered units keep "accept nothing" from winning. c is fixed before training from recorded
  episodes so that the two strongest hand-written stacks score near zero on the term.
- **Orders in full:** the gate's guard is a constraint on acceptance, not a reward. If a trained stack fails it, a
  full-order bonus is added then, with its weight as a recorded decision.
- Tokens are untouched: the penalty is a training signal in the env layer, never a token balance.

## D5. Stages, checks and spend (estimates before any timing)

| stage | what | check before the next stage | estimate, vCPU-h |
|---|---|---|---:|
| 1 | imitation of the two strongest hand-written stacks, new heads and `v5` inputs wired | parity on development gate worlds (D1.1) | 15 |
| 2 | the hindsight plan ceiling at 12 producers | room above the hindsight baseline per kind of decision | 15 |
| 3 | the visible-demand teacher and DAgger (option B) or the signal check under the new rules (option A) | the trained stack beats stage 1 beyond the noise floor on training-family worlds | 40 to 60 |
| 4 | RL for the accept turn with the penalty | a signal check first; then a pilot | 40 |
| 5 | gate v3 development report, then the reserved fresh worlds | the gate's clauses | 15 |

Each stage has its pre-registered check and its own stop. A stage that fails its check is diagnosed before the next
one is proposed (the root-cause rule).

## D6. Risks

- **The margin may be out of reach.** The hindsight baseline is the best of 110 members per episode; +5 to +10% over
  it may exceed what decentralised agents can do. The ceiling read measures this first.
- **Demand cannot be forecast from its past** (EXP-0145 addendum 2), so a teacher that looks ahead would teach what
  cannot be learned; that is why the teacher of B.3 sees only what is visible.
- **42 producers.** Planner labels are a 12-producer method first; transfer to 42 rests on the topology-agnostic
  network, as F40's gains did (EXP-0137).
- **The acceptance term can be gamed** by declining; D4 ties it to delivered units and the gate measures the rest.
