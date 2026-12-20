# Design: rebuild-learned-stack

Sources: EXP-0133 to EXP-0138 (the learning-signal audit), EXP-0140 to EXP-0142 (where units are lost), EXP-0145 to
EXP-0149 (the new rules and the gate's new worlds), ADR-0062 / 0067 / 0068 / 0069,
`/srv/research/tokenomics/docs/research/exo-mdp-literature-note.md`, the user's directions in
`/srv/research/tokenomics/docs/world-assumptions.md` ("Direction set by the user").

## D1. What success means

1. **Stage target, parity:** the rebuilt stack is not below the strongest hand-written stack under the new rules on
   the rebuild's validation worlds (D7), within the noise floor, with no guard worse. (The user's rule of
   2026-11-06: parity with the best hand-written completion, by agents trained by themselves.)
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
| split of the budget over its orders | producer, fund turn | scores inert under the budget-first fund | not built in stages 1 to 3: the domain's spread by configured cost (ruling 10) |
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

### Decision (the user, 2026-12-01)

Asked with the tool, the user chose **option B**. Choosing it accepts a hand-written optimiser (the visible-demand
planner) as a training teacher under the rule of 2026-11-06: it labels decisions, it is played as a stack only to
measure it, and it never runs in the deployed stack. ADR-0070 records the decision.

### The director's recommendation (as given before the decision)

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
| 1 | imitation of the two strongest hand-written stacks, new heads and `v5` inputs wired | `faithful` on the validation worlds (D8.1) | 15 |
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

## D7. Worlds of the rebuild

- **Rules of every world:** `fund_mechanism = spend_cutoff`, `partial_delivery = by_part`, TTL 2, horizon 100 at
  both sizes (the gate's).
- **Training list T:** fresh draws of the gate's families on streams of their own (atlas name `rb-train-v1`):
  `ws_loaded` at 12 and 42 producers, `ws_wide` at 42, `sparse_wide` at 12 and 42. Not filtered: easy and hard draws
  both train. Every draw passes `training_reserved_union()`.
- **Validation list V:** streams of their own (`rb-valid-v1`). Hard-family draws kept by the pre-screen's rule (both
  selection members survive, the better fill in [0.50, 0.93 calm / 0.88 shocked)) and standard-family draws as drawn.
  Targets: at 12 producers 24 hard worlds (16 calm, 8 shocked) and 8 standard (6 calm, 2 shocked); at 42 producers
  12 hard (6 `ws_loaded`, 6 `ws_wide`; 8 calm, 4 shocked) and 4 standard (3 calm, 1 shocked); 2 episodes per world. V's seeds enter the newest
  reserved tier (source `rb_validation`), so no training draw can touch them.
- **Every stage check reads V.** The gate's worlds, development and sealed, are never trained on and are read only
  in stage 5. V is read by several checks; the final verdict is therefore the gate's and the fresh worlds', never V's.
- **Reference members** (what "the strongest hand-written stack" means in a check): `k5_rf5` × `makeable_split` and
  `k5_rf5` × `makeable_weighted_whole`; per world-episode the reference R is the larger units of the two. After
  add-gate-v3 7.1 every member that sets the hindsight baseline on at least 5% of the development world-episodes of
  a size joins the reference members of that size, from then on.

## D8. The pre-registered checks

Every reading is frozen in a pre-registration before its run (as the M6 reads), with the paired rule of EXP-0137:
per world the difference of mean units, the mean over worlds, the noise floor 3 SE; guards against the compared
stack: deaths, run-down, starvation, and the full-order share (worse when the paired difference is below −3 SE).
12 producers decide; 42 producers are reported unless a check says otherwise.

1. **Stage 1, imitation.** Two imitated stacks: `rb_imit_split` (teacher `k5_rf5` × `makeable_split`, the orderer's
   scores decoded as a split) and `rb_imit_whole` (teacher `k5_rf5` × MWWk, decoded whole by the keyed draw). Each is
   `faithful` when its difference to its own teacher is not below −3 SE at 12 and at 42 and no guard is worse. Both
   read the market view (`v5`); a stack that is not `faithful` is diagnosed against the same imitation on `v4`
   inputs before anything else.
2. **Stage 2, the hindsight plan ceiling.** One linear program per episode with perfect information, on V's hard
   worlds at 12 producers (first episode per world). A nested chain from the reference's realised play to free
   decisions, each bound an upper bound of the one before: `C_accept` (which accepted work is done, routing and
   inputs as realised), `C_route` (plus the routing and split of consumer orders), `C_buy` (plus input buying;
   investments as realised), `C_all` (plus investments). Valid only when every program is optimal, the chain nests
   (R ≤ C_accept ≤ C_route ≤ C_buy ≤ C_all) and C_all is not below any played member's units. Reading per regime on
   the pooled ratios to R against the gate's margins (1.05 calm, 1.10 shocked):
   - `attainable`: C_buy / R reaches the margin in both regimes;
   - `investment_needed`: C_all / R does, C_buy / R does not;
   - `out_of_reach`: C_all / R is below the margin in a regime. This goes to the user: the gate's margins would ask
     for more than a planner with hindsight delivers.
   The increments of the chain say which kind of decision holds the room. The ceiling knows the future demand and
   the shocks, relaxes whole sub-orders to divisible flows and ignores the auction: it is an upper reference, not a
   ceiling for a policy. At 42 producers it is reported on a few episodes of each hard family if the timing allows.
3. **Stage 3a, the teacher read.** The visible-demand planner plays as a stack (`rb_teacher`) through the agents'
   own actions: the routing and split of consumer and input orders, input quantities, accept bits and priorities
   under producer turns; investment gates as `k5_rf5` sets them. Planning horizon: the cycles in which an order
   open now can still be delivered, t … t + TTL (ruling 7).
   `teacher_ahead` when its difference to R is above 3 SE at 12 and its deaths are not worse; `teacher_level`;
   `teacher_short`. **Only `teacher_ahead` licenses 3b.** Anything else is diagnosed against the ceiling's chain
   (which step the mechanism does not let the planner take) before another teacher is proposed.
4. **Stage 3b, DAgger.** The stage-1 stack with the better units drives; the teacher labels the states it reaches;
   heads trained: input quantities, the fund turn's split where the domain lets a policy set it, accept bits and
   priorities, the orderer. `rb_dagger` is `better` when its difference to the stage-1 stack it started from is above
   3 SE at 12 with no guard worse; its closure of the gap to `rb_teacher` is reported.
5. **Stage 4, the accept turn.** First a signal check on the stack the stage starts from (`rb_dagger`, or the
   stage-1 stack if stage 3 stopped): the accept head's gradient of the acceptance term, same-seed siblings, split
   halves, `reproducible` by `m6_power.detection`'s null as in EXP-0138. No training without it. Then a pilot of
   critic-free RL on the accept head only; `rb_accept` is `better` by the same rule, with the full-order guard. The
   weight c is fixed before the signal check from recorded episodes of the two reference members (D4).
6. **Stage 5, the gate.** The best stack that passed its check, on gate v3's development split once the set is
   frozen. The gate's verdict is the result. The fresh worlds follow in a change of their own.

A check that fails stops its stage. The cause is diagnosed with evidence and written down before the next step is
proposed (CLAUDE.md, "Root cause before next strategy").

## D9. Code rules

- No code that a pre-registration with data pins is edited: the rebuild lives in new modules and imports the
  rest (`train/m6_gnn.py`'s `producer_features`, `m6_imitation.py`, `m6_onpolicy.py`, `env/potential.py`,
  `System.__init__`, `start_ordering`, `build_system` and the routing tracer are pinned). A pin that would have to be
  retired goes to the director first.
- The planner and the ceiling live in `eval/` (they read the system; they are never a policy of the deployed stack);
  the linear programs use scipy HiGHS through the `lp` extra, as `eval/slack_trace.py` does.
- A change of what an agent may decide (an action or a turn the domain does not offer today, for example the fund
  turn's split under the budget-first fund) is an ADR and goes to the director before coding; if it changes a world
  rule it goes to the user.
- Real runs on a Hetzner x86 worker, one architecture for every compared row.

## Rulings (director, 2026-12-01)

1. **The standard worlds of V** are split 6 calm / 2 shocked at 12 producers and 3 / 1 at 42 (D7, written in).
2. **The gate's episode seeds.** T's and V's draws are checked against every seed of the v3 draft registry (world
   and episode seeds; gate, guard and reserve worlds; development and sealed) until gate v3 is frozen. At the freeze
   (add-gate-v3 9.1) the frozen registry's seeds enter the newest reserved tier as a source of their own, and the
   check on the draft is dropped. Found by the superviser: 540 of the draft's 1,332 episode seeds stand in no tier.
3. **The fund turn's split is not built in stage 1.** Under `spend_cutoff` the domain spreads each budget by the
   asks' configured funding targets and no policy can change it (`domain/budget_first.py`); the fund turn's scores
   are inert. Stage 1's stacks play that default, as their teachers do, and carry no fund head. Whether a policy
   sets the split is decided on `notes/3.1.md`: it must say whether the planner needs to set an order's tokens to
   get its plan carried out, and what the split would be labelled with. If it is built, it is an opt-in setting
   (unset = today's weights, byte-identical; the budget is still spent whole, never exceeded; one non-negative
   weight per ask) under an ADR of the director's: ADR-0068 point 4, accepted by the user, already names the fund
   turn as the split of the budget over the agent's orders, and the user asked on 2026-11-30 for an agent that can
   price an order higher after a rejection. It is reported to the user when decided.
4. **`C_accept` frees every routed sub-order** (notes/2.1.md, question 1), accepted or not in the reference's play:
   the accept turn decides over the routed bids. A sub-order may be worked only from its routing cycle to the end of
   its order's window. **A narrower bound `C_work` is solved and reported beside the chain, never deciding:** only the
   sub-orders the reference accepted, free in how much and when. It must nest, R ≤ `C_work` ≤ `C_accept`.
   `C_work` − R is what the reference accepted and then did not make although its realised inputs and capacity
   allowed it: the quantity the acceptance term of D4 is aimed at. `C_accept` − `C_work` is what other accept bits
   would add.
5. **The relaxations of notes/2.1.md §4 are accepted, funding left out included.** Each can only raise a bound, so
   `out_of_reach` stays conclusive and `attainable` is a permission, not a promise; the record says so. The size of
   the funding relaxation is measured where it can be, in the teacher read (unfunded expiries, ruling 9).
6. **After a death the chain is solved as notes/2.1.md §7 says** (the three bounds with investments as realised stop
   at the death; `C_all` runs the whole horizon). Investments as realised include the death they led to, so the step
   `C_buy` → `C_all` holds the survival. Such worlds stay in the reading and are marked; the reading without them is
   reported beside it, and a different label there is flagged.
7. **The planner's horizon is t … t + TTL** (notes/3.1.md, question 1), not TTL + recipe depth as D8.3 first said.
   The program counts only orders open at t; none can be delivered after t + TTL, so later cycles cannot change the
   value. A test shows the cycle-t actions equal for this horizon and a longer one; a counter-example comes back to
   the director.
8. **"Not yet" is expressed as route, then decline** (notes/3.1.md, question 2): the orderer must route every
   unresolved unit, so the planned producer declines a bid it will work later and takes it when it is routed again.
   A test shows that a declined bid's quantity and tokens return whole and the order's lifetime runs as it would
   have. Declines by plan are counted per cycle, apart from other declines, in the teacher read and in DAgger's
   labels.
9. **No budget row in the planner to start** (notes/3.1.md, question 3). The teacher read reports the asks that
   expire unfunded and the units planned on them. If those units pass 5% of the planned input units at 12 producers,
   it returns to the director with the two options (a budget row in the program, or the opt-in split of ruling 3).
   notes/3.1.md §4.7 answers ruling 3's first question: with every accept turn following the plan, the planner needs
   no price to get a bid accepted; funding is the only place tokens can stop it.
10. **No learned split of the budget in stages 1 to 3** (notes/3.1.md, added section; notes/1.2-fund-split.md).
    Under `spend_cutoff` with producer turns tokens can stop a plan only through an ask granted 0, and that is rare:
    in EXP-0147's record 620 of 1,544,912 input asks (0.04%) and 168 of 629,830 investment asks (0.03%) of the
    hand-written stack with whole orders, 0.24% / 0.51% with the even split. The planner accepts by plan, not by
    price, so a larger grant buys nothing and a split head would have no label. The caveat stands: those are not V's
    hard worlds and the planner places more asks, so ruling 9's 5% line in the teacher read decides whether it
    returns. A buyer signalling urgency to a supplier through an order's tokens (the user's direction of
    2026-11-30) stays open for the stage where the accept turn learns from outcomes, or for a later change; it
    needs a setting the domain does not have (notes/1.2-fund-split.md) and an ADR.
11. **notes/1.2.md is approved.** One producer network and one orderer network per stack, each fitted on its own
    teacher's states.
12. **The accept head imitates the default decision in stage 1** (the auction's accept bits and order); stage 4 is
    where it changes. Beside each stack the monitor also plays the same networks with the default turn policies
    (arms `rb_imit_split_def`, `rb_imit_whole_def`), reported, never deciding: it separates the accept head's
    imitation error from the producer's and the orderer's when a stack is not `faithful`.
13. **The orderer's new edge feature** (the order's unresolved quantity over the producer's makeable quantity) is
    accepted: D2 names it, and both quantities are already in the ordering agent's view. It is computed from that
    view only, never from the system; a test shows it.
14. **V's selection** runs on the first worker that needs V (task 2.2 or 1.3) and is locked by hash; every later run
    reads that lock.
15. **Stock is free (the user, 2026-12-01; ADR-0071).** DIAGNOSTICS 47: on the hard worlds the hand-written planner
    is held back by its inventory limit, and expanding the limit every cycle is worth 24 to 45% more units. The
    strongest hand-written producer is therefore `k5_rf5x` (`k5_rf5` with the inventory expansion on), not
    `k5_rf5`. Wherever this design names `k5_rf5` as a teacher, a reference member or the source of the planner's
    gates (D7, D8.1, D8.3), read `k5_rf5x`, **once add-gate-v3 16.1 has confirmed it on every gate world**; until
    then nothing that fixes a teacher or a reference is coded or run.
16. **V's keep rule is the revised one** (add-gate-v3 R10 ruling 3). V is selected after that rule is coded; the
    ceiling read (2.2) and the imitation (1.3) wait for it. Task 2.1's code does not depend on it.
17. **No holding penalty in the rebuild's training reward** (D4's team terms lose it): the gate does not guard held
    stock, and a reward that punishes what the measure rewards would train against the goal. Held stock is
    reported in every reading of this change.
18. **`k5_rf5x` is confirmed (EXP-0152; add-gate-v3 R10 ruling 2), so ruling 15 takes effect.** Teachers of stage 1:
    `k5_rf5x` × `makeable_split` and `k5_rf5x` × MWWk. Reference members: `k5_rf5x` × `makeable_split` and
    `k5_rf5x` × `makeable_weighted_whole`, and on 42-producer worlds also `random` × `makeable_split` (it still
    has 0.96 to 1.04 of `k5_rf5x`'s units on the wide worlds). The planner's gates are `k5_rf5x`'s. The arms keep
    their names. Coding order: add-gate-v3 16.2's code first (the producer's registration and the revised keep
    rule, which V imports), then 1.2's remaining code.

19. **V stays as locked; its two shocked `ws_loaded` cells are empty** (2026-12-01; EXP-0156 phase A, lock
    `43c436f2…`, commit c2ad609e). V holds 38 worlds: 26 hard (`ws_loaded` 12 calm 16, `ws_loaded` 42 calm 4,
    `ws_wide` 42 calm 4, `ws_wide` 42 shocked 2) and 12 standard. All 80 shocked `ws_loaded` candidates (64 at 12,
    16 at 42: the whole budget of 8 × the target) were dropped for one reason: under `k5_rf5x` the best fill reaches
    the shocked line 0.88. None died and none fell below 0.50. The gate's pre-screen saw the same scarcity
    (EXP-0153: keep rate 0.03 at 12). **No widening:** another 80 candidates would be expected to give about two
    worlds at 12 and none at 42, too few for a cell's reading, and the lock would change after 2.2 has read V.
    - Every reading on V names the two empty cells. What it says about shocked worlds rests on `ws_wide` 42
      (2 worlds) and the standard shocked worlds (2 at 12, 1 at 42), and the reading says so.
    - T is not filtered and keeps its shocked `ws_loaded` draws (16 at 12, 4 at 42): the stacks train on such
      worlds, most of them not hard.
    - The hard shocked `ws_loaded` worlds that exist are the gate's development worlds (4 at 12, 1 at 42). After
      2.2 lands the director decides whether the ceiling chain is also solved on them as a reported panel (apart
      from V's reading; never a sealed world). The same question for the monitors of stages 3 and 4 is settled
      with stage 3's pre-registration.
20. **The ceiling read (2.2) after its first attempt** (2026-12-01; EXP-0156 phase B stopped at its own stop, not a
    reading). Diagnosed from the pulled rows and traces: (i) the timing measured one world per size, a `ws_loaded`
    world at 42, while the `ws_wide` jobs at 42 take more than three times as long; (ii) the rows were written in
    submission order with the 42-producer jobs first, so the 32 finished 12-producer jobs left no row; (iii) under
    32-way load a job ran about 1.5 times its timed seconds. Not thread oversubscription. Rulings:
    - **Rows are written as jobs complete, and the 12-producer jobs run first.**
    - **Timing:** one job per hard family × size (the member that sets R), run under the load of the real run,
      recording CPU seconds, wall seconds, threads, peak memory and the program's rows, columns and non-zeros. A
      timing job that is a job of the plan is kept as its row (the chain is deterministic; the recompute checks
      it). The size rule prices each job by its family and size, takes wall = max(longest job, CPU seconds /
      workers) with the measured load factor, and the worker type is the dedicated one with the least billed
      vCPU-h for that job list, not the largest.
    - **42 producers stays, reported:** only the member that sets R; `ws_loaded` calm 2 worlds, `ws_wide` calm 2 and
      shocked 2. Cut order when the estimate does not fit: `ws_wide` to one world per regime, `ws_wide` whole, 42
      whole. The 12-producer part is never cut.
    - **The standard worlds stay out of the ceiling read** (stage 2 reads hard worlds, as D8 says): the hindsight
      baseline fills 99.8% there, so the ceiling has nothing to say.
    - **The shocked regime at 12 producers comes from a panel of the gate's development worlds.** V has no hard
      shocked 12-producer world (ruling 19), and stage 2's reading needs both regimes. The panel is every
      development gate world of `ws_loaded` shocked in the frozen v3 registry (4 at 12 producers; the one at 42 is
      reported), its first 3 registry episode seeds, the same members and chain, read by the same driver from a
      separate list into its own directory. Stage 2's reading takes the calm ratios from V and the shocked ratios
      from the panel, names both sources, and says that the shocked regime rests on 4 worlds. No sealed world is
      read. A hindsight program tunes no policy, so this use of the development split costs the gate nothing.
      The panel waits for the v3 registry's freeze (add-gate-v3 17.3); the V part does not.
    - **Ruling 19's first bullet holds for the monitors that play all of V** (stages 1, 3, 4). For the ceiling read
      it is replaced by the panel above.
    - **Budget:** the first attempt's worker (13.99 vCPU-h: V's selection and the stopped read) is booked to stage
      1 for the selection and to the unassigned 15 for the stopped read. The rerun has stage 2's 15 vCPU-h, stop
      1.5 times its timed estimate. `rb_prereg_ceiling_v1` is frozen again with the reason recorded; it has no
      reading.
21. **Booking the ceiling read's timing worker** (director, 2026-12-01; EXP-0156 attempt 3). Attempt 3's ccx23 (the
    proof, both parts' timing and load passes; its size rule picked a ccx13, so neither part ran there) is booked to
    RB's unassigned reserve, not to stage 2. The runs move to a ccx13. Before each part the size rule runs again
    there with billed so far = attempt 2's 0.79 vCPU-h + the ccx13's own life; nothing pinned changes (stage 2's 15,
    stop 1.5 × estimate, the cut order; no other exception). The ccx13's guard is 15 − 0.79 from its creation.
22. **Stage 2 is closed: `attainable`** (2026-12-02; EXP-0156 attempt 3, the director's read in
    `/srv/research/tokenomics/experiments/EXP-0156-rb-v-ceiling/director_addendum.md`). Stage 3a goes ahead.
    - **What the ceiling says for the plan.** At 12 producers the room is in input buying (+0.14 calm, +0.26
      shocked over R, pooled) and investments (+0.08 / +0.14); the accept turn has about +0.03 and routing none.
      Per world the room is smaller than pooled: the median calm world has 1.067 by input buying. A candidate
      needs about 40 to 45% of the hindsight room from input buying to reach the margins at 12; at 42 it needs
      about 45% calm and, on the shocked `ws_loaded` world, investments as well (reported: `investment_needed`).
    - **The teacher read (3.2) reports the share of the ceiling's room the planner takes, per world.** It plays
      the ceiling's world-episodes (V's hard 12-producer worlds, first episode; the 42-producer ones the ceiling
      solved) so that share = (teacher − R) / (C_buy − R) and / (C_all − R) per world, with the count of worlds
      where the teacher reaches the gate's margin over the hindsight baseline of the reference members.
    - **Its shocked regime at 12 comes from the same panel as ruling 20** (the gate's 4 development `ws_loaded`
      shocked worlds, first 3 episodes; the one at 42 reported), named as such. The planner is a teacher, never a
      candidate; no parameter of it is chosen on the panel's worlds: what it has to choose is fixed on T or V
      before the panel is played, and the pre-registration says so.
    - **Investments are not learned by any stage** (the planner's gates are `k5_rf5x`'s, ruling 18). The teacher
      read reports beside its units what `k5_rf5x`'s gates leave of C_all − C_buy, so that a short teacher can be
      told apart from short gates.
    - **Task 3.1's text is read with rulings 7 and 18:** horizon t … t + TTL, gates as `k5_rf5x`.
    - **Budget.** Stage 2 spent 8.45 of 15; its unspent 6.55 returns to the unassigned reserve, which then holds
      15 − 6.9 (attempt 1's stopped read) − 8.775 (ruling 21) + 6.55 = 5.875. RB spent so far: 31.2 of 150
      (stage 1: 7.1 for V's selection; stage 2: 8.45; reserve: 15.675).
23. **The teacher plans on a demand forecast** (the user, 2026-12-02, asked with the tool; replaces D8.3's
    "visible demand only", ruling 7's horizon and notes/3.1.md §2).
    - **Finding** (the implementer's local check; three calm `ws_loaded` V worlds at 12 producers, horizon 100).
      The planner as first built delivers 2,498 / 3,659 / 6,501 units against R's 3,629 / 8,881 / 13,835; it leads
      over the first 12 cycles (132 against 100). Swap table on two of the worlds: with routing and accept left as
      the reference's, the planner's buying alone costs 63 to 66% of R's units, and held stock falls from 420 to
      760 units per cycle to 30 to 90.
    - **Cause.** Every consumer product is a three-step chain and an order lives two cycles, so an order open now
      can be served only from inputs bought before it was placed (EXP-0141's structural fact: r about 0.015). A
      program that holds no future demand buys nothing ahead and eats the starting stock. **The error is the
      director's:** "buying ahead has no value without future demand" was approved against that record, and the
      ceiling then showed that the room is in input buying, the one decision this teacher could not take.
    - **Not taken:** buying fixed as `k5_rf5x`'s (the ceiling leaves about 3% to accept and nothing to routing);
      reopening the method.
    - **The forecast planner.**
      1. **Information:** what the agents' views hold at cycle t, and the consumer orders placed in cycles up to
         t (product, quantity, cycle). No future order, no shock schedule; an outage's reason stays hidden. The
         leak test: two episodes with equal histories up to t give equal actions at t, whatever follows.
      2. **Forecast:** the consumer quantities expected per product in cycles t + 1 … t + H, from the orders of
         cycles up to t by a fixed rule (a trailing mean per cycle; a repeat of the history when it repeats with
         a short period, else the trailing mean; no fitted model). The rule must use only statistics the learned
         producer can be given. If the chosen rule needs one the market view lacks (an average of derived demand
         over earlier cycles), that addition to the view goes to the user with the 3.2 form: DAgger cannot teach
         what the student cannot see.
      3. **Horizon** H at least the recipe depth plus the order lifetime.
      4. **Objective:** delivered consumer units over the horizon; an order that exists weighs more than a
         forecast one, and forecast units weigh less with distance, so the planner never gives up a real order
         for an expected one at equal cost. No tuned price on held stock.
      5. **What is chosen, and where.** The forecast rule, H and the weights come from a grid of at most eight
         combinations named in the form, chosen on T worlds only by delivered units; the table and the choice are
         recorded before any V or panel world is played, and the pre-registration pins the chosen values.
      6. **Investments** stay `k5_rf5x`'s gates, entering the program as fixed work (ruling 18, as built). The
         planner's own buys replace `k5_rf5x`'s input buying.
    - **Reported arms beside `rb_teacher`** (never deciding; they cost seconds): `rb_teacher_visible`, the planner
      as first built, and `rb_teacher_kbuy`, buying as `k5_rf5x`'s with the planner's routing and accept. With
      ruling 22's shares of the ceiling's room they say what the forecast is worth.
    - **The second loss is diagnosed before the 3.2 form is frozen:** under the reference's buying the planner's
      routing lost 19 to 39% in the first check, confounded by its own buy plan. With the forecast planner in place
      the swap table (buying, routing, accept × planner, reference) is redone on T worlds; a decision of the
      planner that still loses to the reference's under equal buying is reported with its cause first.
    - **Names.** `rb_teacher` is the forecast planner played as a stack. "Visible-demand planner" is retired as
      the teacher's name and kept for the reported arm. The readings `teacher_ahead` / `teacher_level` /
      `teacher_short` and their rule are unchanged; only `teacher_ahead` licenses DAgger. ADR-0070's text on the
      teacher's information and the GLOSSARY rows follow this ruling in the implementer's next commit.
    - **Order.** The revised form (notes/3.1.md: the program, the grid, seconds per episode at 12 and 42; then
      3.2's sample, reading and size rule) comes to the director before any freeze. Task 1.3 does not wait.
    - **Added the same day (the superviser's point, crossed with this ruling): a clairvoyant arm, reported.**
      `rb_teacher_future`: the same rolling program with the realised consumer demand of the next H cycles in
      place of the forecast (shocks still unknown to it). It reads hidden information, so it is listed apart and
      marked so, like the clairvoyant bound, and it is never a label source under this ruling. Its use: it splits
      the teacher's distance to the ceiling into what a better forecast could give (`rb_teacher_future` −
      `rb_teacher`) and what the mechanism takes when a plan is played through the agents' actions (C_buy −
      `rb_teacher_future`). If `rb_teacher` reads short and `rb_teacher_future` does not, labels from a teacher
      that sees the next cycles' demand (hindsight learning, docs/research/exo-mdp-literature-note.md) are the next
      candidate; that is a change of the learning method and goes to the user with both arms' numbers.
24. **The producing agent sees the demand history of its products; the grid is chosen on T's hard part**
    (2026-12-02).
    - **Observation (the user, asked with the tool):** per product a producing agent declares, the derived demand
      of the last 14 cycles and its mean. It is the agent's memory of what its market view already showed, cycle
      by cycle; it holds no future order and no shock. Options not taken: the mean alone; no addition.
      - **Defined as** (window corrected the same day on the implementer's question): for each of the 14
        cycles up to and including the current one (t − 13 … t), the derived demand of the consumer orders
        placed in that cycle (their quantity through the recipes, as `derived_demand` counts content), zero
        before the episode's first cycle; and the mean of the cycles played so far, at most 14. The
        current-cycle `derived_demand` (open orders) is unchanged. A series of placed orders is what a forecast
        reads; open orders would count a two-cycle order twice.
      - **Why the current cycle is in the window:** the teacher's forecast reads the orders placed up to and
        including t, and consumer orders of t are placed before the producing phase of t, so the value is inside
        the market view's information set (ADR-0067: state written before the producing phase). The agent
        already sees cycle t's demand inside the open-order figure, mixed with what t − 1 left unresolved; the
        window gives the placed part by itself. No new kind of information, so this stays within the user's
        choice.
      - **Where:** an addition to the opt-in market view (ADR-0067's information set: statistics of earlier
        cycles), recorded in an ADR of its own; off, every path is byte-identical. Feature version `v6` = `v5`
        plus these columns on the product rows; `v5` and its tests stay as they are.
      - **Carrying stage 1 over:** a network fitted on `v5` takes `v6` inputs with the new columns' weights at
        zero, so its function is unchanged (a test shows equal outputs). Task 1.3 runs on `v5` as
        pre-registered and is not repeated for this.
      - The teacher's forecast (ruling 23) is computed from the same series, so the student can be given every
        number the teacher's buying uses.
    - **The grid is chosen on T's hard part** (the superviser's point: on T as drawn the reference rejects 1 to 3%
      of consumer orders, against 15 to 33% on V, so every combination ties there). Before any play:
      - T-hard = the `ws_loaded` 12-producer worlds of T that pass the pre-screen's keep rule `r10` by import
        (both `k5_rf5x` selection members survive, best fill in the band), on its three selection seeds.
      - If T as listed holds fewer than 12 of them, T's `ws_loaded` 12 streams continue in draw order (calm and
        shocked halves, every draw checked against the reserved union as T's are) until 16 are found or 192
        further candidates are played; the added worlds join T. Fewer than 8 found: stop and report.
      - The grid of ruling 23 is decided by delivered units on T-hard, ties within 3 SE to the simplest
        combination; the same table on all of T is reported beside it. V and the panel stay unplayed until the
        choice is recorded.
    - **The T runs before the 3.2 form** (T-hard's selection, the grid, the swap table, the 42-producer timing)
      go on one small dedicated worker from stage 3's 50, stop 1.5 × the estimate, under the superviser's go.
    - **The ceiling's investment step by kind** (the user's question of 2026-12-02): a reported module of its own
      on the saved traces, as the implementer proposed (base = C_all with every kind fixed at its realised
      completions; restoration, upgrade, inventory expansion freed one at a time; the interaction remainder),
      after the 3.2 form.
    - **T-hard as launched (2026-12-02, the same day; replaces the `r10` import above, not its purpose):**
      T-hard = the `ws_loaded` 12-producer worlds of T on whose first episode the reference R (`k5_rf5x` ×
      `makeable_split`) rejects at least 10% of the consumer orders (`T_SUBSET = hard:0.10`, as the T-run driver
      measures it: one member's play instead of three members on three seeds). The count rule stands: at least
      12 worlds decide the grid; with fewer in T as listed the run stops after its hardness pass and reports the
      count, and T's stream is continued (to 16 found or 192 further candidates; fewer than 8: stop) before any
      grid is chosen. The threshold is fixed here, before any forecast planner has played a T-hard world.
25. **Stage 1 is staged: 12-producer training first; the budgets after the ceiling** (2026-12-02).
    - **Finding** (EXP-0158's timing and the offline measurement): a record job holds 1.5 to 2 times the decisions
      first assumed (every ordering agent routes), 4.45 million in the full plan; the fit as written was a serial
      loop (45 hours, 62 GB). Batched and streamed it is equivalent (loss within 2e-7, gradient within 4e-7) and
      13 to 14 times faster, and the full plan still costs about 12 vCPU-h (stop 18) after the two further levers,
      against 7.07 left in stage 1.
    - **Ruling: no full-size fit on `v5` now.** Stage 1 trains both stacks on T's 12-producer worlds only and
      monitors V at 12 (both replicates) and at 42 (one replicate). The reading's rule is unchanged (`faithful`
      needs 12 and 42); at 42 it is now a transfer reading of networks that saw no 42-producer world, and the
      record says so. Reasons:
      - the networks are topology-agnostic, so whether 12-producer training carries to 42 is a question to
        measure before paying for 42-producer training (3.1 million of the 4.45 million decisions);
      - the student will read `v6` (ruling 24); if `k5_rf5x`'s buy-ahead depends on demand history that `v5` lacks,
        the input-quantity head will show it in its fidelity whatever the data volume, and the full-size fit
        belongs to `v6`;
      - DAgger retrains the heads the teacher labels; stage 1 gives the starting weights and the driver of the
        first round, not the final policy.
    - **Decided after this run, from its numbers:** 42-producer training worlds (12 first), the full-size fit, the
      number of epochs (the per-epoch held-out curves say whether 20 are needed). Subsampling decisions stays
      off the table until then.
    - **The pre-registration is frozen again** for this plan (the cut order's floor at 42 becomes 0; no reading
      exists under it); the reason and the fingerprints that moved are recorded.
    - **Budgets.** The ceiling put about 3% of the room in the accept turn, so stage 4 (RL for the accept turn)
      cannot be the stage that clears a margin: its allowance goes from 40 to 15 (the signal check and one pilot).
      The 25 freed join the unassigned reserve (5.127 → 30.127). Stage 1's allowance goes from 15 to 18 (reserve
      27.127): this run's stop must fit 18 − 7.93 = 10.07. Stages 2, 3 and 5 are unchanged; RB stays 150.
26. **The teacher read's form (notes/3.2.md) is approved with four additions** (2026-12-02). Sample, arms, the
    neutrality check against EXP-0156's rows, the size rule and the cut order stand as written.
    - **Both 12-producer cells decide, with the world as the unit** (the panel's 4 worlds, each the mean of its 3
      episodes). A clustered error over the 12 world-episodes would be the same number in other words, so it is
      not used. The standard rule stays: `teacher_ahead` in a cell when d > 3 SE over worlds and deaths are not
      worse.
    - **A secondary rule for the thin shocked cell, stated before any play.** With 4 worlds the 3 SE rule needs a
      consistent effect and can read `teacher_level` on a real one. If the calm cell reads `teacher_ahead` and the
      shocked cell `teacher_level`, stage 3b is licensed only when the teacher is ahead of R on each of the 4
      panel worlds and on at least 10 of the 12 world-episodes, with deaths not worse. The read's label stays
      `teacher_level`; the record says the licence came from this rule. In every other case anything but
      `teacher_ahead` stops stage 3 as D8.3 says.
    - **On the panel the teacher is also set against the gate's hindsight baseline.** Its world-episodes are the
      ones EXP-0154 played with the whole roster, so per world-episode the roster's best replicate-mean units are
      known: reported are the teacher's ratio to it and the count of worlds at 1.10 or above (R is at or below
      that baseline, so the ratio to R flatters).
    - **The gate's guards, as the gate would read them:** per 12-producer cell the teacher's run-down ratio,
      worst-fill ratio and full-order ratio against R's member (ADR-0072's and R8's forms), each beside its margin
      0.95. Reported; a teacher that takes units by running capacity down or by starving a consumer is named
      before a student copies it.
    - **A licence is not a promise of budget.** `teacher_ahead` says the teacher beats R; the share of the
      ceiling's room and the margin counts say whether a student of it could pass the gate. The director decides
      stage 3b's launch with both in view and records the reason.
27. **Stage 1's 42-producer transfer monitor becomes a pinned second mode after the main run** (2026-12-02).
    - **Finding** (EXP-0158 attempt 2, `artifacts/attempt-2/imit/sizes.json`, re-added by the director from the
      counts and prices): estimate 10.48 billed (stop 15.73) against 9.48 left; CPU 26,073 s = the fit 11,089 +
      the 42 monitor 9,284 (one replicate) + the 12 monitor 4,091 + the records 1,609. The wall is 9,436 s because
      the fit is two processes on four vCPU: two vCPU idle for 5,544 s (3.1 billed).
    - **Ruling: the superviser's call stands.** The main run trains on T's 12-producer worlds and monitors V at 12
      (both replicates). The 42 monitor (V at 42, replicate 0) is a second mode of the same pre-registration,
      pinned before the main run starts: its sample, its job path (the in-run monitor's), the checkpoints it plays
      (the main run's final ones, by the SHA-256 the main run records) and the reading's rule at 42, unchanged.
      The main run's record reads the 12 part and names the 42 part as not yet played; `faithful` is written only
      when both parts exist; `recompute` covers both.
    - **When the second mode plays.** Each stack whose 12 part reads `faithful` is played at 42; the rule is
      written before any play. With no stack faithful at 12 it does not start: the 12 numbers come to the
      director first (the checkpoints are kept, so it can be played later). It may run on the main run's worker
      right after the main run when its stop fits what is left.
    - **The size model.** The fit's rate for 12-producer records is measured in the timing step on 12-producer
      records alone, never taken from an offline ratio; the parent's memory is counted once.
    - **Idle vCPU during the fit** may play jobs that need no checkpoint (the reference's monitor rows). The
      fit's thread count stays 1 as timed and as checked against the loop. The superviser's choice; it does not
      hold the launch.
    - **Budget.** Stage 1's allowance goes from 18 to 20 (reserve 27.127 → 25.127). The main run's stop fits
      what is left under 18 (9.44 less the next timing); the 2 added cover only the second mode's stop.
28. **Stage 1's allowance follows the measured cost; budgets leave the pre-registration** (2026-12-02).
    - **Finding** (EXP-0158 attempt 3, `artifacts/attempt-3/imit/sizes.json`, re-added by the director from the
      counts and prices): 21,086 CPU-s = the fit 13,167 (two stacks, 6,583 each) + the 12 monitor 6,052 + the
      records 1,867; wall 8,708 s on a ccx23, estimate 9.68, stop 14.51, against 8.59 left under 18. The per-class
      rates are 0.00025 to 0.00029 s per decision-epoch at 12 producers: the offline "55 to 60% of the blend" did
      not hold. The 42 mode comes to about 3.8 (stop 5.6) against the 2 ruling 27 added. Stage 1 has billed 9.41
      and trained nothing: three timing workers stopped at the size step.
    - **Ruling: the method stays as ruled (both stacks, 20 epochs, both replicates at 12, no subsampling, one
      thread per fit); the allowance moves.** Stage 1's allowance goes from 20 to 32 (reserve 25.127 → 13.127).
      The main run's stop must fit 27 less what is billed; the 42 mode's stop must fit 32 less what is billed.
      What stage 1 leaves unspent returns to the reserve when the stage closes (expected spend about 24).
    - **Why no further lever.** Two threads per fit would save at most 2.9 vCPU-h and cost another equality
      test, a review and a timing; an epoch or subsampling cut is a method change ruling 25 defers to this run's
      own curves. A fourth stop at the size step costs more than either saves.
    - **Budgets are launch arguments from now on.** The stage shares leave the frozen document: the
      pre-registration pins the size rule's form (the estimate from the timing, stop = 1.5 × the estimate, the
      cut order and its floors), and the allowance is passed at launch and recorded in `sizes.json` and
      `run.json`. A later budget ruling then voids nothing and needs no new timing. This refreeze carries the
      change and the size rule's missing reason (a type fits, the stop does not: the stop and the room named).
    - **A fact for the 42 reading** (EXP-0156 attempt 3's rows, both members on every 12-producer world-episode
      and on 9 at 42): `k5_rf5x` × `makeable_split` is ahead of × MWW on 16 of 16 calm and 11 of 12 shocked
      world-episodes at 12 (totals 1.08 and 1.16 times), and behind on 8 of 9 at 42 (0.41 to 0.97 times). R is
      the split member at 12 and the whole member at 42. A split stack that reads `faithful` at 42 is faithful
      to a member far below R there; the record says which member sets R in each cell, and the decision on
      42-producer training worlds reads the whole stack's transfer first.
29. **The teacher read's freeze waits for a diagnosis on T-hard; the tie rule reads deaths** (2026-12-02).
    - **Finding** (EXP-0159 attempt 2; the director's re-derivation from `teacher/grid/rows.jsonl`): on the 16
      T-hard world-episodes every forecast setting is level with R in mean units (−28 to −180, SE 150 to 240).
      By world the picture has three parts:
      - **a typical edge of 2 to 3.5%** (median ratio to R 1.016 to 1.035; ahead on 9 to 11 of 16; 3 to 5 worlds
        at 1.05 or above), with a third of R's stock (190 against 570 units held);
      - **one collapse:** `calm-082` under every setting (0.35 to 0.62 of R, dead under two), with investment
        rejection 6 to 14% against R's 0.9% and capacity run down to r_end 0.24 to 0.37 against R's 0.69;
      - **a deficit of 1 to 7% on the three largest worlds** (`calm-010`, `calm-064`, `shocked-258`), which carry
        the mean.
      The equal-weight mean of world ratios is 0.98 to 1.00 (1.015 to 1.03 without `calm-082`). The teacher's
      mean r_end on T-hard is 0.64 against R's 0.70. On T's 43 other `ws_loaded` 12 worlds every setting is ahead
      by 1.8% (+60 units, SE 12; consumer rejection 1.4% against 3.1%; 91 units held against 446).
    - **Ruling: no freeze and no play of the teacher read (3.2) yet.** A teacher level with R on the hard
      training worlds would read `teacher_level` on V and stop stage 3; V is played once, with the teacher the
      diagnosis leaves. 3.2's code may be written; `rb_prereg_teacher_v1` is frozen after this ruling's checks.
    - **The checks, on T-hard only (stage 3; V and the panel untouched):**
      - **(A) The collapse.** One traced episode of `calm-082` (the dead `mean|5|0.5` and the live `mean|8|0.5`)
        beside R: per cycle the capacity ratio, the investment asks planned, funded, accepted and delivered, and
        which turn declined them; the first cycle that departs from R and why. Local (one world, one seed).
      - **(B) The split of the distance to the ceiling.** On the 16 T-hard world-episodes: `rb_teacher_future`
        at H 5 and H 8, and the hindsight ceiling (C_buy, C_all; EXP-0156's programs) for R's member. Per
        world: teacher − R, future − teacher (the forecast), C_buy − future (playing a plan through the agents'
        actions, and the horizon), each over R. On a worker.
      - **(C) Run-down.** From the same rows: per world the teacher's r_end over R's, its investment rejection,
        and whether the edge in units goes with lower capacity. A teacher below 0.95 on the gate's run-down
        ratio hands the student a guard failure.
      - The `kbuy` residual trace (the superviser's proposal) may run after (A); `kbuy` is a reported arm.
    - **What each outcome means.** `future` far above the teacher: the forecast is the limit (a better forecast
      rule; hindsight labels are the user's question, ruling 23). `future` level with the teacher and C_buy far
      above: the plan's translation into actions or the horizon is the limit, diagnosed next by which of the
      ceiling's relaxations carries the room. C_buy itself close to R on these worlds: the room is small where
      the gate needs 1.05 / 1.10, and the margins are the user's question. A new cause goes into
      `docs/DIAGNOSTICS.md`.
    - **The tie rule, amended on T-hard data before any V play:** among the settings within 3 SE of the best, a
      setting with a dead episode on T-hard loses to one without; then the pinned order (mean, H 5, w 0.5). On
      attempt 2's rows that names `forecast|mean|8|0.5`. Reason: the pinned order did not read deaths, the
      teacher read's licence does (ruling 26), and T-hard is the set the choice is made on. If the planner
      changes after (A) to (C), the grid is replayed on T-hard and the rule applied again; `choice.json` is
      pinned only then.
30. **The planner schedules investments at the earliest feasible cycle; the grid is replayed on the fixed planner**
    (2026-12-02).
    - **Cause, diagnosed** (check (A) of ruling 29: the traced `calm-082` episode, every row equal to its grid
      row; and the swap rows per world): the program takes `k5_rf5x`'s investment orders as fixed work but
      places that work in the last cycle of the order's lifetime, and the accept turn declines an investment
      bid until the cycle the plan names. `k5_rf5x` opens no new restoration while one is open, so a producer
      restores once in three cycles while degradation runs every cycle. On `calm-082` all 16 investment bids
      are declined at cycle 1 (R accepts 11), 15 are accepted at cycle 3, the capacity ratio is 0.27 at cycle 90
      against R's 0.68; every order was funded, so the fund turn is not involved. The same deferral without
      rejection fits the lower r_end under P|P|P on 12 of 16 T-hard worlds (capped ratio about 0.89) while
      P|R|R and P|P|R keep R's capacity. The teacher as built bought part of its unit edge with capacity.
    - **Ruling: the fix, with no weight and no new setting.** Investment work is fixed at the earliest cycle its
      supplier's capacity allows, restoration before upgrade before inventory expansion, ahead of the consumer
      and input work the program then plans around it; the accept turn accepts an investment bid in that cycle,
      which is the placement cycle whenever capacity allows. Proof before any worker: the `calm-082` trace
      (restoration accepted at placement where capacity allows, the capacity ratio per cycle beside R's), a
      test of an investment order with room at placement, and the reference rows unchanged.
    - **Then, one worker run on T (stage 3):** the grid on every T world with the choice on T-hard by the
      amended tie rule; the swap on T-hard; `rb_teacher_future` at H 5 and H 8 on T-hard (check (B)'s second
      half). The extension is locked and not replayed; the 42 timing is not repeated. Check (C)'s table is
      remade on these rows: per world the r_end ratio to R and the mean of capped ratios beside 0.95. No
      estimate to the director unless the stop is above 6 vCPU-h.
    - **A requirement recorded for stage 3b, not built now:** the planner's accept turn declines every bid it
      did not plan (P|R|P 7 of 16 dead, K|R|P 15 of 16). In DAgger the teacher labels the student's states, and
      a student whose routing departs from the plan would get "decline" on every such bid. Before 3b the accept
      turn must handle bids off the plan (planned bids first, then the default auction's order on the capacity
      left), shown neutral on the teacher read's rows, where no bid is off the plan. One change at a time: the
      replayed grid measures the investment fix alone.
    - **General lesson for the program:** work that is fixed within a window and has no value for being early
      is scheduled at the window's end. The review of the fix lists every such window in the program
      (investment kinds, input deliveries, reservations) and says for each why late is harmless or what was
      changed.
31. **The forecast is not the limit; attempt 3 also measures the horizon, the plan's translation and capacity
    both ways** (2026-12-02).
    - **Finding** (ruling 29's check (B), EXP-0159 `artifacts/ceiling-1`; the director's re-derivation from
      `teacher/ceiling/rows.jsonl` and the grid rows; the planner before ruling 30's fix), per world as a ratio
      to R's member on the 16 T-hard world-episodes:
      - the hindsight ceiling: C_buy median 1.083 (mean 1.125; every world at 1.05 or above, 6 at 1.10 or
        above), C_all median 1.143 (mean 1.237); C_accept and C_route median 1.037;
      - the teacher at H 8: median 1.035; the same program on the realised demand (`future`): median 1.021.
        **Knowing the future adds nothing**, so the forecast is not the limit;
      - on the 9 worlds where the teacher is ahead it takes 0.35 to 0.95 of the room to C_buy (above it on
        `calm-040`, through upgrades C_buy holds at R's); on the three worlds with the largest room
        (`calm-010` 1.36, `shocked-258` 1.29, `calm-109` 1.25) it takes none.
    - **Reading.** On a typical hard world the hindsight room for input buying is 6 to 12% and the planner
      takes about half of it; the mean room sits in three heavily loaded worlds where the planner gains
      nothing. What is left is in the program's horizon or in what the ceiling relaxes (funding, the auction,
      whole sub-orders, reservations), not in the forecast.
    - **Attempt 3 carries three more measures on T-hard** (same worker run, stage 3):
      - **the horizon:** `rb_teacher_future` also at H 16 and H 32 (H 32 dropped if one episode's timing is
        above 10 minutes). `future` rising towards C_buy with H names the horizon;
      - **the plan's translation:** for the chosen setting, through the event record (read-only, ruling of the
        3.2 code), per recipe level the input units planned, asked, funded, accepted and delivered, and per
        investment kind the orders placed, accepted and applied. A plan that is asked but not funded names the
        fund; funded but not accepted or not delivered names the auction or the reservations;
      - **capacity both ways:** every arm's row carries r_end (current over max), the same ratio against the
        max at reset capped at 1 per producer and capacity type (equal to r for a stack that never upgrades),
        and the absolute current and max capacity at reset and at the end.
      Launch without asking unless the stop is above 8 vCPU-h.
    - **The run-down measure is a question for the user, asked with attempt 3's rows.** The gate's run-down
      guard (ADR-0072) reads r = current over max; a stack that upgrades more ends with a lower r and more
      working capacity (`calm-064`, traced: 6,601 of 9,124 against R's 4,607 of 5,444). Whether the guard should
      read capacity against what the stack started with is what the gate measures, so it is the user's; it
      would be a new parameter version of the frozen v3 set with the reference members' statistic replayed
      (about 3 vCPU-h for the development split). No gate code changes before the answer; the teacher read
      reports both readings.
32. **EXP-0158 attempt 4 measures a diverged fit, not imitation; the cause is found before any next attempt**
    (2026-12-07).
    - **Finding** (the director's read of `artifacts/attempt-4/imit/fit.json` and `monitor_rows.jsonl`): both
      stacks read `not_faithful` at 12 (split 1,461 units against the reference's 4,641, 12 of 96 dead; whole 0
      units in 96 of 96 episodes with no stock held at all), and the per-epoch curves say why:
      - **split:** the orderer's training loss goes 0.78 → 1.6e8 → 2.3e12 → 1.6e19 from epoch 2; from epoch 3
        every other head's training and held-out loss is constant to four digits. The weights stopped moving
        under an orderer loss that had run away;
      - **whole:** every head improves to epoch 5 (the orderer flat at 1.37, as a drawn target allows), then
        every head diverges from epoch 6 to 8 (gates 0.07 → 1,066, orderer 1.37 → 46,333);
      - the fit is Adam at a constant 3e-3, one global gradient clip at 1.0, 20 epochs, and **the last epoch's
        weights are the ones played**. The best held-out epochs were 1 to 3 (split) and 4 to 7 (whole).
      The monitor rows are valid rows of unusable networks. The 42 mode did not start, as ruled.
    - **Ruling: no reading of imitation from this run, and no next attempt until the mechanism is named**
      (CLAUDE.md, root cause first). The discriminating check: the split fit replayed through epoch 2 with a
      per-step record (loss per head, gradient norm per head before the clip, the largest orderer logit, the
      first non-finite value and its batch's sample ids), and the same for the whole fit around its departure.
      It separates a degenerate sample or mask (one batch, a jump) from an unstable optimisation (growth over
      many steps). On a worker; stage 1.
    - **Required of the next attempt whatever the mechanism:**
      - a checkpoint per epoch, and the played checkpoint chosen by a rule on the held-out curves stated before
        the run;
      - a divergence stop: the fit ends when a head's training loss passes ten times its first-epoch value, and
        the run reports it instead of playing the monitor;
      - the curves are read before the monitor is paid for.
    - **A second observation, held until the first is fixed:** before any divergence the accept head's held-out
      loss is far above its training loss (split 1.17 against 0.48, above a coin's 0.69; whole 0.56 against
      0.29). T is mostly easy worlds (5 of 48 `ws_loaded` 12 worlds are T-hard) and V at 12 is hard worlds, so
      the accept decisions V needs may be rare in T. Not acted on now.
    - **Stage 1** has billed about 15.9 of 32.
33. **Attempt 5 of the imitation: the fit is repaired where the trace says, and the hard training worlds join
    T** (2026-12-07).
    - **Cause, diagnosed** (ruling 32's per-step replay, EXP-0158 `artifacts/fit-trace-1`, DIAGNOSTICS 53; the
      replay equals attempt 4's curves): the orderer's logits of one slot drift together. Softmax
      cross-entropy sees only their differences, so nothing pulls a shared offset back; under Adam at 3e-3 the
      largest logit goes 390 → 98,000 → 1.8e17 (split) and reaches 3e5 by epoch 3 (whole), and when the spread
      within a slot falls to float32's resolution of the offset (2e-7) the loss explodes, at epoch 2 (split)
      and 6 (whole). The network is well scaled before training (largest logit 0.045). The orderer under its
      own clip diverges on the same curve; the joint clip is what carries the damage to the other heads (the
      producer's share of the clipped norm falls to 5e-5). At lr 1e-3 nothing diverges in the window but the
      offset still stands at 300 to 400.
    - **The fit of attempt 5:**
      - **the offset is removed, not centred at the output** (centring values that still drift is the same
        cancellation): a parametrisation in which no term shared by a slot's options enters the score, or a
        penalty on each slot's mean logit with one coefficient fixed before the run. Proof before any worker:
        on the local fit the largest logit stays flat from step 1, and the decisions at initialisation are
        unchanged;
      - lr 1e-3 decaying to 1e-4 over the 20 epochs;
      - a checkpoint per epoch; the played checkpoint is the epoch with the lowest equal-weight mean over heads
        of the held-out loss divided by that head's first-epoch held-out loss, the earlier epoch on a tie;
      - the fit stops when a head's training loss passes ten times its first-epoch value or the largest
        orderer logit passes ten times its first-epoch maximum; the run then reports and plays no monitor;
      - the monitor starts only after the curves pass that stop.
    - **The training set.** Counted from attempt 4's records: accept declines are 7.5% of labels in T outside
      T-hard, 17% in T-hard and 16% in V's held-out records; restoration fires in 25%, 50% and 41%; the mean
      input fraction is 0.21, 0.60 and 0.42. T is mostly easy worlds and V at 12 looks like T-hard, of which
      T holds 5. **The 11 T-hard worlds of the extension (ruling 24) join imitation's T**: they are training
      worlds, reserved as such. No weighting and no further mining now. Every epoch's training and held-out
      losses are also reported for T-hard apart from the rest of T, so an under-fit on hard worlds is seen in
      the curves; denser hard worlds or weights are decided from them.
    - **Unchanged:** both stacks, 20 epochs at most, V at 12 with both replicates, the reading's rule, and the
      42 mode after a stack reads `faithful` at 12 (ruling 27).
    - **Budget.** Stage 1 has billed 17.17. Its allowance goes from 32 to 35 (reserve 13.127 → 10.127): the
      main run's stop must fit 30 less what is billed, the 42 mode's stop 35 less what is billed (launch
      arguments, ruling 28).
34. **The fixed planner is ahead of R on T-hard; the tie rule's last form; one diagnosis before the V read**
    (2026-12-07).
    - **Finding** (EXP-0159 attempt 3, valid, recompute MATCH; the director's re-derivation from
      `artifacts/attempt-3/teacher/{grid,ceiling,funnel}/rows.jsonl`), ratios to R per world on the 16 T-hard
      world-episodes:
      - every setting is ahead in the mean (+263 to +417 units; mean ratio 1.050 to 1.061, median 1.058 to
        1.062; 8 to 10 worlds at 1.05 or above; no death). `mean|5|0.9` and `periodic|5|0.9` are ahead on 16 of
        16 (+400 ± 112 and +417 ± 122); `mean|5|0.5` on 12 of 16 (+263 ± 162, 0.90 on `calm-064`);
      - **the horizon is not the limit either:** `rb_teacher_future` reads 1.058, 1.057, 1.064 and 1.059 at
        H 5, 8, 16 and 32;
      - **on the typical worlds the planner now takes 0.75 to 1.1 of the room to C_buy** (10 worlds); on
        `calm-010`, `shocked-258` and `calm-109` (C_buy 1.25 to 1.36) it takes 0.01 to 0.12, and 0.2 to 0.4 on
        `calm-064`, `shocked-275` and `calm-021`;
      - **the plan's translation loses nothing:** the planner's input units are funded 100%, accepted 97 to
        100% and delivered 89 to 99% (R's: accepted 68 to 99%, delivered 62 to 97%); in the three large-room
        worlds both stacks' inputs are accepted and delivered at 95 to 100%. Nothing is clipped at decoding;
      - in those three worlds the ceiling's own chain puts the room in its buying step (C_route 1.015 to 1.02,
        C_buy 1.25 to 1.36) while neither stack asks for more inputs and every ask is served.
    - **Capacity** (`mean|5|0.9` against R's member): r_end capped ratio 0.963 (7 worlds below 0.95); working
      capacity at the end over R's 0.969 capped (mean 1.063; 5 worlds at 0.90 to 0.93, the large worlds at 1.2
      to 1.4). The max capacity grows about 7 times over an episode in both stacks, so the ratio against the
      max at reset (ruling 31's r0) reads 1.00 for everyone and decides nothing. The measure goes to the user
      with these numbers.
    - **The tie rule, its last form (chosen on T-hard, before any V play):** highest mean units; settings
      within 3 SE of it tie; among ties no dead episode first, then the most T-hard world-episodes ahead of R,
      then mean before periodic, H 5 before 8, w 0.5 before 0.9. On attempt 3's rows: `forecast|mean|5|0.9`.
      Reason: a teacher is copied decision by decision, and the read's licence is a 3 SE rule over worlds; a
      setting that trails R on four worlds is the worse teacher among equals. The rule is not amended again.
    - **Before the 3.2 freeze, one diagnosis on T (local, single-episode):** on `calm-010`, `shocked-258` and
      `calm-109`, what C_buy's solution does that the planner's play does not: per cycle the consumer units
      made, the assembly and the input-making capacity used against available, the stock against the inventory
      limit, the inputs asked. It names the constraint the planner's program has and the ceiling lacks (or the
      ceiling's relaxation that no play can reach). If the planner changes, the grid is replayed; V is played
      once.
    - **3.2's reported cells add** the working capacity at the end over R's member's (capped mean per cell),
      beside r_end's ratio.
35. **The user's decision on the run-down measure: working capacity against the reference** (2026-12-07, by the
    ask tool, with ruling 34's numbers).
    - **Decision:** the gate's run-down guard reads the candidate's working (current) capacity at the end of
      the episode over the hindsight-baseline member's, in absolute units, with the margin 0.95 unchanged. The
      share of installed capacity in working order (r = current over max, ADR-0072's statistic) becomes a
      reported value. Reason given to the user: in the hard worlds the max capacity grows about 7 times per
      episode, so r reads a stack that upgrades more as run down while it leaves more working capacity, and
      passes a stack that invests less; under-investing, like under-restoring, takes units now from capacity
      later.
    - **What it means here, now:** the teacher read (3.2) and attempt 3's tables report the working-capacity
      ratio as the gate-relevant reading (capped mean per cell beside 0.95) and r_end's ratio beside it. On
      T-hard `forecast|mean|5|0.9` reads 0.969.
    - **The gate change is add-gate-v3's** (its own ruling, an ADR that supersedes ADR-0072's statistic, the
      episode statistic, a new parameter version of the frozen v3 set, v1 / v2 / v3 files byte-identical). It
      is written when the implementer's tree is quiet, because those documents are test inputs; nothing in the
      gate's code changes before it. Form to pin there: per world-episode the candidate's replicate-mean total
      working capacity at the end over the baseline member's, per capacity type and averaged over types,
      min(1, ·), 1 when the reference's is 0; world = mean over episodes; cell = equal-weight mean ≥ 0.95, gate
      and guard cells apart; an unmeasurable candidate fails closed. It is needed before the development
      report, not before stage 3.
36. **Attempt 5's size step: the allowance moves again, from stage 3's share** (2026-12-07).
    - **Finding** (EXP-0158 `artifacts/attempt-5/size.log`): estimate 9.36 vCPU-h, stop 14.04, room 12.34
      (30 less 17.656 billed); exit 3, nothing trained; stage 1 billed 17.73 after the timing worker. The fit is
      priced at 14,903 CPU-s for 1.59 million decisions (the 11 T-hard worlds added); attempt 4's run came in at
      about 0.7 of its estimate. The refusal reached the director 2.5 hours late: the superviser's message was
      not delivered.
    - **Ruling:** the main run's stop must fit 33.5 less what is billed, the 42 mode's stop 39.5 less what is
      billed; stage 1's allowance goes from 35 to 40, taken from stage 3's 50 (now 45; it has billed about 9
      and its DAgger is not licensed yet). The reserve stays 10.127. The plan is unchanged. The timing of
      attempt 5 is reused when the driver accepts it under the unchanged pin, so no third timing is paid for.
    - **From now on a size refusal on a stop within 20% of its room is the superviser's to resolve** by
      raising the launch allowance inside the stage's share and telling the director after; only a larger gap
      or a stage's share itself comes to the director first.
37. **The user's decision: the per-ask replenishment cap is an action limit and is removed** (2026-12-07, by the
    ask tool).
    - **Finding** (ruling 34's diagnosis; EXP-0159 RESULT and DIAGNOSTICS 54, scripts `notes/3.1-scripts/
      c_buy_trace.py`, `c_buy_cap_keys.py`, `c_buy_capped.py`; local, one episode per world): on `calm-010`,
      `shocked-258` and `calm-109` the teacher's input asks sit at the producer's `max_replenish` on 98%, 95% and
      85% of asks. The env's decode and the hand-written planner cap one input ask there; the domain does not
      check it; the planner's program carries it as `ask_cap`; the hindsight ceiling has no such cap and buys
      about 1.3 times the inputs. C_buy solved again with the cap: 16,220 / 17,517 / 13,676 against the
      teacher's 15,914 / 17,404 / 13,761 and C_buy's 21,522 / 22,257 / 16,762. Capacity (about 20% used) and
      the inventory limits do not bind. The cap is drawn once per producer (8 to 14 units; no lever multiplies it: corrected
      2026-12-07 by the audit) and does not grow while capacity grows about 7 times per episode.
    - **Decision (user):** `max_replenish` is the scale of an action, not a rule of the economy. An input ask is
      limited by the room in the buyer's inventory, by its budget and by its suppliers, and by nothing else.
    - **How it is built (the director's rules for it):**
      - an opt-in setting, off by default, every existing path byte-identical when off, with its own ADR; the
        configured value stays the unit of the action's scale, so a record made under the cap means the same
        ask (EXP-0158's records and fits stay valid); under the setting an action may ask above it, up to the
        inventory headroom. Any bound the encoding still needs must not bind in the ceiling's solutions on
        T-hard (checked);
      - **the reference grows with it:** `k5_rf5x` without the cap is a new hand-written member (its own name,
        in the glossary). R becomes the largest of the capped and the uncapped members' units per world-episode,
        on T and in the teacher read; the frozen roster's members keep their rows (a neutrality sample shows
        the setting does not move a capped member);
      - **the teacher's program drops `ask_cap`** under the setting; the grid is replayed on T (EXP-0159
        attempt 4: the four reference members, the eight settings, the tie rule of ruling 34 unchanged, the
        `future` arm at H 5, the funnel; the ceiling's rows stand, it never had the cap);
      - **the teacher read (3.2)** is frozen after that replay, with R as above (the uncapped members played on
        its world-episodes; the capped ones still checked against EXP-0156's rows);
      - **the imitation (attempt 5) runs as planned:** its question (can the networks reproduce a hand-written
        stack at all) does not depend on the cap.
    - **The gate** gets the uncapped member in its roster and the setting on its worlds in the same revision as
      ruling 35's run-down statistic (add-gate-v3: one ruling, one partial screen of the new members, the
      re-derivation; written when the tree is quiet).
    - **Records:** `docs/world-assumptions.md` lists the cap as an assumption that was never stated and its
      removal; DIAGNOSTICS 54 names the decision.
38. **Imitation attempt 5: the producer and orderer heads are faithful at 12; the accept head is refitted alone**
    (2026-12-07).
    - **Finding** (EXP-0158 `artifacts/attempt-5/run`, valid, recompute MATCH; the director read `fit.json` and
      the monitor rows): no divergence, the slot-mean offset falls (0.67 → 0.21 split), played epochs 12 and 14.
      On V at 12 each stack with the **default** accept turn is level with its teacher (split 4,575 against
      4,641 units, consumer rejection 10.3% against 10.3%, r_end 0.74 against 0.74; whole −1 unit). With the
      learned turn heads both stacks lose about 11 to 12% (−524, SE 168; −502, SE 173) and read `not_faithful`.
      The accept head is the only head whose held-out loss does not fall (split 1.0 to 1.15 through every
      epoch, above a coin's 0.69, while its training loss falls 0.80 → 0.45), and it is the head with the
      audit's defect C1 (its normaliser never fitted, the clip at 5 on raw log values).
    - **Ruling: one run that discriminates and, if the cause is confirmed, also reads.** The turn heads are
      refitted alone on attempt 5's records, the trunks frozen at the played epochs:
      - arm A as run (it must reproduce attempt 5's accept curve; that validates the harness);
      - arm B with every normaliser fitted (C1 fixed).
      **The line, stated now:** B's held-out accept loss at its chosen epoch is below 0.69 for the split stack
      and at least 20% below A's for both stacks. If it holds, the same run plays B on V at 12 (both
      replicates; the default-accept rows must equal attempt 5's, since the trunks are frozen), reads
      `faithful` by the unchanged rule, and the pinned 42 mode follows for a faithful stack. If it does not
      hold, no monitor is played and the curves come to the director: the cause is then the shift between T
      and V or what the head is shown, not the normaliser.
    - **Why not a full attempt 6:** the trunks are already faithful and frozen trunks keep them so; a full
      refit costs about 9.5 vCPU-h to change one head.
    - **Stage 1** has billed 28.26 of 40.
39. **The uncapped replay: the reference rises 17%, the teacher stays 5 to 6% ahead; the teacher read is
    scheduled** (2026-12-07).
    - **Finding** (EXP-0159 attempt 4, valid, recompute MATCH; the director's re-derivation from
      `artifacts/attempt-4/teacher/grid/rows.jsonl`), T-hard, 16 world-episodes:
      - **the cap was worth 17% of the hand-written stack's units** (R 8,205 → 9,614; `k5_rf5x_nocap` ×
        `makeable_split` sets R on 9 worlds) and far more where it bound: `calm-010` 15,841 → 24,550,
        `shocked-258` 17,290 → 23,725, `calm-109` 13,371 → 16,375, `calm-040` 12,151 → 15,032. The 166 capped
        rows equal attempt 3's. On T's 43 easy `ws_loaded` worlds the uncapped member is 0.9% below the capped
        one;
      - **every teacher setting is ahead of the new R on 16 of 16** (+514 to +562 units, 4.5 to 5.5 SE; mean
        ratio 1.057 to 1.060, the lowest world 1.03; no death). By regime for the chosen setting: calm 1.057
        (7 of 11 worlds at 1.05 or above), shocked 1.059 (none of 5 at 1.10). All of T: +143 ± 29, ahead on 73
        of 83;
      - the tie rule of ruling 34 names `forecast|mean|5|0.5` (all eight tie and all are ahead on 16);
      - `future` − teacher is +0.09% of R: the forecast is still not the limit;
      - **working capacity at the end over R's member: capped mean 0.952, 8 of 16 worlds below 0.95** (0.87 to
        0.94); the teacher fires fewer upgrades than the uncapped member on most loaded worlds and holds 0.4
        of its stock. It is at the line of the guard the user chose (ruling 35);
      - the audit's cells: the headroom rule cuts 0 units; no ask at the box's edge (largest one-cycle
        purchase in the ceiling's solutions 20.9 × `max_replenish`); the capped member's cost cap binds 0
        times; **the largest bid list is 64, the accept turn's slot count, with 4 bids past it in all**;
        producers with max ≤ 10 at reset are 1.65 per world and make 9.4% of the units.
    - **Ruling: the teacher read (3.2) is frozen and played now,** on `forecast|mean|5|0.5` under the
      `headroom` setting, R as ruling 37 says. Added to its reported cells: per arm and size the largest bid
      list and the count past the slots; the hindsight ceiling's shares carry a note that EXP-0156's bounds
      hold the capped member's capacity path, so a share above 1 is not an error. Stage 3; the superviser
      launches inside its stop rule.
    - **The accept turn's slot counts are raised before anything at 42 producers decides** (an opt-in setting
      beside `replenish_bound`, the default unchanged): at 12 producers the lists already reach 64. It comes
      before DAgger's records, the 42 transfer read under the setting and the gate's revision. The 42 cells of
      the teacher read are reported with their counts past the slots.
    - **For the gate's revision (director's text, after 3.2 is launched):** the working-capacity statistic
      (ruling 35), the `headroom` setting with `k5_rf5x_nocap` members in the roster (ruling 37), and the slot
      counts. The uncapped member lifts the hindsight baseline on loaded worlds by tens of percent, so the
      frozen v3 screen's baselines there are superseded.
    - **What the teacher's numbers say about the gate's margins:** against the best of four hand-written
      members the teacher is at 1.06 on calm and on shocked hard worlds; the gate asks 1.05 and 1.10 against
      the best of a larger roster, and a student sits at or below its teacher. The margins go to the user
      with the V read's numbers.
40. **The user's decision: the size of an investment is the producer's choice; the teacher read waits for it**
    (2026-12-07, by the ask tool).
    - **Finding** (the audit's A1 and A6, with EXP-0159 attempt 4's rows): degradation is a share of max
      capacity and one restoration returns a fixed amount, one order at a time, so a producer cannot hold a max
      above 100 × `restores` / rate. On T-hard 3.5 (teacher), 4.0 and 6.4 (the uncapped members) of 12
      producers end at or above 0.9 of it, up to 8 to 11 on the most loaded worlds; 0.8 to 1.7 on all of T.
      `k5_rf5x` refuses an upgrade past it and the teacher plays its gates. Upgrade and expansion steps are
      constants too, one order of each kind at a time. The hindsight ceiling puts as much room in free
      investments as in buying (C_all − C_buy: +6% on the median T-hard world, +11% on the mean).
    - **Decision (user):** restoration, upgrade and inventory expansion may each be ordered for several units
      in a cycle, with the product and the tokens in proportion. Keeping a large producer in order costs in
      proportion; there is no hidden ceiling on its size; an investment's size becomes an agent's decision.
    - **How it is done:** its own OpenSpec change, written by the director (new domain code behind an opt-in
      setting and an ADR, the action's encoding with a watched bound, a hand-written member that sizes its
      investments so the reference is not held back, the teacher's program with investments as plan variables,
      the ceiling restated). The rules of ruling 37 apply: off is byte-identical, records stay valid.
    - **What it changes in this change's order:**
      - **the teacher read (3.2) is not played now** (ruling 39's launch is withdrawn before any worker was
        created): the reference, the teacher and the ceiling all change with the rule, DAgger would train a
        student for a world about to change, and V is not played before the rules of this round are settled;
      - EXP-0159's grid is replayed on T after the change, then 3.2, then stage 3b;
      - the accept-head check (ruling 38) goes ahead: whether the networks can reproduce a hand-written
        stack does not depend on the rule;
      - the accept turn's slot counts (ruling 39) are raised in the same build;
      - **the gate has one revision:** the working-capacity statistic, the `headroom` setting, the uncapped
        and sized members, the slot counts. It is written after this change's rule is built.
41. **The user parks the sizing rule; the teacher read is played now; investments become the teacher's decision
    under today's rule** (2026-12-07, by the ask tool; it replaces ruling 40's order of work).
    - **Finding** (add-sized-investments `notes/1.2.md` and the superviser's table of 2026-12-07, local solves of
      `C_all` on R's capped play): with one unit of each investment kind per cycle the hindsight ceiling serves
      97.6 to 99.2% of the consumer units ordered on seven T-hard worlds, the four with most producers at the
      sustainable max among them (`calm-021`, `calm-044`, `calm-069`, `shocked-307`); lifting the size bound
      adds 0.26 to 1.37%. On the same worlds the uncapped teacher serves 84.1 to 94.3% and R 79.1 to 89.4%. The
      capacity today's rule can sustain is enough for nearly all demand; what the teacher leaves is in which
      investments are made and when, and in the chain's coordination. The director had offered `C_all − C_buy`
      to the user as an argument for sizes; it is reachable under today's rule, and the user was told so.
      A caveat the ceiling cannot show: it relaxes the auction, tokens, order life and the one-open-order rule,
      so more capacity could still cover a real stack's imperfect coordination.
    - **Decision (user):** the sizing rule is parked. `add-sized-investments` stays as written and is not built.
      "One unit of each investment kind per order, one open order per kind" is recorded as a stated rule of the
      world (`docs/world-assumptions.md`, the audit's A1 and A6), so it is no longer implicit.
    - **The order of work now:**
      1. **The teacher read (3.2) is frozen and played** as ruling 39 said: `forecast|mean|5|0.5` under
         `headroom`, R with the uncapped members, the working-capacity cell, the bid lists and counts past the
         slots per arm and size. Its 12-producer cells decide; the 42 cells are reported.
      2. **The accept turn's slot counts** are built here as a code task (the form and the counts' rule of
         add-sized-investments D12; the timing play of its note 1.2): before DAgger's records, any deciding
         read at 42 and the gate's revision.
      3. **The teacher decides investments (stage B), under today's rule:** which of restoration, upgrade and
         inventory expansion a producer orders and when become variables of the planner's program, one unit
         each, with a value for capacity at the horizon's end. First a note to the director (the terminal
         value and why), then a reported arm on T, promoted by ruling 34's rule only if it is ahead of the
         present teacher on T-hard with working capacity not lower. A promoted teacher gets its own read on V;
         a second pre-registered read of a teacher chosen on T is not tuning on V.
      4. **The gate's single revision** no longer waits: the working-capacity statistic (ruling 35), `headroom`
         with the `k5_rf5x_nocap` members (ruling 37), the slot counts. The director writes it once 3.2 is
         launched.
42. **A correction to ruling 41's evidence; the ceiling for investments is solved again with capacity kept; stage
    B's answers** (2026-12-07).
    - **Finding** (`notes/stage-b.md`, the same seven worlds, `C_all` on R's capped play): the ceiling reaches its
      97.6 to 99.2% by upgrading and restoring almost every producer almost every cycle (about 1,100 upgrades of
      1,200 producer-cycles against the gates' 93 to 214), ends with 4.7 to 10 times R's max capacity, and
      leaves the raw and intermediate producers at **zero working capacity at the end** on all seven worlds
      (R keeps 846 to 1,750). It pays no tokens for investments and capacity has no value to it after the
      horizon. Every such play fails the working-capacity guard the user chose (ruling 35).
    - **What is corrected.** Ruling 41 said the capacity today's rule can sustain is enough for nearly all
      demand. `C_all` does not sustain capacity; it spends it. So its 98 to 99% neither shows that today's rule
      is enough nor that sizes are worthless, and `C_all − C_buy` overstates the room in investments on two
      counts (truncation at the horizon, free investments). The user's decision to park the sizing rule
      stands (nothing is built) and the user is told that its evidence was weaker than stated.
    - **The check that settles both questions** (local, minutes): `C_all` with one more row, the working
      capacity of every producer at the episode's end at or above 0.95 of R's (the guard's own reference),
      solved with one unit per kind per cycle and with the size bound lifted, on the seven worlds; beside
      `C_buy`, R and the uncapped teacher. It gives the room in investments a stack that keeps its capacity
      could reach, and what sizes add to it. Its numbers go to the user.
    - **Stage B, the director's answers to the note's three questions:**
      1. *The terminal value.* The path form, **times the producer's trailing utilisation** (the share of its
         capacity worked over the window the forecast uses, at most 1). The plays work about 20% of capacity
         (ruling 34's diagnosis), so a unit of idle capacity serves nothing and the plain path form would buy
         capacity nobody uses. No weight is chosen on data. The plain path form is a second, reported arm on
         T-hard only; a weight chosen on T (the note's (b)) only on the director's go.
      2. *Later cycles' budget:* the trailing mean.
      3. *R keeps `k5_rf5x`'s gates; only the teacher decides investments:* agreed.
      The arm's read also reports, per world, upgrades and restorations applied beside R's, the share of the
      producers' budgets spent on investments, and the working-capacity ratio. No code before the check above
      is read: if the room with capacity kept is small, stage B is not built.
43. **The ceiling keeps its numbers with capacity kept; the reference is re-derived under the user's guard before
    V is played** (2026-12-07).
    - **Finding** (ruling 42's check, the seven worlds, local): with the row "every producer's working capacity
      at the end ≥ 0.95 × R's" `C_all` is feasible everywhere and its units are identical to the last digit;
      the run-down to zero was the solver's indifference. So ruling 41's evidence holds after all: under
      today's one-unit rule the ceiling serves 97.6 to 99.2% of the units ordered with capacity kept, **5.1 to
      16.0% above the uncapped teacher**, and sizes add 0.26 to 1.37%. It gets there with about 1,100 upgrades
      and 1,070 restorations per world against R's 93 to 224 and 564 to 878, ending at 4.7 to 9.9 times R's
      max capacity. Tokens are not priced in it.
    - **What follows for the reference.** `k5_rf5x` drops every upgrade its plan chooses once the producer
      would pass the sustainable max (`upgrade_cap`, rf4 / rf5; `eval/baselines.py:464-490`). That refusal was
      added to keep r = current / max up, the statistic of the old run-down guard. The user's guard reads
      working capacity (ruling 35), under which an upgrade past that point is not a fault, and the ceiling's
      solutions upgrade five to ten times more. The strongest hand-written member under the new guard may be
      one without the refusal, and neither R nor the teacher's investment gates have been tested without it.
    - **Ruling: one check on T-hard before the teacher read is played.** On the 16 T-hard world-episodes under
      `headroom`: `k5_rf5x_nocap` with the upgrade refusal off (the existing rf3 rule at k = 5, nothing else
      changed), × `makeable_split` and × MWWk, beside attempt 4's rows. Reported per world: units against R and
      against the teacher, working capacity at the end against R's, upgrades and restorations applied, deaths,
      and in the present members' plays how many chosen upgrades the refusal dropped. A small worker; stage 3.
      - If the member without the refusal is ahead of R on T-hard by 3 SE over worlds with working capacity
        not lower and deaths not worse, it joins R (its own name in the glossary), the teacher plays its
        gates, the grid is replayed on T-hard, and **3.2 is frozen again on that** before any V play.
      - If it is not ahead, R and 3.2 stand as frozen (`274187a6`) and 3.2 launches.
    - **3.2's launch waits for that check** (hours, not days). The accept check is not affected.
    - **Stage B is worth building** (the director's answer to the superviser): 5 to 16% of room over the present
      teacher for a stack that keeps its capacity. Its code comes after the check above, because the gates the
      teacher starts from may change; ruling 42's answers on the terminal value, the budget and R stand.
44. **At 42 producers the accept turn's slots decline most bids: no 42-producer play under producer turns is read
    until the slots are raised** (2026-12-07).
    - **Finding** (the superviser's dry run with the slot setting, af0b3f0c, horizon 12): at 42 producers the
      reference's bid list of a producer-cycle reaches 183 and 1,713 bids fall past today's 64 slots in 12
      cycles (the teacher's list reaches 77). At 12 producers the lists stay near 64. Under producer turns a bid
      past the slots is declined for every stack, the default accept policy included (the audit's A4).
    - **What it invalidates:** every 42-producer row played under producer turns so far: EXP-0156's 42 cells
      (R's plays and the ceiling built on them, and the 42 ratios quoted from them), EXP-0159's 42 timing rows,
      and any 42 monitor of the imitation. Their records say so. The gate's v3 screen (EXP-0154) is not
      touched: the gate harness, the pre-screen and the registry play the plain auction (no `producer_turns`
      in them or in `worlds_v3.json`).
    - **Rulings:**
      - the imitation's 42 mode does not play in the running accept check (no allowance is raised for it); the
        42 transfer read waits for `accept_slots`;
      - **the teacher read (3.2) plays its 12-producer cells only**; its 42 cells are cut by this ruling, not on
        cost. At 12 it keeps 64 / 48 / 48, so its neutrality check against EXP-0156's rows holds, and reports
        the count past the slots per arm;
      - the slot timing play shares the small worker of ruling 43's check;
      - 42-producer work under producer turns (a ceiling, a teacher read, DAgger's records, the transfer read)
        starts again only under the raised slots, with a new reference play at 42.
    - **For the gate's revision:** a learned stack plays its turn heads only under producer turns, so a
      candidate's report sets them, with the raised slots; the roster's rows under the plain auction stay.
45. **Corrections to ruling 44, and the caveat on earlier 42-producer rows** (2026-12-07).
    - **Corrected:** EXP-0156's 42 cells were played on the plain env (`plan_ceiling_read._play`), without
      producer turns, so R's plays and the ceiling at 42 stand and carry no mark. The figure of 183 bids came
      from a dry run of the reference under turns.
    - **So the teacher read (3.2) keeps its 42 cells, reported:** R as in EXP-0156 (plain env, neutrality
      checked), and the arms that need producer turns (the teacher's) under `accept_slots` with the counts the
      timing play gives, so no bid of theirs is declined by a slot. Its 12-producer cells stay on 64 / 48 / 48
      and decide.
    - **The counter overstates:** `turn_beyond_k` also counts fund requests past the fund slots and
      reservations or claims past their slots, which keep default order and are not declined; only bids past
      64 are declined. A non-zero count means "possibly affected".
    - **The caveat on earlier records** (the superviser's table of the committed rows, no replay), approved:
      - "possibly affected at 42, with the counts" on EXP-0131, 0137, 0139, 0140, 0141, 0142, 0143, 0144 and
        0146; where a learned stack under turns was ahead of the hand-written stack on the plain auction the
        reading is conservative (the slots could only hold the learned stack back): EXP-0131, **EXP-0137's
        `better` at 42**, EXP-0139's `holds`, EXP-0143's and EXP-0146's edges;
      - two `parity` readings may understate the learned arm: EXP-0146 at TTL 4 and EXP-0137's `imit`;
      - most exposed: EXP-0142 (`f40_def`, counts up to 14,602, reported only) and the deciding 42 cells of
        EXP-0140 / 0141 (3 of 48 rows with a count, the largest 162);
      - EXP-0133: unknown, its fork rows carry no counter; EXP-0159: its 42 timing rows ran under turns
        without a counter and no reading rests on them; no mark on EXP-0119, 0147 and 0156.
      Where a record's rows tell declined bids from reordered claims the caveat says which; otherwise it says
      that they do not. Frozen records keep their readings; the caveat is added, nothing is recomputed.
46. **The learned accept head lacks the one quantity its teacher decides on; stage 1's base is the default-accept
    stack** (2026-12-07).
    - **Finding** (EXP-0158 `attempt-5-accept`, ruling 38's check, and the per-bid diagnostic from the records):
      - the check reads `does_not_hold`: with the turn heads' normaliser fitted (the audit's C1) the held-out
        accept loss moves 1 to 2% (split 1.029 → 1.005, whole 0.521 → 0.515) against a line of 0.8 × arm A;
        arm A reproduced attempt 5 exactly. That loss is summed over a decision's bids, so the line's 0.69
        clause was stated against a sum and only the relative clause reads;
      - per bid the head is accurate (93 to 96% on the loaded groups against 83% for the common label), not
        overfitted (held-out close to training) and not held back by the slots (6 of 34,633 decisions pass 64);
      - **the default turn's rule reproduces the label on 100.0% of bids in every group:** price order, a bid
        accepted while it fits what the earlier accepted ones leave. The head's bid row carries whether the bid
        fits the whole new-work budget alone and the budget's total, **not what the higher-priced bids leave**
        (`train/m6_gnn.py:438` ff.); its rows meet in one soft-attention layer, which cannot form a
        price-ordered prefix sum against a budget;
      - the errors sit where that quantity decides (figures of the full pass over the records, 1e9902b9; a
        first one-file pass gave 18.7 to 20.9% and 9.5 to 20.2%): bids that fit alone and are declined because
        higher bids took the room are 12 to 16% of bids on the loaded groups, and the head is wrong on 13 to
        31% of them; the error rate rises with the bid's price rank (V `ws_loaded`, split stack: 1.2% at ranks
        0 to 4, 5.0% at 5 to 14, 10.6% at 15 to 63; whole stack 4.5%, 10.2%, 29.2%). At the top of a list the
        errors are mostly false declines, deeper mostly false accepts (54 to 60% of all errors). In closed
        loop the 4 to 6.5% of wrong bids cost 11 to 12% of units.
    - **Rulings:**
      - **no further fit of the accept head in stage 1.** The base stack of stage 1 is the default-accept
        stack: producer and orderer heads learned, turns by the domain's default policies. At 12 it is level
        with its teacher on units, deaths, working capacity and full orders (attempt 5). The record reads
        "producer and orderer heads faithful at 12 under the default accept turn; the learned accept head not
        faithful: its input lacks the capacity left after the higher-priced bids";
      - **the learned accept head moves to stage 4** with two changes decided now: the bid row gains the
        capacity left after the higher-priced bids (or their cumulative need), and the head learns a correction
        on top of the default decision, so it is exact at initialisation;
      - **the 42 transfer read** is for the default-accept stacks, under `accept_slots`; its allowance comes
        from stage 4's share, the estimate to the director first;
      - a DIAGNOSTICS entry: a learned head that lacks the quantity its teacher's rule is stated in is
        accurate per item and wrong where the rule binds; the check is whether the rule alone reproduces the
        label and whether the input carries the rule's quantity.
    - **Stage 1** has billed 36.38 of 40.

47. **The upgrade refusal stays; the slot counts at 42 are 1,024 / 128 / 96; the teacher read is frozen again for
    the slots only and launches** (2026-12-07).
    - **Finding 1, ruling 43's check** (EXP-0161 `check`, a ccx23, 96 rows, recompute MATCH, neutrality: the 64
      present members' rows equal attempt 4's; the director recomputed the reading from `rows.jsonl`): the member
      without the upgrade refusal is **`not_ahead`**. Best of its two rows against R per world-episode on the 16
      T-hard world-episodes: mean −279 units (−2.9%), SE 157; ahead on 0, equal on 5, behind on 11; working
      capacity at the end 0.83 of R's member's (capped mean; under 0.95 on 10 of 16); no death on either side.
      Like for like, the refusal off against on with the same orderer: −2.6% with `makeable_split` (4 ahead, 6
      equal, 6 behind, the worst −2,075 units) and −10.4% with MWWk (13 of 16 behind, the worst −4,806); upgrades
      applied +23% and +42%, **restorations applied unchanged** (11,708 against 11,720; 12,835 against 12,813),
      working capacity at the end 0.81 and 0.75 of the member's with the refusal.
    - **What it means.** Ruling 43 said the refusal "was added to keep r = current / max up". The rows say it
      also protects units under today's rule: an upgrade raises max, degradation is a share of max, a restoration
      returns a fixed number of units one order at a time (the audit's A1), and these members do not restore more
      when they upgrade more, so absolute working capacity falls. The ceiling upgrades five to ten times more and
      gains because it also restores and upgrades in almost every producer-cycle (an upgrade adds to current
      capacity too) and chooses where; a gate that only lifts the refusal does neither. The room of ruling 43 (5
      to 16% over the teacher) is in deciding upgrades and restorations together, which is stage B, not in a
      looser hand-written gate.
    - **Finding 2, the slot timing play** (EXP-0161 `slots`, horizon 100 under `headroom`, the uncapped
      reference with both orderers and the teacher `forecast|mean|5|0.5`): at 12 producers (the 16 T-hard
      world-episodes) the largest lists are 60 bids, 43 reservations, 11 pending claims, nothing past 64 / 48 /
      48. At 42 (three worlds, one per family) the reference with `makeable_split` reaches **433 bids** in a
      producer-cycle and 21,272 claims fall past today's slots (14,695 in one episode); with MWWk 85 bids, the
      teacher 77; reservations up to 49, pending 5.
    - **Rulings:**
      - **R and the teacher's gates stand** as frozen in `274187a6`; the upgrade refusal stays in the reference
        members and in the gates the teacher plays. No new member, no grid replay.
      - **`accept_slots` = 1,024 / 128 / 96** (design D12's rule: twice the largest list, a power of two, the
        floor for pending claims) for every 42-producer play under producer turns from here on. The sample
        behind it is three worlds, so every row keeps the largest list and the count past the slots, and a
        42-producer cell in which a bid list passes 1,024 is marked and its ratio not quoted.
      - **3.2 is frozen again for that alone** (its 42 cells: R as in EXP-0156 on the plain env, the
        turn-playing arms under these counts, reported; its 12 cells on 64 / 48 / 48 decide, ruling 45) and
        launches: prelaunch, timing, size and the stop are the superviser's; the estimate comes to the director
        only if it passes stage 3's room.
      - **Stage B's code may start** (ruling 43 held it for this check): the gates it starts from did not
        change. Its program already carries degradation on the max it chooses (the note's rows), which is the
        mechanism above; its read reports restorations and upgrades applied and working capacity at the end
        against R's, per world.
      - **Records** (the implementer, with EXP-0161's `RESULT.md` and index row): the audit's A1 line in
        `docs/world-assumptions.md` gains the measured cost of passing the sustainable max without restoring
        more; DIAGNOSTICS 59 (the slots at 42) takes the counts and the three-world caveat.

48. **Stage B: a max the producer cannot hold by restoration is not a matter of price; two arms measure it, and the
    ceiling's investment room is re-read** (2026-12-07).
    - **What the stage-B review found** (the superviser, 80b06f4a and after): degradation is ceil(d × max), a
      restoration returns a fixed `restores`, one order at a time. Past the sustainable max (ceil(d × max) >
      `restores`) every upgrade adds a decay of d × `increases` per cycle that restoration never returns, so
      working capacity gains `increases` now and loses it again within about 1 / d cycles, and goes on losing.
    - **Correction of ruling 43 and of the director's test (c).** `C_all` upgrades in almost every producer-cycle
      in all three thirds of the episode (the stage-B note's table: 335 to 395 per third of about 396
      producer-cycles) and ends with max capacity at 4.7 to 9.9 times R's and **working capacity at 11 to 20% of
      its max** (R: 60 to 91%). Its gain is not an upgrade near the episode's end: it is upgrading faster than the
      debt comes due, for 100 cycles. That economy cannot hold its working capacity by restoration after the
      episode. So ruling 43's "5 to 16% of room for a stack that keeps its capacity" is established only for
      capacity kept **at cycle 100**; the working-capacity guard (ruling 35) does not see the debt. Test (c)
      cited `C_all` as evidence that an upgrade past the sustainable max is sound; it is sound inside a finite
      episode only.
    - **Why no price settles it.** Three charges were built in one evening and gave three answers in the same
      hand case (the plain stream cut at the life: neutral; a lasting erosion at γ / (1 − γ)² against the
      path-form value: never upgrade; the excess over the geometric decay: upgrade). With γ = 0.9 a consistent
      price lets the debt pay at any rate under about 11% per cycle (the worlds' nominal rates are 3 to 7%),
      because 20 cycles ahead weighs 0.12. Whether a stack may build what it cannot hold is a question about
      what the gate measures, the user's; the teacher does not answer it with a discount factor.
    - **Rulings for stage B's read (EXP-0162):**
      - **the arms `invest:util` (all of T, the one `invest_read` reads) and `invest:path` (T-hard) place no
        upgrade whose completion would take ceil(d × max) past `restores`** (the domain's own arithmetic, open
        upgrade orders counted; the plan carries it as a row, the action as a check). A hard row, no charge
        beyond the window. This is the steady-state condition of the domain, the same one rf5's refusal tests;
        what the plan still decides is which upgrades below it, every restoration and every expansion. For
        these arms the read's count of upgrades applied past the sustainable max must be 0, else the arm's
        rows are invalid;
      - **a third arm on T-hard, `invest:debt`:** `invest:util` without that row and without any charge beyond
        the window. Test (c) is its test; tests (a) and (b) are the other arms'. It is reported, never
        promoted by this read;
      - kept from the review: the upgrade's added decay inside the window, the fix of the one-open-order row
        (an order is open until it is made), and the cap of the valued end capacity at what the forecast's
        last cycle needs of the producer (the note's 3b), in all three arms and named in the record;
      - **every row of every arm, R's members and the present teacher included, carries** the summed working
        capacity and max at the end, the summed excess decay per cycle Σ max(0, ceil(d × max) − `restores`),
        and the **working capacity projected 20 cycles past the end under restoration alone** (closed form per
        producer: min(max, max(0, K + 20 × (`restores` − ceil(d × max))))), with its ratio to R's member's;
      - **on the same worker, `C_all` on the seven worlds with max capacity bounded by the sustainable max**
        (per producer; the terminal row of ruling 42 kept): how much of the 5.1 to 16.0% is left. One world
        locally first, as a check that the bound is feasible.
    - **After the rows** the director puts to the user, with these numbers: whether units gained through
      capacity that restoration cannot hold count, and if not, which statistic the gate's run-down guard adds
      (the projection above is the candidate). `invest:util` is promoted, or not, by `invest_read` as pinned;
      `invest:debt` becomes a candidate only on the user's answer.

49. **Stage B's budget row is dropped: a budget prices a producer's asks, it does not cap them** (2026-12-07).
    - **Finding** (the superviser's timing check, one horizon-100 `invest:util` episode on shocked-258, local, only
      the row changed): with the row "investment costs + unit cost × asks ≤ the budget" the arm delivers 8,662
      units; without it 26,669, against the present teacher's 24,796 and R's 23,725, with no upgrade past the
      sustainable max, 51% of the budget on investments and working capacity at the end 8,229 (8,019 with the
      row). The row cut input buying by about two thirds.
    - **Cause:** the row was the stage-B note's §2, approved by ruling 42. It treats the budget as a cap on what a
      producer may ask. Under `spend_cutoff` the budget is spread over all of a producer's asks by funding target
      and an ask past it is still placed, at a lower price (ADR-0066); ADR-0068 says a configured cost never caps a
      quantity. The same error as the planner cap behind EXP-0144's stop; the present teacher's program has no
      such row.
    - **Ruling:** the row is dropped in all three arms. Investments are bounded by the one-open-order rule, by
      supply, and in `invest:util` / `invest:path` by the sustainable max (ruling 48). Tokens stay unpriced in the
      program, as in the present teacher's; what that costs shows in the play, so the read keeps, per world, the
      investment share of the budget beside the units. A cap on investments only, or a price on tokens, is not
      built. Worst case about 2.7 vCPU-h on a ccx23, guard 3, stage 3.

50. **EXP-0162 read: stage B is ahead on T-hard and kills the light worlds; the ceiling does not need the debt; the
    fix is a restoration floor from the gate** (2026-12-07).
    - **Read from the rows by the director** (EXP-0162, a ccx23, 195 rows, recompute MATCH; 1.163 vCPU-h):
      - **T-hard (16 world-episodes), as pinned `ahead`:** `invest:util` − the present teacher = +489 units
        (+4.8%), ahead on 16 of 16, 3 SE 365; `invest:path` +379 (15 of 16); no death; no upgrade past the
        sustainable max. Working capacity at the end 1.71 × the present teacher's (the least 1.27), projected 20
        cycles past the end under restoration alone 1.32 × (the least 1.01). It restores in almost every
        producer-cycle (about 1,010 restorations per world against 690) and upgrades about 20% more;
      - **`invest:debt`** (no sustainable-max row): −302 units against the present teacher (11 ahead, 5 behind,
        the worst −4,422), 6,653 upgrades past the sustainable max, max at the end 2.6 × `invest:util`'s, excess
        decay 10,256 units per cycle over the 16 worlds, projected working capacity 0.67 × the present teacher's
        (0.07 at worst). In closed loop the debt does not pay;
      - **the rest of T:** 24 of 24 `sparse_wide` world-episodes end in system death at 0.11 to 0.23 of the
        present teacher's units, and 3 of 59 `ws_loaded`; the other `ws_loaded` worlds sit at a median 1.01. The
        dead plays place 0 to 9 restorations in an episode. `invest_read` as pinned reads deaths on T-hard only;
        its `ahead` stands as computed and **the arm is not promoted**.
    - **Correction of ruling 48's finding.** `C_all` with max capacity bounded by the sustainable max (ruling
      42's terminal row kept) serves the same units to the last digit on all six worlds solved (27,253.5 / 6,706.9
      / 17,634.9 / 8,589.6 / 7,577.3 / 6,355.2; `shocked-258` timed out at 300 s), with max at the end 0.7 to
      3.5 × R's instead of 4.7 to 9.9 ×. The debt in the unbounded solution was the solver's indifference, as
      the run-down to zero was (ruling 43). So the 5.1 to 16.0% over the present teacher is reachable without
      it, and `invest:util` is already within 1.8 to 3.3% of that ceiling on these six worlds. The question
      "do units gained through capacity that restoration cannot hold count" is not put to the user now: nothing
      needs the debt and no arm gains by it. The projection 20 cycles past the end goes into the gate revision
      as a reported statistic, so a stack that builds debt is seen.
    - **Cause of the deaths, diagnosed** (the superviser's trace, `sparse_wide-12-calm-000`, horizon 20, beside
      the present teacher; DIAGNOSTICS 62): nothing in stage B's program values survival. Capacity earns only
      through demand served in the window or forecast at its end; under light demand utilisation is 0 to 0.2
      and the terminal value (utilisation × the path form, capped at the forecast's need) is near 0, so the plan
      places 1 restoration in 17 cycles, capacity falls about 6 a cycle on every producer, `p0_3` reaches 0 at
      t = 15, three more by t = 17, system death at t = 18. The present teacher lives because its gate restores
      whatever the plan values. T-hard did not show it: utilisation there is high.
    - **Ruling: the restoration floor from the gate.** In `invest:util` and `invest:path` the restoration toggle
      is the plan's OR the present teacher's restoration gate in the same state (`k5_rf5x`'s, unchanged): never
      fewer restorations than the present teacher. Upgrades and expansions stay the plan's, the sustainable-max
      row stays, nothing else changes.
      - *Rejected, a survival row* (working capacity at the window's end ≥ its decay over ceil(TTL + depth)
        cycles): the exact domain condition for survival is capacity > 0 and the horizon is a choice, so it is
        not derived as ruling 48's row is; and it holds a light-world producer far under what R holds, while the
        user's guard reads working capacity at the end against R's member (ruling 35). A value form fails too:
        a producer of an investment-only product has no consumer-derived value at all.
      - *Rejected, a floor on the utilisation stand-in:* arbitrary, and it inflates upgrades.
    - **The re-read (EXP-0162 attempt 2, stage 3, guard 3):** the present teacher (replay), `invest:util` on all
      of T, `invest:path` on T-hard; `invest:debt` and the bounded `C_all` are not played again. The reading is
      frozen again before the run; `ahead` needs all of: (a) T-hard, util − present > 3 SE over worlds; (b)
      T-hard, working capacity at the end not lower; (c) **no death on any of T's 83 world-episodes that the
      present teacher survives**; (d) **on the rest of T, per family, util − present not below −3 SE over
      worlds** (paired). Reported per family: restorations placed by the plan alone, by the gate alone and by
      both, upgrades and expansions against the present teacher's, working capacity at the end. If (d) fails on
      a light family that table says which kind is missing, and it is diagnosed before anything else is taken
      from the gates. A promoted arm gets its own read on V (ruling 41).

51. **The teacher read (EXP-0160): `teacher_level`, licensed by the secondary rule; stage 3b's teacher is chosen
    after EXP-0162 attempt 2, and its code starts now** (2026-12-07).
    - **Read from the rows by the director** (310 of 310 rows, recompute MATCH, neutrality against EXP-0156 on 83
      rows, the twin equal; a first worker hit its time stop with every 12-producer job done, the 34 missing
      42-producer jobs were resumed on the same out-dir, pins unchanged; the stop came from pricing a class by
      one timing world-episode):
      - **12 producers, calm (V, 16 worlds):** `rb_teacher` − R = +387 units, 3 SE 269, ahead on 15 of 16:
        `teacher_ahead`. Per world the ratio to R is 1.049 in the mean (median 1.051, 0.997 to 1.077); 8 of 16
        worlds at 1.05 or above;
      - **12 producers, shocked (the panel, 4 worlds × 3 episodes):** +670, 3 SE 833: `teacher_level`; ahead on
        4 of 4 worlds and 11 of 12 world-episodes, deaths not worse, so ruling 26's secondary rule holds and is
        the licence. Per world 1.070 in the mean (median 1.054, 1.001 to 1.170); 1 of 4 at 1.10 or above;
      - **working capacity at the end against R's member** (ruling 35's statistic, line 0.95): calm 0.975 (4 of
        16 worlds under the line); shocked 0.952 with the world's mean ratio capped, **0.942 with each
        world-episode capped first, the gate's order** (3 of 4 worlds under);
      - **share of the ceiling's room:** median 0.86 / 0.73 of `C_buy`'s and 0.49 / 0.47 of `C_all`'s (calm /
        shocked). `rb_teacher_future` is level with it; `rb_teacher_visible` and `rb_teacher_kbuy` are far short
        (−2,800 to −6,600 units, `kbuy` with deaths);
      - **42 producers, reported** (teacher arms under `accept_slots` 1,024 / 128 / 96, no list past them, the
        longest 75; R on the plain env): ahead on units (calm +1,433 on 4 worlds, per world 1.09; V shocked
        +4,586 on 2 worlds, 1.22; the panel's one world 1.10) **with working capacity at the end 0.89 and 0.83
        of R's**: at 42 the teacher takes units while it runs capacity down;
      - the panel's ratio to the gate's hindsight baseline (1.03 to 1.45) is against the frozen v3 screen,
        played under the per-ask cap; ruling 39 superseded that baseline, so the ratio to R is the one read.
    - **Ruling on stage 3b (ruling 26: a licence is not a promise of budget).** Licensed; not launched yet.
      Against R the present teacher is at about 1.05 in both regimes where the gate asks 1.05 and 1.10 against
      a wider roster, it holds about half of the ceiling's room, and its working capacity is at the guard's
      line on the shocked panel and under it at 42; a student sits at or below its teacher. Stage B's arm added
      4.8% on T-hard with working capacity 1.71 × (ruling 50). DAgger's compute is spent once, so **its teacher
      is chosen after EXP-0162 attempt 2**: the stage-B teacher if it reads `ahead` under ruling 50's clauses
      (after its own read on V, ruling 41), else the present teacher.
    - **DAgger's code starts now, whichever teacher labels** (task 3.3): (a) the accept turn for bids off the
      plan (planned bids first, then the default auction's order on the capacity left), a module beside the
      pinned `rb_teacher.py` with a drift guard, shown neutral on EXP-0160's rows; (b) the base stack is stage
      1's default-accept stack, the learned accept head stays out of 3b (ruling 46); (c) the audit's C2 and C3
      before any fit, each as a note to the director first; (d) the driver and its pre-registration, the sizing
      estimate to the director before the freeze, with the cost of the v6 student (ruling 24) entering at 3b or
      after.
    - **To the user:** the read is reported now; the gate's margins (1.05 / 1.10) are put to them once, with
      the stage-B teacher's numbers on V and the gate revision's new baseline, not twice.

52. **Before any DAgger fit: the replenish head on a log scale, the normalisers refitted, `v6` at 3b** (2026-12-07;
    the audit's C3 and C2, the superviser's two measured notes).
    - **Findings.** *C3:* the student's ask is a sigmoid of the fraction of `max_replenish` (at most 1 ×) and
      stage 1's labels were clipped to [0, 1]; under `headroom` 78% of the teacher's positive asks and 71% of
      its input units at 12 are above 1 × (median 2.4 ×, p90 6.6 ×; `calm-036`), 23% of asks at 42. Input buying
      is the teacher's edge, so the head as built can learn at most 29% of it. *C2:* with the normalisers fitted
      on stage 1's records (`k5_rf5x` under the cap) 51 of 227 columns sit at the ± 5 clip on at least 1% of
      rows and 19 on at least 10% (zero-inflated counts and latencies whose IQR was near 0: rejected quantity
      50%, latency 39%, demand pressure 33%, lost-on-price and late 30 to 33%); at 42 four topology counts
      (declarers, input and slot suppliers, eligible producers) are at the clip on every row.
    - **C3, as proposed:** the head predicts u = log1p(q / `max_replenish`) in [0, log1p(64)], labels on the
      same scale, Huber loss, the last replenish layer re-initialised and the trunk kept; a test that a teacher
      label decoded by the env reproduces its ask. Added: round 0 is driven by the base stack unchanged (its
      old head), the new head enters with the first fit; predictions at the upper edge are counted in every
      fit and play (ADR-0074's watch). The plain sigmoid × 64 is not taken (coarse under 3 ×, where most asks
      are).
    - **C2:**
      1. the normalisers are fitted once, before the first fit, on round-0 records that hold **both drivers'
         states** under `headroom`: episodes the base stack drives and episodes the teacher drives on T, equal
         weight. A normaliser fitted on a timid driver alone would clip again as the student moves toward the
         teacher. Then frozen for every round;
      2. scale = max(IQR, (p99 − median) / 5, (median − p1) / 5), with a floor for a constant column;
      3. the first layer is folded for the new scales so the base stack's outputs are unchanged on rows where
         the old clip did not bind (a test); where it did bind the function changes, which is the point;
      4. every fit and every monitor (12 and 42) reports the clip share per column, training and held-out; a
         column above 5% held-out is named, and a refit after round 0 only on the director's go.
    - **`v6` enters at 3b, not after.** Ruling 24 already says the student reads `v6`; the teacher's asks are
      computed from the 14-cycle series of placed consumer demand, and a student without that series lacks the
      quantity its teacher's rule is stated in (DIAGNOSTICS 58's check, answered before the fit this time). The
      topology counts as log1p plus a share of producers are part of `v6`, not a version of their own; new
      columns start at zero weight (ruling 24), the replaced count columns' weights are dropped and named. The
      note of (d) gives the cost; it does not reopen the choice.

53. **EXP-0162 attempt 2 reads `ahead`; the stage-B teacher gets its read on V, and that read decides who labels
    DAgger** (2026-12-07).
    - **Read from the rows by the director** (182 rows, recompute MATCH, every replay of the present teacher
      equal; 0.864 vCPU-h), ruling 50's four clauses for `invest:utilg` (the plan's investments with the
      restoration floor from the gate) against the present teacher:
      - (a) T-hard: +417 units per world-episode, SE 108, line 324; ahead on 16 of 16 (the least +114); 1.048
        as the mean of ratios;
      - (b) T-hard working capacity at the end 1.66 × (the least 1.44); projected 20 cycles past the end 1.29 ×
        (the least 1.08); no upgrade past the sustainable max anywhere;
      - (c) no death on any of T's 83 world-episodes;
      - (d) the rest of T: `sparse_wide` −0.5 units (SE 0.4, line −1.1), `ws_loaded` +25 (SE 9).
      Against R on T-hard the arm is at 1.108 per world (the present teacher 1.057): 15 of 16 worlds at 1.05 or
      above, 9 of 16 at 1.10 or above. On `sparse_wide` the gate places 3,804 of 4,372 restorations: the floor
      is what keeps the light worlds alive. `invest:pathg` is level with it on T-hard (+471, 16 of 16). The arm
      makes far fewer inventory expansions than the gates (1,067 against 34,107 on the loaded rest of T).
    - **Carried rounding is not built** (the note to the superviser after ruling 50): 5,448 upgrades and 15,426
      restorations were wanted at a fraction and not placed on the loaded rest of T, clause (d) holds and the
      T-hard edge is kept. It stays recorded in DIAGNOSTICS 62 as the next thing to try if a later read is short.
    - **Ruling: the stage-B teacher's read on V** (ruling 41), on 3.2's frame and frozen before any play:
      - worlds, rules, slots and R as EXP-0160 (V at 12 and the shocked panel decide; 42 reported under
        `accept_slots`; R's members replayed with the capacity probe);
      - arms: `invest:utilg` only. The present teacher's rows are EXP-0160's, by hash; at 12 it is replayed for
        neutrality and for the probe's new fields, at 42 its recorded rows are used;
      - **read 1, against R:** 3.2's labels per 12-producer cell and its secondary rule for the panel;
      - **read 2, against the present teacher**, paired per world in each 12-producer cell: `ahead` / `level` /
        `behind` by 3 SE over worlds, with working capacity at the end beside it;
      - **the death clause:** no death on any V world-episode, 12 or 42, that R's member or the present teacher
        survives;
      - **who labels DAgger, pinned:** the stage-B teacher when read 1 licenses it (as 3.2's rule), read 2 is
        not `behind` in either cell, its working capacity at the end is not lower than the present teacher's
        in either cell, and the death clause holds. Otherwise the present teacher labels, and the failing
        clause is named;
      - reported: worlds at 1.05 / 1.10 or above against R, the share of `C_buy`'s and `C_all`'s room, working
        capacity against R's member in the gate's order (each world-episode capped first), the projection 20
        cycles past the end, restorations by source, orders wanted at a fraction and not placed, the
        investment share of the budget, full orders and worst fill, and the 42 cells;
      - sized under DIAGNOSTICS 61's rule (a class priced from at least three timed world-episodes); stage 3;
        the estimate to the director only above 5 vCPU-h.
    - **Stage 3** has billed 22.450 of 45.

54. **DAgger's plan (3b): two rounds pinned, a third by a pinned rule, fits on a pinned sample** (2026-12-07; the
    note `notes/3.3d.md`, nothing frozen yet).
    - **The cost facts:** a rollout with the stage-B teacher labelling takes 39.8 s per world-episode (the present
      teacher 12.8 s); a fit is about 8 × 10⁻⁴ s per decision and epoch on one thread while three cores idle.
      Three rounds on all records cost about 38 vCPU-h, three on a 600 k sample about 18, two on that sample
      about 14; stage 3 has about 17 left after EXP-0163.
    - **Rulings:**
      - **round 0:** stage 1's 107 training worlds at 12, one episode each, two drivers (the base stack with its
        old head; the teacher). **The teacher-driven records are training data** (DAgger's first iterate, and
        stage 1 imitated another teacher). The normaliser as ruling 52;
      - **rounds 1 and 2 pinned,** β 0.5 then 0, the previous student driving, records aggregated;
      - **a third round (β 0) by a rule pinned before the run,** not by a look: with c_r = (student of round r −
        base stack) / (teacher − base stack) on V at 12, pooled units, it is played when c_2 < 0.9 and
        c_2 − c_1 ≥ 0.1 (not there yet, still closing). If the teacher is not ahead of the base stack by 3 SE the
        closure is undefined and no third round is played. It is charged to the reserve, up to 5 vCPU-h. No
        other continuation;
      - **the fit's sample:** 600 k decisions per fit, drawn by the fixed stride from the aggregate, with the
        count per record kind pinned; producer records are not thinned while the aggregate holds fewer than 300
        k of them (the replenish head is new and the producer's decisions are where the teacher's edge is);
      - **epochs:** 4, then 2 more at a time while the held-out loss fell by more than 1% over the last epoch, at
        most 8; the held-out curve, the clip share per column and the upper-edge predictions in every fit's
        record. A fit that stops at 8 still falling is named;
      - **before the freeze, two measurements:** a fit timed with torch threads = the worker's vCPU, and the
        cost again with the labeller EXP-0163 names. The stop is sized from them for the 8-epoch case. If the
        sized total passes stage 3's room, the superviser brings it; otherwise freeze and launch;
      - **the reading** stays the design's: `rb_dagger` is `better` when the last round's student is above the
        base stack by 3 SE at 12 with no guard worse; the closure, the 42 transfer cells under `accept_slots`
        and the per-round monitors are reported.
    - **`v6`:** as ruled, at 3b, no extra run. Corrected from the note: no count column is dropped (the three
      counts were already log1p'd in `v5`; their saturation at 42 was the scale, which C2 fixes); `v6` adds a
      share column beside each.

55. **The stage-B teacher's read on V (EXP-0163): ahead on 14 of 16 calm worlds and on the panel, level in the calm
    cell for two large worlds; the present teacher labels DAgger; the two worlds are diagnosed now** (2026-12-08).
    - **Read from the rows by the director** (179 rows, recompute MATCH, the present teacher's replays at 12
      equal EXP-0160's; 4.065 vCPU-h, stage 3 billed 26.909 of 45):
      - **against R, calm (V at 12, 16 worlds):** +172 units, SE 313: `teacher_level`. Ahead on 14 of 16
        worlds; per world the ratio to R has a median of 1.081 (the present teacher 1.051), 13 worlds at 1.05 or
        above and 6 at 1.10 or above (present: 8 and 0). Two large worlds are lost: `calm-065` 0.790 and
        `calm-078` 0.899 (the present teacher is at 1.05 on both); without them the mean is 1.093;
      - **against R, shocked (the panel):** +1,242, SE 324: `teacher_ahead`, 4 of 4 worlds, 11 of 12
        world-episodes; per world 1.133 in the mean, 2 of 4 at 1.10 or above;
      - **against the present teacher:** level in both cells (calm −215, SE 342, ahead on 14 of 16 worlds;
        shocked +572, SE 458);
      - **working capacity at the end** is not under R's member's in any world-episode at 12 (the present
        teacher: 0.975 and 0.942) and is 1.70 / 1.56 × the present teacher's; at 42 it is not under R's in any
        cell and the teacher is ahead of R in every defined 42 cell. No death, no upgrade past the sustainable
        max;
      - **the pinned rule (ruling 53):** read 1 gives no licence (the calm cell is not ahead, and the
        secondary rule covers the opposite case), so **the present teacher labels DAgger**. The launch goes
        ahead on ruling 54; it is also the cheaper first run of a pipeline that has never run.
    - **A lead on the two lost worlds, from the same rows** (no cause stated yet): where the stage-B teacher
      loses, a third to a half of the input units it asks for get no tokens (`calm-065` 31,989 of 64,832,
      `calm-078` 22,296 of 58,345, the lost panel episode 33,023 of 76,501), and investment asks go unfunded
      beside them; the present teacher has 0 to 4 unfunded units on each of the 28 world-episodes. Over the 28
      the unfunded share against units B / P correlates at −0.79; every world-episode with 7 or more fund
      tokens per asked input unit has no unfunded ask, the losers sit at about 3. Ruling 49 dropped the
      program's budget row because a budget does not cap an ask; this is the cost it said could only show in
      the play.
    - **Ruling: one trace before anything else** (`calm-065`, both teachers, with the fund observer; and one
      large T-hard world where the arm was ahead): per producer and cycle the budget, the asks with their
      targets, the grants and the zero shares, by role. It says whether the zero shares come from more asks
      than tokens, from a producer's budget falling to nothing as it accepts more and cheaper bids, or from
      investment targets crowding the input asks. Nothing about the teacher is chosen on V (ruling 22(b)): a
      fix is stated from the funding rule and read on T before V sees it again.
    - **The gate's margins.** With these numbers the question to the user changes: the stronger teacher
      reaches 1.05 on 13 of 16 calm worlds and 1.13 on the panel against R. The margins are not proposed for
      change; they are reported to the user as reachable for the teacher on most worlds, tight for a student,
      and revisited only on a diagnosed shortfall.

56. **The cause of the two lost worlds is a loop in the fund's share signal; the user chose a read of the receipts
    signal on T; the world rule stays until they decide on its rows** (2026-12-08).
    - **Diagnosed** (the superviser's traces on `calm-065`, both teachers, scratch code; DIAGNOSTICS 64): under
      `spend_cutoff` the stage-B teacher's own investment orders move the fund away from the tier that needs it.
      Its restorations and upgrades take 0.30 → 0.62 of the raw producers' accepted capacity (the present
      teacher about 0.11); an investment bid's price per capacity unit is high and set by configured targets,
      not by the buyer (the audit's B2), so it sets the raw producers' cut-off (0.6 → 15 to 27); the fund's
      share goes raw / intermediate / final 0.29 / 0.24 / 0.48 → 0.55 / 0.01 / 0.44 while the raw tier spends
      about 11% of its part; the intermediates hold at most 1 token on 180 of 400 producer-cycles and 565 of
      891 of their input asks are granted nothing; they accept fewer bids, their cut-off falls, their budget
      falls further. On the T-hard world `calm-010` the same loop starts later and milder, and the arm stays
      ahead. Of ruling 55's three hypotheses: (ii) is the cause, (i) follows from it, (iii) does not hold.
    - **Why it is the rule's and not the teacher's:** the buyer cannot price an investment bid, a raw producer
      has nothing to spend a large budget on, and the cut-off is the lowest accepted price even with capacity
      left unsold. Any stack that invests as the ceiling says moves the fund this way, and a decentralised
      student could not coordinate around it. No teacher-side fix is built.
    - **A measurement for the user's question, not a reading** (2 V worlds × 1 episode, local; the existing
      diagnostic value `spend_receipts` of ADR-0066 in place of `spend_cutoff`): the loop is gone (3 and 2 input
      units unfunded against 31,989 and 22,296; the intermediates keep 16 to 19% of the fund), the stage-B
      teacher delivers 18,441 and 18,343 units (13,571 and 15,465 under the cut-off signal; the present teacher
      18,112 and 18,034), the present teacher's units do not move (+8, +53), no death; the fund left unspent
      rises for the present teacher from 0.11 / 0.13 to 0.22 / 0.24, all of it in the raw tier, whose share
      does not fall under the receipts floor.
    - **The user's decision (2026-12-08, by the ask tool): "Проверить выручку"** — a proper read of
      `spend_receipts` on the training worlds; the world rule is not changed before they decide on its rows.
      The other options (repair the cut-off's definition; leave the rule and limit the investing teacher) were
      not taken.
    - **The read (EXP-0165, frozen before any play):**
      - **worlds:** all of T at 12 (83 world-episodes: `ws_loaded` and `sparse_wide`, calm and shocked; T-hard
        as its own reported cell); no V world, no panel or gate world;
      - **stacks:** R's four members, the present teacher, the stage-B teacher (`invest:utilg`), each under
        `spend_cutoff` and under `spend_receipts`, everything else as EXP-0162 attempt 2 (`headroom`, the same
        seeds and keys). The `spend_cutoff` halves are replayed with the fund probe and must equal the recorded
        rows of EXP-0159 attempt 4 and EXP-0162 attempt 2 (neutrality);
      - **reading, per stack and cell** (family × regime; R as the best member under each signal): receipts −
        cut-off in units, paired per world, 3 SE over worlds → `gains` / `level` / `loses`; beside it deaths
        (a death under receipts where the cut-off play survives is named), working capacity at the end, the
        full-order share and the worst-served consumer's fill, each as the ratio of the two signals;
      - **the fund tables, per stack and signal:** budget share by tier and quarter, the share of the fund left
        unspent by tier, input units and investment asks granted nothing, the raw tier's cut-off, and the
        count of world-episodes whose intermediates end under 5% of the fund;
      - **reported:** the stage-B teacher against the present teacher under each signal on T-hard; and three
        42-producer T worlds (the slot timing play's) with R's member and both teachers under `accept_slots`,
        cut first on cost (the stage-B teacher at 42, then the whole 42 part);
      - `spend_receipts` is played as ADR-0066 defines it (floor 0.10, average 0.5); nothing about it is tuned;
      - **cost:** charged to the reserve, allowance 7.4 vCPU-h (2.7 of the reserve stays held for DAgger's third
        round); sized under DIAGNOSTICS 61; it may run on a worker of its own beside DAgger's.
    - **What does not wait:** DAgger with the present teacher under `spend_cutoff` (EXP-0164) runs on. The
      stage-B teacher labels nothing until the user has decided on the signal.
    - **After the rows** the director reports them to the user in plain words; adopting a signal is a world
      rule and stays the user's decision, with an ADR.

57. **EXP-0165 read; the user adopts the receipts signal for new world sets; the first play under it is the
    teachers' read on V, and a regression there goes back to the user** (2026-12-08).
    - **Read from the rows by the director** (EXP-0165, 996 rows, recompute MATCH, all 498 `spend_cutoff` plays
      equal their recorded rows; 1.917 vCPU-h, the reserve): on T at 12, `spend_receipts` − `spend_cutoff` is
      `level` for R, the present teacher and the stage-B teacher in every cell (all of T, T-hard, each family ×
      regime); ratio of units 0.9997, 1.0027, 1.0047; single worlds between −2.2% and +4.1%; no death under
      either signal. Working capacity at the end, receipts over cut-off: 0.986, 1.003, 1.009 (the stage-B
      teacher 1.08 on T-hard). The stage-B teacher is ahead of the present teacher on T-hard by +417 (SE 108)
      under the cut-off and +428 (SE 94) under receipts, 16 of 16 under both.
      - **What receipts removes:** input units granted nothing fall 47,447 → 63 for the stage-B teacher (6.4% of
        what it asks on T), 178 → 11 for R, 109 → 77 for the present teacher; world-episodes whose intermediates
        end under 5% of the fund 4 → 0, 3 → 0, 3 → 0; investment asks granted nothing go to 0.
      - **What it costs:** the share of the fund never spent rises 7.5% → 21.6% for R and 5.7% → 25.2% for the
        present teacher (the stage-B teacher 25.4% → 25.8%), nearly all in the raw tier, which holds about a
        third of the fund in the last quarter under receipts; up to 32% on the light worlds. Units do not show
        it.
      - **Not read:** 42 producers (cut by the pinned order on cost); the gain on V's two large worlds stays the
        two-episode measurement of ruling 56.
    - **The user's decision (2026-12-08, by the ask tool): "Принять выручку".** `spend_receipts` becomes the
      fund rule of new world sets, with a new ADR; existing world sets, registries and records stay under
      `spend_cutoff`. Not taken: reading V and 42 before deciding; keeping the cut-off; looking for another
      signal.
    - **The condition the user was given with it:** the first play under the rule is both teachers' read on V at
      12 and 42. If R or the present teacher `loses` units in a 12-producer cell (below −3 SE against their
      recorded `spend_cutoff` rows), or a death appears under receipts where the cut-off play survived, the
      director goes back to the user before anything else is built on the rule.
    - **Rulings:**
      - **the ADR and the records** (the implementer): ADR-0076, the fund's share signal of new world sets is
        receipts (ADR-0066's definition unchanged: floor 0.10, average 0.5; ADR-0068's budget-first mechanism
        and its "a cost never caps a quantity" stand; only the signal of new world sets changes), with
        DIAGNOSTICS 64's loop as its reason and the idle fund as its named cost; CLAUDE.md's Domain Language
        (*Investment Fund*, *Receipts*), `GLOSSARY.md`, `docs/world-assumptions.md`;
      - **T and V of this change play under `spend_receipts` from here on**, through new pre-registrations;
        no pinned driver with data is edited, and every existing record keeps its rule and says so;
      - **the read on V under the rule (EXP-0166), on EXP-0163's frame:** R's members, the present teacher and
        the stage-B teacher under `spend_receipts`; 12 decides, 42 reported under `accept_slots`. Pinned
        readings: (1) **the tripwire** above, per stack and 12-producer cell against the recorded cut-off rows
        (EXP-0160, EXP-0163), deaths on every V world-episode; (2) each teacher against R by 3.2's rule and the
        stage-B teacher against the present one, as ruling 53, **with ruling 53's rule for who labels DAgger
        under the adopted signal**; (3) reported: the fund tables of EXP-0165, the worlds at 1.05 / 1.10,
        working capacity in the gate's order, the 20-cycle projection, the 42 cells. Allowance 9 vCPU-h: the
        reserve's free 5.6 (2.6 stays held for DAgger's third round) and 3.4 moved from stage 4 (15 → 11.6);
      - **EXP-0164** (DAgger under the cut-off signal with the present teacher) runs to its end: what it shows
        about the pipeline and the closure does not depend on the signal. Its student is a student of the old
        rule; the student for the gate is trained under the adopted rule by the labeller EXP-0166 names;
      - after EXP-0166 the superviser brings a plan of what is left per stage under the adopted rule with
        costs; the director re-plans the tranche then;
      - **the gate's revision** now carries five things: `headroom` with the uncapped members, the
        working-capacity guard with the 20-cycle projection reported, `accept_slots` under producer turns for
        a candidate's report, and the receipts signal. The director writes it when the tree is quiet.

58. **The user's refinement of the signal: a producer that does not use its budget gets less; two readings of it
    are read on T beside plain receipts before V is played** (2026-12-08).
    - **The user's proposal** (chat, right after adopting receipts): look at how much of the fund each producer
      spent in earlier cycles and give less to the ones that spent none, so producers that buy nothing hold
      less of it. It aims at ruling 57's named cost (the raw tier holds about a third of the fund under
      receipts and spends little; 22 to 25% of the fund idle).
    - **What "spent" can mean** (`domain/budget_first.py:80-93`): `spread_budget` grants a producer's whole
      budget to its asks, with no cap at the funding target, so a producer with one small ask spends all of
      it and only a cycle without any ask leaves a budget unspent. Hence two readings, both in the relative
      form (the share a producer used of its own budget; a producer whose asks get too few tokens uses all of
      its budget and is not cut, which an absolute "who spent more gets more" would do: DIAGNOSTICS 64's loop
      again):
      - **A, by the fact of buying:** used_t = the part of the budget granted to asks in cycle t (1 with any
        ask, 0 with none);
      - **B, by need:** used_t = min(1, the summed funding targets of the asks placed in t / the budget), an
        untargeted ask weighing as `spread_budget` weighs it; 0 with no ask.
      - **C, by what was actually bought** (added 2026-12-08 on the superviser's point that granted is not
        burnt: tokens are burnt only when a sub-order clears its auction, an order that expires uncleared was
        granted and never burnt, `domain/order.py:146-149`): used_t = min(1, the tokens of the producer's own
        orders burnt in cycle t / the budget). It is the most literal reading of the user's words ("producers
        that acquire nothing") and the one the director expects to carry a risk, stated before the play: a
        producer whose funded bids are displaced on price burns nothing, is cut, and bids lower still, which is
        DIAGNOSTICS 64's loop in another form. The read's starvation counts say whether it does.
      In all three: u_i is the exponential average of used_t with the receipts' own factor 0.5, starting at 1 and
      left unchanged in a cycle whose budget is 0; the share is ADR-0066's form with r_i u_i in place of r_i
      (floor 0.10 / N kept; the equal split while the sum is 0). No new constant.
    - **The user's decision (2026-12-08, by the ask tool): "Проверить оба варианта".** Both are built as
      diagnostic signals and read on T beside plain receipts; the read on V (EXP-0166) waits; the user chooses
      the final signal on the rows. `spend_receipts` stays the adopted rule until then (ruling 57).
    - **The read (EXP-0167, on EXP-0165's frame, frozen before any play):**
      - T at 12, 83 world-episodes; R's four members, the present teacher, the stage-B teacher; signals A, B
        and C played; the `spend_receipts` and `spend_cutoff` rows are EXP-0165's by hash, with a pinned sample of
        the receipts plays replayed for neutrality;
      - **reading per stack and cell,** each variant against plain receipts: units paired per world, 3 SE →
        `gains` / `level` / `loses`; deaths (one added under a variant is named); working capacity at the end,
        the full-order share and the worst-served consumer's fill as ratios;
      - **the fund tables** of EXP-0165 for each signal, with the statistic the proposal aims at first: the
        share of the fund never spent, in total and by tier; and for the named risk: restoration asks granted
        nothing, the restoration accept delay, and the raw tier's working capacity at the end;
      - reported: the stage-B teacher against the present teacher on T-hard under each signal;
      - the two signals live beside the pinned mechanism code (no file a pre-registration with data pins is
        edited; every pin check passes after); their names go into the glossary in the commit that first uses
        them;
      - **cost:** the reserve, allowance 5 vCPU-h with variant C (3.5 before it). EXP-0166's 9 are then 2.1 from the reserve and 6.9 moved
        from stage 4 (15 → 8.1); the 2.6 held for DAgger's third round is released (EXP-0164's rule did not
        fire).
    - **ADR-0076 waits for the user's choice of the signal;** its text is drafted with the signal left open.

59. **DAgger's first run (EXP-0164) reads `short`; the cause is the replenish head's loss on a zero-inflated target;
    one offline measurement before any re-run; no further DAgger with the present teacher** (2026-12-08).
    - **The read** (valid, recompute MATCH; 5.080 vCPU-h, stage 3 billed 31.989 of 45): every student is under
      the base stack it started from on V at 12 (round 0 −3,627 units calm / −4,431 shocked; the last round
      −2,183, SE 561, / −3,526), with working capacity and the full-order share worse (the share falls by 0.36
      to 0.64) and no death. The closure is undefined, so the third round's rule did not fire: **the present
      teacher is only +1,298 units (SE 518) over the base stack, `parity`.**
    - **Diagnosed** (the superviser's head swap on three V-12 calm worlds, local, not a reading; DIAGNOSTICS
      entry with the check): giving the last student only the base stack's replenish quantities recovers the
      base stack's units and full-order share (3,551 / 8,931 / 6,339 against 3,628 / 8,810 / 6,249); its orderer
      costs 0 to 9%, its gates nothing. On its own states the student asks **0.44 to 0.45 of what the teacher's
      labels ask**: its median matches the teacher's but its response is nearly flat (the teacher's 0.13 / 0.29 /
      0.48 / 0.85 by bin against 0.13 / 0.14 / 0.17 / 0.23), and its loss is 9 to 15% under a constant's.
      Under-bought inputs starve assembly, orders arrive incomplete.
    - **Cause, two parts:** (1) the teacher's labels are zero-inflated and right-skewed on every driver measured (V `calm-003`, by who drives: on states the base stack
      drives the present teacher's labels are zero on 92% of ask decisions, the base head asking 6.4 times what
      the teacher would; on states the last student drives they are zero on 43 to 46%, with mean 4.1 units,
      median 1.0 and p90 12, stocks running low there. On a teacher's own states, one routine and one hard T
      world, local: zero on 63 to 64% for the present teacher and about 68% for the stage-B teacher, the median
      ask 0 for both) and come from a 5-cycle program over
      every producer's work, which the student's inputs carry only in part; (2) **the Huber loss with δ 0.1 on the log scale is
      close to an absolute loss, so the head settles on the conditional median of what it cannot predict,**
      which is near zero. **Ruling 52's C3 approved that loss; it was wrong for this target.** The log scale
      and the range to 64 × stand (no prediction at the edge).
    - **Rulings:**
      - **no play before one offline measurement** on EXP-0164's aggregate records (held-out by world, the
        replenish head refitted with the trunk from the base stack as in the run), two forms:
        (M1) **a mean-seeking loss for a non-negative, zero-inflated target:** the Poisson deviance on
        q / `max_replenish` with a log link (the head predicts the log of the mean ask; no constant to tune);
        (M2) **a hurdle:** ask or not (cross-entropy) and the size given an ask (M1's loss on the positives).
        Reported for each on the held-out records: asked in total over the labels' total, the binned response
        against the teacher's (the four bins above), R² in units, the area under the curve for "ask or not",
        the loss against a constant's;
      - **then one closed-loop check, local, on the swap's three worlds** (not a reading): the last student
        with M1's head, and with M2's head played as probability × size, against the base stack and the swap's
        arm (c). The form that keeps units within 3% of arm (c) on all three goes into the next DAgger
        pre-registration; if neither does, the cause is not the loss alone and it comes back to the director;
      - **what the area under the curve says:** at 0.9 or above the timing of the teacher's asks is in the
        student's inputs and a lumpy student is possible (a threshold play of M2 is then tried in the same
        check); under 0.75 it is not, a decentralised student buys the mean, and what of a plan a producer
        could be shown is a question about observations for the user, noted and not built;
      - the same label statistics (share of zero asks, mean, median, p90) for the stage-B teacher and for the
        present teacher from one teacher-driven T world-episode each: the stage-B teacher is the labeller that
        matters next, and no share has been measured on a teacher's own states;
      - **no further DAgger run with the present teacher:** it is level with the base stack, so a working head
        has nothing to close. Stage 3's remaining room (about 13) is kept for one DAgger run under the final
        fund signal with the labeller EXP-0166 names; if that is the present teacher, the superviser brings it
        to the director before spending.
    - The orderer's held-out loss rising from the first epoch in every fit costs 0 to 9% of units in the swap; it
      is recorded and looked at with the next fit's curves, not now.
    - **Added the same day, from the director's two extra checks** (the superviser, local, single episodes, not a
      reading; EXP-0164 RESULT part 5, DIAGNOSTICS 65):
      - *the student before any fit* is already at 20 to 35% of the base stack's units (1,273 / 1,795 / 2,078
        against 3,628 / 8,810 / 6,249): the new head starts at a constant ask, and the capped fold's restart of
        41 columns changes the gates (held-out gate loss 0.17 against the base stack's 0.0046; the gates alone
        cost 15 to 32%). The fits repair the gates and the orderer; what stays short after fitting is the
        replenish quantity, as the swap said;
      - *the orderers scored on the teacher's labels:* the base orderer 3.55, the students 0.80, 0.72, 0.69. The
        teacher routes differently from the base orderer and the fits learn it; the rise inside a fit is
        overfitting after the first epoch;
      - **the replenish head fits well where it was trained and badly where the student goes:** on held-out
        training worlds (two light `sparse_wide` worlds) its loss is 0.0022 against a constant's 0.0095; on the
        student's own states on loaded V worlds it is 8 to 15% under a constant. So "the inputs do not carry
        the teacher's ask" is not established: the two measurements differ in family, in split and in who
        drives, all at once.
    - **Ruling, amending the offline measurement:** every statistic of M1, M2 and the head as run is reported
      **by family (`ws_loaded` / `sparse_wide`) × driver (the base stack, the teacher, each round's student)**
      on the held-out training records, and on the student-driven V states of the swap (evaluation only, never
      training). It answers which of three things makes the head flat on the student's states: the loaded
      family (then inputs or loss), the driver (then the states the student reaches are missing from the
      records, and DAgger needs more of them or more rounds), or the split (then it does not generalise across
      worlds). The loss form is changed only if the head is also flat on loaded worlds under the base stack's
      and the teacher's own driving.
    - **For the next DAgger pre-registration:** the first fit's start must not disturb the gates (the base
      stack's gate loss on the round-0 records is checked before the fit; a start above twice it is refused).

60. **The student starts as the base stack, exactly: clipped columns get a second copy, and the new replenish head
    is a correction on the old one** (2026-12-08; it replaces ruling 52's fold and the restart of b772b1a1).
    - **The problem** (ruling 59's extra checks): before any fit the student is at 20 to 35% of the base stack's
      units, because 41 columns restart at zero weight (gate loss 0.17 against 0.0046) and the new head starts
      at a constant ask. The implementer proposed to keep the old scale on those columns, which gives a stable
      start and gives up C2's repair on exactly the columns it was for.
    - **Ruling: keep both.**
      - **Every existing column keeps stage 1's normaliser, unchanged; nothing is folded or restarted.** A
        column whose refitted scale is more than twice its old one gets **a second copy with the robust scale
        of ruling 52**, entering at zero first-layer weight, as `v6`'s columns do (ruling 24). The base stack's
        function is then kept on every row, the rows where the old clip binds included, and the fit can read
        the unclipped value from the copy.
      - **The replenish head on the log scale is the old head's ask plus a correction that starts at zero:**
        u = log1p(the old head's fraction) + Δ, Δ's last layer zero-initialised (the form ruling 46 gave the
        accept head). Before any fit the student asks what the base stack asks; the range to 64 × is reached
        through Δ.
      - **The start check, now an equality:** on the round-0 records the student before any fit reproduces the
        base stack's gates, routing and asks (to the decode's rounding), and on the swap's three V worlds it
        delivers the base stack's units within 1%. A start that does not is refused.
      - The pre-registration lists the copied columns with the clip share of the old column and of the copy,
        at 12 and at 42, on the round-0 records; a copy clipping on more than 5% of held-out rows is named, and
        the 42 transfer read reports it (the superviser's condition).
    - What this does not settle: the loss form and the missing states (ruling 59's offline measurement).

61. **EXP-0167 read; the user picks variant A: the fund's share of new world sets is receipts times the share of
    cycles in which the producer asked** (2026-12-08).
    - **Read from the rows by the director** (EXP-0167, 1,524 plays on T at 12, recompute MATCH, the 30 receipts
      replays equal EXP-0165's; 2.657 vCPU-h, the reserve; R = the best member per world-episode):
      - **units:** each variant against plain receipts is `level` for R, the present teacher and the stage-B
        teacher in every cell (ratio of units 0.999 to 1.002; the worst single world −2.6%); no death;
      - **the share of the fund never spent** (cut-off / plain receipts / A / B / C): R 7.5 / 21.6 / 9.4 / 14.7 /
        9.4%; the present teacher 5.7 / 25.2 / 10.8 / 16.3 / 11.2%; the stage-B teacher 25.4 / 25.8 / 21.9 /
        27.5 / 22.1%. On the light worlds 31.6% → 9.4% (A and C), 23.9% (B);
      - **starvation stays gone under all three:** no world-episode with intermediates under 5% of the fund, no
        restoration ask granted nothing, input units granted nothing at most 80 over the 83 world-episodes;
      - **the director's prediction for C did not show on T:** funded input units never accepted are the same
        under C and under A (0.5 to 8% by stack), the raw tier's working capacity equal;
      - the stage-B teacher stays ahead of the present teacher on T-hard under every form (+444 to +458 units,
        16 of 16).
      Not read: V, 42 producers, and no events were recorded (the run was frozen before the events-first rule).
    - **The user's decision (2026-12-08, by the ask tool): "Вариант А".** The fund rule of new world sets is
      ADR-0066's receipts share with r_i replaced by r_i · u_i, where u_i is the exponential average (factor
      0.5, starting at 1, unchanged in a cycle whose budget is 0) of "the producer's budget was granted to at
      least one ask in the cycle"; the floor 0.10 / N stays. Not taken: C (the same effect on the idle fund,
      but it can cut a producer whose funded bids are displaced), B (half the effect), plain receipts.
    - **Rulings:**
      - the form is **a value of the world configuration beside `fund_mechanism`** (its own validator; unset
        left out of digests, fingerprints and the stored world JSON), so a replay, a registry and the ADR read
        the same rule; ADR-0076 is finished on it, with EXP-0165's and EXP-0167's numbers and the two costs
        named (the idle fund of the investing stack stays near 22%; V and 42 not yet read); CLAUDE.md's Domain
        Language and the glossary follow in the same commit;
      - **EXP-0166 is frozen again under variant A** and launched: ruling 57's read on V with the tripwire as
        the user was told (R or the present teacher `loses` in a 12-producer cell against its recorded
        `spend_cutoff` rows, or a death where the cut-off play survived → back to the user before anything
        else), ruling 53's rule for who labels DAgger, stage B at 42 as its own later step, **events recorded**
        (the events-first rule);
      - the variants B and C stay in the code as diagnostic values and are named so.
    - **The reserve** has 2.21 left after EXP-0165 and EXP-0167; EXP-0166's 2.1 from it stands.

62. **59.1 read by the director: `family` stands as pre-stated, but "does not carry" and "the inputs" are not
    shown; three causes stay open and one offline measurement with ruling 59's closed-loop check decides**
    (2026-12-08).
    - **Checked from the files** (`experiments/EXP-0164-rb-dagger/artifacts/offline/offline.json`, `run.exit`):
      exit 0, `valid`, the s0 refit equal to the recorded first epoch, 5 of 5 replays exact, peak memory 12.6 GB.
    - **What the table supports.** On every held-out loaded cell, whoever drives, the head as run, M1 and M2 are
      2 to 24% below the cell's best constant (the line is 30%): not `driver`, not `split`. M1 / M2 bring asked /
      labels to 0.96–1.16 on the teacher- and student-driven cells (1.7–2.6 on the base-driven cell, 96% zeros;
      0.81–0.82 on V). Ask-or-not AUC 0.70–0.84 there.
    - **What it does not support; RESULT part 6 and DIAGNOSTICS 65 are corrected:**
      - *"what the head learns does not carry from the training worlds"*: the training row (0.57) is pooled over
        families and drivers against one constant (label mean 0.39 pooled; 0.03 to 0.33 by held-out cell), so it
        counts the variance between cells, which a held-out cell's own constant absorbs. No in-sample row by
        cell exists. A readout of a few hundred weights on 687 k rows cannot overfit by that much;
      - *"the inputs do not carry the teacher's ask"*: M1 and M2 are **linear readouts** (`fit_m1`, `fit_logit`:
        w, b by L-BFGS) of **s2's frozen trunk**, a trunk fitted under the median-seeking loss from the
        disturbed start (ruling 60). Shown: a linear readout of that trunk is flat. The observation (`v6`) is not
        tested.
    - **A query over the recorded events (the director; dataset `EXP-0164-regen`, T at 12, cycles ≥ 3, series =
      episode × producer × input product):** on its own states the present teacher asks in 34% of a series'
      cycles (median), the ask's lag-1 autocorrelation is **−0.13**, the size given an ask is median 6 / p90 26 /
      p99 76 (`ws_loaded`); the base stack on its own states: 45%, **+0.19**, 8 / 13 / 14. `sparse_wide`: 33%,
      −0.06, 2 / 4 / 6 against 27%, +0.06, 1 / 5 / 10. **The teacher buys in batches whose timing alternates.**
      A per-decision fit can be bounded by that timing whatever the inputs hold. The query is committed as
      `eval/events/analyses/ask_batches.sql` with a test (the implementer; the director's scratch script is the
      specification).
    - **Three causes, three different responses:** `trunk` (the frozen trunk and the linear readout: fit end to
      end with M1), `timing` (the need is learnt, the cycle of the batch is not: judged in closed loop, the label
      smoothed if it costs units), `plan` (the ask is not a function of what a producer sees: an observation
      question for the user, or a decentralised labeller). And `gap` if the in-sample rows by cell track.
    - **Ruling: measurement 59.2**, offline on the kept records (no regeneration), a module beside the pinned
      `rb_dagger_offline.py`, pre-registered, every fitted model saved (59.1 kept none):
      1. **in-sample rows by cell:** the training sample split by family × driver, each against its own cell's
         constant, for the head as run, M1 and M2;
      2. **window rows:** per series, non-overlapping windows of k = 1, 2, 4, 8 cycles, the loss ratio of the
         window sums against the cell's constant, every arm and cell (series keys from the records; if they do
         not hold them, the labels are written as the driver table `label_decision`, already listed, and the
         rows become a query);
      3. **arm E, the next run's student as it would be fitted:** `rb_student_v2.from_base` (the start checked
         as an equality before any fit), the replenish loss M1's Poisson deviance on q / `max_replenish`
         through the head's log form, the trunk free, the other heads' losses as run, on s2's training sample,
         4 to 8 epochs by the held-out curve; rows 1 and 2 for it;
      4. **then ruling 59's closed-loop check on the swap's three worlds, on the same worker** (not a reading;
         events recorded): s2 with M1's head, s2 with M2's head (probability × size), arm E, the base stack and
         the swap's arm (c); the present teacher's EXP-0164 rows beside them.
    - **Pre-stated reading** (the loaded held-out cells under the base stack's and the teacher's driving, line
      0.70, as 59.1's verdict): `gap` = linear M1 tracks in sample by cell and not held out; else `trunk` = arm
      E tracks at k = 1 on both cells; else `timing` = arm E tracks at k = 4 on both; else `plan`.
      **The closed loop decides the next fit's form:** arm E within 3% of the base stack's units on all three
      worlds → the next DAgger pre-registration takes ruling 60's student with M1 end to end, whatever the
      offline label. Not within 3%: under `timing` the director gets a label-smoothing proposal (the plan's mean
      ask over the lead window) with the check that a teacher playing smoothed asks keeps its units on T-hard;
      under `plan` the observation question goes to the user with these numbers; under `gap` or `trunk` it comes
      back to the director with the fit's curves.
    - **Caveat named:** the labels are the present teacher's under `spend_cutoff`; the labeller of the real run
      is named by EXP-0166 under the new fund rule. Both are the same forecast planner in input buying.
    - **Budget:** stage 2's unspent 6.55 moves into stage 3 now (stage 3 = 51.55, billed 35.36, room 16.19).
      59.2's allowance is 4.0, sized from measured seconds (59.1's embedding 557 s, EXP-0164's fits 195 to
      466 s), stop 1.5 × the estimate, the machine chosen by the measured memory; at least 12 stays for the one
      DAgger run under the final fund signal.

63. **EXP-0166 read: the tripwire does not fire, variant A stands; the stage-B teacher labels DAgger**
    (2026-12-08).
    - **Read by the director from the rows and the events** (`/srv/research/event-data/EXP-0166-rb-receipts-v-read/run/`:
      `read/rows.jsonl`, 238 rows; exit 0, recompute MATCH, `invalid: []`; the event dataset equals its manifest;
      2.046 vCPU-h + the ledger worker's 1.140 = 3.19 of the 9 from stage 4; R = the best member per
      world-episode):
      - **the tripwire** (each stack under `spend_receipts` + `fund_use = asked` against its recorded
        `spend_cutoff` rows of EXP-0160 / EXP-0163): R +0.3 units (3 SE 47) calm and −12 (54) shocked at 12,
        the present teacher −2.4 (34) and +61 (226); ratios 0.999 to 1.004; at 42 R 1.004 to 1.023, the present
        teacher 0.998 to 1.003. No death of R or of a teacher (the one death is the `random` member at 42
        shocked). **Nothing goes back to the user; the adoption of ruling 61 stands;**
      - **the stage-B teacher against R at 12:** calm **+664 units (SE 135, 16 of 16 worlds, ratio 1.089, every
        world ≥ 1.05, 6 ≥ 1.10)**, shocked panel **+1,676 (SE 373, 4 of 4, ratio 1.122)**: `teacher_ahead` in
        both cells. Under `spend_cutoff` the calm cell was level because of two lost worlds (ruling 55); those
        two are now 1.36 × and 1.19 × their cut-off rows, the rest unchanged (median 1.002): DIAGNOSTICS 64's
        loop was the whole of that loss;
      - **the stage-B teacher against the present teacher:** calm +281 (SE 57, 16 of 16, `ahead`), shocked +933
        (SE 389, 4 of 4, `level`); working capacity never lower (1.73 to 1.80 × by the plain mean);
      - the present teacher against R: +384 (SE 88) calm, +743 (SE 329) shocked; ratio 1.051 / 1.054; its
        working capacity 0.963 / 0.961 of R's (the line is 0.95);
      - **from the events:** the share of the fund granted to no ask on V at 12 is 4.8% for the stage-B
        teacher, 10.1% for the present teacher, 6.4 to 8.5% for R's members (T under A: 21.9 / 10.8 / 9.4%);
        the input units granted nothing are 29 of 674 k for the stage-B teacher (18,561 of 78 k on its two
        cut-off sample plays).
    - **Rulings:**
      - **ruling 53's rule names the stage-B teacher** (`invest:utilg`) as DAgger's labeller, all six clauses
        holding; the run plays under the world rules of new world sets, variant A included;
      - **its nine 42-producer plays are the next step of EXP-0166** (the death clause at 42 and the reported
        ratios against the R and present-teacher rows already played): priced from EXP-0163's measured plays
        (10,360 CPU-s, the longest 3,003 s: about 3.5 vCPU-h on a ccx23), guard by the size rule, from the 5.81
        left of EXP-0166's 9; a death there comes back to the director before the DAgger freeze;
      - **the student's form waits for 59.2** (ruling 62); the DAgger pre-registration is written after its
        closed-loop check, with the records and events kept and the driver tables in the record;
      - the gate revision for add-gate-v3 takes the fund signal with these numbers (the director, when the tree
        is quiet).

64. **59.2 read: `gap`, and the closed loop fails; cause located from the events: the student's intermediate tier
    buys half the raw inputs, because the teacher's batches are not realisable by the head; the next step is
    two play-only checks, no fit** (2026-12-08).
    - **Checked from the files** (`/srv/research/dagger-records/EXP-0164/off2/off2/`: `offline2.json` valid,
      reading `gap`; loop dataset 15 episodes, 5 of 5 replays exact; 1.493 vCPU-h, stage 3 billed 37.955):
      arm E (ruling 60's student, M1 end to end) is not within 3% of the base stack on any of the three
      worlds (−19.5 / −5.7 / −46.0%); the two readouts on s2 lose as much; arm (c) holds (−2.1 / +1.4 / +1.4%).
    - **The offline rows, read further by the director** (`ask_rows.parquet`, series = episode × producer ×
      input product):
      - **the level carries on held-out T worlds:** E's series means against the labels' correlate 0.89 to 0.96
        on the loaded held-out cells (slope 0.83 to 1.05), and its deviance on 8-cycle sums is 0.17 to 0.33 of
        the constant's; **the timing does not:** within a series the correlation is 0.36 to 0.55;
      - **it does not fit the batches in sample either:** on the teacher- and student-driven training cells E
        is at 0.62 to 0.64 of the constant, the linear M1 at 0.66 to 0.68. The pre-stated `gap` rests on the
        base-driven cell (0.14 / 0.25 in sample, 0.59 / 0.85 held out), where 89 to 96% of labels are zero;
      - **labels above one `max_replenish` hold 43 to 63% of the label units on held-out T cells and 59 to 90%
        for the intermediate tier on V; E returns 0.25 to 0.55 of those units in every cell.** On T it makes
        the total up on zero and small labels (asked / labels 0.97 to 1.12); on V it cannot (intermediate tier
        0.70 to 0.76; slope of the level 0.40).
    - **The closed loop, from the recorded events** (the loop dataset; EXP-0166's dataset for the teacher's own
      play on the same world; scratch `/srv/research/scratch/loop_cause_ruling64.py`), `calm-020`:
      - input units asked by the **intermediate tier** (raw inputs): base stack 8,772 (mean order 8.4, largest
        14), present teacher 7,478 in its own play under variant A (12.5, largest 70, an ask in 38% of cycles), **E 4,038** (4.8); from the
        second quarter on E asks about 1,000 a quarter against the base stack's 2,400 to 2,500;
      - the final tier asks 8,425 under E (base 10,022, teacher 7,628) and gets **40%** delivered (base 68%,
        teacher 91%): its suppliers have no inputs; bids failed at TTL 8.6% against 3.4%;
      - stock per producer 17.9 units against 46.2; consumer fill 0.46 against 0.85. No fund cause (asks granted
        nothing 0.0%), no difference in investments placed.
      `calm-003` the same shape (intermediate tier 3,824 against 4,781; final tier 49% delivered against 66%).
    - **Cause (DIAGNOSTICS 65 updated):** the teacher buys raw inputs in batches several times the old action
      unit, at cycles its program over all producers picks. A head that sees one producer returns the
      conditional mean: less than half of each batch, plus small asks where the teacher asks nothing. On the
      loaded V worlds the batches are most of the units, the totals fall short at the intermediate tier, and
      nothing in the student's rule pulls a low stock back up. **The loss form, the trunk, the start and the
      window are each ruled out as sufficient** (M1 / M2, arm E, the equality start, the window rows). "More
      worlds" is not the response either: the batches are not fitted on the training worlds themselves.
    - **Ruling: what is imitated must be something a producer can compute; which part of the teacher's
      behaviour carries its edge is measured by play before any fit.** Two checks, play only, events recorded,
      one worker:
      1. **student side (closes 59.2):** arm E's saved model in closed loop on the six held-out loaded T
         world-episodes, under the rules it was fitted on, against the base stack's and the teacher's recorded
         rows of `EXP-0164-regen`. Within 3% of the base stack on at least five → the failure is the level
         range of V; else the mean rule is unstable in closed loop wherever it is played;
      2. **teacher side (decides the target):** on T-hard (16 world-episodes, 12 producers, the world rules of
         new world sets, variant A), the stage-B teacher `invest:utilg` and R as recorded references re-played
         with events, and three arms that change **only its input quantities** (its gates, investments and
         routing as planned):
         - `q:ref`: the quantities of the reference rule (`k5_rf5x_nocap`'s buy-ahead) on the same state;
         - `q:mean`: the plan's purchases of the input over its horizon divided by the horizon, every cycle;
         - `q:level`: max(0, the plan's consumption of the input over the next three cycles − stock − inbound).
    - **Pre-stated reading of check 2** (paired per world against `invest:utilg`, floor 3 SE; an arm **keeps**
      when it is `level` with it and ahead of R by 3 SE; the share of the edge over R it keeps is reported):
      - `q:ref` keeps → **the next DAgger imitates gates, investments and routing only**, the base stack's
        quantity head frozen (arm (c)'s form, which holds parity);
      - else `q:level` keeps → the labeller is the teacher with level buying, the head predicts the level
        and the decode subtracts the position (the feedback is in the decode); `q:mean` alone keeps → the
        labeller is the teacher with mean buying, M1's head;
      - none keeps → the edge needs the batches, which a producer cannot compute from what it sees: the
        question of what a producer may be shown of a plan, or of another method, goes to the user with these
        numbers.
      A kept variant that is not `invest:utilg` itself is read on V at 12 before it labels anything (EXP-0166's
      rule and cells).
    - **Budget:** allowance 2.5 from stage 3 (billed 37.955, room 13.6), sized from EXP-0167's measured plays
      on T; at least 10 stays for the DAgger run.
    - **Definitions settled with the superviser (the plan as extracted holds only the asks placed now):** a copy
      of the plan extraction beside the pinned `rb_teacher_invest.py`, under a drift guard, also reads from the
      same LP solution the planned asks per (buyer, input, ask cycle) and the planned production per (producer,
      product, cycle); the solve and the played actions are unchanged, tested by `invest:utilg` giving identical
      rows through the copy. Then, for inputs only (investment products as planned), each cycle on a fresh
      solve: `q:mean` = ceil(the plan's asks of the input summed over every ask cycle of its horizon, t
      included, ÷ the number of those cycles); `q:level` = max(0, ceil(the input's planned consumption in t,
      t + 1 and t + 2, production × the recipe's content) − stock − outstanding inbound); both under the
      teacher's own bound (`headroom`). The implementer's fact is recorded: the teacher's batch is the
      asks-now (every unit to be made within t … t + TTL placed at once, the next solve asking little), which
      is the −0.13 lag-1 autocorrelation.
    - **Wording settled before EXP-0168's freeze (2026-12-08):** an arm **keeps** when it is **not behind**
      `invest:utilg` (level or ahead by the 3 SE floor) and ahead of R by 3 SE. The order among keepers stands
      (`q:ref`, then `q:level`, then `q:mean`); an arm **ahead** of `invest:utilg` is named in the reading and
      brought to the director, since it would be the better labeller and needs its own read on V. The q-arms
      are priced from one timed `q:mean` and one timed `q:level` play on the heaviest T-hard world (their
      states differ from the teacher's); the ceil's zero line is the plan extraction's own (1e-7).

65. **EXP-0166's 42 step and EXP-0168 read: the labeller stands at 42; the teacher's edge is kept by level
    buying and by nothing simpler; the next DAgger run imitates the level and is staged behind two gates**
    (2026-12-08).
    - **Read by the director from the rows and the events** (`/srv/research/event-data/EXP-0166-rb-receipts-v-read/run42/`,
      `/srv/research/event-data/EXP-0168-rb-quantity-checks/run/`; both exit 0, recompute MATCH, datasets equal
      to their manifests; 3.522 vCPU-h in stage 4, billed 7.704 of EXP-0166's 9; 0.907 in stage 3, billed
      38.862, room 12.69):
      - **the stage-B teacher at 42, variant A:** no death on its nine plays; against R +1,249 units on V calm
        (floor 1,155, 4 of 4 worlds, ratio 1.061), +5,715 on V shocked (floor 5,915, 2 of 2, 1.269), 1.091 on
        the one panel world; against the present teacher 1.009 / 1.044. Reported, never deciding. Ruling 63's
        death clause holds at 42: **`invest:utilg` is the licensed labeller;**
      - **check 1 (arm E on six held-out loaded T world-episodes):** within 3% of the base stack on five (0.990
        to 1.004), 0.831 on `calm-082`: the pre-stated label is `level_range`. From the events the shape on
        `calm-082` is V's (intermediate tier 1,254 input units asked in the second quarter against 1,977, final
        tier 55% of its input orders delivered against 77%), and **E holds a third to a half of the base
        stack's stock in every world** (`shocked-298`: 21 and 42 units a producer against 67 and 93, with equal
        units): the mean rule runs a thin buffer everywhere and loses units only where the world is tight. Size
        alone does not sort the worlds (`shocked-298` 4,353 units, `calm-082` 4,507);
      - **check 2 (T-hard, 16 world-episodes, variant A; the teacher +993 over R, SE 195, 16 of 16, ratio
        1.103):**
        `q:level` **+6.5 against the teacher (SE 14; per world 0.994 to 1.010), +999 over R, 100.7% of the edge:
        keeps**; `q:mean` −843 (SE 217), 15% of the edge, full-order share 0.845 against 0.968, held stock
        219 against 516; `q:ref` −1,243 (SE 336), below R (−250), 37 to 45% of its input units never delivered.
        No arm is ahead of the teacher;
      - **from the events:** `q:level` buys the teacher's totals at the intermediate tier (178.4 k units against
        178.8 k) in orders a little smaller (mean 19.6 against 23.2, largest 155 against 196); `q:mean` asks
        160.4 k in orders of 8.9.
    - **What this says.** The edge is in the teacher's input quantities and in their timing: the reference
      rule's quantities lose all of it, a smoothed purchase loses 85% (an input bought late is a unit lost at
      TTL 2). But the batch is no more than **"the input the plan will consume in t, t + 1 and t + 2, minus
      what the producer holds and has on order"**. The position is the producer's own state. What a student
      has to learn is one slowly moving number per input, the consumption of the next three cycles, and the
      decode's subtraction gives the feedback arm E lacked (a low stock raises the ask by itself).
    - **Rulings:**
      - **the labeller is the stage-B teacher with level buying** (`q:level`; the plan, gates, investments and
        routing are `invest:utilg`'s). Its label for the quantity head is the level L = the input's planned
        consumption over t … t + 2, defined on every state by a fresh solve; the labels go into the record as
        a driver table;
      - **the student's quantity head predicts the level and the decode subtracts the position:**
        û = log1p((q_base + position) / `max_replenish`) + Δ(x), L̂ = `max_replenish` · expm1(û),
        ask = max(0, L̂ − stock − outstanding inbound) under `headroom`; q_base is the base stack's ask, Δ starts
        at zero, so **before any fit the student asks exactly what the base stack asks** (ruling 60's equality
        check); the loss is M1's deviance on L / `max_replenish` through the log form, as arm E;
      - **one run, staged, each stage a pre-registered gate** (stage 3, the room 12.69; estimate by the size
        rule from EXP-0168's and EXP-0164's measured seconds; events and records kept; ruling 54's plan C for
        the rounds):
        - **phase 0 (reads on V at 12, 28 world-episodes, the world rules of new world sets):** the `q:level`
          teacher against EXP-0166's recorded `invest:utilg` and R rows (not behind `invest:utilg` by 3 SE in
          either cell, no death, working capacity not lower, else stop); **the base stack under the new rules**
          against its recorded `spend_cutoff` rows (it has never been played under variant A; `loses` in a cell
          or a death → stop and to the director);
        - **phase 1 (round 0, both drivers on T, the first fit, then the gate):** offline, the level head on
          the held-out loaded T cells under the base stack's and the teacher's driving (loss against the
          cell's constant, the series-mean slope, the share returned of levels above one `max_replenish`;
          reported); **in closed loop the first student on the swap's three V worlds and on `calm-082`: at
          least 0.97 of the base stack's units on all four, else stop** and back to the director with the
          tables;
        - **phase 2:** rounds β 0.5 and 0, the third by ruling 54's closure rule, and the students' read on V
          at 12 against the base stack, R and the labeller;
      - **no separate V read:** the superviser's question is answered by phase 0 (one worker, one ledger).
        EXP-0166's unspent 1.30 returns to stage 4 (billed 7.704, 7.30 left);
      - EXP-0164's present-teacher labels and arm E are closed: nothing more is fitted on them.

66. **The level head's form is chosen by the run's own first gate, not by the director; the 64 × cap moves to
    the ask; the run is sized without the third round** (2026-12-08, on the superviser's pre-build report).
    - **Ruling 65's formula is in tension with its own argument.** For the student to start as the base stack
      the predicted level must start as q_base + position, so the prediction carries the position and the
      decode's subtraction cancels it: at the start the ask does not answer to the stock at all, and the fit
      has to unlearn the position inside Δ. The feedback ruling 65 wanted exists only when the predicted level
      does not carry the position. The equality start and the clean decode cannot both hold. The student never
      plays before its first fit (round 0 is driven by the base stack and the teacher), so the equality start
      of the quantity head is an initialisation, not a played state.
    - **Two forms, both fitted as the first student on the same round-0 records, the gate picks:**
      - **form A (ruling 65 as written):** û = log1p((q_base + position) / `max_replenish`) + Δ(x),
        L̂ = `max_replenish` · expm1(û); q_base is the student's own carried-over head (the superviser's
        option (i): equal to the base stack's ask before any fit, trainable after; no second frozen trunk);
        the equality start checked as ruling 60;
      - **form B (a fresh level head):** η = b₀ + Δ_L(x), L̂ = `max_replenish` · exp(η), b₀ the log of the mean
        label L / `max_replenish` on round 0's training records, Δ_L a new linear layer at zero; the loss M1's
        deviance on L / `max_replenish` with the η clamp [−20, 8]; the equality start is checked for the
        gates, investments and orderer only;
      - both: ask = max(0, L̂ − stock − outstanding inbound), the position from the producer's view in play and
        from the recorded columns in the fit.
    - **Phase 1's gate, pre-stated:** each form's first student plays the swap's three V worlds and `calm-082`;
      a form **passes** at 0.97 of the base stack's units or more on all four. Phase 2 takes the passing form
      with the larger sum of units over the four worlds; none passes → stop and to the director. Reported for
      both, from the records and the events: the level head's loss against the cell's constant on the held-out
      loaded T cells, the series-mean slope, the share returned of levels above one `max_replenish`, and **the
      stock held per producer against the base stack's and the labeller's** (arm E's thin buffer is the thing
      to see gone).
    - **The cap:** the 64 × bound moves from û to the ask (action = min(64, ask / `max_replenish`), the
      teacher's own encoding); ADR-0074's edge watch counts asks at the edge; the domain's `headroom` scaling
      applies after the ask as today. The level itself is not capped.
    - **The label** is as the superviser states it: L = Σ over τ = t … t + 2 and the producer's products of
      planned production × content, from the plan copy, a fresh solve on every state, per input row.
    - **Size:** the superviser's option (1). The run is sized for phases 0 to 2 with the second first-student
      fit added (estimate about 7.2, guard about 10.7, inside stage 3's 12.69); a third round, if ruling 54's
      closure rule fires, gets its own size step and stop from the measured rounds, inside what is left.
    - **The label is the integer level the labeller acts on (settled before EXP-0169's freeze, 2026-12-08):**
      label = ceil(L − 1e-7), not the fractional L. The labeller asks ceil(L − 1e-7) − position and the
      student's decode rounds L̂ − position to the nearest unit (the base stack's encoding, which form A's
      equality start needs), so a student predicting the fractional L exactly would ask about 2.5% fewer units
      at the intermediate tier's mean order (19.6) and drop asks under half a unit. DAgger imitates the action
      taken; the decode stays a round. "Working capacity not lower" in the phase gates is a paired 3 SE test
      and is named so; the series-mean slope is computed on series means.

67. **EXP-0169 stopped at phase 1's gate; from the events the first students ask to a near-constant level in
    every world; one replay with measurements decides between three causes before anything is refitted**
    (2026-12-08).
    - **Checked from the files** (`/srv/research/dagger-records/EXP-0169/run/`: `job.exit` 3 at `gate_stop`,
      `reading.json` `stopped` / `gate_fails`; 2.657 vCPU-h, stage 3 billed 41.519, room 10.03; round 0's
      records and both first students' models are kept):
      - **phase 0 passed:** the `q:level` labeller against `invest:utilg` −9.8 units (SE 11.1) calm and −43.6
        (SE 43.7) shocked, against R +655 (16 of 16 worlds, 1.087) and +1,632 (4 of 4, 1.118), no death; **the
        base stack under variant A** level with its `spend_cutoff` rows (1.020 / 0.994 / 1.000 on the three
        swap worlds), no death; it sits at 0.88 of R calm and 0.78 shocked, 19 to 30% under the labeller;
      - **phase 1:** start checks exact; offline both forms are 31 to 42% below the cell's constant on the
        held-out loaded T cells, series-mean slope 0.96 to 1.00, levels above one `max_replenish` returned at
        0.63 to 0.77; **the gate fails for both** (form A 0.989 / 1.052 / 0.326 / 0.622 of the base stack on
        `calm-082` / `calm-003` / `calm-007` / `calm-020`; form B 0.940 / 1.008 / 0.402 / 0.657).
    - **From the events, by the director** (dataset under the run directory; scratch
      `/srv/research/scratch/level_gate_ruling67.py`):
      - **the students' level is about the same number in every world:** ask + position on an ask cycle is 6.4
        to 9.6 units a series for both forms, both tiers and all four worlds (p90 9 to 16, largest 14 to 28);
        the labeller's in its own play is 13 to 14 on `calm-003`, 21 to 23 on `calm-020` and 29 to 33 on
        `calm-007` (p90 45 to 53, largest 86 to 113). A tier's students ask 40 to 50 units a cycle in every
        world; the labeller's tier asks 42 on `calm-003`, 73 to 82 on `calm-020`, 103 to 120 on `calm-007`.
        The students pass where the world's level is near their number and fail where it is two to four times
        it. The two forms give the same number to the first decimal;
      - **the divergence starts at near-equal states, so the spiral is a consequence:** on `calm-007` the
        intermediate tier's students ask more than the labeller in cycle 1 (129 and 113 against 63); in cycle 5
        the labeller asks 125 from a position of 77, the students 34 to 37 from 94 to 97; by cycle 8 its level
        is 20.6 a series, theirs 9.4;
      - on rich states the label is often zero: the intermediate tier of `calm-082` under the base stack's
        driving has all 800 level labels at zero in cycles 51 to 100 (the base stack asks 12.4 units a
        producer-cycle there).
    - **Three causes, not yet separated; they call for different fixes:**
      (a) **play is not the offline function:** the start checks compare the base stack's function, and the
      columns the fit newly reads (v6's demand history, the wider copies) enter at zero weight, so a difference
      between the features in play and in the records would pass every check and show as a flat response in
      play (arm E's thin buffer in every world would be the same thing); (b) **the head's inputs are at the
      normaliser's clip in the larger worlds**, so it cannot express a level above its range; (c) **the label
      is not determined for one producer** (a plan's choice between like producers), which compresses each
      prediction to the tier's mean share but should not halve a tier's total.
    - **Ruling: the superviser's replay goes ahead, with these measurements on the recorded gate episodes**
      (both forms on `calm-007` and `calm-082`; scripted decisions, no policy played again):
      1. the student's L̂ and decoded ask recomputed per decision through the records' feature path, against
         the ask played: any difference is cause (a), the differing columns named;
      2. the labeller's level on the same states from a fresh solve: slope and level by cycle band against L̂;
      3. per input column, the share of these decisions at the normaliser's clip, beside the same share on
         round 0's training records;
      4. offline, per held-out world (not pooled): series-mean slope, the share returned above one
         `max_replenish`, and the world's mean label level.
    - **Pre-stated branches:** (a) → the play path is fixed, a test compares every column between play and
      record on the same state, and the gate is replayed with the kept models (no rollout, no fit); (b) → the
      level is expressed on a scale that follows the producer (its own throughput), the first students refitted
      on the kept round-0 records, the gate replayed; (c) or a low labeller level on the students' own states →
      back to the director before any fit. Local if the timed first episode puts the whole under two minutes,
      else a ccx23 inside 1.0 from stage 3.
    - **Correction (2026-12-08, the superviser's finding, verified by the director from the events): the
      reading above is an artefact, and (a) / (b) / (c) do not arise.** The recorded asks are what the env's
      decode let through after fitting a producer's asks into its inventory headroom, not what the policy
      wanted; "a near-constant level in every world" and "the divergence at cycle 5" were read from them.
      **The first students never expand the inventory limit:** it stays at its initial 27 to 32 units a
      producer (0 or 1 expansion toggles an episode) while the labeller takes it to 149 to 177 (49 to 63
      toggles) and the base stack to about 1,900 (about 775); on `calm-007` and `calm-020` the students' asks
      are cut on 77 to 100% of producer-cycles from cycle 11. Restoration and upgrade toggles are learnt
      (1,081 to 1,167 and 214 to 277 against the labeller's 1,068 to 1,123 and 254 to 310). At cycle 1, on
      identical unbound states, the students' level is 0.76 to 1.32 of the labeller's at the intermediate
      tier. **Cause (d): the expansion gate**, a toggle the labeller sets on 2.7% of loaded producer-cycles
      (0.7% on base-driven states), which the fitted head never fires. Pending its confirmation by a head swap
      (the students with the labeller's expansion bit, the four gate worlds, local, recorded).
    - **Asked for beside the swap:** a diagnostic arm with the expansion bit set to "this producer's asks were
      cut by the headroom in the previous cycle" (not a candidate policy: it tells whether a reactive own-state
      signal is enough); a query on what the labeller's expansion follows (P(expand | bound), P(bound | expand)
      at the cycle and within three cycles, on its V plays and round 0's teacher-driven states); the gate
      head's probability on the positive labels and its AUC, beside restoration's and upgrade's.
    - **The direction stated before the reading:** if the labeller's expansion is explained by the producer's
      own shortfall and the reactive arm brings the students to 0.97 of the base stack on all four worlds, the
      expansion gate gets the own-state feature it lacks (the shortfall of its wanted asks against its
      headroom, from its own level head, and "bound last cycle") at zero weight, the first students are
      refitted on the kept round-0 records and the gate replayed (ruling 46's pattern: a learned head, not a
      rule in the policy). Else back to the director.
    - **The record:** the driver table carries the pre-decode intent of student-driven decisions (the wanted
      asks and L̂), so that what a policy wanted is never inferred from what the decode let through. Arm E's
      diagnosis (ruling 64) stands: it expanded as the base stack does (778 toggles), its limits were not
      binding.

68. **The probe read: cause (d) confirmed, the level head is sound; the expansion head ranks well and is
    decoded wrongly; the decode is chosen by play with the kept models, then the rounds resume** (2026-12-08).
    - **Read by the director from the rows** (`/srv/research/dagger-records/EXP-0169/probe/`: exit 0, four
      replays exact, 0 other components differing over 4,800 decisions an arm, `own` equal to the recorded gate
      rows; 0.495 vCPU-h, the ledger worker 0.855; stage 3 billed 42.869, room 8.68):
      - **the first students with the labeller's expansion bit** (`swap`): 0.998 to 1.084 of the base stack on
        the four gate worlds (form A 1.012 / 1.058 / 1.016 / 1.066, form B 0.998 / 1.015 / 1.084 / 1.064 on
        `calm-082` / `calm-003` / `calm-007` / `calm-020`), no death. **Against the labeller on the three V
        worlds: 0.90 to 0.96** (it is 1.12 to 1.14 of the base stack there), after one fit on round 0 alone;
      - **with the bit set by "asks cut in the previous cycle"** (`reactive`, a diagnostic): 1.004 to 1.089,
        with 40% fewer expansions than the swap. A reactive own-state signal is enough for the units here;
      - **the expansion head on held-out teacher-driven states:** AUC 0.925, mean probability on the positive
        labels 0.15, 11% of them at 0.5 or above, on a label on in 0.8% of rows (88 of 10,800); restoration
        0.983 / 0.91 / 93%, upgrade 0.922 / 0.59 / 59%. It ranks the states and never crosses the threshold;
      - **what the labeller's expansion follows** (`expansion_trigger.sql`): about half of its expansions fall
        on or just after a cycle where its asks were cut; the rest come with its wanted asks still 22 units
        under the headroom (41 at other cycles): the program expands when its planned later asks would pass
        the limit, so the cycle of an expansion is partly the program's choice;
      - **the level head:** the play path equals the records' path on every column and decision (cause (a)
        excluded); on `calm-007` the students wanted 27 to 31 k input units and 6.7 to 7.7 k passed the
        headroom; on their own states the mean L̂ matches the labeller's level (0.83 to 1.50 at the
        intermediate tier of `calm-007`) and the per-decision slope is low (0.12 to 0.56): the mean is right,
        the variation is missed, and with the expansion fixed that costs no unit on these worlds;
      - in play the columns `short` and `lost_late` sit beyond the normaliser's clip on 0.26 to 0.42 of
        decisions against under 0.13 in training (reported; the copies are re-chosen with student-driven
        records at the first fit of phase 2).
    - **What this says.** A toggle that the labeller sets rarely and at a cycle partly of its program's
      choosing gets a small calibrated probability on every cycle around the moment it is due. Thresholding
      that at 0.5 never fires. The matching decode of a fitted probability is to take the action at the rate
      the head predicts. My pre-stated direction (a missing own-state feature) is not what the reading shows:
      the head already ranks at 0.925; the decision rule is what fails.
    - **Rulings:**
      - **the decode of a toggle is tested in three forms with the kept first students, no fit:**
        `t50` (the threshold 0.5, as run), `acc:exp` (the inventory-expansion bit by an accumulator: per
        producer A ← A + p, starting at 0.5; fire and subtract 1 when A ≥ 1; the other two bits at 0.5),
        `acc:all` (all three bits by the accumulator). The accumulator is deterministic, keeps the expected
        count of the head's own probabilities, and holds no knowledge of the domain;
      - **phase 1's gate is read again on these plays** (the four gate worlds, both forms, events recorded,
        the pre-decode intent in the driver table): a (form, decode) passes at 0.97 of the base stack on all
        four; the rounds take the passing pair with the largest sum of units, a tie within 1% going to the
        simpler decode (`t50`, then `acc:exp`, then `acc:all`). None passes → the expansion head is refitted
        with the own-state features (the signed margin of its wanted asks against its headroom, the fill
        after its asks, "cut last cycle") at zero weight, and it comes back to the director;
      - **phase 2 resumes in the same run on the kept round-0 records and models** with the chosen pair
        (ruling 54's plan C; the copies re-chosen on round 0 plus the first student-driven records; labels and
        intent recorded; the students' read on V at 12 against the base stack, R and the labeller). This is an
        amendment of EXP-0169's pre-registration, named as such: the gate's line and worlds are unchanged, the
        decode arms and their order of preference are added before they are played;
      - **size:** one worker, one ledger; the guard inside stage 3's 8.68, the third round sized separately
        as before. If the estimate's guard passes the room, the students' V read is cut to the first and the
        last student.
    - **The copies' second trigger (settled before the amendment's freeze, 2026-12-08):** ruling 60's rule picks
      a column only when its robust scale grows past twice the old one, so it cannot pick a column whose values
      sit beyond the clip without a wider scale (`short` was not chosen in the dry run). Added: a column also
      gets a copy when its share beyond the clip on round 1's **student-acted** records exceeds **0.10**; the
      copy's centre and robust scale come from all the records of the fit (ruling 52's `robust_scale`), it
      enters at zero weight, and the scale trigger stays. Named properties of the accumulator: in β-mixed
      rollouts it advances only on student-acted decisions; a fire the domain gates off still uses its unit.

69. **The decode gate fails for every pair; the expansion head has no signal on states the student itself
    makes cramped; those states are what DAgger's next round labels, so the rounds proceed and the gate moves
    behind the first student fitted on student-driven states** (2026-12-08).
    - **Checked from the files** (`/srv/research/dagger-records/EXP-0169/amend/`: `job.exit` 3 at
      `stopped:gate_fails`, recompute MATCH, the eight `t50` plays equal to the recorded gate rows, no death in
      24 plays; 0.592 vCPU-h, stage 3 billed 43.758, room 7.79):
      - **no (form, decode) pair passes.** The best is form A with the accumulator on the expansion bit:
        0.987 / 1.059 / 0.518 / 0.850 of the base stack on `calm-082` / `calm-003` / `calm-007` / `calm-020`
        (sum 18,275 units; `t50` 15,148). The accumulator adds 11 to 21% of units and fires 1 to 10 expansions
        an episode, against 48 to 68 under the labeller's bit;
      - **on the students' own states the labeller says "expand" on 759 to 781 of 1,200 decisions on
        `calm-007` and `calm-020`** (nearly every decision of a producer that buys inputs) and on 340 to 664 on
        the two controls, while the head's probability there is 0.002 to 0.011 whether the labeller wants the
        expansion or not.
    - **What this says.** The head's ranking (AUC 0.925) was read on teacher-driven states. Round 0 holds no
      cramped state: the base stack's limits are enormous and the labeller keeps its own ahead of its need. The
      state "my asks are cut again and again" exists only under the student's driving, and there the labeller's
      label is plain and frequent. This is the shift DAgger's rounds exist to close. **My gate behind round 0
      was right to keep a broken first student from being read as a result and wrong as a stop of the
      procedure:** it stopped the run before the round that supplies these labels. A rate decode cannot repair
      a probability that does not move.
    - **Not taken:** a fit on the gate plays' labels (three of the four gate worlds are V worlds and the fourth
      is held out: the validation read would be spent on training); the reactive rule in the policy (a hand
      rule; it stays the probe's measured fact, 1.004 to 1.089).
    - **Rulings (amendment 2 of EXP-0169's pre-registration, named as such, frozen before play):**
      - **round 1 on T** with the first student in the pair with the largest sum of units, **form A with
        `acc:exp`**, β 0.5, ruling 54's plan C; labels and intent recorded;
      - **the second student** is fitted warm from it on rounds 0 and 1. **The toggles' head gets two own-state
        inputs**, computed in the forward pass from recorded columns and the student's own level head
        (detached): the signed margin (headroom − Σ wanted asks) / `max_replenish` and the fill after its asks
        (held + inbound + Σ wanted asks) / limit, at zero weight, the start checked as an equality of decisions
        with the first student. "Cut last cycle" is not added (round 0's records do not hold it). The copies'
        two triggers as ruling 68;
      - **the gate moves behind the second student and asks whether the procedure converges:** it plays the
        four gate worlds under `acc:exp`; round 2 (β 0) follows when its sum of units over the four exceeds the
        first student's 18,275, else stop and to the director. The 0.97 line is reported for it, not deciding;
      - **the reading is the students' read on V at 12** (the second and the third student; the base stack, R
        and the labeller as recorded), reported with and without the three V worlds the gate has used; closure
        against the labeller by ruling 54's definition;
      - **size:** rounds 1 and 2, two fits, the gate's four plays and the V read from measured seconds; the
        guard inside stage 3's 7.79, and up to 2.0 of the reserve (3.61 left) may cover it. No third round in
        this run.

70. **EXP-0169 read: the third student is ahead of R in both cells on V at 12 and within 1.1% of its teacher;
    no third round; the next read is the transfer to 42** (2026-12-08).
    - **Read by the director from the rows** (`/srv/research/dagger-records/EXP-0169/amend2/`: exit 0,
      recompute MATCH, `valid`, no death in any play; 3.281 vCPU-h, stage 3 billed 47.039, room 4.51;
      references: the base stack's and the labeller's phase-0 plays, R = the best member per world-episode of
      EXP-0166's rows; every stack under the world rules of new world sets):
      - **the gate behind the second student:** 23,763 units against the first student's 18,275; 1.048 / 1.078
        / 0.995 / 1.005 of the base stack on the four gate worlds, 15 to 36 expansions an episode;
      - **the third student `s2` against R:** calm **+561 units (SE 125, 16 of 16 worlds, ratio 1.075)**,
        shocked panel **+1,471 (SE 338, 4 of 4, ratio 1.107)**: ahead by more than 4 SE in both cells;
      - **against the labeller:** 0.989 of its units (calm −94, SE 16; shocked −161, SE 41; behind in every
        world by about 1%); pooled closure of the labeller's lead over the base stack 0.958 (the second
        student 0.628);
      - **against the base stack:** +1,483 (SE 525, 16 of 16) calm and +4,510 (SE 1,635, 4 of 4) shocked,
        ratios 1.225 and 1.420, ahead on 28 of 28 world-episodes; 2.8 SE in both cells because the gain grows
        with the world, so the pre-registered label is `parity` and ruling 54's closure is undefined (the
        labeller's own lead over the base stack is 2.97 SE);
      - **the guards, `s2` / R's member / the labeller:** orders delivered in full 0.952 / 0.891 / 0.969 calm
        and 0.938 / 0.826 / 0.959 shocked; the worst-served consumer's fill 0.943 / 0.853 / 0.960 and 0.918 /
        0.763 / 0.940; working capacity at the end 1.84 × R's (never under it, the least 1.29 ×) and 1.04 to
        1.08 × the labeller's; held stock 458 / 963 / 395 units a cycle calm and 849 / 1,818 / 743 shocked
        (half of R's: no hoarding).
    - **What this says.** A stack whose producer and orderer are learnt (default accept) delivers 7.5% and
      10.7% more units than the best hand-written member in hindsight on validation worlds at 12 producers,
      with every guard better than R's. Each round closed more of the labeller's lead (0.63, then 0.96): the
      labels on the student's own states were what the first student lacked. Limits named: 12 producers
      only; 20 worlds; three of the 16 calm worlds were used by the gate (without them +1,659 against the base
      stack, 13 of 13); not a gate report (gate v3 predates these world rules); the accept turn is the
      default rule.
    - **Rulings:**
      - **no third round now:** the student is 1.1% short of its labeller, and the rule that would call the
        round is undefined; the room goes to the transfer read. `s2` with `acc:exp` is the rebuild's
        candidate stack until a later student replaces it;
      - **the transfer read at 42** (ruling 25: training at 12 only): `s2` and the base stack on the nine
        42-producer world-episodes of EXP-0166 (V calm 4 worlds, V shocked 2, the panel world's 3 episodes),
        under the same world rules with `accept_slots` 1,024 / 128 / 96, against the recorded rows of R, the
        present teacher and `invest:utilg`. Pre-stated: **`transfers`** when no play dies and `s2` is not
        behind R by the 3 SE floor in the V calm cell; the shocked cells have one or two worlds and are
        reported. Reported beside it: ratios to R, to the labeller and to the base stack, the guards above,
        bids past the slots, and the columns beyond the clip at 42 against 12 (the students have never seen
        42). Events recorded if the size step keeps them inside the guard, named either way. Allowance 2.5
        from stage 3's 4.51;
      - **then the gate path:** the director writes the one gate revision (the uncapped reference members and
        `headroom`, the working-capacity guard, the accept slots and producer turns in a candidate's report,
        the fund signal). One question in it is the user's: the stage-B teacher is now the strongest known
        policy and by the standing rule belongs in the next roster, which would set the hindsight baseline at
        the candidate's own teacher; it is put to him with these numbers and the 42 read.
    - **Wording settled before EXP-0170's freeze (2026-12-08):** the deciding clause's "no play dies" counts
      the candidate `s2`'s nine plays only. A death of the base stack at 42 is named in the reading and brought
      to the director; it does not change the candidate's label.

71. **EXP-0170 read: the pre-stated label is `transfers`, and the candidate does not hold at 42; the label's
    rule was the director's and had no power; one probe separates the expansion head from the rest**
    (2026-12-08).
    - **Read by the director from the rows** (`/srv/research/event-data/EXP-0170-rb-transfer42/run/`: exit 0,
      recompute MATCH, `valid`, no death in 18 plays, 0 bids past the slots; 0.830 vCPU-h, stage 3 billed
      47.869, room 3.68; R, the present teacher and `invest:utilg` from EXP-0166's recorded 42 rows):
      - **`s2` against R by world-episode:** 0.686 (`ws_loaded` calm-004), **1.045 (`ws_loaded` calm-005)**,
        0.297 and 0.203 (`ws_wide` calm-001, -005), 0.108 and 0.205 (`ws_wide` shocked-259, -271), 0.347 to
        0.354 (the panel world's three episodes). Pooled 0.71 calm, 0.15 V shocked, 0.35 panel. Orders
        delivered in full 0.00 to 0.37 on the eight failing world-episodes, 0.98 on calm-005;
      - **the base stack at 42 under the new rules** is 0.80 to 1.03 of R (0.94 to 1.03 on eight of nine);
        the labeller is 1.05 to 1.29 of R;
      - **from the events:** on eight of nine world-episodes `s2`'s inventory limit stays at its start value
        (29 to 31 units, 0 or 1 expansion; the base stack ends at 1,163 to 1,956); on calm-005 it makes 360
        expansions and the limit reaches 282. Its asks are cut on 0.76 of producer-cycles (the base stack
        0.12). Input columns beyond the normaliser's clip at 42 against 12: producer `input[28]` and
        `product[19]` 0.95 against 0.00, orderer `global[8]` 0.90 against 0.00, `lost_price` 0.50 against
        0.16.
    - **The label and its rule.** By the rule frozen in ruling 70 the read says `transfers`: no candidate play
      died, and in the V calm cell `s2` is −5,972 units against R with SE 3,686 (−1.6 SE, four worlds). **That
      rule was mine and it could not fail:** four worlds, one of them four times the size of the others, give
      no 3 SE floor a loss of 29% can reach. The record states the pre-registered label and, in the same
      weight beside it, that **`s2` does not hold at 42** (0.11 to 0.69 of R on eight of nine world-episodes)
      and is **not a 42-producer candidate**. From here a transfer read's deciding clause carries a
      per-world-episode line (a share of R on a stated number of world-episodes), not only a paired floor.
    - **Cause, as far as the record goes:** the collapse is EXP-0169's at 12 before its rounds, an inventory
      limit never expanded, on states at 42 that lie outside the range the students were fitted on. Not yet
      separated: whether the expansion head alone fails there or the level and orderer heads as well
      (calm-005, where it expands, is at 1.045).
    - **Ruling: one probe before any strategy** (play only, events recorded, stage 3, allowance 1.0): `s2` on
      the nine world-episodes with the expansion bit set to "asks cut in the previous cycle" (the diagnostic
      arm of ruling 67, no planner needed at 42), beside `own` as the neutrality check against EXP-0170's
      rows. From the same plays' `decision_intent` and the labeller's recorded own plays: the student's wanted
      asks against what passed, and its level against the labeller's by tier.
      **Pre-stated:** `expansion` when the reactive arm is at 0.95 of R or more on at least seven of the nine
      world-episodes (then the lever at 42 is the expansion head, and the question becomes how it is taught
      or scaled for 42); else `more_than_expansion`, and the level and orderer heads are read at 42 before
      anything is fitted.
    - **Not started:** DAgger rounds with 42-producer worlds, or inputs made free of the economy's size. Which
      of them follows is decided on the probe; the first costs labeller solves at 42 (about 0.4 vCPU-h a
      world-episode) and needs the tranche re-planned.
    - **The roster question for the user waits:** a candidate that holds only at 12 does not yet put it.
    - **The probe gets a second arm (2026-12-08, on the superviser's answer about the columns).** The three
      inputs beyond the clip at 42 are raw counts of producers (`suppliers`, `declarers`,
      `eligible_producer_count`; 4.0 producers declare a product at 12 on average, 12.2 at 42), each with a
      size-free share already beside it. Arm **`neutral`**: `s2` on the nine world-episodes with those three
      counts presented at the size it was fitted on (count × 12 ÷ the world's producers), nothing else changed;
      a diagnostic, play only. Pre-stated: **`inputs`** when it is at 0.95 of R or more on at least seven of
      the nine, read beside `expansion`, each on its own. `inputs` → the raw counts leave the students' inputs
      (the shares stay) and the fit is repeated on the kept records before any 42-producer world enters
      DAgger; `expansion` without `inputs` → the expansion head is taught at 42; neither → the level and
      orderer heads are read at 42. The probe's allowance is 1.6 (the superviser's cut stands: `reactive` on
      nine, `own` on calm-004).

72. **EXP-0171 read: at 42 neither the expansion bit nor the three counts is enough; the students have never
    been fitted on a 42-producer state; DAgger takes 42-producer training worlds, with sparse labels**
    (2026-12-08).
    - **Read by the director from the rows** (`/srv/research/event-data/EXP-0171-rb-expansion42/run/`: exit 0,
      recompute MATCH, `own` on calm-004 equal to EXP-0170's row, no death; 0.902 vCPU-h and a ledger worker
      of 0.921, stage 3 billed 49.692, room 1.86):
      - **`reactive`** (the expansion bit set by "asks cut last cycle"): 0.63 to 0.94 of R on eight
        world-episodes and 1.04 on calm-005, pooled 0.81 (`own` pooled 0.71 calm, 0.15 shocked, 0.35 panel):
        `more_than_expansion`. With it the limit is no longer the bound (85 to 198 expansions, asks cut on
        0.02 to 0.12 of producer-cycles), and units stay at 0.63 to 0.81 of R on `ws_wide` and the panel;
      - **`neutral`** (the three raw counts at the fitted size): 0.11 to 0.75 on eight, 1.04 on calm-005,
        pooled 0.53: `not_inputs`. The expansion head still does not fire (0 to 22 expansions on eight);
      - **the final tier's level** on unbound decisions is a third to two thirds of the labeller's on every
        world-episode (9.5 to 10.8 against 31 on the panel; 3.0 to 5.0 against 6.7 to 16.4 on `ws_wide`); the
        intermediate tier's is at or above the labeller's except on `ws_wide` shocked. The orderer is not
        separated.
    - **Cause.** At 42 two heads fail, and they fail for one reason: nothing was fitted on a 42-producer
      state. In the 12-producer training worlds the number of producers a product has, a producer's share of
      demand, of the fund and of receipts barely vary, so the fit could not learn how the level or the need to
      expand depends on them. Presenting three counts at the old size does not supply what was never learnt.
      Ruling 25 staged it so: training at 12 with 42 as a transfer read, and training at 42 if the transfer
      fails. It has failed.
    - **Rulings:**
      - **the next step is DAgger rounds on 42-producer training worlds** (the labeller, the level head, the
        decode and the students as EXP-0169's; warm from `s2`; the 12-producer records stay in every fit):
        - **worlds:** a 42-producer training set from the training seeds, `ws_loaded` and `ws_wide`, calm and
          shocked in V's proportion, **16 world-episodes for the rounds and 4 held out for the gate**; none of
          V, the gate sets or the sealed worlds;
        - **labels are sparse:** the labeller's solve costs about 6 CPU-s a cycle at 42, so a rollout is
          labelled on **every fourth cycle** (every producer and orderer decision of that cycle, from one
          solve), the cycles fixed by the episode's key; the student's rollouts themselves are cheap;
        - **round A, β 0, two drivers on each world-episode:** `s2` as it is (the cramped states, where the
          expansion label is plain) and `s2` with the reactive bit (states near where a repaired student will
          be, for the level and the orderer). The reactive bit is a driver of states only; it enters no
          student;
        - **the third-size student** is fitted on rounds 0 to 2 at 12 plus round A; the copies' two triggers
          are run again with the 42 records (the clip trigger takes the three counts);
        - **the gate (convergence):** its units summed over the 4 held-out 42-producer world-episodes exceed
          `s2`'s there, else stop and to the director; then **round B** (driven by it, β 0, sparse labels) and
          the next fit;
        - **the reading, with a per-world-episode line as ruling 71 requires:** on V at 42 (EXP-0170's nine
          world-episodes) **`holds_at_42`** when no candidate play dies and the last student is at 0.95 of R
          or more on at least seven of the nine; paired differences against R, the labeller and the base
          stack, and the guards, reported. **And at 12, no regression:** on V at 12 the last student is not
          behind `s2` by the 3 SE floor in either cell;
      - **budget, the tranche re-planned:** the scale target comes before the accept head, so stage 4's 7.30
        moves into stage 3 (room 9.16); the reserve (3.61) is untouched. Allowance for this step 9.0, sized
        from EXP-0166's and EXP-0170's measured seconds at 42 and EXP-0169's fits; if the guard passes it, the
        cut is the label spacing (every sixth cycle) before the number of worlds;
      - **not taken:** inputs made free of the economy's size as the only fix (the fit cannot learn a
        dependence on quantities that do not vary in its data; the copies cover the clipped counts), and a
        separate read of the orderer at 42 (the rounds label it too).
    - **Settled on the superviser's pre-build checks (2026-12-08):**
      - **the worlds exist:** T's list holds 24 `ws_*` worlds at 42 (`ws_loaded` 8 calm + 4 shocked, `ws_wide`
        the same), which DAgger had filtered out; they share no seed with V, the gate registries or the
        reserved tiers. The split, by name: 4 held out for the gate (3 calm, 1 shocked), 16 for the rounds
        (11 calm, 5 shocked), 4 unused;
      - **the size as ruled does not fit** (the labeller at 42 measured at 11.4 s a cycle on average, 26 to 29
        on `ws_wide` shocked; estimate 10.8, guard 16.1). **Taken: the superviser's option (a).** This step is
        round A on the 16 world-episodes with both drivers, **labels on every eighth cycle**, its fit, the
        convergence gate and the two V reads (at 42 with the per-world-episode line, at 12 for no regression);
        estimate 5.6, guard 8.4 inside the 9.0. **Round B is sized apart** from round A's measured labeller
        seconds, and is ordered only if the gate passes and the student does not yet hold at 42. More worlds
        with sparser labels is preferred to fewer worlds labelled densely: decisions a few cycles apart in one
        world say nearly the same thing, another world does not;
      - **what sparse labels carry between solves:** the demand history is recorded on every cycle without a
        solve (exact). Stage B's trailing utilisation is filled only by solves, so at spacing 8 its 14-cycle
        window holds one sample; it enters the investment labels. **It is measured before the rollouts, and the
        measurement decides:** on one student-driven 42-producer training world-episode, the labels at the
        sparse cycles against the labels a dense solve of the same states gives; the step keeps spacing 8 when
        each of the three toggles agrees on 0.95 of decisions or more and the level labels are within one unit
        on 0.95 of rows or more; **else it falls back, without a round with the director, to spacing 4 on 8
        of the 16 world-episodes** (both drivers; inside the same allowance by the size rule, else stop);
      - a timing step on the worker (one labelled cycle a world family on student-driven states) comes before
        the size, since the cramped states may solve slower than the labeller's own.
    - **The size at measured prices, and the allowance (2026-12-08, before EXP-0172's freeze).** The 5.6 / 8.4
      above left out the approximation check and priced plays at the mean; at the class maximum the step as
      ruled has a guard of 12.1 to 13.0, of which about 6.8 does not depend on the label spacing. Settled:
      - **the 16 world-episodes and spacing 8 stay** (the superviser's (B), 8 world-episodes, gives up the
        variety of worlds the step is for);
      - **the approximation check is a measurement, not a branch:** the dense solve of one training
        world-episode runs as one more job of the pool beside the rollouts (about 1,350 CPU-s shared over the
        cores, not 1,350 s of a worker waiting on one core). It is reported with the reading (agreement of
        each toggle and of the level labels with the sparse cycles' labels); under 0.95 it is named, and a
        round B then labels every fourth cycle. The fallback branch of the earlier settlement is dropped;
      - **allowance 12.5:** stage 1 is closed with 3.62 unspent (billed 36.38 of 40), which moves into stage 3
        (room 12.78); the reserve (3.61) stays untouched. If the ledger does not hold that line, the
        difference comes from the reserve, up to 3.4;
      - **if the worker's timed size still passes 12.5,** round A drops world-episodes by name from the end of
        its list, to 14 and then 12; under 12 the step stops and comes to the director;
      - the 12-producer records are thinned so that round A's 42-producer records stay whole within 300 k a
        kind, the share of 42-producer records in the fit reported; held-out worlds are chosen per size.

73. **EXP-0172 ended `invalid` on a counting bug in its own check, with round A and the fit sound; the resume
    is approved; the sparse-label check reads differently from its headline** (2026-12-09).
    - **What happened** (`/srv/research/event-data/EXP-0172-rb-dagger42/run/`: `job.exit` 2, `invalid`): the
      validity check compared the fit's 12-producer record counts with `s2`'s after subtracting round A's
      records twice; the real counts equal `s2`'s. Round A (32 rollouts and the check, no death), the records
      and the fitted student `s3` (6 epochs, not diverged, start check exact) are kept. **The launch was run
      as a background task; when it ended it took the guard and the watchdog with it, and the server idled
      from 23:12Z until it was found at 00:30Z: about 5.3 vCPU-h lost** (life 8.533; stage 3 billed 58.225,
      room 4.245). Launches run in the foreground and the two PIDs are checked after the launch returns.
    - **The resume is approved as the superviser set it:** the one-line fix with a test that runs the check, a
      re-freeze naming v1 and reusing round A, the records and `s3` byte for byte, then the gate (8 plays),
      V at 42 (9) and V at 12 (28); guard about 2.4, the whole step about 10.9 of the 12.5.
    - **The sparse-label check, read by the director from `check_rows.jsonl`** (one `ws_loaded` calm
      training world-episode, 13 sparse cycles against the dense solve of the same states):
      - **level labels: no bias, and the tier's total is the same.** Sparse over dense by sum 1.000
        (intermediate tier) and 1.003 (final tier); summed over a tier and a cycle the two differ by 0.2% at
        the median and never by 10%. What differs is the row of one producer: correlation 0.70 at the
        intermediate tier and **0.29 at the final tier**, within one unit on 0.61 and 0.30 of rows. **Two
        solves of nearly the same state give the same total and hand it to different producers.** At 42 a
        product has about twelve like producers (four at 12), and the program's choice between them is
        arbitrary. So "0.453 within one unit" is not the approximation's error; a dense solve run twice would
        show much of it. A mean-seeking fit of such labels learns the even share;
      - **toggles: the approximation shows in the first labelled cycles only.** At cycle 10 the sparse labels
        hold 17 restorations and 15 upgrades against the dense 42 and 42 (the trailing utilisation there rests
        on the one solve of cycle 2); from cycle 18 on the counts agree within two a cycle.
    - **Rulings:**
      - the check's headline is recorded with this reading beside it; `s3` is judged as fitted, with the one
        named limitation that its early-cycle investment labels at 42 are too few;
      - **for a round B the labels stay on every eighth cycle, with every cycle solved up to cycle 16**
        (early solves are the cheap ones), which removes the early bias; "every fourth cycle" (ruling 72) is
        withdrawn, since spacing was not the cause;
      - **the plan's choice between like producers is entered in DIAGNOSTICS as a measured property of the
        labels** (per-producer level labels at 42 agree between two solves at 0.29 at the final tier while the
        tier's total agrees to 0.2%). Whether the labeller should break that tie evenly, so that a producer's
        label follows from its own state, is decided after `s3`'s read at 42; it would be a new labeller
        variant and would need its own read.

74. **EXP-0172 read: one round at 42 takes the student from 0.46 to 0.85 of R there and costs nothing at 12; it
    does not yet hold at 42; round B is ordered** (2026-12-09).
    - **Read by the director from the rows** (`/srv/research/event-data/EXP-0172-rb-dagger42/resume/`: exit 0,
      recompute MATCH, `valid`, no death; the resume 0.905 vCPU-h; stage 3 billed 60.478, room 1.992):
      - **the gate (4 held-out 42-producer training world-episodes):** `s3` 48,734 units against `s2`'s 30,823
        (+58%): the procedure converges at 42. By world-episode 21,460 / 18,309 / 7,402 / 1,563 against 6,917 /
        18,360 / 2,960 / 2,586 (the shocked one is lower);
      - **V at 42 (nine world-episodes): `not_yet_at_42`.** `s3` against R: 1.043 on `ws_loaded` calm-005,
        0.551 on calm-004, 0.698 and 0.550 on `ws_wide` calm, 0.913 and 0.794 on `ws_wide` shocked, 0.849 to
        0.880 on the panel's three; one of nine at 0.95 (the line is seven). **Pooled 0.853 of R (`s2` 0.461)
        and 0.763 of the labeller.** Orders delivered in full 0.20 to 0.70 on the eight (0.98 on calm-005): the
        units come back before the full orders do. The expansion head fires (232 to 1,066 expansions a play).
        On calm-004 `s3` is under `s2` (0.80 of it);
      - **V at 12 (28 world-episodes): `no_regression`** against `s2` (calm +7.1 ± 10.0, shocked −35.9 ± 38.6,
        no guard worse).
    - **What this says.** Labels on 42-producer states were what the students lacked there, as the labels on
      their own states were at 12; one round closed most of the way to R and the 12-producer result is
      untouched. At 12 the second round took the closure from 0.63 to 0.96. The student is still 24% under its
      labeller at 42 and delivers too few orders whole.
    - **Rulings:**
      - **round B is ordered, as settled:** the 16 world-episodes of round A, driven by `s3`, β 0, labels on
        every cycle up to cycle 16 and every eighth after; the next student fitted on rounds 0 to 2 at 12 and
        rounds A and B at 42, warm from `s3`; **the gate** is its units over the 4 held-out world-episodes
        above `s3`'s 48,734; **the reading** is V at 42 with the same line (0.95 of R on at least seven of
        nine, no candidate death) and the guards, and V at 12 against `s2` for no regression;
      - **the driver appends each rollout's row as its job ends and writes each solve's cycle and seconds**
        (the implementer's amendment), so a stop inside the round loses one rollout and the next size rests on
        prices by cycle;
      - **budget:** stage 5 is the gate report's, which cannot be written for a stack that holds at one size
        only; **6.0 of its 15 moves into stage 3** (room 7.99). Allowance for round B 7.5, sized from round
        A's measured seconds; the reserve (3.61) stays untouched; the cut order is the world-episodes, 16 to
        14 to 12, by the interleaved list;
      - **with the size, from the recorded events and no new play:** for `s3` on V at 42, by tier, its level
        against the labeller's, the share of producer-cycles with asks cut, and where the unfilled part of
        orders is lost on calm-004 and `ws_wide` calm-005; it tells whether another round is the whole remedy
        or a part of the stack needs more than labels.
    - **Settled before round B's launch (2026-12-09):** the superviser priced round B at the reactive driver's
      measured class (`s3` expands as that driver did) and raised its allowance to 7.7 under ruling 36
      (estimate 5.086, guard 7.629, all 16 world-episodes); accepted. **The ledger worker of a
      pre-registration freeze is booked to the reserve as infrastructure** (a freeze touches about 146 test
      files through the packaged registry, about 1.1 vCPU-h, a cost of the packaging and not of the
      experiment); the reserve goes from 3.61 to about 2.5, and the superviser reports when it falls under
      1.5. **From the events of `s3` on V at 42** (`level_cut_by_tier.sql`, `lost_by_reason.sql`): asks are no
      longer cut (0.00 to 0.10 against the labeller's 0.08 to 0.24); the units are lost as bids accepted and
      not made before the order's lifetime ended, at the intermediate suppliers (final-tier consumer orders
      0.49 unfilled, 96% of it that reason; the labeller 0.004); the intermediate tier asks 0.56 of the
      labeller's raw inputs and its level is about 0.6 of the labeller's. Two causes are open, a level taught
      too low and the default accept rule taking orders the supplier holds no inputs for; two queries on the
      record separate them (input stock and inbound at acceptance for each such bid; round A's level labels
      by driver against the labeller's own level), beside round B.

75. **At 42 the units are lost by suppliers that accept orders they hold no inputs for; the student buys lean
    like its labeller and accepts like the default rule; round B launches as frozen, and the accept turn is the
    next part of the stack to be learnt** (2026-12-09).
    - **From the record** (`eval/events/analyses/failed_ttl_inputs.sql`, `s3` on the nine V world-episodes at
      42; the acceptance code read by the director, `domain/producing_agent.py` step 3): of the bids accepted
      and failed at the order's lifetime at the intermediate tier, 22,555 came where the supplier's stock
      covered that bid but not all it had accepted, 151 where only stock with inbound covered it, 871 where
      nothing did, and 3 where the stock covered everything accepted; at the final tier 19,947 / 7,586 /
      1,796. The labeller on the same world-episodes has 196 and 16 such failures. **The default accept rule
      checks capacity and never the inputs:** a composite bid accepted without inputs holds its capacity as a
      reservation until its lifetime ends.
    - **Reading.** The two causes of ruling 74 are one mismatch. The labeller buys to its plan and accepts to
      its plan. R and the base stack buy heavily (they hold about twice the stock), so the default rule rarely
      meets an empty shelf. The student took the labeller's lean buying and kept the default rule's blind
      acceptance. At 12 that did not bite (orders in full 0.95); at 42 a product has about twelve like
      suppliers, the plan's choice of which of them stocks and which receives the orders is not reproduced by
      students that each learn the even share (DIAGNOSTICS 67), and a supplier is sent more than it can make.
    - **Rulings:**
      - **the world's default acceptance is not put to the user for change:** the references play it without
        this loss, and the user's stated direction is that producers learn their acceptance (the accept turn,
        ADR-0062);
      - **round B launches as frozen.** It gives level and routing labels on healthier states; it is not
        expected to remove this loss by itself, and its reading says so;
      - **a diagnostic arm on round B's student, V at 42, play only** (as the reactive bit was for the
        expansion): the accept turn declines a composite bid whose input need exceeds the supplier's stock net
        of the inputs already promised to its held reservations. Pre-stated: `acceptance` when it is at 0.95
        of R or more on at least seven of the nine; it enters no student;
      - **the accept head is the next learnt part** (ruling 46's correction on the default decision, with two
        own-state inputs: the capacity left after higher-priced bids, and the stock net of promised inputs):
        the labeller's accept-turn decisions are written at the labelled cycles of the next round's rollouts
        (no further solve), so that the same round labels the level, the routing and the acceptance;
      - **budget:** after round B about 9 is left in stage 5 and about 2.5 in the reserve; the accept head's
        round and reads are sized by the superviser before anything is built, and a follow-on tranche is the
        director's to open with that size.
    - **Settled on the superviser's answers from the code (2026-12-09):**
      - **a declined bid is retried, an accepted bid that fails is lost:** the declined quantity stays
        unresolved and the order is placed again each cycle of its lifetime (`domain/order.py`); an accepted
        quantity that fails can never be bid again, can sink the whole order, and its reservation holds
        capacity until it expires. Declining what cannot be stocked is strictly better; the diagnostic arm
        stands;
      - **the labeller's own acceptance is input-blind on off-plan bids** (a bid beyond what its routing
        would send is accepted on capacity left only), and under a student's routing many bids may be
        off-plan; labels taken from it as it is could teach the blind acceptance. So: the off-plan share is
        recorded per tier in the arm's plays and in the next round's driver; **the labeller's off-plan
        acceptance is made stock-aware only if the arm reads `acceptance`** (an off-plan composite bid
        accepted only when its input need is covered by stock net of the inputs promised to the plan's own
        production and to held reservations), as a labeller variant read on V at 12 against the labeller's
        recorded rows before it labels (ruling 64); if the arm does not read `acceptance`, none of it is built;
      - **sizes, provisional:** the arm 0.9 (guard 1.4); a round with accept labels 5.5 to 6 (guard 8.5 to 9);
        together about 10.4 guarded against about 11.5 left. Nothing past the arm is built before round B's
        result and firm sizes; the director then opens a follow-on tranche.
      - **round A's level labels by driver** (`label_levels_by_tier.sql`): on `ws_wide` the labels on `s2`'s
        own states are 0.68 (intermediate tier) and 0.56 (final tier) of the labels on the reactive driver's
        states, which sit near the labeller's own level in its 42 plays (9.5 against 10.5 by the positive
        mean); on `ws_loaded` the two drivers agree. The low level `s3` learnt on `ws_wide` came from the
        collapsed states of round A; round B's healthier states should raise it, and that prediction is read
        against round B's result.

76. **EXP-0173 (round B at 42) stopped at its gate, `no_convergence`: the labels rose as predicted and the
    fitted level did not follow; the fit is read offline before any further round; the accept arm plays on
    `s3`** (2026-12-09).
    - **Checked from the files** (`/srv/research/event-data/EXP-0173-rb-dagger42b/run/`: exit 3 at the
      pre-registered stop, no death; 3.433 vCPU-h, stage 3 billed 63.911, room 4.559; the reserve 2.686):
      the new student `s4` 47,832 units on the four gate world-episodes against `s3`'s 48,734 (−1.9%;
      20,495 / 18,361 / 1,324 / 7,652 against 21,460 / 18,309 / 1,563 / 7,402). V at 42 and at 12 were not
      played.
    - **The prediction of ruling 75 held for the labels and not for the student:** round B's `ws_wide`
      intermediate-tier labels have a positive mean of 6.60 (round A on `s2`'s states 4.29; the labeller's own
      level 10.5), and `s4`'s level there is 3.28 against `s3`'s 3.47.
    - **Three facts about the fit, a cause not yet shown:** the 42-producer records were 10% of the producer
      sample (46% of the orderer's); the held-out records that choose the played epoch are 12-producer records
      only (43,200 = the 12-producer count), so epoch 2 of 6 was chosen blind to 42; the training loss kept
      falling after it. Round A's labels from `s2`'s collapsed states also stay in the sample beside round B's.
    - **Rulings:**
      - **no further round until the fit is read, offline, no play** (stage 3, at most 0.3): for each saved
        epoch of `s4`'s fit and for `s3`, on the 42-producer labelled records (round B's, and round A's by
        driver) and on the held 12-producer records: the level head's loss against the cell's constant and the
        mean predicted level against the mean label, by family and tier. **Pre-stated:** `selection` when the
        error on round B's 42-producer records is lower at a later epoch than at the played one by 5% or more;
        `dilution` when it is flat over the epochs and the predicted level stays under 0.8 of the labels;
        else `elsewhere`, back to the director. Under `selection` or `dilution` the next fit holds out
        42-producer labelled records for choosing the epoch and weights the 42-producer records to a stated
        share, and is repeated on the kept records before any new rollout;
      - **the accept arm (EXP-0174) plays on `s3`** (the superviser's (i)): the best student at 42, the one the
        over-acceptance was measured on, with its neutrality check against EXP-0172's rows; 0.665 / 0.998 from
        stage 5;
      - a further round adds records to a fit that peaked at 11.7 GB on a 16 GB machine: the next fit is
        sized for memory first.
    - **The offline check as it can be run (settled 2026-12-09, on the superviser's facts from the code).**
      Corrected: the held-out score is not blind to 42; two of the sixteen round world-episodes are held and
      their records join the 12-producer held set, at 9.1% of its producer part and 22.9% of its orderer part,
      and the epoch is picked on the pooled mean. No per-epoch checkpoint was saved, so a per-epoch curve needs
      an exact re-fit (about 1.9, guard 2.9). **Taken: the check without a re-fit** (about 0.3, cap 0.45,
      stage 3): `s4` at its played epoch against the labels, by family and tier, on round B's 42-producer
      records, round A's by driver and the held 42-producer records, with the loss share by source and the
      sources that pull the level in opposite directions named. **Pre-stated:** **`fit_at_42`** when on round
      B's 42-producer records `s4`'s mean predicted level is under 0.8 of the mean label in the `ws_wide`
      intermediate cell or overall; else **`elsewhere`** (the states `s4` visits, or the decode), back to the
      director. `selection` against `dilution` is read from the next fit, which selects on held 42-producer
      records and so shows the 42-only curve by epoch at no further cost; that fit saves every epoch.

77. **EXP-0174 and the fit check read: acceptance is worth a tenth at 42 and the fit is faithful; the lean
    level comes from the lean states the labels are asked on; the students learn their acceptance next, and
    the round is labelled on states that acceptance has made healthy** (2026-12-09).
    - **Read by the director from the rows** (`/srv/research/event-data/EXP-0174-rb-accept42/run/`: exit 0,
      `valid`, no death, the unchanged arm equal to EXP-0172's row; 0.640 vCPU-h from stage 5):
      - **`s3` with the stock-aware accept rule on V at 42:** pooled **0.935 of R** against 0.853 (1.096 × its
        own units; 0.836 of the labeller); by world-episode 1.093 / 1.013 / 0.938 to 0.951 (panel) / 0.873 /
        0.812 / 0.765 / 0.716; **three of nine at 0.95, so `not_acceptance` by the pre-stated line.** Accepted
        bids that expire: none (about 3,900 on calm-004 alone without the rule); orders in full 0.51 → 0.71.
        The rule declines 36 to 68% of what the default accepts at the intermediate tier;
      - **the fit check** (`reading.json`, `elsewhere`; 0.227 vCPU-h): on round B's 42-producer records `s4`'s
        predicted level is 0.978 of the label in the `ws_wide` intermediate cell and 1.005 overall; on held
        42-producer worlds it over-predicts (1.09 to 1.36). The level head learns its labels.
    - **Cause of the lean level, from three drivers of rising health:** on `ws_wide` at the intermediate tier
      the labeller's mean label is 3.46 on `s2`'s collapsed states, 5.06 on the reactive driver's and 5.50 on
      `s3`'s. The label is the plan's consumption over three cycles **from the state it is asked on**; a
      state that has lost its stock to accepted orders it could not make gets a lean answer, a student fitted
      on lean answers stays lean, and more rounds of the same kind settle there. The fit, its weighting and
      the labels' spacing are each ruled out. What keeps the states lean is the acceptance.
    - **Rulings:**
      - **the students learn the accept turn now** (ruling 46's form: a correction on the default decision,
        equal to it before any fit; two own-state inputs: the capacity left after higher-priced bids, and the
        supplier's stock net of the inputs already promised against the bid's input need). **Its teacher is
        the stock-aware rule of EXP-0174** (decline a composite bid whose input need exceeds stock net of
        promised inputs): the labeller's own acceptance is blind on off-plan bids (ruling 75), the rule is a
        function of the supplier's own state, and its labels need no solve, so every bid of every cycle of a
        rollout is labelled. A rule as a teacher is the standing arrangement; no rule enters a student;
      - **first, play only: the rule at 12.** `s2` with the rule on V at 12 (28 world-episodes) against
        `s2`'s recorded rows: not behind by the 3 SE floor in either cell and no death, else the accept head is
        taught at 42 only and the question comes back to the director;
      - **round C at 42:** the 16 training world-episodes, **driven by `s3` with the rule as the driver's
        acceptance** (a driver of states, as the reactive bit was), β 0; the labeller labels the level, the
        toggles and the routing on every cycle up to 16 and every eighth after; accept labels on every cycle;
        the off-plan share recorded per tier. Accept labels at 12 come from rollouts of `s2` with the rule on
        the 12-producer training worlds (no solve). The next student is fitted warm from `s3` on all rounds,
        the epoch chosen on held 42-producer records, every epoch saved, the fit sized for memory first;
      - **gate and reading as before:** units over the four held-out 42-producer world-episodes above `s3`'s
        48,734; V at 42 with the line (0.95 of R on at least seven of nine, no candidate death) and the
        guards; V at 12 against `s2` for no regression. **Prediction to be read against the result:** round
        C's `ws_wide` intermediate labels average above 5.50;
      - **budget: a follow-on tranche RB-2 of 40 vCPU-h is opened by the director** (the first tranche ends
        with 3.27 in stage 3, about 8.4 in stage 5 and 1.75 in the reserve, which RB-2 takes over). Its
        purpose is a stack that holds at 42 without losing 12, and the gate report after it. Allowance for
        this step (the rule at 12, round C, the fit, the gate and both reads) 10.0, sized from measured
        seconds before the build is frozen.
    - **Settled on the superviser's pre-build answers (2026-12-09):**
      - **RB-2 is 40 in total;** the 13.378 left of the first tranche (stage 3's 3.268, stage 5's 8.360, the
        reserve's 1.750) is part of it, so 26.6 is new. Its lines: this step 10.0; the reserve for freeze
        ledgers and infrastructure 6.0; 24.0 unallocated until this step is read. The superviser reports
        when the reserve line falls under 1.5;
      - **the accept head against the rule's sequential netting:** the rule nets each bid against the inputs
        of bids it accepted earlier in the same turn, which a per-bid head cannot see; the head's second input
        is the stock net of held claims minus the cumulative need of the higher-priced composite bids the
        default accepts. Its disagreement with the rule is measured per tier (about 1% on the dry slice at
        12); over 5% in a tier comes back before round C's freeze. The priority stays the default's; only the
        accept bit is fitted, and only as declines of what the default accepts;
      - **memory:** the accept records are thinned (every producer-cycle where the rule differs from the
        default kept, a quarter of the rest; the 42-producer orderer records at round B's share; the held
        42-producer set whole), expected peak 12.7 GB;
      - **sizes, provisional:** the rule at 12 (EXP-0175) 0.310, guard 0.465; round C with its fit, gate and
        reads about 6.4, guard about 9.6.

78. **EXP-0176 (round C) read: the student with a learned accept turn is level with R at 42 pooled and stays
    ahead at 12; the pre-stated line at 42 is missed by one world-episode; `s5` is the candidate; the two
    `ws_wide` calm worlds and the full-order share at 42 are diagnosed from the record next** (2026-12-09).
    - **Read by the director from the rows** (`/srv/research/event-data/EXP-0176-rb-dagger42c/run/`: exit 0,
      `valid`, no death; 4.846 vCPU-h; RB-2 billed 5.728, this step 5.138 of 10.0):
      - **the gate:** `s5` 50,008 units over the four held-out 42-producer world-episodes against `s3`'s
        48,734 (+2.6%);
      - **V at 42: `not_yet_at_42`,** six of nine world-episodes at 0.95 of R (seven needed): 1.107 / 1.036 /
        0.998 / 0.995 / 0.988 / 0.957, then the panel's third episode at **0.945**, `ws_wide` calm-005 at
        0.911 and calm-001 at 0.843. **Pooled 0.992 of R** (`s3` 0.853, `s2` 0.461) and 0.887 of the labeller;
        paired against R −20 units (SE 647). **Orders delivered in full are still under R's on eight of the
        nine** (0.67 to 0.89 against 0.75 to 0.93; the mean of the nine ratios is 0.91, under gate v3's 0.95
        margin), though not worse by the paired floor;
      - **V at 12: `no_regression`** against `s2` (calm −12 ± 16, shocked −234 ± 166), **and still ahead of
        R:** calm +549 (SE 120, 16 of 16, ratio 1.073), shocked +1,237 (SE 343, 4 of 4, 1.090). Working
        capacity at the end is 6 to 7% under `s2`'s and 1.70 to 1.73 × R's;
      - **the accept head** agrees with its teacher rule on 0.999 of held decisions at both sizes and declines
        32.8% of default-accepted composite bids at 42 and 7.5% at 12 in play.
    - **The prediction of ruling 77 failed:** round C's `ws_wide` intermediate labels average 5.43, not above
      5.50. Healthier states did not raise what the labeller asks there. Ruling 77's reading of the lean level
      ("the states the labels are asked on") holds for the collapsed states of round A and does not explain
      what is left. **Measured beside it: 80 to 86% of the bids routed in a tier are off the labeller's plan.**
      The plan decides which of twelve like producers makes a product and sends the orders there; a producer's
      level label follows the plan's assignment, while the orders it receives follow the students' routing.
      On the wide worlds the two need not meet (DIAGNOSTICS 67).
    - **Rulings:**
      - **`s5` (level, toggles and routing refitted on all rounds, the learned accept head, `acc:exp`) is the
        rebuild's candidate stack,** in place of `s2`: ahead of R at 12 by 7 to 9% and level with it at 42.
        The line at 42 stands as pre-stated and reads `not_yet_at_42`;
      - **the next step is a read of the record, no play** (the superviser's proposal): on `ws_wide` calm-001
        and calm-005 and on the panel world, where `s5` leaves units and full orders against R's and the
        labeller's plays of the same world-episodes, by reason and tier (`lost_by_reason.sql`,
        `level_cut_by_tier.sql`, `failed_ttl_inputs.sql`), with one addition: **for each declined or partly
        delivered order, whether a like supplier of the same product held unused stock or capacity in that
        cycle;**
      - **pre-stated branch:** if most of the lost quantity sits with suppliers that declined while like
        suppliers could have made it, the cause is where the orders are sent, and the check that follows is
        play only: `s5` on V at 42 with its orderer replaced by the base stack's orderer and by the reference
        router `makeable_split` (two arms, allowance 1.5 of this step's remaining 4.86), read on the same line
        and on the full-order share. Otherwise it comes back to the director with the tables;
      - **the gate revision and the roster question for the user wait** until the full-order share at 42 is
        within the gate's margin: a development report would fail that clause today.
    - **The branch corrected (2026-12-09, the superviser's objection, accepted).** "Most of the lost quantity
      with a like supplier holding slack" fires for any stack: with about twelve like suppliers of a product
      one almost always has slack (91% of `s5`'s unfilled units in an exploratory run made before the threshold
      was committed, and recorded as such). It measures the background. So the read reports the same shares
      for the labeller and the base stack, in units beside each stack's gap to R, and **the orderer swap is
      built now as the discriminating test:** `s5` on V at 42 with its orderer replaced by the base stack's and
      by `makeable_split` (allowance 1.5). Pre-stated, each arm on its own: **`routing`** when it is at 0.95
      of R or more on at least seven of the nine and both `ws_wide` calm world-episodes rise against `s5`'s
      own rows; **`partly`** when both rise and the line is not met; **`not_routing`** otherwise. Reported:
      the full-order ratio to R per world-episode, declines per tier and the stock held per supplier (both
      routers were built for stacks that buy heavily; `s5` buys lean).

79. **The record read and EXP-0177 read: replacing the orderer does not help; at 42 the final tier holds thin
    stock by its own choice and declines the consumer orders it cannot make; one read of the labels decides
    whether the level is taught to the wrong producers** (2026-12-09).
    - **Read by the director** (the record read's `reading.json`; EXP-0177's rows: exit 0, no death, the
      unchanged arm equal to `s5`'s row; RB-2 billed 7.539, this step 3.991 left):
      - **the orderer swap: both arms `not_routing`.** With the base stack's orderer `s5` is at 0.95 of R on
        five of nine world-episodes, pooled 0.960 (`s5` itself six, 0.992); with `makeable_split` three,
        pooled 0.936. On `ws_wide` calm-001 both arms fall (8,715 and 8,688 against 10,549); the full-order
        ratio to R falls from 0.908 to 0.879 and 0.844. The final tier's stock stays where `s5` keeps it;
      - **the record:** `s5`'s unfilled consumer units (15,099) are almost all final producers declining
        orders they hold no inputs for (15,036). Its final-tier level is 7.05 a producer against the
        labeller's 21.76, with asks cut on 0.025 of producer-cycles: lean by its own asking, not by a limit.
        No accepted bid expires. "A like supplier could have made it" holds for 0.909 of the unfilled units
        and for nearly every lost order of any stack: with about twelve like suppliers it is the background.
    - **Hypothesis, not yet shown (the superviser's, sharpening ruling 78).** The plan gives a product's
      production to a few of its like producers and a level near zero to the rest (round C's `ws_wide`
      final-tier label mean is 3.76). A fit that seeks the mean teaches every producer the even share. The
      orders a producer receives are whole sub-orders; an even share of stock may be too thin to make one, so
      it declines, and another lean producer declines it the next cycle. The hand-written stack does not
      meet this: it buys ahead of the orders it has itself received and its router follows what a producer
      can make, so stock and orders gather on the same producers. In the student the level does not follow the
      orders received.
    - **Ruling: one read of round C's labelled states, no play** (this step, at most 0.3):
      - per product, the sum of the final tier's level labels against the input need of the orders routed
        to that tier;
      - within a product, per producer and cycle, the level label against the orders that producer received
        under the student's routing (correlation, and the label mass sitting on producers that received
        none);
      - for the declined consumer sub-orders of `s5`'s V plays: the sub-order's input need against the stock
        a producer of that product held on average (how often an even share cannot make one sub-order).
      **Pre-stated:** **`assignment`** when the per-product sums agree within 15% and the within-product
      correlation of label with orders received is under 0.3; else back to the director with the tables.
    - **What `assignment` would lead to, stated now and not ordered:** a labeller variant whose per-producer
      level is the plan's total for the product split by the orders each producer has received, read by play
      against `invest:utilg` before it labels anything (ruling 64), together with routing labels from a router
      that follows what a producer can make. It changes the labeller, so its size and its teacher-side read
      come to the director first.

80. **The labels read: a final producer's level label has no relation to the orders it receives; whether the
    tier's total is also short is settled by counting each order once; the form of the remedy is chosen by
    play on the candidate before any labeller is changed** (2026-12-09).
    - **Read by the director** (`reading.json` of ruling 79's read; the threshold committed before the first
      run; on the VM, no vCPU-h): by the letter `to_director`.
      - **within a product the half of `assignment` holds:** the correlation of a final producer's level label
        with the orders it received is **0.057** over 4,358 product-cycle groups (the line 0.30), and 13.8% of
        the label mass sits on producers that received none;
      - **per product the half fails as measured:** the final tier's labels sum to 0.634 of the input need
        routed to it (the line is within 15%). The measure counts a declined sub-order again each cycle it is
        routed; 39.4% of round C's routed consumer quantity is such a re-route (`reroute_share.sql`, added
        after the first run), and counted once the ratio would be about 1.05. That is a post-hoc estimate;
      - **an even share is often too thin:** 42.7% of `s5`'s declined final-tier sub-orders on V at 42 could
        not be made from the mean stock of the product's declarers (0.75 on `ws_wide` calm-001, 0.17 to 0.19
        on the panel; 8.2% at the intermediate tier).
    - **Rulings:**
      - **the total is settled first, as a pre-stated repair** (the superviser's (b), free): measure (1) with
        each order counted once, at its first routing. Within 15% → the total is right and the fault is the
        split; under 0.85 → the total is short as well;
      - **the remedy's form is chosen by play on `s5`, V at 42, no solve and no fit** (this step, at most
        2.0), since a labeller variant costs solves to try and two simple forms are open:
        - **`scale:1.5` and `scale:2`:** the final tier's predicted level multiplied by the factor (a
          decentralised stack may need more stock than a plan that chooses who holds it; stock is free,
          ADR-0071, and is reported against R's);
        - **`follow:1` and `follow:1.5`:** the final tier's level replaced by the factor times the input need
          of the orders the producer itself received in the last three cycles (the level follows the orders
          received, as the hand-written stack's buying does).
        They are diagnostic arms; none enters a student. **Pre-stated, each arm on its own: `lifts`** when it
        is at 0.95 of R or more on at least seven of the nine world-episodes **and** the mean full-order ratio
        to R is 0.95 or more; reported: stock held against R's and against `s5`'s, declines per tier, the two
        `ws_wide` calm world-episodes;
      - **the labeller variant is designed from the arm that lifts** (a larger level, or a level split by the
        orders received) and is sized and read by play before it labels (ruling 64). If no arm lifts, it
        comes back to the director with the tables.
    - **Settled before EXP-0178's build (2026-12-09):**
      - **the total, counted once, reads `split_only`** (the line committed before the run): the final tier's
        level labels sum to 1.144 of the input need of the orders routed to it, each order counted at its
        first routing (`ws_loaded` 1.120, `ws_wide` 1.158; the line is 1.15). The tier's total is right; the
        fault is how it is split across producers;
      - **a producer's own view holds no record of the orders it received in past cycles** (its bid list is
        this cycle's and comes after the producing turn). The `follow` arm reads the nearest own-view field,
        `ProductRow.recent_routed_qty`, an average (factor 0.3) of the units routed to the producer per
        product it declares, taken through the recipes to a per-cycle input need, times three; it weighs about
        five to six cycles and counts re-routed orders again, both named in the method. A three-cycle record
        in the view would change what a producer observes and is not added for a diagnostic;
      - **two arms inside the 2.0, one of each form:** `follow:1` and `scale:1.5` (four arms size to a guard
        of 3.9). Read as a pair: `follow:1` alone lifts → the level has to follow the orders received; both
        lift → more stock is enough; only `scale:1.5` lifts → the average is the wrong carrier; neither →
        back to the director with stock held and declines per tier.

81. **EXP-0178 read: with the final tier's level following the orders a producer receives, the candidate is
    ahead of R at 42 on every world-episode; the final tier's level is taught from that own-state rule, on the
    records already held** (2026-12-09).
    - **Read by the director from the rows** (`/srv/research/event-data/EXP-0178*/run/`: exit 0, `valid`, no
      death, the unchanged arm equal to EXP-0176's row; 0.810 vCPU-h; RB-2 billed 8.349, this step 3.181 left):
      - **`follow:1`** (the final tier's level = three cycles of the input need of the units routed to the
        producer, by its own-view average): **nine of nine world-episodes at 0.95 of R (the least 0.969),
        pooled 1.046 of R and 0.936 of the labeller; the mean full-order ratio to R 1.040 (the least 0.961);
        held stock 0.27 of R's.** The two `ws_wide` calm world-episodes go from 0.843 and 0.911 to 0.969 and
        1.013; the head's declines at the final tier fall from 34.3% to 21.3%;
      - **`scale:1.5`:** eight of nine (calm-001 0.925), pooled 1.047, full-order ratio 1.031 (the least
        0.883), final-tier stock 47.3 a producer against `follow:1`'s 34.3 and `s5`'s 23.7;
      - both `lifts`; the pair reads `more_stock_enough`. `follow:1` is the better form: every world-episode,
        with a quarter less final-tier stock.
    - **What this says.** At 42 the one thing left between the candidate and R was the final tier's stock, and
      the fault was where it sat (ruling 80: the total right, the split unrelated to the orders received). A
      level that follows a producer's own orders repairs it with about a quarter of R's stock.
    - **Rulings:**
      - **the final tier's level is taught from the rule of `follow:1`, not from the plan's assignment.** The
        plan's per-producer level at the final tier is an arbitrary choice between like producers (rulings 73,
        80); the rule is a function of what the producer sees. The labeller keeps the intermediate tier's
        level, the toggles and the routing; the accept turn keeps its rule. A rule as a teacher is the standing
        arrangement, and no rule enters a student. The superviser's variant (the plan's total split by the
        received-orders signal, with a buffer factor) is the fallback, and costs solves to read;
      - **the level head gets one more own-state input on its input rows, at zero weight:** the routed need a
        cycle (the producer's own-view average of routed units taken through its recipes), computed in the
        forward pass from recorded columns, as the margin and the fill were for the toggles;
      - **first, play only: the rule at 12.** `s5` with `follow:1` on V at 12 (28 world-episodes) against
        `s5`'s recorded rows: `follow_at_12` when it is not behind by the 3 SE floor in either cell and no
        play dies; else the fallback is sized and comes to the director;
      - **then one fit, no rollout and no solve:** on the records of every round, the final tier's level
        labels replaced by the rule's value on each record's own state, the rest unchanged; warm from `s5`;
        the epoch chosen on held 42-producer records, every epoch saved;
      - **gate and reading:** units over the four held-out 42-producer world-episodes above `s5`'s 50,008;
        **V at 42: `holds_at_42`** when no candidate play dies, the student is at 0.95 of R or more on at
        least seven of the nine **and** its mean full-order ratio to R is 0.95 or more; V at 12 against `s5`
        for no regression, with its lead over R reported;
      - **budget:** inside this step's 3.181 (the arm at 12 about 0.3; the fit, the gate and the reads sized
        from EXP-0176's measured seconds).

82. **EXP-0179 read: `s6` holds at 42 and stays ahead of R at 12; it is the rebuild's candidate; the roster
    question goes to the user before any gate work** (2026-12-09).
    - **Read by the director from the rows** (`/srv/research/event-data/EXP-0179-rb-dagger42d/run/`: exit 0,
      `valid`, no death in 37 plays; 2.023 vCPU-h; RB-2 billed 10.372, unallocated 23.24):
      - **`follow_at_12` passed** (`s5` with the rule against `s5`: calm −19 ± 11, shocked +44 ± 60);
      - **the gate:** `s6` 55,816 units over the four held-out 42-producer world-episodes against `s5`'s
        50,008 (+11.6%);
      - **V at 42: `holds_at_42`.** Nine of nine world-episodes at 0.95 of R (1.035 / 1.028 / 1.054 / 1.033 /
        1.034 / 0.980 / 1.023 / 1.152 / 1.098), **pooled 1.053 of R and 0.942 of the labeller**; the mean
        full-order ratio to R 1.044 (the least 0.979); working capacity at the end 1.88 × R's (the least
        1.47 ×); held stock 0.26 of R's;
      - **V at 12: no regression against `s5`, and ahead of R:** calm +530 units (SE 113, 16 of 16, ratio
        1.071), shocked +1,270 (SE 335, 4 of 4, 1.092); 0.985 and 0.977 of the labeller; orders in full 0.955
        / 0.930 against R's 0.891 / 0.826; the worst-served consumer's fill 0.942 / 0.898 against 0.853 /
        0.763; working capacity 1.70 to 1.77 × R's; held stock half of R's.
    - **What `s6` is.** The producer's level head (the intermediate tier taught by the stage-B planner with
      level buying, the final tier by the own-state rule of ruling 81), its investment toggles and the
      orderer (taught by the planner), and the accept turn (taught by the stock-aware rule), fitted on the
      rounds at 12 and at 42; every decision in play is a learned head's. On validation worlds it delivers
      more units than the best hand-written member in hindsight at both sizes, with every guard better and
      less stock.
    - **Against gate v3's clauses, as far as these rows go** (R here is the best of four reference members;
      the gate's roster is larger): the calm margin 1.05 is met at 12 (1.071) and not at 42 (the four calm
      world-episodes average 1.018, one at 0.980, which also fails `no_losing_world`); the shocked margin 1.10
      is 1.092 at 12 and about 1.07 to 1.12 at 42. The stage-B planner itself is 1.061 of R on V calm at 42.
    - **Rulings:**
      - **`s6` (with `acc:exp`) is the rebuild's candidate stack,** in place of `s5`;
      - **the roster question is put to the user now** (ruling 70): the stage-B planner is the strongest
        known policy and by the standing rule enters the next roster, which sets the hindsight baseline at a
        centralised planner that the candidate imitates (0.94 to 0.985 of it) and asks the candidate to beat
        it by 5 to 10%. What the gate measures is his;
      - **no gate report and no screen before his answer.** Gate v3's world set is frozen under
        `spend_cutoff`; the candidate is built under the world rules of new world sets, so a development
        report needs the gate revision and a new screen either way. The superviser sizes that screen under
        both answers (the planner in the roster costs solves on every 42-producer world-episode) from
        measured seconds.

83. **The user's decision on the roster: hand-written stacks only; the planner is reported beside the gate, not
    in its hindsight baseline** (2026-12-09, by the ask tool: "Только рукописные").
    - **Put to him with EXP-0179's numbers:** the gate asks a candidate for 5% (calm) and 10% (shocked) more
      units than the hindsight baseline and for no losing world; the standing rule sends the strongest known
      policy into the next roster; the stage-B planner is centralised (one optimisation over every producer's
      state a cycle), 9 to 12% over R at 12 and 6 to 27% at 42, and the candidate is at 0.94 to 0.985 of it.
      Offered: hand-written stacks only; the planner in the roster; the planner in the roster with a parity
      threshold.
    - **Decided:** the roster holds decentralised hand-written stacks, the uncapped reference members
      included. The planner does not set the hindsight baseline; every gate report lists it apart as a
      reference level, as the clairvoyant bound is listed. The standing rule "the roster holds the strongest
      policy" reads "the strongest decentralised hand-written stack".
    - **What follows, the director's:**
      - the gate revision is written on this (one revision: the world rules of new world sets with the fund
        signal of ADR-0076, `headroom` and the uncapped reference members, the working-capacity guard with
        its projection reported, the accept slots and producer turns in a candidate's report, the planner as
        a reported reference); the glossary and CLAUDE.md lines on the roster follow in the commit that
        carries it;
      - the new screen is sized by the superviser for the hand-written roster only; the planner's rows are
        played on the report's worlds as a reference, sized apart;
      - `s6` stands where ruling 82 puts it against the gate's unit clauses: the calm margin at 42 and
        `no_losing_world` are not met on V. Whether the next step is the development report as it stands or
        more learning at 42 first is decided with the screen's size.
    - **The screen's size, and what is done with it (2026-12-09;
      `notes/gate-screen-size-82.md`).** Under the world rules of new world sets a development screen of the
      hand-written roster (v3's 36 members and 11 uncapped references, 67 plays a world-episode) is estimated
      at 47.2 vCPU-h with a stop of 70.8; sealed at 12 a stop of 13.2; sealed at 42 a stop of 124.7. None of
      EXP-0154's rows can be reused (old rules); the worlds and seeds carry over as candidates under a new
      hash; EXP-0153's keep decisions were taken under `spend_cutoff`. Five development gate worlds sat in the
      rebuild's V and decided its students (`dev-ws_loaded-12-shocked-00` to `-03`, and the 42-producer panel
      world), to be named in any development report. **No screen is launched on these sizes.** The gate
      revision is written by the director as its own OpenSpec change with its own tranche; the superviser
      re-sizes the hand-written roster with v3's two waves by size and the pre-screen's staged reading, and
      names each trim that is a rule change with its saving and its loss.

84. **The start of the episode: `s6`'s gap to the labeller is the first 15 cycles; a play-only check chooses the
    form of the remedy before any fit** (2026-12-19; add-gate-v4 ruling 8 has the read and its tables).
    - **The read, in short.** On the gate's preview cells orders placed in cycles 1 to 15 hold 0.66 (12 shocked)
      and 0.84 to 0.87 (42) of `s6`'s gap to the labeller; from cycle 16 on `s6` fills 0.97 to 0.99 of demand. On
      V the same cycles hold 0.79 to 0.98 of `s6`'s lost units. Two things differ from the labeller in the start:
      the final tier places no input order in cycle 1 (its teacher, the rule `follow:1` of ruling 81, reads an
      average of routed units that is zero at the first producing turn), and at 42 the intermediate tier's input
      bids are outbid at the raw tier through the first 6 to 15 cycles. EXP-0183's routing arms lose the steady
      state, so the orderer is not swapped; whether routing limits the start alone is asked here.
    - **Ruling: one play-only check on V, no fit and no solve** (`s6` with `acc:exp`; V at 42, nine
      world-episodes, and V at 12, 28; events recorded on every play), three arms, each `s6` with one override:
      - **`start:seed`:** at the final tier the rule's average starts at the producer's even share in place of
        zero. For input g: level = 3 x (need_g + 0.7^(t - 1) x share_g), where need_g is ruling 81's routed need
        and share_g is the derived demand of the producer's declared products, each divided by its number of
        declarers, taken through the producer's recipes (both from its market view at the producing turn), and t
        is the cycle from 1. The seed is the weight the average has not yet filled; it is under 0.06 by cycle 9.
        Before the freeze the implementer states how t is carried by the producer's own inputs (the 14-cycle
        derived-demand history has zeros before the start); if it is not, the question comes back;
      - **`start:route`:** `mww_keyed` for the producers' ordering agents in cycles 1 to 15 only, `s6`'s orderer
        after and for the consumers' orders throughout. Diagnostic: a hand-written router never enters a
        candidate;
      - **`start:seed+route`:** both.
    - **Pre-stated reading**, on units against `s6`'s recorded rows on the same world-episodes, with the
      labeller's rows on V beside:
      - an arm **lifts at 42** when it closes at least half of `s6`'s pooled gap to the labeller and is ahead of
        `s6` on at least seven of the nine world-episodes; it **lifts at 12** when it is ahead of `s6` beyond the
        3 SE floor of the paired differences in both cells; in every case no play dies and the fill of orders
        placed after cycle 30 is not below `s6`'s by more than 0.005;
      - **`start_seed`:** `start:seed` lifts at both sizes. The final tier's teacher takes the seed; one fit as
        ruling 81's (the records already held, the final tier's level labels replaced by the seeded rule's value
        on each record's own state, warm from `s6`, the epoch chosen on held records, no rollout and no solve),
        then V by ruling 81's lines and add-gate-v4 task 3.8;
      - **`start_route`:** `start:seed` does not lift at 42 and an arm with the routing does. The start's limit
        at 42 is the raw tier's auction; it comes back to the director with the per-tier tables (the routing
        labels of the start, or the level of the intermediate tier there);
      - **`start_neither`:** no arm lifts at 42; back to the director with the tables.
      Reported for every arm: fill by block of placement cycles (1 to 5, 6 to 15, 16 to 30, 31 on), per tier the
      input orders, stock, budget share and outbid input bids in cycles 1 to 15, stock held against `s6`'s, the
      full-order ratio and the working capacity at the end.
    - **Budget:** RB-2 (billed 10.372 of 40): this check at an estimate of at most 2.0, stop 1.5 times it; a
      larger price comes back to the director.
    - **Settled before the build (2026-12-19; the superviser's three answers).**
      - **The cycle count is not a field of the producer's view, and none is added.** `cycle_progress` (in the
        flat observation, unread by `s6`'s heads) is the cycle over the horizon: a head that reads it can learn
        the labeller's end of the horizon, and it changes meaning with the horizon. A new market-view field
        would change what the agent observes (the user's). **The seed's weight is taken from the view as it
        is:** for a declared product x with placed demand, n_x = sum(`placed_history`) / `placed_mean` is the
        number of cycles played, exact to 14 (ADR-0073: the mean is over the cycles played), and the weight is
        0.7^(n_x - 1), zero from n_x = 14 on (0.7^13 < 0.01); a product with no placed demand has no share and
        no seed. The pre-registration states the expression, and a test checks n_x against the true cycle on
        recorded states. At a fit the seeded need is an input of the level head computed in the forward pass
        from recorded own-view columns, as ruling 81's routed need is.
      - **A fourth arm with no count at all, `start:floor`:** level = 3 x max(need_g, share_g). A final producer
        never plans for less than its even share; one that receives no orders buys up to it once and holds it
        (stock is free, ADR-0071). It is read as `start:seed` is. If both lift at both sizes, the one with more
        pooled units on V at 42 is taken; within 0.5% of each other, `start:floor` (the simpler own-state rule).
        The label `start_seed` then names the family and the record names the form. `start:seed+route` keeps
        the decaying seed.
      - **The labeller's rows on V** are EXP-0166's `invest:utilg` rows (30 at 12, 9 at 42); all 37 of
        EXP-0179's `s6` world-episodes pair with equal digests. Pooled `s6` over the labeller: 0.942 at 42,
        0.984 / 0.976 at 12 calm / shocked (ruling 82's 0.985 / 0.977 averaged per world).
      - **Allowance:** four arms and two neutrality replays, estimate at most 2.5, stop 1.5 times it (the
        superviser's price for three arms was 1.69 / 2.53 on a ccx23).
      - **The seed is read against the rule without it (the reviewer's finding, before the freeze).** The seed
        arms replace `s6`'s learned final-tier level by the exact rule for the whole episode, so their gain over
        `s6` mixes the seed with the difference between the rule and `s6`'s imitation of it; only the seed is
        carried into a fit. A fifth arm, **`start:rule`** (level = 3 x need_g, ruling 81's rule as EXP-0178
        played it, no seed), is added, and **the lift lines of `start:seed` and `start:floor` are applied to
        the arm against `start:rule`** on the same world-episodes: at 42 the pooled difference is at least half
        of `s6`'s pooled gap to the labeller and the arm is ahead of `start:rule` on at least seven of the nine;
        at 12 the paired difference is beyond its 3 SE floor in both cells; the death and late-fill clauses as
        written, against `s6`. `start:rule` against `s6` is reported as the level head's fidelity in play, and
        each arm's gain is reported by placement block (cycles 1 to 15, 16 on). The routing arms are read
        against `s6` as written; `start:seed+route` is also reported against `start:route`.
        Allowance: estimate at most 2.7, stop 1.5 times it.

85. **EXP-0184 read: `start_neither`; the zero first purchase is not the start's limit; in the start the orders do
    not fit what the receiving supplier can make; one more play-only check, on the routing rule and on where the
    intermediate tier's stock sits** (2026-12-19).
    - **Read by the director from the rows and the events** (`experiments/EXP-0184-rb-start-check/`: exit 0,
      `valid`, 187 plays, no death, both `own` replays equal; 2.613 vCPU-h, RB-2 billed 12.985 of 40): at 42 the
      seed closes 0.058 (`start:seed`) and 0.110 (`start:floor`) of the 12,199-unit gap over `start:rule`, the
      start router 0.280 over `s6`; nothing lifts; `start:rule` equals `s6` (the level head plays its rule). At
      12 the seeds are level and the router harms the start. **Ruling 84's first hypothesis is refuted:** the
      first purchase is worth a tenth of the gap at most.
    - **What the events show in the start** (per supplier and product: units makeable from the stock held at
      the start of the cycle, units routed to it, the smaller of the two summed = "met"; scratch
      `/srv/research/scratch/pv183/match_v.py`, V; `match.py`, the gate's preview worlds, the same picture):
      - **at 42 the intermediate tier's stock and the final tier's input orders do not meet.** `ws_wide`, cycles
        2 to 5 / 6 to 15: of what could meet product by product, 0.40 / 0.54 meets (the labeller 0.97 / 0.95);
        `ws_loaded` 0.68 / 0.75 (0.96 / 0.97). Each product is held by 6 to 11 of the 14 suppliers and ordered
        from 4 to 5 (the labeller holds it at 3 and orders from 4 to 5). In cycles 6 to 15 the tier holds more
        than the labeller's (2.03 of a cycle's demand against 1.53) and delivers half (0.61 against 1.26);
      - **whole orders by what a supplier can make (`start:route`) raise the meeting share to 0.74 to 0.78 and
        the tier's deliveries to 0.43 / 0.99, and then fail on size:** 0.24 to 0.36 of the routed units are
        declined as orders larger than the supplier's stock;
      - **at 12 stock and orders meet (0.96 to 0.99; four suppliers a tier, each holds each product), and the
        final tier still accepts less from the same stock:** in cycles 2 to 5 it holds what the labeller's holds
        (0.41 against 0.40 of a cycle's demand, met 0.40 against 0.40) and accepts 0.29 against 0.40; in cycles 6
        to 15, 0.96 of 1.08 met against the labeller's 1.19 of 1.19. The labeller's orders are sized by the
        plan; `s6`'s sub-orders are sized by fixed scores;
      - the level's teacher differs by tier: the final tier's follows the orders received (ruling 81), the
        intermediate tier's is the plan's assignment, arbitrary among like producers (rulings 73, 80), and the
        student holds a little of everything.
      These are measures beside the labeller and one arm; the cause is not yet shown.
    - **Hypothesis.** While stock is thin, a sub-order must reach a supplier that can make it and be of a size
      that supplier can make. `s6`'s orderer splits by scores that do not move with the suppliers' stock; from
      about cycle 16 every tier holds two to three cycles of demand at nearly every supplier and the misfit
      costs nothing, which is why the steady state is full and whole-episode swaps (EXP-0177, EXP-0183) read
      `not_routing`.
    - **Ruling: one play-only check on V** (as ruling 84: 9 world-episodes at 42, 28 at 12, `s6` with
      `acc:exp`, events on every play, no fit, no solve), four arms, each `s6` with one override:
      - **`start:msplit`:** every ordering agent routes by `makeable_split` (each order split in proportion to
        what each eligible supplier can make now) in cycles 1 to 15, `s6`'s orderer after. Diagnostic: the bound
        on what fitting the orders in the start is worth;
      - **`msplit:inputs`:** the producers' ordering agents route by `makeable_split` for the whole episode,
        `s6`'s orderer for the consumers' orders;
      - **`msplit`:** every ordering agent for the whole episode;
      - **`mid:follow`:** the intermediate tier's level by the rule of `start:seed` (3 x (need_g + 0.7^(n - 1) x
        share_g), from that producer's own view), the final tier and the orderer unchanged: stock follows the
        orders instead of the orders following stock.
      A hand-written router never enters a candidate; an arm that lifts names the rule a head is then taught
      from, as ruling 81 did for the level.
    - **Pre-stated reading**, on units against `s6`'s recorded rows, the labeller's beside. An arm **lifts at
      42** by ruling 84's line (at least half of the pooled gap, ahead of `s6` on at least seven of the nine);
      it **holds at 12** when it is not behind `s6` beyond the 3 SE floor in either cell in units, in the
      full-order share and in the worst-served consumer's fill; no play dies; the fill of orders placed after
      cycle 30 is not below `s6`'s by more than 0.005.
      - **`route_fits`:** `msplit:inputs` or `msplit` lifts at 42 and holds at 12, and `mid:follow` does not
        lift. The orderer's teacher becomes the rule (for the orders of the arm that lifts; both lift: the one
        with more pooled units at 42); sized as a fit on the records held and brought to the director;
      - **`stock_follows`:** `mid:follow` lifts at 42 and holds at 12, and no whole-episode `msplit` arm does.
        The intermediate tier's level is taught from the rule, as ruling 81's fit;
      - **`both_lift`:** both kinds; back to the director with the tables;
      - **`start_only`:** only `start:msplit` lifts: fitting the orders is worth it in the start and costs in
        the steady state; back to the director (a rule that moves with the stock held);
      - **`fit_neither`:** nothing lifts at 42; back to the director.
      Reported for every arm: ruling 84's tables, and per tier and block the met share, the holders and
      receivers a product and the units declined as larger than the stock (the director's query, committed as
      `eval/events/analyses/stock_order_match.sql`).
    - **Budget:** RB-2, estimate at most 2.5, stop 1.5 times it.
    - **Settled before the build (2026-12-19; the superviser's answers).**
      - **`makeable_split` oversizes every sub-order when the suppliers together can make less than the order**
        (it always routes the whole quantity in proportion; all zero: an even split). That is the state of the
        start, so the router as it is does not test "a size the supplier can make". **The arms use a capped
        form, `fit_split`:** for an order of q units with eligible suppliers able to make m_i now: when the sum
        of m_i is at least q, exactly `makeable_split`; when it is less, every supplier with m_i > 0 gets m_i
        and the remainder goes whole to one supplier with m_i = 0, or, when none has, is added to the supplier
        with the smallest m_i; all zero: `makeable_split`'s even split. It lives beside the routers as a
        diagnostic (never in `ORDERING_BASELINES` or a roster), with its tests.
      - **Arms: `start:fit`** (every ordering agent, cycles 1 to 15), **`fit:inputs`** (the producers' ordering
        agents, the whole episode), **`fit`** (every ordering agent, the whole episode), **`msplit`** (the
        uncapped `makeable_split`, every ordering agent, the whole episode; says what the cap is worth) and
        **`mid:follow`**. In the reading `fit:inputs` and `fit` stand where `msplit:inputs` and `msplit` stood,
        `start:fit` where `start:msplit` stood; `msplit` is reported and decides nothing.
      - `mid:follow`'s need and share are in the intermediate producer's own view by the final tier's
        functions.
      - **Allowance:** five arms, estimate at most 3.0, stop 1.5 times it (four arms priced 2.35 / 3.53 on a
        ccx23).

86. **EXP-0185 read: `fit_neither`; the second start hypothesis is refuted as well; no third play-only start arm
    is ordered; what the gate's worlds measure goes to the user first** (2026-12-19).
    - **Read by the director from the rows** (`experiments/EXP-0185-rb-fit-check/`: exit 0, `valid`, 187 plays,
      no death, both `own` replays equal; 2.195 vCPU-h, RB-2 billed 15.180 of 40): at 42, pooled over the nine,
      against `s6`'s 197,681: `start:fit` −4,224, `fit:inputs` −5,208, `fit` −5,732, `msplit` −5,897,
      `mid:follow` −1,009 (gap closed −0.35 to −0.48, and −0.08). Nothing qualifies. Orders that fit the
      supplier's stock raise the met share at the intermediate tier (0.53 to 0.74 in `ws_wide`, cycles 6 to 15)
      and halve the stock the tier holds (2.02 to 0.92 of a cycle's demand); its deliveries fall (0.63 to
      0.41). **Ruling 85's hypothesis is refuted:** making the orders fit, or the stock follow, does not speed
      the start; the levels and the routing move together, and one changed alone loses.
    - **Two refuted hypotheses in a row came from the same method:** a difference seen beside the labeller in
      the events, turned into a one-override arm. The labeller is one plan over every producer; its start is
      close to what the chain allows (it fills 0.73 of the orders placed in cycles 1 to 5 on V at 42, where
      three production steps and a two-cycle order lifetime allow about 0.8). `s6` fills 0.25 there and the
      best recorded hand-written member 0.11. What separates them in the start is agreement between tiers in
      the first cycles, which no single head's rule supplies. **No third play-only start arm is ordered.**
    - **What the reads establish about the measure** (the gate's preview worlds, EXP-0181 / EXP-0182 events,
      `fill_by_placement.sql`; add-gate-v4 ruling 9 has the table): for the labeller, for `s6` and for the
      member that sets the hindsight baseline, 0.84 to 1.00 of the lost consumer units are orders placed in
      cycles 1 to 30; from cycle 31 on the three fill 1.00, 0.99 to 1.00 and 0.98 to 1.00. On these worlds a
      margin of 5 to 10% over the hindsight baseline can be earned only in the start from empty stock.
    - **Ruling.** The candidate stays `s6`. No fit, no round and no further start arm before the user's answer
      on what the gate measures (add-gate-v4 ruling 9): the start as part of the task, or the state after it.
      The superviser's observation stands for the record: the labeller holds less stock than `s6` and places it
      where the orders go.


87. **`s6` is rejected on set v4 by a thin stock that follows demand; a play-only buffer check tests that
    cause before any fit** (2026-12-20; add-gate-v4 ruling 23 has the report's table and the event trace).
    - **What the report and its events say** (EXP-0190): `s6` clears three of the four hard cells (1.125 /
      1.155 / 1.178; 42 shocked 1.098 against 1.10) and loses the shocked guard cells (0.959 and 0.953 against
      0.98) and three hard worlds. The lost orders are declined by the accept turn for want of inputs (83 to
      96%), with or without shocks, on products whose demand rose (fill 0.92 where it more than doubled, 0.98
      where it was level). `s6`'s final tier holds stock for 1.6 cycles of routed units, the baseline's member
      for 5.0; the final tier's catch-up orders are declined by the intermediate tier (6.4% against 0.5%). On
      the losing hard worlds `s6` is flat from cycle 31 (0.84 to 0.91) while the members build stock and reach
      0.98 to 1.00.
    - **The check (EXP-0192, play only, 12 producers, every play recorded).** `s6` with only the level target
      of the named tiers floored; every other head, the orderer, the accept turn and the investment toggles as
      they are. A floor reads the producer's own state only. Per input i of a composite producer, with
      need_i(t) = the units of i that the sub-orders routed to it in cycle t take:
      - `own`: `s6` unchanged; its rows must equal EXP-0190's candidate rows on the same world-episodes;
      - `buf:peak`: both composite tiers, target = max(the head's, 2 × the largest need_i over its last 14
        cycles);
      - `buf:peak:final`, `buf:peak:mid`: the same floor on one tier;
      - `buf:even`: both tiers, target = max(`buf:peak`'s, the units of i that one sub-order of each product
        it declares takes, at the largest sub-order routed to it for any product in its last 14 cycles): a
        shelf for a product that was not ordered lately.
      A floored target is not cut silently by the inventory limit: in a cycle where the floored targets exceed
      0.8 of the limit the arm presses the expansion toggle, and the rows count the producer-cycles the limit
      still cut. Beside the arms, reported: the labeller on the shocked guard worlds (first three episodes).
    - **Worlds** (development split of set v4, 12 producers): the four shocked `sparse_wide` guard worlds, all
      ten episodes; the eight calm ones, three episodes; the twelve `ws_heavy` gate worlds, three episodes.
      Ratios are the report's own: units after the warm-up over EXP-0190's hindsight baseline of the same
      world-episode.
    - **Reading, stated before the play.**
      - Guard part, deciding: an arm **clears** when the shocked guard cell reads 0.98 or more and its
        worst-fill ratio 0.95 or more. `buffer` when `buf:peak` or `buf:even` clears; `buffer_partial` when
        neither clears and the better reaches 0.970 (half the way from 0.959); else `not_buffer`.
      - Hard part, a flag: `costs_hard_worlds` when an arm that clears falls more than 0.02 below `own` on
        the same world-episodes in either `ws_heavy` cell at 12 (the report's cells, over all its episodes:
        1.125 calm, 1.155 shocked), or the calm guard cell falls below 0.98; the ratios of
        `dev-ws_heavy-12-calm-01` and `-12-shocked-02` are named.
      - Tier, reported: which of `buf:peak:final` / `buf:peak:mid` clears alone (`final`, `mid`, `both_needed`).
    - **What follows.** `buffer` without the flag: the named level heads are refitted with the floor in their
      labels (label = max(the teacher's, the floor)) and the development report is played again; the superviser
      sizes the fit and the report, the director orders them. `buffer` with the flag: the floor has to depend
      on idle capacity, designed by the director from the arms' events before a fit. `buffer_partial` or
      `not_buffer`: the arms' events are read (tier short against stock at another supplier) before anything
      else; no fit. No world rule, no gate margin and no measure changes in any branch.
    - **Size and budget.** About 500 plays at 12 producers on a ccx33; the superviser prices it from a timing
      step. Line 8 vCPU-h in RB-2 (15.180 of 40 billed); a price above it comes back to the director. The
      pre-registration is the change's note, frozen before the play, with the floors' exact arithmetic settled
      there by the implementer and checked by the reviewer against this ruling.
    - **Settled on the superviser's questions before the freeze (2026-12-20):**
      - **the arithmetic as the implementer states it stands:** T_i = max(the head's level output, F_i) and
        nothing else replaced; need_i(t) = the sum of `bid.inputs[i]` over every bid routed to the producer in
        cycle t, accepted or declined; window max(1, t − 14) … t − 1, the floor 0 at t = 1; final = a composite
        producer that declares a consumer product, mid = one that declares none, primal producers never
        floored; `own` equal to EXP-0190's candidate rows or the run is invalid;
      - **(a) the 0.8 rule** applies only to a producer the arm floors and only in a decision where a floor
        binds (some F_i above the head's output); the sum then runs over all of that producer's inputs' T_i.
        Without a binding floor the arm is `s6` unchanged: pressing the toggle where the head's own targets
        near the limit would be a second override. `buf_cut_cycles` is counted for `own` too, as the reference;
      - **(b) `buf:even`'s shelf** is the default: shelf_i = Σ over the products q the producer declares of
        content(q, i) × S, direct inputs only, S = the largest `bid.quantity` routed to it for any product in
        the window; T_i = max(the head's, `buf:peak`'s floor, shelf_i). **The premise that every composite
        producer declares one product is wrong:** in EXP-0190's worlds each declares two at 12 (`p2_0`: 20 and
        21, inputs 10 and 11) and 2 to 14 at 42 (`world_producers`). That is what the shelf is for: drift moves
        a consumer from one of a producer's products to the other, and the peak floor of an input not needed
        in the window is 0;
      - **one arm added, reported only:** `buf:peak1`, both tiers, 1 × the largest need_i (the dose). It never
        decides the label; if it clears as well, the refit's labels take the smaller floor.

88. **EXP-0192 reads `buffer`: a floor on both composite tiers' level targets clears the shocked guard cell and
    costs no hard world; development reads are made by reuse of EXP-0190's member rows from here on; the floored
    arm is read at 42 before the refit launches** (2026-12-20).
    - **Read by the director from the rows** (`experiments/EXP-0192-rb-buffer-check/artifacts/rows.jsonl`
      against the hindsight baseline re-derived from EXP-0190's `episodes.csv`; every cell equal to the record;
      valid, 612 plays, no death, `own` equal to EXP-0190's candidate rows; 2.535 vCPU-h, RB-2 billed 19.109 of
      40). Units after the warm-up over the baseline, 12 producers; the guard cells also show the worst-fill
      ratio:

      | arm | shocked guards | calm guards | hard calm | hard shocked | lowest hard world |
      |---|---|---:|---:|---:|---:|
      | `own` | 0.959 / 0.933 | 0.998 | 1.124 | 1.160 | 0.936 |
      | `buf:peak` | 0.995 / 0.989 | 1.000 | 1.125 | 1.194 | 1.021 |
      | `buf:even` | 0.995 / 0.989 | 1.000 | 1.133 | 1.186 | 1.009 |
      | `buf:peak:final` | 0.969 / 0.944 | 0.999 | 1.043 | 1.107 | 0.860 |
      | `buf:peak:mid` | 0.964 / 0.940 | 0.997 | 1.157 | 1.189 | 1.005 |
      | `buf:peak1` | 0.973 / 0.953 | 1.000 | 1.144 | 1.172 | 0.985 |

      The labeller on the shocked guards: 0.993 / 0.983. `buffer`, no `costs_hard_worlds`, tier `both_needed`;
      half the dose is short. Under `buf:peak` no clause of the report fails on the played world-episodes at
      12 (the hard shocked worlds on three of their ten episodes). **Ruling 23's cause is confirmed by play.**
    - **What the arm is, from its own cells.** The floor binds in 94 to 98% of the decisions. It raises the
      target 1.7 times (final) and 2.4 times (intermediate) on the shocked guards, 1.25 and 1.8 times on the
      calm hard worlds. On the hard worlds `s6`'s asks are cut by the inventory limit in 36% (final) and 39%
      (intermediate) of producer-cycles with no floor at all; the arm's expansion rule pressed in 19% and 29%
      of the decisions there (0.1 to 0.3% on the guards) and leaves 22% and 35% cut. **The arm is a floor and
      an expansion rule together**; the refit carries both.
    - **`buf:peak` is the target, not `buf:even`:** they are equal on the guards and within 0.01 on the hard
      cells; the simpler one is taken.
    - **Development reads by reuse (the director's ruling on the budget question).** The candidate's side of
      EXP-0190 took 2.7 CPU-hours and its twins 1.8, of 37.3; the rest replayed the roster. From here a
      development read of a stack plays the candidate and its twins only and computes the verdict by
      `gate.compute_report` against EXP-0190's member rows (`episodes.csv` pinned by sha256, set v4's three
      hashes equal), as EXP-0192 did. It is admissible for development decisions under three checks at the
      read's run commit: a seeded sample of member world-episodes (the baseline setters among them, both sizes)
      replayed equal to their EXP-0190 rows; `s6` replayed equal on a seeded sample; no contract failure. Its
      files say `development read by reuse`. A full harness report on the development split is not played
      again; the sealed read stays a full play, ordered when a stack clears development. **No new tranche:**
      a read costs about 3 vCPU-h where the report cost 45.
    - **Ordered, in this order:**
      1. **EXP-0193, the development read of the arm `buf:peak`** (play only): every development
         world-episode of set v4 at 12 and 42 with its twins on the shocked worlds (the 12-producer rows of
         EXP-0192 may be reused by hash where the job is the same). Pre-stated: `target_clears` when the
         verdict has no failing clause; else the failing clauses are named and the director reads the arm's
         events at 42 before any fit. Every play recorded.
      2. **The refit's code, built meanwhile (task 5.6):** both composite tiers' level heads and the expansion
         toggle are fitted to the arm: level label T_i = max(`s6`'s own level output, F_i), F_i = 2 × the
         largest need_i over the 14 cycles before (EXP-0192's arithmetic, `PEAK_OF` 2); toggle label = `s6`'s
         own toggle or the 0.8 rule where a floor binds. This amends ruling 87's "max(the teacher's, the
         floor)": the label is what was played, and it needs no labeller solve. The heads get the own-state
         inputs the labels are functions of (per input the largest need of the last 14 cycles; the floored
         targets over the inventory limit); every other head and the orderer stay frozen as in `s6`. States:
         the arm's rollouts on fresh training draws of `ws_heavy` and `sparse_wide`, both regimes, both sizes,
         drawn through `training_reserved_union()` (no gate seed, development or sealed); one further round on
         the student's own states if the fidelity is short. The level target and the head's output become event
         columns in the same build (task 5.5), in a module beside the pinned recording files. The stack is
         named `s7`.
      3. **The fit launches after EXP-0193 reads `target_clears`** (or after the director's amendment of the
         target). Then `s7`'s fidelity against the arm on EXP-0192's world-episodes, and its development read
         by reuse. The superviser prices the fit; a price that does not fit RB-2's remainder comes back to the
         director.
    - **Not changed:** the gate, its margins and worlds; `s6` stays the candidate until `s7` reads better;
      nothing here is the user's decision (the floor reads the producer's own state, and it is a label rule,
      not a deployed rule).
    - **Settled on the superviser's prices (2026-12-20; her message crossed this ruling):**
      - **the report: (B), the read by reuse** (estimate 6.2, stop 9.3 on a ccx33), as ruled above; (A), every
        member played again (48.9 to 54.9), is not played on the development split;
      - **the refit is not a relabelling of EXP-0179's records.** That proposal (label = max(label, F_i) on the
        old records, 2.2) is cheaper by about four vCPU-h and weaker on three counts: the head has no input
        that carries the 14-cycle peak, so it could only learn an average multiple of the averaged need, which
        was not what EXP-0192 played; the records carry no expansion-toggle label for the 0.8 rule; and they
        come from the old hard families, not from `ws_heavy` and the drifting `sparse_wide` worlds the floor is
        for. **The fit's records come from a new round driven by the arm** (the superviser's 6.5), with the
        exact floor, both labels and the new inputs computed in the driver. The query for the exact need in
        the old rounds' datasets is not needed;
      - **task 5.5 is dropped as an enrichment.** The record already has `decision_intent` (schema v2, ruling
        68); the buffer driver attaches it in EXP-0193, and F_i is reproduced from `bid_routed` by a query (2 ×
        the largest per-cycle need of the 14 cycles before), committed if the arm's events are read. After the
        refit no play is floored;
      - **RB-2 is raised from 40 to 60** (the director): the arm's read at 42 before the fit adds one read;
        expected EXP-0193 6.2, the round 6.5, the fit 2.2, `s7`'s read 6.2, about 21 against 20.9 left, more at
        the stops.
    - **Settled on the superviser's seven questions on `s7` (2026-12-20):**
      1. **The level head's new input is the statistic, and it enters through a unit that can represent the
         label.** Input z_i = peak_i / m (the largest routed need of cycles t − 14 … t − 1; the factor 2 is not
         baked in), kept by a per-producer tracker of its own routed bids at the accept turn (own state). A
         `Linear(1, 1)` summed onto the raw output cannot give max(L̂, F): in the head's raw scale it adds, which
         multiplies the levels, and the trunk does not see the peak, so it could only learn the floor and lose
         `s6`'s own level where that is the larger (2 to 6% of decisions, 13% of the final tier's target on the
         hard worlds, the first cycles of an episode). In level units: L / m = L̂ / m + g · relu(k · z_i + c −
         L̂ / m), with g = 0, k = 1, c = 0 at the start (equal to `s6` bit for bit) and the label reached exactly
         at g = 1, k = 2, c = 0; mapped into the head's raw scale by the implementer, or an equivalent form.
         The fit's record reports g, k and c.
      2. **The toggle's new inputs** `binds` and `load` as proposed, computed from the head's own level output
         in the forward pass. They enter so that they can only raise the expansion logit (the label keeps every
         press of `s6`) and can represent a threshold on `load` where `binds`: logit += g · relu(w · binds ·
         load + b), g = 0 at the start, or an equivalent form; a plain linear column cannot represent the
         label's "or". The record reports the learned threshold −b / w (the rule's is 0.8).
      3. **One shared level head, fitted on every producer's records** with the arm's played target as the
         label, Poisson deviance, the other heads frozen: as proposed.
      4. **Only the expansion bit is fitted;** restoration and upgrade keep `s6`'s: as proposed.
      5. **The round** as proposed (the arm drives at β 0; every producer-cycle recorded; stream
         `rb-train-v2-<family>`; `ws_heavy` and `sparse_wide` drawn with set v4's generators and rule values,
         unscreened; 24 world-episodes a cell at 12 and 8 at 42). The stream is registered so that later reads
         and gate draws exclude it, as `m4-es-train-v1` is; it must not land in a tier that
         `training_reserved_union()` would then exclude from training itself.
      6. **The further round** as proposed: `s7` drives, labels by the arm's rule on its states with `s6` as a
         forward pass.
      7. **Fidelity is read inside `s7`'s development read by reuse, not in a run of its own.** Per cell
         (family, size, regime) on the same world-episodes: `s7`'s units over the arm's (EXP-0193's rows) at
         least 0.99, worst fill within 0.01. A clear verdict needs no further round whatever the fidelity
         (reported). A failing clause with fidelity short in its cell: the further round once, then the read
         again. A failing clause with fidelity held: the target fails there, back to the director.
      - **A representability test in 5.6's build:** with the units' parameters set by hand to the label's values
        the level head's output equals the arm's target, and the decoded expansion toggle the arm's press, on
        a sample of recorded states; and at the start parameters `s7` equals `s6` bit for bit.
      - **Two points settled while EXP-0193 plays (2026-12-20):** the fit trains the six unit parameters only,
        with the level head's body and every other weight as `s6`'s (the label is exactly representable that
        way, and nothing else can drift); the body is unfrozen only if the read's fidelity is short after the
        further round. The toggle decode's accumulator is left as it is: the arm forced the press while the
        accumulator added `s6`'s own probability, `s7` adds its own, so later presses along a trajectory may
        differ; the representability test is exact per state, and the per-cell fidelity in the read measures
        the rest.

89. **EXP-0193 reads `target_clears`: the floored arm passes every clause of set v4's development read at 12 and
    42; the round, the fit and `s7`'s read go ahead** (2026-12-20).
    - **Read by the director from the rows** (`experiments/EXP-0193-rb-buffer-read/artifacts/rows.jsonl`, 256
      candidate world-episodes, none missing, no death, against the hindsight baseline re-derived from
      EXP-0190's `episodes.csv`; every cell equal to the record; valid, the three reuse checks equal on 36
      member plays, 6 `s6` plays and 4 reused rows; 6.177 vCPU-h, RB-2 billed 25.286 of 60):

      | cell | arm `buf:peak` | `s6` (EXP-0190) | line |
      |---|---:|---:|---:|
      | `ws_heavy` 12 calm | 1.125 | 1.125 | 1.05 |
      | `ws_heavy` 12 shocked | 1.179 | 1.155 | 1.10 |
      | `ws_heavy` 42 calm | 1.209 | 1.178 | 1.05 |
      | `ws_heavy` 42 shocked | 1.116 | 1.098 | 1.10 |
      | guard 12 shocked, units / worst fill | 0.994 / 0.989 | 0.959 / 0.933 | 0.98 / 0.95 |
      | guard 42 shocked, units / worst fill | 0.994 / 0.972 | 0.953 / 0.880 | 0.98 / 0.95 |
      | guard calm, 12 / 42 | 1.000 / 1.000 | 0.998 / 0.998 | 0.98 |

      No hard world below 1 (lowest 1.034, `dev-ws_heavy-12-calm-06`); `s6`'s three losing worlds read 1.089,
      1.069 and 1.038.
    - **What it is and is not.** It is the first stack to clear set v4's development read, and it confirms
      ruling 23's cause at both sizes. It is not a candidate: the floor and the expansion rule are hand-written
      and play inside the stack. The candidate is `s7`, which learns them (six unit parameters over `s6`).
    - **The thin cell.** `ws_heavy` 42 shocked clears by 0.016 (the labeller reads 1.145 there, and the
      full-fill ceiling is 1.145). `s7` clears it only at 0.986 of the arm or better, so the fidelity line of
      0.99 sits just inside the margin there; ruling 88's answer 7 already sends a failing clause with fidelity
      held back to the director.
    - **Ruling.** Task 5.8 proceeds as ruling 88 orders it: the round driven by the arm, the fit, `s7`'s
      development read by reuse with the fidelity per cell against EXP-0193's rows. No sealed world is played
      before `s7` clears development.

90. **EXP-0195 reads `target_clears`: `s7` is the candidate, the first learned stack to clear set v4's
    development read; the sealed read is not ordered yet, because one guard on the guard worlds is decided by a
    tie-break, and what it compares with goes to the user** (2026-12-20).
    - **Read by the director from the rows** (`experiments/EXP-0195-rb-s7-read/artifacts/rows.jsonl`, 256
      candidate world-episodes, none missing, no death; every cell re-derived equal; verdict `accept`, no
      failing clause, the reuse checks equal on 36 member and 6 `s6` plays; 5.353 vCPU-h, RB-2 billed 33.504 of
      60). `s7` = `s6` with six fitted unit parameters (EXP-0194: gain 0.9993, factor 2.0006, offset 0.0000,
      press threshold 0.786 against the rule's 1 / 2 / 0 / 0.8):

      | cell | `s7` | arm | `s6` | line |
      |---|---:|---:|---:|---:|
      | `ws_heavy` 12 calm | 1.139 | 1.125 | 1.125 | 1.05 |
      | `ws_heavy` 12 shocked | 1.172 | 1.179 | 1.155 | 1.10 |
      | `ws_heavy` 42 calm | 1.200 | 1.209 | 1.178 | 1.05 |
      | `ws_heavy` 42 shocked | 1.112 | 1.116 | 1.098 | 1.10 |
      | guard 12 shocked, units / worst fill | 0.994 / 0.989 | 0.994 / 0.989 | 0.959 / 0.933 | 0.98 / 0.95 |
      | guard 42 shocked, units / worst fill | 0.994 / 0.972 | 0.994 / 0.972 | 0.953 / 0.880 | 0.98 / 0.95 |
      | guard calm, 12 / 42 | 1.000 / 1.000 | 1.000 / 1.000 | 0.998 / 0.998 | 0.98 |

      Lowest hard world 1.034; orders in full 1.29 to 1.39; fidelity to the arm 0.993 to 1.013 in every cell.
      **`s7` replaces `s6` as the candidate.**
    - **A guard that passes by a tie-break.** The paired run-down guard reads the candidate's working capacity
      at the end over that of the member that sets the episode's hindsight baseline, "ties to the smallest
      member id" (`gate.reference_member`). On the guard worlds 36 to 84% of the 46 members tie at the baseline
      (they fill everything), and their working capacity at the end differs by up to a third. `s7`'s ratio by
      which tied member is taken (`/srv/research/scratch/pv183/rd_ties.py`, EXP-0190's member rows):

      | guard cell | tied share | the harness's rule | least capacity | median | most capacity |
      |---|---:|---:|---:|---:|---:|
      | 12 calm | 0.84 | 0.957 | 0.984 | 0.954 | 0.925 |
      | 12 shocked | 0.61 | 0.959 | 0.986 | 0.949 | 0.884 |
      | 42 calm | 0.77 | 0.971 | 0.991 | 0.956 | 0.929 |
      | 42 shocked | 0.36 | 0.950 | 0.970 | 0.944 | 0.912 |

      The line is 0.95. `s6` and the arm read the same (0.950 to 0.974): the floor did not cause it. From the
      events on `dev-sparse_wide-12-calm-05`: the buy-ahead member places 15 upgrade orders in the first cycles
      of a world that uses a tenth of its capacity, `s7` six; after cycle 30 both hold a level capacity (`s7`
      about 0.88 of the member's, ten times what the orders take). `s7` is not running down; it does not buy
      capacity it has no use for.
    - **What the sealed split would do** (from the development spread over worlds, twice the worlds a cell):
      the run-down guard under the present tie-break holds in all four guard cells with a probability of
      about 0.3; the `ws_heavy` 42 shocked margin (1.112 against 1.10, the full-fill ceiling 1.145) with about
      0.74; the other hard cells with 0.97 or more; two of 24 hard worlds are below 1.05 (1.034, 1.044). A
      sealed read now would most likely fail on the tie-break.
    - **Ruling.**
      - What the run-down guard compares with when members tie at the baseline is a question of what the gate
        measures: it goes to the user with the table (the present rule; the tied member with the least working
        capacity; or the candidate taught to hold capacity as the buy-ahead members do).
      - **The sealed read is not ordered** before that answer. Meanwhile the superviser prices it (a full
        play, the roster and `s7` on the sealed worlds), and the tie table becomes a reported part of every
        development read (`run_down_by_reference`, never deciding).
      - No further fit is ordered for the thin 42 shocked cell: `s7` is at 0.971 of the labeller there, and the
        labeller is at the ceiling.
    - **The user's answer (2026-12-20, ask tool, "С наименьшей мощностью"):** among the members tied at the
      hindsight baseline, the run-down guard compares the candidate with the one that has the least working
      capacity at the end. Built as the change `add-run-down-tie-reference` (a parameter field, set v4.1 = v4's
      registry and roster with a new parameter file, the three development verdicts derived again from their
      rows, a `full` before the freeze). The sealed read of `s7` is ordered after that freeze, under set v4.1.

91. **`s7` passes the sealed read of set v4.1 and is promoted to champion** (2026-12-20; the director's decision
    under the user's delegation of 2026-12-01, reported to the user).
    - **The evidence.** EXP-0196 (add-sealed-read-v4, the read note has the table): verdict `accept`, every
      clause at 12 and 42 on 48 hard and 48 guard worlds never played before; hard cells 1.236 / 1.243 / 1.199 /
      1.364 of the hindsight baseline against margins 1.05 / 1.10, no hard world below it, guard cells 0.995 to
      1.000 against 0.98, run-down and worst fill above 0.95, no death. EXP-0195 on the development split
      (`accept`, 1.139 / 1.172 / 1.200 / 1.112). The pre-registration was frozen and the development checks
      were equal before any sealed world; first of at most three sealed reads on the set.
    - **What the champion is.** `s7` = `s6` (EXP-0179: the level head, the investment toggles, the orderer
      and the accept head, learned by imitation of the stage-B planner and of the rule `follow:1`) with six
      fitted unit parameters (EXP-0194): a floor on the level targets at twice the 14-cycle peak of the routed
      need, and a press on the expansion toggle. Checkpoint `s7.pt` sha256 `2dce3ee0…`, accept head
      `14859348…`. World rules of set v4: `spend_receipts` with `fund_use = asked`, partial delivery, no
      replenish cap, the set's accept slots; the gate reads the orders placed after cycle 30.
    - **What it is not.** It is not learned from reward: every part imitates a planner or a hand-written rule,
      and its last step was found by a director's diagnosis, not by the stack. On the development worlds it is
      at 0.96 to 0.99 of the labeller. It has been read on two families (`ws_heavy`, `sparse_wide`) under one
      set of world rules.
    - **The promotion's mechanics (the superviser):** a champion record naming the stack, its checkpoints and
      hashes, the fit, the set's three hashes, both reads and this ruling; the sealed ledger entry closed;
      ARCHITECTURE.md's sentence that replacing the champion is always a human decision brought in line with
      CLAUDE.md; an unconditional `full` at that commit, the promotion in force on green; the `gate-harness`
      spec synced and add-sealed-read-v4 archived.
    - **Open, for the user:** what follows the first champion (the next world step of the roadmap, or a second
      iteration on the present worlds). No stack work is ordered before that answer.
