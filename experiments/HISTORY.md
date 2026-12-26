# Experiment history — compacted outline

One document for the whole empirical record: EXP-0001 → EXP-0056 (64 directories, lettered
variants included), June–October 2026.
Replaces the per-experiment verdict table and the running progress log.

Each experiment still has its own directory (`spec.json` + `RESULT.md` + `summary.csv`)
for the full detail. This file is the map: what was asked, what came back, and what
each result licensed or killed.

**Reading the verdicts.** `ACCEPT` = the thing was adopted into the stack or the toolchain.
`REJECT` = it worked as an experiment but did not earn promotion. `CLOSED` / `FAIL` = the
branch is dead and should not be reopened without new evidence. `NOT RUN` = built and
tested, never executed against real compute.

---

## 0. Where the project stands

**The champion stack** (`tokenomics/champion.json`):

| Role | Checkpoint | Origin |
|---|---|---|
| Orderer | `m2_stream_stochastic.pt` | EXP-0007A |
| Producer (v4 clone) | `d3_rung_dagger_v4.pt` | EXP-0004 |
| Portable orderer scorer | `orderer_scorer.pt` | EXP-0012 |
| Portable producer scorer | `producer_scorer_broad.pt` | EXP-0021 |
| Promoted producer candidate | `producer_candidate.pt` | EXP-0035 |

Primary metric is `consumer_completed_units` against a strict best-of-baseline
hindsight baseline on held-out topology seeds 6–9, with a hard 0% death-rate requirement.

**The measurement-gate subject** (design D1, M1) is the portable stack: the EXP-0035 promoted
producer `producer_candidate.pt` with the EXP-0012 orderer scorer `orderer_scorer.pt`. Its first
development reading on the frozen M1 gate (sparse-wide, 12/42 producers) is EXP-0045: **REJECT**.
Mean ratio over the hindsight baseline is 1.011–1.041 against margins of 1.05 calm / 1.10
shocked; there are losing calm worlds, starvation on calm 42-producer worlds, and zero deaths
(§12).

**Where M3 left it (2026-10-29; §13 "M3 exit summary").** The development audit is done
(EXP-0048–0056, ≈ 27.9 vCPU-h billed of 40). `random` set the gate's bar because it routes
orders whole and varies the receiver, not because it is random; the deterministic
`round_robin` does both and beats it on every episode of the cells `random` dominated, so a
simple rule outside roster v2 would raise the gate's bar (roster v3 is the user's call). Over a
wider space of worlds (the headroom atlas, atlas v2), a cheap informed policy beats the best
simple rule by more than chance on 13 of 32 selected worlds at 42 producers (11 of them with 14
possible makers per product) and on 11 of 64 at 12 (dense and 4-maker worlds), with larger
gains at 42; most worlds are open, with room under the analytic ceiling that no cheap policy reaches.
The depth-2 search teacher is safe but weak: it beats the bar beyond noise on 2 of 4 open
12-producer worlds, a thin call (both margins under 40 units over the one-episode floor), and
closes only 0.1–3.3% of their room. The ordering role is the one to train first: swapping it for the teacher closes the
whole gap to the teacher stack, swapping the producer about a tenth (c_O = 1.023 against
c_P = 0.118, on 3 worlds); on those worlds the trained orderer's loss to `round_robin`
needs whole routing and varied receivers together (EXP-0056, `joint`; which receiver property
matters is open). No stage of a deployed decision is superlinear up to 42 producers
(EXP-0055). Waiting on the user: roster v3, atlas worlds in a gate registry, a 42-producer
teacher read, and how M4 trains the orderer.

**What is settled.** The environment poses a real learning problem; imitation of a
strong heuristic works; a learned orderer beats the best hand-written baseline; the
policy contract is product-agnostic and transfers across topology size and recipe shape.

**What is dead.** Four separate attempts to find more headroom — a learned value
function, a curriculum game-master, a marginal-value routing teacher, and a graph neural
network imitating that teacher (EXP-0039 → 0041, §9: the label's action ranking is not
stable under future demand, so no model can imitate it) — all closed negative. Their
causes are diagnosed and recorded below; do not restart any of them without addressing
the named cause.

**What is open.** Online search works but is not deployable: EXP-0042 confidence-bounded
rollout passes its fixed-topology gate (§10) at ~16k–33k rollouts per episode. EXP-0043
(scenario rollout surrogate, teacher-cost reduction) was cancelled before running: the
baseline plan rejects it because it still rolls out at decision time. The forward plan — measurement gate, shocks, development audit, bounded
evolution-strategies training on whole-episode outcomes instead of per-decision imitation —
is the OpenSpec change `openspec/changes/establish-project-baseline/` (`design.md`,
milestones M1–M7), against the acceptance specs in `openspec/specs/`. M1 (gate), M2 (shocks)
and M3 (development audit) are done; M4 (bounded ES, the ordering role first) waits on the user's
decisions listed in §13.

**Where the code for closed arcs went.** The drivers of every closed or rejected arc (the
PPO trainer, the curriculum game-master, the marginal-value router, the graph branch, and
EXP-0043) were removed from `new-model` on 2026-10-25. They are preserved on branch
`archive-1` (commit `7aeef1f`); reproduce those experiments from there.

---

## 1. Finding the wall (EXP-0001)

**Question.** Depth-3 economies fail. Is the wall chain *depth* or variable order
*quantity*, and is the failing agent the producer or the orderer?

**Answer.** Depth, and the producer. A grid over (chain depth × demand quantity) with
from-scratch PPO showed depth-2 fine and depth-3 failing even at zero quantity variance,
so quantity is a separate, milder survival problem. A policy-swap probe — swap one side
of a trained pair for a baseline and see which swap recovers the score — put the blame on
the producing policy.

**Follow-up diagnosis.** Restoration misallocation, not under-ordering: the middle layer
starves (layer-1 capacity 485 → 0) while capacity sits over-reserved elsewhere.

*Verdict: depth is the wall, producer is the blocker.*

---

## 2. Teaching the producer by imitation (EXP-0002 → 0004)

The idea: stop training the producer from scratch and clone a good heuristic instead.

- **EXP-0002 — warm start. PASS.** Cloning `obs_stock_aware` cleared the depth-3 gate
  (82 → 373.6 against a 290 bar). Plain mean-squared-error cloning *failed*, and the
  reason mattered: the producer's action has a gated toggle (restore: yes/no) plus
  continuous quantities, and averaging across the gate produced 267 false restoration
  firings. Fixed with a masked-MSE + binary-cross-entropy toggle loss. Survives slot
  permutation.
- **EXP-0003 — producer-only RL on top of the clone. REJECT.** Improvement plateaued;
  the best selected policy (1.030) was indistinguishable from the clone. The wall was a
  critic whose expected value sat at ~0 — no learning signal to push on.
- **EXP-0004 — is the weak spot the teacher or the student? Fidelity gap.** At demand
  rung 0.24 the clone underperformed *its own teacher*, and the teacher matched the bar
  everywhere. So this was a cloning-fidelity problem, not an expert weakness. Cause:
  DAgger had only ever seen rung p=0. Fix was rung-staged DAgger, not RL. `v4` became
  the accepted producer clone.

*Lesson carried forward: when a student underperforms, check it against its own teacher
before blaming the teacher.*

---

## 3. A learned orderer that beats the baseline (EXP-0005 → 0008)

Imitation was proven. The next question was whether a learned agent could *beat* the
hand-written baseline rather than match it.

- **EXP-0005 — headroom audit first. PASS.** Before trying to beat the baseline, check
  there is anything to win. Demand was not saturated, and `random` routing beat
  `stock_aware + proportional` on seed 3 — proof of reachable headroom. The lever was the
  orderer. The bar became a strict *hindsight baseline* (per seed, the best any
  baseline achieved), which is much harder than beating one named baseline.
- **EXP-0006A — is the gap missing observation? REJECT (strict).** Enriching the orderer's
  view from capacity-blind to load/makeability-aware was a partial lever: it missed the
  hindsight baseline on seeds 6 and 9, both dominated by `stock_aware + random`. A "cliff" at seed 9
  turned out to be an artifact of a buggy price observation, since fixed.
- **EXP-0006B — is the gap missing *diversity*? ACCEPT (strict).** The two seeds 6A missed
  were exactly the ones where a *random* orderer won. So the missing ingredient was
  stochasticity, not state. Learning a per-dimension `log_std` and deploying by sampling
  cleared the strict hindsight baseline on all four held-out seeds (1.026 / 1.086 / 1.057 / 1.022)
  with zero death — the first policy in the arc to do so.
- **EXP-0007A — make the contract scale. ACCEPT.** Ordering agents were refactored to one
  per `(source, product)` stream (ADR-0052), with an observation whose width scales with
  the number of *producers* rather than the product vocabulary. Re-distilling the champion
  on this contract preserved every strict win. This checkpoint is still the champion.
- **EXP-0007B — automate the loop. ACCEPT automation, NO PROMOTION.** A champion-iteration
  driver that runs a candidate end-to-end and writes a promotion-gated record.
- **EXP-0008 — elite-set distillation. REJECT.** Relabelling each state with the whole
  within-ε elite routing set (K=6, ε=0.1) instead of the single best did not beat the
  champion.

---

## 4. The compute lever, and the first dead end (EXP-0009)

**Question.** The orderer's teacher is an expensive 12-cycle rollout search. Can a learned
value function `V(global_state) → units-to-go` replace the tail of that rollout with a
3-cycle rollout plus a terminal value estimate?

**Answer.** ACCEPT the compute saving (3.82× fewer simulated cycles, held-out mean +0.4%)
— **but the win was not the value function.** It was short-rollout sufficiency: three
cycles of lookahead were simply enough, and the learned tail added nothing.

**Why it died.** A diagnostic found two separate things. First, a genuine optimization bug:
raw `global_state` saturated `tanh` and collapsed the model to predicting the mean — fixed
by standardizing inputs and targets, with a regression test. Second, and fatal: **no
cross-topology generalization.** Held-out R² was negative for every model tried, including
plain ridge regression. An earlier R² of 0.70 had been in-sample memorization. Six training
economies are not enough to learn units-to-go as a function of global state.

*Verdict: value lever STOPPED. This is the first of three headroom hunts to close negative.*

---

## 5. Restructuring the producer's view (EXP-0010A → 0011A)

- **EXP-0010A — entity-factored producer observation. ACCEPT.** Replaced the flat producer
  observation with a domain-owned view of capacity-type / product / input rows plus
  recipe-edge relations (ADR-0053), behind a versioned opt-in encoder. Order-equivariant,
  passes row-order / product-relabel / capacity-relabel gates, and `stock_aware` stayed
  byte-identical.
- **EXP-0010B — deterministic planner on that view. ACCEPT** the controller slice.
- **EXP-0010C — a learned scorer inside the planner. ACCEPT infrastructure, REJECT the
  controller.**
- **EXP-0010D — size transfer. ACCEPT** the local deterministic gates; no learned-scorer
  promotion.
- **EXP-0011A — replace the champion's v4 producer with the deterministic planner?
  REJECT.** Did not survive the promotion gates.

---

## 6. Making the policies product-agnostic (EXP-0012 → 0022)

The largest constructive arc. Goal: policies that carry no product or producer identity,
so the same checkpoint runs unretrained on a different economy.

**The two portable modules**
- **EXP-0012 — portable orderer** (`OrdererScoreModel` → `allocate_suborders`, ADR-0054).
  ACCEPT: matches/beats `proportional` on held-out topologies.
- **EXP-0013 — portable producer** (`ProducerScoreModel` → `plan_producer_command`,
  ADR-0053). ACCEPT: reproduces the deterministic planner's value, runs at unseen
  producer counts.
- **EXP-0014 — do they coexist? ACCEPT.** The joint portable stack holds value with no
  feasibility failures.

**Proving the transfer claims**
- **EXP-0015 — verification matrix. ACCEPT.** One reusable runner emitting the
  compatibility-and-behaviour matrix, and — importantly — *separating contract failure
  from policy quality* per cell. Contract and value are independent axes; that separation
  is what makes every later result readable.
- **EXP-0016 — size transfer. ACCEPT.** Same checkpoints, unretrained, on 24 products /
  24 producers / both. Zero contract failures.
- **EXP-0017 — out-of-family recipe shape (fork/join). CONTRACT PASS, value PASS.** The
  id-free contract transfers to a different recipe *shape*, not just a different count.
  Joint stack 2.86× the bar. **Caveat:** the producer *alone* regressed on seeds 8 and 9
  (0.45 / 0.83) — a policy gap out of family, masked by a strong orderer.
- **EXP-0018 — fix that with deterministic planner gates. MATERIALLY REDUCED, not closed.**
  Producer-alone minimum went 0.450 → 0.955; 3 of 4 seeds ≥ 1.0. Strict "no seed below
  1.0" still unmet.
- **EXP-0019 — dynamic baseline audits. BOTH CLEAN.** Zero contract failures. The portable
  orderer beat every deterministic orderer on all 13 targets and was the *only* orderer
  exactly invariant to producer-row order.
- **EXP-0020 — broad fixture matrix, 22 fixtures × all stacks. ZERO schema and contract
  failures.** Joint portable stack mean 1.231× the bar. Surfaced a real scaling limit:
  `deepjoin-d5` completes zero units *for every policy including the deterministic
  planner* — chains of depth ≥ 4 are infeasible against TTL = 2. That is a feasibility
  wall, not a policy failure.
- **EXP-0021 — broaden producer training. PRIMARY TARGET CLOSED.** Distilling over 54
  topologies across five families closed the fork/join seed-9 regression (0.955 → 1.000).
  One residual cell remains: uneven-strength seed 6 at 0.975.
- **EXP-0022 — do the recipe edges earn their keep? EDGES = VALUE, NOT PORTABILITY.**
  A fixed-pad flat MLP raises an error the moment any entity count exceeds its build pad —
  so flat models are non-portable *by construction*, and the per-row structure is what
  buys id-free portability. Zeroing the edges stays fully portable and ties the champion on
  19 of 22 fixtures, losing only on 3 contention cells (scarcity, shared capacity) by
  0.8–2.5%. Edges are a small, strictly non-negative value add under scarcity.

---

## 7. The curriculum game-master, and the second dead end (EXP-0023 → 0036)

The idea: if hand-picked topologies are exhausted, *mine* hard cases automatically —
generate worlds, find the ones where the champion underperforms a reference bar, archive
them, and replay them as training data.

**Building the machine (all worked)**
- **EXP-0023 — scaffolding.** Replayable task archives with per-row failure classification.
  First blocker identified: the reference bar was too weak to expose weakness.
- **EXP-0024 — a stronger bar.** Per-cycle directed short-rollout orderer search. First
  in-claim `policy_weakness` in the arc.
- **EXP-0025 — mining at scale works.** Also established that the paired-seed noise floor
  is load-bearing: without it, coin-flips read as real gaps.
- **EXP-0028 — mine a topology *grid*, not one seed.** Fixed the single-cell archive
  blocker; produced a diverse 26-task archive.

**Trying to harvest it (all failed)**
- **EXP-0026 — prioritized replay. REJECT.** A narrow single-cell archive closes nothing
  and regresses out-of-family.
- **EXP-0027 — rerun after fixing two real data bugs** (replay was inert; the orderer had
  trained on stand-in configs rather than the archived ones). **REJECT stands** — and is
  now scientifically valid rather than a training-data artifact.
- **EXP-0029 — augment instead of replace. AUGMENT WORKS.** Training on the champions'
  original broad sets *plus* mined replay closed the producer regression.
- **EXP-0030 — freeze the orderer, augment the producer.** Removed the orderer-noise
  regressions. Later PROMOTED by human override.
- **EXP-0031 — gap-attribution diagnostic. Producer replay closure ~5%.** A cheap
  cross-stack read (no training run) on the saturated family: replaying mined tasks into the
  producer recovered almost none of the gap. The first hard signal that this family was the
  problem, not the method — confirmed by EXP-0033.
- **EXP-0032 — can the orderer represent the search bar's routing? INVALID PROBE.** The
  two chosen "high-gap" tasks had ~0 orderer headroom under the frozen producer — the read
  was confounded.
- **EXP-0032b — rerun over all 26 tasks. DECISIVE: orderer lever spent.** Zero of 26 tasks
  had ≥2% orderer headroom against the bar. STOP.
- **EXP-0033 — is the champion near the true ceiling? NEAR-BOUND.** An offline
  achievable-units upper bound (exact seeded demand, direct capacity cap, transitive
  recipe-capacity cap) showed the champion delivering **98.3% of exact demand**. The grid
  was over-capacitated; the agent was effectively ideal on that distribution. *This is why
  the arc found nothing: there was nothing there.*

**One real recovery**
- **EXP-0034 — mine in a *capacity-binding* regime instead.** Pre-flight keeps only worlds
  whose no-slack capacity ceiling sits below demand. Premise validated: 146 of 400 mined
  tasks showed weakness. The candidate mean-improved (val +14.8u, blind +8.3u) but traded
  the tail (worst blind task −107u), tripping the conservative gate. **Only ~15% of mined
  headroom was captured** — the open question.
- **EXP-0035 — root-caused and fixed. FIDELITY WALL BROKEN.** The low harvest was
  multi-task optimization interference: one scorer across 121 topologies at 400 epochs
  averages away per-task investment behaviour. The fix was a single knob — 2000 epochs.
  Closure went 0.159 → **1.096** train, 0.19 → 0.860 validation, 0.12 → **1.000** blind.
  Tasks worse than champion: 26/57 → 3/57. The −107u tail task healed to +61.7u.
  **PROMOTED.**
- **EXP-0036 — round 2, primal-tight worlds. Headroom is large and ORDERER-owned.**
  81 archived tasks, median gap 53u (round 1: mean 3.67u). Search-orderer cross-recovery
  reclaimed 89% of the gap; the producer only 14%. But the orderer probe ladder then
  failed: the headroom lives in a *named-policy vocabulary* (capture 0.90 with a blend
  vocabulary), yet **choice learnability failed 3 of 3** — held-out top-1 accuracy below
  the majority-class floor while training cross-entropy fell to 0.10–0.17. Fits train,
  anti-transfers.

*Verdict: the curriculum arc is CLOSED. It built working machinery and proved the
distribution had no headroom to give. Future mining needs capacity-binding regimes by
construction.*

---

## 8. The marginal-value routing teacher, and the third dead end (EXP-0037 → 0038B)

If the orderer cannot *select* among policies, can it learn direct value-based routing
weights instead?

- **EXP-0037 — value residual over a fixed blend. BRANCH CLOSED (1/3).** Policy = fixed
  `blend_0.5` base plus a clipped learned residual per eligible producer; label = the
  marginal value of a logit bump. Judged by deployed rollout: seed 29 −3.9%, seed 77 +0.5%
  (noise), seed 45 −56% *with double the deaths*. The residual added harmful noise, not
  stable improvement. `blend_0.5` remains the zero-cost orderer floor.
- **EXP-0038 — why did the actor learn the teacher so badly? SCOPED DIAGNOSIS.** Over
  13,940 labelled decisions: the current 7-feature producer row **aliases** the label
  badly. 69.4% of teacher decisions are flat; on the 30.6% that are real choices, top-1
  accuracy is 0.451. Identical observed rows recur with a median label range of 10 and a
  worst case of 90.
- **EXP-0038A — which missing information explains it? Enrichment NOT licensed.** Adding
  order and queue context collapses the alias conflict (median range 10 → 0) — but this is
  a between-decision *level* artifact. Those fields are constant across a decision's
  eligible producers, so they add no *within-decision* contrast. No probe beat the deployed
  actor floor on a single task. And 96.7% of the actor's top mistakes are on rows that
  *are* distinguishable — the actor simply ranks them wrong.
- **EXP-0038B — richer per-producer and system-wide observations. GATE FAILED; TARGET
  RETIRED.** Two fresh dumps (60 per-producer/product columns; then +32 system columns).
  Zero of three tasks beat the actor floor, for both ridge-with-interactions and kNN.
  Centered within-decision R² ≤ 0.

**The diagnosis that closed it.** The teacher's within-decision producer preference is
**not a function of the deployable observation at all** — it lives in the 8-cycle rollout.
No amount of observation enrichment can recover it. Labels spanning a 90-unit range at
fixed features are not a missing-feature problem.

*Rule adopted from this: before training on any teacher target, verify that the label is
approximately a function of the observation. Recorded as DIAGNOSTICS #12.*

---

## 9. The graph branch — closed by target instability (EXP-0039 → 0041)

- **EXP-0039 — can a relational GNN over raw economy state recover the target?
  FAIL (negative result).** Same 13,940 decisions, leave-one-seed-out, 3 model seeds,
  bitwise-deterministic. The GNN's held-out regret **equalled random** on every task
  (5.29 / 6.23 / 5.25 vs random 5.38 / 6.24 / 5.24); centered R² negative on all three;
  never beat the actor floor. Training loss fell 49 → 1.5 — it fits the training seeds and
  does not generalize. Same wall as EXP-0038B. Scoped claim: not learnable under
  `graph_primitives_v1` with this gate. No follow-up licensed.
- **EXP-0040 — is the label even stable? SEARCH_ONLY.** Replayed 424 exact EXP-0039
  states (325 signal + 99 flat controls) and collected 36,828 raw label rows: 1,116 candidates
  times an original-suffix control plus K=32 continuations. The expected selector was genuinely useful: oracle regret
  fell 38.9–44.6% versus the canonical actor on all three tasks, passing every trajectory-seed
  usefulness check. But its action ranking did not converge. At the final estimator K=16,
  task winner overlap was only 0.599 / 0.602 / 0.743 against the registered 0.80 minimum;
  all three task aggregates and all nine task/seed cells failed stability. K-prefix convergence
  was false at 4, 8, and 16. Mechanical classification: **SEARCH_ONLY**. A 2026-11-26 re-read
  by cross-half regret (choose on 16 continuations, score on the other 16; add-rl-fork-audit
  3.1) read **`not_usable`**: it cut the actor's regret by 24.2 / 31.7 / 28.3% against a
  pre-registered 25% bar, so SEARCH_ONLY stands and nothing reopens.
- **EXP-0041 — pooled MPNN as a bounded confidence-gated residual. CANCELLED, NOT RUN.**
  Fully built and locally tested, but its own prerequisite contract maps EXP-0040
  `SEARCH_ONLY` to cancellation. It carries a heavily hardened protocol:
  whole-episode train/validation/test splits rejecting every prior anchor seed; a fair
  held-out baseline retrained on identical splits; 0-hop and 2-layer controls; a nested
  2/4/8-episode learning curve as a *diagnostic that cannot act as a gate*; validation-only
  model selection behind a content-hash manifest lock; staged label collection where a
  later tranche cannot pick its test episodes with the fit already in hand; and a
  rollout-only seed registry disjoint from every labelled split. Hard argmax deployment is
  prohibited. Gate pins four artifacts by SHA-256 (all still present in-tree).

**Status.** The graph-training branch is closed without EXP-0041 label or fit spend. The
continuation-averaged target has oracle value but remains too sensitive to future demand to
serve as a stable supervised label. That is a positive case for bounded online rollout/search,
not for another direct-imitation GNN.

---

## 10. The online-search branch works (EXP-0042)

EXP-0040's `SEARCH_ONLY` classification did not mean the signal was useless. It meant
the future-sensitive target belonged inside a planner, where uncertainty can be sampled
at decision time, rather than inside a standalone actor.

- **EXP-0042 — confidence-bounded online rollout. PASS; depth 2 promoted.** Starting
  from fixed `blend_0.5`, search was limited to ambiguous routes, sampled common future
  scenarios at K=4/8/16, accepted only confidence-qualified +1-logit producer bumps, and
  fell back on every unresolved stream. Over 30 fresh paired episodes, depth 2 beat the
  floor on all three tasks: s45 +18.8%, s77 +13.6%, s29 +13.6%; task-average relative
  gain **+15.3%**. Worst paired episode was -7.3%, inside the registered -10% bound,
  and deaths did not increase. Depth 1 improved all three task means (+6.5% average) but
  one s77 episode fell -14.4%, so it failed safety. Depth 3 passed more strongly (+27.2%,
  no paired regression) but was not selected because the protocol promotes the shallowest
  passing depth.

**What changed.** This is the first successful use of the marginal-value routing signal
after EXP-0037–0041: online scenario sampling handles the hidden future that made direct
GNN imitation fail. It is not yet a production-latency policy. Depth 2 spent roughly
16k–33k simulator rollout calls per episode and changed only 22–45 streams; most searched
states were exact-zero at the first checkpoint. The next model opportunity is therefore
to reduce planning cost—candidate pruning or a scenario-conditioned rollout surrogate—
while depth 2 supplies the value target and `blend_0.5` remains the fallback.

---

## 11. What the record says, in one page

**Three standalone learning/mining levers were tried for extra headroom, and all three
closed negative:**

| Lever | Arc | Cause of death |
|---|---|---|
| Learned value function | EXP-0009 | No cross-topology generalization; 6 economies too few |
| Curriculum mining | EXP-0023–0036 | Distribution was already at 98.3% of its ceiling |
| Marginal-value routing teacher | EXP-0037–0038B | Target is not a function of the observation |

**Two routing levers worked:** stochastic ordering (EXP-0006B) is in the stack, and
confidence-bounded online search (EXP-0042) clears the fixed-topology value/safety gate.
The first adds routing *diversity*; the second handles hidden future sensitivity by
sampling it at decision time rather than pretending it is observable to an actor.

**The contract work is solid and independent of the value work** (EXP-0015): policies are
product-agnostic and transfer across size and recipe shape with zero contract failures.

**Known hard limits, not bugs:**
- Chains of depth ≥ 4 are infeasible against TTL = 2 (EXP-0020).
- A flat fixed-pad model cannot be portable by construction (EXP-0022).
- Over-capacitated topology families have no headroom to mine (EXP-0033).

**Current routing direction:** keep EXP-0041 and direct imitation cancelled. EXP-0042
validated confidence-bounded online rollout and promotes depth 2 on the three fixed gate
topologies, as a teacher only: deployed search breaks the bounded per-decision cost rule.
The cost-reduction follow-up (EXP-0043) was cancelled by the baseline plan; the next steps
are that plan's milestones (§0).

---

## 12. The measurement gate (EXP-0044 →)

The baseline plan's first milestone (M1, OpenSpec change `add-measurement-gate-harness`) builds
a gate that judges an agent against the per-episode best of 40 hand-written baselines. It uses
dense and sparse-wide world families at 12 and 42 producers (the large size moved from 120 to
42 on 2026-10-27). Before any agent is judged, a roster-only screen fixes the development
worlds, checks that the baselines leave headroom, and calibrates the side-effect bounds X and Y.

- **EXP-0044 — calibration screen. HEADROOM FAILED on dense-12.** The screen ran all 22,528
  roster episodes. The median best-baseline fill was 0.954 on dense-12, above the 0.95
  ceiling. 39 of its 64 episodes were filled to ≥ 95%, mostly by `entity_planner/random`;
  this is one screen, and the spread across repeat screens is not measured.
  Dense-42 (0.925), sparse-wide-12 (0.934) and sparse-wide-42 (0.886) pass. No world needed
  a reserve. Dense-12 is the `build_scale_config` economy, which EXP-0033 already found
  over-capacitated (98.3% of exact demand). Why dense-42 keeps headroom is not isolated. The
  user-approved response (D10, tasks 10.2–10.5) keeps the 0.95 ceiling: retune the dense
  family at both sizes with one family-level scale, probe candidate scales on baseline
  evidence only, then screen again. The champion report (12.1) waits for an admissible world
  set.
- **EXP-0044 retune probe (10.3). Capacity scale does not work.** Dense capacity cut to
  0.95–0.8× left dense-12's probe median at 0.955–0.962; dense-42 fell only from 0.926 to
  0.912. On calm worlds (the only ones where the h = 20 vs h = 100 subtraction is matched;
  post-hoc review) the best baseline's shortfall is mostly warm-up loss while the depth-3 chain
  fills: 54% of it in cycles 1–20 at 12 producers and 85% at 42, with 97.5% / 99.5% served
  after cycle 20. Capacity stays about 12× above demand even at 0.8×. Shocked worlds were not
  diagnosed. The retune lever has to change: what the headroom check measures, demand pressure,
  or a much deeper cut. That is a user decision.
- **EXP-0044 attempt 2 (10.5). Sparse-wide screen passed.** M1 now gates on sparse-wide only
  (user decision after the probe). The decision rests on the headroom statistic itself, which
  sparse-wide passes and dense-12 fails. The warm-up split is only a side note: on calm worlds
  sparse-42 keeps clear post-warm-up headroom (0.89 served after cycle 20), but at sparse-12 the
  most frequent winner serves 0.99 after warm-up, so headroom there is weak. Headroom medians: 0.934 at
  12 producers, 0.886 at 42. No world needed a reserve. Pruning dropped 35 of 40 baselines:
  only the five `entity_planner` producers ever set the per-episode best. X = 0.7297, Y = 0.7681
  (q 0.05). The frozen world registry, roster and side-effect parameters are ready for 11.1 and
  the champion report (12.1).
- **EXP-0045 — champion development report (12.1). REJECT, the M1 starting point.** The
  portable stack (EXP-0035 producer + EXP-0012 orderer scorer) on the frozen gate: 24
  sparse-wide development worlds, the 5-member `entity_planner` roster as the hindsight
  baseline, X 0.7297 / Y 0.7681.
  - Mean ratio: 1.011 (12 calm), 1.033 (12 shocked), 1.038 (42 calm), 1.041 (42 shocked),
    against 1.05 / 1.10.
  - 5 losing calm worlds (worst 0.941, 12-calm-03).
  - Run-down on one world (12-shocked-00, 8 of 10 episodes).
  - Starvation on 6 calm worlds (5 of them at 42) and one shocked episode.
  - Zero deaths, no contract failures; `--mode recompute` MATCH.
  The stack is a few percent better than the strongest hand-written producer but far from the
  margins. The cause of the starvation (orderer split vs producer investment) is not yet
  diagnosed. This opens the measurement arc's baseline for M2+.
- **EXP-0046 — M2 exit, champion shocked and unretrained (add-shocks-i-drift 8.1). CONTRACT
  HOLDS.** Both stacks, never trained on shocks, ran the `shocks-i` profile (capacity hits and
  producer outages) at horizon 100, each shocked episode paired with its shock-free twin (same
  seed and demand, shocks removed). Portable stack (EXP-0035 producer + EXP-0012 orderer) on the
  8 registry v2 shocked development worlds at 12 and 42 producers; flat champion
  (`champion.json`) on topologies 6–9. 120 episodes + 120 twins at commit d04ee94.
  - 0 contract failures, 0 deaths, no missing rows: the M2 exit criterion is met.
  - Units against the twin: 0.994 (portable 12 and 42), 0.999 (flat); worst episode 0.955.
  - 678 of 680 shocks recovered, median 0 cycles; outages dip 3–6 units each, capacity hits
    about 1. The 2 unrecovered rows are outages starting at cycle 90, censored by the horizon.
  `shocks-i` barely dents these stacks. Whether shocked worlds still separate policies is the
  calibration question of EXP-0047. ≈ 0.41 vCPU-h billed.
- **EXP-0047 — registry v2 calibration screen (add-shocks-i-drift 9.1). HEADROOM PASSED.** The
  v1 screen repeated on the v2 drafts: shocked worlds now carry `shocks-i`, and roster v2 adds
  the `shock_reactive` ordering baseline (48 members). 12,800 roster episodes on the 24
  sparse-wide development worlds at commit ce6b367.
  - No reserve was needed.
  - Headroom median best fill: 0.9037 at 12 producers, 0.8749 at 42 (v1 0.9342 / 0.8856). The
    16 calm worlds are identical to v1; `shocks-i` lowers the best fill on the 8 shocked worlds
    by 0.03–0.07, so v2 leaves more headroom.
  - Pruning keeps 6 of 48: v1's five `entity_planner` members plus
    `entity_planner/shock_reactive`, which sets the best on 4 shocked 12-producer episodes.
  - X 0.7516 (v1 0.7297), Y 0.7302 (v1 0.7681); the change comes from the shocked worlds.
  The frozen v2 registry, roster and parameters share `screened_on` and wait for task 10.1.
  ≈ 4.0 vCPU-h billed.

## 13. The development audit (M3)

M3 (OpenSpec change `add-m3-development-audit`) audits the development bar before any teacher
is read against it. Its first question is why the `random` ordering baseline sets the hindsight
baseline on most registry v2 development episodes (95 of 128 in EXP-0047, all 40 on
42-producer shocked worlds).

- **EXP-0048 — random-routing diagnosis. Diagnosed: rotation plus whole orders, not
  randomness.**
  21 ordering routers, each with the `entity_planner` producer: the six roster v2 members and
  15 diagnostic routers that change one thing at a time. They ran on all 128 development
  world-episodes with R = 5 and the routing tracer on. A deterministic rotation,
  `round_robin` (whole order to a producer that rotates with the cycle), recovers random's edge
  in all three random-dominated cells (12-shocked, 42-calm, 42-shocked: 4.72 / 2.51 / 1.62 of
  it, +52 to +125 units). It beats `random` on all 104 of their episodes. Fixed random weights
  held for the episode (`random_fixed_episode`) are among the worst routers and lose 89–241
  units to it; the pre-registered whole-order control `proportional_whole` recovers in none but
  also herds every orderer onto one producer, so it mixes rotation with herding. Random
  variation over time helps too; rotation helps somewhat more. Not separated: alternation over
  time against the balance of a fixed assignment (no balanced fixed assignment was run).
  Routing whole is the second factor: at the same kind of variation, whole instead of split is
  worth 0.78–4.04 of the edge, and split orders waste completed units. The two combine:
  rotating whole orders is best. Inside the rotation factor is a rule defect: `even_split`
  always gives the odd unit to the lowest-index producer, and rotating that unit
  (`even_split_rotating`) recovers the edge in 2 of 3 cells; a random leftover gains most of
  the same units but stays under the bar, because the order is still split.
  Packing (load-aware netting), the investment-fund channel (one-class random routers) and
  replicate averaging (R = 1 gives the same edge) are ruled out by their checks. The tracer reproduces EXP-0047's
  roster units exactly (1,280 rows). Design D3 now applies: a rotating, whole-order rule
  would enter a roster v3 under a new name, through a re-screen that raises the bar. That is the user's
  decision; M3 stops for it. The mechanism behind rotation's gain (fewer reservations expiring
  while they wait for inputs: 228.7 against 397.2 lost units per 42-shocked episode) is not yet
  traced. ≈ 4.4 vCPU-h billed.
- **EXP-0049 — informed routing and the trained orderer's routing. Diagnosed: spare capacity is
  not the lever; the trained orderer learned the time variation, not the whole orders.**
  Two follow-up questions from the user after EXP-0048. First, can a rule that reads each
  producer's spare capacity spread whole orders better than the blind `round_robin`? Not the
  three rules tested on registry v2, where every product has two eligible producers; informed
  spreading at fanout ≥ 3 (e.g. the power of two choices) is untested. Spare capacity almost
  never binds at routing time (orders of 1.6–1.9 units; the smaller of the two eligible
  producers' spare is 13–22 units on average; units lost to bids turned away for lack of room
  ≤ 0.15 per episode; a skip-if-full rotation skips on 0–2.7% of decisions and equals
  `round_robin`). Following the signal makes an agent keep choosing the same producer over time:
  the argmax rule (`two_choice_spare`, which every product's fanout of 2 reduced to an argmax)
  changes producer on 17–30% of decisions against blind `random_whole`'s 50% and loses 15–152
  units per episode, almost all as expiring reservations; spare-weighted draws vary a little
  less and lose up to 39. Receiver change tracks units in every cell; per-cycle herding does
  not (`round_robin` herds at 0.89–0.90 on 12-producer worlds and wins).
  Second, did the trained portable orderer learn random's trick? Partly: it changes the
  receiving producer as often as `round_robin` (0.64–0.67), with no sampling, but still splits
  29–40% of consumer orders (`proportional`: 45–59%; the scorer was distilled from an
  input-aware target, log of the units a maker can finish now, not from `proportional`). It
  beats `random` on 126 of 128 episodes and every roster v2 member in every cell, but loses to
  `round_robin` on the shocked worlds (−28 and −14 units). So the roster v3 candidates stay
  `round_robin` and `even_split_rotating`, and M4 needs whole-order routing, not spare capacity
  or sampling. The power-of-two-choices idea stays untested (needs fanout ≥ 3). The reference
  rows reproduce EXP-0048 (2,304 rows) and `portable` reproduces EXP-0046 (80 of 80). ≈ 2.5
  vCPU-h billed.
- **EXP-0050 — routing versus producers per product. Routing matters far more with more
  possible makers; the trained orderer leads at wider fanout; why is undiagnosed.**
  Registry v2 gives every product exactly two possible makers. The same arms ran on family
  worlds with 2, 4, 7 or 14 makers per product (sparse_wide at 12 and 42 producers, and the dense
  family), calm and shocked, 4 worlds per cell. At 42 producers the gap between `round_robin`
  and the best hand-written roster rule grows from +116 / +150 units per episode at fanout 2 to
  +335 / +421 at fanout 7 (cells are not paired across fanouts, so this is a pattern). Routers
  that split lose more as makers multiply: `random` splits more at higher fanout (1.07 → 1.42
  makers per order at 42 producers) and routing its choice whole (`random_whole`) recovers +254 /
  +261 at fanout 14. (`even_split` collapses at fanout 7, but mostly through its lowest-index
  tie-break, so it is not counted as evidence.) Lack of room is never the cause (no-fit losses ≈ 0). The spare-capacity
  routers still do not beat blind choice: `two_choice_spare`, now really picking 2 of k, loses to
  `random_whole` in 14 of 16 cells and gains at most 0.4% at fanout 14. The trained portable
  orderer beats every hand-written rule and `random` in all 16 cells by mean (clearly, t ≥ 3.2,
  in 12 and 13), clearly beats `round_robin` at 42 producers with fanout 4 and 14 (+153 / +151
  at 42-f14), ties at fanout 7 and loses at fanout 2 (clearly in the 2 shocked cells); its leads
  on 12-producer fanout-4 and dense-12 worlds sit in near-saturated cells. It splits as much as
  the failing rules (1.6–1.8 producers per order at fanout ≥ 4) but its split orders complete
  (10–15 wasted units against 126–271) and it loses the fewest units to expiring reservations,
  which qualifies EXP-0049's "M4 needs whole-order routing": where the parts go matters at least
  as much as whether the order is split.
  Why its parts complete is not diagnosed. Its distillation target is input-aware (log of
  `makeable_qty_now`, capacity and inputs in stock; `proportional` weighs capacity only), which
  points at input availability; the deciding check is the teacher itself as a router, its
  whole-order version, and a trace of expired reservations by the producer's input stock. Registry v2's fanout 2 is where routing matters least; a registry v3 could add
  wider-fanout 42-producer worlds (12-producer fanout-4 and dense-12 worlds are near saturation).
  ≈ 3.9 vCPU-h billed.

### The headroom atlas

EXP-0048–0050 left the development bar in an easy corner: registry v2 gives every product two
possible makers, where routing matters least, and on EXP-0050's 12-producer fanout-4 and dense
family cells the best simple rule fills 97–99% of consumer orders, so a learner has little to
show there; the differences between routers grew only as the number of possible makers grew. The atlas (design D10–D12, ADR-0057) asks where in a wider space
of worlds a better policy is reachable at all, before any teacher or training is spent. It is not
a reopening of the §7 mining arc (EXP-0023–0036), which mined topology and capacity tightness
against a search bar and found none (EXP-0033: 98.3% of the bound). The atlas differs in the
three places that arc failed: it varies seven axes (size, choice, tightness, order size,
heterogeneity, shocks, demand pattern) instead of topology alone; it measures room per world
against an analytic ceiling (the restored B2 and base-capacity bounds) before any training, so a
saturated world is filtered rather than mined; and it calls a world hard only when a cheap reach
arm already beats the bar by more than a pre-registered paired noise floor (EXP-0025's lesson),
with a split of the selected worlds recorded before confirm reads them.

- **EXP-0051 — atlas screen. Provisional: saturation is rare outside the easy corner; measured
  headroom is narrower than the screen's labels.** 512 worlds at 12 producers and 128 at 42 (one episode each) plus 8 EXP-0050
  anchors, played by the eight blind and hand-written bar arms and three reach arms, all with
  `entity_planner`. Only 21 of 512 worlds at 12 producers and none of 128 at 42 are saturated: the
  low-tightness, small-order corner (10 by fill, ρ ≤ 0.23) and 11 over-demanded worlds whose bar
  already reaches 97% of the ceiling. 213 / 68 worlds are labelled hard (median gain ≈ 5–6% of the bar,
  12% at 42 producers with 14 makers per product, where 22 of 26 worlds are hard against 2 of 26
  with 2 makers) and 274 / 58 open (high tightness, bar fill ≈ 0.4). The reach argmax is
  `makeable_weighted_whole` (whole orders to a maker drawn ∝ what it can finish now) on 226 of 281
  hard worlds. The anchors reproduce EXP-0050 exactly (80 rows) and sit where EXP-0050 put them
  (12-f4 and three 42-producer cells saturated; dense-12 just under the fill cut). 96 worlds are
  selected (72 hard, 24 open) and split (train 60, validation 16, held-out 16, out-of-region 4).
  The hard labels are an upper bound: the pre-registered floor borrowed EXP-0050's replicate
  spread (2.6 units at 12, 10–21 at 42, from easy-corner worlds), while the screen's own
  `random_whole` replicates differ by 46–77 and 156–343 units, 18–35 times more; with that spread
  only 63–71 worlds at 12 and 34 at 42 stay hard (DIAGNOSTICS 21). The screen also rests on one
  episode per world and a stochastic arm played once; EXP-0052 confirms on fresh seeds with its
  own pooled spreads. ≈ 7.3 vCPU-h billed.

- **EXP-0052 — atlas confirm. Measured headroom is thin at 12 producers and real at 42 with wide
  choice; atlas v1 frozen.** The screen's 96 selected worlds replayed on fresh seeds (2 episodes,
  stochastic arms R = 2, `portable` reported; bar and reach arms fixed from the screen; ceiling
  with task 4.7's input-output bound), with spreads pooled from the confirm's own runs and a 3 × SE
  floor. Of the 72 selected hard worlds, 4 of 48 stay hard at 12 producers and 10 of 24 at 42; all
  other selected worlds are open (none saturated, flat or collapsed). The confirm's own spreads are
  large (σ_ep 164 / 156 units, σ_rep 90–131 / 315; median floor 33% / 15% of the bar). The count
  is D12's pre-registered one, but both spreads are concentrated in a few worlds (5 worlds give
  σ_ep 89% / 72% and σ_rep 69% / 87% of the sum of squares; at 42 the floor is mostly σ_rep, led
  by a `random` bar replicate that dies), so it depends on the estimator: across eight spread
  estimates (outlier worlds out of the pools, relative, median-based, bar re-chosen) the hard count
  is 2–12 at 12 and 5–17 at 42. Confirmed headroom is a 42-producer wide-choice phenomenon (9 of 14
  f14 worlds plus 1 dense; none at f2/f4/f7; median +16% of the bar), won by input-aware routing,
  mostly whole (`makeable_weighted_whole` 6, `makeable_split` 3, trained 1); at 12 producers only
  two exact cyclic worlds and one marginal world hold (12-0435's hard label is an artifact of its
  fixed bar arm dying at cycle 4). Screen gains shrank on fresh seeds at 12 (median 9.4% → 5.7% of
  the bar), not at 42. EXP-0050's deciding check found no pre-registered branch at 2/3 (input-aware
  weighting 4 / 14, splitting costs 8 / 14, scorer beyond target 2 / 14); input-aware routers cut
  the share of expired consumer reservations whose receiver lacked inputs from ≈ 0.89 to 0.71–0.73
  (more on investment orders). 12-0435's hard label is a rule gap (the fixed bar arm dies → bar 0),
  so PoC-A's pre-registered 12-producer train sample has only 2 hard worlds, one of them this
  artifact. **Task 5.3** fixed both causes and reclassified the recorded rows offline (atlas v2,
  `reclassified/`): a median-based pooled spread (σ_ep 55 / 141, median floor 145 / 349) and a
  dead-arm collapse rule give hard 11 / open 49 / collapse 4 at 12 producers and 13 / 17 / 2 at
  42; headroom at 12 now appears at dense and f4 choice (5–22% of the bar), and PoC-A's train
  sample has 4 hard worlds (0060, 0176, 0005, 0348) plus 8 open; the pre-registered counts stay
  the run's recorded result. Open
  worlds (bar fill ≈ 0.46, room ≈ 0.5 under a ceiling ≈ demand) remain the teacher's sample, their
  reachable room unproven. `portable` sits below the bar (−10% / −31%). Atlas v1
  (`atlas_v1.json`, `f241464c4bc4…`) keeps EXP-0051's split; gate files untouched. ≈ 3.8 vCPU-h
  billed on an 8 vCPU secure pod (16 vCPU unavailable; a failed 16 vCPU pod added ≈ 2.8 if its
  initialization was billed); M3 ≈ 21.9 of 40 vCPU-h (≈ 24.7 upper).

### The teacher on mined worlds (PoC-A)

- **EXP-0053 — PoC-A. A safe but weak teacher: search headroom on 2 of 4 open worlds; the
  clairvoyant arm is no upper bound.** The EXP-0042 depth-2 rollout search, re-pointed (D5) to a `round_robin`
  floor (whole orders; EXP-0048–0050's diagnosed cause: splitting floors start 100–400 units
  below the bar) with whole-order candidates plus the trained orderer's action and ADR-0056
  posterior forks, on atlas v2's pre-registered 12-producer train sample reduced to 8
  world-episodes (4 hard, 4 open; `ub`, the same search on the true future, kept on the 5 worlds
  with random futures). The teacher is never below the bar (+7 to +203 units, 1.002–1.127 × the
  bar) or its floor. On the open worlds it beats the bar by more than the noise floor on 2 of 4
  (12-0344, 12-0308; by 17–39 units beyond the one-episode floor 3 × σ_ep = 164.3, the atlas's
  159.5 being a 2-episode-mean floor), which meets D5's "at least half": search finds
  headroom the cheap arms miss there, and those two are M4's teacher-label candidates; the other
  two neither it nor `ub` beats the bar (the rule's "ceiling-limited"). It closes only 0.1–3.3% of the open worlds' room, whose ceiling is
  essentially demand (fill 24–35%). On the hard worlds it ties or trails the best cheap informed
  router (beyond trained only on 12-0005; 12-0348 below the trained orderer by more than its
  floor although that action is a candidate), overriding `round_robin` on 1.6–6.3% of searched
  streams; whether the candidate set, the depth or the two-cycle objective limits it is not
  separated. `ub`, the same search on the true future, lands 1–99 units *below* `d2` on all 5
  worlds: the search scores candidates by units gained in a two-cycle window, and on the true
  future more decisions are exactly neutral there, so `ub` keeps the floor where posterior forks
  expose small one-sided gains that `d2` takes and that pay off later (DIAGNOSTICS 23). `ub` is
  therefore no upper bound for this search, and D5's fork-limited reading is not determinable
  here. The posterior resolved every decision (16 / 16, 0 unresolved). For M4: a teacher exists
  in D5's sense on 12-producer mined worlds; what limits it (candidates, depth, the myopic
  window, forks) is open and needs a discriminating check first. ≈ 3.1 vCPU-h billed; M3 ≈ 25.0 of 40
  (≈ 27.8 upper).

### Which role to train first (PoC-C)

- **EXP-0054 — PoC-C. The orderer: swapping it for the teacher closes the whole gap, swapping
  the producer 12%.** On the 3 shocked world-episodes of PoC-A's sample as run (D6: 12-0060
  hard, 12-0111 and 12-0344 open, burst demand + `shocks-i`, one episode each), the portable
  stack S delivers 2,440 units (26%) fewer than the teacher stack T (`entity_planner` + `d2`).
  Swapping only the orderer for `d2` (A, the search planning with the portable producer) closes
  c_O = 1.02 of that gap; swapping only the producer for `entity_planner` (B) closes c_P = 0.12;
  the difference 0.90 is far outside D6's 0.15 tie band, every world reads the same way and
  A − B clears the one-episode noise floor (3σ_ep = 164.3 units) on all three, so by D6's rule
  **M4 trains the ordering role first** (not a tie; the choice does not go to the user). The
  secondary readings mostly sit inside that floor: A ≈ T (c_O ≈ 1), and the producer swap and
  the interaction (−344 summed) are distinguishable from zero only on 12-0111. Against
  EXP-0053's same-digest `round_robin` rows, 72% of the gap is the trained orderer trailing plain
  whole-order rotation under `entity_planner` (by 274–891 units per world, above the floor on
  all three), 16% is the search's gain over that floor and 12% the producer. Why the trained
  orderer trails rotation is not diagnosed: it is DIAGNOSTICS 19's symptom, and EXP-0053's traces
  fit both splitting (f) and less receiver rotation (b); the discriminating check (the trained
  orderer forced whole against itself and `round_robin` on these worlds, a new router first)
  decides how M4 trains the orderer, including whether `d2` labels are the source. T had to be rerun (task
  8.1 changed the search worker, so the teacher-path fingerprint differs) and reproduced EXP-0053
  exactly, units and search counts. Limits: the producer reference is hand-written, not a
  teacher; 3 worlds, one episode each, 12 producers only. ≈ 2.6 vCPU-h billed; M3 ≈ 27.6 of 40
  (≈ 30.4 upper).

### Why the trained orderer trails rotation (DIAGNOSTICS 19 split check)

- **EXP-0056 — split check. Joint: neither whole routing nor `round_robin`-like receivers
  alone recovers the trained orderer's loss to `round_robin`; both together do.** On PoC-C's 3
  shocked burst world-episodes (D13), with `entity_planner`, the trained orderer (TR) trails
  `round_robin` (RR) by 274 / 891 / 589 units, reproduced exactly from EXP-0053. A 2 × 2 over the
  same scorer separates its split rule from its receiver rule: TW sends each order whole to the
  scorer's top producer, RS keeps the scorer's split sizes but hands them out in
  `round_robin`'s rotation. Removing splitting alone (TW − TR) recovers −0.48 / 0.61 / 0.34 of
  the gap, changing receivers alone (RS − TR) −0.02 / 0.23 / 0.09; neither reaches D13's 2/3 on
  any world, so the pre-registered reading is **`joint`** on 3 of 3. Each change pays mostly
  once the other is made (RR − RS = 0.86 and RR − TW = 0.65 of the summed gap; interaction
  +411 / +145 / +335, above the 164.3 floor on 2 worlds, but 12-0060's also carries TW's failure
  on producers' own purchases there, investment rejection 0.56 and mean capacity 194.7 against
  227.9–242.3, so the clean above-floor complement evidence is 12-0344 alone). The traces describe it (not a causal
  test): the scorer sends 98–99% of a product's concurrent orders to one producer, which
  brings displaced bids and expiries with inputs in stock; its splits move part of that load
  elsewhere, so going whole under the same picks adds displacement, while under rotation the
  splits mostly waste capacity on orders that do not complete. Limits (D13): an outside cause
  is undetectable, `joint` is the remainder (the interaction's sign carries the complement
  claim), the receiver factor covers spread, rotation and which producers alike, and the split
  factor is the whole-routing rule, not the mechanism; both factors also change how producers'
  own purchases are routed. For M4 this resolves DIAGNOSTICS 19's EXP-0054 note: on these 3
  shocked burst-demand 12-producer worlds (one episode each) the cheapest rule changes that
  close the gap are whole orders plus `round_robin`-like receivers together, so M4's orderer
  needs both abilities available (route whole, vary receivers); which receiver property
  matters (spread, rotation, which producers) is open. ≈ 0.1 vCPU-h
  billed; M3 ≈ 27.9 of 40 (≈ 30.7 upper).

### Deployed-path cost (PoC-B)

- **EXP-0055 — PoC-B. No stage of the deployed path is superlinear up to 42 producers.** The
  portable stack (EXP-0035 producer + EXP-0012 orderer) was timed per stage (`obs`, `forward`,
  `decode`, `domain`, `harness`) on calm `sparse_wide` worlds along three separate axes
  (producers 12 / 24 / 42; fanout 2 / 4 / 7 / 14 at 42; consumers × 1 / 2 / 4 at 42, fanout 4),
  3 world seeds × 3 repeats, horizon 20. Against D7's rule (a per-decision slope > 1.1 on the
  fanout or the consumer axis is a "Superlinear stage"), nothing is flagged in any measure:
  per orderer decision the cost is flat in fanout (slope 0.03, ≈ 280 µs), per producer decision
  it grows 0.48 (399 → 1,016 µs; its `forward` 0.54 is the run's largest flagged-axis slope,
  0.52–0.56 under per-repeat / min-max refits; why it grows is not profiled), and every
  consumer-axis per-decision slope is ≤ 0.25. Observation build and network forward are ≈ 80%
  of the time; the simulation is 1.5–3.5%. On producers at fixed fanout the orderer decision
  grows with slope 0.34 (`obs` 0.52), not the ≈ 1 that every stream rebuilding every producer's
  rows would give, so the DIAGNOSTICS 17 blow-up has not come back (per cycle 1.24; DIAGNOSTICS
  17's pre-fix ≈ 2.2 is context only, not like-for-like: different subject, range and host). The
  bounded per-decision cost rule holds at the 12 → 42 target, so the D2
  refactor (eligible-only rows) is not needed for cost there; it would matter only if economies
  above 42 return (capped by the user, 2026-10-28). A horizon-100 portable episode at 42 producers
  costs ≈ 5–19 pod s, so M4/M5's cost will be the teacher's, not the deployed path's. Fresh
  4 vCPU pod (no 8 vCPU secure capacity), ≈ 0.23 vCPU-h; M3 ≈ 27.8 of 40 (≈ 30.6 upper).

### M3 exit summary (2026-10-29)

**What M3 asked, and what it found, in plain English.** M3 set out with five questions. Is the
development bar a fair one, given that the `random` routing baseline sets it on most episodes?
Where, in a much wider space of worlds, can a better policy than the best simple rule be reached
at all? Can an expensive lookahead teacher find it? Which of the two trained roles should M4
improve first? Does the deployed agent stay cheap as the economy grows to 42 producers? Two
follow-up diagnostics joined on the way: the deciding check (answer 3) and the split check
(answer 6). Terms used below: *fanout* fN = N possible makers (producers allowed to make it) per
product, so f14 = 14 makers and *dense* = every producer of a layer makes every product of that
layer; `entity_planner` = the best hand-written producer policy; `d2` = the PoC-A teacher, a
depth-2 lookahead search over orderer actions. The answers, in order:

1. **Why `random` sets the bar (EXP-0048–0050).** Not because it is random. It sends each order
   whole to one producer, and it varies which producer from one cycle to the next. A
   deterministic rule that does both, `round_robin`, recovers at least 1.6× random's edge in
   every cell random dominated and beats it on all 104 of those episodes. The hand-written roster
   rules lose because they split orders (a split order completes only if every part does) and
   keep sending to the same producer. Reading the producers' spare capacity does not help: it
   almost never limits an order, and following it removes the variation over time. Routing
   matters more as each product gets more possible makers: at 42 producers `round_robin`'s lead
   over the best roster rule grows from +116 / +150 units per episode (calm / shocked) at f2 to
   +335 / +421 at f7. The trained portable orderer is the strongest router with many makers
   (+153 / +151 over `round_robin` at f14) but trails `round_robin` at f2 (−28.3 and −14.2 units
   on registry v2's shocked worlds), the gate's setting.
2. **Where the headroom is (EXP-0051, EXP-0052, tasks 4.7 and 5.3).** The *atlas bar* is the
   best blind or hand-written rule on a world; the *ceiling* is an analytic upper bound on the
   consumer units any policy could deliver there; the *noise floor* is how large a gain could be
   luck; a *reach arm* is a cheap informed policy (input-aware routers and the trained orderer).
   A world is *hard* when a reach arm beats the bar by more than the noise floor, *open* when no
   cheap arm does but the ceiling leaves room above the bar, *saturated* when the bar nearly
   fills demand or the ceiling. Saturation is rare: 21 of 640 screened worlds, 10 in the
   low-tightness, small-order corner where registry v2's worlds live and 11 over-demanded worlds (tightness ρ = demand against starting throughput; ρ up to 14) where the bar already delivers ≥ 97% of what the ceiling allows. The screen's
   first count of hard worlds was too high, because its noise floor was borrowed from
   easy-corner worlds whose replicate spread is 18–35 times smaller than the atlas worlds' own
   (DIAGNOSTICS 21, the borrowed-floor lesson: a stage with its own spread decides). On fresh
   seeds with its own spreads the confirm kept 4 of 48 selected hard worlds at 12 producers and
   10 of 24 at 42 (atlas v1; the selected worlds are split train 60 / validation 16 / held-out 16
   / held-out-region 4: PoC-A samples from train only, no M3 choice reads held-out, and
   held-out-region is every selected 42-producer regime-switch world). That pooled floor was in turn set by
   a few wildly swinging worlds, and one world was hard only because its bar arm died. On the
   user's "fix floor, then sample", task 5.3 switched to a median-based spread and a dead-arm
   collapse rule and reclassified the recorded rows offline (atlas v2; the median floor falls
   from 397 to 145 units at 12 producers and from 577 to 349 at 42): hard 11 / open 49 /
   collapse 4 at 12 producers and hard 13 / open 17 / collapse 2 at 42. By rate, headroom is
   denser and larger at 42 producers (13 of 32 selected worlds; 11 f14, 1 f7, 1 dense; median
   +16% of the bar under atlas v1) than at 12 (11 of 64; 6 dense and 5 f4, none at f2; gains
   5–22% of the bar, one at 83%, 12-0273); the addendum notes the earlier "isolated at 12"
   reading came from the floor. The visible cheap lever is input-aware routing, mostly whole
   (`makeable_weighted_whole`). Most worlds are *open*: the bar fills about 46% of orders and the
   ceiling leaves about half the room. Task 4.7's input-output ceiling (one linear program of the
   whole economy) did not shrink that room: it equals scheduled demand on 601 of 648
   world-episodes and is never below 0.913 of it, while no played row exceeds it (0 of 7,776).
   So the open room is either a limit the program leaves out (input lead time, the investment
   fund, inventory limits) or a matter of how the economy is run; the bound cannot tell which.
3. **The deciding check (follow-up to EXP-0050's open question: why the trained orderer's split
   orders complete).** Read on the hard worlds with 4 or more makers, none of its pre-registered
   branches reaches 2/3: input-aware weighting, splitting costs and scorer beyond its target hold
   on 4 / 8 / 2 of 14 worlds under atlas v1 and 5 / 24, 15 / 24, 7 / 24 under atlas v2.
   Input-aware routers do cut the share of expired consumer reservations whose producer lacked
   inputs, from ≈ 0.89 to 0.71–0.73. The cause stays undiagnosed.
4. **The teacher on mined worlds (PoC-A, EXP-0053).** `d2` starts from `round_robin` and, where
   shocks are hidden, plays its lookahead on forks sampled from the posterior (the shock states
   consistent with what the agents have observed). It never falls below the bar (+7 to +203
   units) on its mined sample, 8 world-episodes at 12 producers. On open worlds it beats the bar
   by more than the noise floor on 2 of 4 (12-0344, 12-0308), M4's teacher-label candidates,
   but the call is thin: the margins over the matching one-episode floor are +38.7 and +16.7
   units, 2 of 4 is the minimum for D5's "at least half", each world rests on one episode, and
   the search's own sampling variation is in no floor, so one world falling inside noise on a
   second seed would flip the reading. It closes only 0.1–3.3% of the open worlds' room, and
   whether that room is reachable at all is unproven. On hard worlds it ties or trails the best
   cheap informed router. Its clairvoyant variant `ub` (the same search on the true future)
   scores 1–99 units *below* it on all 5 worlds where it ran: the search scores candidates over
   a two-cycle window, more decisions tie on the true future, and ties keep the floor. So `ub` is
   not an upper bound for this search (DIAGNOSTICS 23). A safe but weak teacher; what limits it
   (candidates, depth, the two-cycle window, forks) is open.
5. **Which role first (PoC-C, EXP-0054).** On the 3 shocked mined worlds the deployed portable
   stack S trails the teacher stack T (`entity_planner` + `d2`) by 2,440 units. Swapping only the
   orderer for the teacher (stack A) closes c_O = 1.023 of that gap; swapping only the producer for
   `entity_planner` closes c_P = 0.118. M4 trains the ordering role first. Caveats: c_O above 1
   is not an overshoot (A − T is inside the floor on every world, so c_O ≈ 1); the producer swap
   and the interaction clear the floor only on 12-0111; c_P measures only the distance to the
   hand-written `entity_planner`, not to a producer teacher; the sample is three shocked
   12-producer worlds, one episode each. Against EXP-0053's same-digest `round_robin` rows
   (cross-run arithmetic, under `entity_planner`), 72% of the gap is the trained orderer
   trailing plain `round_robin` (by 274–891 units per world), 16% the search's gain over that
   floor and 12% the producer.
6. **Why the trained orderer trails `round_robin` (follow-up, EXP-0056).** A 2 × 2 on the same
   scorer: sending its orders whole (TW) recovers −0.48 / 0.61 / 0.34 of the per-world gap,
   handing its split parts out in `round_robin`'s rotation (RS) −0.02 / 0.23 / 0.09; neither
   reaches the pre-registered 2/3 on any world, and `round_robin` (both changes) closes it.
   Reading `joint` on 3 of 3 (D13's name for "no single change, both together"). Single changes do help on some worlds (on 12-0111 TW +544 and RS
   +202 units, both above the 164.3 floor), just not enough. Limits: `joint` is the remainder
   branch by construction, and only the interaction speaks to the two changes being complements
   (positive on 3 worlds, above the floor on 2, clean of TW's investment failure only on 12-0344,
   +335); the receiver factor covers spread across concurrent orders, rotation over time and
   which producers alike, so which property matters is open; the traces (the scorer sends nearly
   all of a product's concurrent orders to one producer, concurrent top share 0.98–0.99) are a
   description, not a causal test; three shocked burst-demand 12-producer worlds, one episode
   each. For M4, on these worlds: the orderer needs both abilities available, route an order
   whole and vary its receivers (which property is open).
7. **Deployed-path cost (PoC-B, EXP-0055).** Up to 42 producers no stage of a deployed decision
   is superlinear: the orderer decision is flat in the number of makers (slope 0.03, 268 → 285
   µs), the producer decision grows with slope 0.48, and every per-decision consumer-axis slope
   is ≤ 0.25, against the 1.1 flag. Per cycle, cost grows with slope 1.24 on producers (reported,
   not flagged: more producers mean more decisions per cycle). A 100-cycle episode at 42
   producers costs 5–19 pod-seconds, so M4/M5's cost will be the teacher's, not the deployed
   path's.

**Verdict lines** (each quoted from its `RESULT.md`):

| EXP | Verdict line |
|---|---|
| 0048 | "Verdict: diagnosed, two factors." |
| 0049 | "Not the three rules tested, on these worlds, and the reason is diagnosed." / "Partly, and without randomness." |
| 0050 | "Yes, routing matters much more with more makers, mostly because the hand-written rules break down." |
| 0051 | "Measured headroom is narrower than the screen's labels" |
| 0052 | "Confirmed headroom is a 42-producer, wide-choice (f14) phenomenon"; task 5.3 addendum: hard 11 / open 49 / collapse 4 (12), hard 13 / open 17 / collapse 2 (42) |
| 0053 | "Not an acceptance read"; "open — search headroom on 2 of 4" |
| 0054 | "D6 reading: **orderer**" |
| 0055 | "Not an acceptance read; no stage flagged." |
| 0056 | "Reading: `joint` (3 of 3 worlds)." |

**Pod spend.** Billed vCPU-h per record: EXP-0048 4.4, EXP-0049 2.5, EXP-0050 3.9, EXP-0051 7.3,
EXP-0052 3.8, EXP-0053 3.1, EXP-0054 2.6, EXP-0055 0.23, EXP-0056 0.1: **≈ 27.9 vCPU-h** of the
40 vCPU-h M3 budget; ≈ 30.7 if the failed 16 vCPU pod before EXP-0052 (≈ 2.8 vCPU-h-equivalent)
was billed, which is not confirmed. On 2026-10-29, after ≈ 27.8 vCPU-h (≈ 28, before EXP-0056),
the user reset the M3 budget counter to a fresh 40; against it M3 used ≈ 0.1 (recorded in
EXP-0056's RESULT.md and `sizing.md` §EXP-0056).

**The user's decisions during M3.**
- 2026-10-28: after EXP-0048, two follow-up questions (can an informed rule spread whole orders
  better; did the trained orderer learn random's trick), which became EXP-0049.
- 2026-10-28: after EXP-0049, "we have only 2 factories to choose from — increase the number"
  (EXP-0050).
- 2026-10-28: replace "PoC-A on the gate worlds" with the headroom atlas (option a, design
  D10–D12).
- 2026-10-28: PoC-B capped at 42 producers; no larger economy anywhere in M3.
- 2026-10-29: experiments with a hard stop ≤ 40 vCPU-h launch without asking (per run; the
  milestone budget still binds).
- 2026-10-29: secure pods only, never community cloud; the largest secure CPU shape first.
- 2026-10-29: the input-output ceiling (task 4.7).
- 2026-10-29: "fix floor, then sample" (task 5.3: robust floor, dead-arm rule, atlas v2 before
  PoC-A).
- 2026-10-29: add the DIAGNOSTICS 19 split check to M3 before this summary (design D13, tasks
  11.2 / 11.3, EXP-0056).
- 2026-10-29: M3 budget counter reset (above).

**Decisions still with the user.**
- **Roster v3** (design D3): either add `round_robin` (and `even_split_rotating`) as roster
  members under new names, through a roster v3 draft and a baseline-only re-screen (≈ 4 vCPU-h)
  that raises the gate's hindsight baseline, or keep roster v2 and its bar unchanged.
- **Atlas worlds or families in a gate registry** (design D12), and which regions: the evidence
  points at the 42-producer wide-choice hard worlds (f14); the 12-producer dense / f4 hard
  worlds are a smaller second region; or none.
- **A 42-producer teacher read** (PoC-A / PoC-C at 42 producers; design D5, D8): its spend.
- **How M4 trains the orderer, given EXP-0056** (scoped to its three worlds): on those worlds the orderer needed both abilities, route whole
  and vary receivers (which property is open). Options for the
  label source: diagnose what limits `d2` first (root-cause rule), `d2` labels on its two thin
  open candidate worlds, or `round_robin`-like targets.

**Open, undiagnosed** (the root-cause rule asks for these before M4 designs training on them):
what limits `d2` (candidates, depth, the two-cycle window, forks; EXP-0053); which receiver
property matters (spread, rotation, which producers; EXP-0056 limit (ii)); why the trained
orderer's split orders complete (the deciding check, answer 3).

Housekeeping left to this change: amend `establish-project-baseline` D4's "up to 1200
producers" in a separate change; sync the specs and archive `add-m3-development-audit`. Branch
`new-model` is ahead of `origin`; pushing is a human gate.

## 14. M4: the ordering ladder

M3 picked the ordering role for M4 (EXP-0054: swapping the orderer closes c_O = 1.02 of the
deployed stack's gap to the teacher stack, the producer swap 0.12) and showed why the deployed
orderer trails plain whole-order rotation (EXP-0056, `joint`): its learned part only ranks
producers per (source, product) stream, and fixed code turns that ranking into routing — a
softmax, a largest-remainder split, one score row tiled over every order — so 98–99% of a
product's concurrent orders lead to one producer, and it was trained by regression onto a formula
(log `makeable_qty_now`), never on outcomes. On 2026-10-30 the user chose a *gated ladder* for
the role (OpenSpec change `add-m4-orderer-redesign`): step 1, a decoder check that keeps the
EXP-0012 scores and only changes the decode, with no training; step 2, a per-order portable
policy with a choice decode, agent-local history and outcome training, licensed only by step 1;
step 3, a per-order GNN router, only if step 2 plateaus (postponed by the user). Orderers decide
only from earlier information and their own history (ADR-0058): they never see other agents'
same-cycle bids, and diversity across agents has to come from agent-local history plus per-order
sampling. Pre-pod checks (tasks 1.2 / 1.3) predicted step 1 offline (`decoder`, with
`makeable_weighted_whole` standing in for the sampled decode) and found the concentration is
across agents (≈ 1.1 orders per agent turn), so own-turn features cannot fix it.

### Is the decode the bottleneck? (step 1)

- **EXP-0057 — decoder check. `decoder_partial`: sampling one producer per order from the same
  scores and routing it whole wins back ≈ 70% of the gap to `round_robin`; the scores carry
  their target (`faithful`); agent histories differ only borderline (`history_flat`).** On the 23
  loaded atlas v2 train worlds at 12 producers (ρ > 0.28, not `collapse`; 14 more at 42
  producers reported only), with `entity_planner`, the trained orderer TR trails `round_robin` RR
  above the floor on 17 (*gap worlds*). TS — the same scores, one producer drawn per order from
  softmax(score), the order whole — recovers rec_w = (TS − TR) / (RR − TR) ≥ 2/3 on 11 of them,
  one short of the pre-registered `decoder` (median 0.704, pooled 0.70; the six partial worlds
  at 0.48–0.63). The licence is step 2, with the unexplained ≈ 0.30 recorded: ≈ 0.19 is the
  scores falling short of their own target (MWWk, the keyed sampler weighted by
  `makeable_qty_now`, recovers 0.89) and ≈ 0.11 is `round_robin` still beating that target rule.
  Task 1.2's prediction (`decoder`, MWW 16 / 17, median 0.908, reproduced exactly here) missed by
  one step, right at its stated flip line (TS at 0.77 of MWW's gain against ≈ 0.78). Fidelity:
  TS is within the floor of MWWk on 17 of 23 worlds, below on 6, above on none, so where the
  scores differ from their target they are worse, not better. Going whole without sampling (TW,
  argmax) recovers only 0.29 and causes all 4 deaths of the run: sampling, not just whole
  routing, is what spreads concurrent orders (concurrent top share TR 0.98, TW 0.99, TS 0.84,
  MWWk 0.73, RR 0.63). Dispersion, D5's premise for agent-local history: completion histories
  differ on every world, but the routed-share measure clears 0.10 on 15 of 23 (16 needed), with
  5 worlds within ±0.02 of the line; the three alternative share measures read 14 / 11 / 10, so
  `history_flat` under every definition; under MWW, MWWk or RR the same rule would pass 16. At 42
  producers (reported): also `decoder_partial`, but `fidelity_loss` (TS below MWWk on 8 of 14,
  MWWk recovering 1.08 of the gap), so at that size the scores themselves leave a large share.
  Reproduction 293 / 293 rows against EXP-0052 / EXP-0056, 0 contract failures. ≈ 1.4 vCPU-h
  billed (tranche A ≈ 1.4 of 100). Per D3, `history_flat` goes to the user before group 4.

### Does whole routing need a split? (split-need re-test)

- **EXP-0066 — split-need re-test. `whole_suffices`: orders that only a split could have saved
  are ≈ 1% of filled consumer units or less at both sizes, so step 2 stays whole-only.** Step 2
  sends every order whole to one producer, and the user asked whether that leaves a built-in
  ceiling on orders too big for any single producer. Whole routing loses consumer orders to
  `no_fit` (the whole bundle did not fit the chosen producer's remaining capacity): in EXP-0057
  ≈ 252 / 901 units per episode at 12 / 42 producers under TS and 306 / 847 under MWWk. Each lost unit is classified at its last
  bid's auction as *choice-fixable* (another eligible producer's leftover held the whole
  sub-order), *split-needed* (only the eligible producers' leftovers together did) or
  *unfillable* (not even together), with the *joint* count (a cycle's lost bids claim the
  leftovers once, in price order) as the yardstick and each run's completed / accepted consumer
  bid ratio as a crude completion correction. Task 4.4's first pass fired its rule on a sample
  that held only 13.7% / 0.1% of TS's `no_fit` loss, so the user chose a fair re-test over every
  EXP-0057 world-episode (71) with MWWk deciding and TS reported, R = 2, the reading fixed
  before the run. MWWk's corrected split-needed share is 0.55% at 12 and 1.07% at 42 (TS 0.35% /
  0.65%) against the 5% line; even uncorrected the joint shares are 1.95% / 3.42%, and only the
  loosest count (per order, uncorrected) crosses 5%, at 42 (5.72%). Most `no_fit` loss is
  unfillable in its cycle (60% / 44% of MWWk's), and choice-fixable units exceed split-needed
  ones at both sizes under both arms. The split-needed loss is concentrated: corrected ≥ 5% on
  one world per size under both arms (12-0230 16.0%, 42-0076 13.4% MWWk). The joint count is
  much stricter than the per-order one on overloaded worlds (12-0352 MWWk r0: split-needed 103
  vs 865, unfillable 3,072 vs 773), because the per-order count lets every lost order reuse the
  same spare units. All 284 rows equal their EXP-0057 rows (the observer is neutral) and the
  classes sum to the traced loss in every row. ≈ 1.7 vCPU-h billed (tranche A ≈ 3.1 of 100).
  New DIAGNOSTICS entry 24.

### Does water filling beat rotation? (uTWF)

- **EXP-0067 — uTWF router. `utwf_not_better`: the paper's unsplittable Tidal Water Filling
  ties `round_robin` at 12 producers, and the water-filling branch closes.**
  - **The problem.** Many ordering agents route the same product from the same start-of-cycle
    snapshot, without seeing each other's choices (ADR-0058). Picking the best-looking producer
    herds: the trained orderer's concurrent top share is 0.98. Drawing in proportion to spare
    capacity (MWWk) only partly avoids it (0.72–0.74).
  - **The method.** The distributed-dispatching answer, Tidal Water Filling (Goren / Vargaftik
    / Moses, DISC 2020), randomises each dispatcher so that their expected work together levels
    the servers. Its unsplittable variant (uTWF, Definition 2, Eq. (29)) was implemented
    paper-faithfully from local information only:
    - each agent's own order quantity;
    - the product's configured stream count;
    - the producers' `makeable_qty_now` as queues;
    - one keyed draw per agent and product.

    This was the user's "paper-faithful only" decision, which replaced an exact-demand variant
    before any data.
  - **12 producers.** uTWF ties RR on EXP-0057's 23 loaded worlds: −0.3 units against a mean
    floor of 166.5.
    - It sits above MWWk without clearing the floor: +58.5 against 202.0, beyond it on 5 worlds of
      mixed kinds (three dense at ρ 0.6–4.5, two `sparse_f4` at ρ 0.3 and 1.0), below on none.
    - It loses to RR beyond the floor on 3 of 23 worlds (two two-maker worlds and the most
      loaded one, 12-0352), exactly the cap.
    - Its routing pattern is close to MWWk's: concurrent top share 0.69–0.70, against RR's
      0.62–0.63.
  - **42 producers (reported).** +342.7 over RR, the largest gain over RR of any arm on those 14
    worlds, but only 24 above MWWk and below the 483.1 floor.
  - **Consequence, as pre-registered.** Recorded; step 2 unchanged (the EXP-0012 scores stay the
    frozen base); uTWF does not enter roster v3.
  - **Validity.** All 71 RR replays equal EXP-0057's rows; 0 contract failures, 0 deaths.
    ≈ 2.0 vCPU-h billed (tranche A ≈ 5.1 of 100).
  - The idle-stream inflation of the assumed load (M·a) is recorded as an untested hypothesis,
    not a diagnosed cause.

### Does one ES generation carry a direction? (bar + gradient probe)

- **EXP-0058 — bar precompute and gradient-signal probe. The bar is complete; the probe reads
  `no_signal`, so step 2 stops for a diagnosis.**
  - **What it is.** Step 2 trains a small correction on the trained orderer's scores with
    evolution strategies: perturbed copies are ranked by fitness against a precomputed training
    bar. Before the ES pilot, a probe checks whether one generation's gradient estimate points
    the same way on two disjoint minibatches of 6 world-episodes (cosine ≥ 0.3 `signal`, 0.1–0.3
    `weak`, < 0.1 or undefined `no_signal`).
  - **The bar.** 81 candidates were screened (12 dropped for ρ before play) and 69 played (5
    dropped for a bar-arm death), leaving 64 loaded training worlds and 128 world-episodes, with
    no A0 death and no replacement. Mean bar 2,057.4; normaliser `2d574ec8a3df…`, no clip flag. A0 itself runs down
    on 78% and starves a consumer on 98% of the world-episodes. That is why disqualification is
    relative to A0.
  - **The probe.** A1's cosine is −0.07; A2's is undefined, because its first-minibatch estimate
    is exactly zero.
    - Nearly every perturbed member was disqualified for a run-down or starvation that A0 did not
      show: 37 of 48 for A1 and 42 of 48 for A2, all 24 in A2's first minibatch. That ties most
      ranks.
    - The flags cluster on 6 of the 12 world-episodes.
    - The common random numbers work: the paired / unpaired variance ratio is 0.05 / 0.01.
  - **Not yet diagnosed.** Whether the relative rule fires on draw noise, the landscape is flat at
    the probe's step, or the worlds disagree is open. DIAGNOSTICS 25 (provisional) names the
    discriminating checks, the first of them offline on the recorded fitness.
  - **Consequence.** The pilot EXP-0059 does not launch.
  - **Cost.** ≈ 6.9 vCPU-h billed: the bar pod 6.04 and the probe pod 0.87; tranche A ≈ 12.0 of
    100. The bar pod idled to its hard stop while a between-steps check ran on the overloaded
    local box, so the probe ran on its own pod (DIAGNOSTICS 26).

### Why the probe found no direction (noise floor)

- **EXP-0068 — noise floor for EXP-0058's `no_signal`. Heterogeneous by the registered
  statistic, not robust to the reference estimate.**
  - **The question.** Task 6.1a had already shown, offline, that switching off the
    disqualification rule does not bring a gradient direction back (A1 cosine 0.03). Two causes
    were left: perturbations too small to beat draw noise ("flat"), or effects that depend on the
    worlds ("heterogeneous").
  - **The run.** A0 was replayed on the probe's 12 world-episodes under 4 fresh random-draw keys,
    which measures how much draw noise alone moves a world-episode's fitness.
  - **Check 3, against that noise (√2 × A0's re-keying spread).** The registered one-sided rule
    reads A1's median ratio over its 24 minibatch-level perturbation pairs. It is **1.76**: the
    pairs change minibatch fitness by a median of 0.019 of the bar, while re-keying moves it by an
    SD of only 0.007–0.008.
    - With the pairs' signs agreeing across the two minibatches no better than chance (6.1a),
      the registered rule reads **heterogeneous**.
    - **Not robust (review round 1).** That re-keying SD came from only 5 replicates of the
      minibatch mean (4 df).
      - Built instead from the per-world-episode spreads (each world-episode has its own key; 24
        df), it is about twice as large: 0.018 / 0.013.
      - Against it, the same rule reads inconclusive: A1 0.85, A2 0.94.
      - The per-world ratios (0.68 / 0.81) and the within-minibatch coherence of the pair
        differences (about that of noise) agree.
      - So whether the perturbations act above draw noise at all, i.e. heterogeneous vs flat at
        σ, is open. The registered reading stands as registered.
  - **Check 2.** The relative disqualification rule fires on draw noise alone. A re-keyed A0 is
    "disqualified" against itself on 16 of 48 episodes (33%). The flags fall on the 5
    world-episodes where the probe's members drew run-down or starvation flags. The sixth,
    12-0155, where the members died, shows none.
  - **Validity and cost.** A0 at the original key reproduces the bar on all 12 world-episodes;
    0 contract failures; the offline recompute matches. ≈ 0.23 vCPU-h billed (tranche A ≈ 12.2
    of 100).
  - **Next.** The supervisor takes the fork to the user (for example the minibatch size or
    sampling, and separately the rule's noise firing); 6.2 stays gated.
    - The user chose "Bigger batches + fix rule" (task 6.1d: minibatch 24, noise margin,
      pre-registration v2).
    - The sensitivity above bears on that choice. The minibatch-24 re-probe (EXP-0069) tests
      cross-minibatch agreement directly.

### Does a bigger batch or a bigger step find the direction? (v2 re-probe)

- **EXP-0069: re-probe under pre-registration v2. D7 `weak`; step reading `heterogeneity`.**
  - **The question.** EXP-0058's 6-world-episode batches found no direction. EXP-0068 left
    "heterogeneous" vs "flat at σ" open. The user chose bigger batches with a fixed rule
    (minibatch 24, a noise margin on disqualification) plus a second probe arm at twice the
    perturbation step (A1-S2), all pre-registered in v2 (task 6.1d).
  - **The run.** A1, A2 and A1-S2: 12 pairs each, scored on two disjoint sets of 24 training
    world-episodes from the recorded stream, with the same perturbation directions and draw keys
    for A1 and A1-S2.
  - **Reading.**
    - A1's cosine is **0.22**, so `weak`.
    - A1-S2's is **0.44**, so both steps find a direction and the registered table reads
      **`heterogeneity`**: minibatch 24 suffices, and the pilot runs at σ.
    - A2 is **−0.41**, so it trains at R = 2.
  - **Caveats (reported, never reading-changing).**
    - A1's direction leans on the disqualification ranking. With the rule off its cosine is
      0.058, and even with the margin 28 of 48 member scores are flagged, on a few worlds,
      mostly for starvation. The v1 rule would flag all 48.
    - A1-S2 does not lean on it (0.49 with the rule off), and reads about twice as strongly as
      A1. That is also what partial flatness at σ would look like; the registered table does not
      grade it.
  - **Validity and cost.** 0 contract failures; the reading and all 144 member scores
    recompute offline. ≈ 3.0 vCPU-h billed (tranche A ≈ 15.2 of 100; the 125 extension is now
    available).
  - **Next.** The supervisor decides the pilot (EXP-0059, task 6.2).

### Does the ES pilot clear its floor? (EXP-0059)

- **EXP-0059: ES pilot, A1 seed 0, 20 generations under pre-registration v2. `unresolved`.**
  - **The question.** After EXP-0069 licensed training (`weak`, `heterogeneity`), does a
    20-generation pilot beat its zero-residual start A0 on the fixed training-monitor set by more
    than the floor F_tr?
  - **The result.** On the monitor set the center rose from 1,949.9 consumer units (A0) to
    1,962.6 at generation 10 and 1,979.7 at generation 20. g_tr is **+29.8 (≈ 1.5%) against
    F_tr 54.75 (≈ 2.8%)**, so **`unresolved`**: diagnose, stop.
  - **Recorded, not deciding.**
    - The gain was still rising (+17.1 over the last 10 generations).
    - It is concentrated: 7 of 16 world-episodes are above A0 and 9 below, and two (+241, +284)
      carry the mean.
    - Training ran cleanly. The v2 noise margin left most members ranked (0–15 of 24
      disqualified per generation).
  - **What it opens.** DIAGNOSTICS 27 has three explanations: under-trained (more
    generations), an underpowered monitor set (a pre-registration change), or world-dependent
    trading (a strategy fork). Its offline checks decide among them.
  - **Cost.** cpu32 and cpu16 were refused for capacity; secure cpu8, ≈ 7.8 vCPU-h billed
    (tranche A ≈ 23.0 of 125).

### More generations (EXP-0060a)

- **EXP-0060a: A1 seed 0 resumed to generation 40. The training gain clears its floor.**
  - **Why.** DIAGNOSTICS 27's offline checks on the pilot found losses shrinking and gains
    growing (under-trained) on a monitor set that needs about a 2.8% gain to resolve. The
    supervisor therefore continued the same training (task 7.1).
  - **Result.** On the training-monitor set the center rose to 2,006.7 at generation 30 and
    2,023.1 at generation 40, against A0's 1,949.9. g_tr is **+73.2 > F_tr 54.75**.
  - **The gain broadened:** 10 of 16 world-episodes are above A0, the summed losses fell to
    −118, and the median moved to about +13. It was still rising (+16.4 over the last 10).
  - **What it means.** DIAGNOSTICS 27 is diagnosed as under-trained. Whether the gain holds on
    unseen validation worlds is the seed-0 read's question (7.3), after A2 (7.2).
  - **Cost.** cpu32, ≈ 11.0 vCPU-h (tranche A ≈ 34.0 of 125).
- **EXP-0060b: A2-R2 seed 0, 40 generations from scratch. Also clears the training floor.**
  - A2 at rank 2, per EXP-0069's rule, gained +13.1 / +11.1 / +55.7 / **+83.7** over A0 on the
    monitor set at generations 10–40 (F_tr 54.75). That is broader than A1 at generation 40:
    12 of 16 world-episodes up, losses −94.5, median about +54.
  - It was still rising (+28.0 over the last 10). Both seed-0 arms now go to the validation read
    (7.3). Cost ≈ 17.1 vCPU-h (tranche A ≈ 51.1 of 125).

### The seed-0 validation read (EXP-0060 val-seed0)

- **`plateau`: the trained per-order router learns, but only to the level of the simple rules.**
  - On the 9 loaded 12-producer validation worlds (8 episodes), the selected A1 beats its start
    A0 by +68.7 consumer units (floor 37.7), about what it gained in training (+73.2). It
    generalises.
  - But it only ties round robin (+26.0, inside the floor) and stays below MWW, the strongest
    simple rule (−59.0, beyond the floor). It is far above the old trained orderer (+614).
  - A2-R2 is no better than A1 (−14.1, inside the floor), and the agent-local history adds
    nothing measurable (`history_inert`). `herding` is flagged.
- **What it licenses.** The registered next step is seed 1 for A1 (7.4) and the final read
  (7.5). A final `plateau` asks the user to release tranche B1, the relational (GNN-gate) check.
  Cost ≈ 3.5 vCPU-h (tranche A ≈ 54.6 of 125).
- **EXP-0060d: A1 seed 1, 40 generations. The learning repeats.** The gain over A0 on the
  training-monitor set reached +68.0 at generation 40 (seed 0: +73.2). Unlike seed 0, it
  flattened over the last 10 generations (+2.3). Cost ≈ 17.9 vCPU-h on cpu16 (tranche A ≈ 72.5
  of 125). The final read (7.5) combines both seeds.

### The final read: step 2 ends at `plateau` (EXP-0060 final)

- **The seed-combined read is `plateau`.** Seed 1 of A1 confirms seed 0.
  - On validation it beats A0 by +45.3 (floor 30.0), ties round robin (+2.5) and stays below MWW
    (−82.5, beyond the floor).
  - Its training gain had levelled off (+2.3 over the last 10 generations), so the run is not
    `budget_limited`.
  - `herding` and `history_inert` hold on both seeds.
- **What step 2 established.** Outcome-trained ES on a whole-order, per-order residual over the
  trained scores improves real outcomes and generalises to unseen worlds, by about +45 to +70
  consumer units over its start. But it plateaus at the level of the simple rules: level with
  round robin, below makeable-weighted whole routing.
- **The registered next step** is the step-3 gate: the relational check (A2+R), tranche B1, which
  the user releases. Tranche A billed ≈ 74.0 of 125.

### Re-based on MWW (EXP-0070)

- **EXP-0070: the learned correction on top of MWW does not clear its floor. Stopped before the
  read.**
  - **The question.** After EXP-0060's `plateau`, the user chose to restart the per-order
    correction from MWW's keyed choice (MWWk), the strongest simple rule, instead of the weak
    trained-orderer base (pre-registration v3).
  - **The result.**
    - A new bar was computed with A0 = MWWk.
    - A1 seed 0 trained for 40 generations, but beat its MWWk start on the training monitor by
      only +20.0 / +12.3 / +4.4 / **+25.8** at generations 10–40 (≈ 1.2%), against a floor
      that grew to **92.3** as the run's own spread rose.
    - By D7 any read is `unresolved`, so the validation read was not run.
    - Far more members were disqualified than before (median 11.5 of 24).
  - **What it opens.** DIAGNOSTICS 28 has three explanations: MWW near what a whole-order
    residual can reach, the old-base noise margin tying members against MWWk, or a real but
    tiny gain on an underpowered monitor. Its checks decide among them.
  - **Cost** ≈ 14.3 vCPU-h (tranche A ≈ 88.3 of 125).

### Step 2 closes (EXP-0058 → EXP-0071)

- **The margin re-measured on the MWW base (EXP-0071).**
  - Replaying MWWk at fresh random keys gave a disqualification margin about the size of the
    old one. It keeps MWWk's own noise flags at 4.7%.
  - But under it, EXP-0070's perturbed policies are still disqualified 542 times in 1,000
    (497 under the old margin). The penalties were real run-down / starvation, not noise.
  - The retrain was not run (user, "Close step 2 now").
- **M4 step 2, closing paragraph.**
  - **What was tried.** Step 2 asked whether a learned per-order router can beat the simple
    routing rules using only each ordering agent's local information. The router was a small
    correction trained by evolution strategies on whole-episode outcomes, on top of a frozen
    base choice.
    - From the trained-orderer base (TS): the gradient probe (EXP-0058, EXP-0068, EXP-0069),
      then the pilot and main runs (EXP-0059, EXP-0060).
    - From MWW, the strongest simple rule (EXP-0070, EXP-0071).
  - **What it found.**
    - From TS, the correction learns and generalises: +45 to +70 consumer units over its start
      on unseen validation worlds, on two seeds. But it only reaches round-robin level and stays
      below MWW (`plateau`).
    - Herding was flagged but is not the main gap. The weak base was.
    - Re-based on MWW, the correction finds no measurable improvement (+25.8 against a floor of
      92.3). Perturbing MWW's choices mostly makes run-down or starvation worse, which the
      registered guard rule correctly penalises.
  - **Diagnosed causes.**
    - DIAGNOSTICS 25: the first probe's failure was batch size (`heterogeneous`) and a
      noise-firing rule; both were fixed.
    - DIAGNOSTICS 27: the pilot was under-trained on an underpowered monitor; more generations
      fixed it.
    - DIAGNOSTICS 28: on MWW, real guard damage, not a mis-calibrated rule.
  - **What stays open.**
    - Whether MWW is near the ceiling for whole-order per-order routing, or whether only this
      residual class and step size cannot improve it, was not separately tested.
    - The step-3 relational / GNN checks (tranche B1) were not released.
    - Held-out confirmation and the per-order cost read (groups 8–9) were not reached.
  - **Cost.** Tranche A billed ≈ 88.8 of 125 vCPU-h.

### Is the order TTL the limit? (EXP-0073)
**Correction (2026-11-05):** the reservation lifetime stayed at 2 cycles (`RESERVATION_TTL`), so EXP-0073 did not test longer input waiting; its input-wait "scarcity" conclusion is untested and the sweep is re-run (7.16 / 7.17).

- **The question.** Most of MWW's lost consumer units are orders that expire while the producer
  waits for inputs. Would longer-lived orders be delivered (timing), or does the economy simply
  not make enough (scarcity)?
- **The run.** Task 7.12 made the TTL a world setting. `entity_planner` with MWWk or round-robin
  was replayed at TTL 2, 3 and 4 on EXP-0057's sample.
- **What it found.**
  - Units rise steadily with TTL: about +5% at TTL 3 and +8–9% at TTL 4, with no world worse
    beyond its floor.
  - Readings at 12 producers: round-robin `scarcity` at TTL 3 and `timing` at TTL 4; MWWk
    `scarcity`, then `mixed` (4 more episodes fail the run-down check).
  - Expired units barely fall, and input-wait expiries fall only 2–5%. The gain comes from
    orders that lost one auction (`no_fit`, `displaced`) winning a later one.
  - About three quarters of ordered units stay undelivered at every TTL.
- **What it means.**
  - The losses are mainly scarcity, with a small timing component that works through auction
    retries.
  - The TTL is not the lever for the orderer. Changing it is a world-design decision (a human
    gate).
  - The source of the input shortage is not diagnosed here.
- **Cost.** ≈ 1.4 vCPU-h; tranche A ≈ 90.2 of 125.

### Why are consumer units lost on the supply side? (EXP-0074)

- **The question.** The MWW + `entity_planner` stack reaches about half of the tightest atlas
  bound, and no simple orderer does better (notes/producer-eval.md step 1). Which producer
  failure loses the consumer orders?
- **The run.** A read-only observer (task 7.14) traced every lost consumer unit of `entity_planner`
  + MWWk on EXP-0057's sample, at TTL 2, to one cause.
- **What it found.**
  - About three quarters of the losses (74.6% at 12 producers, 79.5% at 42) are inputs that were
    ordered but did not arrive in time.
    - Either they came after the waiting reservation expired (≈ 32%), or the input order died
      upstream because the supplier's own reservation expired waiting for its inputs (≈ 30%).
  - Producers do order their inputs (0.5% never ordered), and upstream can make them (0.1%).
    Capacity and restoration are minor (5%).
- **What it means.** The producer decision to target is input buying, its lead time and timing.
  The losses chain through the supply network. EXP-0075 (task 7.17) tests whether a longer
  reservation lifetime lets those inputs arrive.
- **Cost.** ≈ 0.64 vCPU-h; tranche A ≈ 90.8 of 125.

### Does more time let the inputs arrive? (EXP-0075)

- **The question.** EXP-0073 extended the order TTL but left a producer's wait for inputs at 2
  cycles. Task 7.16 tied that wait to the TTL. The same sweep was re-run, now with the supply
  observer on.
- **What it found.**
  - Consumer units rise 14–24% at TTL 3–4, about three times EXP-0073's gain, with no world worse
    beyond its floor and no deaths.
  - Readings at 12 producers: round-robin `timing` at both TTLs. MWWk `mixed`: it gains, but a
    few more episodes fail the run-down check.
  - The recovered loss is mostly input orders that used to die upstream when the supplier's own
    wait expired; that class falls by about half at TTL 4. Inputs that arrive late outright fall
    only 7–10%.
  - About a quarter of the input-timing loss is recovered at TTL 4.
- **What it means.**
  - EXP-0073's "mostly scarcity" reading is superseded: the loss has a large timing part.
  - The remaining late-input loss is lead time no feasible wait covers. So buying inputs earlier
    stays the producer decision to target (EXP-0074).
  - Changing the TTL is the user's world-design decision.
- **Cost.** ≈ 6.9 vCPU-h, including 5.4 wasted on two pods that never got SSH; tranche A ≈ 97.7
  of 125.

### Can producers buy their inputs ahead? (EXP-0076)

- **The question.** Can a producer avoid late inputs at today's TTL by keeping k extra cycles of
  its own recent input use in stock? `entity_planner_buyahead` is `entity_planner` with only
  that change.
- **What it found.**
  - At 12 producers, k = 1 adds +217 (MWWk) / +224 (round-robin) consumer units per episode over
    `entity_planner`, beyond the noise floor (146.5) with both orderers. There are no deaths and
    no meaningful extra run-down: the registered reading is `buyahead_helps`.
  - k = 2 adds +27–28%, more than EXP-0075's longer TTL did. The same holds at 42 producers.
  - The gain comes from input orders that used to die upstream (−14% / −33%): intermediate
    suppliers now hold their inputs.
  - Late inputs at the final assembler are unchanged.
  - The cost is +18% / +37% held stock and slightly more investment rejections.
- **What it means.**
  - Input timing is the producer-side lever. A simple buy-ahead rule moves it, and it had not
    saturated at k = 2.
  - The buy-ahead producer is now the strongest known producer, and belongs in the next roster
    draft (a human gate).
- **Cost.** ≈ 1.25 vCPU-h; tranche A ≈ 99.0 of 125.

### How big should the input buffer be? (EXP-0077)

- **The run.** k = 3 and k = 4 cycles of buffer were added to EXP-0076's sweep.
- **What it found.**
  - Consumer units keep rising: +46% over `entity_planner` at k = 4 at 12 producers, with no deaths.
    Each step adds less (k 3 → 4: +166 / +135).
  - Again the gain is input orders no longer dying upstream. Late inputs at the final assembler stay
    flat.
  - Held stock rises 77%.
- **The registered k\* rule gives k\* = 4** (k\* = 3 at 42). That is the largest k tested, and
  MWWk's run-down failures sit exactly at the +5 limit there, so the optimum is not established.
- **Cost.** ≈ 7.2 vCPU-h, of which 5.5 was lost on an unreachable pod and 0.67 on a driver crash
  (fixed); tranche A ≈ 106.2 of 125.

### Does reserving inventory room for waiting orders help? (EXP-0078)

- **The rule.** "Reservations first" changes how a buy-ahead (k = 4) producer spends its inventory
  room: waiting orders' inputs first, a little room held back from the buffer, and an earlier
  request for more space.
- **What it found.**
  - The rule ties k = 4 (+59 / +55 units per episode against a floor of 146.5: `no_gain`).
  - Its first two parts alone are harmful (−199 and −519). They only move the loss: late inputs
    rise when the buffer's room goes to waiting orders, and supplier losses rise when the buffer
    shrinks.
  - Only the earlier inventory expansion adds value.
- **What it means.**
  - Inventory room is the binding resource. Re-allocating it does not help; adding it might.
  - The remaining late-input loss is the one-cycle delay between accepting an order and ordering
    its input, which a producer's replenishment command cannot remove.
  - Buy-ahead k = 4 stays the strongest producer.
- **Cost.** ≈ 1.9 vCPU-h; tranche A ≈ 108.1 of 125.

## 15. M5: producer learning

### Does expanding inventory earlier help on its own? (EXP-0079)

- **The question.** EXP-0078's one useful part, requesting more inventory space as soon as room
  falls below what waiting orders need, was run alone on buy-ahead k = 4. Its buying is unchanged.
- **What it found.**
  - It adds +11% consumer units at 12 producers with both orderers (+326 / +345 against a floor of
    146.5), with no deaths and no extra run-down: `rf_helps`. The same holds at 42.
  - Late inputs fall by 14%.
  - The cost is more held stock and more rejected investment orders, since expansions compete for
    the fund.
- **What it means.** `entity_planner_buyahead_k4_rf3` is the strongest known producer, and the base
  the M5 learner must beat.
- **Cost.** ≈ 0.9 vCPU-h; M5-P ≈ 0.9 of 80.

### Finalizing the hand-written producer (EXP-0084, EXP-0087, EXP-0089, EXP-0088)

- **The question.** Before M5 learns a correction on the producer, the hand-written base should
  be as strong as simple rules make it. M5's probe was held while this ran.
- **What it found.**
  - **Upgrade trap.** The planner upgraded past the maximum that one restoration per cycle can
    sustain, so capacity drained (DIAGNOSTICS 29). Capping upgrades with an estimate of the
    degradation rate (rf4, EXP-0084) removed the deaths, but the estimate fails at a small max
    (12-0391).
  - **Exact cap.** The exact cap (rf5: the producer's own degradation rate, an additive view
    field) reads `no_gain` against rf3 (EXP-0089). MWWk gains +135 and RR +155 against a floor
    of 146.5, with no world worse and no deaths. rf5 beats rf4 and adds +9% at horizon 200.
  - **Buffer.** Re-sweeping the buffer on rf5 (EXP-0088) gives k\* = 5: +106 / +106 over k = 4;
    k = 6 is within the floor of k = 5; k\* = 4 at 42. Each extra cycle adds less (+145, +106,
    +55).
  - **Late inputs at the final assembler** (37% of lost units, EXP-0087) barely move with the
    buffer (−2.6% from k = 3 to 6), and only 6–7% of them are blocked by room. The rest is the
    acceptance-to-order delay against a 2-cycle TTL. The producer's command cannot remove it; an
    auction-side admission rule would be a domain change.
- **What it means.** The final hand-written producer is `entity_planner_buyahead_k5_rf5`. At 12
  producers it gives ≈ 3,703 (MWWk) / 3,842 (RR) consumer units, against 2,096 (MWWk) for
  `entity_planner`. M5 re-bases on it, and it belongs in the next roster draft.
- **Cost.** ≈ 1.9 vCPU-h for EXP-0089 and EXP-0088 together; M5-P ≈ 6.1 of 80.

### Learning a producer correction on k5_rf5, closed at `plateau` (EXP-0090 → EXP-0097)

- **The question.** Can ES learn a residual on the final producer `entity_planner_buyahead_k5_rf5` that beats it
  on unseen worlds? The residual corrects three decisions: buffer θ_k, extra buying θ_b, expansion trigger θ_e.
  The success test is L5's rule: a unit gain beyond the floor at 12 producers for both seeds, no extra deaths,
  and run-down / starvation shares no worse than the base's.
- **What happened, by pre-registration:**
  - **Before the base was final.** Probes on rf3 read `no_signal` (EXP-0081..0083). The cause was the base's
    upgrade trap (DIAGNOSTICS 29) plus the original any-episode disqualification rule, not a flat landscape.
    On k5_rf5 the probe reads `signal`, cosine 0.97 (EXP-0086).
  - **v6, all three corrections (EXP-0091..0093).** L5 `kill`: one extra death on 12-0109, with units
    +383 / +413 at 12. The learned expansion trigger θ_e put more producers into the investment-fund split, and
    the sole maker of a product got 0 and could not restore (DIAGNOSTICS 30). The θ_e = 0 replay removed the
    death.
  - **v7, θ_e fixed at 0 (EXP-0094, EXP-0095).** L5 `plateau`: units +140 / +106 at 12 with 0 deaths, but the
    run-down share was 0.743 / 0.736 against the base's 0.681. The paired end-capacity shift was −0.011, on a
    threshold crowded with near-line episodes.
  - **v8, a run-down term in the fitness (EXP-0096, EXP-0097).** λ = 1.398 from training re-keys. L5 `plateau`:
    units +130 / +90 at 12, run-down 0.715 / 0.708. It halved the extra run-down rows (+9 / +8 → +5 / +4) but
    did not close the gap; the shift was still −0.009.
  - **Why the term was weak is a hypothesis, not a diagnosis:** end-of-episode ρ is a noisy signal (re-key SD
    0.034) against a 0.01 shift, so the ES ranks barely see it.
- **Net.** The learned correction gives about +2–4% consumer units at 12 producers and +3–4% at 42 on validation
  worlds, beyond the floor, with no deaths and modest extra stock (≈ 1.15×). It never met the run-down clause.
- **Decision (user, 2026-11-06).** Accept `plateau` and close M5 producer learning.
  - The correction is not promoted and k5_rf5 stays the producer.
  - L6 (held-out) is not licensed.
  - The next arc is open with the user.
- **Cost.** M5-P ≈ 65.2 of 80 vCPU-h.

## 16. M6: joint MPG + GNN (RL track closed 2026-11-08)

### Does critic-free RL improve the imitated producer? (Stage 1 pilot: EXP-0113, EXP-0114, EXP-0116)
- **Setup.** The producer only, at 12 producers:
  - PPO-clip on tempered investment gates, 96 seeds × 4 siblings per iteration, KL-anchored to the start
    (EXP-0100's producer);
  - replenish and the orderer frozen.
- **Pre-registered readings: `hold` twice.**
  - EXP-0113 (iteration 10): +107 units per episode against a floor of 154.
  - EXP-0114 (iteration 40): +78 against 117.
  - Meanwhile the training return kept rising (−39 → −6).
- **Diagnosed (EXP-0116, DIAGNOSTICS 37): the gate scored a policy that was never trained.**
  - Training played the start's replenish. The gated candidate used its own replenish head, which followed the
    RL-moved trunk (33–36% drift).
  - The trained policy (greedy gates + the start's replenish) rises at every look: +116, +173, +207, +230 units per
    episode at iterations 10, 20, 30, 40 (F 136 at 40). No deaths, and lower run-down (0.28 vs 0.56) and
    starvation.
  - Tempered and greedy play agree.
  - 72% of the training-return gain is run-down relief, not units.
- **Consequence.** RL does improve the producer (≈ +5.7% units at 12). Every trunk-reading head must be deployed the
  way training played it. This design point gates 4.5's RL of the learned producer turns.
- **Cost.** EXP-0113 11.2 + EXP-0114 51.9 vCPU-h (M6); EXP-0116 3.1 vCPU-h (M6-A).
- **Confirmed (EXP-0119).** On fresh seeds, F40 (the trained gates + the start's replenish) is +202.0 units per episode
  over the EXP-0100 stack (F 52.7, 112 world-episodes; +5.8%). No deaths, and lower run-down. At 42 producers on
  validation worlds it is +475.9 (F 236.2), untrained at 42. F40 is the M6 start (user decision 2026-11-07).

### Closing the RL track, and the final held-out read (EXP-0127 → EXP-0131)
- **Why the RL track closed.** The 4.4 power check read `absent` (EXP-0127). EXP-0128 and EXP-0129 ruled out the code path:
  from EXP-0100's start the new code reproduces EXP-0112's gradient. EXP-0130 then read `absent` from F40's own start
  with gates only at full λ (|∇J|² CI [2.2e1, 2.0e5], E3 n80 384 against 96). F40's start is flatter on the
  pre-registered criterion, and the n80 is what separates the two runs (DIAGNOSTICS 39). 4.5 was not run, by user
  decision (2026-11-08). M6's result is F40 + v15 turn heads.
- **Final read (EXP-0131).** Against k5_rf5 + MWWk on the held-out worlds with fresh episodes, F40 + v15 heads read
  `better` at 12 producers: +608.4 units (+18.3%, floor 83.7), deaths 0 vs 1, run-down share 0.453 vs 0.859. 42 is
  reported `better` (+2,101.4), but its worlds informed later producer versions. This is a second comparison on the set.
- **What carries it.** F40's trained gates: F40 + default turns is +558.5 at 12, so the turn heads add +49.9 there. The
  gain is concentrated (three of eight worlds carry most of it, two are level).
- **Cost.** EXP-0127 to EXP-0131 on M6-A; the tranche stands at 64.7 of 70 vCPU-h.
- **Not changed.** Roster, registry and champion files; those are the user's gates.

### Why F40's gradient is flat: the fork audit (add-rl-fork-audit, EXP-0040 re-read, EXP-0132, EXP-0133)
- **The question.** RL was reopened for a diagnosis only (user, 2026-11-26). Was F40's flat gradient (EXP-0130) a
  start with nothing left to gain, or gains hidden by noise?
- **Stage 0.**
  - EXP-0040's averaged rollout labels, re-read by cross-half regret, are `not_usable` (24.2 / 31.7 / 28.3% against
    a 25% bar).
  - A state baseline (E5, EXP-0132) is `no_help`: n80 stays 384, held-out explained variance below zero. The
    pre-action state does not predict the sibling drift.
- **Stage 1 (EXP-0133).** 6,489 forks change one decision at a time and play to the end, on the real future and on
  a fresh second future.
  - Readings: gates `unstable`, accept turn `unstable`, routing `exhausted`; `coordinated_only` false.
  - Single changes matter: about 72 units RMS, as much as from the control start.
  - Their direction is a coin flip between futures: sign agreement 0.49 / 0.57 / 0.49, cross-future correlation
    about 0.09. No local or global probe predicts them, and joint changes do not add up.
- **Consequence.** "Flat" = large, future-dependent, non-additive effects (DIAGNOSTICS 40). No D12 branch is
  licensed; RL from F40 at 12 producers stays closed with this measured reason. The proposed next step for the user
  is D12's "all exhausted" choice: an independent 42-producer read, or training over a wider world space.
- **Cost.** 20.07 of the change's 25 vCPU-h. That includes 4.44 lost to two setup aborts on one slow host
  (infra-2).

### Is the gradient there at a short credit horizon? (add-credit-horizon-test, EXP-0134)
- **The question.** A post-hoc read of EXP-0133's data suggested a decision's effect is predictable for a few
  cycles only. E3 was read at γ 0.99, about 100 cycles of credit. Does a gradient exist at γ 0.5 / 0.8 (about 2 / 5
  cycles), and does a step along it improve whole episodes of the deployed policy?
- **Setup.** From F40 + v15 at 12 producers:
  - 48 fresh seeds × 4 siblings gave E3 gradients for the gates and the orderer at γ 0.5, 0.8 and 0.99;
  - KL-matched steps (+0.1, +0.3) along each gradient and along one random direction;
  - 192 fresh paired deployed episodes.
  - The size rule cut the − arms (so the slope is not measured) and the tempered subsample.
- **Part A, on fresh data.** Both roles' gradients are `reproducible` at γ 0.5 and 0.8 (split-half cosine 0.83 /
  0.71 gates, 0.90 / 0.70 orderer) and not detectable at 0.99 with 48 seeds. M6's `absent` was a γ 0.99 reading.
  For the orderer this is the first pre-registered reading on fresh data (the post-hoc probes had shown it on
  recorded rows).
- **Gates: `aligned`, barely and sensitively.**
  - P = +33.2 ± 11.0 units along γ 0.5 (3.03 SE). No deaths; run-down 0.365 → 0.08–0.18. The γ 0.99 direction
    gave −0.7.
  - Post hoc: one outlier episode (all arms +709 to +1,345 over an unlucky base) carries part of it: 3.00 SE
    without it, 2.83 without the top two, t 2.48 with world-clustered SE.
  - The random step (matched on gate KL) gained +40.4 ± 12.8. It also moved the turn heads through the shared
    trunk more than the gradient steps (fund turn 3–4×: differs on 33–41% of decisions vs 8–13%; accept
    turn 3–7×).
  - The γ 0.5 gradient does not beat random on units (−7.2 ± 9.4, post hoc). On this evaluation set it does beat
    random on training reward and run-down (post hoc).
  - So the unit gain is not credited to the gradient's direction. Why the random step gains units is
    undiagnosed.
- **Orderer: `flat`, underpowered (SE 13.5).** The γ 0.5 step lost units (−43.0 ± 13.5) and training reward
  (−1.45 ± 0.56); γ 0.8 gave +3.2, γ 0.99 +12.9. Every perturbation tends to hurt (random −67.4). Orderer RL from this policy stays closed at short
  horizons too.
- **Noise.** The realised SE was 10–17 units, not the ≈ 5 designed. A stepped arm changes many decisions, so
  per-episode Δ has an RMS of 140–250 units.
- **Consequence.**
  - `aligned` licenses only a proposal for a short-horizon gates pilot (design D11).
  - The random-control result is a symptom to diagnose before any pilot: a pilot's unit gain would not show that
    the gradient led it there. The diagnosis must separate the trunk / turn-head channel from the gates'.
  - Recorded in DIAGNOSTICS 35 and 40.
- **Cost.** 0.22 + 15.24 = 15.46 of the change's 30 vCPU-h. The 32-vCPU pod showed no slowdown against the 4-worker
  timing.

### Is the random control's gain general? (add-credit-horizon-test D12, EXP-0135)
- **The question.** EXP-0134's single random gates direction gained as many units as the γ 0.5 gradient (+40.4 vs
  +33.2). Does any KL-matched nudge of F40's gates gain units (then a unit gain credits nothing to the gradient),
  or was that random direction a lucky draw?
- **Setup.** Four fresh random gates directions (k = 1–4, v24's seed rule), KL-matched at +0.1 / +0.3 on EXP-0134's
  calibration set, played on EXP-0134's 192 evaluation world-episodes with its draw key; base re-played (equal to
  EXP-0134's on all 192), zero step exact. Deciding on the fresh directions only (supervisor decision 4.1): R = mean
  P over k = 1–4; `perturbation_gain` needs R > 0, ≥ 3 SE and ≥ 3 of 4 positive.
- **Result: `no_general_gain`.** R = −2.1 ± 10.1 units (95% interval −21.8 to +17.6; +23.8 upper with world SE); 2 of 4 positive (+23.8, −10.4, −43.3, +21.5). EXP-0134's
  random +40.4 was one draw. Random directions differ widely (SD of P across directions 31.6, ~2.5 SE), so a single
  random control cannot judge a direction. Random arms leave run-down at 0.34–0.55 (base 0.365); the γ 0.5 / 0.8
  gradient arms cut it to 0.08–0.18. On the calibration states the gradient directions only turn gates on (random
  directions mix); no relation between on-share and P is detectable (r −0.16), but 8 points, 3 tied at 1.00,
  cannot test one.
- **Reported only (re-used EXP-0134 rows):** D = P(γ 0.5) − R = +35.3 ± 8.3 (t 4.24), D5 (k = 0 included) +26.8 ±
  7.8. Suggestive, but D sits on the rows that produced `aligned`; a pilot citing "gradient beats random" needs it
  on fresh evaluation episodes.
- **Consequence.** 4 fresh directions do not support a general gain from perturbing F40's gates (+ steps); a mean
  random gain above about 18 units (about 24 with clustered SE) is unlikely, a smaller one is not excluded. The `aligned` unit gain stays uncredited to the gradient until a fresh-episode contrast; no pilot
  started. DIAGNOSTICS 40 gets the branch.
- **Cost.** 6.96 vCPU-h (estimate 9.53); change ledger 22.42 of 30.

### Does the gradient beat random on fresh episodes? (add-credit-horizon-test D13, EXP-0136)
- **The question.** EXP-0135's D = P(γ 0.5) − R (+35.3) sat on the rows that had produced `aligned`. On 192
  evaluation world-episodes no earlier run had seen, does the γ 0.5 gates gradient gain more consumer units than
  KL-matched random nudges of F40's gates?
- **Setup.** Base, γ 0.5 and the five random gates directions (k = 0 from EXP-0134, k = 1–4 from EXP-0135) at
  + KL 0.1 / 0.3, directions and ε byte copies of the references (no re-estimation or re-calibration), zero step
  exact on 8. Rule frozen in v26: `gradient_beats_random` needs D = P(γ 0.5) − R5 > 0 and ≥ 3 SE, P(γ 0.5) above
  each random P (rank), and no more deaths or run-down than the base at γ 0.5's arms.
- **Result: `gradient_beats_random`: no clause failed; the rank clause held by 0.4 units; D clears 3 SE on the
  registered episode SE (t 3.60) but not on the reported world-clustered SE (t 2.50).** D = +33.1 ± 9.2 (without the
  top 1 / 2 episodes t 3.47 / 3.33). The rank clause held by 0.4 units against random k = 0
  (+35.4 vs +35.0, paired t 0.03) and by 7.1 against random1 (t 0.67): on units the gradient is not distinguishable
  from the two best random directions. P(γ 0.5) reproduced on fresh data (+35.4 vs +33.2), and so did every random
  direction's P (r 0.98 across the six directions, post hoc): a direction's effect is stable, the spread between
  random directions (SD 35.7) is real. Run-down: base 0.401, γ 0.5 arms 0.21 / 0.12, random arms 0.32–0.55; no
  deaths. Deployed ON share of changed gate decisions: γ 0.5 0.94, random 0.25–0.83.
- **Consequence (D13).** A short-horizon gates pilot may be proposed (D11: at 42 producers, after a power check
  there); it is not part of this change and needs a proposal naming this reading and its caveats: the gradient's
  edge is over the average random nudge (robust to outliers) and in run-down relief (every arm), not over the best
  random directions on units, and D's clustered t is 2.5. DIAGNOSTICS 40 updated.
- **Cost.** 8.96 vCPU-h (estimate 11.49, stop 17.24); change ledger 31.38 of 40 (tranche raised from 30 for group 5).

### Does M6's result hold on fresh worlds? (add-m6-independent-read, EXP-0137)
- **The question.** EXP-0131's `better` was a second comparison on held-out worlds already played, and its 42-producer
  worlds had informed later producer versions. On worlds nobody had played, at both 12 and 42 producers, is F40 + v15
  heads at least level with k5_rf5 + MWWk?
- **Setup.** Fresh draws under atlas `m6-indep-v1` (pools 192 / 96), kept in draw order while ρ > 0.28 and, on two
  screening episodes played by the bar only, the bar alive and below 0.95 fill: 48 worlds at 12, 24 at 42. The
  selection was hashed and locked before any reading episode; every arm, the bar included, then played two other
  episodes × replicates 0 / 1 (director decision: selection rows are never reading rows). Rule frozen in v27: D5's
  `better` / `parity` / `short` with a floor of 3 SE over worlds and the deaths / run-down / starvation guards; both
  sizes decide.
- **Result: `confirmed`, `better` at both sizes.** 12: +478.7 units (+13.5%, floor 234.9), ahead on 45 / 48 worlds;
  42: +2,785.5 (+8.9%, floor 1,508.2), ahead on 23 / 24. No deaths in any arm; run-down share 0.380 vs 0.891 (12) and
  0.240 vs 0.823 (42); starvation share lower at both. No deficit cell; the gap rises with ρ tercile. The top quarter
  of worlds carries 66% / 57% of the gap; without the top two worlds g stays above the floor.
- **What carries it.** RL (F40 default turns − imitated start): +302.7 / +2,549.6, above floor at both sizes; the
  imitated start alone is `better` by a hair at 12 and `parity` at 42. The v15 turn heads add +45.0 / +500.1, positive
  but inside their floors (46.2 / 586.0); EXP-0131 also found them small (+49.9 at 12, a point estimate with no floor).
- **Consequence (D10).** M6's result holds independently at both sizes. Gate candidacy for F40 + v15, and the roster
  with k5_rf5 + MWWk such a gate needs, are the user's decisions; no roster, registry or champion file changed. Both
  stages' seeds are now reserved. The gradient by reward term and the local reward share stay the next proposed step.
- **Cost.** 9.32 vCPU-h on 16 vCPU (estimate 8.47, stop 12.70; 42-producer learned episodes ~1.6× the timing seed) +
  0.155 timing; tranche 9.48 of 15.

### Which reward term does the gradient follow? (add-signal-by-term, EXP-0138)
- **The question.** EXP-0134 found the gates' short-horizon gradient of the whole reward reproducible. Does a
  reproducible gradient exist for consumer units alone, for the gates and for input buying? Does it point with or
  against the run-down penalty? Does crediting each producer only its own (or its recipe neighbours') part find it
  with less noise?
- **Setup.** F40 + v15 at 12 producers, 96 fresh world-episodes × 4 siblings in each of two sets:
  - set G: the gates explore at the v9 temperatures;
  - set R: input buying explores, with σ_r frozen from EXP-0127 at a target |Δfrac| of 0.02;
  - every other head plays as deployed.
  The 256-direction projected E3 scores were read per term (units, rundown, starving, Φ), per credit rule (`team`,
  `own`, `k1`; `k1i` reported only) and per γ (0.5, 0.8, 0.95, 0.99). The split-half rule and the readings were
  frozen in v28.
- **Result: `units_signal` `none` for both families.**
  - Gates: consumer units are never reproducible. The `team` cosines are −0.11 / −0.01 / 0.20 / 0.04, against a
    q99 of 0.60–0.75, and `own` / `k1` do no better. Not detected above about 0.4× the run-down norm at γ 0.5
    (detectable |μ| 21 / 28 at q95 / q99 against run-down's 71), 0.5× at 0.8, about 1× at 0.95; a smaller units
    gradient is not excluded. Run-down is reproducible at every γ under every rule (`team` 0.98 / 0.98 / 0.91 /
    0.67; 12 seeds per half at γ 0.5–0.95, 96 at 0.99) and carries 97% / 92% / 76% of Φ's gradient at γ 0.5 /
    0.8 / 0.95 (the γ 0.99 shares are of a non-reproducible mean and carry no meaning).
  - Input buying: nothing is reproducible, Φ included; units not detected above 254 / 370 (team, γ 0.5) in set
    R's own projection (set R scores only the replenish head, so its norms are not comparable with the gates').
    **Read at a realised |Δfrac| of 0.0148, 74% of the 0.02 target, with only 21% of the scored decisions (97,250
    of 460,800) changing the purchase made.**
  - `terms_relation` is `undefined` (`never_reproducible`) for both.
  - `local_credit` is `no_help` in every deciding cell. Consumer units have no discount to compare at. For the
    gates' run-down at γ 0.5 the test could not show help (`team` at the grid floor of 12; off the grid every rule
    reaches 80% power at 3 per half, so the answer stands). Reported only: at γ 0.95 / 0.99 `own` cuts run-down
    noise sharply (off-grid seeds 3 vs 12, 6 vs 96).
  - The Φ consistency check against EXP-0134 holds (0.93 / 0.87 at γ 0.5 / 0.8; 0.02 at 0.99). No deaths.
- **Consequence (D7).** What RL followed for the gates is run-down relief. Neither head shows a short-horizon
  consumer-units signal above the sizes this run could detect. RL for consumer units from this policy is closed
  at 12 producers for that reason (D7 as pre-registered), and
  world design (the TTL) is the user's decision. No direction test follows, because no reading was positive.
  DIAGNOSTICS 40 updated.
- **Cost.** 4.23 vCPU-h on 16 vCPU (estimate 4.25, stop 6.38) + 0.136 timing; tranche 4.37 of 8.

### What does a longer TTL buy each stack? (add-ttl-price-read, EXP-0139)

- **Question.** The order TTL is fixed at 2. On fresh worlds, what do TTL 3 and 4 give the learned stack (F40 + v15,
  trained at TTL 2) and the bar (k5_rf5 + MWWk), and does the learned stack's edge survive? Neither stack was
  rebuilt, so this is the price without retraining.
- **Setup.** v29: atlas `m6-ttl-v1`, 48 worlds at 12 / 24 at 42 producers selected by the bar at TTL 2 on screening
  episodes. Both stacks were read at TTL 2 / 3 / 4 on other episodes (2 × 2 replicates, the same demand and shocks at
  every TTL, 1,728 rows). Price p(T) = gain over the same stack at TTL 2, floor 3 SE over worlds. Edge g = EXP-0137's
  rule at each TTL.
- **Result.**
  - 12 producers: price **`gains`** for both stacks. Learned +73.9 / +78.5 (floors 32.9 / 61.4, ≈ 2% of units); bar
    +129.9 / +168.2 (4–5%). Edge `better` at every TTL (+502.7 → +446.7 → +413.0, floors ≈ 220–240): **`holds`**,
    narrowing because the bar gains more.
  - 42 producers: price **`level`** for both (positive point estimates of 1.4–3.2% of units inside floors of
    627–1,450). Edge `better` at every TTL (+5,083 → +5,038 → +4,800, floors ≈ 3,650–3,870): **`holds`**.
  - With a longer TTL fewer units are lost to expiry and more to displacement / no fit (aggregate last-reason
    counts, not traced per order; at 12 the learned stack's TTL-lost units fall 1,993 → 1,680, displaced + no-fit
    rise 499 → 679, delivered +78.5), held units per cycle rise 12–14% at 42, and run-down rises, mostly the bar's (0.870 → 0.911
    at 12, 0.854 → 0.969 at 42). The learned stack had no deaths and kept lower run-down and starvation than the
    bar at every TTL.
- **Consequence (D6, pre-registered mapping, not a measured finding).** At 12 (`gains_holds`) D6 maps the outcome to
  "the TTL is the larger remaining lever"; no other lever was measured, and the gain is about 2% of units (EXP-0075:
  +14–24% for round-robin / MWWk). At 42 (`level`) D6 maps it to "today's stacks already recover what a longer TTL
  gave in EXP-0075; input buying is the open thread"; `level` only means not distinguishable at this sample (3-SE
  upper ends 3.2% / 5.6% of units for the learned stack, 4.4% / 8.2% for the bar; EXP-0075's +707–1,198 at 42 lie
  inside them). Changing
  the default TTL is the user's world-design decision (ADR, new gate inputs, imitation + RL at the new value).
- **Infrastructure findings.** RunPod removed the first pod midway (negative balance). The read finished on a
  Hetzner ccx33 (x86), with all 1,728 reading rows on one architecture, the screen's. Set-aside rows replayed: two x86
  machines give identical rows (256 / 256). arm64 gives different learned-stack episodes (1 / 28 equal; mean
  |Δunits| 1.0% over the 27 that differ), while the bar is identical (36 / 36). arm64 is also 2.0× slower per learned-stack job than the
  ccx33. Learned-stack runs, and any comparison against x86 references, stay on x86.
- **Cost.** RunPod 9.22 vCPU-h (timing + attempt 1), Hetzner cax41 4.88 (stopped at the estimate), ccx33 18.94
  (2.37 h × 8 vCPU, €0.565 billed).

Director's addendum (descriptive, not registered; RESULT.md end): at 42 the gain is positive in 20–23 of 24 worlds and one world (42-0022) loses 13–17% at TTL 4; doubling the lifetime removes about 4–5% of the learned stack's lost consumer units.

### Where do the lost units sit against unused capacity? (add-capacity-slack-read, EXP-0140)

- **Question.** Both stacks lose many consumer units on EXP-0139's worlds. Were they lost while capacity sat idle
  (coordination: routing, acceptance, input buying, reservations), or for want of capacity (degraded and not
  restored, or beyond what is installed)? And how many could the unused capacity at most have made?
- **Setup.** v30. EXP-0139's locked selection is replayed at TTL 2: 48 worlds at 12 and 24 at 42, both stacks, 576
  replays, each equal to its EXP-0139 row.
  - A read-only observer splits each producer's capacity per cycle into worked (by order kind), held by waiting
    reservations, free and degraded.
  - Four nested hindsight LP bounds per episode, with realised production held fixed, sort every lost unit into five
    classes: A fillable as is (free capacity + stock), B input timing (inputs made ahead on idle capacity), C
    reservation holds, D below max capacity, E beyond installed capacity.
  - Bounds on every episode at 12 and on replicate 0 at 42 (480 episodes).
- **Result.**
  - In all four cells, 68–74% of the lost units are coordination losses, pooled, and B leads with 49–53%. A is
    2–3%: the inputs were missing, and capacity able to make them had been idle.
  - Every reading is **`unstable`**: the bootstrap interval over worlds reaches 0.59 at 12 and 0.50 / 0.55 at 42. A
    few tight, heavy-loss worlds are mostly capacity-bound, 42-0022 above all (28–35% of the loss at 42, coordination
    0.29–0.34). The per-world median is 0.95 at 12 and 0.995 at 42.
  - Prize against delivered units:
    - F_A ≈ 1.5%: routing or acceptance alone has almost nothing to find.
    - F_B 29–35% for the learned stack, 45–47% for the bar.
    - F_C 41–44% and 60–63%.

    All are hindsight upper bounds (divisible orders, unfunded inputs, no inventory limit), not reachable gains.
  - Reported only:
    - Both stacks leave 37–60% of max capacity free, mostly at the final producers.
    - The learned stack's lead over the bar is mostly B: −266 of −404 lost per episode at 12, −2,888 of −5,182 at 42.
- **Consequence (D7, pre-registered).** `unstable` → "reported with the shares; no single lever is named". The point
  reading is the same everywhere (`coordination`, B leading by ≥ 0.29). Stable, it would map to input buying as the
  lever, with F_B − F_A as ceiling. That is a candidate for the director, not a finding. DIAGNOSTICS 41 outcome filled.
- **Cost.** Hetzner ccx33 x86: 7.14 vCPU-h for the read + recompute (3,213 s of life), plus 2.21 for 2.1's timing;
  tranche 9.35 of 36. Recompute MATCH on the worker and again locally.
- **Director addendum** (RESULT.md, descriptive, not registered; readings and `unstable` unchanged): per world the
  input-timing prize (F_B − F_A over delivered) has median 0.30 at 12 and 0.22 at 42 for the learned stack; without the
  three heaviest worlds the pooled coordination share is 0.79 / 0.96; free capacity is 0.48 / 0.60 of max.

### When would the missing inputs have had to be made? (add-input-timing-split, EXP-0141)

- **Question.** EXP-0140's class B (input timing, about half of all lost consumer units) lets the missing input be
  made in any earlier cycle with no inventory limit. Which part could a purchase made after the order appeared have
  recovered, which part needed a deeper input made by a producer that cannot see the demand, and which part needed
  stock made before the order existed?
- **Setup.** v31. EXP-0140's 480 bound-set traces only (every episode at 12, replicate 0 at 42), no replay. Four more
  nested hindsight LP bounds between F_A and F_B, by when an extra input may be made relative to the lost order's
  placement cycle a: F_R1 (direct input in a + 1, after routing), F_R (direct input in a or a + 1), F_RX (every recipe
  level in a or a + 1), F_L (any earlier cycle, within the inventory limit). Five sub-classes: B1 bought after
  routing, B2 bought when the order appeared, B2x with demand visible upstream, B3 made ahead within the stock limit,
  B4 beyond it. Deciding share w = (B1 + B2 + B2x) / B with a bootstrap interval over worlds against 0.5.
- **Result.** All four cells **`within_window`, B2x leading**: w 0.73 at 12 (both stacks, 0.69–0.78), 0.81–0.82 at
  42 (0.74–0.89); per-world median 0.81–0.90, stable over worlds. B2x 71–81% of class B, B3 17–26%, B1 1–2%, B2 ≈ 0,
  B4 ≤ 2%. r = (B1 + B2) / B 0.012–0.017, near zero by structure (every consumer product is three-step; at TTL 2 only
  the assembler sees the demand when the chain must start). Prizes over delivered units (hindsight upper bounds): a
  reactive purchase on today's observations 0.3–0.6%; the whole chain started in the order's first cycle 24% / 34%
  (learned / bar, 12) and 23% / 35% (42); plus stock within the limit 33% / 45% and 28% / 43%. Demand persistence
  0.72–0.74, negatively correlated with the made-ahead share. The learned stack's class-B lead over the bar is mostly
  B2x (−199 of −266 per episode at 12, −2,445 of −2,888 at 42).
- **Consequence (D5, pre-registered).** "`within_window`, B2x leading": the inputs fit the window only if the whole
  chain starts in the order's first cycle, which upstream producers cannot see today. Candidates (neither claimed):
  an observation change passing open demand up the recipe (ADR, the user's call, stacks rebuilt), or a read of why
  the chain does not run when the calendar allows it (`add-supply-cause-by-ttl`, queued). Caution: at TTL 3 the chain
  fits today's observations and the unrebuilt stacks gained only ≈ 2% (EXP-0139). Closes the class-B timing
  question opened by EXP-0140; DIAGNOSTICS 41 follow-up outcome filled. Learned input buying on today's
  observations is not the lever (≤ 0.6% prize).
- **Cost.** Hetzner ccx33 x86, one worker: 11.95 vCPU-h of the 15 tranche (the work took ≈ 4.4; the worker then idled
  ≈ 57 min while the agent's turn was paused and passed the 6.9 vCPU-h stop). Recompute MATCH locally; the on-worker
  recompute was skipped to stop spending.

### What loses the consumer units when the calendar allows the chain? (add-supply-cause-by-ttl, EXP-0142)

- **Question.** At TTL 2 the three-step chain (raw → intermediate → final) cannot finish within an order's life
  from empty stock (EXP-0141's structural fact); at TTL 3 it can. In EXP-0139 the unrebuilt stacks gained only about
  2% (learned) to 5% (bar) from TTL 3 or 4. So what loses the units when time is not the obstacle? The user asked
  for this diagnosis before any change of what agents observe.
- **Setup.** v32. EXP-0139's locked selection is replayed with EXP-0074's supply observer, a chain timing recorder
  and a fund accounting recorder. The deciding part is 12 producers, 48 worlds × 2 episodes × replicates 0 / 1,
  horizon 100, at TTL 2, 3 and 4, for `k5_rf5` (the bar), `f40_def` (learned, default turns; required) and
  `f40_v15` (deployed; read if consistent). Reported only: TTL 10 as a limit case (user's request) and 42 producers
  at TTL 2 / 3. Every lost consumer unit is put in one of nine classes; the shares sum to one.
- **Result.**
  - All three arms are read, and all three read **`leading b2_not_delivered` at TTL 3**: the input was ordered
    but not delivered in time. b2 holds 0.584 (bar), 0.560 (`f40_def`) and 0.551 (`f40_v15`) of lost units, is
    largest in 100% of the draws, and leads by 0.36–0.41. The runner-up is b4 contention (0.17–0.19), then c outbid
    (0.16–0.18).
  - b2's sub-cause is `late` (0.45–0.51 of b2). Rejected input orders together (displaced, ttl, no_fit) are about
    as large.
  - b2 falls from TTL 2 → 3 and 3 → 4 for every stack. Every other class is level apart from tiny b1 / b3 falls;
    outbid and capacity losses rise under the floor.
  - At TTL 10, deliveries are level with TTL 2 for all three stacks and below TTL 4. c outbid grows to 0.30–0.32,
    and the learned arms read `no_single_cause` (b2, c). So time is not the limit.
- **Chain timing (reported).** The assembler holds the consumer order at once (0.86–0.88). For 0.98–0.99 of the
  b2 units an order for the missing intermediate was already live, but 0.64–0.70 of those orders were rejected.
  The slow step is the intermediate supplier: it accepts at once only 0.58–0.59 of the time, never in 0.17–0.18,
  rejects 0.29–0.34, and its mean delivery lag is 0.84–0.98 cycles against a minimum of 0. Funding lag is always 0
  or never. A third of the intermediate makers' raw orders are never funded.
- **Fund (reported).** Only 0.25–0.27 of each cycle's fund is spent, yet 0.23–0.24 of the asks go unmet, and
  budget unspent elsewhere could have covered all of it. The cut-off-price split gives the final producers 0.67 of
  the fund (they spend about a fifth of their budget). The intermediate producers get 0.29 against 0.43 of the
  asks, and about half their asks go unmet. The blocked shortfall over budget is 0.15–0.19 at TTL 3 and rises with
  the TTL.
- **Consequence (D5, pre-registered).** The branch is "(b2) late: the chain runs slower than the calendar, slow step
  upstream". The closest sub-branch is acceptance upstream: capacity held by reservations and the accept turn.
  The fund cross-check fires beside it: the fund's split is a candidate cause, and a read of fund-rule variants as
  diagnostic arms is D5's next step. An adaptive fund or a third agent kind is the user's world-design call. Both
  are candidates, and neither is tested. The raw-order-lag sub-branch (evidence for passing demand up the recipe) is
  not measured by these tables. The stacks were built at TTL 2. DIAGNOSTICS 42 outcome filled.
- **Cost.** One Hetzner ccx33 x86 worker: 12.27 vCPU-h of the 30 tranche (timing, size, run and recompute). The
  detached watchdog pulled the results and deleted the worker. Recompute returned MATCH on the worker and again
  locally (`--workers 1` under a 1.6 GB cap; the first local attempt was killed by the VM's out-of-memory killer).

### What is the fund's split worth in delivered units? (add-fund-rule-diagnostic, EXP-0143)

- **Question.** EXP-0142 found that the cut-off-price split gives final producers about 86% of the investment
  fund, and they spend a fifth of it. Meanwhile a third of the intermediate makers' raw-input orders are never
  funded. The user asked for the fund diagnostic first. So: how many more consumer units does each stack deliver if
  the tokens nobody was granted fill the unmet asks? And does the split or the fund's size bind?
- **Setup.** v33. EXP-0139's locked selection is replayed at TTL 2 under three fund rules (a world setting,
  ADR-0064):
  - `cutoff`: today's rule;
  - `cutoff_spill`: today's split, then the unspent tokens top up the asks still unmet;
  - `all_asks`: every ask granted whatever the fund holds; a ceiling, never a rule.

  Two stacks, neither rebuilt: the bar `k5_rf5` and the deployed `f40_v15` (deciding). Deciding: 12 producers,
  48 worlds × 2 episodes × replicates 0 / 1. 42 producers are reported only.
- **Result (diagnostic: the worlds were read before; the stacks were built under today's rule).**
  - Both stacks read **`lever` with `split_binds`**.
  - `cutoff_spill` delivers +16.6% (learned, +647.5 units per episode, floor 262.7) and +24.9% (bar, +843.0) at 12
    producers. Every world gains, and no guard is worse.
    - Starvation falls by a third.
    - Run-down rises a little, under its floor; EXP-0139's stricter rule would flag it.
  - The ceiling gives exactly the spill's deliveries at 12 producers: the unspent tokens always covered every unmet
    ask. At 42 producers the gains are +21.7% / +35.0%, and the ceiling gap is within noise.
  - So the fund is large enough. Even with every ask funded only about a third of it is spent; the split is what
    leaves asks unfunded.
- **Mechanism (reported).**
  - Raw orders never funded fall from 0.30 to 0.
  - The intermediate supplier accepts at once 0.61 → 0.80 and rejects 0.33 → 0.13.
  - Deliveries from stock rise (0.53 → 0.64), held stock rises by about 45%, and investment rejection almost
    vanishes (0.12 → 0.001).
  - b2 (input late) still leads the lost units, which fall by a quarter.
  - The prize does not come from outbidding: no input bid reaches the final suppliers, and investment bids
    displaced below an input bid at raw suppliers fall to 0.
  - The learned stack's edge over the bar shrinks (502.7 → 307.3 units per episode) but stays `better`.
- **Consequence (D6, a candidate).** The director brings the fund-rule options to the user with an ADR: a fixed
  spill rule, an adaptive split, or a fund agent. What binds is named beside them: the split, not the size.
  Adoption would need rebuilt stacks, a pre-registered read on fresh worlds and the user's decision on the gate's
  baseline, which the bar's larger gain moves. DIAGNOSTICS 43 outcome filled.
- **Cost.** One Hetzner ccx33 x86 worker: 12.32 vCPU-h of the 25 tranche (timing, size, run and on-worker
  recompute). The detached watchdog pulled the results and deleted the worker. Recompute returned MATCH on the worker
  and again locally (1.6 GB cap, 0.59 GB peak). The D3.6 check (the copied ordering step at full horizon) equals
  EXP-0139.

### Does the restored budget-first fund deliver? (add-budget-first-fund-diagnostic, EXP-0144)

- **Question.** The user's principle (2026-11-30): no order without money. Today a producer orders before it knows
  its budget, and its orders carry fixed costs, so the fund's share never reaches upstream prices. The user restored
  the original mechanism as a diagnostic world setting (`fund_mechanism`, ADR-0066):
  - every producer's budget is set at the start of the cycle by the previous round's cut-off price (`spend_cutoff`,
    the candidate), or by averaged receipts (`spend_receipts`, reported);
  - it is spent whole over the producer's orders by cost;
  - the bar's planner orders within its budget.

  Does the bar deliver more than under today's rule, and how does it stand against EXP-0143's spill rule?
- **Setup.** v35. EXP-0143's world-episodes at TTL 2 are replayed under both mechanisms. The bar decides; the learned
  stack is reported, being outside its training range. EXP-0143's recorded `cutoff` / `cutoff_spill` rows are the
  references; 8 of them were replayed first and were equal. Every job was recorded in the event store, and the
  mechanism identities were checked on every cycle by query.
- **Result (diagnostic).**
  - The bar reads **`none`** against today's rule (+8.9 units per episode, floor 216) and **`below_patch`** against
    the spill (−834, −19.7%).
  - Deaths (2 → 4 of 192) and run-down (a rise equal to its floor) are worse, so **D7 says `stop`**. Both crossings
    are marginal.
  - `spend_receipts` reads the same.
  - The learned stack gains like the spill (`lever` +17%, `matches_patch`), but it does not see its budget and
    orders past it in 18.5% of its producer-cycles.
  - 42 producers look the same.
- **What the tables show.**
  - Under its own budget the bar's intermediate level asks for about a fifth less than under the spill (19.8k vs
    25.3k tokens at cost per episode), and the consumer units it loses to TTL rise from 1,620 to 2,257.
  - The shares settle at about 0.57 final / 0.19 intermediate / 0.24 raw, twice the old intermediate share. Raw
    producers leave two thirds of theirs unspent.
  - So the restored split alone does not carry the spill's gain once the planner must stay inside its budget. Which
    cycles the budget binds in is the diagnosis left to the events.
- **Consequence (D7).** Stop: the side effect is diagnosed from the recorded events first (outside git at
  `/srv/research/event-data/EXP-0144-m6-fund-budget-first/`). Nothing is adopted; the director brings the reading to
  the user. DIAGNOSTICS 43 follow-up outcome filled.
- **Cost.** One Hetzner ccx53 x86 (32 vCPU): 22.32 vCPU-h of the 30 tranche.
  - References, full suite (3,608 passed; 1 path-only failure and 2 git-history skips, all passing on the VM): 9.46.
  - The run: 11.79, under its 14 stop.
  - Recompute (MATCH), pulls and delete: 1.08.
  - The watchdog pulled and deleted the worker.

### Was the planner's cap the cause of the stop? (add-budget-first-fund-diagnostic, EXP-0145)

- **Question.** EXP-0144's bar did not gain from the budget-first fund. Its planner had also been told to stay
  inside its budget: it capped its asks at budget ÷ configured cost and dropped investments that no longer fitted
  (D1.3, ruling 6). The learned stack, which ignores its budget, gained like the spill. Was the cap the cause (H1),
  or the split of the fund across producers (H2)?
- **Setup.** v36. The same 480 world-episodes and draw keys. The bar only, both mechanisms, with its two budget
  functions swapped per job for today's behaviour (whole fund, no investment dropped). Every row proves the cap was
  off from counted calls. The references are EXP-0144's capped rows (two replayed equal first) and EXP-0143's
  `cutoff` / `cutoff_spill` rows.
- **Result (diagnostic): `cap_is_cause`.**
  - At 12 producers under `spend_cutoff`, removing the cap gains 858 units per episode (+25%). The mechanism is then
    a `lever` against today's rule (+867, +25.6%) and `matches_patch` against the spill (+24, floor 59).
  - No guard is worse; deaths are 0 against 2.
  - `spend_receipts` reads the same, and so does 42 under `spend_cutoff`. At 42 `spend_receipts`, the cap effect is
    inside its wide 24-world floor, but the cell still reads lever / matches_patch.
- **What the tables show.**
  - Uncapped, the bar asks past its budget in 17% of its producer-cycles, 35% at the intermediate level. Its
    intermediate asks return to the spill's (25.3k against 19.8k tokens at cost per episode).
  - Consumer units lost to TTL fall from 2,257 to 1,632 per episode (spill: 1,620). Almost the whole gain is orders
    that no longer time out waiting for inputs.
- **Consequence (D9).** H1 holds: EXP-0144's stop was the planner rule's, not the mechanism's. The director brings the
  adoption record to the user with the rule "a budget prices a producer's orders; a configured cost never caps a
  quantity". The budget and price signals of add-producer-market-observations go ahead. Nothing is adopted here.
  DIAGNOSTICS 43 follow-up outcome amended.
- **Cost.** One Hetzner ccx43 x86 (16 vCPU), 4.43 vCPU-h:
  - the full suite passed in one pass (3,637), with the repo at its own path and with git history;
  - the run took 2.15 of its 6 stop;
  - recompute MATCH on the worker; the dataset (378 MB) is outside git.

### Does a longer order lifetime pay under the budget-first fund? (add-ttl-under-budget-first, EXP-0146)

- **Question.** Under the adopted budget-first fund (ADR-0068) the hand-written stack loses 1,632 consumer units per
  episode to expired orders (EXP-0145), and the user saw the order lifetime as a lever. The lifetime was read before
  only under today's fund rule (EXP-0139, EXP-0142).
- **Setup.** v37. Both stacks, neither rebuilt, under `spend_cutoff` at TTL 2 / 3 / 4 on EXP-0139's worlds. 12
  producers decide, 42 are reported. Every job is recorded, the unrecorded twins play first and a difference would
  stop the run (ruling 4).
- **Result (diagnostic): `no_lever`.**
  - At 12 producers a longer lifetime delivers more beyond the noise floor for both stacks, but little: hand-written
    +3.4% at TTL 3 and +5.5% at TTL 4, learned +2.4% / +3.8%.
  - The hand-written stack's longer lifetimes also carry 2 deaths in 192 episodes, against 0 at TTL 2.
  - Both stacks read `minor` at TTL 3, and 42 producers read the same.
  - About a fifth of the expired units are saved in both halves (waiting for inputs or not), but only half become
    deliveries: more orders lose their place to dearer bids, and held stock rises.
  - The learned stack's edge holds at every lifetime at 12 producers.
  - All 480 TTL-2 rows equal EXP-0145 / EXP-0144's.
- **Consequence (D5).** TTL 2 stays (`ttl2_stays_diagnose_expired`). The expired units are diagnosed from the events
  (which half, at which recipe level) before any other lever is proposed. No lifetime is proposed for the gate's new
  world set.
- **Cost.** One Hetzner ccx53 x86, 19.87 vCPU-h of the 20 tranche:
  - the full suite passed in one pass (3,719);
  - the run took 15.67 of its 16 stop (sizing's estimate of 11 was low);
  - recompute MATCH on the worker; the dataset (1.3 GB) is outside git.

### Does partial delivery make splitting an order pay? (add-partial-delivery, EXP-0147)

- **Question.** The user's new world rule `partial_delivery = by_part` (ADR-0069) delivers every completed part of an
  order whatever happens to its other parts, so a split order no longer loses its made parts when one part fails.
  Splitting had been ruled out under all-or-nothing (EXP-0066 `whole_suffices`). What is the rule worth for the
  existing splitting orderers, and does one beat the hand-written stack?
- **Setup.** v38. The hand-written producer `k5_rf5` with MWWk (whole orders, the hand-written stack), `even_split`
  and `proportional` (both split every order, about 3.8 producers each), each under all-or-nothing and `by_part`, every
  job under `spend_cutoff` at TTL 2 on EXP-0139's worlds. 12 producers decide, 42 are reported (42's `proportional` cut
  by the size step). Every job recorded; 168 unrecorded twins equal.
- **Result (diagnostic): D6 `whole_stays`.**
  - The rule is worth a great deal to splitting: `even_split` +1,662 units (+62%), `proportional` +1,441 (+49%), both
    `gains`. Under all-or-nothing they threw away about 900–1,000 made units per episode.
  - Under the rule both are level with the hand-written stack (`split_matches_whole`: +76 and +143 units, inside
    noise floors of 130 and 167), with a few more deaths (3 and 1 of 96 against 0 of 192, mostly on worlds where they
    die under both rules). Run-down, starvation and held stock are lower than MWWk's.
  - They complete fewer whole orders (622–636 against 721 per episode) and make up the units with about 190 partly
    delivered orders. Their small bids expire more often than MWWk's bids of the same size.
  - MWWk's rows are identical under both rules and equal EXP-0146's; the learned stack's 8 neutrality rows too.
- **Consequence (D6).** The rule stays (the user's decision); the hand-written stack stays MWWk with whole orders;
  splitting is left to the learned orderer of the rebuild. The gate's v3 worlds are screened under the rule next
  (add-gate-v3 R6 / 14.3).
- **Cost.** One Hetzner ccx53 x86, 13.14 vCPU-h of the 15 tranche:
  - the full suite passed in one pass (3,768);
  - the run took 7.36 of its 8.88 stop;
  - recompute MATCH on the worker; the dataset (1.0 GB) is outside git.

## 17. Gate v3 (add-gate-v3)

Gate v3 replaces the v2 worlds' rules with the rules of new world sets (budget-first fund `spend_cutoff`, ADR-0068;
partial delivery `by_part`, ADR-0069; TTL 2), adds region worlds from the headroom atlas (`ws_loaded` at 12,
`ws_wide` at 42) and a roster that holds the strongest known policies (`k5_rf5`, the buy-ahead producers). Since
2026-12-01 the share of consumer orders delivered in full is a guard beside units (R8; margin Z set by the director
after the pilot).

### Does v3 leave headroom under its rules? (pilot, EXP-0148)

- **Question.** Before the full screen: does the best member still leave room on each family, can a candidate reach
  the units margins, do routers differ on the region worlds, and how often is an order delivered in full?
- **Setup.** Dry run, not an acceptance read. Pilot roster `entity_planner` × 11 routers + `k5_rf5` × MWW /
  `makeable_split`, every development gate world (36), every registered episode, horizon 100, 5,568 runs.
- **Result.**
  - The rules saturate the v2 (`sparse_wide`) worlds: best member's median fill 0.998 (12) and 0.996 (42), above the
    0.95 headroom line (exit 3); `entity_planner` alone 0.988 / 0.984, so the rules, not the added members, cause it.
    A perfect candidate would gain at most 0.5% over the hindsight baseline there, below every units margin.
  - The region worlds keep headroom (`ws_loaded` 0.941, `ws_wide` 0.831) and attainable margins, except shocked
    `ws_loaded` (1.064 < 1.10). Routing matters on `ws_wide` only.
  - `k5_rf5` + `makeable_split` sets the per-episode hindsight baseline on most world-episodes; under `by_part` it
    delivers more units than `k5_rf5` + MWW (+1% at 12, +6–12% at 42), with a full-order share within about a point.
  - Full-order share: replicates of one policy differ by at most 1%; at Z = 0.95 both `k5_rf5` stacks pass every
    size × regime, every top-5 `entity_planner` member fails (0.84–0.93; worst worlds 0.20–0.68).
  - The v2-world rows differ from EXP-0047 / EXP-0048 (median +57 units) because of the rules alone: 52 jobs replayed
    under no rule equal the records.
- **Consequence.** The v2 worlds cannot discriminate a candidate under the new rules; the region weight and the v2
  worlds' place in v3 go to the director (design Open Questions 1–3) before the screen (7.1), which also waits for Z.
- **Cost.** One Hetzner ccx53: suite 3,776 passed; pilot 11.44 vCPU-h (estimate 12.58, stop 18.86); worker life 14.27.

### Which worlds decide under v3? (pre-screen, EXP-0149)

- **Question.** With the v2 worlds saturated (EXP-0148), the user chose "hard worlds decide" (R9): the v2 worlds become
  guard worlds (no regression) and the deciding worlds are hard-family worlds kept by a pre-screen. Can the pre-screen
  fill the cells, and do its worlds leave room?
- **Setup.** Candidates from one stream per split, size and family (`ws_loaded` at 12 and 42, `ws_wide` at 42), played
  by `k5_rf5` × `makeable_split` (R 1) and × MWW (R 2) on 3 selection seeds; kept when both survive and the better
  fill is in [0.50, 0.93 calm / 0.88 shocked); then the pilot roster on the kept development worlds. Not an
  acceptance read.
- **Result.** 328 candidates played, 84 kept, the selection locked (`acaa60c4…`). The hand-written stacks fill most
  candidates above the line; development 12-producer shocked keeps 3 of 4 gate worlds, `ws_loaded` 42 passes its
  shortfall to `ws_wide`, nothing is trimmed. On the kept worlds every units margin is attainable (perfect-fill
  1.17–1.64) and headroom is 0.81–0.89. The full-order clause fails every `entity_planner` member and `k5_rf5` ×
  `makeable_split` on 12 shocked (0.886). Replicate noise on the guard worlds is ≤ 1.2% under both no-regression
  measures, so G = 0.98 sits outside it.
- **Consequence.** The director fixes G and re-plans 7.1 on the new set (one wave of the draft roster ≈ 123 compute
  vCPU-h; two waves with a pilot-size W2 on the 42-producer gate worlds ≈ 41, ≈ 26 with the 42-producer guard worlds at
  one episode).
- **Cost.** One Hetzner ccx53: suite 3,802 passed; run 21.4 vCPU-h of a 37 stop; worker life 24.6.

## 18. Rebuild: what the DAgger student should imitate (EXP-0164 parts 6–7, EXP-0166, EXP-0168, EXP-0169 and its amendments)

- **The question.** DAgger's student of the forecast teacher (EXP-0164) played short of the base stack because its
  replenish head asks too little. 59.1 and 59.2 (EXP-0164 parts 6 and 7) found the head flat on held-out loaded worlds
  whatever the loss form or the trunk; the events located the closed-loop loss at the intermediate tier, which buys
  half the raw inputs, because the teacher buys in batches chosen by a plan over all producers and a head that sees one
  producer returns their mean (rebuild ruling 64).
- **The fund rule.** EXP-0166 read the teachers on V under the fund rule of new world sets (`spend_receipts` +
  `fund_use = asked`, ADR-0076): the stage-B teacher is ahead of R at 12 in both cells (+664 calm, +1,676 shocked) and
  at 42 on V calm, with no death; it labels DAgger.
- **The target (EXP-0168).** Played only, no fit: the stage-B teacher keeps its whole edge over R on T-hard when its
  input quantities are replaced by `q:level` (its plan's consumption over three cycles net of stock and inbound,
  100.7%), not by the mean of its asks (15%) nor by the reference rule's quantities (−25%); and the student's mean rule
  holds within 3% of the base stack on 5 of 6 held-out loaded T worlds (its failure is V's level range). **The batches
  are not what carries the teacher's edge; a quantity a producer can compute is.**
- **Consequence.** The labeller becomes the stage-B teacher with level buying, read on V at 12 before it labels
  anything; the student's quantity head predicts the level (ruling 64).
- **The level student (EXP-0169).** The labeller holds on V (level with the stage-B teacher, ahead of R); a level head,
  started as the base stack (form A) or fresh (form B), tracks the level offline on held-out loaded T (loss 0.58–0.69 of
  a constant's, slope ≈ 1), yet in closed loop both forms fall to 0.33–0.66 of the base stack on V calm-007 and calm-020
  and stop at phase 1's gate. The events show the intermediate tier buying 29–57% of the labeller's raw inputs in orders
  of 3–4 units, shrinking over the episode on calm-007. Open: a T→V gap in the predicted level, or a closed-loop spiral
  (low buying, low consumption, low planned level); the labels on the gate plays against the student's asks discriminate.
  The next move is the director's (ruling 66).
- **The cramped states and DAgger (EXP-0169's probe and amendments, rulings 67–69).** The level student lost on V because
  its expansion head never fired. Its asks were cut to an inventory limit it never raised: with the labeller's
  expansion bit swapped in, it reached 1.00–1.09 of the base stack. A rate decode of the bit did not help, because the
  head's probability did not move with the need on the student's own states, and round 0 holds no such state. Running
  the rounds (round 1 labels the student's cramped states, plus two own-state inputs on the toggles' head) fixed it.
  The second student clears every gate world at 0.97. The third student delivers 0.989 of the labeller's units on V
  at 12 (closure 0.96), is ahead of R by 3 SE and level with the base stack by the 3 SE rule (2.8 SE; the labeller
  itself is at 2.97 SE). **The lesson: a gate behind round 0 judges a student on states it was never labelled on; the
  procedure is read after the rounds that label them.**
- **The transfer to 42 (EXP-0170, ruling 70).** The candidate trained at 12 only does not hold at 42: on 8 of 9
  world-episodes it never expands its inventory limit (asks bound on 76% of producer-cycles; inputs past the
  normaliser's clip on up to 95% of decisions) and delivers 0.11–0.69 of R; on the one it expands, 1.045. The
  pre-stated label reads `transfers` because the 3 SE floor over 4 calm worlds is too wide to call it (−1.6 SE). The
  12-only training leaves the 42-producer states unlabelled, the same shift the rounds closed at 12.
- **The probe at 42 (EXP-0171, ruling 71).** Firing the expansion bit from the producer's own cuts lifts the 42-producer
  world-episodes from 0.11–0.69 to 0.63–0.94 of R; showing the three raw producer counts at the fitted size does not turn
  the expansion on. With the asks passing, the final tier's level head asks a third to two-thirds of the labeller's
  level: at 42 the collapse is the expansion head and, beneath it, the final tier's level.
- **DAgger at 42, round A (EXP-0172, rulings 72–73).** The first DAgger round on 42-producer training worlds (16
  world-episodes, `s2` and a reactive-expansion driver, labels every eighth cycle; the 12-producer labels kept) gives
  `s3`: +58% over `s2` on the held-out training worlds, 0.55–1.04 of R on V-42 (from 0.11–0.69), parity at 12; but 1 of
  9 at 0.95 of R (`not_yet_at_42`). Sparse labels keep the levels unbiased (tier sums 1.000 / 1.003) and miss early
  investments (cycle 10: 17 / 15 restorations / upgrades against 42 / 42); the row-level spread at 42 is the plan's
  arbitrary choice between like producers (DIAGNOSTICS 67). Round B (every cycle solved to 16, then every eighth) is
  ordered by the pre-stated rule.
- **Round B (EXP-0173, ruling 74).** Driven by `s3` with dense early labels, round B's labels carry a higher
  intermediate level on `ws_wide` (6.60 against round A's `s2`-driven 4.29), but `s4` keeps `s3`'s level and loses
  1.9% at the gate (`no_convergence`). Together with ruling 75's finding (the default acceptance takes orders without
  inputs, which labels do not teach), more rounds of the same kind are not the remedy at 42.
- **The accept arm (EXP-0174, rulings 75-76).** Played on `s3`, a stock-net accept rule (decline a composite bid the
  stock net of promised inputs cannot cover) removes the accepted-then-failed loss and lifts `s3` from 0.853 to 0.935
  of R at 42 (orders in full 0.51 to 0.71), but reaches 0.95 on 3 of 9 world-episodes (`not_acceptance`): blind
  acceptance is about a tenth of the units at 42, not the whole gap.
- **The rule at 12 (EXP-0175, ruling 77 item 3).** Before the students learn the accept turn from the stock-net rule
  (ruling 77), `s2` played V at 12 with the rule: parity with its own recorded rows in both cells (0.990 / 0.972 pooled,
  no death, no guard worse; `accept_at_12`), every accepted-then-failed bid gone. The head's parallel stock input (net of
  the default's accepts, not the rule's own) agrees with the rule on 99.6% of the composites the default accepts. The
  accept head is taught at 12 and 42; round C follows.


- **Round C (EXP-0176, ruling 77 items 4-6).** Driven by `s3` with the stock-net rule and taught the accept turn from
  the rule's labels (a correction head, 0.999 agreement on held rows), `s5` is the first student to pass the gate at 42
  (+2.6% over `s3`) and reaches R pooled on V at 42 (0.992, paired parity; 1.16 x `s3`; orders in full 0.79), one
  world-episode short of the line (6 of 9 at 0.95, `not_yet_at_42`); the `ws_wide` calm worlds stay behind (0.84,
  0.91). At 12 no regression in units, lower working capacity at the end on calm worlds. The labels did not rise
  (5.43, the prediction > 5.50 not met).
- **The record read and the orderer swap (ruling 78; EXP-0176's section, EXP-0177).** The record shows `s5` losing its
  consumer units at the final tier by declining orders it holds no inputs for (final-tier level 7.05 against the
  labeller's 21.76), while a like producer could have made them; but a like producer could have made nearly every lost
  order of every stack, so the measure alone does not discriminate. The swap does: neither the base stack's orderer nor
  `makeable_split` lifts `s5` (both `not_routing`, both below `s5` pooled). Routing is not the cause; the final tier's
  lean level is the open reading.
- **The labels read and the level arms (rulings 79-80; EXP-0176's sections, EXP-0178).** Counted once per order, round
  C's final-tier labels hold about the routed need (1.144, `split_only`) but bear no relation to the orders each
  producer receives (correlation 0.057). Raising only the final tier's level in play lifts `s5` to the line at 42: 3 x
  the input need of the orders a producer is sent (`follow:1`) on 9 of 9, pooled 1.046 of R, full orders 1.040 of R's;
  `s5`'s level x 1.5 on 8 of 9 (`more_stock_enough`). The thin final-tier stock was the cause; the labeller variant is
  designed from the arm that lifts (ruling 80).
- **The relabelled fit (EXP-0179, ruling 81): the line met at 42.** The final tier's level labels of every round's
  records were replaced by `follow:1`'s rule on each record's own columns (3 x the routed input need; exact because every
  final product has one input) and `s5` refitted with one more zero-weight own-state input: `s6` passes the gate
  (+11.6%), holds at 42 (9 of 9 at 0.95 of R, pooled 1.053, full orders 1.044 of R's, no death) and stays ahead of R at
  12. The first learned stack to meet the pre-stated line at 42.
- **The buffer check (EXP-0192, ruling 87): the thin stock confirmed as the cause on set v4.** EXP-0190 rejected `s6`
  on set v4 (shocked guards 0.959, worst fill 0.933) and its events named a thin input stock that follows demand
  (DIAGNOSTICS 72). Flooring `s6`'s level target in play at 2 × the largest input need of the 14 cycles before, on
  both composite tiers, lifts the shocked guards to 0.995 / 0.989 and the hard worlds too (`dev-ws_heavy-12-calm-01`
  0.936 → 1.089), with no flag. Either tier alone, or half the dose, does not clear. Next: both tiers' level heads
  refitted with the floor in their labels, then the development report on set v4 again.
- **The arm read at 42 (EXP-0193, ruling 88): the floored arm clears set v4's development verdict.** Read by reuse of
  EXP-0190's member rows (the arm and its twins played, the roster not; three checks held), `buf:peak` passes every
  clause at 12 and 42: hard cells 1.125 / 1.179 / 1.209 / 1.116, no losing gate world, shocked guards 0.994 / 0.994
  with worst fill 0.989 / 0.972, no death. Each of `s6`'s four failing clauses in EXP-0190 now passes. Next: the refit
  `s7` (a learned floor and press fitted to the arm on fresh training worlds) and its read, with fidelity to this arm
  per cell.
- **The refit `s7` (EXP-0194, EXP-0195; ruling 88): the first learned stack to clear set v4's development verdict.**
  `s6` with two learned units, a floor on its level target and a press on its expansion toggle, fitted on the floored
  arm's plays over fresh training worlds (six parameters, every other weight frozen), lands on the arm's rule
  (g 0.999, k 2.001, threshold 0.786 against 0.8). Read by reuse, it passes every clause at 12 and 42 (hard cells
  1.139 / 1.172 / 1.200 / 1.112, shocked guards 0.994 / 0.994, no death) and holds fidelity to the arm in every cell
  (`refit_done`). Thin: `ws_heavy` 42 shocked at 0.996 of the arm (break-even 0.986), guard 42 shocked run-down 0.950
  against 0.95. Next: the sealed read, the director's to order.
- **The sealed read of `s7` (EXP-0196; add-sealed-read-v4, set v4.1): `accept`.** One full play on the never-played
  sealed split (the 46 members and `s7` with its twins, 32,576 jobs; the development checks equal first). Every
  clause passes at 12 and 42: hard cells 1.236 / 1.243 / 1.199 / 1.364, no gate world below the hindsight baseline,
  shocked guards 0.995 / 0.995 with worst fill 0.988 / 0.971, guard run-down ≥ 0.980, no death. The first of at most
  three sealed reads on set v4.1. Next: the director's promotion of `s7` to champion.
- **Arc closed: the first learned champion on set v4.1 (rebuild ruling 91, 2026-12-20).** The director promoted `s7`
  on EXP-0196's `accept`, in force on a green unconditional `full`; the sealed ledger's entry 1 of 3 is closed. The
  record is `tokenomics/champion_rebuilt.json`. What it is not: it is not learned from reward (every part imitates
  a planner or a hand-written rule, and its last step came from a director's diagnosis), it sits at 0.96 to 0.99 of
  the labeller on the development worlds, and it has been read on two families under one set of world rules. What
  follows the first champion is the user's question; no stack work is ordered before that answer.
- **Arc opened: the second champion iteration, its headroom map (EXP-0197, add-champion-iteration-2 D2, 2026-12-26).**
  The user chose a second iteration on the present worlds, by a search on the result (D3). The map plays `s7` on fresh
  worlds under set v4's rules. At 12 it leaves room on about one world in nine (`room_exists`: 0.115 heavy, 0.105 world
  space, both just over the 0.10 line), concentrated in bursty demand, the thinnest choice and low capacity. There the
  labeller is still about 8% ahead of it (`labeller_ahead`, 0.924), and the units are lost to declined sub-orders and
  outbid bids in about equal parts. At 42 it fills almost everything (`room_thin`, 1 of 32). Next: the gate-world
  question to the user and the search's signal check (D3, stage 0).
- **The behind-region (EXP-0198): two causes.** On the 14 worlds where `s7` is behind a member, `s6` is near the
  member on 6 of 13 and behind on 7 (`mixed`). On four of them the two-tier floor `s7` learned drags the fill down by
  0.25-0.37 where a floor on one tier alone does not, which fits the director's hypothesis of floors computed on asks
  already inflated by the tier below. The dead world dies under `s6` as well; only the final-tier floor survives it.
- **The search's signal check (EXP-0199, D3 stage 0): `direction_only`.** In search space v1 (26 numbers on top of
  `s7`), 24 antithetic pairs give a strongly reproducible direction (correlation 0.851 across two halves of the worlds,
  null 0.338). Steps along it do not raise the fill above `s7`'s and do raise the guard penalties, so `s7` sits near a
  local optimum of these numbers. Under D3 the search does not run as planned; the events go to the director, and the
  fallback (the hindsight planner's value targets) to the user.
