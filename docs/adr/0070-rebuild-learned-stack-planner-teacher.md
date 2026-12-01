# ADR-0070: The learned stack is rebuilt with a planner as the teacher

Status: **accepted by the user on 2026-12-01** (the learning method, asked with the tool; his words are in
`/srv/research/tokenomics/openspec/changes/rebuild-learned-stack/notes/user-decisions.md`). Built by the change `rebuild-learned-stack`.

## Context
- New world sets use the budget-first fund (ADR-0068) and partial delivery (ADR-0069). The learned stack `f40_v15`
  was imitated and trained under the old rules.
- Under the new rules the strongest hand-written stack fills the standard worlds (EXP-0148) and loses 12 to 43% of
  the ordered units on the gate's hard worlds (EXP-0149). The diagnosed loss (DIAGNOSTICS 45, EXP-0141): inputs that
  would have arrived in time had every recipe level reacted to the demand already visible.
- The learning-signal audit found no reproducible gradient for more delivered units from the investment gates or
  from input buying (EXP-0138), unstable effects of the accept turn (EXP-0133) and a flat orderer gradient
  (EXP-0134). Evolution strategies plateaued (EXP-0090 to EXP-0097).
- The user's rule of 2026-11-06: no more hand-written policy tweaks; the goal is agents trained by themselves that
  match or beat the best hand-written completion.

## Decision
1. **The stack is rebuilt in stages, each behind a pre-registered check:** imitation of the two strongest
   hand-written stacks under the new rules; the hindsight plan ceiling; a visible-demand planner as the teacher
   (DAgger); RL for the accept turn; the gate.
2. **A hand-written optimiser is a teacher only.** The visible-demand planner labels decisions and is played as a
   stack to measure it. It never runs in the deployed stack and never enters the gate's roster.
3. **The teacher sees only what an agent could be shown:** the orders already placed and the present states. It
   reads no future demand and no shock schedule, because demand cannot be forecast from its past (EXP-0145,
   addendum 2) and a teacher that looks ahead would teach what cannot be learned.
4. **The ceiling comes first and can stop the path.** If a planner with hindsight cannot reach the gate's margins,
   the question returns to the user before any teacher is built.
5. **The accept turn is learned with a local term:** plus the units of accepted bids delivered within the order's
   lifetime, minus c times the units of accepted bids that fail. It is a training signal in the training code, never
   a token balance and never a gate measure. Orders delivered in full stay the gate's guard.
6. **Success** is parity with the reference members on the rebuild's validation worlds first, and the frozen gate's
   verdict last.

## Considered options
- **Imitation, then RL on local short-horizon terms, without a planner** (option A). Cheaper, but it leaves input
  buying and the market view to a gradient that was not found under the old rules.
- **The ceiling read alone, then decide** (option C). It is stage 2 of the chosen path.
- Rejected with evidence: labels from forked rollouts (EXP-0133), evolution strategies (EXP-0090 to EXP-0097), more
  score-function variants with a critic (EXP-0132, DIAGNOSTICS 39).

## Consequences
- New components: the per-episode and per-cycle linear programs (`eval/`), new training modules, a gate subject.
- A central planner can use coordination that agents acting apart cannot reproduce; the teacher read and DAgger's
  closure measure how much is lost.
- The planner is a 12-producer method first; 42 producers rest on the topology-agnostic network.
- Tranche RB = 150 vCPU-h.
