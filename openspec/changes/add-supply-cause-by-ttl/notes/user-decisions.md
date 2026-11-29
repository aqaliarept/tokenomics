# User decisions: add-supply-cause-by-ttl

- 2026-11-29 (user, in the director thread, after the director reported the structural fact behind
  add-input-timing-split and named two candidates: an observation change that passes demand up the recipe, or
  a read of why the chain does not run when the calendar allows it): **"Второй вопрос наиболее интересен и
  лучше диагностировать его прежде чем менять наблюдения агентов"**. That directs this change: diagnose first,
  no observation change before its result.
- 2026-11-29 (user, in the director thread, after the plan was reported): **"Добавь TTL 10 ради эксперимента"**.
  TTL 10 is added at 12 producers as a reported limit case. It needs the domain's TTL cap raised from 4 to 10
  (the default stays 2; a short ADR) and the supply observer's history made longer. The tranche rises from 20
  to 30 vCPU-h and the estimate from about 11 to about 17, under the compute authority below.
- 2026-11-29 (user): offered **"Можно уменьшить TTL до восьми если это избавит от необходимости модифицировать
  движек"**. The director checked: the domain refuses any TTL above 4 through one validation constant
  (`MAX_ORDER_TTL`, used only in `domain/config.py` and one test), so TTL 8 and TTL 10 need the same one-bound
  change and no change of the simulation's logic; TTL 8 would only spare the supply observer's history
  parameter. Asked with three options (TTL 8; TTL 10 as planned; no domain change, TTL 4 the maximum), the
  user chose **"TTL 10, как в плане"**. The plan stands as written.
- 2026-11-29 (**director rulings before the v32 freeze**, on the superviser's five rule questions after task 1.3;
  none asked of the user): "never bid" stays a ninth class; a tied bootstrap draw counts for neither class; the
  timing recorder's own checks drop only its tables; a consistency failure on a reported-only cell (TTL 10,
  42 producers) drops only that cell's tables, while a neutrality failure anywhere invalidates the run;
  `f40_v15` is judged on the deciding cells only. All five as the superviser recommended.
- 2026-11-29 (user, on the director's hypothesis that the fund's split may be the hidden limit): **"Да про фонд
  интересная идея, это сейчас хардкоженное правило и возможно его нужно сделать адаптивным или третьим типом
  агентов"**. No rule changes in this change. The director added a reported-only fund accounting recorder to
  this read (v32 is re-frozen before any run), so that the idea rests on measurements: whether the fund binds,
  and whether tokens go unspent at some producers while others' needs go unfunded.
- **Compute authority** (user, 2026-11-27): up to 100 vCPU-h per day without asking. The tranche of sizing.md is
  set under it.
- **Planning assumptions the user has not been asked about** (raise them if they matter):
  - The diagnosis reuses the supply observer of EXP-0074 and adds a chain timing table; it does not build a new
    classifier.
  - The learned arm that must be read is `f40_def` (the learned producer and orderer with default turns), which
    carried +434 of the deployed stack's +479 units over the bar at 12 producers in EXP-0137. The deployed
    stack `f40_v15` is read only if the observer is consistent under its learned turn heads.
  - 12 producers decide; 42 producers are reported on a reduced set and are the first cut.
  - The stacks are not rebuilt for TTL 3 or 4, as in EXP-0139.
  - The change starts after add-input-timing-split's read is reported (one stream of work).
- **Planning assumption on TTL 10:** its tables are reported and decide nothing; the deciding reading stays the
  cause at TTL 3. A learned arm that cannot play TTL 10 is reported as not played there.
- **Not decided, and outside this change:** any change of what agents observe (an ADR, the user's call); a
  learning change for the input-buying head; the planner with dual prices; a change of the default TTL.
