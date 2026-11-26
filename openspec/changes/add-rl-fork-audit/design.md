# Design: add-rl-fork-audit

## Context

See proposal.md for the motivation and `/srv/research/tokenomics/docs/research/rl-fork-audit-plan.md` for the
check of the source proposals against the record. What shapes the approach:

- **The policy under audit** is M6's result: F40 (the producer after 40 critic-free RL iterations on its
  investment gates, with the start model's input buying) plus the v15 imitated producer-turn heads, loaded
  from `/srv/research/tokenomics/experiments/EXP-0126-m6-turn-imitation-v15/artifacts/models.pt`. It plays only
  through `m6_onpolicy.deployed_policies` (DIAGNOSTICS 37). The orderer is EXP-0100's, frozen, with a keyed
  softmax draw.
- **E3** is M6's gradient estimator: 4 same-seed siblings, each sibling's per-cycle return-to-go against the
  mean of the other three. **n80** is the seeds per half-sample for 80% detection power.
- **Recorded data.** EXP-0129 (EXP-0100's start) and EXP-0130 (F40's start) each hold 24 seeds × 4 siblings:
  per-decision `producer_emb` (N × 128) and `producer_score` (N × 256 projected score) in local, untracked
  npz files, per-cycle rewards in `episode_rows.jsonl`, the measured |∇J| in `reading.json`. The 24 seeds are
  10 `ws-atlas-v1-12-*` and 14 `ws-m4-es-train-v1-12-*` world-episodes, all train split.
- **Timings** (EXP-0130): 4.0 s per unscored 12-producer episode, 10.2 s per scored one. Deep-copy cost per
  fork is unmeasured.
- **Known hazards:** a deep copy shares the closure with which the potential tracker and the routing tracer
  wrap `System.complete_cycle` (DIAGNOSTICS 22); `env/future_fork.py` refuses moving-hit and regime-switch
  demand patterns.
- **Earlier evidence that bounds expectations:** E4, a learned per-agent value baseline, was worse than E3
  (n80 > 384 against 48; EXP-0112). The user's report of 2026-11-09 estimates the remaining gain of gate
  training at 12 producers at +60 to +90 units per episode, about the size of EXP-0131's floor (83.7).

## Goals / Non-Goals

**Goals:**
- Say, per decision class, which meaning of "flat" holds from F40: saturation, exhausted advantage or
  cancellation.
- Close or admit, with a number, each of the three source proposals: a state baseline (0b), averaged
  expected-outcome labels (0a), fork-based credit (stage 1).
- Leave a fork audit driver that a later label collector can reuse.

**Non-Goals:**
- Any training, any new policy, any hand-written rule.
- A dynamics or world model.
- Reopening EXP-0041 or the routing teacher of EXP-0036 to EXP-0040.
- A change to the roster, registry, champion or gate parameter files.
- A 42-producer deciding read (42 is a small reported sample).

## Decisions

### D1. Diagnose in three stages; no stage starts training
Stage 0a and 0b read recorded data, stage 1 forks the simulator, and stage 2 (D12) is described but not tasked.
- **Why:** every variance reducer leaves a true-zero gradient at zero, so funding a learner before the cause is
  measured can spend a tranche on the wrong fix.
- **Alternative rejected:** a counterfactual-gradient training pilot. It would confound "no gain" between an
  exhausted policy and a weak estimator.

### D2. Stage 0a: read EXP-0040's labels by cross-half regret
- **Input:** `continuation_labels.csv` of EXP-0040 (git-lfs, SHA-256 `20aa3713…c30c9e`, 36,828 rows; columns
  `decision_index, task_id, seed, cycle, agent, order_id, stream_index, decision_digest, cycle_quartile,
  sample_class, actor_best_producer, producer_id, continuation_id, label`). `continuation_id` −1 is the
  original-suffix control and 0–31 are the resampled continuations. Scope: the 325 `signal` decisions,
  labels decision-centred, winners tie-aware.
- **Method:** 100 deterministic balanced splits of ids 0–31 into halves A and B. Select the candidate with the
  best mean on A and score it on B as EXP-0040 scored regret (against each continuation's own best, averaged).
  Score the actor's choice and a uniform random choice on the same B.
- **Rule:** `usable` if on all 3 tasks the cross-half regret is ≥ 25% below the actor's, and ≥ 10% below on
  every trajectory seed; else `not_usable`.
- **Descriptive only:** regret against B's best mean candidate; Pearson of the centred candidate means between
  halves; Jensen–Shannon divergence between softmax(mean / τ), τ = 1, 2, 4 units; winner overlap on decisions
  whose top-two margin exceeds twice its standard error; cross-half regret at 2, 4, 8, 16 continuations per
  half (the K curve).
- **Why this metric:** EXP-0040's gate required the same winner in both halves. A winner that flips between
  near-equal candidates fails that gate while costing nothing. For a regression target, zero-mean label noise
  costs data, not correctness; what matters is whether a choice made on one sample holds on another.
- **Consequence:** `usable` admits the averaged expected outcome as a target form for D12's branch 2A and the K
  curve sizes it. It reopens nothing: whether that label is a function of the observation (DIAGNOSTICS 12) is
  untested, and EXP-0040's stack is obsolete.
- **Where:** a standalone artifact-only analyzer, `tokenomics/tokenomics/eval/rollout_target_reread.py` (the
  original, `eval.rollout_target_stability`, is on branch `archive-1`). It lives in the package because the pod
  driver syncs only `tokenomics/`. Before the new metric it reproduces EXP-0040's recorded
  `metrics_by_task.csv` (parity), so its regret definition is the registered one.

### D3. Stage 0b: estimator E5, a within-seed state control variate
- **Definition.** For a decision of sibling i at cycle t:
  A5 = (G_t^i − mean_{j≠i} G_t^j) − (V̂(x^i) − mean_{j≠i} V̂(x^j)).
- **Inputs x** must be fixed before the decision's action is sampled. Default: the acting agent's own
  embedding, the mean- and max-pooled producer embeddings of cycle t − 1, and t / H. The implementer confirms
  in the recording code (`m6_stage0c.rollout_job`, `m6_onpolicy.OnPolicy._record`) that embeddings are
  pre-action.
- **Fit.** V̂ regresses the within-seed-centred return-to-go on within-seed-centred inputs, cross-fitted by seed
  halves, with the ridge strength chosen on the fitting half only. Two models: ridge, and one non-linear model.
- **Rule:** `helps` if E5's n80 from F40's start (EXP-0130's rows and |∇J|) is ≤ 96; `no_help` if ≥ 192;
  between is `partial` (reported, no licence). EXP-0129's rows are the positive control, reported.
- **Reported:** held-out explained variance of the within-seed-centred return-to-go, the per-seed noise RMS of
  E3 and E5, the cosine between the pooled E3 and E5 gradients, `m6_power`'s planted-signal check for E5.
- **Why not E4 again:** E4 replaced the sibling mean with a local value and lost the 98% of variance the
  sibling mean removes. E5 keeps the sibling mean and removes only the part caused by siblings' states drifting
  apart, which is the only term a state baseline can reach.
- **Consequence:** `no_help` closes value critics of every form (one per topology, shared GNN) for the gates
  from F40's start; the result says whether the state fails to predict the drift, or predicts it while the
  noise is later-action noise. `helps` admits a state baseline as a variance reducer, usable only if stage 1
  finds a gradient worth following.
- **Where:** `tokenomics/tokenomics/train/m6_e5.py`, on the `m6_stage0b` / `m6_power` machinery. Before E5 it
  reproduces E3's recorded n80 (384 from EXP-0130's rows, 96 from EXP-0129's), so the noise model is the
  recorded one. It also writes the advantage second moments E[A²] of E3 and E5, which D9 needs.

### D4. Fork semantics: one changed decision, greedy deployed continuation, full horizon
- The base episode is the deployed policy, greedy. A fork changes one decision and continues with the deployed
  policy and identical draw keys to the end of the episode. The deployed policy is deterministic given its
  keys, so the unchanged branch is the base episode and each fork costs one partial episode.
- **Δ** = changed branch − base, in consumer units (primary), in the training reward, and in the side effects
  (end capacity ratio, starvation, holding, deaths).
- **Why greedy continuation:** it answers the policy-improvement question for the policy that is deployed, with
  no sampling noise. The tempered training policy is played only on a subsample, to compare forks with E3 (D9).
- **Why full horizon and not 20-cycle forks:** a restore or upgrade pays off many cycles later, so a short fork
  mislabels it, and at 12 producers a full-horizon fork costs about 2 s on average.

### D5. Decision classes, alternatives and coordinated moves

| Class | Alternative |
|---|---|
| restore, upgrade, expand | flip the gate bit |
| accept bit | flip one routed bid's accept bit |
| bid / claim priority, fund order | swap two adjacent items in the scored order |
| replenish | fraction ± δ, clipped to [0, 1]; δ = 0.10 |
| routing | the whole order to the orderer's second-ranked producer |

- **Reading classes.** Three classes get a reading: `gates` (restore, upgrade and expand pooled, each also
  reported alone), `accept_turn` (accept bits and bid / claim priority swaps) and `routing`. Fund order and
  replenish are sampled thinly and reported only; the tranche does not pay for a reading on them.
- A change the domain refuses is `infeasible` and excluded. A branch ending in system death is flagged, and
  each class is reported with and without flagged forks, so a class is never carried by avoided catastrophes.
- **Coordinated moves:** (a) one gate held flipped for 5 consecutive cycles on one producer; (b) one gate
  flipped in the same cycle on every producer that declares the same product. Each is compared with the sum of
  the matching single flips.
- **Why coordinated moves:** if single changes are exhausted, the remaining question is whether finite,
  agreed moves still pay, which a gradient on single decisions cannot see.

### D6. The second future
- On a subsample, both branches are replayed with the demand after the fork cycle resampled by
  `env/future_fork.py`, the same resampled future in both branches.
- Worlds whose pattern the fork rule refuses (moving hit, regime switch) are left out of this subsample and
  counted. A pre-flight count (task 6.5) fixes the sample; if fewer than 12 of the 24 world-episodes can be
  forked, the pre-registration adds train-split world-episodes that can.
- Shocks keep their true schedule in both branches. Calm and shocked worlds are reported separately.
- **Alternative rejected:** posterior shock draws (ADR-0056) for every fork. It is the right rule for teacher
  labels and too costly for a diagnostic; D12 requires it of any later label collector.

### D7. Sample, sizes and stops
- World-episodes: EXP-0130's 24 seeds at 12 producers, so the recorded score files align. Control start:
  EXP-0100's (`/srv/research/tokenomics/experiments/EXP-0110-m6-stage0/artifacts/start_models.pt`, default
  turns), gates only, 12 of the seeds. 42 producers: 4 train-split world-episodes, reported only.
- Sampling is stratified by class, by the action taken and by cycle tercile, uniform over agents,
  deterministic from a pinned seed.
- Sizes, the timing seed and the reduction order are in sizing.md. The pre-registration freezes the size
  **rule** (default sizes, reduction order, floors) before the timing seed; the run's sizes then follow
  mechanically from the timing, so no size is chosen after data. The hard stop is 1.5 × the timed estimate,
  counted from job start. The driver saves per segment and resumes.
- **Floor:** each reading class needs ≥ 250 second-future forks. If the registered rule cannot reach that
  inside the tranche, the audit does not run and the implementer reports to the user.
- Stage 0's two reads run on small pods, because every experiment record is produced off this machine
  (sizing.md); the whole change stays inside the 10 vCPU-h tranche.

### D8. Readings per decision class
- A fork is non-zero when |Δ units| ≥ 1.
- **H1, the single-change headroom:** on the second-future subsample, the mean over forks of the second
  future's Δ where the first future's Δ is positive, times the class's decisions per episode. It is what a
  selector that knows the state and not the future would gain from single changes, if the gains add. The same
  quantity on the realised future alone is the clairvoyant bound, reported only.
- **Sign agreement:** among forks non-zero in both futures, the share with the same sign of Δ.
- **Probes (DIAGNOSTICS 12):** predict Δ from the acting agent's own features (local) and from the pooled
  features of all agents (global); ridge and kNN, leave-one-world-out. A probe passes if the rule "change when
  the predicted Δ is positive" has a held-out mean realised Δ above 2 standard errors and recovers ≥ 25% of H1.
- F_ref = 83.7 units per episode (EXP-0131's floor at 12).

| Reading | Rule |
|---|---|
| `exhausted` | H1 ≤ F_ref / 2, and no probe passes |
| `hidden_headroom` | H1 > F_ref, sign agreement ≥ 0.7, the local probe passes |
| `global_only` | H1 > F_ref, sign agreement ≥ 0.7, only the global probe passes |
| `unstable` | H1 > F_ref, and sign agreement < 0.7 or no probe passes |
| `inconclusive` | anything else |

- **`coordinated_only`** (a run-level reading): every single-change class is `exhausted`, and the coordinated
  moves' H1 exceeds F_ref with sign agreement ≥ 0.7.
- These are the defaults. The pre-registration freezes them; a change before data goes to the user.

### D9. Reported, never deciding
- RMS Δ of the gates from F40 against the control start. A ratio ≤ 0.5 matches EXP-0130's flat reading; ≥ 0.7
  says that reading was estimation noise.
- The share of exactly-zero forks and the share of Σ|Δ| carried by the top 5% of forks.
- Per-world mean Δ and its sign consistency between worlds (cancellation across worlds).
- **Forks against E3 at equal compute:** E[A²] per class from the recorded score files, the variance of Δ under
  the tempered training policy (2 paired draws on a 5% subsample), and the timed cost per fork, with the
  derivation written out. The user's report estimates that forks win when Var(Δ) < E[A²] / 15 for 20-cycle
  forks; the result recomputes the line for full-horizon forks.
- The 42-producer sample and every side-effect delta.

### D10. Validity guards
- Forks detach the potential tracker and any tracer before the deep copy, re-attach on the fork, and pass
  `assert_forkable`.
- 2% of sampled decisions are null forks; any non-zero null fork makes the run `invalid` (exit 2).
- A real run refuses without the pinned pre-registration, the registered checkpoint SHA-256s, a 40-hex source
  commit, and train-split worlds only. `--dry-run` allows a tiny subset and marks the output as not a reading.
- The env's default behaviour stays byte-identical (goldens).

### D11. Where code and records live
- Drivers: `tokenomics/tokenomics/train/m6_fork_audit.py` (stage 1), `tokenomics/tokenomics/train/m6_e5.py`
  (0b), `tokenomics/tokenomics/eval/rollout_target_reread.py` (0a); tests in `tokenomics/tests/`.
- Pre-registrations: `tokenomics/tokenomics/train/registry/m6_prereg_v21.json` (0a), `v22` (0b), `v23`
  (audit), SHA pinned in each driver, as v5–v20.
- Ledger and decisions: this change's `notes/` (the tranche is new, not M6-A's).
- One EXP directory per pod run and for 0b; 0a is an addendum in EXP-0040's `RESULT.md` with outputs under its
  `artifacts/reread/`.
- **Why a new change and not more tasks in add-m6-joint-mpg-gnn:** M6's ladder is closed with its result;
  this is a diagnostic with its own tranche and its own capability.

### D12. Stage 2 branches (described, not tasked, not licensed)
Each needs its own proposal naming stage 1's reading, and a tranche from the user.
- **2A, after `hidden_headroom`: search, then distil.** Fork labels on states the current policy visits; many
  states with few resampled futures each (0a's K curve); the target is the expected Δ as a soft label on the
  one head concerned, anchored to F40 by a KL term. Labels on shocked worlds use posterior forks
  (development-audit, "Teacher labels depend only on observable information"). The verdict is a paired
  closed-loop gate against F40, never label agreement (DIAGNOSTICS 34); hard irreversible limits need care
  (DIAGNOSTICS 33).
- **2B, after `global_only`:** a ΔQ model on the global graph trained on fork outcomes, validated by its
  ranking against held-out forks before any use; and an observation ladder under DIAGNOSTICS 12 and ADR-0058.
  Which observation to add is the user's decision.
- **2C, after `coordinated_only`:** a low-dimensional macro parametrisation (gate biases per role or layer)
  searched by paired evolution strategies with finite steps (`train/producer_es.py`). M5's plateau is the
  caution.
- **After 0b `helps` and a gradient in stage 1:** E3 or fork advantages with the state baseline, sized by the
  new n80.
- **All `exhausted`:** RL at 12 producers stays closed with a measured reason; the user decides between an
  independent 42-producer read and training over a wider world space.

## Risks / Trade-offs

- [H1 assumes single-change gains add] → it is labelled an upper estimate; the coordinated moves measure one
  kind of non-additivity, and no training is licensed on H1 alone.
- [The probes see about 1,600 gate forks, 1,000 accept-turn forks and 700 routing forks at the default sizes,
  many of them exact zeros] → the zero share is reported, and a probe that cannot pass for lack of non-zero
  forks reads `inconclusive`, not `exhausted`.
- [On shocked worlds the second future keeps the true shock schedule, which is hidden information] → calm and
  shocked worlds are reported separately; a reading that holds only on shocked worlds is `inconclusive`.
- [Deep-copy cost per fork is unmeasured and could double the estimate] → the timing seed measures it before
  the pre-registration fixes the sizes; sizing.md has the reduction order.
- [A fork silently advancing the live episode would corrupt every Δ] → the independence test, the null forks
  and the base-episode equality check (spec "A fork is independent of the live episode").
- [0b uses actor embeddings, not the full global state] → a `no_help` is read with the non-linear model's
  explained variance, and the result states this limit.
- [The 24 seeds are the ones EXP-0130 measured, so the audit explains that reading and may not generalise] →
  per-world statistics are reported, and D12's branches re-sample worlds.
- [Stage 0b's inputs exist only on this machine, about 2.2 GB] → hashes in each experiment's `npz_sha256.txt`
  are checked before they are staged under `tokenomics/_pod_inputs/`, and the staged copy is deleted after
  the pull.

## Open Questions

- Whether the 14 `ws-m4-es-train-v1-12-*` worlds include refused demand patterns. Task 6.5 counts them before
  the pre-registration; the count changes the second-future sample, not the design.
- The exact break-even constant of forks against E3 for full-horizon forks. It is a reported derivation (D9)
  and decides nothing in this change.
