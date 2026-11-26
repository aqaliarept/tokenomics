# Plan: why is F40's start flat? Recorded-data checks, then a fork audit

Written 2026-11-26. **For execution this plan is superseded by the OpenSpec change
`/srv/research/tokenomics/openspec/changes/add-rl-fork-audit/`** (proposal, design, spec, tasks, sizing).
Where the two differ, the change wins. It differs in four places: stage 0's two reads run on small pods
inside the 10 vCPU-h tranche; the 0a analyzer lives in `eval/`, not in a probes directory; only three classes
get a reading (`gates`, `accept_turn`, `routing`), with fund order and replenish reported only; and the
default sizes are 150 forks per episode with a 40% second-future share. This document stays as the
background: sections 1–3 hold the check of the source proposals against the record.

## 0. Status and decisions

- **User decisions (2026-11-26, in chat):**
  - The RL track, closed on 2026-11-08, is reopened **for the fork audit only** (stage 1 below), with a
    **new tranche of 10 vCPU-h**.
  - Stage 2 (any training) is not licensed. It needs a proposal that names the cause stage 1 diagnosed, and
    a new tranche from the user.
- **Stage 0** uses recorded data only and needs no tranche.
- **Source of the proposals this plan answers:** a ChatGPT conversation the user supplied
  (`/home/research/.t3/userdata/attachments/116b9425-c819-45f5-b56e-e391449fc637-e83e932b-b1a8-48dc-aaf2-52a9326b933b-pdf.pdf`,
  35 pages, Russian; it may not persist). Section 2 summarises it, so the PDF is optional reading.

## 1. Goal and the diagnosed cause

**The project goal** is self-trained agents that match or beat the best hand-written stack. M6's result
already does: F40 + v15 turn heads reads `better` than k5_rf5 + MWWk by +608.4 consumer units per episode
at 12 producers (+18.3%, floor 83.7; EXP-0131). The question here is whether further RL has anything left
to gain, and by which method.

**Terms.**
- **F40:** the M6 producer after 40 critic-free RL iterations on its investment gates (restore / upgrade /
  expand), with the start model's input buying (replenish). **v15 heads:** its imitated producer-turn heads
  (accept bits, bid / claim priorities, fund order; ADR-0062).
- **E3:** the M6 gradient estimator. Each world seed is played by 4 siblings (same seed, different policy
  draws); each sibling's per-cycle return-to-go is compared with the mean of the other three.
- **n80:** the seeds per half-sample at which a gradient of the measured size is detected with 80%
  probability.
- **Fork:** a copy of the environment at one decision, played forward with that decision changed and every
  later random draw kept equal (common random numbers). **Δ** is the outcome of the changed branch minus the
  unchanged one.

**The cause this plan addresses is DIAGNOSTICS 39.** From F40's start the gate gradient is weaker than from
the start it was trained from: |∇J|² 4.0e4 (95% CI [2.2e1, 2.0e5]) against 2.1e5 ([4.9e4, 5.8e5]), with the
same noise, so E3's n80 rose from 96 to 384 (EXP-0129, EXP-0130). The signal fell; the noise did not rise.

"Flat" has three possible meanings, and they need different responses:

| Meaning | What it is | Response |
|---|---|---|
| Saturation | Changing a decision would matter, but the policy almost never samples the change | Forks or labels reach it; more seeds do not |
| Exhausted advantage | Changing a single decision no longer matters | Stop RL on that decision class |
| Cancellation | Changes matter, but their sign differs between states or worlds, so the mean gradient is near zero | Per-state labels, or a missing observation |

No record separates the three. A critic or any other variance reducer addresses none of them, because it
can only cut noise. So the plan measures the single-decision effects directly before any learner is funded.

## 2. The proposals, checked against the record

| Proposal in the source | What the record says | Where it goes in this plan |
|---|---|---|
| Counterfactual policy gradient: fork one decision ON / OFF, use p(1−p)·(G₁−G₀) | Not the same as E3, and never run. E3 samples every decision at once. The fork credit check D0.4 of the critic-free design was not run. | Stage 1 measures the fork effects. Whether forks beat E3 per vCPU-h is a reported reading of stage 1. |
| The teacher was verified by matching one hard top-1 action, which is random between near-equal actions | True only of the earliest probes (A0b). Later probes scored regret and value regression and still failed: A0f / A0g, A0w (deployed units), EXP-0008 (soft elite set), EXP-0038B, EXP-0039. | Stage 0a tests the part that is still open. |
| In EXP-0040 the winner is unstable but the preference structure may be stable | Partly visible in the recorded metrics. The mean-selector's regret changes by 0.26–0.40 between continuation halves, while its gain over the actor is 1.4–2.4. EXP-0041 was cancelled on winner overlap (0.60 / 0.60 / 0.74 against 0.80). | Stage 0a. |
| A GNN critic, or one critic per training topology with a shared portable actor | E4, a learned per-agent value baseline, was already worse than E3 (n80 > 384 against 48; held-out explained variance 0.06–0.34; EXP-0112). The sibling mean removes 98% of the return variance at 12 (D0.1). A per-topology critic fixes cross-topology generalisation, which is not the diagnosed cause. | Stage 0b tests the cheapest valid form. No critic is trained before it reads `helps`. |
| A ΔQ critic trained on fork outcomes; a GNN dynamics model | Depend on fork effects being present, stable and learnable. | Stage 2B, gated by stage 1. The dynamics model is out of scope (the simulator is cheap and exact). |

Two facts the source did not have:
- EXP-0038B and EXP-0039 trained on single-continuation labels. Those correlate with the 32-continuation
  mean at only 0.20–0.30 (EXP-0040), and every decision of a training seed shares the same future. The
  models fitted the seed's future, not the decision. Training on the averaged expected utility was never run.
  New labels should therefore be many states × few continuations with resampled futures, never few states ×
  many continuations.
- EXP-0040's stack is obsolete (`blend_0.5`, depth-3 mined worlds). On the current stack the orderer has no
  measurable return gradient (EXP-0111, EXP-0112), and the depth-2 routing teacher closes 0.1–3.3% of open
  worlds' room (EXP-0053). Nothing here reopens the old routing teacher.

## 3. Read first

- `/srv/research/tokenomics/CLAUDE.md`: the hard rules (cloud runs, root cause first, records, glossary).
- `/srv/research/tokenomics/docs/DIAGNOSTICS.md`: entries 11, 12, 22, 33, 35, 36, 37, 39.
- `/srv/research/tokenomics/experiments/HISTORY.md`: §8–§10 (teacher arcs), §16 (M6).
- `/srv/research/tokenomics/reports/Critic based RL alternatives.md`: the user's report of 2026-11-09. Its
  fork audit is stage 1's starting design.
- `/srv/research/tokenomics/docs/research/critic-free-team-learning.md`: E3's design and the fork cautions.
- `/srv/research/tokenomics/openspec/changes/add-m6-joint-mpg-gnn/notes/user-decisions.md` and
  `/srv/research/tokenomics/openspec/changes/add-m6-joint-mpg-gnn/notes/tranche-ledger.md`.
- Results: `/srv/research/tokenomics/experiments/EXP-0040-rollout-target-stability/RESULT.md` and
  `HANDOVER.md` (metric definitions), `EXP-0112-m6-stage0b`, `EXP-0129-m6-power-start`,
  `EXP-0130-m6-power-f40-gates`, `EXP-0131-m6-final-read` (each `RESULT.md`).
- Code, all under `/srv/research/tokenomics/tokenomics/tokenomics/`:
  - `train/m6_onpolicy.py`: the F40 + v15 composite and `deployed_policies` (the only deployed path);
  - `train/m6_stage0b.py`, `train/m6_stage0c.py`, `train/m6_power.py`: estimators E1–E4, the ±ε gradient
    measurement, n80;
  - `train/m6_diag_start.py`: the EXP-0129 / EXP-0130 configuration (gates only, full λ);
  - `env/future_fork.py`: `fork_future_demand`, `resample_future_demand`;
  - `eval/bounded_rollout_orderer.py`: deep-copy forks and `assert_forkable`;
  - `env/potential.py`, `env/producer_turns.py`.

## 4. Rules that bind every task

- **Pre-register before data.** Each reading's thresholds are frozen in
  `/srv/research/tokenomics/tokenomics/tokenomics/train/registry/m6_prereg_v21.json` and later versions,
  with the SHA-256 pinned in the driver, as v5–v20 are. The thresholds in section 5 are the defaults.
  Changing one before data needs the user; none changes after data.
- **Where things run.** Stage 0 is analysis of recorded files and stays local. Stage 1 runs on Runpod
  through `/srv/research/tokenomics/run_pod_training.py`. Local work on stage 1 is limited to tests and a
  dry run with every knob tiny.
- **Budget.** Stage 1 in total, including the timing seed and any retry, is ≤ 10 vCPU-h. Ask the user before
  exceeding it. The hard stop of a run is 1.5 × the estimate from the timing seed, counted from job start;
  abort after 5 minutes of setup and retry once. Created CPU pods have no volume, so pull results per
  segment. Pin the data center (EUR-IS-1 worked), prefer the largest secure CPU pod, never community.
  Run no local step while a pod bills.
- **Worlds.** Train-split world-episodes only. Use the 24 seeds of EXP-0130 at 12 producers, so the recorded
  score files align. Never the validation or held-out worlds.
- **Deployed path.** Every continuation plays the policy through `m6_onpolicy.deployed_policies`
  (DIAGNOSTICS 37).
- **Forks must be independent of the live episode** (DIAGNOSTICS 22). The potential tracker and any tracer
  wrap `System.complete_cycle` with a closure that a deep copy shares. Detach before forking, re-attach on
  the fork, and run `assert_forkable`.
- **No new learner in this plan.** No MAPPO, PPO or critic training, and no hand-written policy variants.
- **Code.** Type annotations, `from __future__ import annotations`, tests green
  (`cd /srv/research/tokenomics/tokenomics && ../.venv/bin/python -m pytest -q`), torch tests guarded.
  The LSP tool is the project's rule for code navigation.
- **Records.** A task is done when its `RESULT.md`, the `/srv/research/tokenomics/experiments/README.md`
  row, the ledger and, where an arc opens or closes, `HISTORY.md` and `DIAGNOSTICS.md` reflect it.
  Take the next free `EXP-NNNN` at launch (EXP-0132 is free today). Report results to the user in plain
  language first.

## 5. Tasks

### T0 [record][local] Open the records
- Add the 2026-11-26 decision to M6's `user-decisions.md`, quoting section 0.
- Add a ledger section for the new tranche (10 vCPU-h, fork audit only).

### Stage 0a: is EXP-0040's averaged label a usable target?

**Question.** EXP-0040 closed averaged-label training because two halves of the continuations often pick
different winners. Does a choice made on one half still do well on the other half? If it does, the winner
flipped only between near-equal actions, and the label is usable.

- **T1 [code][local]** A standalone artifact-only analyzer with a test on synthetic rows. The original
  analyzer (`eval.rollout_target_stability`) is on branch `archive-1`, not on this branch.
  - Input: `/srv/research/tokenomics/experiments/EXP-0040-rollout-target-stability/artifacts/continuation_labels.csv`
    (git-lfs; SHA-256 `20aa37136dd8933cac96228540dfa60bafc13dcdc8a30847060231c956c30c9e`; 36,828 rows).
    Columns: `decision_index, task_id, seed, cycle, agent, order_id, stream_index, decision_digest,
    cycle_quartile, sample_class, actor_best_producer, producer_id, continuation_id, label`.
    `continuation_id` −1 is the original-suffix control; 0–31 are the resampled continuations.
  - Scope: `sample_class == signal` (325 decisions). Labels decision-centred, winners tie-aware.
  - Splits: 100 deterministic balanced splits of continuation ids 0–31 into halves A and B.
  - **Cross-half regret:** select the candidate with the best mean on A; score it on B as EXP-0040 scored
    regret (against each continuation's own best, averaged over B). Score the actor's choice and a uniform
    random choice on the same B.
  - Also: regret against B's best *mean* candidate (the selection loss alone); Pearson of the centred
    candidate means between halves; Jensen–Shannon divergence between softmax(mean / τ) for τ = 1, 2, 4
    units; winner overlap restricted to decisions whose top-two margin exceeds twice its standard error;
    cross-half regret at 2, 4, 8 and 16 continuations per half.
  - Report per task and per trajectory seed, decision-weighted.
- **T2 [experiment][local]** Freeze the rule, then run (seconds).
  - **`usable`:** on all 3 tasks the cross-half regret is ≥ 25% below the actor's, and on every trajectory
    seed it is ≥ 10% below. Otherwise **`not_usable`**. Everything else is descriptive.
  - **Consequence of `usable`:** expected-utility targets averaged over few continuations are an admitted
    target form for stage 2A, and the K curve sizes them. EXP-0040's `SEARCH_ONLY` stands under its own
    registered gate. EXP-0041 and the routing teacher stay closed: whether the averaged label is a function
    of the observation (DIAGNOSTICS 12) is untested, and the stack is obsolete.
  - **Consequence of `not_usable`:** stage 2A must size its continuations from stage 1's own noise.
  - Record: an addendum in EXP-0040's `RESULT.md`, outputs under its `artifacts/reread/`, one sentence in
    HISTORY §9.

### Stage 0b: can a state-conditioned baseline cut E3's noise enough?

**Question.** E3 compares a sibling's return-to-go with its siblings' at the same cycle. Siblings' states
drift apart, and a value estimate of each sibling's own state could remove that part of the noise. Going
from n80 = 384 back to 96 needs the estimator's variance cut 4×. Is that available?

- **T3 [code][local]** Estimator **E5** inside the existing n80 machinery, with tests.
  - Inputs, local and untracked (hashes in each experiment's `artifacts/npz_sha256.txt`):
    `/srv/research/tokenomics/experiments/EXP-0130-m6-power-f40-gates/artifacts/local/` (F40's start) and
    `/srv/research/tokenomics/experiments/EXP-0129-m6-power-start/artifacts/local/npz/` (EXP-0100's start,
    the positive control). Each episode's npz holds `producer_cycle`, `producer_agent`,
    `producer_emb` (N × 128), `producer_score` (N × 256 projected score) and the orderer's equivalents.
    Per-cycle rewards are in each experiment's `artifacts/episode_rows.jsonl`; the measured |∇J| is in
    `reading.json`.
  - E5's advantage for a decision of sibling i at cycle t:
    (G_t^i − mean_{j≠i} G_t^j) − (V̂(x^i) − mean_{j≠i} V̂(x^j)).
  - **Validity constraint:** x may hold only quantities fixed before that decision's action is sampled.
    Default: the acting agent's own embedding, the pooled (mean and max) producer embeddings of cycle t − 1,
    and t / H. Check in the recording code that embeddings are pre-action.
  - V̂ is fitted on within-seed-centred targets and features, cross-fitted by seed halves, with the ridge
    strength chosen on the fitting half only. Run a ridge and one non-linear model (a small MLP or boosted
    trees).
  - Report: held-out explained variance of the within-seed-centred return-to-go; per-seed gradient-noise
    RMS for E3 and E5; n80 for E5 at each start's recorded |∇J|; the cosine between the pooled E3 and E5
    gradients; `m6_power`'s planted-signal check for E5.
- **T4 [experiment][local]** Freeze the rule, then run. If it takes longer than 2 minutes, stage the npz
  under `tokenomics/_pod_inputs/` and run it on a pod (≤ 1 vCPU-h, counted in the ledger).
  - **`helps`:** E5's n80 from F40's start ≤ 96. **`no_help`:** ≥ 192. Between: `partial`, reported, no
    licence. The positive control is reported.
  - **Consequence of `helps`:** a state baseline is licensed as a variance reducer, to be used only if
    stage 1 finds a gradient worth following. The follow-up is the source's offline comparison (one MLP per
    world on the global state against a shared GNN), still with no actor training.
  - **Consequence of `no_help`:** value critics of every form are closed for the gates from F40's start.
    Record which case holds: low explained variance (the state does not predict the drift), or high explained
    variance with n80 unchanged (the noise is future action noise, which only forks or a Q-estimate reach).
  - Record: its own EXP directory, a README row, a paragraph in DIAGNOSTICS 39.

### Stage 1: the fork audit

**Question.** From F40 + v15, does changing one decision change the outcome, in which direction, is the
direction stable when the future changes, and can it be predicted from what the agent sees?

- **T5 [code][local]** The audit driver (suggested `train/m6_fork_audit.py`), with tests and one review round.
  - **Base episodes:** the deployed policy, greedy, on the 24 seeds; the orderer frozen with its keyed draw.
    Positive control: EXP-0100's start
    (`/srv/research/tokenomics/experiments/EXP-0110-m6-stage0/artifacts/start_models.pt`, default turns),
    gates only. The composite is
    `/srv/research/tokenomics/experiments/EXP-0126-m6-turn-imitation-v15/artifacts/models.pt`.
  - **A fork** changes exactly one decision and then continues with the deployed policy and identical draw
    keys **to the end of the episode**. The deployed policy is deterministic given its keys, so the unchanged
    branch is the base episode itself.
  - **Decision classes and their change:**

    | Class | Change |
    |---|---|
    | restore, upgrade, expand | flip the gate bit |
    | accept bit | flip one routed bid's accept bit |
    | bid / claim priority, fund order | swap two adjacent items in the scored order |
    | replenish | fraction ± δ, clipped to [0, 1] (default δ = 0.10) |
    | routing | send the whole order to the orderer's second-ranked producer |

    A change the domain refuses is recorded `infeasible` and excluded. A branch that ends in system death is
    flagged, and each class is reported with and without those forks.
  - **Coordinated moves:** one gate held flipped for 5 consecutive cycles on one producer; one gate flipped
    in the same cycle on every producer that declares the same product. Reported against the sum of the
    matching single flips.
  - **Second future:** on a subsample, both branches are replayed with the demand after the fork cycle
    resampled (`env/future_fork.py`), the same resampled future in both.
  - **Training-policy subsample:** both branches continued with the tempered training policy
    (`m6_onpolicy`, v9 temperatures), 2 paired draws. It feeds the forks-against-E3 reading only.
  - **Null forks:** on 2% of sampled decisions, fork without changing anything. Δ must be exactly 0 in
    units and in reward. Any mismatch makes the run `invalid`.
  - **Recorded per fork:** world, seed, cycle, agent, class, chosen and alternative action; Δ consumer
    units (primary), Δ of the training reward, Δ of the end capacity ratio, starvation and holding, deaths;
    the acting agent's embedding or item features; pooled embeddings of all agents; fork seconds.
  - **Sampling:** stratified by class, by the action taken, and by cycle tercile; uniform over agents.
    Deterministic from a pinned seed. Partial results are saved per segment, and the run resumes.
  - Tests: fork independence (DIAGNOSTICS 22), the null fork, exactly one decision changed, equal draw keys,
    default behaviour byte-identical (goldens).
- **T6 [experiment][remote]** A timing seed (≤ 0.3 vCPU-h): fork cost per class at 12 producers, base and
  fork cost at 42, deep-copy cost. Size the run from it.
  - Default sizes, to be scaled so the estimate is ≤ 8 vCPU-h:

    | Part | Size |
    |---|---|
    | F40 at 12 | 24 episodes × 200 forks (90 gates, 50 accept turn, 40 routing, 10 fund, 10 replenish) |
    | Coordinated moves | 24 × 20 |
    | Second future | 25% of the F40 forks |
    | Training-policy subsample | 5% of the F40 forks |
    | Control start at 12 | 12 episodes × 90 gate forks |
    | 42 producers (train-split worlds, reported only) | 4 episodes × 60 forks (gates and routing) |

  - If it does not fit, cut in this order: the training-policy subsample, the fund and replenish classes,
    the 42 sample. Never the null forks, the second future or the control.
- **T7 [record][local]** Freeze the pre-registration (sizes, seeds, thresholds, rule) before any audit data.
- **T8 [experiment][remote]** The audit. **Readings, per decision class:**
  - A fork counts as non-zero when |Δ units| ≥ 1.
  - **H1, the single-change headroom:** on the second-future subsample, the mean over forks of the Δ in the
    second future where the Δ in the first future is positive, times the class's decisions per episode. It
    is what a selector with perfect knowledge of the state, and none of the future, would gain from single
    changes, assuming the gains add. The same quantity on the actual future alone is reported as a
    clairvoyant bound and never decides.
  - **Sign agreement:** the share of forks, non-zero in both futures, whose Δ has the same sign.
  - **Probes (DIAGNOSTICS 12):** predict Δ from the acting agent's own features (local), and from the pooled
    features of all agents (global). Ridge and kNN, leave-one-world-out. A probe **passes** if the rule
    "change when the predicted Δ is positive" has a held-out mean realised Δ above 2 standard errors, and it
    recovers ≥ 25% of H1.
  - F_ref = 83.7 units per episode, EXP-0131's floor at 12.

  | Reading | Rule | Consequence |
  |---|---|---|
  | `exhausted` | H1 ≤ F_ref / 2, and no probe passes | No RL on this class from F40 |
  | `hidden_headroom` | H1 > F_ref, sign agreement ≥ 0.7, the local probe passes | Stage 2A is proposable for this class |
  | `global_only` | as above, but only the global probe passes | Stage 2B: the agent lacks an observation |
  | `unstable` | H1 > F_ref, and sign agreement < 0.7 or no probe passes | The effect depends on the hidden future; no label training |
  | `inconclusive` | anything else | Reported; the user decides |

  - **`coordinated_only`:** every single-change class is `exhausted`, and the coordinated moves' H1 exceeds
    F_ref with sign agreement ≥ 0.7.
  - **Reported, never deciding:**
    - RMS Δ of the gates from F40 against the control start. A ratio ≤ 0.5 matches the flat reading of
      EXP-0130; ≥ 0.7 says that reading was estimation noise.
    - The share of exactly-zero forks, and the share of Σ|Δ| carried by the top 5% of forks.
    - Per-world mean Δ and its sign consistency between worlds (cancellation across worlds).
    - Forks against E3 at equal compute: E[A²] per class from the recorded score files, the variance of Δ
      under the training policy, and the timed cost per fork, with the derivation written out. The user's
      report estimates that forks win when Var(Δ) < E[A²] / 15 for 20-cycle forks; recompute it for
      full-horizon forks.
    - The 42-producer sample, and all side-effect deltas.
- **T9 [record][local]** `RESULT.md` in plain language, the README row, the ledger, a HISTORY §16 paragraph,
  and DIAGNOSTICS 39 updated with which meaning of "flat" holds per class. A new cause gets a new entry.
  Then report to the user and stop.

## 6. Stage 2 branches (not licensed; each needs a proposal and a tranche)

- **2A, after `hidden_headroom`: search, then distil.** Fork labels on states visited by the current policy;
  many states with few resampled futures each; the target is the expected Δ as a soft label (KL to
  softmax(Δ̄ / τ)), on the one head concerned, anchored to F40 by a KL term. The deployed path must equal the
  trained path (DIAGNOSTICS 37), and hard irreversible limits need care (DIAGNOSTICS 33). The verdict is a
  paired closed-loop gate against F40 on the monitor set, then validation, never label agreement
  (DIAGNOSTICS 34).
- **2B, after `global_only`:** a ΔQ model on the global graph, trained on fork outcomes, to pre-screen forks
  or to supply the advantage. Validate its ranking against held-out forks before any use. In parallel, an
  observation ladder under DIAGNOSTICS 12 and ADR-0058's leak rules. Which observation to add is the user's
  decision.
- **2C, after `coordinated_only`:** a low-dimensional macro parametrisation (gate biases per role or layer),
  searched by paired evolution strategies with finite steps (`train/producer_es.py`). M5's plateau is the
  caution: noise and hard thresholds limited it, not the optimiser.
- **After `helps` in 0b and a gradient in stage 1:** E3 or fork advantages with the state baseline, sized by
  the new n80.
- **All classes `exhausted`:** RL at 12 producers stays closed, now with a measured reason. The open
  questions go to the user: an independent 42-producer read, and training over a wider world space.

## 7. Not to do

- Train a critic-based learner (MAPPO, PPO with a GNN critic, one critic per topology) before 0b and stage 1 read.
- Run counterfactual training before the audit.
- Build a learned dynamics or world model.
- Imitate the old routing labels (EXP-0036 to EXP-0041), or reopen EXP-0041.
- Tune or add hand-written policies.
- Touch the roster, registry, champion or gate parameter files.

## 8. What goes back to the user

- Any threshold change before data, and any spend beyond 10 vCPU-h.
- Stage 1's readings, with a proposal for at most one stage 2 branch and its cost.
- An `inconclusive` or mixed result, with the per-class table.
