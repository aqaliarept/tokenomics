# EXP-0040 - Rollout Target Stability

**Date:** 2026-08-01 | **Run:** 2026-08-24 | **Status:** COMPLETE — **SEARCH_ONLY** | **Plan:** [HANDOVER.md](HANDOVER.md)

## Question

Is the single-continuation marginal-value label a stable and useful function of the
deployable pre-action state after future exogenous demand is marginalized out?

## Method

The collector and artifact-only analyzer are implemented in
`tokenomics.eval.rollout_target_stability`.

- The collector SHA-validates and exactly joins the EXP-0039 decision/candidate authority to
  the canonical EXP-0038B actor rows before simulator work. It selects the lowest SHA-256-ranked
  decisions in each registered task/seed/cycle-quartile/label-class stratum, replays the frozen
  pre-action state, checks graph + original-label parity, and persists every raw continuation.
- The analyzer reads only `continuation_labels.csv`, checks exact sample/candidate/continuation
  coverage, computes all task + trajectory-seed convergence/usefulness metrics, and emits the
  mechanical classification plus `convergence_by_k` consumed by EXP-0041.
- The protocol collects K=16 first and appends IDs 16..31 exactly once only when Gate 1 fails.
  It never re-buys the first tranche.

The frozen authority contains 13,940 decisions. Deterministic stratum selection yields **424**:
**325 signal + 99 flat controls**; short strata are recorded and never backfilled.

### Pre-run verification

- Two-decision real-simulator smoke (one signal + one flat, champion producer, horizon 100,
  lookahead 8, K=16): **68 raw rows in 9.7 s**, exact state/candidate/original-label parity.
- Focused collector/fork/GNN regression suite: **96 passed**.
- Full repository suite: **699 passed, 1 deselected** (only the existing PettingZoo warnings).
- Registered archive, producer, EXP-0039 decision, and EXP-0039 candidate hashes match.
- **Pre-registration correction:** the originally drafted canonical-actor hashes
  (`b663...` / `b917...`) did not name any committed artifact. The actual canonical EXP-0038B
  `dump_sys` files at commit `8cba827` hash to `b22af97e...` / `06c5cd55...`; they join exactly
  to all 13,940 EXP-0039 decisions and all eligible candidates. The pins were corrected before
  rollout spend.

## Result

The registered RunPod collection completed over all **424 decisions** and both continuation
tranches. Gate 1 failed at K=16, so the collector appended continuation IDs 16..31 exactly once.
It persisted **36,828 raw label rows**: 1,116 eligible candidates times the original-suffix
control plus 32 resampled continuations. The artifact-only analyzer then returned the mechanical
classification **`SEARCH_ONLY`**.

| Task | Split-half Spearman | Winner overlap | Expected selector regret | Actor regret | Reduction vs actor | Stable? |
|---|---:|---:|---:|---:|---:|---|
| s45 | 0.500 | 0.599 | 2.310 | 3.782 | 38.9% | no |
| s77 | 0.500 | 0.602 | 2.920 | 5.272 | 44.6% | no |
| s29 | 1.000 | 0.743 | 2.093 | 3.452 | 39.4% | no |

- **Gate 1 — convergence: FAIL.** The registered thresholds are Spearman >= 0.70 and winner
  overlap >= 0.80 for every task aggregate and trajectory seed. No task converged, and all nine
  task/seed cells failed. The K-prefix diagnostic was also false at K=4, K=8, and K=16.
- **Gate 2 — usefulness: PASS.** An oracle choosing from the K=16 continuation means reduced
  regret versus the canonical actor by 38.9–44.6% on all three tasks, with the required >=10%
  reduction holding for every trajectory seed.
- **Diagnostic only:** original-single-suffix to continuation-mean winner overlap was
  0.510 / 0.436 / 0.600 (s45 / s77 / s29), with centered rank correlations
  0.298 / 0.197 / 0.200. The useful action ranking materially changes as future demand changes.

Collection ran from commit `817464d9a08393f6677bce0843a75a21de2fc798` on a 2-vCPU RunPod
CPU instance in about 25 minutes. A post-run artifact-only analyzer correction at commit
`afe6a66644a339b86612a9d17142ac75b36295c1` fixed a non-gating diagnostic that had compared
each split against its own winner; the corrected fixed-selector changes are nonzero, while every
gate value and the classification are unchanged. The raw-label SHA-256 is
`20aa37136dd8933cac96228540dfa60bafc13dcdc8a30847060231c956c30c9e`; the sample SHA-256 is
`3be41019247d037f3f6b30c16633c62013169215d6f05c888fb44997e1c44c06`.

Authoritative artifacts: [selection manifest](artifacts/selection_manifest.json),
[raw continuation labels](artifacts/continuation_labels.csv),
[task metrics](artifacts/metrics_by_task.csv), [seed metrics](artifacts/metrics_by_seed.csv),
and [run specification](run_spec.json).

## Conclusions

The label contains real decision value, but it is not stable enough to be a supervised target
after the full registered continuation budget. Direct GNN imitation is therefore **not licensed**,
and EXP-0041 is cancelled by its own prerequisite contract. The surviving use of this signal is
online rollout/search, where future-demand uncertainty can be sampled at decision time; the next
bounded experiment is a search-depth comparison over {1, 2, 3}.

## Addendum (2026-11-26): cross-half regret re-read (add-rl-fork-audit task 3.1)

**In plain language.** EXP-0040 asked whether the averaged rollout label is stable, and it
required the *same winner* in two halves of the continuations. A winner can flip between two
nearly equal candidates without costing anything, so this re-read asked a softer and more
practical question instead: if you pick the best candidate using one half of the 32 sampled
futures, how good is that pick when it is scored on the other half? It is compared with the
actor's own choice on that same other half. The pre-registered rule (prereg v21, `90f2f7dc…`)
called the label **usable** as a target only if the pick cut the actor's regret by at least
25% on every one of the 3 tasks and by at least 10% on every one of the 9 trajectory seeds.

The answer is **`not_usable`**, by a small margin. The pick from one half cut the actor's
regret by 24.2% (s45), 31.7% (s77) and 28.3% (s29). Every seed cleared its 10% bar (lowest
13.4%, s45 seed 46), but s45 missed the 25% task bar by 0.8 points. So the averaged label
holds real decision value that carries over to unseen futures, roughly a quarter to a third
of the actor's regret. That is about half of what EXP-0040's oracle measured (38.9–44.6%),
because that oracle chose and scored on the same continuations. Under the registered rule
this is not enough to admit the label as a target form for design D12's branch 2A. The
registered **`SEARCH_ONLY`** classification stands and no arc reopens.

**Parity first.** Before the new metric, the analyzer reproduced EXP-0040's
`metrics_by_task.csv` exactly (max abs difference 0.0, tolerance 1e-6), so the regret
definition is the registered one.

| Task | Cross-half regret | Actor regret (half B) | Random regret (half B) | Reduction vs actor | Rule (≥ 25%) |
|---|---:|---:|---:|---:|---|
| s45 | 2.864 | 3.778 | 4.172 | 24.2% | fail |
| s77 | 3.603 | 5.276 | 5.194 | 31.7% | pass |
| s29 | 2.474 | 3.450 | 4.089 | 28.3% | pass |

Per trajectory seed (rule ≥ 10%): s45 16.3 / 13.4 / 35.4%; s77 28.0 / 31.6 / 35.2%;
s29 21.9 / 26.8 / 36.0%. All nine pass.

**Descriptive only (never deciding).**
- Regret against half B's own best mean candidate: 0.72 / 0.90 / 0.53.
- Pearson correlation of the centred candidate means between halves: 0.40 / 0.46 / 0.49.
- Jensen–Shannon divergence between the halves' softmax(mean/τ) at τ = 1: 0.16 / 0.20 / 0.12.
- Winner overlap is 0.99–1.00 on decisions whose top-two margin exceeds twice its standard
  error (17 / 18 / 49 decisions), and 0.60 / 0.59 / 0.74 over all decisions. Where one
  candidate clearly leads, the winner is stable; the flips are among near-ties.
- K curve (reduction vs actor at 2 / 4 / 8 / 16 continuations per half): s45 10.8 / 16.2 /
  21.1 / 24.2%, s77 20.7 / 23.7 / 27.7 / 31.7%, s29 14.2 / 18.3 / 23.7 / 28.3%. It is still
  rising at 16, so more continuations per label would buy more. This is reported only and
  licenses nothing.

Run: commit `4cb207cf`, fresh 2-vCPU RunPod CPU pod (EUR-IS-1), job about 7 s, pod lifetime
about 53 s. Artifacts are in [artifacts/reread/](artifacts/reread/): `reading.json`,
`spec.json`, `parity_by_scope.csv`, `crosshalf_by_task.csv`, `crosshalf_by_seed.csv` and
`k_curve.csv`.
