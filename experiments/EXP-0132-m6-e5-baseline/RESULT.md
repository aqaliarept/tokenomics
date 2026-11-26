# EXP-0132: E5, a within-seed state baseline, on F40's gate gradient

**Date:** 2026-11-26 | **Status:** COMPLETE — **`no_help`** | **Change:** add-rl-fork-audit, task 5.1 (stage 0b, design.md D3)

## In plain language

**The question.** EXP-0130 found that, starting from F40, the gradient of the investment gates is too weak to
detect with an affordable number of seeds. M6's estimator, E3, needs about 384 seeds for an 80% chance to see it
("n80"). E3 judges each decision by its *advantage*: how much better that sibling episode did from that cycle on than
the other three siblings played on the same seed. Part of that difference does not come from the decision itself.
The siblings' economies have already drifted apart by that cycle. This experiment asked whether a learned *state
baseline* can remove that part. Such a baseline predicts, from what the agent saw before acting, how much better one
sibling's state is than the others'. The estimator built on it is called **E5**. If any state baseline (a linear one,
or one non-linear model) brings n80 down to 96 seeds or fewer, value critics stay on the table. If it leaves n80 at
192 or more, they are closed for the gates from F40's start. The rule was pre-registered (prereg v22, `bbb00450…`,
with the supervisor's ruling that the smaller n80 of the two models decides).

**What was measured.** Both of M6's recorded power runs were used, with 24 seeds × 4 siblings and 115,200 gate
decisions each:
- **EXP-0130** (F40's start) decides the reading.
- **EXP-0129** (EXP-0100's start, which has a clear gradient) is the positive control.

First the driver recomputed E3 from the recorded rows. It reproduced the registered n80 exactly: 384 for EXP-0130
and 96 for EXP-0129, with the same |∇J|². Only then did it fit the baselines. The baseline's inputs were the acting
agent's own embedding, the mean and max of all producers' embeddings from the previous cycle, and the episode
fraction t/H. All of these are fixed before the decision is taken. Each model was fitted on one half of the seeds
and applied to the other half, then the halves were swapped ("cross-fitting"). So a seed is never scored with a
baseline that saw it. The key diagnostic is **held-out explained variance**: the share of the between-sibling
difference in return-to-go that the baseline predicts on seeds it was not fitted on. 0 means no better than
predicting no difference. Negative means worse than that.

**The reading: `no_help`.** On F40's start E5 needs 384 seeds with both models, the same as E3:

| | E3 n80 | E5 ridge n80 | E5 non-linear n80 | Held-out EV ridge | Held-out EV non-linear |
|---|---:|---:|---:|---:|---:|
| EXP-0130 (F40, deciding) | 384 (reproduced) | **384** | **384** | **−0.063** | **−0.082** |
| EXP-0129 (positive control) | 96 (reproduced) | 48 | 48 | +0.092 | +0.024 |

**Which case of D3 holds: the state fails to predict the drift.** On F40's start neither baseline predicts the
between-sibling difference on held-out seeds: explained variance is below zero for both models. The per-half values
are +0.001 / −0.160 for ridge and −0.009 / −0.193 for the non-linear model. So there is no state-predictable drift
for a baseline to subtract. E5's per-seed noise falls by only 2.8% (ridge) and 3.6% (non-linear). The advantage's
second moment E[A²] even rises slightly, from 12.30 to 13.08 / 13.31. These pre-action inputs do not explain the
sibling differences. That is consistent with the noise coming from the actions sampled *after* the decision, which a
state baseline cannot touch. This experiment does not measure that later-action noise directly; stage 1's forks do.

**The positive control, read carefully.** On EXP-0129 the state does predict a little: held-out EV is +0.09 (ridge)
and +0.02 (non-linear). E5's n80 halves from 96 to 48. That halving is mostly a grid edge, not a large variance
reduction. Power at 48 seeds moves from E3's 0.764, just under the 0.8 line, to 0.816 / 0.805, just over it. Per-seed
noise RMS actually rises by 8% / 5%, and the cosine between the pooled E3 and E5 gradients is only 0.68. So even
where a gradient exists, the baseline changes the estimate's direction about as much as it reduces its noise. On
F40's start the cosine is 0.97, because the baseline does almost nothing there.

**What changes.** Following D3's consequence, `no_help` closes value critics of every form for the gates from F40's
start: one critic per topology, or a shared GNN critic. A state baseline cannot buy the 4× seed reduction the gates
would need. Nothing here starts training. Stage 1's fork audit (tasks 7.1 / 8.1) reads `advantage_moments.json`, the
E[A²] of E3 and E5, for its forks-against-E3 derivation (D9).

## Details

- **Rule (v22):** statistic = min over {ridge, non-linear} of E5's n80 on EXP-0130; `helps` ≤ 96, `no_help` ≥ 192
  or not reached by 384, `partial` between. On `m6_power`'s grid (12 … 384) `partial` cannot occur (supervisor
  ruling, accepted). Here both are 384, so the reading is `no_help`.
- **Power at each seed count (EXP-0130):**
  - E3: 0.070 / 0.088 / 0.237 / 0.363 / 0.672 / 0.896 at 12 / 24 / 48 / 96 / 192 / 384.
  - E5 ridge: 0.082 / 0.124 / 0.218 / 0.492 / 0.787 / 0.960.
  - E5 non-linear: 0.094 / 0.132 / 0.274 / 0.525 / 0.796 / 0.970.
  - At 96 seeds, the `helps` line, E5 reaches about 0.5. Even if n80 had landed at 192 (0.787 / 0.796, just short),
    the reading would still be `no_help`.
- **Noise RMS (EXP-0130):** E3 1481.2; E5 1440.1 (ridge, ratio 0.972) / 1427.2 (non-linear, ratio 0.964). Gradient
  cosine E3–E5: 0.973 / 0.975.
- **Noise RMS (EXP-0129):** E3 1886.4; E5 2043.7 (ratio 1.083) / 1989.1 (ratio 1.054). Cosine 0.684 / 0.682.
- **Ridge strength** was chosen by grouped CV inside each fitting half. EXP-0130: ridge α 1e4 / 1 by half,
  non-linear 1e4 / 10. The large α on one half means the fit shrinks toward zero, the no-baseline answer.
- **Advantage second moments** (`advantage_moments.json`, for D9):

  | | E3 E[A²] | E5 ridge | E5 non-linear | E3 E[A²·score²] | E5 ridge | E5 non-linear |
  |---|---:|---:|---:|---:|---:|---:|
  | EXP-0130 | 12.30 | 13.08 | 13.31 | 5304 | 5415 | 5470 |
  | EXP-0129 | 33.50 | 30.40 | 32.68 | 18029 | 13864 | 14787 |

- **Planted-signal check** (`m6_power.planted_sweep`): the smallest planted mean μ = m · noise RMS that E5 detects
  with power ≥ 0.8 on EXP-0130 is m = 0.79 / 0.50 / 0.40 (ridge) and 0.63 / 0.40 / 0.32 (non-linear) at 12 / 24 /
  48 seeds. So the E5 machinery detects a planted signal of that size.
- **Inputs:** `own_emb`, `pool_prev_mean`, `pool_prev_max`, `t_over_h`. The module docstring records the pre-action
  check in the recording code, and the driver checks it behaviourally (`assert_pre_action`).

## Run

- Code `4cb207cf` (the HEAD of new-model; the launcher on REST v2, infra-1), `python -m tokenomics.train.m6_e5`.
- Fresh secure 4-vCPU CPU pod p7scledu5kdxsl (EUR-IS-1), 2026-11-26:
  - Pod created 23:06:03; SSH ready after 12 s.
  - Upload of the code and the 1.14 GB of staged inputs took 45 s (about 21 MB/s); env install 27 s.
  - Job 23:07:27–23:08:18, about 51 s including the launch handshake.
  - Results pulled, then the pod was stopped and terminated at 23:08:23.
  - Lifetime about 141 s, **≈ 0.16 vCPU-h** billed. The hard stop (15 min from job start) was not reached.
- Inputs were staged under `tokenomics/_pod_inputs/` after checking every hash against v22: both experiments'
  `episode_rows.jsonl`, `reading.json` and `npz_sha256.txt`, and the 96 main npz each (`*_norep` not needed). They
  were deleted after the pull.
- Artifacts: `reading.json`, `advantage_moments.json`, `spec.json` (this directory); `artifacts/launch.log`
  (timestamped launcher log).
