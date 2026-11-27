# Proposal: add-rl-fork-audit

## Why

The RL track closed on 2026-11-08 on DIAGNOSTICS 39: from F40's start the investment-gate gradient is too weak
to detect at an affordable seed count (E3's n80 is 384 seeds per half against 96 from the start F40 was trained
from; EXP-0129, EXP-0130). The signal fell while the noise stayed the same, and no record says why. "Flat" can
mean three things that need different responses:

- **saturation:** changing a decision would matter, but the policy almost never samples the change;
- **exhausted advantage:** changing a single decision no longer matters;
- **cancellation:** changes matter, but their sign differs between states or worlds.

On 2026-11-26 the user brought three proposals for continuing RL (a counterfactual policy gradient, soft
teacher labels, a GNN or per-topology critic) and decided to reopen the track **for a diagnostic only**, with a
new tranche of 10 vCPU-h. A critic or a counterfactual estimator can only cut noise, so none of the three is
justified until the cause of the flat start is measured. The full analysis is in
`/srv/research/tokenomics/docs/research/rl-fork-audit-plan.md`.

## What Changes

- **Stage 0a, recorded data.** A re-read of EXP-0040's 36,828 recorded label rows by cross-half regret: is
  the continuation-averaged label a usable training target even though its winner is unstable?
- **Stage 0b, recorded data.** A new estimator E5 (E3 plus a cross-fitted state control variate) on the
  recorded EXP-0129 / EXP-0130 score files: can any state-conditioned value baseline cut E3's variance the 4×
  that n80 needs?
- **Stage 1, pod, about 6 vCPU-h.** A fork audit of F40 + v15: for sampled decisions of every producer and
  orderer decision class, replay the episode with that one decision changed and all later draws equal, and
  read the difference. It reports per class whether single changes still matter, whether their direction is
  stable when the future changes, and whether it is predictable from what the agent observes.
- **Records.** Pre-registered readings, EXP directories, DIAGNOSTICS 39 updated with the measured meaning of
  "flat" per decision class.
- **Not in this change:** any training. Stage 2 (search-then-distil, a ΔQ model, a macro parametrisation) is
  described in design.md as gated branches; each needs its own proposal and tranche.

## Capabilities

### New Capabilities
- `learning-signal-audit`: how the project measures, before any learner is funded, whether a trained policy
  still has reachable improvement: fork validity (independence, null fork, one changed decision, the deployed
  path), headroom read without knowledge of the future, the observation test for fork labels, the judgement of
  a variance reducer by n80, and the rule that an audit licenses no training by itself.

### Modified Capabilities
<!-- none -->

## Impact

- **New code:** `train/m6_fork_audit.py` (the audit driver), `train/m6_e5.py` (the E5 estimator on the
  `m6_stage0b` / `m6_power` machinery), `eval/rollout_target_reread.py` (the artifact-only EXP-0040 re-read),
  pre-registrations `train/registry/m6_prereg_v21.json` to `v23`.
- **Reused:** `m6_onpolicy.deployed_policies`, `env/future_fork.py`, `bounded_rollout_orderer.assert_forkable`,
  the M6 keyed draws, floors and ledger conventions, `run_pod_training.py`.
- **Unchanged:** `domain/`, the env's default behaviour (byte-identical), the roster, registry, champion and
  gate parameter files, every trained checkpoint.
- **Budget:** the user's tranche of 10 vCPU-h covers the whole change (sizing.md): about 0.7 for stage 0's two
  reads on small pods, about 0.3 for the timing seed, about 6 for the audit.
