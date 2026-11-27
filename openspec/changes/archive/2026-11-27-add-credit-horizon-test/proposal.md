# Proposal: add-credit-horizon-test

## Why

The fork audit (EXP-0133, DIAGNOSTICS 40) closed RL from F40 at 12 producers: a single decision moves an episode
by about 72 consumer units, but the direction of that move over the whole episode depends on the unseen future.
A post-hoc read of the same recorded data (this change's `probes/README.md`) shows the unpredictability is a
matter of horizon:

- a decision's effect is the same in two different futures for about two cycles (correlation 0.92–1.00), partly
  for five (0.38), and not at all after twenty (0.02);
- M6's gradient estimator E3 was read at discount γ = 0.99, about 100 cycles of credit. At γ ≤ 0.5 the same
  recorded rows give a gradient estimate that two halves of the seeds agree on (cosine 0.69–0.74 from F40, against
  0.02 at γ = 0.99), with 5 to 11 times less noise per seed;
- the same holds for the orderer, which every earlier check read as having no gradient (DIAGNOSTICS 35).

γ = 0.99 came from a rule (D0.2) that measured how long siblings' rewards stay correlated. That is driven by
their shared demand, not by how long a decision's effect stays predictable.

What is not known is whether a step along the short-horizon gradient improves a whole episode, or trades later
units for immediate ones (an upgrade pays off late). Recorded data cannot say: the full-horizon noise is about
100 times the early effect. One paired test on the true objective can, and it decides whether any RL lever is
left before a learner is funded.

## What Changes

- **A direction test** (one pod run, about 15 vCPU-h). From fresh scored rollouts it estimates E3 gradients in
  full parameter space at γ = 0.5, 0.8 and 0.99, for F40's investment gates and for the orderer. It then steps the
  policy along each direction and along a random one, by steps of matched policy change, and plays paired deployed
  episodes on fresh world-episodes.
- **Two pre-registered readings per role:** whether the short-horizon gradient is `reproducible` on fresh seeds,
  and whether stepping along it is `aligned`, a `myopic_trap` or `flat` on consumer units.
- **Records:** an EXP directory, DIAGNOSTICS 35 and 40 updated with the credit-horizon finding as measured.
- **The four post-hoc scripts** kept in this change's `probes/`.
- **Not in this change:** any training. An `aligned` reading admits a proposal for a short-horizon pilot; it
  starts nothing.

## Capabilities

### New Capabilities
<!-- none -->

### Modified Capabilities
- `learning-signal-audit`: adds requirements on the credit horizon: an `absent` gradient reading names the
  horizon it was read at; a short-horizon gradient needs a direction test on the full-episode outcome before it
  can license training; what makes that test valid; and that a post-hoc analysis of recorded data never decides.

## Impact

- **New code:** `tokenomics/tokenomics/train/m6_credit_horizon.py` (gradients, matched steps, paired
  evaluation, readings, recompute), its tests, pre-registration `train/registry/m6_prereg_v24.json`.
- **Reused:** `m6_onpolicy` (the F40 + v15 composite, `OnPolicy`, `decision_logp`, `decision_kl`,
  `deployed_policies`), `m6_mappo.orderer_logp`, `m6_stage0` / `m6_power` (E3 advantages, the split-half null),
  `m6_stage0c` (KL-calibrated steps), `run_pod_training.py`.
- **Unchanged:** `domain/`, `env/`, every checkpoint, the roster, registry, champion and gate parameter files.
  Stepped models are evaluation arms and are never saved as candidates.
- **Budget:** a tranche of 30 vCPU-h (sizing.md), inside the user's 100 vCPU-h per day authority of 2026-11-27.
