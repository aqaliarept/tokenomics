# Proposal: add-signal-by-term

## Why

EXP-0137 confirmed M6's result on fresh worlds at 12 and 42 producers. The learned stack still delivers only
52% of ordered consumer units at 12 producers and 64% at 42 on those loaded worlds. A descriptive count over
EXP-0137's rows says where the rest goes: 82–93% of the undelivered units are orders that expire at the 2-cycle
TTL, and about half of those had inputs missing when they were routed. EXP-0074 to EXP-0076 traced the same loss
to input buying. No RL run has ever trained input buying: every run changed the investment gates only.

Three recorded facts say what RL has been learning, and none says whether a signal for more deliveries exists:

- The short-horizon gradient is reproducible (EXP-0134), but a step along it improves the penalty terms of the
  training reward, not deliveries: 88–92% of its reward gain is run-down and starvation relief (a descriptive
  split of EXP-0136's rows), and on consumer units it matches the best random directions.
- With every producer head exploring at once (EXP-0127), no producer signal is visible at any credit horizon.
  Input buying was never explored alone.
- Every agent is credited with the whole economy's reward. The local share that M5's first design recommended
  (an agent is credited with its own and its direct neighbours' terms) was never tried.

Before any learner is proposed, one cheap run can answer three questions at once: is there a reproducible
gradient of **consumer units alone**, for the gates and for input buying; does it point with or against the
penalty gradient RL has followed; and does local credit give the same direction with less noise?

## What Changes

- **A signal diagnostic** (one pod run, about 3.5 vCPU-h). Two sets of fresh rollouts of F40 + v15: one where
  only the investment gates explore, one where only input buying explores. Each records per-decision scores and
  the reward's terms per cycle, for the whole economy and per producer.
- **Offline, from those rows:** E3 gradients per reward term (consumer units, run-down penalty, starvation
  penalty, the whole reward), per credit rule (team, own, own plus direct neighbours) and per discount.
- **Three pre-registered readings per head family:** whether a consumer-units signal exists, how it relates to
  the penalty gradient, and whether local credit helps.
- **Records:** an EXP directory, DIAGNOSTICS 40 updated.
- **Not in this change:** any training, any step of the policy, any direction test. A positive reading admits a
  proposal for a direction test (EXP-0136's design); it starts nothing.

## Capabilities

### New Capabilities
<!-- none -->

### Modified Capabilities
- `learning-signal-audit`: adds requirements on reading a signal by reward term, on exploring one head family
  at a time, and on judging local credit against team credit.

## Impact

- **New code:** `tokenomics/tokenomics/train/m6_signal_terms.py` (the two rollout sets, the offline readings,
  recompute), its tests, pre-registration `train/registry/m6_prereg_v28.json`. `env/potential.py` gains
  per-producer terms, additive; the team reward it emits stays byte-identical.
- **Reused:** `m6_onpolicy.OnPolicy` with `score=True` (per-decision projected scores per head family),
  `m6_stage0c.rollout_job`, `m6_stage0.advantages`, `m6_power` (the split-half null), the fresh-episode
  machinery of `m6_credit_horizon`.
- **Unchanged:** `domain/`, every checkpoint, every gate file. EXP-0137's worlds stay reserved and are not used.
- **Budget:** a tranche of 8 vCPU-h (sizing.md), inside the user's 100 vCPU-h per day authority.
