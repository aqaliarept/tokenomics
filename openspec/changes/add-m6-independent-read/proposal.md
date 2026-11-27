# Proposal: add-m6-independent-read

## Why

M6's result, F40 + v15 turn heads, reads `better` than the best hand-written stack (k5_rf5 + MWWk) at 12
producers (+18.3%, EXP-0131). Three things keep that from being a confirmed result:

- EXP-0131 was a **second comparison** on a held-out set that EXP-0103 and EXP-0104 had already played;
- the **42-producer** read (+13.9%) is reported only: those worlds informed later producer versions, and nothing
  was trained at 42;
- the gain is **concentrated**: three of eight worlds carry most of it, two are level.

Since then the RL diagnostics (EXP-0133 to EXP-0136) showed that further RL at 12 producers has little left in
consumer units (about +0.9% per step along the gradient, mostly run-down relief), and that the orderer's
gradient does not convert. So the open question is no longer how to squeeze F40 at 12. It is whether the result
holds on worlds nothing has touched, at both sizes, and where it is weak. That answer also decides whether a
42-producer pilot has a diagnosed target (missing units, or run-down).

## What Changes

- **A one-shot read on fresh worlds:** new world-space draws at 12 and 42 producers, disjoint by construction
  from every world and episode any earlier run used. They are selected with the hand-written stack only, before
  the learned stack plays them.
- **Both sizes decide**, each on EXP-0102's rule (`better` / `parity` / `short`) with the side-effect clauses.
- **Reported, never deciding:** the gap by world-space axis (makers per product, load, shocks, demand pattern),
  the reward's terms per arm, and two reference arms (F40 with default turns; the imitated stack before RL).
- **Records:** an EXP directory, the held-out ledger, HISTORY §16.
- **Not in this change:** any training, and any change to the roster, registry, champion or gate parameter
  files. The gradient by reward term and the local reward share stay a separate proposal
  (`notes/user-decisions.md`).

## Capabilities

### New Capabilities
- `independent-confirmation-read`: how a result first read on reused worlds is confirmed: fresh worlds disjoint
  by construction, selection without the candidate, one shot through the ledger, each size deciding on its own,
  axis maps reported only.

### Modified Capabilities
<!-- none -->

## Impact

- **New code:** `tokenomics/tokenomics/train/m6_indep_read.py` (fresh draws, the bar screen, the arms, the
  reading and maps, recompute), its tests, pre-registration `train/registry/m6_prereg_v27.json`.
- **Reused:** `eval/world_space.py` and `train/order_es_worlds.py` (Latin-hypercube draws, `reserved_seeds`,
  the load / death / saturation filters), `m6_onpolicy.deployed_policies`, `producer_read` (the side-effect
  guards), `m6_final_read` (the rule, the ledger check), `experiments/m6_heldout_ledger.json`.
- **Unchanged:** `domain/`, `env/`, every checkpoint, the atlas, every gate file.
- **Budget:** a tranche of 15 vCPU-h (sizing.md), inside the user's 100 vCPU-h per day authority.
