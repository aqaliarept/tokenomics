# Proposal: add-fund-rule-confirmation

## Why

EXP-0143 played the same world-episodes under another split of the investment fund. Letting the tokens that
stage 2 left ungranted fill the asks still unmet (`cutoff_spill`) raised delivered units by 16.6% for the
deployed learned stack and by 24.9% for the bar at 12 producers, and by 21.7% and 35.0% at 42, in every one of
the 72 worlds, with no guard worse and stacks not rebuilt. The ceiling arm equalled the spill: the fund's split
bound, not its size.

Those worlds had been read by four earlier experiments, and the hypothesis came from them. The spec
(`world-rule-read`) therefore marks the result diagnostic: no rule is adopted from it. The user chose on
2026-11-30 to confirm on fresh worlds before deciding on adoption.

A rule change of this size also moves the gate's reference, so the user should decide with the gate's own
worlds in view, and the event store, merged the same day, should record the read so that later questions about
it need no replay.

## What Changes

- **A pre-registered read on fresh worlds** (atlas `m6-fund-v1`, selected under today's rule by the bar's
  screen as EXP-0139 selected its worlds): the bar `k5_rf5` and the deployed learned stack `f40_v15`, neither
  rebuilt, under `cutoff` and `cutoff_spill`, at 12 and 42 producers.
- **One reading:** `confirmed` when `cutoff_spill` is a `lever` for the learned stack at both sizes (EXP-0143's
  rule: gain beyond 3 SE and at least 5% of delivered units, no guard worse) and not harmful for the bar;
  `confirmed_12_only`, `confirmed_42_only` or `not_confirmed` otherwise.
- **The gate's development worlds, reported:** the same two stacks under both rules on registry v2's
  development gate worlds. Sealed worlds are not touched.
- **Events recorded.** Every reading job plays as a recording system; the event store is the source of the
  fund tables, and this read is its first consumer and its test at full scale.
- **Records:** an EXP directory with the dataset's manifest, HISTORY, the DIAGNOSTICS 43 outcome.

Not in this change: adopting the rule, an ADR for adoption, a new registry, roster, champion or gate parameter,
training or re-tuning, the roster's hindsight baseline under the rule, a ceiling arm, an adaptive rule or a
fund agent. After a `confirmed` reading the director brings the adoption ADR to the user.

## Impact

- New: `train/m6_fund_confirm.py`, `train/registry/m6_prereg_v34.json`, reserved seeds for `m6-fund-v1`.
- No change to `domain/`, `env/`, a pinned function (v27–v33) or a gate file.
- Compute: tranche 35 vCPU-h on a Hetzner x86 `ccx33` (director's authority; estimate ≈ 19).
- add-event-store's task 3.1 shrinks to uploading and verifying this read's dataset once the bucket keys exist.
