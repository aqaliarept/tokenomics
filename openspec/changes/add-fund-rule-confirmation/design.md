# Design: add-fund-rule-confirmation

## Context

- EXP-0143 (`experiments/EXP-0143-m6-fund-rule/RESULT.md`): the numbers in proposal.md. Its driver
  `train/m6_fund_rule.py` (v33) holds the rule switch `_ruled`, the guard rule (paired 3 SE; deaths also by a
  rise above 0.01) and the labels `lever` / `minor` / `none` / `harmful`.
- EXP-0139 (`train/m6_ttl_read.py`, v29) is the pattern for a read on fresh worlds: `m6_indep_read.draws` under
  an atlas name, a screening stage with the bar only (ρ > 0.28, bar alive, bar fill < 0.95, in waves), a
  selection locked before any reading job, a reading stage, seeds reserved in
  `order_es_worlds.later_reserved_seeds`.
- The event store is merged (add-event-store, ADR-0065): `build_system(..., record_events=True)` returns a
  recording system; `eval/events/` writes JSON lines, converts to Parquet through DuckDB, builds and verifies a
  manifest, uploads when the bucket is configured, and runs `analyses/fund_accounting.sql`. Measured so far
  only on the hand-written stack at 12 producers.
- Registry v2 (`eval/registry/worlds_v2.json`): 12 development worlds with status `gate` at 12 producers and 12 at
  42 (calm and shocked; reserves and sealed worlds beside them).

## D1. Worlds

- **Fresh worlds (deciding).** Atlas name `m6-fund-v1`; pools 192 / 96 in draw order at 12 / 42 producers,
  targets 48 / 24, floors 36 / 16; horizons 100 / 200; 2 episodes × replicates 0 / 1. Two stages that never
  share a seed: `m6-fund-screen` (the bar at today's rule only; EXP-0139's three filters, in waves;
  `selection.json` and its lock written before any reading job is built) and `m6-fund-read`. Timing worlds
  under `m6-fund-v1-timing`. The read's seeds are reserved as source `m6_fund` in the tier `order_es_worlds.post_v29_reserved_seeds` (ruling 1);
  a draw whose world or episode seed belongs to an earlier set is skipped and recorded.
- **Gate development worlds (reported).** Registry v2 entries with split `development` and status `gate`, their
  three episode seeds, replicate 0, the registry's horizon. A job naming a sealed world is refused. These rows
  enter no deciding reading.

## D2. Arms and rules

`k5_rf5` (the bar, + MWWk) and `f40_v15` (the deployed learned stack; the deciding arm), each on its EXP-0139
job path, neither rebuilt. Two rules with the same draw keys: `cutoff` (unset, the pinned code path) and
`cutoff_spill`, set through `m6_fund_rule._ruled` by import. No ceiling arm: in EXP-0143 it equalled the spill
at 12 producers and stayed within noise at 42; whether the pool ever runs short is read from the recorded
grants instead (D6).

## D3. Recording

Every reading job (fresh and gate) plays as a recording system and writes the event tables of add-event-store.
No eval-layer observer is attached. The dataset is named after the EXP directory.

- **Twin.** The same job without recording, on replicate 0 at 12 producers, on the first 8 kept worlds at 42
  and on one gate world per size and regime. A twin must equal its recorded play on every field but the timing
  fields.
- **Where the dataset goes.** With the bucket configured (`~/.config/tokenomics/s3.env`), segments are uploaded
  as they close and verified. Without it the dataset is pulled to the research VM under
  `/srv/research/event-data/` (outside git), its manifest is committed, and it is uploaded later; the
  manifest's hash does not change.
- If the timing step finds a twin difference or a recording failure, the size step cuts recording (`events`)
  and the read runs without it; the reading does not wait for the store.

## D4. Validity

A miss makes the run `invalid` (exit 2, no reading):

1. Screening rows are the bar under today's rule only; no reading row exists before the selection lock.
2. Demand and shock digests are equal across rules, arms and replicates of a world-episode.
3. Every twin equals its recorded play (D3).
4. Every row ran under its job's rule, read from the system at reset (unset on a `cutoff` job).
5. **Fund identities** from the recorded grants, per cycle, under both rules: a producer's stage 2 grants ≤ its
   stage-1 budget, total grants ≤ the fund, no order above its target; under `cutoff` no extra grant; under
   `cutoff_spill` extra grants only to orders stage 2 left below target (ruling 6). Checked by a query over
   the dataset.
6. **The copy at full horizon** (timing only): each timing job under `cutoff` is played once through the
   pinned method and once with the rule path's copy bound; the two rows must be equal.
7. A failed job, an observation or action outside its space, a missing, doubled or foreign row, a dataset file
   that differs from the manifest.

With recording cut (D3), checks 3 and 5 are dropped and named as dropped in the result.

## D5. Readings

Per size (12 and 42) and arm, by EXP-0143's rules unchanged:

1. **Prize** of `cutoff_spill` against `cutoff`: per world the mean over its episodes and replicates of the
   difference in delivered units; the mean over worlds, floor 3 SE → `gains` / `level` / `loses`; relative
   prize over the mean under `cutoff`.
2. **Guards** against the same stack under `cutoff`: run-down and starvation share by the paired 3 SE floor;
   deaths by that floor or a rise of the death share above 0.01.
3. **Label:** `lever` (gains, relative prize ≥ 0.05, no guard worse) / `minor` / `none` / `harmful`.

**The reading**, from `f40_v15`: `confirmed` (`lever` at 12 and at 42, and the bar `harmful` at neither),
`confirmed_12_only`, `confirmed_42_only`, `not_confirmed`; `undefined` when a size stops below its floor of
worlds. The bar's labels are reported beside it. Nothing here is marked diagnostic: the worlds are fresh.

## D6. Reported, never deciding

The bar's labels; the edge `f40_v15` − `k5_rf5` under each rule by EXP-0139's rule; from the event store, per
rule, arm and size: the share of the fund spent, budgets, asks and grants by role, asks unmet after stage 2 and
after the rule, the share of cycles where the pool did not cover every unmet ask, input orders never funded by
role; held stock, investment rejection, lost units by the routing tracer's reasons; by regime and ρ tercile;
per world. **Gate development worlds:** the prize per arm by size and regime, with the same guards. **The
store at scale:** recording overhead per size and arm from the twins, bytes per episode and table, conversion,
upload and query times.

## D7. What each reading leads to

- **`confirmed`:** the director brings an ADR to the user proposing `cutoff_spill` as the rule of new world
  sets (existing sets keep today's rule and stay reproducible), with what adoption needs: the gate's registry,
  roster and parameters re-screened under the rule (gate v3; each a human gate), the learned stack rebuilt or
  re-read under it, and the side effects (held stock, run-down).
- **`confirmed_12_only` or `confirmed_42_only`:** to the user with the size that failed and its cause read from
  the recorded events, before any proposal.
- **`not_confirmed`:** EXP-0143's gain did not carry to fresh worlds; the difference between the two world
  sets is diagnosed from the events and EXP-0143's rows first.

## D8. What the result cannot say

The stacks were built under today's rule. The roster's hindsight baseline under the rule is not measured: two
stacks on development gate worlds show the direction, not the gate's new reference. Sealed worlds are not
read. A world where the asks exceed the fund is not in the sample unless the screen draws one.

## Rulings before the v34 freeze (director, 2026-11-30)

1. **Reserved seeds.** Adding source `m6_fund` to `later_reserved_seeds` would void v29, which fingerprints that
   function, `reserved_union`, `all_reserved_seeds` and `fresh_candidates`, and the set they rebuild. A third
   tier stands beside them: `post_v29_reserved_seeds()`, with `every_reserved_seeds()` (refuses a reused
   source name) and `training_reserved_union()`, which the only training draw (`run_bar`) uses; v34 pins the
   `m6_fund` source by its seed digest. Every pin test v21 to v33 passes. Because `fresh_candidates` still
   defaults to the two older tiers, a test scans the package and fails on any call to it outside tests that
   does not pass `reserved` explicitly. Later reads add their seeds to the newest tier only.
2. **Gate sample.** Registry v2 has 12 worlds with status `gate` per size (the 20 of D1 counted reserves). Each
   is played on its first three episode seeds, replicate 0: 288 episodes. The registry's remaining seeds of
   shocked worlds are not played; the part is reported and is not the gate's own sample.
3. **Twins** on both rules and both arms (about 552 episodes): the recording path differs under a rule, and
   this read is the store's test at scale.
4. **A size confirms** when `f40_v15` reads `lever` at that size and the bar is not `harmful` at that size.
5. **A size below its floor** reads `undefined`; the other size and the gate part still play, and the overall
   reading is `undefined`. The director then decides on a wider pool for the failed size.
6. **Fund identities** decide under both rules: a producer's stage 2 grants ≤ its budget, total grants ≤ the
   fund, no order above its target; under `cutoff` no extra grant; under `cutoff_spill` extra grants only to
   orders stage 2 left below target.
7. **Gate horizon** is the registry's: 100 at both sizes. Fresh worlds keep 100 / 200.

## Risks

- **Recording at scale** is new for the learned stack and for 42 producers: the timing step measures it and D3
  lets the read go on without it.
- **The screen may stop short of a floor** at 42 producers, as any fresh-world read can; then the reading at
  that size is `undefined` and the director decides on a wider pool.
- **Slower episodes under the spill rule** (EXP-0143: about 15%): the size step uses the timing step's seconds.
