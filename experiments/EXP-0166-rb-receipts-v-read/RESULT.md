# EXP-0166: the teachers' read on V under the new fund rule (`spend_receipts` + `fund_use = asked`; rebuild rulings 57, 61, 63; ADR-0076): valid; the stage-B teacher is ahead of R in both 12-producer cells and labels DAgger; the tripwire does not fire

**Plain English.** The user adopted a new rule for how the investment fund is shared among producers in new world sets:
each producer's budget follows the tokens it received, weighted by how often it actually asked for anything (ADR-0076,
"variant A"). This read played the teachers and R (the best hand-written stack: the best of the roster's members per
world-episode) on the validation worlds (V) under that rule. It answers two questions: does any stack the rule could hurt
lose units or die (the user's **tripwire**), and which teacher's labels the next DAgger run imitates (ruling 53's
labeller rule).

**The headline: under the new rule the stage-B teacher (the forecast planner that also decides investments) is clearly
ahead of R at 12 producers** (the director's recompute from the rows, rebuild ruling 63):

| cell (12 producers) | stage-B − R, units per world-episode | SE | worlds ahead | ratio | label |
|---|---|---|---|---|---|
| V calm | +664 | 135 | 16 / 16 | 1.089 (every world ≥ 1.05, 6 ≥ 1.10) | `teacher_ahead` |
| shocked panel | +1,676 | 373 | 4 / 4 | 1.122 | `teacher_ahead` |

Under the old rule (`spend_cutoff`, EXP-0163) its calm cell was only level with R because it lost two large worlds to
the fund loop of DIAGNOSTICS 64. Those two worlds now sit at 1.36 × and 1.19 × their cut-off rows; every other world is
unchanged (median 1.002). The loop was the whole of that loss.

**The tripwire does not fire.** Each stack against its own recorded `spend_cutoff` rows (EXP-0160 / EXP-0163):

| cell | R | present teacher | stage-B teacher |
|---|---|---|---|
| 12 calm | +0.3 (3 SE 47), 1.000 | −2.4 (34), 0.9997 | +493 (1,029), 1.064 |
| 12 shocked | −12 (54), 0.999 | +61 (226), 1.004 | +422 (1,136), 1.028 |
| 42 calm / V-shocked | 1.017 / 1.004 | 0.998 / 1.003 | not played (its own step) |

Every 12-producer cell is `level`; no death of R or of a teacher (the one death is the `random` member at 42 shocked).
These ratios are the tripwire's: they compare a stack with itself under two rules and do not show the stage-B teacher's
lead over R, which is the table above.

**The labeller.** Every clause of ruling 53's rule holds, so `who_labels_dagger` = **`stage_b`** (`invest:utilg`):
ahead of R in both cells (above); against the present teacher calm `ahead` (+281, SE 57, 16 of 16) and shocked
`level` (+933, SE 389, ahead on all 4), working capacity never lower (1.73–1.80 ×); no death at 12. The present teacher
against R: +384 (SE 88) calm, +743 (SE 329) shocked, ratios 1.051 / 1.054.

**The fund, from the events** (`eval/events/analyses/fund_idle.sql` over `EXP-0166-v-read`, every 12-producer episode:
V calm and the shocked panel): the share of the fund granted to no ask is **4.8%** for the stage-B teacher, **10.1%**
for the present teacher, 6.4–8.5% for R's members (on T under A, EXP-0167: 21.9 / 10.8 / 9.4%). The stage-B teacher's
input units granted nothing are 29 of 674 k (18,561 of 78 k on its two cut-off sample plays).

## Run

- Pre-registration `rb_prereg_receipts_v_read_v1.json` **7a96a4d8** (`--signal asked`), frozen at b768e259; run commit
  **7aade860**; ccx23 179564985 (x86), created 13:07:28Z; size on the worker: estimate 4.038, guard 6.06, stop 5,234 s
  (allowance 9, billed before 1.140); run rc 0 in 1,631 s; recompute **MATCH**; `reading.json` `status: valid`,
  `invalid: []`; the cut-off sample (12 rows replayed under `spend_cutoff`) equals EXP-0160 / EXP-0163's rows.
- Option (a) as frozen: R and the present teacher at 12 and 42, the stage-B teacher at 12 only (its 42 step is its own,
  ruling 53's death clause scoped to 12 until then).
- Worker life **2.046** vCPU-h → stage 4 (billed **3.186** with the ledger worker's 1.140; allowance 9).

## Events

Every 12-producer job but the twins recorded (the twins are the record's neutrality reference): dataset
**`EXP-0166-v-read`**, 180 episodes, 145 Parquet files, 94 MB, at `/srv/research/event-data/EXP-0166-rb-receipts-v-read/run/events/dataset`
(outside git; `verify` MATCH on the VM). Its manifest is committed: `artifacts/run/events/manifest.json`
(sha256 d7747e12…).

## The 42-producer step (rebuild ruling 63; `eval/rb_receipts_v_read42.py`, pre-registration 0d0c710f)

The stage-B teacher's nine 42-producer plays, cut from the main read under option (a), played under the same rule with
events recorded. **Valid; no stage-B death at 42, so ruling 53's death clause holds and the labeller stands
(`stage_b`).** All nine played under `asked`; each row's digests equal EXP-0163's stage-B row and EXP-0166's
present-teacher row of the same world-episode; the shortest play replayed exactly from the dataset; recompute MATCH.

Reported, never deciding (units per world-episode, the stage-B teacher against R / the present teacher / its own
`spend_cutoff` rows):

| cell at 42 | vs R | vs the present teacher | vs its own `spend_cutoff` rows |
|---|---|---|---|
| V calm (4 worlds) | **+1,249 (3 SE 1,155), ahead, 4 of 4, 1.061** | +186 (287), level, 1.009 | −2.8 (10), level, 1.000 |
| V shocked (2 worlds) | +5,715 (5,915), level, 2 of 2, 1.269 | +1,141 (1,827), level, 1.044 | +63 (150), level, 1.002 |
| shocked panel (1 world, 3 episodes) | 1.091 (one world: undefined) | 1.018 | 0.999 |

End working capacity 1.7 to 2.1 × R's and the present teacher's. Fund at 42 under `asked`: 220 of 446 k input units
granted nothing, no intermediate starved, the raw tier's idle share 0.9%.

**Run.** ccx23 179577803 at f09227cd; size estimate 3.511, guard 4.81 (= min(1.5 × 3.511, 5.81 − its ledger worker's
0.996)), stop 4,187 s; run 2,965 s, exit 0; worker life **3.522** → stage 4 (EXP-0166 in all 1.140 + 2.046 + 0.996 +
3.522 = 7.704 of 9). Dataset **`EXP-0166-v-read-42`**, 9 episodes, 17 MB, at
`/srv/research/event-data/EXP-0166-rb-receipts-v-read/run42/events42/dataset` (verify MATCH); manifest
`artifacts/run42/events/manifest.json` (sha256 d258007b…); outputs in `artifacts/run42/`.

## Files

`artifacts/run/read/`: `reading.json` (the tripwire, reads 1 and 2, the labeller, the fund tables, the reported
tables), `rows.jsonl`, `run.json`, `sizes.json`, exit markers; `artifacts/run/`: `job.exit`, `stamps`, `host.json`,
logs.

## Conclusions

- **Under the new rule the stage-B teacher is ahead of R in both 12-producer cells** (+664, 16 of 16 calm, ratio
  1.089; +1,676, 4 of 4 shocked, 1.122) and is the labeller for the next DAgger run (rebuild ruling 63).
- **The new fund rule passes the user's tripwire on V:** R and the present teacher keep their units at 12 (and where
  read at 42) and nothing dies. ADR-0076 stands as adopted; nothing goes back to the user.
- **The rule removes the starvation the stage-B teacher suffered under `spend_cutoff`** (unfunded input units 24% →
  0.004%) and keeps the idle fund near the old rule's for every stack.
- **The 42-producer step holds** (ruling 63): no stage-B death at 42; the stage-B teacher ahead of R on V calm at 42
  (+1,249, 4 of 4) and level with the present teacher; the labeller stands.
