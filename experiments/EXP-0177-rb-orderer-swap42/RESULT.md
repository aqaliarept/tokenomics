# EXP-0177: the orderer swap at 42 (rebuild ruling 78): valid; both arms `not_routing`; another orderer does not lift `s5` where it is behind R, it lowers it

**Plain English.** At 42 producers the candidate `s5` (EXP-0176) loses its units mostly where final producers decline
consumer orders they have no inputs for, while a like producer held them (the record read, ruling 78). Is the cause
where its orderer sends the orders? This step kept everything `s5` learned (its buying, its toggles, its accept head)
and swapped only its orderer: (i) the base stack's orderer (an imitation-learned split router) and (ii) the
hand-written `makeable_split` (each order split in proportion to what each producer can make now), on the nine V
world-episodes at 42. Pre-stated per arm: **`routing`** if the arm meets the line (0.95 of R on at least 7 of 9, no
death) and both `ws_wide` calm world-episodes rise against `s5`'s own units; **`partly`** if both rise but the line is
not met; **`not_routing`** otherwise. **Both arms read `not_routing`:** the base orderer reaches the line on 5 of 9 and
lifts calm-005 only (+0.5%), `makeable_split` reaches it on 3 and lifts neither; both are below `s5` pooled (0.968 and
0.944 of `s5`) and on `ws_wide` calm-001 lose another 17 to 18%. **Where the orders are sent is not what holds `s5`
back;** the record read's other reading stays: the final tier buys too little. The director's caution applies: both
orderers were built for heavy-buying stacks and `s5` buys lean.

## Results

| world-episode | `base_orderer` / R (/ `s5`) | `makeable_split` / R (/ `s5`) | full orders / R's (base, split) |
|---|---|---|---|
| ws_wide shocked-259 | 1.053 (0.951) | 1.026 (0.926) | 0.942, 0.902 |
| ws_loaded calm-005 | 1.035 (1.000) | 1.036 (1.000) | 1.042, 1.044 |
| panel 1778699018 | 0.974 (0.978) | 0.914 (0.918) | 0.935, 0.824 |
| ws_loaded calm-004 | 0.968 (0.970) | 0.923 (0.925) | 0.897, 0.862 |
| panel 533770213 | 0.953 (0.996) | 0.963 (1.006) | 0.907, 0.915 |
| ws_wide calm-005 | 0.916 (**1.005**) | 0.793 (0.871) | 0.833, 0.690 |
| ws_wide shocked-271 | 0.912 (0.924) | 0.866 (0.877) | 0.870, 0.814 |
| panel 652186053 | 0.909 (0.962) | 0.942 (0.996) | 0.847, 0.912 |
| ws_wide calm-001 | 0.696 (0.826) | 0.694 (0.824) | 0.642, 0.634 |

- **`base_orderer`:** 5 of 9 at 0.95 of R, no death; calm-001 falls (8,715 against `s5`'s 10,549), calm-005 rises
  (17,016 against 16,931): `not_routing`. Pooled 0.960 of R, 0.968 of `s5`; mean full-order ratio to R 0.879 (`s5`
  0.908).
- **`makeable_split`:** 3 of 9, no death; both calm worlds fall (8,688; 14,741): `not_routing`. Pooled 0.936 of R,
  0.944 of `s5`; mean full-order ratio 0.844.
- **The head's declines and the stock** (`stock_and_head_by_tier.sql`, checked against the rows): on calm-001 the head
  still declines about half of the default-accepted composites under both orderers (final tier 9,094 of 17,323 and
  10,288 of 18,794 against `s5`'s 9,816 of 20,357); the final tier's mean stock stays where `s5` keeps it (11.6 and 8.2
  units a producer against 11.2), the intermediate tier's falls (31.8 / 31.5 against 37.0). On calm-005
  `makeable_split` raises the declines (16,297 of 31,031 at the final tier against 11,513 of 28,444) with less final
  stock (18.2 against 24.7). Sending orders elsewhere does not find stock that `s5`'s final tier does not hold.
- Neutrality: `own` on calm-004 equals EXP-0176's row (7,113 units, no death, the full-order counts, the head's 6,930
  declines of 21,208).

## Run

- Pre-registration `rb_prereg_orderer_swap42_v1` **f86ee58f** (frozen at 97a3cc3d after one review round); run commit
  9feb7759; ccx13 179697894 (AMD EPYC-Milan), foreground, alive check passed.
- Size: 19 plays at `s5`'s measured seconds x the measured orderer overhead (one horizon-15 sample, rounded up: 1.0 /
  0.7) x 1.5: estimate 0.961, guard 1.441, stop 2,376 s. Run 994 s, rc 0, recompute **MATCH**; worker life **0.713** →
  RB-2's step. Its freeze ledger ran on the VM (one file).
- Validity: every planned row; digests equal to EXP-0176's; `own` equal; every episode in the dataset; the dataset
  verifies; `accept_head_by_episode.sql` and the stock tables' head counts equal to the rows; EXP-0176's dataset
  verifies; the shortest play replayed exact.

## Events

Dataset **`EXP-0177-orderer-swap42`** at `/srv/research/event-data/EXP-0177-rb-orderer-swap42/run/read/events/dataset`
(65 MB, outside git), with `decision_intent` and `accept_head`; verify MATCH. Manifest
`artifacts/run/events/manifest.json` (sha256 6e626b17…). The `arm` column reads `s5:acc:exp` for every arm: split by
`episodes.job_key`.

## Files

- `artifacts/run/read/`: `reading.json` (per arm the reading, the line, the rises, deaths, per world-episode figures;
  the stock and head tables), `rows.jsonl`, the plan and size, exit markers; `artifacts/run/`: stamps, host, logs.

## Conclusions

- **`not_routing` for both orderers:** neither meets the line nor lifts both `ws_wide` calm world-episodes; both lower
  `s5` pooled (0.968, 0.944) and on calm-001 by 17 to 18%.
- **The record read's routing branch is not confirmed by the discriminating check:** where the orders go is not what
  holds `s5` under R. The open reading is the level the final tier buys (7.05 against the labeller's 21.76, ruling 78's
  read), with the caution that both swapped orderers were built for heavy-buying stacks.
- **Next:** the director's.
