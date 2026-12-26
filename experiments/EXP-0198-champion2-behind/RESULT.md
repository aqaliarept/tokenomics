# EXP-0198: where `s7` is behind a member (add-champion-iteration-2, the director's read of EXP-0197): mixed

**Play only; not an acceptance read.** The buffer check's four arms on `s6` and `s7`, on the 14 worlds of EXP-0197 where
`s7` falls behind a hand-written member.

## Plain English

**The question.** On 14 of EXP-0197's worlds at 12 producers `s7` is behind. On 13 of them a hand-written member
(almost always `k5_rf5x_nocap` × `makeable_split`) delivers more than 5% more after the warm-up; on the fourteenth `s7`
died. These worlds have light-to-moderate load and low capacity. On them the composite tiers ask upstream for 2 to 3
times what the raw tier can make (the director's trace). Is the shortfall the stock floor's, which `s7` learned
(`floor_caused`), or was `s6`, the stack before the floor, already behind there (`inherited`)?

**What was played.** On each world, with EXP-0197's world-episode, five stacks:
- `s6` (the arm `own`);
- `s6` with the floor on both composite tiers (`buf:peak`, the rule `s7` learned), on the final tier only
  (`buf:peak:final`), and on the intermediate tier only (`buf:peak:mid`);
- `s7`.

70 plays, all recorded.

**The answer: `mixed`.** `s6` is within 0.05 of the best member's fill on 6 of the 13 worlds where `s7` survives, and
more than 0.05 behind on 7. Neither reaches the line of 10.

**What the arms show beside it** (reported):
- **On four worlds the floor makes the shortfall.** `s6` is at or near the member there, and the both-tier floor drags it
  down: 0025 (`own` 1.000, `buf:peak` 0.664), 0028 (0.988 → 0.743), 0160 (0.952 → 0.580), 0166 (0.850 → 0.595). `s7`
  follows `buf:peak` on them.
  - A floor on one tier alone does not do this. On 0025 and 0028 `buf:peak:final` holds 0.985 / 0.990, and on 0028
    and 0160 `buf:peak:mid` holds 0.990 / 0.974.
  - It is the two floors together that drag the fill down, which fits the director's hypothesis: each tier's floor is
    computed on asks the tier below has already inflated.
- **On the others `s6` is already behind.** On 0123, 0153, 0158, 0194 and 0253, `s6` is 0.08 to 0.19 under the member, and
  there the floor helps: on 0153, 0158, 0194 and 0253 `buf:peak` beats `own`.
- **Within 0.05 of the best member,** of 13: `s6` 6, `buf:peak` 4, `buf:peak:final` 5, `buf:peak:mid` 6, `s7` 0.
- **The dead world (12-0229).** `s6`, `buf:peak`, `buf:peak:mid` and `s7` all die (cycle 13 to 14). Only `buf:peak:final`
  survives, filling 0.916.
  - In every dying arm the raw producers' capacity runs out first: p0_1 at cycle 7 (cycle 12 for `s6`), then p0_0 and
    p0_2.
  - The intermediate producers follow at cycle 12.
  - The death is inherited from `s6`. The intermediate tier's floor makes it come a cycle earlier.

**What changes.** The behind-region is not one cause. On part of it the two-tier floor `s7` learned costs units that `s6`
delivered; on the rest `s6` is already behind and the floor partly helps. The dead world dies under `s6` as well.

For the search (D4 puts these worlds into its training set), these are worlds where the floor's parameters (group A)
and their interaction across tiers decide the outcome.

## Results

| world | best member | `own` (`s6`) | `buf:peak` | `buf:peak:final` | `buf:peak:mid` | `s7` |
|---|---:|---:|---:|---:|---:|---:|
| 12-0025 | 1.000 | **1.000** | 0.664 | 0.985 | 0.577 | 0.724 |
| 12-0028 | 1.000 | **0.988** | 0.743 | 0.990 | 0.990 | 0.594 |
| 12-0123 | 1.000 | 0.815 | 0.719 | 0.856 | 0.700 | 0.686 |
| 12-0153 | 1.000 | 0.838 | 0.946 | 0.847 | 0.834 | 0.875 |
| 12-0158 | 1.000 | 0.910 | 0.999 | 0.935 | 0.941 | 0.944 |
| 12-0160 | 1.000 | **0.952** | 0.580 | 0.954 | 0.974 | 0.722 |
| 12-0166 | 0.984 | 0.850 | 0.595 | 0.815 | 0.818 | 0.805 |
| 12-0194 | 1.000 | 0.900 | 0.962 | 0.911 | 0.938 | 0.932 |
| 12-0214 | 0.727 | **0.714** | 0.757 | 0.731 | 0.759 | 0.660 |
| 12-0218 | 1.000 | 0.923 | 0.936 | 0.921 | 0.972 | 0.939 |
| 12-0226 | 1.000 | **0.977** | 0.965 | 0.955 | 0.949 | 0.932 |
| 12-0253 | 1.000 | 0.868 | 0.939 | 0.778 | 0.955 | 0.946 |
| heavy-calm-12-0000 | 0.547 | **0.547** | 0.427 | 0.477 | 0.525 | 0.414 |
| 12-0229 (dead) | 1.000 | dies | dies | 0.916 | dies | dies |

The table gives fill after W; bold marks `own` within 0.05 of the best member. The `s7` column reproduces EXP-0197's
rows exactly (checked).

## Validity

- **On the worker:**
  - the run valid: 70 plays, no failure;
  - every `s7` play equal to its EXP-0197 row on every field;
  - the dataset verified, and every recorded row's units equal to the event query.
- **Recompute MATCH on the worker:** the reading rebuilt, the dataset verified, one episode per arm replayed exactly.
  The intermediates were deleted after it.
- **On the research VM:** the dataset verified again (MATCH, 27 MB).

## Run

- **Pre-registration:** `openspec/changes/add-champion-iteration-2/notes/behind.md` (sha256 `bc24c489…`), with the
  world list derived from EXP-0197's reading by the stated rule and checked by the driver. The driver is
  `eval/champion2_behind.py` at b89e5fdf; the run commit 733168ed, with the suite ledger complete there.
- **Worker:** ccx23 183027226, launched in the foreground; the alive check passed.
- **The price:** from EXP-0197's seconds, estimate 1.37 vCPU-h against the line 3, stop 2.06. The plays took 4 minutes.
- **Cost:** worker life **0.414 vCPU-h**, in I2.

## Events

- **Dataset:** `EXP-0198-champion2-behind` at `/srv/research/event-data/EXP-0198-champion2-behind/run/b/events/dataset`
  (outside git, 27 MB, every play with `decision_intent`). Manifest: `artifacts/manifest.json`.
- **Query:** `eval/events/analyses/champion2_behind_death.sql` (what runs out first on the dead world).

## Conclusions

- **`mixed`.** The behind-region holds two causes:
  - on four of 13 worlds the two-tier floor `s7` learned drags it below `s6` (a floor on either tier alone does not);
  - on the others `s6` is already behind, and the floor partly helps.
- **The dead world dies under `s6` too.** Its raw producers' capacity runs out first; only the final-tier-only floor
  survives it.
- **Next:** the director reads the events; D4's training worlds include this region (the floor's tier interaction is
  what the search's group A moves).
