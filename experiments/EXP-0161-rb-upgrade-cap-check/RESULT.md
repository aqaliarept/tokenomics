# EXP-0161: the upgrade refusal check (rebuild ruling 43) and the slot timing play (rulings 41, 44): `not_ahead`; slot counts 1,024 / 128 / 96

**Plain English.** Two questions on one worker. **First:** the hand-written reference planner (`k5_rf5x`, and its
uncapped twin `k5_rf5x_nocap`) refuses every upgrade that would take a producer past the capacity one restoration per
cycle can keep up (the sustainable max). That refusal was built to keep the old run-down statistic (current over max
capacity) high; the user's guard now reads working capacity instead, so the director asked whether the reference is
stronger without it. If it were, the teacher read (3.2) would be judging the teacher against a held-back reference.
**It is not:** the same planner without the refusal (`k5_rf3x_nocap`) delivers 2.9% fewer units on the 16 T-hard
world-episodes, ahead on none of them, and ends with less working capacity (0.84 of R's as the plain mean of
per-world ratios, 0.83 with each ratio capped at 1, the guard's form). The refusal drops 1,360–2,523 chosen
upgrades per member over the 16 world-episodes, and those upgrades raise max capacity without raising what the producer
can work. R and the frozen teacher read stand. **Second:** how long the accept turn's lists get, to set its slot counts
(the turn lists 64 bids today). At 12 producers the longest bid list was 60; at 42 producers the uncapped reference with
makeable_split reached 433, so the counts are 1,024 bids, 128 reservations and 96 pending claims (ADR-0075).

- **Run:** ccx23 179437294 at 4e6f029a, 18:02–18:11Z, worker life **0.796** vCPU-h (stage 3, billed 13.790); guard 3;
  `job.exit` 0; the check's recompute MATCH. Rows: `artifacts/check/` (`reading.json`, `rows.jsonl`, `run.json`) and
  `artifacts/slots/` (`slots.json`, `rows.jsonl`, `plan.json`).

## The upgrade refusal check (`eval/upgrade_cap_check.py`, rule pinned in its text)

V = the better of `k5_rf3x_nocap` x makeable_split / x MWWk per world-episode; R = the best of the four present members
(attempt 4's R). Neutrality: 64 / 64 present rows equal attempt 4's (units, deaths, r_end, held).

| reading | d = V − R (mean over 16) | SE | floor (3 SE) | ahead / level / behind | working capacity at the end, V / R (plain mean of ratios; capped at 1) | deaths V / R |
|---|---|---|---|---|---|---|
| **`not_ahead`** (failing: d > 3 SE; working capacity not lower) | −279.3 (−2.9% of R) | 156.8 | 470.5 | 0 / 5 / 11 | 0.841; 0.834 | 0 / 0 |

- Largest losses: shocked-258 −2,075, calm-044 −1,642 (working capacity 0.49 of R's, its own ratio), calm-040 −350. The teacher is
  +800 above V on average.
- Upgrades the refusal dropped (present members, 16 world-episodes): `k5_rf5x` x ms 1,410, x MWWk 1,360;
  `k5_rf5x_nocap` x ms 1,384, x MWWk 2,523. Upgrades applied: the variant 3,675 / 5,160 against the uncapped members'
  2,979 / 3,637.
- **Like for like** (refusal off against on, the same orderer; the director's read of the rows, ruling 47):

| orderer | units | upgrades applied | restorations applied | working capacity at the end (plain mean of ratios = capped at 1: no ratio above 1) |
|---|---|---|---|---|
| makeable_split | −2.6% | +23% | −0.1% | 0.81 |
| MWWk | −10.4% | +42% | +0.2% | 0.75 |

  So the refusal protects units under today's fixed restoration: past the sustainable max an upgrade raises max
  capacity but not what the producer can keep working, and it costs supply.
- **Leads to (rulings 43, 47):** R and the teacher's gates stand as frozen; no new member, no grid replay; 3.2 is
  refrozen for the slots only (rulings 44 / 45 / 47).

## The slot timing play (`eval/accept_slots_timing.py`)

See ADR-0075 for the table by size and arm. Largest lists: bids 433, reservations 49, pending 11; counts 1,024 / 128 /
96 (2 x the largest, a power of two, floors 128 / 96 / 96). The 42-producer teacher played in 245 s (under the 600 s
cut). 21,332 bids and claims past today's slots in all, 21,272 of them `k5_rf5x_nocap` x makeable_split at 42.
