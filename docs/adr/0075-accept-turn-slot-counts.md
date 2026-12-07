# ADR-0075: The accept turn's slot counts as a setting, and the counts

**Status:** accepted (rebuild-learned-stack rulings 41, 44, 45; 2026-12-07)

## Context

Under producer turns (ADR-0062) the accept turn lists at most `K_BID` = 64 bids, `K_RES` = 48 carried reservations and
`K_PEND` = 48 pending claims per producer and cycle. Bids past the 64th are declined; claims past their slots are kept
in default order. On loaded worlds at 42 producers under `headroom` (ADR-0074) the bid lists pass 64 by far, so a stack
under turns there is held back while the hand-written stack on the plain auction is not (DIAGNOSTICS 59).

## Decision

1. **A setting, not a constant:** `accept_slots` (world file `acceptSlots`: bids, reservations, pending), an
   action-encoding setting like `replenish_bound`. Unset = 64 / 48 / 48, today's action and every digest (left out of
   `config_digest`, the spec fingerprint and the stored world when unset; an explicit default is stored unset). Set,
   larger counts only, so a list that fits today's slots decodes the same and the default accept policy stays exact.
   An accept action encoded for other slots is refused (`decode_accept`). The learned turn heads are set-based (one
   row per bid or claim), so checkpoints load and play unchanged; a policy that encodes an accept action passes the
   env's slots (`accept_slots(spec)`).
2. **The counts: 1,024 / 128 / 96** (bids / reservations / pending). Rule (the director, add-sized-investments D12):
   per kind twice the largest list seen over a timing play of the reference and the teacher at 12 and 42 producers
   under `headroom`, rounded up to a power of two, never below 128 / 96 / 96.
3. **Where they apply:** the 42-producer cells under producer turns (the teacher read's teacher arms at 42, the 42
   transfer read, the gate's revision). Readings that must stay neutral against an earlier record keep 64 / 48 / 48
   (the teacher read at 12, whose largest list is 60).

## The timing play (EXP-0161, `eval/accept_slots_timing.py`; 4e6f029a, ccx23)

The 16 T-hard world-episodes at 12 and one calm T world per family at 42, under `headroom`, today's slots; arms
`k5_rf5x_nocap` x makeable_split, x MWWk, and the teacher `forecast|mean|5|0.5`.

| size | arm | largest bid list | bids + claims past today's slots |
|---|---|---|---|
| 12 | `k5_rf5x_nocap` x makeable_split | 55 | 0 |
| 12 | `k5_rf5x_nocap` x MWWk | 31 | 0 |
| 12 | teacher | 60 | 0 |
| 42 | `k5_rf5x_nocap` x makeable_split | **433** | 21,272 |
| 42 | `k5_rf5x_nocap` x MWWk | 85 | 25 |
| 42 | teacher | 77 | 35 |

Largest lists over all rows: bids 433, reservations 49, pending 11 (`slots.json`, sha256 `ecd4f3ae…`).

## Consequences

- The M6 records' 42-producer rows under turns were played under 64 slots; their declines past the slots were
  negligible (DIAGNOSTICS 59, rulings 44 / 45 marks).
- A further check is needed if a later play shows lists near the new counts (the timing play's lists are under today's
  slots, where declines can shorten later lists).
