# Proposal: the second champion iteration on the present worlds

## Why

`s7` is the first learned champion: it passed the sealed read of gate set v4.1 at 12 and 42 producers (EXP-0196,
rebuild ruling 91). It is learned by imitation of a planner and of hand-written rules, it sits at 0.96 to 0.99 of
its teacher on the development worlds, and its last step (the stock floor) was found by a director's diagnosis.
The project's goal is a stack that improves itself.

The user decided on 2026-12-20 (ask tool, "Второй круг на этих мирах"): the next step is a second iteration on the
present worlds, under the same world rules; the next stack is to surpass `s7` and the teacher **by learning, not by
a hand-made diagnosis**. The learning method is the user's decision and is asked separately.

One fact shapes the iteration before any method: on the hard development worlds `s7` already fills 0.968 of the
orders placed after the warm-up (17 of 24 worlds at 0.98 or more; six at 0.83 to 0.95). Set v4 was chosen for room
above the hand-written members, not above `s7`. A second iteration needs worlds where the champion leaves room.

## What Changes

- A **headroom map of the champion**: where in the world space, under set v4's rules, `s7` leaves room after the
  warm-up, how much, and what loses the units there (from the events).
- The iteration's learning method, its training worlds and its gate worlds, fixed after the map and the user's
  answers (design D3 to D5, written then).
- `rebuild-learned-stack` is archived: its goal, a learned stack through the gate, is reached.

## Impact

- Code: a map driver on the pattern of `eval/gate_v4_probe.py` / `gate_v4_heavy.py` with `s7` as the subject.
- Specs: `champion-iteration` (new).
- Compute: tranche I2 = 60 vCPU-h; the map's line is 15.
