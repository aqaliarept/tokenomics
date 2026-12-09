# ADR-0072: Gate v3 judges run-down and starvation as paired guards

Status: accepted (the user, 2026-12-01, asked with the tool; add-gate-v3 design.md R11)

Amended by ADR-0077: in a parameter file with `run_down_measure = working_capacity` (every v4 file) the run-down
clause reads working capacity at the end instead of r_end / r_start; files without the field are unchanged.

## Context

Gate v1 and v2 guard two side effects with absolute lines calibrated on the roster: an episode must end at no
less than X of its starting capacity ratio, and no consumer's fill rate may fall below Y. X and Y are the 5%
quantiles of the values of the members that set the hindsight baseline; a single failure rejects the candidate.
add-gate-v3 D4 made the lines per family.

The v3 development screen (EXP-0154) derived lines that cannot be frozen:

- X of `ws_wide` came out at 0.281 (v2: 0.7516). A `random`-producer member sets the hindsight baseline on three
  episodes, ahead of the planner by 0.3 to 0.5% (inside the replicate noise), and ends them at 0.12 to 0.28.
- Y of the guard family `sparse_wide` came out at 0.990: the hindsight baseline fills 99.8% there.
- Y of `ws_loaded` is 0.526, pooled over worlds whose baseline member leaves its worst-served consumer anywhere
  between 0.18 and 0.94.
- On 64 of the 256 world-episodes no roster member passes both lines.

An absolute line fits a set of similar, nearly saturated worlds. A v3 family pools worlds that differ widely in
what the best hand-written stack delivers, so one line is hollow for some worlds and out of reach for others.
One X and one Y for the whole set (the v1 / v2 rule) still leaves 34 world-episodes where no member passes.

## Decision

Under parameter version 3 the gate judges run-down and starvation as it judges the full-order share (ADR-0069
amendment, add-gate-v3 R8): against the member that sets the hindsight baseline on the same world-episode.

- Clause `run_down_ratio`: the candidate's end-over-start capacity ratio over the reference member's.
- Clause `worst_fill_ratio`: the fill rate of the candidate's worst-served consumer over that of the reference
  member's worst-served consumer.
- Each episode ratio is capped at 1; a world's ratio is the mean over its episodes; a cell (size × regime, gate
  cells and guard cells apart) passes when the equal-weight mean of its worlds is at least the margin.
- Margins `run_down_margin` and `worst_fill_margin` are 0.95, fixed in the parameter file, never derived.
- X and Y stay derived per family and are reported as monitored. The zero-death clause is unchanged.
- Parameter versions 1 and 2 keep their absolute clauses, byte for byte.

## Consequences

- A candidate is asked to treat capacity and its worst-served consumer about as well as the best hand-written
  member does on that world, wherever the world sits between easy and hard.
- A `random`-producer member that wins an episode within noise no longer sets a line for a whole family. On the
  screen's rows such a member, played as a stand-in candidate, has a run-down ratio of 0.20 to 0.58 per cell and
  fails; the strongest planner stack has 0.95 to 1.00.
- The guards are averages over a cell: one bad world among twelve can pass. Per-world ratios are in every report.
- The cap makes the two clauses one-sided, unlike the full-order clause, which stays as frozen.
- The frozen v3 set is derived again from EXP-0154's rows; no episode is replayed.
