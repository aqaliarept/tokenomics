# ADR-0078: The gate reads the orders placed after a warm-up (`warmup_cycles`); the start is reported apart

**Status:** accepted. The user decided on 2026-12-19, asked with the tool ("Режим после разгона"; add-gate-v4 ruling 10,
design D9). The code is add-gate-v4 task 6.1. A set without the field decides as before, byte-identical.

## Context

Every stack starts an episode from empty stock and no receipts. Under the world rules of new world sets (stock free,
no replenish cap, the receipts fund with its use factor) the hard families are filled from about cycle 31 on by every
strong stack. The gate's unit margins (1.05 calm, 1.10 shocked) were therefore read on how fast a stack fills the chain
from empty in the first cycles (add-gate-v4 ruling 9, from the events: `fill_by_placement.sql` over EXP-0181 and
EXP-0182). Fill of consumer orders by the cycle they were placed, cycles 1–5 / 6–15 / 16–30 / 31 on; in brackets the
share of the stack's lost units placed in cycles 1 to 30:

| cell | the labeller | `s6` | the member that most often sets the hindsight baseline |
|---|---|---|---|
| 12 calm | not played | 0.40 / 0.94 / 1.00 / 1.00 (0.98) | `k5_rf5x_nocap` × `makeable_split`: 0.13 / 0.53 / 0.94 / 1.00 (1.00) |
| 12 shocked | 0.49 / 0.96 / 1.00 / 1.00 (0.97) | 0.27 / 0.89 / 0.99 / 0.99 (0.84) | the same: 0.10 / 0.44 / 0.87 / 0.98 (0.89) |
| 42 calm | 0.59 / 0.97 / 1.00 / 1.00 (0.99) | 0.17 / 0.71 / 0.97 / 0.99 (0.93) | `k5_rf5x` × `random`: 0.11 / 0.47 / 0.84 / 0.98 (0.91) |
| 42 shocked | 0.56 / 0.98 / 1.00 / 1.00 (0.95) | 0.07 / 0.60 / 0.97 / 0.99 (0.91) | the same: 0.09 / 0.43 / 0.82 / 0.99 (0.93) |

Two play-only checks tried to remedy the start. A seeded first purchase (EXP-0184, `start_neither`) and routing fitted
to the suppliers' stock (EXP-0185, `fit_neither`) both failed to close it. The user was asked what the gate measures
(the start as part of the task, the state after a warm-up with the start reported apart, or worlds that begin with
stock) and chose the state after the warm-up.

## Decision

A gate set may record a **warm-up** W: `warmup_cycles` in the world registry (read by the screen and the pre-screen)
and in the side-effect parameter file (read by the report). Both must record the same W, or neither. A mixed set is
refused naming the files (`gate_cli.warmup_problem`), on every report, dry runs included. **Set v4: W = 30**, on the
evidence above: the strong stacks reach their later fill within cycles 16 to 30.

- **Read after W:** every unit measure reads the consumer orders **placed after cycle W** (cycles count from 1):
  - the unit clauses and their margins;
  - the hindsight baseline per world-episode;
  - `full_orders` and `worst_fill_ratio`;
  - the screen's saturation check;
  - the pre-screen's keep rule.
- **Read on the whole episode, as before:** death, the run-down guard (working capacity at the end, ADR-0077) and
  resilience.
- **Rows.** Every subject's row of a set with W carries the cells of the orders placed after W:
  - ordered and delivered units, delivered parts counting (ADR-0069);
  - orders placed, delivered in full and partly delivered, and the partly delivered orders' units;
  - per-consumer fill.

  It also carries the units ordered and delivered in cycles 1 to W, and in cycles W − 14 to W. The cells are counted by
  a read-only observer (`eval/warmup.py`) on the same domain data as the env's statistics: the orders first played in
  each cycle, counted just before `complete_cycle`, and the delivered units of each `CycleResult` attributed to their
  order's placement cycle. With W = 0 its totals equal the env's whole-episode statistics (tested on both delivery
  rules). It lives in the eval layer because frozen pre-registrations hash the env's statistics functions.
- **How the gate reads them.** One row view (`gate.after_warmup`) replaces the row's units, ordered and delivered units,
  order counts and per-consumer fill by the after-W cells, and keeps `r_start`, `r_end`, the working capacity cells,
  `dead` and the resilience trace as played. The report and the pre-screen's keep rule read that view. A row without
  the cells, or counted for another W, is refused naming it.
- **The screen's argmax is the report's** (settled 2026-12-19, design D9). The screen reads the view once at the entry of
  `screen_outcome`, `plan_v3` and `screen_outcome_v3` (`gate_cli.warmed`), so the member that sets a world-episode's
  baseline is the argmax of the units after W everywhere the screen uses one:
  - zero-baseline replacement and bar deaths;
  - the saturation check;
  - never-argmax pruning and the wave-2 winners;
  - the member whose values X / Y monitor: its fill read after W, its run-down on the whole episode.

  The rows are written as played. A screen that pruned by the whole-episode argmax could drop the member that sets the
  report's baseline.
- **The start is reported, never deciding** (`verdict.json` `start`). Per cell and subject:
  - the fill of the orders placed in cycles 1 to W, and its ratio to the best member's;
  - the fill of cycles W − 14 to W beside the fill after W;
  - `rising` when a subject filling at least 0.95 after W filled more than 0.02 less in cycles W − 14 to W.
- **Events.** Where a report records events, each recorded row's delivered units are checked against the event query
  `fill_by_placement_v2.sql`: the whole episode against `fulfilled_units`, the orders placed after W against
  `aw_units`. That query corrects `fill_by_placement.sql` by counting the parts of orders still open at the horizon,
  which the original missed (0.17% low in EXP-0184). The original stays as it is: the frozen pre-registrations of
  EXP-0184 and EXP-0185 hash it and their recomputes re-run it.

## Consequences

- **Limits named at the time of writing:**
  - The pre-screen's r9 / r10 keep rules pass no W today (inert: no selection under W has run). D10 step 4's selection
    code must pass it.
  - Reference rows played outside `gate_cli._run_job` (the labeller's, `gate_v4_labeller`) carry no after-W cells, so a
    report of a set with W that merges them raises naming the row. It fails loudly until their driver writes the cells.
  - The observer refuses a deep copy of an observed system that is stepped (DIAGNOSTICS 22): it counts the live episode
    only.

- Sets v1 to v3 and every recorded report are unchanged: no field, no cells, the same hashes and verdicts (EXP-0157 and
  EXP-0181 recompute MATCH).
- Under W the v4 draft registry's hard families have no room (the best member fills a median 0.999 of the orders placed
  after cycle 30 on the 89 candidates). Worlds with room after the start are looked for in the world space first
  (add-gate-v4 D10). What the gate's worlds contain is the user's to decide.
- The start remains visible in every report and can be put to the user again if a stack's start diverges.
