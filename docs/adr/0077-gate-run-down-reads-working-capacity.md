# ADR-0077: The gate's run-down guard reads working capacity at the end (`run_down_measure = working_capacity`)

**Status:** accepted. The user decided the measure on 2026-12-07, asked with the tool ("Рабочая мощность";
rebuild-learned-stack ruling 35). The gate code is add-gate-v4 D5, task 1.2. This ADR amends ADR-0072 for the run-down
clause's statistic only, in parameter files that name the measure.

## Context

ADR-0072 judges run-down against the member that sets the hindsight baseline on the same world-episode. Its statistic is
the end-over-start ratio of r = current capacity / max capacity (`r_end / r_start`, replicate mean).

On the hard worlds, max capacity grows about sevenfold over an episode through upgrades (EXP-0159 attempt 3). A stack
that upgrades more raises its own denominator. Its r therefore falls even while it ends with more working capacity than
the reference:
- calm-040: +16% units, r 0.72 against 0.80, working capacity +22%. r reads this stack as run down.
- calm-044: working capacity −10%, r 0.74 against 0.70. r passes this stack, which invests less.

Under-investing takes units now from capacity later, just as under-restoring does. A ratio against the max at reset
reads 1.00 for every stack, so it decides nothing.

## Decision

A side-effect parameter file may name the run-down statistic: `run_down_measure`, whose one value is
`working_capacity`. The field is allowed only with the paired guards' margins (ADR-0072). The v4 screen writes it in
every v4 file.

- **Statistic.** A subject's statistic on a world-episode is its **working capacity at the end**: the sum over
  producers of current capacity after the last played cycle, averaged over replicates.
- **Clause.** `run_down_ratio` divides the candidate's statistic by the reference member's, caps the result at 1, and
  applies ADR-0072's world mean, cell rule and margin 0.95 unchanged. An episode is unmeasurable when a replicate lacks
  the value, and it fails as in ADR-0072.
- **Projection, reported only.** Every row beside it carries the working capacity projected 20 cycles past the end
  under restoration alone (rebuild ruling 48): per producer and type, min(max, max(0, K + 20 × (`restores` −
  ⌈d × max⌉))), summed. The report gives it per world (candidate, reference, capped ratio) and per cell (mean over
  worlds). It never decides.
- **Rows.** The two values are row columns (`working_end`, `working_projected`). The gate's job runner reads them from
  the system after the episode, and only on rows of a set that records the later world rule values (v4); they are not
  `episode_stats` keys. A report under the measure refuses rows without them.
- **Old files.** A file without the field decides as ADR-0072 does, byte for byte: v1 to v3 reports, recomputes and
  re-derivations (EXP-0157 recomputes MATCH). r_end / r_start and the X line stay monitored.

## Consequences

- A stack that upgrades is judged on the capacity it leaves working, not on its share of a ceiling it raised itself.
- A stack that ends on capacity it cannot sustain (upgrades past what restoration covers) can pass at the end and still
  show a low projection. The projection is in every report for that reason, and a reading may name it. It is not a
  clause: the episode's horizon is where the gate measures.
- The statistic is absolute, so it compares stacks on the same world-episode only. That is what the paired rule already
  does.
