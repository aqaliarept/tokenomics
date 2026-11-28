# Design: add-m6-independent-read

## Context

See proposal.md for the motivation. What shapes the approach:

- **The candidate** is F40 + v15 turn heads
  (`/srv/research/tokenomics/experiments/EXP-0126-m6-turn-imitation-v15/artifacts/models.pt`) with EXP-0100's
  orderer, played only through `m6_onpolicy.deployed_policies`.
- **The bar** is k5_rf5 + MWWk, the strongest hand-written stack, as in EXP-0102, EXP-0103 and EXP-0131.
- **Worlds used so far.** Training: 23 atlas v2 train worlds plus 41 fresh draws under the atlas name
  `m4-es-train-v1`, 2 episodes each, 16 of them the monitor set. Validation and held-out: the atlas v2 splits.
  `train/order_es_worlds.py` already draws fresh worlds by Latin hypercube over the atlas lever distribution,
  skips reserved seeds (`reserved_seeds`) and filters by load (measured ρ > 0.28), bar death and saturation
  (bar fill ≥ 0.95).
- **Costs** (EXP-0133 to EXP-0136): a deployed 12-producer episode of the learned stack takes about 8 s; a
  42-producer one at horizon 200 about 47 s on the timed world, 24 to 63 s elsewhere; the bar about 1 s and
  15 s.
- **The ledger** `/srv/research/tokenomics/experiments/m6_heldout_ledger.json` records one-shot reads;
  `m6_final_read.ledger_problems` checks it.

## Goals / Non-Goals

**Goals:**
- One reading per size, on worlds nothing has touched, of whether the learned stack is not worse, or better,
  than the bar.
- A map of where it is weak, to give any later training a measured target.

**Non-Goals:**
- Training, tuning, or picking a checkpoint.
- A gate run. The gate's registry, roster and parameters are not read or changed.
- Worlds outside the population the stack was built for (120 producers, new families).
- The gradient by reward term and the local reward share (a separate proposal).

## Decisions

### D1. Arms
- **`f40_v15`** (deciding): F40 + v15 heads.
- **`k5_rf5`**: the bar, k5_rf5 + MWWk.
- **`f40_def`** (reported): F40 with the default turns, so the turn heads' effect is visible.
- **`imit`** (reported): EXP-0100's imitated stack
  (`/srv/research/tokenomics/experiments/EXP-0110-m6-stage0/artifacts/start_models.pt`), so RL's share
  (`f40_def` − `imit`) is visible on fresh worlds.

### D2. Fresh worlds
- Latin-hypercube draws of the world-space generator under a new atlas name, `m6-indep-v1`, in index order: a
  pool of 192 at 12 producers and 96 at 42.
- Reserved seeds: everything `order_es_worlds.reserved_seeds` lists, plus every `m4-es-train-v1` world seed and
  every episode seed of the stages played since (M4 training, the M5 and M6 reads, the fork audit, the
  credit-horizon runs). A draw that hits one is skipped and recorded.
- Episodes: 2 **screening** episodes per world under the stage `m6-indep-screen`, played by the bar only, and 2
  **reading** episodes under the stage `m6-indep-read`, played by every arm. The two stages share no seed.
- After the read every seed of both stages joins `reserved_seeds`, so no later training or selection run can
  draw them.

### D3. Eligibility, decided by the bar alone
Applied in index order until 48 worlds at 12 producers and 24 at 42 are kept:
1. measured ρ > 0.28 (offline);
2. the bar does not die on either screening episode (replicates 0 and 1);
3. the bar's fill on the screening episodes is below 0.95.

- **Selection rows are never reading rows** (director decision 2026-11-27, before the pre-registration; raised
  by the superviser). The filters are evaluated on the screening episodes only. The bar plays the reading
  episodes again as an arm, and a world stays in the read whatever the bar does there.
  - **Why:** had the bar's screening rows also been its reading rows, the bar would have had no deaths and no
    saturated world by selection. The death guard of D5 would then have meant "the candidate must never die",
    and the units comparison would have been taken on rows chosen for the bar's own outcome. On separate rows
    every guard stays a comparison of two stacks under the same conditions.
  - **Alternatives rejected:** keeping one set of rows and stating the asymmetry; a death tolerance (a new
    threshold); dropping the bar-death filter (a different population).
- The selection file is written and hashed before any reading episode is built.
- Fewer than 36 eligible worlds at 12 or 16 at 42 in the pool: the read does not run, and the implementer
  reports.
- **Why the training population's filters:** the question is whether the stack holds on new worlds of the kind
  it was built for. Under-loaded and saturated worlds give parity by construction and would dilute the reading.
- **Cost of this choice:** a world where the bar dies and the learned stack might survive is not credited. The
  dropped worlds are listed with their reasons.

### D4. Play
- Horizon 100 at 12 producers and 200 at 42 (M6's convention).
- Replicates 0 and 1 of the orderer's draw key, the same key in every arm.
- The bar is an arm of the reading episodes like the others (D3).
- Demand and shock digests must be equal across the arms of a world-episode.

### D5. The reading, per size
- g = the mean over worlds of (candidate − bar) consumer units, each world's value being the mean over its
  episodes and replicates.
- **Floor** = 3 × the standard error of g over worlds. EXP-0131 took its floors from the atlas's per-world noise
  floors; fresh worlds have none, so the floor comes from this sample.
- **Guards** (as `producer_read._guard_ok`): deaths not above the bar's, run-down share not above the bar's,
  starvation share not above the bar's.

| Reading | Rule |
|---|---|
| `better` | g > floor and every guard holds |
| `parity` | g ≥ −floor and every guard holds |
| `short` | anything else; the result names the failed clause |

- **Overall:** `confirmed` if both sizes read `parity` or `better`; `confirmed_12_only` or `confirmed_42_only`
  if one does; `not_confirmed` otherwise.
- `f40_def` and `imit` are read by the same rule and reported.

### D6. Reported, never deciding
- **Axis maps.** Cells by makers per product, by ρ tercile, by regime (calm, shocked) and by demand pattern. Per
  cell: worlds, mean gap with its SE, the share of worlds with a negative gap, the worst world. A cell of at
  least 4 worlds whose mean gap is below −3 SE is flagged a **deficit cell**.
- **Reward terms** per arm: consumer units, the run-down term, the starvation term, deaths; run-down and
  starvation shares; holding.
- The turn heads' effect (`f40_v15` − `f40_def`) and RL's effect (`f40_def` − `imit`).
- The per-world table, and how concentrated the gain is (the share of the total gap carried by the top quarter
  of worlds).

### D7. One shot
- A pending ledger entry `held-out/m6-indep-v1` (candidate, checkpoint hashes, pre-registration hash) is
  committed before the launch and closed with the reading after it.
- A resume of an interrupted run is allowed only blind: the same commit, pre-registration and job keys, as
  EXP-0131's resume.

### D8. Validity guards
- A real run refuses without the pre-registration pin, the checkpoint SHA-256s, a 40-hex source commit and the
  pending ledger entry.
- A job that raises, an action outside its space, or a digest difference makes the run `invalid` (exit 2).
- Segments are saved and pulled as they finish; `--mode recompute` rebuilds the readings from the pulled rows.

### D9. Where things live
- Driver `tokenomics/tokenomics/train/m6_indep_read.py`, tests `tokenomics/tests/test_m6_indep_read.py`,
  pre-registration `tokenomics/tokenomics/train/registry/m6_prereg_v27.json`.
- Sizes and the tranche in sizing.md; decisions and the ledger of spend in `notes/`.

### D10. What each outcome leads to (not tasked)
- **`confirmed`:** M6's result holds independently at both sizes. Whether to make it the gate candidate, and the
  roster with k5_rf5 + MWWk that such a gate needs, are the user's decisions.
- **`confirmed_12_only`:** the failed clause at 42 is the target. Missing units or a worse run-down share points
  to a short-horizon gates pilot at 42, after a power check there and after the gradient by reward term.
- **A deficit cell at a size that passed:** a diagnosed weak region; a target for a later proposal.
- **`confirmed_42_only`:** not expected, since 12 producers is where the stack was trained and read `better`.
  The failed clause at 12 is diagnosed first (which worlds; imitation or RL) before anything is concluded from
  42.
- **`not_confirmed`:** EXP-0131's reading did not survive fresh worlds. The cause is diagnosed (which worlds,
  which arm: imitation or RL) before anything else.

## Risks / Trade-offs

- [24 worlds at 42 give a wide floor] → the floor is reported with the reading; EXP-0131's 42-producer gap was
  +13.9%, far above what 24 worlds resolve. A `parity` at 42 is worded "not worse beyond the floor".
- [The filters keep the read inside the training population] → that is the question asked; the dropped worlds
  are listed, and wider populations are a later, separate read.
- [A 42-producer episode may cost up to 63 s] → the timing seed measures it; sizing.md has the cut order.
- [The floor rule differs from EXP-0131's] → stated in the result; EXP-0131's numbers are not re-read.
- [The bar screen and the arms share one pod run] → the driver builds candidate jobs only from the hashed
  selection file, and a test checks that order.

## Open Questions

- How many of the pool's draws pass the load filter at 42 producers. The timing task counts them offline; it
  changes the pool size, not the design.
