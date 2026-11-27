# EXP-0133: M6 fork audit from F40 (add-rl-fork-audit stage 1)

**Status:** IN PROGRESS — timing seed done (task 7.1); **the size rule says the audit must not run inside the
tranche** (`sizes.json` `run: false`, exit 3). Task 8.1 is not launched; the shortfall goes to the user.

## Timing seed (task 7.1, 2026-11-26)

**In plain language.** The fork audit will replay F40's episodes many times, each time changing one decision and
playing on to the end. That shows whether a different choice would have done better. Before buying that run, this
step measured what one fork costs on the real stack. The pre-registered size rule (prereg v23, sizing.md) then turns
those costs into an audit size. The rule must leave at least 250 "second-future" forks in each of the three reading
groups: gates, accept turn and routing. A second-future fork plays both branches of a fork on the same freshly drawn
future. That keeps the planned spend times 1.5 inside what is left of the 10 vCPU-h tranche. If it cannot, the audit
does not run.

**What was measured.** One timing job per world-episode, five in all:
- **main arm** (F40 + v15 heads): its median-cost and its slowest forkable world-episode, 12-0436 and m4-12-0040;
- **control arm** (EXP-0100's start, gates only): m4-12-0017 and 12-0302;
- **42 producers**: one world, 42-0000, at horizon 200.

Each job played:
- the base episode with its census (the list of every decision);
- an unscored replay of it;
- 20 deep copies;
- three forks per decision class;
- two null forks, which change nothing and must reproduce the base exactly;
- on the main arm, also coordinated moves, one second-future pair and one training-policy fork.

Each 12-producer cost was scaled to its arm's average episode length from EXP-0130's recorded times. Each arm's
estimate takes the larger of its two scaled variants.

**Measured costs** (seconds per item, scaled; the variant the estimate uses is marked *):

| Arm | World-episode | Fork (mean) | Base replay | Base + census | Coord move | Second-future pair | Deep copy |
|---|---|---:|---:|---:|---:|---:|---:|
| main | 12-0436 (median) | 3.15 | 7.9 | 13.8 | 1.21 | 11.3 | 7 ms |
| main | m4-12-0040 (slowest)* | 3.53 | 8.2 | 15.7 | 4.56 | 6.7 | 11 ms |
| control | m4-12-0017 (median) | 2.80 | 5.8 | 13.1 | — | — | 8 ms |
| control | 12-0302 (slowest)* | 3.46 | 7.1 | 13.7 | — | — | 12 ms |
| 42 producers | 42-0000 (H 200) | 24.3 | 47.2 | 81.6 | — | — | 23 ms |

- **Raw fork cost per class**, main, slowest world, before scaling: restore 2.71, expand 3.89, upgrade 5.84,
  accept bit 5.18, priority swap 2.66, routing 4.77, fund order 4.50, replenish 4.01 s. At 42 producers: restore
  19.2, expand 23.8, upgrade 19.7, routing 24.7 s. `timing.json` has every class on both variants.
- **Null forks:** all 10 exact (Δ units 0, Δ reward 0). No change was infeasible.
- **Against sizing.md's assumptions:** a 12-producer fork costs 3–3.5 s, not 2.0 s, and an unscored base costs
  6–8 s, not 4.0 s. The 42-producer fork matches the assumed 20–25 s. The deep copy, unmeasured before, is
  negligible at 7–23 ms.

**What the size rule did.** At the default sizes the audit would bill **11.05 vCPU-h**. After this run 0.91 vCPU-h
of the tranche is spent, so the audit may plan at most (10 − 0.91) / 1.5 = **6.06 vCPU-h**. The rule applied every
registered cut, in order:
1. dropped the training-policy subsample;
2. dropped the fund-order and replenish forks;
3. dropped the 42-producer sample;
4. cut the coordinated moves from 15 to 8 per episode;
5. cut the single forks by a common factor of 0.50.

That fits, at **5.98 vCPU-h** (hard stop would be 8.97), but the second-future counts per group end at:
- gates 288;
- **accept turn 192**;
- **routing 134**.

Accept turn and routing fall below the 250 floor, so **`run: false`: the audit must not run inside the tranche**.

**The shortfall.** The smallest audit the registered rule allows that meets the floor uses the same four cuts and a
common factor of 0.90. Routing is the binding group: it needs 27 of its 30 forks per episode. Its numbers:
- single forks per episode: gates 19 each, accept bits 27, priority swaps 12, routing 27;
- second-future forks: gates 547, accept turn 374, routing 259;
- estimate **8.26 vCPU-h**, hard stop 12.4 vCPU-h;
- tranche needed: 0.91 spent + 12.4 = **≈ 13.3 vCPU-h**, about **3.3 vCPU-h above the 10 vCPU-h tranche**.

For comparison, the four cuts with the single forks at full default size (factor 1.0) would estimate 8.91, and the
full default sizes 11.05 (stop 16.6).

**Tranche raised (user, 2026-11-27; after this timing, before any audit data): 13.5 vCPU-h.** Rerun of `--mode size`
on this `timing.json` with 0.91 billed (prereg v23 `dcaf3f65…`) → `artifacts/sizes.json`, **`run: true`**: same four
cuts and a common factor of 0.929 (gates 20 each, accept bits 27, priority swaps 12, routing 27 per episode,
coordinated 8); second-future forks gates 576 / accept turn 374 / routing 259 (all ≥ 250); estimate **8.37 vCPU-h**
(limit 8.39), hard stop **12.56 vCPU-h**. The tranche-10 output is kept as `artifacts/sizes_tranche10.json`.

**8.1 attempt 1 aborted in setup; tranche raised again (user, 2026-11-27; before any audit data): 15.5 vCPU-h.** The
first audit launch's env install printed nothing for 5 min and the watchdog killed it (1.56 vCPU-h billed, no job
started; 2.47 billed in all), after which a retry no longer fit (routing 202 < 250). Rerun of `--mode size` with
2.47 billed (prereg v23 `9f917115…`) → `artifacts/sizes.json`, **`run: true`**: the same four cuts, then the common
factor just below 1 (printed `1.0000`; the floored quotas are gates 21 each, accept bits 29, priority swaps 13,
routing 29 per episode, coordinated 8); second-future forks gates 605 / accept turn 403 / routing 278; estimate
**8.68 vCPU-h** (limit 8.69), hard stop **13.03 vCPU-h**. The tranche-13.5 output is kept as
`artifacts/sizes_tranche13_5.json`.

## Run

- Code `51b5f1be`, `python -m tokenomics.train.m6_fork_audit --mode timing --workers 4`.
- Fresh secure 4-vCPU CPU pod t8509bdwgn4cbu (EUR-IS-1):
  - created 23:12:23; SSH +26 s; upload 2 s; install 24 s;
  - job 23:13:16–23:23:03 (9 min 47 s);
  - results pulled, then the pod was stopped and terminated at 23:23:08;
  - lifetime ≈ 10.8 min, **≈ 0.72 vCPU-h**.
- Hard stop: 15 min from job start, 1.0 vCPU-h on 4 vCPU. It was set from an upper estimate of about 10 min,
  because the 42-producer task (horizon 200) dominates and `timing.json` is written only at the end. The estimate
  used EXP-0131's 24.2 s per 42-producer episode and its 2.6× slowdown on other 42-producer worlds. The job took
  9 min 47 s.
- `--mode size --billed-vcpu-h 0.91` was run locally afterwards (arithmetic only) → `artifacts/sizes.json`.
- Inputs: EXP-0126 `models.pt` (`c62a3ce8…`) and EXP-0110 `start_models.pt` (`697d94c0…`), both matching v23;
  EXP-0058 `bar`, EXP-0052 reclassified `atlas_v2.json` and EXP-0110 `calibration.json`, byte copies of the tracked
  files. All were staged under `tokenomics/_pod_ckpts/` and `tokenomics/_pod_inputs/` and deleted after the pull.
- Artifacts: `artifacts/timing.json`, `artifacts/sizes.json`, `artifacts/launch.log`.
