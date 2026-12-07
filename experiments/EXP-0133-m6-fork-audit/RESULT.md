# EXP-0133: M6 fork audit from F40 (add-rl-fork-audit stage 1)

**Status:** COMPLETE — readings **gates `unstable`, accept turn `unstable`, routing `exhausted`**,
`coordinated_only` false (prereg v23 `87553a68…`, code 8ff2010, 2026-11-27). `--mode recompute` → MATCH; 87 of 87
null forks exact; no missing rows; every group above the 250 second-future floor.

## The fork audit (task 8.1)

**The question, in plain language.** EXP-0130 found that, from F40's start, the policy gradient of the investment
gates is too weak to detect with an affordable number of seeds ("flat"). Two very different worlds give that reading:
- **Insensitive:** the decisions hardly matter, so there is nothing left to gain.
- **Unpredictable:** the decisions matter a lot, but whether a different choice helps depends on things the agent
  cannot see yet (the future demand and shocks), so the gains average out.

The audit tells these apart directly. It takes F40's real episodes (24 world-episodes at 12 producers), changes one
decision at a time to its alternative ("a fork"), plays both versions to the end with the same F40 policy, and
records the difference in consumer units (Δ).

On about 40% of the forks it does this twice: once on the episode's real future, and once on a freshly drawn future
shared by both branches (the "second future"). A fork whose gain is real should gain in both futures.

Three summary numbers decide each group (design D8, frozen before the data):
- **H1, the single-change headroom.** Take the forks that gained in the first future and average their Δ in the
  second future. That is what a selector would gain if it could spot good changes from the state alone, without
  seeing the future. H1 multiplies it by how many such decisions an episode holds, assuming the gains add up.
- **Sign agreement.** Among forks that changed the outcome in both futures, the share where the change went the
  same way. A share of 0.5 is a coin flip.
- **Probes.** Can a simple model (ridge or nearest neighbours), trained on other worlds, predict from the agent's
  own features ("local") or from all agents' features ("global") which changes help?

**What it measured.** 6,489 forks:
- **main (F40 + v15):** 5,562 forks, including 1,343 second-future pairs and 300 coordinated moves (several
  decisions changed together);
- **control start (EXP-0100's):** 804 forks;
- **42 producers:** 123 forks, reported only.

| Group | Reading | H1 (units / episode) | Sign agreement (n) | Local probe | Global probe | Second-future forks |
|---|---|---:|---:|---|---|---:|
| gates (restore, upgrade, expand) | **`unstable`** | 947 | 0.489 (338) | fails | fails | 633 |
| accept turn (accept bits, priority swaps) | **`unstable`** | 17,710 | 0.570 (185) | fails | fails | 422 |
| routing | **`exhausted`** | −2,354 | 0.492 (152) | fails | fails | 288 |

Coordinated moves: H1 12,438, sign agreement 0.558 (104). `coordinated_only` needs every single group `exhausted`,
so it is false.

**Why each group reads what it does.**

- **Gates, `unstable`.**
  - H1 (947) is above the registered bar of 83.7 units (EXP-0131's floor).
  - Sign agreement is 0.49, a coin flip, against the 0.7 the rule needs, and no probe passes.
  - Per class: restore H1 2,969 (`unstable`), upgrade −2,060 and expand 38 (both `exhausted` alone).
  - On calm worlds gates' H1 is +18,944 with sign agreement 0.45; on shocked worlds it is −9,509.
- **Accept turn, `unstable`.** H1 is large, but sign agreement is 0.57 and no probe passes (best: local ridge,
  +6.6 ± 3.7 units per fork, under 2 SE).
- **Routing, `exhausted`.** H1 is negative (−2,354). A selector that picks routing changes that helped once would,
  on average, lose units in a fresh future. Sign agreement is 0.49 and no probe passes.

**What "flat" turned out to mean.** The decisions are not insensitive.
- **Size:** a single gate change moves the episode by about 72 units RMS. That is as much as from the control start
  (RMS ratio 1.11; D9 reads ≥ 0.7 as "EXP-0130's flat reading was not low sensitivity").
- **Zero forks:** only 39–50% of gate, accept-bit and routing forks change nothing.
- **Direction:** which way the change goes depends on the future:
  - in a second future, a fork's Δ correlates with its first-future Δ at only 0.08–0.09 (all three groups);
  - forks that gained about +62 to +70 units in one future gain −2 to +10 in another;
  - per-world means flip sign between worlds (world sign consistency 0.50–0.63).
- **Additivity:** H1's assumption that gains add up fails. A coordinated move of several changes gains 1.6 units on
  average, while its single changes sum to 38.1 (non-additivity −36.5).

So "flat" means **large, future-dependent and non-additive effects whose average is near zero**. A gradient sees
the average; neither the agent's own features nor the global state predict the rest.

The 0.08–0.09 correlation and the conditional means come from my own descriptive count over `fork_rows.jsonl`:
main arm, second-future singles, no death flags. They are not registered statistics.

**What changes.** No registered reading licenses a stage-2 branch:
- no group is `hidden_headroom` or `global_only`;
- `coordinated_only` is false;
- not every group is `exhausted`.

RL from F40 at 12 producers stays closed, now with a measured reason (below, "Proposal").

### Reported statistics (D9, never deciding)

- **RMS Δ of the gates:** main 72.0, main on the control's seeds 66.5, control 59.9. Ratio main / control 1.11.
- **Zero forks and concentration** (main):

  | Class | Forks | Zero share | Top 5% of forks' share of Σ\|Δ\| | Mean Δ units | World sign consistency |
  |---|---:|---:|---:|---:|---:|
  | restore | 528 | 0.44 | 0.42 | +5.6 | 0.50 |
  | upgrade | 528 | 0.47 | 0.41 | +2.8 | 0.50 |
  | expand | 528 | 0.50 | 0.46 | +3.4 | 0.50 |
  | accept bit | 720 | 0.39 | 0.39 | +5.1 | 0.54 |
  | priority swap | 336 | 0.94 | 1.00 | +0.2 | 0.62 |
  | routing | 720 | 0.47 | 0.44 | +4.8 | 0.63 |
  | fund order | 120 | 0.81 | 0.66 | +0.6 | 0.53 |
  | replenish | 120 | 0.47 | 0.50 | +13.1 | 0.57 |

  Priority swaps almost never matter (94% zero). The other classes change the outcome about half the time.
- **Control start:** restore −14.0, upgrade −3.3, expand −5.0 mean Δ units (264 forks each).
- **42 producers** (reported only, small): restore +10.2 (21 forks), upgrade +7.6 (21), expand +7.4 (18), routing
  −2.8 (60).
- **Side effects:** no fork killed the system (0 death flags). The mean Δ of run-down (`r_end`), holding and
  starvation is near zero in every class.
- **Forks against E3 at equal compute** (derivation from the driver, with EXP-0132's moments):
  - One E3 scored sibling episode costs c_scored = 10.2 s and gives m = 1,200 advantage labels. Their second moment
    is E[A²] = 12.30 (EXP-0132, `advantage_moments.json`, F40's start).
  - The same compute buys k = c_scored / c_fork = 10.2 / 4.12 = 2.48 full-horizon forks, deep copy included. Each
    gives one Δ label of variance Var(Δ).
  - Equal information per second needs k / Var(Δ) = m / E[A²]. So forks win only if
    Var(Δ) < E[A²] · k / m = 12.30 × 2.48 / 1,200 = **0.025**.
  - Var(Δ) under the tempered training policy (2 paired draws on 108 forks, within-fork variance) is **7.51**, about
    300× the line. Full-horizon forks are far less informative per second than E3 on these worlds.
  - The user's E[A²] / 15 line was for 20-cycle forks; this is the full-horizon line D9 asked for.
- **Second future:** 1,350 singles fell in episodes excluded from it: 9 main episodes (4 scripted-demand,
  2 moving-hit, 3 regime-switch, which the fork rule refuses) and 2 scripted-demand control episodes. Two
  hit-pattern 42-producer episodes were excluded as well. On 15 forks the resampled future happened to equal the
  real one. 0 forks were refused, 0 infeasible.

### Proposal for the user (one stage-2 branch; licenses nothing)

None of D12's trigger readings occurred. The closest D12 outcome is its "all exhausted" path. My one proposal:
**treat RL from F40 at 12 producers as closed on this measured reason.** Single changes have large effects whose
direction depends on the unseen future; they do not add up; no local or global probe predicts them. Then the user
chooses between D12's two follow-ups: an independent 42-producer read, or training over a wider world space.
- **Cost of the closure itself:** 0 vCPU-h.
- **Why not 2A** ("search, then distil" with expected-Δ labels): a single future's Δ has a between-future reliability of only
  about 0.09 (the correlation above). A label reliable to 0.8 would need about 40 futures per state, about
  40 × 2 branches × 4.1 s ≈ 0.09 vCPU-h per labelled decision. Thousands of labels would cost hundreds of vCPU-h,
  and EXP-0040's re-read (3.1) found averaged labels short of the bar even at 32 futures.

### Run (task 8.1)

- **Attempts 1 and 2 aborted in setup** (no data). Both landed on host 185.226.156.244, where the env install
  crawled (about 2 MB/s effective). They billed 1.56 + 2.88 vCPU-h. The infra-2 probes showed the slowness is that
  host's, not the 16-vCPU shape's.
- **Attempt 3:** `--mode size --billed-vcpu-h 5.72` (tranche 25, prereg v23 `87553a68…`) → `sizes.json` `run: true`
  at default sizes, no cuts:
  - second-future forks 634 / 422 / 288;
  - estimate 11.05 vCPU-h, hard stop 16.58.
  - The tranche-15.5 output is kept as `artifacts/sizes_tranche15_5.json`.
- **Pod:** fresh secure 16-vCPU cpu5c pod t7qt4hpv0v33np on host 185.226.156.232 (EUR-IS-1), code 8ff2010.
  - Created 07:33:17, SSH +48 s, upload 1 s, install 28 s.
  - Job 07:34:35–08:26:56 (52.4 min, against a stop of 62.2 min). Segments were pulled every 6 min.
  - Pulled, stopped and terminated 08:27:01; lifetime ≈ 53.8 min, **≈ 14.35 vCPU-h**.
  - No guard fired; no create was refused.
- The run cost about 1.3× the timing-based estimate. Segments ran about 1.6× slower per fork than the 4-worker timing
  seed, probably because 16 workers shared 16 vCPU.
- **Validity:** `--mode recompute` (local, 86 s) → **MATCH**; 87 null forks, all exact; status `reading`.
- **Artifacts** (`artifacts/audit/`): `reading.json`, `fork_rows.jsonl`, `census/`, `segments/`, `plan.json`,
  `census_summary.json`, `spec.json`, `RESULT.md` (the driver's skeleton). Launch logs:
  `artifacts/launch_audit_attempt{1,2,3}.log`.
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

## Run (task 7.1)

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


## Marked by rebuild rulings 44 / 45 (2026-12-07): unknown at 42 producers

**The 64 accept slots' effect here cannot be read from the rows; the reading stands as run.** The 42-producer forks (`p42`, F40 + v15 on `op.turn_env`, reported only) ran under the accept turn's 64 slots, but the fork rows carry neither `beyond_k` nor the routing tracer's declines, so whether any was affected cannot be read from them. The record stands as run.
