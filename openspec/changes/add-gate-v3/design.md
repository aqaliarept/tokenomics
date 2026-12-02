# Design: gate v3

## Context

See proposal.md (Why). The facts this design rests on:

- **Frozen v2 set** (EXP-0047, packaged in `eval/registry/`): 24 sparse-wide development worlds
  (per size 8 calm × 3 episodes + 4 shocked × 10 episodes = 64 world-episodes; 128 in all) and the
  sealed split (per size 16 calm + 8 shocked), fanout 2, light load. Roster v2 = 6 members, all
  `entity_planner`. X 0.7516 / Y 0.7302 from one global nearest-rank q = 0.05 rule. All three files
  share `screened_on` = the v2 draft hash, and `gate_cli.version_set_problem` refuses mixed sets.
  The v2 screen cost ≈ 4.0 billed vCPU-h for 12,800 episodes (48 members, R = 5).
- **Baselines.** `eval/baselines.py` has 8 producing and 6 ordering baselines. Roster drafts are
  `roster._cross(<ordering list>)` over every producing baseline. A member is stochastic only when
  either policy is `random` (`RANDOM_POLICY in (p, o)`). Stochastic routers draw from the env
  action-space RNG, which the gate seeds with `seeding.replicate_seed(world, episode, r)`.
- **Diagnostic routers** (`eval/routing_diagnostics.py` `DIAGNOSTIC_ROUTERS`) are white-box
  `Policy`s outside `ORDERING_BASELINES` by rule (development-audit "Diagnostic routers stay
  outside the roster"; M3 D3: a fixed rule reaches the gate only under a new name, through a roster
  v3 draft, after the user's decision, which was given on 2026-10-30).
- **Evidence on the candidate routers** (all with `entity_planner`):
  - `round_robin`: beats `random` on all 104 random-dominated v2 episodes (EXP-0048); the atlas bar
    arm on most confirmed hard worlds (EXP-0052).
  - `even_split_rotating`: recovers random's edge in 2 of 3 cells (EXP-0048).
  - `makeable_weighted_whole` (MWW): beats `round_robin` on 62% of 639 screen worlds, median
    +1.8% (EXP-0051 addendum); the reach argmax on 226 of 281 screen-hard worlds.
  - `random_whole`: the atlas bar arm on 7 of 24 confirmed hard worlds; beats `round_robin` on 40%
    of screen worlds.
  - `makeable_split`: the reach argmax on 7 of 24 confirmed hard worlds, although it beats
    `round_robin` on only 16% of screen worlds.
- **Atlas v2** (`experiments/EXP-0052-headroom-atlas-confirm/reclassified/atlas_v2.json`, content
  hash `220886a7…`): 96 selected worlds split train 60 / validation 16 / held-out 16 /
  held-out-region 4. Every hard world of the two target regions is in one of these splits: at 42
  f14, hard worlds are train 6, validation 1, held-out 3, held-out-region 1; at 12 dense / f4,
  train 4, validation 5, held-out 2.
- **M4 claims every split** (add-m4-orderer-redesign D6, D9): train = step 1 and ES training (plus
  41 fresh 12-producer draws on the stream `m4-es-train-v1`), validation = selection and the
  success reading, held-out + held-out-region = the one confirmation read, tracked by
  `experiments/m4_heldout_ledger.json` (not yet written). No atlas split is free.
- **World space** (`eval/world_space.py`, ADR-0057): `sample_levers(atlas, size, n)` is a Latin
  hypercube over 9 continuous levers and 3 categorical axes; world seed = sha256(atlas, size,
  index). `build_world` with shocks on at the neutral shock levers (1, 0.45, 3) gives exactly the
  `shocks-i` kinds (`families.shock_profile_from_levers`), and pattern `drift` uses `shocks-i`'s
  j = 0.34. The `world_space` generator is already a vetted reproducer (`task_archive.REPRODUCERS`).
- **Cost references** (local s per horizon-100 episode, pod ≈ 0.646 × local; sizing.md §EXP-0051):
  42 f14 at load `round_robin` 22.6–29.0 s, `proportional` 27.8–53.0 s, trained 43–61 s; 12 dense
  / f4 at load 1.5–3.1 s for whole routers. EXP-0057: 639 atlas jobs at 12 and 42 in ≈ 1.4 billed
  vCPU-h.
- **The bar under v3 on sparse_wide** (review round 1, `/tmp/rev_gate_v3/sw_headroom.py`,
  `sw_maxratio.py`, reproduced): EXP-0047's rows plus EXP-0048's `entity_planner` rows for
  `round_robin`, `even_split_rotating` and `random_whole` (EXP-0048 reproduces EXP-0047's shared
  members, 0 of 256 mismatches).
  - Median argmax fill 0.9037 → 0.9414 at 12, 0.8749 → 0.8921 at 42; the ceiling is 0.95.
  - Perfect-fill ratio (a candidate that fills every order: mean over worlds of 1 / argmax fill):

    | Size | Calm v3 (margin 1.05) | Shocked v3 (margin 1.10) | Calm v2 | Shocked v2 |
    |---|---|---|---|---|
    | 12 | 1.052 | 1.099 | 1.084 | 1.189 |
    | 42 | 1.097 | 1.137 | | |

  - So on sparse_wide-12 even a perfect candidate misses the shocked margin under v3. MWW and
    `makeable_split` have no rows on v2 worlds yet; on light sparse_f2 atlas worlds MWW ≈
    `round_robin` (median ratio 0.998, wins 44%), so they can only raise the fill further.
- **Region evidence** (review round 1, `region_classes.py`, `rho_tails.py`; EXP-0051 screen and
  EXP-0052 confirm rows):
  - At 42 f14, 16 screen worlds lie in ρ ∈ (0.28, 3.1]. Of these, the gate's regime slice
    (cyclic and shock-free, or drift with shocks) holds 1 world, classed open, and none with drift
    and shocks. None of the 11 confirmed-hard f14 worlds matches the calm or the shocked
    definition. There is no direct atlas evidence that the regime-restricted region has headroom.
  - ρ ≤ 0.28: all 8 such 42 f14 screen worlds are hard, as are 79 of 106 at 12 dense / f4. The
    0.28 cut excludes 6 of the 22 confirmed-hard region worlds (42-0008, 0054, 0073; 12-0091,
    0348, 0356).
  - ρ > 3.1: 19 region-slice screen worlds (12 open, 3 hard, 4 saturated), bar fill 0.05–0.15.
  - In-band bar fill: median 0.43 (42) / 0.49 (12), maximum 0.65 / 0.83. The 0.95 headroom
    check cannot fail there, so it cannot show that routing matters.
- **Replicate checks** (`rep_vs_mean.py`): `entity_planner/random` on EXP-0047 at v2 X / Y fails
  80 of 128 episodes when run-down and starvation are checked per replicate, against 44 of 128 on
  replicate means. The calibration rule (`gate.CALIBRATION_RULE`) uses replicate means.
- **Calm replays.** On a calm world every deterministic member replays its episodes identically
  (16 of 16 v2 calm worlds), so a calm world's 3 episodes add one distinct value per
  deterministic member.
- **Drivers that read the packaged defaults** (review round 1):
  - `train/order_es_worlds.py` loads `load_side_effect_params()` at import and refuses any
    roster but the packaged v2, while its `--roster` defaults to `DEFAULT_ROSTER`;
  - `train/order_es.py` uses its scalar X / Y as the disqualification guard;
  - `eval/split_need.py` calls `load_roster(DEFAULT_ROSTER)`;
  - `teacher_audit`, `decoder_check`, `atlas` and `routing_audit` default `--roster` to
    `DEFAULT_ROSTER`.
  So moving the packaged default to v3 would break or silently change M3 / M4 runs.
- **Harness limits for a 12-only read** (`gate_cli.py` 723–735, `gate.py` 731–739,
  `registry.coverage_problems`): a real report refuses `--sizes`, a missing size is a margin
  failure, and admission needs development gate worlds of every family at every gate size.
- **Registry invariants** (`registry.py` 239–268, 307–320): development seeds must lie in
  1000–1999 and sealed seeds in 5000–5999; `_check_generator` accepts only the two family
  generators; screening records whole splits.
- **M4's choice-v1 path** (add-m4-orderer-redesign `notes/carry-forward.md`, binding for "any gate
  report of the step-2 candidate"): every choice-v1 driver merges `spaces.decode_pins(decode)`
  into its pins and tests that a choice-v1 run never resumes onto a logits-v1 out-dir.
  `per_order_scorer.per_order_env` is `joint_stack_env(choice-v1)` plus
  `attach_agent_history`, and the policy raises without the history. `per_order_pins` adds the
  composite's identity, history mode included. The policy raises `NonFiniteChoice` on a
  non-finite score or temperature.
- **Teacher cost** (sizing.md §EXP-0053 / §EXP-0054, 12 producers): posterior `d2` 8–33 s of
  search per cycle at 38–62 orderer turns, 21–47 streams per cycle and 2–4 candidates per stream;
  12-0408 (108 turns, 4 candidates) 75.8 s per cycle. Cost grows with turns per cycle (each floor
  rollout plays them all), streams per cycle, candidates per stream and the share of 16-scenario
  decisions. At 42 f14 every product has 14 makers, so 14 candidates per stream.
- **Teacher findings** (EXP-0053): `d2` is safe but weak at 12 (never below the bar, 2 of 4 open
  worlds above the floor, 1.6–6.3% of streams overridden). `ub` lands 1–99 units *below* `d2` on all
  5 worlds where it ran: with a two-cycle window on the true future most candidates tie at exactly
  0 and keep the floor (DIAGNOSTICS 23). So `ub` is no upper bound for this search, and no
  clairvoyant arm can serve as the 42-producer "ceiling".
- **M4 candidate format** (add-m4-orderer-redesign D4 / D5, ADR-0059): env option
  `ordering_decode = "choice-v1"`; composite checkpoint `per-order-composite-v1` with
  `decoder_version = "per-order-choice-v1"`, `architecture_version =
  "orderer-per-order-residual-v1"`, the EXP-0012 base SHA-256, the normaliser hash and θ; whole
  orders drawn by inverse CDF from a key (world, episode, replicate, agent, cycle, slot) set with
  `routing_diagnostics.set_draw_key`. The gate already averages candidate replicates for a random
  baseline subject and checks deaths, run-down and starvation per replicate (`gate.py`
  `Failure.replicate`).

## Goals / Non-Goals

**Goals:**
- A v3 set (registry, roster, parameters) that holds the strongest known hand-written routers and
  worlds where routing matters, frozen by one baseline-only screen with its own `screened_on`.
- Gate worlds that no M4 step trains, selects or confirms on.
- A 42-producer lookahead reference whose cost is measured before it is spent.
- A gate harness that can judge the M4 per-order orderer as the user specified, so the exit read
  needs no further harness work after M4's `confirmed`.

**Non-Goals:**
- Changing the acceptance margins (1.05 / 1.10), the hindsight-baseline arithmetic or the
  verdict's clauses.
- Trained policies or the `d2` teacher as roster members (D1).
- Editing v1 / v2 files or making v3 the default without the user (gate-harness "Raising the bar
  is a user decision").
- A sealed screen at 42 producers (M5) and a gate read of any candidate before M4's `confirmed`.
- Using the teacher read as a label source, a training target or an M4 role decision.
- Worlds above 42 producers.

## Decisions

### D1. Roster v3 draft: promote five routers, keep the cross, let pruning decide

- **Promotion.** `round_robin`, `even_split_rotating`, `random_whole`, `makeable_weighted_whole`
  and `makeable_split` enter `ORDERING_BASELINES` under their existing names, bound to the same
  functions as in `DIAGNOSTIC_ROUTERS` (they stay there too, for the audits). Their names never
  belonged to a baseline, so M3 D3's "new name" condition holds and no existing baseline's
  behaviour changes. A test asserts byte-identical actions between the two entries on a horizon-12
  episode, and unchanged v1 / v2 draft and frozen roster hashes (the drafts use explicit
  ordering lists, `ROSTER_V1_ORDERING` / `ROSTER_V2_ORDERING`).
- **No import cycle.** `routing_diagnostics` imports from `baselines`, so `baselines` cannot import
  it back. The five routers and their private helpers move, unchanged, to a module that imports
  neither (e.g. `eval/rotation_routers.py`). `baselines` registers them and `routing_diagnostics`
  re-exports them under the same names. A test imports each of `baselines`, `routing_diagnostics`,
  `roster` and `gate_cli` first, in a fresh interpreter.
- **Signal check.** `signal_check` runs fixed `COMBOS` on the legacy env, so promotion alone does
  not show the routers there. `COMBOS` gains one row per promoted router (with `stock_aware`, like
  the v1 / v2 routers).
- **Stochastic members.** A member is stochastic when either policy is in
  `STOCHASTIC_BASELINES = {random, random_whole, makeable_weighted_whole}`. Stochastic members run
  R = 5 replicates with the existing replicate seeds, valued at the replicate mean (gate-harness
  "Random-baseline replicates"). The stored `random` flag of v1 / v2 members is unchanged.
- **Draft.** `build_roster_v3()` = every producing baseline (8) × the 6 v2 ordering baselines plus
  the 5 promoted routers = 88 members; 32 stochastic (11 with the `random` producer, 21 = 7
  producers × 3 stochastic routers), so 216 runs per world-episode.
- **"If the evidence says so"** is the never-argmax pruning rule on the v3 development screen
  (D3): a promoted router stays only if, with some producer, it sets the per-episode best on at
  least one development episode. No hand rule picks MWW in or out.
- **Not members, and why:**
  - `mww_keyed` / `trained_sampled_whole`: keyed duplicates of MWW / the trained scorer for paired
    M4 comparisons, not separate rules.
  - The EXP-0012 trained orderer and the portable stack: checkpoints, not hand-written rules; the
    roster is defined as hand-written stacks (gate-harness "Frozen baseline roster"), and M4
    already compares its candidate to TR at validation and held-out. The user confirmed that the
    "strongest policy" rule never adds a trained orderer (proposal "User decisions").
  - `d2`: a search teacher (minutes to hours per episode at 42), not a baseline.
- **Legacy contract.** `obs_stock_aware` × a promoted router runs under `LEGACY`
  (`roster.contract_for`). The promoted routers read `env.system` and emit the raw ordering action
  both contracts decode, so a horizon-12 contract-monitor smoke per promoted router under both
  contracts is part of the code task.

### D2. Registry v3: v2 unchanged plus two region families of fresh draws

**Why fresh draws, not atlas worlds.** Every hard world of both target regions is in one of M4's
four splits (Context), and M4 uses all four. Reusing train or validation worlds would let the gate
read worlds M4 trained or selected on. Reusing held-out or held-out-region would burn M4's
confirmation. The unselected EXP-0051 screen worlds were also rejected:
- the atlas selection read them and left them as the lower-scoring remainder of each bin, so they
  are a biased sample of the region;
- the EXP-0051 addendum regressions that shaped M4's design were fitted on all 639 of them;
- only one screen episode and screen labels exist for them.

Fresh draws from the same lever distribution, conditioned on the region's categorical levers, are
independent of every M3 / M4 choice. They are screened by the gate's own baseline-only screen,
like any registry world.

**Composition.**

| Split | Family | Size | Calm worlds × episodes | Shocked worlds × episodes | Reserves per regime |
|---|---|---|---|---|---|
| development | `sparse_wide` (v2, unchanged) | 12, 42 | 8 × 3 | 4 × 10 | 4 |
| development | `ws_loaded` (new) | 12 | 4 × 3 | 2 × 10 | 4 |
| development | `ws_wide` (new) | 42 | 4 × 3 | 2 × 10 | 4 |
| sealed | `sparse_wide` (v2, unchanged) | 12, 42 | 16 × 3 | 8 × 10 | 4 |
| sealed | `ws_loaded` (new) | 12 | 8 × 3 | 4 × 10 | 4 |
| sealed | `ws_wide` (new) | 42 | 8 × 3 | 4 × 10 | 4 |

- At each size and split, calm worlds stay twice the shocked ones (12 + 6 development, 24 + 12
  sealed), so gate-harness "Regimes" holds without change.
- Region worlds are one third of each (size, regime) group. The regime ratio stays the
  equal-weight mean over all its worlds; reports add a per-family table (reported, never a
  clause).
- The counts mirror v2's per-family shape at half its weight. Cost is the limit: a 42 f14 world
  costs about 5–10 × a v2 42-producer world per episode.

**Region definition.**
- `ws_wide`: 42 producers, choice `sparse_f14`, where 11 of the 13 hard 42-producer worlds sit
  under atlas v2 (9 of 10 under atlas v1).
- `ws_loaded`: 12 producers, choice alternating `dense` / `sparse_f4` by slot index within each
  (split, regime) group, gate worlds first, then reserves. These are the two choice levels of the
  12-producer hard worlds under atlas v2: 6 dense, 5 f4, none at f2.
- **Continuous levers** (`k_c`, `m_q`, `capacity_scale`, `h_cap`, `h_deg`, `h_cost`) come from
  `world_space.sample_levers`' Latin hypercube with n = 128 per (split, size). Its categorical
  columns are ignored.
- **Regime levers fixed by the slot.** Calm: shocks off, pattern `cyclic` (deterministic demand, no
  shocks). Shocked: shocks on at the neutral shock levers (1, 0.45, 3) and pattern `drift`, which
  is `shocks-i` with its drift. The generator reference names `shock_profile: "shocks-i"`, and the
  registry validates that the built world's shock kinds equal the registered profile's.
  - Why not the atlas's patterns (burst, iid, hit, seasonal) or its shock levers? Gate-harness
    "Regimes" requires every v2+ shocked gate world to carry a named, versioned shock profile
    with drift, and one shocked definition keeps the shocked regime one population across families.
  - The atlas's hard worlds carry several patterns, so this narrows the region. The narrowing is
    recorded as a limit.
- **Acceptance filter, in index order.** A draw is accepted for a slot when the world built for
  that slot has measured ρ in (0.28, 3.1].
  - **0.28 is M4's training window** (add-m4-orderer-redesign D6 / D9), not a headroom boundary.
    It keeps the gate on the loads M4's orderer is trained and judged on. It excludes 6 of the 22
    confirmed-hard region worlds, and every 42 f14 screen world below it was hard (Context).
    Whether `ws_wide` should drop the lower cut goes to the user (Open Question 2).
  - **3.1** is the upper end of the confirmed-hard range (max ρ 3.06). Above it the region's screen
    worlds are mostly open (12 open, 3 hard, 4 saturated of 19), with bar fill 0.05–0.15: so
    over-demanded that most orders cannot be made, which says little about routing.
  - Rejected draws are recorded with their ρ. If the pool runs out, the draft refuses to build;
    it never silently shrinks.
- **No direct evidence yet that the regime slice separates routers.** No confirmed-hard f14 world
  is cyclic-calm or drift-shocked (Context), and the 0.95 headroom check cannot fail on worlds
  whose bar fills ≈ 0.45. The pre-screen pilot (D3 step 0) therefore measures, per drafted
  world, whether routing matters there, before the screen's spend. Its reading goes to the user
  with Open Questions 1 and 2.
- **Seeds and ids.**
  - World seed = `world_space.world_seed("gate-v3-<split>", size, index)`. These 31-bit hashes lie
    outside the v1 / v2 seed ranges (development 1000–1999, sealed 5000–5999). From v3 the range
    check applies to the legacy families only. Region families are checked by explicit set
    disjointness instead: development against sealed, and against every listed source below.
  - The registry's generator check (`_check_generator`) accepts `world_space` for region families,
    with params {producers, levers, shock_window, shock_profile?}. The `world_space` reproducer
    gains an optional `shock_profile` param that accepts only `"shocks-i"`, with the neutral shock
    levers.
  - Ids follow v2: `dev-ws_wide-42-calm-00`, `sea-ws_loaded-12-shocked-r1`.
  - Episode seeds = `registry.episode_seed(id, j)`.
- **Disjointness, tested.** Region world seeds must not collide with:
  - every v2 world and episode seed;
  - the atlas-v1 sample (512 + 128 screen worlds and the 8 EXP-0050 anchors);
  - the first 4,096 indices of M4's `m4-es-train-v1` stream at both sizes, which covers the
    pre-registered fresh pool;
  - each other across splits.
- **World record in the entry.** Each region entry stores its world record (levers, seed, generator
  version, measured coordinates, config SHA-256). Loading checks that the replayed config hash
  equals the recorded one (world-space "Same record, same world"). The record is inside the
  registry's content hash.
- **Families.** `GATE_FAMILIES` becomes version-aware: v1 / v2 admit `sparse_wide` only, and v3
  admits `sparse_wide`, `ws_loaded` and `ws_wide`. The legacy `dense` family stays refused: it
  failed headroom because it is over-capacitated (EXP-0044). `ws_loaded`'s dense half is loaded by
  construction (ρ > 0.28).
- **Constant economy ratios** apply to families built at both sizes (`sparse_wide`). Region
  families exist at one size each and are exempt; their size is part of the family definition.

### D3. The v3 development screen

Order (`gate_cli --mode screen`, extended):

0. **Pre-screen pilot** (its own experiment, before any user answer on the region questions).
   - **What runs.** A dry-run screen of the v3 draft registry with a pilot roster:
     `entity_planner` × all 11 ordering baselines, 23 runs per world-episode. It covers every
     development gate world, the 24 v2 worlds and the 12 region worlds, with no reserves.
     `entity_planner` alone because no other producer has ever set the per-episode best (Why two
     waves).
   - **Outputs** (`probes/attainability_v3.py`, validated on EXP-0047 + EXP-0048 rows, where it
     must reproduce the review's 0.9414 / 0.8921 fill and the perfect-fill table above):
     - the v3-bar headroom per family × size;
     - the perfect-fill ratio per (size, regime, family) and per (size, regime) against the
       margins;
     - the per-world routing reading below;
     - timings for every member on every world.
   - **What it feeds.** These numbers go to the user with Open Questions 1 and 2 before the screen
     launches.
   - **Not an acceptance read.** Its rows never prune or calibrate anything.
1. **Wave 1.** The full 88-member draft on every development gate world except the 42-producer
   region worlds: the 24 v2 worlds plus the 6 `ws_loaded` worlds, 160 world-episodes, reserves on
   demand.
2. **Wave 2.** `ws_wide` development worlds (32 world-episodes, reserves on demand) with
   W2 = {members that set the per-episode best on ≥ 1 wave-1 episode} ∪ {`entity_planner` × every
   ordering baseline}.
3. **Replacement** within each wave, before anything else is decided:
   - zero-baseline replacement (existing);
   - bar-death replacement, region families only: a region world on which the per-episode
     argmax member reaches system death in any episode is replaced by the next reserve of its
     group. This is the gate's analogue of the atlas dead-arm rule. Such a world's X / Y would come
     from a dying stack, and the atlas classes it collapse, not hard. v2 worlds keep their v2
     rule, so they replay unchanged.
4. **Headroom, staged, with per-family admission.**
   - The rule per family × size: median argmax fill < `saturation_ceiling` 0.95.
   - Wave 1's families (`sparse_wide` 12 and 42, `ws_loaded` 12) are checked when wave 1
     completes, before wave 2 starts; `ws_wide` 42 after wave 2.
   - **On failure** (pre-registered), the family × size is not admitted. The other families
     proceed.
   - **What `excluded` means** (pre-registered, review round 2):
     - **Both splits.** Every entry of that family × size gets status `excluded`: development
       gate worlds and reserves, and the sealed gate worlds and reserves too. A sealed read
       never judges a family that development did not admit.
     - **Recorded, not failed.** The screening record lists each exclusion with its headroom
       result. Admission (`admission_problems`) and coverage (`coverage_problems`) treat a
       recorded exclusion as a family × size the registry does not declare: no "headroom
       failed" problem and no coverage requirement. A failed headroom record without a matching
       exclusion is still refused, as today. Exclusions exist from v3 only: a v1 / v2 registry
       holding one is refused on load, so v1 / v2 admission and coverage are unchanged (tested on
       the packaged files).
     - **The sealed screen** (D5) skips excluded entries. A scoped report needs only the admitted
       groups of its scope.
     - **Rows of excluded worlds are reported only.** They play no part in the frozen files:
       - they are not in the wave-1 winner set that builds W2;
       - they do not count as never-argmax evidence;
       - they are not in any family's X / Y (sparse_wide's pooled X / Y uses its admitted sizes
         only).
       The frozen roster and parameters describe the admitted gate, and a member that wins only
       on a saturated family × size does not raise the bar elsewhere.
     - **Ordering.** Wave-1 exclusions are fixed before W2 is built. A `ws_wide` exclusion,
       decided after wave 2, is fixed before pruning and calibration.
   - A size left without an admitted family stops the screen (exit 3, no `frozen/`), before
     wave 2 if wave 1 decides it. So a sparse_wide-12 failure no longer costs the whole screen.
   - Every exclusion goes to the user with the v3 approval question. It changes the regime ratio's
     composition.
   - **Attainability, reported.** Per (size, regime) and per family, the perfect-fill ratio is
     reported against the margin. Below it, the cell is flagged `unattainable`. The flag never
     changes admission; it goes to the user with the v3 approval question.
   - **Routing reading, reported per world** (rule revised in review round 2). The question:
     does choosing receivers from producer state beat the best blind rule on this world?
     - `reach_gain_w` = (best of {MWW, `makeable_split`} − best blind) / best blind. "Blind" is
       the other 9 `entity_planner` routers (the 6 v2 routers, `round_robin`,
       `even_split_rotating`, `random_whole`), on world means.
     - A world counts as `reach_w` when `reach_gain_w` ≥ 0.05 **and** the absolute gain is above
       the world's floor. The two sides are the best input-aware member and the best blind member
       by world mean. The floor is pre-registered by world type:
       - **Shocked world** (episodes differ). Take each episode's difference d_e = input-aware
         side − blind side, using a stochastic member's replicate mean. The floor is
         3 × sd(d) / √n_ep.
       - **Calm world, at least one side stochastic** (deterministic members replay every
         episode). The floor is 3 × √(Σ_side s_side² / n_side). For a stochastic side, s_side is
         the SD of its units over all episode × replicate runs and n_side = episodes × R. A
         deterministic side contributes 0.
       - **Calm world, both sides deterministic** (e.g. `round_robin` against `makeable_split`).
         The floor is 0, so the 0.05 cut alone applies.
     - **Family rule:** `routing_matters` if `reach_w` holds on ≥ 1/3 of its admitted worlds, else
       `routing_flat`.
     - **Why not the spread over all 11 routers.** Its median includes known-poor splitting
       routers, so it reads "matters" almost everywhere: on the EXP-0051 screen worlds, spread
       ≥ 0.05 holds on 100% of every in-band slice, `sparse_f2` included. The same holds for the
       spread within {RR, RW, MWW, `makeable_split`} (median 0.29–0.66 in-band), because
       `makeable_split` splits. `router_spread_w` stays a reported column only.
     - **The rule can read flat** (`probes/routing_rule_check.py` on EXP-0051's screen rows; one
       episode per world, so the 0.05 cut stands in for the floor). Share of worlds with
       `reach_gain_w` ≥ 0.05:

       | Slice, ρ in (0.28, 3.1] | Share | Reading at ≥ 1/3 |
       |---|---|---|
       | 42 sparse_f14 | 0.75 | matters |
       | 42 dense | 0.39 | matters |
       | 12 dense | 0.21 | flat |
       | 12 sparse_f4 | 0.21 | flat |
       | 12 sparse_f2 | 0.05 | flat |
       | 42 sparse_f2 | 0.00 | flat |

       So the light-choice setting reads flat, and wide choice at 42 reads matters. The
       12-producer region would read flat on all patterns pooled, consistent with EXP-0052's thin
       headroom at 12. The pilot and the screen test the regime slice itself.
     - **Since MWW joins the roster,** `reach_w` does not mean headroom above the v3 bar. It means
       that routing beyond rotation changes outcomes there, which is the property the region was
       chosen for.
     - Reported, never gating. `routing_flat` on a region family goes to the user with the v3
       approval question (Open Questions 1 and 2).
5. **Pruning, rule `never-argmax-two-wave-v1`.**
   - A member is kept iff it is in W2 and sets the per-episode best on ≥ 1 episode of either wave.
     Each episode's argmax is taken over the members run on it.
   - Members outside W2 are dropped and recorded as "not carried to wave 2".
   - The pruning record holds both waves' member sets, episode lists and row digests.
6. **X / Y per family** (D4) over the final worlds with the pruned roster.
7. **Write** candidate `frozen/{worlds,roster,side_effect_params}_v3.json`, all with `screened_on`
   = the v3 draft registry's hash, plus `screening.json` and `headroom.csv`.

**Why two waves.**
- **Cost.** The full draft on the 42 f14 worlds alone is ≈ 32 world-episodes × 216 runs ×
  ≈ 19 pod-s ≈ 37 vCPU-h, more than everything else together.
- **Evidence for the restriction.** In EXP-0044 attempt 2 and EXP-0047 no stack whose producer is
  not `entity_planner` ever set the per-episode best: 35 of 40 and 42 of 48 members were dropped,
  and every kept member is `entity_planner`. That covers 256 development world-episodes at both
  sizes (the calm ones are the same worlds in both screens).
- **The safeguard.** W2 still carries every wave-1 winner, whatever its producer, plus every
  router with `entity_planner`. So the only members the restriction can wrongly drop are non-
  `entity_planner` stacks that never win on 160 cheaper world-episodes yet would win on f14.
- **The rule is development evidence only.** It reads baseline-only development rows, as
  gate-harness "Roster pruning uses development evidence only" requires. The requirement is
  amended to allow a pre-registered wave plan.

**Pilot estimate** (step 0): 128 v2 world-episodes × 23 runs × 1.125 pod-s ≈ 0.9 vCPU-h, plus
`ws_loaded` 32 × 23 × 1.5 ≈ 0.3 and `ws_wide` 32 × 23 × 19 ≈ 3.9. That is ≈ 5.1 compute; on
`cpu16`, ≈ 25 min of pod life, ≈ 7 billed vCPU-h, stop 14.

**Screen estimate.**

| Part | World-episodes × runs | Pod-s per run | Pod vCPU-h |
|---|---|---|---|
| Wave 1, v2 worlds | 128 × 216 | 1.125 (EXP-0047's average) | 8.6 |
| Wave 1, `ws_loaded` | 32 × 216 | ≈ 1.5 (sizing.md §EXP-0051, 12 dense / f4 at load) | 2.9 |
| Wave 2, `ws_wide` | 32 × ≈ 29 (≈ 13 members, 4 stochastic) | ≈ 19 (42 f14 at load, whole and splitting routers) | 4.9 |
| Total | | | ≈ 16.4 |

- On `cpu32` that is ≈ 35 min of driver wall. With pod setup, ≈ 18 billed vCPU-h; stop 36.
- Task 5.1's local probe replaces the per-run costs with timed ones on the drafted worlds before
  launch.
- **Pre-registered reductions,** applied in order only if the probe's × 2 billed estimate exceeds
  40:
  1. shocked region worlds at 5 episodes instead of 10, in both splits, recorded in the
     registry;
  2. wave 1's v2-world rows for the 48 v2-draft members reused from EXP-0047, after a reproduction
     check of one world-episode per (size, regime) × all 48 members matches exactly (saves
     ≈ 4 vCPU-h);
  3. stop and report to the supervisor.

### D4. Side-effect parameters per family (from v3)

- **Rule.** `side_effect_params_v3` records X and Y per gate family: `sparse_wide` (both sizes
  pooled, v2's rule recomputed with the v3 roster), `ws_loaded` and `ws_wide`. Each is the nearest-rank q = 0.05
  quantile of the per-episode argmax member's run-down ratio, and of its per-consumer fill rates,
  over that family's development episodes.
- **Use.** The run-down and starvation checks use the values of the world's family. v1 / v2 files
  keep their scalar X / Y and are read unchanged.
- **Why per family.** On loaded atlas worlds the best simple rule fills ≈ 46% of orders (EXP-0052).
  M4 D6 already found that v2's absolute X / Y would flag the bar arms themselves on such worlds.
  A pooled quantile would either flag region baselines or loosen the sparse-wide checks, depending
  on the mix. Per family keeps each check at "no worse than the best baseline's own 5% tail" on
  worlds of its kind.
- **sparse_wide is recalibrated and its values change.** The review's estimate with three of the
  five promoted routers (`sw_xy.py`, reproducing v2 exactly) is X 0.7516 → 0.7457 (looser) and
  Y 0.7302 → 0.758 (stricter); `round_robin` becomes the argmax on 99 of 128 episodes. The
  screen's record reports v2 against v3 X / Y per family.
- **Region values will be far lower.** The estimate from atlas rows (`region_xy.py`) is X ≈
  0.35–0.53 and Y ≈ 0.12–0.21.
- **Sample size.** `ws_wide` has 32 run-down values (4 × 3 + 2 × 10 development episodes). The
  calm values are triplicates for deterministic argmax members (calm replays), so there are
  ≈ 24 distinct values, and nearest-rank q = 0.05 (the 2nd smallest of 32) is likely the minimum.
  - The evidence block records, per family, the value count and the distinct-value count, and
    whether the quantile equals the minimum.
  - A family with fewer than 20 distinct values is flagged `small_sample` in the record and in
    the v3 approval question. The rule is not changed; more shocked region worlds are a cost
    decision (Open Question 1).
- **Alternative rejected:** one X / Y over all v3 worlds. It is simpler, but its value would be set
  by the arbitrary 2 : 1 family weighting.

### D5. Sealed split: drafted now, screened at 12 producers in this change

- Sealed region worlds are drafted with the same rules (D2). Sealed seeds come from their own
  stream, disjoint from development.
- **A new screen mode** (`--mode screen-sealed --sizes 12`) runs the frozen v3 roster alone on the
  sealed gate worlds of the named sizes, with zero-baseline and bar-death replacement only.
  - No pruning and no calibration: those use development evidence only.
  - It writes a new screened registry version that keeps `screened_on`. Screening records move
    from whole splits to (split, size) groups; v1 / v2 records read as whole-split screens.
  - A sealed report refuses a size whose sealed group is unscreened.
- **Size-scoped real report** (`--scope-sizes 12`). This is a pre-registered scope, not a
  dry-run filter.
  - The verdict is computed over the scoped sizes only: `gate_sizes` = the scope, so an
    unscoped size is no margin failure.
  - The scope is recorded in `spec.json` and bound in the pre-registration manifest.
    `--mode recompute` reads it from `spec.json`.
  - Admission is version-aware. From v3 each family is checked at its declared sizes, so
    single-size region families are admissible. A scoped report needs the scoped (split, size)
    groups screened and admitted.
  - Without `--scope-sizes`, a report covers every gate size, as today.
- **Scope.** M4's exit is the sealed 12-producer gate (`establish-project-baseline` D1). So only
  the 12-producer sealed groups are screened here; 42 waits for M5. Roster-only screening is not a
  candidate evaluation and needs no pre-registration (gate-harness "Sealed worlds need a
  pre-registration"); it is still appended to the access log.
- **Order.** It runs only after the user approves v3, because it screens with v3's frozen roster.

### D6. The per-order gate subject (user decision 4)

- **Subject.** `--subject per-order` with:
  - `--orderer-ckpt` (a `per-order-composite-v1` checkpoint);
  - `--deciding-producer <white-box producing baseline>` (default `entity_planner`);
  - `--reported-prod-ckpt <producer checkpoint>` (the EXP-0035 producer).
- **Deciding rows.** Subject `candidate`, producing = the named baseline, ordering = the composite
  policy. These rows alone enter the verdict.
- **Env.** Candidate jobs build their env with M4's `per_order_scorer.per_order_env`
  (`joint_stack_env(choice-v1)` plus `attach_agent_history`), never a gate-local copy. So the
  policy always has its agent-local history, and the gate follows M4's env path as it evolves.
  The binding carry-forward item ("any gate report of the step-2 candidate") holds: the decode
  pin is merged, and a test shows a choice-v1 report never resumes onto a logits-v1 out-dir, nor
  the reverse.
- **Non-finite choices.** A `NonFiniteChoice` raised by the policy, and any other
  `allocator.validate_choice` violation, is a `job` contract failure. The run finishes its other
  jobs and is invalid.
- **Reported rows.** Subject `candidate:reported`: the same orderer, keys and seeds, with the
  checkpoint producer. Like twin rows, they are split off before the verdict. `reported.csv`
  gives, per world and regime, the reported ratio against the same hindsight baseline, deaths and
  the hard side-effect checks. They are labelled "reported, not gating" in `RESULT.md` and
  `verdict.json`.
- **Replicates.** The candidate runs R = the frozen roster's R (5) replicates per episode, in both
  columns.
  - Replicate r sets the env action seed `replicate_seed(world, episode, r)` and the draw key
    `DrawKey(world, episode, r)`.
  - The world ratio uses the replicate mean (existing).
  - **Run-down and starvation are judged on replicate means** (user decision 4: "judged on the
    mean, as the random roster members"). They use the statistics the calibration uses: the
    replicate mean of r_end / r_start, and per consumer the replicate mean of its fill rate. Per
    replicate they would be judged against X / Y calibrated on means: in the review's check
    `entity_planner/random` fails 80 of 128 v2 episodes per replicate against 44 on means.
  - **Deaths are judged per replicate.** A death has no mean, and a death in any replicate fails
    the zero-death clause, naming the replicate. This reading of "judged on the mean" is put to
    the user (Open Question 3).
  - Per-replicate run-down and starvation violations are listed as monitored metrics, never
    gating.
  - Reports on v1 / v2 parameter versions keep today's per-replicate checks, so recorded
    reports recompute unchanged.
  - Shock-free twins run for deciding replicates only (resilience is reported, never gating); the
    reported column has no twins.
- **Pins** (in `spec.json`, the resume check and `--mode recompute`).
  - M4's pin set: `per_order_scorer.per_order_pins(policy)`. It holds the decode pin
    (`spaces.decode_pins`), the decoder and architecture versions, arm, θ, base and normaliser
    hashes and the history mode. Whatever M4 adds there (M4 5.1 / 5.2's input transforms and
    fitting-code hash) comes in by reference, never as a copied list.
  - The gate's own pins: the composite file's SHA-256 and format, the M4 pre-registration file
    hash, the deciding producer's name, the reported producer's SHA-256, R and the size scope.
  - A test fails if a key of `per_order_pins` is missing from the report's pins.
- **Refusals.**
  - Every M4 D4 refusal: a composite under `logits-v1`, or a legacy scorer as `choice-v1`.
  - A keyed policy without a draw key is a contract failure (existing D3 rule).
  - A real report with R ≠ the roster's R, or with the deciding producer not a white-box baseline,
    is refused.
- **Sealed manifest.** For a sealed read, the pre-registration manifest binds the same pin set
  (M4's and the gate's), the size scope, and the registry, roster and parameter versions (gate-harness "Sealed worlds need a
  pre-registration").
- **Why a white-box deciding producer is admissible.** The gate judges the ordering role M4 trains
  (EXP-0054 c_O = 1.02 vs c_P = 0.12). The roster's members carry the same white-box producer, so
  the deciding comparison isolates the orderer, as every atlas and ladder read did. The reported
  column keeps the deployable stack visible.

### D7. The 42-producer teacher read (user decision 3)

**Sample (pre-registered).** Atlas v2 42-producer train worlds with choice `sparse_f14`, class
hard or open, not collapse, pattern not hit or switch (spec: teacher worlds are train-only, and
hit / switch carry product-pattern state the posterior cannot sample). Each world uses the
confirm's first episode seed, so its rows pair with EXP-0052's and EXP-0057's by digest.

| World | Class | Shocks / pattern | ρ |
|---|---|---|---|
| 42-0054 | hard | shocks, cyclic | 0.25 |
| 42-0076 | hard | shocks, burst | 1.24 |
| 42-0073 | hard | –, iid | 0.10 |
| 42-0126 | hard | –, iid | 0.80 |
| 42-0113 | open | shocks, burst | 0.29 |
| 42-0122 | open | –, seasonal | 0.04 |

**Arms.**
- `floor` (`round_robin`) and `d2`: the EXP-0053 search over the `round_robin` floor, with
  whole-order candidates plus the trained orderer's row and ADR-0056 posterior forks.
- The atlas bar and reach arms, rerun on the same world-episodes.
- **PoC-C** on the shocked worlds (0054, 0076, 0113): S (portable), A (portable producer + `d2`),
  B (`entity_planner` + portable orderer), with T = this run's `d2` row.
- **`ub` is not run.** DIAGNOSTICS 23: it is no upper bound for this search, and it costs a full
  search episode. The read's upper references are the atlas's analytic ceilings (B2, B_lp, C)
  from atlas v2's rows, reported beside `d2`.

**Readings** (pre-registered; never an acceptance read, a label source or a training target):
- Per world: `above_bar` / `within_floor` / `below_bar` for `d2` − bar against the one-episode
  floor 3·σ_ep of the 42 f14 cell. The same three-way reading for `d2` against MWW, `round_robin`
  and TR.
- The share of room `d2` closes, (d2 − bar) / (C − bar).
- **Summary.**
  - `teacher_headroom_42` if `d2` is `above_bar` on ≥ 2 of the hard worlds played, else
    `no_teacher_headroom_42`.
  - PoC-C closures c_O and c_P with the 0.15 tie band.
  - c_P ≥ c_O at 42, or a tie, is recorded and goes to the user, because it would question M4's
    role choice at 42. It never changes M4 automatically.
- **Wording.** `d2` is a lower bound on what lookahead reaches, not a ceiling. The read is a
  *reference* for the orderer at 42, named as such in the record.

**Cost and the reduction ladder.**
- **Extrapolation.** Scaling §EXP-0053's posterior 12-producer cycle (≈ 25 s at 4 candidates,
  ≈ 25 streams, ≈ 55 turns) by 42 f14's ≈ 3.5 × streams, 3.5 × candidates (14 vs 4) and ≈ 17 ×
  per-cycle simulation cost (EXP-0051: 0.23–0.29 s vs 0.011–0.016 s per cycle) gives ≈ 5,000 s
  per searched cycle. That is ≈ 150 h for one full `d2` episode.
- So the full design cannot run, and the read is sized by task 5.2's probe. The probe measures s
  per searched stream on 0054 and 0126 with all candidates and with K = 4, on three cycles each,
  under a per-command time budget, as `timing_63.py` did.
- **Posterior check first.** The probe records the posterior acceptance rate and the unresolved
  fraction at 42 producers. If ≥ 0.5 of the searched decisions on either probe world are
  unresolved, `d2` would mostly play its floor. The read is then recorded as "no launch" and goes
  to the user, whatever its cost.
- **Ladder** (pre-registered). Each step is applied, in order, only while the probe's 2 × billed
  estimate > 40 vCPU-h, or the longest job's 2 × wall > the stop wall of the smallest shape
  that holds the run's long jobs (40 vCPU-h / vCPU):
  - **L1:** sample → the 4 hard worlds; PoC-C on 0054 and 0076.
  - **L2:** candidate cap K = 4: the trained orderer's row plus the whole order to each of the 3
    eligible producers with the largest `makeable_qty_now` (ties by producer id), the floor's
    receiver excluded. This is the candidate count of the 12-producer f4 / dense worlds.
  - **L3:** stream cap S = 8 searched streams per cycle, largest consumer order quantity first
    (ties by order id); the floor routes the rest.
  - **L4:** PoC-C dropped (S and B alone attribute nothing).
  - **L5:** sample → 0054 and 0126 (one shocked, one stochastic-demand).
  - **Beyond L5:** no launch; report to the supervisor and the user.
- **Prior estimate at L4.** With K = 4 and S = 8, a per-stream cost of ≈ 1.2 s at 12 scaled by
  17 gives ≈ 160 s per cycle, ≈ 4.4 h local, ≈ 2.9 h pod per `d2` episode. Four episodes run in
  parallel on a 4 vCPU pod, so ≈ 3 h wall and ≈ 12 billed vCPU-h; stop 24. This figure is an
  extrapolation and is replaced by the probe.
- Every step that applies changes what is measured (L2 / L3 weaken the teacher). The record names
  the applied steps, and the readings carry them ("`d2`@K4S8").

**Code.**
- `teacher_audit --size 42 --reduction 42-L<n>` registers the sample and the ladder.
- The real-run options are `--candidate-cap` and `--stream-cap`, accepted only as the registered
  values of the chosen step.
- The existing refusals (above 42 producers, non-train, hit / switch) are unchanged.
- **Roster pinned to v2.** The run passes `--roster` with the packaged v2 file explicitly. Its bar
  and reach rows must reproduce EXP-0052 / EXP-0057, which were played with roster v2's arms.

### D8. Records and human gates

- **Durable records.**
  - One ADR (next free number, "Gate v3: promoted routers, region families, per-family side-effect
    parameters, per-order gate subject").
  - `ARCHITECTURE.md` §7.2.
  - The CLAUDE.md gate bullets, when v3 is packaged.
  - An EXP record per run.
  - `experiments/HISTORY.md` §15 "Gate v3", opened by the screen's record.
- **Human gates.**
  - The screen writes candidate frozen files into its EXP dir only.
  - Copying them to `eval/registry/*_v3.json` is a separate code task that waits for the user's
    approval (it raises the bar).
  - **Packaging does not move the defaults.** `DEFAULT_REGISTRY`, `DEFAULT_ROSTER` and the
    default parameter file stay v2 while M4 runs (Context: M4 and M3 drivers read them at
    import and in real-run checks). Every v3 command in this change passes the v3 paths
    explicitly, as v1 is selected today. Switching the default is a follow-up after M4 closes:
    every driver that reads a default is first pinned to an explicit version, with tests, and the
    user approves the switch.
  - The sealed-12 screen and both gated reads wait for that approval.
  - The gated reads also wait for M4's `confirmed`.

### D9. The gated reads of the M4 candidate

These are planned here so the harness work is not repeated. They do not launch until M4's held-out
read is `confirmed` (EXP-0061) and the user has approved v3.

1. **Development report on v3**, both sizes. The deciding column (`entity_planner`) gives the
   verdict lines at 12 and 42; 42 is reported for M4. The reported column carries the EXP-0035
   producer. R = 5.
2. **Sealed 12-producer exit read** under a pre-registration manifest (D6 pins), after D5's sealed
   screen, as a size-scoped real report (`--scope-sizes 12`, D5).

The user chose the sealed 12-producer read as the exit, with the development read reported first
(proposal "User decisions").

### D10. Spend

Estimates come from probes or prior EXP wall times. Every stop is 2 × the estimate and ≤ 40.

| Run | Shape | Estimate (billed vCPU-h) | Stop | Ground |
|---|---|---|---|---|
| Pre-screen pilot (D3 step 0) | `cpu16` | ≈ 7 | 14 | pilot estimate in D3 (EXP-0047, sizing.md §EXP-0051) |
| v3 development screen | `cpu32` | ≈ 18 | 36 | EXP-0047 per-run cost, sizing.md §EXP-0051; task 5.1 probe |
| 42-producer teacher read | `cpu4`–`cpu8` by probe | ≈ 12 (prior, at L4) | 24 | §EXP-0053 × §EXP-0051 extrapolation; task 5.2 probe |
| Sealed-12 roster screen | `cpu16` | ≈ 2.5 | 5 | 192 world-episodes × ≈ 25 runs × 1.3 pod-s |
| Gated: development report (D9.1) | `cpu32` | ≈ 14 | 28 | EXP-0057 per-job cost, sizing.md §EXP-0051 |
| Gated: sealed-12 exit read (D9.2) | `cpu16` | ≈ 4.5 | 9 | as above, 192 world-episodes |
| Total | | ≈ 58 (≈ 40 ungated) | 116 | |

**Tranche and launch fit.** Spend counts against M4's budget under the supervisor's authority
(user decision). M4's tranche A (100 vCPU-h, planned spend + stop 91.4, margin 8.6) cannot hold
it: even the pilot's stop of 14 would miss its launch-fit rule (billed so far in the tranche +
the run's hard stop ≤ the tranche). So gate v3 draws from tranches of its own, released by the
supervisor under the user's grant (`notes/user-decisions.md`, 2026-10-30: the supervisor decides
"tranche A overruns, tranche B1/B2 release and size"):

- **Tranche G1** (ungated runs: pilot, screen, teacher read, sealed-12 screen). Proposed size:
  **65 vCPU-h**.
  - It fits each launch in order, at the central billed spend of earlier runs plus this run's
    stop: pilot 0 + 14; screen 7 + 36 = 43; teacher 7 + 18 + 40 (the largest stop the probe may
    set) = 65; sealed screen 7 + 18 + 12 + 5 = 42.
  - If an earlier run bills above its central estimate, the next launch-fit check may miss. Then
    the supervisor resizes G1 or reorders, and records it.
- **Tranche G2** (the two gated reads). Released and sized by the supervisor after task 11.2's
  probe. Prior: 14 + 28 + 9 → ≈ 51 at central + stops.
- **Before task 6.1**, the supervisor records the G1 decision (size, and that it is separate from
  tranche A) in `/srv/research/tokenomics/openspec/changes/add-m4-orderer-redesign/notes/user-decisions.md`.
- **Every experiment task** (6.1, 7.1, 8.1, 10.1, 12.1, 12.2) records its launch-fit check
  (tranche, billed so far, hard stop, result) in its EXP record before launch. A miss goes to
  the supervisor, who may resize the tranche (within the grant). It goes to the user only if the
  supervisor declines.
- M4's tranche A accounting is untouched by gate-v3 runs.

## Risks / Trade-offs

- **[Two-wave pruning drops a stack that would win on f14]** → W2 keeps every wave-1 winner and
  every router with `entity_planner`. No non-`entity_planner` stack has won on 256 v1 / v2
  development world-episodes. The record lists the members not carried to wave 2, so a later
  screen can test them.
- **[Region worlds narrower than the atlas region]** (shocked = `shocks-i` + drift only; calm =
  cyclic only) → recorded as a limit. Burst, iid and seasonal demand stay atlas and M4 evidence.
  Widening the shocked regime would need a new versioned profile, a later change.
- **[The roster now holds MWW, a stochastic, input-aware router]** → the bar rises most on exactly
  the worlds where the deployed scorer trails (EXP-0051 addendum). That is the user's intent. The
  record reports the v2-roster bar beside the v3 bar on v2 worlds, so the size of the rise is
  visible.
- **[Per-family X / Y makes safety relative to each family's own baselines]** → on loaded worlds
  the starvation floor is lower than on sparse-wide. That matches what the baselines achieve
  there, and the evidence block records each family's values and counts.
- **[Region families are small]** (4 + 2 development worlds per size) → headroom and X / Y rest on
  32 world-episodes per region family. The counts are recorded; more worlds are a cost decision
  for the user.
- **[The teacher read may land at L5 or not launch]** → the probe decides before any spend, and
  every applied step is named in the readings. A read that cannot launch is a recorded result
  (the 42 teacher is unaffordable in this form), not a failure to diagnose.
- **[The teacher read's d2 is weaker at 42 than at 12]** (K / S caps) → it is a reference, read as
  a lower bound. The atlas ceilings stay the upper references.
- **[sparse_wide-12 nearly saturates under v3]** (Context) → staged headroom with per-family
  admission (D3 step 4) stops a failure from costing the whole screen; attainability is reported
  per (size, regime); the pilot measures both before the screen's spend, and the user decides on
  region weight with those numbers.
- **[The regime slice may not separate routers]** → the pilot's per-world routing reading tests
  it before the screen, and the screen reports it again; `routing_flat` goes to the user.
- **[gate-v3 code changes M4's fingerprints]** → every gate-v3 commit touches `eval/` files that
  M4's package source hash and `teacher_path_fingerprint` cover, so an M4 run cannot resume
  across a gate-v3 commit. The supervisor lands gate-v3 code between M4 pod runs; no M4 out-dir
  is resumed across one. Files with another implementer's uncommitted edits are not touched.
- **[An import cycle from promotion]** → the routers move to a module that imports neither
  `baselines` nor `routing_diagnostics` (D1), with a fresh-interpreter import test.
- **[v3 seeds collide with an unlisted stream]** → the disjointness test covers every recorded
  world source (v2, atlas-v1, M4 fresh pool). A new stream added later must extend the test.

## Migration Plan

1. Code tasks land promotion, drafts, screen modes, per-order subject and teacher options. v1 / v2
   files and the default stay untouched, and tests assert their hashes.
2. Development screen → candidate frozen v3 files in its EXP dir → record → user approval.
3. On approval: package v3 (copy the files, add the constants, update CLAUDE.md and
   ARCHITECTURE.md; the defaults stay v2), then the sealed-12 screen with explicit v3 paths.
4. **Rollback.** Before packaging, discard the EXP dir's `frozen/`. After packaging, the v2 files
   stay selectable by path (as v1 is today), and every earlier report keeps naming its versions.

## Open Questions

The user answered the draft's questions on 2026-10-30 (proposal "User decisions"):
- trained policies stay out of the roster;
- X / Y per family;
- the exit read is sealed 12-producer, with the development read reported first;
- the budget comes from M4's tranche under the supervisor's authority;
- fresh draws, not atlas worlds;
- region weight stays at the 1/3 default unless the plan review found a reason.

Review round 1 found such a reason, and two new questions arose. These go to the user after the
pilot (task 6.1), with its numbers:

1. **Region weight (reopened).** Under v3 a perfect candidate reaches only 1.099 against the
   shocked margin of 1.10 on sparse_wide-12 (Context), so at 12 the shocked regime would rest on
   the region worlds. The default stays 1/3 per (size, regime) group. Alternatives:
   - more region worlds (≈ +1.2 vCPU-h per extra 42 f14 development world);
   - a per-family margin clause;
   - sparse_wide-12 non-gating under v3.
2. **Region definition.** No confirmed-hard f14 world is cyclic-calm or drift-shocked, and the
   0.28 cut drops 6 of 22 confirmed-hard region worlds; all 8 light 42 f14 screen worlds are
   hard.
   - Should `ws_wide` drop the lower cut?
   - Should the shocked regime admit atlas demand patterns (a new versioned profile)?
   - Default: as drafted, decided with the pilot's routing reading.
3. **Deaths with replicates.** Run-down and starvation are judged on replicate means, per the
   user's "judged on the mean". Default: a death in any replicate fails the zero-death clause.

## Revision 2026-11-30: gate v3 under the budget-first fund (ADR-0068; director)

The user adopted the budget-first fund (`fundMechanism: spend_cutoff`) as the rule of new world sets
(ADR-0068, "Внедрять сразу"). Gate v3 is the first new world set, so its registry, roster and screen are
re-planned under the rule. Where this section differs from the text above, this section holds. Facts about the
state of the change were read from the code on 2026-11-30 (adopt-budget-first-fund design.md D2).

### R1. Every v3 world carries the rule
- Today a registry entry cannot carry it: an entry is a generator reference, `_check_generator` refuses unknown
  parameter keys, and `gate_cli._run_job` rebuilds a job's configuration from the reproducers itself, so the
  per-job swap the fund experiments used never reaches a gate run.
- The rule is set **at registry level**: a registry may record `fund_mechanism`, and every job of that registry
  gets it on its rebuilt configuration, with `validate_fund_mechanism` run in the job. Registries v1 and v2 have
  no such field and play today's rule byte for byte.
- The v2 `sparse_wide` entries copied into v3 play the rule too: v3 is a new world set. Their rows are never set
  beside v2's without naming the rule (spec `fund-mechanism`).
- The region draws stay (tightness ρ does not depend on the fund); every region record's `config_sha256` and both
  draft files are rebuilt, and the draft registry gets a new hash.

### R2. The roster draft holds the strongest policies
- Producing side: the 8 baselines, `entity_planner_buyahead_k4` and **`entity_planner_buyahead_k5_rf5`** (the M5
  producer of the hand-written stack in M6's reads). Ordering side: the 11 routers of D1. 10 × 11 = 110 members, R = 5.
- `mww_keyed` stays out: it is `makeable_weighted_whole` with keyed draws, the same policy under another seed
  scheme. `utwf` stays a diagnostic router.
- `gate_cli` resolves members from the extra producing table too (today a buy-ahead member raises `KeyError`).
- D1's counts (88 / 32 / 216) are stale: the draft had 99 members before this revision.

### R3. What is dropped or parked
- **Superseded:** the M4 per-order gate subject and its reads (tasks 4.1, 4.2, 11.2, 11.3, 12.1, 12.2). The
  gate's candidate is now the M6 stack; its subject is planned with the rebuild (adopt-budget-first-fund D3).
- **Parked:** the 42-producer teacher read (5.3, 5.4, 8.1), a side-study on checkpoints trained under today's
  rule.
- **Kept:** the pilot (6.1), the development screen (7.1), the user's approval and packaging (9.1), the sealed
  screen (3.2, 10.1, 11.1) and the close (13.1).

### R4. Sizes are measured again
Every time in sizing.md was measured under today's rule, and the hand-written stack delivers 25 to 35% more units under the
mechanism. The timing probe is run again under the rule on the worker before the pilot, and the pilot's and the
screen's stops are set from it by sizing.md's rule (stop = 1.5 × estimate, counted from job start). A run whose
stop would pass 40 vCPU-h goes to the user first.

### R5. What stays a human gate
Freezing or packaging any v3 registry, roster or side-effect parameter file (task 9.1) and every push. The pilot
and the screen are baseline-only and decide nothing by themselves.

### R9. Hard worlds decide; the v2 worlds become a no-regression check (the user, 2026-12-01)

EXP-0148 (the pilot): under the v3 rules the best roster member fills 0.998 / 0.996 of the ordered units on the 24
`sparse_wide` worlds, a perfect candidate would gain at most 0.5% there, and room is left only on `ws_loaded` 12
(0.94) and `ws_wide` 42 (0.84). Asked with the tool, the user chose **"Трудные миры решают"**: the deciding set is
built from worlds with measured headroom at both sizes; the standard worlds stay as a check that a candidate does not
break them. This closes Open Questions 1 to 3 (region weight, region definition, margins).

1. **Three statuses.** `gate` (a hard world with measured headroom; decides), `guard` (a `sparse_wide` world of v2;
   no-regression), `reserve` (as today, per family).
2. **Hard families at both sizes.** `ws_loaded` and `ws_wide` as defined above, each drawn at 12 and at 42 producers
   where the family's choice levels exist at that size. The atlas-coordinate lower cut (Open Question 2) is replaced
   by measured headroom (point 3).
3. **Selection by a pre-screen, on its own seeds.** Candidates are drawn in a fixed order per family, size and
   regime. Each plays `k5_rf5` with `makeable_split` and with `makeable_weighted_whole` (the two strongest members
   of EXP-0148) on 3 selection episode seeds that are never registry episode seeds. A candidate is kept when both
   members survive and the better one's fill is below the cell's line: **0.93 calm, 0.88 shocked** (so that the units
   margins 1.05 and 1.10 stay attainable: 1 / 1.05 = 0.952 and 1 / 1.10 = 0.909, each less a buffer). Kept worlds
   fill the cell in draw order; the next kept ones are its reserves. A cell that cannot be filled from four times its
   count of candidates is reported and left short, never forced. The selection is locked (file and hash) before any
   registry episode is played.
4. **Counts (development).** Per size: 8 calm gate worlds × 3 episodes and 4 shocked × 10, v2's shape, split between
   the two hard families as evenly as the kept worlds allow; 2 reserves per family, size and regime. Sealed: twice the
   development counts. The implementer proposes the exact table and its cost in `notes/15.1.md` before drafting.
5. **Clauses.**
   - Gate worlds: the units clause with v2's margins (1.05 calm, 1.10 shocked), the side-effect clauses, the
     full-order clause (R8, Z = 0.95).
   - Guard worlds: **no regression**, per size and regime: the equal-weight mean over the cell's guard worlds of
     the candidate's units over the hindsight baseline's is at least G (ruling 12); the side-effect clauses and the full-order clause apply there too. G = 0.98 unless the
     re-pilot shows it inside the replicate noise; the director fixes it after the re-pilot and before the screen.
   - The headroom check (median best fill below the saturation ceiling) applies to gate families only.
6. **Order of work.** Task 15.1 (statuses, the pre-screen, the redrafted registry, the no-regression clause) →
   task 15.2 on one worker (suite, pre-screen, re-pilot with EXP-0148's roster) → the director reads it, fixes G and
   confirms the lines → 7.1 re-planned and re-sized on the new set. Stops and tranche are the director's decision
   (CLAUDE.md, Approvals).
7. **What stays.** The roster draft, R1 (both world rules on every v3 world), TTL 2, R8.

### R9 rulings (director, 2026-12-01, on `notes/15.1.md`)

1. **`ws_wide` exists at 42 only** (`sparse_f14` is not a 12-producer choice level). Every 12-producer gate world is
   `ws_loaded`, whose levels alternate `dense` / `sparse_f4`. Accepted.
2. **Tightness.** No lower cut; the upper line ρ ≤ 3.1 stays (above it nothing fills). A draw outside the band is
   recorded and is never a candidate. **A floor is added to the selection:** a candidate is kept only when the better
   member's fill is at least 0.50 as well as below the cell's line, because a world where the best hand-written stack
   delivers less than half is failure for everyone, not headroom. Candidates dropped by the floor are counted in the
   report.
3. **One candidate stream per split, size and family, n = 512.** EXP-0148's region worlds do not carry over (a pilot;
   nothing was locked). Every candidate's world seed, kept or not, and every selection episode seed is registered as
   a reserved source in the newest reserved tier, so that no training draw can take it.
4. **"Four times its count"** counts the cell's gate worlds plus its 2 reserves.
5. **At 42** each hard family takes half a cell; a family's shortfall passes to the other within four times the
   enlarged count; a cell is short only when both are spent.
6. **`ws_loaded`'s choice levels** alternate by candidate index; the balance among kept worlds is reported, not forced.
7. **Selection members** `k5_rf5` × `makeable_split` and `k5_rf5` × `makeable_weighted_whole` with **R = 2**; "survive"
   = no death in any episode or replicate of either; the fill compared with the line is the larger of the two
   world-mean fills over the 3 selection episodes.
8. **Guard worlds** are v2's `sparse_wide` gate entries; their reserves stay reserves. G = 0.98 pooled per size and
   regime until the director fixes it. The units margins and the headroom check apply to gate worlds only.
9. **Counts accepted:** development 12 `ws_loaded` 8 calm × 3 + 4 shocked × 10; 42 `ws_loaded` 4 × 3 + 2 × 10 and
   `ws_wide` 4 × 3 + 2 × 10; sealed twice that; 2 reserves per split, family, size and regime.
10. **Task 15.2's spend (the director's decision, above the 40 vCPU-h line):** sealed candidates are pre-screened in
    the same run, so the whole selection is locked once. Estimate about 33 vCPU-h, **stop 50**. `ws_loaded` 42 is
    timed first on the same worker; if its seconds raise the estimate by more than 20%, the run stops before the
    pre-screen and comes back to the director. The re-pilot reuses EXP-0148's guard-world rows. Why approved: the
    selection decides what every later gate read measures, and a second locking step for sealed would cost more than
    the 6 vCPU-h saved.

11. **A short calm cell (ruling of 2026-12-01 on the 2 : 1 calm-to-shocked rule).** When the pre-screen keeps too few
    calm worlds for the ratio at a split and size, the shocked gate worlds are trimmed to keep it; the trimmed worlds
    become the first reserves of their cell. The ratio is not waived. A calm cell that keeps fewer than half its
    count is still drafted with the ratio kept and is flagged `short`; the director then decides whether to widen
    that cell's pool. A widening continues the same candidate stream in draw order, so every world already kept stays
    kept and the lock is extended, not replaced.

12. **`no_regression` aggregates as the other ratio clauses do (ruling of 2026-12-01).** The equal-weight mean over
    the cell's guard worlds of candidate units over the hindsight baseline's units, as the units clause and
    `full_orders` aggregate. One rule for the three ratio clauses; each standard world counts the same, so breaking a
    small world shows. The pooled ratio (Σ candidate units / Σ baseline units) is reported beside it and never
    decides. G is fixed from the noise of the equal-weight measure. This replaces "pooled" in point 5 and ruling 8.
13. **`makeable_split` plays the pre-screen once** (it is deterministic; R = 2 of ruling 7 applies to MWW only).

14. **G = 0.98, fixed on 2026-12-01 after EXP-0149** (replicate pairs on the guard cells: the deciding measure's minimum
    is 0.988 and its 5th percentile 0.994 or above; the pooled measure behaves the same).
15. **`full_orders` stays as R8 defines it.** On the re-pilot `k5_rf5` × `makeable_split`, the strongest hand-written
    stack by units, fails the clause at 12 shocked (0.886; its own full-order share 0.542 against 0.652 for whole
    orders) and passes the other cells. That is the trade the user ruled out: equal units with noticeably fewer orders
    in full. No roster member has to pass the gate; the hindsight baseline stays the best units per world-episode.
16. **Thin cells are widened before the screen** (ruling 11's mechanism: the same streams, in draw order, the lock
    extended): development 12 shocked to its 4 gate worlds, and every cell with fewer than 2 reserves to 2, as far as
    another four times the count of candidates allows. A cell still short is reported.
17. **The screen 7.1 runs in two waves by size.** Wave 1: the whole draft roster on every 12-producer world, gate and
    guard. Wave 2: the members wave 1 selects by the design's wave rule, with both `k5_rf5` selection members always
    in, on every 42-producer world, gate and guard, every episode. No episode is cut. A timing probe on the widened
    set prices it first; the stop is 1.5 times that estimate. **Tranche G1 is raised from 75 to 110 vCPU-h** (the
    director's decision): the world set was redefined twice by the user's decisions of 2026-12-01 (the two world
    rules, then hard worlds), and each needed its own pilot.
18. **Wave 2's members are checked at 42 producers before the screen** (2026-12-01, after EXP-0150). Ruling 17
    chose wave 2 from 12-producer evidence. EXP-0150's probe is its first test and it fails on one family: on the
    seven `ws_wide` 42 development gate worlds `random/random` (one episode, replicate 0) has 0.935 to 1.000 of the
    best probed member's units and leads on four (the director's own count from `timing_probe.jsonl`), while at 12
    producers it has 0.26 to 0.73, so wave 1 can never select it. Only 19 of the 110 members were played at 42; which
    part of `random/random` carries the result (the producer or the router) is not known, and a member such as
    `k5_rf5` × `random` may stand above all of them. A hindsight baseline that misses its best member is too low, and
    the units margins would be easier than registered.
    - **Membership probe (task 15.5), before any 7.1 job:** every member of the draft roster, replicate 0, on the
      first episode of each 42-producer development gate world (12 worlds; rows of EXP-0150's probe may be reused
      when their pins are equal). Guard 10 vCPU-h.
    - **The rule, fixed before its rows exist:** wave 2 = ruling 17's set ∪ every member whose units reach 0.93 of
      the best member's on at least one of those worlds. If the by-size estimate of 7.1 with that set is above 40
      compute vCPU-h, the line is 0.95; if it is still above 40, the director rules. The list, the rows it came from
      and their hashes are pinned in the screen's `spec.json`.
    - **Stop before the screen** when the probe shows a 42-producer gate family whose median best fill is at or
      above the registry's saturation ceiling: the screen's headroom check would refuse it (exit 3) after the whole
      spend. That goes to the director.
    - **Reported with it, for the diagnosis:** per `ws_wide` 42 world the best member with the `random` producer,
      the best with the `random` router, and the best with neither; the same for `ws_loaded` 42. Why a random stack
      matches the planners on wide worlds is diagnosed from these rows before it is used anywhere (root-cause rule);
      a registry entry in `docs/DIAGNOSTICS.md` follows.
    - **7.1 launches without another ruling** when its estimate is at most 40 compute vCPU-h (stop 1.5 times it).
      **Tranche G1 is raised from 110 to 130 vCPU-h** to hold the probe and that stop (54.47 used after 15.4).
19. **The screen 7.1 is held** (2026-12-01, after EXP-0151's membership probe and the director's ablation; DIAGNOSTICS
    47). The probe: on all 7 `ws_wide` 42 worlds the best member has the `random` producer; ruling 18's lists
    price the screen at 46 to 56 compute vCPU-h. The ablation names the cause: the planners do not expand their
    inventory limit. `k5_rf5` with the expansion toggle forced on delivers 24% more on a wide world (40 cycles) and
    40 to 45% more on two loaded 12-producer worlds (100 cycles), with held stock 3 to 4 times higher. No roster
    member expands as a rule, so the drafted hindsight baseline is far too low on the deciding worlds and the
    pre-screen's keep rule judged hardness with members that miss the lever. A screen on this roster would freeze a
    hollow baseline. Whether stock is free, guarded or costly belongs to the emulation and to what the gate
    measures: asked of the user. The W2 ruling, the roster and the selection follow the answer. G1: 61.68 of 130.

### R8. Orders delivered in full are a guard (the user, 2026-12-01; ADR-0069, amendment)

Asked with the tool after EXP-0147's addendum 2 (blind splitting ties whole orders on units and delivers 67 to 68%
of orders in full against 76% at 12 producers, 63% against 85% at 42), the user chose: **delivered units decide, and
the share of orders delivered in full is a guard**, as deaths and starvation are.

- **Rows.** `EpisodeRow` and `episodes.csv` carry `orders_placed`, `orders_full`, `orders_partial` and
  `partial_units` (consumer orders of the played-cycle cohort) for every subject (task 14.4). Optional fields: a file
  without them reads as before; v1 and v2 output stays byte-identical.
- **Measure.** An episode's full-order share = `orders_full / orders_placed`. A world's share is its mean over the
  world's episodes (and replicates).
- **Clause `full_orders` (gating, v3 on).** Per size and regime, the cells of the units clause: for each world the
  ratio of the candidate's full-order share to the share of the hindsight baseline (per world-episode the share of
  the roster member whose units set that episode's hindsight baseline, averaged over the world's episodes); the
  cell's ratio is aggregated as the units clause aggregates its ratios; the clause holds when the cell's ratio is
  at least Z.
- **The margin Z.** 0.95 unless the pilot shows it is inside the noise: if the full-order share of the roster's best
  member, replicate against replicate on the pilot's worlds, falls below 0.95 of itself in more than a share q of the
  worlds, Z is lowered to that q-quantile. Z is fixed by the director after the pilot and before the screen, recorded
  in sizing.md and in the screen's parameters file, and is never changed after the screen's rows are seen.
- **Z = 0.95, fixed by the director on 2026-12-01 after the pilot** (EXP-0148: over every replicated member and
  cell the replicate-against-replicate ratio of the world-mean full-order share has minimum 0.990 and 5th percentile
  0.995; both `k5_rf5` members pass at 0.990 to 1.009, the `entity_planner` members fail at 0.84 to 0.93).
- **What it does not change.** The units clause, X and Y, the roster, the screen's jobs and costs. The clause is
  computed from the rows.
- **Reads outside the gate** (the M6 drivers' guards): a later pre-registration adds the same guard in their form, the
  full-order share worse when the paired per-world difference to the reference is below its 3 SE noise floor.

### R7. Who decides the freeze (the user, 2026-12-01)

"Фиксацию gate и продвижение чампиона тоже делай сам, мне достаточно отчета о принятых решениях." Freezing and
packaging v3, and any later promotion on its verdict, are decided by the director on the screen's pre-registered
checks and reported to the user with the reasons. A change of what the gate measures (the worlds' rules, families,
sizes, acceptance clauses) stays the user's. This replaces R5 where R5 names the user for the freeze.

### R6. The v3 worlds also carry partial delivery (the user, 2026-11-30; ADR-0069)

The user chose to screen the v3 worlds after partial delivery is built (change `add-partial-delivery`): "После
частичной доставки". So:

- 14.1 and 14.2 (the rule at registry level, the suite, the timing probe) continue as planned.
- **6.1 (pilot) and 7.1 (screen) are parked** until add-partial-delivery's group 1 is merged and its read (2.1) is
  reported. They then run with every v3 world carrying `partial_delivery = by_part` beside `fund_mechanism`,
  recorded at registry level the same way (task 14.3), and with sizes measured again under both rules.
- The roster draft is checked against that read's D6 branch: the strongest hand-written stack under the rule is a
  member.
- The order lifetime of the v3 worlds is TTL 2 (the user, 2026-11-30, after EXP-0146).

### R10. Stock is free; the roster holds an expanding member (the user, 2026-12-01; ADR-0071)

Asked with the tool after ruling 19's finding, the user chose: the rules stay, units decide, held stock is reported
and not guarded; the roster gets a hand-written member that expands its inventory limit, as a baseline only, and the
hard worlds are selected again with it.

**R10 rulings (director, 2026-12-01; final after EXP-0152, the diagnostic run of item 2).**

1. **The new producer `k5_rf5x`** (`entity_planner_buyahead_k5_rf5_ex`): `k5_rf5`'s action with the
   inventory-expansion toggle on in every cycle; nothing else changes. It is EXP-0152's forced arm under its roster
   name. Registered beside the other extra producers and crossed with the eleven routers in the v3 draft roster
   (121 members). No second variant is written or tuned; a stronger simple rule found later goes into the next
   roster version.
2. **The diagnostic run (task 16.1, EXP-0152) confirmed it** (the director's read:
   `/srv/research/tokenomics/experiments/EXP-0152-gate-v3-expansion/director/addendum.md`): the forced arm leads on
   23 of the 24 development gate worlds, by 6 to 26% per cell, with more orders in full and no death; it changes
   nothing on the guard worlds; the end capacity ratio falls by 0.01 to 0.05 and held stock is 1.5 to 3.4 times
   higher. With it only 8 of the 24 gate worlds stay inside the keep band. On the wide worlds the random producer
   still has 0.96 to 1.04 of its units.
3. **The selection is revised.** Selection members: `k5_rf5x` × `makeable_split`, `k5_rf5x` × MWW (R = 2) and
   `random` × `makeable_split` (R = 1), on the three selection seeds. A candidate is kept when both `k5_rf5x`
   members survive and the best fill of the three is inside the band (0.50 to 0.93 calm, 0.88 shocked); the random
   member's death does not disqualify. Same streams, pools, cell counts and reserves, read from the start of each
   stream. Because fewer candidates will be kept, a cell reads at most 8 × (gates + 2) candidates in the first pass
   (it was 4); one widening after that as ruling 16; the 42-producer shortfall still passes to the other family; a
   cell still short is reported. A new lock that does not extend `52bcced7…`; the earlier selection and its files
   stay as records.
4. **Then, in order:** the v3 draft from the revised selection; the membership probe at 42 with ruling 18's rule on
   the 121-member roster; the screen in two waves, with both `k5_rf5x` selection members always in wave 2 beside
   ruling 17's set.
5. **Unchanged:** the statuses, the margins, Z = 0.95, G = 0.98. Held stock is shown per subject in the report's
   tables and never decides.
6. **The run-down line X is not set by hand.** The screen takes X from the run-down of the members that set the
   hindsight baseline, as it always has; with `k5_rf5x` among them it will come out a few hundredths below v2's
   0.7516. On the guard worlds `k5_rf5` and `k5_rf5x` tie on units, so which of them sets an episode's baseline is
   noise; the screen's report names, per cell, the members behind X.
7. **Tranche G1 is raised from 130 to 150 vCPU-h** (68.0 used after 16.1): the world set is selected a third time
   because the first two selections judged hardness with planners that never expand their inventory limit
   (DIAGNOSTICS 47). Expected: the revised pre-screen up to 20, the membership probe 8, the screen 40 to 50.
8. **The revised keep rule is evaluated in stages** (2026-12-01, on the superviser's estimate: as written the first
   pass costs about 43 billed vCPU-h, 65 to 70 with widening and the probe, because 12 jobs are played on every
   candidate and few are kept). The members are played in the order `k5_rf5x` × `makeable_split`, `k5_rf5x` × MWW,
   `random` × `makeable_split`, and a candidate is dropped as soon as the rule is decided: a `k5_rf5x` member dies,
   or a member's fill is at or above the band's upper line (the best fill of the three can then only be at or
   above it). The lower line is tested only after all three. **The kept set is the full rule's, by construction;**
   a test shows it on the dry candidates. Streams and draw order are unchanged; for a dropped candidate the record
   holds the members played and says so. Expected: first pass about 16 billed vCPU-h, about 30 to 35 with the
   widening and the probe. Cells that end short after the widening are reported with their keep rates; what to do
   about a thin size (more of the stream, or fewer deciding worlds) is decided on those numbers, not before.
9. **After the revised pre-screen (EXP-0153; 2026-12-01).** 92 worlds kept, keep rates 3 to 39% per cell; the
   development set has its counts (12 producers: 8 calm, 4 shocked; 42 producers: 8 calm, 4 shocked).
   - **Two cells stay short and are accepted so:** sealed `ws_loaded` 12 shocked has 4 of 8 gate worlds and no
     reserve (keep rate 0.033; the 109 unread candidates would add three or four); development `ws_loaded` 42
     shocked has 1 gate world and lacks one reserve, its shortfall already taken by `ws_wide`. No second widening:
     the sealed cell then has what the development cell has (4 worlds), and changing the selection after the screen
     would change the draft every frozen file is tied to. Both are named in the freeze report.
   - **Wave 2 (replaces the always-in part of rulings 17 and 4).** The membership probe on the 121-member roster:
     a `k5_rf5x` member leads or is within 1.1% of the leader on all twelve 42-producer worlds (with the `random`
     router on 8); the best `entity_planner` member has 0.22 to 0.93 of the leader and is never within the 0.95
     line; 22 of the 28 members of the 0.95 list qualify through one world (`ws_loaded`-42-calm-00) where three
     producer families stand within 1.1%. So wave 2 = wave 1's argmax winners ∪ **every `k5_rf5x` member** ∪ both
     `k5_rf5` selection members ∪ the probe's list at the line **0.99**. `entity_planner` members are in wave 2 only
     if they win in wave 1 or are on that list. The 0.95 list (66 billed vCPU-h) is not taken: what it adds beyond
     this set can lower the hindsight baseline by about 1% on one world.
   - **Launch and tranche.** The screen 7.1 launches without another ruling when its estimate with this wave 2 is
     at most 46 billed vCPU-h (stop 1.5 times it). **Tranche G1 is raised from 150 to 170** (96.42 used): the
     roster grew to 121 members and the best members at 42 producers are stochastic, played at R = 5.


### R11. Run-down and starvation are paired guards (the user, 2026-12-01; ADR-0072)

**Finding (EXP-0154, the screen 7.1; the director's read from the rows:**
`/srv/research/tokenomics/experiments/EXP-0154-gate-v3-screen/director/read_0154.txt`, `guards_0154.txt`,
`guard_options_0154.txt`**).** The screen is valid (44,032 rows, 256 world-episodes, no contract failure, recompute
MATCH) and the headroom check passes in the three gate cells (median fill of the hindsight baseline 0.873 at
`ws_loaded` 12, 0.920 at `ws_loaded` 42, 0.900 at `ws_wide` 42; saturation threshold 0.95). The side-effect
parameters it derived by D4's rule cannot be frozen:

- **X of `ws_wide` is 0.281** (v2: 0.7516). `random/makeable_weighted_whole` sets the hindsight baseline on 3
  episodes of `dev-ws_wide-42-calm-00` / `-02`, ahead of `k5_rf5x/random` by 0.3 to 0.5% (the replicate standard
  deviation is of that size), and ends them at 0.12 to 0.28 of its starting capacity ratio. The 5% quantile of 42
  values is the third smallest. Without those episodes X is 0.65. Ruling R10.6 expected "a few hundredths below
  0.7516"; that did not hold.
- **Y of `sparse_wide` is 0.990** (v2: 0.7302). The hindsight baseline fills 99.8% there, so the 5% quantile of the
  consumer fill rates sits at 0.99, and a candidate with one consumer at 98.5% in one episode would fail the
  starvation clause, against a no-regression margin G of 0.98.
- **Y of `ws_loaded` is 0.526 and Y of `ws_wide` 0.802**, each pooled over worlds whose hindsight baseline fills
  63 to 94%. On `dev-ws_loaded-12-shocked-00` / `-03` the member that sets the baseline leaves its worst-served
  consumer at 0.18 to 0.31.
- **Together:** on 64 of the 256 world-episodes no played roster member passes both lines (20 of 40 at gate 12
  shocked, 18 of 40 at gate 42 shocked, 26 of 128 on the guard worlds); the member that sets the baseline passes on
  171. The strongest single stack (`k5_rf5x/random`) would fail starvation on 175 episodes.

**Cause.** One absolute line per family with no failure allowed fits v2, whose worlds are alike and near saturation.
A v3 family pools worlds that differ widely in how much the hindsight baseline delivers, so the line is hollow for
some worlds and out of reach for others. One X and one Y for the whole set (the v1 / v2 rule: X 0.626, Y 0.722)
removes the hollow X and the 0.99 line, and still leaves 34 world-episodes at `ws_loaded` 12 where no member passes.

**Decision (the user, asked with the tool):** paired guards, in the form of the full-order clause (R8).

**R11 rulings (director, 2026-12-01).**

1. **Two clauses under parameter version 3: `run_down_ratio` and `worst_fill_ratio`.**
   - **Reference:** per world-episode the member that sets the hindsight baseline (the largest replicate-mean
     units, ties to the smallest member id; as `full_orders` and `episode_bests`).
   - **Run-down statistic:** the replicate mean of r_end / r_start over replicates with r_start > 0 (D6's
     statistic).
   - **Worst-fill statistic:** the smallest, over the consumers that ordered in at least one replicate, of the
     replicate-mean fill rate.
   - **Episode ratio:** min(1, candidate / reference); 1 when the reference's statistic is 0 or undefined. A
     candidate episode whose run-down is unmeasurable (r_start or r_end None in a replicate) fails `run_down_ratio`
     by itself, named, as today. An episode in which no consumer of the candidate ordered is skipped by
     `worst_fill_ratio`.
     **Director's ruling 2026-12-01:** A candidate episode with no replicate at r_start > 0 has no run-down ratio and counts 1, as D6's absolute check passes there (r_end ≥ X·0); r_start is the capacity ratio after reset, the same for every subject of a world-episode, so this arises only together with an undefined reference.
   - **World ratio:** the mean over the world's episodes. **Cell** (size × regime; gate cells and guard cells
     apart, as `full_orders`): the equal-weight mean over its gating worlds, at least the margin.
   - **Margins:** `run_down_margin` 0.95 and `worst_fill_margin` 0.95, fixed, written into the v3 parameter file
     beside Z and G; never derived from rows.
   - **Why capped at 1** (the full-order clause is not, and stays as R8 froze it): a guard measures being worse.
     A reference can be hollow on single episodes (a `random`-producer member at 0.12), and a surplus there must
     not pay for a shortfall on another world of the cell.
2. **X and Y stay derived and recorded per family, and under v3 parameters they no longer decide.** A v3 report
   lists the episodes below X and the consumers below Y per world as monitored, beside the replicate violations.
   The zero-death clause is unchanged. v1 / v2 parameter files, reports and recomputes are byte-identical (no margin
   in the file: the absolute clauses decide as before). A real report refuses a v3 parameter file without both
   margins, so EXP-0154's `frozen/side_effect_params_v3.json` as written is never packaged.
3. **The frozen set is derived again from EXP-0154's rows; no episode is replayed.** A new EXP directory holds the
   screening record and `frozen/`: the registry and the roster byte-equal to EXP-0154's, the parameter file =
   EXP-0154's families (X, Y), Z and G plus the two margins. The record names EXP-0154's `spec.json` and
   `episodes.csv` by SHA-256 and its source commit as the play record.
4. **Reported with the screen, never deciding:** per cell both ratios of every member of the pruned roster played
   as a stand-in candidate, with the reference members. Expected from the director's read: `k5_rf5x/random`
   run-down 0.951 to 1.000 and worst fill 0.936 to 1.000 per cell; `random/makeable_weighted_whole` run-down 0.199
   to 0.582.
5. **`--mode recompute` covers both clauses** (MATCH needs them); a report's tables give per world both ratios,
   the candidate's and the reference's statistics.
6. **Unchanged:** the roster (the `random`-producer members stay; they set the units baseline on 3 episodes), the
   hindsight baseline, the headroom check, the units margins 1.05 / 1.10, Z 0.95, G 0.98, the statuses, the
   selection and its two short cells.
7. **No play, no new tranche:** code, the re-derivation and the unconditional full suite before the freeze, inside
   G1 (143.35 of 170 used after 16.3).
8. **Then** the director checks the re-derived set against EXP-0154's files and his own read, decides the freeze
   and the packaging (9.1) and reports to the user.
9. Frozen by the director's decision of 2026-12-01, recorded in experiments/EXP-0157-gate-v3-rederive/director_decision.md.

### R12. The sealed 12-producer screen (the director, 2026-12-02, on the implementer's 10.1 sizing)

1. **Scope: gate and guard worlds at 12.** Under v3 the guard worlds carry clauses of their own (`no_regression`,
   `full_orders`, the paired guards), all read against the hindsight baseline, and they have reserves. A sealed guard
   world whose hindsight baseline is zero or dies is replaced before any candidate read, exactly as a gate world is.
   This replaces D5's "on the sealed gate worlds".
   - **Sample:** 88 gate world-episodes (16 `ws_loaded` calm × 3, 4 shocked × 10) and 128 guard world-episodes (16
     `sparse_wide` calm × 3, 8 shocked × 10). The 36 frozen roster members play 44 times per world-episode (34
     deterministic at R 1, 2 random at R 5). Reserves (58 world-episodes) are played on demand.
   - **Estimate:** 3.94 CPU-h from EXP-0153's measured seconds per play (ccx53, by_part + spend_cutoff, under load;
     members without their own row priced by their producer's median), × 1.2 for EXP-0154's overrun. That is about
     5.0 billed vCPU-h on a ccx23, stop 7.5.
2. **The mode is a code task of its own (10.0).** It is not on the critical path: it starts after the rebuild's 3.2
   teacher read lands, or earlier only when the implementer is idle waiting on a worker with nothing of the rebuild
   open. It has one review round.
3. **10.1's launch is deferred** until a stack is about to take the development report (rebuild stage 5).
4. **10.1 runs on Hetzner.** It runs on one dedicated ccx worker after `scripts/suite/prelaunch.sh`, with
   `scripts/suite/worker_check.sh` on the worker. The pod wording and the old figures (192 world-episodes × about 25
   runs, 2.5 billed, stop 5) are retired.

