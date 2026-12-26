# Diagnostics registry — known problems → verification checks

Companion to the CLAUDE.md **"Root cause before next strategy"** rule. When an
experiment fails or underperforms, scan this registry FIRST: if the symptom matches a
known problem, run the listed check instead of inventing a new diagnostic or jumping to
the next strategy. Each entry states the problem in plain English, the discriminating
check (tool + command shape), and what each outcome means for the next move.

Maintenance:
- New failure cause diagnosed with evidence → add an entry (problem statement in plain
  English, check, outcome branches, EXP reference).
- Humans may add a plain-English problem statement to **"Unverified problems"** at the
  bottom without knowing the check; the agent designs and attaches the check later.
- An entry is evidence-backed: it must cite at least one experiment or task where the check
  discriminated between competing causes.

Run profile: checks marked **pod** follow the CLAUDE.md compute rule (real runs on
Runpod); **local** checks are quick one-shot diagnostics.

History: entries 1–16 were removed from this branch by the `cleanup` commit 18c717d and are
preserved in git (`git show 18c717d^:docs/DIAGNOSTICS.md`). Numbering continues from them.
Entries 6, 9, 11 and 12 are restored verbatim (2026-10-30, referenced by
add-m4-orderer-redesign); 1–5, 7, 8, 10 and 13–16 stay in git only.

---

## 6. Model looks good — is it memorizing?

_Restored 2026-10-30 from 18c717d^ (referenced by add-m4-orderer-redesign)._

**Problem.** A learned model (value model, scorer) shows strong fit where it was
trained; is it a transferable signal or in-sample memorization?

**Check** (local if data exists): held-out topology evaluation — R²/correlation on
economies never seen in fitting. In-sample metrics are inadmissible as evidence.

**Outcomes.** held-out R² ≤ 0 or corr ≪ in-sample → **memorization**: stop the lever or
add train diversity; high held-out → real signal.

**Seen in.** EXP-0009 (value model in-sample R² 0.70, held-out negative for EVERY model
class incl. ridge → value lever stopped). Also the open-loop policy collapse under
single-axis shift (stages 3–4, ADR-0038/0039 → domain-randomized training).

---

## 9. Pod run stalls / crawls at high load

_Restored 2026-10-30 from 18c717d^ (referenced by add-m4-orderer-redesign)._

**Problem.** A multi-worker pod run makes no progress; box load explodes.

**Check** (ops): SSH in, `uptime` + progress lines. Load ≫ vCPU with 0 tasks done →
thread oversubscription.

**Fix.** Every ProcessPoolExecutor worker must pin threads in its initializer:
`OMP/MKL/OPENBLAS_NUM_THREADS=1` + `torch.set_num_threads(1)`.

**Seen in.** EXP-0034 gap_attribution (16 unpinned workers → load 157, 0/119 in 62 min;
fixed in `_init_worker`).

---

## 11. Distill-from-search fails — is the TEACHER SIGNAL even learnable?

_Restored 2026-10-30 from 18c717d^ (referenced by add-m4-orderer-redesign)._

**Problem.** A policy distilled on per-cycle search's committed routings underperforms
its own teacher on its own training task, with weak in-sample agreement and huge
run-to-run deploy variance (identical recipe, different torch init → 0 vs 800 units).
Before blaming the network or the obs contract, check whether the regression TARGET
carries learnable signal at all: the search commits ONE global routing per cycle, picked
among near-tied candidates (incl. sampled Gaussian vectors), then that global choice is
sliced into per-stream local targets — the mapping local-view → committed-routing can be
mostly noise.

**Check** (local, seconds — needs saved `samples.pkl.gz` from the instrumented probe):
1. Fraction of flat targets: eligible target vector ≈ 0 after centering (search committed
   even_split — no routing signal in that row).
2. Zero-predictor baseline: masked-mse of predicting all-zeros (= route uniformly);
   variance explained = 1 − model_mse / zero_mse.
3. Top-1 agreement judged against chance = mean(1/n_eligible), not against 1.0.

**Outcome branches.**
- Variance explained low (≲ ~25%) on train states → **target/recipe failure**: the
  informative part of the teacher's decision is global + tie-arbitrary; a local
  per-stream MSE regressor is fitting noise. Before choosing a SIGNAL fix, run the
  **representation discriminator (H4)**: does the headroom live inside a NAMED-policy
  vocabulary or in continuous routings? Re-run the same per-cycle search with the sampled
  Gaussian candidates OFF (`n_samples=0`, named candidates only, still switching per
  cycle) → `search_named_cu`; `named_capture_frac = (search_named − even_split) /
  (search_full − even_split)`.
    - named_capture ≈ 1 → the single-choice noise is an **output-space** problem: the raw
      per-producer routing was the wrong target. Change the teacher output to the named
      policy the search chose (categorical {even_split, proportional, don't-care}, near-ties
      → soft labels, or a blend coefficient α per stream) — state-reproducible, so the RNG
      tie-noise vanishes, and a small categorical/scalar output is learnable. Beats denoising.
    - named_capture ≈ 0 → the win is genuinely continuous → denoise the continuous target
      (average committed routings over K independent searches, committing the mean to advance;
      margin-filter/advantage-weight commits that don't beat even_split), add global context,
      or skip distillation (deploy-time search). Do NOT spend on width/epochs/DAgger.
  Do NOT read H4 off fixed-policy baselines — a per-cycle CHOICE among named policies is
  strictly stronger than any single fixed one; only `search_named_cu` (per-cycle named
  switching) answers it.
- Variance explained high but deploy still collapses → covariate shift (entry 2's other
  branch): student drifts off the teacher's state distribution; DAgger-style collection.

**Seen in.** EXP-0036 orderer oracle-relabel probes (probe 1: 5/6 tasks deploy to exactly
0 units incl. alive worlds; instrumented retry: 42–50% flat targets, variance explained
25%/10%/64% on s29/s77/s45, top-1 0.50–0.60 vs chance 0.33–0.50; same recipe swung
0→800u across runs). **A0 gate (orderer_a0/):** H4 named_capture_frac = 1.00 / 0.69 / 0.66
(s29/s77/s45, mean 0.78) → the single-choice noise is largely an OUTPUT-SPACE problem: a
per-cycle NAMED-only search (even_split/proportional switching, no Gaussian samples) recovers
66–100% of the headroom. Denoise (H1) also lifts VE (0.27→0.52, 0.26→0.58, 0.64→0.75) but
even averaged VE tops out ~0.5–0.75. Champion orderer delivers **0 units on s77 and s45**
(< even_split's 514 / 200) — the mined tight tasks collapse the memorized champion. Fix chosen:
named/blend teacher head (Stage A1b), not continuous-vector denoising.
**A0b gate (orderer_a0b/):** blend value CONFIRMED (mean capture 0.78 named → 0.90 blend;
s77 0.69→0.95) but choice learnability FAILED 3/3 — held-out top-1 BELOW the majority floor
on every task (0.27/0.53, 0.38/0.56, 0.34/0.47) while train CE fits to 0.10–0.17: the
committed choice fits in-episode and anti-transfers across seeds. Pure per-stream
obs→choice A1b NOT green-lit. Open discriminator: fit the same classifier on the FULL
GLOBAL STATE — beats majority → missing-context (enrich obs); still fails → choice noise
(soft labels / deploy-time search), enrichment useless.
**A0c gate (orderer_a0c/), verdict CORRECTED on review 2026-07-05:** the ADR-0004 global
snapshot fails too (held-out gchoice_top1 vs floor: 0.31/0.53, 0.29/0.54, 0.40/0.42; 2/3
clear fails, 1/3 tie) — but this only kills enrichment with the EXISTING global features,
NOT observation enrichment in general. The original "no observation can predict it / obs
enrichment DEAD" read overclaimed: `encode_global` is a lossy roll-up (per-producer capacity
SUMMED ACROSS TYPES — bottlenecks/death on tight tasks are per-type; no order-queue/TTL
state; inventory as unit count not composition; no history), and the probe saw only ~200
cycles/task. Since domain+search are deterministic, the choice IS an exact function of the
FULL env state. Three causes standing: (1) lossy snapshot, (2) missing temporal/aggregated
features (history recovers hidden state given a lossy snapshot), (3) genuine
incompressibility at feasible sample size. Discriminating check = **A0d complete-state
probe**: same protocol, lossless env-state serialization ± k-cycle history stack, ~10× mined
cycles. Fails → (3) diagnosed with evidence, go A2 deploy-time light search / A1
soft-advantage labels (critic ranking gate first). Passes → enrichment alive; find the
compact features (temporal aggregates first). Trace-level teacher-vs-probe comparison also
still unread (decisive-cycle accuracy WORSE than overall says errors are not near-tie noise).
**A0t gate (orderer_a0t/):** the trace-regret read — misses are EXPENSIVE, not tie noise
(probe_regret_frac 0.98/0.86/0.56); no system-level aggregate separates even-wins from
concentration-wins cycles; champion beats the whole 5-entry vocabulary at ~40% of teacher
states (its 0-unit episodes are trajectory-level compounding).
**A0f gate (orderer_a0f/) — closes the TESTED missing-observation ladder (HANDOVER Task 1);
for these families/models/scale the discriminator lands on cause (3).** Cumulative
feature-block VALUE-TABLE probe (predicts the full candidate table, so argmax tie noise is
out of the label) over stream / per-type capacity / order-book+TTL / inventory / inbound /
4-cycle history / relational recipe-ratio blocks, 3 tasks x 3 anchored seeds: (a) NO block
set gives a stable held-out regret reduction — per task 0.90–1.14 (s29), 0.76–1.26 (s77),
0.365–0.89 (s45, where the two SMALLEST sets are best and every added block hurts: the
small-sample overfitting signature); train_regret_frac 0.0 for every set with dim >= 109
(only the 81-dim stream block underfits, 0.53/0.49/0.81) — memorizes train, transfers
nothing; (b) CONSTANT mid-blend picks match or beat the fitted probes almost everywhere
(always-blend_0.5 → 0.90/0.97/0.29; sole exception s77 +order_queue 0.7555 vs 0.7821 — a
0.027, one-task/one-seed edge); (c) 1-seed→2-seed training RAISES held-out regret on all 3
tasks (anti-transfer, not a starvation slope); (d) winner-set BCE and margin-weighted CE
don't rescue it. Diagnosis (scoped): the per-cycle lookahead table on a new demand seed
behaves as seed-idiosyncratic noise around a stable "mid-blend > even_split" mean preference
— none of the TESTED observation families, target forms, or (at this scale) more data makes
the per-cycle switch learnable; untested richer models (e.g. a graph encoder) have no
positive signal here to build on. Learner-trajectory DAgger is moot for this wall
(train/held-out are both teacher trajectories; only the demand seed differs). Branch: A2
deploy-time light search (vocabulary + champion candidates), with FIXED mid-blend policies
in the acceptance comparison as the cheap floor they proved to be. Re-fit tooling:
`orderer_a0f/analysis_followup.py` over `artifacts/feature_traces.json.gz` (local, seconds).
**A0g gate (orderer_a0g/) — the HANDOVER "Proposed Model" (producer-count-agnostic set
value table) does NOT change the A0f verdict on the same traces.** `ProducerSetValueModel`
(shared per-producer MLP → masked mean+max pool → fixed 5-candidate head; permutation/count
invariants unit-tested) fit on the identical A0f data reshaped losslessly into
[context ‖ producer-row set] (`set_features_from_blocks`): train regret ~0.0 everywhere,
held-out at/near the constant floors — s45 decisive (every set variant 0.51–0.75 vs
constant blend_0.5 0.2926); the two sub-floor readings are ~0.03 edges in DIFFERENT
variants on different tasks (s29 set+history 0.8652 vs 0.8965; s77 1-seed 0.7476 vs
0.7821); 1-seed beats 2-seed held-out on s77/s45 (anti-transfer again); cross-task pooling
(600 rows, possible only in the set view) doesn't rescue (s77 1.08 > even_split). Scope:
mean+max pool + centered-table MSE + reconstructible features; attention pooling, ranking
losses, and per-producer routed/completed/rejected history not tested. The deployable
model/feature path stays in `train/orderer_scorer.py` (`cycle_set_features`,
`fit_set_value_table`) as the portable distillation head if a later arc (e.g. A2 traces)
finds signal worth learning.

**A0w gate (orderer_a0w/) — changing the target TIME SCALE (episode/window blend-policy
returns, HANDOVER Task 5) does NOT rescue the trained orderer; the deployed learned
meta-orderer loses to a fixed blend_0.5 on all 3 tasks.** This is the discriminating
check the others could not give: instead of table error, DEPLOY the model and measure
units. `--a0w` fits the A0g set head on episode/window value tables (value of each CONSTANT
blend over a window, not the per-cycle search argmax), then rolls out champion producer +
the learned meta-orderer (conservative default-sticky switch rule) on the held-out seed.
Verdict by deployed units (the real metric — table regret is NOT trusted): learned vs
default(blend_0.5) vs best_const = s29 810/960/768, s77 666/749/893, s45 588/621/621 —
learned < default 3/3, < best_const 2/3 → STOP. The fixed blend_0.5 is strong (near champion
on s29; far above the *dead* champion on tight s77/s45) and switching only costs units (s29
960→810). Critically, table regret improved with longer windows (s77 episode regret 0.0) yet
deploy still lost, and `closure_vs_search` 0.65/0.60 was a red herring (recovery over a dead
champion). Branch outcomes: this closes the last untested lever of the A0f/A0g arc — across
A0b/A0c/A0f/A0g/A0w the deployable learned orderer never beats a fixed mid-blend on held-out
demand, so the per-cycle/window search winner is not a stable supervised target at any tested
time scale. Ship/compare against a fixed mid-blend; remaining headroom is a deploy-time light
search (Stage A2, a compute lever), not a learned policy. Scope: single threshold 0.25 (no
sweep — unwarranted since A0w didn't look promising), narrow s29/s77/s45 trio (not the 81-row
archive), attention pooling / ranking losses / per-producer routing history still untested.
Driver + deploy path: `--a0w` in `eval/orderer_representability.py`, `set_table_ordering_policy`
in `train/orderer_scorer.py`.

---

## 12. Actor fits the teacher badly — missing observation, or an unlearnable target?

_Restored 2026-10-30 from 18c717d^ (referenced by add-m4-orderer-redesign)._

**Problem.** A learned policy underperforms and its regression/fit loss is flat-high (never
drops). Tempting to blame the network, but the first question is whether the TARGET is a function
of the observation the actor actually gets. A per-decision label that is a *difference of two full
multi-agent rollouts* (marginal value of a logit bump, per-cycle advantage, etc.) can depend on
other orders, other actors, bottlenecks, and future fulfilment. Identical local observations can
therefore carry very different labels. The fix might be deployable observation enrichment, or it
might require teacher emulation/future rollout information that cannot be used in the real
application. Related to entries 11 (search-committed routing target) and 6 (memorizing).

**Check** (local, seconds — needs the per-decision dump: teacher label + actor score + exact
feature row per eligible producer, from `eval.value_router_errors`):
1. **Flat-target fraction.** Decisions where every eligible producer's label is equal (after
   centering) → the teacher has no preference there; nothing to learn. If most decisions are flat,
   the signal is sparse regardless of the actor.
2. **Mistake locality.** Among real mistakes (actor-best ≠ teacher-best, regret > 0), do the two
   producers differ on a *visible* feature? If they differ ≫ they're identical, the actor already
   has the info and missing-observation is NOT the story (a small identical-feature fraction rules
   out per-producer aliasing).
3. **Target-is-a-function test.** Hash each exact feature row; for rows seen many times, measure the
   spread of the teacher label across occurrences. Near-zero spread → label is a function of the
   features (fit failure is the actor/training). Large spread → the current observation aliases the
   target; add candidate deployable observation blocks and repeat before declaring the target dead.

**Between-decision LEVEL vs within-decision CONTRAST (the alias-collapse trap).** When a candidate
block shrinks the exact-alias label spread, that is necessary but NOT sufficient to license it. A
*routing* decision is a within-decision argmax over the eligible producers; a feature that is
**constant across a decision's eligible producers** (order quantity/TTL/product, backlog, most
system/recipe aggregates) can only shift the *level* of that decision's labels, which is exactly
what collapses the *between-decision* alias spread — while carrying **zero within-decision contrast**
to say which producer is best. So an alias-spread collapse can be a pure level artifact. Second,
discriminating check: fit a held-out probe (leave-one-seed-out; ridge WITH current×context
interactions AND a nonparametric kNN, so a decision-constant field is at least *given the chance* to
re-rank) and compare its **real-choice regret** to the incumbent floor (the *deployed* actor's own
`actor_score` argmax, which already sees the base features). License enrichment only if the enriched
probe **beats that incumbent floor on ≥2/3 tasks for BOTH probe families**. If centered within-decision
`r2` ≈ 0 and the incumbent wins, the block resolved level, not routing → do not enrich.

**Score the check correctly or it lies (EXP-0038A hazard).** This probe/floor comparison is only
trustworthy if probe and floor use an *identical* metric: (1) restrict to **real-choice decisions**
(≥2 eligible AND non-flat teacher) — flat decisions dilute every method equally and mask the signal;
(2) **decision-center** the labels before fitting (the between-decision level is the confound you are
trying to strip); score `r2` on that within-decision contrast; (3) **decision-weight** by pooling
held-out folds (each decision scored once), never average fold-means — fold-mean averaging weights
small and large folds equally and is not comparable to a decision-weighted floor; (4) make top-1
**tie-aware** on both sides. A first cut of EXP-0038A violated 1–4 and spuriously reported "+order kNN
beats actor 1/3"; corrected, it is 0/3 for both probes on every task.

**Outcome branches.**
- Large label spread at the **current** features + mistakes mostly on distinguishable producers →
  the current observation aliases the target. Continue with a deployable observation ladder
  (order/system/history/global context) — but score each block by held-out within-decision regret
  vs the incumbent floor, not alias spread alone (see the level-vs-contrast trap above). STOP this
  teacher only if the label remains unstable after the candidate deployable observation blocks; if
  only oracle/future/rollout facts stabilize it, the teacher is not deployable as an actor target.
- **Alias spread collapses when a block is added, but held-out routing does NOT beat the incumbent
  floor (and r2 stays negative)** → the added block resolved the between-decision *level*, not the
  within-decision *choice*; it is (usually) a decision-constant field → not licensed. Only
  per-producer blocks (full per-type producer state, per-producer history) can re-rank within a
  decision — test those before declaring the ladder exhausted.
- Small label spread but low top-1 / flat loss → actor/training failure (capacity, optimization,
  covariate shift) → fix the model/fit, not the target.
- High identical-feature fraction on mistakes (pure aliasing) → genuine **missing per-producer
  observation** → the dump names which field separates the tied producers; add exactly that.
- Mostly flat targets → the teacher rarely prefers anything → the lever is weak; re-examine whether
  the floor policy is already near-optimal (it usually is when flat-fraction is high).

**Seen in.** EXP-0038 actor/teacher error microscope (marginal-value residual orderer, gate tasks
s29/s77/s45, 13,940 decisions). Flat-teacher 69.4%; on the 30.6% real choices top-1 0.451, mean
regret 4.32 (top 5% of all decisions = 65% of regret). Mistakes: only 3.9% between identical
current-feature producers, 96.1% differ on a current visible feature. Exact current 7-feature rows
(seen ≥5×) receive teacher labels with median range 10 / mean 14.3 units, 66.9% > 1 unit, worst 90
units. Loss flat at ~12.9 is explained for the current row. This is NOT final proof that all
deployable observations fail: adding logged product/quantity/context reduces fixed-feature
conflict. Continuation: EXP-0038A missing-observation audit. Driver:
`tokenomics.eval.value_router_errors` (`decisions.csv`, `producers.csv`, `top_mistakes.csv`,
`alias_groups.csv`, `summary.csv`).

EXP-0038A (`tokenomics.eval.observation_ladder`, cumulative deployable-observation ladder over the
same dump) then hit the alias-collapse trap head-on: adding +order context collapsed the exact-alias
median label range 10→0 (frac>1 0.669→0.224) BUT the held-out routing probes (ridge+interactions and
kNN, leave-one-seed-out, scored real-choice-only / decision-centered / decision-weighted / tie-aware)
never beat the deployed current_row-only actor floor — **0/3 for BOTH probes on every task** (+order
kNN closest at 4.78/6.15/4.68 vs actor 3.93/4.75/4.12); probes cleared the random floor but centered
within-decision r2 ≈ 0. Order/queue fields are decision-constant → level only, no within-decision
contrast. 96.7% of top actor mistakes differed on the current row (distinguishable producers ranked
wrong, not a missing per-producer feature). Verdict: the dump's deployable blocks do not license
enrichment; only richer per-producer/product observations remain live. Continuation:
EXP-0038B opens a producer/product ladder: dedicated target-product throughput, multi-capacity
dispersion, capacity opportunity cost, dependency cover/fulfilment speed, base/cutoff margins, and
last-5-cycle producer history first; system-wide demand/capacity/recipe context second and only as
interaction context.

EXP-0038B Phase 1 (fresh CPU-pod re-dump, 60 deployable `pp_*` columns over the same 13,940
decisions, scored with the identical corrected gate) **fails the per-producer/product ladder but does
not retire the target.** Exact-alias conflict falls on repeated rows: median label range at fixed
features 10.0→0.0, frac>1 0.669→0.034 (+pp_throughput)→0.012 (+pp_base). This is secondary evidence
only because repeated-row coverage collapses as continuous `pp_*`/`h_*` columns are added (75.1% at
current_row, 26.2% at +pp_throughput, 8.7% at +pp_base, 4.6% at +history). The licensing metric still
fails on **every** tested per-producer/product block: 0/3 beats-actor for BOTH probes, centered
within-decision r² ≈ 0 (ridge best 0.0027, mostly negative; kNN always negative), and adding pp_
blocks raises regret (ridge 5.31→5.66, kNN 5.20→5.52). Deployed actor floor regret s45/s77/s29 =
3.93/4.75/4.12; no probe on any Phase-1 block approaches it. **Verdict: do not train an enriched
actor from Phase 1; keep `blend_0.5` as the orderer floor while continuing to Phase 2.** Phase 2 must
test system-wide demand/capacity/recipe/other-actor context as `sys_*` interaction features because
decision-constant context cannot re-rank producers additively. Retiring the marginal-value teacher is
licensed only if those system-wide interaction blocks also fail the same held-out regret gate.
Driver: `tokenomics.eval.observation_ladder` over the `--feature-set producer_product_v1` dump.

EXP-0038B Phase 2 (fresh CPU-pod re-dump `5gi98ku7gfnf2e`, 32 deployable `sys_*` columns added over
the same 13,940 decisions, scored with the identical gate) **also fails — so the target is now
retired.** The `sys_*` blocks (S1 demand / S2 capacity / S3 recipe / S4 cutoff-urgency / S5
other-actor) are mostly decision-constant, so `observation_ladder._split_cols` scores them as ridge
interaction *context* for the producer-varying columns (kNN reads them as distance dims — the additive
cross-check). Every `sys_*` block is **0/3 beats-actor for BOTH probes**, centered within-decision r²
≤ 0 and *worsening* as blocks accumulate (ridge −0.02→−0.18→−0.22→−0.21→−0.25; kNN ≈ −0.05); ridge
regret 5.6–5.9, kNN 5.5–5.7 — at/above the random floor (5.24/6.24/5.38), never near the actor floor
(3.93/4.75/4.12). Alias collapse is not a pass (repeated-row coverage falls to 543 rows / 93 groups at
+sys_demand). **Verdict: neither deployable class (per-producer/product NOR system-wide interaction)
makes the marginal-value teacher label a within-decision function of the observation — it lives in the
8-cycle rollout. Retiring the marginal-value teacher as an actor training target is LICENSED
(EXP-0038B planned read). A learned orderer must emulate the rollout (a compute lever) or optimise a
different, obs-measurable objective; `blend_0.5` stays the orderer floor.** Driver:
`tokenomics.eval.observation_ladder` over the `--feature-set producer_product_system_v1` dump.

---

## 17. 120-producer joint-stack episodes cost two orders of magnitude more than 12-producer ones

**Problem (plain English):** under the joint-stack contract (entity producer observation +
product-stream orderers, `eval/joint_stack.joint_stack_env`), the cost of one episode
cycle grew about 150× (sparse-wide) to 175× (dense) from 12 to 120 producers. Ten times
the producers should not cost that much. The legacy contract on the same worlds grew only
about 30×. Projected to the M1 gate runs, this made EXP-0044/0045 cost about 1,600 + 900
vCPU-hours (task 8.3, `openspec/changes/add-measurement-gate-harness/sizing.md`). The
competing explanations call for different responses:
- the simulation itself (auction, production) scales badly. That is a domain-model problem
  and would cost the legacy contract too;
- a per-agent observation cost. Fix the observation builder;
- policy cost or harness overhead (PettingZoo bookkeeping, baselines). Leave the domain
  alone.

**Discriminating check (local, about a minute):** cProfile one joint-stack episode at a
short horizon (h ≤ 4) on a dense-120 and a sparse-120 family world. BLAS pinned to 1
thread, idle box (entry 16). Sort by cumulative time. The registry holds no 120-producer
worlds since task 8.7 (gate sizes 12 and 42), so the check builds the world directly.
```
python -c "import cProfile, pstats; \
from tokenomics.eval.families import build_family_config; \
from tokenomics.eval.joint_stack import joint_stack_env; \
from tokenomics.eval.runner import run_episode; \
from tokenomics.eval.baselines import PRODUCING_BASELINES as P, ORDERING_BASELINES as O; \
env = joint_stack_env(build_family_config(1000, family='dense', producers=120, regime='calm'), 3); \
cProfile.run('run_episode(env, P[\"entity_planner\"], O[\"proportional\"], 0)', '/tmp/p'); \
pstats.Stats('/tmp/p').sort_stats('cumulative').print_stats(25)"
```

**Outcome branches:**
- **(a) `env/aec_env.observe` → `domain/orderer_view.build_product_stream_view` dominates.**
  This is the cause found here. Every product-stream orderer (≈300 sparse, ≈500 dense at 120)
  rebuilt every producer's rows (`_producer_stats`, `_producer_product_stats`). Each
  producer total scanned every telemetry EMA key (`telemetry.sum_by_producer`), so the cost
  was streams × producers × keys per cycle. Sparse-120 at h = 3 before the fix: observe
  96%, stream view 86%, 1,004,640 `sum_by_producer` calls.
  Fixed in task 8.4, with byte-identical observations, actions and episode statistics:
  - per-producer EMA totals indexed once per fold;
  - producer rows memoized while no producer row can change (`StreamViewCache`);
  - one shared row for undeclared, no-history (producer, product) pairs;
  - env producer infos built only for the encoders that read them.
  The guard is `tests/test_orderer_view_perf_equivalence.py`.
  If this branch shows up again, look for a new per-stream × per-producer computation
  added to the view.
- **(b) `System.complete_cycle` (auction / production) dominates.** The domain model scales
  badly. Not this case: env step was 2% of the episode before the fix.
- **(c) Policy calls or PettingZoo bookkeeping (`_accumulate_rewards`, `_clear_rewards`)
  dominate.** Harness overhead. After the 8.4 fix these are the remaining tail (about 20%
  of a dense-120 episode), next to the observation encode (about 30%).

**Seen in.** Task 8.3 sizing (`sizing.md` §5) and task 8.4, before → after, single process
on an idle box. Episode time at h = 12, `entity_planner/proportional`:

| world | before | after |
|---|---|---|
| sparse-120 | 28.8 s | 3.4 s |
| dense-120 | 53.3 s | 5.2–5.4 s |

The portable subject at h = 8 went from 40.0 s to 4.6 s (sparse) and from 47.4 s to 7.0 s
(dense).

**Seen in EXP-0055 (PoC-B, after the fix).** The portable stack, timed per stage on calm
`sparse_wide` worlds up to 42 producers (the target; nothing larger is timed). The reading that
bears on branch (a): at fixed fanout E = 2 the cost of one orderer decision grows with slope 0.34
on producers (`obs` 0.52, ≈ √P), not the ≈ 1 of every stream rebuilding every producer's rows, so
the blow-up has not come back on the deployed path. Per cycle the slope is 1.24 (10.3 → 49.3 pod
ms from 12 to 42); the ≈ 2.2 above (12 → 120, `entity_planner/proportional`, local) is context only,
not like-for-like (different subject, range and host). No per-decision stage is superlinear on
fanout or consumers (max 0.54, the producer decision's `forward` on fanout; the orderer decision is
flat in fanout, 0.03). `obs` + `forward` are ≈ 80% of the wall, `complete_cycle` 1.5–3.5% (not
(b)). The remaining growth sits in branch (a)'s place, the orderer's observation. Read from stage
timers, not a profile. If economies above
42 return, profile the stream view first (eligible-only rows, the D2 refactor).

---

## 18. A family fails (or passes) the headroom check, and capacity cuts do not move it

**Problem (plain English):** the gate's headroom check (design D10) compares a world family's
median best-baseline fill rate with the 0.95 ceiling. When a family is too close to the ceiling,
the obvious retune is to give it less capacity. In EXP-0044 that did nothing: dense-12 stayed at
about 0.955 from 1.0× down to 0.8× capacity. The competing explanations call for different levers:
- capacity binds, but the cut was too small: probe deeper cuts;
- the shortfall is not capacity at all but **warm-up / edge loss**: orders placed while the
  supply chain fills, or still in flight at the horizon, expire (TTL 2). Change what the check
  measures, or the demand pressure, not the capacity.

**Discriminating check (pod, cheap):** replay the family's strongest baseline on every
development gate world and split the undelivered units into cycles 1–20 and 21–100. It spans
many worlds at the full horizon and gates a decision, so it runs on a pod (CLAUDE.md compute
rule), not locally. Do it as **one h = 100 run per world with a snapshot of ordered and fulfilled
units at cycle 20**. Do NOT subtract an h = 20 run from an h = 100 run: on shocked worlds each
randomized consumer's horizon-length schedule comes from one shared random stream, so later
consumers get different demand at the two horizons (post-hoc review of EXP-0044). The EXP-0044
scripts used that subtraction and are valid on calm worlds only. They are kept as a record,
not as the recipe: `experiments/EXP-0044-gate-calibration-12-42/retune/warmup_share.py <size>`
and `warmup_share_family.py <family> <size> <member>`, run from `tokenomics/` as
`../.venv/bin/python ../experiments/EXP-0044-gate-calibration-12-42/retune/<script>`.

**Outcome branches:**
- **(a) Most of the shortfall is in cycles 1–20, and the fill rate after cycle 20 is near 1.**
  Warm-up dominates. This is the case found on EXP-0044's calm dense worlds: dense-12 had 54%
  of its shortfall in cycles 1–20 and a 0.975 median fill after; dense-42 had 85% and 0.995.
  Capacity is not binding (demand ≈ 6% of top-layer throughput), so a mild capacity cut cannot
  help. Shocked worlds were not diagnosed (unmatched subtraction).
- **(b) The shortfall is spread over the whole episode and the late fill rate drops as capacity
  is cut.** Capacity binds; a capacity scale is the right lever. Find the size of the cut with
  `gate --mode probe`.

**Seen in.** EXP-0044 retune probe (task 10.3), `experiments/EXP-0044-gate-calibration-12-42/retune/`.

---

## 19. A random baseline beats every hand-written rule

**Problem (plain English):** a baseline that routes orders at random sets the hindsight baseline
on most episodes. It beats rules that look at capacity or prices. That usually means something
is wrong with the rules or with the measurement, not that randomness is good. The competing
explanations call for different fixes:
- (a) **packing**: the rules pile sub-orders on the same producers, and atomic auctions reject
  them. Fix the rule's load awareness;
- (b) **temporal variation**: what helps is changing the receiving producer over time, which a
  deterministic rotation can do. Fix the rule, and no stochastic policy is needed;
- (c) **rule defects**: lowest-index tie-break, rounding of small orders, routes to producers
  that cannot make a unit, slot overflow. Fix that defect;
- (d) **investment-fund channel**: random routing of producers' own purchases changes who gets
  investment;
- (e) **scoring artifact**: the random baseline is a mean of replicates and the rules are single
  runs;
- (f) **split penalty**: the rules split small orders, and a split order completes only if every
  part does.

**Discriminating checks (pod for the full grid; local for the trace):**
1. Full grid with diagnostic routers that change one thing each (EXP-0048 driver):
   `python -m tokenomics.eval.routing_audit --workers 16 --source-commit {SOURCE_COMMIT}
   --out-dir EXP-NNNN-title` on a cpu16 pod (≈ 4 vCPU-h on registry v2). Read `edge.csv`. A
   router *recovers the edge* in a size × regime cell when its equal-weight world-mean gain over
   the best deterministic roster member is at least 0.8 of random's. It recovers it in *most
   cells* at 2 of the 3 random-dominated cells.
2. (a) `proportional_load_aware` against `proportional`; rejection reasons
   (`rejected_bid_units_*`, `lost_units_*`) in `routing_metrics.csv`.
3. (b) `round_robin` and `random_whole` against `random_fixed_episode` (decorrelated and
   mostly whole, but fixed over time: the cleaner time-variation contrast); `round_robin`
   against `proportional_whole` (both whole, but `proportional_whole` also herds every orderer
   onto the argmax producer: check `herfindahl_mean`); the `random_scaled_s` sweep read with its
   split degree. A balanced fixed assignment is not in the router set, so alternation over time
   and the long-run balance of a fixed assignment are not separated.
4. (c) local single-seed trace,
   `openspec/changes/add-m3-development-audit/probes/trace_21.py --world <w> --router <r>`
   (tie decisions, rounding, `zero_throughput_route_share`, `overflow_orders`), plus
   `even_split_rotating` against `even_split`.
5. (d) `random_consumer_only` / `random_producer_only` against `blend_0.5`;
   `fund_share_herfindahl_episode` against 1/N.
6. (e) the `edge_r1` and `random_worst_beats_best_det` columns of `edge.csv` (R = 1 against
   R = 5). (f) the `split_2x2` rows of `edge.csv` (whole/split × deterministic/random at matched
   split degree) and `wasted_units_*`.

**Outcome branches:**
- **(b) confirmed** (`round_robin` recovers; fixed assignments, `random_fixed_episode` and
  `proportional_whole`, do not): variation of the receiver over time is the lever. A deterministic rotating rule is a roster v3 candidate (design D3, a user decision),
  and stochastic deployment is not needed for the edge.
- **(c) confirmed** (a fixed variant recovers): the rule is defective. Fix it under a new name
  through roster v3 (D3); never edit the frozen rule in place.
- **(a)**, **(d)** confirmed: change the rule's load awareness, or read the producer-purchase
  routing together with role attribution (PoC-C).
- **(e)** confirmed (R = 1 removes the edge): no rule change; document the averaging in the gate.
- **(f)** confirmed (at the same kind of variation, routing whole instead of split recovers
  most of the edge; `split_2x2` rows and the matched contrasts in the EXP's RESULT): a
  whole-order rule is a roster v3 candidate, and a learned residual must be able to route an
  order whole. (f) can combine with (b): read the contrasts with one factor held fixed, not only
  the single-factor pattern "whole recovers, split does not".

**Seen in EXP-0048** (`experiments/EXP-0048-random-routing-diagnosis/`): (b), (c) and (f)
confirmed, and they combine. `round_robin` (rotating, whole) recovered 4.72 / 2.51 / 1.62 of the
edge (12-shocked, 42-calm, 42-shocked; +52 to +125 units), and beat `random_fixed_episode` by
89–241 units; `proportional_whole` (whole, not rotating, herding) recovered 0.46 / −3.34 /
−0.73. `even_split_rotating` recovered 0.69 / 0.81 / 0.84, against `even_split`'s −3.74 /
−4.65 / −1.07; a random leftover gains most of the same units. Random variation helps; rotation
helps somewhat more. Routing whole instead of split at the same variation is worth 0.78–4.04 of the
edge. (a), (d) and (e) were ruled out.

**Seen in EXP-0049** (`experiments/EXP-0049-informed-routing-and-trained-trace/`, follow-up to
(b)): on registry v2 (every product has two eligible producers), three rules that read the
producers' observed spare capacity do not improve on blind rotation; fanout ≥ 3 is untested.
Check:
`routing_audit --plan exp0049` (adds `two_choice_spare`, `spare_weighted_whole`,
`spare_rotating_whole`, and the trained subjects, sha256-pinned checkpoints); compare each with
its blind counterpart (`random_whole`, `round_robin`) on units, `receiver_change_share_*` and
`herding_hhi`, and count how often spare binds
(`openspec/changes/add-m3-development-audit/probes/spare_33.py`). Outcome: spare rarely binds
(skip 0–2.7% of decisions; `lost_units_consumer_no_fit` ≈ 0 for every router), and following a
shared capacity signal keeps each orderer on the same producer over time (receiver change
0.17–0.30 for the argmax rule against 0.50 for blind random), losing units as TTL expiries.
Read `receiver_change_share_*`, not `herding_hhi`: receiver change tracks units in every cell,
per-cycle herding does not (`round_robin` herds at 0.89–0.90 on 12-producer worlds and wins).
The trained portable orderer varies receivers like `round_robin` (0.64–0.67) without sampling,
but splits 29–40% of consumer orders; it beats `random` and loses to `round_robin` on shocked
worlds. Caveat: at
fanout 2, "pick two, take the roomier" is an argmax; testing it needs worlds with fanout ≥ 3.

**Seen in EXP-0050** (`experiments/EXP-0050-routing-vs-fanout/`, the same routers on worlds with
2–14 possible makers per product; registry v2 has 2): the diagnosis at fanout 2 understates how
much routing matters. Check: `routing_audit --plan exp0050` and its `fanout_summary.csv` /
`routing_metrics.csv` (split degree, `wasted_units_consumer`, `lost_units_consumer_ttl`,
`lost_units_consumer_no_fit` per cell). Outcome: at 42 producers `round_robin` beats the best
hand-written rule by +116 / +150 units at fanout 2 and +335 / +421 at fanout 7; routers that
split lose more with more makers (losses are TTL expiries, no-fit ≈ 0): `random` splits more at
fanout 14 and falls 268–296 units below `round_robin`, and `random_whole` recovers it
(`even_split`'s fanout-7 collapse comes mostly from its lowest-index tie-break). The spare-capacity routers still lose to blind choice. The trained portable orderer splits
as much as the failing rules but its split orders complete, and it clearly leads at 42
producers with fanout 4 and 14.
Open: why its parts complete. Its distillation target is input-aware (log of
`makeable_qty_now`, capacity and inputs in stock; `proportional` weighs capacity only). Check:
the teacher as a router (split by `makeable_qty_now`), its whole-order version, and a trace of
expired reservations by producer input stock.

**Seen in EXP-0052** (`experiments/EXP-0052-headroom-atlas-confirm/`, the deciding check above,
pre-registered in EXP-0050 and design D12, read on the atlas confirm's 14 hard worlds with at least
4 makers per product: 4 at 12 producers, 10 at 42; `deciding_check.csv`). Outcome: **no branch
reaches 2/3.** `makeable_split` within the floor of the trained orderer (input-aware weighting is
the lever): 4 of 14. `makeable_weighted_whole` above `makeable_split` beyond the floor (splitting
still costs): 8 of 14, the nearest, and 7 of 10 at 42 producers (by up to 8,700 units; the split
by size was not pre-registered). `makeable_split` below the trained orderer (the scorer learned
more than its target): 2 of 14; at 42 producers it is the other way round on 7 of 10 (the teacher
target as a router beats the trained orderer by 409–3,286 units). Floors are 330–580 units, so the
"within" calls are low-powered (without 12-0435, a dead-bar artifact, entry 20: 3 / 8 / 2 of
13). The tracer split answers the open question in part. On consumer orders, the share of units
lost to expired reservations whose receiver's inputs could not cover the order is 0.88–0.91 for
`round_robin` / `random_whole` / `random`, 0.87–0.89 for the other roster rules, and 0.705
(`makeable_split`), 0.73 (trained orderer, `portable`), 0.77 (`makeable_weighted_whole`);
on investment orders 0.37 / 0.50–0.52 / 0.82 against 0.87–0.91 for the blind bar rules
(`deciding_check.csv` sums both sides). Input-aware routing, learned or hand-written, removes a
clear but partial share of the input-shortage cause of consumer expiries (≈ 16–18 points),
consistent with the trained orderer's split parts completing more often (not a causal test). What
it does not settle is whether splitting itself costs; the 42-producer evidence leans that way.

**Seen in EXP-0054** (`experiments/EXP-0054-role-attribution-mined/`, PoC-C; resolved by
EXP-0056 below: `joint`). On the 3 shocked, burst-demand 12-producer world-episodes of PoC-A's sample
(12-0060, 12-0111, 12-0344), the trained orderer with `entity_planner` trails whole-order
`round_robin` by 274 / 891 / 589 units (EXP-0053's rows; each above the one-episode floor
3σ_ep = 164.3), 72% of the portable stack's gap to the teacher stack. EXP-0053's trace columns
(trained orderer / `round_robin`) fit two branches and do not separate them: (f) split share of
consumer orders 0.36 / 0.23 / 0.26 against 0, `wasted_units_consumer` 190 / 428 / 345 (sum 963
of the 1,754); (b) `receiver_change_share_consumer` 0.83 / 0.46 / 0.55 against 0.94 / 0.71 /
0.68, `rejected_bid_units_consumer_displaced` 493 / 3,489 / 2,886 against 68 / 1,346 / 1,749.
Check (driver built in task 11.2, run as EXP-0056; design D13 pre-registers it):
`python -m tokenomics.eval.teacher_audit --poc split --reference <EXP-0053> --reference
<EXP-0054>`, a 2 × 2 over the same scorer on these 3 world-episodes (`entity_planner`, routing
tracer on): TR the trained orderer as is, TW its scores with each order whole to the argmax, RS
its split profile on `round_robin`'s receivers (largest part to `round_robin`'s pick), RR
`round_robin`; `random_whole` as reference. The forced-whole arm alone does not decide: it also
pins each stream to its argmax (lead receiver change 0 in the 11.2 dry run), and the tracer's
`receiver_change_share` compares receiver sets, which a split order keeps. The receiver rule has
two sides, read from each order's lead receiver (largest part): rotation over time,
`lead_receiver_change_share_*`, and spread across concurrent orders of a product,
`lead_concurrent_top_share_*` (the scorer tiles one score row over its slots, so its argmax
sends them all to one producer: 1.0 for TR and TW against 0.55 for `round_robin` in the dry
run). RS changes both sides; the columns say which one differs. Branches (`split_check.csv`; a
change recovers the gap RR − TR on a world when its gain from TR clears 164.3 and is ≥ 2/3 of
the gap; ≥ 2 of 3 worlds each): TW recovers it → (f), the whole-routing rule recovers the gap
(splitting under the scorer's rule is the cost at the rule level; TW also changes realized
rotation, so not shown to be the mechanism), and M4's orderer must be able to route whole (with
RS too → f+b); else RS does → (b), the receiver rule is the
lever (concurrent spread and / or rotation over time), M4's orderer must spread / rotate
receivers; else neither single change recovers it and only both together do → `joint`, M4's
orderer needs whole routing and spread receivers together (the interaction tells complements
from additive halves); else the worlds disagree → `neither`, diagnose world by world; the gap
does not clear the floor on 2 worlds → `no_gap`, EXP-0053's finding did not reproduce. The
factors are rules held by construction (TW keeps the scorer's receiver rule, RS its split rule);
realized rotation and splitting follow each arm's trajectory and are read from
`manipulation.csv` as how a change worked, never as a gate. Limits: a cause outside the two rule
changes is not detectable here; `joint` is the remainder (not proof of complements); the
receiver factor also covers which producers are picked, so (b) / `joint` do not pin spread or
rotation (design D13).

**Seen in EXP-0056** (`experiments/EXP-0056-split-vs-rotation/`, the check above; resolves the
EXP-0054 note). Outcome: **`joint` on 3 of 3 worlds** — (f) and (b) combine, neither alone is
the cause. Gap RR − TR 274 / 891 / 589 (reproduced exactly from EXP-0053). Whole routing at the
scorer's receivers, TW − TR, recovers −0.48 / 0.61 / 0.34 of it; the receiver rule at the
scorer's split, RS − TR, −0.02 / 0.23 / 0.09; neither ≥ 2/3 on any world. At the other level
each change is large: RR − RS 280 / 689 / 537, RR − TW 405 / 347 / 387 (all above the floor);
interaction +411 / +145 / +335 (above the floor on 0060, 0344), the complement pattern; but on
0060 TW also fails on producers' own purchases (investment rejection 0.56, mean capacity 194.7
against 227.9–242.3, the (d) channel), which RR − TW and the interaction absorb, so the clean
above-floor consumer-side evidence is 0344 alone.
`manipulation.csv`: RS keeps TR's split share (except 0060, 0.57 vs 0.36) and takes RR's
concurrent top share (0.54–0.75 vs TR 0.98–0.99) and lead change; TW keeps TR's concurrency
(0.99). Traces (descriptive): the scorer's single pick per product brings displaced bids and
expiries with inputs in stock, which its splits partly relieve; under rotation the splits
waste 260 / 310 / 508 units. Consequence (these 3 shocked burst 12-producer worlds, one
episode each): the cheapest rule changes that close the gap are whole orders plus
`round_robin`-like receivers together, so a learned orderer needs both abilities, route whole
and vary receivers. Which receiver property matters (spread across concurrent orders, rotation
over time, or *which* producers are picked, D13 limit (ii)) is open; both factors also change
how producers' own purchases are routed. The pre-registered `joint` branch text above ("whole routing and
spread receivers together") is narrowed by this result to "whole routing and varied receivers
(property open)". No new cause
registered: this is (f) + (b) combined, the case the (f) branch above already names.

**Seen across the atlas (EXP-0051 addendum, 2026-10-30)**: offline over 639 screen worlds, the trained orderer beats `round_robin` on only 13% (median −21%); its relative result falls with load (t −7.4) and, against the prediction, with makers per product, more so under load (log E × log ρ t −4.2). EXP-0050's wins sit in the very-light-load corner (ρ ≈ 0.06), where it ties. Consistent with the concentration mechanism of EXP-0056; association, not proof.

**Seen in EXP-0057** (`experiments/EXP-0057-decoder-check/`, M4 step 1, design D3 of
`add-m4-orderer-redesign`; follows the `joint` reading above). Question: is the trained orderer's
loss to whole-order `round_robin` in its fixed decode (softmax split, one score row tiled over
every order) rather than in its scores? Check: `python -m tokenomics.eval.decoder_check` (CLAUDE.md
"Decoder check") on the 23 loaded atlas v2 train worlds at 12 producers (14 at 42 reported):
TS = the same EXP-0012 scores, one producer drawn per order from softmax(score), the order
whole, against TR (as deployed), TW (argmax whole), MWWk (the scorer's target
`makeable_qty_now` as a keyed whole sampler with TS's draws), MWW and RR; read
`decoder_check.csv` (G_w = RR − TR, its floor, rec_w = (TS − TR) / G_w) and `fidelity.csv`.
Outcome: **`decoder_partial`**, the decode is most of the cause. 17 of 23 worlds have a gap
above the floor; TS recovers ≥ 2/3 of it on 11 (12 needed for `decoder`), median 0.70, pooled
0.70. The rest: ≈ 0.19 of the gap is the scores short of their own target (MWWk recovers 0.89;
TS within the floor of MWWk on 17 / 23, below on 6, above on none) and ≈ 0.11 is `round_robin`
over the target rule. Going whole by argmax (TW) recovers only 0.29 and is the only arm that
dies (4 episodes), so spreading concurrent orders across producers by sampling, not whole
routing alone, carries the recovery (concurrent top share TR 0.98, TW 0.99, TS 0.84, MWWk 0.73,
RR 0.63; descriptive). This narrows the `joint` reading for M4: "vary receivers" is delivered by
per-order sampling from the scores, and a choice decode recovers most of the gap without
retraining. At 42 producers the scores themselves fall short (`fidelity_loss`, 8 of 14 worlds),
reported only. No new cause registered: `decoder_partial` is a licensed reading, not a failure.

## 20. A world set has no headroom

**Problem (plain English):** on some worlds no better policy can be reached: every cheap policy
already delivers about as much as the world allows, or nothing beats the best simple rule by
more than the run-to-run noise. Training or mining on such worlds cannot show improvement,
however good the learner. Registry v2 looks like this (EXP-0047, EXP-0050: fills of 0.97–0.99 on
the 12-producer sparse f4 and dense cells). The question is where in the world space headroom
exists, and of which kind.

**Discriminating check:** the headroom atlas (`python -m tokenomics.eval.atlas`, design D12,
ADR-0057). `--mode screen` plays a world-space sample with the blind and hand-written arms (the
*atlas bar*: the best of them) and the reach arms (`makeable_split`, `makeable_weighted_whole`,
the trained orderer); per world-episode it computes the restored bounds B2 (a demand cap) and
B_base (the base-capacity ceiling). `--mode confirm` replays the selected worlds on fresh seeds.
Per world: gain = best reach − bar from paired episodes; ceiling C = max(min(B2, B_base), best
played arm); room = (C − bar) / C; noise floor = max(3 × SE from spreads pooled per size ×
choice, 0.01 × bar) (2 × SE in the screen, from EXP-0050's spreads). Read `worlds.csv` classes
per size × choice × pattern (and `coverage.csv` for where the sample is thin):
```
python -m tokenomics.eval.atlas --mode screen --exp0050-episodes <EXP-0050 episodes.csv> \
  --prod-ckpt P.pt --orderer-ckpt O.pt --workers 16 --source-commit {SOURCE_COMMIT} --out-dir EXP-NNNN-title
python -m tokenomics.eval.atlas --mode confirm --screen-dir <screen EXP dir> \
  --prod-ckpt P.pt --orderer-ckpt O.pt --workers 16 --source-commit {SOURCE_COMMIT} --out-dir EXP-NNNN-title
```
A row above B2 is a bug (run invalid, naming world, episode and arm), never headroom.

**Outcome branches:**
- **saturated** (bar fills ≥ 0.95 of consumer orders, or reaches 0.97 of C): nothing to gain;
  filter these worlds out of mining and of any acceptance set that should measure improvement;
- **flat** (no reach arm beats the bar beyond the floor, and room < 0.10): no lever was found
  cheaply; leave the region unless a new reach arm or a cause says otherwise;
- **open** (room ≥ 0.10, not hard): the ceiling leaves room no cheap arm reached; send these to
  the teacher sample (PoC-A). B_base is not guaranteed, so check the count of arms above it;
- **hard** (gain above the floor and positive in every episode and replicate): a better policy
  is reachable and measured; mine and train here;
- **collapse** has two meanings (task 5.3), told apart by `worlds.csv` `argmax_died`:
  (i) every arm dies before cycle 50 in every episode (`argmax_died` may be false): a
  world-design problem, not headroom; (ii) confirm only: the fixed bar or reach arm dies in some
  episode or replicate while other arms may deliver normally (`argmax_died` true): the
  headroom reading against the cheap reference arms is unreliable on that world, which is
  excluded from hard / open (the teacher sample) on purpose, not because the economy cannot
  run. Read (ii) worlds as fragile, not empty.

**Seen in:** EXP-0051 (screen, provisional classes, run commit 92f3177): the branch depends on the region. Saturated only in the low-tightness, small-order corner where registry v2 and the EXP-0050 family worlds sit (10 of 512 worlds at 12 producers by fill, all ρ ≤ 0.23; the 12-f4 and three 42-producer anchors) plus 11 over-demanded worlds by the ceiling; elsewhere labelled hard (213 at 12, 68 at 42; mostly by `makeable_weighted_whole`, at lower ρ and, at 42, wide choice) or open (274 / 58; high ρ, bar fill ≈ 0.4). The hard labels are an upper bound: the screen's floor borrowed EXP-0050's spreads, 18–35× too small on these worlds (entry 21); with the screen's own replicate spread 63–71 / 34 stay hard. EXP-0052 (confirm, task 5.2, run commit 9d44220): on fresh seeds with its own pooled spreads (3 × SE) the selected worlds read **hard** 4 of 64 at 12 producers and 10 of 32 at 42, every other one **open**; none saturated, flat or collapsed. Hard holds at 42 producers with wide choice (9 of 14 f14 worlds, 1 dense; none at f2/f4/f7; median +16% of the bar, won by input-aware routing); at 12 only two exact cyclic worlds and one marginal world (12-0435 is an artifact: its fixed bar arm dies at cycle 4 while other blind arms survive). The count is D12's pre-registered one but depends on the estimator: across eight spread estimates (entry 21) it is 2–12 at 12 and 5–17 at 42. Open worlds: bar fill ≈ 0.46, room ≈ 0.5 under B_lp ≈ B_lp_base ≈ demand, a ceiling that ignores input lead time, the fund and inventory (EXP-0051 addendum), so their reachable room is unproven. Frozen as atlas v1 (`atlas_v1.json`). **Rule gap seen in EXP-0052** (12-0435): confirm fixes the bar arm from the screen; when that arm dies on fresh seeds (here `random_whole` at cycle 4 in all 4 runs, bar 0) while other blind arms survive (470–790 units), the world reads hard (gain +874, room 1.00) although against the best blind arm on the same runs (+218) it is not. Collapse needs every arm dead and nothing checks a dead fixed bar arm. Check: compare the fixed bar arm's units and deaths with the best blind arm per world (`exp0052_check.py` sensitivity "free bar"); branch: if the fixed arm died, report the world as unresolved rather than hard (a code task, not done here). The world stays hard in `atlas_v1.json`; PoC-A's 12-producer train sample has only it and 12-0348 as hard worlds. **Resolved by task 5.3:** confirm's dead-arm rule classes a world collapse when its fixed bar or reach arm dies in any episode or replicate (`worlds.csv` `argmax_died`); applied offline to EXP-0052 with the robust floor of entry 21 (atlas v2, `EXP-0052/reclassified/`), it makes 6 worlds collapse (12-0435, 0140, 0312, 0423; 42-0045, 0051) and the counts read hard 11 / open 49 / collapse 4 at 12 producers and hard 13 / open 17 / collapse 2 at 42; PoC-A's 12-producer train sample gets 4 hard worlds (0060, 0176, 0005, 0348) plus 8 open.

## 21. A noise floor borrowed from another world population

**Problem (plain English):** a run that cannot measure its own chance variation (one episode per
world, a stochastic policy played once) borrows a spread from an earlier run. If the earlier run
played a different kind of world, the borrowed spread can be far too small (or large), and the
"beats the bar by more than noise" call then counts noise as a gain. Seen when the atlas screen
took EXP-0050's spreads, measured on easy-corner worlds that fill 97%+ of orders, for worlds
that fill 40–60%.

**Discriminating check:** find any replicated arm the run itself played and compare its pooled
within-episode SD with the borrowed spread, per stratum. In the atlas screen `random_whole` runs
R = 2 on every world: `python3 openspec/changes/add-m3-development-audit/probes/exp0051_check.py
<EXP dir> --exp0050 <EXP-0050 episodes.csv>` prints "screen's own sigma_rep" against the
provisional σ_rep, and the hard count recomputed with it (absolute and relative × bar, at 2 and
3 × SE).

**Outcome branches:**
- **own spread ≈ borrowed** (within about 2×): the borrowed floor holds; read the classes;
- **own spread ≫ borrowed**: the borrowed-floor classes are an upper bound (hard) / lower bound
  (open, flat); report the recount with the run's own spread, keep the run (the selection may
  still be useful), and let a stage with its own replicated spread decide (atlas confirm pools
  σ_ep and σ_rep from its own episodes);
- **no replicated arm in the run**: the floor is unverifiable; say so and do not quote hard
  counts as measured.

**Seen in:** EXP-0051 (screen): σ_rep 46–77 units at 12 producers and 156–343 at 42 against the
borrowed 2.6 and 10–21 (18–35×); hard 213 → 63–71 at 12, 68 → 34 at 42 at 2 × SE. σ_ep (episode
to episode) is not measurable in the screen.
EXP-0052 (confirm, the "own spread decides" branch): pooled from its own replicated episodes, σ_ep
= 164 units at 12 producers and 156 at 42 (EXP-0050: 6–14 and 6–37), σ_rep = 90–131 and 315 (EXP-0050:
2.6 and 10–21); median floor 397 / 577 against the screen's 14 / 76; 4 of 48 and 10 of 24 selected
hard worlds stay hard (D12's pooled estimator). A second form of the same problem showed inside the
confirm: both of its own pooled spreads are concentrated in a few worlds. 5 worlds give 89% / 72%
of the σ_ep sum of squares (gains that swing by hundreds of units between episodes; median
episode-to-episode change 52 / 134 units) and 69% / 87% of the σ_rep sum of squares; at 42
producers the floor is mostly σ_rep (σ_rep²/2 ≈ 49,600 vs σ_ep² ≈ 24,200), and its largest term
is a death: one `random` bar replicate on 42-0045 dies at cycle 17–23 while the other delivers
≈ 1,900 units. Check: the "sensitivity" section of
`openspec/changes/add-m3-development-audit/probes/exp0052_check.py` (pools without the 5 largest
σ_ep / σ_rep worlds or both, without deaths, relative to the bar, median-based, bar re-chosen);
hard counts 2–12 at 12 and 5–17 at 42 at 3 × SE (12 / 17 with both outlier sets out of the
pools). A spread pooled in absolute units over worlds whose bars range from a few hundred to
16,400 units, with deaths in random replicates, is a lower-quality floor than per-class, relative
or robust pooling; later reads should pre-register one of those.
**Resolution (task 5.3):** the confirm now pools the normal-consistent median absolute
within-group residual (`atlas.mad_sigma`, design D12 "spread estimator"; 50% breakdown point, so a
minority of heavy-tailed worlds cannot set a stratum's floor), with the pooled SD reported beside
it (`sd_ep`, `sd_rep`); chosen on that property after these counts were known (stated in D12 and
EXP-0052's addendum). On EXP-0052: σ_ep 55 / 141, σ_rep 41–73 / 122, median floor 145 / 349 (was
397 / 577). Check for the residual risk (a world noisier than its stratum's median gets too low a
floor): `exp0052_check.py ... --reclassified <dir>` prints each hard world's own episode spread
against σ_ep; at 12 producers all ≤ 1.1×, at 42 three hard worlds exceed 2× (0066, 0076, 0098).

---

## 22. A rollout on a fork advances the live episode (traced env)

**Problem (plain English):** a lookahead search plays copies ("forks") of the running game
forward to score its choices. The routing tracer records each cycle by replacing the game's
end-of-cycle step with its own function, and that function remembers the *original* game. Python's
deep copy does not copy functions, so every fork keeps calling the original game's end-of-cycle
step: playing a fork forward finishes cycles of the live episode. Sometimes this crashes at once
(`WrongStateError` inside a rollout, seen in task 6.2's first teacher dry run); at other stop
points it silently skips an agent's action in the live episode and moves it to the next cycle
(the 6.2 reviewer's repro: a fork taken at the last agent's turn of cycle 2 advanced the live env
to cycle 3 before raising). The same applies to anything that deep-copies the system and runs it,
e.g. the ADR-0056 history recorder's stripped copies.

**Discriminating check (local):** on the env the search runs on,
`"complete_cycle" in vars(env.system)` (an instance hook is present), or after
`fork = copy.deepcopy(env)`, `fork.system.complete_cycle is env.system.complete_cycle`.
`bounded_rollout_orderer.assert_forkable` runs the first check at every search call and refuses
the env (test `test_teacher_audit::test_traced_env_refused`).

**Outcome branches:**
- **hook present on a searched / forked env**: the run's search results are invalid; rerun the
  search untraced (the teacher audit's `floor` / `d2` / `ub` episodes run without the tracer, so
  their `trace_*` cells are empty);
- **no hook**: forks are independent of the live episode; look elsewhere.

**Seen in:** task 6.2 (teacher audit dry run, `ws-atlas-v1-12-0060`). Not in any recorded result:
no deepcopy user (`env/future_fork`, `env/shock_posterior`, `eval/bounded_rollout_orderer`,
`eval/orderer_oracle`, `train/orderer_improve`; `eval/registry` copies configs,
`train/producer_scorer` a view) is on the routing_audit / atlas / gate job paths, which trace
but never fork; traced and untraced episodes give identical `episode_stats`
(dev-sparse_wide-12-shocked-00 / -calm-00, horizon 12), and a horizon-100 rerun of
ws-atlas-v1-12-0060 seed 1295251592 reproduces EXP-0052 (`round_robin` 2,429, trained 2,155,
`makeable_weighted_whole` 2,609 / 2,648; reviewer check). EXP-0048–0052 are unaffected.

---

## 23. A clairvoyant search scores below the same search on posterior forks

**Problem (plain English):** the teacher audit's `ub` arm runs the teacher's lookahead search
with the true future (the real pending shocks and demand) as its only scenario. It is meant as an
upper reference: with perfect information the same search should do at least as well as with
guessed futures (`d2`, ADR-0056 posterior forks). In EXP-0053 it did worse on all 5 worlds where
it ran (1–99 consumer units below `d2`). Read naively, that says foresight is worth nothing and
better forks cannot help. The competing explanations call for different responses:
- a fork defect: the clairvoyant fork does not actually carry the true future (wrong demand or
  shock stream), so `ub` is searching a wrong world. Fix the fork;
- a structural effect: the search scores each candidate by the consumer units it adds inside a
  short window (depth 2 cycles, then the floor), and a single exact scenario often shows exactly
  zero gain there for every candidate, so the search keeps the floor (`deterministic_zero`),
  while posterior forks show small one-sided gains for weakly better actions in a few futures and
  the confidence test accepts them; those actions pay off beyond the window. Then `ub` is not an
  upper bound for this search, the fork-limited reading is not determinable, and the fix (if
  one is wanted) is a different objective or reference, not the forks.

**Discriminating check (local, minutes):** from the run's `teacher_decisions.csv`, (1) per
world, the `deterministic_zero` share of searched streams for `ub` and `d2`; (2) the first
decision where the two arms differ (same cycle and agent), and its resolution in each; (3) a
one-decision repro at that point: a `ClairvoyantSource` fork played to the episode end must have
the recorded episode's demand and shock digests, and the `d2` per-scenario gains at that decision
show how the confidence test passed.

**Outcome branches:**
- **clairvoyant fork digests differ from the episode's**: fork defect; `ub` results are invalid,
  fix the scenario source and rerun `ub`;
- **digests match, `ub`'s `deterministic_zero` share is higher on every world and the first
  divergence is `ub` keeping the floor by `deterministic_zero` where `d2` overrides**: structural
  window / tie effect; report `ub` as not an upper bound, D5's fork-limited reading as
  not determinable, and make no claim about forks from it. A meaningful clairvoyant reference
  needs a longer window or a non-myopic score (a design change, not a fix);
- **digests match but the shares are equal and the divergence is elsewhere**: neither; look at
  the confidence rule's parameters (z, minimum expected gain) and candidate dedup.

**Seen in:** EXP-0053 (task 7.1, review concern #358). Digests match at 0060 cycle 2
(`41b0057e66b5` / `c961073d1524`); `deterministic_zero` share `ub` vs `d2`: 0060 70.0 / 66.9%,
0111 82.5 / 81.3, 0308 89.0 / 86.0, 0344 74.2 / 68.9, 0392 79.7 / 78.8; first override
divergences 0060 cycle 2, 0308 cycle 8, 0392 cycle 8, each `ub` `deterministic_zero` against a
`d2` override (0060: nonzero `d2` gains in 3 of 16 posterior futures, mean 0.56 units, none
negative). Outcome: structural; EXP-0053 records `ub` as no upper bound.

---

## 24. Whole routing loses orders that do not fit: choice or split?

**Problem (plain English):** an orderer that sends every order whole to one producer loses
orders whose whole bundle does not fit the chosen producer's remaining capacity (the bid is
rejected `no_fit`). A splitting orderer loses far fewer that way (EXP-0057, consumer units per
episode at 12 / 42 producers: whole TS ≈ 252 / 901 and MWWk ≈ 306 / 847, against 88 / 98 for the
splitting trained orderer). Read naively, that says a
whole-only orderer has a built-in ceiling and must learn to split. The competing explanations
call for different responses:
- **choice**: another eligible producer had room for the whole order; a better whole choice
  fixes it (train the chooser, no split needed);
- **split**: no single producer had room, but the eligible producers together did; only a split
  saves it (a split rule / split action is needed);
- **unfillable**: not even all eligible producers together had the capacity that cycle; neither
  fixes it (the loss is load, not routing).

**Discriminating check (pod for the full sample; local for 1–2 world-episodes):**
`python -m tokenomics.eval.split_need` (task 4.5) replays the whole arms on their reference
world-episodes with a read-only observer and classifies every unit lost to `no_fit` at its
order's last bid's auction. Read:
- the **joint** count (the yardstick: a cycle's lost bids claim the leftovers once, in
  descending price order), never the per-order count alone, which lets every lost order reuse
  the same spare units and overstates both choice and split on overloaded worlds;
- the split-needed share of filled consumer units, pooled per size over every world-episode
  and replicate, after the **completion correction** (× the run's completed / accepted consumer
  bid units: an accepted bid is not yet a fill);
- the sample must hold the loss: check what fraction of the reference arm's `no_fit` loss the
  sampled world-episodes carry before reading anything (task 4.4's first pass held 13.7% /
  0.1% and could not answer). Validity: rows neutral against the reference, classes summing to
  the traced `no_fit` loss in every row (exit 2 otherwise).

**Outcome branches:**
- **corrected split-needed share ≥ the pre-registered line (5%) at some size**: splitting is
  needed there; bring a rule-gated split design to the user before training a whole-only
  policy on that size;
- **below the line, choice-fixable ≫ split-needed**: whole routing suffices; the loss is the
  chooser's, so train / improve the whole choice;
- **below the line, mostly unfillable**: whole routing suffices and the loss is capacity, not
  routing; neither a better choice nor a split recovers it in that cycle (look at producers /
  investment if it matters);
- **per-world outliers above the line while the pooled share is below**: record them; they
  do not decide under the pooled rule, but name them if a later per-world gap appears there.

**Seen in:** EXP-0066 (task 4.6; task 4.4 the first, unrepresentative pass). MWWk corrected
split-needed share 0.55% (12) / 1.07% (42), uncorrected joint 1.95% / 3.42%, TS 0.35% / 0.65%;
`no_fit` loss classes (joint, MWWk) 12: choice 26% / split 13% / unfillable 60%, 42: 32% / 24% /
44%. Outliers: 12-0230 (16.0%) and 42-0076 (13.4%). Joint vs per-order on 12-0352 MWWk r0:
split-needed 103 vs 865, choice-fixable 398 vs 1,935, unfillable 3,072 vs 773. Outcome:
`whole_suffices` (mostly unfillable, choice > split); step 2 stays whole-only.

---

## 25. An ES probe finds no gradient signal (`no_signal`)

_Status (2026-11-02): **heterogeneous by the registered statistic, not robust to the reference
estimate**.
- Check 1 (task 6.1a) excluded disqualification as the cause.
- Check 3 (task 6.1b, EXP-0068, the registered one-sided rule) puts A1's minibatch pair
  differences above draw noise (median ratio 1.76 > 1). With the cross-minibatch sign
  disagreement, that reads heterogeneous.
  - The 1.76 rests on a 4-df reference: A0's minibatch-mean spread over 5 replicates.
  - The same reference estimated from the per-world-episode spreads (24 df) is about twice as
    large, and against it the same rule reads inconclusive (A1 0.85, A2 0.94).
  - So flat at σ is not excluded (review round 1 of 6.1b).
- Check 2 (EXP-0068) also shows the relative rule firing on draw noise alone on 5 of the 12
  world-episodes.
- **Response tested (2026-11-03, EXP-0069, pre-registration v2):** minibatch 24, the noise
  margin, and a larger-step arm A1-S2 (2σ). A1 reads `weak` (0.222) and A1-S2 0.440. The
  registered step table reads **`heterogeneity`**: minibatch 24 suffices, step σ. The caveats
  are in the evidence below._

**Problem (plain English):** before an ES run, the gradient-signal probe (design D7,
`order_es --mode probe`) scores the same perturbation pairs on two disjoint minibatches. The two
gradient estimates point in unrelated directions: the cosine is < 0.1, or undefined because one
estimate is exactly zero. A no-signal probe does not by itself say the policy cannot be
improved. The competing explanations call for different responses:
- **rank flattening by disqualification**: under the relative rule (D6), a member whose episode
  runs down, starves a consumer or dies where A0 does not takes the worst rank. If most members
  trip the rule, most ranks tie and the estimate rests on a few members, or is zero when all tie.
  If the rule fires on keyed-draw noise alone, as near-threshold run-down / starvation flags
  would, the probe measures the rule, not the landscape;
- **flat landscape at the probe's step**: the perturbation (σ = 0.05 on normalised features)
  changes outcomes no more than draw noise does, so the fitness differences carry no direction;
- **world heterogeneity**: each minibatch of 6 world-episodes has its own direction, which the
  other does not share. More world-episodes per estimate would be needed (D7's `weak` remedy,
  minibatch 24, is registered only for 0.1 ≤ cosine < 0.3).

**Discriminating checks (local and offline first, then pod):**
1. **local, offline**: recompute both cosines from the recorded `probe_fitness.csv` with
   disqualification off (centered ranks of the raw fitness), using `order_es`'s estimate code and
   the recorded noise stream. If A1 then reaches ≥ 0.3, disqualification caused the no-signal.
2. **pod, small**: the rule's noise floor. Play A0 at a second replicate key on the probe's 12
   world-episodes and apply the relative rule to A0(r1) against A0(r0). A high self-
   disqualification rate means the rule fires on draw noise.
3. **local, offline**: for each pair, |f(+i) − f(−i)| against A0's replicate spread on the same
   world-episode. **The reading is one-sided** (registered 2026-11-02, before 6.1b's data):
   - The reference, √2 × A0's re-keyed replicate SD, is the noise of a difference between two
     independently keyed episodes. A pair's two members share one key (CRN), so their
     difference is usually less noisy than that.
   - **Ratio |d| / reference > 1 means the pair difference is above draw noise.** If those
     differences also disagree in sign across minibatches, that means heterogeneity.
   - **A ratio ≤ 1 is inconclusive.** It does not show a flat landscape, because the reference
     can overstate a pair's noise.
   - **How the pairs add up (the deciding statistic, registered before 6.1b's data):** the
     **minibatch level** (what the probe's estimate uses), **arm A1** (the probe reads on A1),
     **median ratio** over its 24 pair differences (12 pairs × 2 minibatches) in `check3.json`
     `summary["minibatch/A1"]`.
     - **Median > 1 → "above noise".** With 6.1a's cross-minibatch sign agreement at chance
       (5 / 12), that reads **heterogeneous**.
     - **Median ≤ 1 → inconclusive.**
     - The world-episode level, A2, and the shares above 1× / 2× are reported only.
   - **Lesson (review round 1 of 6.1b; for any future use of this check):**
     - Estimate the minibatch-level reference from the per-world-episode re-keying SDs:
       √(Σ_w SD_w²) / n_w, valid because each world-episode has its own draw key, with n_w × K
       degrees of freedom.
     - Do not estimate it from the minibatch means' own replicate SD (K degrees of freedom).
     - With K = 4 the latter can come out at half its value, which doubles the ratio.
   - Ruling flatness *in* needs a two-sided reference: the spread of d itself across keys (the
     same pairs played at r1..rK). That is extra pair jobs and the supervisor's call; it is not
     part of 6.1b as specified.

**Outcome branches:**
- **disqualification-driven** (check 1 recovers signal; check 2 shows a high self-rate): the
  relative rule, not the policy class, blocks the gradient. A rule redesign changes a registered
  read and goes to the user; the frozen pre-registration is not edited silently;
- **flat at σ** (check 1 still < 0.1, pair differences within noise): a step-size /
  parameterisation question for the design, before any pilot. Under the one-sided check 3,
  "within noise" is only established by the two-sided reference (d's own spread across keys);
  ratios ≤ 1 against the re-keyed A0 reference leave this branch open, not confirmed;
- **heterogeneous** (pair differences above noise but disagreeing across minibatches): a
  minibatch-size / sampling question. Re-probe with a larger minibatch only with the user's or
  supervisor's approval, since `weak`'s remedy is registered for a different band.

**Evidence (EXP-0058, task 6.1; checks from task 6.1a, notes/6.1a.md):**
- A1 cosine −0.070; A2 undefined (estimate norm 0.0 in minibatch 1).
- 37 of 48 A1 and 42 of 48 A2 member-minibatch scores were disqualified, mostly run-down and
  starvation, on 6 of 12 world-episodes (minibatch 1: 12-0005, 12-0014, 12-0139; minibatch 2:
  12-0000, 12-0044, 12-0155). All 24 A2 members were disqualified in minibatch 1.
- The paired / unpaired variance ratios are 0.046 / 0.014: CRN pairing works.
- Task 5.2's horizon-12 dry run already disqualified 4 of 6 members in generation 1.
- **Check 1 (6.1a, offline, `order_es`'s own `rank_and_estimate` / `probe_noise`):**
  - the recorded rule reproduces A1 −0.0696;
  - **with disqualification off, A1 0.032 and A2 −0.132**: still < 0.1, so no signal recovers;
  - **the disqualification-driven branch is excluded as the cause.**
- **Check 3's data side (6.1a):**
  - pair differences |f(+i) − f(−i)| (minibatch means) are 0.023–0.037 of the bar on average;
  - their signs agree across the two minibatches on 5 / 12 (A1) and 6 / 12 (A2) pairs, with
    Pearson −0.13 / −0.14, i.e. no shared direction;
  - perturbations do change trajectories: 0–2 of 24 members reproduce A0's units on any
    world-episode under the same key.
  - **Not completable:** A0 was played only at replicate 0 on the probe's world-episodes, so
    there is no replicate spread to compare against. Task 6.1b supplies it (A0 at further keys).
- **Knife-edge flags (6.1a):**
  - on the run-down worlds 12-0005 / 12-0139 / 12-0044 A0 clears X by only 0.0008 / 0.0032 /
    0.0036 (12-0000: 0.032);
  - on 12-0014 / 12-0044 A0's later-flagged consumers clear Y by 0.025–0.038;
  - flagged members fall below by a median of 0.011–0.037.
- **Checks 2 and 3 (task 6.1b, EXP-0068, `order_es --mode noise-floor`).** A0 at keys r0..r4 on
  the probe's 12 world-episodes; r0 reproduces the bar on 12 / 12; 0 contract failures;
  `--recompute` MATCH.
  - **Check 3:** A1's minibatch median ratio |d| / (√2 × A0's re-keying SD) is **1.759** (A2
    1.924). 75% of A1's pairs are above 1 and 50% above 2.
    - A0's minibatch-mean SD is 0.0084 / 0.0065, against a median |d| of 0.019.
    - World-episode level, reported only: medians 0.68 / 0.81.
    - **By the registered rule: above noise, so heterogeneous.**
    - **Sensitivity (reported only; the registered reading stands).**
      - The minibatch reference from the per-world-episode SDs, √(Σ SD_w²) / 6 with 24 df, is
        0.0180 / 0.0129, against the driver's 4-df 0.0084 / 0.0065.
      - Against it the median ratios are **A1 0.846 / A2 0.938** (46% of pairs above 1):
        inconclusive.
      - Within a minibatch, the six per-world d add up barely more coherently than noise:
        |mean d| ÷ (rms / √6) has median 0.93 (A1) / 0.86 (A2), against ≈ 0.76 (median) / 0.83
        (mean) for pure noise.
      - So the 1.76 comes mostly from the low 4-df reference, not from a coherent effect. Whether
        the perturbations move outcomes above draw noise, i.e. heterogeneous vs flat at σ, is
        open.
  - **Check 2:** a re-keyed A0 is self-disqualified on **16 / 48 (33%)** episodes (12 run-down,
    5 starvation). They fall on the 5 world-episodes where members drew run-down or starvation flags:
    12-0005 4 / 4, 12-0139 3 / 4, 12-0000 3 / 4, 12-0014 3 / 4, 12-0044 3 / 4. The sixth
    world-episode with member flags, 12-0155, where the members died, shows none, and so does
    every other world-episode (12-0002 included).
    - The relative rule fires on draw noise on those worlds. This is a separate finding from the
      `no_signal` cause, which check 1 settled.

- **Re-probe under pre-registration v2 (task 6.1e, EXP-0069).** Minibatch 24 from the recorded
  stream (48 worlds), the noise margin (run-down 0.0961, starvation 0.1169), and A1-S2 = A1 at
  2σ on the same ε / minibatches / keys. 3,456 jobs; 0 contract failures; the reading recomputes
  from `probe_fitness.csv`.
  - **Cosines:** A1 **0.222** (`weak`), A1-S2 **0.440**, A2 −0.407 (→ R = 2). Variance ratios
    0.014–0.036.
  - **Step table:** both ≥ 0.1 → **`heterogeneity`**. By the registered rule the 6-world-episode
    batch size was the issue.
  - **Reported, never reading-changing:**
    - With disqualification off, A1 reads 0.058 and A1-S2 0.490. So A1's direction leans on
      the ranking, and A1-S2's does not.
    - Even with the margin, 28 / 48 A1 member scores are flagged (A2 28, A1-S2 29), mostly
      starvation on 12-0055, atlas 12-0361, 12-0014 and 12-0045. The v1 rule would flag all 48
      in every arm.
    - A1-S2 at about twice A1's cosine also fits partial flatness at σ. The registered table
      does not grade it.

**Evidence (EXP-0081, M5 task 4.2, producer residual on rf3; 2026-11-05):**
- The registered reading was undefined: all 24 members were disqualified on minibatch B in both σ arms, so the
  estimate norm was 0. Minibatch A had 3 / 24 and 8 / 24 disqualified. The step reading was `no_signal`.
- **Check 1 (rule off):** cosine **0.840** at σ and **0.902** at 2σ, so the signal is recovered.
- **Check 2 (self-rate):** from EXP-0080's r1–r4 re-keys, no pod needed.
  - rf3 at θ = 0 is disqualified as a member on minibatch B **4 / 4**, and on A 0 / 4.
  - Per episode on B: rf3 12.5%, members 10.1%.
  - The flags come from knife-edge world-episodes (starvation on train 12-0044 and 12-0007 at 4 / 4, and on
    12-0013 at 2 / 4). The per-episode 4.69% calibration does not bound the per-member rate under "any episode
    flags".
  - Real but non-directional deaths: on 12-0016, 24 / 48 members die (rf3 re-keys 0 / 4).
- **Branch: disqualification-driven.** A rule redesign goes to the user as a new pre-registration version.

**Evidence (EXP-0082, v3 flag-count rule; offline re-score of EXP-0081's rows; 2026-11-05):**
- `no_signal`: S −0.670, S2 −0.748. Disqualified on B: 12 / 13 members, all deaths.
- **Split:**
  - flags only: 0.840 / 0.836 (0 disqualified on B);
  - deaths only: −0.670 / −0.799.
- 11 of S's 12 deaths are on train 12-0016, where rf3 lives at all 5 keys. The deaths cost about −5% units, so
  they are presumably late.
- **New branch, death-driven:** the units direction tips one knife-edge world into system death. That is a real
  side effect, not draw noise. The response goes to the user as a new pre-registration version.

**Evidence (EXP-0083, v4 penalised death P = B_we; offline re-score of EXP-0081's rows; 2026-11-05):**
- `no_signal`: S −0.239, S2 −0.161. 0 disqualified on B.
- **Scale:** one penalised death moves a member's minibatch mean by 0.042, against a member fitness SD on B of
  0.020 / 0.033. So the 12-0016 deaths still sort B.
- **Post-hoc sweep of P = p · B_we** (reported only, never a basis for P): p 0 / 0.1 / 0.25 / 0.5 / 1 gives
  S 0.840 / 0.803 / 0.788 / 0.517 / −0.239.
- **Branch: the death penalty is too large for the probe's step.** The penalty size goes to the user as a new
  pre-registration version, with an independent justification.

**Evidence (task 4.2e, death diagnostic; add-m5 notes/4.2e.md; 2026-11-05):** the EXP-0081–0083 deaths on
train 12-0016 / 12-0004 are entry 29's **upgrade trap**, not draw noise and not a residual-only effect.
- rf3 is itself trapped on 12-0016 and dies at cycle 115 at horizon 200.
- The members reach the trap earlier, mainly through θ_e (more downstream expansions, which load the single
  effective tier-0 maker).
- Vetoing unsustainable upgrades prevents every death and roughly doubles rf3's units on both worlds.
- So the probe's death clause was measuring the base's flaw. The response is a base rule (entry 29), the
  user's decision; the scoring is unchanged.

**Resolution (EXP-0086, v6 on the final producer k5_rf5, 2026-11-05):** a fresh probe reads **`signal`**, cosine
0.967 (σ) / 0.947 (2σ), with 0 member deaths and ≤ 2 / 24 disqualified per minibatch. The `no_signal` readings
of EXP-0081..0083 were caused by the base's upgrade trap (entry 29, fixed in rf4 / rf5) and the any-episode
rule (fixed by v3's flag-count rule), not by the landscape.

## 26. A pod bills idle while a local step runs between two pod steps

**Problem (plain English):** a run split into two steps on one pod (e.g. bar, then probe) puts a
local step in between, such as reading the pulled output to check it. On the small shared local
box that step can stall for many minutes while the pod sits idle and keeps billing (DIAGNOSTICS
9: an oversubscribed box). In EXP-0058 a two-second file read took ≈ 14 minutes at load 8.8. The
pod reached its hard stop before the second step could start, and the second step needed its own
pod (≈ 6.04 vCPU-h billed for ≈ 5 minutes of bar work).

**Check (before launch, local):** list every step of the plan between pod steps. Any step that
runs on the local machine while a pod is up (a check, a staging copy, a review) is the problem.
Also check how `/workspace` survives a stop: `run_pod_training.py --volume-size` defaults to 0,
which puts it on the container disk, and RunPod clears that when a pod stops.

**Outcome branches:**
- **the check can run on the pod**: chain it into the first step's command, or run it over SSH
  on the pod (it needs only the run's own files), so no local step sits between pod steps;
- **the check must be local** (human judgement, other files): end the first pod after the pull,
  and give the second step its own fresh pod with the pulled output staged. This costs one more
  short setup (≈ 1 min on EXP-0058's pods) instead of idle billing;
- **the steps must share state across a stop**: request a persistent volume (`--volume-size`)
  or keep the pod running (`--no-stop`), and still run no local step while it bills.

**Evidence:** EXP-0058 (task 6.1). The bar pod `fu1pfac93s95su` ran the bar 13:18–13:23, then
idled from 13:24 to 13:38 during a local check, and was deleted at its stop. The larger shape
halved the stop window: a 6.0 vCPU-h stop is 22.5 minutes of pod life on 16 vCPU against 45 on
cpu8, so the same 14-minute stall would probably have fit on a cpu8 pod. A wall-clock stop
shrinks with the vCPU count, which is one more reason not to hold a pod idle. The probe then ran
on its own pod `d753h4sqnck39v` in ≈ 3.3 minutes of pod life (≈ 0.87 vCPU-h).

## Unverified problems (plain-English inbox)

Humans: describe a suspected problem here in plain English — no tooling knowledge
needed. The agent turns it into a check and promotes it to a numbered entry once it has
discriminated a real case.

_(empty)_

## 27. An ES pilot improves on the monitor set but not beyond its floor (`unresolved`)

_Status: diagnosed (2026-11-03): under-trained. At generation 40 (EXP-0060a) g_tr +73.2 > F_tr 54.75, with losses shrinking and gains growing through generation 40 (checks 1–2 + EXP-0060a)._

**Problem (plain English):** after the pilot's 20 ES generations (design D7), the trained
per-order router beats its starting point A0 on the fixed training-monitor set (16 world-episodes,
R = 2), but by less than that comparison's noise floor F_tr. So the pilot reads `unresolved`, and
the main runs are not licensed. The competing explanations call for different responses:
- **Too few generations.** The gain is real and still growing, and 20 generations are not enough
  to clear the floor. Response: more generations, which is a budget decision.
- **An underpowered monitor set.** The floor (the atlas spread at 16 world-episodes × R = 2, or
  3·SE of the run's own paired differences) is larger than any plausible pilot gain. Response:
  a more powerful monitor read, which is a pre-registration change and goes to the user.
- **World-dependent trading.** The ES step trades worlds against each other (heterogeneity,
  DIAGNOSTICS 25): it raises a few world-episodes and lowers most, so the mean gain rests on a
  few worlds. Response: a policy or sampling change, not more of the same training.

**Discriminating checks (offline first, from the run's own files):**
1. **Per-world persistence.** From `monitor.csv`, per monitor world-episode, center − A0 at
   generations 10 and 20. If the same worlds gain and the same worlds lose, with the losses
   growing, it is trading. If losses shrink while gains grow, it is under-trained.
2. **The floor's source.** Compare the atlas-spread floor with the own 3·SE and with the
   paired-difference spread. If the own spread alone is about the floor, the monitor set is
   underpowered for this effect size.
3. **Training-minibatch agreement.** From `member_fitness.csv` / `artifacts/members.csv`: do the
   center's per-world gains over A0's bar row on the training minibatches show the same 2-world
   concentration?

**Outcome branches:** under-trained → a budget question (more generations); underpowered → a
pre-registration change (to the user); trading → a strategy fork (to the user). Each must name
this entry's diagnosed cause.

**Evidence (EXP-0059, task 6.2):**
- **Monitor set:** g_tr +12.72 at generation 10 and **+29.78** at generation 20, against F_tr
  **54.75** (atlas floor 54.75; own 3·SE 45.00 at generation 10, 54.59 at generation 20).
- **Improvement over generations 11–20:** +17.06.
- **Per world-episode at generation 20:** 7 / 16 above A0 and 9 below. Two (+241, +284) carry
  the mean; the median is ≈ −10. At generation 10: 8 / 8.
- 0 contract failures, 0 non-finite, 0–15 of 24 members disqualified per generation (v2 margin).
- **Checks 1 and 2 (supervisor, offline, 2026-11-03, from `monitor.csv` / `monitor_summary.csv`):**
  - Check 1, per-world persistence (center − A0, generation 10 → 20): the summed losses shrink,
    −483 → −319 (0436 −144.5 → −36.5, 0046 −139.5 → −39.5, 0230 −59 → −4, 0008 −43 → −23.5), while
    the summed gains grow, +687 → +795 (0352 +75 → +241, 0302 +16.5 → +88). Three worlds move against
    the trend (0018 +134.5 → −66.5, 0053 −31.5 → −66.5, 0055 +4.5 → −20). Per-world changes of
    ±50 sit near the noise (A0 replicate SD median 27.8 at R = 2). Trading predicts growing losses,
    which are not seen.
  - Check 2, the floor's source: the own 3·SE (54.59) alone equals the atlas floor (54.75). So the
    16 × R = 2 monitor set needs a gain of about 2.8% to resolve, and the pilot's +1.5% is below it.
  - Reading: **under-trained (gain still rising, losses shrinking) on an underpowered monitor;
    trading is not supported.** Check 3 was not run.
  - Response (supervisor, budget authority): more generations, i.e. task 7.1 (A1 resumed for
    generations 21–40) as planned. The monitor's power is reported at generation 40 and goes to the
    user as a pre-registration question only if generation 40 is still below the floor while
    rising.
- **Generation 40 (EXP-0060a, task 7.1: A1 resumed for generations 21–40 from EXP-0059's
  generation-20 checkpoint, same training pins, commit 7b16e55):** g_tr **+73.19 > F_tr 54.75**
  (atlas floor 54.75; own 3·SE 52.64). The improvement over generations 31–40 was +16.41.
  - Check 1 continued. Per monitor world-episode, center − A0:

    | world-episode | g10 | g20 | g30 | g40 |
    |---|---|---|---|---|
    | atlas 12-0436 | −144.5 | −36.5 | −56.5 | −59.5 |
    | atlas 12-0230 | −59.0 | −4.0 | −24.5 | −20.0 |
    | 12-0044 | +32.0 | +51.0 | +104.0 | −19.0 |
    | 12-0002 | −56.5 | −45.5 | +10.5 | −13.5 |
    | 12-0053 | −31.5 | −66.5 | +74.0 | −4.5 |
    | 12-0018 | +134.5 | −66.5 | −178.0 | −1.0 |
    | atlas 12-0005 | +18.0 | +9.0 | +33.0 | +13.0 |
    | 12-0029 | −1.5 | −16.5 | −4.0 | +13.5 |
    | 12-0008 | −43.0 | −23.5 | +107.5 | +31.5 |
    | 12-0055 | +4.5 | −20.0 | +1.5 | +37.0 |
    | 12-0057 | −7.5 | +41.5 | +57.0 | +101.5 |
    | atlas 12-0302 | +16.5 | +88.0 | +17.0 | +116.0 |
    | atlas 12-0176 | +120.0 | +80.5 | +149.5 | +118.0 |
    | 12-0046 | −139.5 | −39.5 | +158.0 | +171.0 |
    | atlas 12-0352 | +75.0 | +241.0 | +112.0 | +172.0 |
    | atlas 12-0121 | +286.0 | +284.0 | +347.5 | +515.0 |
    | **up / down** | 8 / 8 | 7 / 9 | 12 / 4 | **10 / 6** |
    | **summed gains / losses** | +686.5 / −483.0 | +795.0 / −318.5 | +1171.5 / −263.0 | **+1288.5 / −117.5** |

  - The losses keep shrinking (−483 → −319 → −263 → −118) and the gains keep growing
    (+687 → +795 → +1172 → +1289). The median world-episode is ≈ +13 at generation 40 (≈ −10 at
    20). atlas 12-0121 is still the largest single gain (+515).
  - Single worlds swing by ±100–180 between checkpoints (12-0018, 12-0044, 12-0053), on top of
    A0's re-keyed noise.
  - The under-training branch holds, and the monitor set resolved the gain once it reached
    ≈ 3.8% of the bar.

## 28. A learned correction on top of MWW does not clear its training floor (re-based step 2)

_Status: diagnosed (2026-11-04, EXP-0071): **real guard damage, not a mis-calibrated rule.** The margin re-measured on MWWk is about the old size and keeps A0's own noise flags at 4.7%, but 542 / 1000 EXP-0070 member scores are still disqualified under it (497 under v3). Perturbing MWW's choices genuinely worsens run-down / starvation. M4 step 2 closed (user decision 2026-11-04); the "near ceiling" and "underpowered" branches were not separately tested._

**Problem (plain English):** after EXP-0060, step 2 was re-based so that the per-order residual
corrects MWW's keyed choice (MWWk), the strongest simple rule, instead of the trained orderer.
After 40 ES generations the trained policy beats its MWWk start on the training-monitor set by
much less than the floor F_tr, so by D7 any read is `unresolved`. The competing explanations
call for different responses:
- **Near the ceiling.** MWW already sits close to what a whole-order per-order residual can
  reach on these worlds. Response: stop step 2 here, and take the question to the user (step 3,
  or a different policy class).
- **The rule ties the members.** The relative disqualification rule and its noise margin were
  calibrated on the TS-base A0's re-keyed spread (EXP-0068). Against MWWk, which itself runs
  producers down and starves consumers (0.80 / 0.97 on the training worlds), perturbed members
  trip the rule more often (median 11.5 of 24 disqualified per generation, against 8–10 in
  EXP-0060), flattening the ranks. Response: re-measure the margin on the MWW base (an
  EXP-0068-style run).
- **Underpowered.** The gain is real but about 1%, while the monitor set's own 3·SE grew to
  92. Response: a more powerful monitor read, which is a pre-registration change.

**Discriminating checks (offline first, from EXP-0070's files):**
1. **Rule off:** recompute each generation's ranks from `member_fitness.csv` with
   disqualification off (as DIAGNOSTICS 25 check 1). Then check whether the estimate's
   generation-to-generation agreement, or the fitness trend, changes.
2. **Per-world persistence** (as DIAGNOSTICS 27 check 1), at generations 10–40 from
   `monitor.csv`: do the same worlds gain and lose?
3. **A0's re-keyed spread on the MWW base:** a small noise-floor run (pod), to decide whether
   the margin is mis-calibrated.

**Evidence (EXP-0070):**
- **Monitor g_tr** +20.0 / +12.3 / +4.4 / **+25.8** at generations 10–40, against F_tr 63.8 /
  52.8 / 81.0 / **92.3**. The atlas floor is 52.8; the rest of F_tr is the run's own 3·SE.
- **At generation 40:** 10 / 16 up, gains +844, losses −432.
- **A0 (MWWk)** monitor center 2,113.1. Bar: mean 2,069.1; A0 run-down / starved shares 0.80 /
  0.97.
- 0 contract failures.
- **Supervisor offline check (2026-11-04, EXP-0070 `artifacts/a1-s0/member_fitness.csv`):** 497 of
  1,000 member scores are disqualified. Disqualified and kept members have about the same raw
  fitness (mean 0.685 vs 0.692; median 0.687 vs 0.709), and on average 49% of each generation's
  top half by raw fitness is disqualified. The flags fall mostly on the same knife-edge
  world-episodes as before (atlas 12-0005: 168; train 12-0014: 85; 12-0044: 84; atlas 12-0408: 72;
  12-0045: 68). So under the MWWk reference the rule removes members almost independently of
  fitness, which flattens about half the ranking. That supports the "margin calibrated on the old
  base now ties most members" branch; it does not exclude "MWW is near the ceiling".
- **Margin re-measured on the MWW base (EXP-0071 (a), task 7.9).**
  - A0 = MWWk was re-keyed at r0..r4 on all 128 EXP-0070 training world-episodes (r0
    reproduces the bar 128 / 128).
  - With the registered formula, the margin is run-down 0.1097 and starvation 0.1016 (v3 /
    EXP-0068: 0.0961 / 0.1169), about the same size.
  - Re-keyed A0's own self-flags: 89 / 512 without the margin, 24 / 512 (4.7%) with it.
  - **Re-scoring EXP-0070's 1,000 member scores offline:**

    | rule | disqualified |
    |---|---|
    | v1 (no margin) | 970 |
    | v3 margin | 497 |
    | v4 margin | 542 |

  - **The "rule mis-calibrated" branch is not supported.** Members trip the guards about 10
    times more often than A0's re-keying noise does under the same margin, so the
    disqualifications reflect real run-down / starvation by the perturbed members against
    MWWk, not draw noise.

## 29. Upgrades past the sustainable max drain a producer to death (upgrade trap)

_Status: diagnosed (2026-11-05, add-m5 task 4.2e, notes/4.2e.md) on 2 worlds (train 12-0016, 12-0004);
how general it is across the training set is untested._

**Problem (plain English):**
- A producer's capacity degrades each cycle by a fixed percentage of its **max** capacity (`degradation_for`).
  A restoration returns a fixed number of units, and only one runs at a time.
- So each producer has a largest sustainable max: `restoration.restores / degradation %`.
- `entity_planner` (and so buy-ahead / rf3) upgrades whenever demand pressure exceeds max (`producer_planner`
  `upgrade_roi`), with no check of that ceiling.
- Past it, even a restoration every cycle loses to degradation. Capacity drains steadily, and when that
  producer is the only real maker of a product, the system dies.
- Signs: steady capacity decline while restorations succeed; min capacity ratio and r_end falling; death late
  in the episode; the horizon hiding it.

**Discriminating checks (local, one-shot):**
1. Per producer, compare max capacity against `floor(100 · restores / degradation)` over the episode
   (`probes/death_trace.py`).
2. **Counterfactual:** veto upgrades whose post-upgrade degradation exceeds `restores`, and replay
   (`probes/death_counterfactual.py`; diagnostic only).
3. **Horizon:** replay the base at horizon 200 to see whether the base itself dies.

**Outcome branches:**
- **The veto prevents the death:** the upgrade rule is the cause. A base-rule change (a sustainable-upgrade
  guard) is a design decision for the user, and it re-bases the ladder (L1 again).
- **Death persists under the veto:** another cause (restoration rejection, funding, shocks). Trace the
  restorations' fates and the funds.

**Evidence (task 4.2e):**
- **12-0016:** p0_0's ceiling is 266. rf3 upgrades it to 303 (dies at cycle 115 at horizon 200); members go to
  311–327 and die at 87–99.
- **12-0004:** p0_2's ceiling is 300. rf3 goes to 288 and lives; +06 goes to 336 and dies at 91.
- **Veto:** no deaths on either world at horizon 100 or 200. rf3's units are 1,886 → 3,500 (12-0016) and
  3,282 → 4,514 (12-0004).
- Restorations succeed about 0.97 per cycle throughout, and the funding share is unchanged.
- **The cap's view estimate errs at a tiny max** (producer finalization step 2, notes/producer-finalization.md;
  2026-11-05). The view's degradation `ceil(d% · max / 100)` hides the rate when max < 100 / d%.
  - On atlas 12-0391, p1_1 at max 1 shows degradation 1, so the estimate for 1 → 66 is 66 > restore 53, and rf4
    blocks it. The exact value is 4. p1_1 stays at capacity ≤ 1 all episode (rf3: 391).
  - With the exact d% the cap gains: 12-0391 4,339 → 4,855 at horizon 100 (rf3 4,795) and 7,538 → 9,717 at 200
    (rf3 8,821).
  - Its other blocks there (p2_2 at 693, p2_1 at 846) are real traps.

## 30. A learned producer's extra investment orders starve another producer's restoration (fund dilution)

_Status: diagnosed (2026-11-05, EXP-0093, one death); how general it is is untested._

**Problem (plain English):**
- Each cycle's investment fund is split across the producers that have funding orders, in proportion to their
  cut-off prices (`distribute_investment_fund`). Each producer then spends its share survival-first:
  restoration before replenishment, upgrade and expansion.
- When a policy makes many producers place extra investment orders (inventory expansions, upgrades), more
  producers share the fund. A low-capacity producer's share can fall to 0.
- Its restoration then expires unfunded. If that producer is the only working maker of a product, the
  product's capacity drains and the system dies.
- The survival-first order within a producer's budget does not protect it, because the dilution happens
  across producers.
- Signs: a death with restorations `rejected` (unfunded) while capacity is far below the sustainable ceiling
  (entry 29 excluded); the investment rejection rate up.

**Discriminating checks (local, one episode):**
1. Trace the dying maker's funds and restoration fates per cycle against the base
   (`probes/l5_death_0109.py --why`).
2. **Counterfactual:** the same policy with its expansion trigger off (θ_e = 0). Does the death disappear?
   (EXP-0093: yes, 0 deaths on 12-0109's 16 episodes; the killing episode alive at 3,187 units.)

**Outcome branches:**
- **Fund dilution** (funds 0 and restorations unfunded while others expand): constrain or drop the expansion
  correction. That is a pre-registration change, to the user.
- **Otherwise:** auction rejection of the restoration, or entry 29; trace the restoration orders' auctions.

**Evidence (EXP-0093, atlas 12-0109, episode 1213081781, replicate 1):**
- cand-s0 places 2–5 expansions per cycle (the base: 0).
- p0_0, product 1's only working maker (p0_1 has max 1), gets funds 0 from cycle 40. Its restorations are
  rejected at cycles 41 and 44, and it drains 103 → 0 by cycle 46: death.
- k5_rf5 lives on that episode.
- Investment rejection on the episode is 0.22 (base 0.10).


## 31. A behaviour-cloned GNN's loss diverges (unscaled input features)

**Problem (plain English):** a network trained to copy a teacher reports a training loss that grows to
astronomical values (1e18, 1e24) while a clipped agreement metric still looks finite. The network has
learned enormous weights, because some input features are raw counts in the thousands, and its output
scores became so extreme that the copying is meaningless.

**Check:**
1. Per-column |max| of each feature block over the recorded samples. Any column ≫ 10 when the other
   actor's features are log-scaled?
2. Max |weight| per layer and the logit magnitudes on the monitor samples. Weights in the hundreds and logits
   ≫ 1e3 confirm it.
3. Per-slot loss distribution. A finite median with an astronomical mean means a few slots carry it.

**Outcome branches:**
- **Unscaled features** (raw columns ≫ 10, weights and logits exploded): log1p / standardise the features,
  clip gradients, and refit. That needs a new pre-registration version.
- **Features scaled but still diverging:** fit instability. Compare Hogwild against a single-process fit at
  the same lr.

**Evidence (EXP-0099, `artifacts/diag_orderer_scale.py`):**
- Orderer feature columns reach 5,966 (global) and 2,688 (producer rows).
- Orderer weights are ≈ 500 (the producer GNN's are ≤ 16).
- Logit |max| has a median of 9e31.
- Slot loss: median 1.39, mean 1.3e24.
- The fit was Hogwild × 16 at lr 3e-3. The producer GNN, with scaled features in the same fit, converged.

**Recurrence (EXP-0107, 2026-11-06):** with the scaled features and gradient clipping (global norm 1.0), the
orderer sat at its label-entropy floor (1.3196) for epochs 1–16, then diverged at epoch 17 (5.3e9, then 1.5e11 at
epoch 20; final logit spread ≈ 5e11, max |w| 9.7). The producer's loss jumped in the same epoch (0.049 → 0.38).
This is the "features scaled but still diverging" branch. Correction: the divergence began at epoch 14 (loss 23.4) and exploded at 15. Evidence (EXP-0107 addendum): the inputs are unchanged and clipped at ±5; every orderer layer grew 15–70× in weight norm, compounding to logits of about 1e19; the actors are coupled only through the shared global gradient clip (Adam's state is per parameter); 29.6% of label slots carry a zero-weight entry, an unbounded optimum. Next check: per-step, per-actor gradient and weight-norm logging in the next fit. The cause is undiagnosed (shared Adam and global clip
across both actors, constant learning rate, a long stay at the loss floor). It had not happened in EXP-0100 or
EXP-0105 with the same orderer samples and settings.

## 32. An imitated producer misses its teacher's sustainable-upgrade cap at larger scale (upgrade trap, entry 29, by imitation)

_Status: diagnosed (2026-11-06, EXP-0104) on held-out 42-0125 (counterfactual) and two atlas train worlds
(signature)._

**Problem (plain English):**
- A behaviour-cloned producer learns k5_rf5's upgrade decisions, including its exact sustainable-upgrade cap
  (entry 29). It learns them on 12-producer worlds only.
- At 42 producers, maxes are several times larger. The learned gate fires past the ceiling `restores /
  degradation %`, so a producer's degradation beats even a restoration every cycle.
- Capacity drains from mid-episode. Restorations are all funded and completed (not entry 30), and the units
  lost show only after about cycle 100, which a horizon-100 read hides.

**Discriminating checks:**
1. Count producers past the ceiling at the end of a horizon-200 episode (`degradation_for(t) > restores` on the
   restoration type), for the learned stack against the teacher (EXP-0104 `artifacts/drain_0125.py`).
2. **Counterfactual:** veto the learned producer's upgrades past the ceiling. Does the drain disappear and the
   second-half units return?
3. Restoration fates (`train/m6_drain.py`): unfunded / rejected / never ordered, to exclude entry 30 and
   restoration rejection.

**Outcome branches:**
- **Past the ceiling and the veto recovers:** the learned producer's upgrade gate is the cause. The responses
  are design decisions: make the drain visible to the learner (horizon / bootstrap, a signed ceiling feature,
  larger training worlds); a veto mask is a hand-written rule.
- **Not past the ceiling:** trace restoration funding (entry 30) and the restoration product's auctions.

**Evidence (EXP-0104):**
- 42-0125: 12 producers past the ceiling (k5_rf5: 0).
  - Units over 200 cycles: 51,458 for the GNN stack, 60,754 with the veto, 60,618 for k5_rf5.
  - End capacity: 464 for the GNN stack, 834 with the veto.
- 42-0076 / 42-0126: 8 / 9 past the ceiling (k5_rf5: 0 / 0).
- Pod run: restorations unfunded 0 and rejected 0 on 42-0125, with completed restorations about equal to the
  base's.

## 33. An imitated gate leaks through a hard, irreversible constraint (the boundary is learned smoothly)

_Status: diagnosed (2026-11-06, EXP-0106) for the M6 producer's upgrade gate against the sustainable ceiling
(entries 29 / 32)._

**Problem (plain English):**
- The teacher never upgrades past the ceiling: a hard rule, error rate 0. Imitation learns that rule as a
  smooth classifier. Even with the exact margin as a feature, it fires on a share of the decisions just past
  the boundary.
- Each such upgrade is irreversible: max capacity only grows, so the producer stays past the ceiling.
- Over a 100–200-cycle closed loop, a small per-decision rate compounds into many trapped producers. A lower BC
  loss on average can come with more of these rare, irreversible errors.

**Discriminating checks (offline, on recorded teacher decisions):**
1. The fire rate where the teacher's label is 0 by rule (here margin < 0), against the rest, per model and size.
2. **Ablation:** set the constraint feature to its normaliser median. If the boundary firing rises, the feature
   is used. If firing at the boundary stays high with the true feature, the boundary is learned smoothly.
3. The logit's slope against the margin, and whether it changes sharply at 0.
4. Exclude underfitting (BC loss per size), label imbalance (label rates per size) and row dilution (rows per
   decision).

**Outcome branches:**
- **Feature ignored:** the ablation changes nothing. Check the normaliser and the feature's path.
- **Feature used but smooth** (this case): a smooth classifier cannot hold a zero-error rule. Responses, each a
  decision:
  - a step input (the margin's sign);
  - boundary-weighted or hard-negative BC;
  - an action mask, which is a hand-written rule;
  - RL that sees the drain (horizon or bootstrap).
- **Interference** (a size-specific boundary lost in a joint fit): compare against a fit on one size with the
  feature.

**Evidence (EXP-0106):** upgrade firing at margin < 0, where the label is always 0:
| set | v2 | v3 | v3 ablated |
|---|---|---|---|
| 12 monitor | 0.024 | 0.356 | 0.712 |
| 12 train | 0.045 | 0.395 | 0.684 |
| 42 train | 0.304 | 0.095 | 0.699 |

- v3's BC loss is lower at every size.
- One capacity row per decision.
- Label rates are similar at both sizes.

## 34. An imitated producer's offline agreement does not predict its closed-loop investment (under-growth, not under-restoration)

_Status: diagnosed in part (2026-11-06, EXP-0109): the cause is excluded (restoration), and the mechanism is
located (early growth), but not yet split between upgrades, expansions and inputs._

**Problem (plain English):**
- Offline fidelity is measured on the teacher's own states. In closed loop the learned producer visits its own
  states, so its rates there can differ.
- The v4 producer looked under-restoring offline (0.319 vs 0.373). In closed loop it restores at the teacher's
  rate. What it does differently is grow less early: fewer upgrades and expansions, so less capacity from the
  first cycles. It also loses more inputs to TTL.
- The units gap opens in the first 50 cycles.

**Discriminating checks:**
1. Per-cycle ask, order and completion rates per investment type in closed loop, against the teacher on the
   same keys (`train/m6_restore_probe.py`).
2. A bias ablation on the suspected head, calibrated offline to the teacher's rate: does it recover the units?
   (Restore: no; recovered share −0.02 / −0.04.)
3. Loss classes (`SupplyObserver`): capacity-side vs input-side (`b2_lost_ttl`, `b2_late`).

**Outcome branches:**
- **The ablated head recovers ≥ half the gap:** that head.
- **It does not:** ablate the next head the per-cycle rates point to (here upgrade or expand, in the early
  cycles), and check the replenishment-side losses.

**Evidence (EXP-0109):**
- Restore ablation: recovered share −0.020 (12) / −0.035 (42).
- Upgrade asks in cycles 0–49: 0.176 vs 0.198 (12), 0.239 vs 0.287 (42).
- Capacity in cycles 0–49: −7% / −13%.
- `b2_lost_ttl` +14% / +28%.

## 35. A same-seed policy-gradient check reads `no_signal`: absent signal or an underpowered test?

_Status: open (2026-11-06, EXP-0110). Every reading up to EXP-0130 was taken at discount γ 0.99 (D0.2's rule). The orderer's gradient was read at γ 0.5 / 0.8 / 0.99 in EXP-0134 (2026-11-27): reproducible at 0.5 and 0.8, not at 0.99._

**Problem (plain English):**
- The critic-free Stage 0 asks whether the policy gradient estimated on half the seeds agrees with the other
  half's better than chance.
- Two different things give "no": the gradient may be absent (the start policy barely explores, so siblings
  differ by little). Or the test may be too small: when the gradient noise lives in few directions, two
  independent halves agree by chance at cosine 0.4–0.7, and a modest real signal cannot clear that bar.

**Discriminating checks:**
1. The permutation null's 95th percentile. Above about 0.3 suggests low-dimensional noise
   (effective dimension ≈ 1.645² / q95²).
2. **Power calibration on the recorded rows:** add a known gradient of growing size to the rewards, along a
   fixed score direction. Find the size D0.3 detects at the current and at doubled / quadrupled seed counts.
3. **Exploration:** the start policy's flip probability per gate and its orderer entropy (offline), and the
   sibling correlation of Φ_t over cycles (D0.2).

**Outcome branches:**
- **Detectable at more seeds with a plausible effect size:** underpowered. Re-register with more seeds per
  estimate (cost from D0.5).
- **Not detectable, and the policy is near-deterministic:** absent. More exploration (a temperature on the
  gates) is a design decision for the user / supervisor.

**Outcome (EXP-0111, 2026-11-06): `absent`, with a mechanism.**
- **Orderer:** no measurable return sensitivity (D ≈ 0 ± 0.25 at KL 0.01).
- **Producer:** the point estimate is positive but its CI includes 0. Signal / noise per seed ≈ 0.08, which needs
  about 700 seeds per half.
- 99.4–99.7% of the producer's score is the Gaussian replenish exploration. The investment gates explore 0.8–1.1%.
- The branch "near-deterministic gates, exploration spent where the return does not move" holds. More seeds is
  not affordable. Re-shaping exploration (deterministic replenish, gate temperature) is the design decision.

**After reshaping (EXP-0112, 2026-11-06):**
- With replenish frozen and the gates tempered (3–6% flips; 97% of the producer score), the producer gradient at
  12 is measurably non-zero: |∇J|² 95% CI 5.7e4 … 8.7e5.
- E3 needs 48 seeds per half for 80% power. Stage 0's 12 per half misses it, as expected.
- The orderer and the 42-producer gradients stay undetectable. One exploration death at 42.

**Discount of every reading above: γ 0.99.** EXP-0110 to EXP-0112 (and EXP-0127 / EXP-0130, DIAGNOSTICS 39)
estimated E3 at γ 0.99, about 100 cycles of credit. D0.2 found no shorter horizon because siblings' rewards stay
correlated through shared demand. So "absent" above means "absent at 0.99, shorter horizons not read".

**Shorter horizons read (EXP-0134, 2026-11-27, F40 + v15, 48 fresh seeds × 4 siblings, full parameter space):**
- Orderer, median split-half cosine against the no-signal 95th percentile:
  - γ 0.5: 0.90 vs 0.67, `reproducible`;
  - γ 0.8: 0.70 vs 0.65, `reproducible`;
  - γ 0.99: 0.40 vs 0.67, `not_reproducible`.
- Gates: γ 0.5 0.83 vs 0.51 and γ 0.8 0.71 vs 0.54 (`reproducible`); γ 0.99 0.34 vs 0.68 (`not_reproducible`).
- So the orderer's gradient is not absent. It sits at a short credit horizon, and γ 0.99's long return buries it.
- Whether it is useful is a separate question: a KL-matched step along the orderer's γ 0.5 gradient lost
  −43.0 ± 13.5 consumer units per episode, so its Part B reading is `flat` (underpowered; DIAGNOSTICS 40).
- When this check is next used, read it at more than one discount before calling a gradient `absent`.

**Evidence (EXP-0110):**
- Null q95 0.40–0.70.
- Producer gate flips 0.047 per decision; orderer entropy 0.91 nats.
- Sibling correlation of Φ_t ≥ 0.72 at 12.
- D0.1 0.98 / 0.97.

## 36. A producer that accepts work it cannot run now loses more units than it saves (accepted-later work is late work)

**Problem in plain English.**
- Letting a producer accept a sub-order that does not fit this cycle, to run it in a later cycle, sounds like it
  should help: fewer orders bounce.
- It can still cost consumer units. The accepted work stays queued on a busy producer, where the auction would
  have declined it and the orderer would have re-routed it next cycle, often to a producer with free capacity.
- On short-TTL supply chains, an input delivered a cycle late (or lost while queued) makes the downstream
  composite's reservation time out.

**Discriminating check** (EXP-0115 style, supply observer on):
- Split the extra lost consumer units (variant − default) by supply-trace class.
- Accept-later harm shows as displacement losses falling (`c_displaced`, `b2_lost_displaced`) while input-TTL
  losses rise more (`b2_lost_ttl`, `b2_late`, `a_held`).
- Two arms exclude the alternatives:
  - accept-later only when the order has a later cycle (the order's age);
  - this cycle's bids run before carried claims (the step order).
  Each recovers less than half of the loss in this case.

**Outcome branches:**
- **The class shift holds and neither arm recovers the loss:** the cause is the lock-in delay. Acceptance must
  weigh re-routing against queuing per order, using own-order information (remaining lifetime, whether the work
  fits now, the order kind). A fixed rule does not.
- **The lifetime arm recovers it:** the producer lacked the order's age. Expose it (ADR-0061 addendum).
- **The new-first arm recovers it:** the step order displaced fresh, pricier work. Schedule claims by priority
  (ADR-0062).

**Outcome (EXP-0115, 2026-11-07): the lock-in delay.**
- At 12 producers, MWWk: A1 −208 units per episode against a floor of 146.5.
- Recovery: R(life) 0.05, R(new-first) 0.15.
- `c_displaced` −37.2k and `b2_lost_displaced` −31.9k, against `b2_lost_ttl` +49.3k and `b2_late` +18.6k.
- The replenishment lag rises from 2.69 to 2.89 cycles.
- The same at 42 and with RR.

**Seen again (EXP-0123, 2026-11-07):**
- Learned turn heads that imitate the auction at 95.6% agreement accept 6,598 bids the auction declines, creating
  13,360 pending claims (46% ran late, 5.5% failed at TTL).
- That costs −56.7 units per episode (F 43.4), with more run-down. Near-threshold imitation errors reproduce the
  accept-later harm.

## 37. RL improves the training return but the deployed policy does not improve: a head that reads the trained trunk is not the head that was played

**Problem in plain English.**
- A shared network (trunk) feeds several output heads. RL trains some heads, while another head is either frozen
  or replaced by a fixed copy during training rollouts (here the producer's input-buying head: training used
  the frozen start model's output).
- Its weights don't change, but its input does: the trunk moves under RL. At deployment the model's own copy of
  that head reads the moved trunk and outputs something no training rollout ever played.
- The training curve rises, the deployed policy does not.

**Discriminating check** (EXP-0116 style), on the same keyed episodes:
- the candidate as deployed (`G`);
- the candidate with the frozen head's training-time source (`F`: the policy as trained, made deterministic);
- the training policy itself (`T`).

Also measure the head's output drift against the start on recorded states (cheap, local).

**Outcome branches:**
- **F − G beyond the floor:** the mismatch is the cause. Deploy the head the way training played it, or train it
  on-policy.
- **F ≈ G, but T ahead of F:** greedy play loses the gain (DIAGNOSTICS 35's temperature side).
- **F ≈ G ≈ T at the gate, but F ahead on the training set:** gate resolution.

**Outcome (EXP-0116, 2026-11-07): the mismatch.**
- EXP-0114's iteration-40 candidate: F +230.1 vs G +77.7 units per episode over the EXP-0100 stack (F 136 / 117).
- Δ(F − G) +152 ± 46 on the monitor, +118 ± 14 on the training set.
- Replenish drift |Δ fraction| 33–36% relative.
- T ≈ F (+242).

## 38. An imitated per-item head cannot reproduce a cumulative allocation rule (the label depends on the other items)

**Problem in plain English.**
- Some decisions score each item on its own. Here each routed bid gets an accept logit from its own features, its
  linked capacity / input rows and the producer's view.
- The teacher's rule, today's greedy auction, accepts a bid only if it still fits after the higher-priced bids took
  their capacity. Two bids that look alike can get opposite labels because of what else is in the turn.
- A head that sees no other item cannot represent that, however well it is fit. It hedges: it misses most
  displaced declines and wrongly declines some accepts.

**Discriminating check** (EXP-0118 style, on persisted held-out records):
- Split the head's errors by the label's cause: `no_fit` (does not fit alone), `displaced` (fits alone, beaten by
  others), accepted.
- Errors concentrated in `displaced` and accepted, with none in `no_fit`, point to missing set context. Errors
  spread evenly point to a fit or capacity problem.
- Also split ranking errors by pair kind, clipped vs unclipped (saturation at the action bound).

**Outcome branches:**
- **Missing set context:** give the head the set (own-state features of the other items, e.g. capacity demanded
  ahead; or a set encoder / attention over the turn's items).
- **Spread errors:** more capacity or epochs.
- **Clip ties:** bound the score (penalty or a tanh range).

**Outcome (EXP-0118, 2026-11-07): missing set context, plus saturation.**
- Accept wrong: 0 / 870 `no_fit`, 1,323 / 3,893 `displaced` (34%), 762 / 13,809 accepted.
- Ranks: bid–bid 97.3% unclipped / 95.6% clipped, claim–claim 98.1% / 92.9%; 7% of priorities at the bound.

**After the fix (EXP-0120, v14: 2 self-attention layers over each turn's items):**
- Displaced declines 9.3% wrong (from 34%), accepted 2.6%; accept agreement 0.962, rank 0.986.
- Train ≈ held-out (0.965 / 0.962), the loss still falling, and 200 turns overfit to 100%. The residual is
  underfitting (width / depth / epochs), not missing context.

**Precision at the boundary (EXP-0121):**
- Bigger heads memorise (train 0.997) but held-out stays at 0.94–0.95. The information is complete: the greedy
  auction replayed on the bid rows reproduces 100% of the labels.
- The errors concentrate where slack is within half a bid's capacity: 23% / 15% wrong, against 0.1% beyond 2
  capacities.
- Check: bin the errors by slack. A boundary peak means the head is not computing the sum precisely on its
  (log-scaled) inputs. Give linear, scale-free quantities, or far more data.

**Input scaling refuted (EXP-0122):**
- With linear, scale-free own-state fractions added, held-out accept stays at 0.942–0.950. The boundary errors are
  unchanged (slack within ½ capacity: 20–28% wrong).
- Big heads still memorise (0.997).
- The limit is learning an ordered running-sum rule from ≈ 31k turns with a shallow set encoder. It is neither
  missing information, input scale nor capacity.
- **Branches:**
  - far more data;
  - an inductive bias for ordered accumulation, learned from the head's own priority, not hand-written;
  - judge the imitation closed-loop rather than by bit agreement (a gate decision for the user).

**Ordered pass + hidden ties (EXP-0124):**
- An additive, gated recurrent pass in the heads' own priority order halves the displaced errors (held-out accept
  0.965–0.969).
- What remains splits into two parts:
  - 5.9% of the default accept bits depend on the tie order of equal-priced bids (arrival order, unseen by the
    heads; 64% right);
  - genuine misses on determinable bits (0.985 at the cheapest setting).
- Check: replay the auction with ties reversed to find tie-dependent labels, then split the agreement.

**Resolved (EXP-0125):**
- Adding each bid's / claim's arrival position (own state, the domain's tie-break order) to the ordered heads makes
  the tie-dependent labels learnable: 0.66 → 0.97.
- Overall accept 0.9924, accept-turn rank 0.9963: the gate is met.
- The full fix for a per-item head imitating a cumulative allocation took three parts:
  - an ordered, gated accumulator in the head's own priority order;
  - linear scale-free quantities;
  - the tie-break information the teacher uses.

## 39. On-policy gradient reads `absent`: a broken code path, or a flat start?

_Status: diagnosed for the F40 start (2026-11-08, EXP-0129 + EXP-0130), on the pre-registered criterion._

**Problem (plain English):**
- A power check says the policy gradient is too weak to detect with an affordable number of seeds.
- Two different causes give that reading. The new estimator code may be wrong, or the start policy may really sit on a
  flat part of the objective, near a local optimum for the parameters being trained.

**Discriminating check:** run the same configuration (same parameters, λ, seeds, ε machinery) from a start known to
have a gradient (EXP-0100's start, EXP-0112's result), then from the start in question. Compare the |∇J|² 95% CI and
n80, the seeds per half needed for power 0.8 at the measured gradient.

**Outcome branches:**
- The known start also reads `absent`: the code path differs. Diff estimator, perturbation, ε and reward first.
- The known start reproduces its gradient and the start in question reads `absent`: that start is flatter.
- Both read `signal_present`: the difference lies in what differs between the failing run and this check.

**Evidence:** `m6_diag_start` (gates only, full λ). EXP-0129, EXP-0100's start: CI [4.9e4, 5.8e5], E3 n80 96, reproducing
EXP-0112. EXP-0130, F40's start: CI [2.2e1, 2.0e5], E3 n80 384, `absent`. The CIs overlap; n80 is what separates them.

**Follow-up: can a state baseline rescue the flat start? No (EXP-0132, 2026-11-26, add-rl-fork-audit 5.1).** Estimator
E5 keeps E3's sibling mean and also subtracts a cross-fitted value baseline. The baseline predicts, from pre-action
inputs (own embedding, the previous cycle's pooled producer embeddings, t/H), how far one sibling's state has drifted
from the others'. On F40's start it predicts nothing on held-out seeds: explained variance is −0.063 (ridge) and −0.082
(non-linear). Noise falls only 3%, and E5's n80 stays at 384 for both models, so the reading is `no_help` (prereg v22:
`helps` ≤ 96). The case is "the state fails to predict the drift": the sibling differences that make the gradient
look flat are not visible in the pre-action state, so a value critic of any form cannot remove them. On EXP-0100's
start (EXP-0129, the positive control) the state predicts a little (EV +0.09 / +0.02) and E5's n80 moves 96 → 48, a
grid-edge change (power at 48: 0.76 → 0.81). Check for a future flat reading: run `train/m6_e5.py` on the power run's
recorded rows. Held-out EV ≤ 0 means no critic helps. Clearly positive EV with n80 falling across the 96 line means a
critic is worth building.

**What "flat" means, measured per class (EXP-0133 fork audit, 2026-11-27, add-rl-fork-audit 8.1).** Single
decisions from F40 are *not* insensitive. A gate change moves the episode by about 72 consumer units RMS, as much as
from the control start (ratio 1.11), and only 39–50% of gate, accept-bit and routing changes leave the outcome
unchanged. But the direction of the effect depends on the unseen future, so its average is near zero:
- **gates:** `unstable`. H1 947, sign agreement 0.49 between two futures, no probe passes. Restore alone is
  `unstable`; upgrade and expand alone are `exhausted`.
- **accept turn:** `unstable`. Sign agreement 0.57, no probe. Priority swaps almost never matter (94% zero forks);
  accept bits do.
- **routing:** `exhausted`. H1 −2,354: changes that helped once lose on average in a fresh future.

Coordinated moves gain far less than their singles sum to (1.6 against 38.1). So the flat gradient is the average of
large, future-dependent, non-additive effects, not a policy at a local optimum with nothing to gain. That is a new
cause; see entry 40.

## 40. Single decisions matter a lot, but whether a change helps depends on the unseen future

_Status: diagnosed for F40's start at 12 producers (2026-11-27, EXP-0133), on the pre-registered readings. Credit horizon measured 2026-11-27 (EXP-0134). Random-control branch checked 2026-11-27 (EXP-0135): `no_general_gain`. Fresh contrast 2026-11-27 (EXP-0136): `gradient_beats_random`, rank clause narrow. Gradient by reward term 2026-11-28 (EXP-0138): `units_signal` `none` for the gates and for input buying; the gates' gradient follows run-down._

**Problem (plain English):**
- A policy gradient, or any learner averaging over futures, reads "flat", yet the decisions clearly change outcomes.
- Changing one decision moves the episode by tens of units, but in a different draw of future demand and shocks the
  same change helps about as often as it hurts. The effect is real, but its direction cannot be known when the
  decision is made.
- Gains from single changes also do not add up: several changes made together gain much less than their sum.
- Then no per-decision label (fork outcome, rollout value, advantage) carries a learnable signal. A critic or a
  search-then-distil target would fit noise.

**Discriminating check:** a fork audit with a second future (`train/m6_fork_audit.py`, design D8). For each sampled
decision, change it, play both branches to the end on the real future and again on one freshly drawn future shared
by both branches. Measure:
- the sign agreement of Δ between the two futures;
- the correlation of Δ between futures;
- H1 (the second-future gain of the forks that gained in the first future, times decisions per episode);
- local and global probes, leave-one-world-out;
- the RMS of Δ against a start known to have a gradient;
- coordinated moves against the sum of their singles.

**Outcome branches:**
- Sign agreement ≥ 0.7 and a local probe passes (`hidden_headroom`): the signal is predictable. Search-then-distil
  on expected-Δ labels (D12 2A).
- Sign agreement ≥ 0.7 and only the global probe passes (`global_only`): the agent lacks an observation (D12 2B).
- Sign agreement < 0.7 with a large RMS Δ (`unstable`): this entry. Per-decision labels need many futures per state
  (reliability ≈ cross-future correlation r; K ≈ 4 (1 − r) / r futures for reliability 0.8). Treat that class as
  closed for learning unless a cheaper decision-time search is in scope.
- H1 ≤ F_ref / 2 and no probe (`exhausted`): no single-change headroom.

**Evidence (EXP-0133, F40 + v15, 24 world-episodes, 6,489 forks):**
- Sign agreement 0.49 / 0.57 / 0.49 (gates / accept turn / routing).
- Cross-future correlation of Δ 0.08–0.09 (descriptive count over `fork_rows.jsonl`); no probe passes.
- RMS Δ ratio F40 / control 1.11.
- Coordinated moves +1.6 against a singles sum of +38.1.
- Full-horizon forks are also about 300× less informative per second than E3 (break-even Var(Δ) 0.025 against 7.5).

**The credit horizon, as measured (EXP-0134, F40 + v15, 12 producers, fresh seeds; prereg v24):**
- The unpredictability is a matter of horizon.
  - E3's gradient is reproducible at γ 0.5 and 0.8 (about 2 and 5 cycles of credit) for both the gates and the
    orderer. Split-half cosine: 0.83 / 0.71 gates, 0.90 / 0.70 orderer.
  - It is not detectable at γ 0.99 with 48 seeds (0.34 / 0.40).
  - What was measured: the short-horizon gradient is reproducible; the full-horizon gradient is not detectable at
    this sample size.
- Whether a short-horizon step converts into whole-episode units (KL-matched steps +0.1 / +0.3, 192 paired
  deployed episodes, P = mean gain over both steps):
  - **Gates `aligned`, barely and sensitively:** P = +33.2 ± 11.0 units along γ 0.5 (3.03 SE), no deaths, run-down
    0.365 → 0.08–0.18; γ 0.99 gave −0.7 ± 9.9.
    - Post hoc: 3.00 SE without one outlier episode (an unlucky base that every arm beats by +709 to +1,345), 2.83
      without two, t 2.48 with world-clustered SE.
    - **But** a random step matched on gate KL gained +40.4 ± 12.8, and γ 0.5 − random is −7.2 ± 9.4 units (post
      hoc). That random step also moved the greedy turn heads through the shared trunk more than the gradient
      steps (fund turn 3–4×, accept turn 3–7×).
    - Post hoc, on this one evaluation set, the gradient beats random on run-down relief (training reward +5.8 ±
      0.5).
    - Why the random step gains units is open: one random direction; trunk / turn-head channel not separated; flip
      direction not recorded.
  - **Orderer `flat`, underpowered:** γ 0.5 −43.0 ± 13.5 (training reward −1.45 ± 0.56 too; no short-run gain was
    measured), γ 0.8 +3.2 ± 12.2, γ 0.99 +12.9 ± 11.9, random −67.4 ± 11.7. `myopic_trap` needs both short discounts
    below zero.
- Paired noise of a stepped policy is far above a single fork's. Per-episode Δ has an RMS of 140–250 units (vs 72),
  so 1 SE is 10–17 units at 192 episodes. A direction test must be sized on that, not on single-fork RMS.
- About 60% of a stepped arm's per-episode Δ variance is base luck shared by every arm, so arms' P values are
  correlated (0.70 between γ 0.5 and random). An outlier base episode can carry a 3 SE margin.
- **New outcome branch:** a short-horizon direction reads `aligned`, but a random KL-matched step gains as much.
  - Before a pilot, check whether the gain is a generic effect of perturbing the policy.
  - Run several random directions, including ones restricted to the decision head's own parameters (not a shared
    trunk).
  - Report every other head's decision change per arm, and record which way the changed decisions went.
- **That branch, checked (EXP-0135, design D12; 4 fresh random gates directions on EXP-0134's 192 episodes,
  prereg v25): `no_general_gain`.**
  - R (mean P over the 4 fresh directions) = −2.1 ± 10.1 units; 2 of 4 positive (+23.8, −10.4, −43.3, +21.5).
    4 fresh directions do not support a general gain from perturbing F40's gates; EXP-0134's random +40.4 looks
    like one draw. Not shown: a zero mean (95% interval −21.8 to +17.6; upper +23.8 with world SE).
  - Random directions differ widely: SD of P across directions 31.6 units, about 2.5× one direction's SE. **A random
    control needs several directions** (and their mean); one direction can land anywhere in a ±60-unit band.
  - Flip direction: on the calibration states the gradient directions only turn investments on (deployed flips not
    recorded for them); random directions mix (on-share 0.25–0.86). No relation between on-share and P is detectable
    (r −0.16), but 8 points, 3 tied at 1.00, cannot test one; random3 (on-share 0.86, P −43) shows "more on" is not
    enough by itself. Random arms leave run-down at 0.34–0.55 (base 0.365); the γ 0.5 / 0.8 gradient arms cut it to
    0.08–0.18.
  - Reported only (re-uses the rows that produced `aligned`): D = P(γ 0.5) − R = +35.3 ± 8.3 (t 4.24). **Before a
    pilot cites "gradient beats random", measure D on fresh evaluation episodes** against ≥ 4 random directions.
- **That contrast, measured (EXP-0136, design D13; γ 0.5 vs the 5 random gates directions on 192 fresh evaluation
  world-episodes, directions and ε byte copies of EXP-0134 / EXP-0135; prereg v26): `gradient_beats_random`.**
  - D = P(γ 0.5) − R5 = +33.1 ± 9.2 units (t 3.60; drop 1 / 2 t 3.47 / 3.33; world-clustered t 2.50). No deaths;
    run-down 0.401 → 0.21 / 0.12 at γ 0.5's arms (random arms 0.32–0.55).
  - **The rank clause held by 0.4 units** against random k = 0 (+35.4 vs +35.0, paired t 0.03) and by 7.1 against
    random1 (t 0.67). On consumer units the gradient beats the *average* random nudge, not the best ones; its
    distinct, consistent edge is run-down relief (and training reward, D +9.0 ± 0.5).
  - Each direction's P reproduced across episode sets (r 0.98 over six directions, post hoc): a nudge's effect is a
    stable property of its direction. **A random control needs several directions and a per-direction (rank)
    comparison**; a mean over directions alone hides that some random directions match the gradient.
  - Branch outcome: a short-horizon gates pilot may be proposed (D11: 42 producers after a power check), carrying
    the rank-margin and clustered-SE caveats. A pilot's unit gain must be judged against random-direction steps of
    the same KL, not against the base alone.
  - Not separated: the trunk / turn-head channel (all directions span the gates role with F40's shared trunk).
- **What the gradient follows, by term (EXP-0138, add-signal-by-term; F40 + v15, 12 producers, 96 fresh
  world-episodes × 4 siblings per set; prereg v28).**
  - Terms: units, rundown, starving, Φ. Credit rules: `team`, `own`, `k1` (recipe neighbours; `k1i`, with
    investment neighbours added, is reported only). Readings use the 256-direction projected E3 scores.
  - A cell is reproducible when its median split-half cosine is above the null's q95. `units_signal` uses the
    null's q99.
  - **Gates (set G: the gates explore at the v9 temperatures; `units_signal` `none`).** The gradient follows
    **run-down**.
    - Units are reproducible in no cell:
      - `team` γ 0.5 / 0.8 / 0.95 / 0.99: −0.11 / −0.01 / 0.20 / 0.04 (q99 0.63 / 0.60 / 0.67 / 0.75);
      - `own`: 0.61 / 0.44 / 0.14 / 0.17 (q99 0.87 / 0.82 / 0.81 / 0.79);
      - `k1`: 0.34 / 0.26 / 0.21 / 0.21 (q99 0.74 / 0.74 / 0.66 / 0.64).
    - Run-down is reproducible in every cell:
      - `team`: 0.98 / 0.98 / 0.91 / 0.67, seeds needed per half 12 / 12 / 12 / 96;
      - `own`: 0.99 / 0.99 / 0.99 / 0.96;
      - `k1`: 0.99 / 0.98 / 0.95 / 0.86.
    - Starving (`team` only) is reproducible nowhere (−0.02 / 0.02 / −0.16 / −0.47).
    - Φ under `team` is reproducible at 0.5 / 0.8 / 0.95 (0.93 / 0.87 / 0.56) and not at 0.99 (0.02). This is
      EXP-0134's reading, the consistency check.
    - Share of Φ's mean gradient by projection, units / run-down / starving: γ 0.5 0.02 / 0.97 / 0.01; γ 0.8
      0.05 / 0.92 / 0.03; γ 0.95 0.18 / 0.76 / 0.06. (γ 0.99: 0.38 / 0.54 / 0.07, shares of a mean that is not
      reproducible, debiased norm 0; no meaning.)
    - Smallest units gradient the test would detect (80% power, 48 per half, projected norm; reviewer's run of
      `m6_power.detection`'s construction), q95 / q99: `team` 21 / 28 (γ 0.5), 28 / 37 (0.8), 65 / 86 (0.95);
      `own` γ 0.5 29 / 38; `k1` γ 0.5 25 / 36. Against the gates' run-down norm 71–81, units is **not detected
      above about 0.4× run-down at γ 0.5, 0.5× at 0.8, about 1× at 0.95**; smaller is not excluded. Units `own`
      γ 0.5 (debiased norm 10.4) would need 384 per half, about 8× this run.
    - So the reproducible part of what EXP-0134 to EXP-0136 stepped along was run-down relief. That fits
      EXP-0136, where the gradient's distinct edge over random directions was run-down, not units.
    - `terms_relation` is `undefined` (`never_reproducible`).
    - `local_credit` is `no_help` in every deciding cell. Units have no discount (`no_discount`). For run-down at
      the pre-registered γ 0.5, `own` and `k1` have a cosine with `team` of 0.997 / 0.999, but `team` already needs
      12 seeds, the grid's minimum, so the test could not show help (`seeds_needed_not_half_of_team`). Off the
      grid (n = 2…12) `team`, `own`, `k1` and `k1i` all reach 80% power at 3 per half: no help at γ 0.5. Reported
      only: at longer discounts `own` cuts run-down noise sharply (γ 0.99: 12 vs 96 on the grid, 6 vs 96 off it,
      noise RMS 140 vs 424; γ 0.95: 3 vs 12 off grid).
  - **Input buying (set R: input buying explores, σ_r 0.42329; `units_signal` `none`).** No cell is
    reproducible: no term, no rule, no discount, Φ included.
    - **Read at a realised |Δfrac| of 0.0148, 74% of the 0.02 target** (timing seed 0.0199; 77 of 384 episodes
      below 0.01). Only 97,250 of 460,800 scored decisions (21.1%) changed the purchase made (timing 32.2%), while
      every decision's score enters the estimate.
    - The highest cell overall: starving `team` γ 0.8 0.52 against q95 0.86. The highest deciding units cell:
      `k1` γ 0.95 0.43 against q95 0.81.
    - Units not detected above 254 / 370 (`team` γ 0.5, q95 / q99) or 90 / 143 (`own` γ 0.5) in set R's
      projected norm. Set R scores only the replenish head (`replenish_only`), set G the trunk and gates
      (`gates_only`), each with its own projection: norms and noise are not comparable across the two sets.
    - EXP-0127 read the whole producer gradient `absent` (every head exploring, λ / 4 reward, 24 seeds; E3 would
      need 192 per half; replenish noise held 81% of the squared score; no discount sweep). Here input buying
      explored alone over four discounts, and nothing was reproducible either.
  - **New outcome branch: `none` for both families** (design.md D7 of add-signal-by-term).
    - No short-horizon gradient for consumer units was detected in either head from this policy, above the
      sizes listed above. The reproducible signal RL sees is the run-down penalty, through the gates.
    - RL for consumer units from F40 + v15 is closed at 12 producers for that reason. What remains is world
      design (the TTL), the user's decision.
    - Check before reopening: any proposal to train for units must name a reproducible units cell. This entry's
      cells are the baseline, with the detectable sizes above (gates: about 0.4× run-down's norm at γ 0.5; input
      buying: 254 / 370 in its own projection, read at 74% of the target exploration).

## 41. Units are lost while capacity may be idle: where does the loss sit?

_Added 2026-11-29 (add-capacity-slack-read, task 1.5). Check run: EXP-0140 (tasks 2.1 / 3.1)._

**Problem in plain English.**
- Both stacks lose consumer units on the EXP-0139 worlds. Some producers may have had capacity that did no work
  in the cycles where those units were lost.
- If idle capacity and the needed inputs existed, the loss is a coordination problem: routing, acceptance, input
  buying or reservations stood in the way. If not, it is a capacity problem: degradation not restored, or more
  demand than the installed capacity can make.
- The two call for different levers, so the next proposal for a lever needs to know which one, and how many
  units it could at most recover, before it is tried.

**Discriminating check** (`train/m6_slack_read.py` + `eval/slack_trace.py`; CLAUDE.md "Capacity slack read"; real
runs on a Hetzner x86 worker):
- Replay EXP-0139's locked selection at TTL 2, both stacks, with a read-only observer that records per producer,
  capacity type and cycle the capacity worked (by order kind), held by waiting reservations, free and degraded,
  the stock after production, and every lost consumer order. Every replayed row must equal its EXP-0139 row.
- Per episode, four nested bounds (one linear program each, realised production held fixed) count how many lost
  units could have been made from what went unused: F_A with free capacity and leftover stock; F_B also with
  inputs made ahead on idle capacity; F_C also with capacity released from waiting reservations; F_D at max
  capacity.
- Every lost unit falls in one class: A fillable as is, B input timing, C reservation holds, D below max
  capacity, E beyond installed capacity. Coordination share = A + B + C, capacity share = D + E, pooled per size
  and stack.
- Reading: `coordination` (coordination share ≥ 0.60), `capacity` (capacity share ≥ 0.60) or `mixed`; flagged
  `unstable` when the deciding share's bootstrap interval over worlds crosses 0.60; a leading class when it leads
  the runner-up by ≥ 0.10; the prize F_A / F_B / F_C against the delivered units.
- The bounds relax hindsight, order divisibility, funding and the inventory limit: A–D are upper bounds, E a
  lower bound. They are not a ceiling for what a policy can deliver.

**Outcome branches** (design.md D7 of add-capacity-slack-read):
- **`coordination`, A leading:** units were lost while a producer had free capacity and stock. The lever is
  routing and the accept turn; F_A is its ceiling.
- **`coordination`, B leading:** input buying is the lever. The shift test proposed after EXP-0138 becomes the
  next proposal, with F_B − F_A as its ceiling.
- **`coordination`, C leading:** reservations hold capacity that does not work (entry 36). An acceptance study
  follows.
- **`capacity`, D leading:** restoration. The paired comparison between the stacks says how much of it RL
  already took.
- **`capacity`, E leading:** the stack uses what is installed. More units need expansion, a different product
  mix, or other priorities between consumer orders and the producers' own orders (the capacity shares show how
  the worked capacity divides). Routing and buying have no slack to find on these worlds. The gate path and
  scale are the directions left, and both are the user's call.
- **`mixed` or `unstable`:** reported with the shares; no single lever is named.
- A `coordination` reading says slack existed. It does not say a policy can reach it.

**Outcome** (EXP-0140, 2026-11-29; v30 `649098be…`; valid, recompute MATCH on the worker and locally).
- **Readings.** On EXP-0139's worlds at TTL 2, every size × stack reads **`coordination`, leading class B (input
  timing), `unstable`**. Coordination share, pooled:
  - 12 producers: learned 0.680 (95% interval 0.588–0.804), bar 0.694 (0.592–0.820);
  - 42 producers: learned 0.716 (0.497–0.972), bar 0.744 (0.555–0.974).
- **Classes.** B holds 0.49–0.53 of the lost units and A 0.02–0.03.
- **Why `unstable`.** A few tight, heavy-loss worlds are mostly capacity-bound: 42-0022 holds 28–35% of the loss at
  42 at a coordination share of 0.29–0.34. The per-world median is 0.95 at 12 and 0.995 at 42.
- **Prize** (over delivered units, upper bounds): F_A ≈ 1.5%; F_B 0.29–0.35 (learned) / 0.45–0.47 (bar); F_C
  0.41–0.44 / 0.60–0.63.
- **Branch: `unstable`.** Reported with the shares; no single lever is named. If the check is repeated, the
  question to settle first is whether the tight worlds (tightest ρ tercile coordination 0.55–0.66) change the
  picture.

**Follow-up check: when would the missing input have had to be made? (add-input-timing-split, task 1.4; run as
EXP-0141, task 2.1.)**

_Question in plain English._ Class B (input timing) holds about half of the lost units in EXP-0140, but its bound
lets an input be made in any earlier cycle and ignores the inventory limit. It mixes two different cases. In the
first, the input could still have been made after the consumer order appeared and arrived inside the order's
window: a purchase that reacts to the order would have been enough. In the second, the input had to be made before
the order existed: only stock held ahead or a forecast helps, and that stock may not fit the inventory limit. The
two call for different work, so the split decides which one comes next.

_Check_ (`train/m6_input_timing.py` + `eval/slack_timing.py`; CLAUDE.md "Input timing split"; pinned to v31
`9ee29eed…`; real runs on a Hetzner x86 worker). On EXP-0140's saved traces only, no replay:
- Four more bounds per bound-set episode sit between F_A and F_B. They restrict when an extra input may be made
  relative to the lost order's placement cycle a, and whether the stock held ahead fits the inventory limit:
  F_R1 (a direct input made in a + 1, after routing), F_R (a direct input made in a or a + 1), F_RX (every level of
  the recipe made in a or a + 1), F_L (any earlier cycle, within the limit). They must nest
  F_A ≤ F_R1 ≤ F_R ≤ F_RX ≤ F_L ≤ F_B, and F_A and F_B must reproduce EXP-0140's values.
- Class B divides into five sub-classes: B1 bought after routing, B2 bought when the order appeared, B2x only with
  demand visible further upstream (the producer of an input of the input cannot see the demand today), B3 made
  ahead within the stock limit, B4 made ahead beyond it.
- Reading per size and stack, on w = (B1 + B2 + B2x) / B, the share that could have been made after the order
  appeared, with a 95% bootstrap interval over worlds: `within_window` (lower end above 0.5), `made_ahead` (upper
  end below 0.5), `mixed` otherwise, `undefined` below 2 worlds. The leading sub-class needs a 0.10 lead, else
  `none`. The prizes F_R1 / F_R / F_RX / F_L − F_A are given against delivered units.
- Reported only: r = (B1 + B2) / B, the share reactive under today's observations. Every consumer product on these
  worlds is a three-step chain, so at TTL 2 r is near zero by the recipes and the TTL, whatever the policy. The
  recipe-depth table and the demand persistence per world are reported beside it.
- Every prize is a hindsight upper bound. The no-refill tie counts the stock-and-replace swap as B3, so the
  reactive side is undercounted. The limit row is looser than the domain's decision-time rule.

_Outcome branches_ (design.md D5 of add-input-timing-split, as rewritten by the director):
- **`within_window`, B2x leading:** the inputs could have been made after the order appeared, but only if the whole
  chain started in the order's first cycle, and the upstream producers cannot see the demand then. Two candidates
  follow, and the check claims neither:
  - an observation change that passes open demand up the recipe (the demand each product inherits from the final
    products it goes into). That is an observation design decision with an ADR, the user's call, and the stacks
    would have to be rebuilt on it;
  - a read of why the chain does not run when the calendar allows it.
  - Caution: at TTL 3 the same chain fits today's observations, and the unrebuilt stacks gained only about 2%
    (EXP-0139). Visibility alone may not be enough.
- **`within_window`, B1 or B2 leading:** a reactive purchase on today's observations would have been enough. The
  lever is the learned input-buying head; F_R − F_A is its ceiling.
- **`made_ahead`, B3 leading:** stock ahead of demand. Demand persistence says how much a policy without hindsight
  could know. The next proposal is the planner with dual prices
  (`/srv/research/tokenomics/docs/research/exo-mdp-literature-note.md`).
- **B4 leading** (any reading): the inventory limit binds; the expansion gate for stock is the lever.
- **`mixed`:** the shares and prizes are reported, and the larger prize is named as the first candidate.
- **No branch named by D5:** `within_window` with no leading sub-class (`none`) or with B3 leading, and
  `made_ahead` with neither B3 nor B4 leading. The RESULT.md skeleton marks such a cell "none named by D5"; whether
  the result may name one is the director's call.
- A reading says which kind of decision the loss sits behind, not that a policy will recover it.

_Outcome_ (EXP-0141, `/srv/research/tokenomics/experiments/EXP-0141-m6-input-timing/RESULT.md`): **`within_window`,
B2x leading in all four cells** (12 / 42 producers × learned / bar). w = 0.73 at 12 (interval 0.69–0.78, both
stacks) and 0.81–0.82 at 42 (0.74–0.89); B2x 71–81% of class B, B3 17–26%, B1 1–2%, B2 ≈ 0, B4 ≤ 2%; r 0.012–0.017.
Prizes over delivered units: F_R − F_A 0.3–0.6%, F_RX − F_A 0.23–0.35, F_L − F_A 0.28–0.45 (hindsight upper bounds).
Demand persistence 0.72–0.74, negatively correlated with the made-ahead share. Branch: the chain must start in
the order's first cycle, which upstream producers cannot see; candidates are upstream demand visibility (ADR,
user) or a read of why the chain does not run when the calendar allows it, with the EXP-0139 TTL-3 caution (≈ 2%).
A reactive input purchase on today's observations is not the lever.

## 42. A longer order lifetime lets the supply chain fit the calendar, but deliveries hardly rise

_Added 2026-11-29 (add-supply-cause-by-ttl, task 1.5). Check run: EXP-0142 (task 2.1)._

**Problem in plain English.**
- Every consumer product on the EXP-0139 worlds is a three-step chain: raw → intermediate → final. An input can
  be used one cycle after it is made. Under today's buying rule a maker of intermediates learns of demand only
  when an order for its product waits on it, so the reactive chain takes four cycles. It cannot fit TTL 2. It
  fits TTL 3 with no slack and TTL 4 with one cycle of slack.
- Yet in EXP-0139, without rebuilding the stacks, the learned stack at 12 producers delivered only about 2% more at
  TTL 3 (+73.9 units) and at TTL 4 (+78.5) than at TTL 2; the bar gained +129.9 and +168.2. Lost units moved
  from expiry to "displaced" and "no fit".
- So time was not the only thing stopping the chain. Before anyone changes what agents observe (for example,
  passing demand up the recipe, entry 41's follow-up), the cause that loses the units when the calendar does
  allow the chain has to be named.

**Discriminating check** (`train/m6_supply_ttl.py` + `eval/supply_trace.py`, `eval/chain_timing.py`,
`eval/fund_trace.py`; CLAUDE.md "Supply cause by TTL"; pinned to v32 `ce8e9bbf…`; real runs on a Hetzner x86
`ccx33`):
- Replay EXP-0139's locked selection at 12 producers (48 worlds, 2 episodes × replicates 0 / 1, horizon 100) at
  TTL 2, 3 and 4 with the supply observer of EXP-0074, for the bar `k5_rf5`, the learned stack with default turns
  `f40_def` (both required) and the deployed stack `f40_v15` (read only if the observer is consistent on it).
  TTL 10, a limit case where time cannot be what stops the chain, and 42 producers are reported only.
- Every lost consumer unit falls in one of nine classes: (a) capacity short, (b1) input never ordered, (b2) input
  ordered but not delivered (sub-causes late, short, unfunded, open, lost upstream by reason), (b3) nothing
  upstream could make it, (b4) another waiting assembly took the stock, (c) outbid, (d) outage, (e) declined by a
  learned accept turn, and never bid. The observer changes no episode (every row equals EXP-0139's or the same
  job played without it, else the run is invalid), and its classes must sum to the routing tracer's losses.
- Readings at 12 producers: the cause at TTL 3 (`leading` if one class is largest in ≥ 90% of a bootstrap over
  worlds and leads the runner-up by ≥ 0.10, else `no_single_cause` with the two largest named), and per class
  whether lost units `fall`, stay `level` or `rise` from TTL 2 to 3 and from 3 to 4 (floor 3 SE over worlds).
- Reported beside the readings, never deciding: a chain timing table (how many cycles each step took, from order
  placement to being held, funded, accepted upstream and delivered, against the minimum the calendar allows) and
  fund accounting tables (whether the investment fund binds: budgets, tokens asked for and not granted, budget left
  unspent at other producers in the same cycle, how much of each producer's blocked input shortfall exceeded its
  budget, and which bid set each producer's cut-off price).
- The stacks were built at TTL 2. A cause at TTL 3 may be a habit of a TTL-2 stack, not a property of the world.

**Outcome branches** (design.md D5 of add-supply-cause-by-ttl; each names a candidate, none is tested):
- **(b1) leading at TTL 3:** the input was never ordered, even with time. The lever is the input-buying head, on
  today's observations.
- **(b2) leading, late or lost upstream:** the chain starts and runs slower than the calendar. The timing table
  names the slow step:
  - the raw order placed one cycle after the intermediate's maker reserved: the lag that passing demand up the
    recipe would remove. This is the evidence for the observation change (an ADR, the user's call);
  - funding: the fund and the fund turn are the lever (but a producer order is funded in its first cycle or never,
    so a funding *delay* cannot be the slow step; only "never funded" can);
  - acceptance upstream: capacity held by reservations and the accept turn (entry 36).
- **(a) or (c) leading:** the consumer order was not held by an assembler in time, or was outbid; with a longer
  TTL more reservations wait and hold capacity. The lever is acceptance and how long reservations hold; an
  observation change would not help.
- **(b4) leading:** inputs arrive and another waiting assembly takes them. The lever is the priority among waiting
  reservations.
- **`no_single_cause`:** the two largest classes and the timing table are reported; no lever is named.
- **The fund tables, a cross-check and not a branch:** if much of the blocked shortfall exceeds its producer's
  budget while budget sits unspent elsewhere, the fund's split is a candidate cause whatever class leads. The next
  step would be a read of fund-rule variants as diagnostic arms. Making the fund's rule adaptive, or giving it to a
  third kind of agent, is a world-design decision of the user's with an ADR.
- **TTL 10, a cross-check and not a branch:** deliveries still flat when time is plentiful → time is not the limit,
  and the causes left at TTL 10 are the ones to look at; deliveries rising strongly → the chain runs given enough
  slack, and the question becomes how much; deliveries falling → long-lived orders and reservations clog the
  economy. None licenses a rule change, which stays the user's call.

**Outcome** (EXP-0142, 2026-11-29; v32 `ce8e9bbf…`; valid, 2,496 rows, recompute MATCH on the worker and locally).
- **Reading at TTL 3, 12 producers.** All three arms are read (`f40_v15` too), and all three read **`leading
  b2_not_delivered`**: the input was ordered but not delivered in time.

  | arm | b2 share of lost units | draws where b2 is largest | lead | runner-up |
  |---|---:|---:|---:|---|
  | `k5_rf5` | 0.584 | 1.000 | 0.409 | b4 contention |
  | `f40_def` | 0.560 | 1.000 | 0.377 | b4 contention |
  | `f40_v15` | 0.551 | 1.000 | 0.361 | b4 contention |

  The b2 sub-cause is `late` (0.448 / 0.489 / 0.505 of b2). Rejected input orders (displaced, ttl, no_fit) together
  are about as large.
- **Change with the TTL.** b2 falls from 2 → 3 (−224.5 / −200.2 / −198.1 lost units per episode) and from 3 → 4
  (−140.7 / −121.0 / −88.8). The other falls are tiny: b1 for the bar and b3 for the learned stacks, both 2 → 3.
  Every other class is level; c outbid and a capacity rise, but under the floor.
- **TTL 10 (limit case).** Deliveries are level with TTL 2 (+111.8 / +2.3 / −3.1) and below TTL 4. c outbid grows to
  0.30–0.32 of lost units, and the learned arms read `no_single_cause` (b2, c). This is the "flat" branch: time is
  not the limit.
- **Chain timing.**
  - The assembler holds at once 0.86–0.88 of the time.
  - For 0.98–0.99 of the b2 units an order for the intermediate was already live, but 0.64–0.70 of those orders
    were rejected.
  - Slow step: the intermediate supplier. It accepts at once 0.58–0.59 of the time and never 0.17–0.18, rejects
    0.29–0.34, and its mean delivery lag is 0.84–0.98 cycles against a minimum of 0.
  - Funding lag is always 0 or never. A third of the intermediate makers' raw orders are never funded.
- **Fund.** 0.25–0.27 of the fund is spent, and 0.23–0.24 of the asks go unmet, all of which budget unspent elsewhere
  could have covered. The intermediate producers get 0.29 of the fund against 0.43 of the asks, and about half their
  asks go unmet. The blocked shortfall over budget is 0.15–0.19 at TTL 3 and rises with the TTL.
- **Branch: (b2) late, slow step upstream.** The closest sub-branch is acceptance upstream (entry 36), a candidate.
  The fund cross-check fires: the fund's split is a candidate cause, and fund-rule variants as diagnostic arms are
  the next read D5 names. The raw-order-lag sub-branch is not measured by these tables. Nothing is tested, and the
  stacks were built at TTL 2.

_Outcome under the budget-first fund (EXP-0146, 2026-11-30, add-ttl-under-budget-first; diagnostic): **`no_lever`**._
- Under `spend_cutoff` (ADR-0068) a longer lifetime still delivers little at 12 producers: TTL 3 +3.4% (hand-written
  stack) and +2.4% (learned stack), TTL 4 +5.5% / +3.8%. Both stacks read `minor`, and the hand-written stack has 2
  deaths in 192 episodes against 0.
- About a fifth of the expired units are saved in both halves (waiting for inputs or not); half become deliveries.
  Displaced orders and held stock rise.
- **Next (D5):** TTL 2 stays. The expired units are diagnosed from the recorded events before another lever is
  proposed.

## 43. The fund's split starves the intermediate level

_Added 2026-11-30 (add-fund-rule-diagnostic, task 1.4). Check run: EXP-0143 (task 2.1, 2026-11-30)._

**Problem in plain English.**
- Each cycle half of the emission goes to the investment fund, which pays for every input and investment order
  producers place (ADR-0025). Stage 1 splits it across producers in proportion to their cut-off prices; stage 2
  spends each producer's share on its own orders. Budget a producer does not spend is lost.
- Cut-off prices differ by chain level: 13–15.5 for final producers, about 1 for intermediate producers, 2.1–2.4
  for raw producers. So in EXP-0142 (entry 42) final producers received 86% of the fund and spent about a fifth of
  it, while intermediate producers received 9–10%, spent most of it, and had 46–58% of what they asked left
  ungranted. Only 24–30% of the fund was spent per cycle while 22–32% of the asks went unmet, and in almost every
  cycle the unspent budgets would have covered every unmet ask.
- 30–37% of the intermediate producers' raw-input orders are never funded at 12 producers (46–51% at 42), and a
  funded raw order is accepted 97–99.9% of the time. So the raw step fails on funding, not capacity, and the slow
  step EXP-0142 found (the intermediate supplier) may be starved by the split.
- Nothing recorded says what deliveries would do under another split: EXP-0142 measured today's stacks under
  today's rule only.

**Discriminating check** (`train/m6_fund_rule.py` + `eval/fund_rule_trace.py`; the world setting `fund_rule`,
ADR-0064; CLAUDE.md "Fund rule diagnostic"; pinned to v33 `41449012…`; real runs on a Hetzner x86 `ccx33`):
- Replay EXP-0139's locked selection at TTL 2 (12 producers deciding: 48 worlds × 2 episodes × replicates 0 / 1,
  horizon 100; 42 producers reported) for the bar `k5_rf5` and the deployed learned stack `f40_v15` (deciding),
  neither rebuilt, under three fund rules on the same world-episodes: `cutoff` (today's), `cutoff_spill` (today's
  split, then the tokens nobody was granted fill the asks still unmet) and `all_asks` (every ask granted whatever
  the fund holds: a ceiling that creates tokens, never a candidate rule).
- The run is invalid unless every `cutoff` row equals EXP-0139's, every new-rule twin equals its unobserved play,
  the fund identities hold on every cycle, the copied ordering step the new rules run through equals today's at
  full horizon, and every row ran under its own rule.
- Readings per stack at 12 producers, from delivered units: the prize of each rule against `cutoff` (`gains` /
  `level` / `loses`, floor 3 SE over worlds); `cutoff_spill`'s reading `lever` (gains ≥ 5% with no side-effect
  guard worse), `minor`, `none` or `harmful`; what binds, from the ceiling: `funding_not_the_limit`,
  `split_binds` (the spill reaches the ceiling), `size_binds` (asks exceed the fund) or `overfunding_hurts`.
- Reported beside them: who gets the fund, raw orders never funded, supplier acceptance, the nine cause classes,
  chain timing, outbidding at the supplier's auction (a topped-up order bids higher), 42 producers.
- Every reading is diagnostic: the worlds were read by EXP-0139 to EXP-0142, and both stacks were built under
  today's rule (neither trims its asks to its budget, so the prize is "the same asks, more of them funded").

**Outcome branches** (design.md D6 of add-fund-rule-diagnostic, total by precedence on `f40_v15`; the bar is
reported beside it; each names a candidate, none is adopted):
1. **`cutoff_spill` harmful:** the rule stays; the side effect is diagnosed first.
2. **`cutoff_spill` lever:** the director brings the fund-rule options to the user (a fixed spill rule, an
   adaptive split, a fund agent) with an ADR, naming what binds beside it. Adoption then needs rebuilt stacks, a
   read on fresh worlds and the user's decision on the gate's baseline.
3. **`cutoff_spill` minor or none,** by what binds:
   - `size_binds`: the asks exceed the fund; the director brings the emission's split and the cost of an input
     unit to the user.
   - `split_binds`, `funding_not_the_limit` or `overfunding_hurts`: funding is not what limits these stacks. The
     located limit left is what producers ask for (EXP-0142: the assembler's blocked inputs within budget and not
     ordered); the director brings input buying with demand visible upstream to the user.
4. **Fewer than 2 worlds (`undefined`):** no branch.
- `overfunding_hurts` is also reported on its own under any reading, with the outbid and investment tables: a
  larger fund would cost deliveries. The bar and the learned stack disagreeing is reported as such; the stacks
  having been built under today's rule is the first suspect.

**Outcome (EXP-0143, 2026-11-30; diagnostic):** branch 2 for both stacks: `cutoff_spill` reads **`lever`**, and what binds is **`split_binds`**.
- **Prize at 12 producers** (learned `f40_v15`, deciding / bar `k5_rf5`):
  - +647.5 units per episode (+16.6%, 3 SE floor 262.7) / +843.0 (+24.9%, floor 328.4).
  - All 48 worlds gain, and no guard is worse.
  - Run-down rises +0.026 / +0.052, under its floor; EXP-0139's strict rule, reported only, would flag it.
  - Starvation falls by a third.
- **The ceiling.** `all_asks (ceiling)` equals `cutoff_spill` on every world at 12 producers: the unspent tokens always covered every unmet ask. Even then only 0.29–0.30 of the fund is spent.
- **42 producers (reported).** +21.7% / +35.0%; the ceiling gap is within noise.
- **So the split starves the intermediate level, not the fund's size.** Under the spill:
  - raw orders never funded fall from 0.30 / 0.32 to 0;
  - the intermediate supplier's at-once acceptance rises from 0.61 to 0.80;
  - investment rejection falls from 0.12 to 0.001.
- **Not from outbidding.** Consumer bids never meet input bids, and investment bids displaced below an input bid fall to 0.
- **Next (candidate).** The director brings the fund-rule options to the user (fixed spill, adaptive split, fund agent) with an ADR. Adoption needs rebuilt stacks, a read on fresh worlds and the user's decision on the gate's baseline; the learned edge over the bar shrinks from 502.7 to 307.3 units per episode under the spill.

**Follow-up check: does the spill rule's gain carry to fresh worlds? (add-fund-rule-confirmation, task 1.3; run
cancelled.)**

_Question in plain English._ EXP-0143 found that letting the fund's ungranted tokens top up the asks still unmet
(`cutoff_spill`) delivers 17–25% more at 12 producers and 22–35% more at 42, on every world. But those worlds had
already been read by EXP-0139 to EXP-0142, so the result is diagnostic: a rule picked on worlds that were looked at
many times may not hold on worlds nobody has seen. Before the rule is proposed for adoption (an ADR and the user's
call, with the gate re-screened), the same comparison has to hold on fresh worlds, with the side effects checked,
and on the gate's own development worlds as a report of which way the gate's reference would move.

_Check_ (`train/m6_fund_confirm.py` + `eval/events/analyses/fund_identities.sql` / `fund_tables.sql`; CLAUDE.md
"Fund rule confirmation"; pinned to v34 `7400b717…`; real runs on a Hetzner x86 `ccx33`):
- Fresh worlds under the atlas name `m6-fund-v1`: a screen with the bar under today's rule picks worlds with
  ρ > 0.28 where the bar stays alive and fills < 0.95 of consumer orders (48 at 12 producers, 24 at 42; floors 36 /
  16), locked before any reading job. On them the deployed learned stack `f40_v15` (deciding) and the bar `k5_rf5`,
  neither rebuilt, play `cutoff` and `cutoff_spill` on the same world-episodes (2 episodes × 2 replicates, horizons
  100 / 200). Their seeds are reserved as source `m6_fund` in the third seed tier.
- Reported apart, never deciding: both stacks under both rules on registry v2's 24 development gate worlds (first
  three episode seeds, replicate 0, horizon 100; 288 episodes). Sealed and reserve worlds are refused.
- Every reading job is recorded in the event store. A twin, the same job unrecorded, must equal it (replicate 0 at
  12, 8 worlds at 42, two gate worlds per size; both rules and stacks). The fund identities are checked on every
  cycle by a query over the recorded grants, under both rules: no producer's stage-2 grants above its budget, total
  grants within the fund, no order above its target, no extra grant under `cutoff`, extra grants only to orders
  stage 2 left below target under the spill. Any miss, a digest difference, a row under the wrong rule or a dataset
  that differs from its manifest makes the run invalid. If recording itself fails in the timing step, the read runs
  unrecorded and names those checks as dropped.
- Readings per size and stack by EXP-0143's rules unchanged: the prize of the spill over today's rule (floor 3 SE
  over worlds), the guards (run-down, starvation, deaths), and the label `lever` (gains ≥ 5% with no guard worse),
  `minor`, `none` or `harmful`. A size confirms when `f40_v15` reads `lever` there and the bar is not `harmful`
  there. Overall: `confirmed`, `confirmed_12_only`, `confirmed_42_only`, `not_confirmed`, or `undefined` when a
  size's screen stops below its floor.
- Reported from the event store: who gets the fund and how much of it is spent, asks unmet after stage 2 and after
  the rule, cycles where the pool did not cover every unmet ask, input orders never funded, held stock, investment
  rejection, lost units by reason, the learned stack's edge under each rule, and what recording cost.

_Outcome branches_ (design.md D7 of add-fund-rule-confirmation; each a proposal, nothing adopted):
- **`confirmed`:** the director brings an ADR to the user proposing `cutoff_spill` as the rule of new world sets
  (existing sets keep today's rule and stay reproducible), with what adoption needs: the gate's registry, roster and
  parameters re-screened under the rule (gate v3; each a human gate), the learned stack rebuilt or re-read under it,
  and the side effects (held stock, run-down).
- **`confirmed_12_only` or `confirmed_42_only`:** to the user with the size that failed and its cause, read from
  the recorded events, before any proposal.
- **`not_confirmed`:** EXP-0143's gain did not carry to fresh worlds; the difference between the two world sets is
  diagnosed from the events and EXP-0143's rows first.
- **`undefined`** (a size below its floor of worlds): no reading; the director decides on a wider pool for that
  size.
- The result cannot say what the roster's hindsight baseline does under the rule (two stacks on the gate's worlds
  show the direction only), nor anything about sealed worlds; the stacks were built under today's rule.

_Outcome_: run cancelled by the user 2026-11-30 (spill rule no longer a candidate); change parked, fresh worlds
`m6-fund-v1` never played and stay reserved.

**Follow-up check: does the restored budget-first fund deliver? (add-budget-first-fund-diagnostic, task 1.4.)**

_Question in plain English._ Today a producing agent orders before it knows its budget, and the tokens on its input
and investment orders are fixed costs, so the fund's share never reaches the prices upstream (the user's critique of
2026-11-30: no order without money). The user restored the original mechanism as a diagnostic world setting
(`fund_mechanism`, ADR-0066): every producer's budget is set at the start of the cycle, before it orders, by the
previous round's cut-off price (an equal share without history; `spend_cutoff`, the candidate), and spent whole over
its orders in proportion to their costs, with no cap at the cost. `spend_receipts` (shares by averaged receipts with
an equal floor) is reported beside it. The question is whether the rule-based stack delivers more under the restored
mechanism than under today's rule, and how it stands against the spill rule EXP-0143 measured.

_Check_ (`train/m6_fund_budget_first.py` + `eval/events/analyses/budget_first_identities.sql` /
`budget_first_tables.sql`; CLAUDE.md "Fund budget-first diagnostic"; pinned to v35 `f69557c2…`; real runs on a
Hetzner x86 worker, the largest dedicated type that creates):
- EXP-0143's world-episodes at TTL 2 (EXP-0139's locked selection; 12 producers deciding, 42 reported), the bar
  `k5_rf5` (deciding; its planner asks within its budget, investments included) and the learned `f40_v15` (reported:
  outside its training range), neither rebuilt, under both mechanisms. References: EXP-0143's recorded rows under
  `cutoff` and `cutoff_spill`, a seeded sample of 8 of them replayed first (`--mode references`) and equal.
- Every job is recorded in the event store; twins (the same job unrecorded) must equal their recorded play, and a
  twin difference or a recording failure cuts recording for the whole run (checks named as dropped). The mechanism
  identities hold on every cycle by a query: one budget per producer, budgets summing to the fund, each producer's
  grants equal to its budget when it asks, each budget the quota of its share recomputed from the previous cycle's
  recorded state, and that state tied to the auction (receipts = the accepted bids' tokens, the held cut-off price =
  the lowest accepted price).
- Readings for the bar at 12 producers by EXP-0143's rules: against today's rule `lever` / `minor` / `none` /
  `harmful` (3 SE floor, 0.05 line, guards against `cutoff`); against the spill rule `above_patch` /
  `matches_patch` / `below_patch` (guards against the spill named, never stopping); the two mechanisms against each
  other. Reported: budget shares by chain level over time, prices by level, asks over budget, producers at the
  floor, displaced bids by kind and buyer level, restoration lost to dearer bids, run-down, held stock, 42 producers.

_Outcome branches_ (design.md D7, by precedence on the bar's `spend_cutoff`; each a proposal, nothing adopted):
- **`harmful`, or a guard worse than under `cutoff`:** stop; the side effect is diagnosed from the events first.
- **`below_patch` (a `lever` below the patch included):** the restored mechanism loses units the spill rule keeps;
  if `spend_receipts` does not, the share signal is the suspect; the events say which orders lost their place; the
  user decides between a learned allocation and the spill rule.
- **`lever` with `matches_patch` or `above_patch`:** the director writes the adoption record for the user (the
  restored mechanism as the rule of new world sets, the budget in the producing agent's observations, the stacks
  rebuilt, the gate re-screened) and revises add-fund-rule-confirmation to confirm it on the fresh worlds.
- **`minor` or `none`, not below the patch:** no branch named; the director reads the tables and brings it to the
  user. **Undefined:** no branch.
- The result cannot say what a learned allocation reaches; the constants of `spend_receipts` are untuned; the
  worlds were read before.

_Outcome (EXP-0144, 2026-11-30; diagnostic): **`stop`**._
- **Bar, `spend_cutoff`:** `none` against today's rule (+8.9 units per episode, floor 216) and `below_patch` against
  the spill (−834, −19.7%).
- **Guards worse than under today's rule:** deaths (2 → 4 of 192; share rise 0.0104 > 0.01) and run-down (+0.078, at
  its floor). Both crossings are marginal.
- **`spend_receipts`:** the same.
- **Learned stack (reported, outside its training range):** `lever` +17% / `matches_patch`; it orders past its
  budget in 18.5% of its producer-cycles.
- **What the tables show:** the bar's intermediate level asks for about a fifth less under its own budget than under
  the spill, and its TTL losses rise 1,620 → 2,257 per episode. The shares settle at about 0.57 / 0.19 / 0.24
  (final / intermediate / raw), with raw leaving two thirds of its share unspent.
- **Next:** the side effect, and in which cycles the budget binds the planner, are diagnosed from the recorded events
  first; nothing adopted.

_Outcome of the stop's diagnosis (EXP-0145, 2026-11-30; design.md D9; diagnostic): **`cap_is_cause`**._
- **The check:** the bar under each mechanism with its planner uncapped (asks and investments as under today's rule),
  the same world-episodes; every row proves the cap off.
- **12 producers, `spend_cutoff`:**
  - cap effect +858 units per episode (+25%, floor 342);
  - `lever` against today's rule (+867);
  - `matches_patch` against the spill (+24, floor 59);
  - no guard worse (deaths 0 against 2).
- **Also:** `spend_receipts` and 42 under `spend_cutoff` read the same. At 42 `spend_receipts` the cap effect is inside
  its 24-world floor.
- **Where the units come from:** TTL losses fall from 2,257 to 1,632 per episode (spill: 1,620). The intermediate
  level's asks return to the spill's (25.3k against 19.8k).
- **The cost:** the uncapped bar asks past its budget in 17% of producer-cycles (35% at the intermediate level).
- **So EXP-0144's stop came from the planner rule (D1.3, ruling 6), not from the mechanism.** Next (a proposal): the
  director brings the adoption record to the user with "a budget prices a producer's orders; a configured cost never
  caps a quantity".

## 44. An event replay of a recorded episode stops: the producers acted in another order

_Added 2026-11-30 (add-producer-market-observations, re-key round; found while building task 1.3's parity on a hand-built
world)._

**Problem in plain English.**
- The env lets agents act in its own order: producing agents by sorted id. The event replay
  (`eval/events/replay.py`) used to call them in the system's order, which is the configuration's order.
- Family worlds name producers `p<level>_<i>`. With one-digit indices (12 producers) the ids sort in configuration
  order and the two orders coincide. With two-digit indices (42 producers) they do not: the configuration lists
  `p0_0, p0_1, p0_2, …`, the env acts `p0_0, p0_1, p0_10, p0_11, …`. Hand-built worlds and world-space draws can differ
  too. When the orders differ, the event replay placed the producers' orders in another sequence, so the order ids
  differed and it stopped with an unknown order id ("order id [o5] not found for agent [pM]" on a hand-built world;
  "order id [o24] not found for agent [p1_2]" on `record.world_config(3, producers=42)` at horizon 3). Before the fix
  every event replay of a 42-producer episode would have diverged. None had run: the event slice's 42-producer replay
  sample (add-event-store D9, task 3.1) never ran outside a 12-producer dry run, and no experiment record claims one.
- The record holds the order: rows of one cycle carry `seq` in the order they were written.

**Check.** Run an event replay of a recorded episode of a world whose producer ids do not sort in configuration order (e.g. the
configuration's producer list reversed), on the plain auction and on producer turns, and compare every replayed table
with the recorded one (`replay.compare_rows`). Also compare the first cycle's `producer_command` rows' producer order
with the sorted ids.

**Outcomes.**
- Rows equal: the event replay follows the recorded order. Since 2026-11-30 it does: producers' commands, fund-turn scores,
  ordering commands and accept-turn decisions are replayed in the order their rows were recorded, then any agent
  without a row in the system's order (`replay._acting_order`; `tests/test_event_replay.py`,
  `test_replay_acts_in_the_recorded_order_not_the_configuration_order` on a reversed configuration and
  `test_a_42_producer_family_world_replays_only_in_the_recorded_order`, both failing under the configuration order).
- Rows differ or the event replay stops: some decision is replayed in another order than recorded; find the table whose
  rows differ first and replay that decision in its rows' order.

## 45. Consumer orders expire and a longer order lifetime barely helps

_Added 2026-11-30 (add-ttl-under-budget-first, D5's branch `ttl2_stays_diagnose_expired`; EXP-0146, director's
addendum 2)._

**Problem in plain English.**
- Under the budget-first fund the largest loss of both stacks is consumer orders that expire: a final producer
  accepted the bid and did not make it within the order's lifetime (1,632 units per episode for the hand-written
  stack at 12 producers).
- Letting orders live 3 or 4 cycles removes a fifth to a quarter of them, and only half of that becomes deliveries
  (EXP-0146: `no_lever`).

**Check.** On a recorded dataset run `experiments/EXP-0146-m6-ttl-budget-first/director/expired.py <size> <arm>
<ttl> <episodes>` and `expired2.py <arm> <ttl>` (event record only, one episode at a time). They give: the input
units the accepted consumer bids need against the input units ordered and delivered; the fate of input orders by
the buyer's recipe level (delivered with its lag, expired at the supplier, lost on price, did not fit); for the
expired bids, the fate of the buyer's input orders placed while they waited; expired share by bid size and price.

**Outcome branches.**
- **Delivered input units fall short of the accepted need, and the final producers' input orders arrive late or
  expire at the intermediate suppliers while raw orders arrive in the same cycle** (EXP-0146: 77% delivered, 46% in
  the same cycle; raw 87%): the cause is the supply of intermediate products, not the consumer order's lifetime.
  A longer lifetime does not address it. Levers that do are world rules or agent abilities (finished-goods stock, a
  lifetime chosen per order, acceptance and routing that look at inputs) and go to the user.
- **Expired bids are larger and cheaper than completed ones** (EXP-0146: 8.8 units at 6.8 tokens per capacity unit
  against 5.9 at 12.4; expired share 7% to 44% by size): the priority by price works against large orders, because
  a consumer's balance does not grow with its order. A rule question for the user.
- **Producers hold stock below their inventory limit, and most of it is of products the next cycle's bids do not
  need** (`director/expired3.py`; EXP-0146: the limit is reached in 3% of producer-cycles, about 60% of held stock
  does not match, the matching part covers about 80% of the need): the buyer cannot see which product will be asked
  of it; the inventory limit is not the lever. Points at demand visible upstream (the market view, ADR-0067).
- **Input orders are delivered in the same cycle and the accepted need is covered, yet orders expire:** not this
  cause; look at capacity held by reservations (DIAGNOSTICS 41).


## 46. Under partial delivery the potential Φ undercounts split deliveries

_Added 2026-11-30 (add-partial-delivery, ruling 1; ADR-0069)._

**Problem in plain English.**
- Under the world rule `partial_delivery = by_part` a completed part of a split order counts in the delivered units
  in the cycle it completes, whatever happens to the other parts.
- `env/potential.py` (the Φ team reward and its per-producer credit, pinned by pre-registration v28) was written for
  all-or-nothing orders: its units term reads `consumer_completed_units` and so sees the parts, but its per-producer
  credit keeps only whole-order completions and its count of starved consumers adds a consumer's units only when an
  order completes whole. Under the rule both miss the delivered parts of orders that resolve `partial`.
- Episode statistics (units, fill rates, the guards: deaths, run-down, starvation) count the parts; only Φ and the
  tools that read it (the signal-terms read, Φ-trained policies) undercount.

**Check.** On a world under the rule with a splitting orderer, compare `PotentialTracker.producer_units` summed over
producers with `consumer_completed_units` per cycle, and its `starving` count with the episode statistics' consumer
fill rates (`consumer_fulfilled_units` / `consumer_ordered_units` against the line Y).

**Outcome branches.**
- **They differ only in cycles where an order resolved `partial`:** this cause. Do not read Φ, its credit or its
  starving term on such worlds; the rebuild of the learned stack gets a new potential function beside the pinned one
  (v28 is not retired for it).
- **They differ without a partial resolution:** another cause; check that the system was given the rule
  (`domain.partial_delivery.apply`) and that whole orders still complete in one part.

## 47. A hard world is hard only because no hand-written producer expands its inventory limit

_Added 2026-12-01 (add-gate-v3, R9 ruling 19; EXP-0151, the director's ablation)._

**Problem in plain English.**
- A world looks hard (the best hand-written stack fills 50 to 90% of the ordered units) and a blind or random member
  comes close to the planners or passes them.
- On the gate's hard families under `spend_cutoff` + `by_part` the planner `k5_rf5` holds its input stock at its
  inventory limit and almost never expands the limit. Its buy-ahead buffer is then too small for the load, inputs
  are missing when an order arrives, and the three-step chain misses the order's lifetime.
- The random producer expands the limit about every other cycle. On the wide worlds (14 producers per product) that
  alone puts it ahead of every planner (EXP-0151: 0.978 of the best member on average against 0.883).

**Check.** Play the world with the planner as it is and with its inventory-expansion toggle forced on every cycle
(`experiments/EXP-0151-gate-v3-screen/director/inventory_ablation.py`; arms in the process only), same episode and
router. Compare units, fill, the full-order share, held units per cycle and the end stock against the limit; force
the upgrade toggle on as the control.

**Outcome branches.**
- **Units rise clearly with the expansion forced on, not with the upgrade** (seen: +24% on a wide 42-producer world
  in 40 cycles, +40 to 45% on two loaded 12-producer worlds in 100; held stock 3 to 4 times higher): the world's
  hardness is the inventory limit. A hindsight baseline without an expanding member is too low there; a reading on
  such worlds says how well a stack manages stock, not how well it coordinates. Whether stock is free, guarded or
  costly is the user's decision (the emulation and what the gate measures).
- **No rise:** the limit does not bind; look at DIAGNOSTICS 45 (input timing, price priority) and 41 / 42.
- **The stock sits at its limit in few producer-cycles** (3% on the standard worlds, EXP-0146 addendum 2): the
  entry does not apply to that world set.

## 48. A gate's absolute side-effect lines are hollow for some worlds and out of reach for others

_Added 2026-12-01 (add-gate-v3 R11; EXP-0154, the director's read of the screen's rows)._

**Problem in plain English.**
- A gate screen derives the run-down line X and the starvation line Y as low quantiles of the values of the
  members that set the hindsight baseline, and a candidate may not cross them once.
- When the worlds of one sample differ widely in how much the best hand-written member delivers, one line cannot
  fit them: it is far below what the good worlds' members do and above what any member reaches on the hard ones.
- A member with a very different side-effect profile that wins a few episodes within noise can move the line by
  itself (EXP-0154: a `random`-producer member won 3 of 42 `ws_wide` episodes by 0.3 to 0.5% and set X at 0.281
  where the planners sit at 0.65 to 0.78).
- Where the hindsight baseline is saturated the quantile sits next to 1 and the line no longer means what it is
  named for (Y 0.990 on the guard worlds).

**Check.** From the screen's `episodes.csv`
(`/srv/research/tokenomics/experiments/EXP-0154-gate-v3-screen/director/guards_0154.py`,
`guard_options_0154.py`, stdlib only): per world-episode, does the member that sets the hindsight baseline pass
both derived lines; how many played members pass both; which members sit at or below X (`x_members` in
`screening.json`) and by how much they lead the runner-up against the replicate standard deviation; the same
counts with one X / Y for the whole set.

**Outcome branches.**
- **No member passes both lines on a share of world-episodes, or a line is set by a member that leads within
  noise** (seen: 64 of 256 world-episodes; X of `ws_wide` 0.281): the absolute lines are not frozen. Guards go
  paired against the member that sets the baseline on the same world-episode (ADR-0072, R11). What the gate
  measures is the user's decision.
- **Every world-episode has passing members and the members behind the line lead clearly:** the lines are frozen
  as derived.
- **Only one family is affected and its worlds are alike:** look at that family's selection first (DIAGNOSTICS 47
  for a hollow hindsight baseline).

## 49. A sized run hits its hard stop while most of its jobs are done, and few rows land

_Added 2026-12-01 (rebuild-learned-stack 2.2, EXP-0156 attempt 1)._

**Problem in plain English.**
- A run is sized from a timing step that plays a few sample jobs. If the sample leaves out the kind of job that
  costs most, the stop (1.5 × the estimate) is too short, and the run is killed while the expensive jobs are still
  solving.
- If the driver writes rows in submission order (`ProcessPoolExecutor.map`), every finished job queued behind an
  unfinished one is lost when the run is killed, even when its own work (for example a saved trace) is complete.
- From the outside the two look like one symptom, "jobs ran 25× slower than timed". So does a third cause:
  oversubscribed threads (a library starting its own pool in every worker process, DIAGNOSTICS 9).

**Check.**
- Compare the timestamps of what each job writes when it ends (traces, per-job files) with the rows written.
  Finished jobs with no row = ordered writing.
- List which worlds or families the timing step played, against the run's job list by family and size. Then find
  the jobs that never finished.
- For thread oversubscription: one job alone and two at once, on the VM, recording the peak thread count per
  process (`/proc/self/status` Threads) and the seconds.

**Outcome branches.**
- **Finished jobs without rows, and the unfinished jobs all belong to one family the timing never played** (seen
  in EXP-0156): every job of the 12-producer size finished in 23–95 s, but its rows waited behind the `ws_wide`
  jobs at 42 producers. Those ran more than 510 s each, against 196 s timed on a `ws_loaded` world. Write rows as
  jobs finish (`as_completed`, or the order key in the row); time one world per family and size under the run's
  parallel load; play the deciding size first.
  To see why one family costs more, build each program of the job without solving and compare its size with the
  timed world's (EXP-0156 `diagnostics/lp_size.py`). There, `ws_wide`'s programs before `C_all` were 2–4× the
  `ws_loaded` timing world's in non-zeros, and scaling the measured seconds linearly by size already passed the stop.
- **Thread counts above 1 plus the job's own, and two-at-once slower than alone:** pin the library's threads
  (DIAGNOSTICS 9). Not this case. scipy's `linprog(method="highs-ipm")` ran single-threaded (peak 2 threads: the
  main thread and the poller). One `ws_loaded` 12-producer chain took 32.7 s alone and 34.1 / 34.4 s two at once on
  the 2-vCPU VM. With HiGHS pinned to 1 thread it took 33.1 s alone and 34.6 / 35.0 s two at once, with identical
  values.
- **Neither:** look at memory (RSS against the box's RAM, swap) and at the job mix per worker.
- **A re-solve from a saved trace that must equal a recorded value exactly** (EXP-0156 attempt 2): a trace round trip
  reorders the LP; exact-equality proofs must replay in memory. The JSON round trip with sorted keys changed C_all by
  2 × 10⁻¹² absolute on the same play. Re-solves from traces compare within a tolerance (`NEST_TOL`).

## 50. A planner teacher on visible demand only falls far below the hand-written stack it should teach

_Added 2026-12-02 (rebuild-learned-stack 3.1, ruling 23)._

**Problem in plain English.**
- A program that plans only the orders it can see buys inputs only for them. Every consumer product here is a
  three-step chain (raw, intermediate, final) and an order lives two cycles, so an order open now can be served only
  from inputs bought before it was placed (EXP-0141's structural fact: r about 0.015).
- Such a program buys nothing ahead. It eats the starting stock and then delivers far less than the hand-written
  stack, which keeps several cycles of input use in stock (buy-ahead).
- It can look like a routing or accept problem, because the planner's routing and accept decisions are where the
  shortfall shows (declines, rejected consumer orders).

**Check: the swap table plus held stock.**
- Play the planner and the reference stack on the same world-episodes. Then play every mix of their three decisions:
  buying (input quantities) × routing × accept, each from the planner or from the reference (8 cells).
- When the reference buys and the planner routes, fix the reference's asks in the program (`rb_teacher` mode
  `kbuy`). Otherwise the planner routes the reference's orders by its own buy plan, and the cell is confounded.
- Record held stock per cycle beside units.

**Outcome branches.**
- **The planner's buying alone, with routing and accept left as the reference's, costs most of the gap, and held
  stock falls several-fold** (seen in 3.1's first check, two V worlds at 12 producers, horizon 100: 1,216 / 3,255
  units against 3,629 / 8,881; held stock 32 / 88 against 422 / 764 per cycle): the program lacks future demand.
  Give it a forecast and later asks (ruling 23, the forecast planner). Fixing the reference's buying instead would
  leave the room the hindsight ceiling found in input buying untaught.
- **Under equal buying, the planner's routing or accept loses to the reference's beyond 3 SE:** that decision is
  the cause. Look at the declines by plan (later / never), the whole-bid accept rule, and the rounding of planned
  splits.
- **Neither loses under equal buying, and the forecast planner still trails:** the forecast is the limit. Compare
  `rb_teacher_future` (the same program on the realised demand) with `rb_teacher`; the difference is what a better
  forecast could give.


## 51. A planner run with another stack's asks fixed has no solution in its first cycles

**Problem in plain English.**
- The forecast planner can be played with `k5_rf5x`'s input asks fixed as this cycle's asks (`rb_teacher` mode `kbuy`,
  the swap table's "reference buying"). The program then has to make every asked unit within the order's lifetime.
- In the domain an ask that its supplier cannot make in time simply expires. In the program it cannot, so when the
  supply pipeline is still empty (the first cycles of an episode) the program is infeasible.
- An infeasible cycle leaves an empty plan: nothing is routed by plan and the planner's accept declines every bid. The
  loss starts there and propagates for about 20 cycles (EXP-0159: about 40% of the `kbuy` routing residual on a world
  with 2 infeasible cycles; on worlds with many it dominates).

**Check: tag the program's rows by constraint and drop one group at a time** (local, seconds; the trace script tags
each `_Lp.le` / `_Lp.equal` call with its source line in `rb_teacher.build_plan` and re-solves without each group;
then a deletion filter inside the culprit group).
- EXP-0159, `calm-064` episode 1007656577, cycle 1 (HiGHS: infeasible): dropping the fixed asks' lower bounds, the
  input-stock rows (consumption ≤ stock) or the stock balance restores feasibility; dropping supplier capacity, the
  inventory rule at the ask or the ask cap does not. The minimal set of fixed asks is 7 of 32: the composite-input
  asks of the downstream buyers (products 10–12, 6–14 units each, 78 in all), which their makers cannot make by
  t + TTL from the input stock they hold plus what can reach them.

**Outcome branches.**
- **Only fixed lower bounds and input stock conflict** (as above): the formulation forces asked = made. Let the
  program leave asked units unmade (an upper bound with the unmade remainder expiring, as in the domain); the fixed
  asks stay `k5_rf5x`'s.
- **Capacity or the inventory rule conflicts:** the fixed asks exceed what the program allows a buyer to ask; check
  that the asks are decoded as the env decodes them (ADR-0025's cap) before fixing them.
- **The program is feasible but the routing still trails:** the loss is the planner's solved routing around foreign
  asks (EXP-0159: about 60% of the residual on `calm-064`), not the start.

## 52. A planner teacher runs capacity down while it is ahead or level in units

**Problem in plain English.**
- The forecast planner takes the hand-written gates' investment orders as fixed work, and its program schedules that
  work wherever it fits in the order's lifetime, often in the last cycle. The accept turn declines a bid whose work the
  plan does not schedule now, so a restoration bid placed at t is declined at t and t + 1 and cleared at t + 2.
- The gates do not reorder while an order is open, so each producer restores once every three cycles instead of every
  cycle. Degradation runs every cycle and capacity runs down.
- A delayed bid is not a rejected order: the investment rejection rate stays low (EXP-0159: about 0.001 on most
  worlds), and units can stay level or ahead for most of an episode. Only the capacity ratio shows it, and on a world
  with little slack the run-down ends in collapse (EXP-0159 `calm-082`: every forecast setting at 40–60% of R, two
  settings dead).

**Check: one traced episode, per cycle** (local, seconds): the capacity ratio of the planner and of R's member; the
investment orders placed, funded, accepted (at placement or later) and delivered; the investment bids the accept turn
declined; the first cycle the planner departs from R. Across worlds, the end-of-episode capacity ratio against R's
member beside the units difference.
- EXP-0159, `calm-082` episode 547602183: the planner declines 16 of 16 investment bids at cycle 1 (R accepts 11),
  accepts 15 of them at cycle 3; every investment order is funded; capacity ratio 0.77 → 0.27 by cycle 90 against
  R's 0.58–0.69. Of the restoration bids the accept turn declines, the plan schedules the work later for 620 of 642
  (`mean|5|0.5`; `mean|8|0.5` 649 of 653), every cycle from cycle 1; "never" declines are few (22 / 4), on 7 / 4
  cycles, mostly in the last 15 cycles. So the restorations are deferred, not refused. On T-hard 7 of the 11 worlds where `mean|8|0.5` is ahead end with a lower capacity ratio than R's
  member.

**Outcome branches.**
- **Investment bids accepted late, all funded, capacity below R's:** the accept rule defers investments. Accept an
  investment bid when it is placed (or weigh investment work early in the program) before a student copies the
  teacher; the gate's run-down guard reads this.
- **Investment orders unfunded:** the fund turn is the cause, not the accept turn; look at the budget split by chain
  level (DIAGNOSTICS 43).
- **Capacity level with R's and units still behind:** the run-down is not the cause; look at routing and buying
  (DIAGNOSTICS 50, 51).
- **The same defect in another window (the review of 8c7bf183):** the program's new asks cost a flat `EPS_BUY`
  wherever in their window the supplier makes them, so an ask planned at the window's end is declined by the supplier's
  accept turn at placement. Asks now carry the lateness tie-break the other work carries (`EPS_LATE × (τ − t)`):
  `rb_teacher` (`mean|8|0.5`) input asks accepted at placement 620 → 1,049 of about 1,500 (`calm-082`) and 665 → 1,239
  (`calm-009`). A second defect, restoration and upgrade of one product in one cycle sharing one plan (the gate orders
  keyed by buyer and product only), is fixed by keying them by kind. Check every window where work is fixed and
  nothing values being early: investments (fixed), asks (tie-break), consumer and open input work (tie-break already).
- **r_end below R's member, with restorations accepted at placement and more upgrades applied:** not lost capacity.
  r = current / max, and upgrades raise max, so the ratio falls while absolute capacity is equal or higher (EXP-0159
  `calm-064`: end capacity 6,601 / 9,124 against R's 4,607 / 5,444). Compare absolute current capacity, or r against
  the starting max, before reading run-down. The gate's run-down guard reads the ratio.

## 53. An imitation fit diverges: one head's loss explodes and the others freeze

**Problem in plain English.**
- A student trained to copy a teacher reads far below it, but the cause is the training, not the imitation: one head's
  loss grows by many orders of magnitude while the others stop moving.
- In the rebuild's stage 1 fit (`train/rb_imitation.fit_store`) the orderer head's cross-entropy against the teacher's
  split shares (near one-hot) or MWW weights has no bound on the logits; with Adam at lr 3 × 10⁻³ its weights grow and
  the message-passing rounds compound them, so the logits reach 10¹¹–10²⁶.
- The gradient is clipped over both networks together, so the exploding head takes the whole norm: the other heads'
  updates shrink to nothing (their losses frozen to the third digit) or, with Adam's step normalisation, turn into
  noise (their losses diverge too).

**Check: the per-epoch curves, then the checkpoint's outputs** (local, seconds):
- `reading.json` `reported.curves` (training and held-out loss per head and epoch): find the epoch where one head's
  loss leaves its range and whether the others freeze (identical values) or follow.
- Load the final checkpoint and one record: per-sample losses, the largest logits, the largest weights, the normaliser
  scales. Bounded inputs with astronomical logits mean the weights grew, not the data.
- Fit a small store (2 records, a few epochs) with the same code: normal there means the divergence needs the full
  run's steps.
- Trace the checkpoint against its teacher on one state set (local, horizon ≤ 20): saturated heads show as constant
  outputs (EXP-0158: the whole stack's input head exactly 0 on every decision, pre-sigmoid logits −7,800 to −19,000,
  gradient 0, so it buys nothing and delivers 0 units, default accept too; the split orderer's logits clipped to −B at decode on every row, so it routes uniformly).
- EXP-0158 attempt 4: split orderer 0.79 → 1.6 × 10⁸ at epoch 2 → 1.6 × 10¹⁹, the other heads frozen from epoch 3;
  whole orderer flat at 1.37 to epoch 5, then 11 → 46,000 with gates 0.06 → 1,070; checkpoint logits −5 × 10²⁶ (split)
  and 9 × 10¹¹ (whole); small store normal (orderer 1.22 → 0.35 in 144 steps).

- **The per-step check that decides** (EXP-0158's `fit_trace.py`): replay the fit exactly with a per-step record
  (loss per head, gradient norm per parameter group before the clip, the largest logit, non-finite values and jumps
  with their batches' sample ids), as run and with one change each (the exploding network under its own clip; a lower
  learning rate). EXP-0158: gradual growth, no single batch; the logits' spread within a slot is 2 × 10⁻⁷ of their size
  (a common offset at float32's resolution); its own clip still diverges; lr 1e-3 does not. The producer's share of
  the jointly clipped norm falls from about 0.7 to 1e-4–4e-6 once the orderer explodes: the other heads freeze (split)
  or drift (whole's gates, one epoch later).

**Outcome branches.**
- **The logits grow together (a common offset), gradually, and a lower learning rate stops it:** the loss is blind to
  the offset (a softmax is shift-invariant) and float32 eventually rounds the options' differences away. Centre or
  bound the logits, or slow the drift; a separate clip alone does not help (EXP-0158).
- **One batch makes the jump:** a degenerate sample or mask; inspect the batch's sample ids.
- **One head explodes and the others freeze or follow:** separate the heads' updates (an optimiser and clip per
  network or per head) and bound the exploding head (logits bounded, weight decay, a lower learning rate, label
  smoothing on near-one-hot labels); refit. The reading of the diverged fit is not a reading on imitation.
- **Every head drifts slowly together, no single explosion:** the learning rate or the clip is too loose for the run's
  length; compare a shorter schedule.
- **The losses are stable and the student is still far below:** the fit is not the cause; look at the labels
  (DIAGNOSTICS 34: offline agreement versus closed-loop play) and the features.

## 54. The hindsight ceiling's buying room above a planner is a cap the ceiling does not have

**Problem in plain English.**
- The hindsight plan ceiling (`eval/plan_ceiling.py`) says a world allows far more consumer units than a planner
  teacher delivers, so the planner looks far from what is attainable, and the room is read as something the planner's
  program misses (a forecast, a horizon, a constraint it gets wrong).
- But every policy acts through the env's action encoding, and decode caps each input ask at the producer's
  `max_replenish` (ADR-0025: the units of one input one buyer can order in one cycle). The planner's program carries
  that cap (`rb_teacher.build_plan`'s `ask_cap`); the ceiling's `C_buy` and `C_all` do not, so they may buy several
  times the cap of one input for one buyer in one cycle and make inputs far ahead.
- Seen first in EXP-0159 attempt 3 (rebuild ruling 34): on calm-010, shocked-258 and calm-109, C_buy 21,522 / 22,257 /
  16,762 against the teacher's 15,914 / 17,404 / 13,761, with the plays using about 20% of available capacity and stock
  far below the inventory limits.

**Check: the teacher's asks at the cap, then C_buy with the cap** (local, one episode per world, about 40 s, 0.4 GB;
scripts in `openspec/changes/rebuild-learned-stack/notes/3.1-scripts/`):
- `c_buy_cap_keys.py WORLD`: the teacher's input orders per (buyer, input, cycle) against `env.spec_.max_replenish`, and
  C_buy's bought units per (buyer, input, cycle made), summed over suppliers, against the same cap. EXP-0159 attempt 3:
  98% / 95% / 85% of the teacher's asks sit exactly at the cap (calm-010: 3,057 of 3,114, caps 8–14 units); C_buy is
  above it on 1,271 of 1,566 keys on calm-010, with 27.5k of its 43k bought units above it.
- `c_buy_capped.py WORLD`: C_buy solved as defined and again with one row per (buyer, input, cycle made) holding the
  bought units at the buyer's cap. EXP-0159 attempt 3: capped 16,220 / 17,517 / 13,676 against the teacher's 15,914 /
  17,404 / 13,761 (uncapped 21,522 / 22,257 / 16,762). The cap is cut per cycle the input is made, where the domain cuts
  per cycle it is asked; the two agree in steady state (calm-109's capped bound sits 0.6% under the teacher).
- `c_buy_trace.py WORLD OUT.json`: the per-cycle picture beside it (consumer units, assembly and input-making capacity
  used against available, stock against the limit, inputs bought) for R's member, the planner and C_buy.

**Outcome branches.**
- **C_buy with the cap falls to the planner's units:** the room is the ceiling relaxing the action space's cap, not
  something the planner misses. Whether the cap is a world rule (keep it, and add it to the ceiling's programs) or an
  encoding limit (widen it, which changes every stack's action space) is a question about the emulation, for the user.
  The planner needs no change and its grid no replay.
- **C_buy with the cap stays well above the planner:** the cap is not the cause; compare the capped solution's
  per-cycle buying and stock with the planner's plan (forecast horizon, the inventory rule at the ask, the lateness
  penalty).
- **The teacher's asks are not at the cap:** the cap does not bind for the planner; look at its program's other
  constraints first.

**Decision (2026-12-07, rebuild ruling 37).** The user ruled `max_replenish` an action limit, not a world rule, and it
is removed: ADR-0074's opt-in `replenishBound: headroom` bounds an input ask by the inventory headroom alone (decode's
joint rule), `max_replenish` staying the action's unit; the hand-written reference gains `k5_rf5x_nocap` (R = the
largest of the capped and uncapped members); the planner drops `ask_cap` under the setting; EXP-0159 attempt 4 replays
the grid, the funnel and `future` at H 5 under it, with the K check of C_buy's purchases (`eval/c_buy_keys.py`).

## 55. The VM's ledger verdict differs from a clean worker's: untracked data under a path a test names

**Problem in plain English.**
- A run's worker refuses at `worker_check` ("ledger not complete at HEAD") although `prelaunch.sh` passed on the VM
  for the same commit, or the reverse: the VM lists test files as affected that a worker plays as green.
- The affected-test selector (`scripts/suite/suite.py`) takes a test file's inputs from the modules it imports and the
  repository paths they name, and counts **untracked files** under those paths as inputs (`Repo.dirty`). On the VM such
  paths hold untracked data a worker never has: records pulled into an EXP directory before they are committed, a run's
  `local/` records (EXP-0158 attempt 5: 9.6 GB under `attempt-5/run/imit/local`, which `train/rb_accept_check.py`
  names). A test file played on the VM is then recorded with a digest no clean checkout reproduces.
- Seen 2026-12-07: the accept-head check's worker (179409110) stopped at `worker_check` on `test_rb_accept_check.py`,
  0.403 vCPU-h, after that file had been played on the VM; earlier, attempt 4's untracked pulled rows made the VM list
  five EXP-0159 test files as affected while a worker played one.

**Check:** run `scripts/suite/suite.py affected --why <test>` on the VM and look for untracked paths in the list; or
compare `suite.py check` in the working tree with the same command in a clean worktree of HEAD
(`GIT_LFS_SKIP_SMUDGE=1 git worktree add --detach <dir under /srv/research/scratch> HEAD`, `SUITE_ROOT=<dir>`).

**Outcome branches.**
- **The clean worktree's verdict differs from the working tree's:** this entry. Since 2026-12-07 `prelaunch.sh` runs
  its check in a clean detached worktree of HEAD (under `/srv/research/scratch`, removed on exit), so the gate before a
  worker sees what the worker sees (test: `scripts/suite/tests/test_suite_selector.py`). Until the selector counts only
  git-tracked content (the fix rides with the next due `full`), a test file whose inputs include untracked data is
  played on a clean worker, never on the VM.
- **Both verdicts agree:** the files are affected for a tracked change; play them as usual.
- **Both verdicts agree, and the changed input is a record the test does not read (granularity):** a module that
  names an EXP directory by its bare name, or a directory path, makes every tracked file under it an input of its
  tests (`repo_inputs`). A record commit then voids test files that never read it: seen 2026-12-07, the attempt 4
  `RESULT.md` commit (462d66d2, `experiments/EXP-0159-rb-teacher-grid/RESULT.md`) voided five test files, among them
  `test_rb_accept_check.py`, through the whole-directory names in `rb_teacher_grid` / `rb_imitation`. No hand
  narrowing of those path literals (it would refreeze a pre-registration); the files are played on a clean worker. The
  selector fix rides with the next due `full`, together with the tracked-only digest: a named path narrowed to the
  files the module reads (or to the named file), never every file under its directory.
- **Fixed in the selector (2026-12-07, played in the `full` at its commit):** `Repo.dirty()` lists tracked
  modifications only (`git status --untracked-files=no`), so an untracked file never enters a named directory's or
  the package's inputs (a file named by its own path, a test file or an imported module, still hashes from disk when
  untracked); and a string that is a piece of a `Path(...) / "x" / "y"` chain names only what the chain names, never
  a whole experiment or change directory by its bare name (the 462d66d2 case: `rb_imitation`'s
  `REPO / "experiments" / "EXP-0159-rb-teacher-grid" / "artifacts" / "attempt-2" / "teacher"`). Tests:
  `test_untracked_files_under_a_named_directory_do_not_count`, `test_a_chain_piece_is_not_a_bare_experiment_name`.
  Before this fix, a `suite.py merge` run on the VM's working tree also kept a worker's entry out when untracked
  data moved the VM's digest (seen at bc49ccc3); merges ran in a clean detached worktree of HEAD until then.

## 56. A teacher or a stack stays well below demand on worlds where producers sit at the sustainable max: is the investment size the limit?

**Problem in plain English.**
- Degradation takes a share of max capacity each cycle, and one restoration returns a fixed amount, one order of each
  kind at a time. So a producer cannot hold a max capacity above 100 × `restores` / degradation % (the
  restoration-sustainable max). On loaded worlds many producers end near it (EXP-0159 attempt 4: 8 to 11 of 12 on the
  most loaded T-hard worlds for the uncapped members), and the teacher leaves 6 to 16% of the ordered units unserved.
  The tempting reading is that the fixed investment size caps the economy, and that larger investments are needed.
- Seen 2026-12-07 (rebuild-learned-stack ruling 40, then 41): a sizing rule was proposed and written
  (`add-sized-investments`) on that reading, and parked once the check below was run.

**Check:** solve the hindsight ceiling `C_all` (`eval/plan_ceiling.py`, `build(..., C_ALL)`) on the reference
member's play twice: as defined (`y ≤ 1`, one unit of each investment kind per producer and cycle) and with that
upper bound lifted (the `y` columns' `hi` set to None by label, as `add-sized-investments/notes/1.2.md` did), and set
both against the consumer units ordered (`plan_ceiling._all_consumer_orders`). About 60 to 90 s and 0.6 GB per world at
12 producers on the research VM.

**Outcome branches.**
- **`C_all` at `y ≤ 1` already serves nearly all demand, and lifting the bound adds little** (2026-12-07, seven T-hard
  worlds, the four with most producers at the sustainable max among them: 97.6 to 99.2% of ordered units served,
  +0.26 to +1.37% when lifted; table in `docs/world-assumptions.md` §3): the sustainable-max ceiling does not bind the
  hindsight ceiling. The room the teacher leaves is in which investments are made and when, and in the chain's
  coordination; the next step is a teacher that decides its investments under today's rule (ruling 41, stage B), not
  larger investments.
- **Lifting the bound adds materially, or `C_all` itself stays well below demand at `y ≤ 1`:** the size of an
  investment binds the hindsight ceiling on these worlds; the parked sizing rule is the candidate (to the user, a
  world rule).
- **Caveat either way:** `C_all` relaxes the auction, tokens, order life and the one-open-order rule, so it cannot
  show what more capacity would buy a real stack's imperfect coordination.

## 57. A run's worker refuses at `worker_check` although `prelaunch.sh` passed: a commit between the pin and the setup

**Problem in plain English.**
- A launch pins its tree from HEAD (`git archive`), then, minutes later, `setup_worker.sh` rsyncs the VM's live `.git`
  to the worker and points the worker's HEAD back at the pinned commit (`update-ref`). The index came with the live
  `.git`, so when the VM committed in between, the worker's index held the later commit's blob ids while its tree and
  ledger were the pinned commit's. The selector reads blob ids from the index (`git ls-files -s`), so a test file
  whose input changed in that later commit reads as not green, and `worker_check` refuses.
- Seen 2026-12-07: the accept-head check's relaunch at 12159260 (server 179420406, 0.424 vCPU-h) refused on
  `test_rb_teacher_read.py`; `rb_teacher_read.py` was committed (c5d78e51) during its pin step.

**Check:** compare the worker's `git rev-parse HEAD` and `git write-tree` with the pinned commit's tree
(`git rev-parse <commit>^{tree}`); or read the commit times on the VM against the launch's pin and setup times.

**Outcome branches.**
- **The index's tree differs from the pinned commit's:** this entry. Since 2026-12-07 both setup scripts
  (`scripts/suite/worker/setup_worker.sh`, `rebuild-learned-stack/notes/2.2-scripts/setup_worker.sh`) set the index to
  the pinned commit too (`git read-tree`), so a commit on the VM during a launch no longer reaches the worker.
- **They are equal:** the ledger is not complete at the pinned commit for another reason; DIAGNOSTICS 55 first.

## 58. A learned head that lacks the quantity its teacher's rule is stated in: accurate per item, wrong where the rule binds

**Problem in plain English.**
- A head can imitate a teacher whose decision is a rule (`if <quantity> then <action>`) well per item and still fail
  where the rule binds, when its input does not carry the rule's quantity: it then guesses from correlates, which hold
  where the rule rarely binds (short lists, sparse worlds) and break where it often does. The first case seen (below)
  is the accept head; the same check applies to any imitated head whose teacher is a rule.
- The default accept turn's label (`ProducingAgent.default_turn_decision`, `domain/producing_agent.py:523-539`) is a
  rule: the bids in price order, each accepted while it fits the capacity the earlier accepted ones leave. Whether a
  bid is taken depends on the cumulative need of the higher-priced bids before it. A learned accept head whose bid row
  carries only the bid's own need, a "fits alone" flag against the whole budget and the budget's total
  (`train/m6_gnn.py:438`, `accept_features`), joined to the other rows by one soft attention layer
  (`m6_gnn.py:694-699`), cannot form that price-ordered prefix sum exactly. On sparse worlds (short lists) it does not
  matter; on loaded worlds (long lists) it does.
- Seen 2026-12-07 (EXP-0158 attempt 5; rebuild rulings 38, 46): the stage-1 students lost 11–12% of units with their
  learned accept head and were level with their teachers on the default accept turn; refitting the head with its
  normaliser fitted moved its loss 1–2%.
- A per-decision loss (summed over the decision's bids) hides this: it scales with list length, so loaded worlds look
  far worse than they are per bid, and a line like 0.69 (ln 2 per bid) does not apply to it.

**Check:** two questions, in order: does the teacher's rule alone, replayed from the recorded inputs, reproduce the
label; and does the head's input carry the rule's quantity (read the feature code). For the accept head, offline, from
the records and the head's checkpoint
(`openspec/changes/rebuild-learned-stack/notes/1.3-scripts/accept_perbid.py`): per group (training and held-out), the
per-bid BCE and accuracy beside a constant's; the rule replayed from each decision's bid rows (need and budget
inverted from the row) against the label, and against the head's "fits alone" flag; the head's errors split on the
bids where rule and flag differ (fit alone, declined) against the rest; false accepts against false declines by price
rank.

**Outcome branches.**
- **The rule reproduces the label, "fits alone" does not, and the head's errors sit on the bids where they differ**
  (EXP-0158 attempt 5: rule 100% of bids; "fits alone" 84–88% on loaded groups; the head wrong on 13–31% of those
  bids against 0–3% elsewhere; false declines at the top of the list, false accepts deeper, the error rising with the
  rank): the head lacks the prefix quantity. Add it as an input (the cumulative need of the higher-priced bids, or the
  capacity they leave) before any further fit; rebuild ruling 46 moves the learned accept head to stage 4 with this.
- **The errors do not concentrate there** (the head is wrong evenly, or near a constant): the head is limited by
  something else (list length, capacity, training signal); per-bid train against held-out tells underfit from overfit.

## 59. A 42-producer stack under producer turns may be held back by the accept turn's 64 slots

**Problem in plain English.**
- Under producer turns (ADR-0062) the accept turn lists at most 64 bids, 48 carried reservations and 48 pending
  claims per producer and cycle (`K_BID` / `K_RES` / `K_PEND`; a setting since rebuild ruling 41, `accept_slots`).
  Bids past the 64th are declined; reservations, pending claims and fund requests past their slots are only kept in
  default order. At 42 producers on loaded worlds under `headroom` the bid lists pass 64 by far (the slot timing
  play's dry run: a `k5_rf5x_nocap` list of 183 on a 42-producer `ws_loaded` world, 1,713 past the slots in 12
  cycles), so a stack under turns there can be held back while the hand-written stack on the plain auction is not.
- The env's counter `beyond_k` (`turn_beyond_k`) adds all of these together, so it overstates the declined bids.

**Check:** per row, the routing tracer's `trace_rejected_bid_units_{consumer,producer}_declined` beside `beyond_k`.
For an arm on the default accept turn (`f40_def`), which declines nothing by policy, every declined bid unit is a bid
past the slots; an arm with 0 declined units lost none; for a learned accept head (`f40_v15`) the declined units in
rows with `beyond_k` > 0 are an upper bound.

**Outcome branches.**
- **The M6 records (EXP-0131, 0137, 0139–0144, 0146; rebuild rulings 44 / 45, 2026-12-07):** `beyond_k` was
  reordered claims and fund requests, not declined bids. `f40_def` and `imit` declined 0 bid units at 42 (EXP-0131,
  0137; counters up to 483 and 565); EXP-0142's `f40_def` declined 14 (TTL 2) and 55 (TTL 3) input-bid units over
  48 rows each and no consumer-bid unit while its counter reached 14,602; `f40_v15`'s declines in rows with
  `beyond_k` > 0 were at most 0.00–0.21% of its consumer units at 42 (EXP-0139 the largest). Every reading stands;
  each record carries a mark with its numbers.
- **Declined units material (the rebuild's loaded worlds under `headroom`):** raise the slots with `accept_slots`
  (ADR-0075: 1,024 / 128 / 96 from the slot timing play, EXP-0161: the largest lists bids 433 at 42, reservations 49,
  pending 11). **Caveat:** the 42-producer sample of the timing play is three worlds (one calm T world per family), so
  every 42-producer row under turns keeps its largest list and its count past the slots, and a 42 cell where a bid list
  passes 1,024 is marked and its ratio not quoted (rebuild ruling 47; the teacher read does so)., keep 64 / 48 / 48 where a reading's neutrality against an earlier
  record needs it (the teacher read at 12), and read 42-producer cells under turns only with the raised slots.

## 60. A worker's setup fails on the `.git` sync: a temporary object directory vanished during the copy

**Problem in plain English.** A worker's setup rsyncs the research VM's live `.git`. A git operation running on the VM
at the same time (T3's checkpoints write `.git/objects/tmp_objdir-t3-checkpoint-*` and remove them) can drop a file
between rsync's listing and its copy; rsync then exits 24 ("some files vanished"), the setup script treated any non-zero
exit as failure, and the server was deleted before it ran anything. Seen 2026-12-07: the ledger worker at ba69f006
(server 179456146, about 0.11 vCPU-h).

**Check:** the setup log's last lines (`file has vanished: ".../tmp_objdir-..."`, `rsync warning: ... (code 24)`).

**Outcome branches.**
- **The vanished file is a temporary object directory:** this entry. Since 2026-12-07 both setup scripts
  (`scripts/suite/worker/setup_worker.sh`, `rebuild-learned-stack/notes/2.2-scripts/setup_worker.sh`) exclude
  `objects/tmp_objdir*` and accept rsync's 24; the tree is still proven byte-equal afterwards (the manifest check), and
  the index is set to the pinned commit (DIAGNOSTICS 57).
- **Any other rsync failure:** the setup stops (exit 9) as before; read the log.
- **The launcher prints `never ready` though the node is on the tailnet** (`tailscale status` lists it, not offline):
  the worker name has an uppercase letter. Tailscale lowercases hostnames and the launchers match the name exactly
  (`$2==n`), so the readiness loop never sees the node and the EXIT trap deletes it. Seen 2026-12-07: stage B's first
  launch (`worker-rbB-…`, ccx23 179461846, 0.679 vCPU-h, nothing ran). **Worker names are lowercase** (fixed in
  `stage-b-scripts/launch_invest.sh`, 057c9e56; every other launcher already was).
- **A resume stops at its own input check on a half-written file the watchdog's periodic pull caught** (`*.tmp`, or a
  work directory the run deletes after use): the periodic pull copied a file in mid-write and the final pull, without
  `--delete`, left it beside the finished files. Seen twice in one run (EXP-0164's offline measurement, 59.1,
  2026-12-08): first `event_work/` copies, then three `.pkl.tmp` records; each time deleted locally after the records
  and the dataset were checked against their manifests (MATCH), then resumed. **Since 2026-12-08 the shared watchdog
  (`rebuild-learned-stack/notes/2.2-scripts/watchdog.sh`, which every launcher copies) skips `*.tmp` on periodic pulls
  and runs both final pulls with `--delete` on the run directory**, so the local copy equals the worker's at the end
  (the sha256 lists compared as before). A launcher with its own pull follows the same rule.

## 61. A run stops at its size step's stop: one timing world-episode per class under-prices a heavy-tailed class

**Problem in plain English.** A size rule that prices each (size, part, arm) class from the one world-episode its timing
played assumes the classes are light-tailed. At 42 producers on V they are not: EXP-0160 (the teacher read, 3.2) priced
the 42 / V classes from one light world-episode, the run hit its stop (`run_stop`, rc 124) with the 12-producer cells
complete and 34 of 310 jobs missing, all at 42 (2026-12-07, ccx13 179450916, 2.571 vCPU-h).

| class (42 / V) | price (one timing world-episode) | measured max | measured mean |
|---|---|---|---|
| `rb_teacher` | 84.7 s | 891 s | 382 s |
| `rb_teacher_kbuy` | 34.8 s | 938 s | 362 s |
| `rb_teacher_future` | 80.2 s | 677 s | 334 s |
| R's members | 10–13 s | 34–49 s | 24–32 s |

At 12 producers and at 42 / panel the prices held within about 1.1×. At 42 the teacher's arms played under the raised
accept slots (`accept_slots` 1,024 / 128 / 96, ADR-0075), which may add cost; not separated.

**Check:** the run's rows' seconds per class against `sizes.json`'s `timing.price_s` (max / price per class).

**Outcome branches.**
- **One class or a few run far above their price:** this entry. Price a class from its maximum over more than one
  world-episode (the timing plays several per heavy class), or, when resuming a stopped run, size the remaining jobs
  from the run's own recorded rows (the class maxima, not the means: the tail is the problem). EXP-0160's resume: the
  pinned `sizes.json` reused unchanged (its sha is a `run.json` pin; it fixes 2 workers), the job script's stop set from
  the recorded class maxima (34 jobs, 5,405 CPU-s, longest 938 s).
  **The rule going forward, as a number (the director, 2026-12-07):** a class timed on fewer than three world-episodes
  is priced at its largest timing × a factor: **× 30 for an LP-planner arm at 42 producers** (the teacher's arms, any
  `rb_teacher*` / `invest:*`), **× 5 for an LP-planner arm at 12**, **× 4 for a hand-written member** (R's members,
  `random`) at either size; a class timed on three or more world-episodes is priced at its largest timing × 1.5. How the
  factors were picked: each is the largest spread (max ÷ min seconds over the world-episodes played) EXP-0160 measured
  in its group, rounded up: at 42 / V the planner arms spread 3.4× (`visible`) to 28.1× (`kbuy`; the teacher 12.3×,
  `future` 8.6×), the members 3.4× to 3.9×; at 12 the largest planner-arm miss was `kbuy` at 4.5× its one-world price
  (the others within 1.4×), the members within 1.6×. A size step that uses this rule names it in its `sizes.json`.
- **Every class runs above its price by a similar factor:** the host is slower than the timing host; compare the CPU
  model first (EXP-0155).

## 62. A planning teacher that decides its own investments lets producers run down to system death

**Problem in plain English.** Stage B's teacher (`eval/rb_teacher_invest.py`, EXP-0162) chooses restorations, upgrades
and inventory expansions inside its 5-cycle plan. A unit of capacity is worth something to the plan only through the
consumer orders it serves inside the window and through a terminal value (trailing utilisation × the capacity's value,
capped at the forecast's last-cycle consumer need, notes/stage-b.md §3b). Nothing in the plan values **survival**: system
death comes from a product becoming unmakeable (no declarer still holds its capacity, `System.is_dead`), and the raw
products are also every producer's investment product, a use the plan's need (consumer-derived only) does not count. On
light-demand worlds, and on producers whose capacity starts low, the plan's utilisation is near 0, the terminal value is
0, no restoration is placed, the producer runs down to 0 and the economy dies. The present teacher survives the same
worlds because its restorations come from the hand-written gate (`k5_rf5x`), independent of the plan. Seen 2026-12-07
(EXP-0162): `invest:util` dead on 24 / 24 `sparse_wide` and 3 / 59 `ws_loaded` world-episodes of T (the present teacher on
none), while ahead on T-hard 16 / 16; the dead plays placed 0–17 restoration toggles each.

**Check:** a per-cycle trace of the plan on a dying world-episode (local, seconds): each producer's capacity, the plan's
utilisation, terminal value per unit and §3b need, the restorations it places; at the death, the product that became
unmakeable, its declarers, and what each declarer makes (consumer content, investment use).
`sparse_wide-12-calm-000|900214905`: first to 0 is `p0_3` at t = 15 (started at 14; declares raw products 0 and 3, each
in one consumer product and each every tier's investment product: product 3 is the restoration, upgrade and expansion of
`p0_3` itself, `p1_3`, `p2_3`), §3b need 1.3–1.6 capacity units and utilisation 0 in its last 8 plan cycles, never
restored; then `p1_3` (its restoration needs product 3) at t = 16, `p2_2` at 17; product 13 (an intermediate of consumer
product 23, declarers `p1_2`, `p1_3`) unmakeable at t = 18. The present teacher keeps `p0_3` at 8 by t = 20.

**Outcome branches.**
- **The dying producer's plan utilisation is near 0 (light world, or capacity low from the start):** this entry's first
  part. `sparse_wide-12-calm-000`; `ws_loaded` `shocked-266` / `shocked-263` (first to 0 start at capacity 1–4,
  utilisation 0 at most cycles). In all of them the unmakeable product at the death is raw (0–3), every producer's
  investment product, its four declarers at 0 and never restored.
- **The plan values a restoration, yet never places it:** `ws_loaded-12-calm-032` (`p0_1` at capacity 21 at t = 28,
  §3b need 30.6; `p1_0` 148 → 0, need ~41). The forced-column check (that cycle's program solved free, with the
  restoration order's columns summed to 1 and to 0; scratch code, nothing in the tree): all three objectives equal to
  the digit (t = 28: −319.7185 each; `p1_0` at t = 13: −218.1896 each), all feasible. The free solve makes **0.377** of
  the restoration now (0.377 × 81 restores = 30.6 = the §3b need; `p1_0` at t = 13: 0.382, at t = 15: 0.241, `p0_1` at
  t = 29: 0.354) and nothing later; forced to 1 the extra 0.62 is worth nothing (the terminal value is capped at the
  need); forced to 0 a fraction of an **upgrade** takes its place (0.746 of `inv:p0_1:upgrade:28`; for `p1_0` a whole
  upgrade + 0.035 of a later restoration). The plan places an investment only when its columns sum above **0.5**
  (`build_plan_invest`), so a restoration whose needed fraction (need ÷ restores) is below one half is never placed,
  cycle after cycle. Not a column or solver bug (forcing it on is never better), but a **model fact**: one-unit
  investment orders are continuous in the program, the terminal value saturates at the §3b need, and the plan is
  degenerate between restoration and upgrade. The same 0.5 rounding applies to the upgrades and expansions the plan keeps
  under ruling 50.
- **A fact about the valuation:** §3b's need (`capacity_need`) and the derived demand count consumer demand only. A raw
  product that is every tier's investment product (restoration, upgrade and expansion) gets no need from that use.
- **Rebuild ruling 50 (the director, 2026-12-07):** the restoration toggle of `invest:util` / `invest:path` is the plan's
  OR the present teacher's restoration gate in the same state (`k5_rf5x`'s, unchanged): never fewer restorations than
  the present teacher; upgrades and expansions stay the plan's; no survival row (capacity > 0 is the condition, a horizon
  would be a choice and would park light-world producers below R's run-down guard) and no utilisation floor. A pinned
  reading of a planner that decides investments counts deaths on **every** world-episode it plays, not on the deciding
  subset only (EXP-0162's `invest_read` checked T-hard only).
- **If attempt 2's rows show the dropped fractions cost units** (clause (d) failing on a family, or `invest:util`'s
  T-hard edge shrinking): the fix to propose is **carried rounding** (the director, 2026-12-07): per producer and kind
  the wanted fraction accumulates over cycles, an order is placed when the sum passes 1 and the sum then drops by 1 (a
  0.377 want places about once in three cycles); never a lower placement threshold. Built only after those rows.
  §3b's consumer-only need stays as recorded: under the gate's floor it no longer decides survival, and attempt 2's
  per-family tables show any cost in units.

## 63. Folding a first layer onto a new normaliser explodes where the old scales were degenerate

**Problem in plain English.** Refitting a network's input normaliser (new median and scale per column) and "folding"
its first layer (W' = W diag(s_new / s_old), b' = b + W (c_new − c_old) / s_old) keeps its outputs exactly where the
old clip (±5 scales) did not bind. Where it did bind, the old normaliser had clamped the value at ±5; after the fold the
layer receives that value's unclamped old-scale equivalent. When an old scale was degenerate (stage 1's normaliser:
IQR = 0 → std, down to 5 × 10⁻¹⁰ on two input columns), that is 10³ to 10⁸ times the range the layer was trained on.
Seen 2026-12-08 building DAgger's student (rebuild ruling 52's C2): the trunk's hidden states went from a mean 0.99 /
max 16 (the base stack) to 2.8 × 10⁶ / 2.7 × 10⁸, and after a short fit the student delivered 27 units against the base
stack's 3,628, 45% of its replenish predictions at the upper edge.

**Check:** per block, the ratio s_new / s_old of every column and the minimum old scale; the trunk's |h| (mean, max) on
the same records before and after the refit.

**Outcome branches.**
- **Ratios far above 1 on some columns, |h| up by orders of magnitude after the fold:** this entry. Fold a column only
  when s_new / s_old ≤ K; above, restart it like a new column (zero weight, its mean clamped old contribution in the
  bias). `rb_student.FOLD_MAX_RATIO` = 2 (44 of 246 columns restarted on the smoke's records; |h| mean 0.68, max 11).
- **Every ratio near 1:** the fold is exact enough everywhere; nothing to restart.
- **A freshly initialised head on a large trunk** shows the same symptom (predictions at a bound): start it at zero
  weight with a bias from the labels (`rb_student.init_head`).

## 64. A cut-off-weighted fund starves one tier when investment bids raise another tier's price

**Problem in plain English.** Under `spend_cutoff` (ADR-0066 / ADR-0068) each producer's budget is its share of the
fund in proportion to its held cut-off price (the lowest accepted bid price per capacity unit), and a budget is spread
over the producer's asks in whole tokens: an ask whose share is below one token gets none and expires unfunded. Raw
products are every tier's restoration and upgrade product, and investment bids carry a high price per capacity unit.
A policy that orders many investments (EXP-0163's stage-B teacher) fills the raw producers' auctions with them; their
cut-off price climbs, the fund moves to them (who spend little of it: they buy only their own investments), and the
intermediate producers' budgets collapse, so their input asks go unfunded; starved, they accept fewer, cheaper bids and
their own cut-off falls further. Seen 2026-12-08 (EXP-0163, `calm-065`): the stage-B teacher −21% against R while the
present teacher was +5%; the intermediates' budget share 24% → 1%, 31,967 of 45,930 input units unfunded.

**Check (the director's form):** by tier and quarter, each tier's share of the fund against the share of its own budget
it spends. **The signature: one tier holding most of the fund and spending little of it while another tier's asks get
zero tokens.** Then, per producer and cycle at the fund step (budgets, asks and targets, grants, held cut-off prices)
and at each `produce` (accepted bids by order kind, the cut-off-setting bid), for the losing policy and a reference on
the same world-episode.

**Outcome branches.**
- **One role's budget share collapses while another's cut-off climbs, and investment bids set that cut-off:** this
  entry (the loop above).
- **Unfunded asks with the budgets unchanged:** too many asks for the tokens (more asks than tokens in a producer's
  budget), not this loop.
- **Investment targets dominating the starved producers' own asks:** crowding within a producer, not this loop.
- **The two kinds of answer:** (a) **teacher-side** (a policy that orders fewer investments, or orders them where they
  do not set the raw tier's cut-off); (b) **rule-side** (a fund signal that does not follow the cut-off price). The
  director's measurement (2026-12-08, "not a reading", rebuild ruling 55): with `spend_receipts` in place of
  `spend_cutoff` on `calm-065` / `calm-078` the loop disappears (the stage-B teacher 18,441 / 18,343 units against
  13,571 / 15,465; ≤ 3 input units unfunded; the intermediates' share 16 to 19% each quarter), the present teacher is
  unchanged (18,120 / 18,087 against 18,112 / 18,034), and the fund left unspent rises with the present teacher (22 to
  24% against 11 to 13%: the raw tier holds budget it does not spend). The choice of fund rule is the user's (a world
  rule); a fix is read on the training worlds first (rebuild ruling 22(b)).

## 65. An imitated quantity head that answers with the median: inputs that do not carry the label, and a near-absolute loss on a zero-inflated label

**Problem in plain English.** A learned head that imitates a quantity (here the producer's input-buying ask, the
replenish head) can fit "well" by its own loss and still ask far too little. Two parts, both seen: (1) **the inputs do
not carry the label**: the head's answer barely moves with the teacher's quantity, so its loss is barely below a
constant's; (2) **the loss settles on the median**: a Huber loss whose δ is small against the label's range is an
absolute error for nearly every residual, and an absolute error is minimised by the conditional median; when the inputs
separate states poorly, that is close to the label's overall median, and on a label that is zero in many states with a
long right tail the median sits far below the mean, so the head's total falls far below the teacher's. Seen
2026-12-08 (EXP-0164, DAgger stage 3b, the present teacher's labels, Huber δ 0.1 on u = log1p(ask / max replenish)):
the final student delivered 2,183 fewer units than the base stack on V calm at 12; on its own states it asked 0.44–0.45
of the teacher's input units, the teacher's label zero in 46% / 43% of those states (s2-driven calm-003 / calm-007; 92%
on base-driven calm-003, so the zero share depends on which stack drives); its response by quartile of the teacher's u was 0.13 / 0.14 / 0.17 / 0.23 against
0.13 / 0.29 / 0.48 / 0.85 (calm-003), corr 0.41–0.47; its median matched the teacher's, its mean was half; Huber 12–15%
below the best constant (MSE 8–9%). Swapping only the base stack's replenish quantities into the student made it level
with the base stack on all three worlds checked; its orderer alone cost 0–9%.

**Check.** (0) The student before any fit, played, with each part swapped back to the reference (where the loss
starts); the reference's own head scored on the teacher's labels on held-out records, against the fitted heads'
scores (whether the labels differ from what it does). (a) Which head: on a few world-episodes, put back one head of the reference stack at a time (quantities
only, gates only, orderer only) and compare units. (b) For the losing head, on the states the student itself reaches,
compute the teacher's label beside it: the **binned response** (the student's mean prediction per quantile of the
teacher's label, in the fitted space), the correlation, the totals, median and mean against the teacher's; and the
**loss against a constant** (the student's loss and MSE against the best constant's: the label's median for an
absolute loss, its mean for MSE). Scripts: `experiments/EXP-0164-rb-dagger/artifacts/diagnosis/` (`head_swap.py`,
`ask_probe2.py`).

**Where it starts (EXP-0164 part 5, the director's additions).** (0) the student exactly as it entered the first fit
(`from_base`, the frozen refit normaliser, the capped fold with the recorded restarted columns, the head at its constant
start) delivers 1,273 / 1,795 / 2,078 against the base stack's 3,628 / 8,810 / 6,249: far under it, below s2. Its gates
alone (base quantities and orderer) lose 15–32%, the refit with the capped fold having changed them (held-out gate loss
0.17 against 0.0046); the fit repairs them (s2's gates and orderer with the base quantities are level), not the
quantities. (b′) The base orderer on the teacher's labels scores 3.55 against the fitted orderers' 0.69–0.80 on the
same held-out records (2 of 9 worlds): the labels differ from what it does and the fits learn them; the held-out rise
inside a fit is overfitting after the first epoch.

**The offline measurement (EXP-0164 part 6; rebuild ruling 59 as amended, `train/rb_dagger_offline.py`).** EXP-0164's
rounds regenerated exactly and recorded (dataset `EXP-0164-regen`), then on s2's frozen trunk the head as run, M1
(Poisson, log link) and M2 (hurdle) read on held-out worlds by family × driver and on the s2-driven V states (a head
*tracks* a cell when its loss is ≤ 0.70 of the best constant's). **Reading `family`:** on every held-out loaded cell,
whoever drives, all three are only 2–24% below the cell's constant (the base stack's driving 0.98 / 0.85, the teacher's
0.83 / 0.80; V 0.86 / 0.82): not `driver`, not `split`. M1 and M2 fix the totals (asked / labels about 1); ask-or-not
AUC 0.70–0.84. **Not shown (rebuild ruling 62):** that a fit fails to carry from the training worlds (the training row
is pooled over cells against one constant) or that the observation lacks the ask (M1 / M2 are linear readouts of s2's
frozen trunk, fitted under the median-seeking loss). **The teacher buys in batches** (`eval/events/analyses/
ask_batches.sql` on `EXP-0164-regen`, `ws_loaded`: asks in 34% of a series' cycles, lag-1 autocorrelation −0.13, sizes
6 / 26 / 76; the base stack 45%, +0.19, 8 / 13 / 14). Open causes, each with its response: `gap` (in-sample rows by cell
track, held-out do not), `trunk` (fit end to end with a mean-seeking loss), `timing` (the need is learnt, the batch's
cycle is not: judged in closed loop, the label smoothed if it costs units), `plan` (the ask is not a function of what a
producer sees: an observation question). Measurement 59.2 (ruling 62) is the discriminating check.
**Measurement 59.2 (EXP-0164 part 7, `train/rb_dagger_offline2.py`) reads `gap`:** a linear M1 readout of s2's trunk
tracks the training worlds' loaded cells cell by cell (base-driven 0.25, teacher-driven 0.66 of the cell's constant) and
is flat on the held-out loaded worlds (0.85, 0.80): the fit does not carry across worlds of one family. The v2 student
fitted end to end with M1's deviance tracks the base-driven held-out cell (0.59) but not the teacher-driven one (0.79);
in closed loop every fitted replenish head stays 6–48% below the base stack on at least one of the swap's three worlds
(the base stack's own quantities level). Under `gap` the next fit's form goes back to the director with the curves
(ruling 62); the labels are queryable per series (`label_decision`, sibling dataset `EXP-0164-labels`).
**Located from the events (rebuild ruling 64).** In the closed loop the student's intermediate tier buys about half the
raw inputs the base stack buys (calm-020: 4,038 against 8,772 units; from the second quarter about 1,000 a quarter
against 2,400 to 2,600; `eval/events/analyses/replenish_by_tier.sql` on `EXP-0164-loop`), so the final tier gets 40% of
its input units against 68%. The teacher's labels are batches: above one `max_replenish` they hold 43 to 63% of the
label units on held-out T cells and 59 to 90% for the intermediate tier on V, and the head returns 0.25 to 0.55 of them
in every cell, also in sample on the teacher- and student-driven training cells (0.62 to 0.64 of the constant). **Check
when a learned quantity head plays short in closed loop:** the asks by tier and quarter from the record against the
reference's, and the share of label units above one action unit with the head's return on them. A head that sees one
producer returns the conditional mean of a batch chosen by a plan over all producers; the next step is a play-only
check of which part of the teacher's behaviour carries its edge (ruling 64), not a fit.
**With a label that carries the edge (EXP-0169, rebuild rulings 65–66).** EXP-0168 found that the teacher's level
(its plan's consumption over three cycles, `q:level`) carries its whole edge. A head that predicts the level, with the
decode subtracting stock and inbound, **tracks offline** on held-out loaded T (loss 0.58–0.69 of a constant's, series
slope 0.96–1.00, both forms). **In closed loop on V it still plays short** (calm-007 0.33 / 0.40, calm-020 0.62 / 0.66
of the base stack): stock 8–12 a producer against the labeller's 17–40, the intermediate tier asking 3,022–4,222 raw
units against the labeller's 7,434–10,434, in orders of 3–4 against 13–15 (`replenish_by_tier.sql` on `EXP-0169-level`).
So the label form is not the whole cause. **What binds is the inventory limit, not the level head**
(`eval/events/analyses/level_from_asks.sql` on `EXP-0169-level`): decode fits a producer's asks jointly into its
inventory headroom (limit − held − inbound, ADR-0025), and on calm-007 / calm-020 the students' asks are cut to the
headroom on 77–100% of intermediate- and final-tier producer-cycles from cycle 11 on (headroom 7–12 units). **The students
never expand the inventory limit** (0–1 expansions an episode; limit 18–22 a producer all episode), while the labeller
expands 22–63 times (limit 55–118 at the end) and the base stack about 770 (limit ~1,230). On the controls (calm-003,
calm-082) the students' limit is as fixed, but bound on only 21–64% of producer-cycles and the units hold. The fitted
expansion bit had a rare label: the labeller wants it on 2.7% of loaded-world producer-cycles (0.4% on `sparse_wide`,
0.7% on base-driven states). On identical states (cycle 1, paired by producer and input) the students' level is 0.76–1.32 of the
labeller's at the intermediate tier and 0.50–0.95 at the final tier, the controls as the failing worlds (calm-007
0.88–1.03): the head does not start low on V's states. **Check when a learned stack plays short on
buying:** `bound` share and headroom by tier from `level_from_asks.sql`, and the inventory limit and expansions per stack,
before reading the quantity head. Only where `bound` is false is a recorded ask the policy's own (+ position = the level
for a level-buying stack; exact against `label_decision` on 13,748 of 13,748 unbound labeller decisions).
**Record gap (tasks for the next DAgger driver; rebuild ruling 67):** student- and stack-driven plays
(`rb_dagger_level.play_row`) write no `label_decision`: the labeller's L and toggles are to be recorded on every
student-driven play; and the driver table is to carry the policy's pre-decode intent on every student-driven decision
(its wanted asks before decode fits them into the headroom, and L̂), so what the policy wanted is never inferred from
what decode let through. Until then the level probe (`train/rb_level_probe.py`) recovers both by replay.
**The labeller's expansions** (`eval/events/analyses/expansion_trigger.sql`): its LP expands when its planned later asks
would pass the limit (the inventory row at each later ask cycle, `rb_teacher_invest.build_plan_invest`). In its V plays
52% of its expansions fall on a bound producer-cycle and 60% follow one within three cycles; 25% of its bound cycles
expand. On round 0's labeller-driven states its wanted asks are 22 units under the headroom on average when it expands
(41 otherwise) and above it at 44% of its expansions: partly reactive, partly ahead of the cut.
**Confirmed by play (the level probe, EXP-0169):** with only the expansion bit replaced (the labeller's, or 1 when the
producer's own wanted asks were cut last cycle) both first students reach 0.998–1.089 of the base stack on all four
gate worlds; the gate head ranks expansion states (AUC 0.92) but its probability on them averages 0.15 and reaches 0.5
on 11% (a label on in 0.3–0.8% of rows). **Check for a rare learned toggle:** the toggle's placed count in play against
the teacher's, its probability on held-out positives (mean, share at 0.5), and a play with that bit swapped in.
**A rate decode is not enough when the head is flat on the student's own states (ruling 68's amendment):** the
accumulator (fire at the predicted rate) lifts units 11–21% but fires 1–10 expansions an episode; on the students'
states the labeller says "expand" on 28–65% of decisions while the head's probability is 0.002–0.011 either way (ranking
was read on teacher-driven states only). **Check before choosing a decode:** the head's probability on the labeller's
positives and negatives *on the student-driven states* (`label_decision` joined with `decision_intent`), not only on
teacher-driven held-out records.
**Resolved by the rounds (EXP-0169's amendment 2, ruling 69):** round 1, driven half by the student, labels the cramped
states (the labeller says "expand" on two-thirds of them). The second student, fitted on rounds 0 and 1 with two
own-state inputs on its toggles' head (the margin of its wanted asks against its headroom, its fill after them, zero
weight at the start), fires 15–36 expansions an episode and reaches 0.995–1.078 of the base stack on all four gate
worlds. **Outcome branch:** a learned toggle that never fires on the student's own states, while the teacher's label
there is frequent, is a distribution shift. Run the round that labels those states before refitting or re-deciding the
head.
**At 42 (EXP-0170):** the same failure on a size the student never saw: the expansion head fires 0–1 times on 8 of 9
world-episodes, the limit stays at its start, and several inputs sit past the normaliser's clip on 33–95% of decisions
(against 0–16% at 12). **Check for a size transfer:** the clip shares at the new size against the training size, and the
limits and expansions per stack from the record, before reading a transfer label (a 3 SE floor over a handful of worlds
can pass a collapse).
**Rule for transfer reads (rebuild ruling 71):** the deciding clause carries a per-world-episode line (a share of R on a
stated number of world-episodes), not only a paired floor. EXP-0170's floor over four worlds, one of them four times
the others, could not be reached by a 29% loss.
**The three columns past the clip on 90–95% of decisions at 42** are raw counts of producers, which grow with the
economy's size by construction: producer `input[28]` = `suppliers` (producers declaring the input product), `product[19]`
= `declarers` (producers declaring the product), orderer `global[8]` = `eligible_producer_count`. Each has a size-free
share (count / number of producers) appended beside it (`rb_student.SHARE_COLS`, `ORDERER_SHARE`), but the raw count
stays an input.
**Separated at 42 (EXP-0171):** forcing the expansion from the producer's own cuts (`reactive`) lifts the failing
world-episodes to 0.63–0.94 of R with the cuts gone; rescaling the three raw counts (`neutral`) leaves the expansion off.
Beneath the expansion, the final tier's level L̂ is a third to two-thirds of the labeller's at 42 (the intermediate
tier's at or above it on most worlds). **Check order for a size transfer:** (1) limits and expansions; (2) a bit-swap
or reactive play to remove the cut; (3) with the asks passing, the level by tier against the teacher's on the same
selection.

**Outcome branches.**
- **The student before any fit already far under the reference:** check what the fit starts from first (a head's
  constant start, a normaliser change that moves other heads) by playing it with each part swapped back; then this
  entry's checks on the fitted student.
- **Flat binned response and loss barely below a constant:** the **inputs** do not carry what the teacher's quantity
  depends on (part 1); an input that carries it is needed before any loss change can help.
- **The response tracks the label (corr high, loss well below a constant) but the totals are short, median matched and
  mean low:** the **loss** (part 2): an absolute-type loss on a skewed label returns the median; a loss whose minimiser
  is the mean (or a δ large against the label's range) is the answer.
- **Both** (EXP-0164): the inputs first, then the loss; or the **label form**: a target whose median is the quantity
  wanted (e.g. zero or not, then a quantity given positive), so that the loss's minimiser and the needed total agree.
- **The response is right and the totals match, yet the stack loses:** not this entry; look at the other heads (check
  (a)) or at the states the student reaches.

## 66. A worker runs on idle after its job ended: the guard and the watchdog died with the launching shell

**Problem (plain English).** A Hetzner run's job ends and writes its exit marker, but nothing pulls its results or
deletes the server: the server keeps billing. The launch script starts the guard (deletes the server at its vCPU-h
stop) and the watchdog (pulls and deletes on the exit marker) with `setsid`, but when the script itself is run as a
**harness background task**, the end of that task kills its whole process tree, the detached guard and watchdog with it.
(Failure seen: EXP-0172 v1, 2026-12-08: launched as a background task; the watchdog log stops after its first pull at
22:25Z, neither process alive later; the job exited at 23:12Z and the ccx23 idled until it was found at 00:30Z, about
5.3 of its 8.53 vCPU-h.)

**Check.** After every launch, once the launch command has returned: `ps -eo pid,args | grep -E "(guard|watchdog).sh"`
shows both with the server's ID; the watchdog log keeps advancing (a periodic pull line); the sweep's state file
`/var/tmp/worker-guards/<server ID>` exists.

**Outcome branches.**
- **Both alive, log advancing:** nothing to do.
- **Either missing:** pull the run directory by hand and delete the server at its exit marker (or restart the watchdog
  with the launch's arguments from the scratch directory's `server` / `ip` / `created`); launch only as a foreground
  command from then on.
- **The sweep's state file missing:** write it with `scripts/suite/worker/guard_state.sh`, so the 10-minute sweep
  stops the server at its stop if everything else fails.

## 67. Labels compared row by row at 42 disagree where the plan's choice between like producers is arbitrary

**Problem (plain English).** Two solves of the planning labeller on the same 42-producer state (or a sparse and a dense
labeller, EXP-0172) can give one producer quite different level labels while agreeing on everything that matters: at
42 producers about 12 like producers declare a product, and the program's split of the work between them is arbitrary
(an optimum with many equal solutions). A row-by-row agreement measure then reads that arbitrariness as label noise.
Measured (EXP-0172's approximation check, `check_rows.jsonl`, ruling 73): integer levels within one unit on only 0.453
of input rows and a level correlation of 0.47 overall (0.70 at the intermediate tier, 0.29 at the final tier), while the
totals agree: sparse over dense summed per tier 1.000 intermediate, 1.003 final; per tier and cycle the median
difference 0.2 %, none reaching 10 %. What the sparse labeller does change shows elsewhere: the first labelled cycles'
toggles (at cycle 10, 17 restorations and 15 upgrades against the dense 42 and 42; from cycle 18 within 2 a cycle).

**Check.** Before reading a label difference at 42 as noise or as an approximation's error, compare **totals** per tier
(and per tier and cycle) and the **count of toggles on** per cycle, not rows: equal totals with low row agreement = the
plan's arbitrary choice; a bias in the totals or in the early cycles' toggles = a real difference. A dense solve of the
same state run twice would show much of the row-level difference.

**Outcome branches.**
- **Totals equal, rows differ:** the labels carry the arbitrary choice; nothing to fix in the labeller; a student
  imitating them row by row learns a spread, the units it delivers are what to judge.
- **Early cycles' toggles differ (trailing utilisation built from too few solves):** solve every cycle up to the
  window's fill (ruling 73: every cycle up to cycle 16, then every eighth).
- **Totals biased:** the approximation (or the labeller) is wrong; fix it before labelling.

## 68. An edit to a file a frozen pre-registration hashes whole passes the suite, then refuses every real run

**Problem (plain English).** A frozen pre-registration pins files by their whole bytes (a module, a schema, an input).
Editing such a file for new work (here an additive table in `eval/events/driver_schema.sql`, which
`rb_prereg_dagger_level_amend_v1` hashes whole) passes every test that exercises the code, yet the pin check of the
frozen pre-registration now fails: the real `size` and `run` modes of every driver that checks it (`rb_dagger_42`,
`rb_dagger_42b`; a resume is a `run`) refuse at HEAD (their `recompute` returns before the pin checks). The suite did not run the pin checks, so the break was found only by
review (EXP-0174's first round, 2026-12-09: 75b433dc → fca00789).

**Check.** `tests/test_prereg_pins.py`: every live rebuild pre-registration's `prereg_problems()` at this commit (a
module not yet frozen is listed apart); it runs whenever a pinned file changes, because the pin checks read them.

**Outcome branches.**
- **A pin fails on an additive change:** restore the pinned file byte for byte and put the addition beside it in a new
  file read in addition (as `eval/events/driver_schema_v3.sql`); never edit a file a frozen pre-registration hashes.
- **A pin fails on a fix the frozen driver needs:** a new version of the pre-registration names its predecessor (as
  `rb_prereg_dagger_42_v2`), or the pin is retired by the record (`train/registry/retired.json`, the director's).
- **A module drops out of the test's list:** look before relaxing its count: a removed pin check is a removed guard.

## 69. Naming an unowned package data file in one module re-runs every test that held it

**Problem (plain English).** The test selector (`scripts/suite/suite.py`, `data_inputs`) gives a package data file that
no module names to every module under its package directory. When one module starts naming it (a literal file name),
the file moves into that module's inputs only and leaves every other module's: those tests' input sets shrink, their
digests change with no input changed, and the ledger asks for a full re-run. (Seen 2026-12-09: commit 869a5e14 made
`train/rb_fit_check42.py` name `label_levels_by_tier.sql`; 94 test files, 2,697 recorded CPU-s, flagged "the input set
itself changed"; `test_accept_slots` had zero inputs differing from its ledger commit; `suite.py affected --since
32791788` listed one file; the re-run on a small worker cost 1.064 vCPU-h, all green.)

**Check.** `suite.py affected --since <the previous commit>` against `suite.py affected`: many more files in the second,
and `suite.py affected --why <file>` reading "the input set itself changed" with no input listed = this.

**Outcome branches.**
- **This shape:** the re-run is the rule today (a changed digest is re-run; the ledger is never edited by hand).
- **Possible remedy (not built; the director's list):** a digest-only-shrink rule in the selector: a test whose input
  set only lost files, every remaining input unchanged, stays green.
- **Rule (the superviser, 2026-12-09):** name a new package data file literally in its consuming module in the commit
  that adds it, so it is owned from its first commit and never shifts the other modules' input sets.
- **Second case (2026-12-09), cause found: the same mechanism, through an existing file.** At cfa3a3bc `suite.py
  affected` listed 98 of 193 test files (3,017 recorded CPU-s) while `--since 5b2f62f8` (the last complete ledger) listed
  2, and `--why tests/test_accept_slots.py` named no input. The new module `eval/rb_record_read78.py` (a3fa177c) named
  two **existing** query files that no module had named before, `lost_by_reason.sql` and `level_cut_by_tier.sql` (used
  only from notes and RESULTs until then; `git grep` at 5b2f62f8: 0 modules each). Both moved out of every
  `eval/events` module's inputs into the new module's: the input sets of 96 test files shrank with no blob changed.
  The first record of this case said "no unnamed file changed ownership"; that checked the new files only, and was
  wrong. Re-run on a small worker (ccx23 179693751, 0.940 vCPU-h, RB-2's reserve).
  - **Why `--since` and `--why` missed it:** both compare the blobs of today's inputs only (`affected_since`, `why`); a
    path that left the input set has no blob to compare. **`--why` now names it** (`suite.moved_data_inputs`: the
    package data files' ownership rebuilt at the ledger entry's commit from today's modules' texts there, the same
    naming rule; reported as "data input left (now owned elsewhere)" / "data input joined"); on `test_accept_slots` it
    names exactly the two files. Selection is unchanged (a diagnostic, not a rule).
  - **Check, extended:** before committing a module that names a package data file, `git grep -l <file name>` at HEAD
    over the package: zero modules = the file is unowned today and naming it shifts every module under its package
    directory (the rule above covers new files; this covers existing ones).
- **What the mechanism costs (selector cost, part 2; 2026-12-09):** rebuilt with `moved_data_inputs` against each
  previous green ledger, **7 of the last 8 large ledgers** (78 to 146 test files each) came from an unowned data file
  joining or leaving every module's inputs: queries committed unnamed and named later (`expansion_trigger.sql`,
  `level_from_asks.sql`, `label_levels_by_tier.sql`, `lost_by_reason.sql`, `level_cut_by_tier.sql`) and a superseded
  pin read only by a computed name (`rb_prereg_dagger_42_v1.json`): **about 6.5 vCPU-h in 36 hours**, none of the moved
  files read by the tests re-run. **The task's premise was wrong:** a pre-registration that its module names literally
  touches a handful of tests at a freeze (EXP-0177's: one file); it is unowned files, not freezes, that cost.
- **Guard (the director, option (A)):** `tokenomics/tests/test_unowned_data_files.py` keeps the unowned package data
  files equal to a committed allow-list (eleven on 2026-12-09: six queries, `eval/manifests/heldout_v1_base.json`, four
  registry files read by a computed name, left unnamed); a new unnamed file fails the suite, and an entry leaves the list
  only with the commit that names the file, whose message says a one-time re-run is expected. No selector rule changed.
- **The same shape through a module (2026-12-19, add-gate-v4 6.2 / 7.1):** the selector follows imports, so a
  module the seed tier imports carries every seed-tier test with it. `order_es_worlds.post_v29_reserved_seeds` imported
  the probe's driver (`eval/gate_v4_probe.py`) for its seeds, so each edit of the driver re-affected about 157 test
  files (two small-worker ledgers in one day, 1.130 + 1.207 vCPU-h, the reserve of G2). **Fix:** the seeds of
  world-space runs live in a leaf module, `eval/gate_v4_worlds.py`, that imports only `world_space`; the seed tier and
  the drivers (`gate_v4_probe`, `gate_v4_heavy`) import it (a test checks its imports). **Rule:** a reserved-seed
  source the seed tier imports sits in a leaf module, never in its driver. **Check:** `suite.py affected --why` on a
  seed-tier test after a driver edit lists the driver: the driver is in the tier's import closure.
- **An archive as a change name (2026-12-26, add-champion-iteration-2; the director's trace):** `scripts/suite/suite.py`
  `repo_inputs` named a change directory by its bare name, taken as the third path component under
  `openspec/changes/`, so `archive` itself was a change name. The provenance key `"archive"` of
  `eval/bounded_rollout_orderer.py:88` (and its input record at `:943`) then made every file under
  `openspec/changes/archive/` an input of that module, hence of about 170 test files importing it: every archive
  re-ran them (add-sealed-read-v4's archive cost 1.677 vCPU-h, 2026-12-21; rebuild-learned-stack's re-affected the
  same 170 files). **Fix (the selector, not the key):**
  `archive` is a container (`suite.ARCHIVE`), never a change name; an archived change is named by its own bare name one
  level deeper (`openspec/changes/archive/<date-name>/`). **Rule:** a directory that holds changes is not itself a
  change. **Check:** `test_an_archive_move_affects_only_the_tests_naming_the_moved_files` (moving a change into
  `archive/` affects only the tests that name the moved files).

## 70. A recorded run's manifest step runs out of memory on a large Parquet file

- **Problem (plain English):** the event store's manifest hashes each Parquet file whole through DuckDB
  (`store.file_sha256`: `read_blob`), and `store.connect()` caps DuckDB at 400 MB. A table file over about 200 MB makes
  DuckDB ask for a buffer it cannot have, and the run's tail fails after every play is done. The manifest, the dataset
  verify and anything written after them (EXP-0180: the selection and its lock) are then missing. Seen in EXP-0180
  (add-gate-v4 2.1, 2026-12-09): `telemetry_state/seg_0001.parquet`, 284 MB at 42 producers, asked for 512 MiB.
  `store.py` is pinned whole by pre-registrations v34 to v38, so its default stays.
- **Fix:** pass a larger cap on the events connection of any driver that records at 42 producers
  (`prescreen.MANIFEST_MEMORY`, 2 GB on a worker; `--duckdb-memory` on the finish and recompute modes; 1 GB on the
  research VM under `systemd-run --user --scope -p MemoryMax=1500M`). A run whose plays finished but whose tail failed is
  completed from its rows with the same tail code (`prescreen --mode rejudge-finish`), playing nothing; the departure
  is recorded in its RESULT and spec (`finished_by`).
- **Check (in the size step of any recorded run):** the largest table file the plan will write (bytes per episode and
  table × the episodes in one segment, from a timing play or an earlier dataset) against half the DuckDB cap the run's
  events connection uses. Over it: raise the cap, or close segments of fewer episodes.
- **Related, confirmed 2026-12-09 (add-gate-v4 3.1, `notes/3.1.md` section 1):** the same run priced its plays on
  seconds that leave out the recording's table writing (EXP-0166's play-only timer). Measured on the gate path, the
  same job unrecorded and recorded, rows equal: recording multiplies a hand-written play by **2.0–2.2 at 12 producers
  (+4 s) and 1.74 at 42 (+9.6 s)**. **Check:** a recorded run's size prices plays at recorded seconds (a recorded timing
  play, or play-only seconds × these ratios), never at play-only seconds alone.

## 71. A learned stack loses most of its gap to its teacher in the first cycles of the episode

- **Problem (plain English):** the rebuilt candidate `s6` falls short of the labeller (its teacher) mostly on consumer
  orders placed in the first 15 cycles: they hold 0.66 of the gap at 12 shocked and 0.84 to 0.87 at 42 on the gate's
  preview cells (add-gate-v4 ruling 8), 0.79 to 0.98 of `s6`'s lost units on the rebuild's validation worlds (rebuild
  ruling 84); from cycle 16 on `s6` fills 0.97 to 0.99 of demand. Every stack starts from empty stock and no receipts.
  Two differences from the labeller in the start: the final tier places no input order in cycle 1 (its level is taught
  from the rule `follow:1`, whose average of routed units is zero at the first producing turn, so the label is zero
  there by construction), and at 42 the intermediate tier's input bids are outbid at the raw tier through the first 6
  to 15 cycles. Under `spend_receipts` a tier that bought nothing in cycle 1 also loses its budget share in cycles 2 and
  3 (0.03 of the fund each for the final and the intermediate tier).
- **Check (events first):** `eval/events/analyses/fill_by_placement.sql` (consumer units by the cycle their order was
  placed, per episode; blocks 1 to 5, 6 to 15, 16 to 30, 31 on) and `eval/events/analyses/startup_by_tier.sql` (per tier
  and cycle 1 to 40: input order units, stock, budgets and the fund, granted / asked, outbid and accepted input-bid
  units), ported from the director's scratch `/srv/research/scratch/pv183/percycle.py` and `startup.py` (read there by
  `blocks.py`, `v_blocks.py`, `su_read.py` and `su_bids.py`). A gap whose share in the start block is large points at
  the start; compare per tier against the teacher's on the same world-episodes.
- **Discriminating run:** the start check (rebuild ruling 84, `eval/rb_start_check.py`, EXP-0184): play only, `s6` with
  one override per arm (`start:seed`, `start:floor`, `start:route`, `start:seed+route`, GLOSSARY).
- **Outcome branches:** `start_seed` → the final tier's teacher takes the seed (or the floor), one fit as ruling 81's;
  `start_route` → the start's limit at 42 is the raw tier's auction, back to the director with the per-tier tables;
  `start_neither` → back to the director with the tables; `unnamed` → back to the director.
- **Seen (EXP-0184, 2026-12-19): `start_neither`.** The seed closes 0.06 (`start:seed`) and 0.11 (`start:floor`) of
  `s6`'s gap to the labeller at 42 over the rule without it; `s6` plays the rule faithfully (`start:rule` level with
  it). The start-up router closes 0.28 at 42 (raw-tier outbidding in cycles 1 to 15 from 0.62 to 0.23 of a cycle's
  demand) and loses units and guards at 12. The zero first purchase is not the start's limit; the labeller fills 0.73
  of the demand placed in cycles 1 to 5 at 42 against at most 0.29 for every arm.
- **Next hypothesis (rebuild ruling 85, 2026-12-19): in the start the orders do not fit what the receiving supplier can
  make.** Check: `eval/events/analyses/stock_order_match.sql` (ported from the director's scratch
  `/srv/research/scratch/pv183/match_v.py`, read by `match_v_read.py`): per supplier tier and cycle, the units routed
  to a supplier that its input stock could make (met), over what could meet product by product, the holders and
  receivers a product, and the routed units declined as larger than the supplier's stock. At 42 in `ws_wide`, cycles
  2 to 5 / 6 to 15, `s6`'s met share is 0.40 / 0.54 against the labeller's 0.97 / 0.95; a whole-order router raises it
  to 0.74 to 0.78 and then loses 0.24 to 0.36 of the routed units as larger than the stock. Discriminating run: the fit
  check (`eval/rb_fit_check.py`, EXP-0185; arms `start:fit`, `fit:inputs`, `fit`, `msplit`, `mid:follow`, GLOSSARY):
  `route_fits` → the orderer's teacher becomes the rule; `stock_follows` → the intermediate tier's level is taught from
  the rule; `both_lift`, `start_only`, `fit_neither`, `unnamed` → back to the director.
- **Seen (EXP-0185, 2026-12-19): `fit_neither`.** Every router that fits the orders to the suppliers' stock loses
  units at 42 (−0.35 to −0.48 of `s6`'s gap to the labeller): it raises the met share (`ws_wide` intermediate tier,
  cycles 6 to 15: 0.53 → 0.74) but that tier then holds less than half the stock (2.02 → 0.92 of a cycle's demand) and
  accepts less (0.63 → 0.41), its producers buying by the orders they receive. The intermediate level that follows
  the orders (`mid:follow`) is level with `s6` at 42 and harms 12 shocked. The labeller holds less stock than `s6`
  (1.53) and places it where the orders go (met 0.95).
- **Both start hypotheses refuted; what the measure reads (rebuild ruling 86, add-gate-v4 ruling 9, 2026-12-19).**
  EXP-0184 (the seed / first purchase) and EXP-0185 (orders fitted to stock, or stock following orders) each changed
  one thing seen beside the labeller and lost or stayed level: the levels and the routing move together, and one
  changed alone does not speed the start. On the gate's preview worlds (EXP-0181 / EXP-0182 events,
  `fill_by_placement.sql`), for the labeller, `s6` and the member that sets the hindsight baseline, 0.84 to 1.00 of
  the lost consumer units are orders placed in cycles 1 to 30; from cycle 31 on the three fill 1.00, 0.99 to 1.00
  and 0.98 to 1.00. So the gate's unit margins are earned only in the start from empty stock; whether the start is
  part of the task is the user's question (add-gate-v4 ruling 9). Queries: `fill_by_placement.sql`,
  `startup_by_tier.sql`, `stock_order_match.sql`. No third play-only start arm is ordered.


## 72. A thin stock that follows demand loses the orders of a product whose demand rises

- **Problem (plain English).** A stack holds only as much input stock as recent demand took. When the demand for a
  product rises above what came before, its suppliers do not hold the inputs, the accept turn declines the
  sub-orders for want of them, and the catch-up orders placed after the rise arrive too late, because an order
  lives two cycles and a bought input is usable the cycle after delivery. The stack fills level demand and loses the
  rises. Hand-written members that hold two to three times the stock fill everything where capacity is idle.
- **Seen (EXP-0190, add-gate-v4 ruling 23, rebuild ruling 87, 2026-12-20).** On set v4 `s6` loses the shocked guard
  cells (0.959 / 0.953 against 0.98) and three hard worlds.
  - 83% of its lost consumer units on the shocked guards (94% in the shock-free twins, 91% / 96% at 42) end
    `rejected:declined`; the member that sets the baseline loses 0.01%.
  - Its fill falls with the rise of the product's demand against its five-cycle mean: 0.919 above 2x, 0.951 at
    1.25 to 2x, 0.984 level (the member 1.000 in each); the same slope on `ws_heavy`.
  - Its final tier's input stock makes 1.6 times the units routed (the baseline-setting member
    `k5_rf5_ex_nocap/shock_reactive` about 5 to 6; `k4/blend_0.5`, ruling 23's arm, 4.3 to 5.0); 73% of the declined
    units meet a whole tier short, 27% stock at another supplier; 6.4% of the final tier's input units are declined
    by the intermediate tier (`shock_reactive` 0.2%, `k4/blend_0.5` 0.5%).
  - Shock recovery is refuted by the twins: the shock-free twin fills the same.
- **Check.** The queries `eval/events/analyses/thin_stock_{lost,other,rise,match,tier,cap}.sql`, run by
  `python -m tokenomics.eval.thin_stock --dataset D --manifest M --out F` (`eval/thin_stock.py`: the runs, the arms
  and the world patterns): the reason of the lost units, their fill by the rise of demand, the tier's makeable
  stock against the routed units and the tier short or misplaced, the input orders' fate by buyer tier, the stock
  and limits per tier. EXP-0190's results: `experiments/EXP-0190-gate-v4-report/artifacts/thin_stock_results.json`.
- **Discriminating run: the buffer check** (EXP-0192, rebuild ruling 87): `s6` with only the level target of the
  named tiers floored (`own`, `buf:peak`, `buf:peak:final`, `buf:peak:mid`, `buf:even`).
  - `buffer` without `costs_hard_worlds` → the named level heads are refitted with the floor in their labels and the
    development report is played again.
  - `buffer` with `costs_hard_worlds` → the floor is to depend on idle capacity, designed by the director from the
    arms' events before a fit.
  - `buffer_partial` / `not_buffer` → the arms' events are read (tier short against stock at another supplier)
    before anything else; no fit.
- **Outcome (EXP-0192, 2026-12-20): `buffer`, without `costs_hard_worlds`, tier `both_needed`.** `buf:peak` and
  `buf:even` lift the shocked guards from 0.959 / 0.933 to 0.995 / 0.989, and the hard worlds rise with them; either
  tier alone (0.969 / 0.964) or half the dose (0.973) does not clear. The cause is confirmed by intervention; the
  branch taken: both tiers' level heads refitted with the floor in their labels.
- **The arm at both sizes (EXP-0193, 2026-12-20):** `buf:peak` read by reuse on every development world-episode of set
  v4 at 12 and 42: `target_clears`, every clause passes (shocked guards 0.994 / 0.994, worst fill 0.989 / 0.972; 42
  shocked hard 1.116; no losing gate world). Next: the refit `s7` (rebuild ruling 88).
- **The learned cure (EXP-0194 / EXP-0195, 2026-12-20):** `s7`, the floor and the press learned (g 0.999, k 2.001,
  threshold 0.786), clears set v4's development verdict at 12 and 42 with fidelity to the arm in every cell (shocked
  guards 0.994 / 0.994). The cause is closed for the development split.

## 73. A paired guard is decided by which tied member happens to be the reference

- **Problem (plain English).** A paired guard compares the candidate with the member that sets the hindsight
  baseline. On many worlds several members tie at that baseline: they deliver the same units. They can still end
  the episode in very different states. One keeps its capacity near the maximum by restoring every cycle; another
  delivers the same units and lets capacity run down. Before ADR-0079 the reference was the tied member with the
  smallest id, so the run-down guard read the candidate against whichever tied member sorted first, not against
  what the baseline needs. A candidate could fail or pass run-down on a tie-break.
- **Seen (EXP-0193 / EXP-0195, rebuild ruling 90, 2026-12-20).** The arm `buf:peak` and `s7` read 0.951 / 0.950 on
  the guard 42 shocked run-down against the paired margin 0.95. On the same rows, read against the tied member with
  the least working capacity, the cell gives 0.970: the pass margin came from the tie-break, not from the candidate.
- **Check.** The `run_down_by_reference` table that every development read writes (`eval/buffer_check.py`:
  per guard cell the run-down ratio against the harness's member, the least, median and most tied capacity, and
  the tied share; reported, never deciding). A candidate's run-down ratio far from the `least_tied` column, on a
  cell with a large tied share, means the guard is being decided by the tie-break.
- **Outcome.** The user's decision (2026-12-20, ADR-0079): among the tied members the run-down guard reads against
  the one with the least working capacity at the end (`run_down_reference = least_tied`, set v4.1). The verdicts
  derived again under v4.1 from their rows (add-run-down-tie-reference 2.1): guard run-down 12 calm / 12 shocked /
  42 calm / 42 shocked rose from 0.957 / 0.959 / 0.971 / 0.950 to 0.984 / 0.986 / 0.991 / 0.970 for `s7` (EXP-0195),
  the same for the arm (EXP-0193); `s6` (EXP-0190) still rejects, on the same four clauses. `full_orders` and
  `worst_fill_ratio` keep the harness's member. A file without the field decides as before.
