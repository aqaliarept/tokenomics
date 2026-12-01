# EXP-0147: what partial delivery is worth with the orderers that exist (add-partial-delivery 2.1)

## Question

Until now an order was all or nothing: when one part of a split order failed, the parts already made were lost
with it. The user's new world rule (ADR-0069, `partial_delivery = by_part`) delivers every completed part of an
order in the cycle it completes, whatever happens to the order's other parts. The user expected this to make
splitting an order worth doing again.

Two questions, both asked of the hand-written producer `k5_rf5`, with every job under the budget-first fund
(`spend_cutoff`, ADR-0068) at TTL 2:

1. **What is the rule worth for an orderer that splits?** The two existing roster orderers that split an order
   over the eligible producers, `even_split` and `proportional`, each played under all-or-nothing and under
   `by_part`.
2. **Does a splitting orderer beat the hand-written stack under the rule?** The hand-written stack is `k5_rf5` with
   MWWk, which routes every order whole to one producer.

No orderer was written or tuned for this read.

## Setup

- **Pre-registration and code:** v38 `c5eeb4a4…`, frozen before any data. Run commit
  `d0de9f0c3589e26b852d4718b59368c56bbd11a2`. Driver `train/m6_partial_delivery.py`.
- **Worlds:** EXP-0139's locked selection, the worlds of EXP-0143 to EXP-0146. The same world-episodes and draw keys
  under both rules.
  - 12 producers decide: 48 worlds × 2 episodes, horizon 100.
  - 42 producers are reported: 24 worlds × 2 episodes, horizon 200.
- **Arms**, all with `k5_rf5`:
  - MWWk (the hand-written stack), replicates 0 and 1 at 12, replicate 0 at 42;
  - `even_split` and `proportional`, replicate 0.

  Both splitting orderers really split: every consumer order went to 3.8 producers on average (split share 0.96).
- **Neutrality:** MWWk routes whole, so its rows must equal EXP-0146's TTL-2 rows under both rules. Eight learned
  stack world-episodes (`f40_v15`) under `by_part` must equal theirs too.
- **The rule in force** was read from every fresh system at reset (ruling 2c), and from every recorded world. A
  difference makes the run invalid; none occurred.
- **The size step cut** the 42-producer `proportional` jobs. The uncut plan's stop, 12.6 vCPU-h, did not fit what
  was left of the 15 vCPU-h tranche. 12 producers were never cut. 968 jobs ran, every one recorded in the event store.
- **Readings** (design.md D5, EXP-0143's rules): delivered units, paired per world, with a noise floor of 3 SE over
  worlds, and the guards (deaths, run-down, starvation).
  - Worth of the rule: `gains` / `level` / `loses`.
  - Against the hand-written stack: `split_beats_whole` (above the noise floor), `split_matches_whole` (inside it) or
    `whole_stays_ahead` (below it).

## Result (plain English)

**Partial delivery rescues splitting, but it only brings it level with the whole-order hand-written stack. It does
not put it ahead.** D6's branch is **`whole_stays`**:
- the rule stays (the user's decision);
- the hand-written stack stays `k5_rf5` + MWWk with whole orders;
- splitting is left to the learned orderer of the rebuild.

**1. The rule is worth a great deal to an orderer that splits.** Under all-or-nothing the two splitting orderers
delivered about two-thirds of what the hand-written stack delivers. They threw away close to a thousand made units
per episode in orders that failed in another part. Under `by_part` those units count:

| 12 producers, units per episode | all-or-nothing | `by_part` | worth of the rule (noise floor), relative | label | guards worse |
|---|---:|---:|---|---|---|
| `even_split` | 2,676 | 4,338 | +1,662 (705), +62% | `gains` | deaths: 2 → 3 of 96 episodes |
| `proportional` | 2,963 | 4,404 | +1,441 (650), +49% | `gains` | none |
| MWWk (hand-written stack) | 4,258 | 4,258 | 0 (0) | `level` | none |

MWWk's units do not move because it never splits; its rows under the two rules are identical.

**2. Against the hand-written stack, both splitting orderers are level.** Their means are slightly higher, but inside
the noise floor, and both die a little more often:

| 12 producers, `by_part` | units | minus MWWk (noise floor), relative | label | guards worse than MWWk |
|---|---:|---|---|---|
| `even_split` | 4,338 | +76 (130), +1.8% | `split_matches_whole` | deaths: 3 of 96 against 0 of 192 |
| `proportional` | 4,404 | +143 (167), +3.4% | `split_matches_whole` | deaths: 1 of 96 against 0 of 192 |

**The deaths come mostly from the orderers, not from the rule.**
- Five of the seven deaths at 12 happened under both rules: `even_split` on worlds 12-0005 and 12-0009, and
  `proportional` on 12-0009. World 12-0009 is the shocked world that killed the hand-written stack at TTL 3 / 4 in
  EXP-0146.
- One death is new under the rule: `even_split` on 12-0054.
- The deaths guard fires through its 0.01 line on the death share.

The other guards favour the splitting orderers (lower is better):

| 12 producers | run-down share | starvation share | held stock per cycle |
|---|---:|---:|---:|
| MWWk | 0.90 | 0.46 | 407 |
| `even_split` (`by_part`) | 0.69 | 0.42 | 273 |
| `proportional` (`by_part`) | 0.67 | 0.35 | 279 |

**Orders in full beside units** (12 producers, per episode, of about 940 consumer orders played):

| | orders delivered in full | orders partly delivered | their delivered units | units made, never counted |
|---|---:|---:|---:|---:|
| MWWk | 721 | 0 | 0 | 0 |
| `even_split`, all-or-nothing | 496 | – | – | 995 |
| `even_split`, `by_part` | 622 | 194 | 824 | 0 |
| `proportional`, all-or-nothing | 531 | – | – | 919 |
| `proportional`, `by_part` | 636 | 189 | 770 | 0 |

- The splitting orderers complete fewer whole orders than MWWk (622–636 against 721), even under the rule.
- They make up the units with partly delivered orders.
- Fill rates: MWWk 0.658, `even_split` 0.680, `proportional` 0.690 under the rule; 0.42 and 0.46 under
  all-or-nothing.

**Expired share by bid size** (DIAGNOSTICS 45; accepted consumer bid units that expired at their TTL, 12 producers):

| bid size | MWWk | `even_split` `by_part` | `proportional` `by_part` |
|---|---:|---:|---:|
| 1–2 units | 6% | 13% | 12% |
| 3–5 | 14% | 37% | 33% |
| 6–11 | 27% | 45% | 49% |
| 12+ | 44% | 61% | 61% |

- Splitting turns large orders into many small bids. Those bids expire more often than MWWk's bids of the same
  size, because each is cheaper per unit and loses its place to dearer bids.
- The splitting orderers' input orders arrive better: 3.6% never delivered against 10.9% for MWWk, with a mean delay
  of 0.14 cycles against 0.29.

**42 producers (reported, never deciding; `proportional` cut by the size step):**
- `even_split`'s worth of the rule: +14,922 units (noise floor 11,905), +85%, `gains`; deaths 2 → 3 of 48.
- Against MWWk: −6,163 (noise floor 8,987), `split_matches_whole`, but its mean is below MWWk's (38,641); deaths 3 of
  48 against 0.

**Neutrality held everywhere.**
- 488 rows were compared with EXP-0146's TTL-2 rows (480 MWWk rows under both rules, 8 learned stack rows under
  `by_part`): all equal.
- The 240 MWWk pairs were equal between the rules.
- Every row's rule in force was its job's.
- The 168 unrecorded twins equal their recorded plays. They cover replicate 0 of the first 8 kept worlds per size,
  every orderer and rule, and the learned stack's 8 jobs. design.md D5 says the first 4 kept worlds; v38 registered 8,
  inherited from v35's job builder. That is a stricter check than designed.
- The mechanism identities hold, and the dataset equals its manifest.

## Cautions (design.md D7)

- The splitting orderers were written for all-or-nothing and for another producer (`entity_planner`), and nothing
  was tuned. A splitting policy built for the rule could do better; the read measures only what exists.
- The worlds were read by eight experiments (EXP-0139 to EXP-0146): the reading is diagnostic.
- No learned policy splits today, so the read does not measure what a learned split would deliver.
- Under `by_part` the potential Φ undercounts split deliveries (DIAGNOSTICS 46, ruling 1). Φ is not a measure here.
- A partly delivered order's `ConsumerOrderOutcome.completed` is False (the pinned meaning).
  - So the rows' `inversion_*` count it as rejected.
  - The guards read the fill rate, which counts delivered parts.
  - No reported table reads `completed`.
- Under `by_part` the pinned routing tracer's `wasted_*` columns count the delivered parts of partly delivered orders.
  The read's waste is `pd_wasted_units_*`, zero under the rule.

## Run

- **Machine:** one Hetzner `ccx53` (32 vCPU, x86), created on the first try. Plain ubuntu-24.04, tailnet only, firewall
  `worker-no-public`; the one-off cloud-init was deleted after create.
- **Source:** the run commit's `git archive` with LFS content (6,435 files), byte-equal before and after install, and
  `.git` with HEAD set to the run commit. Input hashes matched: v38, EXP-0139's selection and lock, EXP-0146's rows,
  both checkpoints. DuckDB 1.5.6.
- **Full suite** (139 files, one pass, 2 min 55 s): **3,768 passed, 4 skipped, 1 deselected, 0 failed**. That is
  3,732 (add-gate-v3 14.2) + 33 (group 1) + 3 (the review fixes' fingerprint test).
- **Timing:** 13 cells, every one with its twin.
- **Size** (billed so far 4.36):
  - uncut: estimate 8.42, stop 12.63 — does not fit 15 − 4.36;
  - cut `42:proportional`: estimate 5.92, stop 8.88 — fits.
- **Run:** `run.exit` 0, `valid`, 968 rows, 7.36 vCPU-h (23:03:05Z → 23:16:53Z), under its stop of 8.88.
- **Recompute** on the worker: MATCH, 66 s.
- **Watchdog:** pulled the EXP directory and the dataset, then deleted the worker on the job's exit marker;
  `hcloud server list` shows only the research VM.
  - The dataset's sha256 lists are equal (313 files).
  - The EXP directory's lists differ only by the watchdog's own log files, which it writes into that directory;
    all 502 files from the worker are equal.
- **Dataset:** `EXP-0147-m6-partial-delivery`, 1.0 GB of Parquet, outside git at
  `/srv/research/event-data/EXP-0147-m6-partial-delivery/`. `eval.events verify` against the committed
  `artifacts/run/manifest.json` gives MATCH.
- **Cost:** worker life **13.14 vCPU-h** of the 15 tranche.

  | step | vCPU-h |
  |---|---:|
  | setup | 1.08 |
  | full suite | 1.56 |
  | timing | 1.72 |
  | run | 7.36 |
  | recompute | 0.59 |
  | pulls, delete | 0.83 |

Files:
- `artifacts/run/`: episode_rows.jsonl, reading.json, manifest.json, run.json, the selection files, exit markers,
  segment stats;
- `artifacts/timing/`, `artifacts/size/`: timing.json, sizes.json, exit markers;
- `artifacts/logs/`, `artifacts/stamps`, `artifacts/suite_counts.txt`, `artifacts/suite_rc.txt`;
- `artifacts/watchdog.log` and its sha256 lists.

The driver's `RESULT.md` skeleton was replaced by this file.

## Director's addendum (2026-12-01): own check from the rows

Recomputed from `artifacts/run/episode_rows.jsonl` (968 rows) without the driver. At 12 producers, units per
episode: hand-written stack 4,258 under both rules; `even_split` 2,676 → 4,338 (the rule is worth +1,662, noise floor
705, 48 of 48 worlds); `proportional` 2,963 → 4,404 (+1,441, noise floor 650, 48 of 48). These equal the tables
above. Against the hand-written stack the reading pairs each splitting orderer with MWWk's replicate 0: +76 (noise
floor 130) and +143 (167), which I reproduce exactly. Paired with the mean of MWWk's two replicates the same
comparison gives +80 (129) and +147 (172): the same label, `split_matches_whole`, either way. (The first version of
this addendum quoted the second pair as if it were the reading's.)

- **What the splitting orderers trade.** Under the rule they deliver the same units with fewer orders in full (622
  to 636 and about 190 in part, against 721), less run-down (0.67 to 0.69 of episodes against 0.90), less consumer
  starvation (0.35 to 0.42 against 0.46) and a third less held stock (273 to 279 units per cycle against 407).
- **The deaths are three shocked worlds.** `ws-m6-ttl-v1-12-0009` (also the only death of EXP-0146) and `-0005` die
  under both rules; `-0054` dies under `by_part` only (`even_split`). The hand-written stack has none.
- **42 producers leans the other way.** `even_split` under the rule is 16% below the hand-written stack (−6,163,
  inside its noise floor of 8,987; 8 of 24 worlds ahead). `proportional` was cut at 42 by the size rule.
- **Not measured here:** `makeable_split`, the existing orderer that splits by what each producer can make, is in
  the gate's roster draft with `k5_rf5` and will be played under the rule by the gate's screen. The roster draft
  holds `k5_rf5` with `makeable_weighted_whole`, the unkeyed form of the hand-written stack's orderer.
- **D6's branch `whole_stays` stands:** the rule stays; the hand-written stack keeps whole orders; a split that pays
  is left to the learned orderer of the rebuild.

## Director's addendum 2 (2026-12-01): orders delivered in full under the new rules

**Question (the user's).** Splitting was dropped earlier because it gave a lower share of orders delivered in full.
How much of that returns under the budget-first fund with partial delivery?

**Measured** from this run's event record (`director/full_orders.py`, `order_resolved` of every consumer order,
replicate 0, 96 episodes per cell at 12 producers and 48 at 42). Shares of consumer orders.

| 12 producers | in full | in part | nothing | units delivered |
|---|---:|---:|---:|---:|
| hand-written stack (whole orders), either rule | 76.2% | 0 | 23.8% | 66.3% |
| `even_split`, all or nothing | 53.2% | (28.0% had a part made, lost) | 18.8% | 58.2% |
| `even_split`, `by_part` | 66.9% | 20.8% | 12.2% | 68.5% |
| `proportional`, all or nothing | 56.9% | (26.6%) | 16.5% | 61.5% |
| `proportional`, `by_part` | 68.1% | 20.3% | 11.6% | 69.5% |

| 42 producers | in full | in part | nothing | units delivered |
|---|---:|---:|---:|---:|
| hand-written stack (whole orders) | 85.3% | 0 | 14.7% | 72.5% |
| `even_split`, `by_part` | 63.1% | 27.0% | 9.9% | 65.3% |

**What it means.**
- **The loss of full orders is back, smaller.** Under the new rules a blind splitting orderer delivers 67 to 68% of
  orders in full against 76% for whole orders: 8 to 9 points fewer (under all-or-nothing it was 19 to 23 points
  fewer). At 42 producers it is 22 points fewer, and units fall too.
- **What it buys at 12 producers:** half as many orders with nothing delivered (12% against 24%) and 2 to 3 points
  more units. A partly delivered order receives about half of its quantity.
- **By order size, whole orders win the full-order count at every size above 2 units** (3 to 5 units: 86% against
  79 to 80%; 6 to 8: 75% against 64 to 65%; 9 to 11: 63% against 47 to 52%; 12 and more: 50% against 37 to 39%). For
  the largest orders splitting moves about 20 points from "nothing" to "in part" and gives slightly more of their
  units (48 to 50% against 45%).
- **These two orderers split every order blindly** over the eligible producers. They do not show what a split used
  only when no producer can take the order whole would do; no such policy exists, and `makeable_split` is first
  played under the rule by the gate's screen.

So units and orders in full disagree on splitting. Which of them decides, or how they are combined, is a question of
the problem statement and goes to the user.
