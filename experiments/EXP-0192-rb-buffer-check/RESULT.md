# EXP-0192: the buffer check (rebuild ruling 87, tasks 5.3 / 5.4): buffer, without the flag, both tiers needed

**Play only, a diagnostic, not a gate report.** `s6` (EXP-0179) on set v4's development worlds at 12 producers,
with its level target floored on the composite tiers, against EXP-0190's roster rows of the same world-episodes.

## Plain English

**The question.** EXP-0190 rejected `s6` on set v4. The director's reading of its events (add-gate-v4 ruling 23,
DIAGNOSTICS 72) named one cause: `s6` keeps a thin input stock that follows demand, so when a product's demand rises,
its suppliers lack the inputs and decline the orders. Does a thicker input stock cure that, with nothing else
changed? It is a play-only check, before any fit.

**What was played.** `s6` unchanged (`own`), and `s6` with a **floor** on its input stock target: for each input, the
target stock is at least twice the largest input need the producer was sent in any of the last 14 cycles (only cycles
before the decision: no peeking at the current cycle). The floor goes on both composite tiers (`buf:peak`), on the
final tier only, on the middle tier only, with a wider "shelf" for every product a producer makes (`buf:even`), or at
half the dose (`buf:peak1`, reported only). When a floor raises the stock above 0.8 of the inventory limit, the arm
asks for an inventory expansion. Each arm played 100 world-episodes: the 4 shocked guard worlds (all 10 episodes),
the 8 calm guard worlds and the 12 hard `ws_heavy` worlds (3 episodes each).

**What decides** (stated before the play): an arm **clears** when, on the shocked guard worlds, it delivers at least
0.98 of the hindsight baseline (the best hand-written roster member per world-episode, counting orders placed after
cycle 30) and its worst-served consumer gets at least 0.95 of the baseline member's. `buffer` when `buf:peak` or
`buf:even` clears. The flag `costs_hard_worlds` is raised if a clearing arm falls more than 0.02 below `own` on the
hard worlds, or below 0.98 on the calm guards.

**The answer: `buffer`, without the flag; both tiers are needed.**
- On the shocked guard worlds, `own` reproduces EXP-0190 exactly (0.959, worst fill 0.933). The floor on both tiers
  lifts it to **0.995**, worst fill **0.989** (`buf:peak`), and the shelf variant the same (0.995 / 0.989). Both
  clear the 0.98 / 0.95 lines that `s6` failed.
- The floor does not cost the hard worlds. It raises them: hard shocked worlds 1.160 → 1.194 (`buf:peak`), calm
  1.124 → 1.125 (1.133 with the shelf). The world EXP-0190 lost worst, `dev-ws_heavy-12-calm-01`, goes from 0.936 to
  1.089. The calm guards go to 1.000. No arm had a death.
- Neither tier alone is enough: the final-tier floor alone reaches 0.969, the middle-tier floor alone 0.964. The final
  tier floored alone even hurts the hard calm worlds (1.043, worst fill 0.927): its suppliers in the middle tier stay
  thin and decline its larger input orders.
- The half dose (`buf:peak1`) does not clear (0.973 / 0.953): the dose of 2 × the recent peak need is what works.
- The labeller (the stage-B planner, a reference outside the roster) reaches 0.993 of the baseline on the same shocked
  guard episodes, so the floored `s6` now matches the planner there.

**What changes** (ruling 87, stated before the play): `buffer` without the flag → the level heads of **both**
composite tiers are refitted with the floor in their labels, and the development report on set v4 is played again.
The superviser sizes it; the director orders it.

## Results

**Cells** (`reading.json` `arms`; `gate.compute_report` on each arm's rows as the candidate against EXP-0190's member
rows of the same world-episodes; units ratio / worst-fill ratio; the hard cells are over their first 3 episodes, not
EXP-0190's cells):

| arm | shocked guards | calm guards | hard calm | hard shocked | `12-calm-01` | `12-shocked-02` | clears |
|---|---:|---:|---:|---:|---:|---:|---|
| `own` | 0.959 / 0.933 | 0.998 / 0.993 | 1.124 / 0.982 | 1.160 / 0.985 | 0.936 | 0.955 | — |
| `buf:peak` | **0.995 / 0.989** | 1.000 / 1.000 | 1.125 / 1.000 | 1.194 / 0.999 | 1.089 | 1.021 | yes |
| `buf:even` | **0.995 / 0.989** | 1.000 / 1.000 | 1.133 / 1.000 | 1.186 / 0.994 | 1.079 | 1.009 | yes |
| `buf:peak:final` | 0.969 / 0.944 | 1.000 / 0.999 | 1.043 / 0.927 | 1.107 / 0.984 | 0.888 | 0.961 | no |
| `buf:peak:mid` | 0.964 / 0.940 | 0.998 / 0.992 | 1.157 / 0.999 | 1.189 / 0.998 | 1.069 | 1.005 | no |
| `buf:peak1` (reported) | 0.973 / 0.953 | 1.000 / 0.999 | 1.144 / 0.995 | 1.172 / 0.995 | 1.043 | 0.985 | no |

Reading: `buffer`, `costs_hard_worlds` false, tier `both_needed`.

**The labeller** on the shocked guard worlds, first 3 episodes (`reading.json` `labeller`, reported only):
0.990 / 0.994 / 0.997 / 0.992 of the hindsight baseline per world, cell 0.993; `own` 0.968 of the labeller.

**The stock, from the events** (`thin_stock_match.sql`; the final tier's makeable input stock over the units routed
to it, consumer orders, cycles 31–100; declined share of the routed units):

| arm | shocked guards | calm guards | hard calm | hard shocked |
|---|---|---|---|---|
| `own` | 1.61, declined 0.260 | 1.73, 0.085 | 2.23, 0.200 | 1.90, 0.191 |
| `buf:peak` | 3.11, 0.054 | 2.74, 0.020 | 3.17, 0.172 | 2.83, 0.084 |
| `buf:even` | 3.12, 0.058 | 2.69, 0.009 | 3.18, 0.163 | 2.73, 0.103 |
| `buf:peak:final` | 2.27, 0.188 | 2.30, 0.025 | 2.65, 0.327 | 2.25, 0.265 |
| `buf:peak:mid` | 1.67, 0.240 | 1.73, 0.089 | 2.48, 0.144 | 2.13, 0.125 |
| `buf:peak1` | 1.92, 0.205 | 1.80, 0.073 | 2.55, 0.170 | 2.14, 0.158 |

**The floor's working** (`reading.json` `working`, per episode; driver cells, a stopgap). The event record has the
driver table `decision_intent` (schema version 2, rebuild ruling 68: a learned student's pre-decode intent), but the
buffer driver did not attach it, and the floor's working (F_i, T_i beside L̂_i) is not in it. Rebuild ruling 88
(ce10bf17) drops task 5.5 as an enrichment: `decision_intent` is attached from EXP-0193 on, and F_i is reproduced from
`bid_routed` by a query (2 × the largest per-cycle need of the 14 cycles before) when the arm's events are read:
- `buf:peak`:
  - final tier: mean L̂ 24.1, F 27.9, T 30.8, the floor binding on 78% of inputs, 26.5 expansions pressed;
  - middle tier: L̂ 24.1, F 41.5, T 43.6, binding on 76%, 40.0 expansions pressed.
- Decisions whose asks exceeded the inventory headroom: 29 / 44 per episode, against `own`'s 45 / 50.
- `buf:peak1`: the floor binds on 36% / 44% of inputs.

## Validity

- **On the worker:**
  - the run valid, with no problem (`reading.json` `status`); 612 plays (600 arm plays + 12 labeller), none failed,
    no death;
  - every `own` row equal to its EXP-0190 candidate row on every field;
  - every recorded row's units equal to `fill_by_placement_v2.sql` on its own episode id;
  - the dataset finished and verified against its manifest, its episodes exactly the rows'.
- **Recompute MATCH on the worker:** the checks, `reading.json` rebuilt equal, an `own` and a floored episode
  replayed exactly.
- **On the research VM:** the dataset verified against its manifest again (MATCH), and two more episodes replayed
  exactly (`buf:even` on `dev-sparse_wide-12-shocked-03`, `own` on `dev-ws_heavy-12-calm-01`).

## Run

- **Pre-registration:** `openspec/changes/rebuild-learned-stack/notes/5.3.md`, frozen at 7a070efb (sha256
  `db565c50…`). The driver is `eval/buffer_check.py` at 1c3894de (the review round's fixes in bc26f889 and 1c3894de);
  the suite ledger is complete at f36df139 and at the run commit 7a070efb.
- **Worker:** ccx33 181852367 (AMD EPYC-Milan, x86_64), launched in the foreground; the alive check passed.
- **Timing:** estimate **4.317** vCPU-h against the line 8: cpu 6,743 s, wall 1,943 s, merge 91 s at 0.130 s an
  episode, measured.
  - `lower_stop.sh` lowered the stop from 12 to 6.476 at 08:29:19Z: guard 3519025, watchdog 3519042 at 6.276.
- **Plays:** 08:26–08:41Z (about 14 min), then the recompute (20 s). The intermediates were deleted on the worker after
  the recompute; this run's watchdog copy never pulled them.
- **Cost:** worker life **2.535 vCPU-h**, booked to RB-2 from the unallocated. Its ledger worker (1.394) went to
  RB-2's reserve.

## Events

- **Dataset:** `EXP-0192-rb-buffer-check` at `/srv/research/event-data/EXP-0192-rb-buffer-check/run/bf/events/dataset`
  (outside git, 173 MB). Manifest: `artifacts/manifest.json`.
- Every arm records as `candidate`. Each episode's arm is in `artifacts/rows.jsonl` (`es_episode_id` → `arm`), and
  `buffer_check.stock_by_arm` builds the `ep` table from it.

## Conclusions

- **`buffer`, without `costs_hard_worlds`; tier `both_needed`.** A floor of 2 × the recent peak input need on both
  composite tiers cures the shocked guard regression (0.959 → 0.995, worst fill 0.933 → 0.989). It also lifts the hard
  worlds and the world `s6` lost (0.936 → 1.089). DIAGNOSTICS 72's cause is confirmed by intervention.
- **Neither tier alone is enough, and half the dose is not.** The final tier floored alone hurts the hard calm worlds:
  the middle tier then declines its larger orders.
- **Next (ruling 87):** refit the level heads of both composite tiers with the floor in their labels, then play the
  development report on set v4 again. The director orders it; the superviser sizes it.
