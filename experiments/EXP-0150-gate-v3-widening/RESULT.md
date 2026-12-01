# EXP-0150 — Gate v3: widening the thin pre-screen cells and timing the screen by size

add-gate-v3 task 15.4 (R9 rulings 16 and 17). Code `27818977342ac94c21e94616d1e0cc5d4322046a`. One Hetzner x86 `ccx43`
(16 vCPU), 2026-12-01 10:28–10:50Z. This is not an acceptance read.

## Question

EXP-0149's pre-screen left six cells thin:
- development `ws_loaded` 12 shocked kept 3 of its 4 gate worlds and no reserve;
- five other cells kept fewer than 2 reserves.

Ruling 16 widens them: each thin cell continues its own candidate stream in draw order, every kept world stays, and
the lock is extended.

Ruling 17 runs the development screen (task 7.1) in two waves by size:
- wave 1: the whole draft roster on every 12-producer world;
- wave 2: W2 on every 42-producer world.

Before 7.1 can be sized, three questions:
1. Does the widening fill the thin cells?
2. What does each kind of roster member cost on the widened worlds?
3. What does the two-wave plan then cost?

## Answer

**1. The widening filled every thin cell.**
- Each thin cell played its whole extra budget, 4 × (gates + 2) candidates: 152 candidates, 1,368 episodes.
- No cell is still short. Development 12 shocked now has its 4 gate worlds, and every cell has 2 reserves.
- Every world kept before is still kept, and no gate world moved to the reserves.
- The new selection `52bcced77a9f6a2b543ad3ea9aee22bccf1c81a179984f06c8d3b6fec4fd0d92` extends EXP-0149's
  `acaa60c473bd63bcf72303bab2511b4a770f6a3da1ef547233ec9a8ccb5eb176`, whose file is kept beside it.
- The draft built from it is `24569c31…`, `artifacts/worlds_v3_draft.json`.

"Read" below is the candidates the fill rule looked at before the cell filled. The rest of the extra budget was played
but not needed.

| cell | extra played | read | gates before → after | reserves before → after | new kept worlds |
|---|---|---|---|---|---|
| development `ws_loaded` 12 shocked | 24 | 16 | 3 → 4 | 0 → 2 | c030, c038, c039 |
| development `ws_loaded` 42 calm | 20 | 3 | 3 → 3 | 0 → 2 | c024, c026 |
| development `ws_loaded` 42 shocked | 16 | 3 | 2 → 2 | 1 → 2 | c018 |
| sealed `ws_loaded` 12 shocked | 40 | 21 | 8 → 8 | 0 → 2 | c044, c060 |
| sealed `ws_loaded` 42 calm | 36 | 7 | 7 → 7 | 0 → 2 | c045, c046 |
| sealed `ws_loaded` 42 shocked | 16 | 5 | 2 → 2 | 0 → 2 | c027, c028 |

Both reports for the director are empty:
- no gate world became a reserve after the ratio trim;
- no 42-producer cell is short while its sibling family has spare worlds.

**2. Seconds per job,** horizon 100, one episode, 16 jobs at once. The probe played 456 jobs: 19 member classes on
each of the 24 development gate worlds. No job failed; 33 episodes died (`random/random` and others; not a failure).

| member | `ws_loaded` 12 | `ws_loaded` 42 | `ws_wide` 42 |
|---|---|---|---|
| planning producers (`entity_planner`, k4, `k5_rf5`) × the four router classes | 2.0–2.4 | 9.9–12.6 | 23.9–28.5 |
| `random/random` | 2.2 | 10.7 | 31.0 |
| `stock_aware/proportional` | 1.8 | 9.6 | 29.0 |
| `always_*`, `restore_when_low` × proportional | 1.6–1.9 | 8.1–9.4 | 21.2–22.9 |
| `obs_stock_aware/proportional` | 0.8 | 3.5 | 8.5 |
| `noop/even_split` | 0.3 | 2.3 | 5.0 |

Guard worlds (`sparse_wide`) are priced from the earlier re-time file.

**3. What 7.1 costs by size** (`estimate_7_1.json`; the class model, every episode).
- Each wave plays 128 world-episodes: 12 gate worlds + 12 guard worlds.
- Wave 1 plays 262 runs per world-episode.
- Reserve replays are not counted. They run only when a world has a zero hindsight baseline.

| W2 variant | runs per world-episode in wave 2 | wave 1 compute | wave 2 compute | total compute | estimate on ccx53 | stop 1.5× | driver wall on ccx53 |
|---|---|---|---|---|---|---|---|
| (i) as built: winners + `entity_planner` + both `k5_rf5` selection members | 35 | 11.85 | 15.80 | 27.66 | 28.4 | 42.6 | 53 min |
| (ii) (i) + every `k5_rf5` member | 52 | 11.85 | 23.40 | 35.26 | 36.0 | 54.0 | 67 min |
| upper: every planning producer × every router | 75 | 11.85 | 33.65 | 45.50 | 46.2 | 69.3 | 87 min |

These figures:
- assume the two modelled wave-1 winners;
- are in vCPU-h unless marked otherwise;
- are about 1.0 × compute on ccx33, ccx43 and ccx53 alike, because the pool stays busy.

The "upper" model prices every job at its world's slowest member. It gives 34.8 for (i) and 43.4 for (ii).

## For the director: a member that wins only at 42 producers

The director asked about `k5_rf5` members at 42 producers.
- **`k5_rf5`: no.** The probe played four `k5_rf5` members at 42 producers: `makeable_split`, `makeable_weighted_whole`,
  `proportional` and `round_robin`. On none of the 12 world-episodes do the two outside the fixed pair have the most
  units. The leaders there are `k5_rf5` × `makeable_split` (6) and × `makeable_weighted_whole` (2).
- **`random/random`: yes.** Among the probe's 19 members it has the most units on 4 of the 7 `ws_wide` 42 worlds:
  - `dev-ws_wide-42-calm-00`: 12,931 against 12,702 for `k5_rf5` × `makeable_split` (+1.8%);
  - `calm-04`: 17,088 against 15,813 (+8.1%);
  - `shocked-00`: 14,119 against 13,302 (+6.1%);
  - `shocked-01`: 15,219 against 14,792 (+2.9%).
- At 12 producers `random/random` reaches only 35–60% of the leader's units, so the by-size rule cannot put it in W2.
  Left out at 42, it would lower the hindsight baseline on those world-episodes by up to 8%.
- **Caveat:** this is one episode and replicate 0 of a stochastic member (the roster plays R = 5).
- **Cost of adding `random/random` to W2:** wave 2 becomes 18.06 compute vCPU-h under (i), 25.66 under (ii), about
  +2.3 either way.

Neither flag decides anything here; the director rules.

## Cost

Worker life 5.653 vCPU-h:

| step | wall | vCPU-h |
|---|---|---|
| create and setup | 151 s | 0.67 |
| suite | 187 s | 0.83 |
| widening | 566 s | 2.52 |
| draft and probe | 287 s | 1.28 |
| pulls and delete | 81 s | 0.36 |

- Guard 10; the watchdog stop was 9.7.
- Tranche G1: 48.82 + 5.65 = 54.47 of 110.

## Checks

- **Suite:** 3,810 passed, 4 skipped, 1 deselected, 0 failed on `27818977`. That is 3,802 plus the 8 new
  `test_prescreen` tests.
- **Pinned tree:** a `git archive` with LFS content, 6,919 files, byte-equal on the worker before and after the
  install.
- **Widening:** before playing, it rebuilt EXP-0149's locked pins from the code (equal) and replayed every kept world
  with the same seed, choice, ρ and decision from EXP-0149's rows.
- **Exit codes and cleanup:** widening, draft and probe all exit 0. The sha256 lists of the 175 pulled files are
  equal; the worker was deleted, and `hcloud server list` shows only the research VM.

## Files

- `artifacts/prescreen/`: the widened pre-screen directory: `selection.json`, `selection_lock.json` (`extends`),
  `selection_acaa60c473bd.json`, `episodes.csv` (EXP-0149's rows + 1,368), `candidates.csv`, `spec.json`
  (`widenings`).
- `artifacts/worlds_v3_draft.json`: the v3 draft from the widened selection.
- `artifacts/timing_probe.jsonl`: the probe's rows.
- `artifacts/suite/`, `suite_counts.txt`, `stamps`, `widen.log`, `probe.log`, `draft.log`, `job.exit`.
- `analysis.py` → `analysis.json`: the widening and probe tables and the 42-producer winners.
- `estimate_7_1.json`: from `probes/extrapolate_screen_v3.py --plan by-size`.
- Scripts: `/srv/research/tokenomics/openspec/changes/add-gate-v3/notes/15.4-scripts/`.
