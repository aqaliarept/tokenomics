# EXP-0149: the gate v3 pre-screen and the re-pilot on its worlds (add-gate-v3 15.2)

> **Not an acceptance read; prunes and calibrates nothing.** The pre-screen chooses the deciding worlds of registry
> v3 (design.md R9). The re-pilot is a dry-run screen of the pilot roster on them. No candidate was played.

## Question

EXP-0148 showed that under v3's rules (`spend_cutoff` + `by_part`, TTL 2) the v2 `sparse_wide` worlds leave no room:
the best hand-written member fills almost every ordered unit there. The user decided that hard worlds decide
("Трудные миры решают", R9). The v2 worlds stay as **guard worlds**, which only check that a candidate does not
regress.

The deciding (**gate**) worlds are drawn from the two hard families, `ws_loaded` (12 and 42 producers) and `ws_wide`
(42 only), and kept by a **pre-screen** before any registry episode is played. Each candidate world is played by the
two strongest hand-written stacks, `k5_rf5` with `makeable_split` and `k5_rf5` with MWW. A candidate is kept when:
- both stacks survive;
- the better one fills at least the 0.50 fill floor;
- the better one fills below the line: 0.93 calm, 0.88 shocked.

Below the line means a candidate can still beat the hindsight baseline by the gate's margins (5% calm, 10% shocked).

We asked:
1. Can the pre-screen fill every cell, and what does it drop?
2. On the kept worlds, does the pilot roster leave headroom and attainable margins?
3. How does the full-order clause (Z = 0.95) read on the roster itself?
4. How noisy are the two no-regression measures on the guard worlds? The director fixes G with this.

## Result (plain English)

**1. The pre-screen filled the development and sealed sets.** It played 328 candidate worlds, kept 84, and locked the
selection.
- **Selection:** `selection.json`, sha256 `acaa60c473bd63bcf72303bab2511b4a770f6a3da1ef547233ec9a8ccb5eb176`.
- **What was dropped:** almost every rejection was a world that the hand-written stacks already fill above the line.
  The 0.50 fill floor dropped one candidate. No candidate died. 227 of the 3,072 pool draws were outside the ρ band
  (ρ ≤ 3.1) and were never played.

| split | size | family | regime | gate worlds kept / wanted | reserves | candidates used / budget | dropped by line | gates' best fill (mean, min–max) |
|---|---|---|---|---|---|---|---|---|
| development | 12 | `ws_loaded` | calm | 8 / 8 | 2 | 30 / 40 | 20 | 0.843 (0.573–0.926) |
| development | 12 | `ws_loaded` | shocked | **3 / 4** | 0 | 24 / 24 | 21 | 0.632 (0.521–0.811) |
| development | 42 | `ws_loaded` | calm | 3 / 4 → 3 | 0 | 24 / 24 | 21 | 0.871 (0.798–0.911) |
| development | 42 | `ws_wide` | calm | 5 (4 + the shortfall) | 2 | 12 / 28 | 5 | 0.848 (0.797–0.922) |
| development | 42 | `ws_loaded` | shocked | 2 / 2 | 1 | 16 / 16 | 13 | 0.874 (0.870–0.879) |
| development | 42 | `ws_wide` | shocked | 2 / 2 | 2 | 7 / 16 | 3 | 0.794 (0.776–0.813) |
| sealed | 12 | `ws_loaded` | calm | 16 / 16 | 2 | 72 / 72 | 54 | 0.891 (0.755–0.929) |
| sealed | 12 | `ws_loaded` | shocked | 8 / 8 | 0 | 40 / 40 | 32 | 0.809 (0.718–0.880) |
| sealed | 42 | `ws_loaded` | calm | 7 / 8 → 7 | 0 | 40 / 40 | 32 (+1 fill floor) | 0.841 (0.673–0.927) |
| sealed | 42 | `ws_wide` | calm | 9 (8 + the shortfall) | 2 | 14 / 44 | 3 | 0.826 (0.740–0.925) |
| sealed | 42 | `ws_loaded` | shocked | 2 / 4 → 2 | 0 | 24 / 24 | 22 | 0.849 (0.830–0.868) |
| sealed | 42 | `ws_wide` | shocked | 6 (4 + the shortfall) | 2 | 16 / 32 | 8 | 0.799 (0.766–0.858) |

- **Shortfalls passed between families (ruling 5).** At 42 producers `ws_loaded` is the harder family to keep.
  Its shortfall passed to `ws_wide`, which filled it, so every 42-producer cell has its full count:
  - development: 8 calm, 4 shocked;
  - sealed: 16 calm, 8 shocked.
- **The one short gate cell.** Development 12-producer shocked keeps 3 of its 4 gate worlds and no reserve: 21 of 24
  candidates filled at or above 0.88. The calm cell has 8 worlds, so the 2 : 1 rule holds and nothing was trimmed.
  No cell is `short` under ruling 11, which needs fewer than half a calm count.
- **Reserves.** Several cells have fewer reserves than 2:
  - `ws_loaded` 42 everywhere;
  - 12-producer shocked in both splits.

  Reserves only replace worlds whose hindsight baseline is zero or whose argmax member dies. None of either occurred
  in the re-pilot.
- **Choice levels.** `ws_loaded` alternates dense and `sparse_f4` by candidate index. Among the kept worlds the balance
  varies:
  - development 12 calm: 2 dense, 6 `sparse_f4`;
  - sealed 42 calm: 6 dense, 1 `sparse_f4`;
  - full balance in `selection.json`, as ruling 6 asks.

**2. The kept worlds leave room and every units margin is attainable.** The re-pilot played EXP-0148's roster on the
23 development gate worlds: `entity_planner` with 11 routers, plus both `k5_rf5` stacks. That was 3,422 rows, with no
contract failures.

**Headroom check** (median over worlds of the per-episode best member's fill, against the 0.95 line):

| family | size | worlds | median best fill |
|---|---|---:|---:|
| `ws_loaded` | 12 | 11 | 0.855 |
| `ws_loaded` | 42 | 5 | 0.887 |
| `ws_wide` | 42 | 7 | 0.806 |

All three pass.

**Perfect-fill ratio** (ordered units over the hindsight baseline's units, per gate cell; the most a perfect candidate
could gain):

| size | regime | worlds | perfect-fill ratio | margin |
|---|---|---:|---:|---:|
| 12 | calm | 8 | 1.21 | 1.05 |
| 12 | shocked | 3 | 1.64 | 1.10 |
| 42 | calm | 8 | 1.17 | 1.05 |
| 42 | shocked | 4 | 1.20 | 1.10 |

On EXP-0148's v2 worlds the ratio was at most 1.005. On these worlds a candidate can now reach every margin.

**3. The full-order clause on the roster (Z = 0.95).**
- **Method (R8).** The hindsight baseline's full-order share is the share of the member whose units set each
  world-episode's baseline. A member's ratio to it is averaged over the cell's worlds, as the gate does.
- **Gate cells.** Every `entity_planner` member in the top five fails, at 0.31–0.82. `k5_rf5` with MWW passes
  everywhere, at 0.998–1.101.
- **`k5_rf5` with `makeable_split`** sets the hindsight baseline on most world-episodes, yet fails the clause on the
  12-producer shocked gate worlds: 0.886, its lowest world 0.708. It passes the other three cells (0.976–0.994).

  Here is why. On the 12-shocked episodes where MWW sets the units baseline (11 of 30), the baseline's full-order
  share is MWW's, which is much higher than `makeable_split`'s. A candidate that splits orders as `makeable_split`
  does would fail `full_orders` there while matching the hindsight baseline on units. That is what R8 intends, but
  the director should see it before 7.1.
- **Guard cells.** Both `k5_rf5` stacks pass (0.995–1.000). The `entity_planner` members pass except `blend_0.5` at
  42 shocked (0.949).

**4. Replicate noise of the two no-regression measures on the guard cells** (EXP-0148's guard rows; every replicated
member and every ordered pair of replicates, 80 pairs per cell). The **deciding** measure is the equal-weight mean of
world ratios. The **pooled** measure is Σ units / Σ units.

| size | regime | deciding: min / 5th pct / median | pooled: min / 5th pct / median |
|---|---|---|---|
| 12 | calm | 0.9925 / 0.9935 / 1.0000 | 0.9921 / 0.9934 / 1.0000 |
| 12 | shocked | 0.9883 / 0.9941 / 1.0000 | 0.9879 / 0.9936 / 1.0000 |
| 42 | calm | 0.9953 / 0.9965 / 1.0000 | 0.9954 / 0.9966 / 1.0000 |
| 42 | shocked | 0.9972 / 0.9980 / 1.0000 | 0.9973 / 0.9980 / 1.0000 |

The two measures do not part: two runs of the same policy differ by at most 1.2% under either. G = 0.98 sits outside
this noise in every cell.

**Deaths in the re-pilot:** 6 runs, all `entity_planner`:
- `obs_price`: 1 on `ws_loaded` 42 shocked, 2 on `ws_wide` 42 shocked;
- `even_split_rotating`: 3 on `ws_wide` 42 calm.

No `k5_rf5` run died, and no candidate died in the pre-screen.

### 7.1 on the new set (re-sized, rough)

The development screen plays the 110-member draft roster (262 runs per world-episode) on the played worlds:
- 24 guard worlds;
- 23 gate worlds: 54 world-episodes at 12 producers, 64 at 42.

**Measured scaling.**
- The re-pilot (29 runs per world-episode) took 12.9 vCPU-h of worker time; about 92% of it was the 42-producer gate
  worlds.
- From the re-time's class seconds, the draft roster costs 7.0–7.9 × the pilot roster per world-episode.

| plan | compute vCPU-h (rough) |
|---|---:|
| one wave, draft roster everywhere | ≈ 7.5 (12 gate) + 93 (42 gate) + 22 (guards) ≈ **123** |
| two waves: draft roster on 12-producer gate and guards, a W2 of pilot size on 42-producer gate | ≈ 7.5 + 12 + 22 ≈ **41** |
| as above, with 42-producer guard worlds at their first episode (EXP-0148's variant) | ≈ **26** |

These are planning figures, not a sizing run: the per-family split of the re-pilot is estimated, and W2's members are
modelled. 7.1 needs re-planning on the R9 set (which worlds get the full roster) before a timing probe; that is the
director's.

## Cautions

- **First episodes stand in for a world's episodes** in the pre-screen: 3 selection seeds, never registry episode
  seeds. A kept world's registry episodes can fill differently; the re-pilot's median best fills (0.81–0.89) sit
  below the pre-screen's lines, as they should.
- **Guard rows.** They are EXP-0148's: the same jobs, code path and rules, not replayed.
- **Monitored only.** Under `by_part`, `inversion_rate` counts a partly delivered order as rejected, and the
  denominators of `consumer_rejection_rate` include parts. Both are monitored only.
- **Sealed candidates.** They were played by the two hand-written stacks only, on selection seeds. No candidate policy
  and no registry episode of a sealed world was played.

## Setup and run

- **Code:** run commit `e8b952a1cf447678df5a991dc7b14795db33a650`. It holds 14.5 + 15.1 (3a5a58e2), ruling 11
  (4dce8d86) and the review fixes with rulings 12 and 13 (e8b952a1).
- **Machine:** one Hetzner `ccx53` (32 vCPU, x86), created on the first try. Plain ubuntu-24.04, tailnet only, firewall
  `worker-no-public`. The one-off cloud-init was deleted right after create. The tree (6,701 files) was proved
  byte-equal before and after install.
- **Full suite** (140 files, 2 min 54 s): **3,802 passed, 4 skipped, 1 deselected, 0 failed**. That is 3,776 plus 26
  new tests.
- **`ws_loaded` 42 timing.** One selection world-episode costs 29.4 s against `ws_wide` 42's 65.1 s, a ratio of 0.45.
  The estimate fell from 33 to 24.5 vCPU-h, so the run continued.
- **Pre-screen** (`python -m tokenomics.eval.prescreen --mode run --workers 32`):
  - 5 waves, 15 min 20 s;
  - exit 0, `contract_failures.csv` header-only;
  - selection locked, `acaa60c4…`.
- **Draft** (`--mode draft`) → `artifacts/worlds_v3_draft.json`: 72 guard worlds and 71 gate worlds over both splits,
  13 region reserves, under `spend_cutoff` + `by_part`.
- **Re-pilot** (`python -m tokenomics.eval.gate --mode screen --dry-run --roster roster_v3_pilot_ep.json --reserves none
  --families ws_loaded,ws_wide --workers 32`):
  - 24 min 7 s;
  - exit 0 (headroom passed), `contract_failures.csv` header-only.
- **Stops.** The director approved 50 vCPU-h, then lowered it to 37 (1.5 × the measured 24.5) while the run was going.
  A detached stopper held the 37 deadline (10:07:56Z), and the worker-life guard and watchdog were moved to 42. The
  run ended at 09:38:39Z, well inside it.
- **Watchdog:** pulled on the exit marker, sha256 lists equal (199 files), deleted the worker. `hcloud server list`
  shows only the research VM.
- **Cost: worker life 24.59 vCPU-h.**

  | step | vCPU-h |
  |---|---:|
  | setup | 1.11 |
  | suite | 1.55 |
  | timing | 0.33 |
  | pre-screen | 8.18 |
  | re-pilot | 12.86 |
  | marker → delete | 0.56 |

  Steps 2–4 (the run, against the stop of 37) took 21.38. Tranche G1: 24.23 + 24.59 = **48.82 of 75**.

Files:
- `artifacts/prescreen/`: `selection.json`, `selection_lock.json`, `candidates.csv` (every draw, with ρ, fills and
  decision), `episodes.csv`, `spec.json`, `contract_failures.csv`, `run.exit`;
- `artifacts/worlds_v3_draft.json`: the v3 draft built from the selection;
- `artifacts/repilot/`: the screen's outputs;
- `artifacts/timing/time42.json`;
- `artifacts/suite/`, `suite_counts.txt`, `stamps`, `job.exit`, `artifacts/logs/`;
- `analysis.py` → `analysis.json`.

## Director's addendum (2026-12-01): own check from the rows, and rulings

Recomputed from `artifacts/repilot/episodes.csv` (3,422 rows) without the analysis script.

- **Attainability confirmed:** the perfect-fill ratio per cell (mean of world ratios) is 1.210 (12 calm), 1.642 (12
  shocked), 1.171 (42 calm), 1.204 (42 shocked).
- **12 shocked is the hardest and thinnest cell:** 3 gate worlds, no reserve, and the best member's median fill per
  world-episode is 0.569 (the other cells 0.83 to 0.88).
- **`full_orders` on the two strongest stacks reproduces:** `k5_rf5` × `makeable_split` 0.976 / 0.886 / 0.987 / 0.994
  (lowest world 0.708 at 12 shocked); `k5_rf5` × MWW 1.024 / 1.101 / 0.998 / 1.062. Their own full-order shares at 12
  shocked are 0.542 (split) and 0.652 (whole): on the hardest worlds the split that follows what producers can make
  gives up 11 points of orders in full for the same units.
- **Rulings (add-gate-v3 design.md, R9 rulings 14 to 17):** G = 0.98 fixed; `full_orders` stays as R8 defines it (a
  stack that ties on units and delivers 11% fewer orders in full is what the guard is for, also when it is the
  strongest hand-written stack by units); the thin cells are widened before the screen; the screen is planned in two
  waves by size.
