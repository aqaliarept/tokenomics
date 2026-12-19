# EXP-0188: the pre-screen of `ws_heavy`, both splits and sizes (add-gate-v4 D12, ruling 16, task 8.2): every cell filled

**Play only, no fit; not an acceptance read.** The selection of set v4's hard worlds.

## Plain English

**The question.** The user chose the corner of heavy load on thin capacity as the gate's hard family, `ws_heavy`.
After EXP-0187, the director raised the family's load floor once, to 13.6 (load = k_c × m_q), and ordered the
selection (D12). This run picks fresh `ws_heavy` worlds for set v4. It must fill v3's counts:
- development: 8 calm and 4 shocked gate worlds per size;
- sealed: 16 and 8;
- two reserves per split, size and regime;
- 72 gate worlds and 16 reserves in all.

**How a world is picked.** Each cell has its own stream of candidate worlds, drawn from the atlas's lever distribution
inside the family. Two hand-written members play each candidate on 3 selection episodes:
- `k5_rf5x_nocap` × `makeable_split`;
- then `k5_rf5x` × `random`, twice.

A candidate is **kept** (keep rule `r11`) when:
- neither member dies;
- the better member's fill of the orders placed after cycle 30 lies between 0.50 and the gate's line (0.93 calm, 0.88
  shocked).

That is the room a candidate stack could use, after the start. A candidate where the first member already reaches the
line is dropped without playing the second ("staged").

**Results:**
- **Every cell is filled:** 72 gates and 16 reserves, 88 worlds. No cell is short and no shocked gate was trimmed.
- **Keep rates per cell:** 0.22 to 0.53 of the candidates read. Most drops were at the line: the first member already
  fills the cell's line. Inside the fill there were 15 fill-floor drops (best fill under 0.50) and 2 deaths, both at sealed
  42 shocked.
- **The worlds kept:**
  - the tightness ρ runs 2.0 to 16.0 (69 of the 88 above 3.1, the old region families' cap);
  - the load runs 14 to 60;
  - the median best fill after W is 0.66 to 0.85 per cell;
  - calm worlds carry all seven demand patterns.
- **Rising:** 36 of the 44 kept worlds at 12 producers have a best member still rising at cycle 100, that is, the fill
  of the orders placed in cycles 76–100 is more than 0.05 above that of cycles 31–50. At 42 the flag is not computed
  (no events there). It is to be computed at the roster v4 screen, pending the director.
- **Which member is best:**
  - at 12: `k5_rf5x_nocap` × `makeable_split` is the best member on 41 of the 44 kept worlds;
  - at 42: 28 of 44, with `k5_rf5x` × `random` on the other 16.

**What changes.** Set v4's hard worlds exist. The draft registry is built from this lock by the director (task 8.3):
`prescreen_v4 --mode draft`. A check build from the lock loads, replays, holds the 88 worlds with v3's `sparse_wide`
guards, and has no coverage problem. Then comes the screen of roster v4.

## Results

**Per cell** (`spec.json` `result.cells`, `selection.json`):

| cell | gates + reserves | candidates read | kept | keep rate | staged stops | decided in the fill (kept / line / floor / death) | median best fill | median ρ | median load |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| dev 12 calm | 8 + 2 | 39 | 10 | 0.26 | 25 | 10 / 22 / 3 / 0 | 0.803 | 4.10 | 33.3 |
| dev 12 shocked | 4 + 2 | 22 | 6 | 0.27 | 13 | 6 / 12 / 0 / 0 | 0.770 | 4.81 | 24.6 |
| dev 42 calm | 8 + 2 | 24 | 10 | 0.42 | 10 | 10 / 10 / 1 / 0 | 0.854 | 4.37 | 24.2 |
| dev 42 shocked | 4 + 2 | 26 | 8 | 0.31 | 13 | 6 / 16 / 1 / 0 | 0.804 | 5.25 | 27.2 |
| sealed 12 calm | 16 + 2 | 49 | 18 | 0.37 | 25 | 18 / 24 / 5 / 0 | 0.786 | 4.71 | 24.3 |
| sealed 12 shocked | 8 + 2 | 46 | 10 | 0.22 | 33 | 10 / 26 / 2 / 0 | 0.797 | 5.95 | 31.0 |
| sealed 42 calm | 16 + 2 | 40 | 21 | 0.53 | 15 | 18 / 15 / 2 / 0 | 0.786 | 4.69 | 27.5 |
| sealed 42 shocked | 8 + 2 | 33 | 12 | 0.36 | 16 | 10 / 15 / 1 / 2 | 0.664 | 6.10 | 31.2 |

- "Candidates read" counts every candidate decided, including those past the fill, which the last wave played.
- "Decided in the fill" counts the candidates up to the one that filled the cell.

**Kept worlds:**
- **Rising flag at 12:**
  - dev calm 9 of 10, dev shocked 4 of 6;
  - sealed calm 17 of 18, sealed shocked 6 of 10;
  - at 42 `null`.
- **Choice:** kept at every level drawn.
  - 12: `sparse_f2` 22, `dense` 16, `sparse_f4` 6;
  - 42: `sparse_f2` 18, and the rest spread over the four other levels.
- **Calm demand patterns** (60 kept calm worlds): hit 14, drift 10, iid 9, switch 7, cyclic 6, seasonal 6, burst 4.

**Against the priors** (EXP-0187 above load 13.6, one episode), which set the price: keep shares of 0.24 / 0.21 at 12
and 0.33 / 0.50 at 42, calm / shocked. The measured keep rates, per split, were 0.26 / 0.27 and 0.37 / 0.22 at 12,
and 0.42 / 0.31 and 0.53 / 0.36 at 42. Close at 12; higher calm and lower shocked at 42.

## Validity

- 1,671 plays (846 at 12, 825 at 42). `contract_failures.csv` is header-only; the demand and shock digests are equal
  across each candidate's plays.
- The dataset holds 846 episodes, every 12-producer play: 169 Parquet files, 537 MB.
  - On the worker it verifies against its manifest and holds exactly the 12-producer rows' episodes.
  - On the research VM every file's sha256 and size equal the manifest's, with no stray file.
- **Recompute MATCH on the worker.** It rebuilt the selection from `episodes.csv` and the dataset, byte-equal to the
  lock, verified the dataset, and replayed one episode exactly.
- **One more episode replayed exactly on the VM** (`pre4-sea-ws_heavy-12-shocked-c046`, `k5_rf5x_nocap` ×
  `makeable_split`, 2.7 s).
- **The draft from the lock** (a check build, not committed: the draft is the director's, task 8.3) loads, passes
  `check_replay`, and has no coverage problem. Registry version `2ad8a36a…`: 88 `ws_heavy` worlds beside v3's
  `sparse_wide` guards and reserves, W 30, slots 256 / 96 / 96 at 12 and 2,048 / 128 / 96 at 42.

**Cautions.**
- Three selection episodes a candidate. The keep decision rests on the two members' mean over them.
- The rising flag at 42 is not computed: 42 recorded no events (8.2.md; pending the director).
- Calm `ws_heavy` worlds may carry demand drift (ruling 15). The registry admits it for this family only.
- 69 of the 88 kept worlds lie above ρ 3.1, the cap of the old region families. That cap does not apply to `ws_heavy`
  (D12).

## Run

- **Pre-registration:** `openspec/changes/add-gate-v4/notes/8.2.md`, frozen at e54212b6 (sha256 `bc1a60a1…`, checked by
  `ps4-scripts/launch_ps4.sh`).
- **Run commit:** `e54212b6`, with the suite ledger complete there (ece8e570: 159 files green on small worker
  181778493, 1.192 vCPU-h, the reserve).
- **Worker:** ccx33 181781937, launched in the foreground; the alive check passed (guard, watchdog, `lower_stop.sh`,
  state file).
- **Timing:**
  - mean seconds a play: 6.41 / 5.82 at 12, 22.62 / 20.84 at 42, for the two members;
  - estimate 12.608 vCPU-h, stop 18.912 (allowance 18: D12's 15, raised by the superviser under ruling 36, accepted
    at b0887f94);
  - `lower_stop.sh` lowered the state file and the guard from 27 to 18.912, and the watchdog to 18.712, at 22:02:47Z,
    with the created time kept.
- **Time and cost:** the play ran 21:55–22:49Z (54 min), 24,318 CPU-s in the jobs. Worker life **7.728 vCPU-h**, booked
  to G2.

## Events

- **Dataset:** `EXP-0188-gate-v4-prescreen` at
  `/srv/research/event-data/EXP-0188-gate-v4-prescreen/run/pre/events/dataset` (outside git). Manifest:
  `artifacts/manifest.json`.
- **The rising flags** come from `fill_by_placement_v2.sql` over the best member's recorded episodes.
- **Intermediates:** the three checks held before deletion (verify and recompute MATCH on the worker, the VM's manifest
  check, exact replays on the worker and the VM). `segments_json/` and `work/` were then deleted (1.3 GB). The Parquet
  and the manifest are untouched.

## The draft registry v4 (ruling 17, task 9.1)

- **Committed** as `tokenomics/tokenomics/eval/registry/worlds_v4_draft.json` (`registry.REGISTRY_V4_DRAFT`), built
  by `prescreen_v4 --mode draft` from this lock. Registry version **`2ad8a36a…`**, equal to the check build above; file
  sha256 `febb5c81…`. A test rebuilds it from `artifacts/selection.json` byte for byte.
- **Contents:** the 88 `ws_heavy` worlds with v3's `sparse_wide` guard worlds and reserves, W = 30, accept slots
  256 / 96 / 96 at 12 and 2,048 / 128 / 96 at 42.
- **It retires D2's draft `dca6058b…`** (`experiments/EXP-0180-gate-v4-rejudge/artifacts/worlds_v4_draft.json`, v3's
  hard families re-judged). That file stays only as the input of the records that read it (EXP-0181, EXP-0182).

## Conclusions

- **The selection is locked** (`e697c7e2…`) with every cell full: 72 gate worlds and 16 reserves of `ws_heavy`, kept
  by `r11` after the start, at keep rates of 0.22 to 0.53.
- **Most kept worlds at 12 are still rising at cycle 100** (36 of 44): their capacity is still being built.
- **Next (task 8.3, the director):** the draft registry from this lock, then the screen of roster v4, priced again from
  this run's seconds.
