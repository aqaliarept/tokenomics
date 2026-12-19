# EXP-0187: the corner read of `ws_heavy` at 12 and 42 producers (add-gate-v4 D11, rulings 13–15, task 7.2): `family_thin`

**Play only, no fit; not an acceptance read.**

## Plain English

EXP-0186 found the room after the start in one corner of the world space: demand far above the capacity installed at
reset. The **load** k_c × m_q is the product of the consumer and quantity multipliers. In the corner, load is above 9.1
and the capacity scale is 0.5 or less. The user chose that corner whole as the gate's hard family, `ws_heavy` (ruling
13). Before any world is selected, this read measured the corner at both sizes. It asked two questions:
- does the corner still leave room after the start?
- does the hand-written member without the upgrade refusal, `k5_rf3x_nocap` (EXP-0161), belong in the roster?

**The sample.** 96 fresh worlds at 12 producers and 32 at 42, half calm and half shocked. They were drawn from the
atlas's lever distribution conditioned on the corner (k_c and m_q log-uniform on [9.1 / 8, 8], capacity scale on
[0.25, 0.5], a draw kept when its load is above 9.1).
- Calm worlds have no shocks and take the sampler's demand pattern, every kind (ruling 15).
- Shocked worlds are `drift` under `shocks-i`, as in every gate set.

**The plays.** One episode a world under the rules of new world sets, read on the orders placed after cycle 30 (D9).
- The seven hand-written members played every world: the four of U4, `k5_rf5x` × `random`, and `k5_rf3x_nocap` with
  `makeable_split` and with `mww_keyed`.
- `s6` played every world as a report.
- The labeller (the stage-B planner) played eight in-band worlds at 12, as a reference.

**How a world is classed.** The best member's fill of the orders placed after cycle 30 sorts it, as in EXP-0186:
- `saturated`: 95% or more;
- `thin`: from the gate's line (93% calm, 88% shocked) to 95%;
- **in band**: 50% up to the line. This is room a candidate could use;
- `low`: under 50%.

**The pre-stated reading:** `family_stands` when at least a third of the worlds are in band in each of the four cells
(12 / 42 × calm / shocked). Otherwise `family_thin`, with the short cells named.

**Results:**
- **`family_thin`.** In band:
  - 12 calm 8 of 48 (17%);
  - 12 shocked 7 of 48 (15%);
  - 42 calm 4 of 16 (25%);
  - 42 shocked 6 of 16 (38%).

  Only the 42 shocked cell reaches a third. Short: 12 calm, 12 shocked, 42 calm.
- **The rest:** 90 of 128 worlds are saturated (70%), 6 thin and 7 low. No best member died.
- **The member without the upgrade refusal stays out of the roster** (`no_refusal_stays_out`). It sets the baseline on 7
  of the 128 worlds, and on none of the 25 in-band worlds. `k5_rf5x_nocap` × `makeable_split` sets it on 102.
- **`s6` is ahead wherever the members leave room** (reported):
  - in band at 12, 15 of 15 worlds, by 1.14 to 1.86 times the best member (median 1.25);
  - in band at 42, 9 of 10 worlds, by 0.97 to 1.46 times (median 1.13);
  - with 1.5 times the member's working capacity at the end (median, 12 and 42);
  - on the saturated worlds it sits at a median 0.995 of the best member;
  - on the 7 low worlds it delivers 1.7 to 2.9 times the best member's units.
- **The labeller reaches the same level** on its eight in-band worlds at 12: 1.15 to 1.93 times the best member, within
  0.08 of `s6` on each.
- **No `s6` bid passed the accept slots.** The longest bid list was 68 at 12 (slots 256) and 514 at 42 (slots 2,048).
  The v4 value of 1,024 at 42 would have held this list, but would have put it past the timing check's half line of 512.

**What changes.** By the pre-stated reading, the corner as sampled under the gate's two regimes is thin. Three of the
four cells fall short of a third in band. D11 now offers two moves, both pre-stated:
- narrow the lever ranges once from the table;
- report the short cells to the user.

The choice goes to the director (task 7.3). The registry and the pre-screen would refuse a `ws_heavy` selection today
in eight places (notes/7.2.md); that list goes with it.

## Results

**Classes per cell** (the best of the seven members, after W):

| cell | worlds | saturated | thin | in band (rising / flat) | low | dead | in band share (line 1/3) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 12 calm | 48 | 34 | 2 | 8 (4 / 4) | 4 | 0 | 0.167 short |
| 12 shocked | 48 | 37 | 3 | 7 (3 / 4) | 1 | 0 | 0.146 short |
| 42 calm | 16 | 10 | 1 | 4 (3 / 1) | 1 | 0 | 0.250 short |
| 42 shocked | 16 | 9 | 0 | 6 (4 / 2) | 1 | 0 | 0.375 |
| all | 128 | 90 | 6 | 25 (14 / 11) | 7 | 0 | 0.195 |

**Against EXP-0186's corner.** The probe's 29 corner worlds held 10 in band (34%) under all seven patterns.
- On the gate's two patterns alone, its corner held only 5 worlds: calm `cyclic` 2 (1 in band) and shocked `drift` 3
  (2 in band). That is too few to predict from.
- The same corner at the gate's regimes and a larger sample reads half the probe's share: 25 of 128 (20%).

**The calm cells by pattern kind** (reported, never deciding). At 12:

| pattern | worlds | in band |
|---|---:|---:|
| cyclic | 10 | 2 (0.20) |
| iid | 9 | 1 (0.11) |
| hit | 9 | 3 (0.33) |
| drift | 7 | 1 (0.14) |
| seasonal | 7 | 0 |
| switch | 5 | 1 (0.20) |
| burst | 1 | 0 |

At 42 each kind holds 1 to 4 worlds, too few to read (`cells["42:calm"]["by_pattern"]` in `artifacts/reading.json`).

**The member that sets the baseline** (worlds):

| cell | `k5_rf5x_nocap` × `makeable_split` | `k5_rf5x` × `random` | `k5_rf3x_nocap` × `makeable_split` | `k5_rf5x` × `mww_keyed` | `k5_rf5x_nocap` × `random` |
|---|---:|---:|---:|---:|---:|
| 12 calm | 41 | 4 | 3 | 0 | 0 |
| 12 shocked | 43 | 2 | 2 | 1 | 0 |
| 42 calm | 11 | 4 | 1 | 0 | 0 |
| 42 shocked | 7 | 5 | 1 | 1 | 2 |

`k5_rf3x_nocap`'s share of the in-band worlds is 0 for each of its two members (line 0.10).

**`s6` and the labeller on the in-band worlds** (units after W over the best member's; `s6` reported, never deciding):

| cell | best member's fill | `s6` / best |
|---|---|---|
| 12 calm | 0.57–0.86 | 1.15–1.69 |
| 12 shocked | 0.51–0.81 | 1.14–1.86 |
| 42 calm | 0.87–0.92 | 0.97–1.14 |
| 42 shocked | 0.66–0.85 | 1.12–1.46 |

- `s6`'s working capacity at the end over the best member's, median over the in-band worlds: 1.53 at 12, 1.45 at 42.
- Held stock per cycle: 0.93 at 12, 0.46 at 42.

| labeller world | class | best fill | labeller / best | `s6` / best |
|---|---|---:|---:|---:|
| calm-12-0002 | rising | 0.734 | 1.356 | 1.275 |
| shocked-12-0002 | rising | 0.791 | 1.258 | 1.241 |
| calm-12-0003 | flat | 0.605 | 1.653 | 1.653 |
| shocked-12-0027 | flat | 0.720 | 1.389 | 1.369 |
| calm-12-0026 | rising | 0.589 | 1.669 | 1.690 |
| shocked-12-0032 | flat | 0.514 | 1.930 | 1.860 |
| calm-12-0039 | rising | 0.862 | 1.151 | 1.151 |
| shocked-12-0038 | flat | 0.799 | 1.251 | 1.244 |

The labeller and `s6` share the members' room almost exactly: the room the members leave is room a planner reaches.

**Where the room is.**
- The in-band worlds' median load is 25.3, against 14.1 on the saturated ones. Their capacity scale is about the same
  (median 0.38 against 0.37).
- The tightness ρ is reported beside the load: on the in-band worlds it runs 2.0 to 15.5.

## Validity

- 128 worlds × 8 plays + 10 labeller plays (2 timing, 8 read). No member, `s6` or labeller play failed.
- Every world holds its seven member rows, with equal demand and shock digests across its plays, the labeller's
  included.
- The labeller's world, at play and as recorded, has the `config_digest` the dataset records on its world's member
  episode.
- The dataset holds 1,034 episodes: 1,585 Parquet files, 1.21 GB.
  - On the worker: it verifies against its manifest and holds exactly the rows' episodes.
  - On the research VM: every file's sha256 and size equal the manifest's, with no stray file.
- Every recorded row's units, after W and before, equal the event query (`fill_by_placement_v2.sql`,
  `gate_events.unit_problems`).
- **Recompute MATCH on the worker.** The research VM's recompute passed the 2-minute limit on this dataset and was
  stopped; the VM checks are the manifest check above and one replay.
- One `s6` episode replayed exactly from its Parquet tables (`ws-gate-v4-heavy-calm-12-0002`, 2.3 s).
- **The slot check in the timing step passed.** `s6`'s longest lists on the 8 timing worlds were bids 34–68 at 12 and
  50–359 at 42, reservations ≤ 1, pending 0.

**Cautions.**
- One episode a world. A world's class rests on one play per member.
- The read is not a selection. A `ws_heavy` selection needs its own sampler, keep filter, seed source and members in
  the registry and the pre-screen. Today they would refuse it in eight places (notes/7.2.md, "The registry and the
  pre-screen").
- `s6` and the labeller are reported. `s6`'s lead is on worlds outside its training, one episode a world.
- The `low` worlds (best member under 50%) are not room by D11's classes, though `s6` delivers 1.7 to 2.9 times the
  members' units there. Counting them with the in-band worlds would still leave 12 calm (25%) and 12 shocked (17%)
  short of a third.

## Run

- **Pre-registration:** `openspec/changes/add-gate-v4/notes/7.2.md`, frozen at 3668182c (sha256 `800f10a6…`, checked
  by `heavy-scripts/launch_heavy.sh`).
- **Run commit:** `df1bacd4`, with the suite ledger complete there (1ed7694d: 158 files green on small worker
  181764960, 1.204 vCPU-h, the reserve).
- **Worker:** ccx33 181768270, launched in the foreground; the alive check passed (guard, watchdog, state file).
- **Timing:** estimate 8.274 vCPU-h, stop 12.411. `lower_stop.sh` lowered the sweep's state file and the guard from 30
  to 12.411, and the watchdog to 12.211. Both restarted with the server's created time.
- **Time and cost:** the play ran 20:05–20:39Z (34 min). Worker life **4.922 vCPU-h**, booked to G2.
- **Arm names:**
  - U4: `k5_rf5x` × `mww_keyed`, `k5_rf5x_nocap` × `makeable_split`, × `mww_keyed`, × `random`;
  - `k5_rf5x` × `random`;
  - `k5_rf3x_nocap` = `entity_planner_buyahead_k5_rf3_ex_nocap`, rebuild ruling 43.

## Events

- **Dataset:** `EXP-0187-gate-v4-heavy` at `/srv/research/event-data/EXP-0187-gate-v4-heavy/run/heavy/events/dataset`
  (outside git). Manifest: `artifacts/manifest.json`. Block table: `artifacts/blocks.json`.
- **Accept lists:** `accept_lists.sql` over `turn_decision` (`reading.json` `s6_lists`, `timing.json`).
- **Intermediates:** the three checks held before deletion: verify (worker, plus the VM's manifest check), recompute
  MATCH (worker), and one exact replay (VM). `segments_json/`, `work/` and `staging/` were then deleted (2.8 GB). The
  Parquet and the manifest are untouched.

## Conclusions

- **`family_thin`.** Under the gate's two regimes, the corner leaves room after the start on 15–38% of its worlds per
  cell. Only 42 shocked reaches the pre-stated third; 12 calm, 12 shocked and 42 calm fall short.
- **The roster stays as it is:** `k5_rf3x_nocap` sets no in-band baseline.
- **The room the members leave is reachable.** `s6` and the labeller both exceed the best member there by 1.1 to
  1.9 times at 12.
- **Next (D11, pre-stated):** narrow the lever ranges once from the table, or report the short cells to the user. The
  registry / pre-screen refusals go with it. This is the director's call (task 7.3).
