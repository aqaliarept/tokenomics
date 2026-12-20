# Design: the sealed read of `s7` on set v4.1

## D1. What is read

`s7` (`experiments/EXP-0194-*/artifacts/fit/s7.pt`, sha256 `2dce3ee0…`) on the sealed split of set v4.1: 48
`ws_heavy` gate worlds and 48 `sparse_wide` guard worlds, their registry episodes, 12 and 42 producers. Registry
`worlds_v4.json` and roster `roster_v4.json` as frozen; parameters `side_effect_params_v4_1.json` after its freeze
(`add-run-down-tie-reference` 2.2). No sealed world is played before that freeze.

## D2. One full play

The roster's 46 members and `s7` with its twins on the shocked worlds play every sealed world-episode through the
gate's job runner, in one run; the verdict comes from `gate.compute_report`. The candidate's plays and its twins are recorded at both
sizes (D5); the members' are not. Before any sealed job starts, the worker replays a seeded sample of development
member world-episodes and of `s7`'s and requires them equal to EXP-0190's and EXP-0195's rows (the reuse checks of
rebuild ruling 88): a difference stops the run with no sealed world played. The members' sealed rows are kept as
the reference for later reads by reuse.

## D3. The reading, stated before the play

The verdict under set v4.1, nothing else: `accept` (no failing clause) or `reject` (the failing clauses named).
- `accept`: the director promotes `s7` to champion and reports the decision with the table to the user.
- `reject`: `s7` is not promoted. The report names each failing clause with its cell value and line.

## D4. Rules that keep the sealed split a test

- **A ledger** (`experiments/sealed_ledger_v4.json`): one entry per sealed read (candidate hash, pre-registration
  hash, run commit, date, verdict). A read needs exactly one pending entry naming its candidate and
  pre-registration; a finished entry is closed.
- **At most three sealed reads on set v4.1.** A fourth needs a new sealed split.
- **After a read, only verdict-level numbers are used:** the clauses, the cell values, the counts of worlds below
  a line. The candidate's per-world sealed rows and its sealed events are not opened for diagnosis or for the
  design of the next stack; diagnosis stays on development and training worlds. Validity checks (recompute,
  manifest, replays) read what they must.
- **No dry run touches a sealed world.** Smokes play development worlds; the driver refuses a sealed world under
  `--dry-run`.

## D5. Size and budget (the superviser's price, rebuild ruling 90)

32,576 jobs, 281,751 CPU-s from measured seconds (members 89%). A ccx53: about 3.3 hours, estimate 105.3, stop
157.9; fallback a ccx43 (6.0 hours, 95.7 / 143.5). The larger machine is taken: everything waits on this read.
**Tranche S1 = 170 vCPU-h** (the director, 2026-12-20), its own ledger; the suite ledgers of this change on its
reserve line of 6. The stop is lowered to 1.5 × the timing estimate; an estimate above 115 comes back to the
director. The dataset is about 7 GB: the launch needs 20 GB free on `/srv/research`, and the watchdog's pull
leaves the conversion intermediates on the worker.

**Disk and recording (the director, 2026-12-20, replacing the first note).** The LFS prune is not run: of 1,619
candidates 11 are on the remote, 851 are held only by T3's local checkpoint refs (the user's tool's snapshots)
and 757 by no ref, so none of them can be fetched back. EXP-0158's untracked `local/` records are not deleted
either. Instead **the sealed read records the candidate's plays and its twins only, at both sizes** (about 1.1 GB,
from EXP-0195's 560 MB on the development split); the members' 12-producer plays are not recorded. The measured
cost that justifies the smaller subset: about 6 GB of disk the machine does not have, and about 1,400 s of serial
conversion (about 12 vCPU-h on a ccx53). D4 already forbids diagnosis on sealed events, so the members' sealed
events would serve no reading; the unit check against the events covers the candidate's rows, and the members'
rows are covered by the development replay sample and the recompute. The launch needs 6 GB free (14 are).

## D6. Not in this read

The labeller's reference rows on sealed worlds; any second candidate; any change of margins or worlds.

## Risks

- **A reject is likely enough to plan for.** From the development spread: the `ws_heavy` 42 shocked margin (1.112
  against 1.10, the full-fill ceiling 1.145) holds with a probability of about 0.74; no world below the baseline
  among 48 is uncertain (on development `s7` sits at the ceiling on the worlds with the lowest ratios, and two of
  128 world-episodes are below 1). The read is worth its price either way: it is the first evidence of whether
  the stack generalises.
- **Three reads inflate an accept.** The limit, the ledger and the rule on sealed rows are the control; every
  read is reported to the user with its number in the ledger.

## The go (the director, 2026-12-20)

Set v4.1 is frozen (`add-run-down-tie-reference`, the freeze note). The sealed read of `s7` is ordered: a ccx53
(fallback a ccx43), estimate 92.8, stop 139.3, tranche S1 = 170; first sealed read on this set (ledger entry 1 of
3). It launches without a further word once the parameter file is packaged, the ledger is complete at the run
commit, the pre-registration is frozen and the sealed ledger holds its one pending entry. It comes back to the
director before any sealed world is played if the timing estimate passes 115 or a development check differs.

## The read (the director, 2026-12-20)

EXP-0196, run commit a39e5f06, a ccx53: valid, recompute MATCH, verdict **`accept`** under set v4.1, no failing
clause. Read at verdict level only (`reading.json`, the exit markers, `checks_passed.json`; the per-world sealed
rows and the candidate's sealed events were not opened): 32,576 jobs, no problem; the development checks equal
before any sealed world (36 member plays, 18 of them baseline setters, 6 `s6`, 6 `s7`); 81.475 vCPU-h (estimate
93.4), tranche S1 at about 84.3 of 170.

| cell | units (line) | worlds below 1 | worst fill (0.95) |
|---|---:|---:|---:|
| `ws_heavy` 12 calm | 1.236 (1.05) | 0 | 0.997 |
| `ws_heavy` 12 shocked | 1.243 (1.10) | 0 | 0.997 |
| `ws_heavy` 42 calm | 1.199 (1.05) | 0 | 1.000 |
| `ws_heavy` 42 shocked | 1.364 (1.10) | 0 | 1.000 |
| guard 12 calm | 1.000 (0.98) | 1 | 0.999 |
| guard 12 shocked | 0.995 (0.98) | 8 | 0.988 |
| guard 42 calm | 1.000 (0.98) | 0 | 1.000 |
| guard 42 shocked | 0.995 (0.98) | 8 | 0.971 |

Run-down 1.000 on the hard cells and 0.980 to 0.990 on the guard cells (line 0.95); orders in full 1.35 to 1.90
on the hard cells; no death; no hard world below the hindsight baseline. The two clauses the development spread
marked as likely to fail both held with room (the 42 shocked margin reads 1.364; no losing world among 48).

**Decision: `s7` is promoted to champion** (rebuild ruling 91). The ledger entry is closed with `accept`
(entry 1 of 3). The promotion takes effect with the commit that records it, on a green unconditional `full`.
