# Design: the sealed read of `s7` on set v4.1

## D1. What is read

`s7` (`experiments/EXP-0194-*/artifacts/fit/s7.pt`, sha256 `2dce3ee0…`) on the sealed split of set v4.1: 48
`ws_heavy` gate worlds and 48 `sparse_wide` guard worlds, their registry episodes, 12 and 42 producers. Registry
`worlds_v4.json` and roster `roster_v4.json` as frozen; parameters `side_effect_params_v4_1.json` after its freeze
(`add-run-down-tie-reference` 2.2). No sealed world is played before that freeze.

## D2. One full play

The roster's 46 members and `s7` with its twins on the shocked worlds play every sealed world-episode through the
gate's job runner, in one run; the verdict comes from `gate.compute_report`. Every 12-producer play is recorded
and the candidate's at 42. Before any sealed job starts, the worker replays a seeded sample of development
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

**Disk (the director, 2026-12-20).** After the allowed clean-up 14 GB are free. The space is made by pruning the
local LFS store (`git lfs prune --verify-remote`: about 18 GB of objects no current file refers to, each checked
present on the remote before it is removed, fetchable back with `git lfs pull --include`). The untracked
EXP-0158 `local/` directories (20.8 GB, imitation records that exist nowhere else) are not deleted.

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
