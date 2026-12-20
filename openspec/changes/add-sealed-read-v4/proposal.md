# Proposal: the sealed read of the rebuilt stack on set v4.1

## Why

`s7` (EXP-0194's fit over `s6`) is the first learned stack to clear the development read of set v4 (EXP-0195,
rebuild ruling 90): every hard cell above its margin, the guard cells within theirs, no world below the hindsight
baseline, no death. The development worlds were used to find and to check its last change (the stock floor), so
they no longer say whether the stack generalises. The sealed split of the set has never been played. It is the
test the gate exists for.

## What Changes

- One sealed read of `s7` under set v4.1 (v4's registry and roster, the parameter file with the run-down
  reference among tied members, `add-run-down-tie-reference`): a full play of the roster and the candidate on
  the 96 sealed gate and guard worlds.
- A ledger of sealed reads and three rules that keep the sealed split usable: a limit of three reads on this set,
  no diagnosis on sealed rows, no dry run on a sealed world.
- On `accept` the director promotes `s7` and reports it; on `reject` the failing clauses are reported and the
  work goes on on development worlds.

## Impact

- Code: a sealed mode of the read driver (members played, not reused), the ledger, the pre-registration; no gate
  arithmetic changes.
- Specs: `gate-harness`.
- Compute: tranche S1, 170 vCPU-h (estimate 105.3 on a ccx53, stop 157.9; ledgers beside).
