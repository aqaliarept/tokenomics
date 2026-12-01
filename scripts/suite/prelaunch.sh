#!/bin/bash
# prelaunch.sh — the research VM's gate before any worker is created (add-affected-test-selection design.md D5): the
# ledger must be complete at HEAD (`suite.py check`, digest-only). Exit 0 = launch allowed; else the files still to play
# are printed: play them with `suite.py run` here (up to 120 recorded CPU-s, none needing LFS content) or on a small
# worker (scripts/suite/small_worker.sh), commit the ledger, then launch.
set -u
cd "$(dirname "$0")/../.."
OMP_NUM_THREADS=1 ./.venv/bin/python scripts/suite/suite.py check
rc=$?
[ $rc = 0 ] && echo "[prelaunch] ledger complete at $(git rev-parse --short HEAD): launch allowed" \
  || echo "[prelaunch] REFUSED: the ledger is not complete at HEAD; play the files above first" >&2
exit $rc
