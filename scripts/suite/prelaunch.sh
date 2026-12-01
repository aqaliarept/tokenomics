#!/bin/bash
# prelaunch.sh — the research VM's gate before any worker is created (add-affected-test-selection design.md D5): the
# working tree must be clean (tracked files equal HEAD; the files that differ are named) and the ledger complete at HEAD
# (`suite.py check`, digest-only). Exit 0 = launch allowed. Else 2: commit or revert the named files, or play the listed
# test files with `suite.py run` here (up to 120 recorded CPU-s, none `needs_content`) or on a small worker
# (scripts/suite/small_worker.sh), commit the ledger, then launch.
set -u
ROOT=${SUITE_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}
DIRTY=$(git -C "$ROOT" status --porcelain --untracked-files=no)
if [ -n "$DIRTY" ]; then
  echo "$DIRTY" >&2
  echo "[prelaunch] REFUSED: the working tree differs from HEAD (above); the ledger proves a commit, not a tree" >&2
  exit 2
fi
PY=${SUITE_PYTHON:-$ROOT/.venv/bin/python}
SUITE_ROOT="$ROOT" OMP_NUM_THREADS=1 "$PY" "$(dirname "$0")/suite.py" check
rc=$?
[ $rc = 0 ] && echo "[prelaunch] ledger complete at $(git -C "$ROOT" rev-parse --short HEAD): launch allowed" \
  || echo "[prelaunch] REFUSED: the ledger is not complete at HEAD; play the files above first" >&2
exit $rc
