#!/bin/bash
# prelaunch.sh — the research VM's gate before any worker is created (add-affected-test-selection design.md D5): the
# working tree must be clean (tracked files equal HEAD; the files that differ are named) and the ledger complete at HEAD
# (`suite.py check`, digest-only). Exit 0 = launch allowed. Else 2: commit or revert the named files, or play the listed
# test files with `suite.py run` here (up to 120 recorded CPU-s, none `needs_content`) or on a small worker
# (scripts/suite/small_worker.sh), commit the ledger, then launch.
# The check runs in a clean detached worktree of HEAD (LFS content not fetched), not in the working tree: the selector
# counts untracked files under a path a module names as inputs, so untracked data on the VM (pulled records, a run's
# local files) made the VM's verdict differ from a clean worker's (DIAGNOSTICS 55; the director, 2026-12-07). The
# worktree goes under SUITE_SCRATCH (default /srv/research/scratch, the large disk, never the root disk's /var/tmp)
# and is removed on exit.
set -u
ROOT=${SUITE_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}
DIRTY=$(git -C "$ROOT" status --porcelain --untracked-files=no)
if [ -n "$DIRTY" ]; then
  echo "$DIRTY" >&2
  echo "[prelaunch] REFUSED: the working tree differs from HEAD (above); the ledger proves a commit, not a tree" >&2
  exit 2
fi
PY=${SUITE_PYTHON:-$ROOT/.venv/bin/python}
SCRATCH=${SUITE_SCRATCH:-/srv/research/scratch}
mkdir -p "$SCRATCH"
WT=$(mktemp -d "$SCRATCH/prelaunch-XXXXXX")
cleanup() { git -C "$ROOT" worktree remove --force "$WT/tree" >/dev/null 2>&1; rm -rf "$WT"; git -C "$ROOT" worktree prune; }
trap cleanup EXIT
if ! GIT_LFS_SKIP_SMUDGE=1 git -C "$ROOT" worktree add --detach -q "$WT/tree" HEAD; then
  echo "[prelaunch] REFUSED: no clean worktree of HEAD could be made under $SCRATCH" >&2
  exit 2
fi
SUITE_ROOT="$WT/tree" OMP_NUM_THREADS=1 "$PY" "$(dirname "$0")/suite.py" check
rc=$?
[ $rc = 0 ] && echo "[prelaunch] ledger complete at $(git -C "$ROOT" rev-parse --short HEAD) (a clean worktree): launch allowed" \
  || echo "[prelaunch] REFUSED: the ledger is not complete at HEAD; play the files above first" >&2
exit $rc
