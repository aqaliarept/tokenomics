#!/bin/bash
# worker_check.sh [ROOT] — a run's worker, before the run (design.md D5): instead of the full suite, the ledger must be
# complete at the worker's HEAD for its tree (proven byte-equal to the pinned commit by the setup). git-lfs's clean
# filter must be configured in any scope, so LFS files hash to their committed pointer blobs. Exit 0 = run; else 2.
set -u
ROOT=${1:-${SUITE_ROOT:-/srv/research/tokenomics}}
git -C "$ROOT" config --get filter.lfs.clean > /dev/null || { echo "[worker_check] git-lfs clean filter missing" >&2; exit 2; }
PY=${SUITE_PYTHON:-$ROOT/.venv/bin/python}
SUITE_ROOT="$ROOT" OMP_NUM_THREADS=1 "$PY" "$(dirname "$0")/suite.py" check
