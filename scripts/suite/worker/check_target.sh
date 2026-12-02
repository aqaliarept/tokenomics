#!/bin/bash
# check_target.sh DIR — the director (2026-12-02): a watchdog target directory must hold no git-tracked file, or the
# pulls overwrite a committed record and dirty the tree. Exit 3 (refused) when `git ls-files DIR` is non-empty; a
# directory outside the repository passes.
ROOT=${CHECK_ROOT:-/srv/research/tokenomics}
case "$1" in "$ROOT"/*) ;; *) exit 0;; esac
if [ -n "$(git -C "$ROOT" ls-files -- "$1" 2>/dev/null | head -1)" ]; then
  echo "REFUSED: the watchdog target $1 holds git-tracked files" >&2; exit 3
fi
exit 0
