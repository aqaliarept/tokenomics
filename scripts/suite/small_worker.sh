#!/bin/bash
# small_worker.sh run|full [--dry-names] — play the suite's affected set (`run`) or every test file (`full`, the
# unconditional checkpoint) on a small x86 worker (add-affected-test-selection design.md D5; 1.3 review):
# - a name and a scratch dir unique per call (commit8, mode, epoch), so no guard, watchdog or `rm -rf` of one call can
#   touch another's server or files;
# - the tree pinned at HEAD with LFS content only for the LFS inputs of the files to play (`suite.py lfs-inputs`), taken
#   from this machine's LFS store; an input whose object is not here refuses the call (no automatic LFS pull on the VM);
#   the rest stay pointers (they hash the same); the pin is deleted once setup has proven the worker's tree;
# - ccx23, else cpx32 (never anything else); a trap deletes the server (by ID) on any exit before the watchdog starts;
#   a guard deletes it by ID at 3 vCPU-h and exits once it is gone;
# - the worker: the venv from the shared lock, git-lfs's clean filter, `suite.py MODE` then `check`; the watchdog pulls
#   into $SP/out and deletes the server; then `suite.py merge --ledger $SP/out/suite_ledger.json` and commit the ledger.
# --dry-names prints the name and scratch dir and exits (tests). The token is read inside, never printed; tailnet only.
set -eu
MODE=${1:-run}
[ "$MODE" = run ] || [ "$MODE" = full ] || { echo "mode is run or full" >&2; exit 2; }
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
C=$(git -C "$ROOT" rev-parse HEAD)
STAMP=$(date +%s%N | cut -c1-13)
NAME=worker-sw-${C:0:8}-$MODE-$STAMP
export SP=${SUITE_SCRATCH:-/srv/research/scratch}/sw-${C:0:8}-$MODE-$STAMP  # the large disk (/srv/research), never the root disk's /var/tmp
if [ "${2:-}" = --dry-names ]; then echo "$NAME $SP"; exit 0; fi
bash "$ROOT"/scripts/suite/worker/check_target.sh "$SP/out"  # the watchdog target (outside the repo: passes)
mkdir -p "$SP/pin" "$SP/scripts" "$SP/out"
cd "$ROOT"
OMP_NUM_THREADS=1 ./.venv/bin/python scripts/suite/suite.py lfs-inputs --of "$MODE" > "$SP/lfs_needed"
# LFS smudge off: git archive runs the smudge filter, which would write every LFS object this machine holds into the pin
# (5.6 GB of 23 GB before it was stopped, 2026-12-07); the pin holds pointers, the loop below copies only the inputs'.
git -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false archive "$C" | tar -x -C "$SP/pin"
missing=0
while read -r f; do
  [ -n "$f" ] || continue
  oid=$(git show "$C:$f" | awk '/^oid sha256:/ {sub("sha256:", "", $2); print $2}')
  obj=$(git rev-parse --git-common-dir)/lfs/objects/${oid:0:2}/${oid:2:2}/$oid
  if [ -z "$oid" ]; then continue  # committed as an ordinary file (not a pointer): git archive already holds its content
  elif [ -f "$obj" ]; then cp "$obj" "$SP/pin/$f"; else echo "$f" >> "$SP/lfs_missing"; missing=$((missing+1)); fi
done < "$SP/lfs_needed"
if [ $missing -gt 0 ]; then
  echo "[small_worker] REFUSED: $missing LFS input(s) have no object on this machine (no automatic pull):" >&2
  head -20 "$SP/lfs_missing" >&2; rm -rf "$SP"; exit 3
fi
(cd "$SP/pin" && find . -type f -not -path './tokenomics/tokenomics.egg-info/*' | LC_ALL=C sort | xargs -d '\n' sha256sum) > "$SP/manifest"
for f in "$ROOT"/scripts/suite/worker/*; do [ -f "$f" ] || continue; sed -e "s/__RUN_COMMIT8__/${C:0:8}/g; s/__RUN_COMMIT__/$C/g" "$f" > "$SP/scripts/$(basename "$f")"; done
chmod 775 "$SP"/scripts/*.sh
cd "$SP"
bash scripts/mk_ci.sh "$SP/ci.yaml" "$NAME"
export HCLOUD_TOKEN="$(cat ~/hcloud.env)"
T=""; ID=""
for t in ccx23 cpx32; do
  date +%s > created
  if hcloud server create --name "$NAME" --type $t --image ubuntu-24.04 --location hel1 --firewall worker-no-public \
      --ssh-key research-worker --user-data-from-file ci.yaml > create.$t.log 2>&1; then T=$t; break; fi
done
rm -f ci.yaml
[ -n "$T" ] || { echo "[small_worker] no ccx23 / cpx32 created (create.*.log)" >&2; rm -rf "$SP/pin"; exit 9; }
ID=$(hcloud server describe "$NAME" -o format='{{.ID}}')
bash "$ROOT"/scripts/suite/worker/guard_state.sh "$ID" "$(cat created)" 4 3  # the sweep's state file (sweep.py)
trap 'hcloud server delete "$ID" > /dev/null 2>&1; echo "[small_worker] server $ID deleted on early exit" >&2' EXIT
setsid nohup bash scripts/guard.sh "$ID" "$(cat created)" 4 3 "$SP/guard.log" > /dev/null 2>&1 < /dev/null &
SSHO="-i $HOME/.ssh/hcloud_worker_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10"
IP=""
for i in $(seq 1 60); do
  IP=$(tailscale status | awk -v n="$NAME" '$2==n && $0 !~ /offline/ {print $1}' | tail -1)
  if [ -n "$IP" ] && ssh -n $SSHO root@$IP 'test -f /var/lib/cloud/instance/env-ready' 2>/dev/null; then break; fi
  IP=""; sleep 10
done
[ -n "$IP" ] || { echo "[small_worker] worker never ready" >&2; exit 9; }
bash scripts/setup_worker.sh "$IP" > setup.log 2>&1 || { echo "[small_worker] setup failed ($SP/setup.log)" >&2; exit 9; }
rm -rf "$SP/pin"
ssh -n $SSHO root@$IP "mkdir -p /root/suite" && scp -q $SSHO scripts/job.sh root@$IP:/root/suite/
ssh -n $SSHO root@$IP "setsid -f bash /root/suite/job.sh $MODE $T > /var/log/job.log 2>&1 < /dev/null"
setsid -f bash scripts/watchdog.sh "$ID" "$IP" /srv/research/tokenomics/runs/suite "$SP/out" job.exit "$(cat created)" 4 2.9 \
  "$SP/watchdog.log" > /dev/null 2>&1 < /dev/null
trap - EXIT
echo "[small_worker] $NAME (server $ID, $T, $IP) playing '$MODE' at ${C:0:8}; watchdog log $SP/watchdog.log; results $SP/out"
echo "[small_worker] after the pull: ./.venv/bin/python scripts/suite/suite.py merge --ledger $SP/out/suite_ledger.json; commit the ledger"
bash "$ROOT/scripts/suite/worker/alive_check.sh" "$ID" 60  # exit 4 when the guard or watchdog died (DIAGNOSTICS 66)
