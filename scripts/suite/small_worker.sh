#!/bin/bash
# small_worker.sh [run|full] — play the suite's affected set (or the unconditional full) on a small x86 worker
# (add-affected-test-selection design.md D5): the tree pinned at HEAD with LFS content, the venv from the shared lock,
# git-lfs, `suite.py MODE` then `check`; a detached watchdog pulls RDIR into /var/tmp/sw-<commit8>/out and deletes the
# worker; a guard deletes it at 3 vCPU-h. Then copy out/suite_ledger.json to tokenomics/tests/ and commit it.
# The token is read inside the scripts and never printed; tailnet only.
set -eu
MODE=${1:-run}
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
C=$(git -C "$ROOT" rev-parse HEAD)
export SP=/var/tmp/sw-${C:0:8}
NAME=worker-sw-${C:0:8}
rm -rf "$SP" && mkdir -p "$SP/pin" "$SP/scripts" "$SP/out"
cd "$ROOT" && git archive "$C" | tar -x -C "$SP/pin" && git lfs ls-files -n "$C" > "$SP/lfs_files"
while read -r f; do git show "$C:$f" | git lfs smudge "$f" > "$SP/pin/$f"; done < "$SP/lfs_files"
(cd "$SP/pin" && find . -type f -not -path './tokenomics/tokenomics.egg-info/*' | LC_ALL=C sort | xargs -d '\n' sha256sum) > "$SP/manifest"
for f in "$ROOT"/scripts/suite/worker/*; do sed -e "s/__RUN_COMMIT8__/${C:0:8}/g; s/__RUN_COMMIT__/$C/g" "$f" > "$SP/scripts/$(basename "$f")"; done
chmod 775 "$SP"/scripts/*.sh
cd "$SP"
bash scripts/mk_ci.sh "$SP/ci.yaml" "$NAME"
export HCLOUD_TOKEN="$(cat ~/hcloud.env)"
T=""; for t in ccx23 cpx32 cx33; do date +%s > created; if hcloud server create --name "$NAME" --type $t --image ubuntu-24.04 --location hel1 --firewall worker-no-public --ssh-key research-worker --user-data-from-file ci.yaml > create.$t.log 2>&1; then T=$t; break; fi; done
rm -f ci.yaml
[ -n "$T" ] || { echo "no small type created"; exit 9; }
setsid nohup bash scripts/guard.sh "$NAME" "$(cat created)" 4 3 "$SP/guard.log" > /dev/null 2>&1 < /dev/null &
SSHO="-i $HOME/.ssh/hcloud_worker_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10"
for i in $(seq 1 60); do IP=$(tailscale status | awk -v n="$NAME" '$2==n || $2 ~ "^"n"-[0-9]+$" {print $1}' | tail -1)
  if [ -n "$IP" ] && ssh -n $SSHO root@$IP 'test -f /var/lib/cloud/instance/env-ready' 2>/dev/null; then break; fi; IP=""; sleep 10; done
[ -n "$IP" ] || { echo "worker never ready"; exit 9; }
bash scripts/setup_worker.sh "$IP" > setup.log 2>&1 || { echo "setup failed (setup.log)"; exit 9; }
ssh -n $SSHO root@$IP "mkdir -p /root/suite" && scp -q $SSHO scripts/job.sh root@$IP:/root/suite/
ssh -n $SSHO root@$IP "setsid -f bash /root/suite/job.sh $MODE > /var/log/job.log 2>&1 < /dev/null"
setsid -f bash scripts/watchdog.sh "$NAME" "$IP" /srv/research/tokenomics/runs/suite "$SP/out" job.exit "$(cat created)" 4 2.9 "$SP/watchdog.log" > /dev/null 2>&1 < /dev/null
echo "[small_worker] $NAME ($T, $IP) playing '$MODE' at ${C:0:8}; watchdog log $SP/watchdog.log, results $SP/out"
