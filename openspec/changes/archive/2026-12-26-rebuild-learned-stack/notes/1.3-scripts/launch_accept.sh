#!/bin/bash
# launch_accept.sh — RUN_TYPE=ccx23 STAGE1_BASE=<stage 1's billed> GUARD=<39.5 - STAGE1_BASE> bash launch_accept.sh (rebuild ruling 38): the accept-head check on one dedicated worker: the tree pinned at HEAD with every LFS object this machine
# holds (EXP-0156's traces and V's list among them), the venv from the shared lock, job.sh detached; a guard deletes the
# server by ID at GUARD vCPU-h, the watchdog pulls the run directory (not attempt 5's copy) into EXP-0158 artifacts/attempt-5-accept and deletes it on job.exit.
# scripts/suite/prelaunch.sh must pass first (a clean tree, the ledger complete at HEAD). The token is read inside.
set -eu
ROOT=/srv/research/tokenomics
TYPE=${RUN_TYPE:?}
bash $ROOT/scripts/suite/prelaunch.sh
TARGET=$ROOT/experiments/EXP-0158-rb-imitation/artifacts/attempt-5-accept
bash $ROOT/scripts/suite/worker/check_target.sh "$TARGET"  # no git-tracked file in the watchdog target (exit 3)
C=$(git -C $ROOT rev-parse HEAD)
export SP=/srv/research/scratch/rb13a-${C:0:8}  # the large disk, never the root disk's /var/tmp
NAME=worker-rb13a-${C:0:8}-$(date +%s)
rm -rf "$SP" && mkdir -p "$SP/pin" "$SP/scripts" "$SP/out"
cd $ROOT && git archive "$C" | tar -x -C "$SP/pin"
git lfs ls-files -n "$C" > "$SP/lfs_files"; miss=0
while read -r f; do oid=$(git show "$C:$f" | awk '/^oid sha256:/ {sub("sha256:","",$2); print $2}'); o=$(git rev-parse --git-common-dir)/lfs/objects/${oid:0:2}/${oid:2:2}/$oid
  if [ -n "$oid" ] && [ -f "$o" ]; then cp "$o" "$SP/pin/$f"; else miss=$((miss+1)); fi; done < "$SP/lfs_files"
echo "LFS objects not on this machine (left as pointers): $miss"
for f in experiments/EXP-0156-rb-v-ceiling/artifacts/v_select/valid_worlds.json tokenomics/tokenomics/eval/registry/worlds_v3.json; do
  head -c 40 "$SP/pin/$f" | grep -q "git-lfs" && { echo "REFUSED: $f is a pointer"; rm -rf "$SP"; exit 3; }; done
(cd "$SP/pin" && find . -type f -not -path './tokenomics/tokenomics.egg-info/*' | LC_ALL=C sort | xargs -d '\n' sha256sum) > "$SP/manifest"
D=$ROOT/openspec/changes/rebuild-learned-stack/notes/2.2-scripts
for f in $D/*.sh $D/../1.3-scripts/*.sh; do sed -e "s/__RUN_COMMIT8__/${C:0:8}/g; s/__RUN_COMMIT__/$C/g" "$f" > "$SP/scripts/$(basename "$f")"; done; chmod 775 $SP/scripts/*.sh
cd $SP; bash scripts/mk_ci.sh $SP/ci.yaml $NAME
export HCLOUD_TOKEN="$(cat ~/hcloud.env)"
date +%s > created
hcloud server create --name $NAME --type $TYPE --image ubuntu-24.04 --location hel1 --firewall worker-no-public --ssh-key research-worker --user-data-from-file ci.yaml > create.log 2>&1 || { rm -f ci.yaml; echo "no $TYPE created (create.log)"; exit 9; }
rm -f ci.yaml
ID=$(hcloud server describe "$NAME" -o format='{{.ID}}'); V=$(case $TYPE in ccx13) echo 2;; ccx23) echo 4;; ccx33) echo 8;; *) echo 0;; esac)
bash $ROOT/scripts/suite/worker/guard_state.sh "$ID" "$(cat created)" $V ${GUARD:?}  # the sweep's state file (sweep.py)
echo "$ID $TYPE $V $NAME" > server
trap 'hcloud server delete "$ID" >/dev/null 2>&1; echo "server $ID deleted on early exit"' EXIT
setsid nohup bash scripts/guard.sh "$ID" "$(cat created)" $V ${GUARD:?} "$SP/guard.log" > /dev/null 2>&1 < /dev/null &
SSHO="-i $HOME/.ssh/hcloud_worker_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10"; IP=""
for i in $(seq 1 60); do IP=$(tailscale status | awk -v n=$NAME '$2==n && $0 !~ /offline/ {print $1}' | tail -1); if [ -n "$IP" ] && ssh -n $SSHO root@$IP 'test -f /var/lib/cloud/instance/env-ready' 2>/dev/null; then break; fi; IP=""; sleep 10; done
[ -n "$IP" ] || { echo "never ready"; exit 9; }; echo $IP > ip
bash scripts/setup_worker.sh $IP > setup.log 2>&1 || { echo "setup failed ($SP/setup.log)"; exit 9; }
rm -rf "$SP/pin"
ssh -n $SSHO root@$IP "mkdir -p /root/rb13a /srv/research/tokenomics/runs/rb13a /srv/research/tokenomics/runs/rb13a_src" && rsync -a --exclude "*.tmp" -e "ssh $SSHO" $ROOT/experiments/EXP-0158-rb-imitation/artifacts/attempt-5/run/imit/ root@$IP:/srv/research/tokenomics/runs/rb13a_src/ && scp -q $SSHO scripts/accept_job.sh root@$IP:/root/rb13a/
ssh -n $SSHO root@$IP "setsid -f bash /root/rb13a/accept_job.sh $TYPE $(cat created) ${STAGE1_BASE:?} > /var/log/job.log 2>&1 < /dev/null"
setsid -f bash scripts/watchdog.sh "$ID" "$IP" /srv/research/tokenomics/runs/rb13a "$TARGET" job.exit "$(cat created)" $V $(echo "${GUARD:?} - 0.2" | bc) "$SP/watchdog.log" > /dev/null 2>&1 < /dev/null
trap - EXIT
sleep 3; echo "launched $NAME server $ID $TYPE $IP created $(date -u -d @$(cat created) +%T)"
ps -eo pid,args | awk -v id=$ID '$3 ~ /(guard|watchdog).sh$/ && $4==id {print $3, "pid", $1}'
