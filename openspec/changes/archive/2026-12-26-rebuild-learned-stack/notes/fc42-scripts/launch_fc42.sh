#!/bin/bash
# launch_fc42.sh — RUN_TYPE=ccx13 STAGE_BASE=<stage-3 billed base> GUARD=<backstop> bash launch_fc42.sh (FOREGROUND only,
# DIAGNOSTICS 66): the offline check (a) of round B's fit (rebuild ruling 76; train/rb_fit_check42.py): s4 at its played
# epoch on the kept 42-producer records (rounds A and B, outside git, copied in); no play; a guard deletes the server by
# ID at GUARD vCPU-h, the watchdog pulls into $TARGET and deletes it on job.exit; the 60 s alive check exits 4 when either
# died.
set -eu
ROOT=/srv/research/tokenomics
TYPE=${RUN_TYPE:?}
case $TYPE in ccx13|ccx23|ccx33|ccx43|ccx53|ccx63) ;; *) echo "unknown type $TYPE: no guard vCPU"; exit 9;; esac
bash $ROOT/scripts/suite/prelaunch.sh
TARGET=/srv/research/event-data/EXP-0173-rb-dagger42b/fitcheck; mkdir -p "$TARGET"
bash $ROOT/scripts/suite/worker/check_target.sh "$TARGET"  # no git-tracked file in the watchdog target (exit 3)
C=$(git -C $ROOT rev-parse HEAD)
export SP=/srv/research/scratch/rbfc42-${C:0:8}  # the large disk, never the root disk's /var/tmp
# lowercase name: Tailscale lowercases hostnames and the readiness match is exact
NAME=worker-rbfc42-${C:0:8}-$(date +%s)
rm -rf "$SP" && mkdir -p "$SP/pin" "$SP/scripts" "$SP/out"
cd $ROOT && git -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false archive "$C" | tar -x -C "$SP/pin"
git lfs ls-files -n "$C" > "$SP/lfs_files"; miss=0
while read -r f; do oid=$(git show "$C:$f" | awk '/^oid sha256:/ {sub("sha256:","",$2); print $2}'); o=$(git rev-parse --git-common-dir)/lfs/objects/${oid:0:2}/${oid:2:2}/$oid
  if [ -n "$oid" ] && [ -f "$o" ]; then cp "$o" "$SP/pin/$f"; else miss=$((miss+1)); fi; done < "$SP/lfs_files"
echo "LFS objects not on this machine (left as pointers): $miss"
for f in experiments/EXP-0173-rb-dagger42b/artifacts/run/read/models/s4.pt experiments/EXP-0173-rb-dagger42b/artifacts/run/read/fits/s4.json experiments/EXP-0172-rb-dagger42/artifacts/resume/events/manifest.json experiments/EXP-0173-rb-dagger42b/artifacts/run/events/manifest.json; do
  head -c 40 "$SP/pin/$f" | grep -q "git-lfs" && { echo "REFUSED: $f is a pointer"; rm -rf "$SP"; exit 3; }; done
(cd "$SP/pin" && find . -type f -not -path './tokenomics/tokenomics.egg-info/*' | LC_ALL=C sort | xargs -d '\n' sha256sum) > "$SP/manifest"
D=$ROOT/openspec/changes/rebuild-learned-stack/notes/2.2-scripts
for f in $D/*.sh $D/../fc42-scripts/*.sh; do sed -e "s/__RUN_COMMIT8__/${C:0:8}/g; s/__RUN_COMMIT__/$C/g" "$f" > "$SP/scripts/$(basename "$f")"; done; chmod 775 $SP/scripts/*.sh
cd $SP; bash scripts/mk_ci.sh $SP/ci.yaml $NAME
export HCLOUD_TOKEN="$(cat ~/hcloud.env)"
date +%s > created
hcloud server create --name $NAME --type $TYPE --image ubuntu-24.04 --location hel1 --firewall worker-no-public --ssh-key research-worker --user-data-from-file ci.yaml > create.log 2>&1 || { rm -f ci.yaml; echo "no $TYPE created (create.log)"; exit 9; }
rm -f ci.yaml
ID=$(hcloud server describe "$NAME" -o format='{{.ID}}'); V=$(case $TYPE in ccx13) echo 2;; ccx23) echo 4;; ccx33) echo 8;; ccx43) echo 16;; ccx53) echo 32;; ccx63) echo 48;; *) echo 0;; esac)
bash $ROOT/scripts/suite/worker/guard_state.sh "$ID" "$(cat created)" $V ${GUARD:?}  # the sweep's state file (sweep.py)
echo "$ID $TYPE $V $NAME" > server
trap 'hcloud server delete "$ID" >/dev/null 2>&1; echo "server $ID deleted on early exit"' EXIT
setsid nohup bash scripts/guard.sh "$ID" "$(cat created)" $V ${GUARD:?} "$SP/guard.log" > /dev/null 2>&1 < /dev/null &
SSHO="-i $HOME/.ssh/hcloud_worker_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10"; IP=""
for i in $(seq 1 60); do IP=$(tailscale status | awk -v n=$NAME '$2==n && $0 !~ /offline/ {print $1}' | tail -1); if [ -n "$IP" ] && ssh -n $SSHO root@$IP 'test -f /var/lib/cloud/instance/env-ready' 2>/dev/null; then break; fi; IP=""; sleep 10; done
[ -n "$IP" ] || { echo "never ready"; exit 9; }; echo $IP > ip
bash scripts/setup_worker.sh $IP > setup.log 2>&1 || { echo "setup failed ($SP/setup.log)"; exit 9; }
rm -rf "$SP/pin"
ssh -n $SSHO root@$IP "mkdir -p /root/rbfc42 /srv/research/tokenomics/runs/rbfc42" && scp -q $SSHO scripts/fc42_job.sh root@$IP:/root/rbfc42/
ssh -n $SSHO root@$IP "mkdir -p /root/rbfc42/inputs" && rsync -a -e "ssh $SSHO" /srv/research/event-data/EXP-0172-rb-dagger42/resume/read/records/rA/ root@$IP:/root/rbfc42/inputs/rA/
rsync -a -e "ssh $SSHO" /srv/research/event-data/EXP-0173-rb-dagger42b/run/read/records/rB/ root@$IP:/root/rbfc42/inputs/rB/
rsync -a -e "ssh $SSHO" /srv/research/event-data/EXP-0172-rb-dagger42/resume/read/events/dataset/ root@$IP:/root/rbfc42/inputs/dsA/
rsync -a -e "ssh $SSHO" /srv/research/event-data/EXP-0173-rb-dagger42b/run/read/events/dataset/ root@$IP:/root/rbfc42/inputs/dsB/
ssh -n $SSHO root@$IP "setsid -f bash /root/rbfc42/fc42_job.sh $TYPE $(cat created) ${STAGE_BASE:?} > /var/log/job.log 2>&1 < /dev/null"
setsid -f bash scripts/watchdog.sh "$ID" "$IP" /srv/research/tokenomics/runs/rbfc42 "$TARGET" job.exit "$(cat created)" $V $(echo "${GUARD:?} - 0.2" | bc) "$SP/watchdog.log" > /dev/null 2>&1 < /dev/null
trap - EXIT
echo "launched $NAME server $ID $TYPE $IP created $(date -u -d @$(cat created) +%T)"
bash $ROOT/scripts/suite/worker/alive_check.sh "$ID" 60  # exit 4 when the guard or watchdog died (DIAGNOSTICS 66)
