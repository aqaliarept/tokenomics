#!/bin/bash
# launch_fit.sh — bash launch_fit.sh (FOREGROUND only, DIAGNOSTICS 66; one ccx23, guard 4.23 fixed here): EXP-0185,
# the fit check (rebuild ruling 85; rb_prereg_fit_check_v1, checked by the driver): s6 on V at 12 and 42 with
# start:fit, fit:inputs, fit, msplit, mid:follow and two own replays, events recorded; EXP-0179's dataset
# (outside git, verified against its committed manifest by the run) copied to the worker; a guard deletes the server
# by ID at GUARD vCPU-h, the watchdog pulls into $TARGET and deletes it on job.exit; the launch's own 60 s check
# (alive_check.sh) exits 4 when either died.
set -eu
ROOT=/srv/research/tokenomics
TYPE=ccx23   # the size, PLAY_S in fit_job.sh and the guard are a ccx23's; no other type
GUARD=4.23   # stop <= 1.5 x estimate 2.823 (4.235) (the driver's --mode size); never read from the environment
bash $ROOT/scripts/suite/prelaunch.sh
TARGET=/srv/research/event-data/EXP-0185-rb-fit-check/run; mkdir -p "$TARGET"
bash $ROOT/scripts/suite/worker/check_target.sh "$TARGET"  # no git-tracked file in the watchdog target (exit 3)
C=$(git -C $ROOT rev-parse HEAD)
export SP=/srv/research/scratch/fit-${C:0:8}  # the large disk, never the root disk's /var/tmp
# lowercase name: Tailscale lowercases hostnames and the readiness match is exact
NAME=worker-fit-${C:0:8}-$(date +%s)
rm -rf "$SP" && mkdir -p "$SP/pin" "$SP/scripts" "$SP/out"
cd $ROOT && git -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false archive "$C" | tar -x -C "$SP/pin"
git lfs ls-files -n "$C" > "$SP/lfs_files"; miss=0
while read -r f; do oid=$(git show "$C:$f" | awk '/^oid sha256:/ {sub("sha256:","",$2); print $2}'); o=$(git rev-parse --git-common-dir)/lfs/objects/${oid:0:2}/${oid:2:2}/$oid
  if [ -n "$oid" ] && [ -f "$o" ]; then cp "$o" "$SP/pin/$f"; else miss=$((miss+1)); fi; done < "$SP/lfs_files"
echo "LFS objects not on this machine (left as pointers): $miss"
for f in experiments/EXP-0179-rb-dagger42d/artifacts/run/read/models/s6.pt experiments/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt experiments/EXP-0179-rb-dagger42d/artifacts/run/read/v12_rows.jsonl experiments/EXP-0179-rb-dagger42d/artifacts/run/read/v42_rows.jsonl experiments/EXP-0179-rb-dagger42d/artifacts/run/events/manifest.json experiments/EXP-0184-rb-start-check/artifacts/rows.jsonl experiments/EXP-0170-rb-transfer42/artifacts/run/read/rows.jsonl experiments/EXP-0169-rb-dagger-level/artifacts/amend2/read/plays/v12_s2.jsonl experiments/EXP-0169-rb-dagger-level/artifacts/amend2/events/manifest.json experiments/EXP-0166-rb-receipts-v-read/artifacts/run/read/rows.jsonl experiments/EXP-0166-rb-receipts-v-read/artifacts/run42/read/rows.jsonl experiments/EXP-0164-rb-dagger/artifacts/run/monitor/base.jsonl experiments/EXP-0156-rb-v-ceiling/artifacts/v_select/valid_worlds.json experiments/EXP-0159-rb-teacher-grid/artifacts/attempt-4/teacher/grid/choice.json experiments/EXP-0158-rb-imitation/artifacts/attempt-5/run/imit/models_rb_imit_split.pt; do
  head -c 40 "$SP/pin/$f" | grep -q "git-lfs" && { echo "REFUSED: $f is a pointer"; rm -rf "$SP"; exit 3; }; done
(cd "$SP/pin" && find . -type f -not -path './tokenomics/tokenomics.egg-info/*' | LC_ALL=C sort | xargs -d '\n' sha256sum) > "$SP/manifest"
D=$ROOT/openspec/changes/rebuild-learned-stack/notes/2.2-scripts
for f in $D/*.sh $D/../fit-scripts/*.sh; do sed -e "s/__RUN_COMMIT8__/${C:0:8}/g; s/__RUN_COMMIT__/$C/g" "$f" > "$SP/scripts/$(basename "$f")"; done; chmod 775 $SP/scripts/*.sh
cd $SP; bash scripts/mk_ci.sh $SP/ci.yaml $NAME
export HCLOUD_TOKEN="$(cat ~/hcloud.env)"
date +%s > created
hcloud server create --name $NAME --type $TYPE --image ubuntu-24.04 --location hel1 --firewall worker-no-public --ssh-key research-worker --user-data-from-file ci.yaml > create.log 2>&1 || { rm -f ci.yaml; echo "no $TYPE created (create.log)"; exit 9; }
rm -f ci.yaml
ID=$(hcloud server describe "$NAME" -o format='{{.ID}}'); V=$(case $TYPE in ccx13) echo 2;; ccx23) echo 4;; ccx33) echo 8;; ccx43) echo 16;; ccx53) echo 32;; ccx63) echo 48;; *) echo 0;; esac)
bash $ROOT/scripts/suite/worker/guard_state.sh "$ID" "$(cat created)" $V $GUARD  # the sweep's state file (sweep.py)
echo "$ID $TYPE $V $NAME" > server
trap 'hcloud server delete "$ID" >/dev/null 2>&1; echo "server $ID deleted on early exit"' EXIT
setsid nohup bash scripts/guard.sh "$ID" "$(cat created)" $V $GUARD "$SP/guard.log" > /dev/null 2>&1 < /dev/null &
SSHO="-i $HOME/.ssh/hcloud_worker_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10"; IP=""
for i in $(seq 1 60); do IP=$(tailscale status | awk -v n=$NAME '$2==n && $0 !~ /offline/ {print $1}' | tail -1); if [ -n "$IP" ] && ssh -n $SSHO root@$IP 'test -f /var/lib/cloud/instance/env-ready' 2>/dev/null; then break; fi; IP=""; sleep 10; done
[ -n "$IP" ] || { echo "never ready"; exit 9; }; echo $IP > ip
bash scripts/setup_worker.sh $IP > setup.log 2>&1 || { echo "setup failed ($SP/setup.log)"; exit 9; }
rm -rf "$SP/pin"
ssh -n $SSHO root@$IP "mkdir -p /root/fit /srv/research/tokenomics/runs/fit" && scp -q $SSHO scripts/fit_job.sh root@$IP:/root/fit/
d=EXP-0179-rb-dagger42d/run/read/events/dataset; ssh -n $SSHO root@$IP "mkdir -p /srv/research/event-data/$d" && rsync -a -e "ssh $SSHO" /srv/research/event-data/$d/ root@$IP:/srv/research/event-data/$d/
ssh -n $SSHO root@$IP "setsid -f bash /root/fit/fit_job.sh $TYPE $(cat created) > /var/log/job.log 2>&1 < /dev/null"
setsid -f bash scripts/watchdog.sh "$ID" "$IP" /srv/research/tokenomics/runs/fit "$TARGET" job.exit "$(cat created)" $V $(echo "$GUARD - 0.2" | bc) "$SP/watchdog.log" > /dev/null 2>&1 < /dev/null
trap - EXIT
echo "launched $NAME server $ID $TYPE $IP created $(date -u -d @$(cat created) +%T)"
bash $ROOT/scripts/suite/worker/alive_check.sh "$ID" 60  # exit 4 when the guard or watchdog died (DIAGNOSTICS 66)
