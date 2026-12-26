#!/bin/bash
# launch_signal.sh — bash launch_signal.sh (FOREGROUND only, DIAGNOSTICS 66; a ccx33 only, the line is on it; guard
# 37.5 fixed here): add-champion-iteration-2 task 2.2 (EXP-0199), stage 0, the signal check (notes/2.2.md, frozen; its
# sha256 checked below). The tree pinned at HEAD with every LFS object this machine holds; a guard deletes the server
# by ID at GUARD vCPU-h; the watchdog (this run's own copy: the intermediates never pulled) pulls the run directory into
# $TARGET (outside git) and deletes the server on job.exit; lower_stop.sh lowers the guard to the run's own stop
# (1.5 x the timing estimate) once sizes.json is pulled; the launch's own 60 s check (alive_check.sh) exits 4 when the
# guard or the watchdog died. EXP-0194's record files (outside git) are copied to the worker for the step calibration;
# a seeded tenth of the perturbed plays and every step play record.
set -eu
ROOT=/srv/research/tokenomics
TYPES="ccx33"   # D3: stage 0 is priced on a ccx33 (line 25)
GUARD=37.5   # 1.5 x the line 25 (D3); lowered to 1.5 x the run's own estimate by lower_stop.sh
PREREG_SHA=3715d92d82e6ba163accdd035d52d303628db20109d8ce811bfa35517203b0f4
echo "$PREREG_SHA  $ROOT/openspec/changes/add-champion-iteration-2/notes/2.2.md" | sha256sum -c --quiet || { echo "notes/2.2.md is not the frozen pre-registration"; exit 9; }
bash $ROOT/scripts/suite/prelaunch.sh
# the disk: the dataset (about 250 recorded plays, about 0.4 GB) and the pull need 4 GB free on /srv/research
FREE=$(df --output=avail -B1G /srv/research | tail -1 | tr -d ' ')
[ "$FREE" -ge 4 ] || { echo "REFUSED: $FREE GB free on /srv/research, 4 needed"; exit 3; }
cd $ROOT
TARGET=/srv/research/event-data/EXP-0199-champion2-signal/run; mkdir -p "$TARGET"
bash $ROOT/scripts/suite/worker/check_target.sh "$TARGET"
C=$(git -C $ROOT rev-parse HEAD)
export SP=/srv/research/scratch/signal-${C:0:8}
NAME=worker-signal-${C:0:8}-$(date +%s)
rm -rf "$SP" && mkdir -p "$SP/pin" "$SP/scripts" "$SP/out"
cd $ROOT && git -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false archive "$C" | tar -x -C "$SP/pin"
git lfs ls-files -n "$C" > "$SP/lfs_files"; miss=0
while read -r f; do oid=$(git show "$C:$f" | awk '/^oid sha256:/ {sub("sha256:","",$2); print $2}'); o=$(git rev-parse --git-common-dir)/lfs/objects/${oid:0:2}/${oid:2:2}/$oid
  if [ -n "$oid" ] && [ -f "$o" ]; then cp "$o" "$SP/pin/$f"; else miss=$((miss+1)); fi; done < "$SP/lfs_files"
echo "LFS objects not on this machine (left as pointers): $miss"
for f in experiments/EXP-0194-rb-s7-round/artifacts/fit/s7.pt experiments/EXP-0179-rb-dagger42d/artifacts/run/read/models/s6.pt experiments/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt experiments/EXP-0194-rb-s7-round/artifacts/rows.jsonl; do
  head -c 40 "$SP/pin/$f" | grep -q "git-lfs" && { echo "REFUSED: $f is a pointer"; rm -rf "$SP"; exit 3; }; done
(cd "$SP/pin" && find . -type f -not -path './tokenomics/tokenomics.egg-info/*' | LC_ALL=C sort | xargs -d '\n' sha256sum) > "$SP/manifest"
D=$ROOT/openspec/changes/archive/2026-12-26-rebuild-learned-stack/notes/2.2-scripts
# this run's own watchdog copy (pulls without the dataset's intermediates), same name, so
# lower_stop.sh restarts it
for f in $D/guard.sh $D/mk_ci.sh $D/setup_worker.sh $ROOT/openspec/changes/archive/2026-12-26-rebuild-learned-stack/notes/buf-scripts/watchdog.sh $ROOT/openspec/changes/add-champion-iteration-2/notes/signal-scripts/signal_job.sh $ROOT/openspec/changes/archive/2026-12-20-add-gate-v4/notes/heavy-scripts/lower_stop.sh; do
  sed -e "s/__RUN_COMMIT8__/${C:0:8}/g; s/__RUN_COMMIT__/$C/g" "$f" > "$SP/scripts/$(basename "$f")"; done; chmod 775 $SP/scripts/*.sh
cd $SP; bash scripts/mk_ci.sh $SP/ci.yaml $NAME
export HCLOUD_TOKEN="$(cat ~/hcloud.env)"
date +%s > created
TYPE=""; for t in $TYPES; do if hcloud server create --name $NAME --type $t --image ubuntu-24.04 --location hel1 --firewall worker-no-public --ssh-key research-worker --user-data-from-file ci.yaml > create.$t.log 2>&1; then TYPE=$t; break; fi; date +%s > created; done
[ -n "$TYPE" ] || { rm -f ci.yaml; echo "no ccx33 created (create.*.log)"; exit 9; }
echo "created a $TYPE"
rm -f ci.yaml
ID=$(hcloud server describe "$NAME" -o format='{{.ID}}'); V=$(case $TYPE in ccx23) echo 4;; ccx33) echo 8;; ccx43) echo 16;; ccx53) echo 32;; esac)
bash $ROOT/scripts/suite/worker/guard_state.sh "$ID" "$(cat created)" $V $GUARD
echo "$ID $TYPE $V $NAME" > server
trap 'hcloud server delete "$ID" >/dev/null 2>&1; echo "server $ID deleted on early exit"' EXIT
setsid nohup bash scripts/guard.sh "$ID" "$(cat created)" $V $GUARD "$SP/guard.log" > /dev/null 2>&1 < /dev/null &
SSHO="-i $HOME/.ssh/hcloud_worker_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10"; IP=""
for i in $(seq 1 60); do IP=$(tailscale status | awk -v n=$NAME '$2==n && $0 !~ /offline/ {print $1}' | tail -1); if [ -n "$IP" ] && ssh -n $SSHO root@$IP 'test -f /var/lib/cloud/instance/env-ready' 2>/dev/null; then break; fi; IP=""; sleep 10; done
[ -n "$IP" ] || { echo "never ready"; exit 9; }; echo $IP > ip
bash scripts/setup_worker.sh $IP > setup.log 2>&1 || { echo "setup failed ($SP/setup.log)"; exit 9; }
rm -rf "$SP/pin"
ssh -n $SSHO root@$IP "mkdir -p /root/signal /srv/research/tokenomics/runs/signal /srv/research/event-data/EXP-0194-rb-s7-round/run/bf/records" && scp -q $SSHO scripts/signal_job.sh root@$IP:/root/signal/
# the step calibration reads EXP-0194's record files (outside git): copied to the same path on the worker
rsync -a -e "ssh $SSHO" /srv/research/event-data/EXP-0194-rb-s7-round/run/bf/records/ root@$IP:/srv/research/event-data/EXP-0194-rb-s7-round/run/bf/records/
ssh -n $SSHO root@$IP "setsid -f bash /root/signal/signal_job.sh $TYPE $(cat created) > /var/log/job.log 2>&1 < /dev/null"
setsid -f bash scripts/watchdog.sh "$ID" "$IP" /srv/research/tokenomics/runs/signal "$TARGET" job.exit "$(cat created)" $V $(echo "$GUARD - 0.2" | bc) "$SP/watchdog.log" > /dev/null 2>&1 < /dev/null
# the 7.1 review: once the run's sizes.json is pulled, the guard, the sweep's state file and the watchdog follow its stop
setsid -f bash scripts/lower_stop.sh "$ID" "$IP" "$(cat created)" $V $GUARD "$SP" /srv/research/tokenomics/runs/signal "$TARGET" bf > /dev/null 2>&1 < /dev/null
trap - EXIT
echo "launched $NAME server $ID $TYPE $IP created $(date -u -d @$(cat created) +%T)"
bash $ROOT/scripts/suite/worker/alive_check.sh "$ID" 60
