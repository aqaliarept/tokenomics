#!/bin/bash
# launch_ps4.sh — bash launch_ps4.sh (FOREGROUND only, DIAGNOSTICS 66; one ccx33, guard 27 fixed here): add-gate-v4 task 8.2
# (EXP-0188), the pre-screen of `ws_heavy`, both splits and sizes (D12, ruling 16) (notes/8.2.md, frozen; its sha256
# checked below). The
# tree pinned at HEAD with every LFS object this machine holds; a guard deletes the server by ID at GUARD vCPU-h; the
# watchdog pulls the run directory into $TARGET (outside git) and deletes the server on job.exit; the launch's own 60 s
# check (alive_check.sh) exits 4 when either died. Every play records.
set -eu
ROOT=/srv/research/tokenomics
TYPE=ccx33   # notes/8.2.md: the size, the stop in ps4_job.sh and the guard are a ccx33's; no other type
GUARD=27     # 1.5 x the allowance 18 (8.2: D12's 15, raised by the superviser under ruling 36); lowered to 1.5 x the run's own estimate by lower_stop.sh; never read from the environment
PREREG_SHA=bc1a60a14e5e31ffad6711ef7058c25d465c8778ea4c9110a5c39bd47a27c8cd
echo "$PREREG_SHA  $ROOT/openspec/changes/add-gate-v4/notes/8.2.md" | sha256sum -c --quiet || { echo "notes/8.2.md is not the frozen pre-registration"; exit 9; }
bash $ROOT/scripts/suite/prelaunch.sh
TARGET=/srv/research/event-data/EXP-0188-gate-v4-prescreen/run; mkdir -p "$TARGET"
bash $ROOT/scripts/suite/worker/check_target.sh "$TARGET"
C=$(git -C $ROOT rev-parse HEAD)
export SP=/srv/research/scratch/ps4-${C:0:8}
NAME=worker-ps4-${C:0:8}-$(date +%s)
rm -rf "$SP" && mkdir -p "$SP/pin" "$SP/scripts" "$SP/out"
cd $ROOT && git -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false archive "$C" | tar -x -C "$SP/pin"
git lfs ls-files -n "$C" > "$SP/lfs_files"; miss=0
while read -r f; do oid=$(git show "$C:$f" | awk '/^oid sha256:/ {sub("sha256:","",$2); print $2}'); o=$(git rev-parse --git-common-dir)/lfs/objects/${oid:0:2}/${oid:2:2}/$oid
  if [ -n "$oid" ] && [ -f "$o" ]; then cp "$o" "$SP/pin/$f"; else miss=$((miss+1)); fi; done < "$SP/lfs_files"
echo "LFS objects not on this machine (left as pointers): $miss"
for f in experiments/EXP-0180-gate-v4-rejudge/artifacts/worlds_v4_draft.json experiments/EXP-0181-gate-v4-preview/artifacts/rep12/episodes.csv experiments/EXP-0181-gate-v4-preview/artifacts/rep42/episodes.csv experiments/EXP-0182-gate-v4-labeller/artifacts/rows.jsonl experiments/EXP-0179-rb-dagger42d/artifacts/run/read/models/s6.pt experiments/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt; do
  head -c 40 "$SP/pin/$f" | grep -q "git-lfs" && { echo "REFUSED: $f is a pointer"; rm -rf "$SP"; exit 3; }; done
(cd "$SP/pin" && find . -type f -not -path './tokenomics/tokenomics.egg-info/*' | LC_ALL=C sort | xargs -d '\n' sha256sum) > "$SP/manifest"
D=$ROOT/openspec/changes/rebuild-learned-stack/notes/2.2-scripts
for f in $D/guard.sh $D/mk_ci.sh $D/setup_worker.sh $D/watchdog.sh $ROOT/openspec/changes/add-gate-v4/notes/ps4-scripts/ps4_job.sh $ROOT/openspec/changes/add-gate-v4/notes/heavy-scripts/lower_stop.sh; do
  sed -e "s/__RUN_COMMIT8__/${C:0:8}/g; s/__RUN_COMMIT__/$C/g" "$f" > "$SP/scripts/$(basename "$f")"; done; chmod 775 $SP/scripts/*.sh
cd $SP; bash scripts/mk_ci.sh $SP/ci.yaml $NAME
export HCLOUD_TOKEN="$(cat ~/hcloud.env)"
date +%s > created
hcloud server create --name $NAME --type $TYPE --image ubuntu-24.04 --location hel1 --firewall worker-no-public --ssh-key research-worker --user-data-from-file ci.yaml > create.log 2>&1 || { rm -f ci.yaml; echo "no $TYPE created (create.log)"; exit 9; }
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
ssh -n $SSHO root@$IP "mkdir -p /root/ps4 /srv/research/tokenomics/runs/ps4" && scp -q $SSHO scripts/ps4_job.sh root@$IP:/root/ps4/
ssh -n $SSHO root@$IP "setsid -f bash /root/ps4/ps4_job.sh $TYPE $(cat created) > /var/log/job.log 2>&1 < /dev/null"
setsid -f bash scripts/watchdog.sh "$ID" "$IP" /srv/research/tokenomics/runs/ps4 "$TARGET" job.exit "$(cat created)" $V $(echo "$GUARD - 0.2" | bc) "$SP/watchdog.log" > /dev/null 2>&1 < /dev/null
# the 7.1 review: once the run's sizes.json is pulled, the guard, the sweep's state file and the watchdog follow its stop
setsid -f bash scripts/lower_stop.sh "$ID" "$IP" "$(cat created)" $V $GUARD "$SP" /srv/research/tokenomics/runs/ps4 "$TARGET" pre > /dev/null 2>&1 < /dev/null
trap - EXIT
echo "launched $NAME server $ID $TYPE $IP created $(date -u -d @$(cat created) +%T)"
bash $ROOT/scripts/suite/worker/alive_check.sh "$ID" 60
