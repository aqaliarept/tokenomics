#!/bin/bash
# launch_qc.sh — RUN_TYPE=ccx23 STAGE3_BASE=<stage-3 billed base> GUARD=<backstop> bash launch_qc.sh: ruling 64's play-only checks (EXP-0168; checks 1 and 2, events recorded); the run directory pulled outside git to /srv/research/event-data/EXP-0168-rb-quantity-checks/run, the small files copied into the EXP directory after.
# every LFS object this machine holds, the venv from the shared lock, job.sh detached; a guard deletes the server by ID
# at GUARD vCPU-h, the watchdog pulls into $TARGET (refused when it holds tracked files) and deletes it on job.exit.
# scripts/suite/prelaunch.sh must pass first (a clean tree, the ledger complete at HEAD). The token is read inside.
set -eu
ROOT=/srv/research/tokenomics
TYPE=${RUN_TYPE:?}
case $TYPE in ccx13|ccx23|ccx33|ccx43|ccx53|ccx63) ;; *) echo "unknown type $TYPE: no guard vCPU"; exit 9;; esac
bash $ROOT/scripts/suite/prelaunch.sh
TARGET=/srv/research/event-data/EXP-0168-rb-quantity-checks/run; mkdir -p "$TARGET"
bash $ROOT/scripts/suite/worker/check_target.sh "$TARGET"  # no git-tracked file in the watchdog target (exit 3)
C=$(git -C $ROOT rev-parse HEAD)
export SP=/srv/research/scratch/rbqc-${C:0:8}  # the large disk, never the root disk's /var/tmp
# lowercase name: Tailscale lowercases hostnames and the readiness match is exact
NAME=worker-rbqc-${C:0:8}-$(date +%s)
rm -rf "$SP" && mkdir -p "$SP/pin" "$SP/scripts" "$SP/out"
cd $ROOT && git -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false archive "$C" | tar -x -C "$SP/pin"
git lfs ls-files -n "$C" > "$SP/lfs_files"; miss=0
while read -r f; do oid=$(git show "$C:$f" | awk '/^oid sha256:/ {sub("sha256:","",$2); print $2}'); o=$(git rev-parse --git-common-dir)/lfs/objects/${oid:0:2}/${oid:2:2}/$oid
  if [ -n "$oid" ] && [ -f "$o" ]; then cp "$o" "$SP/pin/$f"; else miss=$((miss+1)); fi; done < "$SP/lfs_files"
echo "LFS objects not on this machine (left as pointers): $miss"
for f in experiments/EXP-0164-rb-dagger/artifacts/offline2/models/e.pt experiments/EXP-0164-rb-dagger/artifacts/run/rollout_rows.jsonl experiments/EXP-0167-rb-used-signal/artifacts/read/rows.jsonl experiments/EXP-0159-rb-teacher-grid/artifacts/attempt-4/teacher/grid/choice.json experiments/EXP-0156-rb-v-ceiling/artifacts/v_select/valid_worlds.json experiments/EXP-0159-rb-teacher-grid/artifacts/attempt-4/teacher/grid/choice.json experiments/EXP-0154-gate-v3-screen/artifacts/screen/episodes.csv experiments/EXP-0160-rb-teacher-read/artifacts/read/rows.jsonl experiments/EXP-0162-rb-teacher-invest/artifacts/attempt-2/teacher/invest2/invest2.json; do
  head -c 40 "$SP/pin/$f" | grep -q "git-lfs" && { echo "REFUSED: $f is a pointer"; rm -rf "$SP"; exit 3; }; done
(cd "$SP/pin" && find . -type f -not -path './tokenomics/tokenomics.egg-info/*' | LC_ALL=C sort | xargs -d '\n' sha256sum) > "$SP/manifest"
D=$ROOT/openspec/changes/rebuild-learned-stack/notes/2.2-scripts
for f in $D/*.sh $D/../qc-scripts/*.sh; do sed -e "s/__RUN_COMMIT8__/${C:0:8}/g; s/__RUN_COMMIT__/$C/g" "$f" > "$SP/scripts/$(basename "$f")"; done; chmod 775 $SP/scripts/*.sh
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
ssh -n $SSHO root@$IP "mkdir -p /root/rbqc /srv/research/tokenomics/runs/rbqc" && scp -q $SSHO scripts/qc_job.sh root@$IP:/root/rbqc/
ssh -n $SSHO root@$IP "setsid -f bash /root/rbqc/qc_job.sh $TYPE $(cat created) ${STAGE3_BASE:?} > /var/log/job.log 2>&1 < /dev/null"
setsid -f bash scripts/watchdog.sh "$ID" "$IP" /srv/research/tokenomics/runs/rbqc "$TARGET" job.exit "$(cat created)" $V $(echo "${GUARD:?} - 0.2" | bc) "$SP/watchdog.log" > /dev/null 2>&1 < /dev/null
trap - EXIT
sleep 3; echo "launched $NAME server $ID $TYPE $IP created $(date -u -d @$(cat created) +%T)"
ps -eo pid,args | awk -v id=$ID '$3 ~ /(guard|watchdog).sh$/ && $4==id {print $3, "pid", $1}'
