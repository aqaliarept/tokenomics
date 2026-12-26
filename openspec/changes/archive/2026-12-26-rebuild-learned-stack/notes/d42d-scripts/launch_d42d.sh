#!/bin/bash
# launch_d42d.sh — RUN_TYPE=ccx23 STEP_BASE=<RB-2 step billed base> GUARD=<backstop> bash launch_d42d.sh (FOREGROUND
# only, DIAGNOSTICS 66): EXP-0179, the final tier taught from follow:1's rule (rebuild ruling 81; rb_prereg_dagger_42d_v1):
# size, the rule at 12, the relabelled fit, the gate and the V reads on one dedicated worker; the tree
# pinned at HEAD with every LFS object this machine holds; EXP-0169's kept records, EXP-0172 / 0173 / 0176's rounds A, B and C
# records (outside git, by digest) copied in; a guard deletes the server by ID at GUARD vCPU-h, the watchdog
# pulls the run directory into $TARGET and deletes it on job.exit; the launch's own 60 s check (alive_check.sh) exits
# 4 when either died.
set -eu
ROOT=/srv/research/tokenomics
TYPE=${RUN_TYPE:?}
case $TYPE in ccx13|ccx23|ccx33|ccx43|ccx53|ccx63) ;; *) echo "unknown type $TYPE: no guard vCPU"; exit 9;; esac
bash $ROOT/scripts/suite/prelaunch.sh
TARGET=/srv/research/event-data/EXP-0179-rb-dagger42d/run; mkdir -p "$TARGET"
bash $ROOT/scripts/suite/worker/check_target.sh "$TARGET"  # no git-tracked file in the watchdog target (exit 3)
C=$(git -C $ROOT rev-parse HEAD)
export SP=/srv/research/scratch/rbd42d-${C:0:8}  # the large disk, never the root disk's /var/tmp
# lowercase name: Tailscale lowercases hostnames and the readiness match is exact
NAME=worker-rbd42d-${C:0:8}-$(date +%s)
rm -rf "$SP" && mkdir -p "$SP/pin" "$SP/scripts" "$SP/out"
cd $ROOT && git -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false archive "$C" | tar -x -C "$SP/pin"
git lfs ls-files -n "$C" > "$SP/lfs_files"; miss=0
while read -r f; do oid=$(git show "$C:$f" | awk '/^oid sha256:/ {sub("sha256:","",$2); print $2}'); o=$(git rev-parse --git-common-dir)/lfs/objects/${oid:0:2}/${oid:2:2}/$oid
  if [ -n "$oid" ] && [ -f "$o" ]; then cp "$o" "$SP/pin/$f"; else miss=$((miss+1)); fi; done < "$SP/lfs_files"
echo "LFS objects not on this machine (left as pointers): $miss"
for f in experiments/EXP-0172-rb-dagger42/artifacts/resume/read/models/s3.pt experiments/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5.pt experiments/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt experiments/EXP-0176-rb-dagger42c/artifacts/run/read/fits/s5.json experiments/EXP-0176-rb-dagger42c/artifacts/run/read/gate_rows.jsonl experiments/EXP-0176-rb-dagger42c/artifacts/run/read/v42_rows.jsonl experiments/EXP-0176-rb-dagger42c/artifacts/run/read/v12_rows.jsonl experiments/EXP-0172-rb-dagger42/artifacts/resume/read/fits/s3.json experiments/EXP-0172-rb-dagger42/artifacts/resume/read/round_a_rows.jsonl experiments/EXP-0172-rb-dagger42/artifacts/resume/read/gate_rows.jsonl experiments/EXP-0172-rb-dagger42/artifacts/resume/read/v42_rows.jsonl experiments/EXP-0172-rb-dagger42/artifacts/resume/read/v12_rows.jsonl experiments/EXP-0170-rb-transfer42/artifacts/run/read/rows.jsonl experiments/EXP-0169-rb-dagger-level/artifacts/amend2/read/models/s2.pt experiments/EXP-0169-rb-dagger-level/artifacts/amend2/read/fits/s2.json experiments/EXP-0169-rb-dagger-level/artifacts/amend2/read/plays/v12_s2.jsonl experiments/EXP-0169-rb-dagger-level/artifacts/amend/read/plays/gate_A_acc_exp.jsonl experiments/EXP-0166-rb-receipts-v-read/artifacts/run/read/rows.jsonl experiments/EXP-0166-rb-receipts-v-read/artifacts/run42/read/rows.jsonl experiments/EXP-0164-rb-dagger/artifacts/run/monitor/base.jsonl experiments/EXP-0156-rb-v-ceiling/artifacts/v_select/valid_worlds.json experiments/EXP-0159-rb-teacher-grid/artifacts/attempt-4/teacher/grid/choice.json experiments/EXP-0158-rb-imitation/artifacts/attempt-5/run/imit/models_rb_imit_split.pt; do
  head -c 40 "$SP/pin/$f" | grep -q "git-lfs" && { echo "REFUSED: $f is a pointer"; rm -rf "$SP"; exit 3; }; done
(cd "$SP/pin" && find . -type f -not -path './tokenomics/tokenomics.egg-info/*' | LC_ALL=C sort | xargs -d '\n' sha256sum) > "$SP/manifest"
D=$ROOT/openspec/changes/rebuild-learned-stack/notes/2.2-scripts
for f in $D/*.sh $D/../d42d-scripts/*.sh; do sed -e "s/__RUN_COMMIT8__/${C:0:8}/g; s/__RUN_COMMIT__/$C/g" "$f" > "$SP/scripts/$(basename "$f")"; done; chmod 775 $SP/scripts/*.sh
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
ssh -n $SSHO root@$IP "mkdir -p /root/rbd42d /srv/research/tokenomics/runs/rbd42d" && scp -q $SSHO scripts/d42d_job.sh root@$IP:/root/rbd42d/
# the inputs outside git: EXP-0169's kept 12-producer records (read only; pinned by their digests)
ssh -n $SSHO root@$IP "mkdir -p /root/rbd42d/inputs/r12" && rsync -a -e "ssh $SSHO" /srv/research/dagger-records/EXP-0169/run/read/records/r0/ root@$IP:/root/rbd42d/inputs/r0/
rsync -a -e "ssh $SSHO" /srv/research/dagger-records/EXP-0169/amend2/read/records/r1 /srv/research/dagger-records/EXP-0169/amend2/read/records/r2 root@$IP:/root/rbd42d/inputs/r12/
rsync -a -e "ssh $SSHO" /srv/research/event-data/EXP-0172-rb-dagger42/resume/read/records/rA/ root@$IP:/root/rbd42d/inputs/rA/
rsync -a -e "ssh $SSHO" /srv/research/event-data/EXP-0173-rb-dagger42b/run/read/records/rB/ root@$IP:/root/rbd42d/inputs/rB/
rsync -a -e "ssh $SSHO" /srv/research/event-data/EXP-0176-rb-dagger42c/run/read/records/rC/ root@$IP:/root/rbd42d/inputs/rC/
ssh -n $SSHO root@$IP "setsid -f bash /root/rbd42d/d42d_job.sh $TYPE $(cat created) ${STEP_BASE:?} > /var/log/job.log 2>&1 < /dev/null"
setsid -f bash scripts/watchdog.sh "$ID" "$IP" /srv/research/tokenomics/runs/rbd42d "$TARGET" job.exit "$(cat created)" $V $(echo "${GUARD:?} - 0.2" | bc) "$SP/watchdog.log" > /dev/null 2>&1 < /dev/null
trap - EXIT
echo "launched $NAME server $ID $TYPE $IP created $(date -u -d @$(cat created) +%T)"
bash $ROOT/scripts/suite/worker/alive_check.sh "$ID" 60  # exit 4 when the guard or watchdog died (DIAGNOSTICS 66)
