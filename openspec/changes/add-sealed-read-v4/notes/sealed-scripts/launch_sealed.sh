#!/bin/bash
# launch_sealed.sh — bash launch_sealed.sh (FOREGROUND only, DIAGNOSTICS 66; a ccx53, else a ccx43; guard 164 fixed here):
# add-sealed-read-v4 task 2.1 (EXP-0196), the sealed read of `s7` on set v4.1 (notes/2.1.md,
# frozen; its sha256 checked
# below). The tree pinned at HEAD with every LFS object this machine holds; a guard deletes the server by ID at GUARD
# vCPU-h; the watchdog (this run's own copy: the intermediates never pulled) pulls the run directory into $TARGET
# (outside git) and deletes the server on job.exit; the launch's own 60 s check (alive_check.sh) exits 4 when either
# died. Every play records.
set -eu
ROOT=/srv/research/tokenomics
TYPES="ccx53 ccx43"   # add-sealed-read-v4 D5: a ccx53, else a ccx43
GUARD=164   # tranche S1 (170) less its reserve line (6); lowered to 1.5 x the run's own estimate by lower_stop.sh
PREREG_SHA=b6573a04e7a1c9169b7c2b7d8ca691517f9951eb5e3d86c0d3af276b537846e0
echo "$PREREG_SHA  $ROOT/openspec/changes/add-sealed-read-v4/notes/2.1.md" | sha256sum -c --quiet || { echo "notes/2.1.md is not the frozen pre-registration"; exit 9; }
bash $ROOT/scripts/suite/prelaunch.sh
# D5: the disk: the dataset (about 1.1 GB) and the pull need 6 GB free on /srv/research
FREE=$(df --output=avail -B1G /srv/research | tail -1 | tr -d ' ')
[ "$FREE" -ge 6 ] || { echo "REFUSED: $FREE GB free on /srv/research, 6 needed"; exit 3; }
# D4: the ledger holds exactly one pending entry for this candidate and this pre-registration
cd $ROOT/tokenomics && ../.venv/bin/python -c "
import sys; from pathlib import Path; from tokenomics.eval import sealed_read as S
bad = S.ledger_problems(S.LEDGER, S.S7_SHA256, '$PREREG_SHA'); print(bad or 'ledger: one pending entry'); sys.exit(3 if bad else 0)" || exit 3
cd $ROOT
TARGET=/srv/research/event-data/EXP-0196-sealed-read-s7/run; mkdir -p "$TARGET"
bash $ROOT/scripts/suite/worker/check_target.sh "$TARGET"
C=$(git -C $ROOT rev-parse HEAD)
export SP=/srv/research/scratch/sealed-${C:0:8}
NAME=worker-sealed-${C:0:8}-$(date +%s)
rm -rf "$SP" && mkdir -p "$SP/pin" "$SP/scripts" "$SP/out"
cd $ROOT && git -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false archive "$C" | tar -x -C "$SP/pin"
git lfs ls-files -n "$C" > "$SP/lfs_files"; miss=0
while read -r f; do oid=$(git show "$C:$f" | awk '/^oid sha256:/ {sub("sha256:","",$2); print $2}'); o=$(git rev-parse --git-common-dir)/lfs/objects/${oid:0:2}/${oid:2:2}/$oid
  if [ -n "$oid" ] && [ -f "$o" ]; then cp "$o" "$SP/pin/$f"; else miss=$((miss+1)); fi; done < "$SP/lfs_files"
echo "LFS objects not on this machine (left as pointers): $miss"
for f in experiments/EXP-0180-gate-v4-rejudge/artifacts/worlds_v4_draft.json experiments/EXP-0181-gate-v4-preview/artifacts/rep12/episodes.csv experiments/EXP-0181-gate-v4-preview/artifacts/rep42/episodes.csv experiments/EXP-0182-gate-v4-labeller/artifacts/rows.jsonl experiments/EXP-0190-gate-v4-report/artifacts/report/episodes.csv experiments/EXP-0190-gate-v4-report/artifacts/report/verdict.json experiments/EXP-0192-rb-buffer-check/artifacts/rows.jsonl experiments/EXP-0192-rb-buffer-check/artifacts/plan.json experiments/EXP-0192-rb-buffer-check/artifacts/config_digests.json experiments/EXP-0193-rb-buffer-read/artifacts/reading.json experiments/EXP-0193-rb-buffer-read/artifacts/rows.jsonl experiments/EXP-0194-rb-s7-round/artifacts/fit/s7.pt experiments/EXP-0195-rb-s7-read/artifacts/rows.jsonl experiments/EXP-0179-rb-dagger42d/artifacts/run/read/models/s6.pt experiments/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt; do
  head -c 40 "$SP/pin/$f" | grep -q "git-lfs" && { echo "REFUSED: $f is a pointer"; rm -rf "$SP"; exit 3; }; done
(cd "$SP/pin" && find . -type f -not -path './tokenomics/tokenomics.egg-info/*' | LC_ALL=C sort | xargs -d '\n' sha256sum) > "$SP/manifest"
D=$ROOT/openspec/changes/rebuild-learned-stack/notes/2.2-scripts
# this run's own watchdog copy (pulls without the dataset's intermediates), same name, so
# lower_stop.sh restarts it
for f in $D/guard.sh $D/mk_ci.sh $D/setup_worker.sh $ROOT/openspec/changes/rebuild-learned-stack/notes/buf-scripts/watchdog.sh $ROOT/openspec/changes/add-sealed-read-v4/notes/sealed-scripts/sealed_job.sh $ROOT/openspec/changes/archive/2026-12-20-add-gate-v4/notes/heavy-scripts/lower_stop.sh; do
  sed -e "s/__RUN_COMMIT8__/${C:0:8}/g; s/__RUN_COMMIT__/$C/g" "$f" > "$SP/scripts/$(basename "$f")"; done; chmod 775 $SP/scripts/*.sh
cd $SP; bash scripts/mk_ci.sh $SP/ci.yaml $NAME
export HCLOUD_TOKEN="$(cat ~/hcloud.env)"
date +%s > created
TYPE=""; for t in $TYPES; do if hcloud server create --name $NAME --type $t --image ubuntu-24.04 --location hel1 --firewall worker-no-public --ssh-key research-worker --user-data-from-file ci.yaml > create.$t.log 2>&1; then TYPE=$t; break; fi; date +%s > created; done
[ -n "$TYPE" ] || { rm -f ci.yaml; echo "no ccx53 / ccx43 created (create.*.log)"; exit 9; }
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
ssh -n $SSHO root@$IP "mkdir -p /root/buf /srv/research/tokenomics/runs/buf" && scp -q $SSHO scripts/sealed_job.sh root@$IP:/root/buf/
ssh -n $SSHO root@$IP "setsid -f bash /root/buf/sealed_job.sh $TYPE $(cat created) > /var/log/job.log 2>&1 < /dev/null"
setsid -f bash scripts/watchdog.sh "$ID" "$IP" /srv/research/tokenomics/runs/buf "$TARGET" job.exit "$(cat created)" $V $(echo "$GUARD - 0.2" | bc) "$SP/watchdog.log" > /dev/null 2>&1 < /dev/null
# the 7.1 review: once the run's sizes.json is pulled, the guard, the sweep's state file and the watchdog follow its stop
setsid -f bash scripts/lower_stop.sh "$ID" "$IP" "$(cat created)" $V $GUARD "$SP" /srv/research/tokenomics/runs/buf "$TARGET" bf > /dev/null 2>&1 < /dev/null
trap - EXIT
echo "launched $NAME server $ID $TYPE $IP created $(date -u -d @$(cat created) +%T)"
bash $ROOT/scripts/suite/worker/alive_check.sh "$ID" 60
