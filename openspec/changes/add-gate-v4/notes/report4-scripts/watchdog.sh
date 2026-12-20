#!/bin/bash
# Detached worker watchdog (add-gate-v3 7.1 re-time, as 14.2; from add-ttl-under-budget-first 2.1, without a dataset or recompute).
# watchdog.sh NAME IP REMOTE_DIR LOCAL_DIR MARKER CREATED_EPOCH VCPU STOP_LIFE_VCPUH LOG
# Every 60 s; pull REMOTE_DIR/ -> LOCAL_DIR/ every 240 s, without *.tmp. When REMOTE_DIR/MARKER exists, or the worker's life
# (now - CREATED) x VCPU / 3600 passes STOP_LIFE: pull twice with --delete, compare sha256 lists, hcloud server delete.
# The token is read inside the script and never printed.
# add-gate-v4 9.4 (the 9.4 review, the VM's disk peak): this change's own copy, used by launch_report4.sh only (the shared
# copy in rebuild-learned-stack/notes/2.2-scripts is not edited). Every pull, periodic and final, leaves out the report
# dataset's conversion intermediates (`report/events/segments_json/`, `report/events/work/`), which stay on the worker:
# only the Parquet, the manifest, the rows and the timing dataset (its intermediates included, about 0.3 GB) reach the
# VM. The sha256 lists of the final check leave out the same paths.
set -u
NAME=$1 IP=$2 RDIR=$3 LDIR=$4 MARKER=$5 CREATED=$6 VCPU=$7 STOPLIFE=$8 LOG=$9
export HCLOUD_TOKEN="$(cat ~/hcloud.env)"
SSHO=(-i $HOME/.ssh/hcloud_worker_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15 -o ServerAliveInterval=15)
log(){ echo "$(date -u +%FT%TZ) [$NAME] $*" >> "$LOG"; }
rs(){ timeout 600 ssh -n "${SSHO[@]}" root@$IP "$@"; }
# DIAGNOSTICS 60: a periodic pull skips half-written `*.tmp` files (a pulled partial stopped EXP-0164's 59.1 resume twice);
# the final pulls mirror the run directory exactly (--delete: a stale partial or a file the run removed goes too).
EXCL=(--exclude='report/events/segments_json/' --exclude='report/events/work/')
pull(){ mkdir -p "$LDIR"; timeout 1800 rsync -a --stats "${EXCL[@]}" "$@" -e "ssh ${SSHO[*]}" "root@$IP:$RDIR/" "$LDIR/" 2>&1 | awk '/Number of regular files transferred/{print $NF}'; }
listed(){ find . -type f -not -path './*/report/events/segments_json/*' -not -path './*/report/events/work/*' | LC_ALL=C sort | xargs -r sha256sum; }
vh(){ echo "scale=3; ($(date +%s) - $1) * $VCPU / 3600" | bc; }
final(){ local a b; a=$(pull --delete); b=$(pull --delete); log "final pulls ($1): transferred $a then $b"
  rs "cd $RDIR && find . -type f -not -path './*/report/events/segments_json/*' -not -path './*/report/events/work/*' | LC_ALL=C sort | xargs -r sha256sum" > "$LOG.remote.sha" 2>/dev/null
  (cd "$LDIR" && listed) > "$LOG.local.sha"
  if cmp -s "$LOG.remote.sha" "$LOG.local.sha"; then log "sha256 lists equal ($(wc -l < "$LOG.local.sha") files)"; else log "SHA256 LISTS DIFFER"; fi
  hcloud server delete "$NAME" >> "$LOG" 2>&1 && log "DELETED worker: life $(vh $CREATED) vCPU-h" || log "DELETE FAILED"
  hcloud server list -o noheader -o columns=name >> "$LOG" 2>&1; }
log "start: pid=$$ rdir=$RDIR marker=$MARKER vcpu=$VCPU stop_life=$STOPLIFE"
last=0
while true; do
  now=$(date +%s)
  if [ "$(echo "$(vh $CREATED) >= $STOPLIFE" | bc)" = 1 ]; then log "STOP reached (life $(vh $CREATED) vCPU-h)"; final stop; exit 0; fi
  if rs "test -f $RDIR/$MARKER"; then log "marker seen: $(rs "cat $RDIR/$MARKER"), life $(vh $CREATED) vCPU-h"; final marker; exit 0; fi
  if [ $((now - last)) -ge 240 ]; then n=$(pull --exclude='*.tmp'); log "periodic pull: $n files, life $(vh $CREATED) vCPU-h"; last=$now; fi
  sleep 60
done
