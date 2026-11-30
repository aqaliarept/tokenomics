#!/bin/bash
# Detached worker watchdog (add-budget-first-fund-diagnostic 3.2; from 2.1: repo at /srv/research/tokenomics, the
# dataset pulled apart to EVDIR (outside git), work/ scratch never pulled).
# watchdog.sh NAME IP REMOTE_DIR LOCAL_DIR MARKER CREATED_EPOCH RUN_START_EPOCH VCPU STOP_RUN_VCPUH STOP_LIFE_VCPUH LOG RECOMPUTE_CMD EVDIR
# Every 60 s: pull REMOTE_DIR/ -> LOCAL_DIR/ every 240 s (the dataset is inside REMOTE_DIR). When REMOTE_DIR/MARKER
# exists: if its exit_code is 0 and RECOMPUTE_CMD is given, launch the recompute on the worker ("cd X; setsid nohup
# ... &", fully detached, start/end stamps), wait for recompute.exit; then pull twice, compare sha256 lists,
# hcloud server delete. Stops (pull, compare, delete) when (now - RUN_START) x VCPU / 3600 passes STOP_RUN (the run's
# stop, billed from its start) or (now - CREATED) x VCPU / 3600 passes STOP_LIFE (the whole worker's cap).
# The token is read inside the script and never printed.
set -u
NAME=$1 IP=$2 RDIR=$3 LDIR=$4 MARKER=$5 CREATED=$6 RUNSTART=$7 VCPU=$8 STOPRUN=$9 STOPLIFE=${10} LOG=${11} RECOMP=${12:-} EVDIR=${13}
export HCLOUD_TOKEN="$(cat ~/hcloud.env)"
SSHO=(-i $HOME/.ssh/hcloud_worker_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15 -o ServerAliveInterval=15)
log(){ echo "$(date -u +%FT%TZ) [$NAME] $*" >> "$LOG"; }
rs(){ timeout 600 ssh -n "${SSHO[@]}" root@$IP "$@"; }
pull(){ mkdir -p "$LDIR" "$EVDIR"; local a b
  a=$(timeout 1800 rsync -a --stats --exclude /dataset/ --exclude /work/ -e "ssh ${SSHO[*]}" "root@$IP:$RDIR/" "$LDIR/" 2>&1 | awk '/Number of regular files transferred/{print $NF}')
  b=$(timeout 1800 rsync -a --stats -e "ssh ${SSHO[*]}" "root@$IP:$RDIR/dataset/" "$EVDIR/" 2>&1 | awk '/Number of regular files transferred/{print $NF}')
  echo "${a}+${b}"; }
vh(){ echo "scale=3; ($(date +%s) - $1) * $VCPU / 3600" | bc; }
over(){ [ "$(echo "$(vh $RUNSTART) >= $STOPRUN" | bc)" = 1 ] || [ "$(echo "$(vh $CREATED) >= $STOPLIFE" | bc)" = 1 ]; }
final(){ # $1 = reason
  local a b; a=$(pull); b=$(pull); log "final pulls ($1): transferred $a then $b"
  rs "cd $RDIR && find . -type f -not -path './dataset/*' -not -path './work/*' | LC_ALL=C sort | xargs -r sha256sum" > "$LOG.remote.sha" 2>/dev/null
  (cd "$LDIR" && find . -type f -not -path './dataset/*' -not -path './work/*' | LC_ALL=C sort | xargs -r sha256sum) > "$LOG.local.sha"
  rs "cd $RDIR/dataset && find . -type f | LC_ALL=C sort | xargs -r sha256sum" > "$LOG.remote.ds.sha" 2>/dev/null
  (cd "$EVDIR" && find . -type f | LC_ALL=C sort | xargs -r sha256sum) > "$LOG.local.ds.sha"
  if cmp -s "$LOG.remote.sha" "$LOG.local.sha"; then log "sha256 lists equal ($(wc -l < "$LOG.local.sha") files)"; else log "SHA256 LISTS DIFFER"; fi
  if cmp -s "$LOG.remote.ds.sha" "$LOG.local.ds.sha"; then log "dataset sha256 lists equal ($(wc -l < "$LOG.local.ds.sha") files)"; else log "DATASET SHA256 LISTS DIFFER"; fi
  hcloud server delete "$NAME" >> "$LOG" 2>&1 && log "DELETED worker: life $(vh $CREATED) vCPU-h, run $(vh $RUNSTART) vCPU-h" || log "DELETE FAILED"
  hcloud server list -o noheader -o columns=name >> "$LOG" 2>&1
}
log "start: pid=$$ rdir=$RDIR marker=$MARKER vcpu=$VCPU stop_run=$STOPRUN stop_life=$STOPLIFE recompute=${RECOMP:+yes}"
last=0
while true; do
  now=$(date +%s)
  if over; then log "STOP reached (run $(vh $RUNSTART), life $(vh $CREATED) vCPU-h)"; final stop; exit 0; fi
  if rs "test -f $RDIR/$MARKER"; then
    code=$(rs "cat $RDIR/$MARKER" | python3 -c 'import json,sys;print(json.load(sys.stdin).get("exit_code"))' 2>/dev/null)
    log "marker $MARKER seen, exit_code=$code, run $(vh $RUNSTART) / life $(vh $CREATED) vCPU-h"
    if [ -n "$RECOMP" ] && [ "$code" = 0 ]; then
      n=$(pull); log "pre-recompute pull: $n files"
      t0=$(date +%s); log "recompute: launching"
      rs "rm -f $RDIR/recompute.exit /var/log/recompute.log; cd /srv/research/tokenomics/tokenomics; setsid nohup sh -c 'echo RECOMPUTE_START \$(date -u +%FT%TZ) \$(date +%s); $RECOMP; rc=\$?; echo RECOMPUTE_END \$(date -u +%FT%TZ) \$(date +%s) rc=\$rc' > /var/log/recompute.log 2>&1 < /dev/null & echo launched_remote_pid=\$!" >> "$LOG" 2>&1
      log "recompute: ssh returned after $(( $(date +%s) - t0 )) s"
      while ! rs "test -f $RDIR/recompute.exit"; do
        if [ "$(echo "$(vh $CREATED) >= $STOPLIFE" | bc)" = 1 ]; then log "STOP during recompute (life $(vh $CREATED))"; final stop; exit 0; fi
        sleep 30
      done
      sleep 5
      rc=$(rs "cat $RDIR/recompute.exit" | python3 -c 'import json,sys;print(json.load(sys.stdin).get("exit_code"))' 2>/dev/null)
      log "recompute.exit seen $(( $(date +%s) - t0 )) s after launch, exit_code=$rc"
      log "recompute log tail: $(rs 'grep -E "RECOMPUTE_(START|END)" /var/log/recompute.log; tail -3 /var/log/recompute.log' | tr '\n' ' | ')"
      rs "cat /var/log/recompute.log" > "$(dirname "$LOG")/recompute_worker.log" 2>/dev/null
    fi
    final marker; exit 0
  fi
  if [ $((now - last)) -ge 240 ]; then n=$(pull); log "periodic pull: $n files, run $(vh $RUNSTART) / life $(vh $CREATED) vCPU-h"; last=$now; fi
  sleep 60
done
