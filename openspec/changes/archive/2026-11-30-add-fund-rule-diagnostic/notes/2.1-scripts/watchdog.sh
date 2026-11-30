#!/bin/bash
# Detached worker watchdog (add-fund-rule-diagnostic 2.1; adapted from add-supply-cause-by-ttl 2.1).
# watchdog.sh NAME IP REMOTE_DIR LOCAL_DIR MARKER CREATED_EPOCH HARDSTOP_VCPUH ARM(delete|pull) LOG [RECOMPUTE_CMD]
# Every 60 s: pull REMOTE_DIR/ -> LOCAL_DIR/ every 240 s; when REMOTE_DIR/MARKER exists:
#   ARM=pull   : pull twice, compare sha256 lists, exit (worker kept).
#   (launch uses "cd X; setsid nohup ... &", never "cd X && nohup ... &": the latter backgrounds a subshell that keeps
#    the ssh channel open until the job ends; that is what made EXP-0142's launch and exit lines 1 s apart.)
#   ARM=delete : if RECOMPUTE_CMD given and the marker's exit_code is 0, launch it on the worker (setsid, fully
#                detached) wrapped in start/end timestamps, wait for recompute.exit; log the measured run time and
#                the log tail; then pull twice, compare sha256 lists, hcloud server delete.
# When worker life x 8 / 3600 passes HARDSTOP_VCPUH (any ARM): pull twice, compare, delete.
set -u
NAME=$1 IP=$2 RDIR=$3 LDIR=$4 MARKER=$5 CREATED=$6 HARD=$7 ARM=$8 LOG=$9 RECOMP=${10:-}
export HCLOUD_TOKEN="$(cat ~/hcloud.env)"
SSHO=(-i $HOME/.ssh/hcloud_worker_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15 -o ServerAliveInterval=15)
log(){ echo "$(date -u +%FT%TZ) [$NAME] $*" >> "$LOG"; }
rs(){ timeout 600 ssh -n "${SSHO[@]}" root@$IP "$@"; }
pull(){ mkdir -p "$LDIR"; timeout 900 rsync -a --stats -e "ssh ${SSHO[*]}" "root@$IP:$RDIR/" "$LDIR/" 2>&1 | awk '/Number of regular files transferred/{print $NF}'; }
life_vcpuh(){ echo "scale=3; ($(date +%s) - $CREATED) * 8 / 3600" | bc; }
final(){ # $1 = reason; $2 = delete|keep
  local a b; a=$(pull); b=$(pull); log "final pulls ($1): transferred $a then $b"
  rs "cd $RDIR && find . -type f | LC_ALL=C sort | xargs sha256sum" > "$LOG.remote.sha" 2>/dev/null
  (cd "$LDIR" && find . -type f | LC_ALL=C sort | xargs sha256sum) > "$LOG.local.sha"
  if cmp -s "$LOG.remote.sha" "$LOG.local.sha"; then log "sha256 lists equal ($(wc -l < "$LOG.local.sha") files)"; else log "SHA256 LISTS DIFFER"; fi
  if [ "$2" = delete ]; then
    hcloud server delete "$NAME" >> "$LOG" 2>&1 && log "DELETED worker at life $(life_vcpuh) vCPU-h" || log "DELETE FAILED"
    hcloud server list -o noheader -o columns=name >> "$LOG" 2>&1
  fi
}
log "start: pid=$$ rdir=$RDIR marker=$MARKER hardstop=$HARD arm=$ARM recompute=${RECOMP:+yes}"
last=0
while true; do
  now=$(date +%s); L=$(life_vcpuh)
  if [ "$(echo "$L >= $HARD" | bc)" = 1 ]; then log "HARD STOP reached (life $L vCPU-h)"; final hardstop delete; exit 0; fi
  if rs "test -f $RDIR/$MARKER"; then
    code=$(rs "cat $RDIR/$MARKER" | python3 -c 'import json,sys;print(json.load(sys.stdin).get("exit_code"))' 2>/dev/null)
    log "marker $MARKER seen, exit_code=$code, life $L vCPU-h"
    if [ "$ARM" = pull ]; then final marker keep; exit 0; fi
    if [ -n "$RECOMP" ] && [ "$code" = 0 ]; then
      n=$(pull); log "pre-recompute pull: $n files"
      t0=$(date +%s); log "recompute: launching (ssh start)"
      rs "rm -f $RDIR/recompute.exit /var/log/recompute.log; cd /opt/tokenomics/tokenomics; setsid nohup sh -c 'echo RECOMPUTE_START \$(date -u +%FT%TZ) \$(date +%s); $RECOMP; rc=\$?; echo RECOMPUTE_END \$(date -u +%FT%TZ) \$(date +%s) rc=\$rc' > /var/log/recompute.log 2>&1 < /dev/null & echo launched_remote_pid=\$!" >> "$LOG" 2>&1
      log "recompute: ssh returned after $(( $(date +%s) - t0 )) s"
      sleep 20; log "recompute: log head: $(rs 'head -c 400 /var/log/recompute.log' | tr '\n' ' ')"
      while ! rs "test -f $RDIR/recompute.exit"; do
        L=$(life_vcpuh); if [ "$(echo "$L >= $HARD" | bc)" = 1 ]; then log "HARD STOP during recompute (life $L)"; final hardstop delete; exit 0; fi
        sleep 30
      done
      sleep 5
      rc=$(rs "cat $RDIR/recompute.exit" | python3 -c 'import json,sys;print(json.load(sys.stdin).get("exit_code"))' 2>/dev/null)
      log "recompute.exit seen $(( $(date +%s) - t0 )) s after launch, exit_code=$rc"
      log "recompute log tail: $(rs 'grep -E "RECOMPUTE_(START|END)" /var/log/recompute.log; tail -4 /var/log/recompute.log' | tr '\n' ' | ')"
      rs "cat /var/log/recompute.log" > "$(dirname "$LOG")/recompute_worker.log" 2>/dev/null
    fi
    final marker delete; exit 0
  fi
  if [ $((now - last)) -ge 240 ]; then n=$(pull); log "periodic pull: $n files, life $L vCPU-h"; last=$now; fi
  sleep 60
done
