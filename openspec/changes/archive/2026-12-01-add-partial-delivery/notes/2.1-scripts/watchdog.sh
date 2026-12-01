#!/bin/bash
# Detached worker watchdog (add-partial-delivery 2.1; from add-ttl-under-budget-first 2.1 and add-gate-v3 14.2).
# watchdog.sh NAME IP RDIR LDIR EVDIR CREATED_EPOCH VCPU STOP_LIFE_VCPUH LOG
# Every 60 s; pull RDIR/ -> LDIR/ every 240 s (the dataset RDIR/run/dataset/ -> EVDIR/ apart, work dirs never). Stops
# (pull twice, compare sha256 lists, hcloud server delete) on RDIR/job.exit, when the worker's life passes STOP_LIFE, or
# once RDIR/run.start exists when the run's billed time since then passes sizes.json's plan.stop_vcpu_h. The token is
# read inside the script and never printed.
set -u
NAME=$1 IP=$2 RDIR=$3 LDIR=$4 EVDIR=$5 CREATED=$6 VCPU=$7 STOPLIFE=$8 LOG=$9
export HCLOUD_TOKEN="$(cat ~/hcloud.env)"
SSHO=(-i $HOME/.ssh/hcloud_worker_ed25519 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=15 -o ServerAliveInterval=15)
log(){ echo "$(date -u +%FT%TZ) [$NAME] $*" >> "$LOG"; }
rs(){ timeout 600 ssh -n "${SSHO[@]}" root@$IP "$@"; }
EXC=(--exclude /run/dataset/ --exclude /run/work/ --exclude /timing/timing_work/)
pull(){ mkdir -p "$LDIR" "$EVDIR"; local a b
  a=$(timeout 1800 rsync -a --stats "${EXC[@]}" -e "ssh ${SSHO[*]}" "root@$IP:$RDIR/" "$LDIR/" 2>&1 | awk '/Number of regular files transferred/{print $NF}')
  b=$(rs "test -d $RDIR/run/dataset" && timeout 1800 rsync -a --stats -e "ssh ${SSHO[*]}" "root@$IP:$RDIR/run/dataset/" "$EVDIR/" 2>&1 | awk '/Number of regular files transferred/{print $NF}')
  echo "${a}+${b:-0}"; }
vh(){ echo "scale=3; ($(date +%s) - $1) * $VCPU / 3600" | bc; }
final(){ local a b; a=$(pull); b=$(pull); log "final pulls ($1): transferred $a then $b"
  rs "cd $RDIR && find . -type f -not -path './run/dataset/*' -not -path './run/work/*' -not -path './timing/timing_work/*' | LC_ALL=C sort | xargs -r sha256sum" > "$LOG.remote.sha" 2>/dev/null
  (cd "$LDIR" && find . -type f -not -path './run/dataset/*' -not -path './run/work/*' -not -path './timing/timing_work/*' | LC_ALL=C sort | xargs -r sha256sum) > "$LOG.local.sha"
  rs "test -d $RDIR/run/dataset && cd $RDIR/run/dataset && find . -type f | LC_ALL=C sort | xargs -r sha256sum" > "$LOG.remote.ds.sha" 2>/dev/null
  (cd "$EVDIR" && find . -type f | LC_ALL=C sort | xargs -r sha256sum) > "$LOG.local.ds.sha"
  if cmp -s "$LOG.remote.sha" "$LOG.local.sha"; then log "sha256 lists equal ($(wc -l < "$LOG.local.sha") files)"; else log "SHA256 LISTS DIFFER"; fi
  if cmp -s "$LOG.remote.ds.sha" "$LOG.local.ds.sha"; then log "dataset sha256 lists equal ($(wc -l < "$LOG.local.ds.sha") files)"; else log "DATASET SHA256 LISTS DIFFER"; fi
  hcloud server delete "$NAME" >> "$LOG" 2>&1 && log "DELETED worker: life $(vh $CREATED) vCPU-h" || log "DELETE FAILED"
  hcloud server list -o noheader -o columns=name >> "$LOG" 2>&1; }
log "start: pid=$$ rdir=$RDIR vcpu=$VCPU stop_life=$STOPLIFE"
last=0
while true; do
  now=$(date +%s)
  if [ "$(echo "$(vh $CREATED) >= $STOPLIFE" | bc)" = 1 ]; then log "STOP life reached ($(vh $CREATED) vCPU-h)"; final stop_life; exit 0; fi
  rstart=$(rs "cat $RDIR/run.start 2>/dev/null")
  if [ -n "$rstart" ]; then
    stoprun=$(rs "python3 -c \"import json;print(json.load(open('$RDIR/size/sizes.json'))['plan']['stop_vcpu_h'])\"" 2>/dev/null)
    if [ -n "$stoprun" ] && [ "$(echo "$(vh $rstart) >= $stoprun" | bc)" = 1 ]; then log "STOP run reached ($(vh $rstart) >= $stoprun)"; final stop_run; exit 0; fi
  fi
  if rs "test -f $RDIR/job.exit"; then log "job.exit: $(rs "cat $RDIR/job.exit"), life $(vh $CREATED) vCPU-h"; final marker; exit 0; fi
  if [ $((now - last)) -ge 240 ]; then n=$(pull); log "periodic pull: $n files, life $(vh $CREATED) vCPU-h"; last=$now; fi
  sleep 60
done
