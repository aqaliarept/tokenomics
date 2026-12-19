#!/bin/bash
# lower_stop.sh ID IP CREATED_EPOCH VCPU GUARD SP RDIR TARGET [SUB] — add-gate-v4 task 7.2 (notes/7.2.md; the 7.1 review;
# SUB, the run's directory under TARGET, default `heavy`; 8.2 passes `pre`):
# detached on the research VM, started by launch_heavy.sh after the guard and the watchdog. It lowers the VM-side stops
# to the run's own stop once the run has written it:
# - it waits until the watchdog's pull brings TARGET/heavy/sizes.json (or the server is gone);
# - it reads `stop_vcpu_h` (1.5 x the run's own estimate). Below GUARD, it rewrites the sweep's state file
#   (scripts/suite/worker/guard_state.sh), stops the guard by PID and starts it again at the new stop, then stops the
#   watchdog by PID and starts it again with the same arguments and the stop at stop_vcpu_h - 0.2. A watchdog started
#   after the exit marker sees the marker and pulls and deletes as before.
# Shared scripts are called, never edited. The token is read inside the started scripts, never printed.
set -u
ID=$1 IP=$2 CREATED=$3 V=$4 GUARD=$5 SP=$6 RDIR=$7 TARGET=$8 SUB=${9:-heavy}
ROOT=/srv/research/tokenomics
LOG=$SP/lower_stop.log
log(){ echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
pid_of(){ ps -eo pid,args | awk -v id="$ID" -v s="$1" '$3 ~ s"$" && $4==id {print $1}' | head -1; }
SIZES=$TARGET/$SUB/sizes.json
log "start: server $ID, guard $GUARD, waiting for $SIZES"
while [ ! -f "$SIZES" ]; do
  [ -n "$(pid_of guard.sh)" ] || { log "guard gone before sizes.json: nothing to lower"; exit 0; }
  sleep 30
done
S=$(python3 -c "import json; print(json.load(open('$SIZES'))['stop_vcpu_h'])") || { log "sizes.json unreadable"; exit 0; }
if [ "$(echo "$S < $GUARD" | bc)" != 1 ]; then log "stop_vcpu_h $S not below the guard $GUARD: kept"; exit 0; fi
bash $ROOT/scripts/suite/worker/guard_state.sh "$ID" "$CREATED" "$V" "$S"
G=$(pid_of guard.sh)
[ -n "$G" ] && kill "$G"
(cd "$SP" && setsid -f bash scripts/guard.sh "$ID" "$CREATED" "$V" "$S" "$SP/guard.log" > /dev/null 2>&1 < /dev/null)
W=$(pid_of watchdog.sh)
[ -n "$W" ] && kill "$W"
WS=$(echo "$S - 0.2" | bc)
(cd "$SP" && setsid -f bash scripts/watchdog.sh "$ID" "$IP" "$RDIR" "$TARGET" job.exit "$CREATED" "$V" "$WS" \
  "$SP/watchdog.log" > /dev/null 2>&1 < /dev/null)
sleep 5
log "lowered: state file stop $S; guard pid ${G:-none} -> $(pid_of guard.sh) at $S; watchdog pid ${W:-none} -> $(pid_of watchdog.sh) at $WS"
