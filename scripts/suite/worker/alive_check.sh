#!/bin/bash
# alive_check.sh ID [WAIT_S] — after a launch has started a worker's guard and watchdog (setsid): wait WAIT_S seconds
# (default 60), then require both processes for server ID alive and the sweep's state file written; exit 4 naming what
# is missing (DIAGNOSTICS 66: a launch run as a harness background task loses both when the task ends). Never deletes
# the server: the job may be running; the caller reports, the sweep's state file still bounds its cost.
ID=${1:?server ID}
sleep "${2:-60}"
D=${WORKER_GUARDS_DIR:-/var/tmp/worker-guards}
miss=""
for s in guard watchdog; do
  pid=$(ps -eo pid,args | awk -v id="$ID" -v s="$s.sh" '$3 ~ s"$" && $4==id {print $1}' | head -1)
  if [ -n "$pid" ]; then echo "[alive_check] $s.sh pid $pid alive (server $ID)"; else miss="$miss $s.sh"; fi
done
[ -f "$D/$ID" ] && echo "[alive_check] state file $D/$ID" || miss="$miss state_file"
if [ -n "$miss" ]; then echo "[alive_check] MISSING for server $ID:$miss (pull and delete by hand at the exit marker)" >&2; exit 4; fi
