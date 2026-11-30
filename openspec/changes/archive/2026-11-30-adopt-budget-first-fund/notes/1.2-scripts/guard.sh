#!/bin/bash
# guard.sh NAME CREATED_EPOCH VCPU STOP_VCPUH LOG — deletes the worker when its life passes STOP_VCPUH (the token is read
# inside, never printed). Started detached right after create; stopped by PID once the suite logs are pulled.
NAME=$1 CREATED=$2 VCPU=$3 STOP=$4 LOG=$5
export HCLOUD_TOKEN="$(cat ~/hcloud.env)"
while true; do
  v=$(echo "scale=3; ($(date +%s) - $CREATED) * $VCPU / 3600" | bc)
  if [ "$(echo "$v >= $STOP" | bc)" = 1 ]; then
    echo "$(date -u +%FT%TZ) life $v vCPU-h >= $STOP: deleting $NAME" >> "$LOG"
    hcloud server delete "$NAME" >> "$LOG" 2>&1; exit 0
  fi
  sleep 30
done
