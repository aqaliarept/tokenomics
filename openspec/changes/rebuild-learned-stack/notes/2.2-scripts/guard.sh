#!/bin/bash
# guard.sh SERVER_ID CREATED_EPOCH VCPU STOP_VCPUH LOG — deletes the server (by ID, so never a later server of the same
# name) when its life passes STOP_VCPUH; exits as soon as the server is gone (the watchdog deleted it). The token is
# read inside, never printed.
ID=$1 CREATED=$2 VCPU=$3 STOP=$4 LOG=$5
export HCLOUD_TOKEN="$(cat ~/hcloud.env 2>/dev/null)"
HCLOUD=${HCLOUD:-hcloud}
while true; do
  $HCLOUD server describe "$ID" > /dev/null 2>&1 || { echo "$(date -u +%FT%TZ) server $ID gone: guard exits" >> "$LOG"; exit 0; }
  v=$(echo "scale=3; ($(date +%s) - $CREATED) * $VCPU / 3600" | bc)
  if [ "$(echo "$v >= $STOP" | bc)" = 1 ]; then
    echo "$(date -u +%FT%TZ) life $v vCPU-h >= $STOP: deleting server $ID" >> "$LOG"
    $HCLOUD server delete "$ID" >> "$LOG" 2>&1; exit 0
  fi
  sleep ${GUARD_SLEEP:-30}
done
