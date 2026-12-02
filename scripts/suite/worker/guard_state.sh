#!/bin/bash
# guard_state.sh ID CREATED_EPOCH VCPU STOP_VCPU_H — write the sweep's state file /var/tmp/worker-guards/<ID> (sweep.py)
set -eu
D=${WORKER_GUARDS_DIR:-/var/tmp/worker-guards}
mkdir -p "$D"
python3 -c "import json,sys; json.dump({'id': sys.argv[1], 'created': float(sys.argv[2]), 'vcpu': float(sys.argv[3]), 'stop': float(sys.argv[4])}, open(sys.argv[5] + '.tmp', 'w'))" "$1" "$2" "$3" "$4" "$D/$1"
mv "$D/$1.tmp" "$D/$1"
