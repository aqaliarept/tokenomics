#!/bin/bash
# phase_a.sh STOP_S TYPE — rebuild V's selection on the run worker (rebuild-learned-stack D7, rulings 14 / 16; R10 r10):
# worker_check (the ledger complete at the pinned commit), host facts, `rb_worlds --mode select` under STOP_S, then
# `--mode valid`. Success: RDIR/v.exit (the VM pulls and commits V's lock before phase B reads V). Any failure: job.exit
# (the watchdog pulls and deletes the worker).
STOP_S=$1 TYPE=$2
RDIR=/srv/research/tokenomics/runs/rb22
W=/srv/research/tokenomics
C=__RUN_COMMIT__
mkdir -p $RDIR; rm -f $RDIR/v.exit $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
marker(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'$1.tmp'); json.dump({'exit_code': $2, 'step': '$3', 'server_type': '$TYPE', 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'$1'))"; }
fail(){ marker job.exit $1 $2; exit 0; }
cd $W
python3 -c "import json,platform; m=[l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.lower().startswith('model name')][0]; json.dump({'cpu': m, 'server_type': '$TYPE', 'nproc': $N, 'arch': platform.machine()}, open('$RDIR/host.json','w'))"
stamp CHECK_START
SUITE_SERVER_TYPE=$TYPE bash scripts/suite/worker_check.sh $W > $RDIR/worker_check.log 2>&1 || fail 4 worker_check
stamp CHECK_END
cd $W/tokenomics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
stamp "V_SELECT_START stop_s=$STOP_S"
timeout --kill-after=60 $STOP_S ../.venv/bin/python -u -m tokenomics.train.rb_worlds --mode select --workers $N \
  --source-commit $C --out-dir $RDIR/v_select > $RDIR/v_select.log 2>&1
VRC=$?
stamp "V_SELECT_END rc=$VRC"
case $VRC in 0) ;; 124|137) fail 7 v_select_stop;; *) fail 8 v_select;; esac
../.venv/bin/python -m tokenomics.train.rb_worlds --mode valid --selection $RDIR/v_select/selection.json \
  --out $RDIR/v_select/valid_worlds.json > $RDIR/v_valid.log 2>&1 || fail 9 v_valid
stamp V_VALID_END
marker v.exit 0 v_done
