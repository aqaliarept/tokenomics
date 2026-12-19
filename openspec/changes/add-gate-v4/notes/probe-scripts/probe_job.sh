#!/bin/bash
# probe_job.sh TYPE CREATED_EPOCH — add-gate-v4 task 6.2 (notes/6.2.md, frozen): on one ccx33, worker_check, host facts,
# the probe (`eval/gate_v4_probe.py`: the timing worlds, the size, the plays; play deadline PLAY_S), then on a deadline the finalise mode (the dataset,
# queries and reading from the rows played; the dataset verified there), the recompute. Last act: job.exit.
TYPE=$1 CREATED=$2
[ "$TYPE" = ccx33 ] || { echo "probe_job.sh is sized for a ccx33, got $TYPE"; exit 9; }
RDIR=/srv/research/tokenomics/runs/probe
W=/srv/research/tokenomics
C=__RUN_COMMIT__
O=$RDIR/probe
PLAY_S=5400  # 90 min of play inside the 15 stop (112.5 min of ccx33 life; the watchdog at 14.8, 111 min: setup ~7 + 90 + finalise and recompute ~10 leaves ~4 min)
mkdir -p $O; rm -f $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
fin(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'server_type': '$TYPE', 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
cd $W
python3 -c "import json,platform; m=[l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.lower().startswith('model name')][0]; json.dump({'cpu': m, 'server_type': '$TYPE', 'nproc': $N, 'arch': platform.machine()}, open('$RDIR/host.json','w'))"
stamp CHECK_START
SUITE_SERVER_TYPE=$TYPE bash scripts/suite/worker_check.sh $W > $RDIR/worker_check.log 2>&1 || fin 4 worker_check
stamp CHECK_END
cd $W/tokenomics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
stamp "RUN_START stop_s=$PLAY_S"
timeout --kill-after=60 $PLAY_S ../.venv/bin/python -u -m tokenomics.eval.gate_v4_probe --mode run --workers $N \
  --source-commit $C --dataset EXP-0186-gate-v4-probe --type $TYPE --out-dir $O > $RDIR/run.log 2>&1
rc=$?; stamp "RUN_END rc=$rc"
case $rc in
  0) ;;
  124|137) ../.venv/bin/python -u -m tokenomics.eval.gate_v4_probe --mode finalise --out-dir $O > $RDIR/finalise.log 2>&1
           stamp "FINALISE_END rc=$?";;
  2) ;;
  3) fin 3 size_no_run;;
  *) fin 8 run;;
esac
../.venv/bin/python -m tokenomics.eval.gate_v4_probe --mode recompute --out-dir $O > $RDIR/recompute.log 2>&1 || fin 10 recompute
stamp CHECKS_END
case $rc in 0) fin 0 done;; 2) fin 2 invalid;; *) fin 8 run_stop_finalised;; esac
