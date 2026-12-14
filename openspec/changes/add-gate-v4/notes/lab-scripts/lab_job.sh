#!/bin/bash
# lab_job.sh TYPE CREATED_EPOCH — add-gate-v4 task 3.4 (notes/3.4.md, frozen): on one ccx23, worker_check, host facts,
# the labeller run (`eval/gate_v4_labeller.py`; play deadline PLAY_S), then on a deadline the finalise mode (the dataset,
# queries and reading from the rows played), the recompute and the dataset verified. Last act: job.exit.
TYPE=$1 CREATED=$2
[ "$TYPE" = ccx23 ] || { echo "lab_job.sh is sized for a ccx23, got $TYPE"; exit 9; }
RDIR=/srv/research/tokenomics/runs/lab
W=/srv/research/tokenomics
C=__RUN_COMMIT__
O=$RDIR/labeller
PLAY_S=4500  # 75 min of play inside the 5.96 vCPU-h stop (89 min of ccx23 life with setup)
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
timeout --kill-after=60 $PLAY_S ../.venv/bin/python -u -m tokenomics.eval.gate_v4_labeller --mode run --workers $N \
  --source-commit $C --dataset EXP-0182-gate-v4-labeller --out-dir $O > $RDIR/run.log 2>&1
rc=$?; stamp "RUN_END rc=$rc"
case $rc in
  0) ;;
  124|137) ../.venv/bin/python -u -m tokenomics.eval.gate_v4_labeller --mode finalise --out-dir $O > $RDIR/finalise.log 2>&1
           stamp "FINALISE_END rc=$?";;
  2) ;;
  *) fin 8 run;;
esac
../.venv/bin/python -m tokenomics.eval.gate_v4_labeller --mode recompute --out-dir $O > $RDIR/recompute.log 2>&1 || fin 10 recompute
../.venv/bin/python -m tokenomics.eval.events verify --dataset $O/events/dataset --manifest $O/events/manifest.json \
  > $RDIR/verify.log 2>&1 || fin 10 dataset_verify
stamp CHECKS_END
case $rc in 0) fin 0 done;; 2) fin 2 invalid;; *) fin 8 run_stop_finalised;; esac
