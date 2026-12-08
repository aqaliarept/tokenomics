#!/bin/bash
# lprobe_job.sh TYPE CREATED_EPOCH STOP_S — EXP-0169's level probe (rebuild ruling 67 and the director's additions):
# worker_check, host facts, then `train/rb_level_probe.py` (the arms own / swap / reactive on the gate's four worlds,
# the probe with the labeller on the recorded gate episodes of calm-007 / calm-082, the offline readings) under an
# in-run stop. Inputs (outside git) copied to /root/rblp/inputs by the launch. Last act: job.exit.
TYPE=$1 CREATED=$2 STOP=$3
RDIR=/srv/research/tokenomics/runs/rblp
W=/srv/research/tokenomics
C=__RUN_COMMIT__
IN=/root/rblp/inputs
O=$RDIR/read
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
stamp "RUN_START stop_s=$STOP"
timeout --kill-after=60 $STOP ../.venv/bin/python -u -m tokenomics.train.rb_level_probe --dataset $IN/dataset \
  --records-dir $IN/records --models-dir $W/experiments/EXP-0169-rb-dagger-level/artifacts/run/read/models \
  --plays-dir $W/experiments/EXP-0169-rb-dagger-level/artifacts/run/read/plays --workers $N --source-commit $C \
  --out $O > $RDIR/run.log 2>&1
rc=$?; stamp "RUN_END rc=$rc"
case $rc in 0) fin 0 done;; 2) fin 2 invalid;; 124|137) fin 8 run_stop;; *) fin 8 run;; esac
