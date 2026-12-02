#!/bin/bash
# job.sh TYPE CREATED_EPOCH STAGE1_BILLED — rebuild 1.3 (the imitation of both k5_rf5x stacks) on one dedicated worker,
# under ruling 20's rules (applied to stage 1 by 01703984): worker_check, host facts, the timing (one job per class
# under the worker's full load), the size (billed = stage 1's spend so far + this worker's life), then the run only
# when the size rule picks this worker's type and cuts nothing (the superviser: an estimate that does not fit stage 1's
# remainder comes to him before anything is cut), under its sized stop; recompute (MATCH). Last act: job.exit.
TYPE=$1 CREATED=$2 BASE=$3
RDIR=/srv/research/tokenomics/runs/rb13
W=/srv/research/tokenomics
C=__RUN_COMMIT__
V=$W/experiments/EXP-0156-rb-v-ceiling/artifacts/v_select/valid_worlds.json
O=$RDIR/imit
mkdir -p $RDIR; rm -f $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
fin(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'server_type': '$TYPE', 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
billed(){ python3 -c "print(round($BASE + ($(date +%s) - $CREATED) * $N / 3600, 3))"; }
cd $W
python3 -c "import json,platform; m=[l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.lower().startswith('model name')][0]; json.dump({'cpu': m, 'server_type': '$TYPE', 'nproc': $N, 'arch': platform.machine()}, open('$RDIR/host.json','w'))"
stamp CHECK_START
SUITE_SERVER_TYPE=$TYPE bash scripts/suite/worker_check.sh $W > $RDIR/worker_check.log 2>&1 || fin 4 worker_check
stamp CHECK_END
cd $W/tokenomics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SERVER_TYPE=$TYPE
P=(../.venv/bin/python -u -m tokenomics.train.rb_imitation --valid $V --out-dir $O --source-commit $C)
stamp TIMING_START
"${P[@]}" --mode timing --workers $N > $RDIR/timing.log 2>&1 || fin 6 timing
B=$(billed); stamp "TIMING_END billed=$B"
"${P[@]}" --mode size --billed-vcpu-h $B > $RDIR/size.log 2>&1
SRC=$?; stamp "SIZE_END rc=$SRC"
[ $SRC = 0 ] || [ $SRC = 3 ] || fin 7 size
read WT RUN NCUT STOP_S <<< "$(python3 -c "import json; d=json.load(open('$O/sizes.json')); print(d['type'], int(d['run']), len(d['cuts']), d['stop_s'])")"
[ "$RUN" = 1 ] && [ "$NCUT" = 0 ] || fin 3 size_needs_the_superviser
[ "$WT" = "$TYPE" ] || fin 11 run_type_differs
stamp "RUN_START type=$WT stop_s=$STOP_S"
timeout --kill-after=60 $STOP_S "${P[@]}" --mode run --sizes $O/sizes.json > $RDIR/run.log 2>&1
RRC=$?; stamp "RUN_END rc=$RRC"
case $RRC in 0) ;; 124|137) fin 8 run_stop;; *) fin 9 run;; esac
../.venv/bin/python -u -m tokenomics.train.rb_imitation --mode recompute --out-dir $O > $RDIR/recompute.log 2>&1 || fin 10 recompute_mismatch
stamp RECOMPUTE_END
fin 0 done
