#!/bin/bash
# run_job.sh TYPE CREATED_EPOCH STAGE1_BASE — rebuild 1.3 attempt 3's run on the type its size rule chose (exit 11 on the
# timing worker: "the run moves there", as in 2.2). The timed directory `imit/` (timing.json, the timing-time sizes.json,
# the timing's records and teacher rows) is copied here first; nothing is timed again. STAGE1_BASE = stage 1's billed
# before this worker (8.56 + the timing worker's life). Then as job.sh after its size step:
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
A12=33.5 A42=39.5  # rulings 28, 33, 36: the allowances (the main run's stop fits 33.5 - billed, the 42 mode's 39.5 - billed)
rm -f $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
fin(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'server_type': '$TYPE', 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
billed(){ python3 -c "print(round($BASE + ($(date +%s) - $CREATED) * $N / 3600, 3))"; }
cd $W
python3 -c "import json,platform; m=[l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.lower().startswith('model name')][0]; json.dump({'cpu': m, 'server_type': '$TYPE', 'nproc': $N, 'arch': platform.machine()}, open('$RDIR/host_run.json','w'))"
stamp CHECK_START
SUITE_SERVER_TYPE=$TYPE bash scripts/suite/worker_check.sh $W > $RDIR/worker_check_run.log 2>&1 || fin 4 worker_check
stamp CHECK_END
cd $W/tokenomics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SERVER_TYPE=$TYPE
P=(../.venv/bin/python -u -m tokenomics.train.rb_imitation --valid $V --out-dir $O --source-commit $C)
[ -f $O/sizes_timing.json ] || cp $O/sizes.json $O/sizes_timing.json
B=$(billed); stamp "RESIZE_START billed=$B"
"${P[@]}" --mode size --billed-vcpu-h $B --allowance-vcpu-h $A12 > $RDIR/size.log 2>&1
SRC=$?; stamp "SIZE_END rc=$SRC"
[ $SRC = 0 ] || [ $SRC = 3 ] || fin 7 size
read WT RUN NCUT STOP_S <<< "$(python3 -c "import json; d=json.load(open('$O/sizes.json')); print(d['type'], int(d['run']), len(d['cuts']), d['stop_s'])")"
[ "$RUN" = 1 ] && [ "$NCUT" = 0 ] || fin 3 size_needs_the_superviser
[ "$WT" = "$TYPE" ] || fin 11 run_type_differs
stamp "RUN_START type=$WT stop_s=$STOP_S"
timeout --kill-after=60 $STOP_S "${P[@]}" --mode run --sizes $O/sizes.json > $RDIR/run.log 2>&1
RRC=$?; stamp "RUN_END rc=$RRC"
case $RRC in 0) ;; 5) fin 18 run_diverged;; 124|137) fin 8 run_stop;; *) fin 9 run;; esac  # 5: ruling 33's divergence stop, no monitor
../.venv/bin/python -u -m tokenomics.train.rb_imitation --mode recompute --out-dir $O > $RDIR/recompute.log 2>&1 || fin 10 recompute_mismatch
stamp RECOMPUTE_END
# ruling 27: the 42 monitor, the pinned second mode, on this worker right after the main run when its stop fits the 42
# allowance (39.5, ruling 36) less what is billed; it plays only the stacks whose 12 part reads faithful (none: exit 3 -> job.exit 15)
B=$(billed); stamp "SIZE42_START billed=$B"
"${P[@]}" --mode size42 --billed-vcpu-h $B --allowance-vcpu-h $A42 > $RDIR/size42.log 2>&1
S42=$?; stamp "SIZE42_END rc=$S42"
[ $S42 = 0 ] || fin 15 monitor42_not_started
STOP42=$(python3 -c "import json; print(json.load(open('$O/sizes42.json'))['stop_s'])")
stamp "MONITOR42_START stop_s=$STOP42"
timeout --kill-after=60 $STOP42 "${P[@]}" --mode monitor42 --workers $N > $RDIR/monitor42.log 2>&1
M42=$?; stamp "MONITOR42_END rc=$M42"
case $M42 in 0) ;; 124|137) fin 16 monitor42_stop;; *) fin 17 monitor42;; esac
../.venv/bin/python -u -m tokenomics.train.rb_imitation --mode recompute --out-dir $O > $RDIR/recompute42.log 2>&1 || fin 10 recompute_mismatch
stamp RECOMPUTE42_END
fin 0 done
