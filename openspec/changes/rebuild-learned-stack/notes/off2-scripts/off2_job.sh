#!/bin/bash
# off2_job.sh TYPE CREATED_EPOCH STAGE3_BASE — measurement 59.2 (rebuild ruling 62; pre-registration
# rb_prereg_dagger_offline2_v1) on one dedicated worker: worker_check, host facts, then size (measured seconds, the fit
# ratio measured locally; stage 3, allowance in the code) -> run (its stop = sizes.json's stop_s): the inputs checked
# (exit 4 stops), rows 1 and 2, arm E, the closed loop recorded (dataset EXP-0164-loop). Last act: job.exit.
TYPE=$1 CREATED=$2 BASE=$3
RDIR=/srv/research/tokenomics/runs/rbo2
W=/srv/research/tokenomics
C=__RUN_COMMIT__
O=$RDIR/off2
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
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SERVER_TYPE=$TYPE
P=(../.venv/bin/python -u -m tokenomics.train.rb_dagger_offline2 --out-dir $O --records /srv/research/off2-in/off --dataset-dir /srv/research/off2-in/dataset)
"${P[@]}" --mode size --type $TYPE > $RDIR/size.log 2>&1
rc=$?; stamp "SIZE_END rc=$rc"
case $rc in 0) ;; 3) fin 3 size_no_run;; *) fin 7 size;; esac
S=$(python3 -c "import json; print(int(json.load(open('$O/sizes.json'))['stop_s']))")
stamp "RUN_START stop_s=$S"
timeout --kill-after=60 $S "${P[@]}" --mode run --workers $N --source-commit $C > $RDIR/run.log 2>&1
rc=$?; stamp "RUN_END rc=$rc"
case $rc in 0) fin 0 done;; 4) fin 4 checks_failed;; 124|137) fin 8 run_stop;; *) fin 8 run;; esac
