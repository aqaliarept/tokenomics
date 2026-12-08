#!/bin/bash
# dgoff_job.sh TYPE CREATED_EPOCH STAGE3_BASE — EXP-0164's offline measurement (rebuild ruling 59 as amended;
# pre-registration rb_prereg_dagger_offline_v1) on one dedicated worker: worker_check, host facts, then size (EXP-0164's
# timed classes x 1.5, the serial phase at its measured 600 s + ~60 s of event conversion, x 1.5; stage 3, allowance in the code) -> run (its stop =
# sizes.json's stop_s): regenerate rounds 0-2 and the V states, the checks (exit 4 stops: nothing is read), the
# measurement; every rollout's events recorded (dataset EXP-0164-regen). The run directory (records and dataset
# included) is pulled outside git. Last act: job.exit.
TYPE=$1 CREATED=$2 BASE=$3 RESUME=${4:-}
RDIR=/srv/research/tokenomics/runs/rbdo
W=/srv/research/tokenomics
C=__RUN_COMMIT__
O=$RDIR/off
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
P=(../.venv/bin/python -u -m tokenomics.train.rb_dagger_offline --out-dir $O)
"${P[@]}" --mode size --type $TYPE --serial-s 660 > $RDIR/size.log 2>&1
rc=$?; stamp "SIZE_END rc=$rc"
case $rc in 0) ;; 3) fin 3 size_no_run;; *) fin 7 size;; esac
S=$(python3 -c "import json; print(int(json.load(open('$O/sizes.json'))['stop_s']))")
stamp "RUN_START stop_s=$S"
timeout --kill-after=60 $S "${P[@]}" --mode run --workers $N --source-commit $C ${RESUME:+--resume} > $RDIR/run.log 2>&1
rc=$?; stamp "RUN_END rc=$rc"
case $rc in 0) fin 0 done;; 4) fin 4 checks_failed;; 124|137) fin 8 run_stop;; *) fin 8 run;; esac
