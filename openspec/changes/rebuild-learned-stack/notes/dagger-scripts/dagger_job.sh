#!/bin/bash
# dagger_job.sh TYPE CREATED_EPOCH STAGE3_BASE — DAgger stage 3b (rebuild ruling 54, plan C; pre-registration
# rb_prereg_dagger_v1) on one dedicated worker: worker_check, host facts, then timing (three world-episodes per class:
# rollouts with each driver, the base stack's monitor at 12 and 42; DIAGNOSTICS 61's x 1.5 from three) -> size (exit 3
# when the 8-epoch plan passes stage 3's room) -> run rounds 0-2 (its stop = sizes.json's stop_s; the records outside the
# pulled directory) -> round 3 only when the rule fired (its own stop, round3_stop_s; booked to the reserve, the stamps
# ROUND3_START / ROUND3_END) -> recompute (MATCH). Last act: job.exit.
TYPE=$1 CREATED=$2 BASE=$3
RDIR=/srv/research/tokenomics/runs/rbdg
RECS=/srv/research/tokenomics/runs/rbdg-records
W=/srv/research/tokenomics
C=__RUN_COMMIT__
O=$RDIR/run
mkdir -p $O $RECS; rm -f $RDIR/job.exit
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
P=(../.venv/bin/python -u -m tokenomics.train.rb_dagger --out-dir $O --workers $N)
timeout --kill-after=60 1800 "${P[@]}" --mode timing > $RDIR/timing.log 2>&1
rc=$?; stamp "TIMING_END rc=$rc"
[ $rc = 0 ] || fin 6 timing
B=$(python3 -c "import time; print(round($BASE + (time.time() - $CREATED) / 3600 * $N, 3))")
"${P[@]}" --mode size --billed-vcpu-h $B > $RDIR/size.log 2>&1
rc=$?; stamp "SIZE_END rc=$rc billed=$B"
case $rc in 0) ;; 3) fin 3 size_no_run;; *) fin 7 size;; esac
S=$(python3 -c "import json; print(int(json.load(open('$O/sizes.json'))['stop_s']))")
stamp "RUN_START stop_s=$S"
timeout --kill-after=60 $S "${P[@]}" --mode run --source-commit $C --records-dir $RECS > $RDIR/run.log 2>&1
rc=$?; stamp "RUN_END rc=$rc"
case $rc in 0) ;; 124|137) fin 8 run_stop;; 2) fin 2 refused;; *) fin 8 run;; esac
# round 3 (ruling 54): only when the pinned closure rule fired; its own stop; its worker time booked to the reserve
R3=$(python3 -c "import json; r=json.load(open('$O/reading.json')).get('round3') or {}; print(1 if r.get('pending') else 0)")
if [ "$R3" = 1 ]; then
  S3=$(python3 -c "import json; print(int(json.load(open('$O/sizes.json'))['round3_stop_s']))")
  stamp "ROUND3_START stop_s=$S3"
  timeout --kill-after=60 $S3 "${P[@]}" --mode run --round3 --source-commit $C --records-dir $RECS > $RDIR/round3.log 2>&1
  rc=$?; stamp "ROUND3_END rc=$rc"
  case $rc in 0) ;; 124|137) fin 9 round3_stop;; *) fin 9 round3;; esac
fi
"${P[@]}" --mode recompute > $RDIR/recompute.log 2>&1 || fin 10 recompute_mismatch
stamp RECOMPUTE_END
fin 0 done
