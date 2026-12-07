#!/bin/bash
# read_job.sh TYPE CREATED_EPOCH STAGE3_BASE ALLOWANCE — the teacher read (rebuild-learned-stack 3.2; rulings 39, 41; pre-registration
# rb_prereg_teacher_v1 274187a6) on one dedicated worker: worker_check, host facts, then timing (one world-episode per
# (size, part), every arm and member, under load; stop 4,800 s: eight 42-producer teacher jobs on 2 vCPU) -> size (billed = STAGE3_BASE + this worker's life so
# far; allowance = STAGE3_BASE + the watchdog's stop (the superviser, 2026-12-07: guard 8, watchdog 7.8), so the
# size step refuses when its stop plus this worker's life would pass the watchdog; exit 3 = no run) -> run (its stop = sizes.json's stop_s, 1.5 x the
# estimate's wall) -> recompute (MATCH). A step's failure ends the job. Last act: job.exit.
TYPE=$1 CREATED=$2 BASE=$3 ALLOW=$4
RDIR=/srv/research/tokenomics/runs/rb32
W=/srv/research/tokenomics
C=__RUN_COMMIT__
O=$RDIR/read
mkdir -p $O; rm -f $RDIR/job.exit
N=$(nproc)
case $TYPE in ccx13) V=2;; ccx23) V=4;; ccx33) V=8;; ccx43) V=16;; ccx53) V=32;; ccx63) V=48;; *) V=0;; esac
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
fin(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'server_type': '$TYPE', 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
cd $W
python3 -c "import json,platform; m=[l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.lower().startswith('model name')][0]; json.dump({'cpu': m, 'server_type': '$TYPE', 'nproc': $N, 'arch': platform.machine()}, open('$RDIR/host.json','w'))"
stamp CHECK_START
SUITE_SERVER_TYPE=$TYPE bash scripts/suite/worker_check.sh $W > $RDIR/worker_check.log 2>&1 || fin 4 worker_check
stamp CHECK_END
cd $W/tokenomics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SERVER_TYPE=$TYPE
P=(../.venv/bin/python -u -m tokenomics.eval.rb_teacher_read --out-dir $O)
stamp TIMING_START
timeout --kill-after=60 4800 "${P[@]}" --mode timing --workers $N --source-commit $C > $RDIR/timing.log 2>&1
rc=$?; stamp "TIMING_END rc=$rc"
case $rc in 0) ;; 124|137) fin 6 timing_stop;; *) fin 6 timing;; esac
B=$(python3 -c "import time; print(round($BASE + (time.time() - $CREATED) / 3600 * $V, 3))")
"${P[@]}" --mode size --billed-vcpu-h $B --allowance-vcpu-h $ALLOW > $RDIR/size.log 2>&1
rc=$?; stamp "SIZE_END rc=$rc billed=$B"
case $rc in 0) ;; 3) fin 3 size_no_run;; *) fin 7 size;; esac
# the plan must be for this host's type: a cheaper type within the width would run here at this type's billing
T=$(python3 -c "import json; print(json.load(open('$O/sizes.json'))['type'])")
[ "$T" = "$TYPE" ] || fin 9 "type_mismatch_$T"
S=$(python3 -c "import json; print(int(json.load(open('$O/sizes.json'))['stop_s']))")
stamp "RUN_START stop_s=$S"
timeout --kill-after=60 $S "${P[@]}" --mode run --sizes $O/sizes.json --source-commit $C > $RDIR/run.log 2>&1
rc=$?; stamp "RUN_END rc=$rc"
case $rc in 0) ;; 124|137) fin 8 run_stop;; 2) fin 2 invalid;; *) fin 8 run;; esac
"${P[@]}" --mode recompute > $RDIR/recompute.log 2>&1 || fin 10 recompute_mismatch
stamp RECOMPUTE_END
fin 0 done
