#!/bin/bash
# cap_job.sh TYPE CREATED_EPOCH — on one dedicated worker (rebuild ruling 44: one worker for both): the upgrade refusal
# check (ruling 43; eval/upgrade_cap_check.py, its decision rule pinned in the driver's text: 96 jobs, the variant
# k5_rf3x_nocap and the four present members x both orderers on attempt 4's 16 T-hard world-episodes under headroom;
# stop 1,800 s, about 3 x the estimate; recompute MATCH), then the slot timing play (ruling 41 item 2;
# eval/accept_slots_timing.py: the largest bid / reservation / pending lists at 12 and 42 under today's slots; stop
# 2,700 s, about 3 x the estimate). worker_check first; a step's failure ends the job. Last act: job.exit.
TYPE=$1 CREATED=$2
RDIR=/srv/research/tokenomics/runs/rb43
W=/srv/research/tokenomics
C=__RUN_COMMIT__
O=$RDIR/check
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
P=(../.venv/bin/python -u -m tokenomics.eval.upgrade_cap_check --out-dir $O)
stamp RUN_START
timeout --kill-after=60 1800 "${P[@]}" --mode run --workers $N --source-commit $C > $RDIR/run.log 2>&1
rc=$?; stamp "RUN_END rc=$rc"
case $rc in 0) ;; 124|137) fin 8 run_stop;; 2) fin 2 invalid;; *) fin 8 run;; esac
"${P[@]}" --mode recompute > $RDIR/recompute.log 2>&1 || fin 10 recompute_mismatch
stamp RECOMPUTE_END
stamp SLOTS_START
timeout --kill-after=60 2700 ../.venv/bin/python -u -m tokenomics.eval.accept_slots_timing --out-dir $RDIR/slots \
  --workers $N --source-commit $C > $RDIR/slots.log 2>&1
rc=$?; stamp "SLOTS_END rc=$rc"
case $rc in 0) ;; 124|137) fin 18 slots_stop;; *) fin 19 slots;; esac
fin 0 done
