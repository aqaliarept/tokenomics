#!/bin/bash
# start_job.sh TYPE CREATED_EPOCH — EXP-0184, the start check (rebuild ruling 84; rb_prereg_start_check_v1; events
# recorded to $O/events) on one ccx23: worker_check, host facts, size (refused above 2.5), run (play deadline PLAY_S;
# on it the finalise mode writes the dataset, queries and reading from the rows played), recompute (MATCH). EXP-0179's
# dataset copied to the same absolute path by the launch. Last act: job.exit.
TYPE=$1 CREATED=$2
[ "$TYPE" = ccx23 ] || { echo "start_job.sh is sized for a ccx23, got $TYPE"; exit 9; }
RDIR=/srv/research/tokenomics/runs/start
W=/srv/research/tokenomics
C=__RUN_COMMIT__
O=$RDIR/read
PLAY_S=2100  # 35 min of play (the size: 26 min with its 1.1 margin) inside the 3.25 stop (48.75 min of ccx23 life; the watchdog at 3.05, 45.75 min: setup ~4 + 35 + finalise and recompute ~2.5 leaves ~4 min)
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
P=(../.venv/bin/python -u -m tokenomics.eval.rb_start_check --out-dir $O)
"${P[@]}" --mode size --type $TYPE > $RDIR/size.log 2>&1
rc=$?; stamp "SIZE_END rc=$rc"
case $rc in 0) ;; 3) fin 3 size_no_run;; *) fin 7 size;; esac
stamp "RUN_START stop_s=$PLAY_S"
timeout --kill-after=60 $PLAY_S "${P[@]}" --mode run --workers $N --source-commit $C > $RDIR/run.log 2>&1
rc=$?; stamp "RUN_END rc=$rc"
case $rc in
  0) ;;
  124|137) "${P[@]}" --mode finalise --source-commit $C > $RDIR/finalise.log 2>&1; stamp "FINALISE_END rc=$?";;
  2) fin 2 run_invalid_or_refused;;
  *) fin 8 run;;
esac
"${P[@]}" --mode recompute > $RDIR/recompute.log 2>&1 || fin 10 recompute_mismatch
stamp RECOMPUTE_END
fin 0 done
