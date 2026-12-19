#!/bin/bash
# heavy_job.sh TYPE CREATED_EPOCH — add-gate-v4 task 7.2 (notes/7.2.md, frozen): on one ccx33, worker_check, host facts,
# the corner read (`eval/gate_v4_heavy.py`: the timing worlds, the slot check, the size, the plays, the labeller), then on
# a stop the finalise mode (the dataset, the queries and the reading from the rows played; `undefined` when a world is
# unfinished), the recompute. Last act: job.exit.
# The stop: once the driver has written sizes.json, the play is stopped when the worker's life reaches 1.5 x the run's
# own estimate (`stop_vcpu_h`) less its tail (`tail_s`, the figure the estimate used); PLAY_S caps it inside the
# guard of 30. The VM's guard and watchdog are lowered to the same stop by lower_stop.sh.
TYPE=$1 CREATED=$2
[ "$TYPE" = ccx33 ] || { echo "heavy_job.sh is sized for a ccx33, got $TYPE"; exit 9; }
RDIR=/srv/research/tokenomics/runs/heavy
W=/srv/research/tokenomics
C=__RUN_COMMIT__
O=$RDIR/heavy
V=8
PLAY_S=11700  # the guard 30 = 225 min of ccx33 life; the watchdog at 29.8 (223.5 min): setup ~7 + 195 + tail 20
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
stamp "RUN_START cap_s=$PLAY_S"
timeout --kill-after=60 $PLAY_S ../.venv/bin/python -u -m tokenomics.eval.gate_v4_heavy --mode run --workers $N \
  --source-commit $C --dataset EXP-0187-gate-v4-heavy --type $TYPE --out-dir $O > $RDIR/run.log 2>&1 &
PID=$!
(
  while [ ! -f $O/sizes.json ] && kill -0 $PID 2>/dev/null; do sleep 10; done
  [ -f $O/sizes.json ] || exit 0
  S=$(python3 -c "import json; print(json.load(open('$O/sizes.json'))['stop_vcpu_h'])")
  T=$(python3 -c "import json; print(json.load(open('$O/sizes.json'))['tail_s'])")
  DL=$(python3 -c "print(int($CREATED + $S * 3600 / $V - $T))")
  stamp "STOP_AT $DL stop_vcpu_h=$S tail_s=$T"
  while kill -0 $PID 2>/dev/null; do
    if [ "$(date +%s)" -ge "$DL" ]; then stamp STOP; kill -TERM $PID; sleep 60; kill -KILL $PID 2>/dev/null; exit 0; fi
    sleep 10
  done
) &
wait $PID
rc=$?; stamp "RUN_END rc=$rc"
case $rc in
  0) ;;
  124|137|143) ../.venv/bin/python -u -m tokenomics.eval.gate_v4_heavy --mode finalise --out-dir $O > $RDIR/finalise.log 2>&1
           frc=$?; stamp "FINALISE_END rc=$frc";;
  2) ;;
  3) fin 3 size_no_run;;
  *) fin 8 run;;
esac
../.venv/bin/python -m tokenomics.eval.gate_v4_heavy --mode recompute --out-dir $O > $RDIR/recompute.log 2>&1 || fin 10 recompute
stamp CHECKS_END
case $rc in 0) fin 0 done;; 2) fin 2 invalid;; *) fin 8 run_stop_finalised;; esac
