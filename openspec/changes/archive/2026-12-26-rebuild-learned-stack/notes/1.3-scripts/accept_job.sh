#!/bin/bash
# accept_job.sh TYPE CREATED_EPOCH STAGE1_BASE — rebuild ruling 38: the accept-head check on one dedicated worker
# (train/rb_accept_check.py): worker_check, host facts; its size (1.5 x the estimate from attempt 5's prices, the room
# = 40 - stage 1's billed; billed = STAGE1_BASE + this worker's life); the check under its stop (turn heads only on
# attempt 5's records, copied here by launch_accept.sh and checked by the samples digest; arms A / B; the line stated in
# the pre-registration; when it holds, B on V at 12, both replicates); then, for a stack reading faithful, the pinned
# 42 mode (rb_imitation --mode size42 / monitor42 on the check's directory, allowance 39.5, ruling 36); recompute.
# Exit steps: 4 the line does not hold (no monitor), 2 invalid / refused. Last act: job.exit.
TYPE=$1 CREATED=$2 BASE=$3
RDIR=/srv/research/tokenomics/runs/rb13a
W=/srv/research/tokenomics
C=__RUN_COMMIT__
V=$W/experiments/EXP-0156-rb-v-ceiling/artifacts/v_select/valid_worlds.json
S=/srv/research/tokenomics/runs/rb13a_src  # attempt 5's run directory, outside RDIR so the watchdog never pulls it back
O=$RDIR/check
A=40 A42=39.5  # ruling 38: the check fits stage 1's 40; ruling 36: the 42 mode 39.5
rm -f $RDIR/job.exit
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
P=(../.venv/bin/python -u -m tokenomics.train.rb_accept_check --src $S --valid $V --out-dir $O --source-commit $C --workers $N)
B=$(billed); stamp "SIZE_START billed=$B"
"${P[@]}" --mode size --billed-vcpu-h $B --allowance-vcpu-h $A > $RDIR/size.log 2>&1
SRC=$?; stamp "SIZE_END rc=$SRC"
[ $SRC = 0 ] || fin 3 size_needs_the_superviser
STOP_S=$(python3 -c "import json; print(json.load(open('$O/check_sizes.json'))['stop_s'])")
stamp "RUN_START stop_s=$STOP_S"
timeout --kill-after=60 $STOP_S "${P[@]}" --mode run > $RDIR/run.log 2>&1
RRC=$?; stamp "RUN_END rc=$RRC"
case $RRC in 0) ;; 4) fin 4 line_does_not_hold;; 124|137) fin 8 run_stop;; 2) fin 2 invalid;; *) fin 9 run;; esac
"${P[@]}" --mode recompute > $RDIR/recompute.log 2>&1 || fin 10 recompute_mismatch
stamp RECOMPUTE_END
R=(../.venv/bin/python -u -m tokenomics.train.rb_imitation --valid $V --out-dir $O --source-commit $C --workers $N)
B=$(billed); stamp "SIZE42_START billed=$B"
"${R[@]}" --mode size42 --billed-vcpu-h $B --allowance-vcpu-h $A42 > $RDIR/size42.log 2>&1
S42=$?; stamp "SIZE42_END rc=$S42"
# the director (2026-12-07): when size42 misses its room by a little the superviser may raise stage 1's share by up to 3
# from stage 3; the worker then waits up to 30 minutes for the raised allowance (a number written by the VM to
# $RDIR/allowance42) instead of ending, and re-sizes with it; no stack faithful at 12 (the log says so) ends at once
if [ $S42 = 3 ] && ! grep -q "no stack reads faithful" $RDIR/size42.log; then
  stamp "SIZE42_REFUSED waiting for allowance42"
  for i in $(seq 1 60); do [ -s $RDIR/allowance42 ] && break; sleep 30; done
  if [ -s $RDIR/allowance42 ]; then
    A42=$(cat $RDIR/allowance42); B=$(billed); stamp "SIZE42_START billed=$B allowance=$A42"
    "${R[@]}" --mode size42 --billed-vcpu-h $B --allowance-vcpu-h $A42 > $RDIR/size42.log 2>&1
    S42=$?; stamp "SIZE42_END rc=$S42"
  fi
fi
[ $S42 = 0 ] || fin 15 monitor42_not_started
STOP42=$(python3 -c "import json; print(json.load(open('$O/sizes42.json'))['stop_s'])")
stamp "MONITOR42_START stop_s=$STOP42"
timeout --kill-after=60 $STOP42 "${R[@]}" --mode monitor42 > $RDIR/monitor42.log 2>&1
M42=$?; stamp "MONITOR42_END rc=$M42"
case $M42 in 0) ;; 124|137) fin 16 monitor42_stop;; *) fin 17 monitor42;; esac
fin 0 done
