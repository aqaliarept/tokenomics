#!/bin/bash
# job.sh TYPE CREATED_EPOCH T_SUBSET — rebuild 3.1's T runs (rulings 23, 24; notes/3.1.md R6) on one dedicated worker: worker_check,
# host facts, then (T_SUBSET hard-r10) T-hard's selection (r10 on T's 48 ws_loaded 12 draws, the extension if < 12;
# exit 3 below the floor of 8: stop and report) -> grid (8 combinations + R on every 12-producer T world and the extension;
# the choice on T-hard) -> swap (the 8 cells with the
# chosen combination) -> timing (42 producers, two T world-episodes, 5 arms), each under its stop (1.5 x the phase's
# estimate from the VM's seconds per episode, notes/3.1.md R5), then recompute (MATCH). A phase's failure ends the
# job (exit code names it). Last act: job.exit.
TYPE=$1 CREATED=$2 SUBSET=$3
RDIR=/srv/research/tokenomics/runs/rb31
W=/srv/research/tokenomics
C=__RUN_COMMIT__
O=$RDIR/teacher
mkdir -p $RDIR; rm -f $RDIR/job.exit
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
P=(../.venv/bin/python -u -m tokenomics.eval.rb_teacher_grid --out-dir $O --source-commit $C --workers $N --t-subset $SUBSET)
# stops: CPU-s estimates / N workers, x 1.5 (VM seconds per episode, notes/3.1.md R5): T-hard's selection at most
# (48 + 192) candidates x 12 plays x ~3.3 s = 9,600; grid 7,400 x (72 + 16) / 72 = 9,050 (16 extension worlds at most);
# swap 4,600; timing 2,600 with a 400 s longest job
HSTOP=$(python3 -c "print(int(1.5 * max(9600 / $N, 60)))")
GSTOP=$(python3 -c "print(int(1.5 * max(9050 / $N, 60)))"); SSTOP=$(python3 -c "print(int(1.5 * max(4600 / $N, 60)))")
TSTOP=$(python3 -c "print(int(1.5 * max(2600 / $N, 400)))")
if [ "$SUBSET" = hard-r10 ]; then
  stamp "SELECT_HARD_START stop_s=$HSTOP"
  timeout --kill-after=60 $HSTOP "${P[@]}" --mode select-hard > $RDIR/select-hard.log 2>&1
  rc=$?; stamp "SELECT_HARD_END rc=$rc"
  case $rc in 0) ;; 3) fin 3 t_hard_below_floor;; 124|137) fin 5 select-hard_stop;; *) fin 5 select-hard;; esac
fi
for ph in grid:$GSTOP:6 swap:$SSTOP:7 timing:$TSTOP:8; do
  IFS=: read m s code <<< "$ph"
  stamp "${m^^}_START stop_s=$s"
  timeout --kill-after=60 $s "${P[@]}" --mode $m  # swap reads the grid's kept worlds; every spec records the subset > $RDIR/$m.log 2>&1
  rc=$?; stamp "${m^^}_END rc=$rc"
  case $rc in 0) ;; 124|137) fin $code ${m}_stop;; *) fin $code $m;; esac
done
../.venv/bin/python -u -m tokenomics.eval.rb_teacher_grid --mode recompute --out-dir $O > $RDIR/recompute.log 2>&1 || fin 10 recompute_mismatch
stamp RECOMPUTE_END
fin 0 done
