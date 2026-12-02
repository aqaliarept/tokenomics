#!/bin/bash
# attempt3_job.sh TYPE CREATED_EPOCH — EXP-0159 attempt 3 (rebuild ruling 30: the planner's investment fix, one replay
# on T) on one dedicated worker: worker_check, host facts, then grid (R on every 12-producer T world and on the locked
# extension's kept worlds, copied from attempt 2 by launch_attempt3.sh; T-hard = hard:0.10 over both, no extension
# search; the 8 combinations on every world, the choice on T-hard by ruling 29's tie rule) -> swap (the 8 cells on
# T-hard with the chosen combination) -> funnel (ruling 31.2: the chosen setting and R's member recorded, per world)
# -> ceiling (rb_teacher_future at H 5, 8, 16 and 32, H 32 dropped above 10 min on its timed episode, ruling 31.1;
# R's member's chain on T-hard),
# each under its stop (1.5 x the phase's estimate from attempt 2's seconds per episode: grid 7,700 CPU-s, swap 1,300,
# funnel 400, ceiling 4,600 with H 16 and H 32), then recompute (MATCH). No 42 timing. A phase's failure ends the job. Last act: job.exit.
TYPE=$1 CREATED=$2
RDIR=/srv/research/tokenomics/runs/rb31a3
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
[ -f $O/extension/extension.json ] && [ -f $O/extension/extension_lock.json ] && [ ! -d $O/grid ] || fin 5 inputs
P=(../.venv/bin/python -u -m tokenomics.eval.rb_teacher_grid --out-dir $O --source-commit $C --workers $N --t-subset hard:0.10)
for ph in grid:7700:6 swap:1300:7 funnel:400:11 ceiling:4600:8; do
  IFS=: read m est code <<< "$ph"
  s=$(python3 -c "print(int(1.5 * max($est / $N, 120)))")
  stamp "${m^^}_START stop_s=$s"
  timeout --kill-after=60 $s "${P[@]}" --mode $m > $RDIR/$m.log 2>&1
  rc=$?; stamp "${m^^}_END rc=$rc"
  case $rc in 0) ;; 4) fin 14 too_few_hard;; 124|137) fin $code ${m}_stop;; *) fin $code $m;; esac
done
../.venv/bin/python -u -m tokenomics.eval.rb_teacher_grid --mode recompute --out-dir $O > $RDIR/recompute.log 2>&1 || fin 10 recompute_mismatch
stamp RECOMPUTE_END
fin 0 done
