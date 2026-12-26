#!/bin/bash
# attempt4_job.sh TYPE CREATED_EPOCH — EXP-0159 attempt 4 (rebuild ruling 37: `max_replenish` removed as an action
# limit; every job under the `headroom` replenishment bound, ADR-0074) on one dedicated worker: worker_check, host facts,
# then grid (the four reference members, k5_rf5x and k5_rf5x_nocap x makeable_split and x MWWk, on every 12-producer T
# world and on the locked extension's kept worlds copied from attempt 2 by launch_attempt4.sh; T-hard = hard:0.10 by the
# capped member, as locked; the 8 combinations everywhere, the choice on T-hard by ruling 34's tie rule; the capped
# members' rows checked equal to attempt 3's, ruling 37's neutrality sample) -> funnel (the chosen setting and R's
# member recorded, per T-hard world) -> future (rb_teacher_future at H 5 and R's capped member observed for C_buy's
# purchases: ADR-0074's K check; the ceiling's chain rows stand), each under its stop (1.5 x the phase's estimate from
# attempt 3's seconds per episode: grid 8,300 CPU-s with the uncapped members, funnel 400, future 800), then recompute
# (MATCH). No swap. A phase's failure ends the job. Last act: job.exit.
TYPE=$1 CREATED=$2
RDIR=/srv/research/tokenomics/runs/rb31a4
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
REF=$W/experiments/EXP-0159-rb-teacher-grid/artifacts/attempt-3/teacher/grid/rows.jsonl  # ruling 37's neutrality sample
[ -f $REF ] && ! head -c 40 $REF | grep -q git-lfs || fin 5 inputs
P=(../.venv/bin/python -u -m tokenomics.eval.rb_teacher_grid --out-dir $O --source-commit $C --workers $N --t-subset hard:0.10
   --replenish-bound headroom)
for ph in grid:8300:6 funnel:400:11 future:800:12; do
  IFS=: read m est code <<< "$ph"
  s=$(python3 -c "print(int(1.5 * max($est / $N, 120)))")
  X=(); [ $m = grid ] && X=(--neutral-ref $REF)
  stamp "${m^^}_START stop_s=$s"
  timeout --kill-after=60 $s "${P[@]}" --mode $m "${X[@]}" > $RDIR/$m.log 2>&1
  rc=$?; stamp "${m^^}_END rc=$rc"
  case $rc in 0) ;; 4) fin 14 too_few_hard;; 124|137) fin $code ${m}_stop;; *) fin $code $m;; esac
done
../.venv/bin/python -u -m tokenomics.eval.rb_teacher_grid --mode recompute --out-dir $O > $RDIR/recompute.log 2>&1 || fin 10 recompute_mismatch
stamp RECOMPUTE_END
fin 0 done
