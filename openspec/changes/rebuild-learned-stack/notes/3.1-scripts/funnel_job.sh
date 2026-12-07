#!/bin/bash
# funnel_job.sh TYPE CREATED_EPOCH — the funnel-only re-run (the director, after the review): worker_check, host facts, then
# `rb_teacher_grid --mode funnel` on EXP-0159 attempt 3's T-hard world-episodes (its grid/ and extension/ copied to
# $RDIR/teacher by launch_funnel.sh): the chosen setting and R's member recorded per world, with the units clipped at
# encode and decode; each recorded play checked against attempt 3's grid row; under its stop (1.5 x 32 episodes x about
# 25 s = 1,200 CPU-s); then recompute (MATCH). Last act: job.exit.
TYPE=$1 CREATED=$2
RDIR=/srv/research/tokenomics/runs/rb31f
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
[ -f $O/grid/choice.json ] && [ -f $O/extension/extension.json ] || fin 5 inputs_missing
S=$(python3 -c "print(int(1.5 * max(1200 / $N, 120)))")
stamp "FUNNEL_START stop_s=$S"
timeout --kill-after=60 $S ../.venv/bin/python -u -m tokenomics.eval.rb_teacher_grid --mode funnel --out-dir $O \
  --source-commit $C --workers $N --t-subset hard:0.10 > $RDIR/funnel.log 2>&1
rc=$?; stamp "FUNNEL_END rc=$rc"
case $rc in 0) ;; 124|137) fin 8 funnel_stop;; *) fin 9 funnel;; esac
../.venv/bin/python -u -m tokenomics.eval.rb_teacher_grid --mode recompute --out-dir $O > $RDIR/recompute.log 2>&1 || fin 10 recompute_mismatch
stamp RECOMPUTE_END
fin 0 done
