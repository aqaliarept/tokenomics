#!/bin/bash
# invest2_job.sh TYPE CREATED_EPOCH — EXP-0162 attempt 2 (rebuild ruling 50) on one dedicated worker: worker_check, host
# facts, then the grid driver's `invest2` mode on EXP-0159 attempt 4's grid (its grid/ and extension/ copied by
# launch_invest2.sh; `headroom`): on every T world-episode the present teacher (replayed, equal to its grid row) and
# `invest:utilg` (`util` with the restoration floor), on T-hard also `invest:pathg`; the reading `invest2_read`, pinned
# in the code. Stop 1.5 x the estimate of 4,861 CPU-s (DIAGNOSTICS 61: every class timed on three or more world-episodes
# in EXP-0162 attempt 1, priced at its largest x 1.5: the present teacher 83 x 18.45 s, utilg 83 x 33.75 s, pathg
# 16 x 33.0 s). Then recompute (MATCH). Last act: job.exit.
TYPE=$1 CREATED=$2
RDIR=/srv/research/tokenomics/runs/rbb2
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
[ -f $O/grid/choice.json ] && [ -f $O/grid/spec.json ] && [ -f $O/extension/extension.json ] && [ ! -d $O/invest2 ] || fin 5 inputs
S=$(python3 -c "print(int(1.5 * max(4861 / $N, 120)))")
stamp "INVEST2_START stop_s=$S"
timeout --kill-after=60 $S ../.venv/bin/python -u -m tokenomics.eval.rb_teacher_grid --out-dir $O --source-commit $C \
  --workers $N --replenish-bound headroom --mode invest2 > $RDIR/invest2.log 2>&1
rc=$?; stamp "INVEST2_END rc=$rc"
case $rc in 0) ;; 124|137) fin 6 invest2_stop;; *) fin 7 invest2;; esac
../.venv/bin/python -u -m tokenomics.eval.rb_teacher_grid --mode recompute --out-dir $O > $RDIR/recompute.log 2>&1 || fin 10 recompute_mismatch
stamp RECOMPUTE_END
fin 0 done
