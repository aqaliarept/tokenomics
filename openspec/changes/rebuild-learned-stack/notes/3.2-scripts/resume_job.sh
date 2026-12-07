#!/bin/bash
# resume_job.sh TYPE CREATED_EPOCH STOP_S — the teacher read's resume (EXP-0160; DIAGNOSTICS 61; the superviser's (a),
# 2026-12-07): worker_check at the run's own commit, then `--mode run` on the pulled out-dir with the same sizes.json
# (its sha is a run.json pin; every pin unchanged, so only the jobs without a row play: 34 at 42 producers), stop STOP_S
# from the run's recorded class maxima (1.5 x 2,703 s on 2 workers), then recompute (MATCH). Last act: job.exit.
TYPE=$1 CREATED=$2 STOP=$3
RDIR=/srv/research/tokenomics/runs/rb32
W=/srv/research/tokenomics
C=__RUN_COMMIT__
O=$RDIR/read
rm -f $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
fin(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'server_type': '$TYPE', 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
cd $W
stamp RESUME_CHECK_START
SUITE_SERVER_TYPE=$TYPE bash scripts/suite/worker_check.sh $W > $RDIR/worker_check_resume.log 2>&1 || fin 4 worker_check
stamp RESUME_CHECK_END
cd $W/tokenomics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SERVER_TYPE=$TYPE
[ -f $O/run.json ] && [ -f $O/sizes.json ] && [ -f $O/rows.jsonl ] || fin 5 inputs
stamp "RESUME_START stop_s=$STOP"
timeout --kill-after=60 $STOP ../.venv/bin/python -u -m tokenomics.eval.rb_teacher_read --out-dir $O --mode run \
  --sizes $O/sizes.json --source-commit $C > $RDIR/resume.log 2>&1
rc=$?; stamp "RESUME_END rc=$rc"
case $rc in 0) ;; 124|137) fin 8 run_stop;; 2) fin 2 invalid;; *) fin 8 run;; esac
../.venv/bin/python -u -m tokenomics.eval.rb_teacher_read --out-dir $O --mode recompute > $RDIR/recompute.log 2>&1 || fin 10 recompute_mismatch
stamp RECOMPUTE_END
fin 0 done
