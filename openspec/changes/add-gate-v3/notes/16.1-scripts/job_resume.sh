#!/bin/bash
# job_resume.sh STOP_S — add-gate-v3 16.1, the resume (the Supervisor, 2026-12-01): the first worker's run stopped at
# 611 / 768 rows (job.exit 7, the stop underpriced). Same commit, the pulled run/ directory staged back as RDIR/run; the
# driver resumes the remaining jobs under STOP_S (1.5 x the remaining jobs priced from the 611 rows' packed throughput);
# then a resume on the finished directory compared by sha256. No suite (it passed on this commit on x86 today).
# Last act: RDIR/resume.exit.
STOP_S=$1
RDIR=/srv/research/tokenomics/runs/gv161b
W=/srv/research/tokenomics
C=__RUN_COMMIT__
rm -f $RDIR/resume.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps.resume; }
finish(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'resume.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'run_rc': ${RRC:-None}, 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'resume.exit'))"; exit 0; }
cd $W/tokenomics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN=(../.venv/bin/python -u -m tokenomics.eval.expansion_diagnostic --workers $N --source-commit $C --out-dir $RDIR/run)
stamp "RUN_START stop_s=$STOP_S rows_before=$(($(wc -l < $RDIR/run/episodes.csv) - 1))"
timeout --kill-after=60 $STOP_S "${RUN[@]}" > $RDIR/run_resume.log 2>&1
RRC=$?
stamp "RUN_END rc=$RRC"
case $RRC in 0) ;; 124|137) finish 7 run_stop;; *) finish 8 run;; esac
shas(){ (cd $RDIR/run && find . -type f -not -name spec.json -not -name run.exit | LC_ALL=C sort | xargs -d '\n' sha256sum); }
shas > $RDIR/run.before.sha
timeout 600 "${RUN[@]}" > $RDIR/resume_check.log 2>&1
R2=$?
shas > $RDIR/run.after.sha
cmp -s $RDIR/run.before.sha $RDIR/run.after.sha && [ $R2 = 0 ] && echo MATCH > $RDIR/resume.txt || echo "MISMATCH rc=$R2" > $RDIR/resume.txt
stamp "RESUME_END rc=$R2 $(cat $RDIR/resume.txt)"
finish 0 done
