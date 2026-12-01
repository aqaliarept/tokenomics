#!/bin/bash
# job.sh — add-gate-v3 16.1 (R10 ruling 2) on the worker, detached:
#  1. the full suite (N = nproc file sets); stop on any failure or error (counts recorded);
#  1b. the driver's horizon-12 dry run (summary code path; the VM's memory kept it off the VM), then a resume of it;
#  2. timing.py: the forced arm priced by timing one world per (size, family) -> timing.json (stop_s = 1.5 x wall);
#  3. the diagnostic run under timeout stop_s (resumable; run.exit is the driver's own marker);
#  4. a resume on the finished directory (0 jobs left): outputs compared by sha256 (MATCH / MISMATCH).
# Last act: RDIR/job.exit.
RDIR=/srv/research/tokenomics/runs/gv161
W=/srv/research/tokenomics
C=__RUN_COMMIT__
mkdir -p $RDIR/suite; rm -f $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
finish(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'run_rc': ${RRC:-None}, 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
stamp SUITE_START
bash /root/gv161/suite.sh $N
cp /var/log/suite/* $RDIR/suite/
python3 /root/gv161/suite_counts.py $RDIR/suite > $RDIR/suite_counts.txt
stamp SUITE_END
python3 - $RDIR/suite_counts.txt <<'PY' || finish 4 suite
import ast, sys
lines = open(sys.argv[1]).read().splitlines(); t = ast.literal_eval(lines[0])
sys.exit(0 if not (t["failed"] or t["error"] or t["errors"]) and not any(l.startswith("BAD") for l in lines) else 1)
PY
cd $W/tokenomics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
DRY=(../.venv/bin/python -u -m tokenomics.eval.expansion_diagnostic --dry-run --horizon 12 --max-worlds 1 --episodes 1 --replicates 1 --workers $N --out-dir $RDIR/dry)
stamp DRY_START
timeout 600 "${DRY[@]}" > $RDIR/dry.log 2>&1 || finish 10 dry_run
timeout 300 "${DRY[@]}" >> $RDIR/dry.log 2>&1 || finish 10 dry_resume
python3 -c "import json; d=json.load(open('$RDIR/dry/summary.json')); assert d['worlds'] and d['lines']['run_down_x'] and all('keep_band' in v for v in d['worlds'].values() if v['status']=='gate')" || finish 10 dry_summary
stamp DRY_END
stamp TIMING_START
../.venv/bin/python /root/gv161/timing.py $N $RDIR/timing.json > $RDIR/timing.log 2>&1 || finish 5 timing
stamp TIMING_END
STOP_S=$(python3 -c "import json; print(json.load(open('$RDIR/timing.json'))['stop_s'])")
RUN=(../.venv/bin/python -u -m tokenomics.eval.expansion_diagnostic --workers $N --source-commit $C --out-dir $RDIR/run)
stamp "RUN_START stop_s=$STOP_S"
timeout --kill-after=60 $STOP_S "${RUN[@]}" > $RDIR/run.log 2>&1
RRC=$?
stamp "RUN_END rc=$RRC"
case $RRC in 0) ;; 124|137) finish 7 run_stop;; *) finish 8 run;; esac
shas(){ (cd $RDIR/run && find . -type f -not -name spec.json -not -name run.exit | LC_ALL=C sort | xargs -d '\n' sha256sum); }
shas > $RDIR/run.before.sha
timeout 600 "${RUN[@]}" > $RDIR/resume.log 2>&1
R2=$?
shas > $RDIR/run.after.sha
cmp -s $RDIR/run.before.sha $RDIR/run.after.sha && [ $R2 = 0 ] && echo MATCH > $RDIR/resume.txt || echo "MISMATCH rc=$R2" > $RDIR/resume.txt
stamp "RESUME_END rc=$R2 $(cat $RDIR/resume.txt)"
finish 0 done
