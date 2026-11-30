#!/bin/bash
# job.sh — add-gate-v3 7.1 re-time on the worker, detached: the full suite (N = nproc file sets; stop unless the counts
# are the expected ones), then the timing probe on the rebuilt drafts under both delivery rules (by_part, then
# all-or-nothing; both under spend_cutoff, TTL 2), every development gate world x the class set, one job per vCPU.
# Last act: RDIR/job.exit (JSON: exit_code, step).
RDIR=/srv/research/tokenomics/runs/gvrt
W=/srv/research/tokenomics
WANT="3770 4 1"
mkdir -p $RDIR/suite; rm -f $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
finish(){ python3 -c "import json,os,socket,time,sys; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
stamp SUITE_START
bash /root/gvrt/suite.sh $N
cp /var/log/suite/* $RDIR/suite/
python3 /root/gvrt/suite_counts.py $RDIR/suite > $RDIR/suite_counts.txt
stamp SUITE_END
python3 - $RDIR/suite_counts.txt $WANT <<'PY' || finish 4 suite
import ast, sys
lines = open(sys.argv[1]).read().splitlines(); t = ast.literal_eval(lines[0])
ok = (t["passed"], t["skipped"], t["deselected"]) == tuple(int(x) for x in sys.argv[2:5]) and not (t["failed"] or t["error"] or t["errors"]) and not any(l.startswith("BAD") for l in lines)
sys.exit(0 if ok else 1)
PY
cd $W/tokenomics
for D in registry all_or_nothing; do
  stamp PROBE_${D}_START
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../.venv/bin/python -u \
    ../openspec/changes/add-gate-v3/probes/timing_screen_v3.py --worlds gate --members classes --workers $N \
    --delivery $D --guard-load 100000 --guard-mem-mb 0 --out $RDIR/timing_$D.jsonl > $RDIR/probe_$D.log 2>&1
  rc=$?
  stamp "PROBE_${D}_END rc=$rc"
  [ $rc = 0 ] || finish 5 "probe_$D"
done
finish 0 done
