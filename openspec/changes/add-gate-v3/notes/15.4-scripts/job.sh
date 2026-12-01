#!/bin/bash
# job.sh — add-gate-v3 15.4 on the worker, detached:
#  1. the full suite (N = nproc file sets); stop unless the counts are the expected ones;
#  2. the widening of EXP-0149's locked selection (R9 ruling 16) on a copy of its pre-screen directory;
#  3. the v3 draft from the widened selection;
#  4. the timing probe on the draft's development gate worlds x the class members, the registry's delivery rule.
# Last act: RDIR/job.exit. The watchdog on the research VM pulls RDIR and deletes the worker (guard 10 vCPU-h).
RDIR=/srv/research/tokenomics/runs/gv154
W=/srv/research/tokenomics
C=27818977342ac94c21e94616d1e0cc5d4322046a
WANT="3810 4 1"
mkdir -p $RDIR/suite; rm -f $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
finish(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
stamp SUITE_START
bash /root/gv154/suite.sh $N
cp /var/log/suite/* $RDIR/suite/
python3 /root/gv154/suite_counts.py $RDIR/suite > $RDIR/suite_counts.txt
stamp SUITE_END
python3 - $RDIR/suite_counts.txt $WANT <<'PY' || finish 4 suite
import ast, sys
lines = open(sys.argv[1]).read().splitlines(); t = ast.literal_eval(lines[0])
ok = (t["passed"], t["skipped"], t["deselected"]) == tuple(int(x) for x in sys.argv[2:5]) and not (t["failed"] or t["error"] or t["errors"]) and not any(l.startswith("BAD") for l in lines)
sys.exit(0 if ok else 1)
PY
cd $W/tokenomics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cp -a $W/experiments/EXP-0149-gate-v3-prescreen/artifacts/prescreen $RDIR/prescreen
stamp WIDEN_START
../.venv/bin/python -u -m tokenomics.eval.prescreen --mode widen --workers $N --source-commit $C \
  --out-dir $RDIR/prescreen > $RDIR/widen.log 2>&1
WRC=$?
stamp "WIDEN_END rc=$WRC"
[ $WRC = 0 ] || finish 5 widen
../.venv/bin/python -m tokenomics.eval.prescreen --mode draft --selection $RDIR/prescreen/selection.json \
  --out $RDIR/worlds_v3_draft.json > $RDIR/draft.log 2>&1 || finish 6 draft
stamp PROBE_START
../.venv/bin/python -u ../openspec/changes/add-gate-v3/probes/timing_screen_v3.py --registry $RDIR/worlds_v3_draft.json \
  --worlds gate --members classes --delivery registry --workers $N --guard-load 100000 --guard-mem-mb 0 \
  --out $RDIR/timing_probe.jsonl > $RDIR/probe.log 2>&1
PRC=$?
stamp "PROBE_END rc=$PRC"
[ $PRC = 0 ] || finish 7 probe
finish 0 done
