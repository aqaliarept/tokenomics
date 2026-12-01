#!/bin/bash
# job.sh CREATED_EPOCH — add-partial-delivery 2.1 on the worker, detached, in order: the full suite (stop unless the
# counts are the expected ones), --mode timing, --mode size (billed so far = the worker's life up to now; stop unless it
# says run), --mode run, --mode recompute. Last act: RDIR/job.exit (JSON: exit_code, step, stamps). Every step's log
# under RDIR/logs/.
CREATED=$1
W=/srv/research/tokenomics
RDIR=$W/runs/pd21
EXP=EXP-0147-m6-partial-delivery
C=d0de9f0c3589e26b852d4718b59368c56bbd11a2
WANT_PASSED=3768 WANT_SKIPPED=4 WANT_DESELECTED=1
E44=$W/experiments/EXP-0144-m6-fund-budget-first/artifacts/run
E46=$W/experiments/EXP-0146-m6-ttl-budget-first/artifacts/run
T=$W/experiments/EXP-0126-m6-turn-imitation-v15/artifacts/models.pt
ST=$W/experiments/EXP-0110-m6-stage0/artifacts/start_models.pt
N=$(nproc)
PY="env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $W/.venv/bin/python -u -m tokenomics.train.m6_partial_delivery"
mkdir -p $RDIR/logs $RDIR/suite; rm -f $RDIR/job.exit
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
finish(){ # code step
  python3 - "$RDIR" "$1" "$2" <<'PY'
import json, os, socket, sys, time
d, code, step = sys.argv[1], int(sys.argv[2]), sys.argv[3]
tmp = os.path.join(d, "job.exit.tmp")
json.dump({"exit_code": code, "step": step, "host": socket.gethostname(),
           "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, open(tmp, "w"))
os.replace(tmp, os.path.join(d, "job.exit"))
PY
  exit 0; }
stamp SUITE_START
bash /root/pd21/suite.sh $N
cp /var/log/suite/* $RDIR/suite/
python3 /root/pd21/suite_counts.py $RDIR/suite > $RDIR/suite_counts.txt
stamp SUITE_END
python3 - "$RDIR/suite_counts.txt" $WANT_PASSED $WANT_SKIPPED $WANT_DESELECTED <<'PY' || finish 4 suite
import ast, sys
lines = open(sys.argv[1]).read().splitlines()
tot = ast.literal_eval(lines[0])
ok = (tot["passed"], tot["skipped"], tot["deselected"]) == tuple(int(x) for x in sys.argv[2:5]) and not (
    tot["failed"] or tot["error"] or tot["errors"]) and not any(l.startswith("BAD") for l in lines)
sys.exit(0 if ok else 1)
PY
cd $W/tokenomics
stamp TIMING_START
$PY --mode timing --exp0144 $E44 --exp0146 $E46 --turn-models $T --start-models $ST --workers $N --source-commit $C --out-dir $RDIR/timing > $RDIR/logs/timing.log 2>&1
[ "$(python3 -c "import json;print(json.load(open('$RDIR/timing/timing.exit'))['exit_code'])")" = 0 ] || finish 5 timing
stamp TIMING_END
B=$(python3 -c "import time;print(round(($(date +%s) - $CREATED) * $N / 3600, 3))")
echo "billed so far $B" >> $RDIR/stamps
$PY --mode size --timing $RDIR/timing/timing.json --billed-vcpu-h $B --size-workers $N --exp0144 $E44 --out-dir $RDIR/size > $RDIR/logs/size.log 2>&1
[ "$(python3 -c "import json;print(json.load(open('$RDIR/size/size.exit'))['exit_code'])")" = 0 ] || finish 6 size
stamp RUN_START
date +%s > $RDIR/run.start
$PY --mode run --sizes $RDIR/size/sizes.json --dataset $EXP --exp0144 $E44 --exp0146 $E46 --turn-models $T --start-models $ST --workers $N --source-commit $C --out-dir $RDIR/run > $RDIR/logs/run.log 2>&1
stamp RUN_END
rc=$(python3 -c "import json;print(json.load(open('$RDIR/run/run.exit'))['exit_code'])")
stamp RECOMPUTE_START
$PY --mode recompute --exp0144 $E44 --exp0146 $E46 --out-dir $RDIR/run > $RDIR/logs/recompute.log 2>&1
stamp RECOMPUTE_END
rr=$(python3 -c "import json;print(json.load(open('$RDIR/run/recompute.exit'))['exit_code'])")
[ "$rc" = 0 ] && [ "$rr" = 0 ] && finish 0 done || finish 7 "run=$rc recompute=$rr"
