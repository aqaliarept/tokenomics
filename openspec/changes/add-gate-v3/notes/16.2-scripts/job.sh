#!/bin/bash
# job.sh CREATED_EPOCH GATE — add-gate-v3 16.2 (R10 rulings 3, 4, 8; tasks.md 16.2) on the worker, detached:
#  1. the full suite (N = nproc file sets); stop on any failure or error; counts kept for the push;
#  2. timing.py: packed timing of the three r10 members on one candidate per (size, family);
#  3. estimate.py: the staged first pass + widening (billed). GATE=total: launch only if first pass + widening <= 25;
#     GATE=measured: launch if the first pass <= 25, the widening only if what the first pass spent + its measured
#     estimate <= 25. Over: stop (exit 11);
#  4. the pre-screen (--rule r10, staged) under stop 1.5 x its estimate;
#  5. the widening if a cell is thin (one, never beyond), under its own stop, inside the 25;
#  6. the draft; class timing of its gate worlds and of k5_rf5x's classes on its guard worlds;
#  7. the membership probe at 42 on the 121-member roster (ruling 18), inside the probe's 10 vCPU-h;
#  8. the lists at 0.93 / 0.95 and the 7.1 estimates by size (no screen). Last act: RDIR/job.exit.
CREATED=$1
GATE=${2:-total}
RDIR=/srv/research/tokenomics/runs/gv162
W=/srv/research/tokenomics
C=__RUN_COMMIT__
PRB=$W/openspec/changes/add-gate-v3/probes
S=/root/gv162
ROS=$W/openspec/changes/add-gate-v3/drafts/roster_v3_draft.json
mkdir -p $RDIR/suite; rm -f $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
finish(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
vh(){ python3 -c "print(($(date +%s) - $1) * $N / 3600)"; }
stamp SUITE_START
bash $S/suite.sh $N
cp /var/log/suite/* $RDIR/suite/
python3 $S/suite_counts.py $RDIR/suite > $RDIR/suite_counts.txt
stamp SUITE_END
python3 - $RDIR/suite_counts.txt <<'PY' || finish 4 suite
import ast, sys
lines = open(sys.argv[1]).read().splitlines(); t = ast.literal_eval(lines[0])
sys.exit(0 if not (t["failed"] or t["error"] or t["errors"]) and not any(l.startswith("BAD") for l in lines) else 1)
PY
cd $W/tokenomics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
stamp TIMING_START
../.venv/bin/python $S/timing.py $N $RDIR/timing.json > $RDIR/timing.log 2>&1 || finish 5 timing
../.venv/bin/python $S/estimate.py $N $RDIR/timing.json > $RDIR/estimate.json 2>> $RDIR/timing.log || finish 5 estimate
stamp "TIMING_END $(cat $RDIR/estimate.json)"
read FIRST TOTAL STOP1 <<< "$(python3 -c "import json; d=json.load(open('$RDIR/estimate.json')); print(d['first_pass_billed'], d['total_billed'], d['stop_first_s'])")"
if [ "$GATE" = total ]; then OK=$(python3 -c "print(int($TOTAL <= 25))"); else OK=$(python3 -c "print(int($FIRST <= 25))"); fi
[ "$OK" = 1 ] || finish 11 estimate_over_25
P0=$(date +%s)
stamp "PRESCREEN_START stop_s=$STOP1"
timeout --kill-after=60 $STOP1 ../.venv/bin/python -u -m tokenomics.eval.prescreen --mode run --rule r10 --workers $N \
  --source-commit $C --out-dir $RDIR/prescreen > $RDIR/prescreen.log 2>&1
PRC=$?
stamp "PRESCREEN_END rc=$PRC spent=$(vh $P0)"
case $PRC in 0) ;; 124|137) finish 7 prescreen_stop;; *) finish 8 prescreen;; esac
../.venv/bin/python $S/widen_estimate.py $N $RDIR/prescreen $RDIR/timing.json > $RDIR/widen_estimate.json || finish 6 widen_estimate
read NTHIN WBILL WSTOP <<< "$(python3 -c "import json; d=json.load(open('$RDIR/widen_estimate.json')); print(len(d['thin']), d['widening_billed'], d['stop_widen_s'])")"
if [ "$NTHIN" -gt 0 ]; then
  FITS=$(python3 -c "print(int($(vh $P0) + $WBILL <= 25))")
  if [ "$FITS" = 1 ]; then
    stamp "WIDEN_START thin=$NTHIN stop_s=$WSTOP"
    timeout --kill-after=60 $WSTOP ../.venv/bin/python -u -m tokenomics.eval.prescreen --mode widen --workers $N \
      --source-commit $C --out-dir $RDIR/prescreen > $RDIR/widen.log 2>&1
    WRC=$?
    stamp "WIDEN_END rc=$WRC spent=$(vh $P0)"
    case $WRC in 0) ;; 124|137) finish 7 widen_stop;; *) finish 8 widen;; esac
  else
    stamp "WIDEN_SKIPPED thin=$NTHIN: spent + widening estimate over 25 (reported)"
  fi
fi
DRAFT=$RDIR/worlds_v3_draft.json
../.venv/bin/python -m tokenomics.eval.prescreen --mode draft --selection $RDIR/prescreen/selection.json --out $DRAFT \
  > $RDIR/draft.log 2>&1 || finish 9 draft
Q0=$(date +%s)
probe_left(){ python3 -c "print(int(10 * 3600 / $N - ($(date +%s) - $Q0)))"; }
stamp CLASSES_START
GUARDS=$(../.venv/bin/python -c "from tokenomics.eval.registry import DEVELOPMENT, load_registry; print(','.join(e.id for e in load_registry('$DRAFT').guard_worlds(DEVELOPMENT)))")
K5X=entity_planner_buyahead_k5_rf5_ex
timeout --kill-after=30 $(probe_left) ../.venv/bin/python -u $PRB/timing_screen_v3.py --registry $DRAFT --worlds gate \
  --members classes --workers $N --guard-load 100000 --guard-mem-mb 0 --out $RDIR/timing_classes.jsonl > $RDIR/classes.log 2>&1 || finish 10 classes
timeout --kill-after=30 $(probe_left) ../.venv/bin/python -u $PRB/timing_screen_v3.py --registry $DRAFT --worlds $GUARDS \
  --members $K5X/round_robin,$K5X/makeable_weighted_whole,$K5X/proportional,$K5X/makeable_split --workers $N \
  --guard-load 100000 --guard-mem-mb 0 --out $RDIR/timing_guard_k5x.jsonl >> $RDIR/classes.log 2>&1 || finish 10 guard_classes
cat $PRB/timing_screen_v3_spend_cutoff_by_part.jsonl $RDIR/timing_guard_k5x.jsonl > $RDIR/guard_timings.jsonl
stamp "CLASSES_END probe_spent=$(vh $Q0)"
stamp PROBE_START
timeout --kill-after=30 $(probe_left) ../.venv/bin/python -u $PRB/timing_screen_v3.py --registry $DRAFT --worlds gate \
  --sizes 42 --members roster --roster $ROS --workers $N --guard-load 100000 --guard-mem-mb 0 \
  --out $RDIR/membership_probe.jsonl > $RDIR/probe.log 2>&1 || finish 12 probe
stamp "PROBE_END probe_spent=$(vh $Q0)"
for T in 0.93 0.95; do
  ../.venv/bin/python -m tokenomics.eval.wave2_extra --rows $RDIR/membership_probe.jsonl --registry $DRAFT --roster $ROS \
    --threshold $T --out $RDIR/wave2_extra_$T.json >> $RDIR/list.log 2>&1 || finish 13 list
  ../.venv/bin/python -m tokenomics.eval.wave2_extra --check $RDIR/wave2_extra_$T.json --rows $RDIR/membership_probe.jsonl \
    --registry $DRAFT --roster $ROS >> $RDIR/list.log 2>&1 || finish 13 list_check
  ../.venv/bin/python $PRB/extrapolate_screen_v3.py --plan by-size --registry $DRAFT --timings $RDIR/timing_classes.jsonl \
    --guard-timings $RDIR/guard_timings.jsonl --wave2-extra $RDIR/wave2_extra_$T.json > $RDIR/wave2_extra_$T.estimate.json \
    2>> $RDIR/list.log || finish 13 estimate
done
stamp DONE
finish 0 done
