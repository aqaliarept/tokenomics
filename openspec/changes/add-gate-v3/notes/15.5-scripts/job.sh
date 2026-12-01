#!/bin/bash
# job.sh CREATED_EPOCH — add-gate-v3 15.5 (R9 ruling 18) on the worker, detached:
#  1. the full suite (N = nproc file sets); stop unless the counts are the expected ones;
#  2. the membership probe: every draft roster member, replicate 0, first episode of each 42-producer development gate
#     world of EXP-0150's draft, under a deadline that keeps the worker's life (from CREATED_EPOCH) at 10 vCPU-h less
#     3 min for the pulls;
#  3. the list (eval/wave2_extra.py) at 0.93; stop when a 42-producer gate family is saturated (median best fill at or
#     above the registry's ceiling); the by-size 7.1 estimate with the list; above 40 compute vCPU-h the list at 0.95
#     and its estimate; above 40 again, stop;
#  4. 7.1: the two-wave screen by size with the list, under timeout = 1.5 x the estimate for this machine;
#  5. the recompute: the same command again on the finished directory (no job left to play), outputs compared by
#     sha256 before and after (MATCH / MISMATCH in RDIR/recompute.txt).
# Last act: RDIR/job.exit.
CREATED=$1
RDIR=/srv/research/tokenomics/runs/gv155
W=/srv/research/tokenomics
C=__RUN_COMMIT__
WANT="3814 4 1"
E=$W/experiments/EXP-0150-gate-v3-widening/artifacts
REG=$E/worlds_v3_draft.json
ROS=$W/openspec/changes/add-gate-v3/drafts/roster_v3_draft.json
PRB=$W/openspec/changes/add-gate-v3/probes
mkdir -p $RDIR/suite; rm -f $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
finish(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'screen_rc': ${SRC:-None}, 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
stamp SUITE_START
bash /root/gv155/suite.sh $N
cp /var/log/suite/* $RDIR/suite/
python3 /root/gv155/suite_counts.py $RDIR/suite > $RDIR/suite_counts.txt
stamp SUITE_END
python3 - $RDIR/suite_counts.txt $WANT <<'PY' || finish 4 suite
import ast, sys
lines = open(sys.argv[1]).read().splitlines(); t = ast.literal_eval(lines[0])
ok = (t["passed"], t["skipped"], t["deselected"]) == tuple(int(x) for x in sys.argv[2:5]) and not (t["failed"] or t["error"] or t["errors"]) and not any(l.startswith("BAD") for l in lines)
sys.exit(0 if ok else 1)
PY
cd $W/tokenomics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PROBE_LEFT=$(( CREATED + 10 * 3600 / N - 180 - $(date +%s) ))
[ $PROBE_LEFT -gt 0 ] || finish 9 probe_budget
stamp "PROBE_START left=${PROBE_LEFT}s"
timeout --kill-after=30 $PROBE_LEFT ../.venv/bin/python -u $PRB/timing_screen_v3.py --registry $REG --worlds gate \
  --sizes 42 --members roster --roster $ROS --workers $N --guard-load 100000 --guard-mem-mb 0 \
  --out $RDIR/membership_probe.jsonl > $RDIR/probe.log 2>&1
PRC=$?
stamp "PROBE_END rc=$PRC"
[ $PRC = 0 ] || finish 5 probe
estimate(){ # estimate LIST -> prints "compute_vcpu_h estimate_vcpu_h_for_this_machine" of the W2 variant `extra`
  ../.venv/bin/python $PRB/extrapolate_screen_v3.py --plan by-size --registry $REG --timings $E/timing_probe.jsonl \
    --guard-timings $PRB/timing_screen_v3_spend_cutoff_by_part.jsonl --wave2-extra $1 > $1.estimate.json || return 1
  python3 -c "import json,sys; v=json.load(open('$1.estimate.json'))['runs']['by-size-w2extra']['class']; s={32:'ccx53',16:'ccx43',8:'ccx33'}[$N]; print(v['compute_vcpu_h'], v['shapes'][s]['estimate_vcpu_h'])"
}
LIST=""
for T in 0.93 0.95; do
  ../.venv/bin/python -m tokenomics.eval.wave2_extra --rows $RDIR/membership_probe.jsonl --registry $REG --roster $ROS \
    --threshold $T --out $RDIR/wave2_extra_$T.json >> $RDIR/list.log 2>&1 || finish 6 list
  python3 -c "import json,sys; sys.exit(1 if json.load(open('$RDIR/wave2_extra_$T.json'))['saturated'] else 0)" || finish 12 saturated
  OUT=$(estimate $RDIR/wave2_extra_$T.json) || finish 6 estimate
  read COMPUTE EST <<< "$OUT"
  echo "threshold $T compute $COMPUTE estimate $EST" >> $RDIR/list.log
  if python3 -c "import sys; sys.exit(0 if $COMPUTE <= 40 else 1)"; then LIST=$RDIR/wave2_extra_$T.json; break; fi
done
[ -n "$LIST" ] || finish 11 estimate_over_40
../.venv/bin/python -m tokenomics.eval.wave2_extra --check $LIST --rows $RDIR/membership_probe.jsonl --registry $REG \
  --roster $ROS >> $RDIR/list.log 2>&1 || finish 6 list_check
STOP_S=$(python3 -c "print(int(1.5 * $EST * 3600 / $N))")
stamp "SCREEN_START list=$(basename $LIST) estimate=$EST stop_s=$STOP_S"
SCREEN=(../.venv/bin/python -u -m tokenomics.eval.gate --mode screen --registry $REG --roster $ROS --member-waves v3 \
  --prune --q 0.05 --workers $N --source-commit $C --wave2-extra $LIST --out-dir $RDIR/screen)
timeout --kill-after=60 $STOP_S "${SCREEN[@]}" > $RDIR/screen.log 2>&1
SRC=$?
stamp "SCREEN_END rc=$SRC"
case $SRC in 0|3) ;; 124|137) finish 7 screen_stop;; *) finish 8 screen;; esac
shas(){ (cd $RDIR/screen && find . -type f -not -name spec.json | LC_ALL=C sort | xargs -d '\n' sha256sum); }
shas > $RDIR/screen.before.sha
stamp RECOMPUTE_START
timeout 600 "${SCREEN[@]}" > $RDIR/recompute.log 2>&1
RRC=$?
shas > $RDIR/screen.after.sha
cmp -s $RDIR/screen.before.sha $RDIR/screen.after.sha && [ $RRC = $SRC ] && echo MATCH > $RDIR/recompute.txt || echo "MISMATCH rc=$RRC" > $RDIR/recompute.txt
stamp "RECOMPUTE_END rc=$RRC $(cat $RDIR/recompute.txt)"
[ $SRC = 3 ] && finish 3 headroom_failed
finish 0 done
