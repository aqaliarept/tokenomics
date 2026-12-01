#!/bin/bash
# job.sh — add-gate-v3 16.3 (R10 ruling 9) on the worker, detached:
#  1. the full suite (N = nproc file sets); stop on any failure or error; counts kept;
#  2. the screen 7.1 in two waves by size on EXP-0153's draft and the 121-member roster with the 0.99 list pinned
#     (R10 ruling 9's W2), under timeout STOP_S (1.5 x the estimate on this machine);
#  3. the recompute: the same command again on the finished directory, outputs compared by sha256 (MATCH / MISMATCH).
# Last act: RDIR/job.exit.
STOP_S=$1
RDIR=/srv/research/tokenomics/runs/gv163
W=/srv/research/tokenomics
C=__RUN_COMMIT__
REG=$W/experiments/EXP-0153-gate-v3-prescreen-r10/artifacts/worlds_v3_draft.json
ROS=$W/openspec/changes/add-gate-v3/drafts/roster_v3_draft.json
LIST=$W/experiments/EXP-0154-gate-v3-screen/inputs/wave2_extra_0.99.json
S=/root/gv163
mkdir -p $RDIR/suite; rm -f $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
finish(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'screen_rc': ${SRC:-None}, 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
stamp SUITE_START
bash $S/suite.sh $N
cp /var/log/suite/* $RDIR/suite/
python3 $S/suite_counts.py $RDIR/suite > $RDIR/suite_counts.txt
stamp SUITE_END
# 16.3 review 1: the counts gate. WANT = passed / skipped / deselected expected at the run commit: `pytest --collect-only`
# on the research VM (the same lock) collects 3,866 of 3,867 (1 deselected); the last full run's 4 skips stand.
WANT="3862 4 1"
python3 - $RDIR/suite_counts.txt $WANT <<'PY' || finish 4 suite
import ast, sys
lines = open(sys.argv[1]).read().splitlines(); t = ast.literal_eval(lines[0])
ok = (t["passed"], t["skipped"], t["deselected"]) == tuple(int(x) for x in sys.argv[2:5]) and not (t["failed"] or t["error"] or t["errors"]) and not any(l.startswith("BAD") for l in lines)
sys.exit(0 if ok else 1)
PY
cd $W/tokenomics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
../.venv/bin/python -m tokenomics.eval.wave2_extra --check $LIST \
  --rows $W/experiments/EXP-0153-gate-v3-prescreen-r10/artifacts/membership_probe.jsonl --registry $REG --roster $ROS \
  > $RDIR/list_check.log 2>&1 || finish 6 list_check
SCREEN=(../.venv/bin/python -u -m tokenomics.eval.gate --mode screen --registry $REG --roster $ROS --member-waves v3 \
  --prune --q 0.05 --workers $N --source-commit $C --wave2-extra $LIST --out-dir $RDIR/screen)
stamp "SCREEN_START stop_s=$STOP_S"
timeout --kill-after=60 $STOP_S "${SCREEN[@]}" > $RDIR/screen.log 2>&1
SRC=$?
stamp "SCREEN_END rc=$SRC"
case $SRC in 0|3) ;; 124|137) finish 7 screen_stop;; *) finish 8 screen;; esac
shas(){ (cd $RDIR/screen && find . -type f -not -name spec.json | LC_ALL=C sort | xargs -d '\n' sha256sum); }
shas > $RDIR/screen.before.sha
stamp RECOMPUTE_START
timeout 900 "${SCREEN[@]}" > $RDIR/recompute.log 2>&1
RRC=$?
shas > $RDIR/screen.after.sha
cmp -s $RDIR/screen.before.sha $RDIR/screen.after.sha && [ $RRC = $SRC ] && echo MATCH > $RDIR/recompute.txt || echo "MISMATCH rc=$RRC" > $RDIR/recompute.txt
stamp "RECOMPUTE_END rc=$RRC $(cat $RDIR/recompute.txt)"
[ $SRC = 3 ] && finish 3 headroom_failed
finish 0 done
