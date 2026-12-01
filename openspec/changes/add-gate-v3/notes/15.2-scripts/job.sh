#!/bin/bash
# job.sh — add-gate-v3 15.2 on the worker, detached:
#  1. the full suite (N = nproc file sets); stop unless the counts are the expected ones;
#  2. time ws_loaded at 42 against ws_wide 42 (time_ws_loaded42.py); stop before the pre-screen when the 15.2 estimate
#     rises by more than 20%;
#  3. the pre-screen, development and sealed, locked (selection.json + selection_lock.json);
#  4. the draft from the locked selection, then the re-pilot: the pilot roster (13 members) on the new development gate
#     worlds (families ws_loaded, ws_wide), a dry-run screen (guard rows are EXP-0148's, reused on the VM).
# Steps 2-4 share one deadline: 50 vCPU-h from step 2's start (the director's stop). Last act: RDIR/job.exit.
RDIR=/srv/research/tokenomics/runs/gv152
W=/srv/research/tokenomics
C=e8b952a1cf447678df5a991dc7b14795db33a650
WANT="3802 4 1"
STOP_VCPUH=50
mkdir -p $RDIR/suite $RDIR/timing; rm -f $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
finish(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
left(){ echo $(( DEADLINE - $(date +%s) )); }
stamp SUITE_START
bash /root/gv152/suite.sh $N
cp /var/log/suite/* $RDIR/suite/
python3 /root/gv152/suite_counts.py $RDIR/suite > $RDIR/suite_counts.txt
stamp SUITE_END
python3 - $RDIR/suite_counts.txt $WANT <<'PY' || finish 4 suite
import ast, sys
lines = open(sys.argv[1]).read().splitlines(); t = ast.literal_eval(lines[0])
ok = (t["passed"], t["skipped"], t["deselected"]) == tuple(int(x) for x in sys.argv[2:5]) and not (t["failed"] or t["error"] or t["errors"]) and not any(l.startswith("BAD") for l in lines)
sys.exit(0 if ok else 1)
PY
cd $W/tokenomics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
DEADLINE=$(( $(date +%s) + $(python3 -c "print(int($STOP_VCPUH * 3600 / $N))") ))
echo "deadline $(date -u -d @$DEADLINE +%FT%TZ) ($STOP_VCPUH vCPU-h on $N vCPU)" >> $RDIR/stamps
stamp TIMING_START
timeout $(left) ../.venv/bin/python -u /root/gv152/time_ws_loaded42.py $RDIR/timing/time42.json --workers $N > $RDIR/timing/time42.log 2>&1
TRC=$?
stamp "TIMING_END rc=$TRC"
[ $TRC = 0 ] || finish 10 timing_stop
stamp PRESCREEN_START
timeout --kill-after=60 $(left) ../.venv/bin/python -u -m tokenomics.eval.prescreen --mode run --workers $N \
  --source-commit $C --out-dir $RDIR/prescreen > $RDIR/prescreen.log 2>&1
PRC=$?
stamp "PRESCREEN_END rc=$PRC"
[ $PRC = 0 ] || finish 5 prescreen
../.venv/bin/python -m tokenomics.eval.prescreen --mode draft --selection $RDIR/prescreen/selection.json \
  --out $RDIR/worlds_v3_draft.json > $RDIR/draft.log 2>&1 || finish 6 draft
stamp REPILOT_START
timeout --kill-after=60 $(left) ../.venv/bin/python -u -m tokenomics.eval.gate --mode screen --dry-run \
  --registry $RDIR/worlds_v3_draft.json --roster ../openspec/changes/add-gate-v3/drafts/roster_v3_pilot_ep.json \
  --reserves none --families ws_loaded,ws_wide --workers $N --source-commit $C --out-dir $RDIR/repilot > $RDIR/repilot.log 2>&1
RRC=$?
stamp "REPILOT_END rc=$RRC"
case $RRC in 0|3) finish 0 done;; 124|137) finish 7 repilot_stop;; *) finish 8 repilot;; esac
