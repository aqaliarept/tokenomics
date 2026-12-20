#!/bin/bash
# report4_job.sh TYPE CREATED_EPOCH — add-gate-v4 task 9.4 (notes/9.4.md, frozen): on the ccx43 (or the ccx33 fallback; ruling 21),
# worker_check, host facts, the development report of s6 on set v4 (`eval/report_v4.py`: the timing step, the size and
# the line (65), the report with every 12-producer play and the candidate's at 42 recorded, its dataset checks), then
# its recompute (gate --mode recompute, both datasets again, one replay); after a recompute MATCH the conversion
# intermediates (`segments_json/`, `work/`) of the report dataset are deleted on the worker (its watchdog never pulls them). Last act: job.exit.
# The stop: once the driver has written sizes.json, the play is stopped when the worker's life reaches 1.5 x the run's
# own estimate (`stop_vcpu_h`) less its tail (`tail_s`); PLAY_S caps it inside the guard of 97.5. A stopped or re-size
# stopped run reports nothing: back to the superviser (the rows and segments stay for a resume on the same directory).
# No sizes.json within 30 min of the run's start stops the run too (exit 3): the guard of 97.5 is only for minutes.
TYPE=$1 CREATED=$2
case $TYPE in ccx53) V=32;; ccx43) V=16;; ccx33) V=8;; *) echo "report4_job.sh runs on a ccx53, a ccx43 or a ccx33, got $TYPE"; exit 9;; esac
RDIR=/srv/research/tokenomics/runs/report4
W=/srv/research/tokenomics
C=__RUN_COMMIT__
O=$RDIR/rp
PLAY_S=$(python3 -c "print(int(97.5 * 3600 / $V - 420 - 1200 - 300))")  # inside the guard: setup, tail, a margin
mkdir -p $O; rm -f $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
# ruling 21: the tail is measured from this run (the report's finish: the last play, the serial conversion, the dataset
# checks; the recompute; the pull in the watchdog's log), so every line of the run and recompute logs carries its time
ts(){ while IFS= read -r l; do printf '%s %s\n' "$(date -u +%FT%TZ)" "$l"; done; }
fin(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'server_type': '$TYPE', 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
cd $W
python3 -c "import json,platform; m=[l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.lower().startswith('model name')][0]; json.dump({'cpu': m, 'server_type': '$TYPE', 'nproc': $N, 'arch': platform.machine()}, open('$RDIR/host.json','w'))"
stamp CHECK_START
SUITE_SERVER_TYPE=$TYPE bash scripts/suite/worker_check.sh $W > $RDIR/worker_check.log 2>&1 || fin 4 worker_check
stamp CHECK_END
cd $W/tokenomics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
stamp "RUN_START cap_s=$PLAY_S"
E=$W/experiments
timeout --kill-after=60 $PLAY_S ../.venv/bin/python -u -m tokenomics.eval.report_v4 --mode run --workers $N \
  --type $TYPE --source-commit $C --dataset EXP-0190-gate-v4-report --out-dir $O \
  --rebuilt-models $E/EXP-0179-rb-dagger42d/artifacts/run/read/models/s6.pt \
  --rebuilt-head $E/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt > >(ts > $RDIR/run.log) 2>&1 &
PID=$!
(
  T0=$(date +%s)
  while [ ! -f $O/sizes.json ] && kill -0 $PID 2>/dev/null; do
    # the superviser: the guard of 97.5 holds only for a timing step of minutes; no sizes.json within 30 min of the
    # run's start stops the run (exit 3, back to the superviser)
    if [ $(( $(date +%s) - T0 )) -ge 1800 ]; then stamp "NO_SIZES_30MIN timing_plays=$(tail -n +2 $O/timing/job_seconds.csv 2>/dev/null | wc -l)"; touch $RDIR/no_sizes; kill -TERM $PID; sleep 60; kill -KILL $PID 2>/dev/null; exit 0; fi
    sleep 10
  done
  [ -f $O/sizes.json ] || exit 0
  S=$(python3 -c "import json; print(json.load(open('$O/sizes.json')).get('stop_vcpu_h') or 0)")
  T=$(python3 -c "import json; print(json.load(open('$O/sizes.json')).get('tail_s') or 0)")
  [ "$S" = 0 ] && exit 0
  DL=$(python3 -c "print(int($CREATED + $S * 3600 / $V - $T))")
  stamp "STOP_AT $DL stop_vcpu_h=$S tail_s=$T"
  while kill -0 $PID 2>/dev/null; do
    if [ "$(date +%s)" -ge "$DL" ]; then stamp STOP; kill -TERM $PID; sleep 60; kill -KILL $PID 2>/dev/null; exit 0; fi
    sleep 10
  done
) &
wait $PID
rc=$?; stamp "RUN_END rc=$rc"
[ -f $RDIR/no_sizes ] && fin 3 no_sizes_within_30min
# the 9.4 review: an invalid report (its dataset checks or a contract failure) is never recomputed; its verdict.json, if
# written, is not a verdict
if [ -f $O/run_report.json ] && [ "$(python3 -c "import json; print(json.load(open('$O/run_report.json')).get('status'))")" = invalid ]; then
  fin 2 invalid
fi
if [ ! -f $O/run_report.json ]; then  # no report outcome: the line, a stop or an error
  case $rc in
    3) fin 3 size_no_run;;
    2) fin 2 invalid;;
    124|137|143) fin 8 stopped;;
    *) fin 8 run;;
  esac
fi
stamp RECOMPUTE_START
# ruling 21: the recompute's steps timed apart (the gate recompute, the dataset verify, the episode check, the unit
# check, each replay), by wrapping the module functions `report_v4 --mode recompute` calls; measurement only, the
# recompute itself unchanged
../.venv/bin/python -u -c "
import sys, time
from tokenomics.eval import gate_cli as g, gate_events as ge, report_v4 as V
def timed(mod, name):
    f = getattr(mod, name)
    def w(*a, **k):
        t = time.time(); r = f(*a, **k); print(f'[tail] {name} {time.time() - t:.1f}s', flush=True); return r
    setattr(mod, name, w)
for m, n in ((g, 'recompute'), (ge, 'verify'), (ge, 'missing_episodes'), (ge, 'unit_problems'), (ge, 'replay_problems')):
    timed(m, n)
sys.exit(V.main(['--mode', 'recompute', '--out-dir', '$O']))
" > >(ts > $RDIR/recompute.log) 2>&1 || fin 10 recompute
stamp CHECKS_END
# the intermediates rule's three checks held on the worker (verify, recompute MATCH, the exact replays: `report_v4 --mode
# recompute` runs them; a failure exits above with everything kept on the worker): the report dataset's intermediates go
# (the watchdog never pulls them)
if [ $rc -eq 0 ]; then
  rm -rf -- "$O/report/events/segments_json" "$O/report/events/work"  # the timing dataset's stay (about 0.3 GB, the review)
  stamp INTERMEDIATES_DELETED
fi
case $rc in 0) fin 0 done;; 2) fin 2 invalid;; *) fin 8 run;; esac
