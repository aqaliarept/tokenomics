#!/bin/bash
# sealed_job.sh TYPE CREATED_EPOCH — add-sealed-read-v4 task 2.1 (notes/2.1.md, frozen), EXP-0196: the sealed read of `s7` on
# set v4.1 (`eval/sealed_read.py --mode run`: the development checks first, the sealed access check, the timing step,
# the line 115, every member and `s7` with its twins on the sealed worlds, the candidate recorded; then the recompute).
# A copy of read7_job.sh: on the
# ccx33 (or the ccx23 fallback), worker_check, host facts, the development read by reuse of the arm `buf:peak`
# (`eval/buffer_check.py --mode read`: the timing step, the size and the allowance (12), every development
# world-episode at 12 and 42 with its twins recorded and `decision_intent` attached, EXP-0192's rows reused, the three
# checks, the verdict and the reading), then its recompute (the checks again, verdict and reading.json rebuilt, three
# replays); after a recompute MATCH the conversion intermediates (`segments_json/`, `work/`, `staging/`) are deleted on
# the worker (its watchdog never pulls them). Last act: job.exit.
# (A copy of buf-scripts/buf_job.sh with the mode, the dataset and the guard of 18 = 1.5 x the allowance 12.)
# The stop: once the driver has written sizes.json, the play is stopped when the worker's life reaches 1.5 x the run's
# own estimate (`stop_vcpu_h`) less its tail (`tail_s`); PLAY_S caps it inside the guard of 164. A stopped run reads
# nothing: back to the superviser (the rows and segments stay for a resume on the same directory).
# No sizes.json within 30 min of the run's start stops the run too (exit 3): the guard of 164 is only for minutes.
TYPE=$1 CREATED=$2
case $TYPE in ccx53) V=32;; ccx43) V=16;; *) echo "sealed_job.sh runs on a ccx53 or a ccx43, got $TYPE"; exit 9;; esac
RDIR=/srv/research/tokenomics/runs/buf
W=/srv/research/tokenomics
C=__RUN_COMMIT__
O=$RDIR/bf
PLAY_S=$(python3 -c "print(int(164 * 3600 / $V - 420 - 1200 - 300))")  # inside the guard: setup, tail, a margin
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
timeout --kill-after=60 $PLAY_S ../.venv/bin/python -u -m tokenomics.eval.sealed_read --mode run --workers $N \
  --type $TYPE --source-commit $C --dataset EXP-0196-sealed-read-s7 --out-dir $O \
  --s7-models $E/EXP-0194-rb-s7-round/artifacts/fit/s7.pt --params $W/tokenomics/tokenomics/eval/registry/side_effect_params_v4_1.json \
  --prereg $W/openspec/changes/add-sealed-read-v4/notes/2.1.md --manifest $W/openspec/changes/add-sealed-read-v4/notes/2.1-manifest.json \
  --ledger $E/sealed_ledger_v4.json \
  --rebuilt-models $E/EXP-0179-rb-dagger42d/artifacts/run/read/models/s6.pt \
  --rebuilt-head $E/EXP-0176-rb-dagger42c/artifacts/run/read/models/s5_accept.pt > >(ts > $RDIR/run.log) 2>&1 &
PID=$!
(
  T0=$(date +%s)
  while [ ! -f $O/sizes.json ] && kill -0 $PID 2>/dev/null; do
    # the superviser: the guard of 164 holds only for a timing step of minutes; no sizes.json within 30 min of the
    # run's start stops the run (exit 3, back to the superviser)
    if [ $(( $(date +%s) - T0 )) -ge 1800 ]; then stamp "NO_SIZES_30MIN plays=$(cat $O/rows.jsonl 2>/dev/null | wc -l)"; touch $RDIR/no_sizes; kill -TERM $PID; sleep 60; kill -KILL $PID 2>/dev/null; exit 0; fi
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
# an invalid read (a failed play, a check that misses, a dataset check that misses) is never recomputed
if [ -f $O/reading.json ] && [ "$(python3 -c "import json; print(json.load(open('$O/reading.json')).get('status'))")" = invalid ]; then
  fin 2 invalid
fi
if [ ! -f $O/reading.json ]; then  # no reading: the line, a stop or an error
  case $rc in
    3) fin 3 size_no_run;;
    2) fin 2 invalid;;
    124|137|143) fin 8 stopped;;
    *) fin 8 run;;
  esac
fi
stamp RECOMPUTE_START
../.venv/bin/python -u -m tokenomics.eval.sealed_read --mode recompute --out-dir $O > >(ts > $RDIR/recompute.log) 2>&1 || fin 10 recompute
stamp CHECKS_END
# the intermediates rule's three checks held on the worker (verify, recompute MATCH, the exact replays: `buffer_check
# --mode recompute` runs them; a failure exits above with everything kept on the worker): the intermediates go (the
# watchdog never pulls them)
if [ $rc -eq 0 ]; then
  rm -rf -- "$O/events/segments_json" "$O/events/work" "$O/events/staging"
  stamp INTERMEDIATES_DELETED
fi
case $rc in 0) fin 0 done;; 2) fin 2 invalid;; *) fin 8 run;; esac
