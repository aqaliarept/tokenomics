#!/bin/bash
# d42_job.sh TYPE CREATED_EPOCH BASE — EXP-0172, DAgger at 42 (rebuild ruling 72, option (a); pre-registration
# rb_prereg_dagger_42_v1; events recorded to $RDIR/read/events) on one dedicated worker: worker_check, host facts, then
# timing (one timed solve per family and regime on s2's states; its stop = the class max, EXP-0166's slowest single
# labeller solve at 42, 534 s, + the slowest play, 136 s, x 1.5) -> size (measured prices; round A cut 16 -> 14 -> 12;
# guard = 1.5 x estimate inside 12.5, else exit 3) -> run (the approximation check one job of round A's pool; its stop =
# sizes.json's stop_s; the gate may stop it: exit 3)
# -> recompute (MATCH). EXP-0169's kept records (outside git) copied to /root/rbd42/inputs by the launch. Last act:
# job.exit.
TYPE=$1 CREATED=$2 BASE=$3
RDIR=/srv/research/tokenomics/runs/rbd42
W=/srv/research/tokenomics
C=__RUN_COMMIT__
O=$RDIR/read
TIMING_STOP=1005
mkdir -p $O; rm -f $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
fin(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'server_type': '$TYPE', 'base': '$BASE', 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
cd $W
python3 -c "import json,platform; m=[l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.lower().startswith('model name')][0]; json.dump({'cpu': m, 'server_type': '$TYPE', 'nproc': $N, 'arch': platform.machine()}, open('$RDIR/host.json','w'))"
stamp CHECK_START
SUITE_SERVER_TYPE=$TYPE bash scripts/suite/worker_check.sh $W > $RDIR/worker_check.log 2>&1 || fin 4 worker_check
stamp CHECK_END
cd $W/tokenomics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SERVER_TYPE=$TYPE
P=(../.venv/bin/python -u -m tokenomics.train.rb_dagger_42 --out-dir $O)
stamp "TIMING_START stop_s=$TIMING_STOP"
timeout --kill-after=60 $TIMING_STOP "${P[@]}" --mode timing --workers $N --source-commit $C > $RDIR/timing.log 2>&1
rc=$?; stamp "TIMING_END rc=$rc"
case $rc in 0) ;; 124|137) fin 8 timing_stop;; 2) fin 2 refused;; *) fin 7 timing;; esac
"${P[@]}" --mode size --type $TYPE > $RDIR/size.log 2>&1
rc=$?; stamp "SIZE_END rc=$rc"
case $rc in 0) ;; 3) fin 3 size_no_run;; *) fin 7 size;; esac
S=$(python3 -c "import json; print(int(json.load(open('$O/sizes.json'))['stop_s']))")
stamp "RUN_START stop_s=$S"
timeout --kill-after=60 $S "${P[@]}" --mode run --workers $N --records-r0 /root/rbd42/inputs/r0 --records-r12 /root/rbd42/inputs/r12 --source-commit $C > $RDIR/run.log 2>&1
rc=$?; stamp "RUN_END rc=$rc"
# rc 3: a pre-registered stop (the gate, a divergence): its name from reading.json; rc 2: a refusal (run.exit carries
# the error) or an invalid run
STOPNAME=$(python3 -c "import json; print('stopped:' + str(json.load(open('$O/reading.json')).get('stop')))" 2>/dev/null || echo stopped)
REFUSED=$(python3 -c "import json; print('refused' if json.load(open('$O/run.exit')).get('error') else 'invalid')" 2>/dev/null || echo invalid)
case $rc in 0) ;; 3) "${P[@]}" --mode recompute > $RDIR/recompute.log 2>&1; fin 3 "$STOPNAME";; 124|137) fin 8 run_stop;; 2) fin 2 $REFUSED;; *) fin 8 run;; esac
"${P[@]}" --mode recompute > $RDIR/recompute.log 2>&1 || fin 10 recompute_mismatch
stamp RECOMPUTE_END
fin 0 done
