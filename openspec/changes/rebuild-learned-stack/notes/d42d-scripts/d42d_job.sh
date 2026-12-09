#!/bin/bash
# d42d_job.sh TYPE CREATED_EPOCH BASE — EXP-0179, the final tier taught from follow:1's rule (rebuild ruling 81;
# rb_prereg_dagger_42d_v1; events recorded to $RDIR/read/events) on one dedicated worker: worker_check, host facts, then
# size (measured seconds; guard inside the step's room, else exit 3) -> run (its stop = sizes.json's stop_s; the rule at
# 12 first, a stop condition: exit 3 follow_not_at_12; a kill inside the fit = fit_killed, exit 11; the gate may stop
# it: exit 3) -> recompute (MATCH). The kept records (rounds 0-2, A, B, C) copied to /root/rbd42d/inputs by the launch.
# Last act: job.exit.
TYPE=$1 CREATED=$2 BASE=$3
RDIR=/srv/research/tokenomics/runs/rbd42d
W=/srv/research/tokenomics
C=__RUN_COMMIT__
O=$RDIR/read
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
P=(../.venv/bin/python -u -m tokenomics.train.rb_dagger_42d --out-dir $O)
"${P[@]}" --mode size --type $TYPE > $RDIR/size.log 2>&1
rc=$?; stamp "SIZE_END rc=$rc"
case $rc in 0) ;; 3) fin 3 size_no_run;; *) fin 7 size;; esac
S=$(python3 -c "import json; print(int(json.load(open('$O/sizes.json'))['stop_s']))")
stamp "RUN_START stop_s=$S"
timeout --kill-after=60 $S "${P[@]}" --mode run --workers $N --records-r0 /root/rbd42d/inputs/r0 --records-r12 /root/rbd42d/inputs/r12 --records-a /root/rbd42d/inputs/rA --records-b /root/rbd42d/inputs/rB --records-c /root/rbd42d/inputs/rC --source-commit $C > $RDIR/run.log 2>&1
rc=$?; stamp "RUN_END rc=$rc"
# rc 3: a pre-registered stop (the gate, a divergence): its name from reading.json; rc 2: a refusal (run.exit carries
# the error) or an invalid run
STOPNAME=$(python3 -c "import json; print('stopped:' + str(json.load(open('$O/reading.json')).get('stop')))" 2>/dev/null || echo stopped)
REFUSED=$(python3 -c "import json; print('refused' if json.load(open('$O/run.exit')).get('error') else 'invalid')" 2>/dev/null || echo invalid)
# a kill (rc 137) inside a fit before the stop: fit_killed (out of memory), the superviser's fit-only resume
PHASE=$(python3 -c "import json; print(json.load(open('$O/phase.json'))['phase'])" 2>/dev/null || echo unknown)
case $rc in 0) ;; 3) "${P[@]}" --mode recompute > $RDIR/recompute.log 2>&1; fin 3 "$STOPNAME";;
  137) case $PHASE in level_fit|accept_fit) fin 11 "fit_killed:$PHASE";; *) fin 8 run_stop;; esac;;
  124) fin 8 run_stop;; 2) fin 2 $REFUSED;; *) fin 8 run;; esac
"${P[@]}" --mode recompute > $RDIR/recompute.log 2>&1 || fin 10 recompute_mismatch
stamp RECOMPUTE_END
fin 0 done
