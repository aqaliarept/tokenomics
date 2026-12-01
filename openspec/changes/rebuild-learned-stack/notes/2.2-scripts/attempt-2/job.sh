#!/bin/bash
# job.sh TYPE CREATED_EPOCH — rebuild 2.2 attempt 2 (ruling 20) on one dedicated worker: worker_check, host facts, the
# proof (attempt 1's 11 kept chains re-solved from their traces, identical), the timing (pass A + the load pass at
# the worker's width), the size (stage 2's 15 vCPU-h less what this worker has billed), the run on this worker when the
# size rule chose its type (else exit 11: the run moves), the recompute (MATCH). Last act: job.exit.
TYPE=$1 CREATED=$2
RDIR=/srv/research/tokenomics/runs/rb22b
W=/srv/research/tokenomics
C=__RUN_COMMIT__
V=$W/experiments/EXP-0156-rb-v-ceiling/artifacts/v_select/valid_worlds.json
A1=$W/experiments/EXP-0156-rb-v-ceiling/artifacts/ceiling
O=$RDIR/ceiling
mkdir -p $RDIR; rm -f $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
fin(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'server_type': '$TYPE', 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
billed(){ python3 -c "print(round(($(date +%s) - $CREATED) * $N / 3600, 3))"; }
cd $W
python3 -c "import json,platform; m=[l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.lower().startswith('model name')][0]; json.dump({'cpu': m, 'server_type': '$TYPE', 'nproc': $N, 'arch': platform.machine()}, open('$RDIR/host.json','w'))"
stamp CHECK_START
SUITE_SERVER_TYPE=$TYPE bash scripts/suite/worker_check.sh $W > $RDIR/worker_check.log 2>&1 || fin 4 worker_check
stamp CHECK_END
cd $W/tokenomics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SERVER_TYPE=$TYPE
stamp PROOF_START
../.venv/bin/python -u $W/openspec/changes/rebuild-learned-stack/notes/2.2-scripts/attempt-2/proof.py $A1 $N > $RDIR/proof.jsonl 2> $RDIR/proof.log || fin 5 proof
stamp PROOF_END
P=(../.venv/bin/python -u -m tokenomics.eval.plan_ceiling_read --valid $V --out-dir $O --source-commit $C --sizes 12,42)
stamp TIMING_START
"${P[@]}" --mode timing --workers $N --load-workers $N > $RDIR/c_timing.log 2>&1 || fin 6 timing
B=$(billed); stamp "TIMING_END billed=$B"
"${P[@]}" --mode size --timing $O/timing.json --billed-vcpu-h $B > $RDIR/c_size.log 2>&1
SRC=$?; stamp "SIZE_END rc=$SRC"
[ $SRC = 3 ] && fin 3 size_run_false
[ $SRC = 0 ] || fin 7 size
read WT WK STOP_S <<< "$(python3 -c "import json; d=json.load(open('$O/sizes.json')); print(d['type'], d['workers'], d['stop_s'])")"
[ "$WT" = "$TYPE" ] || fin 11 run_type_differs  # the superviser: the run stays on this worker only at its own type
stamp "RUN_START workers=$WK stop_s=$STOP_S"
timeout --kill-after=60 $STOP_S "${P[@]}" --mode run --sizes-json $O/sizes.json > $RDIR/c_run.log 2>&1
RRC=$?; stamp "RUN_END rc=$RRC"
case $RRC in 0) ;; 124|137) fin 8 run_stop;; *) fin 9 run;; esac
"${P[@]}" --mode recompute > $RDIR/c_recompute.log 2>&1; MRC=$?; stamp "RECOMPUTE_END rc=$MRC"
[ $MRC = 0 ] || fin 10 recompute_mismatch
fin 0 done
