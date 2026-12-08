#!/bin/bash
# rvread_job.sh TYPE CREATED_EPOCH BASE — the teachers' read on V under fund_use = asked (rebuild rulings 57, 61; pre-registration
# rb_prereg_receipts_v_read_v1; events recorded to $RDIR/events) on one dedicated worker: worker_check, host facts, then size (DIAGNOSTICS 61's class prices
# pinned in the code; billed = STAGE3_BASE) -> run (its stop = sizes.json's stop_s, 1.5 x the estimate's work) ->
# recompute (MATCH). 12 producers play first, so a stop at 42 leaves the deciding cells complete (DIAGNOSTICS 61's
# resume branch). Last act: job.exit.
TYPE=$1 CREATED=$2 BASE=$3
RDIR=/srv/research/tokenomics/runs/rbrv
W=/srv/research/tokenomics
C=__RUN_COMMIT__
O=$RDIR/read
mkdir -p $O; rm -f $RDIR/job.exit
N=$(nproc)
stamp(){ echo "$1 $(date -u +%FT%TZ) $(date +%s)" >> $RDIR/stamps; }
fin(){ python3 -c "import json,os,socket,time; d='$RDIR'; t=os.path.join(d,'job.exit.tmp'); json.dump({'exit_code': $1, 'step': '$2', 'server_type': '$TYPE', 'host': socket.gethostname(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, open(t,'w')); os.replace(t, os.path.join(d,'job.exit'))"; exit 0; }
cd $W
python3 -c "import json,platform; m=[l.split(':',1)[1].strip() for l in open('/proc/cpuinfo') if l.lower().startswith('model name')][0]; json.dump({'cpu': m, 'server_type': '$TYPE', 'nproc': $N, 'arch': platform.machine()}, open('$RDIR/host.json','w'))"
stamp CHECK_START
SUITE_SERVER_TYPE=$TYPE bash scripts/suite/worker_check.sh $W > $RDIR/worker_check.log 2>&1 || fin 4 worker_check
stamp CHECK_END
cd $W/tokenomics
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SERVER_TYPE=$TYPE
P=(../.venv/bin/python -u -m tokenomics.eval.rb_receipts_v_read --out-dir $O)
"${P[@]}" --mode size --type $TYPE --billed-vcpu-h $BASE > $RDIR/size.log 2>&1
rc=$?; stamp "SIZE_END rc=$rc"
case $rc in 0) ;; 3) fin 3 size_no_run;; *) fin 7 size;; esac
S=$(python3 -c "import json; print(int(json.load(open('$O/sizes.json'))['stop_s']))")
stamp "RUN_START stop_s=$S"
timeout --kill-after=60 $S "${P[@]}" --mode run --sizes $O/sizes.json --source-commit $C > $RDIR/run.log 2>&1
rc=$?; stamp "RUN_END rc=$rc"
case $rc in 0) ;; 124|137) fin 8 run_stop;; 2) fin 2 invalid;; *) fin 8 run;; esac
"${P[@]}" --mode recompute > $RDIR/recompute.log 2>&1 || fin 10 recompute_mismatch
stamp RECOMPUTE_END
fin 0 done
