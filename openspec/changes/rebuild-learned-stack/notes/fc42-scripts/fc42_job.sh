#!/bin/bash
# fc42_job.sh TYPE CREATED_EPOCH BASE — the offline check (a) of round B's fit (rebuild ruling 76) on one dedicated
# worker: worker_check, host facts, then size (the dry run's measured seconds per file x 1.5; guard inside 0.45) -> run
# (its stop = sizes.json's stop_s) -> recompute (MATCH). Last act: job.exit.
TYPE=$1 CREATED=$2 BASE=$3
RDIR=/srv/research/tokenomics/runs/rbfc42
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
P=(../.venv/bin/python -u -m tokenomics.train.rb_fit_check42 --out-dir $O)
"${P[@]}" --mode size --type $TYPE --records-a /root/rbfc42/inputs/rA --records-b /root/rbfc42/inputs/rB > $RDIR/size.log 2>&1
rc=$?; stamp "SIZE_END rc=$rc"
case $rc in 0) ;; 3) fin 3 size_no_run;; *) fin 7 size;; esac
S=$(python3 -c "import json; print(int(json.load(open('$O/sizes.json'))['stop_s']))")
stamp "RUN_START stop_s=$S"
timeout --kill-after=60 $S "${P[@]}" --mode run --workers $N --records-a /root/rbfc42/inputs/rA --records-b /root/rbfc42/inputs/rB --dataset-a /root/rbfc42/inputs/dsA --dataset-b /root/rbfc42/inputs/dsB --source-commit $C > $RDIR/run.log 2>&1
rc=$?; stamp "RUN_END rc=$rc"
# rc 2: a refusal (a pin, input or filter: run.exit carries the error) or an invalid run
REFUSED=$(python3 -c "import json; print('refused' if json.load(open('$O/run.exit')).get('error') else 'invalid')" 2>/dev/null || echo invalid)
case $rc in 0) ;; 124|137) fin 8 run_stop;; 2) fin 2 $REFUSED;; *) fin 8 run;; esac
"${P[@]}" --mode recompute > $RDIR/recompute.log 2>&1 || fin 10 recompute_mismatch
stamp RECOMPUTE_END
fin 0 done
